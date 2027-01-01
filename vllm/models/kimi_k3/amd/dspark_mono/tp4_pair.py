# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP4 small-batch head gather and DSpark AR/RMS, one ordered stream."""

from __future__ import annotations

import hashlib

import torch

from vllm import envs
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.guards import FailStop
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import PeerBuffer

logger = init_logger(__name__)
_ELF = {
    "k3_draft_ar_norm_0_4": "3da88b1e645c0028107b1b4a87e721bf80d42d231a6bf2432124c2d5f97d8c8c",
    "k3_draft_ar_norm_1_4": "9f0ca1a0bd5ba5c6a6d8a85d0a3c91e88047eb217fa628eece14e629f71e83b1",
    "k3_draft_ar_norm_2_4": "76e28af213dcf0b905c563664ffe5910b02b6ef6def30829aaaea05b87d27634",
    "k3_draft_ar_norm_3_4": "87cde72598d10cf9042feabd57ad6128056abd3bf8681a49b40421680be8d425",
    "k3_logits_gather_16_0": "92cba04f42145f0e5572fa302e0ab19159c5905c1565cd394f99e31ec6b14656",
    "k3_logits_gather_16_1": "ae9dc13e78bad0f9cef617e4c0aeb868e67132a55bee4051bdea65eeee1a431e",
    "k3_logits_gather_16_2": "1ba170697c88165e2bc31e70880527d46d9339e10275e7315e7053100f1bb637",
    "k3_logits_gather_16_3": "bf884b1a0355a69b315e661783c7a65c55740f622ed357c285a6b95bdd6ca5ca",
    "k3_logits_recv_0_v4x1": "ec29db4eaa16f6a18fe9bd2bebe50fb56451d4de274189b10d14e5b53be02c9a",
    "k3_logits_recv_1_v4x1": "1d619a871a439eb5e89a90991a5fed1cb036da5cac034c75541ebe9a90d170d2",
    "k3_logits_recv_2_v4x1": "facaf2f848f8b0ace070db40fab7e529059503e96a161a2519a400eab294344d",
    "k3_logits_recv_3_v4x1": "b967c838cb55892b0726e3ee0c8ef6eaa051b9fc85ea2feb7ff8059f5e7a465a",
}
_H, _V = 7168, 163840
_AR_CAP = 8


def _deployment(cfg) -> bool:
    p, s = cfg.parallel_config, cfg.speculative_config
    return bool(
        cfg.kernel_config.rocm_dspark_draft_monokernel
        and cfg.kernel_config.rocm_dspark_tp4_pair
        and s is not None
        and s.method == "dspark"
        and s.num_speculative_tokens in (4, 5, 7)
        and s.draft_parallel_config.tensor_parallel_size == 4
        and 1 <= cfg.scheduler_config.max_num_seqs <= 8
        and not p.enable_dbo
        and p.ubatch_size <= 1
        and not p.enable_batch_sharded_sampling
        and p.tensor_parallel_size == 4
        and p.pipeline_parallel_size == 1
        and p.data_parallel_size == 1
        and p.decode_context_parallel_size == 1
        and p.prefill_context_parallel_size == 1
        and cfg.lora_config is None
        and cfg.weight_transfer_config is None
        and cfg.offload_config.uva.cpu_offload_gb == 0
        and cfg.offload_config.prefetch.offload_group_size == 0
        and not cfg.model_config.enable_sleep_mode
        and not cfg.model_config.enforce_eager
        and not envs.VLLM_BATCH_INVARIANT
    )


def _hardware() -> bool:
    from vllm.model_executor.layers.utils import use_aiter_triton_gemm
    from vllm.platforms import current_platform
    from vllm.platforms.rocm import on_gfx1250

    return (
        current_platform.is_rocm()
        and on_gfx1250()
        and use_aiter_triton_gemm(8, _V // 4, _H, torch.bfloat16)
    )


def _plain(weight, shape, dev) -> bool:
    return (
        weight.device == dev
        and weight.dtype == torch.bfloat16
        and weight.shape == shape
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    )


def _head(model, dev) -> bool:
    h, p = model.lm_head, model.logits_processor
    return (
        type(h) is ParallelLMHead
        and type(p) is LogitsProcessor
        and type(h.quant_method)
        in (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
        and h.bias is None
        and h.tp_size == 4
        and h.num_embeddings_per_partition * 4 == _V
        and _plain(h.weight, (_V // 4, _H), dev)
        and p.scale == 1
        and p.use_all_gather
        and not p.logits_as_input
        and p.org_vocab_size == p.vocab_size == _V
        and p.soft_cap is None
        and p.head_dtype in (None, torch.bfloat16)
    )


def _draft(model, dev) -> bool:
    m = model.model
    if not (
        m.mono is not None
        and len(m.layers) == 5
        and {"qkv", "gate_up", "markov", "final_norm"} <= m.mono_stages
        and 0 < m._rms_norm_eps < 1
    ):
        return False
    for layer in m.layers:
        for proj, k in ((layer.self_attn.o_proj, 1536), (layer.mlp.down_proj, 3584)):
            if not (
                type(proj) is RowParallelLinear
                and type(proj.quant_method) is UnquantizedLinearMethod
                and proj.input_is_parallel
                and proj.reduce_results
                and proj.tp_size == 4
                and proj.bias is None
                and _plain(proj.weight, (_H, k), dev)
            ):
                return False
    return True


def _stock_ar(comm, dev) -> bool:
    ca = comm.aiter_ar_comm
    if (
        not comm.use_aiter_allreduce
        or ca is None
        or ca.disabled
        or any(
            x is not None and not x.disabled
            for x in (comm.qr_comm, comm.fi_ar_comm, comm.fi_pcie_ipc_ar_comm)
        )
        or (comm.custom_ar_max_rows is not None and comm.custom_ar_max_rows < _AR_CAP)
    ):
        return False
    buf = torch.empty((_AR_CAP, _H), dtype=torch.bfloat16, device=dev)
    selector = getattr(ca.aiter_ca, "select_lamport_ar", None)
    return selector is not None and all(
        ca.should_custom_ar(buf[:m]) and selector(buf[:m]) == (False, False)
        for m in range(1, _AR_CAP + 1)
    )


def _supports(target, model, cfg, tp, dev):
    from ..linear import KimiLinearForCausalLM

    return (
        __debug__
        and not torch.cuda.is_current_stream_capturing()
        and isinstance(target, KimiLinearForCausalLM)
        and _deployment(cfg)
        and _hardware()
        and _head(target, dev)
        and _head(model, dev)
        and _draft(model, dev)
        and model.draft_id_to_target_id is None
        and _stock_ar(tp.device_communicator, dev)
        and not tp.device_communicator.use_aiter_tp_all_gather
        and torch.cuda.get_device_properties(dev).multi_processor_count >= 256
    )


def _agree(group, value: int) -> bool:
    # Zero means ineligible. Require identical nonzero routes, even for K.
    ballot = torch.tensor([value], device="cpu", dtype=torch.int32)
    votes = [torch.empty_like(ballot) for _ in range(4)]
    torch.distributed.all_gather(votes, ballot, group=group)
    return value > 0 and all(int(v.item()) == value for v in votes)


class Pair:
    """The model owns the peer allocation and all graph dependencies."""

    def __init__(self, tp, peer, op, target, draft, k):
        self.dev = peer.bytes.device
        self.group = tp.cpu_group
        self.k = k
        self.box = op.Mailboxes(peer)
        self.watch = FailStop(self.box.status, tp.rank_in_group, 4, self.group)
        self.head_weights = (target.lm_head.weight, draft.lm_head.weight)
        self.head_ptrs = tuple(w.data_ptr() for w in self.head_weights)
        self.pins = {}
        rank = tp.rank_in_group
        self.ar = op.build_ar(rank, self.box, pins=self.pins)
        self.lm = op.build_lm(rank, self.box, 8, pins=self.pins)
        expected = {
            f"k3_draft_ar_norm_{rank}_4",
            f"k3_logits_gather_16_{rank}",
            f"k3_logits_recv_{rank}_v4x1",
        }
        if set(self.pins) != expected:
            raise RuntimeError("Incomplete TP4 launcher set")
        for name, (_, compiled, keep) in self.pins.items():
            if compiled._keepalive is not keep:
                raise RuntimeError("TP4 launcher detached during setup")
            digest = hashlib.sha256(op.kd.code_object(keep._ir_text)).hexdigest()
            if digest != _ELF[name]:
                raise RuntimeError(f"Unreviewed TP4 kernel {name} {digest}")
        self.assert_live()

    def assert_live(self):
        # The target is eager, so this checks the captured draft owners too.
        assert len(self.pins) == 3 and self.box.peer.local
        assert all(
            launcher is not None and owner is not None and compiled._keepalive is owner
            for launcher, compiled, owner in self.pins.values()
        )

    def logits(self, model, x, *, draft=False):
        self.assert_live()
        if not draft:
            self.watch.after_step()
        # Shape and graph mode are common across the TP group. No rank-local
        # fallback once a collective is selected.
        if torch.cuda.is_current_stream_capturing() != draft:
            return None
        if x.ndim != 2 or not 1 <= x.shape[0] <= _AR_CAP:
            return None
        if model.lm_head.weight.data_ptr() != self.head_ptrs[int(draft)]:
            raise RuntimeError("Rebuild TP4 graphs after replacing head weights")
        return self.lm(x, model.lm_head.weight, draft)

    def draft_reduce(self, rows):
        # The two-request K=4 bucket already uses a rank-major gather. Keep
        # its entire draft path intact. Shapes above eight also stay on V37.
        if (
            not torch.cuda.is_current_stream_capturing()
            or not 1 <= rows <= _AR_CAP
            or rows >= 2 * self.k
        ):
            return None
        self.assert_live()
        return self.ar


def refresh(model):
    pair = getattr(model, "_tp4_pair", None)
    if pair is not None:
        ok = (
            _head(model, pair.dev)
            and model.lm_head.weight.data_ptr() == pair.head_ptrs[1]
        )
        if not _agree(pair.group, int(ok)):
            raise RuntimeError("Rebuild TP4 graphs after replacing draft weights")


def bind(target, model, cfg):
    """Invoke on the entire TP group after head sharing and before capture."""
    if not model_parallel_is_initialized():
        return
    tp = get_tp_group()
    if tp.world_size != 4 or tp.cpu_group is None:
        return
    group = tp.cpu_group
    if not _agree(
        group,
        int(
            getattr(model, "_tp4_pair", None) is None
            and getattr(target, "_tp4_pair", None) is None
        ),
    ):
        raise RuntimeError("Cannot rebind captured TP4 communications")
    route = 0
    try:
        dev = torch.device("cuda", torch.cuda.current_device())
        if _supports(target, model, cfg, tp, dev):
            from . import tp4_ops as op

            route = int(cfg.speculative_config.num_speculative_tokens)
    except Exception:
        logger.exception("TP4 eligibility check failed")
    if not _agree(group, route):
        logger.info("DSpark retaining V37 collectives on all ranks")
        return

    # PeerBuffer uses the synchronous uncached IPC heap. Never exchange
    # packets until every mapping, owner, parity word and error flag is ready.
    torch.cuda.synchronize(dev)
    torch.distributed.barrier(group=group)
    peer = PeerBuffer(op.SIZE, group, tp.rank_in_group, 4, dev)
    pair = None
    try:
        pair = Pair(tp, peer, op, target, model, route)
    except Exception:
        logger.exception("TP4 setup failed")
    torch.cuda.synchronize(dev)
    if not _agree(group, int(pair is not None)):
        # Release all imports on all ranks before freeing any local allocation.
        while peer._opened:
            peer._heap.close_mem_handle(peer._opened.pop())
        torch.distributed.barrier(group=group)
        peer.close()
        logger.warning("DSpark retaining V37 collectives after setup")
        return
    target._tp4_pair = model._tp4_pair = model.model._tp4_pair = pair
    logger.info("DSpark TP4 head gather and AR/RMS enabled for small decode")
