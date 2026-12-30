# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Part of a decode step outside the main layers, on vocabulary shards, for four ranks: embedding,
check of drafts, draft layers and Markov rounds. VLLM_ERGO_TAIL names the parts to use (default:
all)."""

import os
import weakref

import numpy as np
import torch

from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3_dflash import shared_slot_mapping
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)

from . import moves
from .expert_copies import DealingCheck

logger = init_logger(__name__)

PARTS = ("markov", "verify", "embed", "layers", "attention", "aux", "context")


def parts() -> set[str]:
    names = os.environ.get("VLLM_ERGO_TAIL")
    return set(PARTS) if names is None else set(filter(None, names.split(",")))


def supported(vllm_config) -> bool:
    from vllm.platforms.rocm import on_gfx1250

    from .ops.markov_gfx1250 import WORLD

    spec = vllm_config.speculative_config
    par = vllm_config.parallel_config
    return (
        bool(parts())
        and on_gfx1250()
        and spec is not None
        and spec.method == "dspark"
        and spec.draft_sample_method == "probabilistic"
        and get_tp_group().world_size == WORLD
        and par.pipeline_parallel_size == par.data_parallel_size == 1
        and not par.enable_batch_sharded_sampling
        and not par.enable_eplb
        and vllm_config.watermark_config is None
        and vllm_config.model_config.head_dtype == torch.float32
        and not vllm_config.model_config.use_fp64_gumbel
    )


def embed_supported(vllm_config) -> bool:
    from vllm.platforms.rocm import on_gfx1250

    par = vllm_config.parallel_config
    return (
        "embed" in parts()
        and on_gfx1250()
        and get_tp_group().world_size > 1
        and par.pipeline_parallel_size == par.data_parallel_size == 1
        and vllm_config.lora_config is None
    )


_TABLE = None


def vocabulary_shards(embed):
    """Maps every rank's shard of a vocabulary-parallel FP32 embedding (collective)."""
    global _TABLE
    from .ops.embed_gfx1250 import VocabShards

    shard = embed.weight.data
    if shard.shape[0] * get_tp_group().world_size != embed.org_vocab_size:
        return None
    if _TABLE is None or _TABLE.shard.data_ptr() != shard.data_ptr():
        _TABLE = VocabShards(shard, get_tp_group().cpu_group)
        logger.info_once("Ergo tail, embedding: from the ranks' mapped shards")
    return _TABLE


_TARGET = None

_CHECK = None


def set_target(inner) -> None:
    global _TARGET
    _TARGET = weakref.proxy(inner)


def share_aux_buffer(spec) -> None:
    buffer = getattr(spec, "_aux_staging", None)
    if "aux" not in parts() or _TARGET is None or buffer is None:
        return
    width = len(_TARGET.aux_hidden_state_layers) * _TARGET.config.hidden_size
    if buffer.shape[1] == width and buffer.dtype == torch.bfloat16:
        from .ops import taps_gfx1250

        _TARGET.aux_buffer = buffer
        taps = len(_TARGET.aux_hidden_state_layers)
        if taps_gfx1250.serves(taps, buffer) and buffer.shape[1] == taps * taps_gfx1250.H:
            taps_gfx1250.prepare(taps, buffer.device)
            _TARGET.gather_taps = True
        logger.info(
            "Ergo tail, auxiliary states: into the draft's buffer, %s",
            "in one launch" if _TARGET.gather_taps else "a copy a layer",
        )


class DraftTail:

    def __init__(self, model, steps: int, max_reqs: int) -> None:
        from .ops import markov_gfx1250 as markov

        head = model.model.markov_head
        device = head.markov_w1.weight.device
        self.model = weakref.proxy(model)
        self.serves: bool | None = None
        weights = (head.markov_w1.weight.data, head.markov_w2.weight.data)
        args = (*weights, steps, get_tp_group().cpu_group, device)
        self.chain = markov.MarkovChain(*args)
        self.many = None
        if max_reqs > markov.MAX_REQS:
            self.many = markov.MarkovChain(*args, many=True)
        self.cache = torch.zeros(
            (max_reqs, steps, markov.VOCAB_SHARD), dtype=torch.float32, device=device
        )

    def refusal(self, spec) -> str | None:
        cache = spec.draft_logits
        if not spec._fuse_markov_bias or spec.use_confidence_head:
            return "the speculator's own Markov loop is needed"
        if spec._draft_topk is not None or spec.use_fp64_gumbel:
            return "top-k drafting or fp64 noise"
        if spec.shared_head_dtype is not None or not spec.sample_from_anchor:
            return "the draft's head or layout"
        if cache is None or cache.row_mapping is not None:
            return "no replicated draft-logits cache"
        if cache.values.dtype != torch.float32:
            return f"a {cache.values.dtype} draft-logits cache"
        return None

    def __call__(self, spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        if self.serves is None:
            reason = self.refusal(spec)
            self.serves = reason is None
            logger.info("Ergo tail, Markov rounds in one launch: %s", reason or "on")
            share_aux_buffer(spec)
            if (context := self.model.model.decode_context) is not None:
                context.share_output(spec.hidden_states)
                context.allow_early(self.chain.steps + 1)
        if not self.serves:
            return False
        steps = self.chain.steps
        rows = num_reqs * steps
        base = self.model.compute_draft_logits_local(head_hidden[:rows])
        chain = self.many if num_reqs > self.chain.max_reqs else self.chain
        for start in range(0, num_reqs, chain.max_reqs):
            end = min(start + chain.max_reqs, num_reqs)
            part = slice(start * steps, end * steps)
            chain(
                base[part],
                spec.input_buffers.input_ids[part],
                steps,
                spec.sample_idx_mapping[part],
                spec.sample_pos[part],
                spec.temperature,
                spec.seeds,
                self.cache,
                spec.draft_tokens[start:end],
            )
        return True

    def gather(self, values: torch.Tensor, slots: torch.Tensor) -> None:
        if self.serves:
            local = self.cache[slots]
            values[slots] = tensor_model_parallel_all_gather(local, dim=-1)


_DRAFTS: "weakref.WeakSet[torch.nn.Module]" = weakref.WeakSet()


def draft_tail() -> DraftTail | None:
    return next((m.sample_sequential for m in _DRAFTS), None)


def draft_context() -> "DraftContext | None":
    return next((m.model.decode_context for m in _DRAFTS), None)


_EXCHANGE = None


def set_exchange(comm) -> None:
    global _EXCHANGE
    _EXCHANGE = comm


def rotation(inner) -> torch.Tensor:
    """The draft's cos | sin table [positions, 128], in BF16 as the stock ops read it."""
    table = inner._rope_cos_sin_cache
    return table.view(table.shape[0], -1).to(torch.bfloat16)


def project(x: torch.Tensor, weight: torch.Tensor, y=None) -> torch.Tensor:
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    return gemm_a16w16(x, weight, y=y)


class DraftBlock:
    """One draft layer on a decode step."""

    BESIDE_ROWS = 16

    def __init__(self, layer, comm, turn: torch.Tensor) -> None:
        from .ops.gemm_gfx1250 import decode_gemm

        self.turn, self.comm = turn, comm
        a, m = layer.self_attn, layer.mlp
        self.attn = a
        self.qkv_beside = decode_gemm(a.qkv_proj.weight, comm, self.BESIDE_ROWS)
        self.wqkv = a.qkv_proj.weight
        self.wo = a.o_proj.weight
        self.gate_up = m.gate_up_proj.weight
        self.down = m.down_proj.weight
        self.norm_in = layer.input_layernorm.weight.data.float()
        self.norm_post = layer.post_attention_layernorm.weight.data.float()
        self.q_norm = a.q_norm.weight.data.float()
        self.k_norm = a.k_norm.weight.data.float()
        self.eps = layer.input_layernorm.variance_epsilon
        self.fused_attention = "attention" in parts()
        if self.fused_attention:
            from .ops import draft_attention_gfx1250

            bound = draft_attention_gfx1250.score_bound(
                self.q_norm, self.k_norm, a.attn.impl.scale
            )
            if bound > draft_attention_gfx1250.MAX_SCORE:
                logger.warning("Ergo draft attention: stock (scores of up to 2^%.0f are beyond the kernel's range)", bound)
                self.fused_attention = False
            else:
                draft_attention_gfx1250.prepare(self.norm_in.device)

    def qkv(self, x: torch.Tensor) -> torch.Tensor:
        beside = self.qkv_beside
        if beside is not None and beside.serves(x):
            return beside(x)
        return project(x, self.wqkv)

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = project(x, self.gate_up)
        shape = (x.shape[0], gate_up.shape[1] // 2)
        gated = torch.empty(shape, dtype=x.dtype, device=x.device)
        torch.ops._C.silu_and_mul(gated, gate_up)
        return project(gated, self.down)

    def complete(self) -> bool:
        a = self.attn
        return (
            all(w.dtype == torch.bfloat16 for w in (self.wqkv, self.gate_up))
            and a.qkv_proj.bias is None
            and a.v_scale is None
            and a.attention_sink_bias is None
        )

    def attention(self, qkv: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        import vllm._custom_ops as ops

        a = self.attn
        if self.fused_attention:
            if (args := self.kernel_args(qkv.shape[0], positions)) is not None:
                from .ops.draft_attention_gfx1250 import draft_attention

                return draft_attention(qkv, *args)
        ops.fused_qk_norm_rope(
            qkv,
            a.num_heads,
            a.num_kv_heads,
            a.num_kv_heads,
            a.head_dim,
            a.q_norm.variance_epsilon,
            self.q_norm,
            self.k_norm,
            a.rotary_emb.cos_sin_cache,
            a.rotary_emb.is_neox_style,
            positions,
        )
        return a.attn(*qkv.split([a.q_size, a.kv_size, a.kv_size], dim=-1))


    def kernel_args(self, rows: int, positions: torch.Tensor) -> tuple | None:
        from vllm.model_executor.layers.attention.attention import get_attention_context

        from .ops import draft_attention_gfx1250 as kernel

        a = self.attn
        meta, _, cache, slots = get_attention_context(a.attn.layer_name)
        if meta is None or slots is None or cache.numel() == 0:
            return None
        requests = meta.seq_lens.shape[0]
        longest = meta.max_query_len
        rope = a.rotary_emb
        why = kernel.blocker(cache, meta.block_table)
        if why is None and longest > kernel.MAX_QUERY_LEN:
            why = f"{longest} rows a request"
        if why is None and requests * longest != rows:
            why = f"{requests} requests of {longest} rows in {rows}"
        if why is None and (not rope.is_neox_style or rope.rotary_dim != a.head_dim):
            why = "the rotation"
        layout = f"cache {tuple(cache.shape)} {cache.stride()} {cache.dtype}"
        if why is not None:
            logger.warning_once("Ergo draft attention: stock (%s; %s)", why, layout)
            return None
        logger.info_once(
            "Ergo draft attention: fused; %s, window %s, causal %s",
            *(layout, a.sliding_window, a.causal),
        )
        return (
            cache,
            meta.block_table,
            meta.seq_lens,
            meta.query_start_loc,
            longest,
            slots[:rows],
            self.q_norm,
            self.k_norm,
            a.q_norm.variance_epsilon,
            a.attn.impl.scale,
            positions,
            self.turn,
            a.sliding_window or 1 << 30,
            bool(a.causal),
        )

    def chain(self, x: torch.Tensor, args: tuple, products, first: bool) -> torch.Tensor:
        from .ops.draft_attention_gfx1250 import draft_attention

        gate = self.comm.gate_of(x)
        qkv = products.qkv(x, self.wqkv.data, gate, first)
        output = (x.shape[0], *products.attention_output())
        draft_attention(qkv, *args, output=output)
        seq_lens, starts = args[2], args[3]
        return products.output(self.wo.data, x.shape[0], starts[seq_lens.shape[0] :])


class DraftBlocks:
    """The draft's backbone on decode steps: nine launches a layer."""

    MAX_ROWS = 384

    def __init__(self, inner, comm) -> None:
        self.inner, self.comm = weakref.proxy(inner), comm
        turn = rotation(inner)
        self.blocks = [DraftBlock(layer, comm, turn) for layer in inner.layers]
        norms = [b.norm_in for b in self.blocks[1:]] + [inner.norm.weight.data.float()]
        self.next_norms = norms
        nexts = [layer.input_layernorm for layer in inner.layers[1:]] + [inner.norm]
        self.stock_norms = [
            (layer.post_attention_layernorm.weight.data, after.weight.data)
            for layer, after in zip(inner.layers, nexts)
        ]
        self.on = len(self.blocks) > 1 and all(b.complete() for b in self.blocks)
        logger.info_once("Ergo tail, draft blocks: %s", "on" if self.on else "off")
        self.products = self._products() if self.on else None

    def _products(self):
        from .ops.attention_products_gfx1250 import AttentionProducts

        first = self.blocks[0]
        why = None
        if os.environ.get("VLLM_ERGO_ATTENTION_CHAIN") == "0":
            why = "off"
        elif not all(b.fused_attention for b in self.blocks):
            why = "the part `attention` is off"
        elif not all(AttentionProducts.takes(b.wqkv, b.wo) for b in self.blocks):
            why = "the weights"
        logger.info_once("Ergo tail, draft attention chain with marks: %s", why or "on")
        if why is not None:
            return None
        return AttentionProducts(
            first.wqkv.shape[0], first.wo.shape[1], first.norm_in.device
        )

    def _chain_args(self, x: torch.Tensor, positions: torch.Tensor) -> list | None:
        products = self.products
        if (
            products is None
            or not products.serves(x)
            or x.shape[0] > products.MAX_ROWS_OUTPUT
        ):
            return None
        args = [b.kernel_args(x.shape[0], positions) for b in self.blocks]
        if any(a is None for a in args):
            return None
        logger.info_once("Ergo tail, draft attention: chain with marks serves")
        return args

    def serves(self, input_ids) -> bool:
        return self.on and input_ids is not None and len(input_ids) <= self.MAX_ROWS

    def _reduced(self, residual, x, positions) -> torch.Tensor:
        logger.info_once("Ergo tail, draft blocks: stock all-reduce above the exchange")
        eps, residual = self.blocks[0].eps, residual.to(torch.bfloat16)

        def add_norm(h, weight):
            h = tensor_model_parallel_all_reduce(h)
            torch.ops.vllm_aiter.fused_add_rms_norm_inplace(h, residual, weight, eps)
            return h

        for block, (post, after) in zip(self.blocks, self.stock_norms):
            h = project(block.attention(block.qkv(x), positions), block.wo)
            x = add_norm(block.mlp(add_norm(h, post)), after)
        return x

    def __call__(self, input_ids: torch.Tensor, positions: torch.Tensor):
        from .ops.embed_gfx1250 import embed_norm

        comm, eps = self.comm, self.blocks[0].eps
        comm.new_step()
        table, norm = self.inner.embed_table, self.blocks[0].norm_in
        residual, x = embed_norm(input_ids, table, norm, eps, round_rows=True)
        if not comm.serves(x):
            return self._reduced(residual, x, positions)
        chain = self._chain_args(x, positions)
        for i, (block, next_norm) in enumerate(zip(self.blocks, self.next_norms)):
            if chain is not None:
                h = block.chain(x, chain[i], self.products, first=i == 0)
            else:
                h = project(block.attention(block.qkv(x), positions), block.wo)
            residual, x = comm.add_norm(h, residual, block.norm_post, eps, edge=0)
            if chain is not None and block is self.blocks[-1]:
                self.products.close()
            h = block.mlp(x)
            residual, x = comm.add_norm(h, residual, next_norm, eps, edge=1)
        return x


class DraftContext:
    """The draft's K/V of the target's rows on decode steps."""

    MAX_ROWS = 72
    STORE_ROWS = 448
    EARLY_ROWS = 28

    def __init__(self, inner, comm) -> None:
        from .ops import context_gfx1250

        self.comm = comm
        self.fc = inner.fc.weight.data
        context_gfx1250.prepare(self.fc.device)
        self.kv = inner._fused_kv_weight
        cols = self.fc.shape[0]
        self.start = get_tp_group().rank_in_group * cols
        self.norm = inner.hidden_norm.weight.data.float()
        self.k_norms = inner._k_norm_weights.float()
        zeros = torch.zeros(self.MAX_ROWS, 8192, device=self.norm.device)
        self.part = zeros.to(torch.bfloat16)
        self.split = False
        self.early: tuple | None = None
        self.unit = 1
        self.none = zeros.float()
        self.output: torch.Tensor | None = None
        self.layers = inner._attn_layers
        self.eps = inner._rms_norm_eps
        self.turn = rotation(inner)

    @staticmethod
    def refusal(inner) -> str | None:
        fc = getattr(inner, "fc", None)
        weight = getattr(fc, "weight", None)
        if weight is None or weight.shape[0] * get_tp_group().world_size != 8192:
            return "the projection is not split over the ranks"
        if inner._fused_kv_weight is None or inner._fused_kv_bias is not None:
            return "the K/V weights"
        if not inner._rope_is_neox or inner._head_dim != 128:
            return "the rotation"
        return None

    def serves(self, rows: int) -> bool:
        return 0 < rows <= self.MAX_ROWS

    def share_output(self, buffer: torch.Tensor) -> None:
        if buffer.shape[1] == 8192 and buffer.dtype == torch.bfloat16:
            self.output = buffer

    def allow_early(self, unit: int) -> None:
        why = None
        if os.environ.get("VLLM_ERGO_CHECK_BESIDE") == "0":
            why = "off"
        elif _CHECK is None:
            why = "no check on the shards"
        elif _TARGET is None or not _TARGET.gather_taps:
            why = "the target does not gather its auxiliary states in the draft's buffer"
        self.split, self.unit = why is None, unit
        logger.info(
            "Ergo tail, check beside the draft's context projection: %s",
            why or f"on, up to {self.EARLY_ROWS} rows",
        )
        if why is None:
            aux = self.fc.new_zeros(self.EARLY_ROWS, self.fc.shape[1])
            for n in range(unit, self.EARLY_ROWS + 1, unit):
                self._project(aux[:n])

    def _project(self, aux: torch.Tensor) -> None:
        self.early = None
        part = self.part[: aux.shape[0]]
        project(aux, self.fc, y=part[:, self.start :][:, : self.fc.shape[0]])

    def project_early(self, batch, aux: torch.Tensor) -> bool:
        n = -(-batch.num_tokens // self.unit) * self.unit
        if not self.split or not 0 < n <= min(self.EARLY_ROWS, aux.shape[0]):
            return False
        self._project(aux[:n])
        self.early = (batch, n)
        return True

    def before_replay(self, batch, aux: torch.Tensor, staged: bool) -> None:
        if not self.split or aux.shape[0] > self.EARLY_ROWS:
            return
        early, self.early = self.early, None
        need = min(batch.num_tokens, aux.shape[0])
        if staged and early is not None and early[0] is batch and early[1] >= need:
            return
        self._project(aux)

    def rows(self, aux: torch.Tensor) -> torch.Tensor:
        self.comm.new_step()
        none, part = self.none[: aux.shape[0]], self.part[: aux.shape[0]]
        recorded = torch.cuda.is_current_stream_capturing()
        if not (recorded and self.split and aux.shape[0] <= self.EARLY_ROWS):
            self._project(aux)
        out, w = None, self.norm
        if self.output is not None and recorded:
            out = self.output[: aux.shape[0]]
        return self.comm(part, none, w, w, w, w, self.eps, next_input=out, plain=True)[1]

    def store(self, rows: torch.Tensor, positions, slots) -> None:
        from .ops import context_gfx1250 as ops

        kv = project(rows, self.kv)
        if slots is None:
            return
        caches = [a.kv_cache for a in self.layers]
        if (why := ops.insert_blocker(caches)) is not None:
            raise RuntimeError(f"Ergo tail, draft context: {why}")
        args = (kv, positions, slots, self.k_norms, self.turn, caches, self.eps)
        ops.insert(*args)


class ErgoGfx1250DSparkModel(Qwen3DSparkModel):
    embed_table = None
    context_matrix = None
    decode_context: DraftContext | None = None
    decode_blocks: DraftBlocks | None = None

    def precompute_and_store_context_kv(
        self, context_states, context_positions, context_slot_mapping=None
    ) -> None:
        context, rows = self.decode_context, context_states.shape[0]
        if context is None or not 0 < rows <= context.STORE_ROWS:
            args = (context_states, context_positions, context_slot_mapping)
            return super().precompute_and_store_context_kv(*args)
        if not context.serves(rows):
            context_states = self._normalize_context_states(context_states)
        slots = shared_slot_mapping(context_slot_mapping)
        context.store(context_states, context_positions[:rows], slots)

    def __call__(self, input_ids=None, positions=None, *args, **kwargs):
        blocks = self.decode_blocks
        given = any(x is not None for x in (*args, *kwargs.values()))
        if blocks is not None and not given and blocks.serves(input_ids):
            from .ops.chiplets_gfx1250 import let_all_chiplets_overlap

            let_all_chiplets_overlap(input_ids.device)
            return blocks(input_ids, positions)
        return super().__call__(input_ids, positions, *args, **kwargs)


class ErgoGfx1250DSparkForCausalLM(Qwen3DSparkForCausalLM):
    """The Qwen3 DSpark draft of an Ergo target with the parts bound after loading."""

    model_cls = ErgoGfx1250DSparkModel

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context, matrix = self.model.decode_context, self.model.context_matrix
        if (
            matrix is not None
            and hidden_states.dim() == 2
            and hidden_states.is_contiguous()
            and matrix.serves(hidden_states)
        ):
            part = matrix(hidden_states.to(torch.bfloat16), self.model.fc.weight)
            return tensor_model_parallel_all_gather(part)
        if (
            context is None
            or hidden_states.dim() != 2
            or not context.serves(hidden_states.shape[0])
            or not hidden_states.is_contiguous()
        ):
            return super().combine_hidden_states(hidden_states)
        return context.rows(hidden_states.to(torch.bfloat16))

    def before_context_replay(self, batch, aux: torch.Tensor, staged: bool) -> None:
        context = self.model.decode_context
        if context is not None and context.serves(aux.shape[0]):
            context.before_replay(batch, aux.to(torch.bfloat16), staged)

    def _prepare_context(self) -> None:
        inner = self.model
        why = DraftContext.refusal(inner)
        logger.info_once("Ergo tail, draft context: %s", why or "on")
        if why is None:
            inner.decode_context = DraftContext(inner, _EXCHANGE)

    def process_weights_after_loading(self) -> None:
        from vllm.config import get_current_vllm_config

        super().process_weights_after_loading()
        inner = self.model
        if "context" in parts() and _EXCHANGE is not None:
            self._prepare_context()
        if os.environ.get("VLLM_ERGO_PREFILL_QKV") != "0" and hasattr(inner, "fc"):
            from .ops.prefill_gemm_gfx1250 import PromptMatrix

            inner.context_matrix, why = PromptMatrix.of(inner.fc.weight.data)
            logger.info_once("Ergo tail, prompts' context matrix: %s", why or "on")
        if (
            _TABLE is not None
            and not getattr(self, "has_own_embed_tokens", False)
            and not inner.has_separate_mask_embedding
            and inner.config.vocab_size == _TABLE.rows * _TABLE.ranks
        ):
            inner.embed_table = _TABLE
            if inner.mask_token_id is not None:
                _TABLE.keep(inner.mask_token_id)
            logger.info_once(
                "Ergo tail, embedding: the draft's mask token (%s) is kept on every GPU",
                inner.mask_token_id,
            )
            if "layers" in parts() and _EXCHANGE is not None:
                inner.decode_blocks = DraftBlocks(inner, _EXCHANGE)
        if self in _DRAFTS or "markov" not in parts():
            return
        config = get_current_vllm_config()
        self.sample_sequential = DraftTail(
            self,
            config.speculative_config.num_speculative_tokens,
            config.scheduler_config.max_num_seqs,
        )
        _DRAFTS.add(self)


def register_drafter() -> None:
    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models.registry import ModelRegistry

    ModelRegistry.register_model("Qwen3DSparkModel", ErgoGfx1250DSparkForCausalLM)
    cached = loader_utils._MODEL_ARCH_BY_HASH
    for key, (cls, _) in list(cached.items()):
        if cls is Qwen3DSparkForCausalLM:
            del cached[key]


def unsupported_reason(sampler, slot: int, params) -> str | None:
    """Why the check on shards cannot serve a request."""
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

    if params.num_logprobs is not None or params.prompt_logprobs is not None:
        return "logprobs"
    if params.structured_outputs is not None:
        return "structured outputs"
    states = sampler.sampling_states
    if states.min_p.np[slot] != 0.0 or states.top_k.np[slot] != states.vocab_size:
        return "min_p or top_k"
    for p in sampler.logits_processors:
        if isinstance(p, LogitBiasState) and (
            p.num_allowed_token_ids.np[slot]
            or p.num_logit_bias.np[slot]
            or p.restore_when_all_masked.np[slot]
            or p.num_stop_token_ids.np[slot]
        ):
            return "logit bias, allowed tokens or a minimum length"
        if isinstance(p, PenaltiesState) and p.use_penalty[slot]:
            return "penalties"
        if isinstance(p, BadWordsState) and p.num_bad_words.np[slot]:
            return "bad words"
    budget = sampler.thinking_budget_state
    if budget.enabled and budget.use_thinking_budget[slot]:
        return "a thinking budget"
    return None


class ShardCheck:
    """Verifies the drafts of a decode step on this rank's shards."""

    def __init__(self, vllm_config, model, sampler, device: torch.device) -> None:
        from vllm.models.ergo.strict_thinking import ErgoStrictThinkingLogitsProcessor
        from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
        from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
        from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

        from .ops import verify_gfx1250 as ops

        self.ops, self.model, self.sampler, self.device = ops, model, sampler, device
        self.plain = np.zeros(sampler.sampling_states.max_num_reqs, dtype=bool)
        self.rates = None
        self.strict = None
        known: tuple[type, ...] = (LogitBiasState, PenaltiesState, BadWordsState)
        self.refusal: str | None = None
        for p in sampler.logits_processors:
            if isinstance(p, ErgoStrictThinkingLogitsProcessor):
                self.strict = p
            elif not isinstance(p, known):
                self.refusal = f"logits processor {type(p).__name__}"
        spec = vllm_config.speculative_config
        if spec.num_speculative_tokens != ops.STEPS:
            self.refusal = f"{spec.num_speculative_tokens} drafted tokens"
        elif spec.rejection_sample_method not in ("standard", "synthetic", "block"):
            self.refusal = f"rejection method {spec.rejection_sample_method}"
        elif spec.fly_window_size or spec.enable_adaptive_verification:
            self.refusal = "FLy or adaptive verification"
        elif (
            sampler.trace_replay_state is not None
            or sampler.return_sampling_mask
            or sampler.compute_nans
            or vllm_config.model_config.masked_token_ids
        ):
            self.refusal = "a sampler option"
        strict = self.strict
        excluded = () if strict is None else strict.excluded_ids.tolist()
        args = (get_tp_group().cpu_group, device, excluded)
        args += (-1 if strict is None else strict.end_id,)
        block = spec.rejection_sample_method == "block"
        self.kernel = (
            ops.ShardVerify(*args, ops.MANY, block) if self.refusal is None else None
        )
        self.half = None
        if self.refusal is None and os.environ.get("VLLM_ERGO_CHECK_BESIDE") != "0":
            global _CHECK
            _CHECK = weakref.proxy(self)
            self.half = ops.ShardVerify(*args, ops.HALF, block)
        self.beside = False
        self.batch = None
        self.counts: tuple[torch.Tensor, torch.Tensor] | None = None
        self.updated: torch.Tensor | None = None
        logger.info("Ergo tail, check on vocabulary shards: %s", self.refusal or "on")
        if self.refusal is None:
            method = spec.rejection_sample_method
            logger.info("Ergo tail, rejection method of the check: %s", method)

    def reason(self, batch) -> str | None:
        tail = draft_tail()
        if self.refusal is not None or tail is None or not tail.serves:
            return self.refusal or "the draft logits are not on the shards"
        if batch.num_draft_tokens == 0 or batch.num_draft_tokens_per_req is None:
            return "no drafts"
        if batch.has_structured_output_reqs:
            return "structured output"
        if not self.plain[batch.idx_mapping_np].all():
            return "a request with other sampling features"
        return None

    def begin(self, batch) -> bool:
        reason = self.reason(batch)
        self.batch = batch if reason is None else None
        if reason is not None:
            logger.info_once("Ergo tail, check: stock path (%s)", reason)
        return reason is None

    def start_context(self, logits: torch.Tensor) -> None:
        batch, context, ops = self.batch, draft_context(), self.ops
        self.beside = (
            self.half is not None
            and context is not None
            and logits.shape[0] <= ops.HALF.rows
            and len(batch.idx_mapping_np) <= ops.HALF.reqs
            and context.project_early(batch, _TARGET.aux_buffer)
        )
        if self.beside:
            logger.info_once("Ergo tail, check: beside the context projection serves")

    def __call__(self, logits: torch.Tensor):
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        batch, self.batch = self.batch, None
        beside, self.beside = self.beside, False
        ops, sampler = self.ops, self.sampler
        states, reqs = sampler.sampling_states, sampler.req_states
        slot = batch.idx_mapping_np
        n = len(slot)
        lengths = np.diff(batch.query_start_loc_np[: n + 1])
        table = ops.describe(
            slot=slot,
            rows=np.diff(batch.cu_num_logits_np),
            start=batch.query_start_loc_np[:n],
            len=lengths,
            prompt=reqs.prompt_len.np[slot],
            prefill=reqs.prefill_len.np[slot],
            temp=states.temperature.np[slot],
            draft_temp=states.draft_temperature.np[slot],
            top_p=states.top_p.np[slot],
            seed=states.seeds.np[slot],
        )
        strict = self.strict
        state = dict(
            ids=batch.input_ids,
            pos=batch.positions,
            scanned=None if strict is None else strict.scanned,
            closed=None if strict is None else strict.closed,
            total=reqs.total_len.gpu,
            computed=reqs.num_computed_tokens.gpu,
            all_ids=reqs.all_token_ids.gpu,
            bins=sampler.penalties_state.output_bin_counts,
            last=reqs.last_sampled_tokens,
            drafts=reqs.draft_tokens,
            rates=self.rates,
        )
        out = torch.empty(n, ops.STEPS + 1, dtype=torch.int64, device=self.device)
        half = torch.empty(2, n, dtype=torch.int32, device=self.device)
        full = torch.empty(2, n, dtype=torch.int64, device=self.device)
        cache = draft_tail().cache
        row = 0
        kernel = self.half if beside else self.kernel
        for start in range(0, n, kernel.max_reqs):
            part = slice(start, start + kernel.max_reqs)
            chunk = table[part].copy()
            rows = int(chunk["rows"].sum())
            chunk["row"] -= row
            kernel(
                logits[row : row + rows],
                cache,
                chunk,
                state,
                out[part],
                (half[0, part], half[1, part], full[0, part], full[1, part]),
                beside=beside,
            )
            row += rows
        self.updated, self.counts = out, (full[0], full[1])
        return SamplerOutput(
            sampled_token_ids=out,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=half[0],
            num_rejected=half[1],
        )


def model_state_cls(base: type) -> type:
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    class ShardSampler(Sampler):
        def __init__(self, inner: Sampler, check: ShardCheck) -> None:
            self.__dict__ = inner.__dict__
            self.shard_check = check

        def add_request(self, req_idx, sampling_params) -> None:
            super().add_request(req_idx, sampling_params)
            reason = unsupported_reason(self, req_idx, sampling_params)
            self.shard_check.plain[req_idx] = reason is None
            if reason is not None:
                logger.info_once("Ergo tail, check: a request with %s", reason)

    class ShardRejectionSampler(RejectionSampler):
        shard_check: ShardCheck | None = None

        def __call__(self, logits, input_batch, draft_logits=None, num_drafts=None):
            check = self.shard_check
            if check is not None and check.batch is input_batch:
                return check(logits)
            tail = draft_tail()
            if tail is not None and draft_logits is not None:
                tail.gather(draft_logits.values, input_batch.idx_mapping)
            return super().__call__(logits, input_batch, draft_logits, num_drafts)

    class ErgoTailModelState(base):
        shard_check: ShardCheck | None = None
        moves = None
        dealing: DealingCheck | None = None

        def __init__(self, vllm_config, model, encoder_cache, device) -> None:
            super().__init__(vllm_config, model, encoder_cache, device)
            tp = get_tp_group()
            args = (vllm_config, model.model, tp.rank_in_group, tp.cpu_group)
            self.moves = model.model.moves = moves.prepare(*args)
            if (tally := model.model.dealt) is not None:
                self.dealing = DealingCheck(tally, "Ergo", model.model.dealt_by)

        def preprocess_state(self, input_batch, *args) -> None:
            super().preprocess_state(input_batch, *args)
            if self.moves is not None:
                self.moves.step(input_batch.num_tokens)
            if self.dealing is not None:
                self.dealing.before()

        def custom_sampler(self, sampler):
            spec = self.vllm_config.speculative_config
            rejection = ShardRejectionSampler(sampler, spec, self.device)
            if {"markov", "verify"} <= parts():
                check = ShardCheck(self.vllm_config, self.model, sampler, self.device)
                check.rates = rejection.synthetic_conditional_rates
                sampler = ShardSampler(sampler, check)
                self.shard_check = rejection.shard_check = check
            return sampler, rejection

        def select_sample_hidden_states(self, hidden_states, input_batch):
            check = self.shard_check
            if check is not None:
                check.updated = check.counts = None
                check.beside = False
                if (context := draft_context()) is not None:
                    context.early = None
                check.begin(input_batch)
                if input_batch.logits_indices.shape[0] == input_batch.num_tokens:
                    return hidden_states[: input_batch.num_tokens]
            return super().select_sample_hidden_states(hidden_states, input_batch)

        def compute_sample_logits(self, hidden_states):
            check = self.shard_check
            if check is not None and check.batch is not None:
                logits = self.model.compute_logits_local(hidden_states)
                check.start_context(logits)
                return logits
            return super().compute_sample_logits(hidden_states)

        def full_graph_returns_outputs(self) -> bool:
            shared = _TARGET is not None and _TARGET.aux_buffer is not None
            return shared or super().full_graph_returns_outputs()

        def take_draft_counts(self, input_batch):
            check = self.shard_check
            return None if check is None else check.counts

        def post_update_done(self, sampled_tokens) -> bool:
            check = self.shard_check
            return check is not None and check.updated is sampled_tokens

    return ErgoTailModelState
