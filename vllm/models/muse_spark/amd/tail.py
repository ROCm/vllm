# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Part of a decode step outside the target's layers, on vocabulary shards, for four ranks and a
DFlash2 draft: context, draft layers, candidate walk and check of drafts."""

import collections
import os
import weakref
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3_dflash import shared_slot_mapping
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
)
from vllm.models.ergo.amd.tail import DraftBlock as ErgoDraftBlock
from vllm.models.ergo.amd.tail import rotation

from .stages import ATTENTION, FEED_FORWARD, cleared_tags, overlap_start

logger = init_logger(__name__)

PARTS = ("walk", "check", "blocks", "context")
PROMPT_CONTEXT = os.environ.get("VLLM_MUSE_PROMPT_CONTEXT") != "0"


EARLY_DRAFT = os.environ.get("VLLM_MUSE_DRAFT_EARLY") != "0"


def parts() -> set[str]:
    if os.environ.get("VLLM_MUSE_TAIL") == "0":
        return set()
    names = os.environ.get("VLLM_MUSE_TAIL_PARTS")
    return set(PARTS) if names is None else set(filter(None, names.split(",")))


def refusal(vllm_config) -> str | None:
    """Why no part can serve this configuration, or None."""
    from vllm.platforms.rocm import on_gfx1250

    from .ops.best_tokens_gfx1250 import SHARD, WORLD
    from .ops.verify_topk_gfx1250 import STEPS

    spec, par = vllm_config.speculative_config, vllm_config.parallel_config
    if not parts():
        return "switched off"
    if not on_gfx1250() or get_tp_group().world_size != WORLD:
        return "not four ranks on gfx1250"
    if spec is None or spec.method != "dflash":
        return "no DFlash2 draft"
    if spec.draft_model_config.hf_config.dflash_config.get("selector_top_k") is None:
        return "no DFlash2 draft"
    if spec.num_speculative_tokens != STEPS:
        return f"{spec.num_speculative_tokens} drafted tokens"
    if spec.draft_sample_method != "probabilistic":
        return "drafts that are not sampled"
    if spec.enable_adaptive_verification or spec.fly_window_size:
        return "adaptive verification or FLy"
    if par.pipeline_parallel_size != 1 or par.data_parallel_size != 1:
        return "pipeline or data parallelism"
    if par.enable_batch_sharded_sampling or par.enable_eplb:
        return "batch-sharded sampling or expert balancing"
    if vllm_config.watermark_config is not None or vllm_config.lora_config is not None:
        return "watermarks or LoRA"
    model = vllm_config.model_config
    if model.head_dtype != torch.bfloat16 or model.use_fp64_gumbel:
        return "the head's type or fp64 noise"
    if model.get_vocab_size() != SHARD * WORLD:
        return f"a vocabulary of {model.get_vocab_size()}"
    return None


_COMPUTE, _STREAM, _MOVER = "compute_bound", "bandwidth_bound", "data mover"
_TORCH = "torch"
_TILES: dict[tuple[int, int], tuple] = {
    (50512, 8192): (
        (16, _STREAM, (16, 128, 128, 3, 2)),
        (32, _STREAM, (32, 256, 128, 3, 4)),
        (64, _STREAM, (64, 256, 128, 3, 4)),
        (128, _MOVER, (128, 256, 128, 3, 2, 2)),
        (192, _MOVER, (192, 256, 128, 2, 2, 4)),
        (256, _MOVER, (256, 256, 128, 2, 2, 4)),
        (384, _MOVER, (192, 256, 128, 2, 2, 4)),
        (512, _MOVER, (256, 256, 128, 2, 2, 4)),
    ),
    (14336, 8192): (
        (8, _STREAM, (16, 64, 256, 3, 2)),
        (64, _STREAM, (64, 64, 256, 3, 4)),
        (128, _STREAM, (128, 64, 128, 3, 4)),
        (256, _STREAM, (128, 128, 128, 3, 4)),
        (384, _MOVER, (192, 128, 128, 3, 2, 2)),
        (512, _MOVER, (256, 128, 128, 3, 2, 2)),
    ),
    (8192, 7168): (
        (128, None, ()),
        (256, _STREAM, (128, 64, 128, 3, 4)),
        (512, _STREAM, (128, 128, 128, 3, 4)),
    ),
    (2048, 8192): (
        (128, None, ()),
        (256, _STREAM, (32, 64, 512, 3, 4)),
        (512, _STREAM, (64, 64, 256, 4, 4)),
    ),
    (2560, 8192): (
        (128, None, ()),
        (192, _COMPUTE, (32, 64, 256, 5, 2, 1)),
        (320, _STREAM, (64, 64, 256, 4, 4)),
        (512, _COMPUTE, (64, 128, 128, 6, 4)),
        (1024, _MOVER, (192, 128, 128, 3, 2, 2, 2)),
        (3072, _MOVER, (256, 128, 128, 3, 2, 2)),
        (4096, _MOVER, (192, 256, 128, 2, 2, 2)),
        (6144, _MOVER, (256, 128, 128, 3, 2, 2)),
        (8192, _MOVER, (192, 256, 128, 2, 2, 2)),
    ),
    (2048, 40960): (
        (512, None, ()),
        (2048, _MOVER, (128, 256, 128, 3, 2, 2, 4)),
        (3072, _MOVER, (192, 256, 128, 2, 2, 2, 2)),
        (4096, _MOVER, (256, 128, 128, 3, 2, 2, 4)),
        (6144, _TORCH, ()),
        (8192, _MOVER, (256, 256, 128, 2, 4, 2)),
    ),
    (8192, 2048): (
        (128, None, ()),
        (256, _STREAM, (64, 128, 256, 3, 4)),
        (512, _COMPUTE, (128, 128, 128, 4, 4)),
    ),
}


def product(x: torch.Tensor, weight: torch.Tensor, y=None) -> torch.Tensor:
    """`x @ weight.T` in BF16."""
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    shape, rows = (weight.shape[0], weight.shape[1]), x.shape[0]
    tiles = _TILES.get(shape, ())
    kind, tile = next(((k, t) for last, k, t in tiles if rows <= last), (None, ()))
    if kind is None:
        from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

        m, (n, k) = rows, shape
        config, _ = get_gemm_config("GEMM-A16W16", m, n, k, backend="gluon")
        if config.get("kernel_type") == "compute_bound":
            config = dict(config, REGISTER_STORE=2)
        return gemm_a16w16(x, weight, y=y, config=dict(config))
    if kind == _TORCH:
        assert y is None
        return torch.nn.functional.linear(x, weight)
    if kind == _MOVER:
        from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm

        names = ("block_m", "block_n", "block_k", "stages", "m_waves", "n_waves", "split_k")
        options = dict(zip(names, tile))
        return gemm_a16w16_tdm(x, weight.t(), y, interleave=True, **options)
    names = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS", "num_warps", "waves_per_eu")
    config = {"waves_per_eu": 0, "REGISTER_STORE": 2 if kind == _COMPUTE else 0}
    config.update(zip(names, tile))
    return gemm_a16w16(x, weight, y=y, config=config, kernel_type=kind)


def head_rows(head: torch.nn.Module, rows: torch.Tensor) -> torch.Tensor:
    """This rank's logits [rows, shard] in BF16, before scale and cap."""
    return product(rows.to(torch.bfloat16), head.weight)


def tile_rows(head: torch.nn.Module, rows: int) -> int:
    """The most rows that the output layer takes with the tile that it has for `rows`."""
    tiles = _TILES[(head.weight.shape[0], head.weight.shape[1])]
    return next((last for last, *_ in tiles if rows <= last), rows)


class DraftWalk:
    """The draft's choice of tokens, and what they were drawn from, by request slot."""

    def __init__(self, model: "MuseDFlash2ForCausalLM", slots: int) -> None:
        from .ops.select_walk_gfx1250 import SelectWalk
        from .ops.verify_topk_gfx1250 import CANDIDATES, STEPS

        selector = model.model.candidate_selector
        self.model = weakref.proxy(model)
        self.project = selector.hidden_projection.weight.data
        device = self.project.device
        logits = model.candidate_logits_processor
        self.walk = SelectWalk(
            selector.predecessor_codebook.data,
            selector.successor_codebook.data,
            get_tp_group().cpu_group,
            device,
            logits.scale,
            logits.soft_cap,
        )
        shape = (slots, STEPS, CANDIDATES)
        self.candidates = torch.zeros(shape, dtype=torch.int32, device=device)
        self.scores = torch.zeros(shape, dtype=torch.float32, device=device)
        self.serves: bool | None = None
        self.whole = os.environ.get("VLLM_MUSE_WALK_WHOLE") != "0"
        self.store = _STORE
        size = (slots * (STEPS + 1), self.project.shape[0])
        self.hidden = torch.zeros(size, dtype=torch.bfloat16, device=device)
        self.check_tiles(slots * STEPS)

    def check_tiles(self, most: int) -> None:
        from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

        for rows in (2**i for i in range((most - 1).bit_length() + 1)):
            config, _ = get_gemm_config("GEMM-A16W16", rows, *self.project.shape, backend="gluon")
            if config.get("NUM_KSPLIT", 1) > 1:
                raise ValueError(f"split sums in the tile of the draft's selector, {rows} rows")

    @staticmethod
    def refusal(model: "MuseDFlash2ForCausalLM") -> str | None:
        from .ops.best_tokens_gfx1250 import SHARD, WORLD
        from .ops.select_walk_gfx1250 import RANK
        from .ops.verify_topk_gfx1250 import CANDIDATES

        selector, head = model.model.candidate_selector, model.lm_head
        tables = (selector.predecessor_codebook, selector.successor_codebook)
        if any(x.shape != (SHARD * WORLD, RANK) for x in tables):
            return "the pair tables"
        if any(x.dtype != torch.bfloat16 for x in (*tables, head.weight)):
            return "weights that are not BF16"
        if head.weight.shape != (SHARD, 8192) or selector.top_k != CANDIDATES:
            return "the head or the number of candidates"
        if model.candidate_logits_processor.soft_cap is None:
            return "logits without a cap"
        return None

    def spec_refusal(self, spec) -> str | None:
        cache = spec.draft_logits
        if cache is None or cache.row_mapping is not None:
            return "no replicated draft-logits cache"
        if spec.draft_watermarker is not None or spec.use_fp64_gumbel:
            return "watermarks or fp64 noise"
        if spec.shared_head_dtype is not None or spec.sample_from_anchor:
            return "the head's type or the anchor-first layout"
        if spec.max_num_reqs > len(self.candidates):
            return "more request slots than expected"
        return None

    def __call__(self, spec, num_reqs: int, rows: torch.Tensor) -> bool:
        from .ops.verify_topk_gfx1250 import MAX_REQS, STEPS

        if self.serves is None:
            why = self.spec_refusal(spec)
            self.serves = why is None
            logger.info("Muse tail, walk: %s", why or "on")
        if not self.serves:
            return False
        logger.info_once("Muse tail serves: the draft's walk on vocabulary shards")
        n, stride = num_reqs * STEPS, spec.num_query_per_req
        drafted = rows.shape[0]
        whole = self.whole and stride == STEPS + 1 and rows.shape[0] == num_reqs * stride
        hidden = self.beside(rows) if whole else None
        if hidden is None or tile_rows(self.model.lm_head, n) < rows.shape[0]:
            rows = rows[spec.sample_indices[:n]]
        if hidden is None:
            hidden = product(rows, self.project)
        logits = head_rows(self.model.lm_head, rows)
        per = [x.shape[0] // num_reqs for x in (logits, hidden)]
        for at in range(0, num_reqs, MAX_REQS):
            end = min(at + MAX_REQS, num_reqs)
            part = slice(at * STEPS, end * STEPS)
            self.walk(
                logits[at * per[0] : end * per[0]],
                hidden[at * per[1] : end * per[1]],
                spec.input_buffers.input_ids[at * stride : end * stride],
                stride,
                spec.sample_idx_mapping[part],
                spec.sample_pos[part],
                spec.temperature,
                spec.seeds,
                self.candidates,
                self.scores,
                spec.draft_tokens[at:end],
                store=self.store,
                clears=self.for_the_next(drafted) if end == num_reqs and self.clears() else (),
            )
        return True

    def for_the_next(self, rows: int) -> tuple[tuple[torch.Tensor, int], ...]:
        blocks = self.model.model.decode_blocks
        products = None if blocks is None else blocks.products
        marks = () if products is None else products.used(rows)
        return *((x, 0) for x in cleared_tags()), *((x, -1) for x in marks)

    def clears(self) -> bool:
        return bool(self.serves) and EARLY_DRAFT

    def beside(self, rows: torch.Tensor) -> torch.Tensor | None:
        from vllm.models.ergo.amd.ops import gemm_gfx1250 as own

        blocks = self.model.model.decode_blocks
        gate = (0, 0) if blocks is None else blocks.comm.gate(rows)
        if not own.serves(rows, self.project) or not gate[0]:
            why = "no tags of the last exchange" if not gate[0] else f"{rows.shape[0]} rows"
            logger.info_once("Muse tail, the draft's projection: behind the layers (%s)", why)
            return None
        logger.info_once("Muse tail serves: the draft's projection beside the last exchange")
        blocks.comm.keep(rows)
        tags = blocks.comm.gate_tags()
        hidden = self.hidden[: rows.shape[0]]
        return own.gemm(rows, self.project, hidden, gate=(tags, gate[1], None))

    def gather(self, values: torch.Tensor, slots: torch.Tensor) -> None:
        if self.serves:
            rows = torch.full_like(values[slots], -torch.inf)
            rows.scatter_(2, self.candidates[slots].long(), self.scores[slots])
            values[slots] = rows


_WALK: DraftWalk | None = None


class DraftBlock(ErgoDraftBlock):
    """One layer of the draft."""

    def __init__(self, layer, turn: torch.Tensor) -> None:
        from vllm.models.ergo.amd.ops import draft_attention_gfx1250 as kernel

        a, m = layer.self_attn, layer.mlp
        self.attn, self.turn = a, turn
        self.wqkv, self.wo = a.qkv_proj.weight, a.o_proj.weight
        self.gate_up, self.down = m.gate_up_proj.weight, m.down_proj.weight
        self.norm_in = layer.input_layernorm.weight.data.float()
        self.norm_post = layer.post_attention_layernorm.weight.data.float()
        self.q_norm = a.q_norm.weight.data.float()
        self.k_norm = a.k_norm.weight.data.float()
        self.eps = layer.input_layernorm.variance_epsilon
        self.convs = [
            (c.kernel_projection.weight, *c.base_kernel.data.float())
            for c in (layer.attention_conv, layer.mlp_conv)
        ]
        bound = kernel.score_bound(self.q_norm, self.k_norm, a.attn.impl.scale)
        self.fused_attention = bound <= kernel.MAX_SCORE
        if self.fused_attention:
            kernel.prepare(self.norm_in.device)

    def refusal(self) -> str | None:
        a = self.attn
        weights = (self.wqkv, self.wo, self.gate_up, self.down)
        if any(w.dtype != torch.bfloat16 for w in (*weights, *(c[0] for c in self.convs))):
            return "weights that are not BF16"
        if a.qkv_proj.bias is not None or a.v_scale is not None:
            return "a bias or a scale of V"
        if a.attention_sink_bias is not None or not self.fused_attention:
            return "the attention's scores or sink"
        return None

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = product(x, self.gate_up)
        gated = x.new_empty(x.shape[0], gate_up.shape[1] // 2)
        torch.ops._C.silu_and_mul(gated, gate_up)
        return product(gated, self.down)


JOINT_ROWS = range(129, 385)


class DraftBlocks:
    """The draft's layers on decode steps."""

    def __init__(self, inner: "MuseDFlash2Model", table: torch.Tensor) -> None:
        from .ops.draft_exchange_gfx1250 import DraftExchange, EmbeddingRows
        from .ops.draft_half_gfx1250 import FeedForwardHalf

        tp, turn = get_tp_group(), rotation(inner)
        self.comm = DraftExchange(tp.rank_in_group, tp.cpu_group, table.device)
        self.embed = EmbeddingRows(table, inner.mask_token_id, tp.cpu_group)
        self.blocks = [DraftBlock(layer, turn) for layer in inner.layers]
        last = inner.norm.weight.data.float()
        self.next_norms = [*(b.norm_in for b in self.blocks[1:]), last]
        self.half: FeedForwardHalf | None = None
        weights = ((b.convs[1][0], b.gate_up, b.down) for b in self.blocks)
        if os.environ.get("VLLM_MUSE_DRAFT_HALF") != "0":
            if all(FeedForwardHalf.takes(*w) for w in weights):
                self.half = FeedForwardHalf(self.comm, table.device)
                self.half.one = self._one_launch(tp.cpu_group, table.device)
        self.products = self._products(table.device)
        self.wide = self._wide(table.device)
        self.tiles = self._tiles(table.device)
        self.joint = self._joint()

    def _joint(self):
        from .ops.draft_attention_chain_gfx1250 import DraftAttentionChain

        off = os.environ.get("VLLM_MUSE_DRAFT_JOINT") == "0"
        on = isinstance(self.products, DraftAttentionChain) and not off
        logger.info("Muse tail, draft coefficients beside the exchange above 128 rows: %s", "on" if on else "off")
        return self.products if on else None

    def _tiles(self, device: torch.device):
        from .ops.draft_tile_gfx1250 import TileProducts

        why = next(filter(None, (TileProducts.refusal(b.gate_up, b.down) for b in self.blocks)), None)
        logger.info("Muse tail, draft feed-forward for 129 to 256 rows: %s", why or "on")
        return TileProducts(device) if why is None else None

    def _one_launch(self, cpu_group, device: torch.device):
        from .ops.draft_half_one_gfx1250 import GROUPS, OneLaunch

        why = "off" if os.environ.get("VLLM_MUSE_DRAFT_ONE_LAUNCH") == "0" else None
        units = torch.tensor(torch.cuda.get_device_properties(device).multi_processor_count)
        dist.all_reduce(units, dist.ReduceOp.MIN, group=cpu_group)
        if int(units) < GROUPS:
            why = why or f"{int(units)} compute units"
        logger.info("Muse tail, gate, value and down in one launch to 64 rows: %s", why or "on")
        return OneLaunch(self.comm, device) if why is None else None

    def _wide(self, device: torch.device):
        from .ops.draft_wide_gfx1250 import WideProducts

        why = None
        if os.environ.get("VLLM_MUSE_DRAFT_WIDE") == "0":
            why = "off"
        for b in self.blocks:
            matrices = [("coefs", c[0]) for c in b.convs]
            matrices += [("qkv", b.wqkv), ("gated", b.gate_up), ("down", b.down)]
            if not all(WideProducts.takes(*m) for m in matrices):
                why = why or "the weights"
        logger.info("Muse tail, draft matrices for 65 to 128 rows: %s", why or "on")
        return WideProducts(device) if why is None else None

    def _products(self, device: torch.device):
        from .ops.draft_attention_chain_gfx1250 import DraftAttentionChain
        from .ops.draft_products_gfx1250 import DraftProducts

        why = None
        if os.environ.get("VLLM_MUSE_DRAFT_CHAIN") == "0" or self.half is None:
            why = "off"
        elif not all(DraftProducts.takes(b.wqkv, b.wo) for b in self.blocks):
            why = "the weights"
        elif any(b.convs[0][0].shape != b.convs[1][0].shape for b in self.blocks):
            why = "the convolutions"
        logger.info("Muse tail, draft attention as a chain: %s", why or "on")
        if why is not None:
            return None
        if os.environ.get("VLLM_MUSE_DRAFT_ATTENTION_MANY") == "0":
            return DraftProducts(self.comm, device)
        return DraftAttentionChain(self.comm, device)

    def _chain_args(self, x: torch.Tensor, positions: torch.Tensor) -> list | None:
        if self.products is None or x.shape[0] > self.products.MAX_ROWS:
            return None
        args = [b.kernel_args(x.shape[0], positions) for b in self.blocks]
        if any(a is None or not self.products.takes_requests(len(a[2])) for a in args):
            return None
        logger.info_once("Muse tail serves: the draft's attention as a chain")
        if x.shape[0] > 32:
            logger.info_once("Muse tail serves: the draft's attention as a chain above 32 rows")
        return args

    def _attention_half(self, block, args, x, residual, first):
        products, rows = self.products, x.shape[0]
        front = (0, 0) if first else self.comm.gate(x)
        emptied = self.comm.emptied() if front[0] and self.half.serves(rows) else front
        project, before, behind = block.convs[0]
        enter = self.half.enter if self.half.serves(rows) else products.enter
        x, coefs, gate = enter(x, project, before, barrier=first)
        products.qkv(x, block.wqkv, gate)
        products.attention(*args, before=front)
        seq_lens, starts = args[2], args[3]
        products.output(block.wo, behind, coefs, starts[seq_lens.shape[0] :], emptied)
        return self.comm.receive(residual, block.norm_post, block.eps, edge=0)

    @staticmethod
    def refusal(inner: "MuseDFlash2Model", table: torch.Tensor) -> str | None:
        from .ops.best_tokens_gfx1250 import SHARD
        from .ops.draft_exchange_gfx1250 import BLOCK, CHANNELS, H, TAPS

        conv = inner.layers[0].attention_conv
        if (conv.taps, conv.group_size, conv.block_size) != (TAPS, CHANNELS, BLOCK):
            return "the convolutions"
        if table.dtype != torch.bfloat16 or table.shape != (SHARD, H):
            return "the embedding table"
        if inner.input_embedding_scale != 1.0 or inner.has_separate_mask_embedding:
            return "scaled embeddings or a mask row of its own"
        if inner.mask_token_id is None or not inner._rope_is_neox:
            return "no mask token, or the rotation"
        turn = torch.empty(0)
        whys = (DraftBlock(layer, turn).refusal() for layer in inner.layers)
        return next(filter(None, whys), None)

    def serves(self, input_ids: torch.Tensor | None) -> bool:
        from .ops.draft_exchange_gfx1250 import BLOCK, MAX_ROWS

        rows = 0 if input_ids is None else input_ids.shape[0]
        return 0 < rows <= MAX_ROWS and rows % BLOCK == 0

    def __call__(self, input_ids: torch.Tensor, positions: torch.Tensor):
        logger.info_once("Muse tail serves: the draft's layers")
        comm, eps = self.comm, self.blocks[0].eps
        beside = comm.begun()
        chain = self._chain_args(input_ids, positions)
        early = chain is not None and not beside and _WALK is not None and _WALK.clears()
        clears: tuple[torch.Tensor, ...] = ()
        if not beside:
            comm.new_step()
            clears = () if early else cleared_tags()
            overlap_start(input_ids.device)
        more: dict[str, Any] = {}
        if early:
            self.products.begin(input_ids.shape[0], full=True)
            more = dict(comm=comm)
        embed_args = (input_ids, self.blocks[0].norm_in, eps, beside, clears)
        residual, x = self.embed(*embed_args, **more)
        half = self.half
        if half is not None and not half.serves(x.shape[0]):
            half = None
        if half is not None:
            logger.info_once("Muse tail serves: the draft's feed-forward as a chain")
        if chain is not None and not early:
            self.products.begin(x.shape[0])
        wide = self.wide if self.wide is not None and x.shape[0] in self.wide.ROWS else None
        if wide is not None:
            logger.info_once("Muse tail serves: the draft's matrices for 65 to 128 rows")
        matrix = wide or (lambda form, x, w: product(x, w))
        inner = wide
        if self.tiles is not None and self.tiles.serves(x.shape[0]):
            logger.info_once("Muse tail serves: the draft's feed-forward for 129 to 256 rows")
            inner = self.tiles
        joint = self.joint if x.shape[0] in JOINT_ROWS else None
        if joint is not None:
            logger.info_once("Muse tail serves: the draft's coefficients beside the exchange")

        def enter(x, project, before, first=False):
            if joint is not None:
                return joint.enter_wide(x, project, before, barrier=first)
            coefs = matrix("coefs", x, project)
            return comm.convolve(x, coefs, before), coefs

        for i, (block, next_norm) in enumerate(zip(self.blocks, self.next_norms)):
            if chain is not None:
                first = i == 0 and not early
                residual, x = self._attention_half(block, chain[i], x, residual, first)
            else:
                project, before, behind = block.convs[0]
                h, coefs = enter(x, project, before, i == 0)
                qkv = matrix("qkv", h, block.wqkv)
                h = product(block.attention(qkv, positions), block.wo)
                args = (h, coefs, behind, residual, block.norm_post, eps)
                residual, x = comm.add_norm(*args, edge=0)
            project, before, behind = block.convs[1]
            if half is not None:
                weights = (project, before, behind, block.gate_up, block.down)
                half(x, *weights, chained=chain is not None)
                residual, x = comm.receive(residual, next_norm, eps, edge=1)
                continue
            products = self.products
            if wide is not None and products is not None and x.shape[0] <= products.MAX_ROWS:
                h, coefs, _ = products.enter(
                    x, project, before, barrier=False, matrix=True
                )
            else:
                h, coefs = enter(x, project, before)
            if inner is None:
                h = block.mlp(h)
            else:
                h = inner("down", inner("gated", h, block.gate_up), block.down)
            args = (h, coefs, behind, residual, next_norm, eps)
            residual, x = comm.add_norm(*args, edge=1)
        return x


class DraftContext:
    """The draft's K/V of the target's rows on decode steps."""

    def __init__(self, inner: "MuseDFlash2Model", comm, wide=None) -> None:
        from vllm.models.ergo.amd.ops import context_gfx1250

        from .ops.draft_exchange_gfx1250 import H, MAX_ROWS

        self.comm = comm
        self.fc = inner.fc.weight.data
        device = self.fc.device
        context_gfx1250.prepare(device)
        self.kv = inner._fused_kv_weight
        self.start = get_tp_group().rank_in_group * self.fc.shape[0]
        self.norm = inner.hidden_norm.weight.data.float()
        self.k_norms = inner._k_norm_weights.float()
        self.part = torch.zeros(MAX_ROWS, H, dtype=torch.bfloat16, device=device)
        self.none = torch.zeros(MAX_ROWS, H, dtype=torch.float32, device=device)
        self.still = torch.zeros(2, H, dtype=torch.float32, device=device)
        self.still[0] = 1.0
        self.layers = inner._attn_layers
        self.eps = inner._rms_norm_eps
        self.turn = rotation(inner)
        self.chain = self._chain(inner, device, wide)
        self.many = self._many()
        self.most = 0 if self.chain is None else (self.many or self.chain).max_rows
        self.states: torch.Tensor | None = None
        self.theirs: torch.Tensor | None = None

    def warm_up_prompts(self) -> None:
        from vllm.config import get_current_vllm_config

        most = get_current_vllm_config().scheduler_config.max_num_batched_tokens
        for weight in (self.fc, self.kv) if PROMPT_CONTEXT else ():
            tiles = [last for last, *_ in _TILES.get(tuple(weight.shape), ()) if last > self.part.shape[0]]
            for rows in {min(last, most) - less for last in tiles for less in (0, 1)}:
                x = torch.zeros((rows, weight.shape[1]), dtype=torch.bfloat16, device=weight.device)
                product(x, weight)

    def _chain(self, inner: "MuseDFlash2Model", device: torch.device, wide):
        from .ops.draft_context_gfx1250 import ContextChain

        why = None
        if os.environ.get("VLLM_MUSE_DRAFT_CONTEXT") == "0":
            why = "off"
        elif not ContextChain.takes(self.fc, self.kv, len(self.layers)):
            why = "the weights"
        logger.info("Muse tail, draft context as a chain: %s", why or "on")
        if why is not None:
            return None
        if wide is not None and not (wide.takes("context", self.fc) and wide.takes("qkv", self.kv)):
            wide = None
        return ContextChain(self.comm, device, wide)

    def _many(self):
        from .ops.draft_context_gfx1250 import ContextByState

        if self.chain is None or self.chain.wide is None:
            return None
        if os.environ.get("VLLM_MUSE_DRAFT_CONTEXT_MANY") == "0":
            logger.info("Muse tail, draft context above 128 rows: off")
            return None
        return ContextByState(self.chain, self.fc, get_tp_group().cpu_group)

    @staticmethod
    def refusal(inner: "MuseDFlash2Model") -> str | None:
        from .ops.draft_exchange_gfx1250 import H, WORLD

        weight = getattr(getattr(inner, "fc", None), "weight", None)
        if weight is None or weight.shape[0] * WORLD != H:
            return "the projection is not split over the ranks"
        if inner._fused_kv_weight is None or inner._fused_kv_bias is not None:
            return "the K/V weights"
        if not inner._rope_is_neox or inner._head_dim != 128:
            return "the rotation"
        return None

    def serves(self, rows: int) -> bool:
        from vllm.models.ergo.amd.ops import context_gfx1250 as ops

        from .ops.draft_exchange_gfx1250 import BLOCK

        caches = [getattr(a, "kv_cache", None) for a in self.layers]
        if all(c is not None and c.numel() for c in caches):
            if (why := ops.insert_blocker(caches)) is not None:
                logger.info_once("Muse tail, draft context: stock (%s)", why)
                return False
        return 0 < rows <= self.part.shape[0] and rows % BLOCK == 0

    def rows(self, aux: torch.Tensor) -> torch.Tensor:
        n = aux.shape[0]
        self.states = None
        if n <= self.most:
            self.states = aux
            known = self.theirs is not None and self.theirs.shape[0] >= n
            known = known and torch.cuda.is_current_stream_capturing()
            return (self.theirs if known else self.part)[:n]
        self.comm.new_step()
        part = self.part[:n]
        product(aux, self.fc, y=part[:, self.start :][:, : self.fc.shape[0]])
        coefs = self.none.view(torch.bfloat16)[:n, :2048].contiguous()
        args = (part, coefs, self.still, self.none[:n], self.norm, self.eps)
        return self.comm.add_norm(*args, edge=0)[1]

    def store(self, rows: torch.Tensor, positions, slots) -> None:
        from vllm.models.ergo.amd.ops import context_gfx1250 as ops

        states, self.states = self.states, None
        if states is not None:
            assert states.shape[0] == rows.shape[0]
            buffer = rows.untyped_storage()
            if self.theirs is None or buffer.data_ptr() != self.theirs.data_ptr():
                width = rows.shape[1]
                held = buffer.nbytes() // (rows.element_size() * width)
                size = (min(held, self.most), width)
                self.theirs = rows.new_empty(0).set_(buffer, 0, size)
            ahead = _AHEAD is not None and _AHEAD.took_over(states.shape[0])
            if slots is None or ahead:
                self.comm.stock_context()
                return
            logger.info_once("Muse tail serves: the draft's context as a chain")
            self.launch(states, positions, slots)
            return
        kv = product(rows, self.kv)
        if slots is None:
            return
        caches = [a.kv_cache for a in self.layers]
        logger.info_once("Muse tail serves: the draft's context")
        args = (kv, positions, slots, self.k_norms, self.turn, caches, self.eps)
        ops.insert(*args)

    def insert(self, rows: torch.Tensor, positions, slots) -> None:
        from vllm.models.ergo.amd.ops import context_gfx1250 as ops

        caches = [a.kv_cache for a in self.layers]
        kv = product(rows, self.kv)
        ops.insert(kv, positions, slots, self.k_norms, self.turn, caches, self.eps)

    def serves_prompt(self, rows: int) -> bool:
        from vllm.models.ergo.amd.ops import context_gfx1250 as ops

        if rows <= self.part.shape[0] or not PROMPT_CONTEXT:
            return False
        caches = [getattr(a, "kv_cache", None) for a in self.layers]
        return all(c is not None and c.numel() for c in caches) and ops.insert_blocker(caches) is None

    def launch(self, states, positions, slots, recorded: bool | None = None) -> None:
        self.comm.begin()
        caches = [a.kv_cache for a in self.layers]
        if states.shape[0] > self.chain.max_rows:
            logger.info_once("Muse tail serves: the draft's context above 128 rows")
            weights = (self.kv, self.norm, self.k_norms, self.turn)
            self.many(states, *weights, positions, slots, caches, self.eps, recorded)
            return
        box = self.comm.context_box(recorded)
        weights = (self.fc, self.kv, self.norm, self.k_norms, self.turn)
        self.chain(states, *weights, positions, slots, caches, self.eps, box)


class ContextAhead:
    """The slot "tail" of the target's layers."""

    def __init__(self, model) -> None:
        self.model = weakref.proxy(model)
        self.context: DraftContext | None = None
        self.spec: Any = None
        self.staging: torch.Tensor | None = None
        self.why = "the draft model is not loaded yet"
        self.stored: set[int] = set()
        self.left_out: set[int] = set()
        self._step: dict[str, Any] | None = None
        self._early: set[tuple[int, int]] = set()

    def bind(self, spec, context: DraftContext | None) -> None:
        from .ops.draft_context_gfx1250 import TAPS, H

        buffer = getattr(spec, "_aux_staging", None)
        why = None
        tapped, layers = self.model.aux_hidden_state_layers, len(self.model.layers)
        if max(tapped, default=0) > layers - 2:
            why = f"a state in front of layer {max(tapped)} of {layers}"
        elif os.environ.get("VLLM_MUSE_CONTEXT_AHEAD") == "0":
            why = "switched off"
        elif context is None or context.chain is None:
            why = "the draft's context is not a chain"
        elif buffer is None or buffer.shape[1] != TAPS * H:
            why = "no staging buffer for five states"
        elif buffer.dtype != torch.bfloat16 or not buffer.is_contiguous():
            why = f"a staging buffer in {buffer.dtype}"
        self.why = why or ""
        if why is None:
            self.context, self.spec, self.staging = context, weakref.proxy(spec), buffer
        logger.info("Muse tail, draft context in the target's step: %s", why or "on")

    def refusal(self, model, rows: int) -> str | None:
        if self.staging is None:
            return self.why
        if not torch.cuda.is_current_stream_capturing():
            return "a step that is not recorded"
        if rows > self.staging.shape[0]:
            return "more rows than the staging buffer has"
        return None

    def new_step(self) -> None:
        self._step = None
        self._early.clear()

    def _slots(self, rows: int) -> torch.Tensor | None:
        from vllm.forward_context import get_forward_context

        assert self.context is not None
        if not self.context.serves(rows) or rows > self.context.most:
            return None
        by_layer = get_forward_context().slot_mapping
        if not isinstance(by_layer, dict):
            return None
        slots = [by_layer.get(a.layer_name) for a in self.context.layers]
        caches = [getattr(a, "kv_cache", None) for a in self.context.layers]
        if any(x is None or not x.numel() for x in (*slots, *caches)):
            return None
        if any(x.data_ptr() != slots[0].data_ptr() for x in slots):
            return None
        return slots[0][:rows]

    def __call__(self, model, taps: list[torch.Tensor], positions, behind) -> None:
        rows, last = positions.shape[0], len(model.layers) - 1
        self._step = dict(taps=taps, positions=positions, last=last)
        self._step |= dict(gathered=None, projected=None)
        self._step["slots"] = self._slots(rows)

    def _state(self, layer: int) -> None:
        from vllm.model_executor.layers.attention.attention import get_attention_context

        context, owned = self.context, self.model.stages.kernels.get("owned_rows")
        if context is None or context.many is None or not getattr(owned, "taps", 0):
            return
        meta, *_ = get_attention_context(self.model.layers[0].self_attn.attn.layer_name)
        rows = 0 if meta is None else meta.num_actual_tokens
        if not context.chain.max_rows < rows <= min(context.most, len(self.staging)):
            return
        if not context.serves(rows):
            return
        many, staging = context.many, self.staging[:rows]
        for k, front in enumerate(sorted(self.model.aux_hidden_state_layers)[:-1]):
            block = layer - front - 1
            if block == -1:
                many.gather(owned.rows._tapped[k, :rows], k, staging)
            elif block in many.blocks(rows):
                many.part(k, block, staging)
                self._early.add((k, block))

    def crossed(self, layer: int, crossing: int) -> None:
        if crossing == FEED_FORWARD and torch.cuda.is_current_stream_capturing():
            self._state(layer)
        step = self._step
        if step is None:
            return
        if step["gathered"] is None and layer >= step["last"] - (crossing == FEED_FORWARD):
            self._gather(step)
        if step["gathered"] is None or step["slots"] is None:
            return
        context = self.context
        assert context is not None
        rows = step["positions"].shape[0]
        many = rows > context.chain.max_rows
        if step["projected"] is None and many:
            args = (len(step["taps"]) - 1, self.staging[:rows], step["gathered"])
            step["projected"] = [
                context.many.part(args[0], block, *args[1:]) for block in context.many.blocks(rows)
            ]
            return
        if step["projected"] is None:
            args = (self.staging[:rows], context.fc, step["gathered"])
            step["projected"] = context.chain.project(*args)
            return
        logger.info_once("Muse tail serves: the draft's context in the target's step")
        weights = (context.kv, context.norm, context.k_norms, context.turn)
        caches = [a.kv_cache for a in context.layers]
        where = (step["positions"], step["slots"], caches, context.eps)
        (context.many if many else context.chain).store(step["projected"], *weights, *where)
        self.stored.add(rows)
        self._step = None

    def _gather(self, step: dict[str, Any]) -> None:
        from .ops.draft_context_gfx1250 import H

        assert self.context is not None and self.staging is not None
        taps = step["taps"]
        out = self.staging[: step["positions"].shape[0]]
        self.context.comm.new_step()
        self.context.comm.keep(*taps)
        many, last = self.context.many, len(taps) - 1
        if out.shape[0] <= self.context.chain.max_rows:
            step["gathered"] = self.context.chain.gather(taps, out)
        elif many is not None and len(self._early) == last * len(many.blocks(out.shape[0])):
            step["gathered"] = many.gather(taps[last], last, out)
        else:
            step["gathered"] = self.context.chain.gather(taps, out)
            step["slots"] = None
        taps[:] = [out[:, i * H : (i + 1) * H] for i in range(len(taps))]

    def took_over(self, rows: int) -> bool:
        if rows not in self.stored or not torch.cuda.is_current_stream_capturing():
            return False
        self.left_out.add(rows)
        return True

    def before_replay(self, batch, aux: torch.Tensor, staged: bool) -> None:
        rows = aux.shape[0]
        if rows not in self.left_out:
            return
        if staged and batch.num_tokens_after_padding in self.stored:
            return
        context, spec = self.context, self.spec
        assert context is not None
        slots = spec._context_slot_mappings[0][:rows]
        context.launch(aux, spec.context_positions[:rows], slots, recorded=True)
        context.comm.stock_context()


_AHEAD: ContextAhead | None = None


class MuseDFlash2Model(DFlash2Qwen3Model):
    decode_blocks: DraftBlocks | None = None
    decode_context: DraftContext | None = None

    def precompute_and_store_context_kv(
        self, context_states, context_positions, context_slot_mapping=None
    ) -> None:
        context, rows = self.decode_context, context_states.shape[0]
        if context is None or not context.serves(rows):
            if context is not None:
                context.comm.stock_context()
                slots = shared_slot_mapping(context_slot_mapping)
                if slots is not None and context.serves_prompt(rows):
                    normed = self._normalize_context_states(context_states)
                    return context.insert(normed, context_positions[:rows], slots)
            args = (context_states, context_positions, context_slot_mapping)
            return super().precompute_and_store_context_kv(*args)
        slots = shared_slot_mapping(context_slot_mapping)
        context.store(context_states, context_positions[:rows], slots)

    def __call__(self, input_ids=None, positions=None, *args, **kwargs):
        blocks = self.decode_blocks
        given = any(x is not None for x in (*args, *kwargs.values()))
        if blocks is not None and not given and blocks.serves(input_ids):
            return blocks(input_ids, positions)
        return super().__call__(input_ids, positions, *args, **kwargs)


class MuseDFlash2ForCausalLM(DFlash2Qwen3ForCausalLM):
    """The DFlash2 draft of a Muse Spark target, with the parts bound after loading."""

    model_cls = MuseDFlash2Model
    ahead_bound = False

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        self.walk_wanted = "walk" in parts()
        inner, table = self.model, _TABLE
        if "blocks" not in parts() or table is None:
            return
        why = DraftBlocks.refusal(inner, table)
        logger.info("Muse tail, draft layers: %s", why or "on")
        if why is not None:
            return
        inner.decode_blocks = DraftBlocks(inner, table)
        if "context" in parts():
            why = DraftContext.refusal(inner)
            logger.info("Muse tail, draft context: %s", why or "on")
            if why is None:
                inner.decode_context = DraftContext(
                    inner, inner.decode_blocks.comm, inner.decode_blocks.wide
                )
                inner.decode_context.warm_up_prompts()

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = self.model.decode_context
        if (
            context is None
            or hidden_states.dim() != 2
            or not context.serves(hidden_states.shape[0])
        ):
            if context is not None and hidden_states.dim() == 2 and context.serves_prompt(hidden_states.shape[0]):
                logger.info_once("Muse tail serves: the draft's context of prompts")
                part = product(hidden_states.to(torch.bfloat16).contiguous(), context.fc)
                return tensor_model_parallel_all_gather(part)
            return super().combine_hidden_states(hidden_states)
        return context.rows(hidden_states.to(torch.bfloat16).contiguous())

    def before_context_replay(self, batch, aux: torch.Tensor, staged: bool) -> None:
        if _AHEAD is not None:
            _AHEAD.before_replay(batch, aux, staged)

    def choose_drafts(self, spec, num_reqs: int, rows: torch.Tensor) -> bool:
        global _WALK
        if _AHEAD is not None and _AHEAD.spec is None and not self.ahead_bound:
            self.ahead_bound = True
            _AHEAD.bind(spec, self.model.decode_context)
        if self.walk_wanted:
            self.walk_wanted = False
            why = DraftWalk.refusal(self)
            if why is None:
                _WALK = DraftWalk(self, spec.max_num_reqs)
            else:
                logger.info("Muse tail, walk: %s", why)
        return _WALK is not None and _WALK(spec, num_reqs, rows)


_STORE: torch.Tensor | None = None
_TABLE: torch.Tensor | None = None


def register_drafter() -> None:
    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models.registry import ModelRegistry

    ModelRegistry.register_model("DFlash2DraftModel", MuseDFlash2ForCausalLM)
    cached = loader_utils._MODEL_ARCH_BY_HASH
    for key, (cls, _) in list(cached.items()):
        if cls is DFlash2Qwen3ForCausalLM:
            del cached[key]


def prepare(model, stages) -> ContextAhead | None:
    from vllm.config import get_current_vllm_config

    why = refusal(get_current_vllm_config())
    logger.info("Muse tail: %s", why or ", ".join(sorted(parts())))
    if why is None:
        global _TABLE, _AHEAD
        _TABLE = model.embed_tokens.weight.data
        _AHEAD = ContextAhead(model)
        register_drafter()
        return _AHEAD
    return None


def unsupported_reason(sampler, slot: int, params) -> str | None:
    """Why the check on shards cannot serve a request."""
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

    from .ops.verify_topk_gfx1250 import KEPT

    if params.num_logprobs is not None or params.prompt_logprobs is not None:
        return "logprobs"
    if params.structured_outputs is not None:
        return "structured outputs"
    states = sampler.sampling_states
    if states.temperature.np[slot] != 0.0:
        if not 1 <= states.top_k.np[slot] <= KEPT:
            return f"no top-k, or one above {KEPT}"
        if states.top_p.np[slot] < 1.0 or states.min_p.np[slot] != 0.0:
            return "top-p or min-p"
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


class HostSlots:
    """Pinned memory that the check writes its results into, a slot a step."""

    REQS = 64
    WIDTHS = (8 * 8, 4, 8, 8)
    TYPES = (np.int64, np.int32, np.int64, np.int64)

    def __init__(self, count: int = 8) -> None:
        self.free: collections.deque[torch.Tensor] = collections.deque()
        self.size = -(-self.REQS * sum(self.WIDTHS) // 256) * 256
        self._more(count)

    def _more(self, count: int) -> None:
        memory = torch.zeros(count, self.size, dtype=torch.uint8, pin_memory=True)
        self.free.extend(memory)

    def lend(self, reqs: int) -> tuple[list[np.ndarray], tuple[int, ...]]:
        if not self.free:
            self._more(8)
        slot = self.free.popleft()
        whole = slot.numpy()
        weakref.finalize(whole, self.free.append, slot)
        arrays, places, at = [], [], 0
        for width, kind in zip(self.WIDTHS, self.TYPES):
            part = whole[at : at + width * reqs].view(kind)
            arrays.append(part.reshape(reqs, 8) if width == 64 else part)
            places.append(slot.data_ptr() + at)
            at += width * self.REQS
        return arrays, tuple(places)


class OnHost(torch.Tensor):
    """A tensor whose kernel writes the values into the host's memory too."""

    host: np.ndarray | None = None
    __torch_function__ = torch._C._disabled_torch_function_impl

    @classmethod
    def of(cls, x: torch.Tensor, host: np.ndarray) -> "OnHost":
        x = torch.Tensor._make_subclass(cls, x)
        x.host = host
        return x

    def to(self, *args, **kwargs):
        host, self.host = self.host, None
        if host is not None and args == ("cpu",) and kwargs.get("copy"):
            return _Copied(host)
        return super().to(*args, **kwargs)


class _Copied:
    def __init__(self, host: np.ndarray) -> None:
        self.host = host

    def numpy(self) -> np.ndarray:
        return self.host


class DraftInputs:

    BUFFERS = ("input_ids", "positions", "is_padding", "query_start_loc", "seq_lens")
    TENSORS = ("context_positions", "context_slot_mapping", "sample_indices", "sample_pos")
    TENSORS += ("sample_idx_mapping", "temperature", "seeds", "input_temperature", "input_seeds")
    TENSORS += ("block_table",)

    def __init__(self) -> None:
        self.args: tuple[int, ...] | None = None
        self.batch = None
        self.on = os.environ.get("VLLM_MUSE_CHECK_INPUTS") != "0"
        if not self.on:
            logger.info("Muse tail, the draft's inputs from the check: off")

    @staticmethod
    def _refused(why: str) -> None:
        logger.info_once("Muse tail, the draft's inputs from the check: no (%s)", why)

    def _describe(self, shared: dict[str, Any], groups: list[dict[str, Any]]) -> tuple | None:
        from .ops.verify_topk_gfx1250 import STEPS

        if len(groups) != 1:
            return self._refused(f"{len(groups)} block tables")
        if shared["cp_size"] != 1 or shared["sample_from_anchor"]:
            return self._refused("context parallelism, or drafts from the anchor on")
        x = shared | groups[0]
        if (x["num_query_per_req"], x["num_speculative_steps"]) != (STEPS + 1, STEPS):
            return self._refused(f"{x['num_speculative_steps']} drafted tokens")
        if x["block_size"] < 2 * (STEPS + 1):
            return self._refused(f"cache blocks of {x['block_size']} tokens")
        buffers = [getattr(x["input_buffers"], n) for n in self.BUFFERS]
        tensors = [x["query_slot_mapping"], *(x[n] for n in self.TENSORS)]
        kinds = (torch.int32, torch.int64, torch.bool, torch.int32, torch.int32, *(torch.int64,) * 6)
        kinds += (torch.float32, torch.int64, torch.float32, torch.int64, torch.int32)
        if any(t.dtype != k for t, k in zip((*buffers, *tensors), kinds, strict=True)):
            return self._refused("the types of the buffers")
        numbers = (x["block_table"].stride(0), x["block_size"], x["block_stride"])
        numbers += (x["parallel_drafting_token_id"], x["max_model_len"])
        numbers += (x["max_num_reqs"], x["max_num_tokens"])
        return (*(t.data_ptr() for t in (*buffers, *tensors)), *numbers)

    def wanted(self, batch) -> tuple[int, ...] | None:
        from .ops.verify_topk_gfx1250 import STEPS

        rows = np.diff(batch.query_start_loc_np[: batch.num_reqs + 1])
        plain = not batch.has_prefill and rows.max() <= STEPS + 1
        plain = plain and np.array_equal(rows, np.diff(batch.cu_num_logits_np))
        args = self.args if self.on and plain else None
        self.batch = None if args is None else batch
        return args

    def done(self, shared: dict[str, Any], groups: list[dict[str, Any]]) -> bool:
        batch, self.batch = self.batch, None
        args = self._describe(shared, groups) if self.on else None
        known, self.args = self.args, args
        if batch is None or batch is not shared["input_batch"] or args is None or args != known:
            return False
        if shared["num_reqs_override"] != batch.num_reqs:
            return False
        logger.info_once("Muse tail serves: the draft's inputs from the check")
        return True


class ShardCheck:
    """Verifies the drafts of a decode step on this rank's shards."""

    def __init__(self, vllm_config, model, sampler, device: torch.device) -> None:
        from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
        from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
        from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

        from .ops import verify_topk_gfx1250 as ops

        self.ops, self.model, self.sampler, self.device = ops, model, sampler, device
        self.plain = np.zeros(sampler.sampling_states.max_num_reqs, dtype=bool)
        self.rates: torch.Tensor | None = None
        known: tuple[type, ...] = (LogitBiasState, PenaltiesState, BadWordsState)
        self.refusal: str | None = None
        for p in sampler.logits_processors:
            if not isinstance(p, known):
                self.refusal = f"logits processor {type(p).__name__}"
        spec = vllm_config.speculative_config
        modes = dict(block=ops.BLOCK, standard=ops.STANDARD, synthetic=ops.SYNTHETIC)
        self.mode = modes.get(spec.rejection_sample_method, -1)
        if self.mode < 0:
            self.refusal = f"rejection method {spec.rejection_sample_method}"
        elif (
            sampler.trace_replay_state is not None
            or sampler.return_sampling_mask
            or sampler.compute_nans
            or vllm_config.model_config.masked_token_ids
        ):
            self.refusal = "a sampler option"
        if self.refusal is None:
            scale, cap = model.metap_output_multiplier, model.output_soft_cap_temp
            if cap is None:
                self.refusal = "logits without a cap"
            else:
                args = (get_tp_group().cpu_group, device, scale, cap)
                self.kernel = ops.TopKVerify(*args)
        self.batch = None
        self.inputs = DraftInputs()
        off = os.environ.get("VLLM_MUSE_CHECK_TO_HOST") == "0"
        self.slots = None if off else HostSlots()
        self.counts: tuple[torch.Tensor, torch.Tensor] | None = None
        self.updated: torch.Tensor | None = None
        if self.refusal is None:
            for rows in (15, 16, 31, 32, 63, 64, 128, 192, 512):
                blank = torch.zeros(rows, 8192, dtype=torch.bfloat16, device=device)
                head_rows(model.lm_head, blank)
        logger.info("Muse tail, check on vocabulary shards: %s", self.refusal or "on")

    def reason(self, batch) -> str | None:
        if self.refusal is not None:
            return self.refusal
        if _WALK is None or not _WALK.serves:
            return "the draft's candidates are not on the shards"
        if batch.num_draft_tokens == 0 or batch.num_draft_tokens_per_req is None:
            return "no drafts"
        if batch.has_structured_output_reqs:
            return "structured output"
        if not self.plain[batch.idx_mapping_np].all():
            return "a request with other sampling features"
        if warms_up(batch.req_ids[0]) and batch.num_reqs > 1:
            if not self.sampler.sampling_states.temperature.np[batch.idx_mapping_np].any():
                return "greedy requests of the warm-up"
        return None

    def begin(self, batch) -> bool:
        reason = self.reason(batch)
        self.batch = batch if reason is None else None
        if reason is not None:
            logger.info_once("Muse tail, check: stock path (%s)", reason)
        return reason is None

    def __call__(self, logits: torch.Tensor):
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        logger.info_once("Muse tail serves: the check on vocabulary shards")
        batch, self.batch = self.batch, None
        ops, sampler = self.ops, self.sampler
        states, reqs = sampler.sampling_states, sampler.req_states
        slot = batch.idx_mapping_np
        n = len(slot)
        temp = states.temperature.np[slot]
        table = ops.describe(
            slot=slot,
            rows=np.diff(batch.cu_num_logits_np),
            start=batch.query_start_loc_np[:n],
            len=np.diff(batch.query_start_loc_np[: n + 1]),
            prefill=reqs.prefill_len.np[slot],
            top_k=np.where(temp == 0.0, 1, states.top_k.np[slot]),
            temp=temp,
            draft_temp=states.draft_temperature.np[slot],
            seed=states.seeds.np[slot],
        )
        state = dict(
            ids=batch.input_ids,
            pos=batch.positions,
            total=reqs.total_len.gpu,
            computed=reqs.num_computed_tokens.gpu,
            all_ids=reqs.all_token_ids.gpu,
            bins=sampler.penalties_state.output_bin_counts,
            last=reqs.last_sampled_tokens,
            drafts=reqs.draft_tokens,
            rates=self.rates,
        )
        out = torch.empty(n, ops.STEPS + 1, dtype=torch.int64, device=self.device)
        wide = -(-n // 4) * 4
        half = torch.empty(2, wide, dtype=torch.int32, device=self.device)[:, :n]
        full = torch.empty(2, wide, dtype=torch.int64, device=self.device)[:, :n]
        walk, row = _WALK, 0
        more: dict[str, tuple[int, ...]] = {}
        arrays: list[np.ndarray] = []
        if n > ops.MAX_REQS:
            logger.info_once("Muse tail, check: results by copies (more than %d requests)", ops.MAX_REQS)
        else:
            if (wanted := self.inputs.wanted(batch)) is not None:
                more["next_inputs"] = wanted
            if self.slots is not None:
                arrays, more["host"] = self.slots.lend(n)
        for start in range(0, n, ops.MAX_REQS):
            part = slice(start, start + ops.MAX_REQS)
            chunk = table[part].copy()
            rows = int(chunk["rows"].sum())
            chunk["row"] -= row
            counts = (half[0, part], half[1, part], full[0, part], full[1, part])
            self.kernel(
                logits[row : row + rows],
                walk.candidates,
                walk.scores,
                chunk,
                state,
                out[part],
                counts,
                self.mode,
                **more,
            )
            row += rows
        sampled, drafted, verified = half[0], full[0], full[1]
        if arrays:
            logger.info_once("Muse tail serves: the check's results in the host's memory")
            results = zip((out, sampled, drafted, verified), arrays)
            out, sampled, drafted, verified = (OnHost.of(x, a) for x, a in results)
        self.updated, self.counts = out, (drafted, verified)
        return SamplerOutput(
            sampled_token_ids=out,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=sampled,
            num_rejected=half[1],
        )


def warms_up(req_id: str) -> bool:
    return req_id.startswith("_warmup_")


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
                logger.info_once("Muse tail, check: a request with %s", reason)

    class ShardRejectionSampler(RejectionSampler):
        shard_check: ShardCheck | None = None

        def __call__(self, logits, input_batch, draft_logits=None, num_drafts=None):
            check = self.shard_check
            if check is not None and check.batch is input_batch:
                return check(logits)
            if _WALK is not None and draft_logits is not None:
                _WALK.gather(draft_logits.values, input_batch.idx_mapping)
            return super().__call__(logits, input_batch, draft_logits, num_drafts)

    class MuseTailModelState(base):
        shard_check: ShardCheck | None = None
        tail_on = False
        step_inputs: Any = None

        def __init__(self, vllm_config, model, encoder_cache, device) -> None:
            super().__init__(vllm_config, model, encoder_cache, device)
            self.tail_on = refusal(vllm_config) is None

        def custom_sampler(self, sampler) -> tuple[Any, Any] | None:
            if not self.tail_on:
                return super().custom_sampler(sampler)
            spec = self.vllm_config.speculative_config
            rejection = ShardRejectionSampler(sampler, spec, self.device)
            drafts = sampler.req_states.draft_tokens
            why = None
            if os.environ.get("VLLM_MUSE_STORE_DRAFTS") == "0":
                why = "VLLM_MUSE_STORE_DRAFTS=0"
            elif drafts.shape[1] != 7 or drafts.dtype != torch.int64 or not drafts.is_contiguous():
                why = f"places of {tuple(drafts.shape)} {drafts.dtype}"
            global _STORE
            _STORE = drafts if why is None else None
            logger.info("Muse tail, the walk stores the drafts: %s", why or "on")
            if {"walk", "check"} <= parts():
                check = ShardCheck(self.vllm_config, self.model, sampler, self.device)
                check.rates = rejection.synthetic_conditional_rates
                sampler = ShardSampler(sampler, check)
                self.shard_check = rejection.shard_check = check
            return sampler, rejection

        def select_sample_hidden_states(self, hidden_states, input_batch):
            check = self.shard_check
            if check is not None:
                check.updated = check.counts = None
                check.begin(input_batch)
                if input_batch.logits_indices.shape[0] == input_batch.num_tokens:
                    return hidden_states[: input_batch.num_tokens]
            return super().select_sample_hidden_states(hidden_states, input_batch)

        def compute_sample_logits(self, hidden_states):
            check = self.shard_check
            if check is not None and check.batch is not None:
                return head_rows(self.model.lm_head, hidden_states)
            return super().compute_sample_logits(hidden_states)

        def full_graph_returns_outputs(self) -> bool:
            ahead = _AHEAD is not None and _AHEAD.staging is not None
            return ahead or super().full_graph_returns_outputs()

        def prepare_draft_inputs(self, shared, groups) -> bool:
            check = self.shard_check
            if check is not None and check.inputs.done(shared, groups):
                return not warms_up(shared["input_batch"].req_ids[0])
            return super().prepare_draft_inputs(shared, groups)

        def prepare_step_inputs(self, runner, slots, starts, reqs, tokens):
            from .ops.step_inputs_gfx1250 import MAX_REQS, MAX_ROWS, StepInputs

            if self.step_inputs is None and self.tail_on:
                why = None
                buffers = (runner.req_states, runner.input_buffers, runner.block_tables)
                if os.environ.get("VLLM_MUSE_STEP_INPUTS") == "0":
                    why = "VLLM_MUSE_STEP_INPUTS=0"
                elif not StepInputs.takes(*buffers):
                    why = "buffers of other kinds"
                self.step_inputs = StepInputs(self.device) if why is None else False
                logger.info("Muse tail, next step's inputs in one launch: %s", why or "on")
            if not self.step_inputs:
                return super().prepare_step_inputs(runner, slots, starts, reqs, tokens)
            if len(slots) > MAX_REQS or np.diff(starts).max() > MAX_ROWS:
                logger.info_once("Muse tail, next step's inputs: by the runner above %d requests or %d tokens each", MAX_REQS, MAX_ROWS)
                return super().prepare_step_inputs(runner, slots, starts, reqs, tokens)
            logger.info_once("Muse tail serves: the next step's inputs in one launch")
            buffers = (runner.req_states, runner.input_buffers, runner.block_tables)
            made = self.step_inputs(*buffers, slots, starts, tokens, reqs)
            return None if warms_up(runner.req_states.index_to_req_id[int(slots[0])]) else made

        def drafts_are_stored(self) -> bool:
            return _WALK is not None and bool(_WALK.serves) and _WALK.store is not None

        def take_draft_counts(self, input_batch):
            check = self.shard_check
            return None if check is None else check.counts

        def post_update_done(self, sampled_tokens) -> bool:
            check = self.shard_check
            return check is not None and check.updated is sampled_tokens

    return MuseTailModelState


__all__ = ["MuseDFlash2ForCausalLM", "model_state_cls", "prepare"]
