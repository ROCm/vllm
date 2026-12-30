# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt steps on four GPUs: rows are split over the ranks for the dense matrices, heads for
attention, whole experts for the feed-forward half."""

import functools
import os
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.triton_utils import triton
from vllm.triton_utils.launch_memo import relaunch
from vllm.triton_utils.prepared_launch import FlyDSLLaunch, current_raw_stream

from . import read_rows
from .fp8_dense import Matrices, Mxfp8Matrix, whole_matrices
from .ops import dense_prompt_gfx1250 as dense_prompt
from .ops import experts_prompt_gfx1250 as experts_prompt
from .ops import experts_gfx1250
from .ops import muse_exchange_gfx1250 as exchange
from .ops import router_prompt_gfx1250 as router_prompt
from .stages import (
    ATTENTION,
    DECODE_ROWS,
    FEED_FORWARD,
    MAX_ROWS,
    WORLD,
    BoundaryWeights,
    Stages,
    _full_weight,
)

if TYPE_CHECKING:
    from .model import MuseSparkModel

logger = init_logger(__name__)

_ONE_ROUND = {
    (WORLD * exchange.QKVG, 8192): (
        (64, 128, "t128x128x128_mw2_nw2_nb4_sk1_cm1_cn1"),
        (128, 384, "t128x256x128_mw2_nw2_nb3_sk1_cm4_cn2"),
        (384, 768, "t256x256x128_mw2_nw2_nb2_sk1_cm1_cn1"),
    ),
    (8192, 8192): ((64, 128, "t128x128x128_mw2_nw2_nb4_sk4_cm1_cn1"),),
}


def _tile(shape: tuple[int, int], rows: int) -> str:
    from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config

    for more_than, up_to, tile in _ONE_ROUND.get(shape, ()):
        if more_than < rows <= up_to:
            return f"flydsl_mxfp8_32_bpreshuffle_compute_wmma_{tile}"
    row = get_mxscale_bpreshuffle_config(max(rows, 8), *shape, "1x32")
    return str(row["kernelName"])


def _tuned() -> bool:
    from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config

    shapes = ((WORLD * exchange.QKVG, 8192), (8192, 8192), (4096, 8192), (8192, 4096), (2048, 8192))
    return all(
        get_mxscale_bpreshuffle_config(1024, *shape, "1x32") is not None for shape in shapes
    )


class Mxfp8Rows(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor
    pairs: bool = False


class _Product:

    _ROWS = 5

    def __init__(self) -> None:
        self._launches: dict[tuple, FlyDSLLaunch] = {}

    @staticmethod
    @functools.lru_cache(maxsize=4096)
    def key(shape: tuple[int, int], rows: int) -> tuple:
        import aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 as module

        return shape, module._resolved_wmma_config(_tile(shape, rows), rows, True, True)

    @staticmethod
    @functools.lru_cache(maxsize=4096)
    def writes_once(shape: tuple[int, int], rows: int) -> bool:
        return "_sk1_" in _tile(shape, rows)

    def __call__(
        self, x: torch.Tensor, x_scale: torch.Tensor, pairs: bool, w: Mxfp8Matrix, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        import aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 as module

        rows, shape = x_scale.shape[0], tuple(w.codes.shape)
        if y is None:
            y = torch.empty((rows, shape[0]), dtype=torch.bfloat16, device=x.device)
        if pairs:
            dense_prompt.product(x, x_scale, w.codes, w.scales, y)
            return y
        pointers = [t.data_ptr() for t in (x, w.codes, x_scale, w.scales, y)]
        key = self.key(shape, rows)
        if (launch := self._launches.get(key)) is not None:
            launch(current_raw_stream(x.device.index), pointers, (rows,))
            return y
        operands = x.view(torch.float8_e4m3fn), w.codes, x_scale.view(torch.float8_e8m0fnu), w.scales, y
        launch = FlyDSLLaunch.note(
            lambda: module.run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(*operands, _tile(shape, rows)),
            pointers,
            {self._ROWS: rows},
        )
        if launch is not None:
            self._launches[key] = launch
        return y

    def warm_up(self, w: Mxfp8Matrix, max_rows: int) -> None:
        shape, seen = tuple(w.codes.shape), set()
        for rows in range(max_rows, 0, -1):
            if (key := self.key(shape, rows)) in seen:
                continue
            seen.add(key)
            x = torch.zeros((rows, shape[1]), dtype=torch.uint8, device=w.codes.device)
            scale = torch.zeros((rows, shape[1] // 32), dtype=torch.uint8, device=x.device)
            for _ in range(3):
                if key not in self._launches:
                    self(x, scale, False, w)
        dense_prompt.warm_up(max_rows, *shape, w.codes.device.index)


def _draft_states() -> int:
    from vllm.config import get_current_vllm_config
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

    config = get_current_vllm_config().speculative_config
    return 0 if config is None else len(get_eagle3_aux_layers_from_config(config) or ())


class _Layer(NamedTuple):
    matrices: Matrices
    expert_norm: torch.Tensor
    route_norm: torch.Tensor
    turn: torch.Tensor | None
    quantized: bool
    copies: int


def _refusal(model: "MuseSparkModel", stages: Stages) -> str | None:
    config, layer = model.config, model.layers[0]
    moe, attention = layer.feed_forward, layer.self_attn
    if "experts" not in stages.kernels:
        return "no whole experts"
    sizes = (config.hidden_size, attention.head_dim, attention.num_heads, attention.num_kv_heads)
    if sizes != (exchange.HIDDEN, exchange.HEAD, exchange.HEADS, exchange.KV_HEADS):
        return "sizes"
    routed = moe.experts.routed_experts
    if (moe.num_experts, routed.local_num_experts) != (256, exchange.EXPERTS):
        return "the number of experts"
    if moe.moe_router.router_score_normalization != "sigmoid":
        return "the router's scores"
    if moe.pooler is None or moe.pooler.weight.shape[0] != exchange.POOLED or moe.top_k != 8:
        return "sizes of the experts"
    if not attention.fuse_o_norm_gate or attention.qk_norm is None or attention.qk_norm.has_weight:
        return "attention without head norms and gate"
    norm = moe.pre_expert_norm
    if norm is None or norm.applies_weight_before_norm or norm.variance_size_override is not None:
        return "the norm in front of the experts"
    norm = moe.post_expert_norm
    if not norm.has_weight or not norm.applies_weight_before_norm or norm.variance_size_override is not None:
        return "the norm behind the experts"
    if any(w.post is not None and not w.post_first for w in stages.weights.values()):
        return "a branch's norm"
    if not _tuned():
        return "AITER has no tiles for the dense matrices"
    return None


def prepare(model: "MuseSparkModel", stages: Stages) -> "PromptSteps | None":
    if (why := _refusal(model, stages)) is not None:
        logger.info("Muse prompts: %s", why)
        return None
    return PromptSteps(model, stages)


def _keys(qkvg: Mxfp8Matrix) -> Mxfp8Matrix:
    first, end = exchange.HEADS * exchange.HEAD, (exchange.HEADS + 2 * exchange.KV_HEADS) * exchange.HEAD
    codes = qkvg.codes.view(WORLD, exchange.QKVG, -1)[:, first:end]
    scales = qkvg.scales.view(WORLD, exchange.QKVG, -1)[:, first:end]
    return Mxfp8Matrix(*(t.reshape(-1, t.shape[-1]).contiguous() for t in (codes, scales)))


SMALL_STEPS = os.environ.get("VLLM_MUSE_SMALL_PROMPTS") != "0"
OWN_EXPERTS = os.environ.get("VLLM_MUSE_PROMPT_EXPERTS") != "0"
BESIDE = os.environ.get("VLLM_MUSE_PROMPT_BESIDE") != "0"
BESIDE_CROSS = BESIDE and os.environ.get("VLLM_MUSE_PROMPT_BESIDE") != "1"
OWN_STATES = os.environ.get("VLLM_MUSE_PROMPT_STATES") != "0"
COPIES_FROM = int(os.environ.get("VLLM_MUSE_PROMPT_COPIES_FROM", MAX_ROWS + 1))
PROMPT_TILE = 64


def _tile_rows(tokens: int, experts: int, quantized: bool) -> int:
    if tokens > 4096 and not quantized:
        return 2 * PROMPT_TILE
    if tokens > MAX_ROWS:
        return PROMPT_TILE
    return max(16, triton.next_power_of_2(tokens * 8 // experts))


def _expert_rows(moe: Any, a: exchange.Arrived, tile: int) -> tuple[torch.Tensor, tuple[torch.Tensor, int] | None]:
    from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData

    routed = moe.experts.routed_experts
    w = routed.quant_method.moe_kernel.fused_experts.whole_experts(routed)
    quantized = a.scales is not None

    def rows(x, w13, w2, gather, count, first, first_tile, tiles, *scales):
        of_x, *of_w = scales or (None, None, None)
        tables = ExptData(count, first, first_tile, tiles)
        data = RoutingData(tile, None, count, exchange.EXPERTS, 8, tables)
        order = experts_gfx1250.Sorted(gather, None, data)
        experts = w._replace(w13=w13, w2=w2, scale13=of_w[0], scale2=of_w[1])
        return experts_gfx1250.expert_routes(x, of_x, order, experts, prompt=many)

    many = tile == PROMPT_TILE
    own = quantized and OWN_EXPERTS and len(a.rows) <= experts_prompt.MAX_ROWS
    if own:
        of = (a.count, a.first)
        mid = experts_prompt.up(a.rows, a.scales, w.w13, w.scale13, *of, a.gather, w.near, a.copies)
        y = experts_prompt.down(*mid, w.w2, w.scale2, *of, w.near, a.copies)
        logger.info_once("Muse prompts: the experts' sums start beside their last matrix")
        return y, experts_prompt.ended(y.device)
    assert not a.copies, "AITER's kernels have no places for them"
    w = w.for_aiter(len(a.rows), "prompt")
    y = relaunch(
        ("muse_experts", tile, quantized),
        rows,
        *(a.rows, w.w13, w.w2, a.gather, a.count, a.first, a.first_tile, a.tiles),
        *((a.scales, w.scale13, w.scale2) if quantized else ()),
        temps=True,
        written=lambda y: (y[: int(a.count.sum())],),
    )
    return y, None


class _Step:

    def __init__(self, tokens: int, rank: int, device: torch.device) -> None:
        self.tokens, self.device = tokens, device
        self.n = -(-tokens // WORLD)
        self.first = rank * self.n
        self.own = min(self.n, tokens - self.first)

    def mxfp8(self, columns: int, reader: Mxfp8Matrix | None) -> Mxfp8Rows:
        pairs = reader is not None and dense_prompt.serves(self.n, *reader.codes.shape)
        new = functools.partial(torch.empty, dtype=torch.uint8, device=self.device)
        return Mxfp8Rows(new((self.n + (self.n % 2 if pairs else 0), columns)), new((self.n, columns // 32)), pairs)


class PromptSteps:
    def __init__(self, model: "MuseSparkModel", stages: Stages) -> None:
        from vllm.config import get_current_vllm_config

        tp, self.stages = get_tp_group(), stages
        device = model.layers[0].self_attn.o_proj.weight.device
        most = get_current_vllm_config().scheduler_config.max_num_batched_tokens
        self.max_rows = min(most, exchange.MAX_TOKENS)
        self.rank, self.product = tp.rank_in_group, _Product()
        self.exchange = exchange.PromptExchange(self.rank, tp.cpu_group, device, self.max_rows)
        if OWN_STATES and _draft_states() == exchange.STATES:
            self.exchange.make_states(tp.cpu_group)
        matrices = whole_matrices(model)
        self.layers = [self._weights(*each) for each in zip(model.layers, matrices)]
        norm = model.layers[0].self_attn.pre_qkv_proj_norm
        one = torch.ones(exchange.HIDDEN, dtype=torch.float32, device=device)
        self.first = BoundaryWeights(
            None, True, 1e-8, one, torch.zeros_like(one), _full_weight(norm), norm.variance_epsilon
        )
        self.keys = _keys(matrices[-1].qkvg)
        for w in (*matrices[0], self.keys):
            self.product.warm_up(w, self.exchange.share(self.max_rows))
        router_prompt.warm_up(self.exchange.share(self.max_rows), device.index)
        for rows in (258, 272):
            f = torch.zeros((rows, exchange.HIDDEN), dtype=torch.bfloat16, device=device)
            model.layers[0].feed_forward._router_logits(f)
        experts = stages.kernels["experts"]
        experts.warm_up(model.layers[0].feed_forward, exchange.HIDDEN)
        self.tally = experts.tally
        self.copies_to = experts_prompt.max_rows(experts.copies)
        if experts.copies:
            logger.info(
                "Muse prompts: experts with a second place are dealt out from %d to %d rows", COPIES_FROM, self.copies_to
            )
            self.exchange.ring(experts.copies)
            experts_prompt.ring(experts.copies, device.index)
        size = sum(w.nbytes for layer in matrices for w in layer)
        logger.info(
            "Muse prompts: whole MXFP8 matrices for steps with a prompt, up to %d rows, %.1f GiB a GPU.",
            self.max_rows,
            size / 2**30,
        )

    @staticmethod
    def _weights(layer: torch.nn.Module, matrices: Matrices) -> _Layer:
        attention, moe = layer.self_attn, layer.feed_forward
        turn = None
        if attention.use_rope:
            turn = attention.rotary_emb.cos_sin_cache.view(-1, exchange.HEAD)
        routed = moe.experts.routed_experts
        experts = routed.quant_method.moe_kernel.fused_experts.whole_experts(routed)
        return _Layer(
            matrices,
            _full_weight(moe.pre_expert_norm),
            _full_weight(moe.post_expert_norm),
            turn,
            routed.w13_weight.dtype != torch.bfloat16,
            experts.copies if experts.near and OWN_EXPERTS else 0,
        )

    def refusal(self, model: "MuseSparkModel", rows: int) -> str | None:
        if rows > self.max_rows:
            return "size"
        meta, _, cache, slots = get_attention_context(model.layers[0].self_attn.attn.layer_name)
        if meta is None or slots is None or cache.numel() == 0:
            return "no cache"
        if rows <= MAX_ROWS and meta.max_query_len <= DECODE_ROWS:
            return "decoding rows only"
        if rows <= MAX_ROWS and not SMALL_STEPS:
            return "small steps are switched off"
        if cache.element_size() != 1 or cache.shape[1::2] != (exchange.KV_HEADS, 2 * exchange.HEAD):
            return f"a cache of {tuple(cache.shape)} {cache.dtype}"
        if meta.num_actual_tokens != rows:
            return "rows that belong to no request"
        return None

    def _states(self, model: "MuseSparkModel") -> torch.Tensor | None:
        tapped, ex = model.aux_hidden_state_layers, self.exchange
        if ex.states is None or not OWN_STATES or len(tapped) != exchange.STATES or max(tapped) >= len(self.layers) - 1:
            return None
        logger.info_once("Muse prompts: the crossings store the draft's states on all ranks")
        return ex.states

    def keep_state(self, model: "MuseSparkModel", state: torch.Tensor, layer: int) -> torch.Tensor:
        states, rows = self._states(model), state.shape[0]
        if states is None or rows > states.shape[0]:
            return state
        place = sorted(model.aux_hidden_state_layers).index(layer) * exchange.HIDDEN
        return states[:rows, place:][:, : exchange.HIDDEN].copy_(state)

    @staticmethod
    def _routing(moe: Any, f: torch.Tensor) -> exchange.Routing:
        router, planes = moe.moe_router, getattr(moe, "_router_planes", None)
        parts = lambda f, *_: moe._router_logits(f, reduce_splits=False)  # noqa: E731
        if planes is not None and router_prompt.serves(len(f)):
            logger.info_once("Muse prompts: the router on a kernel of its own")
            logits = router_prompt.scores(f, planes)
        else:
            logits = parts(f) if planes is None else relaunch("muse_router", parts, f, planes)
        return exchange.Routing(
            moe.experts.routed_experts._expert_map,
            logits=(logits if logits.dim() == 3 else torch.nn.functional.pad(logits[None], (0, 0, 0, 0, 0, 3))).contiguous(),
            bias=router.expert_bias,
            multiplier=router.router_output_multiplier or 1.0,
            scale=router.route_scale,
            small=router.router_score_division_eps or 0.0,
        )

    def _attention(self, layer: Any, tokens: int, meta: Any) -> tuple[Any, tuple]:
        attn, ex = layer.self_attn.attn, self.exchange
        cache = get_attention_context(attn.layer_name)[2]
        views = ex.views(tokens)
        q = views.queries
        kernel = None
        if BESIDE:
            out = views.attended
            args = q, None, None, cache, meta, out
            kernel = self.stages.get("prompt_attention", layer.self_attn, tokens, *args)
        if kernel is None:
            out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
            return None, (attn, q, None, None, cache, meta, out)
        logger.info_once("Muse prompts: attention beside the exchanges of heads")
        kernel.plan(attn, q, cache, meta, out)
        return kernel, (attn, q, cache, meta, out)

    def _cross(self, x: Mxfp8Rows, w: Mxfp8Matrix, stream, out, weights, own: int, tokens: int, following, codes: Mxfp8Rows | None, state=None) -> None:
        rows, ex = len(x.scales), self.exchange
        beside = BESIDE_CROSS and (x.pairs or self.product.writes_once(tuple(w.codes.shape), rows))
        branch = self.product(*x, w, ex.views(tokens).branches if beside else None)
        to = codes or Mxfp8Rows(None, None)
        ex.cross(branch, stream, out, weights, rows if beside else own, following, to.codes, to.scales, beside, to.pairs, state)

    def _layer(
        self,
        i: int,
        layer: Any,
        step: _Step,
        x: Mxfp8Rows,
        stream: torch.Tensor,
        meta: Any,
        positions: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        reader: Mxfp8Matrix | None = None,
        state: tuple[int, int, int] | None = None,
    ) -> tuple[torch.Tensor | None, Mxfp8Rows | None, torch.Tensor]:
        ex, product, w, weights = self.exchange, self.product, self.layers[i], self.stages.weights
        attention, moe, m = layer.self_attn, layer.feed_forward, w.matrices
        tokens, own, wide = step.tokens, step.own, (step.n, exchange.HIDDEN)
        new = functools.partial(torch.empty, device=stream.device)
        cache, eps = get_attention_context(attention.attn.layer_name)[2], attention.rms_norm_eps

        y = product(*x, m.qkvg)
        kernel, args = self._attention(layer, tokens, meta)
        ex.heads_out(y, positions, w.turn if slots is not None else None, slots, cache, eps, tokens, i)
        if kernel is None:
            args[0].impl.forward(*args)
        else:
            self._held = kernel.beside(*args, ex.arrived)
        o = args[-1].view(tokens, -1) if kernel is None else ex.views(tokens).attended_rows
        gated = step.mxfp8(exchange.HIDDEN, m.output)
        ex.heads_back(o, y, *gated[:2], eps, tokens, i, kernel is not None, gated.pairs)
        f, x = new(wide, dtype=torch.bfloat16), step.mxfp8(exchange.HIDDEN, m.pooler)
        summed = torch.empty_like(stream)
        self._cross(gated, m.output, stream, summed, weights[i, ATTENTION], own, tokens, f, x)

        pooled = product(*x, m.pooler)
        tile = _tile_rows(tokens, moe.num_experts, w.quantized)
        before, behind = moe.pre_expert_norm.variance_epsilon, moe.post_expert_norm.variance_epsilon
        copies = w.copies if COPIES_FROM <= tokens <= self.copies_to else 0
        arrived = ex.rows_out(
            pooled, w.expert_norm, self._routing(moe, f), before, tokens, i, w.quantized, tile, copies, self.tally
        )
        (y, ended), sums = _expert_rows(moe, arrived, tile), step.mxfp8(exchange.POOLED, m.unpooler)
        if moe.moe_router.capture_fn is not None:
            moe.moe_router.capture_fn(arrived.picks)
        ex.sums_back(y, arrived.row, arrived.coef, w.route_norm, behind, *sums[:2], tokens, i, sums.pairs, ended)
        last = i + 1 == len(self.layers)
        f = new(wide, dtype=torch.bfloat16) if last else None
        x = None if last else step.mxfp8(exchange.HIDDEN, reader)
        stream = torch.empty_like(summed)
        self._cross(sums, m.unpooler, summed, stream, weights[i, FEED_FORWARD], own, tokens, f, x, state)
        return f, x, stream

    def _last_layer(self, layer: Any, step: _Step, x, stream, read, share) -> torch.Tensor:
        i, attention, device = len(self.layers) - 1, layer.self_attn, stream.device
        meta, _, cache, slots = get_attention_context(attention.attn.layer_name)
        y = self.product(*x, self.keys)
        self.exchange.keys_out(y, None, None, slots, cache, attention.rms_norm_eps, step.tokens, i)
        out = torch.zeros((step.tokens, exchange.HIDDEN), dtype=torch.bfloat16, device=device)
        if share is not None:
            few = _Step(share.tokens, self.rank, device)
            x = Mxfp8Rows(x.codes[share.own], x.scales[share.own])
            f, *_ = self._layer(i, layer, few, x, stream[share.own], share.metadata(meta))
            f = tensor_model_parallel_all_gather(f, 0)
            out.index_copy_(0, share.rows, f[share.there])
        return out

    def __call__(
        self,
        model: "MuseSparkModel",
        positions: torch.Tensor,
        stream: torch.Tensor,
        taps: list[torch.Tensor],
        read: "read_rows.ReadRows | None",
        decoding: object | None = None,
    ) -> torch.Tensor:
        tokens = stream.shape[0]
        step = _Step(tokens, self.rank, stream.device)

        def gather(x: torch.Tensor) -> torch.Tensor:
            return tensor_model_parallel_all_gather(x, 0)[:tokens]

        share = None
        if read is not None and len(read.rows):
            share = read_rows.share(read, tokens, self.rank, WORLD, stream.device)
            read = None if share is None else read
        held = torch.empty((step.n, exchange.HIDDEN), dtype=torch.float32, device=stream.device)
        held[: step.own] = stream[step.first : step.first + step.own]
        readers = [layer.matrices.qkvg for layer in self.layers]
        if read is not None:
            readers[-1] = None
        stream, x = torch.empty_like(held), step.mxfp8(exchange.HIDDEN, readers[0])
        nothing = held.to(torch.bfloat16)
        self.exchange.cross(nothing, held, stream, self.first, step.own, None, *x[:2], pairs=x.pairs)
        states, tapped = self._states(model), sorted(model.aux_hidden_state_layers)
        for i, layer in enumerate(model.layers):
            if read is not None and i + 1 == len(self.layers):
                return self._last_layer(layer, step, x, stream, read, share)
            meta, _, _, slots = get_attention_context(layer.self_attn.attn.layer_name)
            reader = readers[i + 1] if i + 1 < len(readers) else None
            place = tapped.index(i + 1) if i + 1 in tapped else None
            state = None if states is None or place is None else (place, step.first, max(step.own, 0))
            f, x, stream = self._layer(i, layer, step, x, stream, meta, positions, slots, reader, state)
            if state is not None:
                taps.append(states[:tokens, place * exchange.HIDDEN :][:, : exchange.HIDDEN])
            elif place is not None:
                taps.append(gather(stream.to(torch.bfloat16)))
        return gather(f)
