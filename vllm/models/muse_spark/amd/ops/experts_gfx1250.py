# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts as whole experts on each rank: router, tables and rows in MXFP4, up and down
matrices, norm and weighted sum; picks the kernels by step size."""

import os
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.distributed as dist

from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.utils import refill_derived
from vllm.triton_utils import tl, triton

from ..stages import BARRIER_EVERY, FEED_FORWARD, MAX_ROWS, Routes, Rows, starts_early
from ..stages import FEW_ROWS as _EARLY_ROWS
from .expert_ahead_gfx1250 import ExpertAhead
from .experts_sum_gfx1250 import ExpertsSum
from .expert_down_gfx1250 import expert_down as own_expert_down
from .expert_down_gfx1250 import prepare as prepare_down
from .expert_layer_bf16_gfx1250 import PackedExpertLayer, check_places
from .expert_layer_gfx1250 import ExpertLayer
from .front_gfx1250 import (
    FEW_ROWS,
    LARGEST_PART,
    LOCAL_EXPERTS,
    MARKED_ROUTES,
    TOP_K,
    Front,
    RoutedRows,
    largest_part,
    route_table,
)
from .near_weights_gfx1250 import (
    DOWN,
    UP,
    in_aiter_order,
    note_put_back,
)

if TYPE_CHECKING:
    from ..model import MuseSparkModel, MuseSparkMoE
    from ..stages import DecodeBatch, Stages

try:
    from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op
except ImportError:
    _mxfp4_quant_op = None

logger = init_logger(__name__)

_MIN_BLOCK, _MAX_BLOCK = 256, 4096
_MX_BLOCK = 32
_FRONT_SIZE = 4096


@triton.jit
def _tables(
    ids_ptr,
    map_ptr,
    gather_ptr,
    row_ptr,
    count_ptr,
    hist_ptr,
    token_start_ptr,
    tile_start_ptr,
    tile_ptr,
    n_gates,
    max_tiles,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_LOG2: tl.constexpr,
):
    ex = tl.arange(0, BLOCK_E)
    emask = ex < E
    tl.store(count_ptr + ex, 0)
    tl.debug_barrier()
    g = tl.arange(0, BLOCK)
    gmask = g < n_gates
    ids = tl.load(ids_ptr + g, mask=gmask, other=-1)
    slot = tl.load(map_ptr + ids, mask=ids >= 0, other=-1)
    live = slot >= 0
    rank = tl.atomic_add(count_ptr + slot, 1, mask=live, sem="relaxed")
    tl.debug_barrier()
    hist = tl.where(emask, tl.load(count_ptr + ex), 0)
    base = tl.cumsum(hist, 0) - hist
    tiles = (hist + ((1 << TILE_LOG2) - 1)) >> TILE_LOG2
    tile_base = tl.cumsum(tiles, 0) - tiles
    n_live = tl.sum(hist, 0)
    n_tiles = tl.sum(tiles, 0)
    pos = tl.gather(base, tl.where(live, slot, 0), 0) + rank
    tl.store(gather_ptr + pos, g, mask=live)
    tl.store(row_ptr + g, tl.where(live, pos, -1), mask=gmask)
    tl.store(hist_ptr + ex, hist, mask=emask)
    tl.store(token_start_ptr + ex, base, mask=emask)
    tl.store(token_start_ptr + E, n_live)
    tl.store(tile_start_ptr + ex, tile_base, mask=emask)
    tl.store(tile_start_ptr + E, n_tiles)
    for b in range(0, max_tiles, 64):
        t = b + tl.arange(0, 64)
        tl.store(tile_ptr + t, -1, mask=(t >= n_tiles) & (t < max_tiles))
    most = tl.max(tiles, 0)
    done = 0
    for b in range(0, most):
        has = tiles > b
        n = has.to(tl.int32)
        tl.store(tile_ptr + done + tl.cumsum(n, 0) - n, (b << 16) + ex, mask=has)
        done += tl.sum(n, 0)


@triton.jit(
    do_not_specialize=["M", "max_tiles", "n_groups"],
    do_not_specialize_on_alignment=["real_ptr"],
)
def _route_and_quantize_kernel(
    part_ptr,
    bias_ptr,
    coef_ptr,
    ids_ptr,
    x_ptr,
    nw_ptr,
    q_ptr,
    qs_ptr,
    arrived_ptr,
    map_ptr,
    gather_ptr,
    row_ptr,
    count_ptr,
    hist_ptr,
    token_start_ptr,
    tile_start_ptr,
    tile_ptr,
    real_ptr,
    M,
    n_groups,
    max_tiles,
    eps,
    gain_center,
    multiplier,
    route_scale,
    division_eps,
    N: tl.constexpr,
    SPLITS: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PADDED: tl.constexpr,
    ROUTE_ROWS: tl.constexpr,
    D: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    INPUT_SCALE: tl.constexpr,
    QUANTIZE: tl.constexpr,
    HAS_REAL: tl.constexpr,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_LOG2: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_groups:
        t = pid - n_groups
        d = tl.arange(0, D)
        x = tl.load(x_ptr + t * D + d).to(tl.float32)
        if HAS_WEIGHT:
            w = tl.load(nw_ptr + d).to(tl.float32) + gain_center
            if INPUT_SCALE:
                x = x * w
        y = x * tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + eps)
        if HAS_WEIGHT and not INPUT_SCALE:
            y = y * w
        y = y.to(x_ptr.dtype.element_ty)
        if QUANTIZE:
            q, s = _mxfp4_quant_op(tl.reshape(y.to(tl.float32), [1, D]), D, 1, 32)
            code, scale = tl.arange(0, D // 2), tl.arange(0, D // 32)
            tl.store(q_ptr + t * (D // 2) + code, tl.reshape(q, [D // 2]))
            tl.store(qs_ptr + t * (D // 32) + scale, tl.reshape(s, [D // 32]))
        else:
            tl.store(q_ptr + t * D + d, y)
    else:
        rows = pid * ROUTE_ROWS + tl.arange(0, ROUTE_ROWS)
        row_mask = rows < M
        expert = tl.arange(0, N)
        offs = rows[:, None] * N + expert[None, :]
        logits = tl.load(part_ptr + offs, mask=row_mask[:, None], other=0.0)
        for s in tl.static_range(1, SPLITS):
            logits += tl.load(
                part_ptr + s * M * N + offs, mask=row_mask[:, None], other=0.0
            )
        score = tl.sigmoid(logits * multiplier)
        biased = score + tl.load(bias_ptr + expert)[None, :]
        slots = tl.arange(0, TOPK_PADDED)
        taken = tl.zeros([ROUTE_ROWS, N], dtype=tl.int1)
        ids = tl.zeros([ROUTE_ROWS, TOPK_PADDED], dtype=tl.int32)
        picked = tl.zeros([ROUTE_ROWS, TOPK_PADDED], dtype=tl.float32)
        total = tl.zeros([ROUTE_ROWS], dtype=tl.float32)
        for k in tl.static_range(TOPK):
            best = tl.argmax(tl.where(taken, -float("inf"), biased), axis=1)
            is_best = expert[None, :] == best[:, None]
            value = tl.sum(tl.where(is_best, score, 0.0), axis=1)
            taken = taken | is_best
            here = (slots == k)[None, :]
            ids = tl.where(here, best.to(tl.int32)[:, None], ids)
            picked = tl.where(here, value[:, None], picked)
            total = total + value
        coef = picked * (route_scale / (total + division_eps))[:, None]
        if HAS_REAL:
            real = (rows < tl.load(real_ptr))[:, None]
            ids = tl.where(real, ids, -1)
            coef = tl.where(real, coef, 0.0)
        at = rows[:, None] * TOPK + slots[None, :]
        mask = row_mask[:, None] & (slots < TOPK)[None, :]
        tl.store(ids_ptr + at, ids, mask=mask)
        tl.store(coef_ptr + at, coef, mask=mask)
        tl.debug_barrier()
        one = tl.arange(0, 1)
        before = tl.atomic_add(arrived_ptr + one, 1, sem="acq_rel", scope="gpu")
        if tl.sum(before, 0) == n_groups - 1:
            tl.store(arrived_ptr + one, 0)
            _tables(
                ids_ptr,
                map_ptr,
                gather_ptr,
                row_ptr,
                count_ptr,
                hist_ptr,
                token_start_ptr,
                tile_start_ptr,
                tile_ptr,
                M * TOPK,
                max_tiles,
                E,
                BLOCK_E,
                BLOCK,
                TILE_LOG2,
            )


class Sorted(NamedTuple):
    """The routes of a step in the order of this rank's experts."""

    gather: torch.Tensor
    row_of_route: torch.Tensor
    routing_data: Any


class Experts(NamedTuple):
    """This rank's experts of a layer, `[E, ...]` in the order of their local slots."""

    w13: torch.Tensor
    w2: torch.Tensor
    scale13: torch.Tensor | None = None
    scale2: torch.Tensor | None = None
    near: bool = False
    name: str = ""
    copies: int = 0

    def for_aiter(self, rows: int, path: str) -> "Experts":
        if not self.near:
            return self
        note_put_back(self.name, rows, path, self.w13, self.w2)
        up, down = in_aiter_order(self.w13, UP), in_aiter_order(self.w2, DOWN)
        return self._replace(w13=up, w2=down, near=False)


_ARRIVED: dict[torch.device, torch.Tensor] = {}


def _tile_log2(rows: int, four_bit: bool) -> int:
    if rows > 288:
        return 6
    return 4 if four_bit or rows <= 104 else 5


_AITER_TILES = {
    (16, 4096, "medium"): (128, 512, 2, 4),
    (16, 8192, "large"): (256, 256, 1, 4),
    (16, 8192, "xlarge"): (256, 256, 1, 4),
    (32, 8192, "xlarge"): (256, 256, 3, 4),
    (64, 4096, "xlarge"): (128, 512, 2, 4),
    (64, 8192, "xlarge"): (256, 256, 3, 4),
}
_AITER_BF16_TILES = {
    "bm16_swiglu_n8192_k4096_medium": (128, 64, 2, 4),
    "bm16_swiglu_n8192_k4096_xlarge": (128, 64, 2, 4),
    "bm16_n4096_k4096_medium2": (128, 64, 2, 4),
    "bm16_n4096_k4096_large": (128, 64, 2, 4),
    "bm16_n4096_k4096_xlarge": (128, 64, 2, 4),
    "bm32_swiglu_n8192_k4096_xlarge": (256, 64, 2, 4),
}
_PROMPT_TILES = {(64, 4096, "xlarge"): (256, 256, 2, 4)}


def _tune_aiter(
    tiles: dict[tuple[int, int, str], tuple[int, int, int, int]] = _AITER_TILES,
) -> None:
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from aiter.ops.triton.utils.moe_config_utils import get_moe_dispatch

    table = get_moe_dispatch("A4W4", get_arch(), "gluon")
    names = "block_n", "block_k", "num_buffers", "num_warps"
    for (routes, outputs, size), tile in tiles.items():
        table[f"bm{routes}_n{outputs}_k4096_{size}"] = dict(zip(names, tile))


def _tune_aiter_bf16() -> None:
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from aiter.ops.triton.utils.moe_config_utils import get_moe_dispatch

    table = get_moe_dispatch("A16W16", get_arch(), "gluon")
    names = "block_n", "block_k", "num_buffers", "num_warps"
    for key, tile in _AITER_BF16_TILES.items():
        table[key] = {**table[key.split("_")[0] + "_any"], **dict(zip(names, tile))}


def _compile_tall_bf16_tiles(experts: "Experts") -> None:
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData,
        RoutingData,
        _compute_expt_data_internal,
    )

    n_experts, inputs = experts.w13.shape[:2]
    for rows in (105, 137):
        n, height = rows * TOP_K, 1 << _tile_log2(rows, False)
        start, tile_start, tiles, *_ = _compute_expt_data_internal(
            n_experts, n, height, experts.w13.device
        )
        tiles.fill_(-1)
        ints = torch.zeros(n, dtype=torch.int32, device=tiles.device)
        x = torch.zeros(rows, inputs, dtype=torch.bfloat16, device=tiles.device)
        hist = ints[:n_experts]
        data = ExptData(hist, start, tile_start, tiles)
        data = RoutingData(height, None, hist, n_experts, TOP_K, data)
        expert_routes(x, None, Sorted(ints, ints, data), experts)


_OWN_DOWN_ROWS = 288


_PLAIN_ROWS = 128 if os.environ.get("VLLM_MUSE_PLAIN_ROUTES") != "0" else 0
_ONE_LAUNCH_ROWS = _EARLY_ROWS
_FETCH_ROWS = 16


def _own_down_height(rows: int, near: bool = False) -> int:
    if near:
        return 16 if rows <= 104 else 32 if rows <= 200 else 64
    return 16 if rows <= 64 else 32


def serves(rows: int, top_k: int, experts: int, hidden: int) -> bool:
    return (
        _mxfp4_quant_op is not None
        and 0 < rows <= MAX_ROWS
        and rows * top_k <= _MAX_BLOCK
        and top_k <= 16
        and experts == triton.next_power_of_2(experts)
        and hidden == triton.next_power_of_2(hidden)
    )


def route_and_quantize(
    router_partials: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    multiplier: float | None,
    division_eps: float | None,
    pooled: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    gain_center: float,
    input_scale: bool,
    expert_map: torch.Tensor,
    num_local_experts: int,
    quantize: bool = True,
    real: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, Routes, Sorted]:
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData,
        RoutingData,
        _compute_expt_data_internal,
    )

    if router_partials.dim() == 2:
        router_partials = router_partials.unsqueeze(0)
    splits, T, N = router_partials.shape
    D, E, dev = pooled.shape[1], num_local_experts, pooled.device
    assert serves(T, top_k, N, D) and pooled.shape[0] == T
    assert router_partials.dtype == torch.float32 and router_partials.is_contiguous()
    assert pooled.dtype == torch.bfloat16 and pooled.is_contiguous()
    assert expert_map.dtype == torch.int32 and expert_map.shape == (N,)
    assert expert_bias.dtype == torch.float32 and expert_bias.shape == (N,)
    n_gates, tile_log2 = T * top_k, _tile_log2(T, quantize)
    token_start, tile_start, tile_map, *_ = _compute_expt_data_internal(
        E, n_gates, 1 << tile_log2, dev
    )
    block_e = triton.next_power_of_2(E)
    ints = torch.empty(3 * n_gates + 2 * block_e, dtype=torch.int32, device=dev)
    gather, row, ids, count, hist = ints.split([n_gates] * 3 + [block_e] * 2)
    coef = torch.empty((T, top_k), dtype=torch.float32, device=dev)
    if quantize:
        q = torch.empty((T, D // 2), dtype=torch.uint8, device=dev)
        qs = torch.empty((T, D // _MX_BLOCK), dtype=torch.uint8, device=dev)
    else:
        q, qs = torch.empty_like(pooled), None
    if dev not in _ARRIVED:
        _ARRIVED[dev] = torch.zeros(64, dtype=torch.int32, device=dev)
    num_warps = 8
    groups = triton.cdiv(T, num_warps)
    _route_and_quantize_kernel[(groups + T,)](
        router_partials,
        expert_bias,
        coef,
        ids,
        pooled,
        pooled if norm_weight is None else norm_weight,
        q,
        q if qs is None else qs,
        _ARRIVED[dev],
        expert_map,
        gather,
        row,
        count,
        hist,
        token_start,
        tile_start,
        tile_map,
        expert_map if real is None else real,
        T,
        groups,
        tile_map.shape[0],
        norm_eps,
        gain_center,
        1.0 if multiplier is None else multiplier,
        route_scale,
        division_eps or 0.0,
        N=N,
        SPLITS=splits,
        TOPK=top_k,
        TOPK_PADDED=triton.next_power_of_2(top_k),
        ROUTE_ROWS=num_warps,
        D=D,
        HAS_WEIGHT=norm_weight is not None,
        INPUT_SCALE=input_scale and norm_weight is not None,
        QUANTIZE=quantize,
        HAS_REAL=real is not None,
        E=E,
        BLOCK_E=block_e,
        BLOCK=max(_MIN_BLOCK, triton.next_power_of_2(n_gates)),
        TILE_LOG2=tile_log2,
        num_warps=num_warps,
    )
    expt = ExptData(hist[:E], token_start, tile_start, tile_map)
    routing = RoutingData(1 << tile_log2, None, hist[:E], E, top_k, expt)
    routes = Routes(ids.view(T, top_k), coef)
    return q, qs, routes, Sorted(gather, row.view(T, top_k), routing)


def sort_routes(
    routes: Routes, expert_map: torch.Tensor, num_local_experts: int
) -> Sorted:
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
        _aiter_ep_sort,
    )

    picks = routes.picks
    none = torch.nn.functional.pad(expert_map, (0, 1), value=-1)
    ids = torch.where(picks < 0, expert_map.shape[0], picks)
    routing, gather, row, valid = _aiter_ep_sort(
        routes.coef, ids, none, num_local_experts, expert_map.shape[0], None
    )
    row = torch.where(valid.view_as(row) != 0, row, -1).view_as(picks)
    return Sorted(gather, row, routing)


def expert_routes(
    x: torch.Tensor,
    x_scale: torch.Tensor | None,
    order: Sorted,
    experts: Experts,
    prompt: bool = False,
) -> torch.Tensor:
    """`[T * K, H]` bf16: the unweighted output of each sorted route."""
    from aiter.ops.triton.moe.moe_op_gemm_a4w4 import moe_gemm_a4w4
    from aiter.ops.triton.moe.moe_op_gemm_a16w16 import moe_gemm_a16w16

    act: dict[str, Any] = dict(
        apply_swiglu=True, alpha=1.0, limit=None, swiglu_add_residual=False
    )
    data, experts = order.routing_data, experts.for_aiter(x.shape[0], "stock")
    if experts.scale13 is None:
        assert x.dtype == torch.bfloat16 and x_scale is None
        mid = moe_gemm_a16w16(
            x, experts.w13, routing_data=data, gather_indx=order.gather, **act
        )
        return moe_gemm_a16w16(mid, experts.w2, routing_data=data)
    assert x.dtype == torch.uint8 and x_scale is not None
    form: dict[str, Any] = dict(
        routing_data=data, preshuffle_weights=True, swizzle_mx_scale="GFX1250_SCALE"
    )
    mid, mid_scale = moe_gemm_a4w4(
        x,
        experts.w13,
        x_scale,
        experts.scale13,
        gather_indx=order.gather,
        out_mx_quant=True,
        **act,
        **form,
    )
    if not prompt:
        return moe_gemm_a4w4(mid, experts.w2, mid_scale, experts.scale2, **form)
    _tune_aiter(_PROMPT_TILES)
    try:
        return moe_gemm_a4w4(mid, experts.w2, mid_scale, experts.scale2, **form)
    finally:
        _tune_aiter({key: _AITER_TILES[key] for key in _PROMPT_TILES})


def expert_down(
    mid: torch.Tensor, mid_scale: torch.Tensor, data: Any, experts: Experts
) -> torch.Tensor:
    """The second matrix behind the front, from the activations of each sorted route."""
    from aiter.ops.triton.moe.moe_op_gemm_a4w4 import moe_gemm_a4w4

    if experts.near:
        n = mid_scale.shape[0]
        mid_scale = mid_scale.view(2, n, -1).transpose(0, 1).reshape(n, -1)
        rows = n // data.n_expts_act
        note_put_back(experts.name, rows, "down matrix", experts.w2)
        experts = experts._replace(w2=in_aiter_order(experts.w2, DOWN), near=False)
    return moe_gemm_a4w4(
        mid,
        experts.w2,
        mid_scale,
        experts.scale2,
        routing_data=data,
        preshuffle_weights=True,
        swizzle_mx_scale="GFX1250_SCALE",
    )


def _ready(rows: Rows) -> tuple[torch.Tensor, int] | None:
    return None if rows.tags is None else (rows.tags, rows.number)


class WholeExperts:
    """The experts of a decode step, each whole on one rank."""

    def __init__(self, stages: "Stages") -> None:
        self.stages, self.rank, self.copies = stages, get_tp_group().rank_in_group, 0
        self.tally: torch.Tensor | None = None
        self.sum: ExpertsSum | None = None
        if os.environ.get("VLLM_MUSE_EXPERTS_SUM") != "0":
            self.sum = ExpertsSum(torch.device("cuda", torch.cuda.current_device()))
        self.front: Front | None = None
        self.begun: torch.Tensor | None = None
        self.router_first = os.environ.get("VLLM_MUSE_ROUTER_FIRST") != "0"
        if os.environ.get("VLLM_MUSE_EXPERTS_FRONT") != "0":
            self.front = Front(torch.device("cuda", torch.cuda.current_device()))
        self.own_down = os.environ.get("VLLM_MUSE_EXPERTS_DOWN") != "0"
        if self.front is not None and self.own_down:
            prepare_down(torch.device("cuda", torch.cuda.current_device()))
            logger.info(
                "Muse experts: the gfx1250 down projection serves up to %d rows, and every step in "
                "layers laid out by die; AITER's kernel serves the rest",
                _OWN_DOWN_ROWS,
            )
        self.layer: ExpertLayer | None = None
        self.sum_marks = os.environ.get("VLLM_MUSE_SUM_MARKS") != "0"
        self.early = os.environ.get("VLLM_MUSE_EXPERTS_EARLY") != "0"
        self._early: dict[int | None, str | None] = {}
        self.fetch_rows = int(os.environ.get("VLLM_MUSE_FETCH_ROWS", _FETCH_ROWS))
        switch = os.environ.get("VLLM_MUSE_EXPERTS_ONE_LAUNCH") != "0"
        if switch and self.front is not None and self.own_down and self.sum is not None:
            self.layer = ExpertLayer(torch.device("cuda", torch.cuda.current_device()))
            logger.info(
                "Muse experts' tables, matrices and sum are one launch to %d rows",
                _ONE_LAUNCH_ROWS,
            )
        self.packed: PackedExpertLayer | None = None
        if self.front is not None and self.sum is not None:
            self.packed = PackedExpertLayer(torch.device("cuda", torch.cuda.current_device()))
        self.ahead: ExpertAhead | None = None
        self.picked: RoutedRows | None = None
        if self.layer is not None and os.environ.get("VLLM_MUSE_EXPERT_AHEAD") != "0":
            layers = len(stages.model.layers)
            self.ahead = ExpertAhead(torch.device("cuda", torch.cuda.current_device()), layers)

    def ring(self, copies: int) -> None:
        self.copies = copies
        if copies:
            self.tally = torch.zeros(64, dtype=torch.int32, device=torch.cuda.current_device())
        if copies and self.layer is not None and self.front is not None:
            self.layer.ring(copies, self.rank)
            if self.ahead is not None:
                self.ahead.ring(copies, self.rank)
        if copies and self.front is not None:
            self.front.numbers()
            if self.packed is not None:
                self.packed.ring(copies, self.rank)

    @staticmethod
    def norm_factor(moe: "MuseSparkMoE") -> torch.Tensor:
        norm = moe.post_expert_norm
        assert norm.has_weight and norm.applies_weight_before_norm
        if getattr(moe, "_expert_norm_factor", None) is None:
            weight = norm.weight.detach().float() + norm.fused_gain_center
            refill_derived(moe, "_expert_norm_factor", weight)
        return moe._expert_norm_factor

    @staticmethod
    def front_tables(moe: "MuseSparkMoE") -> tuple[torch.Tensor, torch.Tensor] | None:
        routed = moe.experts.routed_experts
        experts = routed.quant_method.moe_kernel.fused_experts.whole_experts(routed)
        return None if experts.scale13 is None else WholeExperts.route_tables(moe)

    @staticmethod
    def route_tables(moe: "MuseSparkMoE") -> tuple[torch.Tensor, torch.Tensor] | None:
        norm, router, dim = moe.pre_expert_norm, moe.moe_router, _FRONT_SIZE
        routed = moe.experts.routed_experts
        if not norm.has_weight or router.top_k != 8:
            return None
        if norm.applies_weight_before_norm or norm.weight.numel() != dim:
            return None
        if routed.local_num_experts != 64 or moe.num_experts != 256:
            return None
        if getattr(moe, "_front_norm", None) is None:
            weight = norm.weight.detach().float() + norm.fused_gain_center
            refill_derived(moe, "_front_norm", weight)
            table = route_table(router.expert_bias, routed._expert_map)
            refill_derived(moe, "_front_table", table)
        return moe._front_table, moe._front_norm

    def _routed(
        self, moe: "MuseSparkMoE", f: Rows, pooled: Rows, tables, plain: bool = False, copies: int = 0
    ) -> RoutedRows:
        assert self.front is not None
        router, rows = moe.moe_router, f.x.shape[0]
        planes = getattr(moe, "_router_planes", None)
        logits = None
        if planes is None:
            logits = moe._router_logits(f.x)
        elif self.begun is not f.x:
            self.front.scores(f.x, planes, self.stages.real, _ready(f), beside=True)
        self.begun = None
        routed = self.front.rows(
            logits,
            pooled.x[:rows],
            *tables,
            moe.pre_expert_norm.variance_epsilon,
            multiplier=router.router_output_multiplier or 1.0,
            factor=router.route_scale,
            division_eps=router.router_score_division_eps or 0.0,
            real=self.stages.real,
            pooled_ready=pooled.marks or _ready(pooled),
            beside=pooled.marks or pooled.tags is not None,
            plain=plain,
            copies=copies,
        )
        self.stages.keep(f, pooled, logits, routed)
        return routed

    def _plain_tables(self, moe: "MuseSparkMoE", rows: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if rows > _PLAIN_ROWS or self.front is None or getattr(moe, "_router_planes", None) is None:
            return None
        routed = moe.experts.routed_experts
        experts = routed.quant_method.moe_kernel.fused_experts.whole_experts(routed)
        return self.route_tables(moe) if experts.scale13 is None else None

    def _through_front(
        self, routed: RoutedRows, experts: Experts
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData

        assert self.front is not None
        rows = routed.picks.shape[0]
        height = 1 << _tile_log2(rows, True)
        act = self.front(
            routed, experts.w13, experts.scale13, tile_rows=height, near=experts.near
        )
        data = RoutingData(
            height,
            None,
            act.hist,
            act.hist.numel(),
            routed.picks.shape[1],
            ExptData(act.hist, act.start, act.count, act.tiles),
        )
        out = self.down(act, data, experts, rows)
        self.stages.keep(act)
        return out, act.row_of_route

    def _in_one_launch(
        self, moe: "MuseSparkMoE", routed: RoutedRows, experts: Experts, reader: Any
    ) -> Rows:
        assert self.layer is not None and experts.scale13 is not None
        assert experts.scale2 is not None
        codes = getattr(reader, "takes_codes", False)
        if marks := codes and self.sum_marks:
            logger.info_once("Muse experts' sums are their own marks")
        mixed, buffers = self.layer(
            routed,
            *(experts.w13, experts.scale13, experts.w2, experts.scale2),
            self.norm_factor(moe),
            moe.post_expert_norm.variance_epsilon,
            codes=codes,
            near=experts.near,
            marks=marks,
            lay=self.stages.kernels["boundary"].comm.take_used(),
            barrier=self.stages.keeps_barrier(moe.layer_idx),
            tally=self.tally,
        )
        self.stages.keep(buffers)
        self.picked = routed
        return mixed

    def crossed(self, layer: int, crossing: int) -> None:
        if crossing != FEED_FORWARD or self.ahead is None or not starts_early():
            return
        picked, self.picked = self.picked, None
        layers, experts = self.stages.model.layers, None
        if layer + 1 < len(layers):
            routed = layers[layer + 1].feed_forward.experts.routed_experts
            experts = routed.quant_method.moe_kernel.fused_experts.whole_experts(routed)
            if experts.scale13 is None:
                experts = None
        if experts is not None or picked is not None:
            logger.info_once("Muse experts: one a layer is read ahead, to %d rows", _ONE_LAUNCH_ROWS)
            self.ahead(layer, picked, experts)

    def starts_early(self, rows: int, batch: "DecodeBatch | None" = None) -> bool:
        if not self.early or not self.sum_marks or self.layer is None or rows > _ONE_LAUNCH_ROWS:
            return False
        block = None if batch is None else batch.kv_cache.shape[2]
        if block not in self._early:
            why = self._early[block] = self._needs_barriers(batch)
            if batch is not None:
                logger.info(
                    "Muse experts to %d rows: a barrier in every %s",
                    _ONE_LAUNCH_ROWS,
                    f"layer ({why})" if why else f"{BARRIER_EVERY}th layer",
                )
        return self._early[block] is None

    def _needs_barriers(self, batch: "DecodeBatch | None") -> str | None:
        kernels, layers = self.stages.kernels, self.stages.model.layers
        if len(layers) < 3 or any(x not in kernels for x in ("boundary", "dense", "attention")):
            return "stock code for a part of the layer"
        if not getattr(kernels.get("product"), "takes_codes", False):
            return "the unpooler takes no codes"
        if any(self.front_tables(x.feed_forward) is None for x in layers[1:-1]):
            return "layers with other experts"
        if batch is not None:
            users = kernels["attention"].parts_users(layers, batch.kv_cache)
            if any(b - a < BARRIER_EVERY for a, b in zip(users, users[1:])):
                return "attention's partial sums, one buffer for neighbouring layers"
        return None

    def agree(self, group: Any) -> None:
        attention = self.stages.kernels.get("attention")
        own = self.starts_early(1), None if attention is None else attention.forms()
        every: list = [None] * dist.get_world_size(group)
        dist.all_gather_object(every, own, group=group)
        if any(other != own for other in every):
            logger.warning("Muse experts: a barrier in every layer, the ranks differ: %s", every)
            self.early = False

    def lays_marks(self, layer: int, rows: int) -> bool:
        layers = self.stages.model.layers
        return (
            self.layer is not None
            and self.front is not None
            and rows <= _ONE_LAUNCH_ROWS
            and layer < len(layers)
            and self.front_tables(layers[layer].feed_forward) is not None
        )

    def new_step(self) -> None:
        self.begun = self.picked = None
        if self.front is not None:
            self.front.new_step()
        if self.layer is not None:
            self.layer.new_step()
        if self.packed is not None:
            self.packed.new_step()

    def begin(self, moe: "MuseSparkMoE", f: Rows) -> None:
        assert self.begun is None
        planes = getattr(moe, "_router_planes", None)
        if self.front is None or planes is None or not self.router_first:
            return
        if f.x.shape[0] > FEW_ROWS:
            return
        if self.front_tables(moe) is None and self._plain_tables(moe, f.x.shape[0]) is None:
            return
        logger.info_once("Muse router serves in front of the pooler to %d rows", FEW_ROWS)
        ahead = {}
        product = self.stages.kernels.get("product")
        if f.x.shape[0] <= self.fetch_rows and getattr(product, "takes_codes", False):
            logger.info_once("Muse router fetches the unpooler's weights to %d rows", self.fetch_rows)
            ahead["ahead"] = product.part(moe.unpooler)
        self.front.scores(f.x, planes, self.stages.real, _ready(f), **ahead)
        self.begun = f.x

    def down(self, act: Any, data: Any, experts: Experts, rows: int) -> torch.Tensor:
        near = experts.near
        if self.own_down and (near or rows <= _OWN_DOWN_ROWS):
            height = _own_down_height(rows, near)
            tables = act.codes, act.scales, act.hist
            weights = experts.w2, experts.scale2
            copies = act.hist.numel() - LOCAL_EXPERTS
            return own_expert_down(
                *tables, *weights, height, near=near, beside=act.marks is not None, copies=copies, rank=self.rank
            )
        assert act.marks is None
        return expert_down(act.codes, act.scales, data, experts)

    def down_waits(self, experts: Experts, rows: int) -> bool:
        return self.own_down and experts.near and rows * TOP_K <= MARKED_ROUTES

    def takes_router(self, moe: "MuseSparkMoE", rows: int) -> bool:
        return True

    def refusal(self, moe: "MuseSparkMoE", rows: int) -> str | None:
        kernel = moe.experts.routed_experts.quant_method.moe_kernel
        if not hasattr(kernel.fused_experts, "whole_experts"):
            return "a layer's experts are not whole"
        if not serves(
            rows, moe.top_k, moe.num_experts, moe.pre_expert_norm.weight.numel()
        ):
            return "size"
        return None

    def __call__(
        self,
        moe: "MuseSparkMoE",
        f: Rows,
        pooled: Rows,
        routes: Routes | None,
        reader: Any,
    ) -> Rows:
        if pooled.parts != 1:
            raise NotImplementedError(
                "Muse experts: the pooler's rows come in one part"
            )
        routed, router, norm = (
            moe.experts.routed_experts,
            moe.moe_router,
            moe.pre_expert_norm,
        )
        rows = f.x.shape[0]
        experts = routed.quant_method.moe_kernel.fused_experts.whole_experts(routed)
        tables = None if self.front is None else self.front_tables(moe)
        if tables is not None:
            one_launch = self.layer is not None and reader is not None and rows <= _ONE_LAUNCH_ROWS
            copies = experts.copies if one_launch else 0
            if copies:
                logger.info_once("Muse experts with a second place are dealt out to %d rows", _ONE_LAUNCH_ROWS)
            routed_rows = self._routed(moe, f, pooled, tables, copies=copies)
            picked = Routes(routed_rows.picks, routed_rows.coef)
            if one_launch:
                if router.capture_fn is not None:
                    router.capture_fn(picked.picks)
                return self._in_one_launch(moe, routed_rows, experts, reader)
            out, row_of_route = self._through_front(routed_rows, experts)
            return self._sum(moe, out, row_of_route, picked, reader)
        assert experts.scale13 is not None or not experts.copies, "no kernel deals BF16 experts out"
        if (tables := self._plain_tables(moe, rows)) is not None:
            from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData

            assert self.front is not None
            logger.info_once("Muse experts in BF16: the gfx1250 routing serves up to %d rows", _PLAIN_ROWS)
            weights = getattr(routed, "packed_experts", None)
            copies = routed.packed_copies if weights is not None and self.packed is not None else 0
            routed_rows = self._routed(moe, f, pooled, tables, plain=True, copies=copies)
            picked = Routes(routed_rows.picks, routed_rows.coef)
            if weights is not None and self.packed is not None:
                if router.capture_fn is not None:
                    router.capture_fn(picked.picks)
                logger.info_once("Muse experts in BF16: one launch, weights in 12.25 bits")
                eps, codes = moe.post_expert_norm.variance_epsilon, getattr(reader, "takes_codes", False)
                mixed, buffers = self.packed(
                    routed_rows, *weights, self.norm_factor(moe), eps, codes=codes, tally=self.tally
                )
                self.stages.keep(buffers)
                return mixed if reader is not None else Rows(mixed.x)
            tile_rows = 1 << _tile_log2(rows, False)
            to = self.front.tables(routed_rows, tile_rows)
            expt = ExptData(to.hist, to.start, to.tile_start, to.tiles)
            data = RoutingData(tile_rows, None, to.hist, to.hist.numel(), TOP_K, expt)
            order = Sorted(to.gather, to.row_of_route, data)
            out = expert_routes(routed_rows.codes, None, order, experts)
            self.stages.keep(to, out)
            return self._sum(moe, out, order.row_of_route, picked, reader)
        quantize = experts.scale13 is not None
        x, scale, picked, order = self._stock_routes(moe, f.x, pooled.x[:rows], quantize, self.stages.real)
        out = expert_routes(x, scale, order, experts)
        return self._sum(moe, out, order.row_of_route, picked, reader)

    @staticmethod
    def _stock_routes(moe: "MuseSparkMoE", x: torch.Tensor, pooled: torch.Tensor, quantize: bool, real: Any):
        routed, router, norm = moe.experts.routed_experts, moe.moe_router, moe.pre_expert_norm
        return route_and_quantize(
            moe._router_logits(x, reduce_splits=False).contiguous(),
            router.expert_bias,
            router.top_k,
            router.route_scale,
            router.router_output_multiplier,
            router.router_score_division_eps,
            pooled,
            norm.weight if norm.has_weight else None,
            norm.variance_epsilon,
            norm.fused_gain_center,
            norm.applies_weight_before_norm,
            routed._expert_map,
            routed.local_num_experts,
            quantize=quantize,
            real=real,
        )

    def warm_up(self, moe: "MuseSparkMoE", hidden: int) -> None:
        dev = moe.moe_router.expert_bias.device
        for rows in (256, 288, MAX_ROWS):
            x = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=dev)
            pooled = torch.zeros((rows, _FRONT_SIZE), dtype=torch.bfloat16, device=dev)
            for real in (None, torch.full((1,), rows, dtype=torch.int32, device=dev)):
                self._stock_routes(moe, x, pooled, False, real)

    def _sum(
        self,
        moe: "MuseSparkMoE",
        out: torch.Tensor,
        row_of_route: torch.Tensor,
        picked: Routes,
        reader: Any,
    ) -> Rows:
        if moe.moe_router.capture_fn is not None:
            moe.moe_router.capture_fn(picked.picks)
        norm = moe.post_expert_norm
        if self.sum is None or reader is None:
            return Rows(norm_and_sum(out, row_of_route, picked.coef, norm))
        self.stages.keep(out, row_of_route, picked)
        return self.sum(
            out,
            row_of_route,
            picked.coef,
            self.norm_factor(moe),
            norm.variance_epsilon,
            codes=getattr(reader, "takes_codes", False),
        )

    def ready_rows(
        self,
        moe: "MuseSparkMoE",
        x: torch.Tensor,
        x_scale: torch.Tensor | None,
        routes: Routes,
    ) -> torch.Tensor:
        routed = moe.experts.routed_experts
        experts = routed.quant_method.moe_kernel.fused_experts.whole_experts(routed)
        order = sort_routes(routes, routed._expert_map, routed.local_num_experts)
        out = expert_routes(x, x_scale, order, experts)
        return norm_and_sum(out, order.row_of_route, routes.coef, moe.post_expert_norm)


def norm_and_sum(
    rows: torch.Tensor,
    row_of_route: torch.Tensor,
    coef: torch.Tensor,
    norm: Any,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`[T, H]` bf16, one rounding: norm behind each expert and weighted sum."""
    if out is None:
        shape = (row_of_route.shape[0], rows.shape[-1])
        out = torch.empty(shape, dtype=rows.dtype, device=rows.device)
    return fused_post_expert_finalize(
        rows,
        norm.weight if norm.has_weight else None,
        coef,
        norm.variance_epsilon,
        norm.fused_gain_center,
        norm.applies_weight_before_norm,
        out,
        permuted_idx=row_of_route,
    )


def prepare(model: "MuseSparkModel", stages: "Stages") -> WholeExperts | None:
    """Every rank gives the same answer: it depends on the configuration only."""
    moe = model.layers[0].feed_forward
    parallel = moe.experts.routed_experts.moe_config.moe_parallel_config
    if not parallel.use_ep or parallel.tp_size > 1 or moe.is_sequence_parallel:
        return None
    if moe.pooler is None or moe.unpooler is None or moe.pre_expert_norm is None:
        return None
    _tune_aiter()
    _tune_aiter_bf16()
    for layer in model.layers:
        WholeExperts.norm_factor(layer.feed_forward)
        tables = WholeExperts.route_tables(layer.feed_forward)
        if tables is not None:
            check_places(layer.feed_forward.experts.routed_experts, tables[0])
    routed = moe.experts.routed_experts
    fused = routed.quant_method.moe_kernel.fused_experts
    if hasattr(fused, "whole_experts"):
        experts = fused.whole_experts(routed)
        if experts.scale13 is None:
            _compile_tall_bf16_tiles(experts)
    kernel = WholeExperts(stages)
    largest = max(
        largest_part(
            layer.feed_forward.router.weight,
            layer.pre_ffn_norm.weight.detach().float() + layer.pre_ffn_norm.fused_gain_center
            if layer.pre_ffn_norm.has_weight
            else torch.ones(1),
        )
        for layer in model.layers
    )
    if not largest < LARGEST_PART:
        logger.warning("Muse experts' front: off, router sums up to %g", largest)
        kernel.front = None
    from ..expert_copies import fill

    kernel.ring(fill(model))
    return kernel
