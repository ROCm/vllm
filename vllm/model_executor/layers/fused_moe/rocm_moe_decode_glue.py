# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Work around the expert GEMMs at decode sizes, in two launches. `decode_dispatch`: routes to
tile tables, rows to MXFP8. `finalize_routes`: RMSNorm of each expert's output, route weights and
the sum over the top k."""

import os
from dataclasses import dataclass
from typing import Any

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.triton_utils.launch_memo import relaunch

MAX_ROWS = 448
_MIN_BLOCK, _MAX_BLOCK = 256, 4096
_QUANT_COLS = 1024
_FINALIZE_COLS = 1024
_MX_BLOCK = 32
_ROW_WORDS = 16
KEEP_ROWS = 105
TALL_ROWS = 201
if os.environ.get("VLLM_ERGO_EXPERT_PASSES") == "0":
    KEEP_ROWS = TALL_ROWS = 1 << 30


def up_tile(num_tokens: int) -> int:
    """Routes a tile of the up kernel."""
    return 32 if num_tokens >= TALL_ROWS else 16


@triton.jit
def _quant_mxfp8(x, ROWS: tl.constexpr, GROUPS: tl.constexpr):
    amax = tl.max(tl.abs(x), axis=2)
    r = amax.to(tl.uint32, bitcast=True) + 0x200000
    e = ((r >> 23) & 0xFF).to(tl.int32)
    scale = tl.maximum(e - 8, 0)
    scale = tl.where((r >= 0x7F800000) & (e != 0), 254, scale)
    inv = tl.exp2((127 - scale).to(tl.float32))
    return (x * inv[:, :, None]).to(tl.float8e4nv), scale.to(tl.uint8)


@triton.jit(do_not_specialize=["max_tiles", "max_packed"])
def _dispatch_kernel(
    x_ptr,
    ids_ptr,
    map_ptr,
    qx_ptr,
    qs_ptr,
    gather_ptr,
    row_ptr,
    slot_ptr,
    seen_ptr,
    hist_ptr,
    token_start_ptr,
    tile_start_ptr,
    tile_ptr,
    packed_tile_ptr,
    n_gates,
    max_tiles,
    max_packed,
    stride_x,
    H: tl.constexpr,
    Q: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK: tl.constexpr,
    WORDS: tl.constexpr,
    TILE_LOG2: tl.constexpr,
    KEEP: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid > 0:
        tile = pid - 1
        cols: tl.constexpr = H // Q
        row = tile // cols
        c0 = (tile - row * cols) * Q
        offs = c0 + tl.arange(0, Q)
        x = tl.load(x_ptr + row.to(tl.int64) * stride_x + offs).to(tl.float32)
        q, s = _quant_mxfp8(tl.reshape(x, [1, Q // 32, 32]), 1, Q // 32)
        tl.store(qx_ptr + row.to(tl.int64) * H + offs, tl.reshape(q, [Q]))
        tl.store(
            qs_ptr + row * (H // 32) + c0 // 32 + tl.arange(0, Q // 32),
            tl.reshape(s, [Q // 32]),
        )
    else:
        ex = tl.arange(0, BLOCK_E)
        emask = ex < E
        words = tl.arange(0, BLOCK_E * WORDS)
        tl.store(seen_ptr + words, 0)
        tl.debug_barrier()
        g = tl.arange(0, BLOCK)
        gmask = g < n_gates
        ids = tl.load(ids_ptr + g, mask=gmask, other=-1)
        slot = tl.load(map_ptr + ids, mask=ids >= 0, other=-1)
        live = slot >= 0
        word, bit = slot * WORDS + (g // K >> 5), 1 << (g // K & 31)
        tl.atomic_or(seen_ptr + word, bit, mask=live, sem="relaxed")
        tl.debug_barrier()
        seen = tl.load(seen_ptr + words)
        many = tl.reshape(tldevice.popc(seen), [BLOCK_E, WORDS])
        hist = tl.sum(many, axis=1)
        front = tl.reshape(tl.cumsum(many, axis=1) - many, [BLOCK_E * WORDS])
        word = tl.where(live, word, 0)
        rank = tl.gather(front, word, 0) + tldevice.popc(tl.gather(seen, word, 0) & (bit - 1))
        base = tl.cumsum(hist, 0) - hist
        tiles = (hist + ((1 << TILE_LOG2) - 1)) >> TILE_LOG2
        full, rest = hist >> 4, hist & 15
        used = (hist > 0).to(tl.int32)
        some = (rest > 0).to(tl.int32)
        counts = tiles | full << 10 | some << 19 | used << 26
        sums = tl.cumsum(counts, 0) - counts
        total = tl.sum(counts, 0)
        tile_base = sums & 0x3FF
        full_base = (sums >> 10) & 0x1FF
        n_live = tl.sum(hist, 0)
        n_tiles = total & 0x3FF
        n_full = (total >> 10) & 0x1FF
        n_packed = n_full + ((total >> 19) & 0x7F)
        pos = tl.gather(base, tl.where(live, slot, 0), 0) + rank
        tl.store(gather_ptr + pos, g, mask=live)
        tl.store(row_ptr + g, tl.where(live, pos, -1), mask=gmask)
        tl.store(slot_ptr + g, slot, mask=gmask)
        tl.store(hist_ptr + ex, hist, mask=emask)
        tl.store(token_start_ptr + ex, base, mask=emask)
        tl.store(token_start_ptr + E, n_live)
        tl.store(tile_start_ptr + ex, tile_base, mask=emask)
        tl.store(tile_start_ptr + E, n_tiles)
        for b in range(0, max_packed, 64):
            t = b + tl.arange(0, 64)
            tl.store(tile_ptr + t, -1, mask=(t >= n_tiles) & (t < max_tiles))
            tl.store(packed_tile_ptr + t, -1, mask=(t >= n_packed) & (t < max_packed))
        most = tl.max(tiles, 0)
        shift = ((sums >> 26) & 1) << 4
        nth, pairs = tile_base, 0
        if most > 1:
            kinds = tl.cumsum(tiles << shift, 0)
            last = tl.max(kinds, 0)
            pairs = tl.minimum(last >> 16, last & 0xFFFF)
            nth = ((kinds - (tiles << shift)) >> shift) & 0xFFFF
        for b in range(0, most):
            at = tl.where(nth + b < pairs, 2 * (nth + b) + (shift >> 4), pairs + nth + b)
            tl.store(tile_ptr + at, (b << 16) + ex, mask=tiles > b)
        before = (rest[None, :] > rest[:, None]) | (
            (rest[None, :] == rest[:, None]) & (ex[None, :] < ex[:, None])
        )
        rest_at = n_full + tl.sum(before.to(tl.int32), axis=1)
        word = ex | (base << 12)
        if KEEP:
            word |= (hist > 16).to(tl.int32) << 7
        for b in range(0, tl.max(full, 0)):
            packed = word + ((15 << 8) | (b << 16))
            tl.store(packed_tile_ptr + full_base + b, packed, mask=full > b)
        packed = word + ((rest - 1) << 8) + (full << 16)
        tl.store(packed_tile_ptr + rest_at, packed, mask=rest > 0)


@triton.jit
def _finalize_routes_kernel(
    rows_ptr,
    w_ptr,
    tw_ptr,
    row_ptr,
    slot_ptr,
    out_ptr,
    eps,
    stride_out,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    H: tl.constexpr,
):
    t = tl.program_id(0)
    ks = tl.arange(0, BLOCK_K)
    kmask = ks < K
    row = tl.load(row_ptr + t * K + ks, mask=kmask, other=-1)
    slot = tl.load(slot_ptr + t * K + ks, mask=kmask, other=-1)
    tw = tl.load(tw_ptr + t * K + ks, mask=kmask, other=0.0).to(tl.float32)
    offs = tl.arange(0, H)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(K):
        r = tl.max(tl.where(ks == k, row, -1), 0)
        if r >= 0:
            s = tl.max(tl.where(ks == k, slot, -1), 0)
            c = tl.sum(tl.where(ks == k, tw, 0.0), 0)
            x = tl.load(rows_ptr + r.to(tl.int64) * H + offs).to(tl.float32)
            w = tl.load(w_ptr + s.to(tl.int64) * H + offs).to(tl.float32)
            y = x * tl.rsqrt(tl.sum(x * x, axis=0) / H + eps) * w
            acc += y.to(out_ptr.dtype.element_ty).to(tl.float32) * c
    tl.store(
        out_ptr + t.to(tl.int64) * stride_out + offs, acc.to(out_ptr.dtype.element_ty)
    )


@triton.jit
def _finalize_blocks_kernel(
    rows_ptr,
    sq_ptr,
    w_ptr,
    tw_ptr,
    row_ptr,
    slot_ptr,
    out_ptr,
    eps,
    stride_out,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    SQ: tl.constexpr,
):
    t = tl.program_id(0)
    ks = tl.arange(0, BLOCK_K)
    kmask = ks < K
    row = tl.load(row_ptr + t * K + ks, mask=kmask, other=-1)
    slot = tl.load(slot_ptr + t * K + ks, mask=kmask, other=-1)
    tw = tl.load(tw_ptr + t * K + ks, mask=kmask, other=0.0).to(tl.float32)
    offs = tl.program_id(1) * COLS + tl.arange(0, COLS)
    acc = tl.zeros([COLS], dtype=tl.float32)
    for k in tl.static_range(K):
        r = tl.max(tl.where(ks == k, row, -1), 0)
        s = tl.max(tl.where(ks == k, slot, -1), 0)
        c = tl.sum(tl.where(ks == k, tw, 0.0), 0)
        here = r >= 0
        x = tl.load(rows_ptr + r.to(tl.int64) * H + offs, mask=here, other=0.0)
        w = tl.load(w_ptr + s.to(tl.int64) * H + offs, mask=here, other=0.0)
        sq = tl.load(sq_ptr + r * SQ + tl.arange(0, SQ), mask=here, other=1.0)
        y = x.to(tl.float32) * tl.rsqrt(tl.sum(sq, axis=0) / H + eps)
        y = y * w.to(tl.float32)
        acc += y.to(out_ptr.dtype.element_ty).to(tl.float32) * c
    tl.store(
        out_ptr + t.to(tl.int64) * stride_out + offs, acc.to(out_ptr.dtype.element_ty)
    )


@dataclass(slots=True)
class DecodeDispatch:
    rows: torch.Tensor
    scales: torch.Tensor
    gather_idx: torch.Tensor
    row_of_route: torch.Tensor
    slot_of_route: torch.Tensor
    routing_data: Any
    packed_tiles: torch.Tensor
    places: torch.Tensor | None = None


def serves(num_tokens: int, top_k: int, hidden: int, num_experts: int) -> bool:
    """`num_experts` counts all ranks' experts: it sets AITER's tile height."""
    return (
        0 < num_tokens <= MAX_ROWS
        and num_tokens * top_k <= min(16 * num_experts, _MAX_BLOCK)
        and hidden % _QUANT_COLS == 0
        and hidden == triton.next_power_of_2(hidden)
        and top_k <= 16
    )


def decode_dispatch(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    num_local_experts: int,
    quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    rank: int | None = None,
    ring: tuple[int, torch.Tensor] | None = None,
) -> DecodeDispatch:
    if ring is not None and quantized is None:
        from aiter.ops.triton.quant import dynamic_mxfp8_quant

        quantized = dynamic_mxfp8_quant(x, quant_dtype=torch.float8_e4m3fn)
    if rank is not None and quantized is not None:
        return _tables_alone(topk_ids, num_local_experts, quantized, rank, ring)
    if not relaunch.serves(x.shape[0]):
        return _launch_dispatch(x, topk_ids, expert_map, num_local_experts, quantized)
    from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData

    (T, K), E = topk_ids.shape, num_local_experts

    given = quantized or ()

    def launch(x, topk_ids, expert_map, *given):
        d = _launch_dispatch(x, topk_ids, expert_map, E, given or None)
        e = d.routing_data.expt_data
        tables = (e.hist, e.token_offs_raw, e.token_offs_pad, e.block_pid_map)
        rows = () if given else (d.rows, d.scales)
        rows += (d.gather_idx, d.row_of_route, d.slot_of_route)
        return (*rows, d.packed_tiles, *tables)

    def written(out):
        i = 0 if given else 2
        gather, hist = out[i], out[i + 4]
        return (*out[:i], gather[: int(hist.sum())], *out[i + 1 :])

    key = ("decode_dispatch", E, quantized is None)
    *rows, packed, hist, raw, pad, tile_map = relaunch(
        key, launch, x, topk_ids, expert_map, *given, written=written
    )
    rows = (*given, *rows)
    expt = ExptData(hist, raw, pad, tile_map)
    routing = up_routing(RoutingData(up_tile(T), None, hist, E, K, expt), T)
    return DecodeDispatch(*rows, routing, packed)


def _tables_alone(ids: torch.Tensor, E: int, quantized, rank: int, ring) -> DecodeDispatch:
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData,
        RoutingData,
        _compute_expt_data_internal,
    )

    from .rocm_moe_tables_gfx1250 import tables

    (T, K), dev = ids.shape, ids.device
    tile = up_tile(T)
    first, first_tile, tiles, *_ = _compute_expt_data_internal(E, T * K, tile, dev)
    packed = torch.empty_like(_compute_expt_data_internal(E, T * K, 16, dev)[2])
    sizes = [T * K] * 3 + [E, 0 if ring is None else 256]
    ints = torch.empty(sum(sizes), dtype=torch.int32, device=dev)
    gather, row, slot, hist, places = ints.split(sizes)
    outputs = gather, row, slot, hist, first, first_tile, tiles, packed
    dealt = None if ring is None else (ring[0], places, ring[1])
    tables(ids, outputs, tile, T >= KEEP_ROWS, rank, dealt)
    routing = RoutingData(tile, None, hist, E, K, ExptData(hist, first, first_tile, tiles))
    return DecodeDispatch(
        *quantized,
        gather_idx=gather,
        row_of_route=row.view(T, K),
        slot_of_route=slot.view(T, K),
        routing_data=up_routing(routing, T),
        packed_tiles=packed,
        places=None if ring is None else places,
    )


def up_routing(routing, num_tokens: int, arriving: bool = False):
    routing.tiles_arrive = arriving
    routing.tiles_by_half = True
    routing.keep_shared = num_tokens >= KEEP_ROWS
    return routing


def _launch_dispatch(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    num_local_experts: int,
    quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> DecodeDispatch:
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData,
        RoutingData,
        _compute_expt_data_internal,
    )

    T, K = topk_ids.shape
    H = x.shape[1]
    E = num_local_experts
    n_gates = T * K
    block_m = up_tile(T)
    dev = x.device
    assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
    assert x.stride(1) == 1
    token_start, tile_start, tile_map, *_ = _compute_expt_data_internal(
        E, n_gates, block_m, dev
    )
    block_e = triton.next_power_of_2(E)
    sizes = [n_gates] * 3 + [block_e * _ROW_WORDS, block_e]
    ints = torch.empty(sum(sizes), dtype=torch.int32, device=dev)
    gather, row, slot, seen, hist = ints.split(sizes)
    if quantized is None:
        q = torch.empty(T, H, dtype=torch.float8_e4m3fn, device=dev)
        qs = torch.empty(T, H // _MX_BLOCK, dtype=torch.uint8, device=dev)
    else:
        q, qs = quantized
        assert q.shape == (T, H) and qs.shape == (T, H // _MX_BLOCK)
    max_packed = _compute_expt_data_internal(E, n_gates, 16, dev)[2].shape[0]
    assert tile_map.shape[0] <= max_packed < 1024
    packed_tiles = torch.empty(max_packed, dtype=torch.int32, device=dev)
    groups = 1 + (T * (H // _QUANT_COLS) if quantized is None else 0)
    _dispatch_kernel[(groups,)](
        x,
        topk_ids,
        expert_map,
        q,
        qs,
        gather,
        row,
        slot,
        seen,
        hist,
        token_start,
        tile_start,
        tile_map,
        packed_tiles,
        n_gates,
        tile_map.shape[0],
        max_packed,
        x.stride(0),
        H=H,
        Q=_QUANT_COLS,
        E=E,
        K=K,
        BLOCK_E=block_e,
        BLOCK=max(_MIN_BLOCK, triton.next_power_of_2(n_gates)),
        WORDS=_ROW_WORDS,
        TILE_LOG2=block_m.bit_length() - 1,
        KEEP=T >= KEEP_ROWS,
        num_warps=4,
    )
    expt = ExptData(hist[:E], token_start, tile_start, tile_map)
    return DecodeDispatch(
        rows=q,
        scales=qs,
        gather_idx=gather,
        row_of_route=row.view(T, K),
        slot_of_route=slot.view(T, K),
        routing_data=up_routing(RoutingData(block_m, None, hist[:E], E, K, expt), T),
        packed_tiles=packed_tiles,
    )


def finalize_routes(
    rows: torch.Tensor,
    norm_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    row_of_route: torch.Tensor,
    slot_of_route: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    square_sums: torch.Tensor | None = None,
) -> torch.Tensor:
    if square_sums is None or not relaunch.serves(out.shape[0]):
        args = (rows, norm_scale, topk_weights, row_of_route, slot_of_route, eps, out)
        return _launch_finalize(*args, square_sums)

    def launch(rows, scale, weights, row, slot, out, squares):
        return _launch_finalize(rows, scale, weights, row, slot, eps, out, squares)

    args = (rows, norm_scale, topk_weights, row_of_route, slot_of_route, out)
    return relaunch(("finalize_blocks", eps), launch, *args, square_sums)


def _launch_finalize(
    rows: torch.Tensor,
    norm_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    row_of_route: torch.Tensor,
    slot_of_route: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    square_sums: torch.Tensor | None = None,
) -> torch.Tensor:
    T, K = topk_weights.shape
    H = rows.shape[-1]
    assert rows.stride(-1) == 1 and rows.stride(0) == H
    assert norm_scale.shape[-1] == H and norm_scale.is_contiguous()
    assert topk_weights.is_contiguous() and out.stride(1) == 1
    if square_sums is not None:
        assert square_sums.is_contiguous()
        _finalize_blocks_kernel[(T, H // _FINALIZE_COLS)](
            rows,
            square_sums,
            norm_scale,
            topk_weights,
            row_of_route,
            slot_of_route,
            out,
            eps,
            out.stride(0),
            K=K,
            BLOCK_K=triton.next_power_of_2(K),
            H=H,
            COLS=_FINALIZE_COLS,
            SQ=square_sums.shape[1],
            num_warps=4,
        )
        return out
    _finalize_routes_kernel[(T,)](
        rows,
        norm_scale,
        topk_weights,
        row_of_route,
        slot_of_route,
        out,
        eps,
        out.stride(0),
        K=K,
        BLOCK_K=triton.next_power_of_2(K),
        H=H,
        num_warps=8,
    )
    return out
