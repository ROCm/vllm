# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP1 decode top-k for long, unevenly distributed MXFP4 logits on gfx1250.

A concentrated high-score suffix can fill one of the regular filter's
per-split buffers even if the total candidate count fits in registers.
Use the first 4096 or more slots plus the filter overflow buffer to hold
8192 candidates per split. Map ranks back to split-local offsets.
The second kernel sees at most 8192 scores at once, independent of the
number of splits. Short rows and true sample misses use AITER routines.
"""

from functools import lru_cache

import torch
from aiter.ops.triton._gluon_kernels.gfx1250.topk.topk_decode import (
    _INT_MAX,
    _count_below,
    _lds_hist,
    _row_in_registers,
    _select_cands,
    _stream_select,
    _topk_decode_filter,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _rank_offsets(q, counts, active, stride, G: gl.constexpr):
    """Translate logical ranks into split-major storage, skipping empty splits."""
    prefix = 0
    offset = q
    for j in gl.static_range(G):
        n = gl.where(j < active, gl.load(counts + j), 0)
        offset = gl.where(q >= prefix, q - prefix + j * stride, offset)
        prefix += n
    return offset


@gluon.jit
def _pick_compact(
    counts, active, stride, slots, overflow, total, threshold, hist, sm, out,
    K: gl.constexpr, N: gl.constexpr, G: gl.constexpr,
):
    W: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout([N // (32 * W)], [32], [W], [0])
    q = gl.arange(0, N, layout=layout)
    valid = q < total
    # Long batches and rows with 9–16 splits can have only 4096
    # entries in the first tier, even though the full row still fits.
    # Logical 8192-slot blocks keep the local rank and split number
    # separate even if the rank crosses the physical first-tier stride.
    if N == 8192:
        packed = _rank_offsets(q, counts, active, 8192, G)
        block = packed >> 13
        rank = packed & 8191
        offset = block * stride + rank
        in_slots = valid & (rank < stride)
        extra = block * 4096 + rank - stride
        from_extra = valid & (rank >= stride)
        a = gl.amd.gfx1250.buffer_load(
            slots, gl.where(in_slots, offset, 0), mask=in_slots, other=0
        )
        b = gl.amd.gfx1250.buffer_load(
            overflow, gl.where(from_extra, extra, 0), mask=from_extra, other=0
        )
        pairs = gl.where(from_extra, b, a)
    else:
        offset = _rank_offsets(q, counts, active, stride, G)
        pairs = gl.amd.gfx1250.buffer_load(
            slots, gl.where(valid, offset, 0), mask=valid, other=0
        )
    _select_cands(pairs, valid, threshold, hist, sm, out, out, K, False)


@gluon.jit
def _merge_equal(
    counts, active, stride, slots, total, ties, out,
    K: gl.constexpr, G: gl.constexpr, GMAX: gl.constexpr,
):
    """Merge strict winners and the first K-total ties in original index order."""
    W: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout([K // (32 * W)], [32], [W], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    q = gl.arange(0, K, layout=layout)
    valid = q < total
    a = _rank_offsets(q, counts, active, stride, G)
    pair = gl.amd.gfx1250.buffer_load(
        slots, gl.where(valid, a, 0), mask=valid, other=0
    )
    ia = gl.where(valid, ((pair >> 32) & 0xFFFFFF).to(gl.int32), _INT_MAX)
    use_tie = q < K - total
    b = _rank_offsets(q, counts + GMAX, active, K, G)
    ib = gl.amd.gfx1250.buffer_load(
        ties, gl.where(use_tie, b, 0), mask=use_tie, other=0
    )
    ib = gl.where(use_tie, ib, _INT_MAX)
    first = gl.allocate_shared_memory(gl.int32, [K], shared)
    second = gl.allocate_shared_memory(gl.int32, [K], shared)
    first.store(ia)
    second.store(ib)
    gl.amd.gfx1250.buffer_store(ia, out, q + _count_below(second, ia, K, True), mask=valid)
    gl.amd.gfx1250.buffer_store(ib, out, q + _count_below(first, ib, K, True), mask=use_tie)


@gluon.jit
def _select_split_row(
    logits, lengths, indices, slot_ptr, extra_ptr, tie_ptr, table,
    stride_in, stride_out, width,
    K: gl.constexpr, G: gl.constexpr, GMAX: gl.constexpr, NSL: gl.constexpr,
    CHMIN: gl.constexpr, VEC: gl.constexpr, STREAM: gl.constexpr, num_warps: gl.constexpr,
):
    r = gl.program_id(0)
    length = gl.minimum(gl.maximum(gl.load(lengths + r), 0), width)
    row = logits + r.to(gl.int64) * stride_in
    out = indices + r.to(gl.int64) * stride_out
    if length <= K:
        lk: gl.constexpr = gl.BlockedLayout([K // (32 * num_warps)], [32], [num_warps], [0])
        q = gl.arange(0, K, layout=lk)
        gl.store(out + q, gl.where(q < length, q, -1))
    elif length <= 4096:
        _row_in_registers(row, length, out, out, K, 4096, VEC, False)
    elif length <= 8192:
        _row_in_registers(row, length, out, out, K, 8192, VEC, False)
    else:
        counts = table + r.to(gl.int64) * (2 * GMAX + 1)
        slots = slot_ptr + r.to(gl.int64) * NSL
        overflow = extra_ptr + r.to(gl.int64) * G * 4096
        active = gl.minimum(G, gl.cdiv(length, CHMIN))
        # AITER divides a row's slots by the next power of two above active.
        shift = NSL.bit_length() - 1 - gl.maximum(
            ((active - 1).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 126, 0
        )
        stride = 1 << shift
        table_layout: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
        j = gl.arange(0, GMAX, layout=table_layout)
        total = gl.sum(gl.where(j < active, gl.load(counts + j), 0), axis=0)
        equal = gl.sum(gl.where(j < active, gl.load(counts + GMAX + j), 0), axis=0)
        threshold = gl.load(counts + 2 * GMAX).to(gl.uint32, bitcast=True)
        hist, sm = _lds_hist(num_warps)
        if (total >= K) & (total <= 4096):
            _pick_compact(counts, active, stride, slots, overflow, total, threshold, hist, sm, out, K, 4096, G)
        elif (total > 4096) & (total <= 8192):
            _pick_compact(counts, active, stride, slots, overflow, total, threshold, hist, sm, out, K, 8192, G)
        elif (total < K) & (total + equal >= K):
            ties = tie_ptr + r.to(gl.int64) * G * K
            _merge_equal(counts, active, stride, slots, total, ties, out, K, G, GMAX)
        else:
            _stream_select(row, length, hist, sm, out, out, K, STREAM, False)


@lru_cache(maxsize=None)
def _scratch(device: torch.device):
    # One allocation per device shared across captured row counts.
    rows, blocks = 48, 512
    return (
        torch.empty((rows, 65536), dtype=torch.int64, device=device),
        torch.empty((blocks, 4096), dtype=torch.int64, device=device),
        torch.empty((blocks, 2048), dtype=torch.int32, device=device),
        torch.zeros((64, 65), dtype=torch.int32, device=device),
    )


def run_split_topk(
    logits: torch.Tensor, lengths: torch.Tensor, indices: torch.Tensor
):
    """Write ascending top-2048 indices for one DCP1 decode on one stream.

    As in AITER, concurrent calls on the same device must use separate scratch.
    The number of CTAs depends only on the captured row count. Lengths and the
    decision to fall back to a full row scan can change on graph replay.
    """
    rows, width = logits.shape
    # More CTAs reduce the impact of a few long rows in larger batches.
    budget = 512 if rows >= 36 else 256
    # Above 48 rows, halve the first tier per row and cap the number
    # of splits. Each split still has >=4096 slots and 4096 overflow
    # entries. The same backing allocations cover all graph shapes.
    splits = min(8, budget // rows) if rows > 48 else budget // rows
    # Activate a split per 8192 tokens on the larger grids. Short rows
    # leave the additional CTAs idle. This decision is dynamic on replay.
    chunk = 8192 if rows >= 36 else 4096
    nsl = 32768 if rows > 48 else 65536
    assert 1 <= splits <= 16 and 8192 < width < 1 << 24
    assert rows <= 64 and rows * nsl <= 48 * 65536 and rows * splits <= 512
    assert logits.dtype == torch.float32 and logits.stride(1) == 1
    assert indices.dtype == torch.int32 and indices.stride(1) == 1
    assert lengths.numel() == rows and lengths.is_contiguous()
    assert indices.shape[0] >= rows and indices.shape[1] >= 2048
    slots, overflow, ties, table = _scratch(logits.device)
    vec = 4 if width % 4 == 0 and logits.stride(0) % 4 == 0 else 1
    first = _topk_decode_filter[(splits, rows)](
        logits, lengths, slots, overflow, ties, table, logits.stride(0), 1, width,
        K=2048, CH=8192, CAP=16384, CHMIN=chunk, GMAX=32, NSL=nsl, VEC=vec,
        num_warps=16,
    )
    second = _select_split_row[(rows,)](
        logits, lengths, indices, slots, overflow, ties, table, logits.stride(0),
        indices.stride(0), width, K=2048, G=splits, GMAX=32, NSL=nsl,
        CHMIN=chunk, VEC=vec, STREAM=16384, num_warps=32,
    )
    return first, second
