# SPDX-License-Identifier: MIT
# Adapted from ROCm/aiter 00e2e4fd3, gfx1250/attention/mxfp4_mqa_logits.py.
# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Split-major paged MXFP4 logits for heterogeneous K3 verification batches.

AITER's batch-first launch puts consecutive splits of a request a full
batch apart in the dispatch grid. For batches of four or eight, this can
concentrate a long request on a subset of the GPU. Make the split the
fastest-moving grid dimension. Every page retains its original request,
score arithmetic and token indices. Launch shape is fixed on graph replay.
"""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx1250.attention.fp8_mqa_logits import (
    _bases3,
    _fp32_leaves,
    _head_sum_fp32,
    _iota3,
)
from aiter.ops.triton._gluon_kernels.gfx1250.attention.mxfp4_mqa_logits import (
    _page_descs,
)


@gluon.jit
def _first_pages(bt_row, max_blocks, pid_s, step, lane):
    t = gl.minimum(pid_s + lane * step, max_blocks - 1)
    first = gl.load(bt_row + t)
    t = gl.minimum(pid_s + (lane + 32) * step, max_blocks - 1)
    return first, gl.load(bt_row + t)


@gluon.jit
def _k3_mxfp4_split_major(
    q_ptr,
    kv_ptr,
    weights_ptr,
    ctx_ptr,
    block_tables_ptr,
    logits_ptr,
    q_scale_ptr,
    stride_q_b: gl.int32,
    stride_blk: gl.int32,
    stride_bt: gl.int32,
    stride_logits: gl.int32,
    max_blocks: gl.int32,
    num_blocks: gl.int32,
    max_model_len: gl.int32,
    num_kv_splits: gl.int32,
    NEXT_N: gl.constexpr,
    REQUESTS: gl.constexpr,
):
    H: gl.constexpr = 32
    D: gl.constexpr = 64
    PAGE: gl.constexpr = 64
    BM: gl.constexpr = 2
    SUB_N: gl.constexpr = 32
    NB: gl.constexpr = 4
    NW: gl.constexpr = 4
    MW: gl.constexpr = BM * H
    mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 128],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(MW // 16, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    op: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 64],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(MW // 16, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op, k_width=16)
    k_l: gl.constexpr = gl.SliceLayout(0, dot_b)
    sc_b: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_b, [NW, SUB_N, 4])
    ks_l: gl.constexpr = gl.SliceLayout(0, sc_b)

    group = gl.program_id(1)
    pid_s = gl.program_id(0)
    if REQUESTS:
        # Divide the fixed grid among requests using the final token length
        # as a hint. Reserve CTAs even if the final row is inactive. The
        # actual page count below uses the maximum over all verification rows.
        pid = group * num_kv_splits + pid_s
        reserve = gl.minimum(num_kv_splits, 8)
        span = (num_kv_splits - reserve) * REQUESTS
        total = 0
        for j in gl.static_range(REQUESTS):
            last = gl.load(ctx_ptr + j * NEXT_N + NEXT_N - 1)
            total += gl.cdiv(gl.minimum(gl.maximum(last, 1), max_model_len), 256)
        b = 0
        count = 0
        offset = 0
        prior = 0
        prefix = 0
        for j in gl.static_range(REQUESTS):
            last = gl.load(ctx_ptr + j * NEXT_N + NEXT_N - 1)
            prefix += gl.cdiv(gl.minimum(gl.maximum(last, 1), max_model_len), 256)
            end = reserve * (j + 1) + (prefix * span) // total
            b = gl.where(pid >= prior, j, b)
            count = gl.where(pid >= prior, end - prior, count)
            offset = gl.where(pid >= prior, prior, offset)
            prior = end
        num_kv_splits = count
        pid_s = pid - offset
    else:
        b = group
    bt_row = block_tables_ptr + b.to(gl.int64) * stride_bt
    id_l: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    lane = gl.arange(0, 32, layout=id_l)
    if not REQUESTS:
        id_cur, id_nxt = _first_pages(bt_row, max_blocks, pid_s, num_kv_splits, lane)
    # Q [NW, BM * 32, 64] (WMMA A), its e8m0 scales and the weights; padding rows repeat
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op, k_width=16)
    q_m = _iota3(MW, dot_a, 1)
    q_n = gl.minimum(_iota3(NW, dot_a, 0) * BM + q_m // H, NEXT_N - 1)
    q_off = b.to(gl.int64) * stride_q_b + (q_n * H + q_m % H) * D
    mfma_q = gl.load(q_ptr + q_off + _iota3(D, dot_a, 2))
    sc_a: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_a, [NW, MW, 4])
    s_m = _iota3(MW, sc_a, 1)
    s_n = gl.minimum(_iota3(NW, sc_a, 0) * BM + s_m // H, NEXT_N - 1)
    s_off = ((b * NEXT_N + s_n) * H + s_m % H) * 4 + _iota3(4, sc_a, 2)
    q_sc = gl.load(q_scale_ptr + s_off)
    m_m = _iota3(MW, mma, 1)
    w_n = gl.minimum(_iota3(NW, mma, 0) * BM + m_m // H, NEXT_N - 1)
    w = gl.load(weights_ptr + (b * NEXT_N + w_n) * H + m_m % H)
    ctx = 0
    ctx_lo = max_model_len
    for n in gl.static_range(NEXT_N):
        c_n = gl.load(ctx_ptr + b * NEXT_N + n)
        ctx = gl.maximum(ctx, c_n)
        ctx_lo = gl.minimum(ctx_lo, c_n)
    ctx = gl.minimum(gl.maximum(ctx, 0), max_model_len)
    n_tiles = gl.cdiv(ctx, PAGE)
    if REQUESTS:
        # Adjacent splits cover disjoint contiguous intervals. Assign one
        # extra page to the first remainder splits to cover the exact tail.
        steps = n_tiles // num_kv_splits
        extra = n_tiles - steps * num_kv_splits
        n_my = steps + (pid_s < extra).to(gl.int32)
        pid_s = pid_s * steps + gl.minimum(extra, pid_s)
        num_kv_splits = 1
    else:
        n_my = gl.cdiv(gl.maximum(n_tiles - pid_s, 0), num_kv_splits)

    if n_my > 0:  # splits past the context do nothing
        if REQUESTS:
            id_cur, id_nxt = _first_pages(bt_row, max_blocks, pid_s, num_kv_splits, lane)
        k_sl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[D, 16]], [PAGE, D], [1, 0]
        )
        k_smem = gl.allocate_shared_memory(gl.uint8, [NB, PAGE, D], k_sl)
        s_sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
        s_smem = gl.allocate_shared_memory(gl.uint8, [NB, PAGE, 4], s_sl)
        for j in gl.static_range(NB):
            page = gl.sum(gl.where(lane == j, id_cur, 0), axis=0)
            page = gl.minimum(gl.maximum(page, 0), num_blocks - 1)
            kd, sd = _page_descs(kv_ptr, page, stride_blk, PAGE, k_sl, s_sl)
            gl.amd.gfx1250.tdm.async_load(kd, [0, 0], k_smem.index(j), pred=j < n_my)
            gl.amd.gfx1250.tdm.async_load(sd, [0, 0], s_smem.index(j), pred=j < n_my)

        z = gl.zeros([NW, MW, SUB_N], gl.int32, mma)
        wl, col_r, row_r = _fp32_leaves(w, z, BM)
        row_c = gl.minimum(row_r, NEXT_N - 1)
        row_ctx = gl.load(ctx_ptr + b * NEXT_N + row_c)
        kv0 = pid_s * PAGE  # keys are kv0 + cb, cb = i * S * PAGE + step offset
        # store keys [kv0 + cb + col] < row_ctx of real rows; compare the step base cb directly
        hi = gl.where(row_r < NEXT_N, gl.minimum(row_ctx, ctx), 0) - kv0 - col_r
        # steps below this base lie inside every row's context: only the padding rows masked
        cb_full = gl.minimum(ctx_lo, ctx) - kv0 - SUB_N
        real = row_r < NEXT_N
        o_base = logits_ptr + (b * NEXT_N).to(gl.int64) * stride_logits + kv0
        o_offs = row_c * stride_logits + col_r
        gl.amd.gfx1250.tdm.async_wait(2 * (NB - 1))

        k_bcast = gl.zeros([NW, D, SUB_N], gl.uint8, dot_b)
        ks_bcast = gl.zeros([NW, SUB_N, 4], gl.uint8, sc_b)
        k_cur = k_smem.index(0).slice(0, SUB_N).permute([1, 0]).load(layout=k_l)
        ks_cur = s_smem.index(0).slice(0, SUB_N).load(layout=ks_l)
        for i in range(n_my):
            buf = i % NB
            for sn in gl.static_range(PAGE // SUB_N):
                gl.amd.hint.sched_barrier()
                k3, _k = gl.broadcast(gl.expand_dims(k_cur, 0), k_bcast)
                ks3, _ks = gl.broadcast(gl.expand_dims(ks_cur, 0), ks_bcast)
                acc = gl.zeros([NW, MW, SUB_N], gl.float32, mma)
                s_cur = gl.amd.gfx1250.wmma_scaled(
                    mfma_q, q_sc, "e2m1", k3, ks3, "e2m1", acc
                )
                cb = i * num_kv_splits * PAGE + sn * SUB_N
                if (sn + 1) * SUB_N < PAGE:
                    k_next = k_smem.index(buf).slice((sn + 1) * SUB_N, SUB_N)
                    ks_next = s_smem.index(buf).slice((sn + 1) * SUB_N, SUB_N)
                else:
                    # page i + 1 has landed; refill this slot with page i + NB
                    gl.amd.gfx1250.tdm.async_wait(2 * (NB - 2))
                    nb = i + NB  # its id: lane nb & 31 of the current chunk
                    if (nb & 31) == 0:
                        id_cur = id_nxt
                        t = gl.minimum(
                            pid_s + (nb + 32 + lane) * num_kv_splits, max_blocks - 1
                        )
                        id_nxt = gl.load(bt_row + t)
                    page = gl.sum(gl.where(lane == (nb & 31), id_cur, 0), axis=0)
                    page = gl.minimum(gl.maximum(page, 0), num_blocks - 1)
                    kd, sd = _page_descs(kv_ptr, page, stride_blk, PAGE, k_sl, s_sl)
                    gl.amd.gfx1250.tdm.async_load(
                        kd, [0, 0], k_smem.index(buf), pred=i + NB < n_my
                    )
                    gl.amd.gfx1250.tdm.async_load(
                        sd, [0, 0], s_smem.index(buf), pred=i + NB < n_my
                    )
                    k_next = k_smem.index((i + 1) % NB).slice(0, SUB_N)
                    ks_next = s_smem.index((i + 1) % NB).slice(0, SUB_N)
                k_cur = k_next.permute([1, 0]).load(layout=k_l)
                ks_cur = ks_next.load(layout=ks_l)
                red = _head_sum_fp32(
                    gl.reshape(s_cur, [NW * MW, SUB_N]), wl, NW * BM, SUB_N
                )
                if cb <= cb_full:
                    gl.amd.cdna4.buffer_store(
                        red, ptr=o_base + cb, offsets=o_offs, mask=real
                    )
                else:
                    st_mask = (cb >= -col_r) & (cb < hi)
                    gl.amd.cdna4.buffer_store(
                        red, ptr=o_base + cb, offsets=o_offs, mask=st_mask
                    )
        gl.amd.gfx1250.tdm.async_wait(0)


def launch_split_logits(q, q_scale, kv_cache, weights, lengths, block_table, out):
    """Write valid logits into the caller's existing decode workspace."""
    batch, next_n = q.shape[:2]
    rows, width = out.shape
    assert 3 <= batch <= 8 and next_n in (6, 8)
    assert rows == batch * next_n and out.dtype == torch.float32
    assert q.shape[2:] == (32, 64) and q.dtype == torch.uint8 and q.is_contiguous()
    assert q_scale.shape == (batch, next_n, 32, 4)
    assert q_scale.dtype == torch.uint8 and q_scale.is_contiguous()
    assert kv_cache.shape[1:] == (64, 1, 68) and kv_cache.dtype == torch.uint8
    assert kv_cache.stride(1) == 68 and kv_cache.stride(-1) == 1
    assert weights.shape == (rows, 32) and weights.is_contiguous()
    assert weights.dtype == torch.float32 and lengths.dtype == torch.int32
    assert lengths.numel() == rows and lengths.is_contiguous()
    assert block_table.shape[0] >= batch and block_table.stride(1) == 1
    assert block_table.shape[1] > 0 and kv_cache.shape[0] > 0
    assert out.stride(1) == 1 and width > 0
    # More splits cover the longer tail of larger, uneven batches.
    budget = 3072 if batch >= 6 else 1280
    # Bound weighted prefix * span comfortably inside signed i32.
    weighted = rows == 48 and width <= 1 << 24
    if weighted:
        budget = 1536
    splits = min((budget + batch - 1) // batch, (width + 63) // 64)
    return _k3_mxfp4_split_major[(splits, batch)](
        q, kv_cache, weights, lengths, block_table, out, q_scale,
        q.stride(0), kv_cache.stride(0), block_table.stride(0), out.stride(0),
        block_table.shape[1], kv_cache.shape[0], width, splits,
        NEXT_N=next_n, REQUESTS=batch if weighted else 0, num_warps=4,
    )
