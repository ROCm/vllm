# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 Kimi-K3.1 DCP decode ops: fused score merge, empty-shard mask,
head-major LSE combine, and query all-gather unpack.

All kernels are zero-spill, CUDA-graph safe, and have bounded loops with zero
cross-workgroup spin-waits.
"""

import torch
import triton
from aiter.ops.triton._gluon_kernels.gfx1250.topk.topk_decode import (
    _INT_MAX,
    _kth_fast,
    _lds_hist,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

from vllm.triton_utils import tl

_MERGE_WARPS = 16


@gluon.jit
def _dcp_ukey(x):
    """Unsigned order key matching rocm_aiter_mla_sparse._score_key (NaN < -inf)."""
    bits = x.to(gl.int32, bitcast=True)
    signed = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    signed = gl.where((bits & 0x7FFFFFFF) > 0x7F800000, -2147483648, signed)
    return (signed ^ -2147483648).to(gl.uint32, bitcast=True)


@gluon.jit
def _dsa_dcp_merge_select_kernel(
    scores_ptr,  # fp32 [W_DCP, rows, K] contiguous from dim=0 all_gather
    local_ptr,  # int32 [rows, K] this rank's local top-K indices (-1 invalid)
    req_id_ptr,  # int32 [rows]
    bt_ptr,  # int32 [num_reqs, max_blocks]
    out_ptr,  # int32 [rows, K] compacted owned slots or local indices
    counts_ptr,  # int32 [rows]
    dcp_rank: gl.int32,
    stride_sp: gl.int32,
    stride_sr: gl.int32,
    local_stride0: gl.int64,
    bt_stride0: gl.int64,
    out_stride0: gl.int64,
    max_blocks: gl.int32,
    block_stride_rows: gl.int32,
    W_DCP: gl.constexpr,
    K: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    num_warps: gl.constexpr,
):
    """1 CTA/row: in-register K-th selection over W_DCP*K scores + owned-slot select."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    N: gl.constexpr = W_DCP * K
    E: gl.constexpr = N // ROWS
    EK: gl.constexpr = K // ROWS
    LOG2_PAGE: gl.constexpr = PAGE_SIZE.bit_length() - 1
    POW2_PAGE: gl.constexpr = PAGE_SIZE & (PAGE_SIZE - 1) == 0

    LX: gl.constexpr = gl.BlockedLayout([E], [32], [W], [0])
    X2: gl.constexpr = gl.BlockedLayout([1, E], [32, 1], [W, 1], [1, 0])
    LK: gl.constexpr = gl.BlockedLayout([EK], [32], [W], [0])
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [W], [0])

    r = gl.program_id(0)
    base_r = scores_ptr + r.to(gl.int64) * stride_sr

    # Load all W_DCP * K scores (each thread's E elements stay within one plane)
    t = gl.arange(0, ROWS, layout=gl.SliceLayout(1, X2)) * E
    p_t = t // K
    c_t = t % K
    off2 = (p_t * stride_sp + c_t)[:, None] + gl.arange(
        0, E, layout=gl.SliceLayout(0, X2)
    )[None, :]
    s2 = gl.amd.gfx1250.buffer_load(base_r, off2)
    uk = _dcp_ukey(gl.convert_layout(gl.reshape(s2, [N]), LX, assert_trivial=True))

    hist, sm = _lds_hist(W)
    valid_all = gl.full([N], True, gl.int1, LX)
    T, neq = _kth_fast(uk, valid_all, K + r * 0, hist, sm)

    # Count ties equal to T on planes < dcp_rank (only used when neq < _INT_MAX)
    planes = gl.arange(0, N, layout=LX) // K
    prior_ties = gl.sum(((planes < dcp_rank) & (uk == T)).to(gl.int32), axis=0)
    my_room = gl.maximum(neq - prior_ties, 0)

    # Load this rank's K scores and local indices
    col = gl.arange(0, K, layout=LK)
    my_s = gl.amd.gfx1250.buffer_load(base_r + dcp_rank.to(gl.int64) * stride_sp, col)
    my_uk = _dcp_ukey(my_s)
    local = gl.amd.gfx1250.buffer_load(local_ptr + r.to(gl.int64) * local_stride0, col)
    live = local >= 0

    if neq == _INT_MAX:
        keep = live & (my_uk >= T)
    else:
        tied = live & (my_uk == T)
        tied_i = tied.to(gl.int32)
        tied_ex = gl.associative_scan(tied_i, 0, _sum_combine) - tied_i
        keep = (live & (my_uk > T)) | (tied & (tied_ex < my_room))

    keep_i = keep.to(gl.int32)
    dst = gl.associative_scan(keep_i, 0, _sum_combine) - keep_i
    cnt = gl.sum(keep_i, axis=0)

    req = gl.load(req_id_ptr + r)
    safe_loc = gl.where(keep, local, 0)
    if POW2_PAGE:
        blk = safe_loc >> LOG2_PAGE
        in_blk = safe_loc & (PAGE_SIZE - 1)
    else:
        blk = safe_loc // PAGE_SIZE
        in_blk = safe_loc - blk * PAGE_SIZE
    blk_ok = keep & (blk < max_blocks)
    page = gl.amd.gfx1250.buffer_load(
        bt_ptr + req.to(gl.int64) * bt_stride0,
        gl.where(blk_ok, blk, 0),
        mask=blk_ok,
        other=0,
    )
    out_val = gl.where(blk_ok, page * block_stride_rows + in_blk, 0)

    out_row = out_ptr + r.to(gl.int64) * out_stride0
    gl.amd.gfx1250.buffer_store(out_val, out_row, gl.where(keep, dst, 0), mask=keep)

    tid = gl.arange(0, ROWS, layout=L1)
    gl.store(counts_ptr + r + tid * 0, tid * 0 + cnt, mask=tid == 0)


def dsa_dcp_merge_scores(
    scores_rm: torch.Tensor,
    local_indices: torch.Tensor,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    dcp_rank: int,
    page_size: int,
    block_stride_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge rank-major scores [W, rows, K] into compacted physical CSR slots."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        _compact_dcp_indices,
    )

    w_dcp, rows, k = scores_rm.shape
    assert w_dcp in (2, 4, 8) and k == 2048 and page_size > 0
    assert scores_rm.dtype == torch.float32 and scores_rm.stride(2) == 1
    assert local_indices.shape[:2] == (rows, k) and local_indices.stride(1) == 1
    assert req_id.shape[0] >= rows and req_id.stride(0) == 1
    assert block_table.stride(1) == 1
    assert scores_rm.numel() < (1 << 31)

    owned = torch.empty((rows, k), dtype=torch.int32, device=scores_rm.device)
    counts = torch.empty((rows,), dtype=torch.int32, device=scores_rm.device)
    ptrs = (scores_rm, local_indices, req_id, block_table, owned, counts)
    assert all(t.data_ptr() != 0 for t in ptrs), "null device pointer"

    nw = 32 if w_dcp >= 8 else _MERGE_WARPS
    _dsa_dcp_merge_select_kernel[(rows,)](
        scores_rm,
        local_indices,
        req_id,
        block_table,
        owned,
        counts,
        dcp_rank,
        scores_rm.stride(0),
        scores_rm.stride(1),
        local_indices.stride(0),
        block_table.stride(0),
        owned.stride(0),
        block_table.shape[1],
        block_stride_rows,
        W_DCP=w_dcp,
        K=k,
        PAGE_SIZE=page_size,
        num_warps=nw,
    )
    indptr, packed = _compact_dcp_indices(owned, counts)
    return packed, indptr


@triton.jit(do_not_specialize=["stride", "cols", "num_seqs", "steps"])
def _dsa_mask_empty_shards_kernel(
    lse_ptr,
    stride,
    cols,
    seq_lens_ptr,
    qsl_ptr,
    num_seqs,
    steps,
    BLOCK_C: tl.constexpr,
):
    """Single-launch 1-CTA/row empty-shard LSE mask (0 spills, replaces 8 torch ops)."""
    r = tl.program_id(0)
    lo = 0
    hi = num_seqs
    for _ in range(steps):
        mid = (lo + hi) // 2
        bound = tl.load(qsl_ptr + 1 + mid, mask=mid < num_seqs, other=0)
        go = (mid < hi) & (bound <= r)
        lo = tl.where(go, mid + 1, lo)
        hi = tl.where(go, hi, mid)
    seq = tl.minimum(lo, num_seqs - 1)
    empty = (r >= tl.load(qsl_ptr + num_seqs)) | (tl.load(seq_lens_ptr + seq) == 0)
    if empty:
        c = tl.arange(0, BLOCK_C)
        row_ptr = lse_ptr + r.to(tl.int64) * stride
        for c0 in range(0, cols, BLOCK_C):
            tl.store(row_ptr + c0 + c, float("-inf"), mask=(c0 + c) < cols)


def dsa_mask_empty_shards_(
    lse: torch.Tensor,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
) -> None:
    """In-place -inf mask on LSE rows belonging to empty local KV shards."""
    if seq_lens is None or query_start_loc is None:
        return
    num_seqs = seq_lens.shape[0]
    if num_seqs == 0:
        lse.fill_(float("-inf"))
        return
    rows, cols = lse.shape
    if rows == 0:
        return
    assert lse.stride(1) == 1
    assert all(t.data_ptr() != 0 for t in (lse, seq_lens, query_start_loc))
    _dsa_mask_empty_shards_kernel[(rows,)](
        lse,
        lse.stride(0),
        cols,
        seq_lens,
        query_start_loc,
        num_seqs,
        num_seqs.bit_length() + 1,
        BLOCK_C=128,
        num_warps=4,
    )


@triton.jit
def _dsa_correct_attn_out_hm_kernel(
    out_ptr,  # bf16 [M, H, D] token-major
    corr_hm_ptr,  # bf16 [H, M, D] head-major (ready for dim=0 reduce_scatter!)
    lses_ptr,  # fp32 [W_DCP, M, H]
    out_sB,
    out_sH,
    hm_sH,
    hm_sB,
    lse_sN,
    lse_sB,
    lse_sH,
    dcp_rank,
    M,
    H: tl.constexpr,
    D: tl.constexpr,
    W_DCP: tl.constexpr,
    BLOCK_B: tl.constexpr,
    IS_BASE_E: tl.constexpr,
):
    """Correct partial attention output with gathered LSEs into [H, M, D]."""
    b0 = tl.program_id(0).to(tl.int64) * BLOCK_B
    h = tl.program_id(1).to(tl.int64)
    b = b0 + tl.arange(0, BLOCK_B)
    bm = b < M
    n = tl.arange(0, W_DCP)
    d = tl.arange(0, D)

    lse_off = n[None, :] * lse_sN + b[:, None] * lse_sB + h * lse_sH
    lse = tl.load(lses_ptr + lse_off, mask=bm[:, None], other=-float("inf")).to(
        tl.float32
    )
    lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)
    mx = tl.max(lse, axis=1)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    lse_sub = lse - mx[:, None]
    if IS_BASE_E:
        lse_g = tl.log(tl.sum(tl.exp(lse_sub), axis=1)) + mx
    else:
        lse_g = tl.log2(tl.sum(tl.exp2(lse_sub), axis=1)) + mx

    my_lse = tl.load(
        lses_ptr + dcp_rank * lse_sN + b * lse_sB + h * lse_sH,
        mask=bm,
        other=-float("inf"),
    ).to(tl.float32)
    diff = my_lse - lse_g
    diff = tl.where((diff != diff) | (diff == float("inf")), -float("inf"), diff)
    factor = tl.exp(diff) if IS_BASE_E else tl.exp2(diff)

    src_off = b[:, None] * out_sB + h * out_sH + d[None, :]
    o = tl.load(out_ptr + src_off, mask=bm[:, None], other=0.0)
    o = o * factor[:, None]
    o = tl.where(factor[:, None] == 0.0, 0.0, o)

    dst_off = h * hm_sH + b[:, None] * hm_sB + d[None, :]
    tl.store(corr_hm_ptr + dst_off, o, mask=bm[:, None])


def dsa_correct_attn_out_hm(
    att_partial: torch.Tensor,
    lses: torch.Tensor,
    dcp_rank: int,
    is_base_e: bool = True,
) -> torch.Tensor:
    """Apply LSE weighting to [M, H, D] and emit contiguous head-major [H, M, D]."""
    M, H, D = att_partial.shape
    w_dcp = lses.shape[0]
    assert att_partial.stride(2) == 1 and lses.shape == (w_dcp, M, H)
    corr_hm = torch.empty((H, M, D), dtype=att_partial.dtype, device=att_partial.device)
    assert all(t.data_ptr() != 0 for t in (att_partial, lses, corr_hm))
    block_b = 8 if M >= 8 else (4 if M >= 4 else (2 if M >= 2 else 1))
    _dsa_correct_attn_out_hm_kernel[(triton.cdiv(M, block_b), H)](
        att_partial,
        corr_hm,
        lses,
        att_partial.stride(0),
        att_partial.stride(1),
        corr_hm.stride(0),
        corr_hm.stride(1),
        lses.stride(0),
        lses.stride(1),
        lses.stride(2),
        dcp_rank,
        M,
        H=H,
        D=D,
        W_DCP=w_dcp,
        BLOCK_B=block_b,
        IS_BASE_E=is_base_e,
        num_warps=4,
    )
    return corr_hm


@triton.jit
def _dsa_q_ag_unpack_kernel(
    src_ptr,  # bf16 [W_DCP, M, N, D]
    dst_ptr,  # bf16 [M, W_DCP * N, D]
    src_sW,
    src_sM,
    src_sN,
    dst_sM,
    dst_sH,
    N: tl.constexpr,
    D_MAIN: tl.constexpr,
    D_TAIL: tl.constexpr,
):
    """Unpack dim=0 gathered query [W_DCP, M, N, 576] -> [M, W_DCP*N, 576]."""
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    w = h // N
    n = h % N
    src_row = src_ptr + w * src_sW + m * src_sM + n * src_sN
    dst_row = dst_ptr + m * dst_sM + h * dst_sH
    c0 = tl.arange(0, D_MAIN)
    tl.store(dst_row + c0, tl.load(src_row + c0))
    c1 = tl.arange(0, D_TAIL)
    tl.store(dst_row + D_MAIN + c1, tl.load(src_row + D_MAIN + c1))


def dsa_q_ag_unpack(q_ag: torch.Tensor) -> torch.Tensor:
    """[W_DCP, M, N, 576] -> contiguous [M, W_DCP * N, 576] (zero-copy when M == 1)."""
    w_dcp, M, N, D = q_ag.shape
    assert D == 576 and q_ag.stride(3) == 1
    if M == 1:
        return q_ag.reshape(1, w_dcp * N, D)
    dst = torch.empty((M, w_dcp * N, D), dtype=q_ag.dtype, device=q_ag.device)
    assert q_ag.data_ptr() != 0 and dst.data_ptr() != 0
    _dsa_q_ag_unpack_kernel[(M, w_dcp * N)](
        q_ag,
        dst,
        q_ag.stride(0),
        q_ag.stride(1),
        q_ag.stride(2),
        dst.stride(0),
        dst.stride(1),
        N=N,
        D_MAIN=512,
        D_TAIL=64,
        num_warps=4,
    )
    return dst
