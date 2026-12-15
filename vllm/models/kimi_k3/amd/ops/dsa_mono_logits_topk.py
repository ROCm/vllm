# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 Kimi-K3.1 fused MXFP4 indexer logits + exact top-2048 decode.

Zero-spill, zero-atomic Gluon pipeline replacing mxfp4_paged_mqa_logits +
_topk_decode_filter + _topk_decode_select:
  1. _dsa_mxfp4_sample_thresh_kernel: 1 CTA/row (8 warps), samples pages
     directly from MXFP4 K cache and computes per-row sample threshold T[r].
  2. _dsa_mxfp4_logits_filter_kernel: (B, splits) CTAs, computes paged MXFP4
     MQA logits and filters kx >= T in registers via Wave32 ballot/mbcnt/bcnt.
  3. _dsa_topk_select_splits_kernel: 1 CTA/row (32 warps), selects exact top-K
     in ascending index order (smallest-index ties, -0 < +0, NaN > +inf).
  4. _dsa_mxfp4_fallback_select_kernel: 1 CTA/row (8 warps), returns in 2
     instructions when fb_flag == 0; otherwise runs exact streaming radix select
     directly over paged MXFP4 K cache (CUDA-graph safe, zero host sync).
"""

import torch
import triton
from aiter.ops.triton._gluon_kernels.gfx1250.attention.fp8_mqa_logits import (
    _bases3,
    _fp32_leaves,
    _head_sum_fp32,
    _iota3,
)
from aiter.ops.triton._gluon_kernels.gfx1250.attention.mxfp4_mqa_logits import (
    _page_descs,
)
from aiter.ops.triton._gluon_kernels.gfx1250.topk.topk_decode import (
    _INT_MAX,
    FEW_RANK,
    LOG_NB,
    Z_SIGMA,
    Z_SIGMA_FEW,
    _count_below,
    _key,
    _lds_hist,
    _select,
    _select_cands,
    _vbin,
)
from aiter.ops.triton._gluon_kernels.gfx1250.topk.topk_prefill import (
    _hist_add,
    _pick,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

GMAX = 256  # max KV splits per request (power of 2)
NSL = 16384  # candidate slots per row (128 KB/row -> 0 overflows!)
OVF_CAP = 2048  # overflow candidates per (row, split)
CAP = 32768  # max candidates ranked by select kernel (CAP//2 = 16384)
SAMPLE_WARPS = 8  # 8 warps x PAGES_PER_WARP pages sampled per row
SEL_WARPS = 32  # 32 warps = 1024 threads for select (0 VGPR/SGPR spills)
_MAX_INIT_BLOCKS = 8192  # pre-size for M=128, next_n=8 -> 0 retired buffer leaks

_scratch: dict = {}
_retired: list = []


def _get_scratch(device: torch.device, rows: int, splits: int):
    """Single int64 scratch (slot_buf | ovf_buf) + compact int32 table buffer."""
    need_blocks = max(rows * splits, _MAX_INIT_BLOCKS)
    need_rows = max(rows, 128)
    sc = _scratch.get(device)
    if sc is None or sc[2] < need_rows or sc[3] < need_blocks:
        if sc is not None:
            _retired.append(sc)
        o_ovf = need_rows * NSL
        total = o_ovf + need_blocks * OVF_CAP
        scr = torch.empty((total,), dtype=torch.int64, device=device)
        # tab: [need_rows, GMAX + 2] -> [0..GMAX) cnt, [GMAX] T, [GMAX+1] fb_flag
        tab = torch.zeros((need_rows, GMAX + 2), dtype=torch.int32, device=device)
        sc = (scr, tab, need_rows, need_blocks, o_ovf)
        _scratch[device] = sc
    return sc


@gluon.jit
def _warp_ballot_scan(pred_bool):
    """4-instruction Wave32 exclusive prefix sum + warp total count."""
    x = pred_bool.to(gl.int32)
    rank, cnt = gl.inline_asm_elementwise(
        asm=(
            "v_cmp_ne_u32_e32 vcc_lo, 0, $2\n\t"
            "v_mbcnt_lo_u32_b32 $0, vcc_lo, 0\n\t"
            "v_mov_b32_e32 $1, vcc_lo\n\t"
            "v_bcnt_u32_b32 $1, $1, 0"
        ),
        constraints="=v,=v,v,~{vcc}",
        args=[x],
        dtype=(gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )
    return rank, cnt


@gluon.jit
def _cand_bsearch(
    q,
    valid,
    tp,
    scr_ptr,
    soff,
    o_ovf_row,
    ls,
    OVF_CAP: gl.constexpr,
    GMAX: gl.constexpr,
):
    """Gather candidate q of a split row from its block's slot or overflow slice."""
    b = gl.minimum(gl.maximum(_count_below(tp, q, GMAX, False) - 1, 0), GMAX - 1)
    p = q - tp.gather(b, 0)
    share = 1 << ls
    off = gl.where(
        p < share, soff + (b << ls) + p, o_ovf_row + b * OVF_CAP + (p - share)
    )
    return gl.amd.gfx1250.buffer_load(
        scr_ptr, gl.where(valid, off, 0), mask=valid, other=0
    )


@gluon.jit
def _dsa_mxfp4_sample_thresh_kernel(
    q_ptr,  # uint8 [B, NEXT_N, 32, 64]
    q_scale_ptr,  # uint8 [B * NEXT_N, 32, 4]
    kv_ptr,  # uint8 [num_blocks, PAGE * 68]
    weights_ptr,  # fp32 [B * NEXT_N, 32]
    ctx_ptr,  # int32 [B * NEXT_N] or [B]
    block_tables_ptr,  # int32 [B, max_blocks]
    tab_ptr,  # int32 [cap_rows, GMAX + 2]
    stride_q_b: gl.int32,
    stride_blk: gl.int32,
    stride_bt: gl.int32,
    max_blocks: gl.int32,
    num_blocks: gl.int32,
    max_model_len: gl.int32,
    NEXT_N: gl.constexpr,
    CTX_PER_ROW: gl.constexpr,
    PAGE: gl.constexpr,
    K: gl.constexpr,
    PAGES_PER_WARP: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    GMAX: gl.constexpr,
    CAP: gl.constexpr,
):
    """1 CTA/row: 8 warps sample pages via MXFP4 WMMA, store T[r] & zero fb_flag."""
    H: gl.constexpr = 32
    D: gl.constexpr = 64
    SUB_N: gl.constexpr = 32
    NW: gl.constexpr = NUM_WARPS
    S: gl.constexpr = NW * PAGES_PER_WARP * PAGE
    N_PAGES: gl.constexpr = NW * PAGES_PER_WARP
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])

    r = gl.program_id(0)
    b = r // NEXT_N
    rn = r % NEXT_N
    L = gl.load(ctx_ptr + r) if CTX_PER_ROW else gl.load(ctx_ptr + b) - NEXT_N + rn + 1
    L = gl.minimum(gl.maximum(L, 0), max_model_len)

    tab_row = tab_ptr + r.to(gl.int64) * (GMAX + 2)
    tid_w = gl.arange(0, 32 * NW, layout=L1)
    gl.store(tab_row + GMAX + 1 + tid_w * 0, tid_w * 0, mask=tid_w == 0)

    if L <= CAP // 2:
        gl.store(tab_row + GMAX + tid_w * 0, tid_w * 0, mask=tid_w == 0)
        return

    mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 128],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(H // 16, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    op: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 64],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(H // 16, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op, k_width=16)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op, k_width=16)
    sc_a: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_a, [NW, H, 4])
    sc_b: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_b, [NW, SUB_N, 4])

    q_w = _iota3(NW, dot_a, 0) * 0
    q_m = _iota3(H, dot_a, 1)
    q_d = _iota3(D, dot_a, 2)
    mfma_q = gl.load(
        q_ptr + b.to(gl.int64) * stride_q_b + (rn * H + q_m) * D + q_d + q_w
    )

    s_w = _iota3(NW, sc_a, 0) * 0
    s_m = _iota3(H, sc_a, 1)
    s_d = _iota3(4, sc_a, 2)
    q_sc = gl.load(q_scale_ptr + (r * H + s_m) * 4 + s_d + s_w)

    m_w = _iota3(NW, mma, 0) * 0
    m_m = _iota3(H, mma, 1)
    w = gl.load(weights_ptr + r * H + m_m + m_w)
    z = gl.zeros([NW, H, SUB_N], gl.int32, mma)
    wl, col_r, row_r = _fp32_leaves(w, z, 1)

    kb_w = _iota3(NW, dot_b, 0)
    kb_d = _iota3(D, dot_b, 1)
    kb_n = _iota3(SUB_N, dot_b, 2)
    ks_w = _iota3(NW, sc_b, 0)
    ks_n = _iota3(SUB_N, sc_b, 1)
    ks_d = _iota3(4, sc_b, 2)

    n_tiles = gl.cdiv(L, PAGE)
    bt_row = block_tables_ptr + b.to(gl.int64) * stride_bt
    samp_smem = gl.allocate_shared_memory(gl.float32, [S], SL)
    valid_smem = gl.allocate_shared_memory(gl.int32, [S], SL)

    for p_loc in gl.static_range(PAGES_PER_WARP):
        pg_idx_b = ((kb_w + p_loc * NW).to(gl.int64) * n_tiles) // N_PAGES
        pg_idx_s = ((ks_w + p_loc * NW).to(gl.int64) * n_tiles) // N_PAGES
        pg_idx_r = ((row_r + p_loc * NW).to(gl.int64) * n_tiles) // N_PAGES

        page_b = gl.load(bt_row + gl.minimum(pg_idx_b.to(gl.int32), max_blocks - 1))
        page_b = gl.minimum(gl.maximum(page_b, 0), num_blocks - 1)
        page_s = gl.load(bt_row + gl.minimum(pg_idx_s.to(gl.int32), max_blocks - 1))
        page_s = gl.minimum(gl.maximum(page_s, 0), num_blocks - 1)

        k_base = kv_ptr + page_b.to(gl.int64) * stride_blk
        ks_base = kv_ptr + page_s.to(gl.int64) * stride_blk + PAGE * D

        # Issue both sub-tiles' loads before the first WMMA to hide memory latency
        k3_0 = gl.load(k_base + kb_n * D + kb_d)
        ks3_0 = gl.load(ks_base + ks_n * 4 + ks_d)
        k3_1 = gl.load(k_base + (SUB_N + kb_n) * D + kb_d)
        ks3_1 = gl.load(ks_base + (SUB_N + ks_n) * 4 + ks_d)

        acc0 = gl.zeros([NW, H, SUB_N], gl.float32, mma)
        s0 = gl.amd.gfx1250.wmma_scaled(mfma_q, q_sc, "e2m1", k3_0, ks3_0, "e2m1", acc0)
        red0 = _head_sum_fp32(gl.reshape(s0, [NW * H, SUB_N]), wl, NW, SUB_N)
        slot0 = ((row_r + p_loc * NW) * PAGE + col_r).to(gl.int32)
        kidx0 = pg_idx_r.to(gl.int32) * PAGE + col_r
        samp_smem.scatter(
            gl.reshape(red0, [NW * SUB_N]), gl.reshape(slot0, [NW * SUB_N]), 0
        )
        valid_smem.scatter(
            gl.reshape((kidx0 < L).to(gl.int32), [NW * SUB_N]),
            gl.reshape(slot0, [NW * SUB_N]),
            0,
        )

        acc1 = gl.zeros([NW, H, SUB_N], gl.float32, mma)
        s1 = gl.amd.gfx1250.wmma_scaled(mfma_q, q_sc, "e2m1", k3_1, ks3_1, "e2m1", acc1)
        red1 = _head_sum_fp32(gl.reshape(s1, [NW * H, SUB_N]), wl, NW, SUB_N)
        slot1 = ((row_r + p_loc * NW) * PAGE + SUB_N + col_r).to(gl.int32)
        kidx1 = pg_idx_r.to(gl.int32) * PAGE + SUB_N + col_r
        samp_smem.scatter(
            gl.reshape(red1, [NW * SUB_N]), gl.reshape(slot1, [NW * SUB_N]), 0
        )
        valid_smem.scatter(
            gl.reshape((kidx1 < L).to(gl.int32), [NW * SUB_N]),
            gl.reshape(slot1, [NW * SUB_N]),
            0,
        )

    gl.barrier()
    LS: gl.constexpr = gl.BlockedLayout([S // (32 * NW)], [32], [NW], [0])
    sv = samp_smem.load(LS)
    vm = valid_smem.load(LS) != 0
    sk = _key(sv)
    hist, sm = _lds_hist(NW)
    lam = (K * S) / L.to(gl.float32)
    z_sig = gl.where(lam < FEW_RANK, Z_SIGMA_FEW, Z_SIGMA)
    m_rank = gl.minimum((lam + z_sig * gl.sqrt(lam)).to(gl.int32) + 2, S)
    ok, b_bin, _above, cnt, _d, vlo, sc, lo, hi = _vbin(sk, vm, m_rank, hist, sm)
    T = lo
    if ok & (cnt <= gl.maximum(m_rank // 8, 16)):
        T = _key(vlo + b_bin.to(gl.float32) / sc) - 1
    else:
        T, _t = _select(sk, vm, m_rank, lo, hi, hist, sm, 2)
    gl.store(
        tab_row + GMAX + tid_w * 0,
        (tid_w * 0) + T.to(gl.int32, bitcast=True),
        mask=tid_w == 0,
    )


@gluon.jit
def _dsa_mxfp4_logits_filter_kernel(
    q_ptr,  # uint8 [B, NEXT_N, 32, 64]
    kv_ptr,  # uint8 [num_blocks, PAGE * 68]
    weights_ptr,  # fp32 [B * NEXT_N, 32]
    ctx_ptr,  # int32 [B * NEXT_N] or [B]
    block_tables_ptr,  # int32 [B, max_blocks]
    q_scale_ptr,  # uint8 [B * NEXT_N, 32, 4]
    scr_ptr,  # int64 single scratch: slot_buf | ovf_buf
    tab_ptr,  # int32 [cap_rows, GMAX + 2]
    val_ptr,  # fp32 [M, K] (only written if HAS_VALS and 0 < row_ctx <= K)
    val_stride0: gl.int32,
    o_ovf: gl.int32,
    stride_q_b: gl.int32,
    stride_blk: gl.int32,
    stride_bt: gl.int32,
    max_blocks: gl.int32,
    num_blocks: gl.int32,
    max_model_len: gl.int32,
    num_kv_splits: gl.int32,  # power of 2 <= GMAX
    ls_shift: gl.int32,  # log2(NSL // num_kv_splits)
    NEXT_N: gl.constexpr,
    CTX_PER_ROW: gl.constexpr,
    PAGE: gl.constexpr,
    BM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    SUB_N: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    K: gl.constexpr,
    GMAX: gl.constexpr,
    NSL: gl.constexpr,
    OVF_CAP: gl.constexpr,
    HAS_VALS: gl.constexpr = False,
):
    """Single keep_m (kx >= T) filter: 0 atomics, 0 extra LDS, 0 extra barriers."""
    H: gl.constexpr = 32
    D: gl.constexpr = 64
    NB: gl.constexpr = NUM_BUFFERS
    NW: gl.constexpr = NUM_WARPS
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

    b = gl.program_id(0)
    pid_s = gl.program_id(1)
    bt_row = block_tables_ptr + b.to(gl.int64) * stride_bt
    id_l: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    lane1 = gl.arange(0, 32, layout=id_l)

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

    if CTX_PER_ROW:
        ctx = 0
        for n in gl.static_range(NEXT_N):
            c_n = gl.load(ctx_ptr + b * NEXT_N + n)
            ctx = gl.maximum(ctx, c_n)
    else:
        ctx = gl.load(ctx_ptr + b)
    ctx = gl.minimum(gl.maximum(ctx, 0), max_model_len)
    if HAS_VALS:
        if ctx <= 0:
            return
    else:
        if ctx <= K:
            return

    n_tiles = gl.cdiv(ctx, PAGE)
    tiles_per_split = gl.cdiv(n_tiles, num_kv_splits)
    tile_start = pid_s * tiles_per_split
    n_my = gl.minimum(gl.maximum(n_tiles - tile_start, 0), tiles_per_split)

    RED_L: gl.constexpr = gl.BlockedLayout([BM, 1], [1, 32], [NW, 1], [1, 0])
    r_idx = gl.arange(0, NW * BM, layout=gl.SliceLayout(1, RED_L))[:, None]
    c_idx = gl.arange(0, SUB_N, layout=gl.SliceLayout(0, RED_L))[None, :]
    real_row = r_idx < NEXT_N
    r_clamped = gl.minimum(r_idx, NEXT_N - 1)
    g_row = b * NEXT_N + r_clamped
    ones_2d = gl.zeros([NW * BM, SUB_N], gl.int32, RED_L)
    g_row_2d = g_row + ones_2d
    tab_stride: gl.constexpr = GMAX + 2
    tab_off_2d = g_row_2d.to(gl.int64) * tab_stride

    local_cnt = gl.zeros([NW * BM, SUB_N], gl.int32, RED_L)

    if n_my > 0:
        t0 = gl.minimum(tile_start + lane1, max_blocks - 1)
        id_cur = gl.load(bt_row + t0)
        t1 = gl.minimum(tile_start + lane1 + 32, max_blocks - 1)
        id_nxt = gl.load(bt_row + t1)

        k_sl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[D, 16]], [PAGE, D], [1, 0]
        )
        k_smem = gl.allocate_shared_memory(gl.uint8, [NB, PAGE, D], k_sl)
        s_sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
        s_smem = gl.allocate_shared_memory(gl.uint8, [NB, PAGE, 4], s_sl)

        for j in gl.static_range(NB):
            page = gl.sum(gl.where(lane1 == j, id_cur, 0), axis=0)
            page = gl.minimum(gl.maximum(page, 0), num_blocks - 1)
            kd, sd = _page_descs(kv_ptr, page, stride_blk, PAGE, k_sl, s_sl)
            gl.amd.gfx1250.tdm.async_load(kd, [0, 0], k_smem.index(j), pred=j < n_my)
            gl.amd.gfx1250.tdm.async_load(sd, [0, 0], s_smem.index(j), pred=j < n_my)

        z = gl.zeros([NW, MW, SUB_N], gl.int32, mma)
        wl, _col_r, _row_r = _fp32_leaves(w, z, BM)

        if CTX_PER_ROW:
            row_ctx = gl.minimum(gl.maximum(gl.load(ctx_ptr + g_row), 0), max_model_len)
        else:
            row_ctx = gl.minimum(
                gl.maximum(ctx - NEXT_N + r_clamped + 1, 0), max_model_len
            )
        row_live_2d = (real_row & (row_ctx > K)) & (c_idx >= 0)
        if HAS_VALS:
            row_short_2d = (real_row & (row_ctx > 0) & (row_ctx <= K)) & (c_idx >= 0)
        row_ctx_2d = row_ctx + ones_2d
        row_t_2d = gl.load(tab_ptr + tab_off_2d + GMAX).to(gl.uint32, bitcast=True)

        share = 1 << ls_shift
        slot_base = g_row_2d * NSL + (pid_s << ls_shift)
        blk_2d = g_row_2d * num_kv_splits + pid_s
        ovf_base = o_ovf + blk_2d * OVF_CAP - share

        kv0 = tile_start * PAGE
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
                kbase = kv0 + i * PAGE + sn * SUB_N
                if (sn + 1) * SUB_N < PAGE:
                    k_next = k_smem.index(buf).slice((sn + 1) * SUB_N, SUB_N)
                    ks_next = s_smem.index(buf).slice((sn + 1) * SUB_N, SUB_N)
                else:
                    gl.amd.gfx1250.tdm.async_wait(2 * (NB - 2))
                    nb = i + NB
                    if (nb & 31) == 0:
                        id_cur = id_nxt
                        t_next = gl.minimum(
                            tile_start + nb + 32 + lane1, max_blocks - 1
                        )
                        id_nxt = gl.load(bt_row + t_next)
                    page = gl.sum(gl.where(lane1 == (nb & 31), id_cur, 0), axis=0)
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
                val = gl.convert_layout(red, RED_L)
                kidx = kbase + c_idx + ones_2d
                keep_m = row_live_2d & (kidx < row_ctx_2d) & (_key(val) >= row_t_2d)

                # Single ballot + buffer_store_b64 in exact ascending order
                ex_k, cnt_k = _warp_ballot_scan(keep_m)
                gp = local_cnt + ex_k
                ent = val.to(gl.uint32, bitcast=True).to(gl.int64) | (
                    kidx.to(gl.int64) << 32
                )
                dst = gl.where(gp < share, slot_base, ovf_base) + gp
                gl.amd.gfx1250.buffer_store(
                    ent,
                    scr_ptr,
                    dst,
                    mask=keep_m & (gp - share < OVF_CAP),
                )
                local_cnt = local_cnt + cnt_k
                if HAS_VALS:
                    short_m = row_short_2d & (kidx < row_ctx_2d)
                    v_off = gl.where(short_m, g_row_2d * val_stride0 + kidx, 0)
                    gl.amd.gfx1250.buffer_store(val, val_ptr, v_off, mask=short_m)
        gl.amd.gfx1250.tdm.async_wait(0)

    is_l0 = real_row & (c_idx == 0)
    gl.store(tab_ptr + tab_off_2d + pid_s, local_cnt, mask=is_l0)


@gluon.jit
def _dsa_topk_select_splits_kernel(
    scr_ptr,  # int64 single scratch: slot_buf | ovf_buf
    tab_ptr,  # int32 [cap_rows, GMAX + 2]
    ctx_ptr,  # int32 [B * NEXT_N] or [B]
    out_ptr,  # int32 [M, K]
    val_ptr,  # fp32 [M, K] (used iff HAS_VALS)
    o_ovf: gl.int32,
    out_stride0: gl.int64,
    val_stride0: gl.int64,
    max_model_len: gl.int32,
    G: gl.int32,
    ls_shift: gl.int32,
    NEXT_N: gl.constexpr,
    CTX_PER_ROW: gl.constexpr,
    K: gl.constexpr,
    GMAX: gl.constexpr,
    NSL: gl.constexpr,
    OVF_CAP: gl.constexpr,
    CAP: gl.constexpr,
    num_warps: gl.constexpr,
    HAS_VALS: gl.constexpr = False,
):
    """1 CTA/row (32 warps, 0 spills): exact ascending top-K from split slots."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    LK: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    LG: gl.constexpr = gl.BlockedLayout([GMAX // 32], [32], [W], [0])
    LN: gl.constexpr = gl.BlockedLayout([NSL // ROWS], [32], [W], [0])
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [W], [0])
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    r = gl.program_id(0)
    b = r // NEXT_N
    rn = r % NEXT_N
    L = gl.load(ctx_ptr + r) if CTX_PER_ROW else gl.load(ctx_ptr + b) - NEXT_N + rn + 1
    L = gl.minimum(gl.maximum(L, 0), max_model_len)
    out_row = out_ptr + r.to(gl.int64) * out_stride0

    if L <= K:
        i = gl.arange(0, K, layout=LK)
        gl.amd.gfx1250.buffer_store(gl.where(i < L, i, -1), out_row, i)
        if HAS_VALS:
            val_row = val_ptr + r.to(gl.int64) * val_stride0
            neg_inf = gl.full([K], float("-inf"), gl.float32, LK)
            gl.amd.gfx1250.buffer_store(neg_inf, val_row, i, mask=i >= L)
        return

    tab_row = tab_ptr + r.to(gl.int64) * (GMAX + 2)
    jj = gl.arange(0, GMAX, layout=LG)
    jm = jj < G
    cnt = gl.where(jm, gl.load(tab_row + jj), 0)
    T = gl.load(tab_row + GMAX).to(gl.uint32, bitcast=True)

    soff = r * NSL
    share = 1 << ls_shift
    c3 = gl.sum(
        cnt.to(gl.int64)
        | ((cnt > share).to(gl.int64) << 40)
        | ((cnt > share + OVF_CAP).to(gl.int64) << 48),
        axis=0,
    )
    TOT = (c3 & 0xFFFFFFFFFF).to(gl.int32)
    hist, sm = _lds_hist(W)

    kept = (c3 >> 48) == 0
    if kept & (TOT >= K) & (TOT <= NSL):
        if (c3 >> 40) == 0:
            E: gl.constexpr = NSL // ROWS
            LS2: gl.constexpr = gl.BlockedLayout([1, E], [32, 1], [W, 1], [1, 0])
            t = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LS2)) * E
            qs2 = t[:, None] + gl.arange(0, E, layout=gl.SliceLayout(0, LS2))[None, :]
            es = gl.convert_layout(
                gl.reshape(gl.amd.gfx1250.buffer_load(scr_ptr, soff + qs2), [NSL]),
                LN,
                assert_trivial=True,
            )
            tc = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
            tc.store(cnt)
            ns = tc.gather(gl.minimum(t >> ls_shift, GMAX - 1), 0)
            vs = gl.convert_layout(
                gl.reshape((qs2 & (share - 1)) < ns[:, None], [NSL]),
                LN,
                assert_trivial=True,
            )
        else:
            pre = gl.associative_scan(cnt, 0, _sum_combine) - cnt
            tp = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
            tp.store(gl.where(jm, pre, _INT_MAX))
            o_ovf_row = o_ovf + (r * G) * OVF_CAP
            q = gl.arange(0, NSL, layout=LN)
            vs = q < TOT
            es = _cand_bsearch(
                q, vs, tp, scr_ptr, soff, o_ovf_row, ls_shift, OVF_CAP, GMAX
            )
        val_row = val_ptr + r.to(gl.int64) * val_stride0 if HAS_VALS else out_row
        _select_cands(es, vs, T, hist, sm, out_row, val_row, K, HAS_VALS)
    else:
        tid_w = gl.arange(0, ROWS, layout=L1)
        gl.store(tab_row + GMAX + 1 + tid_w * 0, tid_w * 0 + 1, mask=tid_w == 0)


@gluon.jit
def _score_chunk_pages(
    p0,
    mfma_q,
    q_sc,
    wl,
    col_r,
    row_r,
    kb_w,
    kb_d,
    kb_n,
    ks_w,
    ks_n,
    ks_d,
    bt_row,
    kv_ptr,
    chunk_smem,
    stride_blk,
    max_blocks,
    num_blocks,
    NW: gl.constexpr,
    H: gl.constexpr,
    D: gl.constexpr,
    SUB_N: gl.constexpr,
    PAGE: gl.constexpr,
    MMA: gl.constexpr,
):
    """Score NW contiguous pages starting at logical page p0 into chunk_smem."""
    pg_b = gl.minimum(p0 + kb_w, max_blocks - 1)
    pg_s = gl.minimum(p0 + ks_w, max_blocks - 1)
    page_b = gl.minimum(gl.maximum(gl.load(bt_row + pg_b), 0), num_blocks - 1)
    page_s = gl.minimum(gl.maximum(gl.load(bt_row + pg_s), 0), num_blocks - 1)
    k_base = kv_ptr + page_b.to(gl.int64) * stride_blk
    ks_base = kv_ptr + page_s.to(gl.int64) * stride_blk + PAGE * D

    k3_0 = gl.load(k_base + kb_n * D + kb_d)
    ks3_0 = gl.load(ks_base + ks_n * 4 + ks_d)
    k3_1 = gl.load(k_base + (SUB_N + kb_n) * D + kb_d)
    ks3_1 = gl.load(ks_base + (SUB_N + ks_n) * 4 + ks_d)

    acc0 = gl.zeros([NW, H, SUB_N], gl.float32, MMA)
    s0 = gl.amd.gfx1250.wmma_scaled(mfma_q, q_sc, "e2m1", k3_0, ks3_0, "e2m1", acc0)
    red0 = _head_sum_fp32(gl.reshape(s0, [NW * H, SUB_N]), wl, NW, SUB_N)
    slot0 = (row_r * PAGE + col_r).to(gl.int32)
    chunk_smem.scatter(
        gl.reshape(red0, [NW * SUB_N]), gl.reshape(slot0, [NW * SUB_N]), 0
    )

    acc1 = gl.zeros([NW, H, SUB_N], gl.float32, MMA)
    s1 = gl.amd.gfx1250.wmma_scaled(mfma_q, q_sc, "e2m1", k3_1, ks3_1, "e2m1", acc1)
    red1 = _head_sum_fp32(gl.reshape(s1, [NW * H, SUB_N]), wl, NW, SUB_N)
    slot1 = (row_r * PAGE + SUB_N + col_r).to(gl.int32)
    chunk_smem.scatter(
        gl.reshape(red1, [NW * SUB_N]), gl.reshape(slot1, [NW * SUB_N]), 0
    )
    gl.barrier()


@gluon.jit
def _dsa_mxfp4_fallback_select_kernel(
    q_ptr,  # uint8 [B, NEXT_N, 32, 64]
    q_scale_ptr,  # uint8 [B * NEXT_N, 32, 4]
    kv_ptr,  # uint8 [num_blocks, PAGE * 68]
    weights_ptr,  # fp32 [B * NEXT_N, 32]
    ctx_ptr,  # int32 [B * NEXT_N] or [B]
    block_tables_ptr,  # int32 [B, max_blocks]
    tab_ptr,  # int32 [cap_rows, GMAX + 2]
    out_ptr,  # int32 [M, K]
    val_ptr,  # fp32 [M, K] (used iff HAS_VALS)
    out_stride0: gl.int64,
    val_stride0: gl.int64,
    stride_q_b: gl.int32,
    stride_blk: gl.int32,
    stride_bt: gl.int32,
    max_blocks: gl.int32,
    num_blocks: gl.int32,
    max_model_len: gl.int32,
    NEXT_N: gl.constexpr,
    CTX_PER_ROW: gl.constexpr,
    PAGE: gl.constexpr,
    K: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    GMAX: gl.constexpr,
    HAS_VALS: gl.constexpr = False,
):
    """Exact on-device MXFP4 streaming radix fallback (2-inst exit if fb_flag==0)."""
    r = gl.program_id(0)
    tab_row = tab_ptr + r.to(gl.int64) * (GMAX + 2)
    if gl.load(tab_row + GMAX + 1) == 0:
        return

    H: gl.constexpr = 32
    D: gl.constexpr = 64
    SUB_N: gl.constexpr = 32
    NW: gl.constexpr = NUM_WARPS
    ROWS: gl.constexpr = 32 * NW
    CHF: gl.constexpr = NW * PAGE  # 512 keys per chunk (8 warps x 64)
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    LF: gl.constexpr = gl.BlockedLayout([CHF // ROWS], [32], [NW], [0])
    BC: gl.constexpr = gl.BlockedLayout([1, CHF // ROWS], [32, 1], [NW, 1], [1, 0])

    b = r // NEXT_N
    rn = r % NEXT_N
    L = gl.load(ctx_ptr + r) if CTX_PER_ROW else gl.load(ctx_ptr + b) - NEXT_N + rn + 1
    L = gl.minimum(gl.maximum(L, 0), max_model_len)
    out_row = out_ptr + r.to(gl.int64) * out_stride0

    mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 128],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(H // 16, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    op: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 64],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(H // 16, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op, k_width=16)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op, k_width=16)
    sc_a: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_a, [NW, H, 4])
    sc_b: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_b, [NW, SUB_N, 4])

    q_w = _iota3(NW, dot_a, 0) * 0
    q_m = _iota3(H, dot_a, 1)
    q_d = _iota3(D, dot_a, 2)
    mfma_q = gl.load(
        q_ptr + b.to(gl.int64) * stride_q_b + (rn * H + q_m) * D + q_d + q_w
    )
    s_w = _iota3(NW, sc_a, 0) * 0
    s_m = _iota3(H, sc_a, 1)
    s_d = _iota3(4, sc_a, 2)
    q_sc = gl.load(q_scale_ptr + (r * H + s_m) * 4 + s_d + s_w)
    m_w = _iota3(NW, mma, 0) * 0
    m_m = _iota3(H, mma, 1)
    w = gl.load(weights_ptr + r * H + m_m + m_w)
    z = gl.zeros([NW, H, SUB_N], gl.int32, mma)
    wl, col_r, row_r = _fp32_leaves(w, z, 1)

    kb_w = _iota3(NW, dot_b, 0)
    kb_d = _iota3(D, dot_b, 1)
    kb_n = _iota3(SUB_N, dot_b, 2)
    ks_w = _iota3(NW, sc_b, 0)
    ks_n = _iota3(SUB_N, sc_b, 1)
    ks_d = _iota3(4, sc_b, 2)

    bt_row = block_tables_ptr + b.to(gl.int64) * stride_bt
    n_tiles = gl.cdiv(L, PAGE)
    chunk_smem = gl.allocate_shared_memory(gl.float32, [CHF], SL)
    hist, sm = _lds_hist(NW)
    ti = gl.arange(0, CHF, layout=LF)
    c2 = gl.arange(0, CHF // ROWS, layout=gl.SliceLayout(0, BC))[None, :]

    lo = (L * 0).to(gl.uint32)
    hi = ~lo
    need = K + L * 0
    done = L * 0
    neq = L * 0 + _INT_MAX
    for _lvl in gl.static_range((32 + LOG_NB - 1) // LOG_NB):
        if done == 0:
            e = (
                ((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True)
                >> 23
            ) - 125
            s = gl.maximum(e - LOG_NB, 0)
            for p0 in range(0, n_tiles, NW):
                _score_chunk_pages(
                    p0,
                    mfma_q,
                    q_sc,
                    wl,
                    col_r,
                    row_r,
                    kb_w,
                    kb_d,
                    kb_n,
                    ks_w,
                    ks_n,
                    ks_d,
                    bt_row,
                    kv_ptr,
                    chunk_smem,
                    stride_blk,
                    max_blocks,
                    num_blocks,
                    NW,
                    H,
                    D,
                    SUB_N,
                    PAGE,
                    mma,
                )
                o = p0 * PAGE + ti
                kt = _key(chunk_smem.load(LF))
                mt = (o < L) & (kt >= lo) & (kt <= hi)
                d2 = gl.convert_layout(
                    gl.reshape(((kt - lo) >> s).to(gl.int32), [ROWS, CHF // ROWS]),
                    BC,
                    assert_trivial=True,
                )
                m2 = gl.convert_layout(
                    gl.reshape(mt, [ROWS, CHF // ROWS]), BC, assert_trivial=True
                )
                _hist_add(hist, d2, m2, (c2 == 0) & (d2 >= -1))
                gl.barrier()
            b_bin, above, cnt = _pick(sm[0], need, sm[1], sm[2], NW)
            need = need - above
            lo = lo + (b_bin.to(gl.uint32) << s)
            top = lo + ((1 << s) - 1).to(gl.uint32)
            hi = gl.minimum(hi, gl.where(top < lo, ~(lo * 0), top))
            if cnt == need:
                done = need * 0 + 1
            elif s == 0:
                done = need * 0 + 1
                neq = need

    # Final pass: emit keys > lo and first neq keys == lo in exact ascending order
    ng = L * 0
    ne = L * 0
    for p0 in range(0, n_tiles, NW):
        _score_chunk_pages(
            p0,
            mfma_q,
            q_sc,
            wl,
            col_r,
            row_r,
            kb_w,
            kb_d,
            kb_n,
            ks_w,
            ks_n,
            ks_d,
            bt_row,
            kv_ptr,
            chunk_smem,
            stride_blk,
            max_blocks,
            num_blocks,
            NW,
            H,
            D,
            SUB_N,
            PAGE,
            mma,
        )
        o = p0 * PAGE + ti
        kt = _key(chunk_smem.load(LF))
        c = ((o < L) & (kt > lo)).to(gl.int32) | (
            ((o < L) & (kt == lo)).to(gl.int32) << 16
        )
        ex = gl.associative_scan(c, 0, _sum_combine) - c
        eb = ne + (ex >> 16)
        sel = ((c & 0xFFFF) != 0) | ((c > 0xFFFF) & (eb < neq))
        op_idx = ng + (ex & 0xFFFF) + gl.minimum(eb, neq)
        gl.amd.gfx1250.buffer_store(o, out_row, op_idx, mask=sel & (op_idx < K))
        if HAS_VALS:
            val_row = val_ptr + r.to(gl.int64) * val_stride0
            gl.amd.gfx1250.buffer_store(
                chunk_smem.load(LF), val_row, op_idx, mask=sel & (op_idx < K)
            )
        tot = gl.sum(c, axis=0)
        ng += tot & 0xFFFF
        ne += tot >> 16
        gl.barrier()


def _choose_splits(
    batch: int, max_model_len: int, block_size: int, target_programs: int
) -> int:
    """Power-of-2 splits in [1, GMAX] targeting target_programs total CTAs."""
    n_tiles = triton.cdiv(max(1, max_model_len), block_size)
    raw = max(1, min(GMAX, triton.cdiv(target_programs, batch), n_tiles))
    p2 = 1 << (raw.bit_length() - 1)
    if 2 * p2 <= min(GMAX, n_tiles) and p2 * batch < target_programs * 0.75:
        p2 *= 2
    return p2


def dsa_mxfp4_logits_topk(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    indices: torch.Tensor,
    k: int = 2048,
    pages_per_warp: int = 2,
    target_programs: int = 1024,
    out_values: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-atomic fused paged MXFP4 indexer logits + exact ascending top-2048."""
    batch, next_n, num_heads, head_bytes = q.shape
    num_blocks, block_size = kv_cache.shape[:2]
    rows = batch * next_n
    assert (num_heads, head_bytes) == (32, 64) and block_size == 64
    assert k == 2048 and next_n <= 8
    assert indices.shape[0] >= rows and indices.shape[1] >= k and indices.stride(1) == 1
    assert q.is_cuda and q_scale.is_cuda and kv_cache.is_cuda and weights.is_cuda
    assert context_lens.is_cuda and block_tables.is_cuda and indices.is_cuda
    has_vals = out_values is not None
    if out_values is not None:
        assert out_values.is_cuda and out_values.dtype == torch.float32
        assert out_values.shape[0] >= rows and out_values.shape[1] >= k
        assert out_values.stride(1) == 1 and rows * out_values.stride(0) < (1 << 31)

    cache = kv_cache.reshape(num_blocks, -1)
    ctx = context_lens.reshape(-1)
    ctx_per_row = ctx.numel() == rows and next_n > 1

    splits = _choose_splits(batch, max_model_len, block_size, target_programs)
    ls_shift = (NSL // splits).bit_length() - 1
    scr, tab, _nr, _nb, o_ovf = _get_scratch(q.device, rows, splits)

    val_arg = out_values if out_values is not None else weights
    val_s0 = out_values.stride(0) if out_values is not None else 0
    ptrs = (q, q_scale, cache, weights, ctx, block_tables, indices, scr, tab, val_arg)
    assert all(t.data_ptr() != 0 for t in ptrs), "null device pointer"

    _dsa_mxfp4_sample_thresh_kernel[(rows,)](
        q,
        q_scale,
        cache,
        weights,
        ctx,
        block_tables,
        tab,
        stride_q_b=q.stride(0),
        stride_blk=cache.stride(0),
        stride_bt=block_tables.stride(0),
        max_blocks=block_tables.shape[1],
        num_blocks=num_blocks,
        max_model_len=max_model_len,
        NEXT_N=next_n,
        CTX_PER_ROW=ctx_per_row,
        PAGE=block_size,
        K=k,
        PAGES_PER_WARP=pages_per_warp,
        NUM_WARPS=SAMPLE_WARPS,
        GMAX=GMAX,
        CAP=CAP,
        num_warps=SAMPLE_WARPS,
    )

    bm = 2 if next_n >= 2 and next_n != 4 else 1
    nw = max(1, triton.next_power_of_2(next_n) // bm)
    _dsa_mxfp4_logits_filter_kernel[(batch, splits)](
        q,
        cache,
        weights,
        ctx,
        block_tables,
        q_scale,
        scr,
        tab,
        val_arg,
        val_s0,
        o_ovf,
        stride_q_b=q.stride(0),
        stride_blk=cache.stride(0),
        stride_bt=block_tables.stride(0),
        max_blocks=block_tables.shape[1],
        num_blocks=num_blocks,
        max_model_len=max_model_len,
        num_kv_splits=splits,
        ls_shift=ls_shift,
        NEXT_N=next_n,
        CTX_PER_ROW=ctx_per_row,
        PAGE=block_size,
        BM=bm,
        NUM_WARPS=nw,
        SUB_N=32,
        NUM_BUFFERS=4 if next_n > 4 else 3,
        K=k,
        GMAX=GMAX,
        NSL=NSL,
        OVF_CAP=OVF_CAP,
        HAS_VALS=has_vals,
        num_warps=nw,
    )

    _dsa_topk_select_splits_kernel[(rows,)](
        scr,
        tab,
        ctx,
        indices,
        val_arg,
        o_ovf,
        indices.stride(0),
        val_s0,
        max_model_len,
        splits,
        ls_shift,
        NEXT_N=next_n,
        CTX_PER_ROW=ctx_per_row,
        K=k,
        GMAX=GMAX,
        NSL=NSL,
        OVF_CAP=OVF_CAP,
        CAP=CAP,
        num_warps=SEL_WARPS,
        HAS_VALS=has_vals,
    )

    _dsa_mxfp4_fallback_select_kernel[(rows,)](
        q,
        q_scale,
        cache,
        weights,
        ctx,
        block_tables,
        tab,
        indices,
        val_arg,
        out_stride0=indices.stride(0),
        val_stride0=val_s0,
        stride_q_b=q.stride(0),
        stride_blk=cache.stride(0),
        stride_bt=block_tables.stride(0),
        max_blocks=block_tables.shape[1],
        num_blocks=num_blocks,
        max_model_len=max_model_len,
        NEXT_N=next_n,
        CTX_PER_ROW=ctx_per_row,
        PAGE=block_size,
        K=k,
        NUM_WARPS=SAMPLE_WARPS,
        GMAX=GMAX,
        HAS_VALS=has_vals,
        num_warps=SAMPLE_WARPS,
    )
    return indices, tab[:rows, GMAX + 1]
