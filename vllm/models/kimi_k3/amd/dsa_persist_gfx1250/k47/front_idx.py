# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage Group A of persistent FlyDSL gfx1250 DSA DCP1 monokernel (AgentX v1):
1. w_front [5344, 7168] BF16 TDM GEMM (252 CTAs, BN=64, Split-K=3)
2. Dual Q/KV RMSNorm + fp8_k3_mla_640 KV pack (native 2560/2304/pow2) +
   Indexer K LayerNorm/MXFP4 + V weights + Dynamic Proportional 256-CTA Split Planner
3. w_mid [8704, 1536] BF16 TDM GEMM (96 CTAs q_b BN=48 + 128 CTAs wq_index BN=32
   w/ parallel 8-wave reduction & fused MXFP4 Q quant!)
4. Mini Sample Threshold (B CTAs sharing sampled pages across next_n rows, linear vbin!)
   OVERLAPPED with W_UK [24, 128, 512] BF16 TDM GEMM (192 CTAs!)
5. Zero-HBM-Logits MXFP4 Paged MQA Logits (32x16x128 FP4 WMMA + 4-chain FMA +
   32-page prefetched page table + ZERO Pass-1 histogram overhead +
   Heterogeneous-ISL proportional 256-CTA load balancing!)
   + Tie-Safe Dual gt/eq Filter + Fast Value-Binned In-CTA Top-2048 Select
   + Parallel 256-CTA Multi-Pass Refinement (no extra barriers without pending refinement)
"""

from __future__ import annotations

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import tdm_ops_gfx1250 as tdm_ops
from flydsl._mlir.dialects import arith as mlir_arith
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .common import (
    BLOCKS,
    CPOL_DEV,
    CTRL_BAR0,
    CTRL_EPOCH,
    CTRL_HEALTH,
    CTRL_REF_EPOCH,
    CTRL_REFINE,
    CTRL_ROW_COPY,
    CTRL_SK0,
    CTRL_SK_F512,
    FRONT_N,
    HIDDEN,
    IDX_D,
    IDX_H,
    IDX_PAGE,
    KV_LORA,
    LQ,
    N_HEADS,
    Q_DIM,
    QK_NOPE,
    QK_ROPE,
    THREADS,
    TOPK,
    V_DIM,
    WAIT_TICKS,
    WAVE,
    WAVES,
    _gload_agent,
    _gstore_agent,
    bf16_gemm_tdm_loop,
    bf16_pair_i32,
    bf_hi,
    bf_lo,
    code_label,
    divmod_block_size,
    fp32_to_sort_key,
    gptr_i32,
    gptr_i64,
    grid_barrier,
    hw_rsq,
    lds_atomic_add_i32,
    lds_ld_f32,
    lds_ld_i32,
    lds_ld_v2i32,
    lds_ld_v4i32,
    lds_st_f32,
    lds_st_i32,
    lds_st_v2i32,
    lds_st_v4i32,
    mxfp4_scale_from_amax,
    mxfp8_scale_from_amax,
    now64,
    prefetch_code_range,
    probe,
    quant_mxfp4_pair_e2m1,
    raw_barrier,
    rsrc,
    sort_key_to_fp32,
    tdm_load_2d_vnop,
    traced,
    uni,
    wave_ballot_scan,
    wave_max_u32,
    wave_min_u32,
    wave_sum_f32,
    wait_grid_counter,
    wave_sum_i32,
    xor16_f32,
    xor16_i32,
)

# Indexer / Top-2048 scratch constants (flat atomic per-row buffers!)
G_MAX = 256
NSL = 16384  # flat gt candidate slots per row in HBM
NSL_LDS = 16384  # full 128 KB candidate buffer fits in 160 KB LDS (occ=2)!
OVF_CAP = (
    2048  # kept for backward-compat scratch sizing (unused in v3 flat-atomic path!)
)
EQ_CAP = 2048  # == TOPK! Flat per-row tie/above buffer
H_BINS = 1024  # 10-bit histogram bins
SAMPLE_LONG_CTX = 262144  # longer contexts sample 2048 keys instead of 1024
SAMPLE_GROUP_RANK = 12  # rank among the 64 group maxima is this + 1.2 * (samples expected in the top 2048)
SAMPLE_SLACK10 = 48  # tenths of sqrt(lam) added to the histogram rank
H_BINS_256 = 256  # 8-bit 8-wave private LDS histogram (0 cross-wave atomic contention!)
TAB_STRIDE = 16
TAB_THRESH = 0
TAB_LO = 1
TAB_HI = 2
TAB_NEED = 3
TAB_DONE = 4
TAB_GT_TOT = 5
TAB_EQ_TOT = 6
TAB_OVF = 7
TAB_ID_REFINE = 8  # 0: by score, 1: by token ID, 2: check first TOPK only
TAB_SH = 9
TAB_LO_SAFE = 10
TAB_LO_HINT = 11
TAB_SMP_HI = (
    12  # sampled upper bound of the select histogram range (0 = row was not sampled)
)

# Early sweep (L1b, DCP1, M <= 16): issue page loads at kernel entry, score them into LDS while the
# sampler runs, then filter once the request's tagged thresholds land.
ARRIVE = 20  # a row total of the early sweep: candidate count below this bit, arrivals above it
PRELOAD_BANKS = 1  # one request, L1b without W_UK on the sweeping workgroups: all page transfers of a round start before the loop
TURN = 4
ROW_LEN = 1
THR_AHEAD = 1  # look for the thresholds during the last chunk, not only behind it
OWN_LDS = (
    162064  # {threshold, sampled upper bound} from the sampler to `pairs.select_row`
)
PLAN_CPOL = 0  # plan, epoch and flags come from earlier launches, so L1b may read them through L2
EARLY_SWEEP = 1
# Page striping of the early sweep: 1 gives a partial last round to the low workgroups, which finish
# first now that no workgroup waits for the sampler. 0 is the original reversed order.
EARLY_FORWARD = 0
# Select the common case (2048..8192 candidates, <= 32 keys in the boundary bin) from registers.
FAST_SELECT = 0
# The select runs once per launch on the sampler workgroups, which idle at barrier 4 before it.
# Prefetch its code there.
SELECT_PREFETCH = 0

# FastMath flags for NaN-free ReLU (kills 8 redundant v_dual_max_num_f32 canonicalize ops/WMMA!)
_FMF_RELU = (
    mlir_arith.FastMathFlags.nnan
    | mlir_arith.FastMathFlags.ninf
    | mlir_arith.FastMathFlags.nsz
)

# Proportional split plan stored inside ctrl[160..255] (up to 48 requests!)
CTRL_ANY_LONG = (
    122  # 1 if any row needs indexing (ctx > TOPK for DCP1, > 0 for DCP>1), else 0
)
CTRL_PLAN_START = 160  # [48]: cta0 for each request b
CTRL_PLAN_CNT = 208  # [48]: g_b (#CTAs) for each request b


# ---------------------------------------------------------------------------
# Stage 1a: w_front [5344, 7168] BF16 TDM GEMM (1-M-split Split-K=3: reads 76.6 MB ONCE!)
#   - grid==256: 252 CTAs = 84 N-tiles (BN=64) x 3 K-splits (98.4% CU saturation -> 6.7 us @ M=8!)
#   - grid>=512: 501 CTAs = 167 N-tiles (BN=32) x 3 K-splits (1.96 CTAs/CU, STAGES=6/4/3 -> ~6-8 us!)
# ---------------------------------------------------------------------------
@traced
def stage_w_front(
    lds_base,
    hidden_ptr,
    w_front_ptr,
    sk_front_ptr,  # [N_TILES, 3, M_PAD, BN] fp32
    front_out_ptr,  # [M, 5344] bf16
    ctrl_ptr,
    m_rows,
    bid,
    tid,
    wave,
    lane,
    *,
    M_PAD: int,
    GRID_BLOCKS: int = BLOCKS,
    USE_LARGE_LDS: bool = False,
    RELEASE_FRONT: bool = False,
):
    """1-M-split Split-K=3 w_front [5344, 7168] (reads 76.6 MB ONCE, BK=256 ALWAYS!):
    - grid==256: 252 CTAs = 84 N-tiles (BN=64) x 3 K-splits (98.4% CUs; 5-6 stages in 312 KB LDS!)
    - grid>=512: 501 CTAs = 167 N-tiles (BN=32) x 3 K-splits (1.96 CTAs/CU, STAGES=6/4/3!)"""
    USE_501 = GRID_BLOCKS >= 512
    BN_F = 32 if USE_501 else 64
    N_TILES_F = 167 if USE_501 else 84
    SK_F = 3
    N_CTAS = N_TILES_F * SK_F
    N_WAVES_F = 2 if USE_501 else 4
    K_WAVES_F = 4 if USE_501 else 2
    BM_F = M_PAD
    STAGES_F = (
        (6 if BM_F == 16 else (4 if BM_F == 32 else 3))
        if USE_501
        else ((6 if BM_F <= 32 else 5) if USE_LARGE_LDS else (3 if BM_F == 16 else 2))
    )
    CTRL_SK_BASE = CTRL_SK_F512 if USE_501 else CTRL_SK0
    # The 256-CTA L1a has a fixed split count and a private control
    # buffer. Each tile's three arrivals supply the same replay number
    # to thread 0 in all three CTAs. Only that thread polls counters.
    ready = fx.Int32(0)
    if bid < fx.Int32(N_CTAS):
        n_tile = bid // fx.Int32(SK_F)
        sk = bid % fx.Int32(SK_F)
        n_start = n_tile * fx.Int32(BN_F)
        # 7168 / 256 = 28 K-tiles -> splits (10, 9, 9) * 256 = (2560, 2304, 2304)
        k_start = (sk == fx.Int32(0)).select(
            fx.Int32(0),
            (sk == fx.Int32(1)).select(fx.Int32(2560), fx.Int32(4864)),
        )
        k_len = (sk == fx.Int32(0)).select(fx.Int32(2560), fx.Int32(2304))

        accs = bf16_gemm_tdm_loop(
            lds_base,
            hidden_ptr,
            w_front_ptr,
            m_rows,
            fx.Int32(FRONT_N),
            fx.Int32(HIDDEN),
            fx.Int32(HIDDEN),
            fx.Int32(HIDDEN),
            fx.Int32(0),
            n_start,
            k_start,
            k_len,
            wave,
            lane,
            BM=BM_F,
            BN=BN_F,
            BK=256,
            NUM_STAGES=STAGES_F,
            N_WAVES=N_WAVES_F,
            K_WAVES=K_WAVES_F,
        )
        probe(6)

        lane16 = lane % fx.Int32(16)
        half = lane // fx.Int32(16)
        wave_n = wave % fx.Int32(N_WAVES_F)
        wave_k = wave // fx.Int32(N_WAVES_F)
        m_tiles = BM_F // 16

        if wave_k > fx.Int32(0):
            wk_base = lds_base + (wave_k - fx.Int32(1)) * fx.Int32(BM_F * BN_F * 4)
            for mi in range_constexpr(m_tiles):
                row = fx.Int32(mi * 16) + lane16
                col = wave_n * fx.Int32(16) + half * fx.Int32(8)
                v = accs[mi]
                base_off = (row * fx.Int32(BN_F) + col) * fx.Int32(4)
                lds_st_v4i32(
                    wk_base,
                    base_off,
                    Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).bitcast(
                        fx.Int32
                    ),
                )
                lds_st_v4i32(
                    wk_base,
                    base_off + fx.Int32(16),
                    Vec.from_elements([v[4], v[5], v[6], v[7]], fx.Float32).bitcast(
                        fx.Int32
                    ),
                )
        raw_barrier()

        sk_rs = rsrc(sk_front_ptr)
        tile_elems = BM_F * BN_F
        sk_base = (n_tile * fx.Int32(SK_F) + sk) * fx.Int32(tile_elems)
        if wave_k == fx.Int32(0):
            for mi in range_constexpr(m_tiles):
                row_g = fx.Int32(mi * 16) + lane16
                if row_g < m_rows:
                    col = wave_n * fx.Int32(16) + half * fx.Int32(8)
                    base_off = (row_g * fx.Int32(BN_F) + col) * fx.Int32(4)
                    v = accs[mi]
                    sv = [fx.Float32(v[j]) for j in range_constexpr(8)]
                    for wk in range_constexpr(K_WAVES_F - 1):
                        wk_b = lds_base + fx.Int32(wk * BM_F * BN_F * 4)
                        p0 = lds_ld_v4i32(wk_b, base_off).bitcast(fx.Float32)
                        p1 = lds_ld_v4i32(wk_b, base_off + fx.Int32(16)).bitcast(
                            fx.Float32
                        )
                        for j in range_constexpr(4):
                            sv[j] = sv[j] + fx.Float32(p0[j])
                            sv[j + 4] = sv[j + 4] + fx.Float32(p1[j])
                    dst_f = sk_base + row_g * fx.Int32(BN_F) + col
                    bo.buffer_store(
                        Vec.from_elements(sv[:4], fx.Float32),
                        sk_rs,
                        dst_f,
                        cache_modifier=CPOL_DEV,
                    )
                    bo.buffer_store(
                        Vec.from_elements(sv[4:], fx.Float32),
                        sk_rs,
                        dst_f + fx.Int32(4),
                        cache_modifier=CPOL_DEV,
                    )

        rocdl.s_wait_storecnt(0)
        gpu.barrier()
        is_last = fx.Int32(0)
        if tid == fx.Int32(0):
            cnt_addr = (
                fx.Int64(ctrl_ptr)
                + fx.Int64(CTRL_SK_BASE) * fx.Int64(4)
                + fx.Int64(n_tile) * fx.Int64(4)
            )
            # A power-of-two stride keeps the split count and replay
            # number consistent across both signed and unsigned wrap.
            # SK0 contributes two credits. SK1 and SK2 contribute one each.
            sk_credit = (sk == fx.Int32(0)).select(fx.Int32(2), fx.Int32(1))
            prev = fx.Int32(
                fx.atomic_add(gptr_i32(cnt_addr), sk_credit, syncscope="agent")
            )
            last = (prev & fx.Int32(3)) + sk_credit == fx.Int32(4)
            if const_expr(RELEASE_FRONT):
                epoch = (prev.bitcast(fx.Uint32) >> fx.Uint32(2)) + fx.Uint32(1)
                ready = (epoch * fx.Uint32(GRID_BLOCKS)).bitcast(fx.Int32)
            lds_st_i32(lds_base, fx.Int32(0), last.select(fx.Int32(1), fx.Int32(0)))
        raw_barrier()
        is_last = lds_ld_i32(lds_base, fx.Int32(0))
        probe(7)

        if is_last != fx.Int32(0):
            fo_rs = rsrc(front_out_ptr)
            n_chunks8 = (m_rows * fx.Int32(BN_F)) // fx.Int32(8)
            base0 = n_tile * fx.Int32(SK_F * tile_elems)
            cid = tid
            while cid < n_chunks8:
                r_c = (cid * fx.Int32(8)) // fx.Int32(BN_F)
                c_c = (cid * fx.Int32(8)) % fx.Int32(BN_F)
                if n_start + c_c < fx.Int32(FRONT_N):
                    off_c = r_c * fx.Int32(BN_F) + c_c
                    a0 = Vec(
                        bo.buffer_load(
                            sk_rs,
                            base0 + off_c,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    a1 = Vec(
                        bo.buffer_load(
                            sk_rs,
                            base0 + off_c + fx.Int32(4),
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    b0 = Vec(
                        bo.buffer_load(
                            sk_rs,
                            base0 + fx.Int32(tile_elems) + off_c,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    b1 = Vec(
                        bo.buffer_load(
                            sk_rs,
                            base0 + fx.Int32(tile_elems) + off_c + fx.Int32(4),
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    c0 = Vec(
                        bo.buffer_load(
                            sk_rs,
                            base0 + fx.Int32(2 * tile_elems) + off_c,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    c1 = Vec(
                        bo.buffer_load(
                            sk_rs,
                            base0 + fx.Int32(2 * tile_elems) + off_c + fx.Int32(4),
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    s0 = a0 + b0 + c0
                    s1 = a1 + b1 + c1
                    pk = Vec.from_elements(
                        [
                            bf16_pair_i32(s0[0], s0[1]),
                            bf16_pair_i32(s0[2], s0[3]),
                            bf16_pair_i32(s1[0], s1[1]),
                            bf16_pair_i32(s1[2], s1[3]),
                        ],
                        fx.Int32,
                    )
                    dst = (r_c * fx.Int32(FRONT_N) + n_start + c_c) // fx.Int32(2)
                    bo.buffer_store(pk, fo_rs, dst, cache_modifier=CPOL_DEV)
                cid = cid + fx.Int32(THREADS)
            if const_expr(RELEASE_FRONT):
                # Only Q/KV (33 tiles) and index projections (3 tiles)
                # feed the next stage. Gate columns are read by L2.
                if (n_tile < fx.Int32(33)) | (n_tile >= fx.Int32(81)):
                    rocdl.s_wait_storecnt(0)
                    gpu.barrier()
                    if tid == fx.Int32(0):
                        # Exactly 36 final CTAs publish per replay. Tile
                        # zero adds 220 credits to keep a 256-count stride.
                        slot = fx.Int32(672)
                        credit = (n_tile == fx.Int32(0)).select(
                            fx.Int32(221), fx.Int32(1)
                        )
                        addr_sig = ctrl_ptr + fx.Int64(
                            slot + fx.Int32(CTRL_BAR0)
                        ) * fx.Int64(4)
                        _ = fx.atomic_add(gptr_i32(addr_sig), credit, syncscope="agent")
    return ready


# ---------------------------------------------------------------------------
# Stage 1b: Dual Q/KV RMSNorm + fp8_k3_mla_640 KV pack + Indexer K/V prologue
#           + Dynamic Proportional 256-CTA Split Planner (heterogeneous ISL!)
# ---------------------------------------------------------------------------
@traced
def stage_norms_and_packs(
    lds_base,
    front_out_ptr,
    q_nw_ptr,
    kv_nw_ptr,
    q_c_norm_ptr,
    k_norm_w_ptr,
    k_norm_b_ptr,
    idx_cache_ptr,
    idx_slots_ptr,
    weights_ptr,
    mla_cache_ptr,
    mla_slots_ptr,
    seq_lens_ptr,
    idx_tab_ptr,
    ctrl_ptr,
    stride_idx_blk,
    stride_mla_blk,
    eps_q_f32,
    eps_kv_f32,
    eps_idx_f32,
    weight_scale_f32,
    softmax_scale_f32,
    m_rows,
    batch_size,
    next_n,
    bid,
    tid,
    wave,
    lane,
    *,
    MLA_BLOCK_SIZE: int,
    GRID_BLOCKS: int = BLOCKS,
    HAS_VALS: bool = False,
    plan_ctrl_ptr=None,
    EARLY_Q: bool = False,
    IDX_SLOT_WORDS: int = 1,
):
    """CTAs 0..M-1: Dual RMSNorm + KV pack + Indexer K/V pack (NO hist_buf zeroing!).
    CTA 255 (wave 0): computes exact proportional GRID_BLOCKS split plan across heterogeneous seq_lens!"""
    if (bid == fx.Int32(255)) & (wave == fx.Int32(0)):
        ctrl_rs = rsrc(
            plan_ctrl_ptr if const_expr(plan_ctrl_ptr is not None) else ctrl_ptr
        )
        sl_rs = rsrc(seq_lens_ptr)
        if lane == fx.Int32(0):
            bo.buffer_store(
                fx.Int32(0), ctrl_rs, fx.Int32(CTRL_REFINE), cache_modifier=CPOL_DEV
            )
            bo.buffer_store(
                fx.Int32(0), ctrl_rs, fx.Int32(120), cache_modifier=CPOL_DEV
            )
            bo.buffer_store(
                fx.Int32(0), ctrl_rs, fx.Int32(121), cache_modifier=CPOL_DEV
            )

        # Wave-parallel proportional split planner across all batch_size <= 32 requests (0 64-bit divs!)
        min_active_len = 0 if HAS_VALS else TOPK
        np = fx.Int32(0)
        if lane < batch_size:
            mc = fx.Int32(0)
            j = fx.Int32(0)
            while j < next_n:
                cj = fx.Int32(
                    bo.buffer_load(sl_rs, lane * next_n + j, vec_width=1, dtype=T.i32)
                )
                mc = (cj > mc).select(cj, mc)
                j = j + fx.Int32(1)
            np = (mc > fx.Int32(min_active_len)).select(
                (mc + fx.Int32(IDX_PAGE - 1)) // fx.Int32(IDX_PAGE), fx.Int32(0)
            )

        tot_np = wave_sum_i32(np)
        n_act = wave_sum_i32((np > fx.Int32(0)).select(fx.Int32(1), fx.Int32(0)))
        if lane == fx.Int32(0):
            bo.buffer_store(
                (tot_np > fx.Int32(0)).select(fx.Int32(1), fx.Int32(0)),
                ctrl_rs,
                fx.Int32(CTRL_ANY_LONG),
                cache_modifier=CPOL_DEV,
            )

        if tot_np == fx.Int32(0):
            if lane < batch_size:
                bo.buffer_store(
                    fx.Int32(0),
                    ctrl_rs,
                    fx.Int32(CTRL_PLAN_START) + lane,
                    cache_modifier=CPOL_DEV,
                )
                bo.buffer_store(
                    fx.Int32(0),
                    ctrl_rs,
                    fx.Int32(CTRL_PLAN_CNT) + lane,
                    cache_modifier=CPOL_DEV,
                )
        else:
            rem_pool = fx.Int32(GRID_BLOCKS) - n_act
            gb = (np > fx.Int32(0)).select(
                fx.Int32(1) + (np * rem_pool) // tot_np, fx.Int32(0)
            )
            assigned = wave_sum_i32(gb)
            diff = fx.Int32(GRID_BLOCKS) - assigned
            # Butterfly argmax(np) -> assign rounding remainder to the longest request (exact sum == GRID_BLOCKS!)
            bn = (lane < batch_size).select(np, fx.Int32(-1))
            bi = lane
            for off_a in (16, 8, 4, 2, 1):
                on = bn.shuffle_xor(off_a, WAVE)
                oi = bi.shuffle_xor(off_a, WAVE)
                take = (on > bn) | ((on == bn) & (oi < bi))
                bn = take.select(on, bn)
                bi = take.select(oi, bi)
            gb = gb + (lane == bi).select(diff, fx.Int32(0))
            # Exclusive wave prefix sum of gb -> CTRL_PLAN_START[lane]
            gb_inc = gb
            for sh_p in (1, 2, 4, 8, 16):
                up = fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32,
                        fx.max(lane - fx.Int32(sh_p), fx.Int32(0)) * fx.Int32(4),
                        gb_inc.ir_value(),
                    )
                )
                gb_inc = gb_inc + (lane >= fx.Int32(sh_p)).select(up, fx.Int32(0))
            if lane < batch_size:
                bo.buffer_store(
                    gb_inc - gb,
                    ctrl_rs,
                    fx.Int32(CTRL_PLAN_START) + lane,
                    cache_modifier=CPOL_DEV,
                )
                bo.buffer_store(
                    gb, ctrl_rs, fx.Int32(CTRL_PLAN_CNT) + lane, cache_modifier=CPOL_DEV
                )

    if bid < m_rows:
        t = bid
        if tid < fx.Int32(TAB_STRIDE):
            bo.buffer_store(
                fx.Int32(0),
                rsrc(idx_tab_ptr),
                t * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_THRESH) + tid,
                cache_modifier=CPOL_DEV,
            )

        fo_rs = rsrc(front_out_ptr)
        row_base_i32 = (t * fx.Int32(FRONT_N)) // fx.Int32(2)

        # ---- Part A: Dual Q/KV RMSNorm ----
        is_q = wave < fx.Int32(6)
        col8 = is_q.select(
            tid * fx.Int32(4), fx.Int32(LQ // 2) + (tid - fx.Int32(192)) * fx.Int32(4)
        )
        raw4 = Vec(
            bo.buffer_load(
                fo_rs,
                row_base_i32 + col8,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        vals = []
        sq = fx.Float32(0.0)
        for j in range_constexpr(4):
            lo = bf_lo(raw4[j])
            hi = bf_hi(raw4[j])
            vals.append(lo)
            vals.append(hi)
            sq = sq + lo * lo + hi * hi
        w_sq = wave_sum_f32(sq)
        if lane == fx.Int32(0):
            lds_st_f32(lds_base, wave * fx.Int32(4), w_sq)
        raw_barrier()

        q_ss = lds_ld_f32(lds_base, fx.Int32(0))
        for w in range_constexpr(1, 6):
            q_ss = q_ss + lds_ld_f32(lds_base, fx.Int32(w * 4))
        kv_ss = lds_ld_f32(lds_base, fx.Int32(24)) + lds_ld_f32(lds_base, fx.Int32(28))

        if is_q:
            rq = hw_rsq(q_ss * fx.Float32(1.0 / LQ) + eps_q_f32)
            nw4 = Vec(
                bo.buffer_load(
                    rsrc(q_nw_ptr), tid * fx.Int32(4), vec_width=4, dtype=T.i32
                )
            )
            out_w = []
            for j in range_constexpr(4):
                o0 = vals[2 * j] * rq * bf_lo(nw4[j])
                o1 = vals[2 * j + 1] * rq * bf_hi(nw4[j])
                out_w.append(bf16_pair_i32(o0, o1))
            bo.buffer_store(
                Vec.from_elements(out_w, fx.Int32),
                rsrc(q_c_norm_ptr),
                t * fx.Int32(LQ // 2) + tid * fx.Int32(4),
                cache_modifier=CPOL_DEV,
            )
            if const_expr(EARLY_Q):
                # Each of six Q waves publishes its own stores. Wave 0
                # of row 0 brings the total to 512 credits for every M.
                # The mid projection can begin while the KV waves finish.
                rocdl.s_wait_storecnt(0)
                if lane == fx.Int32(0):
                    lead = (bid == fx.Int32(0)) & (wave == fx.Int32(0))
                    credit = lead.select(
                        fx.Int32(513) - m_rows * fx.Int32(6), fx.Int32(1)
                    )
                    addr = ctrl_ptr + fx.Int64((CTRL_BAR0 + 1) * 4)
                    _ = fx.atomic_add(gptr_i32(addr), credit, syncscope="agent")
        else:
            sl_v2 = Vec(
                bo.buffer_load(
                    rsrc(mla_slots_ptr), t * fx.Int32(2), vec_width=2, dtype=T.i32
                )
            )
            mla_slot = (fx.Int64(sl_v2[1]) << fx.Int64(32)) | (
                fx.Int64(sl_v2[0]) & fx.Int64(0xFFFFFFFF)
            )
            if mla_slot >= fx.Int64(0):
                rkv = hw_rsq(kv_ss * fx.Float32(1.0 / KV_LORA) + eps_kv_f32)
                kv_tid = tid - fx.Int32(192)
                kw4 = Vec(
                    bo.buffer_load(
                        rsrc(kv_nw_ptr), kv_tid * fx.Int32(4), vec_width=4, dtype=T.i32
                    )
                )
                kn = []
                am = fx.Float32(0.0)
                for j in range_constexpr(4):
                    x0 = fx.Float32((vals[2 * j] * rkv * bf_lo(kw4[j])).to(fx.BFloat16))
                    x1 = fx.Float32(
                        (vals[2 * j + 1] * rkv * bf_hi(kw4[j])).to(fx.BFloat16)
                    )
                    kn.append(x0)
                    kn.append(x1)
                    am = am.maximumf(fmath.absf(x0)).maximumf(fmath.absf(x1))
                for off in (4, 2, 1):
                    am = am.maximumf(am.shuffle_xor(off, WAVE))
                eb, inv_sc = mxfp8_scale_from_amax(am)
                v8 = Vec.from_elements(kn, fx.Float32)
                p2 = Vec(
                    rocdl.cvt_scalef32_pk8_fp8_f32(
                        T.vec(2, T.i32),
                        (v8 * Vec.filled(8, inv_sc, fx.Float32)).ir_value(),
                        fx.Float32(1.0).ir_value(),
                    )
                )
                blk, off_in_blk = divmod_block_size(fx.Int32(mla_slot), MLA_BLOCK_SIZE)
                rec_addr = (
                    fx.Int64(mla_cache_ptr)
                    + fx.Int64(blk) * fx.Int64(stride_mla_blk)
                    + fx.Int64(off_in_blk) * fx.Int64(640)
                )
                rec_rs = bo.create_buffer_resource_from_addr(rec_addr)
                bo.buffer_store(
                    p2, rec_rs, kv_tid * fx.Int32(2), cache_modifier=CPOL_DEV
                )
                grp = kv_tid // fx.Int32(8)
                if (kv_tid & fx.Int32(7)) == fx.Int32(0):
                    lds_st_i32(lds_base, fx.Int32(64) + grp * fx.Int32(4), eb)
                if kv_tid < fx.Int32(8):
                    pe4 = Vec(
                        bo.buffer_load(
                            fo_rs,
                            row_base_i32
                            + fx.Int32((LQ + KV_LORA) // 2)
                            + kv_tid * fx.Int32(4),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    pev = []
                    pe_am = fx.Float32(0.0)
                    for j in range_constexpr(4):
                        p0 = bf_lo(pe4[j])
                        p1 = bf_hi(pe4[j])
                        pev.append(p0)
                        pev.append(p1)
                        pe_am = pe_am.maximumf(fmath.absf(p0)).maximumf(fmath.absf(p1))
                    for off in (4, 2, 1):
                        pe_am = pe_am.maximumf(pe_am.shuffle_xor(off, WAVE))
                    pe_eb, pe_inv = mxfp8_scale_from_amax(pe_am)
                    pe_v8 = Vec.from_elements(pev, fx.Float32)
                    pe_p2 = Vec(
                        rocdl.cvt_scalef32_pk8_fp8_f32(
                            T.vec(2, T.i32),
                            (pe_v8 * Vec.filled(8, pe_inv, fx.Float32)).ir_value(),
                            fx.Float32(1.0).ir_value(),
                        )
                    )
                    bo.buffer_store(
                        pe_p2,
                        rec_rs,
                        fx.Int32(128) + kv_tid * fx.Int32(2),
                        cache_modifier=CPOL_DEV,
                    )
                    if kv_tid == fx.Int32(0):
                        lds_st_i32(lds_base, fx.Int32(96), pe_eb)
                        lds_st_i32(
                            lds_base,
                            fx.Int32(100),
                            fx.Int32(rec_addr & fx.Int64(0xFFFFFFFF)),
                        )
                        lds_st_i32(
                            lds_base,
                            fx.Int32(104),
                            fx.Int32((rec_addr >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)),
                        )
                        lds_st_i32(lds_base, fx.Int32(108), fx.Int32(1))
            elif (wave == fx.Int32(6)) & (lane == fx.Int32(0)):
                lds_st_i32(lds_base, fx.Int32(108), fx.Int32(0))

        raw_barrier()

        if (wave == fx.Int32(6)) & (lane < fx.Int32(16)):
            has_rec = lds_ld_i32(lds_base, fx.Int32(108))
            if has_rec != fx.Int32(0):
                ra_lo = fx.Int64(lds_ld_i32(lds_base, fx.Int32(100))) & fx.Int64(
                    0xFFFFFFFF
                )
                ra_hi = fx.Int64(lds_ld_i32(lds_base, fx.Int32(104))) << fx.Int64(32)
                rec_rs = bo.create_buffer_resource_from_addr(ra_hi | ra_lo)
                w_tail = fx.Int32(0)
                if lane < fx.Int32(4):
                    e0 = lds_ld_i32(
                        lds_base, fx.Int32(64) + (lane * fx.Int32(2)) * fx.Int32(4)
                    )
                    e1 = lds_ld_i32(
                        lds_base,
                        fx.Int32(64) + (lane * fx.Int32(2) + fx.Int32(1)) * fx.Int32(4),
                    )
                    w_tail = (
                        e0
                        | (e0 << fx.Int32(8))
                        | (e1 << fx.Int32(16))
                        | (e1 << fx.Int32(24))
                    )
                if lane == fx.Int32(4):
                    ep = lds_ld_i32(lds_base, fx.Int32(96))
                    w_tail = ep | (ep << fx.Int32(8))
                bo.buffer_store(
                    w_tail, rec_rs, fx.Int32(144) + lane, cache_modifier=CPOL_DEV
                )

    # Indexer K/V use the front GEMM output and the incoming slot mapping
    # directly. Separate CTAs can run these while Q/KV normalization finishes.
    if (bid >= fx.Int32(64)) & (bid < fx.Int32(64) + m_rows):
        t = bid - fx.Int32(64)
        fo_rs = rsrc(front_out_ptr)
        row_base_i32 = (t * fx.Int32(FRONT_N)) // fx.Int32(2)
        # ---- Part B: Wave 0 = Indexer K LayerNorm + MXFP4 Cache Write ----
        if wave == fx.Int32(0):
            # On little-endian gfx1250 the low word matches the int32 cast,
            # including the negative padding sentinel, for both slot layouts.
            idx_slot = fx.Int32(
                bo.buffer_load(
                    rsrc(idx_slots_ptr),
                    t * fx.Int32(IDX_SLOT_WORDS),
                    vec_width=1,
                    dtype=T.i32,
                )
            )
            if idx_slot >= fx.Int32(0):
                ik_off = row_base_i32 + fx.Int32(
                    (LQ + KV_LORA + QK_ROPE + N_HEADS * V_DIM) // 2
                )
                k2 = Vec(
                    bo.buffer_load(
                        fo_rs,
                        ik_off + lane * fx.Int32(2),
                        vec_width=2,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                kv = [bf_lo(k2[0]), bf_hi(k2[0]), bf_lo(k2[1]), bf_hi(k2[1])]
                lsum = kv[0] + kv[1] + kv[2] + kv[3]
                mean = wave_sum_f32(lsum) * fx.Float32(1.0 / 128.0)
                d0, d1, d2, d3 = kv[0] - mean, kv[1] - mean, kv[2] - mean, kv[3] - mean
                var = wave_sum_f32(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * fx.Float32(
                    1.0 / 128.0
                )
                rstd = hw_rsq(var + eps_idx_f32)
                nw4 = Vec(
                    bo.buffer_load(
                        rsrc(k_norm_w_ptr), lane * fx.Int32(4), vec_width=4, dtype=T.f32
                    )
                )
                nb4 = Vec(
                    bo.buffer_load(
                        rsrc(k_norm_b_ptr), lane * fx.Int32(4), vec_width=4, dtype=T.f32
                    )
                )
                ds = [d0, d1, d2, d3]
                yv = []
                am = fx.Float32(0.0)
                for j in range_constexpr(4):
                    w_bf = fx.Float32(nw4[j].to(fx.BFloat16))
                    b_bf = fx.Float32(nb4[j].to(fx.BFloat16))
                    y = fx.Float32((w_bf * (rstd * ds[j]) + b_bf).to(fx.BFloat16))
                    yv.append(y)
                    am = am.maximumf(fmath.absf(y))
                for off in (4, 2, 1):
                    am = am.maximumf(am.shuffle_xor(off, WAVE))
                exp, inv_sc = mxfp4_scale_from_amax(am)
                b0 = quant_mxfp4_pair_e2m1(yv[0], yv[1], inv_sc)
                b1 = quant_mxfp4_pair_e2m1(yv[2], yv[3], inv_sc)
                b01 = b0 | (b1 << fx.Int32(8))
                other = b01.shuffle_xor(1, WAVE)
                dw = b01 | (other << fx.Int32(16))
                page = idx_slot // fx.Int32(IDX_PAGE)
                poff = idx_slot % fx.Int32(IDX_PAGE)
                pg_addr = fx.Int64(idx_cache_ptr) + fx.Int64(page) * fx.Int64(
                    stride_idx_blk
                )
                pg_rs = bo.create_buffer_resource_from_addr(pg_addr)
                if (lane & fx.Int32(1)) == fx.Int32(0):
                    bo.buffer_store(
                        dw,
                        pg_rs,
                        poff * fx.Int32(16) + (lane >> fx.Int32(1)),
                        cache_modifier=CPOL_DEV,
                    )
                s0 = fx.Int32(
                    rocdl.readlane(T.i32, exp.ir_value(), fx.Int32(0).ir_value())
                )
                s1 = fx.Int32(
                    rocdl.readlane(T.i32, exp.ir_value(), fx.Int32(8).ir_value())
                )
                s2 = fx.Int32(
                    rocdl.readlane(T.i32, exp.ir_value(), fx.Int32(16).ir_value())
                )
                s3 = fx.Int32(
                    rocdl.readlane(T.i32, exp.ir_value(), fx.Int32(24).ir_value())
                )
                if lane == fx.Int32(0):
                    sc_dw = (
                        s0
                        | (s1 << fx.Int32(8))
                        | (s2 << fx.Int32(16))
                        | (s3 << fx.Int32(24))
                    )
                    bo.buffer_store(
                        sc_dw, pg_rs, fx.Int32(1024) + poff, cache_modifier=CPOL_DEV
                    )

    if (bid >= fx.Int32(128)) & (bid < fx.Int32(128) + m_rows):
        t = bid - fx.Int32(128)
        fo_rs = rsrc(front_out_ptr)
        row_base_i32 = (t * fx.Int32(FRONT_N)) // fx.Int32(2)
        # ---- Part C: Wave 1 = Indexer V Weights ----
        if wave == fx.Int32(1):
            iv_off = row_base_i32 + fx.Int32(
                (LQ + KV_LORA + QK_ROPE + N_HEADS * V_DIM + IDX_D) // 2
            )
            dw = fx.Int32(
                bo.buffer_load(
                    fo_rs,
                    iv_off + (lane >> fx.Int32(1)),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            vf = ((lane & fx.Int32(1)) == fx.Int32(0)).select(bf_lo(dw), bf_hi(dw))
            v_bf = fx.Float32((vf * weight_scale_f32).to(fx.BFloat16))
            bo.buffer_store(
                v_bf * softmax_scale_f32,
                rsrc(weights_ptr),
                t * fx.Int32(IDX_H) + lane,
                cache_modifier=CPOL_DEV,
            )


# ---------------------------------------------------------------------------
# Stage 2: w_mid [8704, 1536] BF16 TDM GEMM (parallel 1-barrier reduction!)
#   CTAs 0..95  : q_b [4608, 1536] (BN=48) -> q_nope & q_pe
#   CTAs 96..223: wq_index [4096, 1536] (BN=32) -> FUSED MXFP4 q_payload & q_scales!
# ---------------------------------------------------------------------------
@traced
def stage_w_mid(
    lds_base,
    q_c_norm_ptr,
    w_mid_ptr,
    q_nope_ptr,
    q_pe_ptr,
    q_payload_ptr,
    q_scales_ptr,
    m_rows,
    bid,
    tid,
    wave,
    lane,
    *,
    M_PAD: int,
    GRID_BLOCKS: int = BLOCKS,
    USE_LARGE_LDS: bool = False,
    BULK_MID: bool = False,
    FILL_A=None,
):
    """1-M-split ZERO weight duplication w_mid [8704, 1536] (reads 26.7 MB ONCE!):
    - grid>=512: 272 CTAs (144 q_b BN=32 + 128 wq_index BN=32, N_WAVES=2, K_WAVES=4 -> 2x faster epilogue!)
    - grid==256: 224 CTAs (96 q_b BN=48 + 128 wq_index BN=32; 5-stage 1-barrier ring in 312 KB LDS!)"""
    lane16 = lane % fx.Int32(16)
    half = lane // fx.Int32(16)
    BM_M = M_PAD
    m_tiles = BM_M // 16
    USE_272 = GRID_BLOCKS >= 512
    QB_BN = 32 if USE_272 else 48
    QB_CTAS = 144 if USE_272 else 96
    TOTAL_CTAS = QB_CTAS + 128
    # Full LDS budget: BK=256 ALWAYS + deep 1-barrier ring (5 stages in 312 KB LDS at g=256!)
    BK_M = 256
    STAGES_32 = (
        5
        if (USE_LARGE_LDS and not USE_272)
        else (6 if BM_M == 16 else (4 if BM_M == 32 else 3))
    )
    STAGES_48 = (
        5
        if (USE_LARGE_LDS and not USE_272)
        else (4 if BM_M == 16 else (3 if BM_M == 32 else 2))
    )

    if const_expr(USE_272):
        if bid < fx.Int32(TOTAL_CTAS):
            # Unified single bf16_gemm_tdm_loop for ALL 272 CTAs (q_b [0..4607] + wq_index [4608..8703])!
            # Cuts w_mid ELF size in half (-7.5 KB I-cache!) with identical runtime schedule.
            n_start_u = bid * fx.Int32(32)
            accs_u = bf16_gemm_tdm_loop(
                lds_base,
                q_c_norm_ptr,
                w_mid_ptr,
                m_rows,
                fx.Int32(4608 + 4096),
                fx.Int32(LQ),
                fx.Int32(LQ),
                fx.Int32(LQ),
                fx.Int32(0),
                n_start_u,
                fx.Int32(0),
                fx.Int32(LQ),
                wave,
                lane,
                BM=BM_M,
                BN=32,
                BK=BK_M,
                NUM_STAGES=STAGES_32,
                N_WAVES=2,
                K_WAVES=4,
            )
            wave_n_u = wave % fx.Int32(2)
            wave_k_u = wave // fx.Int32(2)
            if bid < fx.Int32(QB_CTAS):
                if wave_k_u > fx.Int32(0):
                    wk_base = lds_base + (wave_k_u - fx.Int32(1)) * fx.Int32(
                        BM_M * 32 * 4
                    )
                    for mi in range_constexpr(m_tiles):
                        row = fx.Int32(mi * 16) + lane16
                        col = wave_n_u * fx.Int32(16) + half * fx.Int32(8)
                        v = accs_u[mi]
                        off_w = (row * fx.Int32(32) + col) * fx.Int32(4)
                        lds_st_v4i32(
                            wk_base,
                            off_w,
                            Vec.from_elements(
                                [v[0], v[1], v[2], v[3]], fx.Float32
                            ).bitcast(fx.Int32),
                        )
                        lds_st_v4i32(
                            wk_base,
                            off_w + fx.Int32(16),
                            Vec.from_elements(
                                [v[4], v[5], v[6], v[7]], fx.Float32
                            ).bitcast(fx.Int32),
                        )
                raw_barrier()

                if wave_k_u == fx.Int32(0):
                    qn_rs = rsrc(q_nope_ptr)
                    qp_rs = rsrc(q_pe_ptr)
                    col = wave_n_u * fx.Int32(16) + half * fx.Int32(8)
                    gcol = n_start_u + col
                    h = gcol // fx.Int32(Q_DIM)
                    d_in_h = gcol % fx.Int32(Q_DIM)
                    for mi in range_constexpr(m_tiles):
                        rg = fx.Int32(mi * 16) + lane16
                        if rg < m_rows:
                            off_w = (rg * fx.Int32(32) + col) * fx.Int32(4)
                            v = accs_u[mi]
                            s = [fx.Float32(v[j]) for j in range_constexpr(8)]
                            for wk in range_constexpr(3):
                                wk_b = lds_base + fx.Int32(wk * BM_M * 32 * 4)
                                p0 = lds_ld_v4i32(wk_b, off_w).bitcast(fx.Float32)
                                p1 = lds_ld_v4i32(wk_b, off_w + fx.Int32(16)).bitcast(
                                    fx.Float32
                                )
                                for e in range_constexpr(4):
                                    s[e] = s[e] + fx.Float32(p0[e])
                                    s[4 + e] = s[4 + e] + fx.Float32(p1[e])
                            pk = Vec.from_elements(
                                [
                                    bf16_pair_i32(s[2 * j], s[2 * j + 1])
                                    for j in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            if d_in_h < fx.Int32(QK_NOPE):
                                bo.buffer_store(
                                    pk,
                                    qn_rs,
                                    (
                                        (rg * fx.Int32(N_HEADS) + h) * fx.Int32(QK_NOPE)
                                        + d_in_h
                                    )
                                    // fx.Int32(2),
                                    cache_modifier=CPOL_DEV,
                                )
                            else:
                                bo.buffer_store(
                                    pk,
                                    qp_rs,
                                    (
                                        (rg * fx.Int32(N_HEADS) + h) * fx.Int32(QK_ROPE)
                                        + (d_in_h - fx.Int32(QK_NOPE))
                                    )
                                    // fx.Int32(2),
                                    cache_modifier=CPOL_DEV,
                                )
            else:
                idx_tile = bid - fx.Int32(QB_CTAS)
                tile_stride = BM_M * 32
                for mi in range_constexpr(m_tiles):
                    v = accs_u[mi]
                    row = fx.Int32(mi * 16) + lane16
                    col = wave_n_u * fx.Int32(16) + half * fx.Int32(8)
                    off_w = (
                        wave_k_u * fx.Int32(tile_stride) + row * fx.Int32(32) + col
                    ) * fx.Int32(4)
                    lds_st_v4i32(
                        lds_base,
                        off_w,
                        Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).bitcast(
                            fx.Int32
                        ),
                    )
                    lds_st_v4i32(
                        lds_base,
                        off_w + fx.Int32(16),
                        Vec.from_elements([v[4], v[5], v[6], v[7]], fx.Float32).bitcast(
                            fx.Int32
                        ),
                    )
                raw_barrier()

                if wave < fx.Int32(m_tiles):
                    qp_rs = rsrc(q_payload_ptr)
                    qs_rs = rsrc(q_scales_ptr)
                    head = idx_tile // fx.Int32(4)
                    grp = idx_tile % fx.Int32(4)
                    row_g = wave * fx.Int32(16) + lane16
                    if row_g < m_rows:
                        s0 = [fx.Float32(0.0)] * 8
                        s1 = [fx.Float32(0.0)] * 8
                        for wk in range_constexpr(4):
                            b0 = (
                                fx.Int32(wk * tile_stride)
                                + row_g * fx.Int32(32)
                                + half * fx.Int32(8)
                            ) * fx.Int32(4)
                            p0 = lds_ld_v4i32(lds_base, b0).bitcast(fx.Float32)
                            p1 = lds_ld_v4i32(lds_base, b0 + fx.Int32(16)).bitcast(
                                fx.Float32
                            )
                            q0 = lds_ld_v4i32(lds_base, b0 + fx.Int32(64)).bitcast(
                                fx.Float32
                            )
                            q1 = lds_ld_v4i32(lds_base, b0 + fx.Int32(80)).bitcast(
                                fx.Float32
                            )
                            for e in range_constexpr(4):
                                s0[e] = s0[e] + p0[e]
                                s0[4 + e] = s0[4 + e] + p1[e]
                                s1[e] = s1[e] + q0[e]
                                s1[4 + e] = s1[4 + e] + q1[e]
                        am16 = fx.Float32(0.0)
                        for e in range_constexpr(8):
                            s0[e] = fx.Float32(s0[e].to(fx.BFloat16))
                            s1[e] = fx.Float32(s1[e].to(fx.BFloat16))
                            am16 = am16.maximumf(fmath.absf(s0[e])).maximumf(
                                fmath.absf(s1[e])
                            )
                        amax = am16.maximumf(xor16_f32(am16))
                        exp, inv_sc = mxfp4_scale_from_amax(amax)
                        dw0 = fx.Int32(0)
                        dw1 = fx.Int32(0)
                        for j in range_constexpr(4):
                            dw0 = dw0 | (
                                quant_mxfp4_pair_e2m1(s0[2 * j], s0[2 * j + 1], inv_sc)
                                << fx.Int32(8 * j)
                            )
                            dw1 = dw1 | (
                                quant_mxfp4_pair_e2m1(s1[2 * j], s1[2 * j + 1], inv_sc)
                                << fx.Int32(8 * j)
                            )
                        p_dw_base = (row_g * fx.Int32(IDX_H) + head) * fx.Int32(
                            16
                        ) + grp * fx.Int32(4)
                        bo.buffer_store(
                            dw0, qp_rs, p_dw_base + half, cache_modifier=CPOL_DEV
                        )
                        bo.buffer_store(
                            dw1,
                            qp_rs,
                            p_dw_base + fx.Int32(2) + half,
                            cache_modifier=CPOL_DEV,
                        )
                        if half == fx.Int32(0):
                            sc_byte_off = (row_g * fx.Int32(IDX_H) + head) * fx.Int32(
                                4
                            ) + grp
                            bo.buffer_store(
                                fx.Int8(exp),
                                qs_rs,
                                sc_byte_off,
                                cache_modifier=CPOL_DEV,
                            )
    else:
        if bid < fx.Int32(TOTAL_CTAS):
            if bid < fx.Int32(QB_CTAS):
                n_start = bid * fx.Int32(QB_BN)
                accs = bf16_gemm_tdm_loop(
                    lds_base,
                    q_c_norm_ptr,
                    w_mid_ptr,
                    m_rows,
                    fx.Int32(4608),
                    fx.Int32(LQ),
                    fx.Int32(LQ),
                    fx.Int32(LQ),
                    fx.Int32(0),
                    n_start,
                    fx.Int32(0),
                    fx.Int32(LQ),
                    wave,
                    lane,
                    BM=BM_M,
                    BN=48,
                    BK=BK_M,
                    NUM_STAGES=6 if BULK_MID else STAGES_48,
                    BULK_MID=BULK_MID,
                    FILL_A=FILL_A,
                    N_WAVES=1,
                    K_WAVES=8,
                )
                tile_stride = BM_M * 48
                for mi in range_constexpr(m_tiles):
                    for ni in range_constexpr(3):
                        v = accs[mi * 3 + ni]
                        row = fx.Int32(mi * 16) + lane16
                        col = fx.Int32(ni * 16) + half * fx.Int32(8)
                        off_w = (
                            wave * fx.Int32(tile_stride) + row * fx.Int32(48) + col
                        ) * fx.Int32(4)
                        lds_st_v4i32(
                            lds_base,
                            off_w,
                            Vec.from_elements(
                                [v[0], v[1], v[2], v[3]], fx.Float32
                            ).bitcast(fx.Int32),
                        )
                        lds_st_v4i32(
                            lds_base,
                            off_w + fx.Int32(16),
                            Vec.from_elements(
                                [v[4], v[5], v[6], v[7]], fx.Float32
                            ).bitcast(fx.Int32),
                        )
                raw_barrier()

                qn_rs = rsrc(q_nope_ptr)
                qp_rs = rsrc(q_pe_ptr)
                total_chunks = (m_rows * fx.Int32(48)) // fx.Int32(8)
                cid = tid
                while cid < total_chunks:
                    rg = (cid * fx.Int32(8)) // fx.Int32(48)
                    c = (cid * fx.Int32(8)) % fx.Int32(48)
                    s = [fx.Float32(0.0)] * 8
                    for wk in range_constexpr(8):
                        boff = (
                            fx.Int32(wk * tile_stride) + rg * fx.Int32(48) + c
                        ) * fx.Int32(4)
                        p0 = lds_ld_v4i32(lds_base, boff).bitcast(fx.Float32)
                        p1 = lds_ld_v4i32(lds_base, boff + fx.Int32(16)).bitcast(
                            fx.Float32
                        )
                        for e in range_constexpr(4):
                            s[e] = s[e] + p0[e]
                            s[4 + e] = s[4 + e] + p1[e]
                    gcol = n_start + c
                    h = gcol // fx.Int32(Q_DIM)
                    d_in_h = gcol % fx.Int32(Q_DIM)
                    pk = Vec.from_elements(
                        [
                            bf16_pair_i32(s[2 * j], s[2 * j + 1])
                            for j in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    if d_in_h < fx.Int32(QK_NOPE):
                        bo.buffer_store(
                            pk,
                            qn_rs,
                            ((rg * fx.Int32(N_HEADS) + h) * fx.Int32(QK_NOPE) + d_in_h)
                            // fx.Int32(2),
                            cache_modifier=CPOL_DEV,
                        )
                    else:
                        bo.buffer_store(
                            pk,
                            qp_rs,
                            (
                                (rg * fx.Int32(N_HEADS) + h) * fx.Int32(QK_ROPE)
                                + (d_in_h - fx.Int32(QK_NOPE))
                            )
                            // fx.Int32(2),
                            cache_modifier=CPOL_DEV,
                        )
                    cid = cid + fx.Int32(THREADS)

            else:
                idx_tile = bid - fx.Int32(QB_CTAS)
                n_start = fx.Int32(4608) + idx_tile * fx.Int32(32)
                accs = bf16_gemm_tdm_loop(
                    lds_base,
                    q_c_norm_ptr,
                    w_mid_ptr,
                    m_rows,
                    fx.Int32(4608 + 4096),
                    fx.Int32(LQ),
                    fx.Int32(LQ),
                    fx.Int32(LQ),
                    fx.Int32(0),
                    n_start,
                    fx.Int32(0),
                    fx.Int32(LQ),
                    wave,
                    lane,
                    BM=BM_M,
                    BN=32,
                    BK=BK_M,
                    NUM_STAGES=6 if BULK_MID else STAGES_32,
                    BULK_MID=BULK_MID,
                    FILL_A=FILL_A,
                    N_WAVES=2,
                    K_WAVES=4,
                )
                wave_n = wave % fx.Int32(2)
                wave_k = wave // fx.Int32(2)
                tile_stride = BM_M * 32
                for mi in range_constexpr(m_tiles):
                    v = accs[mi]
                    row = fx.Int32(mi * 16) + lane16
                    col = wave_n * fx.Int32(16) + half * fx.Int32(8)
                    off_w = (
                        wave_k * fx.Int32(tile_stride) + row * fx.Int32(32) + col
                    ) * fx.Int32(4)
                    lds_st_v4i32(
                        lds_base,
                        off_w,
                        Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).bitcast(
                            fx.Int32
                        ),
                    )
                    lds_st_v4i32(
                        lds_base,
                        off_w + fx.Int32(16),
                        Vec.from_elements([v[4], v[5], v[6], v[7]], fx.Float32).bitcast(
                            fx.Int32
                        ),
                    )
                raw_barrier()

                if wave < fx.Int32(m_tiles):
                    qp_rs = rsrc(q_payload_ptr)
                    qs_rs = rsrc(q_scales_ptr)
                    head = idx_tile // fx.Int32(4)
                    grp = idx_tile % fx.Int32(4)
                    row_g = wave * fx.Int32(16) + lane16
                    if row_g < m_rows:
                        s0 = [fx.Float32(0.0)] * 8
                        s1 = [fx.Float32(0.0)] * 8
                        for wk in range_constexpr(4):
                            b0 = (
                                fx.Int32(wk * tile_stride)
                                + row_g * fx.Int32(32)
                                + half * fx.Int32(8)
                            ) * fx.Int32(4)
                            p0 = lds_ld_v4i32(lds_base, b0).bitcast(fx.Float32)
                            p1 = lds_ld_v4i32(lds_base, b0 + fx.Int32(16)).bitcast(
                                fx.Float32
                            )
                            q0 = lds_ld_v4i32(lds_base, b0 + fx.Int32(64)).bitcast(
                                fx.Float32
                            )
                            q1 = lds_ld_v4i32(lds_base, b0 + fx.Int32(80)).bitcast(
                                fx.Float32
                            )
                            for e in range_constexpr(4):
                                s0[e] = s0[e] + p0[e]
                                s0[4 + e] = s0[4 + e] + p1[e]
                                s1[e] = s1[e] + q0[e]
                                s1[4 + e] = s1[4 + e] + q1[e]
                        am16 = fx.Float32(0.0)
                        for e in range_constexpr(8):
                            s0[e] = fx.Float32(s0[e].to(fx.BFloat16))
                            s1[e] = fx.Float32(s1[e].to(fx.BFloat16))
                            am16 = am16.maximumf(fmath.absf(s0[e])).maximumf(
                                fmath.absf(s1[e])
                            )
                        amax = am16.maximumf(xor16_f32(am16))
                        exp, inv_sc = mxfp4_scale_from_amax(amax)
                        dw0 = fx.Int32(0)
                        dw1 = fx.Int32(0)
                        for j in range_constexpr(4):
                            dw0 = dw0 | (
                                quant_mxfp4_pair_e2m1(s0[2 * j], s0[2 * j + 1], inv_sc)
                                << fx.Int32(8 * j)
                            )
                            dw1 = dw1 | (
                                quant_mxfp4_pair_e2m1(s1[2 * j], s1[2 * j + 1], inv_sc)
                                << fx.Int32(8 * j)
                            )
                        p_dw_base = (row_g * fx.Int32(IDX_H) + head) * fx.Int32(
                            16
                        ) + grp * fx.Int32(4)
                        bo.buffer_store(
                            dw0, qp_rs, p_dw_base + half, cache_modifier=CPOL_DEV
                        )
                        bo.buffer_store(
                            dw1,
                            qp_rs,
                            p_dw_base + fx.Int32(2) + half,
                            cache_modifier=CPOL_DEV,
                        )
                        if half == fx.Int32(0):
                            sc_byte_off = (row_g * fx.Int32(IDX_H) + head) * fx.Int32(
                                4
                            ) + grp
                            bo.buffer_store(
                                fx.Int8(exp),
                                qs_rs,
                                sc_byte_off,
                                cache_modifier=CPOL_DEV,
                            )


# ---------------------------------------------------------------------------
# Stage 3a-overlap: W_UK [24, M, 128] @ [24, 128, 512] -> ql_nope [M, 24, 512]
#   Runs on CTAs 64..255 (192 CTAs) IN PARALLEL with Sample Threshold on CTAs 0..B-1!
# ---------------------------------------------------------------------------
@traced
def stage_w_uk(
    lds_base,
    q_nope_ptr,
    w_uk_t_ptr,
    ql_nope_ptr,
    m_rows,
    bid,
    wave,
    lane,
    *,
    M_PAD: int,
    WRITE_Q_FP8: bool = False,
    WRITE_Q_PACKED_BF16: bool = False,
    q_pe_ptr=None,
    q_fp8_ptr=None,
    FIRST: int = 64,
):
    if (bid >= fx.Int32(FIRST)) & (bid < fx.Int32(FIRST + 192)):
        task = bid - fx.Int32(FIRST)
        h = task // fx.Int32(8)
        nt = task % fx.Int32(8)
        n_start = nt * fx.Int32(64)

        a_head_ptr = fx.Int64(q_nope_ptr) + fx.Int64(h * QK_NOPE) * fx.Int64(2)
        b_head_ptr = fx.Int64(w_uk_t_ptr) + fx.Int64(h * KV_LORA * QK_NOPE) * fx.Int64(
            2
        )

        accs = bf16_gemm_tdm_loop(
            lds_base,
            a_head_ptr,
            b_head_ptr,
            m_rows,
            fx.Int32(KV_LORA),
            fx.Int32(QK_NOPE),
            fx.Int32(N_HEADS * QK_NOPE),
            fx.Int32(QK_NOPE),
            fx.Int32(0),
            n_start,
            fx.Int32(0),
            fx.Int32(QK_NOPE),
            wave,
            lane,
            BM=M_PAD,
            BN=64,
            BK=128,
            NUM_STAGES=1,
            N_WAVES=4,
            K_WAVES=2,
        )

        lane16 = lane % fx.Int32(16)
        half = lane // fx.Int32(16)
        wave_n = wave % fx.Int32(4)
        wave_k = wave // fx.Int32(4)
        m_tiles = M_PAD // 16

        if wave_k == fx.Int32(1):
            for mi in range_constexpr(m_tiles):
                row = fx.Int32(mi * 16) + lane16
                col = wave_n * fx.Int32(16) + half * fx.Int32(8)
                v = accs[mi]
                off = (row * fx.Int32(64) + col) * fx.Int32(4)
                lds_st_v4i32(
                    lds_base,
                    off,
                    Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).bitcast(
                        fx.Int32
                    ),
                )
                lds_st_v4i32(
                    lds_base,
                    off + fx.Int32(16),
                    Vec.from_elements([v[4], v[5], v[6], v[7]], fx.Float32).bitcast(
                        fx.Int32
                    ),
                )
        raw_barrier()

        if const_expr(WRITE_Q_FP8):
            # Fused MX-FP8 Q quantization directly into q_fp8_buf [M, 24, 640] uint8!
            # Eliminates ql_nope BF16 HBM roundtrip AND all Q quantization in stage_sparse_mla!
            if wave_k == fx.Int32(0):
                for mi in range_constexpr(m_tiles):
                    row = fx.Int32(mi * 16) + lane16
                    if row < m_rows:
                        col = wave_n * fx.Int32(16) + half * fx.Int32(8)
                        off = (row * fx.Int32(64) + col) * fx.Int32(4)
                        p0 = lds_ld_v4i32(lds_base, off).bitcast(fx.Float32)
                        p1 = lds_ld_v4i32(lds_base, off + fx.Int32(16)).bitcast(
                            fx.Float32
                        )
                        v = accs[mi]
                        # Round to BF16 precision (matching ql_nope bf16) then store fp32 to LDS for MX-32 quant
                        s0 = Vec.from_elements(
                            [
                                fx.Float32((v[0] + p0[0]).to(fx.BFloat16)),
                                fx.Float32((v[1] + p0[1]).to(fx.BFloat16)),
                                fx.Float32((v[2] + p0[2]).to(fx.BFloat16)),
                                fx.Float32((v[3] + p0[3]).to(fx.BFloat16)),
                            ],
                            fx.Float32,
                        )
                        s1 = Vec.from_elements(
                            [
                                fx.Float32((v[4] + p1[0]).to(fx.BFloat16)),
                                fx.Float32((v[5] + p1[1]).to(fx.BFloat16)),
                                fx.Float32((v[6] + p1[2]).to(fx.BFloat16)),
                                fx.Float32((v[7] + p1[3]).to(fx.BFloat16)),
                            ],
                            fx.Float32,
                        )
                        lds_st_v4i32(lds_base, off, s0.bitcast(fx.Int32))
                        lds_st_v4i32(lds_base, off + fx.Int32(16), s1.bitcast(fx.Int32))
            raw_barrier()

            # All 8 waves quantize 4 rows/wave in parallel (32 rows/pass -> 1 pass for M<=32, 2 for M=48!)
            qfp8_rs = rsrc(q_fp8_ptr)
            one_f = fx.Float32(1.0)
            blk = lane // fx.Int32(4)  # 0..7 -> 4 rows x 2 MX-32 blocks/row
            r_in_w = blk // fx.Int32(2)  # 0..3
            b_in_r = blk % fx.Int32(2)  # 0..1 (cols 0..31 / 32..63)
            l4 = lane % fx.Int32(4)  # 0..3 (8 elems/lane)
            row = wave * fx.Int32(4) + r_in_w
            while row < m_rows:
                lo_off = (
                    row * fx.Int32(64) + b_in_r * fx.Int32(32) + l4 * fx.Int32(8)
                ) * fx.Int32(4)
                fv0 = lds_ld_v4i32(lds_base, lo_off).bitcast(fx.Float32)
                fv1 = lds_ld_v4i32(lds_base, lo_off + fx.Int32(16)).bitcast(fx.Float32)
                v8 = fv0.shuffle(fv1, list(range(8)))
                am = fx.Float32(0.0)
                for j in range_constexpr(8):
                    am = am.maximumf(fmath.absf(fx.Float32(v8[j])))
                for off_x in (2, 1):
                    am = am.maximumf(am.shuffle_xor(off_x, WAVE))
                eb, inv_sc = mxfp8_scale_from_amax(am)
                pk2 = Vec(
                    rocdl.cvt_scalef32_pk8_fp8_f32(
                        T.vec(2, T.i32),
                        (v8 * Vec.filled(8, inv_sc, fx.Float32)).ir_value(),
                        one_f.ir_value(),
                    )
                )
                row_byte_base = (row * fx.Int32(N_HEADS) + h) * fx.Int32(640)
                dst_dw = (
                    row_byte_base + n_start + b_in_r * fx.Int32(32) + l4 * fx.Int32(8)
                ) // fx.Int32(4)
                bo.buffer_store(pk2, qfp8_rs, dst_dw, cache_modifier=CPOL_DEV)
                if l4 == fx.Int32(0):
                    sc_byte = row_byte_base + fx.Int32(576) + nt * fx.Int32(2) + b_in_r
                    bo.buffer_store(
                        fx.Int8(eb), qfp8_rs, sc_byte, cache_modifier=CPOL_DEV
                    )
                row = row + fx.Int32(32)

            # nt == 0 (24 CTAs = 1 CTA per head h): ALSO quantize q_pe [M, 24, 64] -> bytes 512..575 & scales 592..595!
            if nt == fx.Int32(0):
                qpe_rs = rsrc(q_pe_ptr)
                row_p = wave * fx.Int32(4) + r_in_w
                while row_p < m_rows:
                    pe_dw = (
                        (row_p * fx.Int32(N_HEADS) + h) * fx.Int32(QK_ROPE)
                        + b_in_r * fx.Int32(32)
                        + l4 * fx.Int32(8)
                    ) // fx.Int32(2)
                    pe4 = Vec(
                        bo.buffer_load(
                            qpe_rs,
                            pe_dw,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    pev = []
                    am_p = fx.Float32(0.0)
                    for j in range_constexpr(4):
                        v0 = bf_lo(pe4[j])
                        v1 = bf_hi(pe4[j])
                        pev.append(v0)
                        pev.append(v1)
                        am_p = am_p.maximumf(fmath.absf(v0)).maximumf(fmath.absf(v1))
                    for off_x in (2, 1):
                        am_p = am_p.maximumf(am_p.shuffle_xor(off_x, WAVE))
                    ep, inv_p = mxfp8_scale_from_amax(am_p)
                    pv8 = Vec.from_elements(pev, fx.Float32)
                    pp2 = Vec(
                        rocdl.cvt_scalef32_pk8_fp8_f32(
                            T.vec(2, T.i32),
                            (pv8 * Vec.filled(8, inv_p, fx.Float32)).ir_value(),
                            one_f.ir_value(),
                        )
                    )
                    row_byte_base = (row_p * fx.Int32(N_HEADS) + h) * fx.Int32(640)
                    dst_dw_p = (
                        row_byte_base
                        + fx.Int32(512)
                        + b_in_r * fx.Int32(32)
                        + l4 * fx.Int32(8)
                    ) // fx.Int32(4)
                    bo.buffer_store(pp2, qfp8_rs, dst_dw_p, cache_modifier=CPOL_DEV)
                    if l4 == fx.Int32(0):
                        bo.buffer_store(
                            fx.Int8(ep),
                            qfp8_rs,
                            row_byte_base + fx.Int32(592) + b_in_r,
                            cache_modifier=CPOL_DEV,
                        )
                        if b_in_r == fx.Int32(0):
                            bo.buffer_store(
                                fx.Int8(0),
                                qfp8_rs,
                                row_byte_base + fx.Int32(594),
                                cache_modifier=CPOL_DEV,
                            )
                            bo.buffer_store(
                                fx.Int8(0),
                                qfp8_rs,
                                row_byte_base + fx.Int32(595),
                                cache_modifier=CPOL_DEV,
                            )
                    row_p = row_p + fx.Int32(32)
        else:
            q_out_stride = (KV_LORA + QK_ROPE) if WRITE_Q_PACKED_BF16 else KV_LORA
            if wave_k == fx.Int32(0):
                ql_rs = rsrc(ql_nope_ptr)
                for mi in range_constexpr(m_tiles):
                    row_ql = fx.Int32(mi * 16) + lane16
                    if row_ql < m_rows:
                        col = wave_n * fx.Int32(16) + half * fx.Int32(8)
                        off = (row_ql * fx.Int32(64) + col) * fx.Int32(4)
                        p0 = lds_ld_v4i32(lds_base, off).bitcast(fx.Float32)
                        p1 = lds_ld_v4i32(lds_base, off + fx.Int32(16)).bitcast(
                            fx.Float32
                        )
                        v = accs[mi]
                        pk = Vec.from_elements(
                            [
                                bf16_pair_i32(v[0] + p0[0], v[1] + p0[1]),
                                bf16_pair_i32(v[2] + p0[2], v[3] + p0[3]),
                                bf16_pair_i32(v[4] + p1[0], v[5] + p1[1]),
                                bf16_pair_i32(v[6] + p1[2], v[7] + p1[3]),
                            ],
                            fx.Int32,
                        )
                        dst = (
                            (row_ql * fx.Int32(N_HEADS) + h) * fx.Int32(q_out_stride)
                            + n_start
                            + col
                        ) // fx.Int32(2)
                        bo.buffer_store(pk, ql_rs, dst, cache_modifier=CPOL_DEV)
            # For DCP>1 packed BF16 [M, 24, 576]: nt==0 CTAs also copy q_pe -> cols 512..575 (kills copy_ launch!)
            if const_expr(WRITE_Q_PACKED_BF16):
                if nt == fx.Int32(0):
                    qpe_rs = rsrc(q_pe_ptr)
                    ql_rs2 = rsrc(ql_nope_ptr)
                    row_p = wave * fx.Int32(4) + (lane // fx.Int32(8))
                    c8 = lane % fx.Int32(8)
                    while row_p < m_rows:
                        src_dw = (
                            (row_p * fx.Int32(N_HEADS) + h) * fx.Int32(QK_ROPE)
                        ) // fx.Int32(2) + c8 * fx.Int32(4)
                        dst_dw = (
                            (row_p * fx.Int32(N_HEADS) + h)
                            * fx.Int32(KV_LORA + QK_ROPE)
                            + fx.Int32(KV_LORA)
                        ) // fx.Int32(2) + c8 * fx.Int32(4)
                        v4_pe = Vec(
                            bo.buffer_load(
                                qpe_rs,
                                src_dw,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=CPOL_DEV,
                            )
                        )
                        bo.buffer_store(v4_pe, ql_rs2, dst_dw, cache_modifier=CPOL_DEV)
                        row_p = row_p + fx.Int32(32)


def publish_row_threshold(ctrl_ptr, row, t_i32, hi_i32):
    """One aligned 64-bit device-scope store {threshold, upper bound of the bins}, so readers never see one without the
    other. The upper bound is never zero, and L1a zeroes these words before every L1b launch. Hundreds of waves polling one
    line delay the store itself, so every chip column polls a copy of its own."""
    v = (fx.Int64(hi_i32) << fx.Int64(32)) | (fx.Int64(t_i32) & fx.Int64(0xFFFFFFFF))
    for c in range_constexpr(8):
        base = CTRL_ROW_COPY + 32 * c
        fx.generic_store(
            gptr_i64(
                fx.Int64(ctrl_ptr) + fx.Int64(base * 4) + fx.Int64(row) * fx.Int64(8)
            ),
            v,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope="agent",
        )


def _load_row_tag(ptr):
    return fx.Int64(
        fx.generic_load(
            ptr,
            dtype=fx.Int64,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope="agent",
            volatile=True,
        )
    )


@traced
def _row_threshold_ptr(ctrl_ptr, row0, next_n, bid, lane):
    j = (lane < next_n).select(lane, fx.Int32(0))
    return gptr_i64(
        fx.Int64(ctrl_ptr)
        + fx.Int64(fx.Int32(CTRL_ROW_COPY) + (bid & fx.Int32(7)) * fx.Int32(32))
        * fx.Int64(4)
        + fx.Int64(row0 + j) * fx.Int64(8)
    )


@traced
def load_row_thresholds(ctrl_ptr, row0, next_n, bid, lane):
    """First look of `wait_row_thresholds`, issued early."""
    return _load_row_tag(_row_threshold_ptr(ctrl_ptr, row0, next_n, bid, lane))


@traced
def wait_row_thresholds(
    ctrl_ptr, need_mask, row0, next_n, bid, lane, lds_dst, first=None
):
    """One wave waits for {threshold, upper bound} of rows row0..row0+next_n-1 and writes them to LDS.

    Lane j reads row j, so one load of one cache line covers the request. `need_mask` has a bit for
    every row that publishes. Bounded like the grid barrier: on a timeout or a health fault it stops
    waiting and the fault word is set."""
    live = lane < next_n
    ptr = _row_threshold_ptr(ctrl_ptr, row0, next_n, bid, lane)
    health_addr = fx.Int64(ctrl_ptr) + fx.Int64(CTRL_HEALTH * 4)
    v = first if const_expr(first is not None) else _load_row_tag(ptr)
    miss = need_mask & fx.Uint32(
        rocdl.ballot(T.i32, fx.Boolean(fx.Int32(v >> 32) == fx.Int32(0)).ir_value())
    )
    t0 = fx.Int64(0)
    why = fx.Int32(0)
    poll = fx.Int32(0)
    while (miss != fx.Uint32(0)) & (why == fx.Int32(0)):
        rocdl.s_sleep(1)
        v = _load_row_tag(ptr)
        miss = need_mask & fx.Uint32(
            rocdl.ballot(T.i32, fx.Boolean(fx.Int32(v >> 32) == fx.Int32(0)).ir_value())
        )
        poll = poll + fx.Int32(1)
        if (poll & fx.Int32(255)) == fx.Int32(0):
            now = now64()
            t0 = (poll == fx.Int32(256)).select(now, t0)
            late = (now - t0) > fx.Int64(WAIT_TICKS)
            bad = uni(_gload_agent(health_addr)) != fx.Int32(0)
            why = bad.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
    if why == fx.Int32(1):
        if lane == fx.Int32(0):
            _gstore_agent(health_addr, fx.Int32(1))
    if live:
        lds_st_v2i32(
            lds_dst,
            lane * fx.Int32(8),
            Vec.from_elements(
                [fx.Int32(v & fx.Int64(0xFFFFFFFF)), fx.Int32(v >> 32)], fx.Int32
            ),
        )


# ---------------------------------------------------------------------------
# MXFP4 Indexer Scoring Helper (32x16x128 FP4 WMMA + 4-chain FMA!)
# ---------------------------------------------------------------------------
def _load_q_mxfp4_for_row(
    q_payload_ptr,
    q_scales_ptr,
    weights_ptr,
    row,
    lane,
    *,
    FROM_PREV_LAUNCH: bool = False,
):
    # Separate launches already order the producer and subsequent Q reads.
    q_cpol = 0 if FROM_PREV_LAUNCH else CPOL_DEV
    lane16 = lane % fx.Int32(16)
    half = lane // fx.Int32(16)
    qp_rs = rsrc(q_payload_ptr)
    qs_rs = rsrc(q_scales_ptr)
    w_rs = rsrc(weights_ptr)

    base_dw = row * fx.Int32(IDX_H * 16)
    a0 = Vec(
        bo.buffer_load(
            qp_rs,
            base_dw + lane16 * fx.Int32(16) + half * fx.Int32(4),
            vec_width=4,
            dtype=T.i32,
            cache_modifier=q_cpol,
        )
    )
    a1 = Vec(
        bo.buffer_load(
            qp_rs,
            base_dw + lane16 * fx.Int32(16) + half * fx.Int32(4) + fx.Int32(8),
            vec_width=4,
            dtype=T.i32,
            cache_modifier=q_cpol,
        )
    )
    a2 = Vec(
        bo.buffer_load(
            qp_rs,
            base_dw + (lane16 + fx.Int32(16)) * fx.Int32(16) + half * fx.Int32(4),
            vec_width=4,
            dtype=T.i32,
            cache_modifier=q_cpol,
        )
    )
    a3 = Vec(
        bo.buffer_load(
            qp_rs,
            base_dw
            + (lane16 + fx.Int32(16)) * fx.Int32(16)
            + half * fx.Int32(4)
            + fx.Int32(8),
            vec_width=4,
            dtype=T.i32,
            cache_modifier=q_cpol,
        )
    )
    q_av = a0.shuffle(a1, list(range(8))).shuffle(
        a2.shuffle(a3, list(range(8))), list(range(16))
    )

    q_sa = fx.Int32(
        bo.buffer_load(
            qs_rs,
            row * fx.Int32(IDX_H) + lane,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=q_cpol,
        )
    )

    w_base = row * fx.Int32(IDX_H) + half * fx.Int32(8)
    w0 = Vec(
        bo.buffer_load(w_rs, w_base, vec_width=4, dtype=T.f32, cache_modifier=q_cpol)
    )
    w1 = Vec(
        bo.buffer_load(
            w_rs, w_base + fx.Int32(4), vec_width=4, dtype=T.f32, cache_modifier=q_cpol
        )
    )
    w2 = Vec(
        bo.buffer_load(
            w_rs, w_base + fx.Int32(16), vec_width=4, dtype=T.f32, cache_modifier=q_cpol
        )
    )
    w3 = Vec(
        bo.buffer_load(
            w_rs, w_base + fx.Int32(20), vec_width=4, dtype=T.f32, cache_modifier=q_cpol
        )
    )
    ws = [
        w0[0],
        w0[1],
        w0[2],
        w0[3],
        w1[0],
        w1[1],
        w1[2],
        w1[3],
        w2[0],
        w2[1],
        w2[2],
        w2[3],
        w3[0],
        w3[1],
        w3[2],
        w3[3],
    ]
    return q_av, q_sa, ws


def _relu_fma_16(res, ws):
    """Match the FP32 head order of AITER _head_sum_fp32 exactly."""
    z = fx.Float32(0.0).ir_value()
    r = [
        fx.Float32(
            mlir_arith.maxnumf(fx.Float32(res[i]).ir_value(), z, fastmath=_FMF_RELU)
        )
        for i in range_constexpr(16)
    ]
    c0 = r[0] * ws[0]
    c1 = r[8] * ws[8]
    # Gluon _head_leaves splits the low bit first. Its even leaves
    # map to these WMMA register offsets, odd leaves to those plus 8.
    # Changing the FMA order can swap adjacent scores at the cutoff.
    for h in (4, 2, 6, 1, 5, 3, 7):
        c0 = fmath.fma(r[h], ws[h], c0)
        c1 = fmath.fma(r[h + 8], ws[h + 8], c1)
    tot = c0 + c1
    return tot + xor16_f32(tot)


def _load_16_keys_mxfp4(slot_addr, sn_i, lane16, half):
    K_PITCH = 80
    S_BASE = IDX_PAGE * K_PITCH
    tok = fx.Int32(sn_i * 16) + lane16
    off = tok * fx.Int32(K_PITCH) + half * fx.Int32(16)
    ka = lds_ld_v4i32(slot_addr, off)
    kb = lds_ld_v4i32(slot_addr, off + fx.Int32(32))
    sb = lds_ld_i32(slot_addr, fx.Int32(S_BASE + sn_i * K_PITCH) + lane16 * fx.Int32(4))
    return ka.shuffle(kb, list(range(8))), sb


def _load_16_keys_dyn(bank_addr, sub_idx, lane16, half):
    """Dynamic-index loader for sub_idx in [0 .. 31] (8 pages x 4 16-key sub-tiles).
    Prevents LLVM unroll code bloat (kills 21 us cold I-cache miss storm!)."""
    p_i = sub_idx >> fx.Int32(2)
    sn_i = sub_idx & fx.Int32(3)
    slot_addr = bank_addr + p_i * fx.Int32(5440)
    tok = (sn_i << fx.Int32(4)) + lane16
    off = tok * fx.Int32(80) + half * fx.Int32(16)
    ka = lds_ld_v4i32(slot_addr, off)
    kb = lds_ld_v4i32(slot_addr, off + fx.Int32(32))
    sb = lds_ld_i32(
        slot_addr, fx.Int32(5120) + sn_i * fx.Int32(80) + lane16 * fx.Int32(4)
    )
    return ka.shuffle(kb, list(range(8))), sb


def _lookup_req_plan_vec(ctrl_rs, batch_size, bid, lane):
    """O(1) Wave32 vectorized lookup of CTRL_PLAN (replaces 8 serialized CPOL_DEV loads, -3.2 us!)."""
    in_b = lane < batch_size
    lane_c = in_b.select(lane, fx.Int32(0))
    st_v = fx.Int32(
        bo.buffer_load(
            ctrl_rs,
            fx.Int32(CTRL_PLAN_START) + lane_c,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    cnt_v = fx.Int32(
        bo.buffer_load(
            ctrl_rs,
            fx.Int32(CTRL_PLAN_CNT) + lane_c,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    hit = in_b & (cnt_v > fx.Int32(0)) & (bid >= st_v) & (bid < st_v + cnt_v)
    mask = fx.Uint32(rocdl.ballot(T.i32, fx.Boolean(hit).ir_value()))
    has_hit = mask != fx.Uint32(0)
    # ctz via float exponent of (mask & -mask), or direct ffs:
    lsb = (mask & (fx.Uint32(0) - mask)).bitcast(fx.Int32)
    req_b_pos = (
        ((lsb.to(fx.Float32).bitcast(fx.Int32)) >> fx.Int32(23)) & fx.Int32(0xFF)
    ) - fx.Int32(127)
    req_b = has_hit.select(req_b_pos, fx.Int32(-1))
    req_cl = has_hit.select(req_b_pos, fx.Int32(0))
    cta0 = fx.Int32(rocdl.readlane(T.i32, st_v.ir_value(), req_cl.ir_value()))
    G_b = fx.Int32(rocdl.readlane(T.i32, cnt_v.ir_value(), req_cl.ir_value()))
    return req_b, cta0, G_b


def _score_64_keys_mxfp4_bm3(
    slot_addr, q_av0, q_sa0, ws0, q_av1, q_sa1, ws1, q_av2, q_sa2, ws2, lane16, half
):
    """BM=3 triple-row pipelined FP4 WMMA scoring: loads each 16-key K chunk ONCE and reuses
    it across 3 rows with 1-res-live VGPR budget + next-ds_load overlap (100% wave util on next_n=6!)."""
    zero16 = Vec.filled(16, 0.0, fx.Float32)
    sc0, sc1, sc2 = [], [], []
    kb_cur, sb_cur = _load_16_keys_mxfp4(slot_addr, 0, lane16, half)
    for sn in range_constexpr(4):
        r0 = Vec(
            rocdl.wmma_scale_f32_32x16x128_f4(
                T.vec(16, T.f32),
                q_av0.ir_value(),
                kb_cur.ir_value(),
                zero16.ir_value(),
                q_sa0.ir_value(),
                sb_cur.ir_value(),
            )
        )
        sc0.append(_relu_fma_16(r0, ws0))
        r1 = Vec(
            rocdl.wmma_scale_f32_32x16x128_f4(
                T.vec(16, T.f32),
                q_av1.ir_value(),
                kb_cur.ir_value(),
                zero16.ir_value(),
                q_sa1.ir_value(),
                sb_cur.ir_value(),
            )
        )
        sc1.append(_relu_fma_16(r1, ws1))
        r2 = Vec(
            rocdl.wmma_scale_f32_32x16x128_f4(
                T.vec(16, T.f32),
                q_av2.ir_value(),
                kb_cur.ir_value(),
                zero16.ir_value(),
                q_sa2.ir_value(),
                sb_cur.ir_value(),
            )
        )
        if const_expr(sn + 1 < 4):
            kb_cur, sb_cur = _load_16_keys_mxfp4(slot_addr, sn + 1, lane16, half)
        sc2.append(_relu_fma_16(r2, ws2))
        rocdl.sched_barrier(0)
    return (
        (sc0[0], sc0[1], sc0[2], sc0[3]),
        (sc1[0], sc1[1], sc1[2], sc1[3]),
        (sc2[0], sc2[1], sc2[2], sc2[3]),
    )


def _score_64_keys_mxfp4_bm2(
    slot_addr, q_av0, q_sa0, ws0, q_av1, q_sa1, ws1, lane16, half
):
    """BM=2 dual-row interleaved FP4 WMMA scoring: loads each 16-key K chunk ONCE and reuses
    it across 2 rows back-to-back (2x fewer K ds_loads, 100% overlapped ds_load + WMMA + ReLU+FMA!)."""
    zero16 = Vec.filled(16, 0.0, fx.Float32)
    sc_a = []
    sc_b = []
    kb_cur, sb_cur = _load_16_keys_mxfp4(slot_addr, 0, lane16, half)
    for sn in range_constexpr(4):
        ra = Vec(
            rocdl.wmma_scale_f32_32x16x128_f4(
                T.vec(16, T.f32),
                q_av0.ir_value(),
                kb_cur.ir_value(),
                zero16.ir_value(),
                q_sa0.ir_value(),
                sb_cur.ir_value(),
            )
        )
        sc_a.append(_relu_fma_16(ra, ws0))
        rb = Vec(
            rocdl.wmma_scale_f32_32x16x128_f4(
                T.vec(16, T.f32),
                q_av1.ir_value(),
                kb_cur.ir_value(),
                zero16.ir_value(),
                q_sa1.ir_value(),
                sb_cur.ir_value(),
            )
        )
        if const_expr(sn + 1 < 4):
            kb_cur, sb_cur = _load_16_keys_mxfp4(slot_addr, sn + 1, lane16, half)
        sc_b.append(_relu_fma_16(rb, ws1))
        rocdl.sched_barrier(0)
    return (sc_a[0], sc_a[1], sc_a[2], sc_a[3]), (sc_b[0], sc_b[1], sc_b[2], sc_b[3])


def _score_64_keys_mxfp4(slot_addr, q_av, q_sa, ws, lane16, half):
    """Low-VGPR 1-WMMA-live scoring w/ FastMath ReLU (for sample/refine stages)."""
    zero16 = Vec.filled(16, 0.0, fx.Float32)
    kb0, sb0 = _load_16_keys_mxfp4(slot_addr, 0, lane16, half)
    res0 = Vec(
        rocdl.wmma_scale_f32_32x16x128_f4(
            T.vec(16, T.f32),
            q_av.ir_value(),
            kb0.ir_value(),
            zero16.ir_value(),
            q_sa.ir_value(),
            sb0.ir_value(),
        )
    )
    kb1, sb1 = _load_16_keys_mxfp4(slot_addr, 1, lane16, half)
    sc0 = _relu_fma_16(res0, ws)
    rocdl.sched_barrier(0)

    res1 = Vec(
        rocdl.wmma_scale_f32_32x16x128_f4(
            T.vec(16, T.f32),
            q_av.ir_value(),
            kb1.ir_value(),
            zero16.ir_value(),
            q_sa.ir_value(),
            sb1.ir_value(),
        )
    )
    kb2, sb2 = _load_16_keys_mxfp4(slot_addr, 2, lane16, half)
    sc1 = _relu_fma_16(res1, ws)
    rocdl.sched_barrier(0)

    res2 = Vec(
        rocdl.wmma_scale_f32_32x16x128_f4(
            T.vec(16, T.f32),
            q_av.ir_value(),
            kb2.ir_value(),
            zero16.ir_value(),
            q_sa.ir_value(),
            sb2.ir_value(),
        )
    )
    kb3, sb3 = _load_16_keys_mxfp4(slot_addr, 3, lane16, half)
    sc2 = _relu_fma_16(res2, ws)
    rocdl.sched_barrier(0)

    res3 = Vec(
        rocdl.wmma_scale_f32_32x16x128_f4(
            T.vec(16, T.f32),
            q_av.ir_value(),
            kb3.ir_value(),
            zero16.ir_value(),
            q_sa.ir_value(),
            sb3.ir_value(),
        )
    )
    sc3 = _relu_fma_16(res3, ws)
    return sc0, sc1, sc2, sc3


def _score_64_keys_mxfp4_pipe(slot_addr, q_av, q_sa, ws, lane16, half):
    """Software-pipelined FP4 WMMA scoring for hot Pass-1 sweep:
    forces WMMA(sn+1) <-> ReLU+FMA(sn) overlap while freeing res(sn) before loading kb(sn+2)!"""
    zero16 = Vec.filled(16, 0.0, fx.Float32)
    kb0, sb0 = _load_16_keys_mxfp4(slot_addr, 0, lane16, half)
    res0 = Vec(
        rocdl.wmma_scale_f32_32x16x128_f4(
            T.vec(16, T.f32),
            q_av.ir_value(),
            kb0.ir_value(),
            zero16.ir_value(),
            q_sa.ir_value(),
            sb0.ir_value(),
        )
    )
    kb1, sb1 = _load_16_keys_mxfp4(slot_addr, 1, lane16, half)
    res1 = Vec(
        rocdl.wmma_scale_f32_32x16x128_f4(
            T.vec(16, T.f32),
            q_av.ir_value(),
            kb1.ir_value(),
            zero16.ir_value(),
            q_sa.ir_value(),
            sb1.ir_value(),
        )
    )
    rocdl.sched_barrier(0)
    sc0 = _relu_fma_16(res0, ws)
    rocdl.sched_barrier(0)

    kb2, sb2 = _load_16_keys_mxfp4(slot_addr, 2, lane16, half)
    res2 = Vec(
        rocdl.wmma_scale_f32_32x16x128_f4(
            T.vec(16, T.f32),
            q_av.ir_value(),
            kb2.ir_value(),
            zero16.ir_value(),
            q_sa.ir_value(),
            sb2.ir_value(),
        )
    )
    rocdl.sched_barrier(0)
    sc1 = _relu_fma_16(res1, ws)
    rocdl.sched_barrier(0)

    kb3, sb3 = _load_16_keys_mxfp4(slot_addr, 3, lane16, half)
    res3 = Vec(
        rocdl.wmma_scale_f32_32x16x128_f4(
            T.vec(16, T.f32),
            q_av.ir_value(),
            kb3.ir_value(),
            zero16.ir_value(),
            q_sa.ir_value(),
            sb3.ir_value(),
        )
    )
    rocdl.sched_barrier(0)
    sc2 = _relu_fma_16(res2, ws)
    sc3 = _relu_fma_16(res3, ws)
    return sc0, sc1, sc2, sc3


def _issue_idx_page_1tdm(idx_cache_ptr, stride_idx_blk, phys, slot_addr):
    """Single 2D TDM load of an entire 4352-byte MXFP4 page (68 x 64 B -> 68 x 80 B = 5440 B in LDS).
    Rows 0..63 = K payload (bank-conflict-free 80 B stride); rows 64..67 = 64x4B UE8M0 scales."""
    u8_g_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 16)
    u8_l_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
    pg_addr = fx.Int64(idx_cache_ptr) + fx.Int64(phys) * fx.Int64(stride_idx_blk)
    g_pg = fx.Tensor(
        fx.make_view(fx.inttoptr(u8_g_ty, pg_addr), fx.make_layout((68, 64), (64, 1)))
    )
    l_pg = fx.Tensor(
        fx.make_view(fx.inttoptr(u8_l_ty, slot_addr), fx.make_layout((68, 64), (80, 1)))
    )
    tdm_load_2d_vnop(
        tdm_ops.make_tensor_descriptor_2d(
            global_ptr=g_pg,
            lds_memref=l_pg,
            global_offset=(0, 0),
            tensor_shape=(68, 64),
            strides=(64, 1),
            tile_shape=(68, 64),
            elem_bytes=1,
            pad_interval=64,
            pad_amount=16,
            num_warps=1,
        )
    )


# ---------------------------------------------------------------------------
# In-CTA Helper: 1024-bin LDS Histogram Pick (1-stripe or 4-stripe bank-conflict-free!)
# ---------------------------------------------------------------------------
def _hist_wave_prefix(inc, lane):
    # Wave32 inclusive scan. DPP row_shr zero-fills out-of-range lanes,
    # then one readlane adds the first 16 lanes' sum to the upper half.
    for dpp in (0x111, 0x112, 0x114, 0x118):
        up = fx.Int32(
            rocdl.update_dpp(
                T.i32, fx.Int32(0).ir_value(), inc.ir_value(), dpp, 0xF, 0xF, True
            )
        )
        inc = inc + up
    row_sum = fx.Int32(rocdl.readlane(T.i32, inc.ir_value(), fx.Int32(15).ir_value()))
    return inc + (lane >= fx.Int32(16)).select(row_sum, fx.Int32(0))


@traced
def _lds_hist_pick_1024(
    hist_lds_off,
    wave_tmp_off,
    need,
    tid,
    wave,
    lane,
    *,
    STRIPED4: bool = False,
    need_hi=None,
):
    """Bin holding the `need`-th largest key -> (bin, #keys in higher bins, #keys in the bin).
    With `need_hi` (a second, smaller rank) also returns the bin holding the `need_hi`-th largest key
    from the same prefix scan (no extra barrier)."""
    b_lo = fx.Int32(1020) - tid * fx.Int32(4)
    if const_expr(STRIPED4):
        v = lds_ld_v4i32(hist_lds_off, b_lo * fx.Int32(4))
        for st in range_constexpr(1, 4):
            vs = lds_ld_v4i32(hist_lds_off + fx.Int32(st * 4096), b_lo * fx.Int32(4))
            v = Vec.from_elements(
                [v[0] + vs[0], v[1] + vs[1], v[2] + vs[2], v[3] + vs[3]], fx.Int32
            )
        c3, c2, c1, c0 = fx.Int32(v[0]), fx.Int32(v[1]), fx.Int32(v[2]), fx.Int32(v[3])
    else:
        v = lds_ld_v4i32(hist_lds_off, b_lo * fx.Int32(4))
        c3, c2, c1, c0 = fx.Int32(v[0]), fx.Int32(v[1]), fx.Int32(v[2]), fx.Int32(v[3])
    b0 = b_lo + fx.Int32(3)
    csum = c0 + c1 + c2 + c3

    inc = _hist_wave_prefix(csum, lane)
    if lane == fx.Int32(31):
        lds_st_i32(wave_tmp_off, wave * fx.Int32(4), inc)
    raw_barrier()

    w_off = fx.Int32(0)
    for w in range_constexpr(WAVES):
        wc = lds_ld_i32(wave_tmp_off, fx.Int32(w * 4))
        w_off = w_off + (fx.Int32(w) < wave).select(wc, fx.Int32(0))

    above_t = w_off + (inc - csum)
    if (above_t < need) & (above_t + csum >= need):
        if above_t + c0 >= need:
            lds_st_i32(wave_tmp_off, fx.Int32(32), b0)
            lds_st_i32(wave_tmp_off, fx.Int32(36), above_t)
            lds_st_i32(wave_tmp_off, fx.Int32(40), c0)
        elif above_t + c0 + c1 >= need:
            lds_st_i32(wave_tmp_off, fx.Int32(32), b0 - fx.Int32(1))
            lds_st_i32(wave_tmp_off, fx.Int32(36), above_t + c0)
            lds_st_i32(wave_tmp_off, fx.Int32(40), c1)
        elif above_t + c0 + c1 + c2 >= need:
            lds_st_i32(wave_tmp_off, fx.Int32(32), b0 - fx.Int32(2))
            lds_st_i32(wave_tmp_off, fx.Int32(36), above_t + c0 + c1)
            lds_st_i32(wave_tmp_off, fx.Int32(40), c2)
        else:
            lds_st_i32(wave_tmp_off, fx.Int32(32), b0 - fx.Int32(3))
            lds_st_i32(wave_tmp_off, fx.Int32(36), above_t + c0 + c1 + c2)
            lds_st_i32(wave_tmp_off, fx.Int32(40), c3)
    if const_expr(need_hi is not None):
        if (above_t < need_hi) & (above_t + csum >= need_hi):
            b_hi = (above_t + c0 >= need_hi).select(
                b0,
                (above_t + c0 + c1 >= need_hi).select(
                    b0 - fx.Int32(1),
                    (above_t + c0 + c1 + c2 >= need_hi).select(
                        b0 - fx.Int32(2), b0 - fx.Int32(3)
                    ),
                ),
            )
            lds_st_i32(wave_tmp_off, fx.Int32(44), b_hi)
    raw_barrier()
    if const_expr(need_hi is not None):
        return (
            lds_ld_i32(wave_tmp_off, fx.Int32(32)),
            lds_ld_i32(wave_tmp_off, fx.Int32(36)),
            lds_ld_i32(wave_tmp_off, fx.Int32(40)),
            lds_ld_i32(wave_tmp_off, fx.Int32(44)),
        )
    return (
        lds_ld_i32(wave_tmp_off, fx.Int32(32)),
        lds_ld_i32(wave_tmp_off, fx.Int32(36)),
        lds_ld_i32(wave_tmp_off, fx.Int32(40)),
    )


# ---------------------------------------------------------------------------
# Ultra-Fast 8-Wave Private 256-Bin LDS Histogram Select (ZERO cross-wave atomic contention!)
#   - 8 waves x 256 bins x 4 B = 8,192 B LDS (fits in 104 KB L1!)
#   - Compacts active keys on ANY pass (lvl >= 0) as soon as cnt <= ACT_CAP!
#   - Wave32 in-register bitonic finish whenever active <= 32 (~0.04 us)!
# ---------------------------------------------------------------------------
@traced
def _lds_hist_pick_256(hist_lds_off, wave_tmp_off, need, tid, wave, lane):
    rbin = fx.Int32(255) - tid
    cnt = lds_ld_i32(hist_lds_off, rbin * fx.Int32(4))
    for w in range_constexpr(1, WAVES):
        cnt = cnt + lds_ld_i32(hist_lds_off + fx.Int32(w * 1024), rbin * fx.Int32(4))

    inc = _hist_wave_prefix(cnt, lane)
    if lane == fx.Int32(31):
        lds_st_i32(wave_tmp_off, wave * fx.Int32(4), inc)
    raw_barrier()

    w_off = fx.Int32(0)
    for w in range_constexpr(WAVES):
        wc = lds_ld_i32(wave_tmp_off, fx.Int32(w * 4))
        w_off = w_off + (fx.Int32(w) < wave).select(wc, fx.Int32(0))

    above_t = w_off + (inc - cnt)
    if (above_t < need) & (above_t + cnt >= need):
        lds_st_i32(wave_tmp_off, fx.Int32(32), rbin)
        lds_st_i32(wave_tmp_off, fx.Int32(36), above_t)
        lds_st_i32(wave_tmp_off, fx.Int32(40), cnt)
    raw_barrier()
    return (
        lds_ld_i32(wave_tmp_off, fx.Int32(32)),
        lds_ld_i32(wave_tmp_off, fx.Int32(36)),
        lds_ld_i32(wave_tmp_off, fx.Int32(40)),
    )


@traced
def _lds_fast_select_keys_256(
    keys_lds_off,
    n_cands,
    need_k,
    hist_lds_off,  # 8 KB: 8 waves x 256 bins x 4 B
    tmp_lds_off,  # 256 B
    tid,
    wave,
    lane,
    *,
    KEY_STRIDE: int = 4,
    act_lds_off=None,
    ACT_CAP: int = 1024,
    MAX_PASSES: int = 5,
    FAST_BITONIC: bool = False,
):
    lmin = fx.Uint32(0xFFFFFFFF)
    lmax = fx.Uint32(0)
    if const_expr(KEY_STRIDE == 8):
        # 4x vectorized ds_load_b128 (0 bank conflict, 4x fewer s_wait_dscnt!)
        i = tid * fx.Int32(2)
        while i < n_cands:
            v0 = lds_ld_v4i32(keys_lds_off, i * fx.Int32(8))
            k0 = fx.Uint32(v0[0])
            lmin = (k0 < lmin).select(k0, lmin)
            lmax = (k0 > lmax).select(k0, lmax)
            if i + fx.Int32(1) < n_cands:
                k1 = fx.Uint32(v0[2])
                lmin = (k1 < lmin).select(k1, lmin)
                lmax = (k1 > lmax).select(k1, lmax)
            i = i + fx.Int32(THREADS * 2)
    else:
        i = tid
        while i < n_cands:
            k = fx.Uint32(lds_ld_i32(keys_lds_off, i * fx.Int32(KEY_STRIDE)))
            lmin = (k < lmin).select(k, lmin)
            lmax = (k > lmax).select(k, lmax)
            i = i + fx.Int32(THREADS)
    wmin = wave_min_u32(lmin)
    wmax = wave_max_u32(lmax)
    if lane == fx.Int32(0):
        lds_st_i32(tmp_lds_off, wave * fx.Int32(4), wmin.bitcast(fx.Int32))
        lds_st_i32(
            tmp_lds_off, fx.Int32(32) + wave * fx.Int32(4), wmax.bitcast(fx.Int32)
        )
    raw_barrier()

    lo = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(0)))
    hi = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(32)))
    for w in range_constexpr(1, WAVES):
        a = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(w * 4)))
        b = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(32 + w * 4)))
        lo = (a < lo).select(a, lo)
        hi = (b > hi).select(b, hi)

    z4 = Vec.filled(4, 0, fx.Int32)
    h_wave_off = hist_lds_off + wave * fx.Int32(1024)
    cur_base = keys_lds_off
    cur_n = n_cands
    cur_stride = fx.Int32(KEY_STRIDE)
    compacted = fx.Int32(0)

    need = fx.Int32(need_k)
    neq = need
    done = (lo == hi).select(fx.Int32(1), fx.Int32(0))
    lvl = fx.Int32(0)
    while (done == fx.Int32(0)) & (lvl < fx.Int32(MAX_PASSES)):
        diff_half = (hi - lo) >> fx.Uint32(1)
        e_bits = (
            (diff_half.to(fx.Int32).to(fx.Float32).bitcast(fx.Int32)) >> fx.Int32(23)
        ) - fx.Int32(125)
        sh = (e_bits > fx.Int32(8)).select(e_bits - fx.Int32(8), fx.Int32(0))
        lds_st_v4i32(hist_lds_off, tid * fx.Int32(16), z4)
        lds_st_v4i32(hist_lds_off + fx.Int32(4096), tid * fx.Int32(16), z4)
        raw_barrier()
        if const_expr(KEY_STRIDE == 8):
            i = fx.Int32(0)
            if compacted == fx.Int32(0):
                # Vectorized ds_load_b128 (2 pairs/load -> 0 bank conflict, 2x fewer iterations!)
                i = tid * fx.Int32(2)
                while i < cur_n:
                    v0 = lds_ld_v4i32(cur_base, i * fx.Int32(8))
                    k0 = fx.Uint32(v0[0])
                    if (k0 >= lo) & (k0 <= hi):
                        b0 = fx.Int32((k0 - lo) >> fx.Uint32(sh))
                        b0 = (b0 < fx.Int32(H_BINS_256 - 1)).select(
                            b0, fx.Int32(H_BINS_256 - 1)
                        )
                        _ = lds_atomic_add_i32(
                            h_wave_off, b0 * fx.Int32(4), fx.Int32(1)
                        )
                    if i + fx.Int32(1) < cur_n:
                        k1 = fx.Uint32(v0[2])
                        if (k1 >= lo) & (k1 <= hi):
                            b1 = fx.Int32((k1 - lo) >> fx.Uint32(sh))
                            b1 = (b1 < fx.Int32(H_BINS_256 - 1)).select(
                                b1, fx.Int32(H_BINS_256 - 1)
                            )
                            _ = lds_atomic_add_i32(
                                h_wave_off, b1 * fx.Int32(4), fx.Int32(1)
                            )
                    i = i + fx.Int32(THREADS * 2)
            else:
                i = tid
                while i < cur_n:
                    k = fx.Uint32(lds_ld_i32(cur_base, i * fx.Int32(4)))
                    if (k >= lo) & (k <= hi):
                        b = fx.Int32((k - lo) >> fx.Uint32(sh))
                        b = (b < fx.Int32(H_BINS_256 - 1)).select(
                            b, fx.Int32(H_BINS_256 - 1)
                        )
                        _ = lds_atomic_add_i32(h_wave_off, b * fx.Int32(4), fx.Int32(1))
                    i = i + fx.Int32(THREADS)
        else:
            i = tid
            while i < cur_n:
                k = fx.Uint32(lds_ld_i32(cur_base, i * cur_stride))
                if (k >= lo) & (k <= hi):
                    b = fx.Int32((k - lo) >> fx.Uint32(sh))
                    b = (b < fx.Int32(H_BINS_256 - 1)).select(
                        b, fx.Int32(H_BINS_256 - 1)
                    )
                    _ = lds_atomic_add_i32(h_wave_off, b * fx.Int32(4), fx.Int32(1))
                i = i + fx.Int32(THREADS)
        raw_barrier()
        b_star, above, cnt = _lds_hist_pick_256(
            hist_lds_off, tmp_lds_off, need, tid, wave, lane
        )
        need = need - above
        lo = lo + (fx.Uint32(b_star) << fx.Uint32(sh))
        if sh == fx.Int32(0):
            hi = lo
            neq = need
            done = fx.Int32(1)
        else:
            span_u = (fx.Uint32(1) << fx.Uint32(sh)) - fx.Uint32(1)
            top = lo + span_u
            hi = (top < lo).select(fx.Uint32(0xFFFFFFFF), (top < hi).select(top, hi))
            if (lo == hi) | (cnt == need):
                neq = need
                done = fx.Int32(1)
            elif const_expr(act_lds_off is not None):
                # Compact on ANY pass as soon as active count <= ACT_CAP (handles outlier compression!)
                if (compacted == fx.Int32(0)) & (cnt <= fx.Int32(ACT_CAP)):
                    if tid == fx.Int32(0):
                        lds_st_i32(tmp_lds_off, fx.Int32(64), fx.Int32(0))
                    raw_barrier()
                    j = tid
                    while j < cur_n:
                        kj = fx.Uint32(lds_ld_i32(cur_base, j * cur_stride))
                        in_r = (kj >= lo) & (kj <= hi)
                        rk_a, ca_w = wave_ballot_scan(in_r)
                        base_a = fx.Int32(0)
                        if (lane == fx.Int32(0)) & (ca_w > fx.Int32(0)):
                            base_a = lds_atomic_add_i32(tmp_lds_off, fx.Int32(64), ca_w)
                        base_a = fx.Int32(rocdl.readfirstlane(T.i32, base_a.ir_value()))
                        if in_r:
                            pos_a = base_a + rk_a
                            if pos_a < fx.Int32(ACT_CAP):
                                lds_st_i32(
                                    act_lds_off,
                                    pos_a * fx.Int32(4),
                                    kj.bitcast(fx.Int32),
                                )
                        j = j + fx.Int32(THREADS)
                    raw_barrier()
                    n_act = lds_ld_i32(tmp_lds_off, fx.Int32(64))
                    cur_n_new = (n_act < fx.Int32(ACT_CAP)).select(
                        n_act, fx.Int32(ACT_CAP)
                    )
                    compacted = fx.Int32(1)
                    if const_expr(FAST_BITONIC):
                        if (cur_n_new > fx.Int32(0)) & (cur_n_new <= fx.Int32(32)):
                            if wave == fx.Int32(0):
                                bv = (lane < cur_n_new).select(
                                    fx.Uint32(
                                        lds_ld_i32(act_lds_off, lane * fx.Int32(4))
                                    ),
                                    fx.Uint32(0),
                                )
                                for bk, bjs in (
                                    (2, (1,)),
                                    (4, (2, 1)),
                                    (8, (4, 2, 1)),
                                    (16, (8, 4, 2, 1)),
                                    (32, (16, 8, 4, 2, 1)),
                                ):
                                    for bj in bjs:
                                        partner = lane ^ fx.Int32(bj)
                                        pv = fx.Uint32(
                                            rocdl.ds_bpermute(
                                                T.i32,
                                                partner * fx.Int32(4),
                                                bv.bitcast(fx.Int32).ir_value(),
                                            )
                                        )
                                        dir_desc = (lane & fx.Int32(bk)) == fx.Int32(0)
                                        low_lane = (lane & fx.Int32(bj)) == fx.Int32(0)
                                        take_max = low_lane == dir_desc
                                        bv = take_max.select(
                                            (bv > pv).select(bv, pv),
                                            (bv < pv).select(bv, pv),
                                        )
                                need_m1 = (need > fx.Int32(0)).select(
                                    need - fx.Int32(1), fx.Int32(0)
                                )
                                need_cl = (need_m1 < fx.Int32(32)).select(
                                    need_m1, fx.Int32(31)
                                )
                                t_exact = fx.Uint32(
                                    rocdl.readlane(
                                        T.i32,
                                        bv.bitcast(fx.Int32).ir_value(),
                                        need_cl.ir_value(),
                                    )
                                )
                                _, neq_exact = wave_ballot_scan(
                                    (lane < need) & (bv == t_exact)
                                )
                                if lane == fx.Int32(0):
                                    lds_st_i32(
                                        tmp_lds_off,
                                        fx.Int32(68),
                                        t_exact.bitcast(fx.Int32),
                                    )
                                    lds_st_i32(tmp_lds_off, fx.Int32(72), neq_exact)
                            raw_barrier()
                            lo = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(68)))
                            hi = lo
                            neq = lds_ld_i32(tmp_lds_off, fx.Int32(72))
                            done = fx.Int32(1)
                        else:
                            cur_base = act_lds_off
                            cur_n = cur_n_new
                            cur_stride = fx.Int32(4)
                    else:
                        cur_base = act_lds_off
                        cur_n = cur_n_new
                        cur_stride = fx.Int32(4)
        lvl = lvl + fx.Int32(1)
    return lo, neq


# ---------------------------------------------------------------------------
# FAST Compact In-CTA Exact Select: Direct Adaptive Bit-Length Radix (NO unroll bloat!)
#   IEEE-754 uint32 sort_key is naturally logarithmic across [lo, hi] -> ~1-2 passes!
# ---------------------------------------------------------------------------
def _wave32_bitonic_desc(bv, lane, width=32, *, merge_only=False):
    """Descending uint32 sort in one wave or in its two independent halves."""
    for bk, bjs in (
        (2, (1,)),
        (4, (2, 1)),
        (8, (4, 2, 1)),
        (16, (8, 4, 2, 1)),
        (32, (16, 8, 4, 2, 1)),
    ):
        for bj in bjs if bk <= width and (not merge_only or bk == 32) else ():
            # XOR partners within each row use quad permutes or two
            # complementary DPP bank masks. Only XOR16 crosses rows.
            bits = bv.bitcast(fx.Int32).ir_value()
            if const_expr(bj == 16):
                pv = xor16_i32(bv.bitcast(fx.Int32)).bitcast(fx.Uint32)
            elif const_expr(bj == 8 or bj == 4):
                rhs = 0x118 if bj == 8 else 0x114
                lhs = 0x108 if bj == 8 else 0x104
                mask = 0xC if bj == 8 else 0xA
                hi = rocdl.update_dpp(T.i32, bits, bits, rhs, 0xF, mask, False)
                pv = fx.Uint32(
                    rocdl.update_dpp(T.i32, hi, bits, lhs, 0xF, 15 - mask, False)
                )
            else:
                ctrl = 0xB1 if bj == 1 else 0x4E
                pv = fx.Uint32(
                    rocdl.update_dpp(T.i32, bits, bits, ctrl, 0xF, 0xF, False)
                )
            dir_desc = (lane & fx.Int32(bk)) == fx.Int32(0)
            low_lane = (lane & fx.Int32(bj)) == fx.Int32(0)
            take_max = low_lane == dir_desc
            bv = take_max.select(
                (bv > pv).select(bv, pv),
                (bv < pv).select(bv, pv),
            )
    return bv


@traced
def _lds_fast_select_keys(
    keys_lds_off,
    n_cands,
    need_k,
    hist_lds_off,
    tmp_lds_off,
    tid,
    wave,
    lane,
    *,
    KEY_STRIDE: int = 4,
    pre_lo=None,
    pre_hi=None,
    act_lds_off=None,
    ACT_CAP: int = 1024,
    STRIPED4: bool = False,
    MAX_PASSES: int = 4,
    FAST_BITONIC: bool = False,
):
    """Compact exact need_k-th largest uint32 key among n_cands keys in LDS.
    Vectorized ds_load_b128 scans + 1024-bin adaptive radix + Wave32 bitonic fast-finish."""
    lo = fx.Uint32(0)
    hi = fx.Uint32(0)
    cur_base = keys_lds_off
    cur_n = n_cands
    cur_stride = fx.Int32(KEY_STRIDE)
    compacted = fx.Int32(0)
    need = fx.Int32(need_k)
    neq = need
    done = fx.Int32(0)
    z4 = Vec.filled(4, 0, fx.Int32)
    h_stripe_off = hist_lds_off + (
        (wave & fx.Int32(3)) * fx.Int32(4096) if const_expr(STRIPED4) else fx.Int32(0)
    )

    if const_expr(pre_lo is not None):
        lo = pre_lo
        hi = pre_hi
    else:
        lmin = fx.Uint32(0xFFFFFFFF)
        lmax = fx.Uint32(0)
        if const_expr(KEY_STRIDE == 8):
            i = tid * fx.Int32(2)
            while i < n_cands:
                v0 = lds_ld_v4i32(keys_lds_off, i * fx.Int32(8))
                k0 = fx.Uint32(v0[0])
                lmin = (k0 < lmin).select(k0, lmin)
                lmax = (k0 > lmax).select(k0, lmax)
                if i + fx.Int32(1) < n_cands:
                    k1 = fx.Uint32(v0[2])
                    lmin = (k1 < lmin).select(k1, lmin)
                    lmax = (k1 > lmax).select(k1, lmax)
                i = i + fx.Int32(THREADS * 2)
        else:
            i = tid * fx.Int32(4)
            while i < n_cands:
                v0 = lds_ld_v4i32(keys_lds_off, i * fx.Int32(4))
                for jj in range_constexpr(4):
                    if i + fx.Int32(jj) < n_cands:
                        kj = fx.Uint32(v0[jj])
                        lmin = (kj < lmin).select(kj, lmin)
                        lmax = (kj > lmax).select(kj, lmax)
                i = i + fx.Int32(THREADS * 4)

        wmin = wave_min_u32(lmin)
        wmax = wave_max_u32(lmax)
        if lane == fx.Int32(0):
            lds_st_i32(
                tmp_lds_off, fx.Int32(192) + wave * fx.Int32(4), wmin.bitcast(fx.Int32)
            )
            lds_st_i32(
                tmp_lds_off, fx.Int32(224) + wave * fx.Int32(4), wmax.bitcast(fx.Int32)
            )
        raw_barrier()

        # Not at +0 to +63: slow waves may still read a pick's result there.
        lo = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(192)))
        hi = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(224)))
        for w in range_constexpr(1, WAVES):
            a = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(192 + w * 4)))
            b = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(224 + w * 4)))
            lo = (a < lo).select(a, lo)
            hi = (b > hi).select(b, hi)

    if lo == hi:
        done = fx.Int32(1)
    lvl = fx.Int32(0)
    while (done == fx.Int32(0)) & (lvl < fx.Int32(MAX_PASSES)):
        diff_half = (hi - lo) >> fx.Uint32(1)
        e_bits = (
            (diff_half.to(fx.Int32).to(fx.Float32).bitcast(fx.Int32)) >> fx.Int32(23)
        ) - fx.Int32(125)
        sh = (e_bits > fx.Int32(10)).select(e_bits - fx.Int32(10), fx.Int32(0))
        if const_expr(STRIPED4):
            for st in range_constexpr(4):
                lds_st_v4i32(hist_lds_off + fx.Int32(st * 4096), tid * fx.Int32(16), z4)
        else:
            lds_st_v4i32(hist_lds_off, tid * fx.Int32(16), z4)
        raw_barrier()
        if const_expr(KEY_STRIDE == 8):
            i = fx.Int32(0)
            if compacted == fx.Int32(0):
                i = tid * fx.Int32(2)
                while i < cur_n:
                    v0 = lds_ld_v4i32(cur_base, i * fx.Int32(8))
                    k0 = fx.Uint32(v0[0])
                    if (k0 >= lo) & (k0 <= hi):
                        b0 = fx.Int32((k0 - lo) >> fx.Uint32(sh))
                        b0 = (b0 < fx.Int32(H_BINS - 1)).select(
                            b0, fx.Int32(H_BINS - 1)
                        )
                        _ = lds_atomic_add_i32(
                            h_stripe_off, b0 * fx.Int32(4), fx.Int32(1)
                        )
                    if i + fx.Int32(1) < cur_n:
                        k1 = fx.Uint32(v0[2])
                        if (k1 >= lo) & (k1 <= hi):
                            b1 = fx.Int32((k1 - lo) >> fx.Uint32(sh))
                            b1 = (b1 < fx.Int32(H_BINS - 1)).select(
                                b1, fx.Int32(H_BINS - 1)
                            )
                            _ = lds_atomic_add_i32(
                                h_stripe_off, b1 * fx.Int32(4), fx.Int32(1)
                            )
                    i = i + fx.Int32(THREADS * 2)
            else:
                i = tid * fx.Int32(4)
                while i < cur_n:
                    v0 = lds_ld_v4i32(cur_base, i * fx.Int32(4))
                    for jj in range_constexpr(4):
                        if i + fx.Int32(jj) < cur_n:
                            kj = fx.Uint32(v0[jj])
                            if (kj >= lo) & (kj <= hi):
                                bj = fx.Int32((kj - lo) >> fx.Uint32(sh))
                                bj = (bj < fx.Int32(H_BINS - 1)).select(
                                    bj, fx.Int32(H_BINS - 1)
                                )
                                _ = lds_atomic_add_i32(
                                    h_stripe_off, bj * fx.Int32(4), fx.Int32(1)
                                )
                    i = i + fx.Int32(THREADS * 4)
        else:
            i = tid * fx.Int32(4)
            while i < cur_n:
                v0 = lds_ld_v4i32(cur_base, i * fx.Int32(4))
                for jj in range_constexpr(4):
                    if i + fx.Int32(jj) < cur_n:
                        kj = fx.Uint32(v0[jj])
                        if (kj >= lo) & (kj <= hi):
                            bj = fx.Int32((kj - lo) >> fx.Uint32(sh))
                            bj = (bj < fx.Int32(H_BINS - 1)).select(
                                bj, fx.Int32(H_BINS - 1)
                            )
                            _ = lds_atomic_add_i32(
                                h_stripe_off, bj * fx.Int32(4), fx.Int32(1)
                            )
                i = i + fx.Int32(THREADS * 4)
        raw_barrier()
        b_star, above, cnt = _lds_hist_pick_1024(
            hist_lds_off, tmp_lds_off, need, tid, wave, lane, STRIPED4=STRIPED4
        )
        need = need - above
        lo = lo + (fx.Uint32(b_star) << fx.Uint32(sh))
        if sh == fx.Int32(0):
            hi = lo
            neq = need
            done = fx.Int32(1)
        else:
            span_u = (fx.Uint32(1) << fx.Uint32(sh)) - fx.Uint32(1)
            top = lo + span_u
            hi = (top < lo).select(fx.Uint32(0xFFFFFFFF), (top < hi).select(top, hi))
            if (lo == hi) | (cnt == need):
                neq = need
                done = fx.Int32(1)
            elif const_expr(FAST_BITONIC):
                if (cnt > fx.Int32(0)) & (cnt <= fx.Int32(32)):
                    # Ultra-fast Wave32 bitonic finish (uses dead hist_lds_off[0..127] -> works even if already compacted!)
                    if tid == fx.Int32(0):
                        lds_st_i32(tmp_lds_off, fx.Int32(64), fx.Int32(0))
                    raw_barrier()
                    j = tid
                    while j < cur_n:
                        kj = fx.Uint32(lds_ld_i32(cur_base, j * cur_stride))
                        in_r = (kj >= lo) & (kj <= hi)
                        rk_a, ca_w = wave_ballot_scan(in_r)
                        base_a = fx.Int32(0)
                        if (lane == fx.Int32(0)) & (ca_w > fx.Int32(0)):
                            base_a = lds_atomic_add_i32(tmp_lds_off, fx.Int32(64), ca_w)
                        base_a = fx.Int32(rocdl.readfirstlane(T.i32, base_a.ir_value()))
                        if in_r:
                            pos_a = base_a + rk_a
                            if pos_a < fx.Int32(32):
                                lds_st_i32(
                                    hist_lds_off,
                                    pos_a * fx.Int32(4),
                                    kj.bitcast(fx.Int32),
                                )
                        j = j + fx.Int32(THREADS)
                    raw_barrier()
                    n_fin = lds_ld_i32(tmp_lds_off, fx.Int32(64))
                    n_fin = (n_fin < fx.Int32(32)).select(n_fin, fx.Int32(32))
                    if wave == fx.Int32(0):
                        bv = (lane < n_fin).select(
                            fx.Uint32(lds_ld_i32(hist_lds_off, lane * fx.Int32(4))),
                            fx.Uint32(0),
                        )
                        bv = _wave32_bitonic_desc(bv, lane)
                        need_m1 = (need > fx.Int32(0)).select(
                            need - fx.Int32(1), fx.Int32(0)
                        )
                        need_cl = (need_m1 < fx.Int32(32)).select(need_m1, fx.Int32(31))
                        t_exact = fx.Uint32(
                            rocdl.readlane(
                                T.i32,
                                bv.bitcast(fx.Int32).ir_value(),
                                need_cl.ir_value(),
                            )
                        )
                        _, neq_exact = wave_ballot_scan((lane < need) & (bv == t_exact))
                        if lane == fx.Int32(0):
                            lds_st_i32(
                                tmp_lds_off, fx.Int32(68), t_exact.bitcast(fx.Int32)
                            )
                            lds_st_i32(tmp_lds_off, fx.Int32(72), neq_exact)
                    raw_barrier()
                    lo = fx.Uint32(lds_ld_i32(tmp_lds_off, fx.Int32(68)))
                    hi = lo
                    neq = lds_ld_i32(tmp_lds_off, fx.Int32(72))
                    done = fx.Int32(1)
                elif const_expr(act_lds_off is not None):
                    if (compacted == fx.Int32(0)) & (cnt <= fx.Int32(ACT_CAP)):
                        if tid == fx.Int32(0):
                            lds_st_i32(tmp_lds_off, fx.Int32(64), fx.Int32(0))
                        raw_barrier()
                        j = tid
                        while j < cur_n:
                            kj = fx.Uint32(lds_ld_i32(cur_base, j * cur_stride))
                            in_r = (kj >= lo) & (kj <= hi)
                            rk_a, ca_w = wave_ballot_scan(in_r)
                            base_a = fx.Int32(0)
                            if (lane == fx.Int32(0)) & (ca_w > fx.Int32(0)):
                                base_a = lds_atomic_add_i32(
                                    tmp_lds_off, fx.Int32(64), ca_w
                                )
                            base_a = fx.Int32(
                                rocdl.readfirstlane(T.i32, base_a.ir_value())
                            )
                            if in_r:
                                pos_a = base_a + rk_a
                                if pos_a < fx.Int32(ACT_CAP):
                                    lds_st_i32(
                                        act_lds_off,
                                        pos_a * fx.Int32(4),
                                        kj.bitcast(fx.Int32),
                                    )
                            j = j + fx.Int32(THREADS)
                        raw_barrier()
                        n_act = lds_ld_i32(tmp_lds_off, fx.Int32(64))
                        cur_n = (n_act < fx.Int32(ACT_CAP)).select(
                            n_act, fx.Int32(ACT_CAP)
                        )
                        cur_base = act_lds_off
                        cur_stride = fx.Int32(4)
                        compacted = fx.Int32(1)
            elif const_expr(act_lds_off is not None):
                if (compacted == fx.Int32(0)) & (cnt <= fx.Int32(ACT_CAP)):
                    if tid == fx.Int32(0):
                        lds_st_i32(tmp_lds_off, fx.Int32(64), fx.Int32(0))
                    raw_barrier()
                    j = tid
                    while j < cur_n:
                        kj = fx.Uint32(lds_ld_i32(cur_base, j * cur_stride))
                        in_r = (kj >= lo) & (kj <= hi)
                        rk_a, ca_w = wave_ballot_scan(in_r)
                        base_a = fx.Int32(0)
                        if (lane == fx.Int32(0)) & (ca_w > fx.Int32(0)):
                            base_a = lds_atomic_add_i32(tmp_lds_off, fx.Int32(64), ca_w)
                        base_a = fx.Int32(rocdl.readfirstlane(T.i32, base_a.ir_value()))
                        if in_r:
                            pos_a = base_a + rk_a
                            if pos_a < fx.Int32(ACT_CAP):
                                lds_st_i32(
                                    act_lds_off,
                                    pos_a * fx.Int32(4),
                                    kj.bitcast(fx.Int32),
                                )
                        j = j + fx.Int32(THREADS)
                    raw_barrier()
                    n_act = lds_ld_i32(tmp_lds_off, fx.Int32(64))
                    cur_n = (n_act < fx.Int32(ACT_CAP)).select(n_act, fx.Int32(ACT_CAP))
                    cur_base = act_lds_off
                    cur_stride = fx.Int32(4)
                    compacted = fx.Int32(1)
        lvl = lvl + fx.Int32(1)
    return lo, neq


def _adaptive_sh_1024(lo_u, hi_u):
    """Exact shift in [0..22] so (hi_u - lo_u) >> sh < 1024 (full 10-bit resolution over [lo_u, hi_u])."""
    diff = hi_u - lo_u
    diff_half = diff >> fx.Uint32(1)
    e_bits = (diff_half == fx.Uint32(0)).select(
        fx.Int32(0),
        ((diff_half.to(fx.Int32).to(fx.Float32).bitcast(fx.Int32)) >> fx.Int32(23))
        - fx.Int32(125),
    )
    sh = (e_bits > fx.Int32(10)).select(e_bits - fx.Int32(10), fx.Int32(0))
    return (sh < fx.Int32(22)).select(sh, fx.Int32(22))


def _score_64_keys_regs(kb, sb, q_av, q_sa, ws):
    """_score_64_keys_mxfp4_pipe with the four 16-key operands already in registers."""
    zero16 = Vec.filled(16, 0.0, fx.Float32)

    def mm(i):
        return Vec(
            rocdl.wmma_scale_f32_32x16x128_f4(
                T.vec(16, T.f32),
                q_av.ir_value(),
                kb[i].ir_value(),
                zero16.ir_value(),
                q_sa.ir_value(),
                sb[i].ir_value(),
            )
        )

    res, sc = [mm(0), mm(1)], []
    for i in range_constexpr(4):
        rocdl.sched_barrier(0)
        sc.append(_relu_fma_16(res[i], ws))
        rocdl.sched_barrier(0)
        if const_expr(i < 2):
            res.append(mm(i + 2))
    return sc


def _sample_fetch(
    n_rnds,
    n_keys,
    bt_rs,
    bt_row,
    max_blocks,
    num_blocks,
    idx_cache_ptr,
    stride_idx_blk,
    wave,
    lane,
):
    """n_rnds * 256 pairs of adjacent keys at even spacing over the n_keys keys of the full pages, two keys per lane
    and round. Scores are clustered in real text: whole pages would hold few independent samples, and the threshold
    would often miss. A pair fills one 128 B cache line, so it costs no more than one key."""
    lane16 = lane % fx.Int32(16)
    half = lane // fx.Int32(16)
    n = n_rnds * 4
    own = []
    for i in range_constexpr(n):
        smp = (
            (fx.Int32((i // 4) * 8) + wave) * fx.Int32(64)
            + fx.Int32((i % 4) * 16)
            + lane16
        )
        pos = fx.Int32(
            (fx.Int64(smp | fx.Int32(1)) * fx.Int64(n_keys)) // fx.Int64(n_rnds * 512)
        )
        pos = (pos & fx.Int32(-2)) | (smp & fx.Int32(1))
        pg = pos // fx.Int32(IDX_PAGE)
        pg = (pg < max_blocks).select(pg, max_blocks - fx.Int32(1))
        own.append(
            (
                fx.Int32(bo.buffer_load(bt_rs, bt_row + pg, vec_width=1, dtype=T.i32)),
                pos % fx.Int32(IDX_PAGE),
            )
        )
    v4_g = fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16)
    ka, kb, sb = [], [], []
    for i in range_constexpr(n):
        p_raw, o = own[i]
        phys = (p_raw < fx.Int32(0)).select(
            fx.Int32(0), (p_raw < num_blocks).select(p_raw, num_blocks - fx.Int32(1))
        )
        page = fx.Int64(idx_cache_ptr) + fx.Int64(phys) * fx.Int64(stride_idx_blk)
        key = page + fx.Int64(o * fx.Int32(64) + half * fx.Int32(16))
        ka.append(Vec(fx.ptr_load(fx.inttoptr(v4_g, key), result_type=T.vec(4, T.i32))))
        kb.append(
            Vec(
                fx.ptr_load(
                    fx.inttoptr(v4_g, key + fx.Int64(32)), result_type=T.vec(4, T.i32)
                )
            )
        )
        sb.append(
            fx.Int32(
                fx.ptr_load(gptr_i32(page + fx.Int64(fx.Int32(4096) + o * fx.Int32(4))))
            )
        )
    return ka, kb, sb


# Sample keys of a request, gathered in L1a for L1b: SMP_LOADS pairs of 16-byte halves per lane, then their scales.
SMP_LOADS = 16
SMP_SCALES = SMP_LOADS * THREADS * 8
SMP_WORDS = SMP_SCALES + SMP_LOADS * THREADS


@traced
def store_sample_keys(
    smp_ptr,
    idx_cache_ptr,
    idx_bt_ptr,
    seq_lens_ptr,
    stride_idx_blk,
    stride_bt,
    max_blocks,
    num_blocks,
    batch_size,
    next_n,
    b,
    w,
    lane,
):
    """L1a, one wave: part w of the sample of request b. Only keys of earlier steps: this launch writes the new ones."""
    if b < batch_size:
        L0 = uni(
            fx.Int32(
                bo.buffer_load(rsrc(seq_lens_ptr), b * next_n, vec_width=1, dtype=T.i32)
            )
        )
        if L0 > fx.Int32(
            IDX_PAGE
        ):  # at least one full page of earlier steps; L1b samples from 4097 tokens on
            n_keys = ((L0 - fx.Int32(1)) // fx.Int32(IDX_PAGE)) * fx.Int32(IDX_PAGE)
            rs = rsrc(smp_ptr)

            def put(n_rnds):
                ka, kb, sb = _sample_fetch(
                    n_rnds,
                    n_keys,
                    rsrc(idx_bt_ptr),
                    b * stride_bt,
                    max_blocks,
                    num_blocks,
                    idx_cache_ptr,
                    stride_idx_blk,
                    w,
                    lane,
                )
                for k in range_constexpr(n_rnds * 4):
                    at = fx.Int32(k * THREADS) + w * fx.Int32(WAVE) + lane
                    bo.buffer_store(
                        ka[k], rs, b * fx.Int32(SMP_WORDS) + at * fx.Int32(8)
                    )
                    bo.buffer_store(
                        kb[k],
                        rs,
                        b * fx.Int32(SMP_WORDS) + at * fx.Int32(8) + fx.Int32(4),
                    )
                    bo.buffer_store(
                        sb[k], rs, b * fx.Int32(SMP_WORDS) + fx.Int32(SMP_SCALES) + at
                    )

            if L0 > fx.Int32(SAMPLE_LONG_CTX):
                put(4)
            else:
                put(2)


def _sample_load(smp_ptr, b, first, tid):
    """Loads first..first + 7 of this lane."""
    rs, ka, kb, sb = rsrc(smp_ptr), [], [], []
    for k in range_constexpr(8):
        at = fx.Int32((first + k) * THREADS) + tid
        ka.append(
            Vec(
                bo.buffer_load(
                    rs,
                    b * fx.Int32(SMP_WORDS) + at * fx.Int32(8),
                    vec_width=4,
                    dtype=T.i32,
                )
            )
        )
        kb.append(
            Vec(
                bo.buffer_load(
                    rs,
                    b * fx.Int32(SMP_WORDS) + at * fx.Int32(8) + fx.Int32(4),
                    vec_width=4,
                    dtype=T.i32,
                )
            )
        )
        sb.append(
            fx.Int32(
                bo.buffer_load(
                    rs,
                    b * fx.Int32(SMP_WORDS) + fx.Int32(SMP_SCALES) + at,
                    vec_width=1,
                    dtype=T.i32,
                )
            )
        )
    return ka, kb, sb


def _sample_spread_keys(
    n_rnds,
    n_keys,
    bt_rs,
    bt_row,
    max_blocks,
    num_blocks,
    idx_cache_ptr,
    stride_idx_blk,
    q_av,
    q_sa,
    ws,
    wave,
    lane,
):
    return _sample_score(
        _sample_fetch(
            n_rnds,
            n_keys,
            bt_rs,
            bt_row,
            max_blocks,
            num_blocks,
            idx_cache_ptr,
            stride_idx_blk,
            wave,
            lane,
        ),
        q_av,
        q_sa,
        ws,
        lane,
    )


def _sample_score(keys, q_av, q_sa, ws, lane):
    """Sort keys of the sample, two per lane and round of four loads."""
    ka, kb, sb = keys
    n_rnds = len(sb) // 4
    half = lane // fx.Int32(16)
    out = []
    for rd in range_constexpr(n_rnds):
        k = range(rd * 4, rd * 4 + 4)
        sc = _score_64_keys_regs(
            [ka[i].shuffle(kb[i], list(range(8))) for i in k],
            [sb[i] for i in k],
            q_av,
            q_sa,
            ws,
        )
        for j in range_constexpr(2):
            v = (half == fx.Int32(0)).select(sc[2 * j], sc[2 * j + 1])
            out.append(fp32_to_sort_key(v).bitcast(fx.Int32))
    return out


# ---------------------------------------------------------------------------
# Stage 3a: Parallel Per-Row Sample Threshold (CTAs 0..M-1, 100% OVERLAPPED with W_UK!)
#   Uses FREE CTAs 0..M-1 (M <= 48 < 64)! Samples single keys at even spacing over the full pages:
#   S=1024 for ctx <= SAMPLE_LONG_CTX, else S=2048.
#   1024-bin quantile pick with a rare zoom pass (sink outliers / near-equal bands), and a
#   Poisson-tail rank slack so tot_gt >= TOPK with ~1e-6 miss probability per row.
# ---------------------------------------------------------------------------
@traced
def stage_sample_thresh(
    lds_base,
    q_payload_ptr,
    q_scales_ptr,
    weights_ptr,
    idx_cache_ptr,
    idx_bt_ptr,
    seq_lens_ptr,
    idx_tab_ptr,
    topk_out_ptr,
    stride_idx_blk,
    stride_bt,
    max_blocks,
    num_blocks,
    m_rows,
    next_n,
    bid,
    tid,
    wave,
    lane,
    *,
    HAS_VALS: bool = False,
    topk_vals_ptr=None,
    GROUP_MIN_CTX: int = 0x7FFFFFFF,
    pub_ctrl_ptr=None,
    own_lds=None,
    row_len=None,
    FROM_PREV_LAUNCH: bool = False,
    smp_ptr=None,
    lens=None,
):
    lens = fx.Int32(0) if lens is None else lens
    if bid < m_rows:
        r = bid
        b = r // next_n
        if const_expr(smp_ptr is not None):
            # Everything the score needs is in L2 since L1a. These loads leave before the first wait of the launch.
            q0 = _load_q_mxfp4_for_row(
                q_payload_ptr, q_scales_ptr, weights_ptr, r, lane, FROM_PREV_LAUNCH=True
            )
            smp0 = _sample_load(smp_ptr, b, 0, tid)
            rocdl.sched_barrier(0)
        sl_rs = rsrc(seq_lens_ptr)
        tab_rs = rsrc(idx_tab_ptr)
        tk_rs = rsrc(topk_out_ptr)
        if const_expr(smp_ptr is not None):
            L = fx.Int32(rocdl.readlane(T.i32, lens.ir_value(), r.ir_value()))
        else:
            L = (
                row_len
                if const_expr(row_len is not None)
                else fx.Int32(bo.buffer_load(sl_rs, r, vec_width=1, dtype=T.i32))
            )

        if L <= fx.Int32(0 if HAS_VALS else TOPK):
            for rep in range_constexpr(TOPK // THREADS):
                idx = tid + fx.Int32(rep * THREADS)
                val = (idx < L).select(idx, fx.Int32(-1))
                bo.buffer_store(
                    val, tk_rs, r * fx.Int32(TOPK) + idx, cache_modifier=CPOL_DEV
                )
                if const_expr(HAS_VALS):
                    bo.buffer_store(
                        fx.Float32(float("-inf")),
                        rsrc(topk_vals_ptr),
                        r * fx.Int32(TOPK) + idx,
                        cache_modifier=CPOL_DEV,
                    )
            if tid == fx.Int32(0):
                bo.buffer_store(
                    fx.Int32(1),
                    tab_rs,
                    r * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_DONE),
                    cache_modifier=CPOL_DEV,
                )
        elif L <= fx.Int32(4096):
            # Uint32(0) == sort_key(-inf): every finite token enters cand_buf (<= 4096 <= NSL), ZERO refinement!
            if tid == fx.Int32(0):
                bo.buffer_store(
                    fx.Int32(0),
                    tab_rs,
                    r * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_THRESH),
                    cache_modifier=CPOL_DEV,
                )
                # No sample: TAB_SMP_HI <= TAB_THRESH makes Case A bound its histogram by a min/max scan.
                bo.buffer_store(
                    fx.Int32(0),
                    tab_rs,
                    r * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_SMP_HI),
                    cache_modifier=CPOL_DEV,
                )
                if const_expr(own_lds is not None):
                    lds_st_v2i32(
                        own_lds,
                        fx.Int32(0),
                        Vec.from_elements([fx.Int32(0), fx.Int32(1)], fx.Int32),
                    )  # no usable scale
        else:
            # 3x8 pages occupy [0, 130560). Four histogram stripes share
            # [131072, 147456), with the quantile scan's scratch above them.
            SLOT_STRIDE = 5440  # 68 * 80 B
            BANK_BYTES_S = 8 * SLOT_STRIDE  # 43,520 B (3 banks = 130,560 B)
            HIST_OFF = lds_base + fx.Int32(131072)
            TMP_OFF = HIST_OFF + fx.Int32(H_BINS * 16)
            stripe = HIST_OFF + (wave & fx.Int32(3)) * fx.Int32(4096)

            is_long = L > fx.Int32(SAMPLE_LONG_CTX)
            if const_expr(
                smp_ptr is not None
            ):  # as in L1a: the first row decides for its request
                is_long = fx.Int32(
                    rocdl.readlane(T.i32, lens.ir_value(), (b * next_n).ir_value())
                ) > fx.Int32(SAMPLE_LONG_CTX)
            s_keys_i = is_long.select(fx.Int32(2048), fx.Int32(1024))

            q_av, q_sa, ws = (
                q0
                if const_expr(smp_ptr is not None)
                else _load_q_mxfp4_for_row(
                    q_payload_ptr,
                    q_scales_ptr,
                    weights_ptr,
                    r,
                    lane,
                    FROM_PREV_LAUNCH=FROM_PREV_LAUNCH,
                )
            )
            bt_rs = rsrc(idx_bt_ptr)
            n_full = L // fx.Int32(IDX_PAGE)
            n_keys = n_full * fx.Int32(IDX_PAGE)
            sk0 = fx.Int32(0)
            sk1 = fx.Int32(0)
            sk2 = fx.Int32(0)
            sk3 = fx.Int32(0)
            sk4 = fx.Int32(0)
            sk5 = fx.Int32(0)
            sk6 = fx.Int32(0)
            sk7 = fx.Int32(0)
            if is_long:
                if const_expr(smp_ptr is not None):
                    # Two halves: all 16 pairs at once would need more than 256 registers.
                    sk6, sk7, sk4, sk5 = _sample_score(smp0, q_av, q_sa, ws, lane)
                    sk2, sk3, sk0, sk1 = _sample_score(
                        _sample_load(smp_ptr, b, 8, tid), q_av, q_sa, ws, lane
                    )
                else:
                    sk6, sk7, sk4, sk5, sk2, sk3, sk0, sk1 = _sample_spread_keys(
                        4,
                        n_keys,
                        bt_rs,
                        b * stride_bt,
                        max_blocks,
                        num_blocks,
                        idx_cache_ptr,
                        stride_idx_blk,
                        q_av,
                        q_sa,
                        ws,
                        wave,
                        lane,
                    )
            else:
                if const_expr(smp_ptr is not None):
                    sk2, sk3, sk0, sk1 = _sample_score(smp0, q_av, q_sa, ws, lane)
                else:
                    sk2, sk3, sk0, sk1 = _sample_spread_keys(
                        2,
                        n_keys,
                        bt_rs,
                        b * stride_bt,
                        max_blocks,
                        num_blocks,
                        idx_cache_ptr,
                        stride_idx_blk,
                        q_av,
                        q_sa,
                        ws,
                        wave,
                        lane,
                    )

            probe(8)
            do_hist = fx.Int32(1)
            grouped = (L > fx.Int32(GROUP_MIN_CTX)) & (L <= fx.Int32(524288))
            if const_expr(
                smp_ptr is not None
            ):  # a later row can be the first above the limit, then it has the small sample
                grouped = grouped & is_long
            if grouped:
                # A 2048-key sample covers 32 pages. Partition by offset,
                # rotating every wave to vary which physical lanes meet.
                # At these lengths the true top-k contains 8..16 samples
                # on average. A conservative rank among the 64 group
                # maxima avoids a histogram and the outlier zoom pass.
                # An inaccurate estimate only adds refinement work.
                # Each wave processed four pages. Rotate the four rounds
                # within each quad so a fixed offset visits 32 groups
                # across the sample instead of repeatedly meeting itself.
                sk2 = fx.Int32(
                    rocdl.update_dpp(
                        T.i32, sk2.ir_value(), sk2.ir_value(), 0xB1, 0xF, 0xF, False
                    )
                )
                sk3 = fx.Int32(
                    rocdl.update_dpp(
                        T.i32, sk3.ir_value(), sk3.ir_value(), 0xB1, 0xF, 0xF, False
                    )
                )
                sk4 = fx.Int32(
                    rocdl.update_dpp(
                        T.i32, sk4.ir_value(), sk4.ir_value(), 0x4E, 0xF, 0xF, False
                    )
                )
                sk5 = fx.Int32(
                    rocdl.update_dpp(
                        T.i32, sk5.ir_value(), sk5.ir_value(), 0x4E, 0xF, 0xF, False
                    )
                )
                sk6 = fx.Int32(
                    rocdl.update_dpp(
                        T.i32, sk6.ir_value(), sk6.ir_value(), 0x1B, 0xF, 0xF, False
                    )
                )
                sk7 = fx.Int32(
                    rocdl.update_dpp(
                        T.i32, sk7.ir_value(), sk7.ir_value(), 0x1B, 0xF, 0xF, False
                    )
                )
                mx = fx.Uint32(sk0)
                my = fx.Uint32(sk1)
                for j in range_constexpr(1, 4):
                    sx = (sk0, sk2, sk4, sk6)[j]
                    sy = (sk1, sk3, sk5, sk7)[j]
                    vx = fx.Uint32(sx)
                    vy = fx.Uint32(sy)
                    mx = (vx > mx).select(vx, mx)
                    my = (vy > my).select(vy, my)
                lds_st_v2i32(
                    HIST_OFF,
                    (tid ^ (wave * fx.Int32(4))) * fx.Int32(8),
                    Vec.from_elements(
                        [mx.bitcast(fx.Int32), my.bitcast(fx.Int32)], fx.Int32
                    ),
                )
                raw_barrier()
                if wave == fx.Int32(0):
                    for w in range_constexpr(1, WAVES):
                        pair = lds_ld_v2i32(
                            HIST_OFF + fx.Int32(w * 256), lane * fx.Int32(8)
                        )
                        vx = fx.Uint32(pair[0])
                        vy = fx.Uint32(pair[1])
                        mx = (mx > vx).select(mx, vx)
                        my = (my > vy).select(my, vy)
                    lam = (fx.Float32(TOPK) * s_keys_i.to(fx.Float32)) / L.to(
                        fx.Float32
                    )
                    rank = (
                        fx.Float32(float(SAMPLE_GROUP_RANK)) + fx.Float32(1.2) * lam
                    ).to(fx.Int32) - fx.Int32(1)
                    rank = (rank < fx.Int32(32)).select(rank, fx.Int32(31))
                    # Opposite sorted orders form 32 complementary pairs.
                    # Their maxima are the upper half in bitonic order.
                    ux = _wave32_bitonic_desc(mx, lane)
                    uy = _wave32_bitonic_desc(
                        my ^ fx.Uint32(0xFFFFFFFF), lane
                    ) ^ fx.Uint32(0xFFFFFFFF)
                    ordered = _wave32_bitonic_desc(
                        (ux > uy).select(ux, uy), lane, merge_only=True
                    )
                    t_sample = fx.Int32(
                        rocdl.readlane(
                            T.i32, ordered.bitcast(fx.Int32).ir_value(), rank.ir_value()
                        )
                    )
                    # The second maximum avoids an isolated sink widening
                    # all 1024 bins. Larger keys still share the last bin.
                    upper = fx.Int32(
                        rocdl.readlane(
                            T.i32,
                            ordered.bitcast(fx.Int32).ir_value(),
                            fx.Int32(1).ir_value(),
                        )
                    )
                    if lane == fx.Int32(0):
                        bo.buffer_store(
                            t_sample,
                            tab_rs,
                            r * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_THRESH),
                            cache_modifier=CPOL_DEV,
                        )
                        bo.buffer_store(
                            fx.Int32(0),
                            tab_rs,
                            r * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_LO_HINT),
                            cache_modifier=CPOL_DEV,
                        )
                        bo.buffer_store(
                            upper,
                            tab_rs,
                            r * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_SMP_HI),
                            cache_modifier=CPOL_DEV,
                        )
                        lds_st_i32(TMP_OFF, fx.Int32(256), t_sample)
                        lds_st_i32(TMP_OFF, fx.Int32(260), fx.Int32(0))
                        if const_expr(own_lds is not None):
                            lds_st_v2i32(
                                own_lds,
                                fx.Int32(0),
                                Vec.from_elements([t_sample, upper], fx.Int32),
                            )
                raw_barrier()
                # Grouped maxima can miss periodic concentrations. If
                # more than 48/2048 sample keys exceed this estimate,
                # use the full histogram before the first sweep. At
                # 524288 tokens that fraction projects to 12288 of
                # 16384 candidate slots. The exact fallback remains.
                t_chk = fx.Uint32(lds_ld_i32(TMP_OFF, fx.Int32(256)))
                count = fx.Int32(0)
                for k in range_constexpr(8):
                    sample = (sk0, sk1, sk2, sk3, sk4, sk5, sk6, sk7)[k]
                    count = count + (fx.Uint32(sample) > t_chk).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                wc = wave_sum_i32(count)
                if lane == fx.Int32(0):
                    _ = lds_atomic_add_i32(TMP_OFF, fx.Int32(260), wc)
                raw_barrier()
                tally = lds_ld_i32(TMP_OFF, fx.Int32(260))
                do_hist = (tally > fx.Int32(48)).select(fx.Int32(1), fx.Int32(0))
            if do_hist != fx.Int32(0):
                # #sample keys above the true top-2048 cut ~ Poisson(lam): rank lam + 4.8*sqrt(lam) + 4 keeps
                # P(tot_gt < TOPK) ~ 1e-6 per row for every lam in [5, 512] (a miss costs a ~100+ us refine).
                lam = (fx.Float32(TOPK) * s_keys_i.to(fx.Float32)) / L.to(fx.Float32)
                slack = fx.Float32(SAMPLE_SLACK10 / 10) * fmath.sqrt(lam) + fx.Float32(
                    4.0
                )
                m_rank = (lam + slack).to(fx.Int32) + fx.Int32(1)
                m_rank = (m_rank < s_keys_i).select(m_rank, s_keys_i)
                # Rank whose key bounds the select histogram from above (see TAB_SMP_HI): fewer than TOPK keys
                # lie above it with the same ~1e-6 miss probability (a miss only costs the generic select path).
                r_hi = (lam - slack).to(fx.Int32)
                r_hi = (r_hi > fx.Int32(1)).select(r_hi, fx.Int32(1))
                # Zoom only when the winning bin is coarse enough to matter (> 25% rank overshoot).
                zoom_cnt = m_rank >> fx.Int32(2)
                zoom_cnt = (zoom_cnt > fx.Int32(8)).select(zoom_cnt, fx.Int32(8))

                # 2-pass outlier-proof 1024-bin quantile picker on S=1024/2048 (4 or 8 keys/thread in regs!)
                v4_a = (sk0, sk1, sk2, sk3)
                v4_b = (sk4, sk5, sk6, sk7)
                smin = fx.Uint32(v4_a[0])
                smax = fx.Uint32(v4_a[0])
                for jj in range_constexpr(1, 4):
                    kj = fx.Uint32(v4_a[jj])
                    smin = (kj < smin).select(kj, smin)
                    smax = (kj > smax).select(kj, smax)
                if is_long:
                    for jj in range_constexpr(4):
                        kj = fx.Uint32(v4_b[jj])
                        smin = (kj < smin).select(kj, smin)
                        smax = (kj > smax).select(kj, smax)
                wmin_s = wave_min_u32(smin)
                wmax_s = wave_max_u32(smax)
                if lane == fx.Int32(0):
                    lds_st_i32(TMP_OFF, wave * fx.Int32(4), wmin_s.bitcast(fx.Int32))
                    lds_st_i32(
                        TMP_OFF,
                        fx.Int32(32) + wave * fx.Int32(4),
                        wmax_s.bitcast(fx.Int32),
                    )
                z4_s = Vec.filled(4, 0, fx.Int32)
                for st in range_constexpr(4):
                    lds_st_v4i32(
                        HIST_OFF + fx.Int32(st * 4096), tid * fx.Int32(16), z4_s
                    )
                raw_barrier()
                slo = fx.Uint32(lds_ld_i32(TMP_OFF, fx.Int32(0)))
                shi = fx.Uint32(lds_ld_i32(TMP_OFF, fx.Int32(32)))
                for w in range_constexpr(1, WAVES):
                    a = fx.Uint32(lds_ld_i32(TMP_OFF, fx.Int32(w * 4)))
                    b = fx.Uint32(lds_ld_i32(TMP_OFF, fx.Int32(32 + w * 4)))
                    slo = (a < slo).select(a, slo)
                    shi = (b > shi).select(b, shi)

                T_key = slo
                T_hint = slo
                S_hi = shi
                if slo < shi:
                    vlo_s = sort_key_to_fp32(slo)
                    vhi_s = sort_key_to_fp32(shi)
                    vsp_s = vhi_s - vlo_s
                    use_lin = (
                        (slo > fx.Uint32(0x007FFFFF))
                        & (shi < fx.Uint32(0xFF800000))
                        & (vsp_s > fx.Float32(1.0e-30))
                        & (vsp_s < fx.Float32(1.0e37))
                    )
                    vsc_s = use_lin.select(fx.Float32(H_BINS) / vsp_s, fx.Float32(0.0))
                    sh_s = _adaptive_sh_1024(slo, shi)

                    def _sbin(ku):
                        bl = ((sort_key_to_fp32(ku) - vlo_s) * vsc_s).to(fx.Int32)
                        bl = (bl < fx.Int32(0)).select(
                            fx.Int32(0),
                            (bl < fx.Int32(H_BINS - 1)).select(
                                bl, fx.Int32(H_BINS - 1)
                            ),
                        )
                        br = fx.Int32((ku - slo) >> fx.Uint32(sh_s))
                        br = (br < fx.Int32(H_BINS - 1)).select(
                            br, fx.Int32(H_BINS - 1)
                        )
                        return use_lin.select(bl, br)

                    for jj in range_constexpr(4):
                        _ = lds_atomic_add_i32(
                            stripe,
                            _sbin(fx.Uint32(v4_a[jj])) * fx.Int32(4),
                            fx.Int32(1),
                        )
                    if is_long:
                        for jj in range_constexpr(4):
                            _ = lds_atomic_add_i32(
                                stripe,
                                _sbin(fx.Uint32(v4_b[jj])) * fx.Int32(4),
                                fx.Int32(1),
                            )
                    raw_barrier()
                    bs_s, ab_s, cnt_s, bs_u = _lds_hist_pick_1024(
                        HIST_OFF,
                        TMP_OFF,
                        m_rank,
                        tid,
                        wave,
                        lane,
                        STRIPED4=True,
                        need_hi=r_hi,
                    )
                    # Speculative lower bound for the (rare) underflow refine: 4x further below the sample max.
                    bs_h = bs_s - (fx.Int32(H_BINS) - bs_s) * fx.Int32(3) - fx.Int32(8)
                    bs_h = (bs_h > fx.Int32(0)).select(bs_h, fx.Int32(0))
                    step_s = vsp_s * fx.Float32(1.0 / H_BINS)
                    T_key = use_lin.select(
                        fp32_to_sort_key(vlo_s + bs_s.to(fx.Float32) * step_s),
                        slo + (fx.Uint32(bs_s) << fx.Uint32(sh_s)),
                    )
                    T_hint = use_lin.select(
                        fp32_to_sort_key(vlo_s + bs_h.to(fx.Float32) * step_s),
                        slo + (fx.Uint32(bs_h) << fx.Uint32(sh_s)),
                    )
                    # Upper edge of the bin holding the r_hi-th largest sample key (the sample max for long contexts).
                    if bs_u < fx.Int32(H_BINS - 1):
                        bu1 = bs_u + fx.Int32(1)
                        e_hi = use_lin.select(
                            fp32_to_sort_key(vlo_s + bu1.to(fx.Float32) * step_s),
                            slo + (fx.Uint32(bu1) << fx.Uint32(sh_s)),
                        )
                        S_hi = ((e_hi > slo) & (e_hi < shi)).select(e_hi, shi)
                    # Zoom Pass 2 (only if too many keys collapsed into the winning bin: sink outliers, near-equal bands)
                    if cnt_s > zoom_cnt:
                        need2 = m_rank - ab_s
                        l2min = fx.Uint32(0xFFFFFFFF)
                        l2max = fx.Uint32(0)
                        for jj in range_constexpr(4):
                            ka_u = fx.Uint32(v4_a[jj])
                            if _sbin(ka_u) == bs_s:
                                l2min = (ka_u < l2min).select(ka_u, l2min)
                                l2max = (ka_u > l2max).select(ka_u, l2max)
                        if is_long:
                            for jj in range_constexpr(4):
                                kb_u = fx.Uint32(v4_b[jj])
                                if _sbin(kb_u) == bs_s:
                                    l2min = (kb_u < l2min).select(kb_u, l2min)
                                    l2max = (kb_u > l2max).select(kb_u, l2max)
                        wm2_lo = wave_min_u32(l2min)
                        wm2_hi = wave_max_u32(l2max)
                        if lane == fx.Int32(0):
                            lds_st_i32(
                                TMP_OFF,
                                fx.Int32(128) + wave * fx.Int32(4),
                                wm2_lo.bitcast(fx.Int32),
                            )
                            lds_st_i32(
                                TMP_OFF,
                                fx.Int32(160) + wave * fx.Int32(4),
                                wm2_hi.bitcast(fx.Int32),
                            )
                        for st in range_constexpr(4):
                            lds_st_v4i32(
                                HIST_OFF + fx.Int32(st * 4096), tid * fx.Int32(16), z4_s
                            )
                        raw_barrier()
                        # Not at +0 to +63: slow waves may still read a pick's result there.
                        lo2 = fx.Uint32(lds_ld_i32(TMP_OFF, fx.Int32(128)))
                        hi2 = fx.Uint32(lds_ld_i32(TMP_OFF, fx.Int32(160)))
                        for w in range_constexpr(1, WAVES):
                            a2 = fx.Uint32(lds_ld_i32(TMP_OFF, fx.Int32(128 + w * 4)))
                            b2 = fx.Uint32(lds_ld_i32(TMP_OFF, fx.Int32(160 + w * 4)))
                            lo2 = (a2 < lo2).select(a2, lo2)
                            hi2 = (b2 > hi2).select(b2, hi2)
                        if lo2 == hi2:
                            T_key = lo2
                        elif lo2 < hi2:
                            sh2 = _adaptive_sh_1024(lo2, hi2)
                            for jj in range_constexpr(4):
                                ka_u = fx.Uint32(v4_a[jj])
                                if _sbin(ka_u) == bs_s:
                                    b2a = fx.Int32((ka_u - lo2) >> fx.Uint32(sh2))
                                    b2a = (b2a < fx.Int32(H_BINS - 1)).select(
                                        b2a, fx.Int32(H_BINS - 1)
                                    )
                                    _ = lds_atomic_add_i32(
                                        stripe, b2a * fx.Int32(4), fx.Int32(1)
                                    )
                            if is_long:
                                for jj in range_constexpr(4):
                                    kb_u = fx.Uint32(v4_b[jj])
                                    if _sbin(kb_u) == bs_s:
                                        b2b = fx.Int32((kb_u - lo2) >> fx.Uint32(sh2))
                                        b2b = (b2b < fx.Int32(H_BINS - 1)).select(
                                            b2b, fx.Int32(H_BINS - 1)
                                        )
                                        _ = lds_atomic_add_i32(
                                            stripe, b2b * fx.Int32(4), fx.Int32(1)
                                        )
                            raw_barrier()
                            bs2, _, _ = _lds_hist_pick_1024(
                                HIST_OFF, TMP_OFF, need2, tid, wave, lane, STRIPED4=True
                            )
                            T_key = lo2 + (fx.Uint32(bs2) << fx.Uint32(sh2))
                if tid == fx.Int32(0):
                    bo.buffer_store(
                        T_key.bitcast(fx.Int32),
                        tab_rs,
                        r * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_THRESH),
                        cache_modifier=CPOL_DEV,
                    )
                    bo.buffer_store(
                        T_hint.bitcast(fx.Int32),
                        tab_rs,
                        r * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_LO_HINT),
                        cache_modifier=CPOL_DEV,
                    )
                    bo.buffer_store(
                        S_hi.bitcast(fx.Int32),
                        tab_rs,
                        r * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_SMP_HI),
                        cache_modifier=CPOL_DEV,
                    )
                    if const_expr(own_lds is not None):
                        lds_st_v2i32(
                            own_lds,
                            fx.Int32(0),
                            Vec.from_elements(
                                [T_key.bitcast(fx.Int32), S_hi.bitcast(fx.Int32)],
                                fx.Int32,
                            ),
                        )

        if const_expr(own_lds is not None):
            if (L > fx.Int32(TOPK)) & (tid == fx.Int32(0)):
                pub = lds_ld_v2i32(own_lds, fx.Int32(0))
                publish_row_threshold(pub_ctrl_ptr, r, pub[0], pub[1])


# ---------------------------------------------------------------------------
# Stage 3b: Pass 1 MXFP4 Indexer Sweep (v8: 100%-Wave-Util BM=3 for next_n=6 &
#           BM=2 for next_n=4 + 3-Bank x 4-Page Ring + Heterogeneous-ISL Balanced!)
# ---------------------------------------------------------------------------
@traced
def _idx_pass1_bm_body(
    lds_base,
    q_payload_ptr,
    q_scales_ptr,
    weights_ptr,
    idx_cache_ptr,
    idx_bt_ptr,
    seq_lens_ptr,
    cand_buf_ptr,
    tie_buf_ptr,
    idx_tab_ptr,
    stride_idx_blk,
    stride_bt,
    max_blocks,
    num_blocks,
    req_b,
    n_pages,
    split_s,
    G_b,
    n_chunks,
    wave,
    lane,
    *,
    BM_ROWS: int,
    HAS_VALS: bool = False,
):
    """100%-wave-utilized BM=2 (next_n=4) / BM=3 (next_n=6) / BM=4 (next_n=8) Pass-1 sweep:
    All 8 waves score all 4 pages in each bank simultaneously (wave>>1 = page, wave&1 = row-group),
    reusing every 16-key K LDS load across BM_ROWS back-to-back FP4 WMMAs!
    Strided 4-page chunk assignment spreads recency tails uniformly across all G_b CTAs!"""
    SLOT_STRIDE = 5440
    PAGES_PER_BANK = 4
    BANK_BYTES = PAGES_PER_BANK * SLOT_STRIDE
    CAND_CAP = 96 if BM_ROWS == 4 else (128 if BM_ROWS == 3 else 256)
    TIE_CAP = 48 if BM_ROWS == 4 else (64 if BM_ROWS == 3 else 128)
    CAND_LDS_BASE = lds_base + fx.Int32(65536)
    TIE_LDS_BASE = lds_base + fx.Int32(90112 if BM_ROWS == 4 else 98304)

    wave_p = wave >> fx.Int32(1)  # 0..3 -> page in 4-page bank
    sub_g = wave & fx.Int32(1)  # 0..1 -> row group
    is_prod = wave == fx.Int32(0)
    lane16 = lane % fx.Int32(16)
    half = lane // fx.Int32(16)
    is_half0 = half == fx.Int32(0)

    sl_rs = rsrc(seq_lens_ptr)
    tab_rs = rsrc(idx_tab_ptr)
    cand_rs = rsrc(cand_buf_ptr)
    tie_rs = rsrc(tie_buf_ptr)
    bt_rs = rsrc(idx_bt_ptr)

    r_base = req_b * fx.Int32(BM_ROWS * 2) + sub_g * fx.Int32(BM_ROWS)

    def _row_meta(k_idx: int):
        rk = r_base + fx.Int32(k_idx)
        ctx_k = fx.Int32(bo.buffer_load(sl_rs, rk, vec_width=1, dtype=T.i32))
        act_k = ctx_k > fx.Int32(0 if HAS_VALS else TOPK)
        tb_k = rk * fx.Int32(TAB_STRIDE)
        T_k = fx.Uint32(
            bo.buffer_load(
                tab_rs,
                tb_k + fx.Int32(TAB_THRESH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        Tf_k = sort_key_to_fp32(T_k)
        Tsp_k = (T_k >= fx.Uint32(0xFF800000)) | (T_k <= fx.Uint32(0x007FFFFF))
        q_av_k, q_sa_k, ws_k = _load_q_mxfp4_for_row(
            q_payload_ptr, q_scales_ptr, weights_ptr, rk, lane
        )
        clds_k = CAND_LDS_BASE + (
            wave * fx.Int32(BM_ROWS) + fx.Int32(k_idx)
        ) * fx.Int32(CAND_CAP * 8)
        tlds_k = TIE_LDS_BASE + (wave * fx.Int32(BM_ROWS) + fx.Int32(k_idx)) * fx.Int32(
            TIE_CAP * 4
        )
        return (
            rk,
            ctx_k,
            act_k,
            tb_k,
            T_k,
            Tf_k,
            Tsp_k,
            q_av_k,
            q_sa_k,
            ws_k,
            clds_k,
            tlds_k,
        )

    m0 = _row_meta(0)
    m1 = _row_meta(1)
    m2 = _row_meta(2) if const_expr(BM_ROWS >= 3) else None
    m3 = _row_meta(3) if const_expr(BM_ROWS == 4) else None

    def flush_row(meta, n_gt, n_eq, ef_in):
        rk, _, act_k, tb_k, _, _, _, _, _, _, clds_k, tlds_k = meta
        ef = ef_in
        if act_k & (n_gt > fx.Int32(0)):
            gt_addr = fx.Int64(idx_tab_ptr) + fx.Int64(
                tb_k + fx.Int32(TAB_GT_TOT)
            ) * fx.Int64(4)
            dst = fx.Int32(0)
            if lane == fx.Int32(0):
                dst = fx.Int32(
                    fx.atomic_add(gptr_i32(gt_addr), n_gt, syncscope="agent")
                )
            dst = fx.Int32(rocdl.readfirstlane(T.i32, dst.ir_value()))
            if dst + n_gt > fx.Int32(NSL):
                if lane == fx.Int32(0):
                    bo.buffer_store(
                        fx.Int32(1),
                        tab_rs,
                        tb_k + fx.Int32(TAB_OVF),
                        cache_modifier=CPOL_DEV,
                    )
            if dst < fx.Int32(NSL):
                lim = fx.Int32(NSL) - dst
                n_wr = (n_gt < lim).select(n_gt, lim)
                row_dw = fx.Int64(rk) * fx.Int64(NSL)
                u = lane
                while u < n_wr:
                    ent = lds_ld_v2i32(clds_k, u * fx.Int32(8))
                    bo.buffer_store(
                        ent,
                        cand_rs,
                        fx.Int32(row_dw + fx.Int64(dst + u)) * fx.Int32(2),
                        cache_modifier=CPOL_DEV,
                    )
                    u = u + fx.Int32(WAVE)
        if act_k & (n_eq > fx.Int32(0)) & (ef == fx.Int32(0)):
            eq_addr = fx.Int64(idx_tab_ptr) + fx.Int64(
                tb_k + fx.Int32(TAB_EQ_TOT)
            ) * fx.Int64(4)
            dst = fx.Int32(0)
            if lane == fx.Int32(0):
                dst = fx.Int32(
                    fx.atomic_add(gptr_i32(eq_addr), n_eq, syncscope="agent")
                )
            dst = fx.Int32(rocdl.readfirstlane(T.i32, dst.ir_value()))
            if dst < fx.Int32(TOPK):
                lim = fx.Int32(TOPK) - dst
                n_wr = (n_eq < lim).select(n_eq, lim)
                u = lane
                while u < n_wr:
                    ti = lds_ld_i32(tlds_k, u * fx.Int32(4))
                    bo.buffer_store(
                        ti,
                        tie_rs,
                        rk * fx.Int32(TOPK) + dst + u,
                        cache_modifier=CPOL_DEV,
                    )
                    u = u + fx.Int32(WAVE)
            if dst + n_eq >= fx.Int32(TOPK):
                ef = fx.Int32(1)
        return ef

    def filter_one(meta, sc, kidx, cg, ce, ef):
        _, ctx_k, act_k, _, T_k, Tf_k, Tsp_k, _, _, _, clds_k, tlds_k = meta
        v_lane = act_k & is_half0 & (kidx < ctx_k)
        g_fast = v_lane & (Tsp_k | ~(sc < Tf_k))
        m_c = fx.Uint32(rocdl.ballot(T.i32, fx.Boolean(g_fast).ir_value()))
        if m_c != fx.Uint32(0):
            kx = fp32_to_sort_key(sc)
            is_gt = v_lane & (kx > T_k)
            rk_gt, c_gt = wave_ballot_scan(is_gt)
            if is_gt:
                lds_st_v2i32(
                    clds_k,
                    (cg + rk_gt) * fx.Int32(8),
                    Vec.from_elements([kx.bitcast(fx.Int32), kidx], fx.Int32),
                )
            cg = cg + c_gt
            if ef == fx.Int32(0):
                is_eq = v_lane & (kx == T_k)
                rk_eq, c_eq = wave_ballot_scan(is_eq)
                if is_eq:
                    lds_st_i32(tlds_k, (ce + rk_eq) * fx.Int32(4), kidx)
                ce = ce + c_eq
        return cg, ce

    def maybe_flush(meta, cg, ce, ef):
        if cg > fx.Int32(CAND_CAP - 32):
            ef = flush_row(meta, cg, fx.Int32(0), ef)
            cg = fx.Int32(0)
        if ce > fx.Int32(TIE_CAP - 32):
            ef = flush_row(meta, fx.Int32(0), ce, ef)
            ce = fx.Int32(0)
        return cg, ce, ef

    # Strided 4-page block prefetch: 32 lanes = 8 consecutive strided 4-page blocks!
    lane_blk = lane >> fx.Int32(2)
    lane_off = lane & fx.Int32(3)
    id_cur = fx.Int32(0)
    id_nxt = fx.Int32(0)
    if is_prod:
        p0_l = (split_s + lane_blk * G_b) * fx.Int32(4) + lane_off
        p0_c = (p0_l < max_blocks).select(p0_l, max_blocks - fx.Int32(1))
        r0 = fx.Int32(
            bo.buffer_load(bt_rs, req_b * stride_bt + p0_c, vec_width=1, dtype=T.i32)
        )
        id_cur = (r0 < fx.Int32(0)).select(
            fx.Int32(0), (r0 < num_blocks).select(r0, num_blocks - fx.Int32(1))
        )
        p1_l = (split_s + (fx.Int32(8) + lane_blk) * G_b) * fx.Int32(4) + lane_off
        p1_c = (p1_l < max_blocks).select(p1_l, max_blocks - fx.Int32(1))
        r1 = fx.Int32(
            bo.buffer_load(bt_rs, req_b * stride_bt + p1_c, vec_width=1, dtype=T.i32)
        )
        id_nxt = (r1 < fx.Int32(0)).select(
            fx.Int32(0), (r1 < num_blocks).select(r1, num_blocks - fx.Int32(1))
        )

    def issue_bank(bank_idx, chunk_idx, p_vec):
        if is_prod:
            bank_addr = lds_base + bank_idx * fx.Int32(BANK_BYTES)
            base_lane = (chunk_idx & fx.Int32(7)) * fx.Int32(4)
            for p in range_constexpr(4):
                phys = fx.Int32(
                    rocdl.readlane(
                        T.i32, p_vec.ir_value(), (base_lane + fx.Int32(p)).ir_value()
                    )
                )
                _issue_idx_page_1tdm(
                    idx_cache_ptr,
                    stride_idx_blk,
                    phys,
                    bank_addr + fx.Int32(p * SLOT_STRIDE),
                )

    issue_bank(fx.Int32(0), fx.Int32(0), id_cur)
    if n_chunks > fx.Int32(1):
        issue_bank(fx.Int32(1), fx.Int32(1), id_cur)

    cg0, ce0, ef0 = fx.Int32(0), fx.Int32(0), fx.Int32(0)
    cg1, ce1, ef1 = fx.Int32(0), fx.Int32(0), fx.Int32(0)
    cg2, ce2, ef2 = fx.Int32(0), fx.Int32(0), fx.Int32(0)
    cg3, ce3, ef3 = fx.Int32(0), fx.Int32(0), fx.Int32(0)
    zero16 = Vec.filled(16, 0.0, fx.Float32)

    c = fx.Int32(0)
    while c < n_chunks:
        if c + fx.Int32(1) < n_chunks:
            if is_prod:
                tdm_ops.tensor_wait(4)
        else:
            if is_prod:
                tdm_ops.tensor_wait(0)
        raw_barrier()

        nxt_c = c + fx.Int32(2)
        if nxt_c < n_chunks:
            if (nxt_c & fx.Int32(7)) == fx.Int32(0):
                if is_prod:
                    id_cur = id_nxt
                    p_next_l = (
                        split_s + (nxt_c + fx.Int32(8) + lane_blk) * G_b
                    ) * fx.Int32(4) + lane_off
                    p_next_c = (p_next_l < max_blocks).select(
                        p_next_l, max_blocks - fx.Int32(1)
                    )
                    rn = fx.Int32(
                        bo.buffer_load(
                            bt_rs,
                            req_b * stride_bt + p_next_c,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    id_nxt = (rn < fx.Int32(0)).select(
                        fx.Int32(0),
                        (rn < num_blocks).select(rn, num_blocks - fx.Int32(1)),
                    )
            issue_bank(nxt_c % fx.Int32(3), nxt_c, id_cur)

        log_pg = (split_s + c * G_b) * fx.Int32(4) + wave_p
        if log_pg < n_pages:
            slot_addr = (
                lds_base
                + (c % fx.Int32(3)) * fx.Int32(BANK_BYTES)
                + wave_p * fx.Int32(SLOT_STRIDE)
            )
            kbase = log_pg * fx.Int32(IDX_PAGE)
            # Software-pipelined 4-subtile loop: loads 16 keys ONCE -> overlaps WMMA across BM_ROWS!
            sn = fx.Int32(0)
            while sn < fx.Int32(4):
                tok = (sn << fx.Int32(4)) + lane16
                off_k = tok * fx.Int32(80) + half * fx.Int32(16)
                ka = lds_ld_v4i32(slot_addr, off_k)
                kb = lds_ld_v4i32(slot_addr, off_k + fx.Int32(32))
                kv = ka.shuffle(kb, list(range(8)))
                sb = lds_ld_i32(
                    slot_addr, fx.Int32(5120) + sn * fx.Int32(80) + lane16 * fx.Int32(4)
                )
                kidx = kbase + tok

                r0 = Vec(
                    rocdl.wmma_scale_f32_32x16x128_f4(
                        T.vec(16, T.f32),
                        m0[7].ir_value(),
                        kv.ir_value(),
                        zero16.ir_value(),
                        m0[8].ir_value(),
                        sb.ir_value(),
                    )
                )
                r1 = Vec(
                    rocdl.wmma_scale_f32_32x16x128_f4(
                        T.vec(16, T.f32),
                        m1[7].ir_value(),
                        kv.ir_value(),
                        zero16.ir_value(),
                        m1[8].ir_value(),
                        sb.ir_value(),
                    )
                )
                rocdl.sched_barrier(0)
                sc0 = _relu_fma_16(r0, m0[9])
                cg0, ce0 = filter_one(m0, sc0, kidx, cg0, ce0, ef0)

                if const_expr(BM_ROWS == 4):
                    r2 = Vec(
                        rocdl.wmma_scale_f32_32x16x128_f4(
                            T.vec(16, T.f32),
                            m2[7].ir_value(),
                            kv.ir_value(),
                            zero16.ir_value(),
                            m2[8].ir_value(),
                            sb.ir_value(),
                        )
                    )
                    r3 = Vec(
                        rocdl.wmma_scale_f32_32x16x128_f4(
                            T.vec(16, T.f32),
                            m3[7].ir_value(),
                            kv.ir_value(),
                            zero16.ir_value(),
                            m3[8].ir_value(),
                            sb.ir_value(),
                        )
                    )
                    rocdl.sched_barrier(0)
                    sc1 = _relu_fma_16(r1, m1[9])
                    cg1, ce1 = filter_one(m1, sc1, kidx, cg1, ce1, ef1)
                    sc2 = _relu_fma_16(r2, m2[9])
                    cg2, ce2 = filter_one(m2, sc2, kidx, cg2, ce2, ef2)
                    sc3 = _relu_fma_16(r3, m3[9])
                    cg3, ce3 = filter_one(m3, sc3, kidx, cg3, ce3, ef3)
                elif const_expr(BM_ROWS == 3):
                    r2 = Vec(
                        rocdl.wmma_scale_f32_32x16x128_f4(
                            T.vec(16, T.f32),
                            m2[7].ir_value(),
                            kv.ir_value(),
                            zero16.ir_value(),
                            m2[8].ir_value(),
                            sb.ir_value(),
                        )
                    )
                    rocdl.sched_barrier(0)
                    sc1 = _relu_fma_16(r1, m1[9])
                    cg1, ce1 = filter_one(m1, sc1, kidx, cg1, ce1, ef1)
                    sc2 = _relu_fma_16(r2, m2[9])
                    cg2, ce2 = filter_one(m2, sc2, kidx, cg2, ce2, ef2)
                else:
                    sc1 = _relu_fma_16(r1, m1[9])
                    cg1, ce1 = filter_one(m1, sc1, kidx, cg1, ce1, ef1)

                sn = sn + fx.Int32(1)

            cg0, ce0, ef0 = maybe_flush(m0, cg0, ce0, ef0)
            cg1, ce1, ef1 = maybe_flush(m1, cg1, ce1, ef1)
            if const_expr(BM_ROWS >= 3):
                cg2, ce2, ef2 = maybe_flush(m2, cg2, ce2, ef2)
            if const_expr(BM_ROWS == 4):
                cg3, ce3, ef3 = maybe_flush(m3, cg3, ce3, ef3)
        c = c + fx.Int32(1)

    ef0 = flush_row(m0, cg0, ce0, ef0)
    ef1 = flush_row(m1, cg1, ce1, ef1)
    if const_expr(BM_ROWS >= 3):
        ef2 = flush_row(m2, cg2, ce2, ef2)
    if const_expr(BM_ROWS == 4):
        ef3 = flush_row(m3, cg3, ce3, ef3)


@traced
def _idx_pass1_bm1_body(
    lds_base,
    q_payload_ptr,
    q_scales_ptr,
    weights_ptr,
    idx_cache_ptr,
    idx_bt_ptr,
    seq_lens_ptr,
    cand_buf_ptr,
    tie_buf_ptr,
    idx_tab_ptr,
    stride_idx_blk,
    stride_bt,
    max_blocks,
    num_blocks,
    req_b,
    n_pages,
    split_s,
    G_b,
    n_chunks,
    next_n,
    wave,
    lane,
    *,
    HAS_VALS: bool = False,
    preloaded_ids=None,
    sample_ctrl=None,
    sample_target=None,
    sample_tid=None,
    DEFER_SAMPLE: bool = False,
):
    sl_rs = rsrc(seq_lens_ptr)
    SLOT_STRIDE = 5440
    PAGES_PER_BANK = 4
    BANK_BYTES = PAGES_PER_BANK * SLOT_STRIDE
    LDS_CAND_CAP = 384
    LDS_TIE_CAP = 384
    CAND_LDS_BASE = lds_base + fx.Int32(65536)
    TIE_LDS_BASE = lds_base + fx.Int32(90112)
    my_cand_lds = CAND_LDS_BASE + wave * fx.Int32(LDS_CAND_CAP * 8)
    my_tie_lds = TIE_LDS_BASE + wave * fx.Int32(LDS_TIE_CAP * 4)

    dual_wg = next_n <= fx.Int32(4)
    prod_wave = ((next_n > fx.Int32(4)) & (next_n < fx.Int32(8))).select(
        fx.Int32(7), fx.Int32(0)
    )
    is_prod = wave == prod_wave
    wg = dual_wg.select(wave // fx.Int32(4), fx.Int32(0))
    my_j_raw = dual_wg.select(wave % fx.Int32(4), wave)
    my_live = my_j_raw < next_n
    my_j = my_live.select(my_j_raw, fx.Int32(0))
    my_r = req_b * next_n + my_j
    my_ctx = fx.Int32(bo.buffer_load(sl_rs, my_r, vec_width=1, dtype=T.i32))
    my_active = my_live & (my_ctx > fx.Int32(0 if HAS_VALS else TOPK))

    tab_rs = rsrc(idx_tab_ptr)
    tab_base = my_r * fx.Int32(TAB_STRIDE)
    cand_rs = rsrc(cand_buf_ptr)
    tie_rs = rsrc(tie_buf_ptr)
    cand_row_base = fx.Int64(my_r) * fx.Int64(NSL)
    tie_row_base = my_r * fx.Int32(TOPK)
    tab_gt_addr = fx.Int64(idx_tab_ptr) + fx.Int64(
        tab_base + fx.Int32(TAB_GT_TOT)
    ) * fx.Int64(4)
    tab_eq_addr = fx.Int64(idx_tab_ptr) + fx.Int64(
        tab_base + fx.Int32(TAB_EQ_TOT)
    ) * fx.Int64(4)

    def flush_gt(n_gt):
        if my_active & (n_gt > fx.Int32(0)):
            dst = fx.Int32(0)
            if lane == fx.Int32(0):
                dst = fx.Int32(
                    fx.atomic_add(gptr_i32(tab_gt_addr), n_gt, syncscope="agent")
                )
            dst = fx.Int32(rocdl.readfirstlane(T.i32, dst.ir_value()))
            if dst + n_gt > fx.Int32(NSL):
                if lane == fx.Int32(0):
                    bo.buffer_store(
                        fx.Int32(1),
                        tab_rs,
                        tab_base + fx.Int32(TAB_OVF),
                        cache_modifier=CPOL_DEV,
                    )
            if dst < fx.Int32(NSL):
                lim = fx.Int32(NSL) - dst
                n_wr = (n_gt < lim).select(n_gt, lim)
                u = lane
                while u < n_wr:
                    ent = lds_ld_v2i32(my_cand_lds, u * fx.Int32(8))
                    bo.buffer_store(
                        ent,
                        cand_rs,
                        fx.Int32(cand_row_base + fx.Int64(dst + u)) * fx.Int32(2),
                        cache_modifier=CPOL_DEV,
                    )
                    u = u + fx.Int32(WAVE)

    def flush_eq(n_eq, eq_full_in):
        ef = eq_full_in
        if my_active & (n_eq > fx.Int32(0)) & (ef == fx.Int32(0)):
            dst = fx.Int32(0)
            if lane == fx.Int32(0):
                dst = fx.Int32(
                    fx.atomic_add(gptr_i32(tab_eq_addr), n_eq, syncscope="agent")
                )
            dst = fx.Int32(rocdl.readfirstlane(T.i32, dst.ir_value()))
            if dst < fx.Int32(TOPK):
                lim = fx.Int32(TOPK) - dst
                n_wr = (n_eq < lim).select(n_eq, lim)
                u = lane
                while u < n_wr:
                    ti = lds_ld_i32(my_tie_lds, u * fx.Int32(4))
                    bo.buffer_store(
                        ti, tie_rs, tie_row_base + dst + u, cache_modifier=CPOL_DEV
                    )
                    u = u + fx.Int32(WAVE)
            if dst + n_eq >= fx.Int32(TOPK):
                ef = fx.Int32(1)
        return ef

    cur_gt = fx.Int32(0)
    cur_eq = fx.Int32(0)
    eq_full = fx.Int32(0)

    q_av, q_sa, ws = _load_q_mxfp4_for_row(
        q_payload_ptr,
        q_scales_ptr,
        weights_ptr,
        my_r,
        lane,
        FROM_PREV_LAUNCH=DEFER_SAMPLE,
    )
    bt_rs = rsrc(idx_bt_ptr)
    lane16 = lane % fx.Int32(16)
    half = lane // fx.Int32(16)
    half0 = half == fx.Int32(0)

    lane_blk = lane >> fx.Int32(2)
    lane_off = lane & fx.Int32(3)
    id_cur = fx.Int32(0)
    id_nxt = fx.Int32(0)
    if is_prod:
        if const_expr(preloaded_ids is not None):
            id_cur = preloaded_ids
        else:
            p0_l = (
                (split_s + lane * G_b)
                if DEFER_SAMPLE
                else (split_s + lane_blk * G_b) * fx.Int32(4) + lane_off
            )
            p0_c = (p0_l < max_blocks).select(p0_l, max_blocks - fx.Int32(1))
            r0 = fx.Int32(
                bo.buffer_load(
                    bt_rs, req_b * stride_bt + p0_c, vec_width=1, dtype=T.i32
                )
            )
            id_cur = (r0 < fx.Int32(0)).select(
                fx.Int32(0), (r0 < num_blocks).select(r0, num_blocks - fx.Int32(1))
            )
        p1_l = (
            (split_s + (lane + fx.Int32(32)) * G_b)
            if DEFER_SAMPLE
            else (split_s + (fx.Int32(8) + lane_blk) * G_b) * fx.Int32(4) + lane_off
        )
        p1_c = (p1_l < max_blocks).select(p1_l, max_blocks - fx.Int32(1))
        r1 = fx.Int32(
            bo.buffer_load(bt_rs, req_b * stride_bt + p1_c, vec_width=1, dtype=T.i32)
        )
        id_nxt = (r1 < fx.Int32(0)).select(
            fx.Int32(0), (r1 < num_blocks).select(r1, num_blocks - fx.Int32(1))
        )

    # Q, weights and block-table entries are produced before L1b.
    # Only the threshold depends on this launch's sampler.
    if const_expr(DEFER_SAMPLE):
        wait_grid_counter(sample_ctrl, 3, sample_target, sample_tid)
        probe(9)
    my_T = fx.Uint32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_THRESH),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    T_f32 = sort_key_to_fp32(my_T)
    T_special = (my_T >= fx.Uint32(0xFF800000)) | (my_T <= fx.Uint32(0x007FFFFF))

    def issue_bank(bank_idx, chunk_idx, p_vec):
        if is_prod:
            bank_addr = lds_base + bank_idx * fx.Int32(BANK_BYTES)
            base_lane = (chunk_idx & fx.Int32(7)) * fx.Int32(4)
            for p in range_constexpr(4):
                phys = fx.Int32(
                    rocdl.readlane(
                        T.i32, p_vec.ir_value(), (base_lane + fx.Int32(p)).ir_value()
                    )
                )
                _issue_idx_page_1tdm(
                    idx_cache_ptr,
                    stride_idx_blk,
                    phys,
                    bank_addr + fx.Int32(p * SLOT_STRIDE),
                )

    def filter_chunk_lds(sc, kidx, cg, ce, ef):
        v_lane = kidx < my_ctx
        g_fast = v_lane & (T_special | ~(sc < T_f32))
        m_c = fx.Uint32(rocdl.ballot(T.i32, fx.Boolean(g_fast).ir_value()))
        if m_c != fx.Uint32(0):
            kx = fp32_to_sort_key(sc)
            is_gt = v_lane & (kx > my_T)
            rk_gt, c_gt = wave_ballot_scan(is_gt)
            if is_gt:
                lds_st_v2i32(
                    my_cand_lds,
                    (cg + rk_gt) * fx.Int32(8),
                    Vec.from_elements([kx.bitcast(fx.Int32), kidx], fx.Int32),
                )
            cg = cg + c_gt
            if ef == fx.Int32(0):
                is_eq = v_lane & (kx == my_T)
                rk_eq, c_eq = wave_ballot_scan(is_eq)
                if is_eq:
                    lds_st_i32(my_tie_lds, (ce + rk_eq) * fx.Int32(4), kidx)
                ce = ce + c_eq
        return cg, ce

    if const_expr(preloaded_ids is None):
        issue_bank(fx.Int32(0), fx.Int32(0), id_cur)
        if n_chunks > fx.Int32(1):
            issue_bank(fx.Int32(1), fx.Int32(1), id_cur)

    p_beg = dual_wg.select(wg * fx.Int32(2), fx.Int32(0))
    p_lim_base = dual_wg.select(wg * fx.Int32(2) + fx.Int32(2), fx.Int32(4))

    c = fx.Int32(0)
    while c < n_chunks:
        if c + fx.Int32(1) < n_chunks:
            if is_prod:
                tdm_ops.tensor_wait(4)
        else:
            if is_prod:
                tdm_ops.tensor_wait(0)
        raw_barrier()

        nxt_c = c + fx.Int32(2)
        if nxt_c < n_chunks:
            if (nxt_c & fx.Int32(7)) == fx.Int32(0):
                if is_prod:
                    id_cur = id_nxt
                    p_next_l = (
                        (split_s + ((nxt_c + fx.Int32(8)) * fx.Int32(4) + lane) * G_b)
                        if DEFER_SAMPLE
                        else (split_s + (nxt_c + fx.Int32(8) + lane_blk) * G_b)
                        * fx.Int32(4)
                        + lane_off
                    )
                    p_next_c = (p_next_l < max_blocks).select(
                        p_next_l, max_blocks - fx.Int32(1)
                    )
                    rn = fx.Int32(
                        bo.buffer_load(
                            bt_rs,
                            req_b * stride_bt + p_next_c,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    id_nxt = (rn < fx.Int32(0)).select(
                        fx.Int32(0),
                        (rn < num_blocks).select(rn, num_blocks - fx.Int32(1)),
                    )
            issue_bank(nxt_c % fx.Int32(3), nxt_c, id_cur)

        if my_active:
            bank_addr = lds_base + (c % fx.Int32(3)) * fx.Int32(BANK_BYTES)
            base_pg = (
                (split_s + c * fx.Int32(4) * G_b)
                if DEFER_SAMPLE
                else (split_s + c * G_b) * fx.Int32(4)
            )
            rem_c = n_pages - base_pg
            pg_stride = G_b if DEFER_SAMPLE else fx.Int32(1)
            p = p_beg
            while (p < p_lim_base) & (p * pg_stride < rem_c):
                slot_addr = bank_addr + p * fx.Int32(SLOT_STRIDE)
                sc0, sc1, sc2, sc3 = _score_64_keys_mxfp4_pipe(
                    slot_addr, q_av, q_sa, ws, lane16, half
                )
                kbase = (base_pg + p * pg_stride) * fx.Int32(IDX_PAGE)
                # The final xor16 adds duplicate each score in both wave halves.
                # Merge adjacent groups of 16 and compact one full wave at a time.
                sc01 = half0.select(sc0, sc1)
                sc23 = half0.select(sc2, sc3)
                cur_gt, cur_eq = filter_chunk_lds(
                    sc01, kbase + lane, cur_gt, cur_eq, eq_full
                )
                cur_gt, cur_eq = filter_chunk_lds(
                    sc23, kbase + lane + fx.Int32(32), cur_gt, cur_eq, eq_full
                )
                if cur_gt > fx.Int32(LDS_CAND_CAP - 64):
                    flush_gt(cur_gt)
                    cur_gt = fx.Int32(0)
                if cur_eq > fx.Int32(LDS_TIE_CAP - 64):
                    eq_full = flush_eq(cur_eq, eq_full)
                    cur_eq = fx.Int32(0)
                p = p + fx.Int32(1)
        c = c + fx.Int32(1)

    probe(10)
    flush_gt(cur_gt)
    eq_full = flush_eq(cur_eq, eq_full)


@traced
def stage_early_sweep(
    lds_base,
    q_nope_ptr,
    q_pe_ptr,
    w_uk_t_ptr,
    q_out_ptr,
    q_payload_ptr,
    q_scales_ptr,
    weights_ptr,
    idx_cache_ptr,
    idx_bt_ptr,
    seq_lens_ptr,
    cand_buf_ptr,
    tie_buf_ptr,
    idx_tab_ptr,
    topk_out_ptr,
    ctrl_ptr,
    mail_ptr,
    stride_idx_blk,
    stride_bt,
    max_blocks,
    num_blocks,
    m_rows,
    batch_size,
    next_n,
    bid,
    tid,
    wave,
    lane,
    *,
    M_PAD: int,
    GROUP_MIN_CTX: int,
    UK_FIRST: int = 64,
    smp_ptr=None,
):
    """Sampler (CTAs 0..M-1), W_UK (CTAs 64..255) and the BM1 page sweep, overlapped.

    The other CTAs load their first 16 pages at kernel entry and score them into LDS before the
    threshold exists. Page scores and the candidate set are those of `_idx_pass1_bm1_body`; only the
    time of the work and the CTA that scores a page change. Returns (epoch, any_long).

    LDS: page banks [0, 65280), candidates [65280, 89856), ties [89856, 102144),
    scores [102144, 159488) = 8 waves x 28 pages x 64 keys fp32, thresholds [162000, 162064), own threshold [162064, 162072).
    W_UK uses the score range, which is free until its CTA starts scoring."""
    from . import pairs, sweep  # they import this module
    from . import common as _cm

    CUT = _cm.CUT

    SLOT_STRIDE = 5440
    BANK_BYTES = 4 * SLOT_STRIDE
    PRELOAD = (
        PRELOAD_BANKS and UK_FIRST >= 256
    )  # no W_UK tile on the workgroups that sweep: their LDS holds a whole round
    N_BANKS = 7 if PRELOAD else 3
    SC_CHUNKS = 7
    LDS_CAND_CAP = 384
    LDS_TIE_CAP = 384
    TIE_OFF = 3 * BANK_BYTES + 8 * LDS_CAND_CAP * 8
    SC_OFF = TIE_OFF + 8 * LDS_TIE_CAP * 4
    THR_OFF = OWN_LDS - 64
    assert SC_OFF + 8 * SC_CHUNKS * 1024 <= THR_OFF
    if const_expr(PRELOAD):
        # Bank k starts at BANK0 + k * BANK_BYTES. The scores of chunk k go to k * BANK_BYTES, the end of bank k - 1, which every
        # wave has read by then. Candidates and ties of two waves fit between the scores of two chunks.
        BANK0, SC_STEP = 8 * 1024, BANK_BYTES
        assert (
            BANK0 + N_BANKS * BANK_BYTES <= THR_OFF
            and BANK0 + 2 * (8 * LDS_CAND_CAP + 4 * LDS_TIE_CAP) <= BANK_BYTES
        )
        my_cand_lds = (
            lds_base
            + fx.Int32(BANK0)
            + (wave >> fx.Int32(1)) * fx.Int32(BANK_BYTES)
            + (wave & fx.Int32(1)) * fx.Int32(8 * LDS_CAND_CAP + 4 * LDS_TIE_CAP)
        )
        my_tie_lds = my_cand_lds + fx.Int32(8 * LDS_CAND_CAP)
        my_sc = lds_base + wave * fx.Int32(1024)
    else:
        BANK0, SC_STEP = 0, 1024
        my_cand_lds = (
            lds_base + fx.Int32(3 * BANK_BYTES) + wave * fx.Int32(LDS_CAND_CAP * 8)
        )
        my_tie_lds = lds_base + fx.Int32(TIE_OFF) + wave * fx.Int32(LDS_TIE_CAP * 4)
        my_sc = lds_base + fx.Int32(SC_OFF) + wave * fx.Int32(SC_CHUNKS * 1024)
    thr_lds = lds_base + fx.Int32(THR_OFF)

    def sc_at(i):
        """Offset of score block i (32 scores, two blocks per page) of this wave."""
        if const_expr(SC_STEP == 1024):
            return i * 128 if isinstance(i, int) else i * fx.Int32(128)
        return (
            (i >> 3) * SC_STEP + (i & 7) * 128
            if isinstance(i, int)
            else i * fx.Int32(128) + (i >> fx.Int32(3)) * fx.Int32(SC_STEP - 1024)
        )

    # Epoch, request plan and row lengths in one round trip (M <= 16 rows fit one wave).
    ctrl_rs = rsrc(ctrl_ptr)
    in_b = lane < batch_size
    lane_b = in_b.select(lane, fx.Int32(0))
    lane_r = (lane < m_rows).select(lane, fx.Int32(0))
    st_v = fx.Int32(
        bo.buffer_load(
            ctrl_rs,
            fx.Int32(CTRL_PLAN_START) + lane_b,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=PLAN_CPOL,
        )
    )
    cnt_v = fx.Int32(
        bo.buffer_load(
            ctrl_rs,
            fx.Int32(CTRL_PLAN_CNT) + lane_b,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=PLAN_CPOL,
        )
    )
    gen_v = fx.Int32(
        bo.buffer_load(
            ctrl_rs,
            fx.Int32(CTRL_EPOCH),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=PLAN_CPOL,
        )
    )
    any_v = fx.Int32(
        bo.buffer_load(
            ctrl_rs,
            fx.Int32(CTRL_ANY_LONG),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=PLAN_CPOL,
        )
    )
    sl_v = fx.Int32(
        bo.buffer_load(rsrc(seq_lens_ptr), lane_r, vec_width=1, dtype=T.i32)
    )
    id_first = fx.Int32(0)
    if const_expr(PRELOAD):
        # One request: its plan is known (all workgroups below 256, last one first), so the page ids come with the lengths.
        if (
            (wave >= fx.Int32(4))
            & (batch_size == fx.Int32(1))
            & (bid >= m_rows)
            & (bid < fx.Int32(256))
        ):
            lg0 = fx.Int32(255) - bid + lane * (fx.Int32(256) - m_rows)
            id_first = fx.Int32(
                bo.buffer_load(
                    rsrc(idx_bt_ptr),
                    fx.min(lg0, max_blocks - fx.Int32(1)),
                    vec_width=1,
                    dtype=T.i32,
                )
            )
    if const_expr(smp_ptr is not None and bool(CUT & 1)):
        if bid < m_rows:
            stage_sample_thresh(
                lds_base,
                q_payload_ptr,
                q_scales_ptr,
                weights_ptr,
                idx_cache_ptr,
                idx_bt_ptr,
                seq_lens_ptr,
                idx_tab_ptr,
                topk_out_ptr,
                stride_idx_blk,
                stride_bt,
                max_blocks,
                num_blocks,
                m_rows,
                next_n,
                bid,
                tid,
                wave,
                lane,
                GROUP_MIN_CTX=GROUP_MIN_CTX,
                pub_ctrl_ptr=ctrl_ptr,
                own_lds=lds_base + fx.Int32(OWN_LDS),
                row_len=fx.Int32(rocdl.readlane(T.i32, sl_v.ir_value(), bid.ir_value()))
                if const_expr(ROW_LEN)
                else None,
                FROM_PREV_LAUNCH=True,
                smp_ptr=smp_ptr,
                lens=sl_v,
            )
            # Another wave may still be reading the sample pages.
            raw_barrier()
            prefetch_code_range("pairs", wave)  # `pairs.select_row`
    gen = uni(gen_v)
    any_long = uni(any_v)

    hit = in_b & (cnt_v > fx.Int32(0)) & (bid >= st_v) & (bid < st_v + cnt_v)
    hit_m = fx.Uint32(rocdl.ballot(T.i32, fx.Boolean(hit).ir_value()))
    has_req = hit_m != fx.Uint32(0)
    req_b = has_req.select(fx.Int32(fmath.cttz(hit_m)), fx.Int32(0))
    cta0 = fx.Int32(rocdl.readlane(T.i32, st_v.ir_value(), req_b.ir_value()))
    end_b = cta0 + fx.Int32(rocdl.readlane(T.i32, cnt_v.ir_value(), req_b.ir_value()))
    row0 = req_b * next_n

    # Rows 0..M-1 are sampled by CTAs 0..M-1. Give their pages to the request's other CTAs, unless the
    # whole range is samplers (a very short request next to a long one).
    first_w = ((cta0 < m_rows) & (end_b > m_rows)).select(m_rows, cta0)
    G_b = end_b - first_w
    split_s = (
        (bid - first_w) if const_expr(EARLY_FORWARD) else (end_b - fx.Int32(1) - bid)
    )
    n_pages = fx.Int32(0)
    n_chunks = fx.Int32(0)
    if has_req & (bid >= first_w):
        in_req = (lane >= row0) & (lane < row0 + next_n)
        max_ctx = wave_max_u32(fx.Uint32(in_req.select(sl_v, fx.Int32(0)))).bitcast(
            fx.Int32
        )
        n_pages = uni((max_ctx + fx.Int32(IDX_PAGE - 1)) >> fx.Int32(6))
        if split_s < n_pages:
            n_chunks = (n_pages - fx.Int32(1) - split_s) // (
                G_b * fx.Int32(4)
            ) + fx.Int32(1)
    has_work = n_chunks > fx.Int32(0) if CUT & 2 else fx.Int32(0) != fx.Int32(0)
    probe(14)

    if const_expr(smp_ptr is None):
        if bid < m_rows:
            stage_sample_thresh(
                lds_base,
                q_payload_ptr,
                q_scales_ptr,
                weights_ptr,
                idx_cache_ptr,
                idx_bt_ptr,
                seq_lens_ptr,
                idx_tab_ptr,
                topk_out_ptr,
                stride_idx_blk,
                stride_bt,
                max_blocks,
                num_blocks,
                m_rows,
                next_n,
                bid,
                tid,
                wave,
                lane,
                GROUP_MIN_CTX=GROUP_MIN_CTX,
                pub_ctrl_ptr=ctrl_ptr,
                own_lds=lds_base + fx.Int32(OWN_LDS),
                row_len=fx.Int32(rocdl.readlane(T.i32, sl_v.ir_value(), bid.ir_value()))
                if const_expr(ROW_LEN)
                else None,
                FROM_PREV_LAUNCH=True,
            )
            # Another wave may still be reading the sample pages.
            raw_barrier()
            prefetch_code_range("pairs", wave)  # `pairs.select_row`
    probe(1)

    dual_wg = next_n <= fx.Int32(4)
    wg = dual_wg.select(wave // fx.Int32(4), fx.Int32(0))
    my_j_raw = dual_wg.select(wave % fx.Int32(4), wave)
    my_live = my_j_raw < next_n
    my_j = my_live.select(my_j_raw, fx.Int32(0))
    my_r = row0 + my_j
    my_ctx = fx.Int32(rocdl.readlane(T.i32, sl_v.ir_value(), my_r.ir_value()))
    my_active = my_live & (my_ctx > fx.Int32(TOPK))

    # Waves 4..7 each load one page of every chunk: at most four loads in flight per wave, and none of
    # them is a W_UK load wave (0 and 1), whose waits would otherwise include the pages.
    io_wave = wave >= fx.Int32(4)
    p_io = wave & fx.Int32(3)
    bt_rs = rsrc(idx_bt_ptr)

    def page_ids(first, raw=None):
        # Page i of this split is split_s + i * G_b. Lane l holds i = first + l.
        lg = split_s + (first + lane) * G_b
        lc = (lg < max_blocks).select(lg, max_blocks - fx.Int32(1))
        if raw is None:
            raw = fx.Int32(
                bo.buffer_load(bt_rs, req_b * stride_bt + lc, vec_width=1, dtype=T.i32)
            )
        return (raw < fx.Int32(0)).select(
            fx.Int32(0), (raw < num_blocks).select(raw, num_blocks - fx.Int32(1))
        )

    def issue_page(chunk_idx, bank, ids):
        phys = fx.Int32(
            rocdl.readlane(
                T.i32,
                ids.ir_value(),
                ((chunk_idx & fx.Int32(7)) * fx.Int32(4) + p_io).ir_value(),
            )
        )
        _issue_idx_page_1tdm(
            idx_cache_ptr,
            stride_idx_blk,
            phys,
            lds_base
            + fx.Int32(BANK0)
            + bank * fx.Int32(BANK_BYTES)
            + p_io * fx.Int32(SLOT_STRIDE),
        )

    id_cur = fx.Int32(0)
    id_nxt = fx.Int32(0)
    if io_wave & has_work:
        if const_expr(PRELOAD):
            if (
                (batch_size == fx.Int32(1))
                & (split_s == fx.Int32(255) - bid)
                & (G_b == fx.Int32(256) - m_rows)
            ):
                id_cur = page_ids(fx.Int32(0), id_first)
            else:
                id_cur = page_ids(fx.Int32(0))
        else:
            id_cur = page_ids(fx.Int32(0))
            if n_chunks > fx.Int32(8):
                id_nxt = page_ids(fx.Int32(32))
    q_av, q_sa, ws = _load_q_mxfp4_for_row(
        q_payload_ptr, q_scales_ptr, weights_ptr, my_r, lane, FROM_PREV_LAUNCH=True
    )
    if const_expr(not PRELOAD):
        if io_wave & has_work:
            for b in range_constexpr(N_BANKS):
                if fx.Int32(b) < n_chunks:
                    issue_page(fx.Int32(b), fx.Int32(b), id_cur)
    probe(15)

    stage_w_uk(
        lds_base + fx.Int32(SC_OFF),
        q_nope_ptr,
        w_uk_t_ptr,
        q_out_ptr,
        m_rows,
        bid,
        wave,
        lane,
        M_PAD=M_PAD,
        WRITE_Q_FP8=True,
        WRITE_Q_PACKED_BF16=False,
        q_pe_ptr=q_pe_ptr,
        q_fp8_ptr=q_out_ptr,
        FIRST=UK_FIRST if CUT & 4 else 1 << 20,
    )
    probe(2)

    if has_work:
        tab_rs = rsrc(idx_tab_ptr)
        tab_base = my_r * fx.Int32(TAB_STRIDE)
        tie_rs = rsrc(tie_buf_ptr)
        tie_row_base = my_r * fx.Int32(TOPK)
        tab_eq_addr = fx.Int64(idx_tab_ptr) + fx.Int64(
            tab_base + fx.Int32(TAB_EQ_TOT)
        ) * fx.Int64(4)

        def flush_eq(n_eq, eq_full_in):
            ef = eq_full_in
            if my_active & (n_eq > fx.Int32(0)) & (ef == fx.Int32(0)):
                dst = fx.Int32(0)
                if lane == fx.Int32(0):
                    dst = fx.Int32(
                        fx.atomic_add(gptr_i32(tab_eq_addr), n_eq, syncscope="agent")
                    )
                dst = uni(dst) & fx.Int32((1 << ARRIVE) - 1)
                if dst < fx.Int32(TOPK):
                    lim = fx.Int32(TOPK) - dst
                    n_wr = (n_eq < lim).select(n_eq, lim)
                    u = lane
                    while u < n_wr:
                        ti = lds_ld_i32(my_tie_lds, u * fx.Int32(4))
                        bo.buffer_store(
                            ti, tie_rs, tie_row_base + dst + u, cache_modifier=CPOL_DEV
                        )
                        u = u + fx.Int32(WAVE)
                if dst + n_eq >= fx.Int32(TOPK):
                    ef = fx.Int32(1)
            return ef

        lane16 = lane % fx.Int32(16)
        half = lane // fx.Int32(16)
        half0 = half == fx.Int32(0)
        p_beg = dual_wg.select(wg * fx.Int32(2), fx.Int32(0))
        p_lim_base = dual_wg.select(wg * fx.Int32(2) + fx.Int32(2), fx.Int32(4))
        n_mine = (n_pages - fx.Int32(1) - split_s) // G_b + fx.Int32(1)
        row_need = fx.Uint32(
            rocdl.ballot(
                T.i32, fx.Boolean((lane < m_rows) & (sl_v > fx.Int32(TOPK))).ir_value()
            )
        )
        need_m = (row_need >> fx.Uint32(row0)) & (
            (fx.Uint32(1) << fx.Uint32(next_n)) - fx.Uint32(1)
        )

        # Scores of this lane inside the row: two for every whole page, then the page that the row ends in.
        n_whole = my_ctx // fx.Int32(IDX_PAGE)
        q_whole = (n_whole > split_s).select(
            (n_whole - split_s + G_b - fx.Int32(1)) // G_b, fx.Int32(0)
        )
        rest = (split_s + q_whole * G_b == n_whole).select(
            my_ctx % fx.Int32(IDX_PAGE), fx.Int32(0)
        )
        n_valid = (
            q_whole * fx.Int32(2)
            + (lane < rest).select(fx.Int32(1), fx.Int32(0))
            + (lane + fx.Int32(32) < rest).select(fx.Int32(1), fx.Int32(0))
        )

        cur_eq = fx.Int32(0)
        eq_full = fx.Int32(0)
        ties = fx.Int32(0)
        c = fx.Int32(0)
        bank = fx.Int32(0)
        thr_v = fx.Int64(0)
        # One round: score up to 28 pages into LDS, then compact the scores that pass. Only the first round can come
        # before the thresholds exist, and only a split of more than 28 pages has a second one.
        while c < n_chunks:
            c0 = c
            c_end = fx.min(c + fx.Int32(SC_CHUNKS), n_chunks)
            if const_expr(PRELOAD):
                bank = fx.Int32(0)
                if c0 > fx.Int32(0):
                    # Only above 28 pages per split. Every wave is done with the LDS of the last round, its ties are flushed.
                    raw_barrier()
                    if io_wave:
                        id_cur = page_ids(c0 * fx.Int32(4))
                if io_wave:
                    b = fx.Int32(0)
                    while b < c_end - c0:
                        issue_page(b, b, id_cur)
                        b = b + fx.Int32(1)
            while c < c_end:
                left = n_chunks - fx.Int32(1) - c
                if const_expr(PRELOAD):
                    # All transfers of the round are on their way. The barrier tells the other waves that chunk c is there.
                    if io_wave:
                        left = c_end - fx.Int32(1) - c
                        for n in range_constexpr(N_BANKS):
                            if left == fx.Int32(n):
                                tdm_ops.tensor_wait(n)
                    raw_barrier()
                    if c == fx.Int32(0):
                        probe(16)
                    if const_expr(THR_AHEAD):
                        if (
                            (wave == fx.Int32(0))
                            & (c0 == fx.Int32(0))
                            & (left == fx.Int32(0))
                        ):
                            thr_v = load_row_thresholds(
                                ctrl_ptr, row0, next_n, bid, lane
                            )
                else:
                    # The banks hold chunks c and c + 1, at c = 0 also chunk 2. The barrier proves that every wave has read
                    # chunk c - 1 (and finished W_UK), so chunk c + 2 may use its bank and the scores may use the W_UK range.
                    if io_wave:
                        if (c == fx.Int32(0)) & (left >= fx.Int32(2)):
                            tdm_ops.tensor_wait(2)
                        elif left >= fx.Int32(1):
                            tdm_ops.tensor_wait(1)
                        else:
                            tdm_ops.tensor_wait(0)
                    raw_barrier()
                    if c == fx.Int32(0):
                        probe(16)
                    nxt = c + fx.Int32(2)
                    if io_wave & (c > fx.Int32(0)) & (nxt < n_chunks):
                        if (nxt & fx.Int32(7)) == fx.Int32(0):
                            id_cur = id_nxt
                            id_nxt = page_ids((nxt + fx.Int32(8)) * fx.Int32(4))
                        issue_page(
                            nxt,
                            (bank == fx.Int32(0)).select(
                                fx.Int32(N_BANKS - 1), bank - fx.Int32(1)
                            ),
                            id_cur,
                        )
                if my_active:
                    bank_addr = lds_base + fx.Int32(BANK0) + bank * fx.Int32(BANK_BYTES)
                    sc_chunk = my_sc + (c - c0) * fx.Int32(SC_STEP) + lane * fx.Int32(4)
                    p_end = fx.min(p_lim_base, n_mine - c * fx.Int32(4))
                    p = p_beg
                    # Two pages per turn, each with its own registers: the loop copies nothing.
                    page_at = lambda k: sweep.load_page(
                        bank_addr + fx.min(k, fx.Int32(3)) * fx.Int32(SLOT_STRIDE),
                        lane16,
                        half,
                    )

                    def put_page(keys, k):
                        sc0, sc1, sc2, sc3 = sweep.score_page(keys, q_av, q_sa, ws)
                        lds_st_f32(sc_chunk, k * fx.Int32(256), half0.select(sc0, sc1))
                        lds_st_f32(
                            sc_chunk,
                            k * fx.Int32(256) + fx.Int32(128),
                            half0.select(sc2, sc3),
                        )

                    if const_expr(TURN == 5):
                        rem_c = n_mine - c * fx.Int32(4)
                        keys = sweep.load_page(
                            bank_addr + p * fx.Int32(SLOT_STRIDE), lane16, half
                        )
                        while (p < p_lim_base) & (p < rem_c):
                            p1 = fx.min(p + fx.Int32(1), fx.Int32(3))
                            keys_nxt = sweep.load_page(
                                bank_addr + p1 * fx.Int32(SLOT_STRIDE), lane16, half
                            )
                            sc0, sc1, sc2, sc3 = sweep.score_page(keys, q_av, q_sa, ws)
                            lds_st_f32(
                                sc_chunk, p * fx.Int32(256), half0.select(sc0, sc1)
                            )
                            lds_st_f32(
                                sc_chunk,
                                p * fx.Int32(256) + fx.Int32(128),
                                half0.select(sc2, sc3),
                            )
                            keys = keys_nxt
                            p = p + fx.Int32(1)
                    elif const_expr(TURN == 4):
                        lim = fx.min(p_lim_base, n_mine - c * fx.Int32(4))
                        while p < lim:
                            p1 = p + fx.Int32(1)
                            a_keys = sweep.load_page(
                                bank_addr + p * fx.Int32(SLOT_STRIDE), lane16, half
                            )
                            safe = (p1 < lim).select(p1, p)
                            b_keys = sweep.load_page(
                                bank_addr + safe * fx.Int32(SLOT_STRIDE), lane16, half
                            )
                            sc0, sc1, sc2, sc3 = sweep.score_page(
                                a_keys, q_av, q_sa, ws
                            )
                            lds_st_f32(
                                sc_chunk, p * fx.Int32(256), half0.select(sc0, sc1)
                            )
                            lds_st_f32(
                                sc_chunk,
                                p * fx.Int32(256) + fx.Int32(128),
                                half0.select(sc2, sc3),
                            )
                            if p1 < lim:
                                sd0, sd1, sd2, sd3 = sweep.score_page(
                                    b_keys, q_av, q_sa, ws
                                )
                                lds_st_f32(
                                    sc_chunk, p1 * fx.Int32(256), half0.select(sd0, sd1)
                                )
                                lds_st_f32(
                                    sc_chunk,
                                    p1 * fx.Int32(256) + fx.Int32(128),
                                    half0.select(sd2, sd3),
                                )
                            p = p + fx.Int32(2)
                    elif const_expr(TURN == 0):
                        keys = page_at(p)
                        while p < p_end:
                            nxt_keys = page_at(p + fx.Int32(1))
                            put_page(keys, p)
                            keys = nxt_keys
                            p = p + fx.Int32(1)
                    elif const_expr(TURN == 1):
                        keys_a = page_at(p)
                        while p < p_end:
                            keys_b = page_at(p + fx.Int32(1))
                            put_page(keys_a, p)
                            keys_a = page_at(p + fx.Int32(2))
                            if p + fx.Int32(1) < p_end:
                                put_page(keys_b, p + fx.Int32(1))
                            p = p + fx.Int32(2)
                    elif const_expr(TURN == 2):
                        while p < p_end:
                            keys_a = page_at(p)
                            keys_b = page_at(p + fx.Int32(1))
                            put_page(keys_a, p)
                            if p + fx.Int32(1) < p_end:
                                put_page(keys_b, p + fx.Int32(1))
                            p = p + fx.Int32(2)
                    else:
                        # Written out: 4 pages of one row, or 2 pages if two rows share the workgroup's waves.
                        keys_a = page_at(p)
                        keys_b = page_at(p + fx.Int32(1))
                        put_page(keys_a, p)
                        if p + fx.Int32(2) < p_end:
                            keys_a = page_at(p + fx.Int32(2))
                            put_page(keys_b, p + fx.Int32(1))
                            keys_b = page_at(p + fx.Int32(3))
                            put_page(keys_a, p + fx.Int32(2))
                            if p + fx.Int32(3) < p_end:
                                put_page(keys_b, p + fx.Int32(3))
                        elif p + fx.Int32(1) < p_end:
                            put_page(keys_b, p + fx.Int32(1))
                bank = (bank == fx.Int32(N_BANKS - 1)).select(
                    fx.Int32(0), bank + fx.Int32(1)
                )
                c = c + fx.Int32(1)
            probe(8)

            # The request's thresholds, published by its sampler CTAs in this launch.
            if c0 == fx.Int32(0):
                if wave == fx.Int32(0):
                    wait_row_thresholds(
                        ctrl_ptr,
                        need_m,
                        row0,
                        next_n,
                        bid,
                        lane,
                        thr_lds,
                        first=thr_v if const_expr(PRELOAD and THR_AHEAD) else None,
                    )
                raw_barrier()
            elif const_expr(PRELOAD):
                raw_barrier()  # the candidates lie in the banks
            probe(9)
            thr = lds_ld_v2i32(thr_lds, my_j * fx.Int32(8))
            my_T = uni(thr[0]).bitcast(fx.Uint32)
            my_hi = uni(thr[1]).bitcast(fx.Uint32)
            T_lin, T_scale, _ = pairs.linear_scale(my_T, my_hi)
            T_f32 = sort_key_to_fp32(my_T)
            T_abs = T_f32.bitcast(fx.Uint32) & fx.Uint32(0x7FFFFFFF)
            T_special = (T_abs < fx.Uint32(0x00800000)) | (
                T_abs >= fx.Uint32(0x7F800000)
            )  # zero, denormal, infinite, NaN

            def score_bits(rd, first, tie):
                """A bit for every score of 16 pages from page `first` of this split: above the threshold, or equal to it."""
                nb = fx.max(
                    fx.min(
                        fx.min(n_valid, c_end * fx.Int32(8)) - first * fx.Int32(2),
                        fx.Int32(32),
                    ),
                    fx.Int32(0),
                )
                vm = (nb == fx.Int32(0)).select(
                    fx.Uint32(0),
                    fx.Uint32(0xFFFFFFFF)
                    >> fx.Uint32((fx.Int32(32) - nb) & fx.Int32(31)),
                )
                vm = vm & dual_wg.select(
                    (wg == fx.Int32(0)).select(
                        fx.Uint32(0x0F0F0F0F), fx.Uint32(0xF0F0F0F0)
                    ),
                    fx.Uint32(0xFFFFFFFF),
                )
                vals = [lds_ld_f32(rd, fx.Int32(sc_at(i))) for i in range(32)]
                bits = fx.Uint32(0)
                if T_special:
                    for i in range_constexpr(32):
                        k = fp32_to_sort_key(vals[i])
                        bits = bits | ((k == my_T) if tie else (k > my_T)).select(
                            fx.Uint32(1 << i), fx.Uint32(0)
                        )
                else:
                    for i in range_constexpr(32):
                        bits = bits | (
                            (vals[i] == T_f32) if tie else ~(vals[i] <= T_f32)
                        ).select(fx.Uint32(1 << i), fx.Uint32(0))
                return bits & vm

            if my_active:
                pg = c0 * fx.Int32(4)
                two = c_end - c0 > fx.Int32(4)
                sc_rd = my_sc + lane * fx.Int32(4)
                # Count, sign in, then gather: the reservation is on its way while the pairs are written to LDS.
                g0 = score_bits(sc_rd, pg, False)
                g1 = fx.Uint32(0)
                if two:
                    g1 = score_bits(
                        sc_rd + fx.Int32(4 * SC_STEP), pg + fx.Int32(16), False
                    )
                n0, n1 = fx.Int32(fx.ctpop(g0)), fx.Int32(fx.ctpop(g1))
                n_incl = _hist_wave_prefix(n0 + n1, lane)
                n_wave = fx.Int32(
                    rocdl.readlane(T.i32, n_incl.ir_value(), fx.Int32(31).ir_value())
                )
                old = pairs.reserve(
                    mail_ptr,
                    my_r,
                    n_wave,
                    (c_end == n_chunks).select(fx.Int32(1), fx.Int32(0)),
                    lane,
                )
                fits = n_wave <= fx.Int32(LDS_CAND_CAP - WAVE)
                spare = fx.Int32(LDS_CAND_CAP - WAVE) + lane
                # Every step takes the lowest and the highest bit of both masks: four independent chains.
                at0 = n_incl - n0 - n1
                at1 = at0 + n0
                hi0, hi1 = at1 - fx.Int32(1), n_incl - fx.Int32(1)
                more = fx.Uint32(
                    rocdl.ballot(
                        T.i32, fx.Boolean((g0 | g1) != fx.Uint32(0)).ir_value()
                    )
                )
                while more != fx.Uint32(0):
                    q = []
                    for g, first in ((g0, 0), (g1, 32)):
                        live = g != fx.Uint32(0)
                        # The dummy high index must stay in this wave's score area.
                        safe_g = live.select(g, fx.Uint32(1))
                        b_lo = fx.Uint32(fmath.cttz(safe_g)) & fx.Uint32(31)
                        b_hi = (
                            fx.Uint32(31) - fx.Uint32(fmath.ctlz(safe_g))
                        ) & fx.Uint32(31)
                        q += [
                            (live, b_lo.bitcast(fx.Int32) + fx.Int32(first)),
                            (
                                live & (b_lo != b_hi),
                                b_hi.bitcast(fx.Int32) + fx.Int32(first),
                            ),
                        ]
                    g0 = g0 & ~(
                        (fx.Uint32(1) << fx.Uint32(q[0][1]))
                        | (fx.Uint32(1) << fx.Uint32(q[1][1]))
                    )
                    g1 = g1 & ~(
                        (fx.Uint32(1) << fx.Uint32(q[2][1] - fx.Int32(32)))
                        | (fx.Uint32(1) << fx.Uint32(q[3][1] - fx.Int32(32)))
                    )
                    sc = [lds_ld_f32(sc_rd, sc_at(i_b)) for _, i_b in q]
                    rocdl.sched_barrier(0)
                    ent = []
                    for (_, i_b), v in zip(q, sc):
                        kidx = (
                            (split_s + (pg + (i_b >> fx.Int32(1))) * G_b)
                            * fx.Int32(IDX_PAGE)
                            + (i_b & fx.Int32(1)) * fx.Int32(32)
                            + lane
                        )
                        tok = (kidx + fx.Int32(1)) | (
                            pairs.bin_of(v, T_lin, T_scale) << fx.Int32(pairs.ID_BITS)
                        )
                        ent.append(
                            Vec.from_elements(
                                [fp32_to_sort_key(v).bitcast(fx.Int32), tok], fx.Int32
                            )
                        )
                    if fits:
                        for (live, _), at, e in zip(q, (at0, hi0, at1, hi1), ent):
                            lds_st_v2i32(
                                my_cand_lds, live.select(at, spare) * fx.Int32(8), e
                            )
                    else:
                        base = uni(old)
                        for (live, _), at, e in zip(q, (at0, hi0, at1, hi1), ent):
                            pairs.put(cand_buf_ptr, mail_ptr, my_r, base + at, e, live)
                    at0 = at0 + fx.Int32(1)
                    at1 = at1 + fx.Int32(1)
                    hi0 = hi0 - fx.Int32(1)
                    hi1 = hi1 - fx.Int32(1)
                    more = fx.Uint32(
                        rocdl.ballot(
                            T.i32, fx.Boolean((g0 | g1) != fx.Uint32(0)).ir_value()
                        )
                    )
                if fits:
                    u = lane
                    while u < n_wave:
                        pairs.put(
                            cand_buf_ptr,
                            mail_ptr,
                            my_r,
                            uni(old) + u,
                            lds_ld_v2i32(my_cand_lds, u * fx.Int32(8)),
                            fx.Boolean(True),
                        )
                        u = u + fx.Int32(WAVE)
            probe(10)

            # Scores equal to the threshold count only if too few lie above it. They sign in on their own, so that no
            # row has to wait for them.
            if my_active:
                pg_t = c0 * fx.Int32(4)
                rd_t = my_sc + lane * fx.Int32(4)
                while pg_t < c_end * fx.Int32(4):
                    e = score_bits(rd_t, pg_t, True)
                    more = fx.Uint32(
                        rocdl.ballot(T.i32, fx.Boolean(e != fx.Uint32(0)).ir_value())
                    )
                    while (more != fx.Uint32(0)) & (eq_full == fx.Int32(0)):
                        is_eq = e != fx.Uint32(0)
                        i_b = is_eq.select(fx.Int32(fmath.cttz(e)), fx.Int32(0))
                        e = e & (e - fx.Uint32(1))
                        kidx = (
                            (split_s + (pg_t + (i_b >> fx.Int32(1))) * G_b)
                            * fx.Int32(IDX_PAGE)
                            + (i_b & fx.Int32(1)) * fx.Int32(32)
                            + lane
                        )
                        rk_eq, c_eq = wave_ballot_scan(is_eq)
                        if is_eq:
                            lds_st_i32(my_tie_lds, (cur_eq + rk_eq) * fx.Int32(4), kidx)
                        cur_eq = cur_eq + c_eq
                        ties = ties | c_eq
                        if cur_eq > fx.Int32(LDS_TIE_CAP - 64):
                            eq_full = flush_eq(cur_eq, eq_full)
                            cur_eq = fx.Int32(0)
                        more = fx.Uint32(
                            rocdl.ballot(
                                T.i32, fx.Boolean(e != fx.Uint32(0)).ir_value()
                            )
                        )
                    pg_t = pg_t + fx.Int32(16)
                    rd_t = rd_t + fx.Int32(4 * SC_STEP)
                eq_full = flush_eq(cur_eq, eq_full)
                cur_eq = fx.Int32(0)
            probe(17)

        if my_active:
            if ties != fx.Int32(0):
                rocdl.s_wait_storecnt(0)
            if lane == fx.Int32(0):
                fx.atomic_add(
                    gptr_i32(tab_eq_addr), fx.Int32(1 << ARRIVE), syncscope="agent"
                )

    # Arrivals that the owner of row `bid` waits for: every wave that filters pages of its request.
    expect = fx.Int32(0)
    if bid < m_rows:
        b_own = bid // next_n
        c0 = fx.Int32(rocdl.readlane(T.i32, st_v.ir_value(), b_own.ir_value()))
        c1 = c0 + fx.Int32(rocdl.readlane(T.i32, cnt_v.ir_value(), b_own.ir_value()))
        n_wg = c1 - ((c0 < m_rows) & (c1 > m_rows)).select(m_rows, c0)
        own = (lane >= b_own * next_n) & (lane < (b_own + fx.Int32(1)) * next_n)
        np_own = uni(
            (
                wave_max_u32(fx.Uint32(own.select(sl_v, fx.Int32(0)))).bitcast(fx.Int32)
                + fx.Int32(IDX_PAGE - 1)
            )
            >> fx.Int32(6)
        )
        expect = (n_wg < np_own).select(n_wg, np_own) * dual_wg.select(
            fx.Int32(2), fx.Int32(1)
        )
        # A short row next to longer rows of its request is complete already and nobody signs in for it.
        own_long = fx.Int32(
            rocdl.readlane(T.i32, sl_v.ir_value(), bid.ir_value())
        ) > fx.Int32(TOPK)
        expect = own_long.select(expect, fx.Int32(0))
    return gen, any_long, expect


@traced
def stage_indexer_pass1(
    lds_base,
    q_payload_ptr,
    q_scales_ptr,
    weights_ptr,
    idx_cache_ptr,
    idx_bt_ptr,
    seq_lens_ptr,
    cand_buf_ptr,
    ovf_buf_ptr,
    tie_buf_ptr,
    idx_tab_ptr,
    ctrl_ptr,
    stride_idx_blk,
    stride_bt,
    max_blocks,
    num_blocks,
    batch_size,
    next_n,
    bid,
    wave,
    lane,
    *,
    M_PAD: int = 16,
    HAS_VALS: bool = False,
    IDX_MODE: str = "auto",
    sync_gen=None,
    sync_target=None,
    sync_tid=None,
    SAMPLE_ONLY: bool = False,
):
    ctrl_rs = rsrc(ctrl_ptr)
    req_b, cta0, G_b = _lookup_req_plan_vec(ctrl_rs, batch_size, bid, lane)

    n_pages = fx.Int32(0)
    n_chunks = fx.Int32(0)
    split_s = fx.Int32(0)
    if req_b >= fx.Int32(0):
        split_s = bid - cta0
        if const_expr(SAMPLE_ONLY and IDX_MODE == "bm1"):
            # Early CTAs worked on sampling and W_UK. Give the other
            # CTAs the first pages and any extra work in a partial round.
            split_s = G_b - fx.Int32(1) - split_s
        sl_rs = rsrc(seq_lens_ptr)
        max_ctx = fx.Int32(0)
        for j in range_constexpr(8):
            if fx.Int32(j) < next_n:
                c_j = fx.Int32(
                    bo.buffer_load(
                        sl_rs, req_b * next_n + fx.Int32(j), vec_width=1, dtype=T.i32
                    )
                )
                max_ctx = (c_j > max_ctx).select(c_j, max_ctx)

        n_pages = (max_ctx + fx.Int32(IDX_PAGE - 1)) // fx.Int32(IDX_PAGE)
        if const_expr(SAMPLE_ONLY and IDX_MODE == "bm1"):
            # In each round, split s scores pages s + i*G_b for four
            # consecutive i. Even sub-grid tails can use one CTA per page.
            n_chunks = (split_s < n_pages).select(
                (n_pages - fx.Int32(1) - split_s) // (G_b * fx.Int32(4)) + fx.Int32(1),
                fx.Int32(0),
            )
        else:
            n_blks4 = (n_pages + fx.Int32(3)) // fx.Int32(4)
            n_chunks = (split_s < n_blks4).select(
                (n_blks4 - fx.Int32(1) - split_s) // G_b + fx.Int32(1), fx.Int32(0)
            )

    # Page tables and the split plan are ready at launch. In L1b's
    # sampler-only path BM1 waits later, after preloading Q and the next
    # page IDs. Empty splits do not consume TAB_THRESH. All CTAs still
    # rendezvous at barrier 4 before advancing the replay generation.
    preload = None
    if const_expr(sync_target is not None and IDX_MODE == "bm1"):
        # W_UK may still be reading LDS on another wave. Once the CTA
        # is done, use the same producer wave as _idx_pass1_bm1_body
        # so its tensor_wait covers these initial loads.
        raw_barrier()
        prod = ((next_n > fx.Int32(4)) & (next_n < fx.Int32(8))).select(
            fx.Int32(7), fx.Int32(0)
        )
        preload = fx.Int32(0)
        if (wave == prod) & (n_chunks > fx.Int32(0)):
            lane_blk = lane >> fx.Int32(2)
            lane_off = lane & fx.Int32(3)
            bt_rs = rsrc(idx_bt_ptr)
            p0_l = (
                (split_s + lane * G_b)
                if SAMPLE_ONLY
                else (split_s + lane_blk * G_b) * fx.Int32(4) + lane_off
            )
            p0_c = (p0_l < max_blocks).select(p0_l, max_blocks - fx.Int32(1))
            r0 = fx.Int32(
                bo.buffer_load(
                    bt_rs, req_b * stride_bt + p0_c, vec_width=1, dtype=T.i32
                )
            )
            preload = (r0 < fx.Int32(0)).select(
                fx.Int32(0), (r0 < num_blocks).select(r0, num_blocks - fx.Int32(1))
            )
            for bank in range_constexpr(2):
                if n_chunks > fx.Int32(bank):
                    for p in range_constexpr(4):
                        phys = fx.Int32(
                            rocdl.readlane(
                                T.i32,
                                preload.ir_value(),
                                fx.Int32(4 * bank + p).ir_value(),
                            )
                        )
                        _issue_idx_page_1tdm(
                            idx_cache_ptr,
                            stride_idx_blk,
                            phys,
                            lds_base + fx.Int32((4 * bank + p) * 5440),
                        )
    if const_expr(sync_target is not None):
        if const_expr(SAMPLE_ONLY):
            if const_expr(IDX_MODE != "bm1"):
                wait_grid_counter(ctrl_ptr, 3, sync_target, sync_tid)
        else:
            grid_barrier(
                ctrl_ptr, 3, sync_target, sync_tid, bid, bump_epoch_gen=sync_gen
            )

    if req_b >= fx.Int32(0):
        if n_chunks > fx.Int32(0):
            if const_expr(IDX_MODE == "bm4"):
                _idx_pass1_bm_body(
                    lds_base,
                    q_payload_ptr,
                    q_scales_ptr,
                    weights_ptr,
                    idx_cache_ptr,
                    idx_bt_ptr,
                    seq_lens_ptr,
                    cand_buf_ptr,
                    tie_buf_ptr,
                    idx_tab_ptr,
                    stride_idx_blk,
                    stride_bt,
                    max_blocks,
                    num_blocks,
                    req_b,
                    n_pages,
                    split_s,
                    G_b,
                    n_chunks,
                    wave,
                    lane,
                    BM_ROWS=4,
                    HAS_VALS=HAS_VALS,
                )
            elif const_expr(IDX_MODE == "bm3"):
                _idx_pass1_bm_body(
                    lds_base,
                    q_payload_ptr,
                    q_scales_ptr,
                    weights_ptr,
                    idx_cache_ptr,
                    idx_bt_ptr,
                    seq_lens_ptr,
                    cand_buf_ptr,
                    tie_buf_ptr,
                    idx_tab_ptr,
                    stride_idx_blk,
                    stride_bt,
                    max_blocks,
                    num_blocks,
                    req_b,
                    n_pages,
                    split_s,
                    G_b,
                    n_chunks,
                    wave,
                    lane,
                    BM_ROWS=3,
                    HAS_VALS=HAS_VALS,
                )
            elif const_expr(IDX_MODE == "bm2"):
                _idx_pass1_bm_body(
                    lds_base,
                    q_payload_ptr,
                    q_scales_ptr,
                    weights_ptr,
                    idx_cache_ptr,
                    idx_bt_ptr,
                    seq_lens_ptr,
                    cand_buf_ptr,
                    tie_buf_ptr,
                    idx_tab_ptr,
                    stride_idx_blk,
                    stride_bt,
                    max_blocks,
                    num_blocks,
                    req_b,
                    n_pages,
                    split_s,
                    G_b,
                    n_chunks,
                    wave,
                    lane,
                    BM_ROWS=2,
                    HAS_VALS=HAS_VALS,
                )
            elif const_expr(IDX_MODE == "bm1"):
                _idx_pass1_bm1_body(
                    lds_base,
                    q_payload_ptr,
                    q_scales_ptr,
                    weights_ptr,
                    idx_cache_ptr,
                    idx_bt_ptr,
                    seq_lens_ptr,
                    cand_buf_ptr,
                    tie_buf_ptr,
                    idx_tab_ptr,
                    stride_idx_blk,
                    stride_bt,
                    max_blocks,
                    num_blocks,
                    req_b,
                    n_pages,
                    split_s,
                    G_b,
                    n_chunks,
                    next_n,
                    wave,
                    lane,
                    HAS_VALS=HAS_VALS,
                    preloaded_ids=preload,
                    sample_ctrl=ctrl_ptr,
                    sample_target=sync_target,
                    sample_tid=sync_tid,
                    DEFER_SAMPLE=SAMPLE_ONLY,
                )
            elif const_expr(M_PAD >= 32):
                if next_n == fx.Int32(6):
                    _idx_pass1_bm_body(
                        lds_base,
                        q_payload_ptr,
                        q_scales_ptr,
                        weights_ptr,
                        idx_cache_ptr,
                        idx_bt_ptr,
                        seq_lens_ptr,
                        cand_buf_ptr,
                        tie_buf_ptr,
                        idx_tab_ptr,
                        stride_idx_blk,
                        stride_bt,
                        max_blocks,
                        num_blocks,
                        req_b,
                        n_pages,
                        split_s,
                        G_b,
                        n_chunks,
                        wave,
                        lane,
                        BM_ROWS=3,
                        HAS_VALS=HAS_VALS,
                    )
                else:
                    _idx_pass1_bm1_body(
                        lds_base,
                        q_payload_ptr,
                        q_scales_ptr,
                        weights_ptr,
                        idx_cache_ptr,
                        idx_bt_ptr,
                        seq_lens_ptr,
                        cand_buf_ptr,
                        tie_buf_ptr,
                        idx_tab_ptr,
                        stride_idx_blk,
                        stride_bt,
                        max_blocks,
                        num_blocks,
                        req_b,
                        n_pages,
                        split_s,
                        G_b,
                        n_chunks,
                        next_n,
                        wave,
                        lane,
                        HAS_VALS=HAS_VALS,
                    )
            else:
                _idx_pass1_bm1_body(
                    lds_base,
                    q_payload_ptr,
                    q_scales_ptr,
                    weights_ptr,
                    idx_cache_ptr,
                    idx_bt_ptr,
                    seq_lens_ptr,
                    cand_buf_ptr,
                    tie_buf_ptr,
                    idx_tab_ptr,
                    stride_idx_blk,
                    stride_bt,
                    max_blocks,
                    num_blocks,
                    req_b,
                    n_pages,
                    split_s,
                    G_b,
                    n_chunks,
                    next_n,
                    wave,
                    lane,
                    HAS_VALS=HAS_VALS,
                )


# ---------------------------------------------------------------------------
# Stage 3c: Ultra-Fast TDM-DMA Exact Top-2048 Select (CTAs 0..M-1, ~5 us!)
#   - Hardware TDM DMA of cand_buf[r, 0..tot_gt-1] directly into LDS (~0.7 us!)
#   - Direct adaptive bit-length radix on packed (kx, kidx) at stride 8 B (~3.5 us!)
#   - Zero-barrier front/back LDS compaction (~0.6 us)
# ---------------------------------------------------------------------------
@traced
def stage_refine_possible(idx_tab_ptr, m_rows, lane, *, M_PAD: int = 48):
    """1 if any row can still take Case C (refine) once Pass 1 is complete, else 0.

    Reads the final per-row Pass-1 totals, so every wave of every CTA gets the same answer; it mirrors
    the Case A / tie-safe Case B tests of `_stage_select_pass1_body` (rows that only qualify for Case B
    through the DCP `TAB_THRESH == 0` clause are conservatively reported as "may refine")."""
    tab_rs = rsrc(idx_tab_ptr)
    bad = fx.Boolean(lane < fx.Int32(0))
    for g in range_constexpr((M_PAD + WAVE - 1) // WAVE):
        row = lane + fx.Int32(g * WAVE)
        live = row < m_rows
        row_c = live.select(row, fx.Int32(0))
        t4 = Vec(
            bo.buffer_load(
                tab_rs,
                row_c * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_DONE),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        done = fx.Int32(t4[0])
        gt = fx.Int32(t4[1])
        eq = fx.Int32(t4[2])
        ovf = fx.Int32(t4[3])
        case_a = (gt >= fx.Int32(TOPK)) & (gt <= fx.Int32(NSL_LDS))
        # Sample ties that exceed the exact fill need a deterministic
        # secondary pass, including a possibly truncated full tie buffer.
        case_b = (
            (gt < fx.Int32(TOPK)) & (gt + eq == fx.Int32(TOPK)) & (eq < fx.Int32(TOPK))
        )
        ok = (done != fx.Int32(0)) | ((ovf == fx.Int32(0)) & (case_a | case_b))
        bad = bad | (live & ~ok)
    any_bad = fx.Uint32(rocdl.ballot(T.i32, fx.Boolean(bad).ir_value())) != fx.Uint32(0)
    return any_bad.select(fx.Int32(1), fx.Int32(0))


@traced
def stage_select_regs(
    lds_base, cand_buf_ptr, idx_tab_ptr, topk_out_ptr, m_rows, r, tid, wave, lane
):
    """Exact top-2048 of row r with the candidate pairs held in registers. Runs after barrier 4.

    Handles 2048..8192 candidates with a usable sampled range and at most 32 keys in the histogram
    bin that holds the cut. The order is (score, then lowest token ID), as in the general path.
    Returns (finished, may_refine). When it does not finish, no table word has changed and the general
    path starts over. `may_refine` is the answer of `stage_refine_possible`, from the same load."""
    if const_expr(SELECT_PREFETCH):
        code_label("sel_beg")
    BLKS = 8  # each block: 1024 pairs, 4 per thread
    OFF_HIST = lds_base  # 16 KB, four stripes of 1024 bins
    OFF_TMP = lds_base + fx.Int32(16384)
    OFF_ACT = lds_base + fx.Int32(16896)  # boundary pairs, at most 32
    OFF_OUT = lds_base + fx.Int32(32768)  # winners above the boundary bin
    tab_rs = rsrc(idx_tab_ptr)
    cand_rs = rsrc(cand_buf_ptr)
    tk_rs = rsrc(topk_out_ptr)
    tab_base = r * fx.Int32(TAB_STRIDE)
    row_dw = r * fx.Int32(NSL * 2)

    # One round trip: every row's totals, this row's histogram range and the first 8192 pairs.
    live = lane < m_rows
    row_c = live.select(lane, fx.Int32(0))
    t4 = Vec(
        bo.buffer_load(
            tab_rs,
            row_c * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_DONE),
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    lo_v = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_THRESH),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    hi_v = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_SMP_HI),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    prs = [
        Vec(
            bo.buffer_load(
                cand_rs,
                row_dw + tid * fx.Int32(4) + fx.Int32(k * 1024),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        for k in range(BLKS * 2)
    ]
    z4 = Vec.filled(4, 0, fx.Int32)
    for st in range_constexpr(4):
        lds_st_v4i32(OFF_HIST + fx.Int32(st * 4096), tid * fx.Int32(16), z4)
    if tid == fx.Int32(0):
        lds_st_i32(OFF_TMP, fx.Int32(64), fx.Int32(0))
        lds_st_i32(OFF_TMP, fx.Int32(96), fx.Int32(0))
    raw_barrier()

    done_v, gt_v, eq_v, ovf_v = (
        fx.Int32(t4[0]),
        fx.Int32(t4[1]),
        fx.Int32(t4[2]),
        fx.Int32(t4[3]),
    )
    case_a = (gt_v >= fx.Int32(TOPK)) & (gt_v <= fx.Int32(NSL_LDS))
    case_b = (
        (gt_v < fx.Int32(TOPK))
        & (gt_v + eq_v == fx.Int32(TOPK))
        & (eq_v < fx.Int32(TOPK))
    )
    row_ok = (done_v != fx.Int32(0)) | ((ovf_v == fx.Int32(0)) & (case_a | case_b))
    bad_m = fx.Uint32(rocdl.ballot(T.i32, fx.Boolean(live & ~row_ok).ir_value()))
    may_refine = (bad_m != fx.Uint32(0)).select(fx.Int32(1), fx.Int32(0))

    ri = r.ir_value()
    r_done = fx.Int32(rocdl.readlane(T.i32, done_v.ir_value(), ri))
    tot_gt = fx.Int32(rocdl.readlane(T.i32, gt_v.ir_value(), ri))
    r_ovf = fx.Int32(rocdl.readlane(T.i32, ovf_v.ir_value(), ri))
    lo = fx.Uint32(uni(lo_v).bitcast(fx.Uint32))
    hi = fx.Uint32(uni(hi_v).bitcast(fx.Uint32))
    vlo = sort_key_to_fp32(lo)
    vsp = sort_key_to_fp32(hi) - vlo
    probe(11)

    fin = fx.Int32(0)
    if (
        (r_done == fx.Int32(0))
        & (r_ovf == fx.Int32(0))
        & (tot_gt >= fx.Int32(TOPK))
        & (tot_gt <= fx.Int32(BLKS * 1024))
        & (lo < hi)
        & (lo > fx.Uint32(0x007FFFFF))
        & (hi < fx.Uint32(0xFF800000))
        & (vsp > fx.Float32(1.0e-30))
        & (vsp < fx.Float32(1.0e37))
    ):
        # Linear value bins over [lo, hi]. Any monotone binning keeps the pick exact.
        vsc = fx.Float32(H_BINS) / vsp
        h_st = OFF_HIST + (wave & fx.Int32(3)) * fx.Int32(4096)
        bins = []
        for k in range_constexpr(BLKS):
            b0 = fx.Int32(-1)
            b1 = fx.Int32(-1)
            b2 = fx.Int32(-1)
            b3 = fx.Int32(-1)
            if fx.Int32(k * 1024) < tot_gt:
                pa = prs[2 * k]
                pb = prs[2 * k + 1]
                bb = []
                for j in range_constexpr(4):
                    ku = fx.Uint32((pa[0], pa[2], pb[0], pb[2])[j])
                    qj = tid * fx.Int32(2) + fx.Int32(k * 1024 + (0, 1, 512, 513)[j])
                    ku = (ku > hi).select(hi, ku)
                    bl = ((sort_key_to_fp32(ku) - vlo) * vsc).to(fx.Int32)
                    bl = (bl < fx.Int32(0)).select(
                        fx.Int32(0),
                        (bl < fx.Int32(H_BINS - 1)).select(bl, fx.Int32(H_BINS - 1)),
                    )
                    ok = qj < tot_gt
                    _ = lds_atomic_add_i32(
                        h_st,
                        ok.select(bl, fx.Int32(0)) * fx.Int32(4),
                        ok.select(fx.Int32(1), fx.Int32(0)),
                    )
                    bb.append(ok.select(bl, fx.Int32(-1)))
                b0 = bb[0]
                b1 = bb[1]
                b2 = bb[2]
                b3 = bb[3]
            bins.append((b0, b1, b2, b3))
        raw_barrier()
        bs, ab, cnt = _lds_hist_pick_1024(
            OFF_HIST, OFF_TMP, fx.Int32(TOPK), tid, wave, lane, STRIPED4=True
        )
        bs = uni(bs)
        ab = uni(ab)
        cnt = uni(cnt)
        need = fx.Int32(TOPK) - ab
        probe(12)
        if (cnt > fx.Int32(0)) & (cnt <= fx.Int32(32)) & (need > fx.Int32(0)):
            # Count this wave's winners and boundary keys, reserve both ranges with one LDS round trip.
            n_g = fx.Int32(0)
            n_a = fx.Int32(0)
            for k in range_constexpr(BLKS):
                if fx.Int32(k * 1024) < tot_gt:
                    for j in range_constexpr(4):
                        n_g = n_g + fx.Int32(
                            fx.ctpop(
                                fx.Uint32(
                                    rocdl.ballot(
                                        T.i32, fx.Boolean(bins[k][j] > bs).ir_value()
                                    )
                                )
                            )
                        )
                        n_a = n_a + fx.Int32(
                            fx.ctpop(
                                fx.Uint32(
                                    rocdl.ballot(
                                        T.i32, fx.Boolean(bins[k][j] == bs).ir_value()
                                    )
                                )
                            )
                        )
            g_v = fx.Int32(0)
            a_v = fx.Int32(0)
            if lane == fx.Int32(0):
                g_v = lds_atomic_add_i32(OFF_TMP, fx.Int32(96), n_g)
                a_v = lds_atomic_add_i32(OFF_TMP, fx.Int32(64), n_a)
            run_g = uni(g_v)
            run_a = uni(a_v)
            for k in range_constexpr(BLKS):
                if fx.Int32(k * 1024) < tot_gt:
                    pa = prs[2 * k]
                    pb = prs[2 * k + 1]
                    for j in range_constexpr(4):
                        ig = bins[k][j] > bs
                        rg, cg = wave_ballot_scan(ig)
                        if ig:
                            lds_st_i32(
                                OFF_OUT,
                                (run_g + rg) * fx.Int32(4),
                                (pa[1], pa[3], pb[1], pb[3])[j],
                            )
                        run_g = run_g + cg
                    any_a = (
                        (bins[k][0] == bs)
                        | (bins[k][1] == bs)
                        | (bins[k][2] == bs)
                        | (bins[k][3] == bs)
                    )
                    if fx.Uint32(
                        rocdl.ballot(T.i32, fx.Boolean(any_a).ir_value())
                    ) != fx.Uint32(0):
                        for j in range_constexpr(4):
                            ia = bins[k][j] == bs
                            ra, ca = wave_ballot_scan(ia)
                            if ia:
                                lds_st_v2i32(
                                    OFF_ACT,
                                    (run_a + ra) * fx.Int32(8),
                                    Vec.from_elements(
                                        [
                                            (pa[0], pa[2], pb[0], pb[2])[j],
                                            (pa[1], pa[3], pb[1], pb[3])[j],
                                        ],
                                        fx.Int32,
                                    ),
                                )
                            run_a = run_a + ca
            raw_barrier()
            probe(13)

            # Winners above the boundary bin fill [0, ab). Wave 0 writes the rest itself.
            for rep in range_constexpr(2):
                v_i = tid + fx.Int32(rep * THREADS)
                dst = r * fx.Int32(TOPK) + v_i * fx.Int32(4)
                n_v = ab - v_i * fx.Int32(4)
                v4 = lds_ld_v4i32(OFF_OUT, v_i * fx.Int32(16))
                if n_v >= fx.Int32(4):
                    bo.buffer_store(v4, tk_rs, dst, cache_modifier=CPOL_DEV)
                elif n_v > fx.Int32(0):
                    for e in range_constexpr(3):
                        if fx.Int32(e) < n_v:
                            bo.buffer_store(
                                fx.Int32(v4[e]),
                                tk_rs,
                                dst + fx.Int32(e),
                                cache_modifier=CPOL_DEV,
                            )
            if wave == fx.Int32(0):
                pr = lds_ld_v2i32(OFF_ACT, lane * fx.Int32(8))
                act = lane < cnt
                kk = act.select(fx.Uint32(pr[0]), fx.Uint32(0))
                idv = act.select(fx.Int32(pr[1]), fx.Int32(0x7FFFFFFF))
                rank = fx.Int32(0)
                pos = fx.Int32(0)
                while pos < cnt:
                    pk = fx.Uint32(
                        rocdl.readlane(
                            T.i32, kk.bitcast(fx.Int32).ir_value(), pos.ir_value()
                        )
                    )
                    pi = fx.Int32(rocdl.readlane(T.i32, idv.ir_value(), pos.ir_value()))
                    ahead = (pk > kk) | ((pk == kk) & (pi < idv))
                    rank = rank + ahead.select(fx.Int32(1), fx.Int32(0))
                    pos = pos + fx.Int32(1)
                if act & (rank < need):
                    bo.buffer_store(
                        idv,
                        tk_rs,
                        r * fx.Int32(TOPK) + ab + rank,
                        cache_modifier=CPOL_DEV,
                    )
                if lane == fx.Int32(0):
                    bo.buffer_store(
                        fx.Int32(1),
                        tab_rs,
                        tab_base + fx.Int32(TAB_DONE),
                        cache_modifier=CPOL_DEV,
                    )
            fin = fx.Int32(1)
    if fin == fx.Int32(0):
        # The general path clears LDS that another wave may still be reading.
        raw_barrier()
    if const_expr(SELECT_PREFETCH):
        code_label("sel_end")
    return fin, may_refine


@traced
def stage_select_pass1(
    lds_base,
    cand_buf_ptr,
    ovf_buf_ptr,
    tie_buf_ptr,
    hist_buf_ptr,
    idx_tab_ptr,
    topk_out_ptr,
    ctrl_ptr,
    m_rows,
    next_n,
    bid,
    tid,
    wave,
    lane,
    *,
    HAS_VALS: bool = False,
    topk_vals_ptr=None,
):
    if bid < m_rows:
        r = bid
        tab_rs = rsrc(idx_tab_ptr)
        tab_base = r * fx.Int32(TAB_STRIDE)
        # ONE 16-byte load: TAB_DONE / TAB_GT_TOT / TAB_EQ_TOT / TAB_OVF are contiguous words 4..7.
        tab4 = Vec(
            bo.buffer_load(
                tab_rs,
                tab_base + fx.Int32(TAB_DONE),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        if fx.Int32(tab4[0]) == fx.Int32(0):
            _stage_select_pass1_body(
                lds_base,
                cand_buf_ptr,
                tie_buf_ptr,
                hist_buf_ptr,
                idx_tab_ptr,
                topk_out_ptr,
                ctrl_ptr,
                r,
                tab_base,
                tid,
                wave,
                lane,
                fx.Int32(tab4[1]),
                fx.Int32(tab4[2]),
                fx.Int32(tab4[3]),
                HAS_VALS=HAS_VALS,
                topk_vals_ptr=topk_vals_ptr,
            )


@traced
def _request_id_refine(
    tab_rs, tab_base, hist_buf_ptr, r, tid, ctrl_ptr, slot, threshold, prefix_only
):
    """Re-score only a row that needs a subset of an exact score tie.

    A truncated tie buffer cannot identify the earliest tokens. Reuse the
    existing histogram and candidate memory with key context_length - ID.
    Strict score winners are retained above every secondary key. The
    first binning resolves up to 16M tokens into bins of <=16384 keys.
    """
    bo.buffer_store(
        Vec.filled(4, 0, fx.Int32),
        rsrc(hist_buf_ptr),
        r * fx.Int32(H_BINS) + tid * fx.Int32(4),
        cache_modifier=CPOL_DEV,
    )
    if tid == fx.Int32(0):
        bo.buffer_store(
            threshold.bitcast(fx.Int32),
            tab_rs,
            tab_base + fx.Int32(TAB_THRESH),
            cache_modifier=CPOL_DEV,
        )
        bo.buffer_store(
            fx.Int32(0), tab_rs, tab_base + fx.Int32(TAB_LO), cache_modifier=CPOL_DEV
        )
        bo.buffer_store(
            fx.Int32(0x7FFFFFFF),
            tab_rs,
            tab_base + fx.Int32(TAB_HI),
            cache_modifier=CPOL_DEV,
        )
        bo.buffer_store(
            fx.Int32(14), tab_rs, tab_base + fx.Int32(TAB_SH), cache_modifier=CPOL_DEV
        )
        bo.buffer_store(
            fx.Int32(0),
            tab_rs,
            tab_base + fx.Int32(TAB_LO_SAFE),
            cache_modifier=CPOL_DEV,
        )
        bo.buffer_store(
            fx.Int32(1) + prefix_only,
            tab_rs,
            tab_base + fx.Int32(TAB_ID_REFINE),
            cache_modifier=CPOL_DEV,
        )
        bo.buffer_store(
            fx.Int32(TOPK),
            tab_rs,
            tab_base + fx.Int32(TAB_NEED),
            cache_modifier=CPOL_DEV,
        )
        bo.buffer_store(
            fx.Int32(0),
            tab_rs,
            tab_base + fx.Int32(TAB_GT_TOT),
            cache_modifier=CPOL_DEV,
        )
        bo.buffer_store(
            fx.Int32(0),
            tab_rs,
            tab_base + fx.Int32(TAB_EQ_TOT),
            cache_modifier=CPOL_DEV,
        )
        bo.buffer_store(
            fx.Int32(0), tab_rs, tab_base + fx.Int32(TAB_OVF), cache_modifier=CPOL_DEV
        )
        _ = fx.atomic_or(
            gptr_i32(ctrl_ptr + fx.Int64(slot) * fx.Int64(4)),
            fx.Int32(1),
            syncscope="agent",
        )


@traced
def _stage_select_pass1_body(
    lds_base,
    cand_buf_ptr,
    tie_buf_ptr,
    hist_buf_ptr,
    idx_tab_ptr,
    topk_out_ptr,
    ctrl_ptr,
    r,
    tab_base,
    tid,
    wave,
    lane,
    tot_gt,
    tot_eq,
    tot_ovf,
    *,
    HAS_VALS: bool = False,
    topk_vals_ptr=None,
):
    tab_rs = rsrc(idx_tab_ptr)

    # Zero-extra-LDS layout: OFF_HIST [0..16384) (4-stripe 1024-bin!) is reused as OFF_OUT/OFF_VAL AFTER select!
    OFF_HIST = lds_base  # 16 KB [0 .. 16384): 4-stripe conflict-free 1024-bin hist
    OFF_OUT = (
        lds_base  #  8 KB [0 .. 8192): top-2048 output indices (post-select / Case B)
    )
    OFF_VAL = lds_base + fx.Int32(
        8192
    )  #  8 KB [8192 .. 16384): fp32 scores when HAS_VALS=True
    OFF_TMP = lds_base + fx.Int32(16384)  # 512 B [16384 .. 16896)
    OFF_ACT = lds_base + fx.Int32(
        16896
    )  #  8 KB [16896 .. 25088): pre-bracketed active keys (<= 2048)
    OFF_PAIRS = lds_base + fx.Int32(
        25088
    )  # 128 KB [25088 .. 156160): 256B-aligned NSL=16384 pairs (152.5 KB <= 160 KB!)

    cand_rs = rsrc(cand_buf_ptr)
    tie_rs = rsrc(tie_buf_ptr)
    tk_rs = rsrc(topk_out_ptr)

    # ---- CASE A: fast path (Hardware TDM DMA -> 1024-bin Radix + Bitonic -> 0-atomic compact!) ----
    lab = SELECT_PREFETCH and EARLY_SWEEP and not FAST_SELECT and not HAS_VALS
    is_case_a = (
        (tot_ovf == fx.Int32(0))
        & (tot_gt >= fx.Int32(TOPK))
        & (tot_gt <= fx.Int32(NSL_LDS))
    )
    if const_expr(lab):
        code_label("sel_beg")
    if is_case_a:
        if wave == fx.Int32(0):
            u8_g_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 16)
            u8_l_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
            row_addr = fx.Int64(cand_buf_ptr) + fx.Int64(r) * fx.Int64(NSL * 8)
            n_tiles_c = (tot_gt + fx.Int32(2047)) // fx.Int32(2048)
            tc = fx.Int32(0)
            while tc < n_tiles_c:
                g_tile = fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(u8_g_ty, row_addr + fx.Int64(tc * 16384)),
                        fx.make_layout((64, 256), (256, 1)),
                    )
                )
                l_tile = fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(u8_l_ty, OFF_PAIRS + tc * fx.Int32(16384)),
                        fx.make_layout((64, 256), (256, 1)),
                    )
                )
                tdm_load_2d_vnop(
                    tdm_ops.make_tensor_descriptor_2d(
                        global_ptr=g_tile,
                        lds_memref=l_tile,
                        global_offset=(0, 0),
                        tensor_shape=(64, 256),
                        strides=(256, 1),
                        tile_shape=(64, 256),
                        elem_bytes=1,
                        pad_interval=0,
                        pad_amount=0,
                        num_warps=1,
                    )
                )
                tc = tc + fx.Int32(1)
        # Hist range without a min/max scan: every candidate key is > TAB_THRESH, and the sampler left its
        # max sample key in TAB_SMP_HI (keys above it just share the top bin).
        t_lo_a = fx.Uint32(
            bo.buffer_load(
                tab_rs,
                tab_base + fx.Int32(TAB_THRESH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        s_hi_a = fx.Uint32(
            bo.buffer_load(
                tab_rs,
                tab_base + fx.Int32(TAB_SMP_HI),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        z4_a = Vec.filled(4, 0, fx.Int32)
        for st_a in range_constexpr(4):
            lds_st_v4i32(OFF_HIST + fx.Int32(st_a * 4096), tid * fx.Int32(16), z4_a)
        if tid == fx.Int32(0):
            lds_st_i32(OFF_TMP, fx.Int32(64), fx.Int32(0))
            lds_st_i32(OFF_TMP, fx.Int32(96), fx.Int32(0))
        # The histogram and OFF_TMP do not overlap candidate pairs.
        # Delay the TDM wait until independent zeroing is complete.
        tdm_ops.tensor_wait(0)
        raw_barrier()
        probe(11)

        lo_a = t_lo_a
        hi_a = s_hi_a
        have_mm = fx.Int32(0)
        if s_hi_a <= t_lo_a:
            # No usable sample range (rows with ctx <= 4096 skip sampling; degenerate samples): one extra
            # scan for the true min/max of the candidates.
            lmin_a = fx.Uint32(0xFFFFFFFF)
            lmax_a = fx.Uint32(0)
            q = tid * fx.Int32(2)
            while q < tot_gt:
                v0 = lds_ld_v4i32(OFF_PAIRS, q * fx.Int32(8))
                k0 = fx.Uint32(v0[0])
                lmin_a = (k0 < lmin_a).select(k0, lmin_a)
                lmax_a = (k0 > lmax_a).select(k0, lmax_a)
                if q + fx.Int32(1) < tot_gt:
                    k1 = fx.Uint32(v0[2])
                    lmin_a = (k1 < lmin_a).select(k1, lmin_a)
                    lmax_a = (k1 > lmax_a).select(k1, lmax_a)
                q = q + fx.Int32(THREADS * 2)
            wm_lo_a = wave_min_u32(lmin_a)
            wm_hi_a = wave_max_u32(lmax_a)
            if lane == fx.Int32(0):
                lds_st_i32(OFF_TMP, wave * fx.Int32(4), wm_lo_a.bitcast(fx.Int32))
                lds_st_i32(
                    OFF_TMP,
                    fx.Int32(32) + wave * fx.Int32(4),
                    wm_hi_a.bitcast(fx.Int32),
                )
            raw_barrier()
            lo_a = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(0)))
            hi_a = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(32)))
            for w in range_constexpr(1, WAVES):
                aa = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(w * 4)))
                bb = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(32 + w * 4)))
                lo_a = (aa < lo_a).select(aa, lo_a)
                hi_a = (bb > hi_a).select(bb, hi_a)
            have_mm = fx.Int32(1)

        vlo_a = sort_key_to_fp32(lo_a)
        vhi_a = sort_key_to_fp32(hi_a)
        vsp_a = vhi_a - vlo_a
        use_lin_a = (
            (lo_a < hi_a)
            & (lo_a > fx.Uint32(0x007FFFFF))
            & (hi_a < fx.Uint32(0xFF800000))
            & (vsp_a > fx.Float32(1.0e-30))
            & (vsp_a < fx.Float32(1.0e37))
        )
        T_ex = lo_a
        neq_take = fx.Int32(TOPK)
        fast_done = fx.Int32(0)
        if use_lin_a:
            # 1-pass 4-stripe 1024-bin linear-float value histogram over [lo_a, hi_a] (any monotone binning
            # keeps the pick exact; linear-in-value bins stay fine-grained when the range straddles 0.0).
            vsc_a = fx.Float32(H_BINS) / vsp_a

            def _vbin_a(ku):
                bounded = (ku > hi_a).select(hi_a, ku)
                bl = ((sort_key_to_fp32(bounded) - vlo_a) * vsc_a).to(fx.Int32)
                return (bl < fx.Int32(0)).select(
                    fx.Int32(0),
                    (bl < fx.Int32(H_BINS - 1)).select(bl, fx.Int32(H_BINS - 1)),
                )

            h_st_a = OFF_HIST + (wave & fx.Int32(3)) * fx.Int32(4096)
            q = tid * fx.Int32(4)
            while q < tot_gt:
                va_h = lds_ld_v4i32(OFF_PAIRS, q * fx.Int32(8))
                vb_h = lds_ld_v4i32(OFF_PAIRS, q * fx.Int32(8) + fx.Int32(16))
                _ = lds_atomic_add_i32(
                    h_st_a, _vbin_a(fx.Uint32(va_h[0])) * fx.Int32(4), fx.Int32(1)
                )
                # Keep the four histogram updates independent. Padding
                # beyond the row contributes zero, with a valid bin.
                keys_h = (va_h[2], vb_h[0], vb_h[2])
                for j in range_constexpr(3):
                    ok_h = q + fx.Int32(j + 1) < tot_gt
                    key_h = ok_h.select(fx.Uint32(keys_h[j]), lo_a)
                    valid_h = ok_h.select(fx.Int32(1), fx.Int32(0))
                    _ = lds_atomic_add_i32(
                        h_st_a, _vbin_a(key_h) * fx.Int32(4), valid_h
                    )
                q = q + fx.Int32(THREADS * 4)
            raw_barrier()
            bs_a, ab_a, cnt_a = _lds_hist_pick_1024(
                OFF_HIST, OFF_TMP, fx.Int32(TOPK), tid, wave, lane, STRIPED4=True
            )
            need_a = fx.Int32(TOPK) - ab_a
            probe(12)

            if (cnt_a > fx.Int32(0)) & (cnt_a <= fx.Int32(32)) & (need_a > fx.Int32(0)):
                # FAST FINISH (the common case): the boundary bin holds <= 32 keys, so ONE pass over the pairs
                # scatters every sure winner (bin > bs_a) straight into OFF_OUT[0..ab_a) and parks the
                # boundary-bin pairs in OFF_ACT; wave 0 then sorts those <= 32 keys in registers and fills
                # OFF_OUT[ab_a..TOPK) (exact + tie-safe). OFF_HIST is dead after the pick, so writing
                # OFF_OUT / OFF_VAL here is safe; OFF_TMP[64] / [96] were zeroed before the first barrier.
                q = tid * fx.Int32(4)
                while q < tot_gt:
                    va_f = lds_ld_v4i32(OFF_PAIRS, q * fx.Int32(8))
                    vb_f = lds_ld_v4i32(OFF_PAIRS, q * fx.Int32(8) + fx.Int32(16))
                    ks_f = [
                        fx.Uint32(va_f[0]),
                        fx.Uint32(va_f[2]),
                        fx.Uint32(vb_f[0]),
                        fx.Uint32(vb_f[2]),
                    ]
                    ids_f = [va_f[1], va_f[3], vb_f[1], vb_f[3]]
                    igs_f = []
                    pgs_f = []
                    ias_f = []
                    cg_run = fx.Int32(0)
                    for j in range_constexpr(4):
                        b_j = _vbin_a(ks_f[j])
                        ig_j = b_j > bs_a
                        ia_j = b_j == bs_a
                        if const_expr(j > 0):
                            ok_j = (q + fx.Int32(j)) < tot_gt
                            ig_j = ok_j & ig_j
                            ia_j = ok_j & ia_j
                        rg_j, cg_j = wave_ballot_scan(ig_j)
                        igs_f.append(ig_j)
                        pgs_f.append(cg_run + rg_j)
                        ias_f.append(ia_j)
                        cg_run = cg_run + cg_j
                    ia_any = ias_f[0] | ias_f[1] | ias_f[2] | ias_f[3]
                    if cg_run > fx.Int32(0):
                        bg_f = fx.Int32(0)
                        if lane == fx.Int32(0):
                            bg_f = lds_atomic_add_i32(OFF_TMP, fx.Int32(96), cg_run)
                        bg_f = fx.Int32(rocdl.readfirstlane(T.i32, bg_f.ir_value()))
                        for j in range_constexpr(4):
                            if igs_f[j]:
                                pg_f = bg_f + pgs_f[j]
                                pg_f = (pg_f < fx.Int32(TOPK)).select(
                                    pg_f, fx.Int32(TOPK - 1)
                                )
                                lds_st_i32(OFF_OUT, pg_f * fx.Int32(4), ids_f[j])
                                if const_expr(HAS_VALS):
                                    lds_st_f32(
                                        OFF_VAL,
                                        pg_f * fx.Int32(4),
                                        sort_key_to_fp32(ks_f[j]),
                                    )
                    if fx.Uint32(
                        rocdl.ballot(T.i32, fx.Boolean(ia_any).ir_value())
                    ) != fx.Uint32(0):
                        ca_run = fx.Int32(0)
                        pas_f = []
                        for j in range_constexpr(4):
                            ra_j, ca_j = wave_ballot_scan(ias_f[j])
                            pas_f.append(ca_run + ra_j)
                            ca_run = ca_run + ca_j
                        ba_f = fx.Int32(0)
                        if lane == fx.Int32(0):
                            ba_f = lds_atomic_add_i32(OFF_TMP, fx.Int32(64), ca_run)
                        ba_f = fx.Int32(rocdl.readfirstlane(T.i32, ba_f.ir_value()))
                        for j in range_constexpr(4):
                            if ias_f[j]:
                                pa_f = ba_f + pas_f[j]
                                if pa_f < fx.Int32(32):
                                    lds_st_v2i32(
                                        OFF_ACT,
                                        pa_f * fx.Int32(8),
                                        Vec.from_elements(
                                            [ks_f[j].bitcast(fx.Int32), ids_f[j]],
                                            fx.Int32,
                                        ),
                                    )
                    q = q + fx.Int32(THREADS * 4)
                raw_barrier()
                if wave == fx.Int32(0):
                    n_act_f = lds_ld_i32(OFF_TMP, fx.Int32(64))
                    n_act_f = (n_act_f < fx.Int32(32)).select(n_act_f, fx.Int32(32))
                    pr_f = lds_ld_v2i32(OFF_ACT, lane * fx.Int32(8))
                    live_f = lane < n_act_f
                    kk_f = live_f.select(fx.Uint32(pr_f[0]), fx.Uint32(0))
                    # Only the first n_act_f lanes are live. If they fit in
                    # half a wave, skip the final five cross-half merge steps.
                    sv_f = fx.Uint32(0)
                    if n_act_f <= fx.Int32(16):
                        sv_f = _wave32_bitonic_desc(kk_f, lane, 16)
                    else:
                        sv_f = _wave32_bitonic_desc(kk_f, lane)
                    ncl_f = need_a - fx.Int32(1)
                    ncl_f = (ncl_f < fx.Int32(32)).select(ncl_f, fx.Int32(31))
                    t_ex_f = fx.Uint32(
                        rocdl.readlane(
                            T.i32, sv_f.bitcast(fx.Int32).ir_value(), ncl_f.ir_value()
                        )
                    )
                    ig_w = live_f & (kk_f > t_ex_f)
                    ie_w = live_f & (kk_f == t_ex_f)
                    rg_w, cg_w = wave_ballot_scan(ig_w)
                    re_w, ce_w = wave_ballot_scan(ie_w)
                    neq_w = need_a - cg_w
                    # Arrival order in LDS is arbitrary. Resolve a partial
                    # exact tie by the original token ID, as in AITER.
                    if ce_w > neq_w:
                        token = ie_w.select(fx.Int32(pr_f[1]), fx.Int32(0x7FFFFFFF))
                        rank_id = fx.Int32(0)
                        pos_id = fx.Int32(0)
                        while pos_id < n_act_f:
                            peer = fx.Int32(
                                rocdl.readlane(
                                    T.i32, token.ir_value(), pos_id.ir_value()
                                )
                            )
                            rank_id = rank_id + (peer < token).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                            pos_id = pos_id + fx.Int32(1)
                        re_w = rank_id
                    if ig_w:
                        po_f = ab_a + rg_w
                        if po_f < fx.Int32(TOPK):
                            lds_st_i32(OFF_OUT, po_f * fx.Int32(4), pr_f[1])
                            if const_expr(HAS_VALS):
                                lds_st_f32(
                                    OFF_VAL, po_f * fx.Int32(4), sort_key_to_fp32(kk_f)
                                )
                    if ie_w & (re_w < neq_w):
                        pe_f = fx.Int32(TOPK - 1) - re_w
                        if pe_f >= fx.Int32(0):
                            lds_st_i32(OFF_OUT, pe_f * fx.Int32(4), pr_f[1])
                            if const_expr(HAS_VALS):
                                lds_st_f32(
                                    OFF_VAL, pe_f * fx.Int32(4), sort_key_to_fp32(kk_f)
                                )
                fast_done = fx.Int32(1)
            elif (cnt_a > fx.Int32(0)) & (cnt_a <= fx.Int32(2048)):
                # Boundary bin holds 33..2048 keys (heavy ties / tight clusters): compact its keys, select among them.
                q = tid * fx.Int32(2)
                while q < tot_gt:
                    v0 = lds_ld_v4i32(OFF_PAIRS, q * fx.Int32(8))
                    k0 = fx.Uint32(v0[0])
                    in0 = _vbin_a(k0) == bs_a
                    r0_a, c0_a = wave_ballot_scan(in0)
                    b0_a = fx.Int32(0)
                    if (lane == fx.Int32(0)) & (c0_a > fx.Int32(0)):
                        b0_a = lds_atomic_add_i32(OFF_TMP, fx.Int32(64), c0_a)
                    b0_a = fx.Int32(rocdl.readfirstlane(T.i32, b0_a.ir_value()))
                    if in0:
                        pa0 = b0_a + r0_a
                        if pa0 < fx.Int32(2048):
                            lds_st_i32(OFF_ACT, pa0 * fx.Int32(4), k0.bitcast(fx.Int32))
                    in1_v = (q + fx.Int32(1)) < tot_gt
                    k1 = fx.Uint32(v0[2])
                    in1 = in1_v & (_vbin_a(k1) == bs_a)
                    r1_a, c1_a = wave_ballot_scan(in1)
                    b1_a = fx.Int32(0)
                    if (lane == fx.Int32(0)) & (c1_a > fx.Int32(0)):
                        b1_a = lds_atomic_add_i32(OFF_TMP, fx.Int32(64), c1_a)
                    b1_a = fx.Int32(rocdl.readfirstlane(T.i32, b1_a.ir_value()))
                    if in1:
                        pa1 = b1_a + r1_a
                        if pa1 < fx.Int32(2048):
                            lds_st_i32(OFF_ACT, pa1 * fx.Int32(4), k1.bitcast(fx.Int32))
                    q = q + fx.Int32(THREADS * 2)
                raw_barrier()
                n_act_a = lds_ld_i32(OFF_TMP, fx.Int32(64))
                n_act_a = (n_act_a < fx.Int32(2048)).select(n_act_a, fx.Int32(2048))
                T_ex, neq_take = _lds_fast_select_keys(
                    OFF_ACT,
                    n_act_a,
                    need_a,
                    OFF_HIST,
                    OFF_TMP,
                    tid,
                    wave,
                    lane,
                    KEY_STRIDE=4,
                    STRIPED4=True,
                    FAST_BITONIC=True,
                )
            else:
                T_ex, neq_take = _lds_fast_select_keys(
                    OFF_PAIRS,
                    tot_gt,
                    fx.Int32(TOPK),
                    OFF_HIST,
                    OFF_TMP,
                    tid,
                    wave,
                    lane,
                    KEY_STRIDE=8,
                    act_lds_off=OFF_ACT,
                    ACT_CAP=2048,
                    STRIPED4=True,
                    FAST_BITONIC=True,
                )
        elif (have_mm == fx.Int32(0)) | (lo_a < hi_a):
            # Range not linearly binnable (non-finite / denormal span): exact generic radix select.
            # (have_mm & lo_a == hi_a: all scores equal -> T_ex = lo_a, choose the lowest IDs.)
            T_ex, neq_take = _lds_fast_select_keys(
                OFF_PAIRS,
                tot_gt,
                fx.Int32(TOPK),
                OFF_HIST,
                OFF_TMP,
                tid,
                wave,
                lane,
                KEY_STRIDE=8,
                act_lds_off=OFF_ACT,
                ACT_CAP=2048,
                STRIPED4=True,
                FAST_BITONIC=True,
            )

        # Generic finish (boundary bin > 32 keys): full exact scatter against T_ex.
        if fast_done == fx.Int32(0):
            # SINGLE-PASS wave-ballot LDS scatter (1 scan instead of 2 scans + barrier!)
            if tid == fx.Int32(0):
                lds_st_i32(OFF_TMP, fx.Int32(96), fx.Int32(0))
                lds_st_i32(OFF_TMP, fx.Int32(100), fx.Int32(0))
            raw_barrier()

            q = tid * fx.Int32(2)
            while q < tot_gt:
                v0 = lds_ld_v4i32(OFF_PAIRS, q * fx.Int32(8))
                k0 = fx.Uint32(v0[0])
                in1 = (q + fx.Int32(1)) < tot_gt
                k1 = fx.Uint32(v0[2])
                ig0 = k0 > T_ex
                ig1 = in1 & (k1 > T_ex)
                rg0, cg0 = wave_ballot_scan(ig0)
                rg1, cg1 = wave_ballot_scan(ig1)
                cg_tot = cg0 + cg1
                if cg_tot > fx.Int32(0):
                    bg = fx.Int32(0)
                    if lane == fx.Int32(0):
                        bg = lds_atomic_add_i32(OFF_TMP, fx.Int32(96), cg_tot)
                    bg = fx.Int32(rocdl.readfirstlane(T.i32, bg.ir_value()))
                    if ig0:
                        pg0 = bg + rg0
                        if pg0 < fx.Int32(TOPK):
                            lds_st_i32(OFF_OUT, pg0 * fx.Int32(4), v0[1])
                            if const_expr(HAS_VALS):
                                lds_st_f32(
                                    OFF_VAL, pg0 * fx.Int32(4), sort_key_to_fp32(k0)
                                )
                    if ig1:
                        pg1 = bg + cg0 + rg1
                        if pg1 < fx.Int32(TOPK):
                            lds_st_i32(OFF_OUT, pg1 * fx.Int32(4), v0[3])
                            if const_expr(HAS_VALS):
                                lds_st_f32(
                                    OFF_VAL, pg1 * fx.Int32(4), sort_key_to_fp32(k1)
                                )
                ie0 = k0 == T_ex
                ie1 = in1 & (k1 == T_ex)
                re0, ce0 = wave_ballot_scan(ie0)
                re1, ce1 = wave_ballot_scan(ie1)
                ce_tot = ce0 + ce1
                if ce_tot > fx.Int32(0):
                    be = fx.Int32(0)
                    if lane == fx.Int32(0):
                        be = lds_atomic_add_i32(OFF_TMP, fx.Int32(100), ce_tot)
                    be = fx.Int32(rocdl.readfirstlane(T.i32, be.ir_value()))
                    if ie0:
                        pe0 = be + re0
                        if pe0 < neq_take:
                            lds_st_i32(
                                OFF_OUT, (fx.Int32(TOPK - 1) - pe0) * fx.Int32(4), v0[1]
                            )
                            if const_expr(HAS_VALS):
                                lds_st_f32(
                                    OFF_VAL,
                                    (fx.Int32(TOPK - 1) - pe0) * fx.Int32(4),
                                    sort_key_to_fp32(k0),
                                )
                    if ie1:
                        pe1 = be + ce0 + re1
                        if pe1 < neq_take:
                            lds_st_i32(
                                OFF_OUT, (fx.Int32(TOPK - 1) - pe1) * fx.Int32(4), v0[3]
                            )
                            if const_expr(HAS_VALS):
                                lds_st_f32(
                                    OFF_VAL,
                                    (fx.Int32(TOPK - 1) - pe1) * fx.Int32(4),
                                    sort_key_to_fp32(k1),
                                )
                q = q + fx.Int32(THREADS * 2)
        raw_barrier()

        # The <=32 path resolves ties in one wave. On a larger partial
        # tie all original pairs are still present. Reuse the inactive
        # boundary scratch as a histogram and replace just the tied tail.
        if fast_done == fx.Int32(0):
            if lds_ld_i32(OFF_TMP, fx.Int32(100)) > neq_take:
                q = tid
                while q < tot_gt:
                    pair = lds_ld_v2i32(OFF_PAIRS, q * fx.Int32(8))
                    is_tie = fx.Uint32(pair[0]) == T_ex
                    inv = is_tie.select(
                        fx.Int32(0x7FFFFFFF) - fx.Int32(pair[1]), fx.Int32(0)
                    )
                    lds_st_i32(OFF_PAIRS, q * fx.Int32(8), inv)
                    q = q + fx.Int32(THREADS)
                raw_barrier()
                token_lo, _ = _lds_fast_select_keys(
                    OFF_PAIRS,
                    tot_gt,
                    neq_take,
                    OFF_ACT,
                    OFF_TMP,
                    tid,
                    wave,
                    lane,
                    KEY_STRIDE=8,
                    STRIPED4=False,
                    pre_lo=fx.Uint32(1),
                    pre_hi=fx.Uint32(0x7FFFFFFF),
                )
                if tid == fx.Int32(0):
                    lds_st_i32(OFF_TMP, fx.Int32(100), fx.Int32(0))
                raw_barrier()
                q = tid
                while q < tot_gt:
                    pair = lds_ld_v2i32(OFF_PAIRS, q * fx.Int32(8))
                    if fx.Uint32(pair[0]) >= token_lo:
                        pos = lds_atomic_add_i32(OFF_TMP, fx.Int32(100), fx.Int32(1))
                        if pos < neq_take:
                            lds_st_i32(
                                OFF_OUT,
                                (fx.Int32(TOPK - 1) - pos) * fx.Int32(4),
                                pair[1],
                            )
                    q = q + fx.Int32(THREADS)
                raw_barrier()

        probe(13)
        for rep in range_constexpr(2):
            v_i = tid + fx.Int32(rep * THREADS)
            v4 = lds_ld_v4i32(OFF_OUT, v_i * fx.Int32(16))
            bo.buffer_store(
                v4,
                tk_rs,
                r * fx.Int32(TOPK) + v_i * fx.Int32(4),
                cache_modifier=CPOL_DEV,
            )
            if const_expr(HAS_VALS):
                vv4 = lds_ld_v4i32(OFF_VAL, v_i * fx.Int32(16)).bitcast(fx.Float32)
                bo.buffer_store(
                    vv4,
                    rsrc(topk_vals_ptr),
                    r * fx.Int32(TOPK) + v_i * fx.Int32(4),
                    cache_modifier=CPOL_DEV,
                )
        if tid == fx.Int32(0):
            bo.buffer_store(
                fx.Int32(1),
                tab_rs,
                tab_base + fx.Int32(TAB_DONE),
                cache_modifier=CPOL_DEV,
            )

    if const_expr(lab):
        code_label("sel_end")
    # ---- CASE B: sampled cutoff. Resolve partial ties on a secondary pass. ----
    is_case_b = (
        (~is_case_a)
        & (tot_ovf == fx.Int32(0))
        & (tot_gt < fx.Int32(TOPK))
        & (
            (tot_gt + tot_eq >= fx.Int32(TOPK))
            | ((fx.Int32(1) if const_expr(HAS_VALS) else fx.Int32(0)) != fx.Int32(0))
            & (
                fx.Uint32(
                    bo.buffer_load(
                        tab_rs,
                        tab_base + fx.Int32(TAB_THRESH),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                == fx.Uint32(0)
            )
        )
    )
    if is_case_b:
        row_c_dw = r * fx.Int32(NSL * 2)
        t_eq_f32 = sort_key_to_fp32(
            fx.Uint32(
                bo.buffer_load(
                    tab_rs,
                    tab_base + fx.Int32(TAB_THRESH),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
        )
        q = tid
        while q < tot_gt:
            ent = Vec(
                bo.buffer_load(
                    cand_rs,
                    row_c_dw + q * fx.Int32(2),
                    vec_width=2,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            lds_st_i32(OFF_OUT, q * fx.Int32(4), ent[1])
            if const_expr(HAS_VALS):
                lds_st_f32(
                    OFF_VAL, q * fx.Int32(4), sort_key_to_fp32(fx.Uint32(ent[0]))
                )
            q = q + fx.Int32(THREADS)
        need_eq_raw = fx.Int32(TOPK) - tot_gt
        need_eq = (tot_eq < need_eq_raw).select(tot_eq, need_eq_raw)
        q = tid
        while q < need_eq:
            t_idx = fx.Int32(
                bo.buffer_load(
                    tie_rs,
                    r * fx.Int32(TOPK) + q,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            lds_st_i32(OFF_OUT, (tot_gt + q) * fx.Int32(4), t_idx)
            if const_expr(HAS_VALS):
                lds_st_f32(OFF_VAL, (tot_gt + q) * fx.Int32(4), t_eq_f32)
            q = q + fx.Int32(THREADS)
        if const_expr(HAS_VALS):
            n_filled = tot_gt + need_eq
            q = n_filled + tid
            while q < fx.Int32(TOPK):
                lds_st_i32(OFF_OUT, q * fx.Int32(4), fx.Int32(-1))
                lds_st_f32(OFF_VAL, q * fx.Int32(4), fx.Float32(float("-inf")))
                q = q + fx.Int32(THREADS)
        raw_barrier()
        for rep in range_constexpr(2):
            v_i = tid + fx.Int32(rep * THREADS)
            v4 = lds_ld_v4i32(OFF_OUT, v_i * fx.Int32(16))
            bo.buffer_store(
                v4,
                tk_rs,
                r * fx.Int32(TOPK) + v_i * fx.Int32(4),
                cache_modifier=CPOL_DEV,
            )
            if const_expr(HAS_VALS):
                vv4 = lds_ld_v4i32(OFF_VAL, v_i * fx.Int32(16)).bitcast(fx.Float32)
                bo.buffer_store(
                    vv4,
                    rsrc(topk_vals_ptr),
                    r * fx.Int32(TOPK) + v_i * fx.Int32(4),
                    cache_modifier=CPOL_DEV,
                )
        if (tot_eq > need_eq_raw) | (tot_eq >= fx.Int32(TOPK)):
            tie_key = fx.Uint32(
                bo.buffer_load(
                    tab_rs,
                    tab_base + fx.Int32(TAB_THRESH),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            # With no strict winners the first TOPK tokens suffice iff
            # all are equal to the threshold. Prove this before skipping
            # the rest of a fully tied row.
            prefix = (tot_gt == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
            _request_id_refine(
                tab_rs,
                tab_base,
                hist_buf_ptr,
                r,
                tid,
                ctrl_ptr,
                fx.Int32(120),
                tie_key,
                prefix,
            )
        elif tid == fx.Int32(0):
            bo.buffer_store(
                fx.Int32(1),
                tab_rs,
                tab_base + fx.Int32(TAB_DONE),
                cache_modifier=CPOL_DEV,
            )

    # ---- CASE C: Tight-Bound Parallel Refinement Setup (preserves Pass-1 proven bound!) ----
    if (~is_case_a) & (~is_case_b):
        bo.buffer_store(
            Vec.filled(4, 0, fx.Int32),
            rsrc(hist_buf_ptr),
            r * fx.Int32(H_BINS) + tid * fx.Int32(4),
            cache_modifier=CPOL_DEV,
        )
        T_p1 = fx.Uint32(
            bo.buffer_load(
                tab_rs,
                tab_base + fx.Int32(TAB_THRESH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        T_hint_p1 = fx.Uint32(
            bo.buffer_load(
                tab_rs,
                tab_base + fx.Int32(TAB_LO_HINT),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )

        if (tot_ovf != fx.Int32(0)) | (tot_gt > fx.Int32(NSL_LDS)):
            # Avoid scalar llvm.uadd.sat.i32 (invalid opcode in gfx1250 LLVM MC):
            # all finite FP32 sort keys are < 0xFF800000 (+inf).
            lo_safe_1 = (T_p1 < fx.Uint32(0xFF800000)).select(T_p1 + fx.Uint32(1), T_p1)
            row_c_dw = r * fx.Int32(NSL * 2)
            cmin = fx.Uint32(0xFFFFFFFF)
            cmax = fx.Uint32(0)
            jj = fx.Int32(0)
            while jj < fx.Int32(8):
                pos_c = tid + jj * fx.Int32(THREADS)
                ck = fx.Uint32(
                    bo.buffer_load(
                        cand_rs,
                        row_c_dw + pos_c * fx.Int32(16),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                lds_st_i32(OFF_ACT, pos_c * fx.Int32(4), ck.bitcast(fx.Int32))
                cmin = (ck < cmin).select(ck, cmin)
                cmax = (ck > cmax).select(ck, cmax)
                jj = jj + fx.Int32(1)
            wmin_c = wave_min_u32(cmin)
            wmax_c = wave_max_u32(cmax)
            if lane == fx.Int32(0):
                lds_st_i32(OFF_TMP, wave * fx.Int32(4), wmin_c.bitcast(fx.Int32))
                lds_st_i32(
                    OFF_TMP, fx.Int32(32) + wave * fx.Int32(4), wmax_c.bitcast(fx.Int32)
                )
            lds_st_v4i32(OFF_HIST, tid * fx.Int32(16), Vec.filled(4, 0, fx.Int32))
            raw_barrier()
            clo = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(0)))
            chi = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(32)))
            for w in range_constexpr(1, WAVES):
                a_c = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(w * 4)))
                b_c = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(32 + w * 4)))
                clo = (a_c < clo).select(a_c, clo)
                chi = (b_c > chi).select(b_c, chi)
            T_retry = clo
            if clo < chi:
                tot_gt_f = (
                    (tot_gt > fx.Int32(NSL))
                    .select(tot_gt, fx.Int32(NSL))
                    .to(fx.Float32)
                )
                k_pick = (fx.Float32(TOPK * 2048 * 2.5) / tot_gt_f).to(fx.Int32)
                k_pick = (k_pick < fx.Int32(4)).select(
                    fx.Int32(4),
                    (k_pick < fx.Int32(2048)).select(k_pick, fx.Int32(2048)),
                )
                vlo_c = sort_key_to_fp32(clo)
                vhi_c = sort_key_to_fp32(chi)
                vsp_c = vhi_c - vlo_c
                use_lin_c = (
                    (clo > fx.Uint32(0x007FFFFF))
                    & (chi < fx.Uint32(0xFF800000))
                    & (vsp_c > fx.Float32(1.0e-30))
                    & (vsp_c < fx.Float32(1.0e37))
                )
                vsc_c = use_lin_c.select(fx.Float32(H_BINS) / vsp_c, fx.Float32(0.0))
                sh_c = _adaptive_sh_1024(clo, chi)
                jj = fx.Int32(0)
                while jj < fx.Int32(8):
                    pos_c = tid + jj * fx.Int32(THREADS)
                    ku = fx.Uint32(lds_ld_i32(OFF_ACT, pos_c * fx.Int32(4)))
                    bl = ((sort_key_to_fp32(ku) - vlo_c) * vsc_c).to(fx.Int32)
                    bl = (bl < fx.Int32(0)).select(
                        fx.Int32(0),
                        (bl < fx.Int32(H_BINS - 1)).select(bl, fx.Int32(H_BINS - 1)),
                    )
                    br = fx.Int32((ku - clo) >> fx.Uint32(sh_c))
                    br = (br < fx.Int32(H_BINS - 1)).select(br, fx.Int32(H_BINS - 1))
                    _ = lds_atomic_add_i32(
                        OFF_HIST, use_lin_c.select(bl, br) * fx.Int32(4), fx.Int32(1)
                    )
                    jj = jj + fx.Int32(1)
                raw_barrier()
                bs_c = fx.Int32(0)
                if tid == fx.Int32(0):
                    acc_c = fx.Int32(0)
                    fnd_c = fx.Int32(0)
                    bi_c = fx.Int32(H_BINS - 1)
                    while (bi_c >= fx.Int32(0)) & (fnd_c == fx.Int32(0)):
                        acc_c = acc_c + lds_ld_i32(OFF_HIST, bi_c * fx.Int32(4))
                        if acc_c >= k_pick:
                            bs_c = bi_c
                            fnd_c = fx.Int32(1)
                        bi_c = bi_c - fx.Int32(1)
                    T_retry = use_lin_c.select(
                        fp32_to_sort_key(
                            vlo_c
                            + bs_c.to(fx.Float32) * (vsp_c * fx.Float32(1.0 / H_BINS))
                        ),
                        clo + (fx.Uint32(bs_c) << fx.Uint32(sh_c)),
                    )
            if tid == fx.Int32(0):
                lo_1 = (T_retry > lo_safe_1).select(T_retry, lo_safe_1)
                span_hi = (chi > lo_1).select(chi, lo_1)
                sh_1 = _adaptive_sh_1024(lo_1, span_hi)
                bo.buffer_store(
                    lo_1.bitcast(fx.Int32),
                    tab_rs,
                    tab_base + fx.Int32(TAB_LO),
                    cache_modifier=CPOL_DEV,
                )
                bo.buffer_store(
                    fx.Int32(-1),
                    tab_rs,
                    tab_base + fx.Int32(TAB_HI),
                    cache_modifier=CPOL_DEV,
                )
                bo.buffer_store(
                    sh_1, tab_rs, tab_base + fx.Int32(TAB_SH), cache_modifier=CPOL_DEV
                )
                bo.buffer_store(
                    lo_safe_1.bitcast(fx.Int32),
                    tab_rs,
                    tab_base + fx.Int32(TAB_LO_SAFE),
                    cache_modifier=CPOL_DEV,
                )
        # Subcase C2: UNDERFLOW (tot_gt + tot_eq < TOPK) -> true top-2048 is strictly < T_p1!
        else:
            hi_2 = (T_p1 > fx.Uint32(0)).select(T_p1 - fx.Uint32(1), fx.Uint32(0))
            lo_2 = (T_hint_p1 < hi_2).select(T_hint_p1, fx.Uint32(0))
            sh_2 = _adaptive_sh_1024(lo_2, hi_2)
            if tid == fx.Int32(0):
                bo.buffer_store(
                    lo_2.bitcast(fx.Int32),
                    tab_rs,
                    tab_base + fx.Int32(TAB_LO),
                    cache_modifier=CPOL_DEV,
                )
                bo.buffer_store(
                    hi_2.bitcast(fx.Int32),
                    tab_rs,
                    tab_base + fx.Int32(TAB_HI),
                    cache_modifier=CPOL_DEV,
                )
                bo.buffer_store(
                    sh_2, tab_rs, tab_base + fx.Int32(TAB_SH), cache_modifier=CPOL_DEV
                )
                bo.buffer_store(
                    fx.Int32(0),
                    tab_rs,
                    tab_base + fx.Int32(TAB_LO_SAFE),
                    cache_modifier=CPOL_DEV,
                )

        if tid == fx.Int32(0):
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_ID_REFINE),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(TOPK),
                tab_rs,
                tab_base + fx.Int32(TAB_NEED),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_GT_TOT),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_EQ_TOT),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_OVF),
                cache_modifier=CPOL_DEV,
            )
            _ = fx.atomic_or(
                gptr_i32(ctrl_ptr + fx.Int64(CTRL_REFINE * 4)),
                fx.Int32(1),
                syncscope="agent",
            )
            _ = fx.atomic_or(
                gptr_i32(ctrl_ptr + fx.Int64(120 * 4)), fx.Int32(1), syncscope="agent"
            )


# ---------------------------------------------------------------------------
# Stage 3d: Parallel 256-CTA Refinement Pass (LDS-Buffered Flat-Atomic, 1 single code copy!)
# ---------------------------------------------------------------------------
@traced
def stage_indexer_refine_pass(
    lds_base,
    q_payload_ptr,
    q_scales_ptr,
    weights_ptr,
    idx_cache_ptr,
    idx_bt_ptr,
    seq_lens_ptr,
    cand_buf_ptr,
    ovf_buf_ptr,
    tie_buf_ptr,
    hist_buf_ptr,
    idx_tab_ptr,
    ctrl_ptr,
    stride_idx_blk,
    stride_bt,
    max_blocks,
    num_blocks,
    batch_size,
    next_n,
    bid,
    wave,
    lane,
    shift_bits,
    nxt_ref_slot,
    *,
    HAS_VALS: bool = False,
    tie_vals_ptr=None,
):
    if (bid == fx.Int32(0)) & (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
        bo.buffer_store(
            fx.Int32(0), rsrc(ctrl_ptr), nxt_ref_slot, cache_modifier=CPOL_DEV
        )

    ctrl_rs = rsrc(ctrl_ptr)
    req_b, cta0, G_b = _lookup_req_plan_vec(ctrl_rs, batch_size, bid, lane)

    if req_b >= fx.Int32(0):
        split_s = bid - cta0
        tab_rs = rsrc(idx_tab_ptr)
        sl_rs = rsrc(seq_lens_ptr)
        any_unfin = fx.Int32(0)
        max_ctx = fx.Int32(0)
        for j in range_constexpr(8):
            if fx.Int32(j) < next_n:
                rj = req_b * next_n + fx.Int32(j)
                dn = fx.Int32(
                    bo.buffer_load(
                        tab_rs,
                        rj * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_DONE),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                if dn == fx.Int32(0):
                    any_unfin = fx.Int32(1)
                    cj = fx.Int32(bo.buffer_load(sl_rs, rj, vec_width=1, dtype=T.i32))
                    mode = fx.Int32(
                        bo.buffer_load(
                            tab_rs,
                            rj * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_ID_REFINE),
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    cj = ((mode == fx.Int32(2)) & (cj > fx.Int32(TOPK))).select(
                        fx.Int32(TOPK), cj
                    )
                    max_ctx = (cj > max_ctx).select(cj, max_ctx)
        if any_unfin != fx.Int32(0):
            _stage_indexer_refine_body(
                lds_base,
                q_payload_ptr,
                q_scales_ptr,
                weights_ptr,
                idx_cache_ptr,
                idx_bt_ptr,
                seq_lens_ptr,
                cand_buf_ptr,
                tie_buf_ptr,
                hist_buf_ptr,
                idx_tab_ptr,
                stride_idx_blk,
                stride_bt,
                max_blocks,
                num_blocks,
                G_b,
                req_b,
                split_s,
                max_ctx,
                next_n,
                wave,
                lane,
                shift_bits,
                HAS_VALS=HAS_VALS,
                tie_vals_ptr=tie_vals_ptr,
            )


@traced
def _stage_indexer_refine_body(
    lds_base,
    q_payload_ptr,
    q_scales_ptr,
    weights_ptr,
    idx_cache_ptr,
    idx_bt_ptr,
    seq_lens_ptr,
    cand_buf_ptr,
    tie_buf_ptr,
    hist_buf_ptr,
    idx_tab_ptr,
    stride_idx_blk,
    stride_bt,
    max_blocks,
    num_blocks,
    G_b,
    req_b,
    split_s,
    max_ctx,
    next_n,
    wave,
    lane,
    shift_bits,
    *,
    HAS_VALS: bool = False,
    tie_vals_ptr=None,
):
    tab_rs = rsrc(idx_tab_ptr)
    sl_rs = rsrc(seq_lens_ptr)
    n_pages = (max_ctx + fx.Int32(IDX_PAGE - 1)) // fx.Int32(IDX_PAGE)
    base_p = n_pages // G_b
    rem_p = n_pages % G_b
    n_my = base_p + (split_s < rem_p).select(fx.Int32(1), fx.Int32(0))
    pg_start = split_s * base_p + (split_s < rem_p).select(split_s, rem_p)

    SLOT_STRIDE = 5440
    BANK_BYTES = 4 * SLOT_STRIDE
    # 128 KB LDS <= 160 KB (occ=2!):
    #   [0..65536): 3-bank x 4-page ring; [65536..98304): 8x1024 hist (32KB);
    #   [98304..114688): 8x256 cand (16KB); [114688..122880): 8x256 ab (8KB); [122880..131072): 8x256 abv (8KB)
    LDS_CAND_CAP = 256
    LDS_AB_CAP = 256
    my_hist = lds_base + fx.Int32(65536) + wave * fx.Int32(H_BINS * 4)
    my_cand_lds = lds_base + fx.Int32(98304) + wave * fx.Int32(LDS_CAND_CAP * 8)
    my_ab_lds = lds_base + fx.Int32(114688) + wave * fx.Int32(LDS_AB_CAP * 4)
    my_abv_lds = lds_base + fx.Int32(122880) + wave * fx.Int32(LDS_AB_CAP * 4)
    jz = fx.Int32(0)
    while jz < fx.Int32(H_BINS // WAVE):
        lds_st_i32(my_hist, (jz * fx.Int32(WAVE) + lane) * fx.Int32(4), fx.Int32(0))
        jz = jz + fx.Int32(1)

    dual_wg = next_n <= fx.Int32(4)
    prod_wave = ((next_n > fx.Int32(4)) & (next_n < fx.Int32(8))).select(
        fx.Int32(7), fx.Int32(0)
    )
    is_prod = wave == prod_wave
    wg = dual_wg.select(wave // fx.Int32(4), fx.Int32(0))
    my_j_raw = dual_wg.select(wave % fx.Int32(4), wave)
    my_live = my_j_raw < next_n
    my_j = my_live.select(my_j_raw, fx.Int32(0))
    my_r = req_b * next_n + my_j
    tab_base = my_r * fx.Int32(TAB_STRIDE)
    my_done = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_DONE),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    my_active = my_live & (my_done == fx.Int32(0))
    my_ctx = fx.Int32(bo.buffer_load(sl_rs, my_r, vec_width=1, dtype=T.i32))
    my_lo = fx.Uint32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_LO),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    my_hi = fx.Uint32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_HI),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    my_sh = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_SH),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    id_mode = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_ID_REFINE),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    by_id = id_mode != fx.Int32(0)
    prefix_only = id_mode == fx.Int32(2)
    tie_score = fx.Uint32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_THRESH),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    # Other unfinished rows may give the CTA a larger page span.
    my_ctx = (prefix_only & (my_ctx > fx.Int32(TOPK))).select(fx.Int32(TOPK), my_ctx)
    score_min = by_id.select(tie_score, my_lo)
    lo_f32 = sort_key_to_fp32(score_min)
    lo_special = (score_min >= fx.Uint32(0xFF800000)) | (
        score_min <= fx.Uint32(0x007FFFFF)
    )

    cand_rs = rsrc(cand_buf_ptr)
    tie_rs = rsrc(tie_buf_ptr)
    cand_row_base = fx.Int64(my_r) * fx.Int64(NSL)
    ab_row_base = my_r * fx.Int32(TOPK)
    tab_in_addr = fx.Int64(idx_tab_ptr) + fx.Int64(
        tab_base + fx.Int32(TAB_GT_TOT)
    ) * fx.Int64(4)
    tab_ab_addr = fx.Int64(idx_tab_ptr) + fx.Int64(
        tab_base + fx.Int32(TAB_EQ_TOT)
    ) * fx.Int64(4)

    def flush_in(n_in):
        if my_active & (n_in > fx.Int32(0)):
            dst = fx.Int32(0)
            if lane == fx.Int32(0):
                dst = fx.Int32(
                    fx.atomic_add(gptr_i32(tab_in_addr), n_in, syncscope="agent")
                )
            dst = fx.Int32(rocdl.readfirstlane(T.i32, dst.ir_value()))
            if dst + n_in > fx.Int32(NSL):
                if lane == fx.Int32(0):
                    bo.buffer_store(
                        fx.Int32(1),
                        tab_rs,
                        tab_base + fx.Int32(TAB_OVF),
                        cache_modifier=CPOL_DEV,
                    )
            if dst < fx.Int32(NSL):
                lim = fx.Int32(NSL) - dst
                n_wr = (n_in < lim).select(n_in, lim)
                u = lane
                while u < n_wr:
                    ent = lds_ld_v2i32(my_cand_lds, u * fx.Int32(8))
                    bo.buffer_store(
                        ent,
                        cand_rs,
                        fx.Int32(cand_row_base + fx.Int64(dst + u)) * fx.Int32(2),
                        cache_modifier=CPOL_DEV,
                    )
                    u = u + fx.Int32(WAVE)

    def flush_ab(n_ab):
        if my_active & (n_ab > fx.Int32(0)):
            dst = fx.Int32(0)
            if lane == fx.Int32(0):
                dst = fx.Int32(
                    fx.atomic_add(gptr_i32(tab_ab_addr), n_ab, syncscope="agent")
                )
            dst = fx.Int32(rocdl.readfirstlane(T.i32, dst.ir_value()))
            if dst < fx.Int32(TOPK):
                lim = fx.Int32(TOPK) - dst
                n_wr = (n_ab < lim).select(n_ab, lim)
                u = lane
                while u < n_wr:
                    ai = lds_ld_i32(my_ab_lds, u * fx.Int32(4))
                    bo.buffer_store(
                        ai, tie_rs, ab_row_base + dst + u, cache_modifier=CPOL_DEV
                    )
                    if const_expr(HAS_VALS):
                        av = lds_ld_i32(my_abv_lds, u * fx.Int32(4))
                        bo.buffer_store(
                            av,
                            rsrc(tie_vals_ptr),
                            ab_row_base + dst + u,
                            cache_modifier=CPOL_DEV,
                        )
                    u = u + fx.Int32(WAVE)

    cur_in = fx.Int32(0)
    cur_ab = fx.Int32(0)

    if n_my > fx.Int32(0):
        q_av, q_sa, ws = _load_q_mxfp4_for_row(
            q_payload_ptr, q_scales_ptr, weights_ptr, my_r, lane
        )
        bt_rs = rsrc(idx_bt_ptr)
        lane16 = lane % fx.Int32(16)
        half = lane // fx.Int32(16)
        half0 = my_active & (half == fx.Int32(0))

        id_cur = fx.Int32(0)
        id_nxt = fx.Int32(0)
        if is_prod:
            p0_l = pg_start + lane
            p0_c = (p0_l < max_blocks).select(p0_l, max_blocks - fx.Int32(1))
            r0 = fx.Int32(
                bo.buffer_load(
                    bt_rs, req_b * stride_bt + p0_c, vec_width=1, dtype=T.i32
                )
            )
            id_cur = (r0 < fx.Int32(0)).select(
                fx.Int32(0), (r0 < num_blocks).select(r0, num_blocks - fx.Int32(1))
            )
            p1_l = pg_start + fx.Int32(32) + lane
            p1_c = (p1_l < max_blocks).select(p1_l, max_blocks - fx.Int32(1))
            r1 = fx.Int32(
                bo.buffer_load(
                    bt_rs, req_b * stride_bt + p1_c, vec_width=1, dtype=T.i32
                )
            )
            id_nxt = (r1 < fx.Int32(0)).select(
                fx.Int32(0), (r1 < num_blocks).select(r1, num_blocks - fx.Int32(1))
            )

        def issue_bank_r(bank_idx, chunk_idx, p_vec):
            if is_prod:
                bank_addr = lds_base + bank_idx * fx.Int32(BANK_BYTES)
                base_rel = chunk_idx * fx.Int32(4)
                p_i = fx.Int32(0)
                while p_i < fx.Int32(4):
                    rel = base_rel + p_i
                    rel_c = (rel < n_my).select(rel, n_my - fx.Int32(1))
                    phys = fx.Int32(
                        rocdl.readlane(
                            T.i32, p_vec.ir_value(), (rel_c & fx.Int32(31)).ir_value()
                        )
                    )
                    _issue_idx_page_1tdm(
                        idx_cache_ptr,
                        stride_idx_blk,
                        phys,
                        bank_addr + p_i * fx.Int32(SLOT_STRIDE),
                    )
                    p_i = p_i + fx.Int32(1)

        def filter_ref_chunk(sc, kidx, ci, ca):
            id_active = by_id
            v_lane = half0 & (kidx < my_ctx)
            # 1-instruction fast float range guard: skips 95%+ of chunks (< my_lo) with 0 bitcasts/ballots!
            g_fast = v_lane & (lo_special | ~(sc < lo_f32))
            m_c = fx.Uint32(rocdl.ballot(T.i32, fx.Boolean(g_fast).ir_value()))
            if m_c != fx.Uint32(0):
                score = fp32_to_sort_key(sc)
                kx = id_active.select(fx.Uint32(my_ctx - kidx), score)
                eligible = v_lane & ((~id_active) | (score == tie_score))
                is_ab = (eligible & (kx > my_hi)) | (
                    id_active & v_lane & (score > tie_score)
                )
                rk_ab, c_ab = wave_ballot_scan(is_ab)
                if is_ab:
                    lds_st_i32(my_ab_lds, (ca + rk_ab) * fx.Int32(4), kidx)
                    if const_expr(HAS_VALS):
                        lds_st_i32(
                            my_abv_lds,
                            (ca + rk_ab) * fx.Int32(4),
                            score.bitcast(fx.Int32),
                        )
                ca = ca + c_ab

                is_in = eligible & (kx >= my_lo) & (kx <= my_hi)
                if is_in:
                    # C1 overflow uses a sampled span with a full upper bound.
                    # A later unsampled key may lie >2**31 units above the
                    # retry floor at shift zero. Saturate before narrowing.
                    raw_bin = (kx - my_lo) >> fx.Uint32(my_sh)
                    sub_b = fx.Int32(
                        (raw_bin < fx.Uint32(H_BINS - 1)).select(
                            raw_bin, fx.Uint32(H_BINS - 1)
                        )
                    )
                    _ = lds_atomic_add_i32(my_hist, sub_b * fx.Int32(4), fx.Int32(1))
                rk_in, c_in = wave_ballot_scan(is_in)
                if is_in:
                    lds_st_v2i32(
                        my_cand_lds,
                        (ci + rk_in) * fx.Int32(8),
                        Vec.from_elements([kx.bitcast(fx.Int32), kidx], fx.Int32),
                    )
                ci = ci + c_in
            return ci, ca

        n_chunks = (n_my + fx.Int32(3)) // fx.Int32(4)
        issue_bank_r(fx.Int32(0), fx.Int32(0), id_cur)
        if n_chunks > fx.Int32(1):
            issue_bank_r(fx.Int32(1), fx.Int32(1), id_cur)

        p_beg = dual_wg.select(wg * fx.Int32(2), fx.Int32(0))
        p_lim_base = dual_wg.select(wg * fx.Int32(2) + fx.Int32(2), fx.Int32(4))

        c = fx.Int32(0)
        while c < n_chunks:
            if c + fx.Int32(1) < n_chunks:
                if is_prod:
                    tdm_ops.tensor_wait(4)
            else:
                if is_prod:
                    tdm_ops.tensor_wait(0)
            raw_barrier()

            nxt_c = c + fx.Int32(2)
            if nxt_c < n_chunks:
                if (nxt_c & fx.Int32(7)) == fx.Int32(0):
                    if is_prod:
                        id_cur = id_nxt
                        p_next_l = pg_start + nxt_c * fx.Int32(4) + fx.Int32(32) + lane
                        p_next_c = (p_next_l < max_blocks).select(
                            p_next_l, max_blocks - fx.Int32(1)
                        )
                        rn = fx.Int32(
                            bo.buffer_load(
                                bt_rs,
                                req_b * stride_bt + p_next_c,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        )
                        id_nxt = (rn < fx.Int32(0)).select(
                            fx.Int32(0),
                            (rn < num_blocks).select(rn, num_blocks - fx.Int32(1)),
                        )
                issue_bank_r(nxt_c % fx.Int32(3), nxt_c, id_cur)

            if my_active:
                bank_addr = lds_base + (c % fx.Int32(3)) * fx.Int32(BANK_BYTES)
                rem_c = n_my - c * fx.Int32(4)
                p_end = (rem_c < p_lim_base).select(rem_c, p_lim_base)
                zero16_r = Vec.filled(16, 0.0, fx.Float32)
                p = p_beg
                while p < p_end:
                    rel = c * fx.Int32(4) + p
                    slot_addr = bank_addr + p * fx.Int32(SLOT_STRIDE)
                    kbase = (pg_start + rel) * fx.Int32(IDX_PAGE)
                    sn_r = fx.Int32(0)
                    while sn_r < fx.Int32(4):
                        tok_r = (sn_r << fx.Int32(4)) + lane16
                        off_kr = tok_r * fx.Int32(80) + half * fx.Int32(16)
                        kar = lds_ld_v4i32(slot_addr, off_kr)
                        kbr = lds_ld_v4i32(slot_addr, off_kr + fx.Int32(32))
                        kvr = kar.shuffle(kbr, list(range(8)))
                        sbr = lds_ld_i32(
                            slot_addr,
                            fx.Int32(5120) + sn_r * fx.Int32(80) + lane16 * fx.Int32(4),
                        )
                        rr = Vec(
                            rocdl.wmma_scale_f32_32x16x128_f4(
                                T.vec(16, T.f32),
                                q_av.ir_value(),
                                kvr.ir_value(),
                                zero16_r.ir_value(),
                                q_sa.ir_value(),
                                sbr.ir_value(),
                            )
                        )
                        scr = _relu_fma_16(rr, ws)
                        cur_in, cur_ab = filter_ref_chunk(
                            scr, kbase + tok_r, cur_in, cur_ab
                        )
                        sn_r = sn_r + fx.Int32(1)
                    if cur_in > fx.Int32(LDS_CAND_CAP - 64):
                        flush_in(cur_in)
                        cur_in = fx.Int32(0)
                    if cur_ab > fx.Int32(LDS_AB_CAP - 64):
                        flush_ab(cur_ab)
                        cur_ab = fx.Int32(0)
                    p = p + fx.Int32(1)
            c = c + fx.Int32(1)

        flush_in(cur_in)
        flush_ab(cur_ab)

    if my_active:
        h_row_addr = fx.Int64(hist_buf_ptr) + fx.Int64(my_r * H_BINS) * fx.Int64(4)
        jh = fx.Int32(0)
        while jh < fx.Int32(H_BINS // WAVE):
            bidx = jh * fx.Int32(WAVE) + lane
            cnt_b = lds_ld_i32(my_hist, bidx * fx.Int32(4))
            if cnt_b != fx.Int32(0):
                _ = fx.atomic_add(
                    gptr_i32(h_row_addr + fx.Int64(bidx) * fx.Int64(4)),
                    cnt_b,
                    syncscope="agent",
                )
            jh = jh + fx.Int32(1)


@traced
def stage_select_refine(
    lds_base,
    cand_buf_ptr,
    ovf_buf_ptr,
    tie_buf_ptr,
    hist_buf_ptr,
    idx_tab_ptr,
    topk_out_ptr,
    ctrl_ptr,
    m_rows,
    next_n,
    bid,
    tid,
    wave,
    lane,
    shift_bits,
    nxt_ref_slot,
    *,
    HAS_VALS: bool = False,
    topk_vals_ptr=None,
    tie_vals_ptr=None,
):
    if bid < m_rows:
        r = bid
        tab_rs = rsrc(idx_tab_ptr)
        tab_base = r * fx.Int32(TAB_STRIDE)
        is_done = fx.Int32(
            bo.buffer_load(
                tab_rs,
                tab_base + fx.Int32(TAB_DONE),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        if is_done == fx.Int32(0):
            _stage_select_refine_body(
                lds_base,
                cand_buf_ptr,
                tie_buf_ptr,
                hist_buf_ptr,
                idx_tab_ptr,
                topk_out_ptr,
                ctrl_ptr,
                r,
                tab_base,
                tid,
                wave,
                lane,
                shift_bits,
                nxt_ref_slot,
                HAS_VALS=HAS_VALS,
                topk_vals_ptr=topk_vals_ptr,
                tie_vals_ptr=tie_vals_ptr,
            )


@traced
def _stage_select_refine_body(
    lds_base,
    cand_buf_ptr,
    tie_buf_ptr,
    hist_buf_ptr,
    idx_tab_ptr,
    topk_out_ptr,
    ctrl_ptr,
    r,
    tab_base,
    tid,
    wave,
    lane,
    shift_bits,
    nxt_ref_slot,
    *,
    HAS_VALS: bool = False,
    topk_vals_ptr=None,
    tie_vals_ptr=None,
):
    tab_rs = rsrc(idx_tab_ptr)
    tot_in = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_GT_TOT),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    tot_ab = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_EQ_TOT),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    tot_ovf = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_OVF),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    lo_k = fx.Uint32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_LO),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    hi_k = fx.Uint32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_HI),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    sh_k = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_SH),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    lo_safe = fx.Uint32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_LO_SAFE),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    need_rem = fx.Int32(TOPK) - tot_ab
    id_mode = fx.Int32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_ID_REFINE),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )
    by_id = id_mode != fx.Int32(0)
    prefix_only = id_mode == fx.Int32(2)
    tie_score = fx.Uint32(
        bo.buffer_load(
            tab_rs,
            tab_base + fx.Int32(TAB_THRESH),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=CPOL_DEV,
        )
    )

    # Zero-overlap 152.5 KB LDS layout (fits ALL NSL_LDS=16384 pairs without touching OFF_OUT/OFF_VAL!):
    OFF_HIST = lds_base  #  4 KB [0 .. 4096) (dead before OFF_OUT/OFF_VAL written!)
    OFF_OUT = lds_base  #  8 KB [0 .. 8192)
    OFF_VAL = lds_base + fx.Int32(8192)  #  8 KB [8192 .. 16384)
    OFF_TMP = lds_base + fx.Int32(16384)  # 512 B [16384 .. 16896)
    OFF_ACT = lds_base + fx.Int32(16896)  #  8 KB [16896 .. 25088)
    OFF_PAIRS = lds_base + fx.Int32(
        25088
    )  # 128 KB [25088 .. 156160): full NSL_LDS=16384 pairs!

    cand_rs = rsrc(cand_buf_ptr)
    tie_rs = rsrc(tie_buf_ptr)
    tk_rs = rsrc(topk_out_ptr)

    # Branch 1: Speculative lo_k underflow (tot_ab + tot_in < TOPK) -> proven true threshold in [lo_safe, lo_k - 1]!
    if (tot_ovf == fx.Int32(0)) & (tot_in < need_rem):
        bo.buffer_store(
            Vec.filled(4, 0, fx.Int32),
            rsrc(hist_buf_ptr),
            r * fx.Int32(H_BINS) + tid * fx.Int32(4),
            cache_modifier=CPOL_DEV,
        )
        hi_u = (lo_k > fx.Uint32(0)).select(lo_k - fx.Uint32(1), fx.Uint32(0))
        lo_u = (lo_safe < hi_u).select(lo_safe, hi_u)
        sh_u = _adaptive_sh_1024(lo_u, hi_u)
        # Prefix proof failed. Keep the original score and rank every
        # equal token by ID on the next pass.
        hi_u = prefix_only.select(fx.Uint32(0x7FFFFFFF), hi_u)
        sh_u = prefix_only.select(fx.Int32(14), sh_u)
        if tid == fx.Int32(0):
            mode_u = prefix_only.select(fx.Int32(1), id_mode)
            bo.buffer_store(
                mode_u,
                tab_rs,
                tab_base + fx.Int32(TAB_ID_REFINE),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                lo_u.bitcast(fx.Int32),
                tab_rs,
                tab_base + fx.Int32(TAB_LO),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                hi_u.bitcast(fx.Int32),
                tab_rs,
                tab_base + fx.Int32(TAB_HI),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                sh_u, tab_rs, tab_base + fx.Int32(TAB_SH), cache_modifier=CPOL_DEV
            )
            bo.buffer_store(
                fx.Int32(TOPK),
                tab_rs,
                tab_base + fx.Int32(TAB_NEED),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_GT_TOT),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_EQ_TOT),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_OVF),
                cache_modifier=CPOL_DEV,
            )
            _ = fx.atomic_or(
                gptr_i32(ctrl_ptr + fx.Int64(nxt_ref_slot) * fx.Int64(4)),
                fx.Int32(1),
                syncscope="agent",
            )

    # Branch 2: Finish in-CTA (tot_in <= NSL_LDS without overflow, OR converged lo_k == hi_k!)
    elif ((tot_ovf == fx.Int32(0)) & (tot_in <= fx.Int32(NSL_LDS))) | (lo_k == hi_k):
        row_c_dw = r * fx.Int32(NSL * 2)
        cutoff = lo_k
        take_equal = need_rem
        if (lo_k == hi_k) | prefix_only:
            q = tid
            while q < tot_ab:
                a_idx = fx.Int32(
                    bo.buffer_load(
                        tie_rs,
                        r * fx.Int32(TOPK) + q,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                lds_st_i32(OFF_OUT, q * fx.Int32(4), a_idx)
                if const_expr(HAS_VALS):
                    a_kx = fx.Uint32(
                        bo.buffer_load(
                            rsrc(tie_vals_ptr),
                            r * fx.Int32(TOPK) + q,
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    lds_st_f32(OFF_VAL, q * fx.Int32(4), sort_key_to_fp32(a_kx))
                q = q + fx.Int32(THREADS)
            lo_f32 = sort_key_to_fp32(by_id.select(tie_score, lo_k))
            q = tid
            while q < need_rem:
                ent = Vec(
                    bo.buffer_load(
                        cand_rs,
                        row_c_dw + q * fx.Int32(2),
                        vec_width=2,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                lds_st_i32(OFF_OUT, (tot_ab + q) * fx.Int32(4), ent[1])
                if const_expr(HAS_VALS):
                    lds_st_f32(OFF_VAL, (tot_ab + q) * fx.Int32(4), lo_f32)
                q = q + fx.Int32(THREADS)
            raw_barrier()
        else:
            # Read freshly written pairs with device visibility. The
            # same scratch is reused across back-to-back refinement passes.
            pair_idx = tid * fx.Int32(2)
            while pair_idx < tot_in:
                pair_vec = Vec(
                    bo.buffer_load(
                        cand_rs,
                        row_c_dw + pair_idx * fx.Int32(2),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                lds_st_v4i32(OFF_PAIRS, pair_idx * fx.Int32(8), pair_vec)
                pair_idx = pair_idx + fx.Int32(THREADS * 2)
            raw_barrier()

            T_ex, neq_take = _lds_fast_select_keys(
                OFF_PAIRS,
                tot_in,
                need_rem,
                OFF_HIST,
                OFF_TMP,
                tid,
                wave,
                lane,
                KEY_STRIDE=8,
                act_lds_off=OFF_ACT,
                ACT_CAP=2048,
                STRIPED4=False,
                FAST_BITONIC=True,
            )
            cutoff = T_ex
            take_equal = neq_take
            # OFF_HIST is now dead -> populate OFF_OUT[0..tot_ab-1] + compact OFF_PAIRS into OFF_OUT[tot_ab..TOPK-1]!
            if tid == fx.Int32(0):
                lds_st_i32(OFF_TMP, fx.Int32(96), fx.Int32(0))
                lds_st_i32(OFF_TMP, fx.Int32(100), fx.Int32(0))
            q = tid
            while q < tot_ab:
                a_idx = fx.Int32(
                    bo.buffer_load(
                        tie_rs,
                        r * fx.Int32(TOPK) + q,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                lds_st_i32(OFF_OUT, q * fx.Int32(4), a_idx)
                if const_expr(HAS_VALS):
                    a_kx = fx.Uint32(
                        bo.buffer_load(
                            rsrc(tie_vals_ptr),
                            r * fx.Int32(TOPK) + q,
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    lds_st_f32(OFF_VAL, q * fx.Int32(4), sort_key_to_fp32(a_kx))
                q = q + fx.Int32(THREADS)
            raw_barrier()
            q = tid
            while q < tot_in:
                pair = lds_ld_v2i32(OFF_PAIRS, q * fx.Int32(8))
                kx = fx.Uint32(pair[0])
                is_g = kx > T_ex
                is_e = kx == T_ex
                rk_g, cg_w = wave_ballot_scan(is_g)
                rk_e, ce_w = wave_ballot_scan(is_e)
                base_g = fx.Int32(0)
                if (lane == fx.Int32(0)) & (cg_w > fx.Int32(0)):
                    base_g = lds_atomic_add_i32(OFF_TMP, fx.Int32(96), cg_w)
                base_g = fx.Int32(rocdl.readfirstlane(T.i32, base_g.ir_value()))
                if is_g:
                    pos_g = tot_ab + base_g + rk_g
                    if pos_g < fx.Int32(TOPK):
                        lds_st_i32(OFF_OUT, pos_g * fx.Int32(4), pair[1])
                        if const_expr(HAS_VALS):
                            lds_st_f32(
                                OFF_VAL,
                                pos_g * fx.Int32(4),
                                sort_key_to_fp32(by_id.select(tie_score, kx)),
                            )
                base_e = fx.Int32(0)
                if (lane == fx.Int32(0)) & (ce_w > fx.Int32(0)):
                    base_e = lds_atomic_add_i32(OFF_TMP, fx.Int32(100), ce_w)
                base_e = fx.Int32(rocdl.readfirstlane(T.i32, base_e.ir_value()))
                if is_e:
                    pos_e = base_e + rk_e
                    if pos_e < neq_take:
                        lds_st_i32(
                            OFF_OUT, (fx.Int32(TOPK - 1) - pos_e) * fx.Int32(4), pair[1]
                        )
                        if const_expr(HAS_VALS):
                            lds_st_f32(
                                OFF_VAL,
                                (fx.Int32(TOPK - 1) - pos_e) * fx.Int32(4),
                                sort_key_to_fp32(by_id.select(tie_score, kx)),
                            )
                q = q + fx.Int32(THREADS)
            raw_barrier()

        for rep in range_constexpr(2):
            v_i = tid + fx.Int32(rep * THREADS)
            v4 = lds_ld_v4i32(OFF_OUT, v_i * fx.Int32(16))
            bo.buffer_store(
                v4,
                tk_rs,
                r * fx.Int32(TOPK) + v_i * fx.Int32(4),
                cache_modifier=CPOL_DEV,
            )
            if const_expr(HAS_VALS):
                vv4 = lds_ld_v4i32(OFF_VAL, v_i * fx.Int32(16)).bitcast(fx.Float32)
                bo.buffer_store(
                    vv4,
                    rsrc(topk_vals_ptr),
                    r * fx.Int32(TOPK) + v_i * fx.Int32(4),
                    cache_modifier=CPOL_DEV,
                )
        seen_equal = tot_in
        if (lo_k != hi_k) & (~prefix_only):
            seen_equal = lds_ld_i32(OFF_TMP, fx.Int32(100))
        if (~by_id) & (seen_equal > take_equal):
            _request_id_refine(
                tab_rs,
                tab_base,
                hist_buf_ptr,
                r,
                tid,
                ctrl_ptr,
                nxt_ref_slot,
                cutoff,
                fx.Int32(0),
            )
        elif tid == fx.Int32(0):
            bo.buffer_store(
                fx.Int32(1),
                tab_rs,
                tab_base + fx.Int32(TAB_DONE),
                cache_modifier=CPOL_DEV,
            )

    # Branch 3: Exact 1024-bin histogram narrow (with b_star==1023 overflow-bin guard + adaptive next shift!)
    else:
        h_rs = rsrc(hist_buf_ptr)
        for j in range_constexpr(4):
            bidx = tid * fx.Int32(4) + fx.Int32(j)
            val = fx.Int32(
                bo.buffer_load(
                    h_rs,
                    r * fx.Int32(H_BINS) + bidx,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            lds_st_i32(OFF_HIST, bidx * fx.Int32(4), val)
            bo.buffer_store(
                fx.Int32(0), h_rs, r * fx.Int32(H_BINS) + bidx, cache_modifier=CPOL_DEV
            )
        raw_barrier()

        b_star, above, _cnt = _lds_hist_pick_1024(
            OFF_HIST, OFF_TMP, need_rem, tid, wave, lane
        )
        lo_next = lo_k + (fx.Uint32(b_star) << fx.Uint32(sh_k))
        hi_next = lo_next
        if b_star == fx.Int32(H_BINS - 1):
            hi_next = hi_k
        elif sh_k > fx.Int32(0):
            span = (fx.Uint32(1) << fx.Uint32(sh_k)) - fx.Uint32(1)
            top = lo_next + span
            hi_next = (top < lo_next).select(
                fx.Uint32(0xFFFFFFFF), (top < hi_k).select(top, hi_k)
            )
        sh_next = _adaptive_sh_1024(lo_next, hi_next)
        if tid == fx.Int32(0):
            bo.buffer_store(
                lo_next.bitcast(fx.Int32),
                tab_rs,
                tab_base + fx.Int32(TAB_LO),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                hi_next.bitcast(fx.Int32),
                tab_rs,
                tab_base + fx.Int32(TAB_HI),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                sh_next, tab_rs, tab_base + fx.Int32(TAB_SH), cache_modifier=CPOL_DEV
            )
            bo.buffer_store(
                need_rem - above,
                tab_rs,
                tab_base + fx.Int32(TAB_NEED),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_GT_TOT),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_EQ_TOT),
                cache_modifier=CPOL_DEV,
            )
            bo.buffer_store(
                fx.Int32(0),
                tab_rs,
                tab_base + fx.Int32(TAB_OVF),
                cache_modifier=CPOL_DEV,
            )
            _ = fx.atomic_or(
                gptr_i32(ctrl_ptr + fx.Int64(nxt_ref_slot) * fx.Int64(4)),
                fx.Int32(1),
                syncscope="agent",
            )


# ---------------------------------------------------------------------------
# Full Stage Group A Entry (6 grid barriers on fast path, 0 refinement barriers when CTRL_REFINE==0!)
# ---------------------------------------------------------------------------
@traced
def run_front_and_indexer(
    lds_base,
    hidden_ptr,
    w_front_ptr,
    q_nw_ptr,
    kv_nw_ptr,
    w_mid_ptr,
    k_norm_w_ptr,
    k_norm_b_ptr,
    w_uk_t_ptr,
    idx_cache_ptr,
    idx_slots_ptr,
    idx_bt_ptr,
    seq_lens_ptr,
    mla_cache_ptr,
    mla_slots_ptr,
    sk_front_ptr,
    front_out_ptr,
    q_c_norm_ptr,
    q_nope_ptr,
    q_pe_ptr,
    ql_nope_ptr,
    q_payload_ptr,
    q_scales_ptr,
    weights_ptr,
    cand_buf_ptr,
    ovf_buf_ptr,
    tie_buf_ptr,
    hist_buf_ptr,
    idx_tab_ptr,
    topk_out_ptr,
    ctrl_ptr,
    stride_idx_blk,
    stride_mla_blk,
    stride_bt,
    max_blocks,
    num_blocks,
    m_rows,
    batch_size,
    next_n,
    eps_q_f32,
    eps_kv_f32,
    eps_idx_f32,
    weight_scale_f32,
    softmax_scale_f32,
    gen,
    target,
    bid,
    tid,
    wave,
    lane,
    *,
    M_PAD: int,
    MLA_BLOCK_SIZE: int,
    GRID_BLOCKS: int = BLOCKS,
    WRITE_Q_FP8: bool = False,
    WRITE_Q_PACKED_BF16: bool = False,
    HAS_VALS: bool = False,
    topk_vals_ptr=None,
    tie_vals_ptr=None,
    IDX_MODE: str = "auto",
):
    # 1a. w_front [5344, 7168] (Split-K=3 on 256 CTAs, Split-K=6 on 512 CTAs!)
    stage_w_front(
        lds_base,
        hidden_ptr,
        w_front_ptr,
        sk_front_ptr,
        front_out_ptr,
        ctrl_ptr,
        m_rows,
        bid,
        tid,
        wave,
        lane,
        M_PAD=M_PAD,
        GRID_BLOCKS=GRID_BLOCKS,
    )
    grid_barrier(ctrl_ptr, 0, target, tid, bid, bump_epoch_gen=gen)

    # 1b. Dual Q/KV RMSNorm + MLA KV pack + Indexer K/V pack + Dynamic Proportional Split Plan
    stage_norms_and_packs(
        lds_base,
        front_out_ptr,
        q_nw_ptr,
        kv_nw_ptr,
        q_c_norm_ptr,
        k_norm_w_ptr,
        k_norm_b_ptr,
        idx_cache_ptr,
        idx_slots_ptr,
        weights_ptr,
        mla_cache_ptr,
        mla_slots_ptr,
        seq_lens_ptr,
        idx_tab_ptr,
        ctrl_ptr,
        stride_idx_blk,
        stride_mla_blk,
        eps_q_f32,
        eps_kv_f32,
        eps_idx_f32,
        weight_scale_f32,
        softmax_scale_f32,
        m_rows,
        batch_size,
        next_n,
        bid,
        tid,
        wave,
        lane,
        MLA_BLOCK_SIZE=MLA_BLOCK_SIZE,
        GRID_BLOCKS=GRID_BLOCKS,
        HAS_VALS=HAS_VALS,
    )
    grid_barrier(ctrl_ptr, 1, target, tid, bid)

    # 2. w_mid [8704, 1536] (q_b + wq_index w/ fused MXFP4 Q quant!)
    stage_w_mid(
        lds_base,
        q_c_norm_ptr,
        w_mid_ptr,
        q_nope_ptr,
        q_pe_ptr,
        q_payload_ptr,
        q_scales_ptr,
        m_rows,
        bid,
        tid,
        wave,
        lane,
        M_PAD=M_PAD,
        GRID_BLOCKS=GRID_BLOCKS,
    )
    grid_barrier(ctrl_ptr, 2, target, tid, bid)

    # 3a. Per-Row Parallel Sample Threshold (CTAs 0..M-1) OVERLAPPED with W_UK (CTAs 64..255)!
    stage_sample_thresh(
        lds_base,
        q_payload_ptr,
        q_scales_ptr,
        weights_ptr,
        idx_cache_ptr,
        idx_bt_ptr,
        seq_lens_ptr,
        idx_tab_ptr,
        topk_out_ptr,
        stride_idx_blk,
        stride_bt,
        max_blocks,
        num_blocks,
        m_rows,
        next_n,
        bid,
        tid,
        wave,
        lane,
        HAS_VALS=HAS_VALS,
        topk_vals_ptr=topk_vals_ptr,
    )
    stage_w_uk(
        lds_base,
        q_nope_ptr,
        w_uk_t_ptr,
        ql_nope_ptr,
        m_rows,
        bid,
        wave,
        lane,
        M_PAD=M_PAD,
        WRITE_Q_FP8=WRITE_Q_FP8,
        WRITE_Q_PACKED_BF16=WRITE_Q_PACKED_BF16,
        q_pe_ptr=q_pe_ptr,
        q_fp8_ptr=ql_nope_ptr,
    )
    grid_barrier(ctrl_ptr, 3, target, tid, bid)

    # 3b. Pass 1 MXFP4 Indexer Sweep (ALL 256/512 CTAs, 1-TDM, 3-bank ring, fast float guard!)
    stage_indexer_pass1(
        lds_base,
        q_payload_ptr,
        q_scales_ptr,
        weights_ptr,
        idx_cache_ptr,
        idx_bt_ptr,
        seq_lens_ptr,
        cand_buf_ptr,
        ovf_buf_ptr,
        tie_buf_ptr,
        idx_tab_ptr,
        ctrl_ptr,
        stride_idx_blk,
        stride_bt,
        max_blocks,
        num_blocks,
        batch_size,
        next_n,
        bid,
        wave,
        lane,
        M_PAD=M_PAD,
        HAS_VALS=HAS_VALS,
        IDX_MODE=IDX_MODE,
    )
    grid_barrier(ctrl_ptr, 4, target, tid, bid)

    # 3c. Ultra-Fast In-CTA Exact Top-2048 Select (CTAs 0..M-1)
    stage_select_pass1(
        lds_base,
        cand_buf_ptr,
        ovf_buf_ptr,
        tie_buf_ptr,
        hist_buf_ptr,
        idx_tab_ptr,
        topk_out_ptr,
        ctrl_ptr,
        m_rows,
        next_n,
        bid,
        tid,
        wave,
        lane,
        HAS_VALS=HAS_VALS,
        topk_vals_ptr=topk_vals_ptr,
    )
    grid_barrier(ctrl_ptr, 5, target, tid, bid)

    # 3d. Rare Parallel 256-CTA Refinement (alternating slots 120/121 -> 100% race-free, 0 barriers when idle!)
    ctrl_rs = rsrc(ctrl_ptr)
    rf_cur = fx.Int32(
        bo.buffer_load(
            ctrl_rs, fx.Int32(120), vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
        )
    )
    if rf_cur != fx.Int32(0):
        rgen = fx.Int32(
            bo.buffer_load(
                ctrl_rs,
                fx.Int32(CTRL_REF_EPOCH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        rf_iter = fx.Int32(0)
        while (rf_iter < fx.Int32(10)) & (rf_cur != fx.Int32(0)):
            rtarget = (rgen + rf_iter + fx.Int32(1)) * fx.Int32(GRID_BLOCKS)
            nxt_slot = fx.Int32(120) + ((rf_iter + fx.Int32(1)) & fx.Int32(1))
            sh_bits = fx.Int32(0)
            stage_indexer_refine_pass(
                lds_base,
                q_payload_ptr,
                q_scales_ptr,
                weights_ptr,
                idx_cache_ptr,
                idx_bt_ptr,
                seq_lens_ptr,
                cand_buf_ptr,
                ovf_buf_ptr,
                tie_buf_ptr,
                hist_buf_ptr,
                idx_tab_ptr,
                ctrl_ptr,
                stride_idx_blk,
                stride_bt,
                max_blocks,
                num_blocks,
                batch_size,
                next_n,
                bid,
                wave,
                lane,
                sh_bits,
                nxt_slot,
                HAS_VALS=HAS_VALS,
                tie_vals_ptr=tie_vals_ptr,
            )
            grid_barrier(ctrl_ptr, 6, rtarget, tid, bid)
            stage_select_refine(
                lds_base,
                cand_buf_ptr,
                ovf_buf_ptr,
                tie_buf_ptr,
                hist_buf_ptr,
                idx_tab_ptr,
                topk_out_ptr,
                ctrl_ptr,
                m_rows,
                next_n,
                bid,
                tid,
                wave,
                lane,
                sh_bits,
                nxt_slot,
                HAS_VALS=HAS_VALS,
                topk_vals_ptr=topk_vals_ptr,
                tie_vals_ptr=tie_vals_ptr,
            )
            grid_barrier(ctrl_ptr, 7, rtarget, tid, bid)
            rf_iter = rf_iter + fx.Int32(1)
            rf_cur = fx.Int32(
                bo.buffer_load(
                    ctrl_rs, nxt_slot, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                )
            )
        if (bid == fx.Int32(0)) & (tid == fx.Int32(0)):
            bo.buffer_store(
                rgen + rf_iter,
                ctrl_rs,
                fx.Int32(CTRL_REF_EPOCH),
                cache_modifier=CPOL_DEV,
            )
