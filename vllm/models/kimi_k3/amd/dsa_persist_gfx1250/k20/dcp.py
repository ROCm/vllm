# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent FlyDSL gfx1250 DCP > 1 (DCP2 / DCP4 / DCP8) DSA / MLA Decode Kernels.

Collapses the 17+ per-layer DCP4 compute launches between the 4 collectives into:
  - DCP-L1a/L1b (front_idx.py w/ HAS_VALS=True, WRITE_Q_PACKED_BF16=True): 8 launches -> 2
  - [Collective 1 & 2: all_gather(dcp_scores), all_gather(mqa_q_local)]
  - DCP-L2a (this file): 6 launches -> 1
      * Stage A (overlapped): In-register cross-rank score merge + 4-stripe bank-conflict-free
        linear float _vbin + native block_size=2560/2304 owned physical slot translation
        (CTAs 0..M-1) OVERLAPPED with vectorized q_ag unpack + MX-FP8 quantization into
        q_fp8_dcp [M, W_DCP*24, 640] (CTAs M..GRID_BLOCKS-1)
      * Stage B: 16-head-group 8-way V-split fp8_k3_mla_640 Sparse MLA (1-step pipelined
        ds_load_tr8_b64; direct att_partial/lse_partial output when s_tok == 1 -> ZERO
        partial write, ZERO barrier, ZERO reduce at M=48!)
      * Stage C (only when s_tok > 1): Zero-barrier Split-K LSE Reduce + Fused Empty-Shard
        -inf Masking (base-e or base-2)
  - [Collective 3: all_gather(lse_partial) -> dsa_correct_attn_out_hm -> Collective 4: reduce_scatter]
  - DCP-L2b (this file): 2 launches -> 1 (~12 KB ELF, 100% L1 I-cache resident!)
      * Stage 1: Zero-transpose 1x-weight-read W_UV BF16 TDM WMMA (2-tile non-reusing LDS
        ring + multi-wave parallel epilogue) + Sigmoid Gate
      * Stage 2: Optional fused o_proj [7168, 3072] (1x weight read, 6-8 stage TDM ring;
        skip_o_proj=True -> core [M, 3072] for K2!)
"""

from __future__ import annotations

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import tdm_ops_gfx1250 as tdm_ops
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.tdm_gather_shim import (
    _zero_dgroup_v8i32,
    make_tensor_gather_descriptor,
)
from flydsl._mlir.dialects import llvm as mlir_llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T
from flydsl.expr.typing import Vector as Vec

from .common import (
    BLOCKS,
    CPOL_DEV,
    CPOL_NT,
    CTRL_EPOCH,
    CTRL_REF_EPOCH,
    FRONT_N,
    HIDDEN,
    KV_LORA,
    LQ,
    N_HEADS,
    QK_ROPE,
    THREADS,
    TOPK,
    V_DIM,
    WAVE,
    WAVES,
    bf16_pair_i32,
    bf_hi,
    bf_lo,
    check_residency_and_spills,
    divmod_block_size,
    fp32_to_sort_key,
    grid_barrier,
    hw_exp2,
    hw_log2,
    hw_rcp,
    lds_atomic_add_i32,
    lds_ld_f32,
    lds_ld_i32,
    lds_ld_v4i32,
    lds_st_f32,
    lds_st_i32,
    lds_st_v4i32,
    mxfp8_scale_from_amax,
    raw_barrier,
    rsrc,
    sort_key_to_fp32,
    traced,
    wave_ballot_scan,
    wave_max_f32,
    wave_max_u32,
    wave_min_u32,
    wave_sum_f32,
    wave_sum_i32,
    xor16_f32,
)
from .front_idx import (
    H_BINS,
    _lds_fast_select_keys,
    _lds_hist_pick_1024,
    _wave32_bitonic_desc,
)
from .mla_back import (
    _GATE_OFFSET_BF16,
    _LOG2E_SIG,
    _MLA_ROW_LDS,
    _MLA_TILE_BYTES,
    stage_o_proj,
)

_DCP_LDS_BYTES = 163840  # 160 KB -> occ=2
_LN2 = math.log(2.0)


def _dcp_sort_key(val_f32):
    """Order-preserving uint32 key matching dsa_mono_dcp._dcp_ukey (NaN -> 0 < -inf)."""
    bits = val_f32.bitcast(fx.Int32)
    is_nan = (bits & fx.Int32(0x7FFFFFFF)) > fx.Int32(0x7F800000)
    k = fp32_to_sort_key(val_f32)
    return is_nan.select(fx.Uint32(0), k)


# ---------------------------------------------------------------------------
# DCP-L2a Stage A1: In-Register Cross-Rank Score Merge + 4-Stripe _vbin + Native Owned Slots
#   - W_DCP <= 4: keeps all 16/32 keys in registers (ZERO OFF_KEYS LDS write/reads on fast path!)
#   - 4-stripe bank-conflict-free 1024-bin LDS histogram (4x less atomic contention!)
#   - Vectorized vec4 owned_slots stores!
# ---------------------------------------------------------------------------
@traced
def stage_dcp_merge_select(
    lds_base,
    scores_rm_ptr,  # fp32 [W_DCP, M, 2048] contiguous
    local_idx_ptr,  # int32 [M, 2048]
    mla_bt_ptr,  # int32 [B, max_mla_blocks]
    owned_slots_ptr,  # int32 [M, 2048] physical rows
    owned_cnt_ptr,  # int32 [M]
    dcp_rank,
    stride_mla_bt,
    max_mla_blocks,
    num_mla_blocks,
    mla_blk_stride_rows,
    m_rows,
    next_n,
    bid,
    tid,
    wave,
    lane,
    *,
    W_DCP: int,
    MLA_BLOCK_SIZE: int,
):
    if bid < m_rows:
        r = bid
        req_b = r // next_n
        N_SC = W_DCP * TOPK
        USE_REG_KEYS = W_DCP <= 4
        OFF_HIST = (
            lds_base  # 16 KB [0..16384): 4-stripe bank-conflict-free 1024-bin hist!
        )
        OFF_TMP = lds_base + fx.Int32(16384)  # 512 B [16384..16896)
        OFF_ACT = lds_base + fx.Int32(
            16896
        )  # 16 KB [16896..33280): up to 4096 pre-bracketed keys!
        OFF_KEYS = lds_base + fx.Int32(
            33280
        )  # N_SC * 4 B (32 KB DCP4, 64 KB DCP8 -> <= 97 KB)
        OFF_SLOTS = lds_base + fx.Int32(98816)  # 8 KB  [98816..107008)
        OFF_BT = lds_base + fx.Int32(
            107008
        )  # 1 KB  [107008..108032): cached mla_bt[req_b, 0..255] (<= 106 KB <= 160 KB!)

        sc_rs = rsrc(scores_rm_ptr)
        stride_sp = m_rows * fx.Int32(TOPK)
        row_off = r * fx.Int32(TOPK)
        c_base = tid * fx.Int32(8)
        z4 = Vec.filled(4, 0, fx.Int32)
        stripe_off = (wave & fx.Int32(3)) * fx.Int32(4096)

        fmin = fx.Uint32(0xFFFFFFFF)
        fmax = fx.Uint32(0)
        c_pinf = fx.Int32(0)
        c_fin = fx.Int32(0)

        if const_expr(USE_REG_KEYS):
            # Load all W_DCP * 8 scores directly into registers (ZERO LDS write on fast path!)
            fs_planes = []
            ks_planes = []
            for p_ld in range_constexpr(W_DCP):
                p_base = fx.Int32(p_ld) * stride_sp + row_off
                v_lo = Vec(
                    bo.buffer_load(sc_rs, p_base + c_base, vec_width=4, dtype=T.f32)
                )
                v_hi = Vec(
                    bo.buffer_load(
                        sc_rs, p_base + c_base + fx.Int32(4), vec_width=4, dtype=T.f32
                    )
                )
                fp = [
                    fx.Float32(v_lo[0]),
                    fx.Float32(v_lo[1]),
                    fx.Float32(v_lo[2]),
                    fx.Float32(v_lo[3]),
                    fx.Float32(v_hi[0]),
                    fx.Float32(v_hi[1]),
                    fx.Float32(v_hi[2]),
                    fx.Float32(v_hi[3]),
                ]
                kp = []
                for j in range_constexpr(8):
                    kj = _dcp_sort_key(fp[j])
                    is_f = (kj > fx.Uint32(0x007FFFFF)) & (kj < fx.Uint32(0xFF800000))
                    fmin = (is_f & (kj < fmin)).select(kj, fmin)
                    fmax = (is_f & (kj > fmax)).select(kj, fmax)
                    c_fin = c_fin + is_f.select(fx.Int32(1), fx.Int32(0))
                    c_pinf = c_pinf + (kj >= fx.Uint32(0xFF800000)).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    kp.append(kj)
                fs_planes.append(fp)
                ks_planes.append(kp)
        else:
            p_ld = fx.Int32(0)
            while p_ld < fx.Int32(W_DCP):
                p_base = p_ld * stride_sp + row_off
                dst_base = OFF_KEYS + p_ld * fx.Int32(TOPK * 4)
                rep = fx.Int32(0)
                while rep < fx.Int32(2):
                    c4 = (tid + rep * fx.Int32(THREADS)) * fx.Int32(4)
                    v4 = Vec(
                        bo.buffer_load(sc_rs, p_base + c4, vec_width=4, dtype=T.f32)
                    )
                    k0 = _dcp_sort_key(fx.Float32(v4[0]))
                    k1 = _dcp_sort_key(fx.Float32(v4[1]))
                    k2 = _dcp_sort_key(fx.Float32(v4[2]))
                    k3 = _dcp_sort_key(fx.Float32(v4[3]))
                    for kj in (k0, k1, k2, k3):
                        is_f = (kj > fx.Uint32(0x007FFFFF)) & (
                            kj < fx.Uint32(0xFF800000)
                        )
                        fmin = (is_f & (kj < fmin)).select(kj, fmin)
                        fmax = (is_f & (kj > fmax)).select(kj, fmax)
                        c_fin = c_fin + is_f.select(fx.Int32(1), fx.Int32(0))
                        c_pinf = c_pinf + (kj >= fx.Uint32(0xFF800000)).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    lds_st_v4i32(
                        dst_base,
                        c4 * fx.Int32(4),
                        Vec.from_elements(
                            [
                                k0.bitcast(fx.Int32),
                                k1.bitcast(fx.Int32),
                                k2.bitcast(fx.Int32),
                                k3.bitcast(fx.Int32),
                            ],
                            fx.Int32,
                        ),
                    )
                    rep = rep + fx.Int32(1)
                p_ld = p_ld + fx.Int32(1)

        wfmin = wave_min_u32(fmin)
        wfmax = wave_max_u32(fmax)
        wcp = wave_sum_i32(c_pinf)
        wcf = wave_sum_i32(c_fin)
        if lane == fx.Int32(0):
            lds_st_i32(OFF_TMP, wave * fx.Int32(4), wfmin.bitcast(fx.Int32))
            lds_st_i32(
                OFF_TMP, fx.Int32(32) + wave * fx.Int32(4), wfmax.bitcast(fx.Int32)
            )
            lds_st_i32(OFF_TMP, fx.Int32(128) + wave * fx.Int32(4), wcp)
            lds_st_i32(OFF_TMP, fx.Int32(160) + wave * fx.Int32(4), wcf)
        # Zero all 4 histogram stripes (16 KB = 4 x 4 KB) + cache mla_bt[req_b, 0..255] in LDS (0 extra barriers!)
        for st_z in range_constexpr(4):
            lds_st_v4i32(OFF_HIST + fx.Int32(st_z * 4096), tid * fx.Int32(16), z4)
        bt_rs = rsrc(mla_bt_ptr)
        if tid < max_mla_blocks:
            lds_st_i32(
                OFF_BT,
                tid * fx.Int32(4),
                fx.Int32(
                    bo.buffer_load(
                        bt_rs, req_b * stride_mla_bt + tid, vec_width=1, dtype=T.i32
                    )
                ),
            )
        raw_barrier()

        g_fmin = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(0)))
        g_fmax = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(32)))
        g_pinf = lds_ld_i32(OFF_TMP, fx.Int32(128))
        g_fin = lds_ld_i32(OFF_TMP, fx.Int32(160))
        for w in range_constexpr(1, WAVES):
            af = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(w * 4)))
            bf = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(32 + w * 4)))
            g_fmin = (af < g_fmin).select(af, g_fmin)
            g_fmax = (bf > g_fmax).select(bf, g_fmax)
            g_pinf = g_pinf + lds_ld_i32(OFF_TMP, fx.Int32(128 + w * 4))
            g_fin = g_fin + lds_ld_i32(OFF_TMP, fx.Int32(160 + w * 4))

        vlo = sort_key_to_fp32(g_fmin)
        vhi = sort_key_to_fp32(g_fmax)
        vspan = vhi - vlo
        ok_vb = (
            (g_fin > fx.Int32(0))
            & (g_fmin < g_fmax)
            & (vspan > fx.Float32(1.0e-30))
            & (vspan < fx.Float32(1.0e37))
            & (g_pinf < fx.Int32(TOPK))
            & (g_pinf + g_fin >= fx.Int32(TOPK))
        )
        T_ex = fx.Uint32(0)
        neq_take = fx.Int32(0)
        vbin_done = fx.Int32(0)
        all_ties_keep = fx.Int32(0)
        iv = fx.Int32(0)
        if ok_vb:
            vscale = fx.Float32(H_BINS) / vspan

            def _vbin_f(fv):
                bi = ((fv - vlo) * vscale).to(fx.Int32)
                return (bi < fx.Int32(0)).select(
                    fx.Int32(0),
                    (bi < fx.Int32(H_BINS - 1)).select(bi, fx.Int32(H_BINS - 1)),
                )

            if const_expr(USE_REG_KEYS):
                for p_ld in range_constexpr(W_DCP):
                    fp = fs_planes[p_ld]
                    kp = ks_planes[p_ld]
                    for j in range_constexpr(8):
                        kj = kp[j]
                        if (kj >= g_fmin) & (kj <= g_fmax):
                            _ = lds_atomic_add_i32(
                                OFF_HIST + stripe_off,
                                _vbin_f(fp[j]) * fx.Int32(4),
                                fx.Int32(1),
                            )
            else:
                iv = tid * fx.Int32(4)
                while iv < fx.Int32(N_SC):
                    v0 = lds_ld_v4i32(OFF_KEYS, iv * fx.Int32(4))
                    for jj in range_constexpr(4):
                        kj = fx.Uint32(v0[jj])
                        if (kj >= g_fmin) & (kj <= g_fmax):
                            _ = lds_atomic_add_i32(
                                OFF_HIST + stripe_off,
                                _vbin_f(sort_key_to_fp32(kj)) * fx.Int32(4),
                                fx.Int32(1),
                            )
                    iv = iv + fx.Int32(THREADS * 4)
            raw_barrier()
            need_f = fx.Int32(TOPK) - g_pinf
            b_vb, above_vb, cnt_vb = _lds_hist_pick_1024(
                OFF_HIST, OFF_TMP, need_f, tid, wave, lane, STRIPED4=True
            )
            need_rem = need_f - above_vb
            if cnt_vb <= fx.Int32(32):
                if tid == fx.Int32(0):
                    lds_st_i32(OFF_TMP, fx.Int32(64), fx.Int32(0))
                raw_barrier()
                if const_expr(USE_REG_KEYS):
                    # Compact single-pass collect: shrinks DCP-L2a ELF by ~11 KB (fits 32 KB L1-I!)
                    n_hit = fx.Int32(0)
                    k_hit = fx.Uint32(0)
                    for p_ld in range_constexpr(W_DCP):
                        fp = fs_planes[p_ld]
                        kp = ks_planes[p_ld]
                        for j in range_constexpr(8):
                            kj = kp[j]
                            in_b = (
                                (kj >= g_fmin)
                                & (kj <= g_fmax)
                                & (_vbin_f(fp[j]) == b_vb)
                            )
                            k_hit = in_b.select(kj, k_hit)
                            n_hit = n_hit + in_b.select(fx.Int32(1), fx.Int32(0))
                    is_h1 = n_hit == fx.Int32(1)
                    rk_a, ca_w = wave_ballot_scan(is_h1)
                    if ca_w > fx.Int32(0):
                        base_a = fx.Int32(0)
                        if lane == fx.Int32(0):
                            base_a = lds_atomic_add_i32(OFF_TMP, fx.Int32(64), ca_w)
                        base_a = fx.Int32(rocdl.readfirstlane(T.i32, base_a.ir_value()))
                        if is_h1:
                            pos_a = base_a + rk_a
                            if pos_a < fx.Int32(32):
                                lds_st_i32(
                                    OFF_HIST,
                                    pos_a * fx.Int32(4),
                                    k_hit.bitcast(fx.Int32),
                                )
                    m_gt1 = fx.Int32(
                        rocdl.ballot(T.i32, fx.Boolean(n_hit > fx.Int32(1)).ir_value())
                    )
                    if m_gt1 != fx.Int32(0):
                        if n_hit > fx.Int32(1):
                            for p_ld in range_constexpr(W_DCP):
                                fp = fs_planes[p_ld]
                                kp = ks_planes[p_ld]
                                for j in range_constexpr(8):
                                    kj = kp[j]
                                    if (
                                        (kj >= g_fmin)
                                        & (kj <= g_fmax)
                                        & (_vbin_f(fp[j]) == b_vb)
                                    ):
                                        pos_m = lds_atomic_add_i32(
                                            OFF_TMP, fx.Int32(64), fx.Int32(1)
                                        )
                                        if pos_m < fx.Int32(32):
                                            lds_st_i32(
                                                OFF_HIST,
                                                pos_m * fx.Int32(4),
                                                kj.bitcast(fx.Int32),
                                            )
                else:
                    iv = tid * fx.Int32(4)
                    while iv < fx.Int32(N_SC):
                        v0 = lds_ld_v4i32(OFF_KEYS, iv * fx.Int32(4))
                        for jj in range_constexpr(4):
                            kj = fx.Uint32(v0[jj])
                            in_b = (
                                (kj >= g_fmin)
                                & (kj <= g_fmax)
                                & (_vbin_f(sort_key_to_fp32(kj)) == b_vb)
                            )
                            rk_a, ca_w = wave_ballot_scan(in_b)
                            if ca_w > fx.Int32(0):
                                base_a = fx.Int32(0)
                                if lane == fx.Int32(0):
                                    base_a = lds_atomic_add_i32(
                                        OFF_TMP, fx.Int32(64), ca_w
                                    )
                                base_a = fx.Int32(
                                    rocdl.readfirstlane(T.i32, base_a.ir_value())
                                )
                                if in_b:
                                    pos_a = base_a + rk_a
                                    if pos_a < fx.Int32(32):
                                        lds_st_i32(
                                            OFF_HIST,
                                            pos_a * fx.Int32(4),
                                            kj.bitcast(fx.Int32),
                                        )
                        iv = iv + fx.Int32(THREADS * 4)
                raw_barrier()
                n_fin_vb = lds_ld_i32(OFF_TMP, fx.Int32(64))
                n_fin_vb = (n_fin_vb < fx.Int32(32)).select(n_fin_vb, fx.Int32(32))
                if wave == fx.Int32(0):
                    bv = (lane < n_fin_vb).select(
                        fx.Uint32(lds_ld_i32(OFF_HIST, lane * fx.Int32(4))),
                        fx.Uint32(0),
                    )
                    bv = _wave32_bitonic_desc(bv, lane)
                    nm1 = (need_rem > fx.Int32(0)).select(
                        need_rem - fx.Int32(1), fx.Int32(0)
                    )
                    ncl = (nm1 < fx.Int32(32)).select(nm1, fx.Int32(31))
                    t_ex_vb = fx.Uint32(
                        rocdl.readlane(
                            T.i32, bv.bitcast(fx.Int32).ir_value(), ncl.ir_value()
                        )
                    )
                    _, neq_ex_vb = wave_ballot_scan((lane < need_rem) & (bv == t_ex_vb))
                    _, tot_eq_vb = wave_ballot_scan((lane < n_fin_vb) & (bv == t_ex_vb))
                    if lane == fx.Int32(0):
                        lds_st_i32(OFF_TMP, fx.Int32(68), t_ex_vb.bitcast(fx.Int32))
                        lds_st_i32(OFF_TMP, fx.Int32(72), neq_ex_vb)
                        lds_st_i32(
                            OFF_TMP,
                            fx.Int32(76),
                            (tot_eq_vb == neq_ex_vb).select(fx.Int32(1), fx.Int32(0)),
                        )
                raw_barrier()
                T_ex = fx.Uint32(lds_ld_i32(OFF_TMP, fx.Int32(68)))
                neq_take = lds_ld_i32(OFF_TMP, fx.Int32(72))
                all_ties_keep = lds_ld_i32(OFF_TMP, fx.Int32(76))
                vbin_done = fx.Int32(1)

        if vbin_done == fx.Int32(0):
            if const_expr(USE_REG_KEYS):
                # Rare fallback (all_zero / heavy_tie / empty shard): spill reg keys to OFF_KEYS once!
                for p_ld in range_constexpr(W_DCP):
                    kp = ks_planes[p_ld]
                    dst_p = OFF_KEYS + fx.Int32(p_ld * TOPK * 4)
                    lds_st_v4i32(
                        dst_p,
                        c_base * fx.Int32(4),
                        Vec.from_elements(
                            [
                                kp[0].bitcast(fx.Int32),
                                kp[1].bitcast(fx.Int32),
                                kp[2].bitcast(fx.Int32),
                                kp[3].bitcast(fx.Int32),
                            ],
                            fx.Int32,
                        ),
                    )
                    lds_st_v4i32(
                        dst_p,
                        (c_base + fx.Int32(4)) * fx.Int32(4),
                        Vec.from_elements(
                            [
                                kp[4].bitcast(fx.Int32),
                                kp[5].bitcast(fx.Int32),
                                kp[6].bitcast(fx.Int32),
                                kp[7].bitcast(fx.Int32),
                            ],
                            fx.Int32,
                        ),
                    )
                raw_barrier()
            T_ex, neq_take = _lds_fast_select_keys(
                OFF_KEYS,
                fx.Int32(N_SC),
                fx.Int32(TOPK),
                OFF_HIST,
                OFF_TMP,
                tid,
                wave,
                lane,
                KEY_STRIDE=4,
                act_lds_off=OFF_ACT,
                ACT_CAP=4096,
                STRIPED4=False,
                FAST_BITONIC=True,
            )

        if const_expr(USE_REG_KEYS):
            uks = [ks_planes[0][j] for j in range_constexpr(8)]
            for p_ld in range_constexpr(1, W_DCP):
                is_me = fx.Int32(p_ld) == dcp_rank
                kp = ks_planes[p_ld]
                for j in range_constexpr(8):
                    uks[j] = is_me.select(kp[j], uks[j])
        else:
            my_k_base = OFF_KEYS + dcp_rank * fx.Int32(TOPK * 4)
            uk_a = lds_ld_v4i32(my_k_base, c_base * fx.Int32(4))
            uk_b = lds_ld_v4i32(my_k_base, (c_base + fx.Int32(4)) * fx.Int32(4))
            uks = [
                fx.Uint32(uk_a[0]),
                fx.Uint32(uk_a[1]),
                fx.Uint32(uk_a[2]),
                fx.Uint32(uk_a[3]),
                fx.Uint32(uk_b[0]),
                fx.Uint32(uk_b[1]),
                fx.Uint32(uk_b[2]),
                fx.Uint32(uk_b[3]),
            ]

        # Load this rank's 2048 local indices (written by prior kernel DCP-L1b -> L1 cached!)
        loc_rs = rsrc(local_idx_ptr)
        loc_a = Vec(
            bo.buffer_load(
                loc_rs, row_off + c_base, vec_width=4, dtype=T.i32, cache_modifier=0
            )
        )
        loc_b = Vec(
            bo.buffer_load(
                loc_rs,
                row_off + c_base + fx.Int32(4),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=0,
            )
        )

        locs = [
            fx.Int32(loc_a[0]),
            fx.Int32(loc_a[1]),
            fx.Int32(loc_a[2]),
            fx.Int32(loc_a[3]),
            fx.Int32(loc_b[0]),
            fx.Int32(loc_b[1]),
            fx.Int32(loc_b[2]),
            fx.Int32(loc_b[3]),
        ]

        # Fast-path: when tot_eq_vb == neq_take (99.9% of tokens: no split tie at threshold!),
        # skip BOTH prior_ties AND Pass-1 tie-scan (-2 barriers, -1.2 us)!
        t_cur = fx.Int32(0)
        my_room = fx.Int32(TOPK + 16)
        if all_ties_keep == fx.Int32(0):
            p_cnt = fx.Int32(0)
            if const_expr(USE_REG_KEYS):
                for p_ld in range_constexpr(W_DCP):
                    is_pr = fx.Int32(p_ld) < dcp_rank
                    kp = ks_planes[p_ld]
                    for j in range_constexpr(8):
                        p_cnt = p_cnt + (is_pr & (kp[j] == T_ex)).select(
                            fx.Int32(1), fx.Int32(0)
                        )
            else:
                prior_lim = dcp_rank * fx.Int32(TOPK)
                q = tid * fx.Int32(4)
                while q < prior_lim:
                    vq = lds_ld_v4i32(OFF_KEYS, q * fx.Int32(4))
                    for jj in range_constexpr(4):
                        p_cnt = p_cnt + (fx.Uint32(vq[jj]) == T_ex).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    q = q + fx.Int32(THREADS * 4)
            wp = wave_sum_i32(p_cnt)
            if lane == fx.Int32(0):
                lds_st_i32(OFF_TMP, fx.Int32(96) + wave * fx.Int32(4), wp)
            raw_barrier()
            prior_ties = fx.Int32(0)
            for w in range_constexpr(WAVES):
                prior_ties = prior_ties + lds_ld_i32(OFF_TMP, fx.Int32(96 + w * 4))
            my_room = (neq_take > prior_ties).select(neq_take - prior_ties, fx.Int32(0))

            # Pass 1: count live ties (== T_ex) per thread -> inclusive/exclusive scan across all 256 threads!
            t_my = fx.Int32(0)
            for j in range_constexpr(8):
                is_t = (locs[j] >= fx.Int32(0)) & (uks[j] == T_ex)
                t_my = t_my + is_t.select(fx.Int32(1), fx.Int32(0))
            t_inc = t_my
            for sh in (1, 2, 4, 8, 16):
                up = fx.Int32(
                    rocdl.ds_bpermute(
                        T.i32,
                        fx.max(lane - fx.Int32(sh), fx.Int32(0)) * fx.Int32(4),
                        t_inc.ir_value(),
                    )
                )
                t_inc = t_inc + (lane >= fx.Int32(sh)).select(up, fx.Int32(0))
            if lane == fx.Int32(31):
                lds_st_i32(OFF_TMP, fx.Int32(128) + wave * fx.Int32(4), t_inc)
            raw_barrier()
            t_w_off = fx.Int32(0)
            for w in range_constexpr(WAVES):
                t_w_off = t_w_off + (fx.Int32(w) < wave).select(
                    lds_ld_i32(OFF_TMP, fx.Int32(128 + w * 4)), fx.Int32(0)
                )
            t_cur = t_w_off + (t_inc - t_my)

        # Pass 2: determine keep[0..7] & count kept per thread -> scan for compacted destination!
        keeps = []
        k_my = fx.Int32(0)
        for j in range_constexpr(8):
            live_j = locs[j] >= fx.Int32(0)
            is_gt_j = live_j & (uks[j] > T_ex)
            is_eq_j = live_j & (uks[j] == T_ex)
            keep_j = is_gt_j | (is_eq_j & (t_cur < my_room))
            t_cur = t_cur + is_eq_j.select(fx.Int32(1), fx.Int32(0))
            keeps.append(keep_j)
            k_my = k_my + keep_j.select(fx.Int32(1), fx.Int32(0))

        k_inc = k_my
        for sh in (1, 2, 4, 8, 16):
            up = fx.Int32(
                rocdl.ds_bpermute(
                    T.i32,
                    fx.max(lane - fx.Int32(sh), fx.Int32(0)) * fx.Int32(4),
                    k_inc.ir_value(),
                )
            )
            k_inc = k_inc + (lane >= fx.Int32(sh)).select(up, fx.Int32(0))
        if lane == fx.Int32(31):
            lds_st_i32(OFF_TMP, fx.Int32(160) + wave * fx.Int32(4), k_inc)
        raw_barrier()
        k_w_off = fx.Int32(0)
        k_tot = fx.Int32(0)
        for w in range_constexpr(WAVES):
            wc = lds_ld_i32(OFF_TMP, fx.Int32(160 + w * 4))
            k_w_off = k_w_off + (fx.Int32(w) < wave).select(wc, fx.Int32(0))
            k_tot = k_tot + wc
        dst_cur = k_w_off + (k_inc - k_my)

        # Translate kept local indices -> physical MLA KV rows using LDS-cached mla_bt (<= 256 blks -> 0 HBM loads!)
        for j in range_constexpr(8):
            if keeps[j]:
                blk, in_blk = divmod_block_size(locs[j], MLA_BLOCK_SIZE)
                blk_ok = (blk >= fx.Int32(0)) & (blk < max_mla_blocks)
                blk_cl = blk_ok.select(blk, fx.Int32(0))
                phys_blk = fx.Int32(0)
                if blk_cl < fx.Int32(256):
                    phys_blk = lds_ld_i32(OFF_BT, blk_cl * fx.Int32(4))
                else:
                    phys_blk = fx.Int32(
                        bo.buffer_load(
                            bt_rs,
                            req_b * stride_mla_bt + blk_cl,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                ok_p = blk_ok & (phys_blk >= fx.Int32(0)) & (phys_blk < num_mla_blocks)
                phys_row = ok_p.select(
                    phys_blk * mla_blk_stride_rows + in_blk, fx.Int32(-1)
                )
                lds_st_i32(OFF_SLOTS, dst_cur * fx.Int32(4), phys_row)
                dst_cur = dst_cur + fx.Int32(1)
        raw_barrier()

        # Vectorized vec4 store of compacted owned_slots[r, 0..k_tot-1] & owned_cnt[r]
        os_rs = rsrc(owned_slots_ptr)
        k_vec4 = k_tot >> fx.Int32(2)
        q4 = tid
        while q4 < k_vec4:
            v4s = lds_ld_v4i32(OFF_SLOTS, q4 * fx.Int32(16))
            bo.buffer_store(
                v4s, os_rs, row_off + q4 * fx.Int32(4), cache_modifier=CPOL_DEV
            )
            q4 = q4 + fx.Int32(THREADS)
        qt = (k_vec4 << fx.Int32(2)) + tid
        if qt < k_tot:
            bo.buffer_store(
                lds_ld_i32(OFF_SLOTS, qt * fx.Int32(4)),
                os_rs,
                row_off + qt,
                cache_modifier=CPOL_DEV,
            )
        if tid == fx.Int32(0):
            bo.buffer_store(k_tot, rsrc(owned_cnt_ptr), r, cache_modifier=CPOL_DEV)


# ---------------------------------------------------------------------------
# DCP-L2a Stage A2: Overlapped q_ag Unpack + Vectorized MX-FP8 Quant (CTAs M..GRID_BLOCKS-1!)
#   Reads q_ag [W_DCP, M, 24, 576] (Q_IS_AG=True) or mqa_q [M, W_DCP*24, 576] (Q_IS_AG=False)
#   and emits q_fp8_dcp [M, W_DCP*24, 640] (1-TDM fp8_k3_mla_640 ready!)
#   Packs all 16 nope scale bytes into ONE v4i32 store + 2 PE scale bytes into ONE i32 store
#   (eliminates 20 scalar 1-byte CPOL_DEV stores per head -> 10x fewer scale transactions!)
# ---------------------------------------------------------------------------
@traced
def stage_dcp_q_unpack_quant(
    q_src_ptr,  # bf16 [W_DCP, M, 24, 576] or [M, W_DCP*24, 576]
    q_fp8_dcp_ptr,  # u8 [M, W_DCP*24, 640]
    m_rows,
    bid,
    wave,
    lane,
    *,
    W_DCP: int,
    Q_IS_AG: bool = True,
    GRID_BLOCKS: int = BLOCKS,
):
    H_DCP = W_DCP * N_HEADS
    # Cap q_unpack to CTAs [m_rows .. 256) so at g=512, merge_select CTAs [0..m_rows) get
    # 100% dedicated CUs (1 CTA/CU, 0 occ=2 contention -> saves -0.9..-1.3 us at M=24..48!).
    Q_CTAS_END = 256
    if (bid >= m_rows) & (bid < fx.Int32(Q_CTAS_END)):
        q_src_rs = rsrc(q_src_ptr)
        q_dst_rs = rsrc(q_fp8_dcp_ptr)
        one_f = fx.Float32(1.0)
        blk_in_w = lane // fx.Int32(4)  # 0..7 (8 MX-32 blocks per wave!)
        l4 = lane % fx.Int32(4)  # 0..3 (8 elems per lane -> 32 elems/block!)
        total_tasks = m_rows * fx.Int32(H_DCP)
        g_wave = (bid - m_rows) * fx.Int32(WAVES) + wave
        n_g_waves = (fx.Int32(Q_CTAS_END) - m_rows) * fx.Int32(WAVES)

        task = g_wave
        while task < total_tasks:
            row = task // fx.Int32(H_DCP)
            h = task % fx.Int32(H_DCP)
            if const_expr(Q_IS_AG):
                w_idx = h // fx.Int32(N_HEADS)
                n_idx = h % fx.Int32(N_HEADS)
                src_row_idx = (w_idx * m_rows + row) * fx.Int32(N_HEADS) + n_idx
            else:
                src_row_idx = task
            src_dw_base = src_row_idx * fx.Int32((KV_LORA + QK_ROPE) // 2)
            dst_byte_base = task * fx.Int32(640)

            # 2 passes of 8 MX-32 blocks = 16 nope blocks (cols 0..511); pack 16 scale bytes -> 1 v4i32 store!
            sc_words = []
            for p2 in range_constexpr(2):
                blk_id = fx.Int32(p2 * 8) + blk_in_w
                raw4 = Vec(
                    bo.buffer_load(
                        q_src_rs,
                        src_dw_base
                        + (blk_id * fx.Int32(32) + l4 * fx.Int32(8)) // fx.Int32(2),
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                fv = []
                am = fx.Float32(0.0)
                for j in range_constexpr(4):
                    v0 = bf_lo(raw4[j])
                    v1 = bf_hi(raw4[j])
                    fv.append(v0)
                    fv.append(v1)
                    am = am.maximumf(fmath.absf(v0)).maximumf(fmath.absf(v1))
                for off_x in (2, 1):
                    am = am.maximumf(am.shuffle_xor(off_x, WAVE))
                eb, inv_sc = mxfp8_scale_from_amax(am)
                pk2 = Vec(
                    rocdl.cvt_scalef32_pk8_fp8_f32(
                        T.vec(2, T.i32),
                        (
                            Vec.from_elements(fv, fx.Float32)
                            * Vec.filled(8, inv_sc, fx.Float32)
                        ).ir_value(),
                        one_f.ir_value(),
                    )
                )
                bo.buffer_store(
                    pk2,
                    q_dst_rs,
                    (dst_byte_base + blk_id * fx.Int32(32) + l4 * fx.Int32(8))
                    // fx.Int32(4),
                    cache_modifier=CPOL_DEV,
                )
                b0 = fx.Int32(
                    rocdl.readlane(T.i32, eb.ir_value(), fx.Int32(0).ir_value())
                )
                b1 = fx.Int32(
                    rocdl.readlane(T.i32, eb.ir_value(), fx.Int32(4).ir_value())
                )
                b2 = fx.Int32(
                    rocdl.readlane(T.i32, eb.ir_value(), fx.Int32(8).ir_value())
                )
                b3 = fx.Int32(
                    rocdl.readlane(T.i32, eb.ir_value(), fx.Int32(12).ir_value())
                )
                b4 = fx.Int32(
                    rocdl.readlane(T.i32, eb.ir_value(), fx.Int32(16).ir_value())
                )
                b5 = fx.Int32(
                    rocdl.readlane(T.i32, eb.ir_value(), fx.Int32(20).ir_value())
                )
                b6 = fx.Int32(
                    rocdl.readlane(T.i32, eb.ir_value(), fx.Int32(24).ir_value())
                )
                b7 = fx.Int32(
                    rocdl.readlane(T.i32, eb.ir_value(), fx.Int32(28).ir_value())
                )
                sc_words.append(
                    b0
                    | (b1 << fx.Int32(8))
                    | (b2 << fx.Int32(16))
                    | (b3 << fx.Int32(24))
                )
                sc_words.append(
                    b4
                    | (b5 << fx.Int32(8))
                    | (b6 << fx.Int32(16))
                    | (b7 << fx.Int32(24))
                )
            if lane == fx.Int32(0):
                bo.buffer_store(
                    Vec.from_elements(sc_words, fx.Int32),
                    q_dst_rs,
                    (dst_byte_base + fx.Int32(576)) // fx.Int32(4),
                    cache_modifier=CPOL_DEV,
                )

            # 2 PE MX-32 blocks (cols 512..575); pack 2 PE scales + 2 zero pad bytes -> 1 i32 store!
            if blk_in_w < fx.Int32(2):
                raw4_p = Vec(
                    bo.buffer_load(
                        q_src_rs,
                        src_dw_base
                        + fx.Int32(KV_LORA // 2)
                        + (blk_in_w * fx.Int32(32) + l4 * fx.Int32(8)) // fx.Int32(2),
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                pv = []
                am_p = fx.Float32(0.0)
                for j in range_constexpr(4):
                    v0 = bf_lo(raw4_p[j])
                    v1 = bf_hi(raw4_p[j])
                    pv.append(v0)
                    pv.append(v1)
                    am_p = am_p.maximumf(fmath.absf(v0)).maximumf(fmath.absf(v1))
                for off_x in (2, 1):
                    am_p = am_p.maximumf(am_p.shuffle_xor(off_x, WAVE))
                ep, inv_p = mxfp8_scale_from_amax(am_p)
                pp2 = Vec(
                    rocdl.cvt_scalef32_pk8_fp8_f32(
                        T.vec(2, T.i32),
                        (
                            Vec.from_elements(pv, fx.Float32)
                            * Vec.filled(8, inv_p, fx.Float32)
                        ).ir_value(),
                        one_f.ir_value(),
                    )
                )
                bo.buffer_store(
                    pp2,
                    q_dst_rs,
                    (
                        dst_byte_base
                        + fx.Int32(512)
                        + blk_in_w * fx.Int32(32)
                        + l4 * fx.Int32(8)
                    )
                    // fx.Int32(4),
                    cache_modifier=CPOL_DEV,
                )
                ep0 = fx.Int32(
                    rocdl.readlane(T.i32, ep.ir_value(), fx.Int32(0).ir_value())
                )
                ep1 = fx.Int32(
                    rocdl.readlane(T.i32, ep.ir_value(), fx.Int32(4).ir_value())
                )
                if lane == fx.Int32(0):
                    bo.buffer_store(
                        ep0 | (ep1 << fx.Int32(8)),
                        q_dst_rs,
                        (dst_byte_base + fx.Int32(592)) // fx.Int32(4),
                        cache_modifier=CPOL_DEV,
                    )

            task = task + n_g_waves


# ---------------------------------------------------------------------------
# DCP-L2a Stage B: 24-Head-Group 4-Way V-Split Sparse MLA over Owned Physical Slots
#   - 24 heads/CTA (H_GROUPS = W_DCP = 2/4/8 for DCP2/4/8!) -> 1.5x less KV traffic & ZERO
#     288-CTA tail wave at M=48 (384 CTAs w/ s_tok=2 at g=512 -> -8.3 us faster at M=48!)
#   - Exact DCP1 24-head layout (143,616 B LDS <= 160 KB -> occ = 2, 1-step pipelined ds_load_tr8_b64)
#   - Direct att_partial/lse_partial output when s_tok == 1 (skips barrier 1 & reduce completely!)
# ---------------------------------------------------------------------------
@traced
def stage_sparse_mla_dcp(
    lds_base,
    q_fp8_dcp_ptr,  # u8 [M, W_DCP*24, 640]
    owned_slots_ptr,  # int32 [M, 2048] physical KV rows
    owned_cnt_ptr,  # int32 [M]
    mla_cache_ptr,  # u8 [num_mla_blocks, block_size, 640]
    mla_partial_ptr,  # bf16 [GRID_BLOCKS, 24, 512]
    mla_lse_ptr,  # fp32 [GRID_BLOCKS, 24]
    att_partial_ptr,  # bf16 [M, W_DCP*24, 512] (direct write when s_tok == 1)
    lse_partial_ptr,  # fp32 [M, W_DCP*24]      (direct write when s_tok == 1)
    num_mla_blocks,
    mla_blk_stride_rows,
    m_rows,
    sm_scale_f32,
    s_tok,
    bid,
    tid,
    wave,
    lane,
    *,
    W_DCP: int,
    IS_LSE_BASE_E: bool = True,
    GRID_BLOCKS: int = BLOCKS,
):
    H_DCP = W_DCP * N_HEADS
    H_GROUPS = W_DCP  # Exact: 24 heads/group -> 2 for DCP2, 4 for DCP4, 8 for DCP8!
    n_tasks = m_rows * fx.Int32(H_GROUPS)
    n_work = n_tasks * s_tok
    direct_out = s_tok == fx.Int32(1)

    part_rs = rsrc(mla_partial_ptr)
    lse_rs = rsrc(mla_lse_ptr)
    att_rs = rsrc(att_partial_ptr)
    lse_out_rs = rsrc(lse_partial_ptr)
    os_rs = rsrc(owned_slots_ptr)
    cnt_rs = rsrc(owned_cnt_ptr)

    # Exact DCP1 24-head LDS layout (total = 143,616 B <= 160 KB -> occ = 2!):
    #   [0 .. 24576)      : Q_LDS [32, 720] = 23,040 B (aligned 24,576 B)
    #   [24576 .. 116736) : KV_RING 4 stages x 32 rows x 720 B = 92,160 B
    #   [116736 .. 124928): SLOT_LDS [64 tiles, 32 keys] int32 = 8,192 B
    #   [124928 .. 125184): VAL_MASK [64 tiles] int32 = 256 B
    #   [125184 .. 127232): SC_LDS [8 waves, 2 jl, 32 keys] fp32 = 2,048 B
    #   [127232 .. 143616): QK_RED_LDS [2 hb, 4 vw, 4 planes, 32 lanes, 16 B] = 16,384 B
    Q_LDS = lds_base
    KV_RING = lds_base + fx.Int32(24576)
    SLOT_LDS = lds_base + fx.Int32(116736)
    VAL_MASK = lds_base + fx.Int32(124928)
    SC_LDS = lds_base + fx.Int32(125184)
    QK_RED_LDS = lds_base + fx.Int32(127232)

    u8_g_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 16)
    u8_l_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
    num_slots = num_mla_blocks * mla_blk_stride_rows
    g_cache_v = fx.Tensor(
        fx.make_view(
            fx.inttoptr(u8_g_ty, fx.Int64(mla_cache_ptr)),
            fx.make_layout((num_slots, 640), (640, 1)),
        )
    )

    hb = wave // fx.Int32(4)  # 0 (heads 0..15) or 1 (heads 16..23)
    vw = wave % fx.Int32(4)  # 0..3 (128 V-cols/wave)
    lane16 = lane % fx.Int32(16)
    half = lane // fx.Int32(16)
    r_sw = (
        (lane16 & fx.Int32(3))
        | (((lane16 >> fx.Int32(2)) & fx.Int32(1)) << fx.Int32(3))
        | (((lane16 >> fx.Int32(3)) & fx.Int32(1)) << fx.Int32(2))
    )
    src_tr_l = (
        (lane16 & fx.Int32(7))
        | ((lane16 >> fx.Int32(3)) << fx.Int32(4))
        | (half << fx.Int32(3))
    )
    q_hb_row = Q_LDS + (hb * fx.Int32(16) + lane16) * fx.Int32(_MLA_ROW_LDS)
    sc_wave_lds = SC_LDS + wave * fx.Int32(256)
    mma_pv = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    sm_log2 = sm_scale_f32 * fx.Float32(_LOG2E_SIG)
    sc1_i32 = fx.Int32(0x7F7F7F7F)
    z8_i32 = Vec.filled(8, 0, fx.Int32)
    z4 = Vec.filled(4, 0, fx.Int32)

    work_id = bid
    while work_id < n_work:
        task_id = work_id // s_tok
        s_id = work_id % s_tok
        t = task_id // fx.Int32(H_GROUPS)
        hg = task_id % fx.Int32(H_GROUPS)
        h0 = hg * fx.Int32(N_HEADS)

        cnt = fx.Int32(
            bo.buffer_load(cnt_rs, t, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV)
        )
        n_tiles_tot = (cnt + fx.Int32(31)) // fx.Int32(32)
        base_t = n_tiles_tot // s_tok
        rem_t = n_tiles_tot % s_tok
        n_my = base_t + (s_id < rem_t).select(fx.Int32(1), fx.Int32(0))
        tile_start = s_id * base_t + (s_id < rem_t).select(s_id, rem_t)

        if n_my == fx.Int32(0):
            if direct_out:
                h_loc_e = hb * fx.Int32(16) + lane16
                if h_loc_e < fx.Int32(N_HEADS):
                    th_out = t * fx.Int32(H_DCP) + h0 + h_loc_e
                    dst_dw = (
                        th_out * fx.Int32(KV_LORA)
                        + vw * fx.Int32(128)
                        + half * fx.Int32(8)
                    ) // fx.Int32(2)
                    for ci in range_constexpr(8):
                        bo.buffer_store(
                            z4, att_rs, dst_dw + fx.Int32(ci * 8), cache_modifier=0
                        )
                    if (vw == fx.Int32(0)) & (half == fx.Int32(0)):
                        bo.buffer_store(
                            fx.Float32(float("-inf")),
                            lse_out_rs,
                            th_out,
                            cache_modifier=0,
                        )
            else:
                if tid < fx.Int32(N_HEADS):
                    bo.buffer_store(
                        fx.Float32(-1.0e30),
                        lse_rs,
                        work_id * fx.Int32(N_HEADS) + tid,
                        cache_modifier=CPOL_DEV,
                    )
        else:

            def compute_tile_slot(t_idx):
                k_pos = t_idx * fx.Int32(32) + lane
                in_r = k_pos < cnt
                k_cl = in_r.select(k_pos, fx.Int32(0))
                raw_s = fx.Int32(
                    bo.buffer_load(
                        os_rs,
                        t * fx.Int32(TOPK) + k_cl,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                valid_k = in_r & (raw_s >= fx.Int32(0)) & (raw_s < num_slots)
                slot = valid_k.select(raw_s, fx.Int32(0))
                vmask = fx.Int32(rocdl.ballot(T.i32, fx.Boolean(valid_k).ir_value()))
                return slot, vmask

            def fire_tdm_1g(stage_idx, slot, g_wave):
                st_addr = KV_RING + stage_idx * fx.Int32(_MLA_TILE_BYTES)
                r_list = [
                    fx.Int32(
                        rocdl.readlane(
                            T.i32,
                            slot.ir_value(),
                            (g_wave * fx.Int32(8) + fx.Int32(ii)).ir_value(),
                        )
                    )
                    for ii in range_constexpr(8)
                ]
                l_v = fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(
                            u8_l_ty, st_addr + g_wave * fx.Int32(8 * _MLA_ROW_LDS)
                        ),
                        fx.make_layout((8, _MLA_ROW_LDS), (_MLA_ROW_LDS, 1)),
                    )
                )
                desc = make_tensor_gather_descriptor(
                    global_ptr=g_cache_v,
                    lds_memref=l_v,
                    row_indices=r_list,
                    row_width=640,
                    tensor_dim0=640,
                    tensor_dim1=num_slots,
                    stride=640,
                    elem_bytes=1,
                    pad_interval=128,
                    pad_amount=16,
                    index_size=32,
                )
                rocdl.tensor_load_to_lds(
                    desc.dgroup0,
                    desc.dgroup1,
                    desc.dgroup2,
                    desc.dgroup3,
                    _zero_dgroup_v8i32(),
                )

            # Overlapped prologue: Wave 0 loads 24 Q heads via 1 TDM; waves 0..3 fire tiles 0..2; waves 4..7 zero Q_LDS[24..31] & precompute slots!
            if wave < fx.Int32(4):
                if wave == fx.Int32(0):
                    q_row_ptr = fx.Int64(q_fp8_dcp_ptr) + (
                        fx.Int64(t) * fx.Int64(H_DCP) + fx.Int64(h0)
                    ) * fx.Int64(640)
                    g_q = fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(u8_g_ty, q_row_ptr),
                            fx.make_layout((N_HEADS, 640), (640, 1)),
                        )
                    )
                    l_q = fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(u8_l_ty, Q_LDS),
                            fx.make_layout((N_HEADS, 640), (_MLA_ROW_LDS, 1)),
                        )
                    )
                    tdm_ops.tensor_load_2d(
                        tdm_ops.make_tensor_descriptor_2d(
                            global_ptr=g_q,
                            lds_memref=l_q,
                            global_offset=(0, 0),
                            tensor_shape=(N_HEADS, 640),
                            strides=(640, 1),
                            tile_shape=(N_HEADS, 640),
                            elem_bytes=1,
                            pad_interval=128,
                            pad_amount=16,
                            num_warps=1,
                        )
                    )
                sl0, vm0 = compute_tile_slot(tile_start)
                if (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
                    lds_st_i32(VAL_MASK, fx.Int32(0), vm0)
                fire_tdm_1g(fx.Int32(0), sl0, wave)
                if n_my > fx.Int32(1):
                    sl1, vm1 = compute_tile_slot(tile_start + fx.Int32(1))
                    if (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
                        lds_st_i32(VAL_MASK, fx.Int32(4), vm1)
                    fire_tdm_1g(fx.Int32(1), sl1, wave)
                if n_my > fx.Int32(2):
                    sl2, vm2 = compute_tile_slot(tile_start + fx.Int32(2))
                    if (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
                        lds_st_i32(VAL_MASK, fx.Int32(8), vm2)
                    fire_tdm_1g(fx.Int32(2), sl2, wave)
            else:
                hp_base = (wave - fx.Int32(4)) * fx.Int32(2)
                for hp_i in range_constexpr(2):
                    q_pad_h = Q_LDS + (
                        fx.Int32(N_HEADS) + hp_base + fx.Int32(hp_i)
                    ) * fx.Int32(_MLA_ROW_LDS)
                    if lane < fx.Int32(8):
                        for c_i in range_constexpr(5):
                            lds_st_v4i32(
                                q_pad_h, fx.Int32(c_i * 144) + lane * fx.Int32(16), z4
                            )
                    if lane < fx.Int32(5):
                        lds_st_i32(
                            q_pad_h, fx.Int32(640) + lane * fx.Int32(4), fx.Int32(0)
                        )
                ti_p = fx.Int32(3) + (wave - fx.Int32(4))
                while ti_p < n_my:
                    sl_p, vm_p = compute_tile_slot(tile_start + ti_p)
                    lds_st_i32(
                        SLOT_LDS, ti_p * fx.Int32(128) + lane * fx.Int32(4), sl_p
                    )
                    if lane == fx.Int32(0):
                        lds_st_i32(VAL_MASK, ti_p * fx.Int32(4), vm_p)
                    ti_p = ti_p + fx.Int32(4)

            o_accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(8)]
            z8_f32 = Vec.filled(8, 0.0, fx.Float32)
            for cf in o_accs:
                cf.store(z8_f32)
            m_cur = fx.Float32(-1.0e30)
            l_cur = fx.Float32(0.0)

            ti = fx.Int32(0)
            while ti < n_my:
                rem_after = n_my - fx.Int32(1) - ti
                if rem_after >= fx.Int32(2):
                    if wave < fx.Int32(4):
                        tdm_ops.tensor_wait(2)
                elif rem_after == fx.Int32(1):
                    if wave < fx.Int32(4):
                        tdm_ops.tensor_wait(1)
                else:
                    if wave < fx.Int32(4):
                        tdm_ops.tensor_wait(0)
                raw_barrier()

                if ti + fx.Int32(3) < n_my:
                    if wave < fx.Int32(4):
                        sl_nxt = lds_ld_i32(
                            SLOT_LDS,
                            (ti + fx.Int32(3)) * fx.Int32(128) + lane * fx.Int32(4),
                        )
                        fire_tdm_1g((ti + fx.Int32(3)) & fx.Int32(3), sl_nxt, wave)

                st_idx = ti & fx.Int32(3)
                kv_st = KV_RING + st_idx * fx.Int32(_MLA_TILE_BYTES)
                vmask = lds_ld_i32(VAL_MASK, ti * fx.Int32(4))

                # Pre-unpack all 32 keys' PV scales (jl=0 & jl=1) in 1 LDS load + 2 LDS stores!
                sdw_k = lds_ld_i32(
                    kv_st,
                    lane * fx.Int32(_MLA_ROW_LDS) + fx.Int32(640) + vw * fx.Int32(4),
                )
                lds_st_f32(
                    sc_wave_lds,
                    lane * fx.Int32(4),
                    ((sdw_k & fx.Int32(0xFF)) << fx.Int32(23)).bitcast(fx.Float32),
                )
                lds_st_f32(
                    sc_wave_lds,
                    fx.Int32(128) + lane * fx.Int32(4),
                    (
                        ((sdw_k >> fx.Int32(16)) & fx.Int32(0xFF)) << fx.Int32(23)
                    ).bitcast(fx.Float32),
                )

                # ---- 4-Way Cooperative K-Split QK across vw=0..3 for hb in {0, 1} ----
                k_row0 = kv_st + lane16 * fx.Int32(_MLA_ROW_LDS)
                k_row1 = kv_st + (fx.Int32(16) + lane16) * fx.Int32(_MLA_ROW_LDS)
                acc_s0 = z8_f32
                acc_s1 = z8_f32

                c_off = vw * fx.Int32(144) + half * fx.Int32(16)
                sc_off = fx.Int32(640) + vw * fx.Int32(4)
                q0 = lds_ld_v4i32(q_hb_row, c_off)
                q1 = lds_ld_v4i32(q_hb_row, c_off + fx.Int32(32))
                q2 = lds_ld_v4i32(q_hb_row, c_off + fx.Int32(64))
                q3 = lds_ld_v4i32(q_hb_row, c_off + fx.Int32(96))
                qv16 = q0.shuffle(q1, list(range(8))).shuffle(
                    q2.shuffle(q3, list(range(8))), list(range(16))
                )
                sq = lds_ld_i32(q_hb_row, sc_off)

                k0 = lds_ld_v4i32(k_row0, c_off)
                k1 = lds_ld_v4i32(k_row0, c_off + fx.Int32(32))
                k2 = lds_ld_v4i32(k_row0, c_off + fx.Int32(64))
                k3 = lds_ld_v4i32(k_row0, c_off + fx.Int32(96))
                kv16_0 = k0.shuffle(k1, list(range(8))).shuffle(
                    k2.shuffle(k3, list(range(8))), list(range(16))
                )
                sk0 = lds_ld_i32(k_row0, sc_off)
                acc_s0 = Vec(
                    rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                        T.vec(8, T.f32),
                        kv16_0.ir_value(),
                        qv16.ir_value(),
                        acc_s0.ir_value(),
                        sk0.ir_value(),
                        sq.ir_value(),
                        fmtA=0,
                        fmtB=0,
                    )
                )

                k4 = lds_ld_v4i32(k_row1, c_off)
                k5 = lds_ld_v4i32(k_row1, c_off + fx.Int32(32))
                k6 = lds_ld_v4i32(k_row1, c_off + fx.Int32(64))
                k7 = lds_ld_v4i32(k_row1, c_off + fx.Int32(96))
                kv16_1 = k4.shuffle(k5, list(range(8))).shuffle(
                    k6.shuffle(k7, list(range(8))), list(range(16))
                )
                sk1 = lds_ld_i32(k_row1, sc_off)
                acc_s1 = Vec(
                    rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                        T.vec(8, T.f32),
                        kv16_1.ir_value(),
                        qv16.ir_value(),
                        acc_s1.ir_value(),
                        sk1.ir_value(),
                        sq.ir_value(),
                        fmtA=0,
                        fmtB=0,
                    )
                )

                if vw < fx.Int32(2):
                    r_off = fx.Int32(576) + half * fx.Int32(16)
                    qp0 = lds_ld_v4i32(q_hb_row, r_off)
                    qp1 = lds_ld_v4i32(q_hb_row, r_off + fx.Int32(32))
                    qpv = qp0.shuffle(qp1, list(range(8))).shuffle(
                        z8_i32, list(range(16))
                    )
                    sqp = lds_ld_i32(q_hb_row, fx.Int32(656))
                    k_r = (vw == fx.Int32(0)).select(k_row0, k_row1)
                    kp0 = lds_ld_v4i32(k_r, r_off)
                    kp1 = lds_ld_v4i32(k_r, r_off + fx.Int32(32))
                    kpv = kp0.shuffle(kp1, list(range(8))).shuffle(
                        z8_i32, list(range(16))
                    )
                    skp = lds_ld_i32(k_r, fx.Int32(656))
                    acc_in = (vw == fx.Int32(0)).select(acc_s0, acc_s1)
                    acc_rp = Vec(
                        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                            T.vec(8, T.f32),
                            kpv.ir_value(),
                            qpv.ir_value(),
                            acc_in.ir_value(),
                            skp.ir_value(),
                            sqp.ir_value(),
                            fmtA=0,
                            fmtB=0,
                        )
                    )
                    acc_s0 = (vw == fx.Int32(0)).select(acc_rp, acc_s0)
                    acc_s1 = (vw == fx.Int32(1)).select(acc_rp, acc_s1)

                # Bank-conflict-free 4-plane partial QK reduction across vw=0..3 (16 KB LDS, 1 barrier!)
                qk_my = QK_RED_LDS + wave * fx.Int32(2048) + lane * fx.Int32(16)
                lds_st_v4i32(
                    qk_my,
                    fx.Int32(0),
                    Vec.from_elements(
                        [acc_s0[0], acc_s0[1], acc_s0[2], acc_s0[3]], fx.Float32
                    ).bitcast(fx.Int32),
                )
                lds_st_v4i32(
                    qk_my,
                    fx.Int32(512),
                    Vec.from_elements(
                        [acc_s0[4], acc_s0[5], acc_s0[6], acc_s0[7]], fx.Float32
                    ).bitcast(fx.Int32),
                )
                lds_st_v4i32(
                    qk_my,
                    fx.Int32(1024),
                    Vec.from_elements(
                        [acc_s1[0], acc_s1[1], acc_s1[2], acc_s1[3]], fx.Float32
                    ).bitcast(fx.Int32),
                )
                lds_st_v4i32(
                    qk_my,
                    fx.Int32(1536),
                    Vec.from_elements(
                        [acc_s1[4], acc_s1[5], acc_s1[6], acc_s1[7]], fx.Float32
                    ).bitcast(fx.Int32),
                )
                raw_barrier()

                qk_hb = QK_RED_LDS + hb * fx.Int32(8192) + lane * fx.Int32(16)
                s0a = lds_ld_v4i32(qk_hb, fx.Int32(0)).bitcast(fx.Float32)
                s0b = lds_ld_v4i32(qk_hb, fx.Int32(512)).bitcast(fx.Float32)
                s1a = lds_ld_v4i32(qk_hb, fx.Int32(1024)).bitcast(fx.Float32)
                s1b = lds_ld_v4i32(qk_hb, fx.Int32(1536)).bitcast(fx.Float32)
                for wk_q in range_constexpr(1, 4):
                    qb = qk_hb + fx.Int32(wk_q * 2048)
                    s0a = s0a + lds_ld_v4i32(qb, fx.Int32(0)).bitcast(fx.Float32)
                    s0b = s0b + lds_ld_v4i32(qb, fx.Int32(512)).bitcast(fx.Float32)
                    s1a = s1a + lds_ld_v4i32(qb, fx.Int32(1024)).bitcast(fx.Float32)
                    s1b = s1b + lds_ld_v4i32(qb, fx.Int32(1536)).bitcast(fx.Float32)
                acc_s0 = s0a.shuffle(s0b, list(range(8)))
                acc_s1 = s1a.shuffle(s1b, list(range(8)))

                # ---- Online Base-2 Softmax ----
                t_max = fx.Float32(-1.0e30)
                s_pair = (acc_s0, acc_s1)
                for kb in range_constexpr(2):
                    for ii in range_constexpr(8):
                        k_bit = fx.Int32(kb * 16 + ii) + half * fx.Int32(8)
                        is_v = ((vmask >> k_bit) & fx.Int32(1)) != fx.Int32(0)
                        sv = is_v.select(
                            fx.Float32(s_pair[kb][ii]), fx.Float32(-1.0e30)
                        )
                        t_max = t_max.maximumf(sv)
                t_max = t_max.maximumf(xor16_f32(t_max))
                m_new = m_cur.maximumf(t_max)

                has_any = m_new > fx.Float32(-1.0e29)
                alpha = has_any.select(
                    hw_exp2((m_cur - m_new) * sm_log2), fx.Float32(0.0)
                )
                alpha_v = Vec.filled(8, alpha, fx.Float32)
                for cf in o_accs:
                    cf.store(Vec(cf.load()) * alpha_v)
                l_cur = l_cur * alpha

                p_vals = []
                p_sum = fx.Float32(0.0)
                for idx16 in range_constexpr(16):
                    kb = idx16 // 8
                    ii = idx16 % 8
                    k_bit = fx.Int32(kb * 16 + ii) + half * fx.Int32(8)
                    is_v = ((vmask >> k_bit) & fx.Int32(1)) != fx.Int32(0)
                    sv = fx.Float32(s_pair[kb][ii])
                    pv = (has_any & is_v).select(
                        hw_exp2((sv - m_new) * sm_log2), fx.Float32(0.0)
                    )
                    p_vals.append(pv)
                    p_sum = p_sum + pv
                p_sum = p_sum + xor16_f32(p_sum)
                l_cur = l_cur + p_sum
                m_cur = m_new

                # ---- PV: 2 scale blocks J in {2*vw, 2*vw+1} x 4 sub-blocks of 16 V-cols (1-step pipelined ds_load_tr8_b64!) ----
                for jl in range_constexpr(2):
                    rocdl.sched_barrier(0)
                    v_chunk_off = vw * fx.Int32(144) + fx.Int32(jl * 64)
                    col_off0 = v_chunk_off + half * fx.Int32(8)
                    tr0_cur = Vec(
                        rocdl.ds_load_tr8_b64(
                            T.vec(2, T.i32),
                            mlir_llvm.inttoptr(
                                mlir_llvm.PointerType.get(3),
                                (
                                    kv_st + r_sw * fx.Int32(_MLA_ROW_LDS) + col_off0
                                ).ir_value(),
                            ),
                        )
                    )
                    tr1_cur = Vec(
                        rocdl.ds_load_tr8_b64(
                            T.vec(2, T.i32),
                            mlir_llvm.inttoptr(
                                mlir_llvm.PointerType.get(3),
                                (
                                    kv_st
                                    + (fx.Int32(16) + r_sw) * fx.Int32(_MLA_ROW_LDS)
                                    + col_off0
                                ).ir_value(),
                            ),
                        )
                    )

                    sc_jl_base = sc_wave_lds + fx.Int32(jl * 128) + half * fx.Int32(32)
                    sv0 = lds_ld_v4i32(sc_jl_base, fx.Int32(0)).bitcast(fx.Float32)
                    sv1 = lds_ld_v4i32(sc_jl_base, fx.Int32(16)).bitcast(fx.Float32)
                    sv2 = lds_ld_v4i32(sc_jl_base, fx.Int32(64)).bitcast(fx.Float32)
                    sv3 = lds_ld_v4i32(sc_jl_base, fx.Int32(80)).bitcast(fx.Float32)
                    sc_vecs = (sv0, sv1, sv2, sv3)
                    p_bf_elems = []
                    for g4 in range_constexpr(4):
                        sv_g = sc_vecs[g4]
                        for jj in range_constexpr(4):
                            p_bf_elems.append(
                                (p_vals[g4 * 4 + jj] * fx.Float32(sv_g[jj])).to(
                                    fx.BFloat16
                                )
                            )
                    p_frag = fx.make_rmem_tensor(16, fx.BFloat16)
                    p_frag.store(Vec.from_elements(p_bf_elems, fx.BFloat16))

                    for cs in range_constexpr(4):
                        if const_expr(cs + 1 < 4):
                            col_nxt = (
                                v_chunk_off
                                + fx.Int32((cs + 1) * 16)
                                + half * fx.Int32(8)
                            )
                            tr0_nxt = Vec(
                                rocdl.ds_load_tr8_b64(
                                    T.vec(2, T.i32),
                                    mlir_llvm.inttoptr(
                                        mlir_llvm.PointerType.get(3),
                                        (
                                            kv_st
                                            + r_sw * fx.Int32(_MLA_ROW_LDS)
                                            + col_nxt
                                        ).ir_value(),
                                    ),
                                )
                            )
                            tr1_nxt = Vec(
                                rocdl.ds_load_tr8_b64(
                                    T.vec(2, T.i32),
                                    mlir_llvm.inttoptr(
                                        mlir_llvm.PointerType.get(3),
                                        (
                                            kv_st
                                            + (fx.Int32(16) + r_sw)
                                            * fx.Int32(_MLA_ROW_LDS)
                                            + col_nxt
                                        ).ir_value(),
                                    ),
                                )
                            )
                        d0 = fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32, src_tr_l * fx.Int32(4), tr0_cur[0].ir_value()
                            )
                        )
                        d1 = fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32, src_tr_l * fx.Int32(4), tr0_cur[1].ir_value()
                            )
                        )
                        d2 = fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32, src_tr_l * fx.Int32(4), tr1_cur[0].ir_value()
                            )
                        )
                        d3 = fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32, src_tr_l * fx.Int32(4), tr1_cur[1].ir_value()
                            )
                        )
                        bf0 = Vec(
                            rocdl.cvt_scale_pk8_bf16_fp8(
                                T.vec(8, T.bf16),
                                Vec.from_elements([d0, d1], fx.Int32).ir_value(),
                                sc1_i32.ir_value(),
                                0,
                            )
                        )
                        bf1 = Vec(
                            rocdl.cvt_scale_pk8_bf16_fp8(
                                T.vec(8, T.bf16),
                                Vec.from_elements([d2, d3], fx.Int32).ir_value(),
                                sc1_i32.ir_value(),
                                0,
                            )
                        )
                        v_frag = fx.make_rmem_tensor(16, fx.BFloat16)
                        v_frag.store(bf0.shuffle(bf1, list(range(16))))
                        cf = o_accs[jl * 4 + cs]
                        fx.gemm(mma_pv, cf, v_frag, p_frag, cf)
                        if const_expr(cs + 1 < 4):
                            tr0_cur = tr0_nxt
                            tr1_cur = tr1_nxt

                ti = ti + fx.Int32(1)

            h_out = hb * fx.Int32(16) + lane16
            if h_out < fx.Int32(N_HEADS):
                ok_l = l_cur > fx.Float32(0.0)
                inv_l = ok_l.select(hw_rcp(l_cur), fx.Float32(0.0))
                inv_v = Vec.filled(8, inv_l, fx.Float32)
                pks = []
                for ci in range_constexpr(8):
                    ov = Vec(o_accs[ci].load()) * inv_v
                    pks.append(
                        Vec.from_elements(
                            [
                                bf16_pair_i32(ov[0], ov[1]),
                                bf16_pair_i32(ov[2], ov[3]),
                                bf16_pair_i32(ov[4], ov[5]),
                                bf16_pair_i32(ov[6], ov[7]),
                            ],
                            fx.Int32,
                        )
                    )

                if direct_out:
                    # s_tok == 1: store FINAL att_partial & lse_partial directly (L2 write-back, 0 reduce!)
                    th_out = t * fx.Int32(H_DCP) + h0 + h_out
                    if (vw == fx.Int32(0)) & (half == fx.Int32(0)):
                        lse2 = ok_l.select(
                            m_cur * sm_log2 + hw_log2(l_cur), fx.Float32(float("-inf"))
                        )
                        lse_fin = (
                            ok_l.select(
                                lse2 * fx.Float32(_LN2), fx.Float32(float("-inf"))
                            )
                            if const_expr(IS_LSE_BASE_E)
                            else lse2
                        )
                        bo.buffer_store(lse_fin, lse_out_rs, th_out, cache_modifier=0)
                    dst_dw = (
                        th_out * fx.Int32(KV_LORA)
                        + vw * fx.Int32(128)
                        + half * fx.Int32(8)
                    ) // fx.Int32(2)
                    for ci in range_constexpr(8):
                        bo.buffer_store(
                            pks[ci], att_rs, dst_dw + fx.Int32(ci * 8), cache_modifier=0
                        )
                else:
                    if (vw == fx.Int32(0)) & (half == fx.Int32(0)):
                        lse2 = ok_l.select(
                            m_cur * sm_log2 + hw_log2(l_cur), fx.Float32(-1.0e30)
                        )
                        bo.buffer_store(
                            lse2,
                            lse_rs,
                            work_id * fx.Int32(N_HEADS) + h_out,
                            cache_modifier=CPOL_DEV,
                        )
                    p_dw_base = (
                        (work_id * fx.Int32(N_HEADS) + h_out) * fx.Int32(KV_LORA)
                        + vw * fx.Int32(128)
                        + half * fx.Int32(8)
                    ) // fx.Int32(2)
                    for ci in range_constexpr(8):
                        bo.buffer_store(
                            pks[ci],
                            part_rs,
                            p_dw_base + fx.Int32(ci * 8),
                            cache_modifier=CPOL_DEV,
                        )

        work_id = work_id + fx.Int32(GRID_BLOCKS)
        if work_id < n_work:
            raw_barrier()


# ---------------------------------------------------------------------------
# DCP-L2a Stage C (only executed when s_tok > 1):
#   ZERO-BARRIER Wave/Half-Wave Split-K LSE Reduce + Empty-Shard Mask over 24-head partials
# ---------------------------------------------------------------------------
@traced
def stage_dcp_reduce_mask(
    lds_base,
    mla_partial_ptr,  # bf16 [GRID_BLOCKS, 24, 512]
    mla_lse_ptr,  # fp32 [GRID_BLOCKS, 24]
    owned_cnt_ptr,  # int32 [M]
    att_partial_ptr,  # bf16 [M, W_DCP*24, 512]
    lse_partial_ptr,  # fp32 [M, W_DCP*24]
    m_rows,
    s_tok,
    bid,
    tid,
    wave,
    lane,
    *,
    W_DCP: int,
    IS_LSE_BASE_E: bool = True,
    GRID_BLOCKS: int = BLOCKS,
):
    H_DCP = W_DCP * N_HEADS
    H_GROUPS = W_DCP

    part_rs = rsrc(mla_partial_ptr)
    lse_rs = rsrc(mla_lse_ptr)
    cnt_rs = rsrc(owned_cnt_ptr)
    att_rs = rsrc(att_partial_ptr)
    lse_out_rs = rsrc(lse_partial_ptr)

    tot_th = m_rows * fx.Int32(H_DCP)
    z4 = Vec.filled(4, 0, fx.Int32)
    if const_expr(GRID_BLOCKS >= 512):
        # 16 heads/CTA (half-wave = 16 lanes/head, 4 x vec4 = 32 bf16/lane = 512 dims!)
        # 512 * 16 = 8,192 heads in ONE SINGLE PASS!
        hw_id = wave * fx.Int32(2) + (lane >> fx.Int32(4))  # 0..15
        l16 = lane & fx.Int32(15)  # 0..15
        hw_base = lane & fx.Int32(16)  # 0 or 16
        th = bid * fx.Int32(16) + hw_id
        while th < tot_th:
            t = th // fx.Int32(H_DCP)
            h = th % fx.Int32(H_DCP)
            hg = h // fx.Int32(N_HEADS)
            h_in_g = h % fx.Int32(N_HEADS)
            base_bid = (t * fx.Int32(H_GROUPS) + hg) * s_tok
            cnt = fx.Int32(
                bo.buffer_load(
                    cnt_rs, t, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                )
            )
            dst_dw0 = th * fx.Int32(KV_LORA // 2) + l16 * fx.Int32(4)
            if cnt == fx.Int32(0):
                for q4 in range_constexpr(4):
                    bo.buffer_store(
                        z4, att_rs, dst_dw0 + fx.Int32(q4 * 64), cache_modifier=0
                    )
                if l16 == fx.Int32(0):
                    bo.buffer_store(
                        fx.Float32(float("-inf")), lse_out_rs, th, cache_modifier=0
                    )
            else:
                s0_ok = l16 < s_tok
                s1_ok = (l16 + fx.Int32(16)) < s_tok
                s0_c = s0_ok.select(l16, fx.Int32(0))
                s1_c = s1_ok.select(l16 + fx.Int32(16), fx.Int32(0))
                ls0 = s0_ok.select(
                    fx.Float32(
                        bo.buffer_load(
                            lse_rs,
                            (base_bid + s0_c) * fx.Int32(N_HEADS) + h_in_g,
                            vec_width=1,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    ),
                    fx.Float32(-1.0e30),
                )
                ls1 = s1_ok.select(
                    fx.Float32(
                        bo.buffer_load(
                            lse_rs,
                            (base_bid + s1_c) * fx.Int32(N_HEADS) + h_in_g,
                            vec_width=1,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    ),
                    fx.Float32(-1.0e30),
                )
                lmax = ls0.maximumf(ls1)
                for off_x in (8, 4, 2, 1):
                    lmax = lmax.maximumf(lmax.shuffle_xor(off_x, WAVE))
                if lmax <= fx.Float32(-1.0e20):
                    for q4 in range_constexpr(4):
                        bo.buffer_store(
                            z4, att_rs, dst_dw0 + fx.Int32(q4 * 64), cache_modifier=0
                        )
                    if l16 == fx.Int32(0):
                        bo.buffer_store(
                            fx.Float32(float("-inf")), lse_out_rs, th, cache_modifier=0
                        )
                else:
                    w0 = ((l16 < s_tok) & (ls0 > fx.Float32(-1.0e20))).select(
                        hw_exp2(ls0 - lmax), fx.Float32(0.0)
                    )
                    w1 = (
                        ((l16 + fx.Int32(16)) < s_tok) & (ls1 > fx.Float32(-1.0e20))
                    ).select(hw_exp2(ls1 - lmax), fx.Float32(0.0))
                    wsum = w0 + w1
                    for off_x in (8, 4, 2, 1):
                        wsum = wsum + wsum.shuffle_xor(off_x, WAVE)
                    inv_w = (wsum > fx.Float32(0.0)).select(
                        hw_rcp(wsum), fx.Float32(0.0)
                    )
                    wn0 = w0 * inv_w
                    wn1 = w1 * inv_w
                    if l16 == fx.Int32(0):
                        lse2_tot = lmax + hw_log2(wsum)
                        lse_final = (
                            lse2_tot * fx.Float32(_LN2)
                            if const_expr(IS_LSE_BASE_E)
                            else lse2_tot
                        )
                        bo.buffer_store(lse_final, lse_out_rs, th, cache_modifier=0)
                    accs = [fx.Float32(0.0) for _ in range_constexpr(32)]
                    s = fx.Int32(0)
                    while s < s_tok:
                        src_l = (hw_base | (s & fx.Int32(15))) * fx.Int32(4)
                        ws_i32 = (s < fx.Int32(16)).select(
                            fx.Int32(
                                rocdl.ds_bpermute(
                                    T.i32,
                                    src_l.ir_value(),
                                    wn0.bitcast(fx.Int32).ir_value(),
                                )
                            ),
                            fx.Int32(
                                rocdl.ds_bpermute(
                                    T.i32,
                                    src_l.ir_value(),
                                    wn1.bitcast(fx.Int32).ir_value(),
                                )
                            ),
                        )
                        w_s = ws_i32.bitcast(fx.Float32)
                        if w_s > fx.Float32(0.0):
                            p_dw = (
                                (base_bid + s) * fx.Int32(N_HEADS) + h_in_g
                            ) * fx.Int32(KV_LORA // 2) + l16 * fx.Int32(4)
                            for q4 in range_constexpr(4):
                                pq = Vec(
                                    bo.buffer_load(
                                        part_rs,
                                        p_dw + fx.Int32(q4 * 64),
                                        vec_width=4,
                                        dtype=T.i32,
                                        cache_modifier=CPOL_DEV,
                                    )
                                )
                                for j in range_constexpr(4):
                                    accs[q4 * 8 + 2 * j] = accs[
                                        q4 * 8 + 2 * j
                                    ] + w_s * bf_lo(pq[j])
                                    accs[q4 * 8 + 2 * j + 1] = accs[
                                        q4 * 8 + 2 * j + 1
                                    ] + w_s * bf_hi(pq[j])
                        s = s + fx.Int32(1)
                    for q4 in range_constexpr(4):
                        pkq = Vec.from_elements(
                            [
                                bf16_pair_i32(
                                    accs[q4 * 8 + 2 * j], accs[q4 * 8 + 2 * j + 1]
                                )
                                for j in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                        bo.buffer_store(
                            pkq, att_rs, dst_dw0 + fx.Int32(q4 * 64), cache_modifier=0
                        )
            th = th + fx.Int32(GRID_BLOCKS * 16)
    else:
        th = bid * fx.Int32(WAVES) + wave
        while th < tot_th:
            t = th // fx.Int32(H_DCP)
            h = th % fx.Int32(H_DCP)
            hg = h // fx.Int32(N_HEADS)
            h_in_g = h % fx.Int32(N_HEADS)
            base_bid = (t * fx.Int32(H_GROUPS) + hg) * s_tok
            cnt = fx.Int32(0)
            if lane == fx.Int32(0):
                cnt = fx.Int32(
                    bo.buffer_load(
                        cnt_rs, t, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )
            cnt = fx.Int32(rocdl.readfirstlane(T.i32, cnt.ir_value()))

            dst_dw0 = th * fx.Int32(KV_LORA // 2) + lane * fx.Int32(4)
            if cnt == fx.Int32(0):
                bo.buffer_store(z4, att_rs, dst_dw0, cache_modifier=0)
                bo.buffer_store(z4, att_rs, dst_dw0 + fx.Int32(128), cache_modifier=0)
                if lane == fx.Int32(0):
                    bo.buffer_store(
                        fx.Float32(float("-inf")), lse_out_rs, th, cache_modifier=0
                    )
            else:
                s0_ok = lane < s_tok
                s1_ok = (lane + fx.Int32(32)) < s_tok
                s0_c = s0_ok.select(lane, fx.Int32(0))
                s1_c = s1_ok.select(lane + fx.Int32(32), fx.Int32(0))
                l0 = s0_ok.select(
                    fx.Float32(
                        bo.buffer_load(
                            lse_rs,
                            (base_bid + s0_c) * fx.Int32(N_HEADS) + h_in_g,
                            vec_width=1,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    ),
                    fx.Float32(-1.0e30),
                )
                l1 = s1_ok.select(
                    fx.Float32(
                        bo.buffer_load(
                            lse_rs,
                            (base_bid + s1_c) * fx.Int32(N_HEADS) + h_in_g,
                            vec_width=1,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    ),
                    fx.Float32(-1.0e30),
                )
                lmax = wave_max_f32(l0.maximumf(l1))
                if lmax <= fx.Float32(-1.0e20):
                    bo.buffer_store(z4, att_rs, dst_dw0, cache_modifier=0)
                    bo.buffer_store(
                        z4, att_rs, dst_dw0 + fx.Int32(128), cache_modifier=0
                    )
                    if lane == fx.Int32(0):
                        bo.buffer_store(
                            fx.Float32(float("-inf")), lse_out_rs, th, cache_modifier=0
                        )
                else:
                    w0 = ((lane < s_tok) & (l0 > fx.Float32(-1.0e20))).select(
                        hw_exp2(l0 - lmax), fx.Float32(0.0)
                    )
                    w1 = (
                        ((lane + fx.Int32(32)) < s_tok) & (l1 > fx.Float32(-1.0e20))
                    ).select(hw_exp2(l1 - lmax), fx.Float32(0.0))
                    wsum = wave_sum_f32(w0 + w1)
                    inv_w = (wsum > fx.Float32(0.0)).select(
                        hw_rcp(wsum), fx.Float32(0.0)
                    )
                    wn0 = w0 * inv_w
                    wn1 = w1 * inv_w
                    if lane == fx.Int32(0):
                        lse2_tot = lmax + hw_log2(wsum)
                        lse_final = (
                            lse2_tot * fx.Float32(_LN2)
                            if const_expr(IS_LSE_BASE_E)
                            else lse2_tot
                        )
                        bo.buffer_store(lse_final, lse_out_rs, th, cache_modifier=0)

                    a0 = fx.Float32(0.0)
                    a1 = fx.Float32(0.0)
                    a2 = fx.Float32(0.0)
                    a3 = fx.Float32(0.0)
                    a4 = fx.Float32(0.0)
                    a5 = fx.Float32(0.0)
                    a6 = fx.Float32(0.0)
                    a7 = fx.Float32(0.0)
                    b0 = fx.Float32(0.0)
                    b1 = fx.Float32(0.0)
                    b2 = fx.Float32(0.0)
                    b3 = fx.Float32(0.0)
                    b4 = fx.Float32(0.0)
                    b5 = fx.Float32(0.0)
                    b6 = fx.Float32(0.0)
                    b7 = fx.Float32(0.0)
                    s = fx.Int32(0)
                    while s < s_tok:
                        ws_i32 = (s < fx.Int32(32)).select(
                            fx.Int32(
                                rocdl.readlane(
                                    T.i32,
                                    wn0.bitcast(fx.Int32).ir_value(),
                                    (s & fx.Int32(31)).ir_value(),
                                )
                            ),
                            fx.Int32(
                                rocdl.readlane(
                                    T.i32,
                                    wn1.bitcast(fx.Int32).ir_value(),
                                    (s & fx.Int32(31)).ir_value(),
                                )
                            ),
                        )
                        w_s = ws_i32.bitcast(fx.Float32)
                        if w_s > fx.Float32(0.0):
                            p_dw = (
                                (base_bid + s) * fx.Int32(N_HEADS) + h_in_g
                            ) * fx.Int32(KV_LORA // 2) + lane * fx.Int32(4)
                            p_lo = Vec(
                                bo.buffer_load(
                                    part_rs,
                                    p_dw,
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )
                            p_hi = Vec(
                                bo.buffer_load(
                                    part_rs,
                                    p_dw + fx.Int32(128),
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )
                            a0 = a0 + w_s * bf_lo(p_lo[0])
                            a1 = a1 + w_s * bf_hi(p_lo[0])
                            a2 = a2 + w_s * bf_lo(p_lo[1])
                            a3 = a3 + w_s * bf_hi(p_lo[1])
                            a4 = a4 + w_s * bf_lo(p_lo[2])
                            a5 = a5 + w_s * bf_hi(p_lo[2])
                            a6 = a6 + w_s * bf_lo(p_lo[3])
                            a7 = a7 + w_s * bf_hi(p_lo[3])
                            b0 = b0 + w_s * bf_lo(p_hi[0])
                            b1 = b1 + w_s * bf_hi(p_hi[0])
                            b2 = b2 + w_s * bf_lo(p_hi[1])
                            b3 = b3 + w_s * bf_hi(p_hi[1])
                            b4 = b4 + w_s * bf_lo(p_hi[2])
                            b5 = b5 + w_s * bf_hi(p_hi[2])
                            b6 = b6 + w_s * bf_lo(p_hi[3])
                            b7 = b7 + w_s * bf_hi(p_hi[3])
                        s = s + fx.Int32(1)
                    pk_lo = Vec.from_elements(
                        [
                            bf16_pair_i32(a0, a1),
                            bf16_pair_i32(a2, a3),
                            bf16_pair_i32(a4, a5),
                            bf16_pair_i32(a6, a7),
                        ],
                        fx.Int32,
                    )
                    pk_hi = Vec.from_elements(
                        [
                            bf16_pair_i32(b0, b1),
                            bf16_pair_i32(b2, b3),
                            bf16_pair_i32(b4, b5),
                            bf16_pair_i32(b6, b7),
                        ],
                        fx.Int32,
                    )
                    bo.buffer_store(pk_lo, att_rs, dst_dw0, cache_modifier=0)
                    bo.buffer_store(
                        pk_hi, att_rs, dst_dw0 + fx.Int32(128), cache_modifier=0
                    )
            th = th + fx.Int32(GRID_BLOCKS * WAVES)


# ---------------------------------------------------------------------------
# DCP-L2b Stage 1: Zero-Transpose, 1x-Weight-Read W_UV [24, 128, 512] BF16 TDM WMMA + Sigmoid Gate
#   - 192 CTAs = 24 heads x 8 N-blocks (BN=16, BK=256, N_WAVES=1, K_WAVES=8)
#   - Non-reusing 2-tile LDS layout + separate RED_LDS (<= 92 KB << 160 KB): only 3 barriers total!
#   - Parallel multi-wave epilogue for M_PAD >= 32 (3x faster epilogue at M=48!)
# ---------------------------------------------------------------------------
@traced
def stage_dcp_vup_gate(
    lds_base,
    att_ptr,  # bf16 [24, M, 512] (ATT_IS_HM=True) or [M, 24, 512] (ATT_IS_HM=False)
    w_uv_kn_ptr,  # bf16 [24, 128, 512] contiguous
    front_out_ptr,  # bf16 [M, 5344] (gate at col 2112..5183, written by DCP-L1a -> L1 cached!)
    core_ptr,  # bf16 [M, 3072]
    m_rows,
    bid,
    tid,
    wave,
    lane,
    *,
    M_PAD: int = 16,
    ATT_IS_HM: bool = True,
    GRID_BLOCKS: int = BLOCKS,
    CORE_CPOL: int = CPOL_DEV,
):
    if bid < fx.Int32(N_HEADS * 8):
        h = bid // fx.Int32(8)
        nb = bid % fx.Int32(8)
        n_start = nb * fx.Int32(16)

        if const_expr(ATT_IS_HM):
            a_h_ptr = fx.Int64(att_ptr) + fx.Int64(h) * fx.Int64(m_rows) * fx.Int64(
                KV_LORA * 2
            )
            a_stride = fx.Int32(KV_LORA)
        else:
            a_h_ptr = fx.Int64(att_ptr) + fx.Int64(h * KV_LORA * 2)
            a_stride = fx.Int32(N_HEADS * KV_LORA)
        w_h_ptr = fx.Int64(w_uv_kn_ptr) + fx.Int64(h) * fx.Int64(V_DIM * KV_LORA * 2)

        BM = M_PAD
        BN = 16
        BK = 256
        m_tiles = BM // 16
        lds_pad = 8
        pitch = BK + lds_pad  # 264 bf16 = 528 B
        a_stage_bytes = BM * pitch * 2
        b_stage_bytes = BN * pitch * 2
        stage_bytes = ((a_stage_bytes + b_stage_bytes + 255) // 256) * 256
        red_lds = lds_base + fx.Int32(
            2 * stage_bytes
        )  # Disjoint from both K-tiles (<= 92 KB total!)

        bf16_g_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
        bf16_l_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16)

        def issue_tile(s: int, k_off: int):
            sa = lds_base + fx.Int32(s * stage_bytes)
            sb = sa + fx.Int32(a_stage_bytes)
            a_gaddr = a_h_ptr + fx.Int64(k_off * 2)
            tdm_ops.tensor_load_2d(
                tdm_ops.make_tensor_descriptor_2d(
                    global_ptr=fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(bf16_g_ty, a_gaddr),
                            fx.make_layout((BM, BK), (a_stride, 1)),
                        )
                    ),
                    lds_memref=fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(bf16_l_ty, sa),
                            fx.make_layout((BM, BK), (pitch, 1)),
                        )
                    ),
                    global_offset=(0, 0),
                    tensor_shape=(BM, BK),
                    strides=(a_stride, 1),
                    tile_shape=(BM, BK),
                    elem_bytes=2,
                    pad_interval=BK,
                    pad_amount=lds_pad,
                    num_warps=8,
                    oob_outer_bound=m_rows,
                )
            )
            b_gaddr = w_h_ptr + (
                fx.Int64(n_start) * fx.Int64(KV_LORA) + fx.Int64(k_off)
            ) * fx.Int64(2)
            tdm_ops.tensor_load_2d(
                tdm_ops.make_tensor_descriptor_2d(
                    global_ptr=fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(bf16_g_ty, b_gaddr),
                            fx.make_layout((BN, BK), (KV_LORA, 1)),
                        )
                    ),
                    lds_memref=fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(bf16_l_ty, sb),
                            fx.make_layout((BN, BK), (pitch, 1)),
                        )
                    ),
                    global_offset=(0, 0),
                    tensor_shape=(BN, BK),
                    strides=(KV_LORA, 1),
                    tile_shape=(BN, BK),
                    elem_bytes=2,
                    pad_interval=BK,
                    pad_amount=lds_pad,
                    num_warps=8,
                    cache_policy=CPOL_NT,
                    oob_outer_bound=fx.Int32(BN),
                )
            )

        # Fire BOTH K-tiles (0 and 256) immediately back-to-back with all 8 waves!
        issue_tile(0, 0)
        issue_tile(1, 256)

        lane16 = lane % fx.Int32(16)
        half = lane // fx.Int32(16)
        mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(m_tiles)]
        for cf in accs:
            cf.store(Vec.filled(8, 0.0, fx.Float32))

        k_wave_off = wave * fx.Int32(32 * 2) + half * fx.Int32(16)
        lane_off = lane16 * fx.Int32(pitch * 2) + k_wave_off

        def compute_tile(s: int):
            sa = lds_base + fx.Int32(s * stage_bytes) + lane_off
            sb = lds_base + fx.Int32(s * stage_bytes + a_stage_bytes) + lane_off
            blo = lds_ld_v4i32(sb, fx.Int32(0))
            bhi = lds_ld_v4i32(sb, fx.Int32(32))
            bf = fx.make_rmem_tensor(16, fx.BFloat16)
            bf.store(blo.shuffle(bhi, list(range(8))).bitcast(fx.BFloat16))
            a_f = []
            for mi in range_constexpr(m_tiles):
                off_m = fx.Int32(mi * 16 * pitch * 2)
                alo = lds_ld_v4i32(sa, off_m)
                ahi = lds_ld_v4i32(sa, off_m + fx.Int32(32))
                af = fx.make_rmem_tensor(16, fx.BFloat16)
                af.store(alo.shuffle(ahi, list(range(8))).bitcast(fx.BFloat16))
                a_f.append(af)
            for mi in range_constexpr(m_tiles):
                fx.gemm(mma, accs[mi], bf, a_f[mi], accs[mi])

        tdm_ops.tensor_wait(2)
        raw_barrier()
        compute_tile(0)

        tdm_ops.tensor_wait(0)
        raw_barrier()
        compute_tile(1)

        # Zero barrier before RED_LDS write (disjoint from tiles 0 & 1; padded row=20 floats -> 0 bank conflicts!)
        red_bn = 20
        red_wk_stride = ((M_PAD * red_bn * 4 + 255) // 256) * 256 + 16
        fo_rs = rsrc(front_out_ptr)
        core_rs = rsrc(core_ptr)
        col_base = h * fx.Int32(V_DIM) + n_start + half * fx.Int32(8)

        if const_expr(m_tiles == 1):
            if wave > fx.Int32(0):
                wk_base = red_lds + (wave - fx.Int32(1)) * fx.Int32(red_wk_stride)
                v = Vec(accs[0].load())
                off = (lane16 * fx.Int32(red_bn) + half * fx.Int32(8)) * fx.Int32(4)
                lds_st_v4i32(
                    wk_base,
                    off,
                    Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).bitcast(
                        fx.Int32
                    ),
                )
                lds_st_v4i32(
                    wk_base,
                    off + fx.Int32(16),
                    Vec.from_elements([v[4], v[5], v[6], v[7]], fx.Float32).bitcast(
                        fx.Int32
                    ),
                )
            raw_barrier()
            if wave == fx.Int32(0):
                if lane16 < m_rows:
                    off = (lane16 * fx.Int32(red_bn) + half * fx.Int32(8)) * fx.Int32(4)
                    v = Vec(accs[0].load())
                    sv = [fx.Float32(v[j]) for j in range_constexpr(8)]
                    for wk in range_constexpr(7):
                        wk_b = red_lds + fx.Int32(wk * red_wk_stride)
                        p0 = lds_ld_v4i32(wk_b, off).bitcast(fx.Float32)
                        p1 = lds_ld_v4i32(wk_b, off + fx.Int32(16)).bitcast(fx.Float32)
                        for j in range_constexpr(4):
                            sv[j] = sv[j] + fx.Float32(p0[j])
                            sv[4 + j] = sv[4 + j] + fx.Float32(p1[j])
                    g_off_dw = (
                        lane16 * fx.Int32(FRONT_N)
                        + fx.Int32(_GATE_OFFSET_BF16)
                        + col_base
                    ) // fx.Int32(2)
                    g4 = Vec(
                        bo.buffer_load(
                            fo_rs, g_off_dw, vec_width=4, dtype=T.i32, cache_modifier=0
                        )
                    )
                    out_dws = []
                    for j in range_constexpr(4):
                        v0 = fx.Float32(sv[2 * j].to(fx.BFloat16))
                        v1 = fx.Float32(sv[2 * j + 1].to(fx.BFloat16))
                        g0 = bf_lo(g4[j])
                        g1 = bf_hi(g4[j])
                        s0 = hw_rcp(
                            fx.Float32(1.0) + hw_exp2(fx.Float32(-_LOG2E_SIG) * g0)
                        )
                        s1 = hw_rcp(
                            fx.Float32(1.0) + hw_exp2(fx.Float32(-_LOG2E_SIG) * g1)
                        )
                        out_dws.append(bf16_pair_i32(v0 * s0, v1 * s1))
                    dst_dw = (
                        lane16 * fx.Int32(N_HEADS * V_DIM) + col_base
                    ) // fx.Int32(2)
                    bo.buffer_store(
                        Vec.from_elements(out_dws, fx.Int32),
                        core_rs,
                        dst_dw,
                        cache_modifier=CORE_CPOL,
                    )
        else:
            # Parallel multi-wave epilogue: waves 0..m_tiles-1 reduce, gate & store mi = wave in parallel!
            wk_base = red_lds + wave * fx.Int32(red_wk_stride)
            for mi in range_constexpr(m_tiles):
                row = fx.Int32(mi * 16) + lane16
                v = Vec(accs[mi].load())
                off = (row * fx.Int32(red_bn) + half * fx.Int32(8)) * fx.Int32(4)
                lds_st_v4i32(
                    wk_base,
                    off,
                    Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).bitcast(
                        fx.Int32
                    ),
                )
                lds_st_v4i32(
                    wk_base,
                    off + fx.Int32(16),
                    Vec.from_elements([v[4], v[5], v[6], v[7]], fx.Float32).bitcast(
                        fx.Int32
                    ),
                )
            raw_barrier()
            if wave < fx.Int32(m_tiles):
                t_out = wave * fx.Int32(16) + lane16
                if t_out < m_rows:
                    off = (t_out * fx.Int32(red_bn) + half * fx.Int32(8)) * fx.Int32(4)
                    p0 = lds_ld_v4i32(red_lds, off).bitcast(fx.Float32)
                    p1 = lds_ld_v4i32(red_lds, off + fx.Int32(16)).bitcast(fx.Float32)
                    sv = [
                        fx.Float32(p0[0]),
                        fx.Float32(p0[1]),
                        fx.Float32(p0[2]),
                        fx.Float32(p0[3]),
                        fx.Float32(p1[0]),
                        fx.Float32(p1[1]),
                        fx.Float32(p1[2]),
                        fx.Float32(p1[3]),
                    ]
                    for wk in range_constexpr(1, WAVES):
                        wk_b = red_lds + fx.Int32(wk * red_wk_stride)
                        q0 = lds_ld_v4i32(wk_b, off).bitcast(fx.Float32)
                        q1 = lds_ld_v4i32(wk_b, off + fx.Int32(16)).bitcast(fx.Float32)
                        for j in range_constexpr(4):
                            sv[j] = sv[j] + fx.Float32(q0[j])
                            sv[4 + j] = sv[4 + j] + fx.Float32(q1[j])
                    g_off_dw = (
                        t_out * fx.Int32(FRONT_N)
                        + fx.Int32(_GATE_OFFSET_BF16)
                        + col_base
                    ) // fx.Int32(2)
                    g4 = Vec(
                        bo.buffer_load(
                            fo_rs, g_off_dw, vec_width=4, dtype=T.i32, cache_modifier=0
                        )
                    )
                    out_dws = []
                    for j in range_constexpr(4):
                        v0 = fx.Float32(sv[2 * j].to(fx.BFloat16))
                        v1 = fx.Float32(sv[2 * j + 1].to(fx.BFloat16))
                        g0 = bf_lo(g4[j])
                        g1 = bf_hi(g4[j])
                        s0 = hw_rcp(
                            fx.Float32(1.0) + hw_exp2(fx.Float32(-_LOG2E_SIG) * g0)
                        )
                        s1 = hw_rcp(
                            fx.Float32(1.0) + hw_exp2(fx.Float32(-_LOG2E_SIG) * g1)
                        )
                        out_dws.append(bf16_pair_i32(v0 * s0, v1 * s1))
                    dst_dw = (t_out * fx.Int32(N_HEADS * V_DIM) + col_base) // fx.Int32(
                        2
                    )
                    bo.buffer_store(
                        Vec.from_elements(out_dws, fx.Int32),
                        core_rs,
                        dst_dw,
                        cache_modifier=CORE_CPOL,
                    )


# ---------------------------------------------------------------------------
# Compiled Kernel Builders (Offline compile_only=True + occ & 0-spill checks!)
# ---------------------------------------------------------------------------
@functools.cache
def build_persist_dsa_dcp_mla(
    dcp_size: int,
    mla_block_size: int,
    is_lse_base_e: bool,
    q_is_ag: bool,
    grid_blocks: int,
):
    """DCP-L2a: Fused cross-rank score merge + q_ag unpack/FP8 quant + 16-head Sparse MLA + conditional Reduce/Mask."""
    assert dcp_size in (2, 4, 8)
    assert grid_blocks in (256, 512)
    req_occ = grid_blocks // 256
    kname = f"k3_dsa_dcp{dcp_size}_l2a_g{grid_blocks}_bs{mla_block_size}_be{int(is_lse_base_e)}_ag{int(q_is_ag)}_gfx1250"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        scores_rm_ptr: Int64,
        local_idx_ptr: Int64,
        mla_bt_ptr: Int64,
        q_src_ptr: Int64,
        mla_cache_ptr: Int64,
        owned_slots_ptr: Int64,
        owned_cnt_ptr: Int64,
        q_fp8_dcp_ptr: Int64,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        att_partial_ptr: Int64,
        lse_partial_ptr: Int64,
        ctrl_ptr: Int64,
        dcp_rank: Int32,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        m_rows: Int32,
        next_n: Int32,
        mla_sm_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)

        @fx.struct
        class SharedArena:
            buf: fx.Array[fx.Int8, _DCP_LDS_BYTES, 16]

        arena = fx.SharedAllocator(static=True).allocate(SharedArena).peek()
        lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))

        ctrl_rs = rsrc(ctrl_ptr)
        gen = fx.Int32(
            bo.buffer_load(
                ctrl_rs,
                fx.Int32(CTRL_EPOCH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        target = (gen + fx.Int32(1)) * fx.Int32(grid_blocks)

        stage_dcp_merge_select(
            lds_base,
            scores_rm_ptr,
            local_idx_ptr,
            mla_bt_ptr,
            owned_slots_ptr,
            owned_cnt_ptr,
            dcp_rank,
            stride_mla_bt,
            max_mla_blocks,
            num_mla_blocks,
            mla_blk_stride_rows,
            m_rows,
            next_n,
            bid,
            tid,
            wave,
            lane,
            W_DCP=dcp_size,
            MLA_BLOCK_SIZE=mla_block_size,
        )
        stage_dcp_q_unpack_quant(
            q_src_ptr,
            q_fp8_dcp_ptr,
            m_rows,
            bid,
            wave,
            lane,
            W_DCP=dcp_size,
            Q_IS_AG=q_is_ag,
            GRID_BLOCKS=grid_blocks,
        )
        grid_barrier(ctrl_ptr, 0, target, tid, bid, bump_epoch_gen=gen)

        # Grid-uniform split count for 24-head groups (H_GROUPS = dcp_size = 4 for DCP4)
        h_groups = dcp_size
        s_raw = fx.Int32(grid_blocks) // (m_rows * fx.Int32(h_groups))
        s_tok = (s_raw < fx.Int32(1)).select(
            fx.Int32(1), (s_raw < fx.Int32(64)).select(s_raw, fx.Int32(64))
        )

        stage_sparse_mla_dcp(
            lds_base,
            q_fp8_dcp_ptr,
            owned_slots_ptr,
            owned_cnt_ptr,
            mla_cache_ptr,
            mla_partial_ptr,
            mla_lse_ptr,
            att_partial_ptr,
            lse_partial_ptr,
            num_mla_blocks,
            mla_blk_stride_rows,
            m_rows,
            mla_sm_scale,
            s_tok,
            bid,
            tid,
            wave,
            lane,
            W_DCP=dcp_size,
            IS_LSE_BASE_E=is_lse_base_e,
            GRID_BLOCKS=grid_blocks,
        )
        # Skip barrier 1 + reduce completely when s_tok == 1 (e.g. M=48 -> 288 direct CTAs!)
        # Uses dedicated CTRL_REF_EPOCH for barrier slot 1 so mixing M=24/32/48 never drifts counters!
        if s_tok > fx.Int32(1):
            rgen = fx.Int32(
                bo.buffer_load(
                    ctrl_rs,
                    fx.Int32(CTRL_REF_EPOCH),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            rtarget = (rgen + fx.Int32(1)) * fx.Int32(grid_blocks)
            grid_barrier(ctrl_ptr, 1, rtarget, tid, bid)
            if (bid == fx.Int32(0)) & (tid == fx.Int32(0)):
                bo.buffer_store(
                    rgen + fx.Int32(1),
                    ctrl_rs,
                    fx.Int32(CTRL_REF_EPOCH),
                    cache_modifier=CPOL_DEV,
                )
            stage_dcp_reduce_mask(
                lds_base,
                mla_partial_ptr,
                mla_lse_ptr,
                owned_cnt_ptr,
                att_partial_ptr,
                lse_partial_ptr,
                m_rows,
                s_tok,
                bid,
                tid,
                wave,
                lane,
                W_DCP=dcp_size,
                IS_LSE_BASE_E=is_lse_base_e,
                GRID_BLOCKS=grid_blocks,
            )

    @flyc.jit
    def launch(
        scores_rm_ptr: Int64,
        local_idx_ptr: Int64,
        mla_bt_ptr: Int64,
        q_src_ptr: Int64,
        mla_cache_ptr: Int64,
        owned_slots_ptr: Int64,
        owned_cnt_ptr: Int64,
        q_fp8_dcp_ptr: Int64,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        att_partial_ptr: Int64,
        lse_partial_ptr: Int64,
        ctrl_ptr: Int64,
        dcp_rank: Int32,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        m_rows: Int32,
        next_n: Int32,
        mla_sm_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            scores_rm_ptr,
            local_idx_ptr,
            mla_bt_ptr,
            q_src_ptr,
            mla_cache_ptr,
            owned_slots_ptr,
            owned_cnt_ptr,
            q_fp8_dcp_ptr,
            mla_partial_ptr,
            mla_lse_ptr,
            att_partial_ptr,
            lse_partial_ptr,
            ctrl_ptr,
            dcp_rank,
            stride_mla_bt,
            max_mla_blocks,
            num_mla_blocks,
            mla_blk_stride_rows,
            m_rows,
            next_n,
            mla_sm_scale,
        ).launch(grid=(grid_blocks,), block=(THREADS,), stream=stream)

    compiled = flyc.compile(
        launch, *([0] * 13 + [1] * 7 + [0.1, fx.Stream(None)]), compile_only=True
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= req_occ, (
        f"{kname} occupancy {info['occ']} < required {req_occ}! ({info})"
    )
    assert info["spill"] == 0, f"{kname} has {info['spill']} VGPR spills! ({info})"
    return compiled, info


@functools.cache
def build_persist_dsa_dcp_back(
    m_pad: int,
    has_o_proj: bool,
    att_is_hm: bool,
    grid_blocks: int,
):
    """DCP-L2b (~12 KB ELF): Zero-transpose W_UV + Sigmoid Gate + optional fused o_proj."""
    assert m_pad in (16, 32, 48)
    assert grid_blocks in (256, 512)
    req_occ = grid_blocks // 256
    kname = f"k3_dsa_dcp_l2b_mp{m_pad}_g{grid_blocks}_op{int(has_o_proj)}_hm{int(att_is_hm)}_gfx1250"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        att_ptr: Int64,
        w_uv_kn_ptr: Int64,
        front_out_ptr: Int64,
        core_ptr: Int64,
        w_o_ptr: Int64,
        out_ptr: Int64,
        ctrl_ptr: Int64,
        m_rows: Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)

        @fx.struct
        class SharedArena:
            buf: fx.Array[fx.Int8, _DCP_LDS_BYTES, 16]

        arena = fx.SharedAllocator(static=True).allocate(SharedArena).peek()
        lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))

        stage_dcp_vup_gate(
            lds_base,
            att_ptr,
            w_uv_kn_ptr,
            front_out_ptr,
            core_ptr,
            m_rows,
            bid,
            tid,
            wave,
            lane,
            M_PAD=m_pad,
            ATT_IS_HM=att_is_hm,
            GRID_BLOCKS=grid_blocks,
            CORE_CPOL=(CPOL_DEV if has_o_proj else 0),
        )
        if const_expr(has_o_proj):
            gen = fx.Int32(
                bo.buffer_load(
                    rsrc(ctrl_ptr),
                    fx.Int32(CTRL_EPOCH),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            target = (gen + fx.Int32(1)) * fx.Int32(grid_blocks)
            grid_barrier(ctrl_ptr, 0, target, tid, bid, bump_epoch_gen=gen)
            stage_o_proj(
                lds_base,
                core_ptr,
                w_o_ptr,
                out_ptr,
                m_rows,
                bid,
                wave,
                lane,
                M_PAD=m_pad,
                GRID_BLOCKS=grid_blocks,
            )

    @flyc.jit
    def launch(
        att_ptr: Int64,
        w_uv_kn_ptr: Int64,
        front_out_ptr: Int64,
        core_ptr: Int64,
        w_o_ptr: Int64,
        out_ptr: Int64,
        ctrl_ptr: Int64,
        m_rows: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            att_ptr,
            w_uv_kn_ptr,
            front_out_ptr,
            core_ptr,
            w_o_ptr,
            out_ptr,
            ctrl_ptr,
            m_rows,
        ).launch(grid=(grid_blocks,), block=(THREADS,), stream=stream)

    compiled = flyc.compile(
        launch, *([0] * 7 + [1, fx.Stream(None)]), compile_only=True
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= req_occ, (
        f"{kname} occupancy {info['occ']} < required {req_occ}! ({info})"
    )
    assert info["spill"] == 0, f"{kname} has {info['spill']} VGPR spills! ({info})"
    return compiled, info
