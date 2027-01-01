# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L1a stages for M <= 16 at grid 256 with a direct Q path.

Every W_FRONT tile is 16 columns over the full K in one workgroup: three waves stream one K split each, so no
partial sum leaves the workgroup. Tiles that feed later stages (Q, KV, index) run first, the gate columns, which
only L2 reads, run behind them. Every W_MID workgroup normalizes Q itself instead of waiting for a row owner.
The order of every floating point sum is that of the split-K=3 GEMM and of the row-owner norm.
"""

from __future__ import annotations

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import tdm_ops_gfx1250 as tdm_ops
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .common import (
    CPOL_DEV,
    CPOL_HT,
    CPOL_NT,
    CTRL_BAR0,
    CTRL_REFINE,
    FRONT_N,
    HIDDEN,
    IDX_D,
    IDX_H,
    IDX_PAGE,
    KV_LORA,
    LQ,
    N_HEADS,
    QK_ROPE,
    TOPK,
    V_DIM,
    WAVE,
    bf16_pair_i32,
    bf_hi,
    bf_lo,
    divmod_block_size,
    gptr_i32,
    hw_rsq,
    lds_ld_f32,
    lds_ld_i32,
    lds_ld_v4i32,
    lds_st_f32,
    lds_st_i32,
    lds_st_v4i32,
    mxfp4_scale_from_amax,
    mxfp8_scale_from_amax,
    quant_mxfp4_pair_e2m1,
    raw_barrier,
    rsrc,
    tdm_load_2d_vnop,
    traced,
    uni,
    wave_sum_f32,
    wave_sum_i32,
)
from .front_idx import (
    CTRL_ANY_LONG,
    CTRL_PLAN_CNT,
    CTRL_PLAN_START,
    TAB_STRIDE,
    TAB_THRESH,
)

# 16-column tiles of W_FRONT: Q 0..95, KV 96..131, gate 132..323, index K/V 324..333.
F_KV, F_GATE, F_IDX = 96, 132, 324
# Private words of the L1a control buffer, one 128-byte line each. Every counter gains 256 per launch, so its
# target follows from the start counter and wraps with it.
W_START, W_Q, W_KV, W_IDX = 1280, 1312, 1344, 1376
SLOT_Q, SLOT_KV, SLOT_IDX = W_Q - CTRL_BAR0, W_KV - CTRL_BAR0, W_IDX - CTRL_BAR0
N_EARLY = 142  # workgroups whose first tile feeds a later stage
BK_F = 256
PITCH_F = BK_F + 8  # 16 bytes of padding per LDS row
A_TILE = 16 * PITCH_F * 2
STAGE_F = 2 * A_TILE


def l1a_roles(bid):
    """(first front tile, second front tile or -1, W_MID tile or 255) of a workgroup.

    0..95 Q + index-Q mid tile, 96..141 KV or index + mid tile + gate, 142..223 gate + mid tile, 224..255 two gate tiles."""
    i = fx.Int32
    t1 = (bid < i(F_GATE)).select(
        bid,
        (bid < i(N_EARLY)).select(bid + i(F_IDX - F_GATE), bid - i(N_EARLY - F_GATE)),
    )
    t2 = ((bid >= i(96)) & (bid < i(N_EARLY))).select(
        bid + i(182), (bid >= i(224)).select(bid + i(22), i(-1))
    )
    mid = (bid < i(128)).select(
        bid + i(96), (bid < i(224)).select(bid - i(128), i(255))
    )
    return t1, t2, mid


def launch_target(prev):
    """Counter value that ends the launch whose start counter returned `prev`."""
    return (prev & fx.Int32(-256)) + fx.Int32(256)


@traced
def front_tile16(
    lds_base,
    hidden_ptr,
    w_front_ptr,
    front_out_ptr,
    ctrl_ptr,
    m_rows,
    f,
    tid,
    wave,
    lane,
    *,
    SLOTS: int,
    COUNT: bool,
    stamp=lambda: None,
    NO_A: bool = False,
    NO_MM: bool = False,
    trace=None,
):
    """W_FRONT[16 f .. 16 f + 15] on all rows. Waves 0..2 own the K splits (10, 9, 9 tiles of 256): each issues its
    own loads and waits for them, so the tile has one workgroup barrier."""
    lane16 = lane % fx.Int32(16)
    half = lane // fx.Int32(16)
    row_off = lane16 * fx.Int32(PITCH_F * 2) + half * fx.Int32(16)
    red_off = (lane16 * fx.Int32(16) + half * fx.Int32(8)) * fx.Int32(4)
    if wave < fx.Int32(3):
        s = uni(wave)
        k0 = (s == fx.Int32(0)).select(
            fx.Int32(0), (s == fx.Int32(1)).select(fx.Int32(2560), fx.Int32(4864))
        )
        ring = fx.Int32(lds_base) + s * fx.Int32(SLOTS * STAGE_F)
        b_addr = fx.Int64(w_front_ptr) + (
            fx.Int64(uni(f)) * fx.Int64(16 * HIDDEN) + fx.Int64(k0)
        ) * fx.Int64(2)
        a_addr = fx.Int64(hidden_ptr) + fx.Int64(k0) * fx.Int64(2)
        g_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
        l_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16)

        def load(addr, dst, rows, cpol: int = 0):
            g = fx.Tensor(
                fx.make_view(
                    fx.inttoptr(g_ty, addr), fx.make_layout((16, BK_F), (HIDDEN, 1))
                )
            )
            l = fx.Tensor(
                fx.make_view(
                    fx.inttoptr(l_ty, dst), fx.make_layout((16, BK_F), (PITCH_F, 1))
                )
            )
            tdm_load_2d_vnop(
                tdm_ops.make_tensor_descriptor_2d(
                    global_ptr=g,
                    lds_memref=l,
                    global_offset=(0, 0),
                    tensor_shape=(16, BK_F),
                    strides=(HIDDEN, 1),
                    tile_shape=(16, BK_F),
                    elem_bytes=2,
                    pad_interval=BK_F,
                    pad_amount=PITCH_F - BK_F,
                    num_warps=1,
                    oob_outer_bound=rows,
                ),
                cache_policy=cpol,
            )

        def issue(kt):
            dst = ring + fx.Int32((kt % SLOTS) * STAGE_F)
            load(b_addr + fx.Int64(kt * BK_F * 2), dst, None, cpol=CPOL_NT)
            if const_expr(not NO_A):
                load(
                    a_addr + fx.Int64(kt * BK_F * 2),
                    dst + fx.Int32(A_TILE),
                    m_rows,
                    cpol=CPOL_HT,
                )

        def frag(base, off):
            lo = lds_ld_v4i32(base + row_off, fx.Int32(off))
            hi = lds_ld_v4i32(base + row_off, fx.Int32(off + 32))
            t = fx.make_rmem_tensor(16, fx.BFloat16)
            t.store(lo.shuffle(hi, list(range(8))).bitcast(fx.BFloat16))
            return t

        mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        acc = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(2)]
        for t in acc:
            t.store(Vec.filled(8, 0.0, fx.Float32))

        def tile(kt):
            per = 1 if NO_A else 2
            c0 = per * (min(kt + SLOTS, 10) - kt - 1)
            c1 = per * (min(kt + SLOTS, 9) - kt - 1)
            if const_expr(c0 == c1 or c1 < 0):
                tdm_ops.tensor_wait(c0)
            else:
                if s == fx.Int32(0):
                    tdm_ops.tensor_wait(c0)
                else:
                    tdm_ops.tensor_wait(c1)
            # The whole tile goes to registers first: its slot is refilled at once, and the products run back to back
            # while the next tile leaves LDS.
            if const_expr(trace is not None):
                trace(kt, 0)
            src = ring + fx.Int32((kt % SLOTS) * STAGE_F)
            fr = [
                (frag(src, i * 64), frag(src + fx.Int32(A_TILE), i * 64))
                for i in range_constexpr(8)
            ]
            if const_expr(trace is not None):
                rocdl.s_wait_dscnt(0)
                trace(kt, 1)
            if const_expr(kt + SLOTS < 9):
                rocdl.s_wait_dscnt(0)
                issue(kt + SLOTS)
            elif const_expr(kt + SLOTS == 9):
                if s == fx.Int32(0):
                    rocdl.s_wait_dscnt(0)
                    issue(9)
            if const_expr(trace is not None):
                trace(kt, 2)
            for i in range_constexpr(0 if NO_MM else 8):
                fx.gemm(mma, acc[i // 4], fr[i][0], fr[i][1], acc[i // 4])

        for p in range_constexpr(SLOTS):
            issue(p)
        for kt in range_constexpr(9):
            tile(kt)
        if s == fx.Int32(0):
            tile(9)
        v0 = Vec(acc[0].load())
        v1 = Vec(acc[1].load())
        p = [fx.Float32(v0[j]) + fx.Float32(v1[j]) for j in range_constexpr(8)]
        lds_st_v4i32(
            ring, red_off, Vec.from_elements(p[:4], fx.Float32).bitcast(fx.Int32)
        )
        lds_st_v4i32(
            ring,
            red_off + fx.Int32(16),
            Vec.from_elements(p[4:], fx.Float32).bitcast(fx.Int32),
        )
    stamp()
    raw_barrier()
    if (wave == fx.Int32(0)) & (lane16 < m_rows):
        q = []
        for s_i in range_constexpr(3):
            b = fx.Int32(lds_base) + fx.Int32(s_i * SLOTS * STAGE_F)
            q.append(lds_ld_v4i32(b, red_off).bitcast(fx.Float32))
            q.append(lds_ld_v4i32(b, red_off + fx.Int32(16)).bitcast(fx.Float32))
        out = []
        for h in range_constexpr(2):
            t4 = [
                fx.Float32(q[h][j]) + fx.Float32(q[2 + h][j]) + fx.Float32(q[4 + h][j])
                for j in range_constexpr(4)
            ]
            out.append(bf16_pair_i32(t4[0], t4[1]))
            out.append(bf16_pair_i32(t4[2], t4[3]))
        dst = lane16 * fx.Int32(FRONT_N // 2) + f * fx.Int32(8) + half * fx.Int32(4)
        bo.buffer_store(
            Vec.from_elements(out, fx.Int32),
            rsrc(front_out_ptr),
            dst,
            cache_modifier=CPOL_DEV,
        )
    if const_expr(COUNT):
        rocdl.s_wait_storecnt(0)
        if (tid == fx.Int32(0)) & ((f < fx.Int32(F_GATE)) | (f >= fx.Int32(F_IDX))):
            # 96, 36 and 10 producers: the first of each group tops the sum up to 256.
            i = fx.Int32
            word = (f < i(F_KV)).select(
                i(W_Q), (f < i(F_GATE)).select(i(W_KV), i(W_IDX))
            )
            credit = i(1)
            credit = (f == i(0)).select(i(256 - 95), credit)
            credit = (f == i(F_KV)).select(i(256 - 35), credit)
            credit = (f == i(F_IDX)).select(i(256 - 9), credit)
            _ = fx.atomic_add(
                gptr_i32(fx.Int64(ctrl_ptr) + fx.Int64(word) * fx.Int64(4)),
                credit,
                syncscope="agent",
            )
    raw_barrier()


@traced
def preload_q_norm_w(nw_lds, q_nw_ptr, wave, lane):
    """Waves 3..5, idle during the front tile, put the 1536 Q norm weights into LDS."""
    if (wave >= fx.Int32(3)) & (wave < fx.Int32(6)):
        for i in range_constexpr(2):
            c = ((wave - fx.Int32(3)) * fx.Int32(2) + fx.Int32(i)) * fx.Int32(32) + lane
            v = Vec(
                bo.buffer_load(
                    rsrc(q_nw_ptr), c * fx.Int32(4), vec_width=4, dtype=T.i32
                )
            )
            lds_st_v4i32(nw_lds, c * fx.Int32(16), v)


@traced
def fill_q_norm(
    stage_a_addr, a_pitch: int, front_out_ptr, nw_lds, eps_q_f32, m_rows, wave, lane
):
    """RMS norm of Q straight into the A tiles of W_MID, one row per wave (two for M > 8)."""
    fo_rs = rsrc(front_out_ptr)
    for rr in range_constexpr(2):
        row = wave + fx.Int32(8 * rr)
        if row < m_rows:
            base = row * fx.Int32(FRONT_N // 2)
            raw = [
                Vec(
                    bo.buffer_load(
                        fo_rs,
                        base + (fx.Int32(w * 32) + lane) * fx.Int32(4),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                for w in range_constexpr(6)
            ]
            vals = []
            ws = []
            for w in range_constexpr(6):
                v = []
                sq = fx.Float32(0.0)
                for j in range_constexpr(4):
                    lo = bf_lo(raw[w][j])
                    hi = bf_hi(raw[w][j])
                    v.append(lo)
                    v.append(hi)
                    sq = sq + lo * lo + hi * hi
                vals.append(v)
                ws.append(wave_sum_f32(sq))
            q_ss = ws[0]
            for w in range_constexpr(1, 6):
                q_ss = q_ss + ws[w]
            rq = hw_rsq(q_ss * fx.Float32(1.0 / LQ) + eps_q_f32)
            for w in range_constexpr(6):
                nw4 = lds_ld_v4i32(nw_lds, (fx.Int32(w * 32) + lane) * fx.Int32(16))
                out = []
                for j in range_constexpr(4):
                    o0 = vals[w][2 * j] * rq * bf_lo(nw4[j])
                    o1 = vals[w][2 * j + 1] * rq * bf_hi(nw4[j])
                    out.append(bf16_pair_i32(o0, o1))
                lds_st_v4i32(
                    stage_a_addr(fx.Int32(w)),
                    row * fx.Int32(a_pitch * 2) + lane * fx.Int32(16),
                    Vec.from_elements(out, fx.Int32),
                )


@traced
def plan_split(ctrl_ptr, seq_lens_ptr, batch_size, next_n, lane, *, GRID_BLOCKS: int):
    """One wave: exact proportional split of the L1b workgroups over the requests, and reset of its flags."""
    ctrl_rs = rsrc(ctrl_ptr)
    sl_rs = rsrc(seq_lens_ptr)
    if lane == fx.Int32(0):
        bo.buffer_store(
            fx.Int32(0), ctrl_rs, fx.Int32(CTRL_REFINE), cache_modifier=CPOL_DEV
        )
        bo.buffer_store(fx.Int32(0), ctrl_rs, fx.Int32(120), cache_modifier=CPOL_DEV)
        bo.buffer_store(fx.Int32(0), ctrl_rs, fx.Int32(121), cache_modifier=CPOL_DEV)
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
        np = (mc > fx.Int32(TOPK)).select(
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
        bn = (lane < batch_size).select(np, fx.Int32(-1))
        bi = lane
        for off_a in (16, 8, 4, 2, 1):
            on = bn.shuffle_xor(off_a, WAVE)
            oi = bi.shuffle_xor(off_a, WAVE)
            take = (on > bn) | ((on == bn) & (oi < bi))
            bn = take.select(on, bn)
            bi = take.select(oi, bi)
        gb = gb + (lane == bi).select(diff, fx.Int32(0))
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


@traced
def kv_pack(
    lds_base,
    front_out_ptr,
    kv_nw_ptr,
    mla_cache_ptr,
    mla_slots_ptr,
    idx_tab_ptr,
    stride_mla_blk,
    eps_kv_f32,
    t,
    tid,
    wave,
    lane,
    *,
    MLA_BLOCK_SIZE: int,
):
    """Row owner: KV RMS norm and fp8_k3_mla_640 record on waves 6 and 7 (same lanes as the split-K build)."""
    if tid < fx.Int32(TAB_STRIDE):
        bo.buffer_store(
            fx.Int32(0),
            rsrc(idx_tab_ptr),
            t * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_THRESH) + tid,
            cache_modifier=CPOL_DEV,
        )
    fo_rs = rsrc(front_out_ptr)
    row_base_i32 = t * fx.Int32(FRONT_N // 2)
    kv_tid = tid - fx.Int32(192)
    vals = [fx.Float32(0.0)] * 8
    if wave >= fx.Int32(6):
        raw4 = Vec(
            bo.buffer_load(
                fo_rs,
                row_base_i32 + fx.Int32(LQ // 2) + kv_tid * fx.Int32(4),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        sq = fx.Float32(0.0)
        nv = []
        for j in range_constexpr(4):
            lo = bf_lo(raw4[j])
            hi = bf_hi(raw4[j])
            nv.append(lo)
            nv.append(hi)
            sq = sq + lo * lo + hi * hi
        vals = nv
        w_sq = wave_sum_f32(sq)
        if lane == fx.Int32(0):
            lds_st_f32(lds_base, wave * fx.Int32(4), w_sq)
    raw_barrier()
    if wave >= fx.Int32(6):
        kv_ss = lds_ld_f32(lds_base, fx.Int32(24)) + lds_ld_f32(lds_base, fx.Int32(28))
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
            kw4 = Vec(
                bo.buffer_load(
                    rsrc(kv_nw_ptr), kv_tid * fx.Int32(4), vec_width=4, dtype=T.i32
                )
            )
            kn = []
            am = fx.Float32(0.0)
            for j in range_constexpr(4):
                x0 = fx.Float32((vals[2 * j] * rkv * bf_lo(kw4[j])).to(fx.BFloat16))
                x1 = fx.Float32((vals[2 * j + 1] * rkv * bf_hi(kw4[j])).to(fx.BFloat16))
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
            bo.buffer_store(p2, rec_rs, kv_tid * fx.Int32(2), cache_modifier=CPOL_DEV)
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
            ra_lo = fx.Int64(lds_ld_i32(lds_base, fx.Int32(100))) & fx.Int64(0xFFFFFFFF)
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
    raw_barrier()


@traced
def idx_packs(
    front_out_ptr,
    k_norm_w_ptr,
    k_norm_b_ptr,
    idx_cache_ptr,
    idx_slots_ptr,
    weights_ptr,
    stride_idx_blk,
    eps_idx_f32,
    weight_scale_f32,
    softmax_scale_f32,
    t,
    wave,
    lane,
    *,
    IDX_SLOT_WORDS: int,
):
    """Row owner: indexer K LayerNorm and MXFP4 cache write on wave 0, indexer V weights on wave 1."""
    fo_rs = rsrc(front_out_ptr)
    row_base_i32 = t * fx.Int32(FRONT_N // 2)
    if wave == fx.Int32(0):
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
            pg_rs = bo.create_buffer_resource_from_addr(
                fx.Int64(idx_cache_ptr) + fx.Int64(page) * fx.Int64(stride_idx_blk)
            )
            if (lane & fx.Int32(1)) == fx.Int32(0):
                bo.buffer_store(
                    dw,
                    pg_rs,
                    poff * fx.Int32(16) + (lane >> fx.Int32(1)),
                    cache_modifier=CPOL_DEV,
                )
            s0 = fx.Int32(rocdl.readlane(T.i32, exp.ir_value(), fx.Int32(0).ir_value()))
            s1 = fx.Int32(rocdl.readlane(T.i32, exp.ir_value(), fx.Int32(8).ir_value()))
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
