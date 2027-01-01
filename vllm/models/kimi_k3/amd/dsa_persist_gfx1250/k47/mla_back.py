# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage Group B of persistent FlyDSL gfx1250 DSA DCP1 monokernel:
4. Native arbitrary-block-size (2560 / 2304 / pow2 / any) fp8_k3_mla_640 Sparse MLA:
     - Online MX-FP8 Q quantization in LDS (ql_nope[512] + q_pe[64])
     - Hardware TDM Gather Load (3-stage ring, 720 B/row zero bank conflicts)
     - Transposed MX-FP8 QK WMMA (16x16x128) -> Zero-Shuffle online softmax ->
       ds_load_tr8_b64 + cvt_scale_pk8_bf16_fp8 + BF16 PV WMMA (16x16x32)
     - 1 CTA handles all 24 heads of (token, split) -> ZERO duplicate KV reads!
5. Fused LSE Split-K Reduce + W_UV [24, 128, 512] BF16 TDM WMMA + Sigmoid Output Gate:
     - ZERO `att` HBM roundtrip (reduced att stays in LDS!)
     - Reads gate directly from front_out (ZERO gate copy!)
6. Fused o_proj [7168, 3072] BF16 TDM WMMA (224 CTAs, BN=32, BK=256, 0 split-K!),
     gated by `HAS_O_PROJ: Constexpr[bool]` for Stage B 4-GPU K2 handoff!
"""

from __future__ import annotations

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
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import front_async, pairs
from .common import (
    BLOCKS,
    CPOL_DEV,
    CPOL_HT,
    CPOL_NT,
    CTRL_BAR0,
    CTRL_EPOCH,
    CTRL_HEALTH,
    CTRL_L2_TAG,
    CTRL_SK_O512,
    FRONT_N,
    HIDDEN,
    KV_LORA,
    LOG2E,
    LQ,
    N_HEADS,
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
    divmod_block_size,
    gptr_i32,
    grid_barrier,
    hw_exp2,
    hw_log2,
    hw_rcp,
    lds_ld_f32,
    lds_atomic_add_i32,
    lds_ld_i32,
    lds_ld_v2i32,
    now64,
    uni,
    lds_ld_v4i32,
    lds_st_f32,
    lds_st_i32,
    lds_st_v2i32,
    lds_st_v4i32,
    mxfp8_scale_from_amax,
    probe,
    raw_barrier,
    rsrc,
    tdm_gather_vnop,
    tdm_load_2d_vnop,
    traced,
    wave_max_f32,
    wave_sum_f32,
    xor16_f32,
)

# Exact sigmoid log2e constant matching aiter _sigmoid_exp2 & dsa_mono_epilogue.py
_LOG2E_SIG = 1.44269504089
_GATE_OFFSET_BF16 = LQ + KV_LORA + QK_ROPE  # 1536 + 512 + 64 = 2112
_MLA_ROW_LDS = 720  # 5 chunks x (128 + 16) B: 0 bank conflicts!
_MLA_TILE_KEYS = 32
_MLA_TILE_BYTES = _MLA_TILE_KEYS * _MLA_ROW_LDS  # 23,040 B


# ---------------------------------------------------------------------------
# Stage 4: Native block_size Sparse MLA (fp8_k3_mla_640, Hardware TDM Gather!)
# ---------------------------------------------------------------------------
@traced
def stage_sparse_mla(
    lds_base,
    ql_nope_ptr,  # [M, 24, 512] bf16
    q_pe_ptr,  # [M, 24, 64] bf16
    topk_out_ptr,  # [M, 2048] int32 (request-local token indices, -1 pad)
    mla_bt_ptr,  # [B, max_mla_blocks] int32
    seq_lens_ptr,  # [M] int32
    mla_cache_ptr,  # [num_mla_blocks, MLA_BLOCK_SIZE, 640] uint8
    mla_partial_ptr,  # [256, 24, 512] fp32
    mla_lse_ptr,  # [256, 24] fp32
    stride_mla_bt,
    max_mla_blocks,
    num_mla_blocks,
    m_rows,
    next_n,
    sm_scale_f32,
    bid,
    tid,
    wave,
    lane,
    *,
    MLA_BLOCK_SIZE: int,
    GRID_BLOCKS: int = BLOCKS,
    Q_IS_FP8: bool = False,
    PARTIAL_BF16: bool = True,
    mla_blk_stride_rows=None,
    FROM_PREV_LAUNCH: bool = False,
    ROW_XCC: bool = False,
    LSE_ROWS: bool = False,
    early=None,
):
    """ROW_XCC: row t runs on workgroups t, t + M, ... For M = 8 or 16 that is one XCC, because workgroup b
    runs on XCC b & 7. Only speed depends on it. LSE_ROWS: LSE layout [row, head, split] instead of
    [split, head], so a head's weights are one contiguous load. `early` holds what the caller has loaded: the
    row length, the positions of the first tiles for a full row, and the block table (in LDS)."""
    s_tok_raw = fx.Int32(GRID_BLOCKS) // m_rows
    if const_expr(GRID_BLOCKS == 256):
        s_cap = (m_rows > fx.Int32(8)).select(fx.Int32(16), fx.Int32(64))
        s_tok = (s_tok_raw < s_cap).select(s_tok_raw, s_cap)
    else:
        s_tok = (s_tok_raw < fx.Int32(64)).select(s_tok_raw, fx.Int32(64))
    active_ctas = m_rows * s_tok

    if bid < active_ctas:
        if const_expr(early is not None):
            t, sp = early["t"], early["sp"]
            part_i = t * s_tok + sp
            req_b = early["req_b"]
        elif const_expr(ROW_XCC):
            t = bid % m_rows
            sp = bid // m_rows
            part_i = t * s_tok + sp
            req_b = t // next_n
        else:
            t = bid // s_tok
            sp = bid % s_tok
            part_i = bid
            req_b = t // next_n
        if const_expr(LSE_ROWS):
            lse_base, lse_step = t * fx.Int32(N_HEADS) * s_cap + sp, s_cap
        else:
            lse_base, lse_step = part_i * fx.Int32(N_HEADS), fx.Int32(1)

        if const_expr(early is not None):
            seq_l = early["seq_l"]
        else:
            sl_rs = rsrc(seq_lens_ptr)
            seq_l = fx.Int32(bo.buffer_load(sl_rs, t, vec_width=1, dtype=T.i32))
        kv_len = (seq_l < fx.Int32(TOPK)).select(seq_l, fx.Int32(TOPK))
        n_tiles_tot = (kv_len + fx.Int32(_MLA_TILE_KEYS - 1)) // fx.Int32(
            _MLA_TILE_KEYS
        )
        # Dynamic short-context / small-kv split cap: keep >= 2 tiles/split always
        # (M=24/32 already capped to 256 CTAs above; M=48 ctx=512 gets 384 CTAs instead of 192!).
        min_tiles = 2
        s_need = (n_tiles_tot + fx.Int32(min_tiles - 1)) // fx.Int32(min_tiles)
        s_eff = (s_need < s_tok).select(s_need, s_tok)
        s_eff = (s_eff > fx.Int32(0)).select(s_eff, fx.Int32(1))
        if const_expr(early is not None):
            base_t, rem_t = early["base_t"], early["rem_t"]
            p0 = early["pos"][0]
            p1 = early["pos"][1]
            p2 = early["pos"][2]
            if kv_len < fx.Int32(TOPK):
                base_t = n_tiles_tot // s_eff
                rem_t = n_tiles_tot % s_eff
                first = sp * base_t + (sp < rem_t).select(sp, rem_t)
                p0 = early["load_pos"](first, 0)
                p1 = early["load_pos"](first, 1)
                p2 = early["load_pos"](first, 2)
        else:
            base_t = n_tiles_tot // s_eff
            rem_t = n_tiles_tot % s_eff
        n_my_act = base_t + (sp < rem_t).select(fx.Int32(1), fx.Int32(0))
        n_my = (sp < s_eff).select(n_my_act, fx.Int32(0))
        tile_start = sp * base_t + (sp < rem_t).select(sp, rem_t)

        lse_rs = rsrc(mla_lse_ptr)
        part_rs = rsrc(mla_partial_ptr)

        if n_my == fx.Int32(0):
            # Empty split: write -1e30 LSE so reduce skips it!
            if tid < fx.Int32(N_HEADS):
                bo.buffer_store(
                    fx.Float32(-1.0e30),
                    lse_rs,
                    lse_base + tid * lse_step,
                    cache_modifier=CPOL_DEV,
                )
        else:
            # LDS layout (total = 143,616 B <= 160 KB -> occ = 2!):
            #   [0 .. 24576)      : Q_LDS [32, 720] = 23,040 B (aligned 24,576 B)
            #   [24576 .. 116736) : KV_RING 4 stages x 32 rows x 720 B = 92,160 B (2 tiles in flight!)
            #   [116736 .. 124928): SLOT_LDS [64 tiles, 32 keys] int32 (8,192 B)
            #   [124928 .. 125184): VAL_MASK [64 tiles] int32 (256 B)
            #   [125184 .. 127232): SC_LDS [8 waves, 2 jl, 32 keys] fp32 (2,048 B)
            #   [127232 .. 143616): QK_RED_LDS [2 hb, 4 vw, 4 planes, 32 lanes, 16 B] (16,384 B, 0 bank conflict!)
            Q_LDS = lds_base
            KV_RING = lds_base + fx.Int32(24576)
            SLOT_LDS = lds_base + fx.Int32(116736)
            VAL_MASK = lds_base + fx.Int32(124928)
            SC_LDS = lds_base + fx.Int32(125184)
            QK_RED_LDS = lds_base + fx.Int32(127232)

            lane16 = lane % fx.Int32(16)
            half = lane // fx.Int32(16)

            tk_rs = rsrc(topk_out_ptr)
            bt_rs = rsrc(mla_bt_ptr)
            blk_stride_r = (
                mla_blk_stride_rows
                if const_expr(mla_blk_stride_rows is not None)
                else fx.Int32(MLA_BLOCK_SIZE)
            )
            num_slots = (num_mla_blocks - fx.Int32(1)) * blk_stride_r + fx.Int32(
                MLA_BLOCK_SIZE
            )
            u8_g_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 16)
            u8_l_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
            g_cache_v = fx.Tensor(
                fx.make_view(
                    fx.inttoptr(u8_g_ty, fx.Int64(mla_cache_ptr)),
                    fx.make_layout((1, 640), (640, 1)),
                )
            )

            tk_cpol = 0 if FROM_PREV_LAUNCH else CPOL_DEV

            def compute_tile_slot(tile_idx):
                k_idx = tile_idx * fx.Int32(_MLA_TILE_KEYS) + lane
                in_rng = k_idx < kv_len
                k_cl = in_rng.select(k_idx, fx.Int32(0))
                pos = fx.Int32(
                    bo.buffer_load(
                        tk_rs,
                        t * fx.Int32(TOPK) + k_cl,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=tk_cpol,
                    )
                )
                blk_idx, off_in_blk = divmod_block_size(pos, MLA_BLOCK_SIZE)
                pos_ok = in_rng & (pos >= fx.Int32(0)) & (blk_idx < max_mla_blocks)
                blk_cl = pos_ok.select(blk_idx, fx.Int32(0))
                phys_blk = fx.Int32(
                    bo.buffer_load(
                        bt_rs, req_b * stride_mla_bt + blk_cl, vec_width=1, dtype=T.i32
                    )
                )
                valid_k = (
                    pos_ok & (phys_blk >= fx.Int32(0)) & (phys_blk < num_mla_blocks)
                )
                slot = valid_k.select(phys_blk * blk_stride_r + off_in_blk, fx.Int32(0))
                vmask = fx.Int32(rocdl.ballot(T.i32, fx.Boolean(valid_k).ir_value()))
                return slot, vmask

            def fire_tdm_1g(stage_idx, slot, g_wave):
                """4-wave parallel gather issue: wave g in {0..3} issues rows g*8 .. g*8+7 (1 TDM/wave/tile!)."""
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
                tdm_gather_vnop(desc, _zero_dgroup_v8i32())

            def slot_of(pos, tile_idx):
                in_rng = (tile_idx * fx.Int32(_MLA_TILE_KEYS) + lane) < kv_len
                blk_idx, off_in_blk = divmod_block_size(pos, MLA_BLOCK_SIZE)
                pos_ok = in_rng & (pos >= fx.Int32(0)) & (blk_idx < max_mla_blocks)
                phys_blk = lds_ld_i32(
                    lds_base,
                    fx.Int32(_L2_BT)
                    + pos_ok.select(blk_idx, fx.Int32(0)) * fx.Int32(4),
                )
                valid_k = (
                    pos_ok & (phys_blk >= fx.Int32(0)) & (phys_blk < num_mla_blocks)
                )
                slot = valid_k.select(phys_blk * blk_stride_r + off_in_blk, fx.Int32(0))
                return slot, fx.Int32(
                    rocdl.ballot(T.i32, fx.Boolean(valid_k).ir_value())
                )

            # ---- Step 1 (4-Wave Parallel Overlapped Prologue + 4-Stage KV Ring!) ----
            #   Waves 0..3 : Wave 0 fires Q_LDS (1 TDM); Waves 0..3 cooperatively fire tiles 0, 1, 2 (3 in flight!)
            #   Waves 4..7 : Wave 4 zeros padding heads 24..31; Waves 4..7 precompute SLOT_LDS[3..n_my-1]!
            if const_expr(early is not None):
                if wave < fx.Int32(4):
                    for i in range_constexpr(3):
                        if fx.Int32(i) < n_my:
                            sl_i, vm_i = slot_of(
                                (p0, p1, p2)[i], tile_start + fx.Int32(i)
                            )
                            if (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
                                lds_st_i32(VAL_MASK, fx.Int32(i * 4), vm_i)
                            fire_tdm_1g(fx.Int32(i), sl_i, wave)
                else:
                    z4 = Vec.filled(4, 0, fx.Int32)
                    hp_base = (wave - fx.Int32(4)) * fx.Int32(2)
                    for hp_i in range_constexpr(2):
                        q_pad_h = Q_LDS + (
                            fx.Int32(N_HEADS) + hp_base + fx.Int32(hp_i)
                        ) * fx.Int32(_MLA_ROW_LDS)
                        if lane < fx.Int32(8):
                            for c_i in range_constexpr(5):
                                lds_st_v4i32(
                                    q_pad_h,
                                    fx.Int32(c_i * 144) + lane * fx.Int32(16),
                                    z4,
                                )
                        if lane < fx.Int32(5):
                            lds_st_i32(
                                q_pad_h, fx.Int32(640) + lane * fx.Int32(4), fx.Int32(0)
                            )
                    # At most 4 tiles per split on this grid, so waves 4..7 look up one tile each.
                    ti_p = wave - fx.Int32(1)
                    if ti_p < n_my:
                        sl_p, vm_p = slot_of(p0, tile_start + ti_p)
                        lds_st_i32(
                            SLOT_LDS, ti_p * fx.Int32(128) + lane * fx.Int32(4), sl_p
                        )
                        if lane == fx.Int32(0):
                            lds_st_i32(VAL_MASK, ti_p * fx.Int32(4), vm_p)
            elif const_expr(Q_IS_FP8):
                if wave < fx.Int32(4):
                    if wave == fx.Int32(0):
                        q_row_ptr = fx.Int64(ql_nope_ptr) + fx.Int64(t) * fx.Int64(
                            N_HEADS * 640
                        )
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
                        tdm_load_2d_vnop(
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
                    # Parallelize Q_LDS padding head zeroing across waves 4..7 (2 heads/wave instead of 8 on wave 4!)
                    z4 = Vec.filled(4, 0, fx.Int32)
                    hp_base = (wave - fx.Int32(4)) * fx.Int32(2)
                    for hp_i in range_constexpr(2):
                        q_pad_h = Q_LDS + (
                            fx.Int32(N_HEADS) + hp_base + fx.Int32(hp_i)
                        ) * fx.Int32(_MLA_ROW_LDS)
                        if lane < fx.Int32(8):
                            for c_i in range_constexpr(5):
                                lds_st_v4i32(
                                    q_pad_h,
                                    fx.Int32(c_i * 144) + lane * fx.Int32(16),
                                    z4,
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
            else:
                if wave < fx.Int32(4):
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
                # All waves quantize Q (3 heads/wave) when Q_IS_FP8=False + wave 7 precomputes slots
                if wave == fx.Int32(7):
                    z4 = Vec.filled(4, 0, fx.Int32)
                    for hp in range_constexpr(8):
                        q_pad_h = Q_LDS + fx.Int32((N_HEADS + hp) * _MLA_ROW_LDS)
                        if lane < fx.Int32(8):
                            for c_i in range_constexpr(5):
                                lds_st_v4i32(
                                    q_pad_h,
                                    fx.Int32(c_i * 144) + lane * fx.Int32(16),
                                    z4,
                                )
                        if lane < fx.Int32(5):
                            lds_st_i32(
                                q_pad_h, fx.Int32(640) + lane * fx.Int32(4), fx.Int32(0)
                            )
                    ti_p2 = fx.Int32(3)
                    while ti_p2 < n_my:
                        sl_p, vm_p = compute_tile_slot(tile_start + ti_p2)
                        lds_st_i32(
                            SLOT_LDS, ti_p2 * fx.Int32(128) + lane * fx.Int32(4), sl_p
                        )
                        if lane == fx.Int32(0):
                            lds_st_i32(VAL_MASK, ti_p2 * fx.Int32(4), vm_p)
                        ti_p2 = ti_p2 + fx.Int32(1)
                ql_rs = rsrc(ql_nope_ptr)
                qp_rs = rsrc(q_pe_ptr)
                one_f = fx.Float32(1.0)
                for hh in range_constexpr(3):
                    h = wave * fx.Int32(3) + fx.Int32(hh)
                    q_lds_h = Q_LDS + h * fx.Int32(_MLA_ROW_LDS)
                    ql_h_dw = (t * fx.Int32(N_HEADS) + h) * fx.Int32(KV_LORA // 2)
                    qp_h_dw = (t * fx.Int32(N_HEADS) + h) * fx.Int32(QK_ROPE // 2)
                    raw_p0 = Vec(
                        bo.buffer_load(
                            ql_rs,
                            ql_h_dw + half * fx.Int32(64) + lane16 * fx.Int32(4),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    raw_p1 = Vec(
                        bo.buffer_load(
                            ql_rs,
                            ql_h_dw
                            + (fx.Int32(2) + half) * fx.Int32(64)
                            + lane16 * fx.Int32(4),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    raw_pe = Vec(
                        bo.buffer_load(
                            qp_rs,
                            qp_h_dw + (lane & fx.Int32(7)) * fx.Int32(4),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    raws = (raw_p0, raw_p1)
                    for p in range_constexpr(2):
                        c = fx.Int32(p * 2) + half
                        raw4 = raws[p]
                        fv = []
                        am = fx.Float32(0.0)
                        for j in range_constexpr(4):
                            v0 = bf_lo(raw4[j])
                            v1 = bf_hi(raw4[j])
                            fv.append(v0)
                            fv.append(v1)
                            am = am.maximumf(fmath.absf(v0)).maximumf(fmath.absf(v1))
                        for off in (2, 1):
                            am = am.maximumf(am.shuffle_xor(off, WAVE))
                        eb, inv_sc = mxfp8_scale_from_amax(am)
                        v8 = Vec.from_elements(fv, fx.Float32)
                        pk2 = Vec(
                            rocdl.cvt_scalef32_pk8_fp8_f32(
                                T.vec(2, T.i32),
                                (v8 * Vec.filled(8, inv_sc, fx.Float32)).ir_value(),
                                one_f.ir_value(),
                            )
                        )
                        lds_st_v2i32(
                            q_lds_h, c * fx.Int32(144) + lane16 * fx.Int32(8), pk2
                        )
                        b0 = fx.Int32(
                            rocdl.readlane(
                                T.i32,
                                eb.ir_value(),
                                (half * fx.Int32(16) + fx.Int32(0)).ir_value(),
                            )
                        )
                        b1 = fx.Int32(
                            rocdl.readlane(
                                T.i32,
                                eb.ir_value(),
                                (half * fx.Int32(16) + fx.Int32(4)).ir_value(),
                            )
                        )
                        b2 = fx.Int32(
                            rocdl.readlane(
                                T.i32,
                                eb.ir_value(),
                                (half * fx.Int32(16) + fx.Int32(8)).ir_value(),
                            )
                        )
                        b3 = fx.Int32(
                            rocdl.readlane(
                                T.i32,
                                eb.ir_value(),
                                (half * fx.Int32(16) + fx.Int32(12)).ir_value(),
                            )
                        )
                        if lane16 == fx.Int32(0):
                            lds_st_i32(
                                q_lds_h,
                                fx.Int32(640) + c * fx.Int32(4),
                                b0
                                | (b1 << fx.Int32(8))
                                | (b2 << fx.Int32(16))
                                | (b3 << fx.Int32(24)),
                            )
                    if lane < fx.Int32(8):
                        pev = []
                        am_p = fx.Float32(0.0)
                        for j in range_constexpr(4):
                            v0 = bf_lo(raw_pe[j])
                            v1 = bf_hi(raw_pe[j])
                            pev.append(v0)
                            pev.append(v1)
                            am_p = am_p.maximumf(fmath.absf(v0)).maximumf(
                                fmath.absf(v1)
                            )
                        for off in (2, 1):
                            am_p = am_p.maximumf(am_p.shuffle_xor(off, WAVE))
                        ep, inv_p = mxfp8_scale_from_amax(am_p)
                        pv8 = Vec.from_elements(pev, fx.Float32)
                        pp2 = Vec(
                            rocdl.cvt_scalef32_pk8_fp8_f32(
                                T.vec(2, T.i32),
                                (pv8 * Vec.filled(8, inv_p, fx.Float32)).ir_value(),
                                one_f.ir_value(),
                            )
                        )
                        lds_st_v2i32(q_lds_h, fx.Int32(576) + lane * fx.Int32(8), pp2)
                        e0 = fx.Int32(
                            rocdl.readlane(T.i32, ep.ir_value(), fx.Int32(0).ir_value())
                        )
                        e1 = fx.Int32(
                            rocdl.readlane(T.i32, ep.ir_value(), fx.Int32(4).ir_value())
                        )
                        if lane == fx.Int32(0):
                            lds_st_i32(q_lds_h, fx.Int32(656), e0 | (e1 << fx.Int32(8)))

            # Wave assignment: hb in {0, 1} (heads 0..15 / 16..23), vw in {0..3} (128 V-cols/wave)
            hb = wave // fx.Int32(4)
            vw = wave % fx.Int32(4)
            q_hb_row = Q_LDS + (hb * fx.Int32(16) + lane16) * fx.Int32(_MLA_ROW_LDS)
            sc_wave_lds = SC_LDS + wave * fx.Int32(256)

            # Bit-swap for ds_load_tr8_b64 + 4-bpermute PV transpose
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

            mma_pv = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
            o_accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(8)]
            for cf in o_accs:
                cf.store(Vec.filled(8, 0.0, fx.Float32))

            m_cur = fx.Float32(-1.0e30)
            l_cur = fx.Float32(0.0)
            sm_log2 = sm_scale_f32 * fx.Float32(LOG2E)
            z8_i32 = Vec.filled(8, 0, fx.Int32)
            sc1_i32 = fx.Int32(0x7F7F7F7F)

            probe(4)
            ti = fx.Int32(0)
            if const_expr(TWO and early is not None):
                if n_my == fx.Int32(2):
                    # Exchange area and scales of the second tile: the end of ring stage 3, which is free with two tiles. The partial
                    # rows (PART_LDS, 24 of them from stage 2 on) end in front of it, a fast wave may write them while others still read here.
                    assert (
                        2 * _MLA_TILE_BYTES + N_HEADS * _L2_PART_PITCH
                        <= 4 * _MLA_TILE_BYTES - 18432
                    )
                    qk_two = (
                        QK_RED_LDS,
                        KV_RING + fx.Int32(4 * _MLA_TILE_BYTES - 18432),
                    )
                    sc_two = (
                        sc_wave_lds,
                        KV_RING
                        + fx.Int32(4 * _MLA_TILE_BYTES - 2048)
                        + wave * fx.Int32(256),
                    )
                    two_kv, two_vm, two_s, two_p, two_a = [], [], [], [], []
                    if wave < fx.Int32(4):
                        tdm_ops.tensor_wait(0)
                    raw_barrier()
                    for tt in range_constexpr(2):
                        st_idx = fx.Int32(tt)
                        kv_st = KV_RING + st_idx * fx.Int32(_MLA_TILE_BYTES)
                        vmask = lds_ld_i32(VAL_MASK, fx.Int32(tt * 4))

                        # Pre-unpack all 32 keys' PV scales (jl=0 & jl=1) in 1 LDS load + 2 LDS stores!
                        sdw_k = lds_ld_i32(
                            kv_st,
                            lane * fx.Int32(_MLA_ROW_LDS)
                            + fx.Int32(640)
                            + vw * fx.Int32(4),
                        )
                        lds_st_f32(
                            sc_two[tt],
                            lane * fx.Int32(4),
                            ((sdw_k & fx.Int32(0xFF)) << fx.Int32(23)).bitcast(
                                fx.Float32
                            ),
                        )
                        lds_st_f32(
                            sc_two[tt],
                            fx.Int32(128) + lane * fx.Int32(4),
                            (
                                ((sdw_k >> fx.Int32(16)) & fx.Int32(0xFF))
                                << fx.Int32(23)
                            ).bitcast(fx.Float32),
                        )

                        # ---- QK (4-Way Cooperative K-Split across vw=0..3: 3.3x fewer WMMAs & 4x fewer Q/K LDS loads!) ----
                        k_row0 = kv_st + lane16 * fx.Int32(_MLA_ROW_LDS)
                        k_row1 = kv_st + (fx.Int32(16) + lane16) * fx.Int32(
                            _MLA_ROW_LDS
                        )
                        acc_s0 = Vec.filled(8, 0.0, fx.Float32)
                        acc_s1 = Vec.filled(8, 0.0, fx.Float32)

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

                        # RoPE chunk 4 split across vw==0 (kb=0) & vw==1 (kb=1) -> MAX 3 WMMAs/wave (vs 10 before!)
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
                        qk_my = qk_two[tt] + wave * fx.Int32(2048) + lane * fx.Int32(16)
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
                        two_kv.append(kv_st)
                        two_vm.append(vmask)
                    raw_barrier()
                    for tt in range_constexpr(2):
                        qk_hb = qk_two[tt] + hb * fx.Int32(8192) + lane * fx.Int32(16)
                        s0a = lds_ld_v4i32(qk_hb, fx.Int32(0)).bitcast(fx.Float32)
                        s0b = lds_ld_v4i32(qk_hb, fx.Int32(512)).bitcast(fx.Float32)
                        s1a = lds_ld_v4i32(qk_hb, fx.Int32(1024)).bitcast(fx.Float32)
                        s1b = lds_ld_v4i32(qk_hb, fx.Int32(1536)).bitcast(fx.Float32)
                        for wk_q in range_constexpr(1, 4):
                            qb = qk_hb + fx.Int32(wk_q * 2048)
                            s0a = s0a + lds_ld_v4i32(qb, fx.Int32(0)).bitcast(
                                fx.Float32
                            )
                            s0b = s0b + lds_ld_v4i32(qb, fx.Int32(512)).bitcast(
                                fx.Float32
                            )
                            s1a = s1a + lds_ld_v4i32(qb, fx.Int32(1024)).bitcast(
                                fx.Float32
                            )
                            s1b = s1b + lds_ld_v4i32(qb, fx.Int32(1536)).bitcast(
                                fx.Float32
                            )
                        acc_s0 = s0a.shuffle(s0b, list(range(8)))
                        acc_s1 = s1a.shuffle(s1b, list(range(8)))

                        two_s.append((acc_s0, acc_s1))
                    for tt in range_constexpr(2):
                        # ---- Online Base-2 Softmax (directly from acc_s0/acc_s1 -> -16 VGPRs!) ----
                        t_max = fx.Float32(-1.0e30)
                        s_pair = two_s[tt]
                        for kb in range_constexpr(2):
                            for ii in range_constexpr(8):
                                k_bit = fx.Int32(kb * 16 + ii) + half * fx.Int32(8)
                                is_v = (
                                    (two_vm[tt] >> k_bit) & fx.Int32(1)
                                ) != fx.Int32(0)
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
                        l_cur = l_cur * alpha

                        p_vals = []
                        p_sum = fx.Float32(0.0)
                        for idx16 in range_constexpr(16):
                            kb = idx16 // 8
                            ii = idx16 % 8
                            k_bit = fx.Int32(kb * 16 + ii) + half * fx.Int32(8)
                            is_v = ((two_vm[tt] >> k_bit) & fx.Int32(1)) != fx.Int32(0)
                            sv = fx.Float32(s_pair[kb][ii])
                            pv = (has_any & is_v).select(
                                hw_exp2((sv - m_new) * sm_log2), fx.Float32(0.0)
                            )
                            p_vals.append(pv)
                            p_sum = p_sum + pv
                        p_sum = p_sum + xor16_f32(p_sum)
                        l_cur = l_cur + p_sum
                        m_cur = m_new

                        two_p.append(p_vals)
                        two_a.append(alpha_v)
                    for tt in range_constexpr(2):
                        for cf in o_accs:
                            cf.store(Vec(cf.load()) * two_a[tt])
                        # ---- PV: 2 scale blocks J in {2*vw, 2*vw+1} x 4 sub-blocks of 16 V-cols (1-step pipelined ds_load_tr8_b64!) ----
                        for jl in range_constexpr(2):
                            rocdl.sched_barrier(0)
                            v_chunk_off = vw * fx.Int32(144) + fx.Int32(jl * 64)
                            # Prefetch cs=0 V transpose loads BEFORE packing p_frag to hide LDS latency!
                            col_off0 = v_chunk_off + half * fx.Int32(8)
                            tr0_cur = Vec(
                                rocdl.ds_load_tr8_b64(
                                    T.vec(2, T.i32),
                                    mlir_llvm.inttoptr(
                                        mlir_llvm.PointerType.get(3),
                                        (
                                            two_kv[tt]
                                            + r_sw * fx.Int32(_MLA_ROW_LDS)
                                            + col_off0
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
                                            two_kv[tt]
                                            + (fx.Int32(16) + r_sw)
                                            * fx.Int32(_MLA_ROW_LDS)
                                            + col_off0
                                        ).ir_value(),
                                    ),
                                )
                            )

                            # 4 vector ds_load_b128 reads of pre-unpacked f32 scales
                            sc_jl_base = (
                                sc_two[tt] + fx.Int32(jl * 128) + half * fx.Int32(32)
                            )
                            sv0 = lds_ld_v4i32(sc_jl_base, fx.Int32(0)).bitcast(
                                fx.Float32
                            )
                            sv1 = lds_ld_v4i32(sc_jl_base, fx.Int32(16)).bitcast(
                                fx.Float32
                            )
                            sv2 = lds_ld_v4i32(sc_jl_base, fx.Int32(64)).bitcast(
                                fx.Float32
                            )
                            sv3 = lds_ld_v4i32(sc_jl_base, fx.Int32(80)).bitcast(
                                fx.Float32
                            )
                            sc_vecs = (sv0, sv1, sv2, sv3)
                            p_bf_elems = []
                            for g4 in range_constexpr(4):
                                sv_g = sc_vecs[g4]
                                for jj in range_constexpr(4):
                                    p_bf_elems.append(
                                        (
                                            two_p[tt][g4 * 4 + jj]
                                            * fx.Float32(sv_g[jj])
                                        ).to(fx.BFloat16)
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
                                                    two_kv[tt]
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
                                                    two_kv[tt]
                                                    + (fx.Int32(16) + r_sw)
                                                    * fx.Int32(_MLA_ROW_LDS)
                                                    + col_nxt
                                                ).ir_value(),
                                            ),
                                        )
                                    )
                                d0 = fx.Int32(
                                    rocdl.ds_bpermute(
                                        T.i32,
                                        src_tr_l * fx.Int32(4),
                                        tr0_cur[0].ir_value(),
                                    )
                                )
                                d1 = fx.Int32(
                                    rocdl.ds_bpermute(
                                        T.i32,
                                        src_tr_l * fx.Int32(4),
                                        tr0_cur[1].ir_value(),
                                    )
                                )
                                d2 = fx.Int32(
                                    rocdl.ds_bpermute(
                                        T.i32,
                                        src_tr_l * fx.Int32(4),
                                        tr1_cur[0].ir_value(),
                                    )
                                )
                                d3 = fx.Int32(
                                    rocdl.ds_bpermute(
                                        T.i32,
                                        src_tr_l * fx.Int32(4),
                                        tr1_cur[1].ir_value(),
                                    )
                                )
                                bf0 = Vec(
                                    rocdl.cvt_scale_pk8_bf16_fp8(
                                        T.vec(8, T.bf16),
                                        Vec.from_elements(
                                            [d0, d1], fx.Int32
                                        ).ir_value(),
                                        sc1_i32.ir_value(),
                                        0,
                                    )
                                )
                                bf1 = Vec(
                                    rocdl.cvt_scale_pk8_bf16_fp8(
                                        T.vec(8, T.bf16),
                                        Vec.from_elements(
                                            [d2, d3], fx.Int32
                                        ).ir_value(),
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

                    ti = fx.Int32(2)
            while ti < n_my:
                if ti + fx.Int32(2) < n_my:
                    if wave < fx.Int32(4):
                        tdm_ops.tensor_wait(2)
                elif ti + fx.Int32(1) < n_my:
                    if wave < fx.Int32(4):
                        tdm_ops.tensor_wait(1)
                else:
                    if wave < fx.Int32(4):
                        tdm_ops.tensor_wait(0)
                raw_barrier()

                # 4-wave parallel zero-HBM-load prefetch for ti+3 into free slot (ti+3)%4!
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

                # ---- QK (4-Way Cooperative K-Split across vw=0..3: 3.3x fewer WMMAs & 4x fewer Q/K LDS loads!) ----
                k_row0 = kv_st + lane16 * fx.Int32(_MLA_ROW_LDS)
                k_row1 = kv_st + (fx.Int32(16) + lane16) * fx.Int32(_MLA_ROW_LDS)
                acc_s0 = Vec.filled(8, 0.0, fx.Float32)
                acc_s1 = Vec.filled(8, 0.0, fx.Float32)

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

                # RoPE chunk 4 split across vw==0 (kb=0) & vw==1 (kb=1) -> MAX 3 WMMAs/wave (vs 10 before!)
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

                # ---- Online Base-2 Softmax (directly from acc_s0/acc_s1 -> -16 VGPRs!) ----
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
                    # Prefetch cs=0 V transpose loads BEFORE packing p_frag to hide LDS latency!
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

                    # 4 vector ds_load_b128 reads of pre-unpacked f32 scales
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

            probe(5)
            # Other waves may still read the last tile, so the partial rows use the two ring stages without it.
            last_low = ((n_my - fx.Int32(1)) & fx.Int32(2)) == fx.Int32(0)
            PART_LDS = KV_RING + last_low.select(
                fx.Int32(2 * _MLA_TILE_BYTES), fx.Int32(0)
            )
            # ---- Step 3: Store normalized O_partial [bid, h, 512] & lse2 [bid, h] ----
            h_out = hb * fx.Int32(16) + lane16
            if h_out < fx.Int32(N_HEADS):
                ok_l = l_cur > fx.Float32(0.0)
                inv_l = ok_l.select(hw_rcp(l_cur), fx.Float32(0.0))
                lse2 = ok_l.select(
                    m_cur * sm_log2 + hw_log2(l_cur), fx.Float32(-1.0e30)
                )
                if const_expr(early is None):
                    if (vw == fx.Int32(0)) & (half == fx.Int32(0)):
                        bo.buffer_store(
                            lse2,
                            lse_rs,
                            lse_base + h_out * lse_step,
                            cache_modifier=CPOL_DEV,
                        )
                inv_v = Vec.filled(8, inv_l, fx.Float32)
                if const_expr(PARTIAL_BF16):
                    # 2x less partial traffic: pack ALL 8 x 128-bit bf16 first, then fire all 8 stores
                    # back-to-back (kills ATT-caught double s_wait_xcnt 0x0 stall!)
                    p_dw_base = (
                        (part_i * fx.Int32(N_HEADS) + h_out) * fx.Int32(KV_LORA)
                        + vw * fx.Int32(128)
                        + half * fx.Int32(8)
                    ) // fx.Int32(2)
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
                    if const_expr(early is None or not L2_LINES):
                        for ci in range_constexpr(8):
                            bo.buffer_store(
                                pks[ci],
                                part_rs,
                                p_dw_base + fx.Int32(ci * 8),
                                cache_modifier=CPOL_DEV,
                            )
                        if const_expr(early is not None):
                            bo.buffer_store(
                                lse2,
                                lse_rs,
                                lse_base + h_out * lse_step,
                                cache_modifier=CPOL_DEV,
                            )
                    else:
                        # Lanes of one wave hold 16 heads, so direct stores would touch 16 cache lines per
                        # instruction. Gather the heads' rows in LDS (padded to avoid bank conflicts) first.
                        # The LSE goes into the padding.
                        p_lds = (
                            PART_LDS
                            + h_out * fx.Int32(_L2_PART_PITCH)
                            + vw * fx.Int32(256)
                            + half * fx.Int32(16)
                        )
                        for ci in range_constexpr(8):
                            lds_st_v4i32(p_lds, fx.Int32(ci * 32), pks[ci])
                        if (vw == fx.Int32(0)) & (half == fx.Int32(0)):
                            lds_st_f32(p_lds, fx.Int32(KV_LORA * 2), lse2)
                else:
                    p_row_base = (
                        (bid * fx.Int32(N_HEADS) + h_out) * fx.Int32(KV_LORA)
                        + vw * fx.Int32(128)
                        + half * fx.Int32(8)
                    )
                    for ci in range_constexpr(8):
                        ov = Vec(o_accs[ci].load()) * inv_v
                        bo.buffer_store(
                            Vec.from_elements([ov[0], ov[1], ov[2], ov[3]], fx.Float32),
                            part_rs,
                            p_row_base + fx.Int32(ci * 16),
                            cache_modifier=CPOL_DEV,
                        )
                        bo.buffer_store(
                            Vec.from_elements([ov[4], ov[5], ov[6], ov[7]], fx.Float32),
                            part_rs,
                            p_row_base + fx.Int32(ci * 16 + 4),
                            cache_modifier=CPOL_DEV,
                        )

            if const_expr(early is not None and L2_LINES):
                # 24 rows x 1 KB: every wave writes three rows, 512 contiguous bytes per instruction.
                raw_barrier()
                for r in range_constexpr(3):
                    head = wave * fx.Int32(3) + fx.Int32(r)
                    row_l = (
                        PART_LDS + head * fx.Int32(_L2_PART_PITCH) + lane * fx.Int32(16)
                    )
                    row_g = (
                        (part_i * fx.Int32(N_HEADS) + head) * fx.Int32(KV_LORA)
                        + lane * fx.Int32(8)
                    ) // fx.Int32(2)
                    v0 = lds_ld_v4i32(row_l, fx.Int32(0))
                    v1 = lds_ld_v4i32(row_l, fx.Int32(512))
                    bo.buffer_store(v0, part_rs, row_g, cache_modifier=CPOL_DEV)
                    bo.buffer_store(
                        v1, part_rs, row_g + fx.Int32(128), cache_modifier=CPOL_DEV
                    )
                if tid < fx.Int32(N_HEADS):
                    lse_l = lds_ld_f32(
                        PART_LDS, tid * fx.Int32(_L2_PART_PITCH) + fx.Int32(KV_LORA * 2)
                    )
                    bo.buffer_store(
                        lse_l,
                        lse_rs,
                        lse_base + tid * lse_step,
                        cache_modifier=CPOL_DEV,
                    )


# ---------------------------------------------------------------------------
# Stage 5: Fused Split-K LSE Reduce + W_UV [24, 128, 512] BF16 TDM WMMA + Sigmoid Gate
#   - <= 192 CTAs (24 heads x ceil(M / t_chunk), t_chunk = ceil(M/8) <= 6)
#   - ZERO `att` HBM roundtrip! Reduced att[16, 512] bf16 stays in LDS!
#   - Reads gate directly from front_out[t, 2112..5183]!
# ---------------------------------------------------------------------------
@traced
def stage_reduce_vup_gate(
    lds_base,
    mla_partial_ptr,  # [256/512, 24, 512] bf16/fp32
    mla_lse_ptr,  # [256/512, 24] fp32
    w_uv_kn_ptr,  # [24, 128, 512] bf16 contiguous (W_UV.transpose(1, 2).contiguous())
    front_out_ptr,  # [M, 5344] bf16 (gate at col 2112..5183)
    core_ptr,  # [M, 3072] bf16
    m_rows,
    bid,
    tid,
    wave,
    lane,
    *,
    GRID_BLOCKS: int = BLOCKS,
    PARTIAL_BF16: bool = True,
    MAX_TG: int = 8,
    FROM_PREV_LAUNCH: bool = False,
    CORE_CPOL: int = CPOL_DEV,
):
    # Dynamic token-groups: 8 (192 CTAs -> 1x W_UV = 25 MB) for M <= 32, 16 (384 CTAs -> t_chunk=3) for M > 32 at g=512!
    if const_expr(GRID_BLOCKS >= 512):
        max_tg = (m_rows > fx.Int32(32)).select(fx.Int32(16), fx.Int32(MAX_TG))
    else:
        max_tg = fx.Int32(MAX_TG)
    t_chunk = (m_rows + max_tg - fx.Int32(1)) // max_tg
    n_tg = (m_rows + t_chunk - fx.Int32(1)) // t_chunk
    n_ctas = n_tg * fx.Int32(N_HEADS)

    if bid < n_ctas:
        tg = bid // fx.Int32(N_HEADS)
        h = bid % fx.Int32(N_HEADS)
        t0 = tg * t_chunk
        n_t = ((t0 + t_chunk) < m_rows).select(t_chunk, m_rows - t0)

        s_tok_raw = fx.Int32(GRID_BLOCKS) // m_rows
        if const_expr(GRID_BLOCKS == 256):
            s_cap = (m_rows > fx.Int32(8)).select(fx.Int32(16), fx.Int32(64))
            s_tok = (s_tok_raw < s_cap).select(s_tok_raw, s_cap)
        else:
            s_tok = (s_tok_raw < fx.Int32(64)).select(s_tok_raw, fx.Int32(64))

        # 4-stage NON-OVERLAPPING W_UV LDS layout (total = 156,160 B <= 160 KB -> occ = 2!):
        #   [0 .. 16640)      : ATT_LDS [16, 520] bf16 (16,640 B; 8-elem pad = 0 bank conflict)
        #   [16640 .. 18688)  : W_LDS [8, 64] fp32 (2,048 B)       -- dead after Step 1B
        #   [18944 .. 35328)  : RED_LDS [8 waves, 512] fp32 (16 KB) -- dead after Step 1B
        #   [51712 .. 156160) : B_STAGE[0, 1, 2] (3 x 34,816 B)    -- fired at START of Step 1A!
        #   [16896 .. 51712)  : B_STAGE[3] (34,816 B)              -- reuses W_LDS+RED_LDS after Step 1B!
        # Cuts Step 2 barriers from 7 -> 2 AND overlaps 75% of W_UV behind Split-K reduction!
        ATT_PITCH = 520
        ATT_LDS = lds_base
        W_LDS = lds_base + fx.Int32(16640)
        RED_LDS = lds_base + fx.Int32(18944)
        B_PITCH = 136
        B_STAGE_BYTES = V_DIM * B_PITCH * 2  # 34,816 B (256-B aligned)
        B_ADDRS = (
            lds_base + fx.Int32(51712),
            lds_base + fx.Int32(51712 + B_STAGE_BYTES),
            lds_base + fx.Int32(51712 + 2 * B_STAGE_BYTES),
            lds_base + fx.Int32(16896),
        )

        bf16_g_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
        bf16_l_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16)
        w_h_ptr = fx.Int64(w_uv_kn_ptr) + fx.Int64(h) * fx.Int64(V_DIM * KV_LORA * 2)
        g_w = fx.Tensor(
            fx.make_view(
                fx.inttoptr(bf16_g_ty, w_h_ptr),
                fx.make_layout((V_DIM, KV_LORA), (KV_LORA, 1)),
            )
        )

        def issue_wuv(st_i: int, k_off: int):
            if wave == fx.Int32(0):
                l_w = fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(bf16_l_ty, B_ADDRS[st_i]),
                        fx.make_layout((V_DIM, 128), (B_PITCH, 1)),
                    )
                )
                tdm_load_2d_vnop(
                    tdm_ops.make_tensor_descriptor_2d(
                        global_ptr=g_w,
                        lds_memref=l_w,
                        global_offset=(0, k_off),
                        tensor_shape=(V_DIM, KV_LORA),
                        strides=(KV_LORA, 1),
                        tile_shape=(V_DIM, 128),
                        elem_bytes=2,
                        pad_interval=128,
                        pad_amount=8,
                        num_warps=1,
                    ),
                    cache_policy=CPOL_NT,
                )

        # ---- Step 1A: Fire W_UV tiles 0, 1, 2 (75% of W_UV!) overlapped with LSE weights! ----
        lse_rs = rsrc(mla_lse_ptr)
        part_rs = rsrc(mla_partial_ptr)

        if wave == fx.Int32(0):
            issue_wuv(0, 0)
            issue_wuv(1, 128)
            issue_wuv(2, 256)
        else:
            dt_w = wave - fx.Int32(1)
            while dt_w < n_t:
                t_w = t0 + dt_w
                bid0_w = t_w * s_tok
                s0_ok = lane < s_tok
                s1_ok = (lane + fx.Int32(32)) < s_tok
                s0_c = s0_ok.select(lane, fx.Int32(0))
                s1_c = s1_ok.select(lane + fx.Int32(32), fx.Int32(0))
                l0 = s0_ok.select(
                    fx.Float32(
                        bo.buffer_load(
                            lse_rs,
                            (bid0_w + s0_c) * fx.Int32(N_HEADS) + h,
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
                            (bid0_w + s1_c) * fx.Int32(N_HEADS) + h,
                            vec_width=1,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    ),
                    fx.Float32(-1.0e30),
                )
                lmax = wave_max_f32(l0.maximumf(l1))
                ok_m = lmax > fx.Float32(-1.0e29)
                w0 = (ok_m & (lane < s_tok) & (l0 > fx.Float32(-1.0e29))).select(
                    hw_exp2(l0 - lmax), fx.Float32(0.0)
                )
                w1 = (
                    ok_m & ((lane + fx.Int32(32)) < s_tok) & (l1 > fx.Float32(-1.0e29))
                ).select(hw_exp2(l1 - lmax), fx.Float32(0.0))
                wsum = wave_sum_f32(w0 + w1)
                inv_w = (wsum > fx.Float32(0.0)).select(hw_rcp(wsum), fx.Float32(0.0))
                w_dt_base = W_LDS + dt_w * fx.Int32(256)
                lds_st_f32(w_dt_base, lane * fx.Int32(4), w0 * inv_w)
                lds_st_f32(w_dt_base, (lane + fx.Int32(32)) * fx.Int32(4), w1 * inv_w)
                dt_w = dt_w + fx.Int32(7)
            # Idle wave 7 zeros padding rows [n_t .. 15] in parallel with wave 0 TDMs & waves 1..6 LSE!
            if wave == fx.Int32(7):
                z4 = Vec.filled(4, 0, fx.Int32)
                dt_z = n_t
                while dt_z < fx.Int32(16):
                    row_b = ATT_LDS + dt_z * fx.Int32(ATT_PITCH * 2)
                    lds_st_v4i32(row_b, lane * fx.Int32(16), z4)
                    lds_st_v4i32(row_b, fx.Int32(512) + lane * fx.Int32(16), z4)
                    dt_z = dt_z + fx.Int32(1)
        raw_barrier()

        probe(6)
        # ---- Step 1B: 8-Wave Parallel Split-K Reduction (2-split MLP prefetch when s_tok > 8!) ----
        red_w_base = RED_LDS + wave * fx.Int32(KV_LORA * 4)
        dt = fx.Int32(0)
        while dt < n_t:
            if dt > fx.Int32(0):
                raw_barrier()
            t = t0 + dt
            bid0 = t * s_tok
            w_dt_base = W_LDS + dt * fx.Int32(256)

            acc0 = Vec.filled(4, 0.0, fx.Float32)
            acc1 = Vec.filled(4, 0.0, fx.Float32)
            acc2 = Vec.filled(4, 0.0, fx.Float32)
            acc3 = Vec.filled(4, 0.0, fx.Float32)

            sp = wave
            while sp < s_tok:
                if const_expr(PARTIAL_BF16):
                    # Issue four split loads before unpacking. Each wave still
                    # accumulates in ascending split order. W_LDS has 64 weights
                    # per row and zeroes every lane beyond s_tok, including the
                    # tail of the last group. Clamp those loads to a valid slot.
                    p_data = []
                    for i in range_constexpr(4):
                        sid = sp + fx.Int32(i * WAVES)
                        s_ptr = (sid < s_tok).select(sid, sp)
                        p_dw = ((bid0 + s_ptr) * fx.Int32(N_HEADS) + h) * fx.Int32(
                            KV_LORA // 2
                        ) + lane * fx.Int32(4)
                        dv0 = Vec(
                            bo.buffer_load(
                                part_rs,
                                p_dw,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=CPOL_DEV,
                            )
                        )
                        dv1 = Vec(
                            bo.buffer_load(
                                part_rs,
                                p_dw + fx.Int32(128),
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=CPOL_DEV,
                            )
                        )
                        p_data.append((dv0, dv1))
                    for i in range_constexpr(4):
                        sid = sp + fx.Int32(i * WAVES)
                        ws = lds_ld_f32(w_dt_base, sid * fx.Int32(4))
                        if ws > fx.Float32(0.0):
                            r0, r1 = p_data[i]
                            v0 = Vec.from_elements(
                                [
                                    bf_lo(r0[0]),
                                    bf_hi(r0[0]),
                                    bf_lo(r0[1]),
                                    bf_hi(r0[1]),
                                ],
                                fx.Float32,
                            )
                            v1 = Vec.from_elements(
                                [
                                    bf_lo(r0[2]),
                                    bf_hi(r0[2]),
                                    bf_lo(r0[3]),
                                    bf_hi(r0[3]),
                                ],
                                fx.Float32,
                            )
                            v2 = Vec.from_elements(
                                [
                                    bf_lo(r1[0]),
                                    bf_hi(r1[0]),
                                    bf_lo(r1[1]),
                                    bf_hi(r1[1]),
                                ],
                                fx.Float32,
                            )
                            v3 = Vec.from_elements(
                                [
                                    bf_lo(r1[2]),
                                    bf_hi(r1[2]),
                                    bf_lo(r1[3]),
                                    bf_hi(r1[3]),
                                ],
                                fx.Float32,
                            )
                            wv = Vec.filled(4, ws, fx.Float32)
                            acc0 = acc0 + v0 * wv
                            acc1 = acc1 + v1 * wv
                            acc2 = acc2 + v2 * wv
                            acc3 = acc3 + v3 * wv
                    sp = sp + fx.Int32(WAVES * 4)
                else:
                    ws = lds_ld_f32(w_dt_base, sp * fx.Int32(4))
                    if ws > fx.Float32(0.0):
                        p_base = ((bid0 + sp) * fx.Int32(N_HEADS) + h) * fx.Int32(
                            KV_LORA
                        ) + lane * fx.Int32(4)
                        v0 = Vec(
                            bo.buffer_load(
                                part_rs,
                                p_base,
                                vec_width=4,
                                dtype=T.f32,
                                cache_modifier=CPOL_DEV,
                            )
                        )
                        v1 = Vec(
                            bo.buffer_load(
                                part_rs,
                                p_base + fx.Int32(128),
                                vec_width=4,
                                dtype=T.f32,
                                cache_modifier=CPOL_DEV,
                            )
                        )
                        v2 = Vec(
                            bo.buffer_load(
                                part_rs,
                                p_base + fx.Int32(256),
                                vec_width=4,
                                dtype=T.f32,
                                cache_modifier=CPOL_DEV,
                            )
                        )
                        v3 = Vec(
                            bo.buffer_load(
                                part_rs,
                                p_base + fx.Int32(384),
                                vec_width=4,
                                dtype=T.f32,
                                cache_modifier=CPOL_DEV,
                            )
                        )
                        wv = Vec.filled(4, ws, fx.Float32)
                        acc0 = acc0 + v0 * wv
                        acc1 = acc1 + v1 * wv
                        acc2 = acc2 + v2 * wv
                        acc3 = acc3 + v3 * wv
                    sp = sp + fx.Int32(WAVES)

            if const_expr(PARTIAL_BF16):
                lds_st_v4i32(red_w_base, lane * fx.Int32(32), acc0.bitcast(fx.Int32))
                lds_st_v4i32(
                    red_w_base,
                    lane * fx.Int32(32) + fx.Int32(16),
                    acc1.bitcast(fx.Int32),
                )
                lds_st_v4i32(
                    red_w_base,
                    fx.Int32(1024) + lane * fx.Int32(32),
                    acc2.bitcast(fx.Int32),
                )
                lds_st_v4i32(
                    red_w_base,
                    fx.Int32(1024) + lane * fx.Int32(32) + fx.Int32(16),
                    acc3.bitcast(fx.Int32),
                )
            else:
                lds_st_v4i32(red_w_base, lane * fx.Int32(16), acc0.bitcast(fx.Int32))
                lds_st_v4i32(
                    red_w_base,
                    fx.Int32(512) + lane * fx.Int32(16),
                    acc1.bitcast(fx.Int32),
                )
                lds_st_v4i32(
                    red_w_base,
                    fx.Int32(1024) + lane * fx.Int32(16),
                    acc2.bitcast(fx.Int32),
                )
                lds_st_v4i32(
                    red_w_base,
                    fx.Int32(1536) + lane * fx.Int32(16),
                    acc3.bitcast(fx.Int32),
                )
            raw_barrier()

            # All 256 threads reduce across 8 waves -> bf16_pair into ATT_LDS[dt, tid*2]
            d0 = tid * fx.Int32(2)
            s0 = fx.Float32(0.0)
            s1 = fx.Float32(0.0)
            for w_i in range_constexpr(WAVES):
                r2 = lds_ld_v2i32(
                    RED_LDS + fx.Int32(w_i * KV_LORA * 4), d0 * fx.Int32(4)
                ).bitcast(fx.Float32)
                s0 = s0 + fx.Float32(r2[0])
                s1 = s1 + fx.Float32(r2[1])
            lds_st_i32(
                ATT_LDS,
                (dt * fx.Int32(ATT_PITCH) + d0) * fx.Int32(2),
                bf16_pair_i32(s0, s1),
            )
            dt = dt + fx.Int32(1)

        # Step 2: ATT_LDS [16, 512] @ W_UV[h, 128, 512]^T (ONLY 2 barriers for all 4 K-tiles!)
        # Ensure all waves finished reading RED_LDS before wave 0 fires tile 3 into B_ADDRS[3]!
        raw_barrier()
        probe(7)
        issue_wuv(3, 384)
        if wave == fx.Int32(0):
            tdm_ops.tensor_wait(1)
        raw_barrier()

        lane16 = lane % fx.Int32(16)
        half = lane // fx.Int32(16)
        mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        cf = fx.make_rmem_tensor(8, fx.Float32)
        cf.store(Vec.filled(8, 0.0, fx.Float32))

        a_row_off = lane16 * fx.Int32(ATT_PITCH * 2) + half * fx.Int32(16)
        b_row_off = (wave * fx.Int32(16) + lane16) * fx.Int32(
            B_PITCH * 2
        ) + half * fx.Int32(16)

        for kt in range_constexpr(
            3
        ):  # Tiles 0, 1, 2 already in LDS -> 0 barriers between them!
            b_st = B_ADDRS[kt]
            a_k_base = ATT_LDS + a_row_off + fx.Int32(kt * 128 * 2)
            for ks in range_constexpr(4):  # 128 / 32 = 4 WMMAs
                alo = lds_ld_v4i32(a_k_base, fx.Int32(ks * 64))
                ahi = lds_ld_v4i32(a_k_base, fx.Int32(ks * 64 + 32))
                af = fx.make_rmem_tensor(16, fx.BFloat16)
                af.store(alo.shuffle(ahi, list(range(8))).bitcast(fx.BFloat16))

                blo = lds_ld_v4i32(b_st + b_row_off, fx.Int32(ks * 64))
                bhi = lds_ld_v4i32(b_st + b_row_off, fx.Int32(ks * 64 + 32))
                bf = fx.make_rmem_tensor(16, fx.BFloat16)
                bf.store(blo.shuffle(bhi, list(range(8))).bitcast(fx.BFloat16))

                fx.gemm(mma, cf, bf, af, cf)

        if wave == fx.Int32(0):
            tdm_ops.tensor_wait(0)
        raw_barrier()
        b_st3 = B_ADDRS[3]
        a_k_base3 = ATT_LDS + a_row_off + fx.Int32(3 * 128 * 2)
        for ks in range_constexpr(4):
            alo = lds_ld_v4i32(a_k_base3, fx.Int32(ks * 64))
            ahi = lds_ld_v4i32(a_k_base3, fx.Int32(ks * 64 + 32))
            af = fx.make_rmem_tensor(16, fx.BFloat16)
            af.store(alo.shuffle(ahi, list(range(8))).bitcast(fx.BFloat16))

            blo = lds_ld_v4i32(b_st3 + b_row_off, fx.Int32(ks * 64))
            bhi = lds_ld_v4i32(b_st3 + b_row_off, fx.Int32(ks * 64 + 32))
            bf = fx.make_rmem_tensor(16, fx.BFloat16)
            bf.store(blo.shuffle(bhi, list(range(8))).bitcast(fx.BFloat16))

            fx.gemm(mma, cf, bf, af, cf)

        probe(8)
        # Step 3: Sigmoid output gate (bit-exact to dsa_mono_epilogue.py) -> core_ptr [M, 3072]!
        fo_cpol = 0 if FROM_PREV_LAUNCH else CPOL_DEV
        if lane16 < n_t:
            t_out = t0 + lane16
            col_base = h * fx.Int32(V_DIM) + wave * fx.Int32(16) + half * fx.Int32(8)
            fo_rs = rsrc(front_out_ptr)
            g_off_dw = (
                t_out * fx.Int32(FRONT_N) + fx.Int32(_GATE_OFFSET_BF16) + col_base
            ) // fx.Int32(2)
            g4 = Vec(
                bo.buffer_load(
                    fo_rs, g_off_dw, vec_width=4, dtype=T.i32, cache_modifier=fo_cpol
                )
            )
            acc_v = Vec(cf.load())
            out_dws = []
            for j in range_constexpr(4):
                v0 = fx.Float32(fx.Float32(acc_v[2 * j]).to(fx.BFloat16))
                v1 = fx.Float32(fx.Float32(acc_v[2 * j + 1]).to(fx.BFloat16))
                g0 = bf_lo(g4[j])
                g1 = bf_hi(g4[j])
                s0 = hw_rcp(fx.Float32(1.0) + hw_exp2(fx.Float32(-_LOG2E_SIG) * g0))
                s1 = hw_rcp(fx.Float32(1.0) + hw_exp2(fx.Float32(-_LOG2E_SIG) * g1))
                out_dws.append(bf16_pair_i32(v0 * s0, v1 * s1))
            dst_dw = (t_out * fx.Int32(N_HEADS * V_DIM) + col_base) // fx.Int32(2)
            bo.buffer_store(
                Vec.from_elements(out_dws, fx.Int32),
                rsrc(core_ptr),
                dst_dw,
                cache_modifier=CORE_CPOL,
            )


# ---------------------------------------------------------------------------
# L2 without o_proj on 256 workgroups. Same splits and summation order as run_mla_and_back, with fewer
# dependent round trips:
#   - W_UV and the gate are loaded at entry, not after the reduction.
#   - A row's reducers wait only for that row's splits, by launch tags instead of the grid barrier.
#   - LSE and partials are loaded together. Each wave computes the split weights in registers.
# ---------------------------------------------------------------------------
L2_ROWS = 1
L2_XCC = 1  # keep a row's splits and reducers on one XCC (see stage_sparse_mla)
_L2_WUV = 143616  # end of the stage_sparse_mla layout
_L2_WUV_TILE = V_DIM * 136 * 2  # [128, 128] BF16 with 8 elements of padding per row
_L2_ATT = _L2_WUV + 4 * _L2_WUV_TILE  # [16, 520] BF16
L2_ROWS_LDS_BYTES = _L2_ATT + 16 * 1040
# One round trip for row length, positions and block table, early touches of the pages that the final
# stores write, and W_UV in registers before the wait ends.
L2_PRO = 1
L2_TOUCH = 1
L2_LINES = 1  # gather the partial rows in LDS and store whole cache lines
_L2_PART_PITCH = 1040
_L2_BT = 127232  # block table of the request, over QK_RED_LDS, which is unused before the first tile
L2_BT_MAX = 512
# The reducers inside L1b (`ROLE`) run on workgroups that computed no split: sums, at most 2 ATT rows, W_UV.
L2_RED_ATT = 16384
L2_RED_WUV = L2_RED_ATT + 2 * 1040


def l2_rows_config(m_rows: int, next_n: int):
    """Split plan and reciprocals, computed on the host. bid // M and t // next_n are exact for
    bid < 256, M <= 16, next_n <= 8."""
    s_tok = min(BLOCKS // m_rows, 16 if m_rows > 8 else 64)
    t_chunk = (m_rows + 7) // 8
    n_tg = (m_rows + t_chunk - 1) // t_chunk
    cfg0 = m_rows | next_n << 5 | s_tok << 9 | n_tg << 16 | -(-256 // next_n) << 20
    cfg1 = -(-4096 // m_rows) | -(-4096 // n_tg) << 13 | (64 // min(32, s_tok)) << 26
    return cfg0, cfg1


@traced
def touch_page(addr):
    """A load whose result is not used: it only brings the page's translation in early."""
    _ = _gload_agent(addr)


@traced
def wait_split_tags(ctrl_ptr, row, s_tok, tag, lane):
    """One wave waits until all `s_tok` splits of `row` carry this launch's tag. Bounded like the grid
    barrier: on a timeout or a health fault it stops waiting, and a timeout sets the fault word."""
    rs = rsrc(ctrl_ptr)
    base = fx.Int32(CTRL_L2_TAG) + row * fx.Int32(64) + lane
    health_addr = fx.Int64(ctrl_ptr) + fx.Int64(CTRL_HEALTH * 4)

    def missing():
        a = fx.Int32(
            bo.buffer_load(rs, base, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV)
        )
        b = fx.Int32(
            bo.buffer_load(
                rs,
                base + fx.Int32(32),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        miss = ((lane < s_tok) & (a != tag)) | (
            ((lane + fx.Int32(32)) < s_tok) & (b != tag)
        )
        return fx.Int32(rocdl.ballot(T.i32, fx.Boolean(miss).ir_value()))

    miss = missing()
    t0 = fx.Int64(0)
    why = fx.Int32(0)
    poll = fx.Int32(0)
    while (miss != fx.Int32(0)) & (why == fx.Int32(0)):
        rocdl.s_sleep(1)
        miss = missing()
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


@traced
def load_w_uv(w_uv_kn_ptr, WUV, h, wave):
    """W_UV of head h, one tile per wave 4..7."""
    if wave >= fx.Int32(4):
        st = wave - fx.Int32(4)
        bf16_g_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
        bf16_l_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16)
        g_p = (
            fx.Int64(w_uv_kn_ptr)
            + fx.Int64(h) * fx.Int64(V_DIM * KV_LORA * 2)
            + fx.Int64(st) * fx.Int64(256)
        )
        g_w = fx.Tensor(
            fx.make_view(
                fx.inttoptr(bf16_g_ty, g_p), fx.make_layout((V_DIM, 128), (KV_LORA, 1))
            )
        )
        l_w = fx.Tensor(
            fx.make_view(
                fx.inttoptr(bf16_l_ty, WUV + st * fx.Int32(_L2_WUV_TILE)),
                fx.make_layout((V_DIM, 128), (136, 1)),
            )
        )
        tdm_load_2d_vnop(
            tdm_ops.make_tensor_descriptor_2d(
                global_ptr=g_w,
                lds_memref=l_w,
                global_offset=(0, 0),
                tensor_shape=(V_DIM, 128),
                strides=(KV_LORA, 1),
                tile_shape=(V_DIM, 128),
                elem_bytes=2,
                pad_interval=128,
                pad_amount=8,
                num_warps=1,
            ),
            cache_policy=CPOL_NT,
        )


D1 = 1
TWO = 1


@traced
def run_mla_rows(
    lds_base,
    q_fp8_ptr,
    q_pe_ptr,
    topk_out_ptr,
    mla_bt_ptr,
    seq_lens_ptr,
    mla_cache_ptr,
    mla_partial_ptr,
    mla_lse_ptr,
    w_uv_kn_ptr,
    front_out_ptr,
    core_ptr,
    ctrl_ptr,
    stride_mla_bt,
    max_mla_blocks,
    num_mla_blocks,
    m_rows,
    next_n,
    sm_scale_f32,
    gen,
    bid,
    tid,
    wave,
    lane,
    *,
    MLA_BLOCK_SIZE: int,
    mla_blk_stride_rows=None,
    cfg=None,
    ROLE: str = "",
    mail_ptr=None,
    left_lds=None,
):
    """Returns 1, or 0 if a split with `left_lds` (a zeroed LDS word) was called to the refinement before it had its tokens.
    ROLE "split" or "reduce": one half of L2 inside L1b (M <= 8), on workgroups of its own. There every input can still be
    on its way (see `pairs`), `ctrl_ptr` is the control buffer of L1b, its tags start at zero (`gen` = 0), and the caller has
    issued the W_UV loads."""
    pro = cfg is not None
    split, reduce_ = ROLE != "reduce", ROLE != "split"
    early = None
    done = fx.Int32(1)
    if const_expr(pro):
        cfg0, cfg1 = cfg
        s_cap = (m_rows > fx.Int32(8)).select(fx.Int32(16), fx.Int32(64))
        s_tok = (cfg0 >> fx.Int32(9)) & fx.Int32(127)
        n_tg = (cfg0 >> fx.Int32(16)) & fx.Int32(15)
        inv_n = cfg0 >> fx.Int32(20)
        inv_m = cfg1 & fx.Int32(8191)
        inv_tg = (cfg1 >> fx.Int32(13)) & fx.Int32(8191)
        base_f = (cfg1 >> fx.Int32(26)) & fx.Int32(7)
        active = bid < m_rows * s_tok
        a_bid = active.select(bid, fx.Int32(0))
        sp = (a_bid * inv_m) >> fx.Int32(12)
        t = a_bid - sp * m_rows
        req_b = (t * inv_n) >> fx.Int32(8)
        is_red = bid < n_tg * fx.Int32(N_HEADS)
        r_bid = is_red.select(bid, fx.Int32(0))
        h = (r_bid * inv_tg) >> fx.Int32(12)
        row0 = r_bid - h * n_tg
        row_step = n_tg
        n_t = ((row0 + n_tg) < m_rows).select(fx.Int32(2), fx.Int32(1))

        if const_expr(split):
            # ---- One round trip: row length, positions of the first tiles, block table ----
            seq_l = fx.Int32(
                bo.buffer_load(rsrc(seq_lens_ptr), t, vec_width=1, dtype=T.i32)
            )
            tk_rs = rsrc(topk_out_ptr)
            s_eff_f = (s_tok < fx.Int32(32)).select(s_tok, fx.Int32(32))
            rem_f = fx.Int32(TOPK // _MLA_TILE_KEYS) - base_f * s_eff_f

            def load_pos(first, i):
                # Waves 0..3 look up tiles 0..2. Waves 4..7 look up tile 3..6 with i = 0.
                tile = first + (
                    (wave < fx.Int32(4)).select(fx.Int32(0), wave - fx.Int32(1))
                    if i == 0
                    else fx.Int32(i)
                )
                k = tile * fx.Int32(_MLA_TILE_KEYS) + lane
                k = (k < fx.Int32(TOPK)).select(k, fx.Int32(TOPK - 1))
                return (
                    k
                    if ROLE
                    else fx.Int32(
                        bo.buffer_load(
                            tk_rs, t * fx.Int32(TOPK) + k, vec_width=1, dtype=T.i32
                        )
                    )
                )

            first_f = sp * base_f + (sp < rem_f).select(sp, rem_f)

            early = dict(
                t=t,
                sp=sp,
                req_b=req_b,
                seq_l=seq_l,
                base_t=base_f,
                rem_t=rem_f,
                load_pos=load_pos,
                pos=tuple(load_pos(first_f, i) for i in range(3)),
            )
            # Every wave loads its quarter of the block table, so that no branch delays the load. Waves 4..7 use it.
            e0 = (wave & fx.Int32(3)) * fx.Int32(128) + lane * fx.Int32(4)
            last = max_mla_blocks - fx.Int32(4)
            e0 = (e0 < last).select(e0, last)
            b4 = Vec(
                bo.buffer_load(
                    rsrc(mla_bt_ptr),
                    req_b * stride_mla_bt + e0,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            if wave >= fx.Int32(4):
                for j in range_constexpr(4):
                    lds_st_i32(
                        lds_base, fx.Int32(_L2_BT + 4 * j) + e0 * fx.Int32(4), b4[j]
                    )
            elif wave == fx.Int32(0):
                if const_expr(bool(ROLE)):
                    if const_expr(pairs.QKV_COPIES):
                        pairs.wait_background(
                            mail_ptr,
                            fx.Int32(pairs.MAIL_QKVC)
                            + (bid & fx.Int32(pairs.QKV_COPIES - 1)) * fx.Int32(32),
                            m_rows,
                            ctrl_ptr,
                            lane,
                        )
                    else:
                        pairs.wait_background(
                            mail_ptr, pairs.MAIL_QKV, m_rows, ctrl_ptr, lane
                        )
                    probe(113)
                u8_g_ty = fx.PointerType.get(
                    fx.Int8.ir_type, fx.AddressSpace.Global, 16
                )
                u8_l_ty = fx.PointerType.get(
                    fx.Int8.ir_type, fx.AddressSpace.Shared, 16
                )
                g_q = fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(
                            u8_g_ty,
                            fx.Int64(q_fp8_ptr) + fx.Int64(t) * fx.Int64(N_HEADS * 640),
                        ),
                        fx.make_layout((N_HEADS, 640), (640, 1)),
                    )
                )
                l_q = fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(u8_l_ty, lds_base),
                        fx.make_layout((N_HEADS, 640), (_MLA_ROW_LDS, 1)),
                    )
                )
                tdm_load_2d_vnop(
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
                    ),
                    cache_policy=CPOL_DEV if ROLE else 0,
                )
    else:
        s_cap = (m_rows > fx.Int32(8)).select(fx.Int32(16), fx.Int32(64))
        s_tok_raw = fx.Int32(BLOCKS) // m_rows
        s_tok = (s_tok_raw < s_cap).select(s_tok_raw, s_cap)
        t_chunk = (m_rows + fx.Int32(7)) // fx.Int32(8)
        n_tg = (m_rows + t_chunk - fx.Int32(1)) // t_chunk
        is_red = bid < n_tg * fx.Int32(N_HEADS)
        r_bid = is_red.select(bid, fx.Int32(0))
        # Reducer (tg, h) owns rows row0, row0 + row_step, ... (n_t of them).
        if const_expr(L2_XCC):
            tg = r_bid % n_tg
            h = r_bid // n_tg
            row0 = tg
            row_step = n_tg
            n_t = (m_rows - tg + n_tg - fx.Int32(1)) // n_tg
        else:
            tg = r_bid // fx.Int32(N_HEADS)
            h = r_bid % fx.Int32(N_HEADS)
            row0 = tg * t_chunk
            row_step = fx.Int32(1)
            n_t = ((row0 + t_chunk) < m_rows).select(t_chunk, m_rows - row0)

    lane16 = lane % fx.Int32(16)
    half = lane // fx.Int32(16)
    WUV = lds_base + fx.Int32(L2_RED_WUV if ROLE else _L2_WUV)
    ATT = lds_base + fx.Int32(L2_RED_ATT if ROLE else _L2_ATT)
    ATT_ROW = 1040

    # ---- Entry: W_UV tiles (waves 4..7, one each), zeroed ATT rows, gate load ----
    if is_red & fx.Boolean(not ROLE):
        load_w_uv(w_uv_kn_ptr, WUV, h, wave)
        if const_expr(not pro):
            z4 = Vec.filled(4, 0, fx.Int32)
            for r in range_constexpr(2):
                row_b = ATT + (wave * fx.Int32(2) + fx.Int32(r)) * fx.Int32(ATT_ROW)
                lds_st_v4i32(row_b, lane * fx.Int32(16), z4)
                lds_st_v4i32(row_b, fx.Int32(512) + lane * fx.Int32(16), z4)
    out_ok = lane16 < n_t
    t_out = row0 + out_ok.select(lane16, fx.Int32(0)) * row_step
    col_base = h * fx.Int32(V_DIM) + wave * fx.Int32(16) + half * fx.Int32(8)

    def load_gate(cpol: int):
        return Vec(
            bo.buffer_load(
                rsrc(front_out_ptr),
                (t_out * fx.Int32(FRONT_N) + fx.Int32(_GATE_OFFSET_BF16) + col_base)
                // fx.Int32(2),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cpol,
            )
        )

    if const_expr(not ROLE):
        g4 = load_gate(0)

    if const_expr(pro):
        rocdl.s_wait_loadcnt(0)
        if const_expr(not (D1 and split and left_lds is not None)):
            raw_barrier()
        if const_expr(not ROLE):
            # Every wave of this workgroup has read the epoch, so it can arrive. The last workgroup to arrive
            # advances the epoch.
            if tid == fx.Int32(5 * WAVE):
                seen = fx.Int32(
                    fx.atomic_add(
                        gptr_i32(ctrl_ptr + fx.Int64(CTRL_BAR0 * 4)),
                        fx.Int32(1),
                        syncscope="agent",
                        ordering=fx.AtomicOrdering.Monotonic,
                    )
                )
                if seen == (gen + fx.Int32(1)) * fx.Int32(BLOCKS) - fx.Int32(1):
                    bo.buffer_store(
                        gen + fx.Int32(1),
                        rsrc(ctrl_ptr),
                        fx.Int32(CTRL_EPOCH),
                        cache_modifier=CPOL_DEV,
                    )
        if const_expr(L2_TOUCH):
            if (tid == fx.Int32(6 * WAVE)) & fx.Boolean(split):
                touch_page(
                    fx.Int64(mla_partial_ptr)
                    + fx.Int64((t * s_tok + sp) * fx.Int32(N_HEADS * KV_LORA * 2))
                )
                touch_page(
                    fx.Int64(mla_lse_ptr)
                    + fx.Int64((t * fx.Int32(N_HEADS) * s_cap + sp) * fx.Int32(4))
                )
            if (tid == fx.Int32(7 * WAVE)) & fx.Boolean(reduce_):
                touch_page(
                    fx.Int64(core_ptr)
                    + fx.Int64(
                        (row0 * fx.Int32(N_HEADS * V_DIM) + h * fx.Int32(V_DIM))
                        * fx.Int32(2)
                    )
                )

    if const_expr(split):
        if const_expr(bool(ROLE)):
            probe(26)
            need = active & (wave < fx.Int32(4)) & (seq_l > fx.Int32(TOPK))
            p0, p1, left = pairs.wait_ids(
                mail_ptr,
                ctrl_ptr,
                t,
                early["pos"][0],
                early["pos"][1],
                need,
                *((bid, m_rows, lane) if left_lds is not None else ()),
            )
            early["pos"] = (p0, p1, p1)  # at most two tiles per split for M <= 8
            probe(27)
        if const_expr(left_lds is not None):
            # One wave can have its tokens before another one sees the call: all of them go on, or none.
            if (left != fx.Int32(0)) & (lane == fx.Int32(0)):
                _ = lds_atomic_add_i32(left_lds, fx.Int32(0), fx.Int32(1))
            raw_barrier()
            done = (uni(lds_ld_i32(left_lds, fx.Int32(0))) == fx.Int32(0)).select(
                fx.Int32(1), fx.Int32(0)
            )
        if done != fx.Int32(0):
            stage_sparse_mla(
                lds_base,
                q_fp8_ptr,
                q_pe_ptr,
                topk_out_ptr,
                mla_bt_ptr,
                seq_lens_ptr,
                mla_cache_ptr,
                mla_partial_ptr,
                mla_lse_ptr,
                stride_mla_bt,
                max_mla_blocks,
                num_mla_blocks,
                m_rows,
                next_n,
                sm_scale_f32,
                bid,
                tid,
                wave,
                lane,
                MLA_BLOCK_SIZE=MLA_BLOCK_SIZE,
                GRID_BLOCKS=BLOCKS,
                Q_IS_FP8=True,
                PARTIAL_BF16=True,
                mla_blk_stride_rows=mla_blk_stride_rows,
                FROM_PREV_LAUNCH=True,
                ROW_XCC=L2_XCC,
                LSE_ROWS=True,
                early=early,
            )
    probe(1)

    # ---- Publish: the tag store follows all of this workgroup's partial and LSE stores ----
    tag = gen + fx.Int32(1)
    ctrl_rs = rsrc(ctrl_ptr)
    rocdl.s_wait_loadcnt(0)
    rocdl.s_wait_storecnt(0)
    gpu.barrier()
    if const_expr(pro):
        if tid == fx.Int32(0):
            if active & fx.Boolean(split) & (done != fx.Int32(0)):
                bo.buffer_store(
                    tag,
                    ctrl_rs,
                    fx.Int32(CTRL_L2_TAG) + t * fx.Int32(64) + sp,
                    cache_modifier=CPOL_DEV,
                )
    else:
        prev = fx.Int32(0)
        if tid == fx.Int32(0):
            if bid < m_rows * s_tok:
                if const_expr(L2_XCC):
                    tag_i = (bid % m_rows) * fx.Int32(64) + bid // m_rows
                else:
                    tag_i = (bid // s_tok) * fx.Int32(64) + bid % s_tok
                bo.buffer_store(
                    tag, ctrl_rs, fx.Int32(CTRL_L2_TAG) + tag_i, cache_modifier=CPOL_DEV
                )
            # Every workgroup has read the epoch when it arrives here, so the last one to arrive advances it.
            prev = fx.Int32(
                fx.atomic_add(
                    gptr_i32(ctrl_ptr + fx.Int64(CTRL_BAR0 * 4)),
                    fx.Int32(1),
                    syncscope="agent",
                    ordering=fx.AtomicOrdering.Monotonic,
                )
            )

    def sigmoid(g4):
        sig = []
        for j in range_constexpr(4):
            for g in (bf_lo(g4[j]), bf_hi(g4[j])):
                sig.append(
                    hw_rcp(fx.Float32(1.0) + hw_exp2(fx.Float32(-_LOG2E_SIG) * g))
                )
        return sig

    if const_expr(not ROLE):
        sig = sigmoid(g4)

    def ld_frag(base, off):
        lo = lds_ld_v4i32(base, fx.Int32(off))
        hi = lds_ld_v4i32(base, fx.Int32(off + 32))
        f = fx.make_rmem_tensor(16, fx.BFloat16)
        f.store(lo.shuffle(hi, list(range(8))).bitcast(fx.BFloat16))
        return f

    b_row = WUV + (wave * fx.Int32(16) + lane16) * fx.Int32(272) + half * fx.Int32(16)
    if const_expr(pro):
        # The Q load of a workgroup without tiles has no other wait before its LDS is reused.
        tdm_ops.tensor_wait(0)
    if is_red & fx.Boolean(reduce_):
        b_frags = []
        if const_expr(pro):
            raw_barrier()
            for i in range_constexpr(16):
                b_frags.append(ld_frag(b_row, (i // 4) * _L2_WUV_TILE + (i % 4) * 64))
        if wave == fx.Int32(0):
            if const_expr(bool(ROLE)):
                pairs.wait_background(
                    mail_ptr,
                    pairs.MAIL_COL,
                    m_rows,
                    ctrl_ptr,
                    lane,
                    front_async.GATE_LATE,
                )
            dw = fx.Int32(0)
            while dw < n_t:
                wait_split_tags(ctrl_ptr, row0 + dw * row_step, s_tok, tag, lane)
                dw = dw + fx.Int32(1)
        raw_barrier()
        probe(2)
        gate = load_gate(CPOL_DEV) if ROLE else None

        # ---- Split reduction, 8 waves, ascending split order per wave ----
        RED = lds_base  # the MLA layout is dead after the barrier
        lse_rs = rsrc(mla_lse_ptr)
        part_rs = rsrc(mla_partial_ptr)
        red_w = RED + wave * fx.Int32(KV_LORA * 4)
        dt = fx.Int32(0)
        while dt < n_t:
            if dt > fx.Int32(0):
                raw_barrier()
            row_i = row0 + dt * row_step
            bid0 = row_i * s_tok
            lse0 = (row_i * fx.Int32(N_HEADS) + h) * s_cap
            ok0 = lane < s_tok
            ok1 = (lane + fx.Int32(32)) < s_tok
            r0 = fx.Float32(
                bo.buffer_load(
                    lse_rs,
                    lse0 + ok0.select(lane, fx.Int32(0)),
                    vec_width=1,
                    dtype=T.f32,
                    cache_modifier=CPOL_DEV,
                )
            )
            r1 = fx.Float32(
                bo.buffer_load(
                    lse_rs,
                    lse0 + ok1.select(lane + fx.Int32(32), fx.Int32(0)),
                    vec_width=1,
                    dtype=T.f32,
                    cache_modifier=CPOL_DEV,
                )
            )

            def load_group(first):
                # Four splits of this wave. Slots past the last split repeat a valid one and get weight 0.
                data = []
                for i in range_constexpr(4):
                    sid = first + fx.Int32(i * WAVES)
                    sid = (sid < s_tok).select(sid, wave)
                    p_dw = ((bid0 + sid) * fx.Int32(N_HEADS) + h) * fx.Int32(
                        KV_LORA // 2
                    ) + lane * fx.Int32(4)
                    data.append(
                        [
                            Vec(
                                bo.buffer_load(
                                    part_rs,
                                    p_dw + fx.Int32(o),
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )
                            for o in (0, 128)
                        ]
                    )
                return data

            p_data = load_group(wave)
            l0 = ok0.select(r0, fx.Float32(-1.0e30))
            l1 = ok1.select(r1, fx.Float32(-1.0e30))
            lmax = wave_max_f32(l0.maximumf(l1))
            ok_m = lmax > fx.Float32(-1.0e29)
            w0 = (ok_m & ok0 & (l0 > fx.Float32(-1.0e29))).select(
                hw_exp2(l0 - lmax), fx.Float32(0.0)
            )
            w1 = (ok_m & ok1 & (l1 > fx.Float32(-1.0e29))).select(
                hw_exp2(l1 - lmax), fx.Float32(0.0)
            )
            wsum = wave_sum_f32(w0 + w1)
            inv_w = (wsum > fx.Float32(0.0)).select(hw_rcp(wsum), fx.Float32(0.0))
            w0 = w0 * inv_w
            w1 = w1 * inv_w

            def split_weight(sid):
                v = (sid < fx.Int32(32)).select(w0, w1).bitcast(fx.Int32)
                return fx.Int32(
                    rocdl.readlane(T.i32, v.ir_value(), (sid & fx.Int32(31)).ir_value())
                ).bitcast(fx.Float32)

            acc0 = Vec.filled(4, 0.0, fx.Float32)
            acc1 = Vec.filled(4, 0.0, fx.Float32)
            acc2 = Vec.filled(4, 0.0, fx.Float32)
            acc3 = Vec.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(4):
                ws = split_weight(wave + fx.Int32(i * WAVES))
                if ws > fx.Float32(0.0):
                    a, b = p_data[i]
                    wv = Vec.filled(4, ws, fx.Float32)
                    acc0 = (
                        acc0
                        + Vec.from_elements(
                            [bf_lo(a[0]), bf_hi(a[0]), bf_lo(a[1]), bf_hi(a[1])],
                            fx.Float32,
                        )
                        * wv
                    )
                    acc1 = (
                        acc1
                        + Vec.from_elements(
                            [bf_lo(a[2]), bf_hi(a[2]), bf_lo(a[3]), bf_hi(a[3])],
                            fx.Float32,
                        )
                        * wv
                    )
                    acc2 = (
                        acc2
                        + Vec.from_elements(
                            [bf_lo(b[0]), bf_hi(b[0]), bf_lo(b[1]), bf_hi(b[1])],
                            fx.Float32,
                        )
                        * wv
                    )
                    acc3 = (
                        acc3
                        + Vec.from_elements(
                            [bf_lo(b[2]), bf_hi(b[2]), bf_lo(b[3]), bf_hi(b[3])],
                            fx.Float32,
                        )
                        * wv
                    )
            if s_tok > fx.Int32(32):
                q_data = load_group(wave + fx.Int32(32))
                for i in range_constexpr(4):
                    ws = split_weight(wave + fx.Int32(32 + i * WAVES))
                    if ws > fx.Float32(0.0):
                        a, b = q_data[i]
                        wv = Vec.filled(4, ws, fx.Float32)
                        acc0 = (
                            acc0
                            + Vec.from_elements(
                                [bf_lo(a[0]), bf_hi(a[0]), bf_lo(a[1]), bf_hi(a[1])],
                                fx.Float32,
                            )
                            * wv
                        )
                        acc1 = (
                            acc1
                            + Vec.from_elements(
                                [bf_lo(a[2]), bf_hi(a[2]), bf_lo(a[3]), bf_hi(a[3])],
                                fx.Float32,
                            )
                            * wv
                        )
                        acc2 = (
                            acc2
                            + Vec.from_elements(
                                [bf_lo(b[0]), bf_hi(b[0]), bf_lo(b[1]), bf_hi(b[1])],
                                fx.Float32,
                            )
                            * wv
                        )
                        acc3 = (
                            acc3
                            + Vec.from_elements(
                                [bf_lo(b[2]), bf_hi(b[2]), bf_lo(b[3]), bf_hi(b[3])],
                                fx.Float32,
                            )
                            * wv
                        )
            lds_st_v4i32(red_w, lane * fx.Int32(32), acc0.bitcast(fx.Int32))
            lds_st_v4i32(
                red_w, lane * fx.Int32(32) + fx.Int32(16), acc1.bitcast(fx.Int32)
            )
            lds_st_v4i32(
                red_w, fx.Int32(1024) + lane * fx.Int32(32), acc2.bitcast(fx.Int32)
            )
            lds_st_v4i32(
                red_w,
                fx.Int32(1024) + lane * fx.Int32(32) + fx.Int32(16),
                acc3.bitcast(fx.Int32),
            )
            raw_barrier()
            s0 = fx.Float32(0.0)
            s1 = fx.Float32(0.0)
            for w_i in range_constexpr(WAVES):
                r2 = lds_ld_v2i32(
                    RED + fx.Int32(w_i * KV_LORA * 4), tid * fx.Int32(8)
                ).bitcast(fx.Float32)
                s0 = s0 + fx.Float32(r2[0])
                s1 = s1 + fx.Float32(r2[1])
            lds_st_i32(
                ATT, dt * fx.Int32(ATT_ROW) + tid * fx.Int32(4), bf16_pair_i32(s0, s1)
            )
            dt = dt + fx.Int32(1)
        if const_expr(not pro):
            if wave >= fx.Int32(4):
                tdm_ops.tensor_wait(0)
        raw_barrier()
        probe(7)

        # ---- ATT [16, 512] @ W_UV[h, 128, 512]^T, gate, store ----
        mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        cf = fx.make_rmem_tensor(8, fx.Float32)
        cf.store(Vec.filled(8, 0.0, fx.Float32))
        a_row = ATT + lane16 * fx.Int32(ATT_ROW) + half * fx.Int32(16)
        if const_expr(pro):
            # Only n_t of the 16 A rows are not zero, so only their lanes read LDS.
            for kt in range_constexpr(4):
                a_frags = [
                    fx.make_rmem_tensor(16, fx.BFloat16) for _ in range_constexpr(4)
                ]
                for f in a_frags:
                    f.store(Vec.filled(8, 0, fx.Int32).bitcast(fx.BFloat16))
                if out_ok:
                    for ks in range_constexpr(4):
                        lo = lds_ld_v4i32(a_row, fx.Int32(kt * 256 + ks * 64))
                        hi = lds_ld_v4i32(a_row, fx.Int32(kt * 256 + ks * 64 + 32))
                        a_frags[ks].store(
                            lo.shuffle(hi, list(range(8))).bitcast(fx.BFloat16)
                        )
                for ks in range_constexpr(4):
                    fx.gemm(mma, cf, b_frags[kt * 4 + ks], a_frags[ks], cf)
        else:
            for i in range_constexpr(16):
                kt, ks = i // 4, i % 4
                b_f = ld_frag(b_row, kt * _L2_WUV_TILE + ks * 64)
                fx.gemm(mma, cf, b_f, ld_frag(a_row, kt * 256 + ks * 64), cf)
        probe(8)
        gain = sigmoid(gate) if ROLE else sig
        if out_ok:
            acc_v = Vec(cf.load())
            out_dws = []
            for j in range_constexpr(4):
                v0 = fx.Float32(fx.Float32(acc_v[2 * j]).to(fx.BFloat16))
                v1 = fx.Float32(fx.Float32(acc_v[2 * j + 1]).to(fx.BFloat16))
                out_dws.append(bf16_pair_i32(v0 * gain[2 * j], v1 * gain[2 * j + 1]))
            dst_dw = (t_out * fx.Int32(N_HEADS * V_DIM) + col_base) // fx.Int32(2)
            bo.buffer_store(
                Vec.from_elements(out_dws, fx.Int32),
                rsrc(core_ptr),
                dst_dw,
                cache_modifier=0,
            )
    if const_expr(not pro):
        if (tid == fx.Int32(0)) & (prev == tag * fx.Int32(BLOCKS) - fx.Int32(1)):
            bo.buffer_store(tag, ctrl_rs, fx.Int32(CTRL_EPOCH), cache_modifier=CPOL_DEV)
    return done


# ---------------------------------------------------------------------------
# Stage 6: Fused o_proj [7168, 3072] BF16 TDM WMMA (1x Weight Read ALWAYS, 6-8 Stages!)
#   - 224 CTAs ALWAYS (BN=32, 0 duplicate w_o reads — fixes +4.9 us double-read bug at M=24..48!)
#   - M_PAD=16: BK=256, STAGES=6 (5 tiles in flight)
#   - M_PAD=32: BK=128, STAGES=8 (7 tiles in flight, 2x parallel epilogue!)
#   - M_PAD=48: BK=128, STAGES=7 (6 tiles in flight, 3x parallel epilogue — matches aiter M_LEQ_64!)
# ---------------------------------------------------------------------------
@traced
def stage_o_proj(
    lds_base,
    core_ptr,  # [M, 3072] bf16
    w_o_ptr,  # [7168, 3072] bf16
    out_ptr,  # [M, 7168] bf16
    m_rows,
    bid,
    wave,
    lane,
    *,
    M_PAD: int,
    GRID_BLOCKS: int = BLOCKS,
    sk_buf_ptr=None,
    ctrl_ptr=None,
    tid=None,
):
    """ATT-tuned 1x-weight-read o_proj [7168, 3072] (224 CTAs, num_warps=8 TDM, CPOL_NT, padded epilogue)."""
    BN_O = 32
    N_CTAS_O = 224
    N_WAVES_O = 2
    K_WAVES_O = 4
    BM_O = M_PAD
    BK_O = 256
    STAGES_O = 6 if M_PAD == 16 else (4 if M_PAD == 32 else 3)
    if bid < fx.Int32(N_CTAS_O):
        n_start = bid * fx.Int32(BN_O)
        m_tiles = BM_O // 16
        k_steps = BK_O // (K_WAVES_O * 32)  # 2
        lds_pad = 8
        pitch = BK_O + lds_pad  # 264 bf16 = 528 B
        a_sb = BM_O * pitch * 2
        b_sb = BN_O * pitch * 2
        sb = ((a_sb + b_sb + 255) // 256) * 256
        bf16_g = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
        bf16_l = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16)

        def issue_o(s, k_off):
            sa = lds_base + fx.Int32(s) * fx.Int32(sb)
            sbp = sa + fx.Int32(a_sb)
            tdm_load_2d_vnop(
                tdm_ops.make_tensor_descriptor_2d(
                    global_ptr=fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(
                                bf16_g,
                                fx.Int64(core_ptr) + fx.Int64(k_off) * fx.Int64(2),
                            ),
                            fx.make_layout((BM_O, BK_O), (N_HEADS * V_DIM, 1)),
                        )
                    ),
                    lds_memref=fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(bf16_l, sa),
                            fx.make_layout((BM_O, BK_O), (pitch, 1)),
                        )
                    ),
                    global_offset=(0, 0),
                    tensor_shape=(BM_O, BK_O),
                    strides=(N_HEADS * V_DIM, 1),
                    tile_shape=(BM_O, BK_O),
                    elem_bytes=2,
                    pad_interval=BK_O,
                    pad_amount=lds_pad,
                    num_warps=8,
                    oob_outer_bound=m_rows,
                ),
                cache_policy=CPOL_HT,
            )
            tdm_load_2d_vnop(
                tdm_ops.make_tensor_descriptor_2d(
                    global_ptr=fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(
                                bf16_g,
                                fx.Int64(w_o_ptr)
                                + (
                                    fx.Int64(n_start) * fx.Int64(N_HEADS * V_DIM)
                                    + fx.Int64(k_off)
                                )
                                * fx.Int64(2),
                            ),
                            fx.make_layout((BN_O, BK_O), (N_HEADS * V_DIM, 1)),
                        )
                    ),
                    lds_memref=fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(bf16_l, sbp),
                            fx.make_layout((BN_O, BK_O), (pitch, 1)),
                        )
                    ),
                    global_offset=(0, 0),
                    tensor_shape=(BN_O, BK_O),
                    strides=(N_HEADS * V_DIM, 1),
                    tile_shape=(BN_O, BK_O),
                    elem_bytes=2,
                    pad_interval=BK_O,
                    pad_amount=lds_pad,
                    num_warps=8,
                    oob_outer_bound=fx.Int32(HIDDEN) - n_start,
                ),
                cache_policy=CPOL_NT,
            )

        lane16 = lane % fx.Int32(16)
        half = lane // fx.Int32(16)
        wave_n = wave % fx.Int32(N_WAVES_O)
        wave_k = wave // fx.Int32(N_WAVES_O)
        mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(m_tiles)]
        for cf in accs:
            cf.store(Vec.filled(8, 0.0, fx.Float32))
        k_wb = wave_k * fx.Int32(k_steps * 32 * 2) + half * fx.Int32(16)
        a_lo = lane16 * fx.Int32(pitch * 2) + k_wb
        b_lo = (wave_n * fx.Int32(16) + lane16) * fx.Int32(pitch * 2) + k_wb

        def compute_o(s):
            sa = lds_base + fx.Int32(s) * fx.Int32(sb) + a_lo
            sbp = lds_base + fx.Int32(s) * fx.Int32(sb) + fx.Int32(a_sb) + b_lo
            for ks in range_constexpr(k_steps):
                lo = lds_ld_v4i32(sbp, fx.Int32(ks * 64))
                hi = lds_ld_v4i32(sbp, fx.Int32(ks * 64 + 32))
                bf = fx.make_rmem_tensor(16, fx.BFloat16)
                bf.store(lo.shuffle(hi, list(range(8))).bitcast(fx.BFloat16))
                # Preload all m_tiles A frags for this ks before firing WMMAs (keeps occ=2!)
                a_f = []
                for mi in range_constexpr(m_tiles):
                    off = fx.Int32(mi * 16 * pitch * 2 + ks * 64)
                    alo = lds_ld_v4i32(sa, off)
                    ahi = lds_ld_v4i32(sa, off + fx.Int32(32))
                    af = fx.make_rmem_tensor(16, fx.BFloat16)
                    af.store(alo.shuffle(ahi, list(range(8))).bitcast(fx.BFloat16))
                    a_f.append(af)
                for mi in range_constexpr(m_tiles):
                    fx.gemm(mma, accs[mi], bf, a_f[mi], accs[mi])

        n_kt = (N_HEADS * V_DIM) // BK_O  # 12
        pre = STAGES_O - 1
        for p in range_constexpr(pre):
            issue_o(p, p * BK_O)
        kt = fx.Int32(0)
        while kt < fx.Int32(n_kt - pre):
            tdm_ops.tensor_wait((pre - 1) * 2)
            raw_barrier()
            issue_o(
                (kt + fx.Int32(pre)) % fx.Int32(STAGES_O),
                (kt + fx.Int32(pre)) * fx.Int32(BK_O),
            )
            compute_o(kt % fx.Int32(STAGES_O))
            kt = kt + fx.Int32(1)
        for tl in range_constexpr(pre):
            tdm_ops.tensor_wait((pre - 1 - tl) * 2)
            raw_barrier()
            compute_o((n_kt - pre + tl) % STAGES_O)

        # Zero-conflict padded epilogue (epi_bn = 36 floats eliminates 8-way LDS bank conflict!)
        epi_bn = (
            BN_O + 4
        )  # 36 floats = 144 B (36 dwords -> gcd(36, 64) = 4 -> 0 bank conflicts!)
        epi_wk_stride = ((BM_O * epi_bn * 4 + 255) // 256) * 256 + 16
        raw_barrier()

        if const_expr(m_tiles == 1):
            if wave_k > fx.Int32(0):
                wk_base = lds_base + (wave_k - fx.Int32(1)) * fx.Int32(epi_wk_stride)
                col = wave_n * fx.Int32(16) + half * fx.Int32(8)
                v = Vec(accs[0].load())
                off = (lane16 * fx.Int32(epi_bn) + col) * fx.Int32(4)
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
            if wave_k == fx.Int32(0):
                if lane16 < m_rows:
                    out_rs = rsrc(out_ptr)
                    col = wave_n * fx.Int32(16) + half * fx.Int32(8)
                    off = (lane16 * fx.Int32(epi_bn) + col) * fx.Int32(4)
                    v = Vec(accs[0].load())
                    s0 = [fx.Float32(v[j]) for j in range_constexpr(8)]
                    for wk in range_constexpr(K_WAVES_O - 1):
                        wk_b = lds_base + fx.Int32(wk * epi_wk_stride)
                        p0 = lds_ld_v4i32(wk_b, off).bitcast(fx.Float32)
                        p1 = lds_ld_v4i32(wk_b, off + fx.Int32(16)).bitcast(fx.Float32)
                        for j in range_constexpr(4):
                            s0[j] = s0[j] + fx.Float32(p0[j])
                            s0[j + 4] = s0[j + 4] + fx.Float32(p1[j])
                    pk = Vec.from_elements(
                        [
                            bf16_pair_i32(s0[0], s0[1]),
                            bf16_pair_i32(s0[2], s0[3]),
                            bf16_pair_i32(s0[4], s0[5]),
                            bf16_pair_i32(s0[6], s0[7]),
                        ],
                        fx.Int32,
                    )
                    dst = (lane16 * fx.Int32(HIDDEN) + n_start + col) // fx.Int32(2)
                    bo.buffer_store(pk, out_rs, dst, cache_modifier=0)
        else:
            # Parallel multi-wave epilogue: wave_k in [0..m_tiles-1] reduces & stores mi = wave_k in parallel!
            wk_base = lds_base + wave_k * fx.Int32(epi_wk_stride)
            col = wave_n * fx.Int32(16) + half * fx.Int32(8)
            for mi in range_constexpr(m_tiles):
                row = fx.Int32(mi * 16) + lane16
                v = Vec(accs[mi].load())
                off = (row * fx.Int32(epi_bn) + col) * fx.Int32(4)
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
            if wave_k < fx.Int32(m_tiles):
                row_g = wave_k * fx.Int32(16) + lane16
                if row_g < m_rows:
                    out_rs = rsrc(out_ptr)
                    off = (row_g * fx.Int32(epi_bn) + col) * fx.Int32(4)
                    p0 = lds_ld_v4i32(lds_base, off).bitcast(fx.Float32)
                    p1 = lds_ld_v4i32(lds_base, off + fx.Int32(16)).bitcast(fx.Float32)
                    s0 = [
                        fx.Float32(p0[0]),
                        fx.Float32(p0[1]),
                        fx.Float32(p0[2]),
                        fx.Float32(p0[3]),
                        fx.Float32(p1[0]),
                        fx.Float32(p1[1]),
                        fx.Float32(p1[2]),
                        fx.Float32(p1[3]),
                    ]
                    for wk in range_constexpr(1, K_WAVES_O):
                        wk_b = lds_base + fx.Int32(wk * epi_wk_stride)
                        q0 = lds_ld_v4i32(wk_b, off).bitcast(fx.Float32)
                        q1 = lds_ld_v4i32(wk_b, off + fx.Int32(16)).bitcast(fx.Float32)
                        for j in range_constexpr(4):
                            s0[j] = s0[j] + fx.Float32(q0[j])
                            s0[j + 4] = s0[j + 4] + fx.Float32(q1[j])
                    pk = Vec.from_elements(
                        [
                            bf16_pair_i32(s0[0], s0[1]),
                            bf16_pair_i32(s0[2], s0[3]),
                            bf16_pair_i32(s0[4], s0[5]),
                            bf16_pair_i32(s0[6], s0[7]),
                        ],
                        fx.Int32,
                    )
                    dst = (row_g * fx.Int32(HIDDEN) + n_start + col) // fx.Int32(2)
                    bo.buffer_store(pk, out_rs, dst, cache_modifier=0)


# ---------------------------------------------------------------------------
# Full Stage Group B Entry (2 grid barriers when HAS_O_PROJ=True, 1 when False!)
# ---------------------------------------------------------------------------
@traced
def run_mla_and_back(
    lds_base,
    ql_nope_ptr,
    q_pe_ptr,
    topk_out_ptr,
    mla_bt_ptr,
    seq_lens_ptr,
    mla_cache_ptr,
    mla_partial_ptr,
    mla_lse_ptr,
    w_uv_kn_ptr,
    front_out_ptr,
    core_ptr,
    w_o_ptr,
    out_ptr,
    ctrl_ptr,
    stride_mla_bt,
    max_mla_blocks,
    num_mla_blocks,
    m_rows,
    next_n,
    sm_scale_f32,
    target,
    bid,
    tid,
    wave,
    lane,
    *,
    M_PAD: int,
    MLA_BLOCK_SIZE: int,
    HAS_O_PROJ: bool = True,
    BAR_BASE: int = 14,
    BUMP_EPOCH_GEN=None,
    GRID_BLOCKS: int = BLOCKS,
    Q_IS_FP8: bool = False,
    PARTIAL_BF16: bool = True,
    sk_buf_ptr=None,
    mla_blk_stride_rows=None,
):
    from_prev = BAR_BASE == 0
    stage_sparse_mla(
        lds_base,
        ql_nope_ptr,
        q_pe_ptr,
        topk_out_ptr,
        mla_bt_ptr,
        seq_lens_ptr,
        mla_cache_ptr,
        mla_partial_ptr,
        mla_lse_ptr,
        stride_mla_bt,
        max_mla_blocks,
        num_mla_blocks,
        m_rows,
        next_n,
        sm_scale_f32,
        bid,
        tid,
        wave,
        lane,
        MLA_BLOCK_SIZE=MLA_BLOCK_SIZE,
        GRID_BLOCKS=GRID_BLOCKS,
        Q_IS_FP8=Q_IS_FP8,
        PARTIAL_BF16=PARTIAL_BF16,
        mla_blk_stride_rows=mla_blk_stride_rows,
        FROM_PREV_LAUNCH=from_prev,
    )
    probe(1)
    grid_barrier(ctrl_ptr, BAR_BASE, target, tid, bid, bump_epoch_gen=BUMP_EPOCH_GEN)
    probe(2)

    stage_reduce_vup_gate(
        lds_base,
        mla_partial_ptr,
        mla_lse_ptr,
        w_uv_kn_ptr,
        front_out_ptr,
        core_ptr,
        m_rows,
        bid,
        tid,
        wave,
        lane,
        GRID_BLOCKS=GRID_BLOCKS,
        PARTIAL_BF16=PARTIAL_BF16,
        FROM_PREV_LAUNCH=from_prev,
        CORE_CPOL=(CPOL_DEV if HAS_O_PROJ else 0),
    )
    if const_expr(HAS_O_PROJ):
        grid_barrier(ctrl_ptr, BAR_BASE + 1, target, tid, bid)
        stage_o_proj(
            lds_base,
            core_ptr,
            w_o_ptr,
            out_ptr,
            m_rows,
            bid,
            wave,
            lane,
            M_PAD=M_PAD,
            GRID_BLOCKS=GRID_BLOCKS,
            sk_buf_ptr=sk_buf_ptr,
            ctrl_ptr=ctrl_ptr,
            tid=tid,
        )
