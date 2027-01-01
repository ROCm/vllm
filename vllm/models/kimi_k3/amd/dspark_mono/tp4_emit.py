# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TDM emitter with an LDS epilogue for vocabulary-shard sends."""

from vllm.models.kimi_k3.amd.kda_mono.kda_persist_gfx1250 import (
    CPOL_DEV,
    LDS_PAD,
    T,
    WAVE_SIZE,
    WMMA_K,
    WMMA_M,
    WMMA_N,
    buf_copy_store,
    const_expr,
    fx,
    lds_barrier,
    ptr_buf_tensor,
    range_constexpr,
    tdm_ops,
    traced,
)


from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl


def marked_copy(*args):
    rocdl.sched_barrier(0)
    fx.copy(*args)
    llvm.InlineAsmOp(None, [], "v_nop", "~{vcc},~{memory}", has_side_effects=True)
    rocdl.sched_barrier(0)


def _emit_tdm_gemm_stage(
    *,
    tile_id,
    tid,
    wave,
    lane,
    arg_y,
    arg_x,
    arg_w,
    i32_m,
    N: int,
    K: int,
    cfg: dict,
    big_a_mem,
    big_b_mem,
    red_ptr,
    store_cpol: int = CPOL_DEV,
    bar_wait_fn=None,
    send_logits=None,
):
    """Emit one 8-wave TDM+WMMA BF16 GEMM stage: Y[M, N] = X[M, K] @ W[N, K]^T.

    When `bar_wait_fn` is provided (e.g. o_proj after bar2_arrive), B weight tiles
    0..prefetch_n-1 are pre-loaded into LDS BEFORE `bar_wait_fn()`, completely hiding
    grid-barrier + HBM latency behind kda_core completion!
    """
    tile_m = cfg["tile_m"]
    tile_n = cfg["tile_n"]
    tile_k = cfg["tile_k"]
    m_warp = cfg["m_warp"]
    n_warp = cfg["n_warp"]
    k_warp = cfg["k_warp"]
    num_warps = m_warp * n_warp * k_warp
    num_buffers = cfg["nb"]

    n_tiles = (N + tile_n - 1) // tile_n
    k_tiles = K // tile_k
    wmma_m_rep = (tile_m // m_warp) // WMMA_M
    wmma_n_rep = (tile_n // n_warp) // WMMA_N
    k_per_warp = tile_k // k_warp
    k_wmma_steps = k_per_warp // WMMA_K
    n_accs = wmma_m_rep * wmma_n_rep

    lds_a_stride = tile_k + LDS_PAD
    lds_a_elems = tile_m * lds_a_stride + LDS_PAD
    lds_b_stride = tile_k + LDS_PAD
    lds_b_elems = tile_n * lds_b_stride + LDS_PAD

    lane_kgrp = lane // 16
    lane16 = lane % 16
    wave_m = wave // (n_warp * k_warp)
    rem_w = wave % (n_warp * k_warp)
    wave_n = rem_w // k_warp
    wave_k = rem_w % k_warp
    warp_m_base = wave_m * (tile_m // m_warp)
    warp_n_base = wave_n * (tile_n // n_warp)
    warp_k_base = wave_k * k_per_warp

    gt_a = fx.Tensor(fx.make_view(arg_x, fx.make_layout((i32_m, K), (K, 1))))
    atom_a, coord_a = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(
            cache_modifier=2
        ),  # TH_LOAD_HT: pin A (X / core_out) in L2!
        gt_a,
        fx.make_layout((tile_m, tile_k), (lds_a_stride, 1)),
        (tile_m, tile_k),
        num_warps=num_warps,
    )
    blk_a = fx.zipped_divide(coord_a, (tile_m, tile_k))[None, (0, None)]

    gt_b = fx.Tensor(fx.make_view(arg_w, fx.make_layout((N, K), (K, 1))))
    atom_b, coord_b = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(
            cache_modifier=1
        ),  # TH_LOAD_NT: stream 178MB/44MB weights without evicting L2!
        gt_b,
        fx.make_layout((tile_n, tile_k), (lds_b_stride, 1)),
        (tile_n, tile_k),
        num_warps=num_warps,
    )
    blk_b = fx.zipped_divide(coord_b, (tile_n, tile_k))[None, (tile_id, None)]

    wmma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, fx.BFloat16, fx.Float32)
    )
    y_buf = ptr_buf_tensor(arg_y, fx.BFloat16, unit_elems=8)
    vec8_bf16 = T.vec(8, fx.BFloat16.ir_type)

    def issue_tdm_a(buf_idx, k_tile):
        a_box = fx.Tensor(
            fx.make_view(
                fx.add_offset(big_a_mem, fx.Uint64(buf_idx * lds_a_elems)),
                fx.make_layout(
                    ((tile_m, tile_k), 1), ((lds_a_stride, 1), tile_m * lds_a_stride)
                ),
            )
        )
        ts_a, tg_a = fx.rocdl.cdna5.tdm_partition(
            atom_a, wave, fx.make_layout(num_warps, 1), a_box, blk_a
        )
        marked_copy(atom_a, tg_a[None, fx.Int32(k_tile)], ts_a[None, 0])

    def issue_tdm_b(buf_idx, k_tile):
        b_box = fx.Tensor(
            fx.make_view(
                fx.add_offset(big_b_mem, fx.Uint64(buf_idx * lds_b_elems)),
                fx.make_layout(
                    ((tile_n, tile_k), 1), ((lds_b_stride, 1), tile_n * lds_b_stride)
                ),
            )
        )
        ts_b, tg_b = fx.rocdl.cdna5.tdm_partition(
            atom_b, wave, fx.make_layout(num_warps, 1), b_box, blk_b
        )
        marked_copy(atom_b, tg_b[None, fx.Int32(k_tile)], ts_b[None, 0])

    def issue_tdm(buf_idx, k_tile):
        issue_tdm_a(buf_idx, k_tile)
        issue_tdm_b(buf_idx, k_tile)

    def _rmem_vec(v, n, dtype):
        t = fx.make_rmem_tensor(n, dtype)
        t.store(v if isinstance(v, fx.Vector) else fx.Vector(v))
        return t

    def load_all(buf_idx):
        a_off_base = fx.Uint64(buf_idx * lds_a_elems)
        b_off_base = fx.Uint64(buf_idx * lds_b_elems)
        af, bf = [], []
        for ks in range_constexpr(k_wmma_steps):
            k_col = warp_k_base + ks * WMMA_K + lane_kgrp * 8
            for wm in range_constexpr(wmma_m_rep):
                row = warp_m_base + wm * WMMA_M + lane16
                off0 = a_off_base + fx.Uint64(row * lds_a_stride + k_col)
                h0 = fx.ptr_load(fx.add_offset(big_a_mem, off0), result_type=vec8_bf16)
                h1 = fx.ptr_load(
                    fx.add_offset(big_a_mem, off0 + 16), result_type=vec8_bf16
                )
                af.append(h0.shuffle(h1, list(range(16))))
            for wn in range_constexpr(wmma_n_rep):
                row = warp_n_base + wn * WMMA_N + lane16
                off0 = b_off_base + fx.Uint64(row * lds_b_stride + k_col)
                h0 = fx.ptr_load(fx.add_offset(big_b_mem, off0), result_type=vec8_bf16)
                h1 = fx.ptr_load(
                    fx.add_offset(big_b_mem, off0 + 16), result_type=vec8_bf16
                )
                bf.append(h0.shuffle(h1, list(range(16))))
        return af, bf

    def wmma_all(accs_in, af, bf):
        acc_ts = [_rmem_vec(a, 8, fx.Float32) for a in accs_in]
        a_ts = [_rmem_vec(f, 16, fx.BFloat16) for f in af]
        b_ts = [_rmem_vec(f, 16, fx.BFloat16) for f in bf]
        for ks in range_constexpr(k_wmma_steps):
            for wm in range_constexpr(wmma_m_rep):
                for wn in range_constexpr(wmma_n_rep):
                    idx = wm * wmma_n_rep + wn
                    fx.gemm(
                        wmma_atom,
                        acc_ts[idx],
                        b_ts[ks * wmma_n_rep + wn],
                        a_ts[ks * wmma_m_rep + wm],
                        acc_ts[idx],
                    )
        return [t.load() for t in acc_ts]

    def load_ks(buf_idx, ks: int):
        a_off_base = fx.Uint64(buf_idx * lds_a_elems)
        b_off_base = fx.Uint64(buf_idx * lds_b_elems)
        k_col = warp_k_base + ks * WMMA_K + lane_kgrp * 8
        af, bf = [], []
        for wm in range_constexpr(wmma_m_rep):
            row = warp_m_base + wm * WMMA_M + lane16
            off0 = a_off_base + fx.Uint64(row * lds_a_stride + k_col)
            h0 = fx.ptr_load(fx.add_offset(big_a_mem, off0), result_type=vec8_bf16)
            h1 = fx.ptr_load(fx.add_offset(big_a_mem, off0 + 16), result_type=vec8_bf16)
            af.append(h0.shuffle(h1, list(range(16))))
        for wn in range_constexpr(wmma_n_rep):
            row = warp_n_base + wn * WMMA_N + lane16
            off0 = b_off_base + fx.Uint64(row * lds_b_stride + k_col)
            h0 = fx.ptr_load(fx.add_offset(big_b_mem, off0), result_type=vec8_bf16)
            h1 = fx.ptr_load(fx.add_offset(big_b_mem, off0 + 16), result_type=vec8_bf16)
            bf.append(h0.shuffle(h1, list(range(16))))
        return af, bf

    def wmma_ks(accs_in, af, bf):
        acc_ts = [_rmem_vec(a, 8, fx.Float32) for a in accs_in]
        a_ts = [_rmem_vec(f, 16, fx.BFloat16) for f in af]
        b_ts = [_rmem_vec(f, 16, fx.BFloat16) for f in bf]
        for wm in range_constexpr(wmma_m_rep):
            for wn in range_constexpr(wmma_n_rep):
                idx = wm * wmma_n_rep + wn
                fx.gemm(wmma_atom, acc_ts[idx], b_ts[wn], a_ts[wm], acc_ts[idx])
        return [t.load() for t in acc_ts]

    def compute_tile(accs_in, buf_idx):
        """Zero-copy ks-pipelined tile compute: eliminates 40 v_dual_mov copies & halves VGPRs for M>=32!"""
        af, bf = load_ks(buf_idx, 0)
        cur = accs_in
        for ks in range_constexpr(k_wmma_steps):
            if const_expr(ks + 1 < k_wmma_steps):
                naf, nbf = load_ks(buf_idx, ks + 1)
                cur = wmma_ks(cur, af, bf)
                af, bf = naf, nbf
            else:
                cur = wmma_ks(cur, af, bf)
        return cur

    # Adaptive K-loop:
    # - Small/medium M (n_accs <= 2, M<=32): K-tile double-buffer hides 100% of LDS latency.
    # - Large M (n_accs > 2, M=48): zero-copy ks-pipeline kills 40 v_dual_mov copies + 3,034-cyc stall & drops 41 VGPRs!
    use_ks_pipe = (n_accs > 2) and (k_wmma_steps > 1)
    prefetch_n = min(num_buffers - 1, k_tiles)
    main_iters = k_tiles - prefetch_n
    p_pre = min(2, prefetch_n)
    vec4_f32_g = T.vec(4, fx.Float32.ir_type)

    @traced
    def _run_stage():
        if const_expr(bar_wait_fn is not None):
            # Pre-issue B[0..1] (W_o) TDM loads BEFORE waiting on bar2 (compact rolled loop!).
            if tile_id < n_tiles:
                for i in range_constexpr(p_pre):
                    issue_tdm_b(fx.Uint32(i), fx.Int32(i))
            bar_wait_fn()

        if tile_id < n_tiles:
            acc_zero = fx.full(8, 0.0, fx.Float32)
            accs = [acc_zero] * n_accs
            if const_expr(bar_wait_fn is not None):
                for i in range_constexpr(p_pre):
                    issue_tdm_a(fx.Uint32(i), fx.Int32(i))
                for i in range_constexpr(p_pre, prefetch_n):
                    issue_tdm(fx.Uint32(i), fx.Int32(i))
                tdm_ops.tensor_wait(2 * prefetch_n - p_pre - 1)
            else:
                for i in range_constexpr(prefetch_n):
                    issue_tdm(fx.Uint32(i), fx.Int32(i))
                tdm_ops.tensor_wait((prefetch_n - 1) * 2)
            lds_barrier()
            if const_expr(use_ks_pipe):
                if const_expr(main_iters > 0):
                    init_state = list(accs) + [fx.Uint32(prefetch_n), fx.Uint32(0)]
                    results = init_state
                    for step, state in range(0, main_iters, 1, init=init_state):
                        p_accs = list(state[:n_accs])
                        lidx, cidx = fx.Uint32(state[-2]), fx.Uint32(state[-1])
                        issue_tdm(lidx % num_buffers, fx.Int32(lidx))
                        p_accs = compute_tile(p_accs, cidx % num_buffers)
                        tdm_ops.tensor_wait((prefetch_n - 1) * 2)
                        lds_barrier()
                        results = yield list(p_accs) + [lidx + 1, cidx + 1]
                    accs = list(results[:n_accs])
                for j in range_constexpr(prefetch_n):
                    accs = compute_tile(accs, fx.Uint32((main_iters + j) % num_buffers))
                    if const_expr(j < prefetch_n - 1):
                        tdm_ops.tensor_wait((prefetch_n - 2 - j) * 2)
                        lds_barrier()
            else:
                cur_a, cur_b = load_all(fx.Uint32(0))
                n_af, n_bf = len(cur_a), len(cur_b)
                if const_expr(main_iters > 0):
                    init_state = (
                        list(accs)
                        + list(cur_a)
                        + list(cur_b)
                        + [fx.Uint32(prefetch_n), fx.Uint32(0)]
                    )
                    results = init_state
                    for step, state in range(0, main_iters, 1, init=init_state):
                        p_accs = list(state[:n_accs])
                        ca = list(state[n_accs : n_accs + n_af])
                        cb = list(state[n_accs + n_af : n_accs + n_af + n_bf])
                        lidx, cidx = fx.Uint32(state[-2]), fx.Uint32(state[-1])
                        issue_tdm(lidx % num_buffers, fx.Int32(lidx))
                        tdm_ops.tensor_wait((prefetch_n - 1) * 2)
                        lds_barrier()
                        na, nb = load_all((cidx + 1) % num_buffers)
                        p_accs = wmma_all(p_accs, ca, cb)
                        results = (
                            yield list(p_accs)
                            + list(na)
                            + list(nb)
                            + [
                                lidx + 1,
                                cidx + 1,
                            ]
                        )
                    accs = list(results[:n_accs])
                    cur_a = list(results[n_accs : n_accs + n_af])
                    cur_b = list(results[n_accs + n_af : n_accs + n_af + n_bf])
                for j in range_constexpr(prefetch_n):
                    if const_expr(j < prefetch_n - 1):
                        tdm_ops.tensor_wait((prefetch_n - 2 - j) * 2)
                        lds_barrier()
                        na, nb = load_all(fx.Uint32((main_iters + j + 1) % num_buffers))
                        accs = wmma_all(accs, cur_a, cur_b)
                        cur_a, cur_b = na, nb
                    else:
                        accs = wmma_all(accs, cur_a, cur_b)

            if const_expr(k_warp > 1):
                lds_barrier()
                for idx in range_constexpr(n_accs):
                    slot = (
                        ((wave_m * n_warp + wave_n) * k_warp + wave_k) * n_accs + idx
                    ) * (WAVE_SIZE * 8) + lane * 8
                    v = fx.Vector(accs[idx])
                    for e in range_constexpr(8):
                        fx.ptr_store(v[e], red_ptr + (slot + e))
                lds_barrier()

            if const_expr(send_logits is not None):
                # Finish using the stage union for operands before reusing it.
                lds_barrier()

            # Parallel wave_k epilogue + ds_load_b128 (vec4_f32): distributes n_accs tiles across k_warp!
            for wm in range_constexpr(wmma_m_rep):
                row = warp_m_base + wm * WMMA_M + lane16
                for wn in range_constexpr(wmma_n_rep):
                    idx = wm * wmma_n_rep + wn
                    if wave_k == fx.Int32(idx % k_warp):
                        col_global = (
                            tile_id * tile_n + warp_n_base + wn * WMMA_N + lane_kgrp * 8
                        )
                        if const_expr(k_warp > 1):
                            base_mn = (wave_m * n_warp + wave_n) * k_warp
                            s_lo = fx.ptr_load(
                                red_ptr
                                + ((base_mn + 0) * n_accs + idx) * (WAVE_SIZE * 8)
                                + lane * 8,
                                result_type=vec4_f32_g,
                            )
                            s_hi = fx.ptr_load(
                                red_ptr
                                + ((base_mn + 0) * n_accs + idx) * (WAVE_SIZE * 8)
                                + lane * 8
                                + 4,
                                result_type=vec4_f32_g,
                            )
                            s_e = [
                                s_lo[0],
                                s_lo[1],
                                s_lo[2],
                                s_lo[3],
                                s_hi[0],
                                s_hi[1],
                                s_hi[2],
                                s_hi[3],
                            ]
                            for kw in range_constexpr(1, k_warp):
                                off_kw = ((base_mn + kw) * n_accs + idx) * (
                                    WAVE_SIZE * 8
                                ) + lane * 8
                                k_lo = fx.ptr_load(
                                    red_ptr + off_kw, result_type=vec4_f32_g
                                )
                                k_hi = fx.ptr_load(
                                    red_ptr + (off_kw + 4), result_type=vec4_f32_g
                                )
                                s_e = [
                                    s_e[0] + k_lo[0],
                                    s_e[1] + k_lo[1],
                                    s_e[2] + k_lo[2],
                                    s_e[3] + k_lo[3],
                                    s_e[4] + k_hi[0],
                                    s_e[5] + k_hi[1],
                                    s_e[6] + k_hi[2],
                                    s_e[7] + k_hi[3],
                                ]
                            acc_v = fx.Vector.from_elements(s_e, fx.Float32)
                        else:
                            acc_v = fx.Vector(accs[idx])
                        if (row < i32_m) & (col_global < N):
                            if const_expr(send_logits is not None):
                                send_logits(row, col_global, acc_v)
                            else:
                                hv = acc_v.to(fx.BFloat16)
                                buf_copy_store(
                                    y_buf,
                                    fx.Int32(row * N + col_global) // 8,
                                    hv,
                                    fx.BFloat16,
                                    unit_elems=8,
                                    cache_modifier=store_cpol,
                                )

    _run_stage()
