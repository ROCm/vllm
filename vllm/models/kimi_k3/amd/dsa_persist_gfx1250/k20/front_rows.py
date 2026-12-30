# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L1a stages for 17 to 48 rows at grid 256, the columns of W_FRONT that later stages of this launch need go first.

Workgroups 0..251 multiply the 36 tiles of Q, KV and index columns, seven K splits of 1024 each. Workgroups 0..191 go on
with the 48 tiles of gate columns, four K splits of 1792 each, in the same ring. Workgroups 224..255 add the partial sums
up, write the KV and index records and then add up the gate columns, which only the attention launch reads. Workgroups
0..223 wait for the Q columns only, normalize Q for themselves and multiply W_MID.

Every hand-off is a counter in a control buffer of its own that gains 256 per launch."""

from __future__ import annotations

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import tdm_ops_gfx1250 as tdm_ops
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import front_direct
from .common import (
    CPOL_DEV,
    CTRL_BAR0,
    FRONT_N,
    HIDDEN,
    LQ,
    THREADS,
    bf16_pair_i32,
    bf_hi,
    bf_lo,
    gptr_i32,
    hw_rsq,
    lds_ld_v4i32,
    lds_st_v4i32,
    raw_barrier,
    rsrc,
    traced,
    uni,
    wait_grid_counter,
    wave_sum_f32,
)

LDS_BYTES = 319488
BK = 256
PITCH = (BK + 8) * 2  # bytes of a row in LDS, 16 of them padding
TILES, SPLITS, SPLIT_K = (
    36,
    7,
    4 * BK,
)  # 64-column tiles: Q 0..23, KV 24..32, index 33..35
G_TILES, G_SPLITS, G_SPLIT_K = 48, 4, 7 * BK
G_COL, G_COLS = 2112, 3072
N_GEMM, N_GATE, B_SUM = TILES * SPLITS, G_TILES * G_SPLITS, 224
MID_WIDE = 96  # W_MID: 96 workgroups with 48 columns, 128 with 32
TURNS_1, TURNS = SPLIT_K // BK, (SPLIT_K + G_SPLIT_K) // BK
SLOTS = {32: 6, 48: 5}
SUM_SLOT = 48 * 64  # FP32 values of one partial sum: 48 rows of 64 columns
# Words of the control buffer, one 128-byte line per counter. Word 30 is the health word.
W_START, W_Q, W_KV, W_IDX, W_GATE, W_TILE = 64, 96, 128, 160, 192, 256
CTRL_WORDS = W_TILE + 32 * TILES


@traced
def add_credit(ctrl_ptr, word, credit):
    _ = fx.atomic_add(
        gptr_i32(fx.Int64(ctrl_ptr) + fx.Int64(word) * fx.Int64(4)),
        credit,
        syncscope="agent",
    )


@traced
def start_launch(ctrl_ptr, tid):
    """Counter value that ends this launch, in thread 0."""
    prev = fx.Int32(0)
    if tid == fx.Int32(0):
        prev = fx.Int32(
            fx.atomic_add(
                gptr_i32(fx.Int64(ctrl_ptr) + fx.Int64(W_START * 4)),
                fx.Int32(1),
                syncscope="agent",
            )
        )
    return front_direct.launch_target(prev)


def load_tile(src_ptr, at, dst, rows, stride, bound):
    """Data mover: `rows` rows of 256 BF16 values into LDS. Rows from `bound` on are filled with zeros."""
    g_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    l_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16)
    g = fx.Tensor(
        fx.make_view(
            fx.inttoptr(g_ty, fx.Int64(src_ptr) + fx.Int64(at) * fx.Int64(2)),
            fx.make_layout((rows, BK), (stride, 1)),
        )
    )
    l = fx.Tensor(
        fx.make_view(
            fx.inttoptr(l_ty, dst), fx.make_layout((rows, BK), (PITCH // 2, 1))
        )
    )
    tdm_ops.tensor_load_2d(
        tdm_ops.make_tensor_descriptor_2d(
            global_ptr=g,
            lds_memref=l,
            global_offset=(0, 0),
            tensor_shape=(rows, BK),
            strides=(stride, 1),
            tile_shape=(rows, BK),
            elem_bytes=2,
            pad_interval=BK,
            pad_amount=PITCH // 2 - BK,
            num_warps=1,
            oob_outer_bound=bound,
        )
    )
    rocdl.s_sleep(0)  # no branch target may follow a tensor load directly


def products(
    acc, a_at, b_at, lane, *, M_PAD: int, B_TILES: int, B_FIRST, K_FIRST, K_STEPS: int
):
    """acc += A @ B^T of one K tile in LDS, for the B tiles (16 columns) and the part of K of this wave. A lane holds one row and 8 columns."""
    i = fx.Int32
    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    own = (lane % i(16)) * i(PITCH) + (lane // i(16)) * i(16) + K_FIRST * i(2)

    def fragment(base, tile, ks):
        off = i(tile * 16 * PITCH + ks * 64)
        t = fx.make_rmem_tensor(16, fx.BFloat16)
        t.store(
            lds_ld_v4i32(base, off)
            .shuffle(lds_ld_v4i32(base, off + i(32)), list(range(8)))
            .bitcast(fx.BFloat16)
        )
        return t

    for ks in range_constexpr(K_STEPS):
        a = [fragment(a_at + own, m, ks) for m in range_constexpr(M_PAD // 16)]
        for n in range_constexpr(B_TILES):
            b = fragment(b_at + B_FIRST * i(16 * PITCH) + own, n, ks)
            for m in range_constexpr(M_PAD // 16):
                fx.gemm(mma, acc[m * B_TILES + n], b, a[m], acc[m * B_TILES + n])


def zeros(n):
    acc = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(n)]
    for t in acc:
        t.store(Vec.filled(8, 0.0, fx.Float32))
    return acc


@traced
def front_gemm(
    lds,
    hidden_ptr,
    w_front_ptr,
    sums_ptr,
    ctrl_ptr,
    m_rows,
    bid,
    tid,
    wave,
    lane,
    *,
    M_PAD: int,
    stamp=lambda: None,
):
    """Both groups of W_FRONT tiles. A wave has 16 columns and one half of K, the halves meet in LDS."""
    i = fx.Int32
    n_slots, stage = SLOTS[M_PAD], (M_PAD + 64) * PITCH
    wave_n, wave_k, lane16, half = (
        wave & i(3),
        wave >> i(2),
        lane % i(16),
        lane // i(16),
    )
    tile, split = bid % i(TILES), bid // i(TILES)
    g_tile, g_split = bid % i(G_TILES), bid // i(G_TILES)
    gates = bid < i(N_GATE)
    col = tile * i(64) + (tile >= i(33)).select(i(G_COLS), i(0))
    halves = lds + i(n_slots * stage)

    def issue(kt):
        """K tile kt of both matrices. Wave 0 loads the rows, wave 1 the columns."""
        if const_expr(kt < TURNS_1):
            c, k = col, split * i(SPLIT_K) + i(kt * BK)
        else:
            c, k = (
                i(G_COL) + g_tile * i(64),
                g_split * i(G_SPLIT_K) + i((kt - TURNS_1) * BK),
            )
        at = lds + i((kt % n_slots) * stage)
        if wave == i(0):
            load_tile(hidden_ptr, k, at, M_PAD, HIDDEN, m_rows)
        if wave == i(1):
            load_tile(
                w_front_ptr,
                fx.Int64(c) * fx.Int64(HIDDEN) + fx.Int64(k),
                at + i(M_PAD * PITCH),
                64,
                HIDDEN,
                i(FRONT_N) - c,
            )

    def arrived(kt, issued):
        if wave < i(2):
            tdm_ops.tensor_wait(issued - kt - 1)

    def multiply(kt, acc):
        at = lds + i((kt % n_slots) * stage)
        products(
            acc,
            at,
            at + i(M_PAD * PITCH),
            lane,
            M_PAD=M_PAD,
            B_TILES=1,
            B_FIRST=wave_n,
            K_FIRST=wave_k * i(128),
            K_STEPS=4,
        )

    def place(m):
        return (i(m * 16) + lane16) * i(64) + wave_n * i(16) + half * i(8)

    def store_half(acc):
        if wave_k == i(1):
            for m in range_constexpr(M_PAD // 16):
                v = Vec(acc[m].load()).bitcast(i)
                lds_st_v4i32(
                    halves,
                    place(m) * i(4),
                    Vec.from_elements([v[j] for j in range(4)], i),
                )
                lds_st_v4i32(
                    halves,
                    place(m) * i(4) + i(16),
                    Vec.from_elements([v[4 + j] for j in range(4)], i),
                )

    def store_sums(acc, slot):
        """Waves 0..3 add the other half and store. They wait for their stores, so that a credit can follow."""
        out = rsrc(sums_ptr)
        for m in range_constexpr(M_PAD // 16):
            v = Vec(acc[m].load())
            for h in range_constexpr(2):
                other = lds_ld_v4i32(halves, place(m) * i(4) + i(16 * h)).bitcast(
                    fx.Float32
                )
                if i(m * 16) + lane16 < m_rows:
                    bo.buffer_store(
                        Vec.from_elements(
                            [
                                fx.Float32(v[4 * h + j]) + fx.Float32(other[j])
                                for j in range(4)
                            ],
                            fx.Float32,
                        ),
                        out,
                        slot * i(SUM_SLOT) + place(m) + i(4 * h),
                        cache_modifier=CPOL_DEV,
                    )
        rocdl.s_wait_storecnt(0)

    acc = zeros(M_PAD // 16)
    for kt in range_constexpr(TURNS_1):
        issue(kt)
    if gates:
        for kt in range_constexpr(TURNS_1, n_slots):
            issue(kt)
    for kt in range_constexpr(TURNS_1):
        issued = n_slots + max(kt - 1, 0)
        if gates:
            arrived(kt, issued)
        else:
            arrived(kt, TURNS_1)
        raw_barrier()  # every wave is done with the tile before
        if const_expr(kt > 0):
            if gates:
                issue(n_slots + kt - 1)
        multiply(kt, acc)
    store_half(acc)
    if gates:
        arrived(TURNS_1, n_slots + TURNS_1 - 1)
    raw_barrier()
    if gates:
        issue(n_slots + TURNS_1 - 1)
    if wave_k == i(0):
        store_sums(acc, bid)
        if lane == i(0):
            # 28 credits per tile, the first one fills up to 256.
            first = (split == i(0)) & (wave == i(0))
            add_credit(
                ctrl_ptr,
                i(W_TILE) + tile * i(32),
                first.select(i(256 - 4 * SPLITS + 1), i(1)),
            )
    stamp()
    if gates:
        acc = zeros(M_PAD // 16)
        for kt in range_constexpr(TURNS_1, TURNS):
            if const_expr(kt > TURNS_1):
                arrived(kt, min(n_slots + kt - 1, TURNS))
                raw_barrier()
                if const_expr(n_slots + kt - 1 < TURNS):
                    issue(n_slots + kt - 1)
            multiply(kt, acc)
        store_half(acc)
        raw_barrier()
        if wave_k == i(0):
            store_sums(acc, i(N_GEMM) + bid)
    raw_barrier()  # the stores are done and nobody reads LDS any more
    if gates & (tid == i(0)):
        add_credit(ctrl_ptr, i(W_GATE), (bid == i(0)).select(i(256 - N_GATE + 1), i(1)))


@traced
def sum_tile(
    sums_ptr, front_out_ptr, ctrl_ptr, m_rows, tile, target, tid, *, M_PAD: int
):
    """BF16 columns of one tile from its partial sums, for the stages that wait for them."""
    i = fx.Int32
    wait_grid_counter(ctrl_ptr, i(W_TILE - CTRL_BAR0) + tile * i(32), target, tid)
    sums, out = rsrc(sums_ptr), rsrc(front_out_ptr)
    col = tile * i(64) + (tile >= i(33)).select(i(G_COLS), i(0))
    got = []
    for j in range_constexpr((M_PAD * 8 + THREADS - 1) // THREADS):
        at = (tid + i(j * THREADS)) * i(8)  # row * 64 + column
        got.append(
            [
                Vec(
                    bo.buffer_load(
                        sums,
                        (i(s * TILES) + tile) * i(SUM_SLOT) + at + i(4 * h),
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                for s in range_constexpr(SPLITS)
                for h in range_constexpr(2)
            ]
        )
    for j in range_constexpr((M_PAD * 8 + THREADS - 1) // THREADS):
        at = (tid + i(j * THREADS)) * i(8)
        row, c = at >> i(6), col + (at & i(63))
        if (row < m_rows) & (c < i(FRONT_N)):
            store_sum(got[j], out, row * i(FRONT_N) + c)
    rocdl.s_wait_storecnt(0)
    gpu.barrier()
    if tid == i(0):
        # 24, 9 and 3 tiles: the first one of each group fills up to 256.
        word = (tile < i(24)).select(i(W_Q), (tile < i(33)).select(i(W_KV), i(W_IDX)))
        credit = (tile == i(0)).select(
            i(256 - 23),
            (tile == i(24)).select(
                i(256 - 8), (tile == i(33)).select(i(256 - 2), i(1))
            ),
        )
        add_credit(ctrl_ptr, word, credit)


def store_sum(parts, out, at):
    """Adds the splits of 8 columns in their order and stores them as BF16."""
    pairs = []
    for h in range(2):
        v = parts[h]
        for p in parts[2 + h :: 2]:
            v = v + p
        pairs += [bf16_pair_i32(v[0], v[1]), bf16_pair_i32(v[2], v[3])]
    bo.buffer_store(
        Vec.from_elements(pairs, fx.Int32),
        out,
        at >> fx.Int32(1),
        cache_modifier=CPOL_DEV,
    )


@traced
def sum_gates(sums_ptr, front_out_ptr, ctrl_ptr, m_rows, r, target, tid, *, M_PAD: int):
    """The gate columns of all rows, spread over the lanes of 32 workgroups in pieces of 8 columns."""
    i = fx.Int32
    wait_grid_counter(ctrl_ptr, W_GATE - CTRL_BAR0, target, tid)
    sums, out = rsrc(sums_ptr), rsrc(front_out_ptr)
    pieces = G_COLS // 8
    turns = -(-M_PAD * pieces // (32 * THREADS))
    piece = lambda j: r * i(THREADS) + tid + i(j * 32 * THREADS)
    got = []
    for j in range_constexpr(turns):
        row, c = piece(j) // i(pieces), (piece(j) % i(pieces)) * i(8)
        at = (i(N_GEMM) + (c >> i(6))) * i(SUM_SLOT) + row * i(64) + (c & i(63))
        got.append(
            [
                Vec(
                    bo.buffer_load(
                        sums,
                        i(s * G_TILES * SUM_SLOT) + at + i(4 * h),
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                for s in range_constexpr(G_SPLITS)
                for h in range_constexpr(2)
            ]
        )
    for j in range_constexpr(turns):
        row, c = piece(j) // i(pieces), (piece(j) % i(pieces)) * i(8)
        if row < m_rows:
            store_sum(got[j], out, row * i(FRONT_N) + i(G_COL) + c)


@traced
def normalized_q(a_at, front_out_ptr, norm, eps_q, m_rows, wave, lane, *, M_PAD: int):
    """RMS norm of Q into the LDS tiles of the W_MID product, the same sums as `front_direct.fill_q_norm`. A wave has every eighth row."""
    i = fx.Int32
    src = rsrc(
        front_out_ptr, nbytes=m_rows * i(FRONT_N * 2)
    )  # rows behind the end load as zeros
    for lo in range_constexpr(0, M_PAD // 8, 4):
        rows = [wave + i(8 * r) for r in range(lo, min(lo + 4, M_PAD // 8))]
        raw = [
            [
                Vec(
                    bo.buffer_load(
                        src,
                        row * i(FRONT_N // 2) + (i(32 * w) + lane) * i(4),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                for w in range_constexpr(6)
            ]
            for row in rows
        ]
        for row, parts in zip(rows, raw):
            values, total = [], None
            for part in parts:
                v = [f(part[j]) for j in range(4) for f in (bf_lo, bf_hi)]
                sq = fx.Float32(0.0)
                for j in range(4):
                    sq = sq + v[2 * j] * v[2 * j] + v[2 * j + 1] * v[2 * j + 1]
                sq = wave_sum_f32(sq)
                total = sq if total is None else total + sq
                values.append(v)
            scale = hw_rsq(total * fx.Float32(1.0 / LQ) + eps_q)
            for w, v in enumerate(values):
                pairs = [
                    bf16_pair_i32(
                        v[2 * j] * scale * bf_lo(norm[w][j]),
                        v[2 * j + 1] * scale * bf_hi(norm[w][j]),
                    )
                    for j in range(4)
                ]
                lds_st_v4i32(
                    a_at(w), row * i(PITCH) + lane * i(16), Vec.from_elements(pairs, i)
                )


def mid_weights(lds, kt, *, M_PAD: int):
    """LDS address of K tile kt of W_MID, behind the tiles of Q."""
    return lds + fx.Int32(LQ // BK * M_PAD * PITCH) + kt * fx.Int32(48 * PITCH)


@traced
def prepare_mid(
    lds,
    front_out_ptr,
    q_nw_ptr,
    w_mid_ptr,
    ctrl_ptr,
    eps_q,
    m_rows,
    target,
    bid,
    tid,
    wave,
    lane,
    *,
    M_PAD: int,
):
    """Both factors of the W_MID product into LDS. All weights are on their way while the workgroup waits for Q."""
    i = fx.Int32
    if wave < i(LQ // BK):
        kt, wide = uni(wave), bid < i(MID_WIDE)
        col = wide.select(bid * i(48), i(MID_WIDE * 48) + (bid - i(MID_WIDE)) * i(32))
        load_tile(
            w_mid_ptr,
            col * i(LQ) + kt * i(BK),
            mid_weights(lds, kt, M_PAD=M_PAD),
            48,
            LQ,
            wide.select(i(48), i(32)),
        )
    norm = [
        Vec(
            bo.buffer_load(
                rsrc(q_nw_ptr), (i(32 * w) + lane) * i(4), vec_width=4, dtype=T.i32
            )
        )
        for w in range_constexpr(LQ // BK)
    ]
    wait_grid_counter(ctrl_ptr, W_Q - CTRL_BAR0, target, tid)
    normalized_q(
        lambda kt: lds + i(kt * M_PAD * PITCH),
        front_out_ptr,
        norm,
        eps_q,
        m_rows,
        wave,
        lane,
        M_PAD=M_PAD,
    )
    tdm_ops.tensor_wait(0)
    raw_barrier()


@traced
def mid_gemm(lds, wave, lane, *, M_PAD: int, BN: int, N_WAVES: int):
    """The product of `prepare_mid`'s factors, for `front_idx.stage_w_mid`."""
    i = fx.Int32
    k_waves, b_tiles = 8 // N_WAVES, BN // (16 * N_WAVES)
    acc = zeros(M_PAD // 16 * b_tiles)
    for kt in range_constexpr(LQ // BK):
        products(
            acc,
            lds + i(kt * M_PAD * PITCH),
            mid_weights(lds, i(kt), M_PAD=M_PAD),
            lane,
            M_PAD=M_PAD,
            B_TILES=b_tiles,
            B_FIRST=(wave % i(N_WAVES)) * i(b_tiles),
            K_FIRST=(wave // i(N_WAVES)) * i(BK // k_waves),
            K_STEPS=8 // k_waves,
        )
    raw_barrier()  # the caller writes over the tiles
    return [Vec(t.load()) for t in acc]


@traced
def records(
    lds,
    front_out_ptr,
    kv_nw_ptr,
    mla_cache_ptr,
    mla_slots_ptr,
    idx_tab_ptr,
    stride_mla_blk,
    eps_kv,
    k_norm_w_ptr,
    k_norm_b_ptr,
    idx_cache_ptr,
    idx_slots_ptr,
    weights_ptr,
    stride_idx_blk,
    eps_idx,
    weight_scale,
    softmax_scale,
    ctrl_ptr,
    m_rows,
    r,
    target,
    tid,
    wave,
    lane,
    *,
    MLA_BLOCK_SIZE: int,
    IDX_SLOT_WORDS: int,
):
    """KV records on reducers 0..15, index records and head weights on 16..31, four rows each. Two waves make one record."""
    i = fx.Int32
    pair, part = wave >> i(1), uni(wave & i(1))
    if r < i(16):
        row = r * i(4) + pair
        wait_grid_counter(ctrl_ptr, W_KV - CTRL_BAR0, target, tid)
        if (row < m_rows) & (part == i(0)) & (lane < i(front_direct.TAB_STRIDE)):
            bo.buffer_store(
                i(0),
                rsrc(idx_tab_ptr),
                row * i(front_direct.TAB_STRIDE) + lane,
                cache_modifier=CPOL_DEV,
            )
        front_direct.kv_pack(
            lds + pair * i(128),
            front_out_ptr,
            kv_nw_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            idx_tab_ptr,
            stride_mla_blk,
            eps_kv,
            fx.min(row, m_rows - i(1)),
            i(192) + part * i(32) + lane,
            i(6) + part,
            lane,
            MLA_BLOCK_SIZE=MLA_BLOCK_SIZE,
            live=row < m_rows,
        )
    else:
        row = (r - i(16)) * i(4) + pair
        wait_grid_counter(ctrl_ptr, W_IDX - CTRL_BAR0, target, tid)
        if row < m_rows:
            front_direct.idx_packs(
                front_out_ptr,
                k_norm_w_ptr,
                k_norm_b_ptr,
                idx_cache_ptr,
                idx_slots_ptr,
                weights_ptr,
                stride_idx_blk,
                eps_idx,
                weight_scale,
                softmax_scale,
                row,
                part,
                lane,
                IDX_SLOT_WORDS=IDX_SLOT_WORDS,
            )
