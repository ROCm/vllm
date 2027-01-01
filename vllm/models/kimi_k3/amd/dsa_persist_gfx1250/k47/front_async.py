# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L1a for M <= 8 on 256 workgroups, built around the one chain that later stages wait for: Q -> norm -> W_MID.

1. Waves 0..2 of 212 workgroups compute 8 columns of W_FRONT each (Q 192 tiles, indexer K/V 20), one K split per wave,
   with every load in flight at once. Waves 3..5 load the W_MID weights behind them.
2. A finished tile stores its columns and a launch tag in eight tag arrays, one per chip column. One wave per workgroup
   watches its array, then all eight waves load one row of Q each, normalize it and multiply it with W_MID.
3. The gate and KV columns run behind that as background tiles.

Q, KV and the indexer K/V leave the front tiles as ~value in a hand-off copy where a zero dword means "not stored yet",
so a reader that is too early notices and looks again. Launches alternate between two copies and clear the one the
previous launch used. The order of every floating point sum is that of the split-K=3 GEMM and of the row-owner norms.
"""

from __future__ import annotations

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import tdm_ops_gfx1250 as tdm_ops
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .common import (
    CPOL_DEV,
    CPOL_HT,
    CPOL_NT,
    CTRL_HEALTH,
    FRONT_N,
    HIDDEN,
    IDX_H,
    IDX_PAGE,
    KV_LORA,
    LQ,
    N_HEADS,
    Q_DIM,
    QK_NOPE,
    QK_ROPE,
    WAIT_TICKS,
    WAVE,
    _gload_agent,
    _gstore_agent,
    bf16_pair_i32,
    bf_hi,
    bf_lo,
    code_label,
    prefetch_code_range,
    divmod_block_size,
    gptr_i32,
    hw_rsq,
    lds_atomic_add_i32,
    lds_ld_v4i32,
    lds_ptr,
    lds_st_i32,
    lds_st_v4i32,
    mxfp4_scale_from_amax,
    mxfp8_scale_from_amax,
    now64,
    probe,
    quant_mxfp4_pair_e2m1,
    raw_barrier,
    rsrc,
    tdm_load_2d_vnop,
    traced,
    uni,
    wave_sum_f32,
    xor16_f32,
)
from . import pairs
from .front_idx import TAB_STRIDE, TAB_THRESH

ROWS = 8
# 8-column tiles of W_FRONT. Critical: Q 0..191, index K/V 192..211. Background: KV 0..71, gate 72..455.
N_FRONT, N_Q8 = 212, 192
N_BG, N_BG_KV = 456, 72
KV_PF = 1
BG_SKIP = 0
COL_KV, COL_GATE, COL_IDX = LQ, LQ + KV_LORA + QK_ROPE, LQ + KV_LORA + QK_ROPE + 3072
# W_MID: index Q (32 columns) on workgroups 0..127, q_b (48 columns) on 160..255.
N_IDXQ, B_QB = 128, 160
B_REC = 128  # workgroup B_REC + row writes the KV and index records of a row
W_START = 1408  # start counter in the control buffer, 256 per launch. `front_direct` counts its launches in its own word.

POLL_NAP = 2  # units of 64 clocks between two looks at the hand-off copy
MID_LAG = 40  # units of 64 clocks the first W_MID loads stay behind the front loads
MID_AFTER = 0  # all W_MID loads of a workgroup wait until its front tile is multiplied
BG_IN_L1B = 1  # KV and gate columns run in L1b, on the second workgroup of every compute unit (L1B_FIRST..511)
L1B_FIRST = 256  # workgroups below sweep the pages: that is vector work, the columns are memory traffic
L1B_SLOTS = 4  # segments in flight per wave there
GATE_LATE = 1  # gate columns run behind the page sweep, on workgroups GATE_FIRST..255, if the attention is in L1b
GATE_FIRST = 64
NO_BG = 0  # test switch: no KV and gate columns at all (results are wrong)
FINE = 0  # extra probes inside the front tile
NO_X = 0  # test switch: front tiles without loads of x (results are wrong)
NO_W = 0  # test switch: front tiles without weight loads

# Hand-off copy, dwords per row: Q 768, KV 256, k_pe 32, index K 64, index V 16. Behind the two copies: 8 x 256 tags.
XQ_ROW = 1136
XQ_COPY = ROWS * XQ_ROW
XQ_IDX = 1056
XQ_TAG = 2 * XQ_COPY
XQ_WORDS = XQ_TAG + 8 * 256

# LDS. The 16 lanes of a half wave read in one clock if they hit different 16-byte slots modulo 256 bytes. Front tiles
# read rows 0..7 of two K halves at once, so 16 bytes of padding follow every 256 bytes (128 K).
HSEG = 272
SEG = 2 * HSEG  # K segment of 256 of a front tile
UNIT = 16 * 3 * SEG  # 8 rows of x and 8 weight columns over 3 segments
F_REGION = 16 * 28 * SEG
MSEG = 528  # normalized Q
MPITCH = 1040  # W_MID weights, 512 K per row
MID_U48, MID_U32 = 48 * MPITCH, 32 * MPITCH
L_MU0 = F_REGION
L_MU12 = 0  # once the front tile is consumed
L_MA = 2 * MID_U48  # normalized Q, 6 segments of 8 rows
L_MR = L_MA + 6 * ROWS * MSEG  # partial sums of W_MID
L_FLAG = F_REGION + 2 * MID_U32
L_PQ = L_FLAG + 256
L_NW = L_PQ + 2 * 1536
LDS_BYTES = L_NW + 2 * LQ
BG_SLOTS = 4  # segments in flight per wave of a background tile
BG_SLOT = 16 * SEG
BG_REGION = 3 * BG_SLOTS * BG_SLOT
assert (
    L_MR + 8 * ROWS * 48 * 4 <= F_REGION
    and L_MU0 + MID_U48 <= L_FLAG
    and LDS_BYTES <= 320 * 1024
)
L_BG0 = L_MR + 8 * ROWS * 48 * 4  # background region of workgroups that start with one
assert 2 * BG_REGION <= L_FLAG and L_BG0 + BG_REGION <= F_REGION

# LDS counters
C_F, C_TAG, C_SEEN, C_NW, C_B0, C_B1, C_B2 = (L_FLAG + 4 * i for i in range(7))


# ---------------------------------------------------------------------------
# Synchronization inside the workgroup
# ---------------------------------------------------------------------------
@traced
def lds_add(lds, off, lane):
    """Add 1 to an LDS counter behind this wave's earlier LDS accesses. Returns the old value."""
    rocdl.sched_barrier(0)
    c = fx.Int32(0)
    if lane == fx.Int32(0):
        c = lds_atomic_add_i32(lds, off, fx.Int32(1))
    c = uni(c)
    rocdl.sched_barrier(0)
    return c


@traced
def lds_wait(lds, off, target, ctrl_ptr, lane):
    """Wait until an LDS counter reaches `target`, with the grid watchdog. Returns its value."""
    c = fx.Int32(0)
    if lane == fx.Int32(0):
        p = lds_ptr(lds, off, T.i32, 4)
        ld = lambda: fx.Int32(
            fx.generic_load(
                p,
                dtype=fx.Int32,
                memory_order=fx.AtomicOrdering.Monotonic,
                syncscope="workgroup",
                volatile=True,
            )
        )
        c = ld()
        if c < target:
            t0 = now64()
            why = fx.Int32(0)
            n = fx.Int32(0)
            while (c < target) & (why == fx.Int32(0)):
                c = ld()
                n = n + fx.Int32(1)
                if (n & fx.Int32(4095)) == fx.Int32(0):
                    bad = _gload_agent(
                        ctrl_ptr + fx.Int64(CTRL_HEALTH * 4)
                    ) != fx.Int32(0)
                    late = (now64() - t0) > fx.Int64(WAIT_TICKS)
                    why = bad.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
            if why == fx.Int32(1):
                _gstore_agent(ctrl_ptr + fx.Int64(CTRL_HEALTH * 4), fx.Int32(1))
    c = uni(c)
    rocdl.sched_barrier(0)
    return c


@traced
def poll_xq(rs, offs, need, ctrl_ptr, *, FIRST_CACHED: bool = False):
    """Load 4 dwords per lane at every offset until no dword is zero where `need` holds. Returns the decoded words."""

    def load(cpol: int = CPOL_DEV):
        return [
            Vec(bo.buffer_load(rs, o, vec_width=4, dtype=T.i32, cache_modifier=cpol))
            for o in offs
        ]

    def missing(v):
        m = fx.Boolean(False)
        for x, nd in zip(v, need):
            z = (
                (x[0] == fx.Int32(0))
                | (x[1] == fx.Int32(0))
                | (x[2] == fx.Int32(0))
                | (x[3] == fx.Int32(0))
            )
            m = m | (z & nd)
        return fx.Int32(rocdl.ballot(T.i32, m.ir_value())) != fx.Int32(0)

    v = load(CPOL_DEV * (1 - int(FIRST_CACHED)))
    if missing(v):
        t0 = now64()
        why = fx.Int32(0)
        n = fx.Int32(0)
        while missing(v) & (why == fx.Int32(0)):
            if const_expr(POLL_NAP > 0):
                rocdl.s_sleep(POLL_NAP)
            v = load()
            n = n + fx.Int32(1)
            if (n & fx.Int32(255)) == fx.Int32(0):
                bad = _gload_agent(ctrl_ptr + fx.Int64(CTRL_HEALTH * 4)) != fx.Int32(0)
                late = (now64() - t0) > fx.Int64(WAIT_TICKS)
                why = bad.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
        if why == fx.Int32(1):
            _gstore_agent(ctrl_ptr + fx.Int64(CTRL_HEALTH * 4), fx.Int32(1))
    return [
        Vec.from_elements([x[j] ^ fx.Int32(-1) for j in range_constexpr(4)], fx.Int32)
        for x in v
    ]


# ---------------------------------------------------------------------------
# W_FRONT
# ---------------------------------------------------------------------------
def _tdm(
    gaddr,
    dst,
    rows: int,
    cols: int,
    stride: int,
    bound=None,
    pad_every: int = 128,
    cpol: int = CPOL_NT,
):
    g_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    l_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16)
    g = fx.Tensor(
        fx.make_view(
            fx.inttoptr(g_ty, gaddr), fx.make_layout((rows, cols), (stride, 1))
        )
    )
    l = fx.Tensor(
        fx.make_view(
            fx.inttoptr(l_ty, dst), fx.make_layout((rows, cols), (cols + 8, 1))
        )
    )
    tdm_load_2d_vnop(
        tdm_ops.make_tensor_descriptor_2d(
            global_ptr=g,
            lds_memref=l,
            global_offset=(0, 0),
            tensor_shape=(rows, cols),
            strides=(stride, 1),
            tile_shape=(rows, cols),
            elem_bytes=2,
            pad_interval=pad_every,
            pad_amount=8,
            num_warps=1,
            oob_outer_bound=bound,
        ),
        cache_policy=cpol,
    )


def fine(slot):
    if FINE:
        probe(slot)


def _tdm_x(*a, **k):
    if not NO_X:
        _tdm(*a, cpol=CPOL_HT, **k)


def _tdm_w(*a, **k):
    if not NO_W:
        _tdm(*a, cpol=CPOL_NT, **k)


def _left(n):
    return n * (2 - NO_X - NO_W) // 2


def _split(s):
    """(first K, LDS base) of a K split of a front tile: 2560, 2304 and 2304 long."""
    i = fx.Int32
    k0 = (s == i(0)).select(i(0), (s == i(1)).select(i(2560), i(4864)))
    base = (s == i(0)).select(
        i(0), (s == i(1)).select(i(10 * 16 * SEG), i(19 * 16 * SEG))
    )
    return k0, base


def front_col(f):
    """First W_FRONT column of critical tile f."""
    return f * fx.Int32(8) + (f >= fx.Int32(N_Q8)).select(
        fx.Int32(COL_IDX - LQ), fx.Int32(0)
    )


@traced
def front_issue(lds, hidden_ptr, w_front_ptr, m_rows, f, s):
    """All loads of an 8-column tile: split 0 starts with one extra segment, then every split has 3 units."""
    k0, base = _split(s)
    k0 = uni(k0)
    dst = uni(lds + base)
    w = fx.Int64(w_front_ptr) + fx.Int64(uni(front_col(f))) * fx.Int64(HIDDEN * 2)
    x = fx.Int64(hidden_ptr)
    if s == fx.Int32(0):
        _tdm_x(x, dst, ROWS, 256, HIDDEN, m_rows, pad_every=128)
        _tdm_w(w, dst + fx.Int32(ROWS * SEG), 8, 256, HIDDEN, pad_every=128)
    first = s == fx.Int32(0)
    k0 = k0 + first.select(fx.Int32(256), fx.Int32(0))
    dst = dst + first.select(fx.Int32(16 * SEG), fx.Int32(0))
    for u in range_constexpr(3):
        kb = fx.Int64(k0 + fx.Int32(768 * u)) * fx.Int64(2)
        _tdm_x(
            x + kb, dst + fx.Int32(u * UNIT), ROWS, 768, HIDDEN, m_rows, pad_every=128
        )
        _tdm_w(
            w + kb,
            dst + fx.Int32(u * UNIT + ROWS * 3 * SEG),
            8,
            768,
            HIDDEN,
            pad_every=128,
        )
        fine(16 + u)


def _frag(base, off):
    lo = lds_ld_v4i32(base, fx.Int32(off))
    hi = lds_ld_v4i32(base, fx.Int32(off + 32))
    t = fx.make_rmem_tensor(16, fx.BFloat16)
    t.store(lo.shuffle(hi, list(range(8))).bitcast(fx.BFloat16))
    return t


def _pack_off(lane):
    """(row, byte offset inside a segment) of a lane. A product pairs step i of both halves of a segment: rows 0..7 and
    columns 0..7 belong to the first half, 8..15 to the second, so one register block holds both accumulators."""
    up = ((lane % fx.Int32(16)) >= fx.Int32(8)).select(fx.Int32(HSEG), fx.Int32(0))
    return lane % fx.Int32(8), up + (lane // fx.Int32(16)) * fx.Int32(16)


@traced
def _put_partials(pb, s, lane, v):
    """Both accumulators of a K split: lanes 0..7 hold the first, 24..31 the second."""
    lo = lane < fx.Int32(8)
    if lo | (lane >= fx.Int32(24)):
        off = (
            s * fx.Int32(512)
            + lo.select(fx.Int32(0), fx.Int32(256))
            + (lane % fx.Int32(8)) * fx.Int32(32)
        )
        lds_st_v4i32(
            pb,
            off,
            Vec.from_elements([v[j] for j in range_constexpr(4)], fx.Float32).bitcast(
                fx.Int32
            ),
        )
        lds_st_v4i32(
            pb,
            off + fx.Int32(16),
            Vec.from_elements(
                [v[4 + j] for j in range_constexpr(4)], fx.Float32
            ).bitcast(fx.Int32),
        )


def _sum_partials(pb, lane, flip):
    """Row `lane` (< 8) of the tile as four dwords of BF16."""
    p = []
    for k in range_constexpr(6):
        o = fx.Int32(k * 256) + lane * fx.Int32(32)
        a = lds_ld_v4i32(pb, o).bitcast(fx.Float32)
        c = lds_ld_v4i32(pb, o + fx.Int32(16)).bitcast(fx.Float32)
        p.append(
            [fx.Float32(a[j]) for j in range_constexpr(4)]
            + [fx.Float32(c[j]) for j in range_constexpr(4)]
        )
    t = [
        ((p[0][j] + p[1][j]) + (p[2][j] + p[3][j])) + (p[4][j] + p[5][j])
        for j in range_constexpr(8)
    ]
    out = [bf16_pair_i32(t[2 * j], t[2 * j + 1]) ^ flip for j in range_constexpr(4)]
    # In the hand-off copy zero means "missing": a pair of all-ones NaNs keeps its meaning with one bit changed.
    return Vec.from_elements(
        [
            ((v == fx.Int32(0)) & (flip != fx.Int32(0))).select(fx.Int32(1), v)
            for v in out
        ],
        fx.Int32,
    )


@traced
def front_tile(lds, xq_ptr, ctrl_ptr, m_rows, f, s, lane):
    """Columns of critical tile f. The last of the three waves adds the partial sums and publishes the tile."""
    r8, up = _pack_off(lane)
    _, base = _split(s)
    base = lds + base
    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    acc = fx.make_rmem_tensor(8, fx.Float32)
    acc.store(Vec.filled(8, 0.0, fx.Float32))

    def load(b, segs: int, j):
        a = b + r8 * fx.Int32(segs * SEG) + up
        w = a + fx.Int32(ROWS * segs * SEG)
        return [
            (_frag(w, j * SEG + i * 64), _frag(a, j * SEG + i * 64))
            for i in range_constexpr(4)
        ]

    def mul(fr):
        for i in range_constexpr(4):
            fx.gemm(mma, acc, fr[i][0], fr[i][1], acc)

    if s == fx.Int32(0):
        tdm_ops.tensor_wait(_left(6))
        mul(load(base, 1, 0))
    b = base + (s == fx.Int32(0)).select(fx.Int32(16 * SEG), fx.Int32(0))
    for u in range_constexpr(3):
        tdm_ops.tensor_wait(_left(4 - 2 * u))
        fine(20 + u)
        bu = b + fx.Int32(u * UNIT)
        f0 = load(bu, 3, 0)
        f1 = load(bu, 3, 1)
        rocdl.sched_barrier(0)
        mul(f0)
        rocdl.sched_barrier(0)
        f2 = load(bu, 3, 2)
        rocdl.sched_barrier(0)
        mul(f1)
        mul(f2)
        fine(24 + u)
    probe(6)
    pb = lds + fx.Int32(L_PQ)
    _put_partials(pb, s, lane, Vec(acc.load()))
    if lds_add(lds, C_F, lane) == fx.Int32(2):
        tag = lds_wait(lds, C_TAG, fx.Int32(1), ctrl_ptr, lane)
        rs = rsrc(xq_ptr)
        if lane < fx.Int32(8):
            v = _sum_partials(pb, lane, fx.Int32(-1))
            if lane < m_rows:
                col = f * fx.Int32(4) + (f >= fx.Int32(N_Q8)).select(
                    fx.Int32(XQ_IDX - N_Q8 * 4), fx.Int32(0)
                )
                bo.buffer_store(
                    v,
                    rs,
                    (tag & fx.Int32(1)) * fx.Int32(XQ_COPY)
                    + lane * fx.Int32(XQ_ROW)
                    + col,
                    cache_modifier=CPOL_DEV,
                )
            bo.buffer_store(
                tag,
                rs,
                fx.Int32(XQ_TAG) + lane * fx.Int32(256) + f,
                cache_modifier=CPOL_DEV,
            )
        probe(7)


@traced
def bg_tile(
    lds,
    region,
    part,
    counter,
    hidden_ptr,
    w_front_ptr,
    front_out_ptr,
    xq_ptr,
    copy,
    m_rows,
    g,
    s,
    lane,
    *,
    STAMP: int = 1,
    SLOTS: int = 4,
    ACK: bool = False,
):
    """Background tile g (KV 0..71, gate 72..455): wave s streams its K split through its own slots. With ACK all earlier
    stores of the wave are visible when it returns: the wait for them hides behind the first loads."""
    i = fx.Int32
    r8, up = _pack_off(lane)
    k0, _ = _split(s)
    n = (s == i(0)).select(i(10), i(9))
    base = uni(lds + region + s * i(SLOTS * BG_SLOT))
    kb = fx.Int64(uni(k0)) * fx.Int64(2)
    w = (
        fx.Int64(w_front_ptr)
        + fx.Int64(i(COL_KV) + uni(g) * i(8)) * fx.Int64(HIDDEN * 2)
        + kb
    )
    x = fx.Int64(hidden_ptr) + kb

    def issue(kt, slot):
        dst = base + slot * i(BG_SLOT)
        o = fx.Int64(kt) * fx.Int64(512)
        _tdm_x(x + o, dst, ROWS, 256, HIDDEN, m_rows, pad_every=128)
        _tdm_w(w + o, dst + i(ROWS * SEG), 8, 256, HIDDEN, pad_every=128)

    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    acc = fx.make_rmem_tensor(8, fx.Float32)
    acc.store(Vec.filled(8, 0.0, fx.Float32))

    def load(slot):
        a = base + slot * i(BG_SLOT) + r8 * i(SEG) + up
        return [
            (_frag(a + i(ROWS * SEG), q * 64), _frag(a, q * 64))
            for q in range_constexpr(4)
        ]

    def mul(fr):
        for q in range_constexpr(4):
            fx.gemm(mma, acc, fr[q][0], fr[q][1], acc)

    for p in range_constexpr(SLOTS):
        issue(i(p), i(p))
    if const_expr(ACK):
        rocdl.s_wait_storecnt(0)
    kt = i(0)
    slot = i(0)
    while kt < n - i(SLOTS - 1):
        tdm_ops.tensor_wait(_left(2 * (SLOTS - 1)))
        fr = load(slot)
        rocdl.s_wait_dscnt(0)
        if kt + i(SLOTS) < n:
            issue(kt + i(SLOTS), slot)
        mul(fr)
        kt = kt + i(1)
        slot = (slot == i(SLOTS - 1)).select(i(0), slot + i(1))
    tdm_ops.tensor_wait(0)
    while kt < n:
        mul(load(slot))
        kt = kt + i(1)
        slot = (slot == i(SLOTS - 1)).select(i(0), slot + i(1))
    pb = lds + part
    _put_partials(pb, s, lane, Vec(acc.load()))
    if lds_add(lds, counter, lane) == i(2):
        kv = g < i(N_BG_KV)
        rs = rsrc(kv.select(fx.Int64(xq_ptr), fx.Int64(front_out_ptr)))
        if lane < i(8):
            v = _sum_partials(pb, lane, kv.select(i(-1), i(0)))
            if lane < m_rows:
                off = (
                    kv.select(copy + lane * i(XQ_ROW), lane * i(FRONT_N // 2))
                    + i(COL_KV // 2)
                    + g * i(4)
                )
                bo.buffer_store(v, rs, off, cache_modifier=CPOL_DEV)
        probe(STAMP)


# ---------------------------------------------------------------------------
# W_MID
# ---------------------------------------------------------------------------
def has_mid(bid):
    return (bid < fx.Int32(N_IDXQ)) | (bid >= fx.Int32(B_QB))


@traced
def mid_load(lds, w_mid_ptr, bid, u, dst):
    """512 K of the workgroup's W_MID columns: 48 of q_b or 32 of the index Q."""
    k = fx.Int64(uni(u)) * fx.Int64(1024)
    b = uni(bid)
    dst = uni(lds + dst)
    if b >= fx.Int32(B_QB):
        _tdm(
            fx.Int64(w_mid_ptr)
            + fx.Int64(b - fx.Int32(B_QB)) * fx.Int64(48 * LQ * 2)
            + k,
            dst,
            48,
            512,
            LQ,
            None,
            pad_every=512,
        )
    else:
        _tdm(
            fx.Int64(w_mid_ptr)
            + fx.Int64(b + fx.Int32(144)) * fx.Int64(32 * LQ * 2)
            + k,
            dst,
            32,
            512,
            LQ,
            None,
            pad_every=512,
        )


@traced
def mid_weights(lds, w_mid_ptr, ctrl_ptr, bid, u, lane):
    """Wave 3 + u loads unit u: unit 0 (and 1 of the index Q) behind the front loads, the others once the tile is consumed."""
    i = fx.Int32
    qb = bid >= i(B_QB)
    if (u == i(2)) | (qb & (u == i(1))) | fx.Boolean(bool(MID_AFTER)):
        lds_wait(lds, C_F, i(3), ctrl_ptr, lane)
    else:
        if const_expr(MID_LAG > 0):
            if bid < i(N_FRONT):
                rocdl.s_sleep(MID_LAG)
    mid_load(lds, w_mid_ptr, bid, u, _mid_base(qb, u))


def _mid_base(qb, u):
    """LDS base of weight unit u."""
    i = fx.Int32
    late = i(L_MU12) + (u - i(1)) * i(MID_U48)
    b1 = qb.select(late, i(L_MU0 + MID_U32))
    return (u == i(0)).select(i(L_MU0), (u == i(1)).select(b1, late))


@traced
def wait_q(lds, xq_ptr, ctrl_ptr, bid, tag, lane):
    """One wave: watch the tags of the 192 Q tiles with three overlapping loads."""
    i = fx.Int32
    rs = rsrc(xq_ptr)
    off = i(XQ_TAG) + (bid & i(7)) * i(256) + lane * i(8)

    def ld():
        return [
            Vec(
                bo.buffer_load(
                    rs,
                    off + i(4 * h),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            for h in range_constexpr(2)
        ]

    def missing(v):
        m = (v[0][0] != tag) | (v[0][1] != tag) | (v[0][2] != tag) | (v[0][3] != tag)
        m = (
            m
            | (v[1][0] != tag)
            | (v[1][1] != tag)
            | (v[1][2] != tag)
            | (v[1][3] != tag)
        )
        m = m & (lane < i(N_Q8 // 8))
        return i(rocdl.ballot(T.i32, m.ir_value())) != i(0)

    a = ld()
    rocdl.s_sleep(4)
    b = ld()
    rocdl.s_sleep(4)
    c = ld()
    t0 = now64()
    n = i(0)
    open_ = i(1)
    while open_ != i(0):
        if missing(a):
            a = ld()
            if missing(b):
                b = ld()
                if missing(c):
                    c = ld()
                else:
                    open_ = i(0)
            else:
                open_ = i(0)
        else:
            open_ = i(0)
        n = n + i(1)
        if (n & i(255)) == i(0):
            bad = _gload_agent(ctrl_ptr + fx.Int64(CTRL_HEALTH * 4)) != i(0)
            late = (now64() - t0) > fx.Int64(WAIT_TICKS)
            if late & (open_ != i(0)):
                _gstore_agent(ctrl_ptr + fx.Int64(CTRL_HEALTH * 4), i(1))
            open_ = (bad | late).select(i(0), open_)
    # Q goes into the LDS of the front tile. A Q tile is consumed once its own tag is seen, an index tile has no tag here.
    if (bid >= i(N_Q8)) & (bid < i(N_FRONT)):
        lds_wait(lds, C_F, i(3), ctrl_ptr, lane)
    lds_add(lds, C_SEEN, lane)


@traced
def mid_stage(
    lds,
    xq_ptr,
    q_nope_ptr,
    q_pe_ptr,
    q_payload_ptr,
    q_scales_ptr,
    ctrl_ptr,
    eps_q,
    m_rows,
    bid,
    wave,
    lane,
):
    """All eight waves: wave w normalizes row w of Q into LDS, then multiplies its share of W_MID."""
    i = fx.Int32
    lds_wait(lds, C_SEEN, i(1), ctrl_ptr, lane)
    lds_wait(lds, C_NW, i(1), ctrl_ptr, lane)
    tag = lds_wait(lds, C_TAG, i(1), ctrl_ptr, lane)
    probe(8)
    if wave < m_rows:
        rs = rsrc(xq_ptr)
        base = (tag & i(1)) * i(XQ_COPY) + wave * i(XQ_ROW) + lane * i(4)
        raw = poll_xq(
            rs,
            [base + i(w * 128) for w in range_constexpr(6)],
            [fx.Boolean(True)] * 6,
            ctrl_ptr,
            FIRST_CACHED=True,
        )
        probe(4)
        vals = []
        ws = []
        for w in range_constexpr(6):
            v = []
            sq = fx.Float32(0.0)
            for j in range_constexpr(4):
                a = bf_lo(raw[w][j])
                b = bf_hi(raw[w][j])
                v.append(a)
                v.append(b)
                sq = sq + a * a + b * b
            vals.append(v)
            ws.append(wave_sum_f32(sq))
        q_ss = ws[0]
        for w in range_constexpr(1, 6):
            q_ss = q_ss + ws[w]
        rq = hw_rsq(q_ss * fx.Float32(1.0 / LQ) + eps_q)
        for w in range_constexpr(6):
            nw4 = lds_ld_v4i32(lds + i(L_NW), (i(w * 32) + lane) * i(16))
            out = []
            for j in range_constexpr(4):
                o0 = vals[w][2 * j] * rq * bf_lo(nw4[j])
                o1 = vals[w][2 * j + 1] * rq * bf_hi(nw4[j])
                out.append(bf16_pair_i32(o0, o1))
            lds_st_v4i32(
                lds + i(L_MA + w * ROWS * MSEG),
                wave * i(MSEG) + lane * i(16),
                Vec.from_elements(out, fx.Int32),
            )
    tdm_ops.tensor_wait(0)
    raw_barrier()
    probe(3)

    lane16 = lane % i(16)
    half = lane // i(16)
    qb = bid >= i(B_QB)
    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))

    def new_acc():
        t = fx.make_rmem_tensor(8, fx.Float32)
        t.store(Vec.filled(8, 0.0, fx.Float32))
        return t

    def put(v, off):
        lds_st_v4i32(
            lds + i(L_MR),
            off,
            Vec.from_elements([v[j] for j in range_constexpr(4)], fx.Float32).bitcast(
                fx.Int32
            ),
        )
        lds_st_v4i32(
            lds + i(L_MR),
            off + i(16),
            Vec.from_elements(
                [v[4 + j] for j in range_constexpr(4)], fx.Float32
            ).bitcast(fx.Int32),
        )

    def get(off):
        a = lds_ld_v4i32(lds + i(L_MR), off).bitcast(fx.Float32)
        b = lds_ld_v4i32(lds + i(L_MR), off + i(16)).bitcast(fx.Float32)
        return [fx.Float32(a[j]) for j in range_constexpr(4)] + [
            fx.Float32(b[j]) for j in range_constexpr(4)
        ]

    def run(steps, ahead: int):
        """steps: (load function, multiply function) pairs, `ahead` loads run in front of the products."""
        fr = []
        for t in range_constexpr(len(steps)):
            fr.append(steps[t][0]())
            rocdl.sched_barrier(0)
            if const_expr(t >= ahead):
                steps[t - ahead][1](fr[t - ahead])
                rocdl.sched_barrier(0)
        for t in range_constexpr(max(0, len(steps) - ahead), len(steps)):
            steps[t][1](fr[t])

    if qb:
        # q_b: 8 partial sums per element, wave w has step w of every segment, 48 columns.
        k_off = wave * i(64) + half * i(16)
        a_l = lds + i(L_MA) + lane16 * i(MSEG) + k_off
        u_b = [
            lds + i(x) + lane16 * i(MPITCH) + k_off
            for x in (L_MU0, L_MU12, L_MU12 + MID_U48)
        ]
        acc = [new_acc() for _ in range_constexpr(3)]

        def ld_qb(t):
            return lambda: (
                _frag(a_l, t * ROWS * MSEG),
                [
                    _frag(u_b[t // 2], ni * 16 * MPITCH + (t % 2) * 512)
                    for ni in range_constexpr(3)
                ],
            )

        def mul_qb(fr):
            for ni in range_constexpr(3):
                fx.gemm(mma, acc[ni], fr[1][ni], fr[0], acc[ni])

        run([(ld_qb(t), mul_qb) for t in range_constexpr(6)], 3)
        if lane16 < i(ROWS):
            for ni in range_constexpr(3):
                put(
                    Vec(acc[ni].load()),
                    (wave * i(ROWS * 48) + lane16 * i(48) + i(ni * 16) + half * i(8))
                    * i(4),
                )
        raw_barrier()
        if wave < i(2):
            cid = wave * i(32) + lane
            rg = cid // i(6)
            c = (cid % i(6)) * i(8)
            if rg < m_rows:
                s = [fx.Float32(0.0)] * 8
                for wk in range_constexpr(8):
                    p = get((i(wk * ROWS * 48) + rg * i(48) + c) * i(4))
                    for e in range_constexpr(8):
                        s[e] = s[e] + p[e]
                gcol = (bid - i(B_QB)) * i(48) + c
                h = gcol // i(Q_DIM)
                d = gcol % i(Q_DIM)
                pk = Vec.from_elements(
                    [bf16_pair_i32(s[2 * j], s[2 * j + 1]) for j in range_constexpr(4)],
                    fx.Int32,
                )
                if d < i(QK_NOPE):
                    bo.buffer_store(
                        pk,
                        rsrc(q_nope_ptr),
                        ((rg * i(N_HEADS) + h) * i(QK_NOPE) + d) // i(2),
                        cache_modifier=CPOL_DEV,
                    )
                else:
                    bo.buffer_store(
                        pk,
                        rsrc(q_pe_ptr),
                        ((rg * i(N_HEADS) + h) * i(QK_ROPE) + (d - i(QK_NOPE))) // i(2),
                        cache_modifier=CPOL_DEV,
                    )
    else:
        # index Q: 4 partial sums per element (waves 2k and 2k + 1 have half k of ... of every segment), 16 columns per wave.
        k_off = (wave // i(2)) * i(128) + half * i(16)
        a_l = lds + i(L_MA) + lane16 * i(MSEG) + k_off
        u_b = [
            lds + i(x) + (lane16 + (wave % i(2)) * i(16)) * i(MPITCH) + k_off
            for x in (L_MU0, L_MU0 + MID_U32, L_MU12 + MID_U48)
        ]
        a0 = new_acc()

        def ld_ix(t):
            return lambda: [
                (
                    _frag(u_b[t // 2], (t % 2) * 512 + j * 64),
                    _frag(a_l, t * ROWS * MSEG + j * 64),
                )
                for j in range_constexpr(2)
            ]

        def mul_ix(fr):
            for j in range_constexpr(2):
                fx.gemm(mma, a0, fr[j][0], fr[j][1], a0)

        run([(ld_ix(t), mul_ix) for t in range_constexpr(6)], 3)
        if lane16 < i(ROWS):
            put(
                Vec(a0.load()),
                (
                    (wave // i(2)) * i(ROWS * 32)
                    + lane16 * i(32)
                    + (wave % i(2)) * i(16)
                    + half * i(8)
                )
                * i(4),
            )
        raw_barrier()
        if (wave == i(0)) & (lane16 < m_rows):
            head = bid // i(4)
            grp = bid % i(4)
            s0 = [fx.Float32(0.0)] * 8
            s1 = [fx.Float32(0.0)] * 8
            for wk in range_constexpr(4):
                b0 = (i(wk * ROWS * 32) + lane16 * i(32) + half * i(8)) * i(4)
                p = get(b0)
                q = get(b0 + i(64))
                for e in range_constexpr(8):
                    s0[e] = s0[e] + p[e]
                    s1[e] = s1[e] + q[e]
            am = fx.Float32(0.0)
            for e in range_constexpr(8):
                s0[e] = fx.Float32(s0[e].to(fx.BFloat16))
                s1[e] = fx.Float32(s1[e].to(fx.BFloat16))
                am = am.maximumf(fmath.absf(s0[e])).maximumf(fmath.absf(s1[e]))
            am = am.maximumf(xor16_f32(am))
            exp, inv_sc = mxfp4_scale_from_amax(am)
            dw0 = i(0)
            dw1 = i(0)
            for j in range_constexpr(4):
                dw0 = dw0 | (
                    quant_mxfp4_pair_e2m1(s0[2 * j], s0[2 * j + 1], inv_sc) << i(8 * j)
                )
                dw1 = dw1 | (
                    quant_mxfp4_pair_e2m1(s1[2 * j], s1[2 * j + 1], inv_sc) << i(8 * j)
                )
            p_dw = (lane16 * i(IDX_H) + head) * i(16) + grp * i(4)
            bo.buffer_store(
                dw0, rsrc(q_payload_ptr), p_dw + half, cache_modifier=CPOL_DEV
            )
            bo.buffer_store(
                dw1, rsrc(q_payload_ptr), p_dw + i(2) + half, cache_modifier=CPOL_DEV
            )
            if half == i(0):
                bo.buffer_store(
                    fx.Int8(exp),
                    rsrc(q_scales_ptr),
                    (lane16 * i(IDX_H) + head) * i(4) + grp,
                    cache_modifier=CPOL_DEV,
                )
    probe(5)


# ---------------------------------------------------------------------------
# Wave 7
# ---------------------------------------------------------------------------
@traced
def clear_flags(lds, bid, lane):
    if lane < fx.Int32(16):
        # Workgroups without a critical tile have nothing to wait for.
        v = ((lane == fx.Int32(0)) & (bid >= fx.Int32(N_FRONT))).select(
            fx.Int32(3), fx.Int32(0)
        )
        lds_st_i32(lds, fx.Int32(L_FLAG) + lane * fx.Int32(4), v)


@traced
def helper_wave(lds, ctrl_ptr, xq_ptr, q_nw_ptr, bid, lane):
    """Launch tag (start counter), Q norm weights, and clearing the copy that the previous launch used."""
    i = fx.Int32
    nw = [
        Vec(
            bo.buffer_load(
                rsrc(q_nw_ptr), (i(c * 32) + lane) * i(4), vec_width=4, dtype=T.i32
            )
        )
        for c in range_constexpr(6)
    ]
    prev = i(0)
    if lane == i(0):
        prev = i(
            fx.atomic_add(
                gptr_i32(ctrl_ptr + fx.Int64(W_START * 4)), i(1), syncscope="agent"
            )
        )
    tag = ((uni(prev) >> i(8)) & i(0xFFFFFF)) + i(1)
    if lane == i(0):
        lds_st_i32(lds, i(C_TAG), tag)
    for c in range_constexpr(6):
        lds_st_v4i32(lds + i(L_NW), (i(c * 32) + lane) * i(16), nw[c])
    lds_add(lds, C_NW, lane)
    o = bid * i(128) + lane * i(4)
    if o < i(XQ_COPY):
        bo.buffer_store(
            Vec.filled(4, 0, fx.Int32),
            rsrc(xq_ptr),
            (i(1) - (tag & i(1))) * i(XQ_COPY) + o,
            cache_modifier=CPOL_DEV,
        )
    return tag


# ---------------------------------------------------------------------------
# Records of the new tokens
# ---------------------------------------------------------------------------
@traced
def clear_row(idx_tab_ptr, t, lane):
    """Selection state of row t for L1b."""
    if lane < fx.Int32(TAB_STRIDE):
        bo.buffer_store(
            fx.Int32(0),
            rsrc(idx_tab_ptr),
            t * fx.Int32(TAB_STRIDE) + fx.Int32(TAB_THRESH) + lane,
            cache_modifier=CPOL_DEV,
        )


@traced
def kv_record(
    xq_ptr,
    copy,
    ctrl_ptr,
    kv_nw_ptr,
    mla_cache_ptr,
    mla_slots_ptr,
    idx_tab_ptr,
    stride_mla_blk,
    eps_kv,
    t,
    lane,
    *,
    MLA_BLOCK_SIZE: int,
    CLEAR: bool = True,
):
    """KV RMS norm and fp8_k3_mla_640 record of one row, in one wave."""
    i = fx.Int32
    if const_expr(CLEAR):
        clear_row(idx_tab_ptr, t, lane)
    base = copy + t * i(XQ_ROW) + i(LQ // 2) + lane * i(4)
    kw = [
        Vec(
            bo.buffer_load(
                rsrc(kv_nw_ptr), (i(h * 32) + lane) * i(4), vec_width=4, dtype=T.i32
            )
        )
        for h in range_constexpr(2)
    ]
    sl_v2 = Vec(bo.buffer_load(rsrc(mla_slots_ptr), t * i(2), vec_width=2, dtype=T.i32))
    low = lane < i(8)
    raw = poll_xq(
        rsrc(xq_ptr),
        [base, base + i(128), low.select(base + i(256), base)],
        [fx.Boolean(True)] * 3,
        ctrl_ptr,
    )
    probe(128)
    vals = []
    ss = []
    for h in range_constexpr(2):
        nv = []
        sq = fx.Float32(0.0)
        for j in range_constexpr(4):
            a = bf_lo(raw[h][j])
            b = bf_hi(raw[h][j])
            nv.append(a)
            nv.append(b)
            sq = sq + a * a + b * b
        vals.append(nv)
        ss.append(wave_sum_f32(sq))
    kv_ss = ss[0] + ss[1]
    mla_slot = (fx.Int64(sl_v2[1]) << fx.Int64(32)) | (
        fx.Int64(sl_v2[0]) & fx.Int64(0xFFFFFFFF)
    )
    if mla_slot >= fx.Int64(0):
        rkv = hw_rsq(kv_ss * fx.Float32(1.0 / KV_LORA) + eps_kv)
        blk, off_in_blk = divmod_block_size(fx.Int32(mla_slot), MLA_BLOCK_SIZE)
        rec_rs = rsrc(
            fx.Int64(mla_cache_ptr)
            + fx.Int64(blk) * fx.Int64(stride_mla_blk)
            + fx.Int64(off_in_blk) * fx.Int64(640)
        )
        ex = []
        for h in range_constexpr(2):
            kn = []
            am = fx.Float32(0.0)
            for j in range_constexpr(4):
                x0 = fx.Float32(
                    (vals[h][2 * j] * rkv * bf_lo(kw[h][j])).to(fx.BFloat16)
                )
                x1 = fx.Float32(
                    (vals[h][2 * j + 1] * rkv * bf_hi(kw[h][j])).to(fx.BFloat16)
                )
                kn.append(x0)
                kn.append(x1)
                am = am.maximumf(fmath.absf(x0)).maximumf(fmath.absf(x1))
            for off in (4, 2, 1):
                am = am.maximumf(am.shuffle_xor(off, WAVE))
            eb, inv_sc = mxfp8_scale_from_amax(am)
            p2 = Vec(
                rocdl.cvt_scalef32_pk8_fp8_f32(
                    T.vec(2, T.i32),
                    (
                        Vec.from_elements(kn, fx.Float32)
                        * Vec.filled(8, inv_sc, fx.Float32)
                    ).ir_value(),
                    fx.Float32(1.0).ir_value(),
                )
            )
            bo.buffer_store(
                p2, rec_rs, (i(h * 32) + lane) * i(2), cache_modifier=CPOL_DEV
            )
            for q in range_constexpr(4):
                ex.append(
                    fx.Int32(
                        rocdl.readlane(T.i32, eb.ir_value(), fx.Int32(8 * q).ir_value())
                    )
                )
        pev = []
        pe_am = fx.Float32(0.0)
        for j in range_constexpr(4):
            p0 = bf_lo(raw[2][j])
            p1 = bf_hi(raw[2][j])
            pev.append(p0)
            pev.append(p1)
            pe_am = pe_am.maximumf(fmath.absf(p0)).maximumf(fmath.absf(p1))
        for off in (4, 2, 1):
            pe_am = pe_am.maximumf(pe_am.shuffle_xor(off, WAVE))
        pe_eb, pe_inv = mxfp8_scale_from_amax(pe_am)
        pe_p2 = Vec(
            rocdl.cvt_scalef32_pk8_fp8_f32(
                T.vec(2, T.i32),
                (
                    Vec.from_elements(pev, fx.Float32)
                    * Vec.filled(8, pe_inv, fx.Float32)
                ).ir_value(),
                fx.Float32(1.0).ir_value(),
            )
        )
        ep = fx.Int32(rocdl.readlane(T.i32, pe_eb.ir_value(), fx.Int32(0).ir_value()))
        if low:
            bo.buffer_store(
                pe_p2, rec_rs, i(128) + lane * i(2), cache_modifier=CPOL_DEV
            )
        tail = i(0)
        for q in range_constexpr(4):
            e0, e1 = ex[2 * q], ex[2 * q + 1]
            tail = (lane == i(q)).select(
                e0 | (e0 << i(8)) | (e1 << i(16)) | (e1 << i(24)), tail
            )
        tail = (lane == i(4)).select(ep | (ep << i(8)), tail)
        if lane < i(16):
            bo.buffer_store(tail, rec_rs, i(144) + lane, cache_modifier=CPOL_DEV)


@traced
def idx_k_record(
    xq_ptr,
    copy,
    ctrl_ptr,
    k_norm_w_ptr,
    k_norm_b_ptr,
    idx_cache_ptr,
    idx_slots_ptr,
    stride_idx_blk,
    eps_idx,
    t,
    lane,
    *,
    IDX_SLOT_WORDS: int,
):
    """Indexer K LayerNorm and MXFP4 record of one row."""
    i = fx.Int32
    idx_slot = i(
        bo.buffer_load(
            rsrc(idx_slots_ptr), t * i(IDX_SLOT_WORDS), vec_width=1, dtype=T.i32
        )
    )
    nw4 = Vec(bo.buffer_load(rsrc(k_norm_w_ptr), lane * i(4), vec_width=4, dtype=T.f32))
    nb4 = Vec(bo.buffer_load(rsrc(k_norm_b_ptr), lane * i(4), vec_width=4, dtype=T.f32))
    # Lanes 2n and 2n + 1 share four dwords: lane l reads columns 4 l .. 4 l + 3.
    k4 = poll_xq(
        rsrc(xq_ptr),
        [copy + t * i(XQ_ROW) + i(XQ_IDX) + (lane & i(-2)) * i(2)],
        [fx.Boolean(True)],
        ctrl_ptr,
    )[0]
    odd = (lane & i(1)) != i(0)
    d0 = odd.select(k4[2], k4[0])
    d1 = odd.select(k4[3], k4[1])
    if idx_slot >= i(0):
        kv = [bf_lo(d0), bf_hi(d0), bf_lo(d1), bf_hi(d1)]
        lsum = kv[0] + kv[1] + kv[2] + kv[3]
        mean = wave_sum_f32(lsum) * fx.Float32(1.0 / 128.0)
        ds = [kv[j] - mean for j in range_constexpr(4)]
        var = wave_sum_f32(
            ds[0] * ds[0] + ds[1] * ds[1] + ds[2] * ds[2] + ds[3] * ds[3]
        ) * fx.Float32(1.0 / 128.0)
        rstd = hw_rsq(var + eps_idx)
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
        b01 = quant_mxfp4_pair_e2m1(yv[0], yv[1], inv_sc) | (
            quant_mxfp4_pair_e2m1(yv[2], yv[3], inv_sc) << i(8)
        )
        dw = b01 | (b01.shuffle_xor(1, WAVE) << i(16))
        page = idx_slot // i(IDX_PAGE)
        poff = idx_slot % i(IDX_PAGE)
        pg_rs = rsrc(
            fx.Int64(idx_cache_ptr) + fx.Int64(page) * fx.Int64(stride_idx_blk)
        )
        if (lane & i(1)) == i(0):
            bo.buffer_store(
                dw, pg_rs, poff * i(16) + (lane >> i(1)), cache_modifier=CPOL_DEV
            )
        s = [
            fx.Int32(rocdl.readlane(T.i32, exp.ir_value(), fx.Int32(8 * q).ir_value()))
            for q in range_constexpr(4)
        ]
        if lane == i(0):
            bo.buffer_store(
                s[0] | (s[1] << i(8)) | (s[2] << i(16)) | (s[3] << i(24)),
                pg_rs,
                i(1024) + poff,
                cache_modifier=CPOL_DEV,
            )


@traced
def idx_v_record(
    xq_ptr, copy, ctrl_ptr, weights_ptr, weight_scale, softmax_scale, t, lane
):
    """Indexer V weights of one row."""
    i = fx.Int32
    k4 = poll_xq(
        rsrc(xq_ptr),
        [copy + t * i(XQ_ROW) + i(XQ_IDX + 64) + (lane >> i(3)) * i(4)],
        [fx.Boolean(True)],
        ctrl_ptr,
    )[0]
    w = (lane >> i(1)) & i(3)
    dw = (w == i(0)).select(
        k4[0], (w == i(1)).select(k4[1], (w == i(2)).select(k4[2], k4[3]))
    )
    vf = ((lane & i(1)) == i(0)).select(bf_lo(dw), bf_hi(dw))
    v_bf = fx.Float32((vf * weight_scale).to(fx.BFloat16))
    bo.buffer_store(
        v_bf * softmax_scale,
        rsrc(weights_ptr),
        t * i(IDX_H) + lane,
        cache_modifier=CPOL_DEV,
    )


def early_kv(bid):
    """KV tile of waves 0..2: 0..43 on the workgroups without a critical tile, 44..71 on those without a W_MID tile, or -1."""
    i = fx.Int32
    t = (bid >= i(N_FRONT)).select(bid - i(N_FRONT), i(-1))
    return ((bid >= i(N_IDXQ)) & (bid < i(N_IDXQ + N_BG_KV - (256 - N_FRONT)))).select(
        bid + i(256 - N_FRONT - N_IDXQ), t
    )


def gate_tile(bid, group):
    """Gate tile of wave group 0 or 1 behind W_MID, or -1."""
    i = fx.Int32
    m = (bid < i(N_IDXQ)).select(bid, bid - i(B_QB - N_IDXQ))
    g = i(N_BG_KV) + group * i(256 - B_QB + N_IDXQ) + m
    return (has_mid(bid) & (g < i(N_BG))).select(g, i(-1))


# ---------------------------------------------------------------------------
# Background tiles inside L1b
# ---------------------------------------------------------------------------
PAIR_SLOT = (ROWS + 16) * SEG  # 8 rows of x, 16 weight columns
L1B_PART = 3 * L1B_SLOTS * PAIR_SLOT
L1B_CNT = 160000  # not used by pass 1, so it can be cleared before its last LDS access
assert (
    L1B_PART + 2 * 1536 <= L1B_CNT
    and N_BG % 2 == 0
    and N_BG_KV % 2 == 0
    and N_BG // 2 <= 512 - L1B_FIRST - ROWS
    and N_BG - N_BG_KV == 2 * (256 - GATE_FIRST)
)


@traced
def bg_pair(
    lds, hidden_ptr, w_front_ptr, front_out_ptr, xq_ptr, copy, m_rows, g, s, lane
):
    """Background tiles g and g + 1 (both KV or both gate): as `bg_tile`, wave s streams its K split once for both."""
    i = fx.Int32
    r8, up = _pack_off(lane)
    k0, _ = _split(s)
    n = (s == i(0)).select(i(10), i(9))
    base = uni(lds + s * i(L1B_SLOTS * PAIR_SLOT))
    kb = fx.Int64(uni(k0)) * fx.Int64(2)
    w = (
        fx.Int64(w_front_ptr)
        + fx.Int64(i(COL_KV) + uni(g) * i(8)) * fx.Int64(HIDDEN * 2)
        + kb
    )
    x = fx.Int64(hidden_ptr) + kb

    def issue(kt, slot):
        dst = base + slot * i(PAIR_SLOT)
        o = fx.Int64(kt) * fx.Int64(512)
        _tdm_x(x + o, dst, ROWS, 256, HIDDEN, m_rows, pad_every=128)
        _tdm_w(w + o, dst + i(ROWS * SEG), 16, 256, HIDDEN, pad_every=128)

    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    acc = [fx.make_rmem_tensor(8, fx.Float32) for _ in range(2)]
    for a in acc:
        a.store(Vec.filled(8, 0.0, fx.Float32))

    def load(slot):
        a = base + slot * i(PAIR_SLOT) + r8 * i(SEG) + up
        return [
            [_frag(a + i(k * 8 * SEG), q * 64) for k in range_constexpr(3)]
            for q in range_constexpr(4)
        ]

    def mul(fr):
        for q in range_constexpr(4):
            for k in range_constexpr(2):
                fx.gemm(mma, acc[k], fr[q][1 + k], fr[q][0], acc[k])

    for p in range_constexpr(L1B_SLOTS):
        issue(i(p), i(p))
    # The wave's earlier stores (W_UK) are visible from here on: the wait hides behind the first loads. The other waves join here too.
    rocdl.s_wait_storecnt(0)
    raw_barrier()
    kt = i(0)
    slot = i(0)
    while kt < n - i(L1B_SLOTS - 1):
        tdm_ops.tensor_wait(_left(2 * (L1B_SLOTS - 1)))
        fr = load(slot)
        rocdl.s_wait_dscnt(0)
        if kt + i(L1B_SLOTS) < n:
            issue(kt + i(L1B_SLOTS), slot)
        mul(fr)
        kt = kt + i(1)
        slot = (slot == i(L1B_SLOTS - 1)).select(i(0), slot + i(1))
    tdm_ops.tensor_wait(0)
    while kt < n:
        mul(load(slot))
        kt = kt + i(1)
        slot = (slot == i(L1B_SLOTS - 1)).select(i(0), slot + i(1))
    for k in range_constexpr(2):
        _put_partials(lds + i(L1B_PART + k * 1536), s, lane, Vec(acc[k].load()))
    if lds_add(lds, i(L1B_CNT), lane) == i(2):
        kv = g < i(N_BG_KV)
        rs = rsrc(kv.select(fx.Int64(xq_ptr), fx.Int64(front_out_ptr)))
        if lane < i(8):
            v = [
                _sum_partials(
                    lds + i(L1B_PART + k * 1536), lane, kv.select(i(-1), i(0))
                )
                for k in range_constexpr(2)
            ]
            if lane < m_rows:
                off = (
                    kv.select(copy + lane * i(XQ_ROW), lane * i(FRONT_N // 2))
                    + i(COL_KV // 2)
                    + g * i(4)
                )
                for k in range_constexpr(2):
                    bo.buffer_store(v[k], rs, off + i(k * 4), cache_modifier=CPOL_DEV)
        probe(3)


@traced
def l1b_background(
    lds,
    hidden_ptr,
    w_front_ptr,
    front_out_ptr,
    xq_ptr,
    ctrl_l1a_ptr,
    ctrl_ptr,
    kv_nw_ptr,
    mla_cache_ptr,
    mla_slots_ptr,
    idx_tab_ptr,
    stride_mla_blk,
    eps_kv,
    m_rows,
    bid,
    wave,
    lane,
    *,
    GRID: int,
    MLA_BLOCK_SIZE: int,
    mail_ptr=None,
):
    """KV and gate columns of W_FRONT on workgroups L1B_FIRST..GRID-1, which sweep no pages. With `mail_ptr` each of the
    GRID - L1B_FIRST - M workgroups that own a tile arrives at MAIL_QKV once its W_UK and KV record stores are visible, and
    at MAIL_COL once all its columns are."""
    send = mail_ptr is not None
    i = fx.Int32
    # L1a's start counter is complete: its launch number picks the hand-off copy that this step uses.
    tag = uni(
        bo.buffer_load(rsrc(ctrl_l1a_ptr), i(W_START), vec_width=1, dtype=T.i32)
    ) >> i(8)
    copy = (tag & i(1)) * i(XQ_COPY)
    t = i(GRID - 1) - bid
    if const_expr(KV_PF):
        if t < m_rows:
            prefetch_code_range("kvrec", wave)
    if (wave == i(4)) & (t < m_rows) & fx.Boolean(not NO_BG):
        if const_expr(KV_PF):
            code_label("kvrec_beg")
        kv_record(
            xq_ptr,
            copy,
            ctrl_ptr,
            kv_nw_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            idx_tab_ptr,
            stride_mla_blk,
            eps_kv,
            t,
            lane,
            MLA_BLOCK_SIZE=MLA_BLOCK_SIZE,
            CLEAR=False,
        )
        probe(30)
        if const_expr(KV_PF):
            code_label("kvrec_end")
    if const_expr(send):
        if wave >= i(3):
            rocdl.s_wait_storecnt(0)
    # Workgroup L1B_FIRST + row shares its compute unit with the owner of the row: no tiles and no arrival. The others
    # all arrive at both counters, also the last ones, for which no pair of tiles is left.
    p = bid - i(L1B_FIRST) - m_rows
    if const_expr(BG_SKIP):
        q = bid - i(L1B_FIRST)
        p = (q < i(BG_SKIP)).select(
            q, (q < i(BG_SKIP) + m_rows).select(i(-1), q - m_rows)
        )
    live = p >= i(0)
    late = send and bool(GATE_LATE)
    if (
        live
        & (p < i((N_BG_KV if late else N_BG) // 2))
        & (wave < i(3))
        & fx.Boolean(not NO_BG)
    ):
        bg_pair(
            lds,
            hidden_ptr,
            w_front_ptr,
            front_out_ptr,
            xq_ptr,
            copy,
            m_rows,
            p * i(2),
            uni(wave),
            lane,
        )
    else:
        # KV record and W_UK stores of the whole workgroup are visible behind this barrier, the tiles may still run.
        rocdl.s_wait_storecnt(0)
        raw_barrier()
        if const_expr(send):
            if const_expr(pairs.QKV_COPIES):
                pairs.arrive_qkv(mail_ptr, live & (wave == i(3)), lane)
            else:
                pairs.arrive(
                    mail_ptr, pairs.MAIL_QKV, live & (wave == i(3)) & (lane == i(0))
                )
            if t < m_rows:
                probe(129)
    if const_expr(send):
        rocdl.s_wait_storecnt(0)
    raw_barrier()
    if const_expr(send and not late):
        pairs.arrive(mail_ptr, pairs.MAIL_COL, live & (wave == i(3)) & (lane == i(0)))


@traced
def l1b_gates(
    lds,
    hidden_ptr,
    w_front_ptr,
    front_out_ptr,
    xq_ptr,
    m_rows,
    bid,
    wave,
    lane,
    mail_ptr,
):
    """GATE_LATE: one pair of gate tiles on each of the workgroups GATE_FIRST..255, behind their pages. All of them arrive at MAIL_COL."""
    i = fx.Int32
    raw_barrier()  # the other waves are done with the pages: their banks reach up to 160512, over the counter
    if (wave == i(3)) & (lane == i(0)):
        lds_st_i32(
            lds, i(L1B_CNT), i(0)
        )  # first use behind the barrier inside `bg_pair`
    if wave < i(3):
        bg_pair(
            lds,
            hidden_ptr,
            w_front_ptr,
            front_out_ptr,
            xq_ptr,
            i(0),
            m_rows,
            i(N_BG_KV) + (bid - i(GATE_FIRST)) * i(2),
            uni(wave),
            lane,
        )
    else:
        raw_barrier()
    rocdl.s_wait_storecnt(0)
    raw_barrier()
    pairs.arrive(mail_ptr, pairs.MAIL_COL, (wave == i(3)) & (lane == i(0)))
