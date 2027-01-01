# SPDX-License-Identifier: MIT
"""Top-k of L1b without a grid barrier (M <= 16).

L1a runs before L1b and zeroes a mailbox (`clear_mail`): the candidate pairs, one histogram and one total per row, the
row thresholds and the verdict words. In L1b
- the sampler publishes {threshold, upper bound} of its row, both ends of a linear scale of `H_BINS` bins;
- a wave that is done with its pages of a row adds its candidate count and one arrival to the row's total in one atomic,
  stores its pairs (sort key, token + 1 | bin << ID_BITS) behind the returned offset;
- the row's owner waits for all arrivals and then for the pairs (a place holds zeros until its pair is there). It keeps them
  in registers, counts their bins in LDS, finds the bin of the K-th key and compares each pair once (`select_row`);
- it publishes a verdict: 1, it finishes the row alone, or 2, every workgroup has to join the refinement.

Nothing here depends on how the pairs were scored: a kernel that has a threshold, an upper bound and one arrival per
producer can use `Producer`-side `bin_of` / `mail_add` and `select_row` with its own buffers."""

from __future__ import annotations

from flydsl._mlir.dialects import arith
from flydsl.expr import math as fmath

from .common import (
    BLOCKS,
    CPOL_DEV,
    CTRL_HEALTH,
    CTRL_L2_TAG,
    CTRL_ROW_COPY,
    T,
    THREADS,
    WAIT_TICKS,
    Vec,
    _gload_agent,
    _gstore_agent,
    bo,
    code_label,
    const_expr,
    fx,
    gptr_i32,
    lds_atomic_add_i32,
    lds_ld_i32,
    lds_ld_v2i32,
    lds_ld_v4i32,
    lds_st_i32,
    lds_st_v2i32,
    lds_st_v4i32,
    now64,
    probe,
    range_constexpr,
    raw_barrier,
    rocdl,
    rsrc,
    sort_key_to_fp32,
    traced,
    uni,
    wave_sum_i32,
)
from .front_idx import (
    ARRIVE,
    H_BINS,
    NSL,
    OWN_LDS,
    TAB_DONE,
    TAB_EQ_TOT,
    TAB_GT_TOT,
    TAB_OVF,
    TAB_STRIDE,
    TOPK,
    _hist_wave_prefix,
)

CTRL_VERDICT = 1536  # one word per row, L1b control buffer: 8 copies, one 128-byte line per chip column (workgroup & 7)
OWN_TOP = 1  # 1: keys of the last bin (from the upper bound on, up to half of all) are counted in registers, not by atomics on one address
OWN_LAZY = 1  # 1: the owner loads only the groups of 2048 places that hold pairs
REG_LOADS = 32  # 16-byte loads per lane: all NSL places of a row fit in the registers of its owner
MAIL_ROW = (
    H_BINS + 64
)  # dwords per row: the histogram and, on another memory channel for every row, the total
MAIL_TOT = H_BINS
ID_BITS = 22
WINNERS = 8192  # bytes of the winner list in LDS
OWN_HIST = 16384  # LDS of the owner: histogram of its row
# Mailbox of the attention that runs in the same launch (`monokernel.L2_IN_L1B`, M <= 8), behind the 16 rows: the selected
# tokens plus two (0 = not stored yet, 1 = no token) and two counters of workgroups, on lines of their own, as `ARRIVE` arrivals.
L2_ROWS = 8
MAIL_IDS = 16 * MAIL_ROW
MAIL_QKV = MAIL_IDS + L2_ROWS * TOPK  # queries (W_UK) and KV records are visible
MAIL_COL = MAIL_QKV + 32  # all W_FRONT columns are visible
MAIL_WORDS = MAIL_COL + 32
QKV_COPIES = 32
MAIL_QKVC = 8 * MAIL_ROW


@traced
def clear_mail(pair_ptr, mail_ptr, ctrl_ptr, m_rows, bid, tid):
    """In L1a, 256 workgroups: zero the pairs, histograms and totals of the rows, the row thresholds and the verdicts."""
    i = fx.Int32
    zero = Vec.filled(4, 0, fx.Int32)
    for h in range_constexpr(2):
        if (bid >> i(5)) + i(8 * h) < m_rows:  # 32 workgroups per row
            bo.buffer_store(
                zero,
                rsrc(pair_ptr),
                ((bid + i(256 * h)) * i(THREADS) + tid) * i(4),
                cache_modifier=CPOL_DEV,
            )
    u = bid * i(THREADS) + tid
    if u < i(MAIL_WORDS // 4):
        bo.buffer_store(zero, rsrc(mail_ptr), u * i(4), cache_modifier=CPOL_DEV)
    if u < i(2 * 8 * 32 // 4):  # copies of the thresholds and the verdicts behind them
        bo.buffer_store(
            zero, rsrc(ctrl_ptr), i(CTRL_ROW_COPY) + u * i(4), cache_modifier=CPOL_DEV
        )
    if u < i(
        L2_ROWS * 64 // 4
    ):  # tags of the attention splits, unused in this control buffer otherwise
        bo.buffer_store(
            zero, rsrc(ctrl_ptr), i(CTRL_L2_TAG) + u * i(4), cache_modifier=CPOL_DEV
        )


# ---------------------------------------------------------------------------
# Producers
# ---------------------------------------------------------------------------
def linear_scale(lo, hi):
    """(offset, factor, usable): `score * factor - offset` maps the sort keys lo..hi to 0..H_BINS."""
    u = fx.Uint32
    vlo = sort_key_to_fp32(lo)
    span = sort_key_to_fp32(hi) - vlo
    ok = (
        (lo < hi)
        & (lo > u(0x007FFFFF))
        & (hi < u(0xFF800000))
        & (span > fx.Float32(1.0e-30))
        & (span < fx.Float32(1.0e37))
    )
    f = ok.select(fx.Float32(H_BINS) / span, fx.Float32(0.0))
    return ok.select(vlo * f, fx.Float32(0.0)), f, ok


def bin_of(score, off, factor):
    """Monotone in the score: 0 at the threshold, H_BINS - 1 from the upper bound on (NaN scores included)."""
    b = fmath.fma(score, factor, -off)
    b = fx.Float32(
        arith.maxnumf(
            arith.minnumf(b.ir_value(), fx.Float32(H_BINS - 1).ir_value()),
            fx.Float32(0.0).ir_value(),
        )
    )
    return b.to(fx.Int32)


@traced
def reserve(mail_ptr, row, n, arrive, lane):
    """One atomic takes n places of the row and adds `arrive` to its arrivals. Lane 0 gets the old word, without waiting for it."""
    i = fx.Int32
    old = i(0)
    if lane == i(0):
        old = i(
            fx.atomic_add(
                gptr_i32(
                    mail_ptr + fx.Int64(row * i(MAIL_ROW) + i(MAIL_TOT)) * fx.Int64(4)
                ),
                n + (arrive << i(ARRIVE)),
                syncscope="agent",
            )
        )
    return old


@traced
def put(pair_ptr, mail_ptr, row, at, pair, live):
    """Store a pair (key, token + 1 | bin << ID_BITS) in place `at` (arrival bits allowed)."""
    i = fx.Int32
    at = at & i((1 << ARRIVE) - 1)
    if live & (at < i(NSL)):
        bo.buffer_store(
            pair, rsrc(pair_ptr), (row * i(NSL) + at) * i(2), cache_modifier=CPOL_DEV
        )


# ---------------------------------------------------------------------------
# Waits
# ---------------------------------------------------------------------------
@traced
def watchdog(ctrl_ptr, n, t0):
    """Every 256 polls: 1 after the time limit, 2 if another workgroup reported a fault. Returns (t0, why)."""
    why = fx.Int32(0)
    if (n & fx.Int32(255)) == fx.Int32(0):
        now = now64()
        t0 = (n == fx.Int32(256)).select(now, t0)
        late = (now - t0) > fx.Int64(WAIT_TICKS)
        bad = uni(_gload_agent(ctrl_ptr + fx.Int64(CTRL_HEALTH * 4))) != fx.Int32(0)
        why = bad.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
        if why == fx.Int32(1):
            _gstore_agent(ctrl_ptr + fx.Int64(CTRL_HEALTH * 4), fx.Int32(1))
    return t0, why


@traced
def wait_total(addr, expect, ctrl_ptr):
    """One lane: candidate count of a row after `expect` arrivals, or -1 after a fault."""
    cur = _gload_agent(addr)
    t0 = fx.Int64(0)
    why = fx.Int32(0)
    n = fx.Int32(0)
    while ((cur >> fx.Int32(ARRIVE)) < expect) & (why == fx.Int32(0)):
        rocdl.s_sleep(1)
        cur = _gload_agent(addr)
        n = n + fx.Int32(1)
        t0, why = watchdog(ctrl_ptr, n, t0)
    return (why == fx.Int32(0)).select(cur & fx.Int32((1 << ARRIVE) - 1), fx.Int32(-1))


@traced
def wait_background(mail_ptr, word, m_rows, ctrl_ptr, lane, GATES: int = 0):
    """One wave: wait until every workgroup with background tiles has arrived at counter `word`. GATES: the 192 behind the sweep."""
    if lane == fx.Int32(0):
        _ = wait_total(
            fx.Int64(mail_ptr) + fx.Int64(word * 4),
            fx.Int32(192) if const_expr(GATES) else fx.Int32(BLOCKS) - m_rows,
            ctrl_ptr,
        )


@traced
def put_verdict(ctrl_ptr, r, v, lane):
    """One wave: store verdict v of row r (0: nothing yet) in all copies."""
    if (lane < fx.Int32(8)) & (v != fx.Int32(0)):
        bo.buffer_store(
            v,
            rsrc(ctrl_ptr),
            fx.Int32(CTRL_VERDICT) + lane * fx.Int32(32) + r,
            cache_modifier=CPOL_DEV,
        )


@traced
def wait_verdicts(ctrl_ptr, m_rows, bid, lds_word, wave, lane):
    """1 if a row needs the refinement by all workgroups. Afterwards every row has its verdict."""
    i = fx.Int32
    if wave == i(0):
        live = lane < m_rows
        off = i(CTRL_VERDICT) + (bid & i(7)) * i(32) + live.select(lane, i(0))
        v = i(
            bo.buffer_load(
                rsrc(ctrl_ptr), off, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
            )
        )
        t0 = fx.Int64(0)
        why = i(0)
        n = i(0)
        while (i(rocdl.ballot(T.i32, fx.Boolean(v == i(0)).ir_value())) != i(0)) & (
            why == i(0)
        ):
            rocdl.s_sleep(2)
            v = i(
                bo.buffer_load(
                    rsrc(ctrl_ptr),
                    off,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            n = n + i(1)
            t0, why = watchdog(ctrl_ptr, n, t0)
        refine = i(rocdl.ballot(T.i32, fx.Boolean(live & (v == i(2))).ir_value())) != i(
            0
        )
        if lane == i(0):
            lds_st_i32(lds_word, i(0), refine.select(i(1), i(0)))
    raw_barrier()
    return uni(lds_ld_i32(lds_word, i(0)))


# ---------------------------------------------------------------------------
# Hand-over to the attention in the same launch
# ---------------------------------------------------------------------------
@traced
def arrive(mail_ptr, word, live):
    """One lane: count this workgroup. Its stores have to be acknowledged (`s_wait_storecnt`) before."""
    if live:
        fx.atomic_add(
            gptr_i32(mail_ptr + fx.Int64(word * 4)),
            fx.Int32(1 << ARRIVE),
            syncscope="agent",
        )


@traced
def arrive_qkv(mail_ptr, live, lane):
    """One wave: as `arrive`, at every copy of the counter MAIL_QKV."""
    if live & (lane < fx.Int32(QKV_COPIES)):
        fx.atomic_add(
            gptr_i32(
                mail_ptr
                + fx.Int64((fx.Int32(MAIL_QKVC) + lane * fx.Int32(32)) * fx.Int32(4))
            ),
            fx.Int32(1 << ARRIVE),
            syncscope="agent",
        )


@traced
def send_ids(topk_out_ptr, mail_ptr, r, tid):
    """Owner of a row that the generic select finished: hand its tokens over."""
    i = fx.Int32
    rocdl.s_wait_storecnt(0)
    raw_barrier()
    for rep in range_constexpr(TOPK // (4 * THREADS)):
        at = r * i(TOPK) + (tid + i(rep * THREADS)) * i(4)
        ids = Vec(
            bo.buffer_load(
                rsrc(topk_out_ptr),
                at,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        bo.buffer_store(
            ids + Vec.filled(4, 2, i),
            rsrc(mail_ptr),
            i(MAIL_IDS) + at,
            cache_modifier=CPOL_DEV,
        )


@traced
def wait_ids(mail_ptr, ctrl_ptr, r, k0, k1, need, bid=None, m_rows=None, lane=None):
    """One wave: tokens number k0 and k1 of row r once all lanes have theirs. Without `need` the row keeps all its tokens in order.
    With `bid` the wait also ends when the verdict of any row calls all workgroups to the refinement: then the third value is 1."""
    i = fx.Int32
    p0, p1 = k0, k1
    left = i(0)
    if const_expr(bid is not None):
        live = lane < m_rows
        off = i(CTRL_VERDICT) + (bid & i(7)) * i(32) + live.select(lane, i(0))
    if need:
        rs = rsrc(mail_ptr)
        a0, a1 = (i(MAIL_IDS) + r * i(TOPK) + k for k in (k0, k1))
        ld = lambda a: i(
            bo.buffer_load(rs, a, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV)
        )
        called = lambda: (
            live
            & (
                i(
                    bo.buffer_load(
                        rsrc(ctrl_ptr),
                        off,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                == i(2)
            )
        )
        v0, v1 = ld(a0), ld(a1)
        c = called() if const_expr(bid is not None) else fx.Boolean(False)
        t0 = fx.Int64(0)
        why = i(0)
        n = i(0)
        miss = i(
            rocdl.ballot(T.i32, fx.Boolean((v0 == i(0)) | (v1 == i(0))).ir_value())
        )
        call = i(rocdl.ballot(T.i32, fx.Boolean(c).ir_value()))
        while (miss != i(0)) & (call == i(0)) & (why == i(0)):
            rocdl.s_sleep(1)
            v0 = ld(a0)
            v1 = ld(a1)
            if const_expr(bid is not None):
                call = i(rocdl.ballot(T.i32, fx.Boolean(called()).ir_value()))
            miss = i(
                rocdl.ballot(T.i32, fx.Boolean((v0 == i(0)) | (v1 == i(0))).ir_value())
            )
            n = n + i(1)
            t0, why = watchdog(ctrl_ptr, n, t0)
        left = ((miss != i(0)) & (call != i(0))).select(i(1), i(0))
        p0, p1 = v0 - i(2), v1 - i(2)  # negative: no token, also after a fault
    return p0, p1, left


# ---------------------------------------------------------------------------
# Owner of a row
# ---------------------------------------------------------------------------
@traced
def pick_cut(h, tmp, tid, wave, lane):
    """Bin of the TOPK-th largest key from the histogram, 4 bins per lane. Returns (bin, keys above it, keys in it, sum)."""
    i = fx.Int32
    c = [i(h[3 - j]) for j in range_constexpr(4)]  # descending bins
    b0 = i(H_BINS - 1) - tid * i(4)
    s1 = c[0] + c[1]
    s2 = s1 + c[2]
    csum = s2 + c[3]
    inc = _hist_wave_prefix(csum, lane)
    if lane == i(31):
        lds_st_i32(tmp, wave * i(4), inc)
    raw_barrier()
    base = i(0)
    total = i(0)
    for w in range_constexpr(8):
        wc = uni(lds_ld_i32(tmp, i(w * 4)))
        base = base + (i(w) < wave).select(wc, i(0))
        total = total + wc
    above = base + inc - csum
    need = i(TOPK) - above
    if (need > i(0)) & (need <= csum):
        j = (
            (need > c[0]).select(i(1), i(0))
            + (need > s1).select(i(1), i(0))
            + (need > s2).select(i(1), i(0))
        )
        skip = (j == i(0)).select(
            i(0), (j == i(1)).select(c[0], (j == i(2)).select(s1, s2))
        )
        cnt = (j == i(0)).select(
            c[0], (j == i(1)).select(c[1], (j == i(2)).select(c[2], c[3]))
        )
        lds_st_v2i32(tmp, i(32), Vec.from_elements([b0 - j, above + skip], fx.Int32))
        lds_st_i32(tmp, i(40), cnt)
    raw_barrier()
    r = lds_ld_v2i32(tmp, i(32))
    return uni(r[0]), uni(r[1]), uni(lds_ld_i32(tmp, i(40))), total


@traced
def rank_boundary(act, out, n_act, need, above, lane):
    """One wave: put the `need` best of at most 32 pairs of the cut bin behind the `above` winners. Equal keys: lowest token first."""
    i, u = fx.Int32, fx.Uint32
    pr = lds_ld_v2i32(act, lane * i(8))
    key, token = u(pr[0]), i(pr[1])
    rank = i(0)
    p = i(0)
    while p < n_act:
        k = u(rocdl.readlane(T.i32, pr[0].ir_value(), p.ir_value()))
        t = i(rocdl.readlane(T.i32, pr[1].ir_value(), p.ir_value()))
        rank = rank + ((k > key) | ((k == key) & (t < token))).select(i(1), i(0))
        p = p + i(1)
    if (lane < n_act) & (rank < need):
        lds_st_i32(out, (above + rank) * i(4), token)


@traced
def select_row(
    lds,
    pair_ptr,
    mail_ptr,
    idx_tab_ptr,
    topk_out_ptr,
    ctrl_ptr,
    r,
    expect,
    tid,
    wave,
    lane,
    *,
    SEND: bool = False,
):
    """Owner of row r: wait for its candidates, publish the verdict, store the set. Returns 1 if the set is stored.

    0 means that the pairs are visible as plain (key, token) and the row's table words are plain counts, as the generic
    select expects them. After a fault (watchdog) it returns 1 and the row's output is garbage."""
    i, u = fx.Int32, fx.Uint32
    tmp, act, out = lds, lds + i(256), lds + i(512)
    tab_rs, tab = rsrc(idx_tab_ptr), r * i(TAB_STRIDE)
    row_addr = fx.Int64(pair_ptr) + fx.Int64(r) * fx.Int64(NSL * 8)
    mail_row = fx.Int64(mail_ptr) + fx.Int64(r * i(MAIL_ROW)) * fx.Int64(4)
    raw_barrier()
    lds_st_v4i32(lds + i(OWN_HIST), tid * i(16), Vec.filled(4, 0, fx.Int32))
    if wave == i(0):
        n_all = i(0)
        if lane == i(0):
            # Counters: pairs in the cut bin, winners. Then the waves that gave up.
            lds_st_v4i32(tmp, i(64), Vec.filled(4, 0, fx.Int32))
            n_all = wait_total(mail_row + fx.Int64(MAIL_TOT * 4), expect, ctrl_ptr)
            lds_st_i32(tmp, i(80), n_all)
        n_all = uni(n_all)
        put_verdict(
            ctrl_ptr,
            r,
            ((n_all < i(0)) | ((n_all >= i(TOPK)) & (n_all <= i(NSL)))).select(
                i(1), i(0)
            ),
            lane,
        )
    raw_barrier()
    probe(5)
    code_label("pairs_beg")
    tot = uni(lds_ld_i32(tmp, i(80)))
    lim = lds_ld_v2i32(lds, i(OWN_LDS))
    _, _, linear = linear_scale(u(uni(lim[0])), u(uni(lim[1])))
    # Loads beyond the last pair are out of the buffer's bounds: they return zero and cost no memory access.
    prs = rsrc(row_addr, nbytes=((fx.max(tot, i(0)) + i(1)) & i(-2)) * i(8))
    fin = i(0)
    t0 = fx.Int64(0)
    why = i(0)
    polls = i(0)
    if (tot >= i(TOPK)) & (tot <= i(NSL)) & linear:

        def ld(k):
            return Vec(
                bo.buffer_load(
                    prs,
                    tid * i(4) + i(k * 1024),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )

        # Group kb: four loads of every lane, 2048 places. x(v, kb, j): word (token + 1 | bin << ID_BITS) of its pair j in this lane.
        # `v` is an argument on purpose: a traced loop body is a function of its own, and a closure would see the first loads forever.
        x = lambda v, kb, j: u(v[4 * kb + j // 2][2 * (j % 2) + 1])

        def short(v, kb):
            """1 if a pair of group kb is not there yet in some lane: a reserved place holds zeros until then."""
            t = fx.min(tot - i(kb * 2048), i(2048))
            want = (t >> i(9)) * i(2) + fx.max(
                fx.min((t & i(511)) - tid * i(2), i(2)), i(0)
            )
            have = i(0)
            for j in range_constexpr(8):
                have = have + (x(v, kb, j) != u(0)).select(i(1), i(0))
            return (
                i(rocdl.ballot(T.i32, fx.Boolean(have != want).ir_value())) != i(0)
            ).select(i(1 << kb), i(0))

        v = [Vec.filled(4, 0, fx.Int32) for _ in range_constexpr(REG_LOADS)]
        if const_expr(not OWN_LAZY):
            v = [ld(k) for k in range_constexpr(REG_LOADS)]
        else:
            for kb in range_constexpr(REG_LOADS // 4):
                if i(kb * 2048) < tot:
                    v = (
                        v[: 4 * kb]
                        + [ld(4 * kb + j) for j in range_constexpr(4)]
                        + v[4 * kb + 4 :]
                    )
        miss = i(0)
        for kb in range_constexpr(REG_LOADS // 4):
            if i(kb * 2048) < tot:
                miss = miss | short(v, kb)
        rocdl.s_wait_loadcnt(
            0
        )  # nothing is pending here: without it the compiler waits before every load of the loop
        while (miss != i(0)) & (why == i(0)):
            # One round trip for all groups that miss a pair.
            for kb in range_constexpr(REG_LOADS // 4):
                if (miss & i(1 << kb)) != i(0):
                    v = (
                        v[: 4 * kb]
                        + [ld(4 * kb + j) for j in range_constexpr(4)]
                        + v[4 * kb + 4 :]
                    )
            again = i(0)
            for kb in range_constexpr(REG_LOADS // 4):
                if (miss & i(1 << kb)) != i(0):
                    again = again | short(v, kb)
            miss = again
            polls = polls + i(1)
            t0, why = watchdog(ctrl_ptr, polls, t0)
            rocdl.s_wait_loadcnt(0)
        # Count the bins. Atomics on one address run one after the other, so empty places must not take part.
        n_top = i(0)
        if const_expr(OWN_TOP):
            for kb in range_constexpr(REG_LOADS // 4):
                if i(kb * 2048) < tot:
                    for j in range_constexpr(8):
                        b = i(x(v, kb, j) >> u(ID_BITS))
                        top = b == i(H_BINS - 1)
                        n_top = n_top + top.select(i(1), i(0))
                        # The last bin and empty places go to a word of the lane's own.
                        _ = lds_atomic_add_i32(
                            lds + i(OWN_HIST),
                            (top | (x(v, kb, j) == u(0))).select(i(H_BINS) + tid, b)
                            << i(2),
                            i(1),
                        )
            n_top = wave_sum_i32(n_top)
            if lane == i(0):
                _ = lds_atomic_add_i32(lds + i(OWN_HIST), i((H_BINS - 1) * 4), n_top)
        for kb in range_constexpr(0 if OWN_TOP else REG_LOADS // 4):
            if i(kb * 2048) < tot:
                if i((kb + 1) * 2048) <= tot:
                    for j in range_constexpr(8):
                        _ = lds_atomic_add_i32(
                            lds + i(OWN_HIST),
                            i((x(v, kb, j) >> u(ID_BITS)) << u(2)),
                            i(1),
                        )
                else:
                    for j in range_constexpr(8):
                        if x(v, kb, j) != u(0):
                            _ = lds_atomic_add_i32(
                                lds + i(OWN_HIST),
                                i((x(v, kb, j) >> u(ID_BITS)) << u(2)),
                                i(1),
                            )
        if (why != i(0)) & (lane == i(0)):
            _ = lds_atomic_add_i32(tmp, i(72), i(1))
        # Join every wave before the first branch around barriers.
        raw_barrier()
        why = uni(lds_ld_i32(tmp, i(72)))
        probe(11)
        b_cut, above, n_cut = i(0), i(0), i(NSL)
        if why == i(
            0
        ):  # after a fault some pairs are missing and no bin may hold the K-th key
            h = lds_ld_v4i32(lds + i(OWN_HIST), i((H_BINS - 4) * 4) - tid * i(16))
            b_cut, above, n_cut, _ = pick_cut(h, tmp, tid, wave, lane)
        probe(12)
        if (why == i(0)) & (n_cut <= i(32)):
            # Winners lie above the last value of the cut bin.
            last = u(((b_cut + i(1)) << i(ID_BITS)) - i(1))
            first = u(b_cut << i(ID_BITS))
            # Every lane counts its winners, a prefix sum gives it its places. Losers store to `spare`.
            n_win = i(0)
            near = i(0)  # groups with pairs of the cut bin
            for kb in range_constexpr(REG_LOADS // 4):
                if i(kb * 2048) < tot:
                    n_gt, n_ge = i(0), i(0)
                    for j in range_constexpr(8):
                        n_gt = n_gt + (x(v, kb, j) > last).select(i(1), i(0))
                        n_ge = n_ge + (x(v, kb, j) >= first).select(i(1), i(0))
                    n_win = n_win + n_gt
                    near = near | (
                        i(rocdl.ballot(T.i32, fx.Boolean(n_gt != n_ge).ir_value()))
                        != i(0)
                    ).select(i(1 << kb), i(0))
            incl = _hist_wave_prefix(n_win, lane)
            w0 = i(0)
            if lane == i(0):
                w0 = lds_atomic_add_i32(
                    tmp,
                    i(68),
                    i(rocdl.readlane(T.i32, incl.ir_value(), i(31).ir_value())),
                )
            at = uni(w0) + incl - n_win
            probe(18)
            spare = i(WINNERS // 4) + tid
            for kb in range_constexpr(REG_LOADS // 4):
                if i(kb * 2048) < tot:
                    to = []
                    for j in range_constexpr(8):
                        g = x(v, kb, j) > last
                        to.append(g.select(at, spare) * i(4))
                        at = at + g.select(i(1), i(0))
                    for j in range_constexpr(8):
                        lds_st_i32(out, to[j], i(x(v, kb, j)))
                    if (near & i(1 << kb)) != i(0):
                        for j in range_constexpr(8):
                            key = v[4 * kb + j // 2][2 * (j % 2)]
                            if (
                                (x(v, kb, j) >= first)
                                & (x(v, kb, j) <= last)
                                & (key != i(0))
                            ):
                                p = lds_atomic_add_i32(tmp, i(64), i(1))
                                lds_st_v2i32(
                                    act,
                                    (p & i(31)) * i(8),
                                    Vec.from_elements([key, i(x(v, kb, j))], fx.Int32),
                                )
        if (why == i(0)) & (n_cut <= i(32)):
            probe(19)
            raw_barrier()
            got = lds_ld_v2i32(tmp, i(64))
            if (uni(got[0]) == n_cut) & (uni(got[1]) == above):
                fin = i(1)
                if wave == i(0):
                    rank_boundary(act, out, n_cut, i(TOPK) - above, above, lane)
                raw_barrier()
                to = [(tid + i(rep * THREADS)) * i(4) for rep in range_constexpr(2)]
                ids = [
                    lds_ld_v4i32(out, a * i(4)) & Vec.filled(4, (1 << ID_BITS) - 1, i)
                    for a in to
                ]  # tokens + 1
                if const_expr(SEND):
                    for a, d in zip(to, ids):
                        bo.buffer_store(
                            d + Vec.filled(4, 1, i),
                            rsrc(mail_ptr),
                            i(MAIL_IDS) + r * i(TOPK) + a,
                            cache_modifier=CPOL_DEV,
                        )
                for a, d in zip(to, ids):
                    bo.buffer_store(
                        d - Vec.filled(4, 1, i),
                        rsrc(topk_out_ptr),
                        r * i(TOPK) + a,
                        cache_modifier=CPOL_DEV,
                    )
                if tid == i(0):
                    bo.buffer_store(
                        i(1), tab_rs, tab + i(TAB_DONE), cache_modifier=CPOL_DEV
                    )
                probe(7)
    code_label("pairs_end")
    if fin == i(0):
        # Turn the pairs into plain ones once they are all stored, 2048 per round, then hand over to the generic select.
        n = fx.max(fx.min(tot, i(NSL)), i(0))
        q = i(0)
        while (q < n) & (why == i(0)):
            at = [q + tid * i(2) + i(k * 512) for k in range_constexpr(4)]
            two = [
                Vec(
                    bo.buffer_load(
                        prs, a * i(2), vec_width=4, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )
                for a in at
            ]
            m = fx.Boolean(False)
            for a, x in zip(at, two):
                m = (
                    m
                    | (((x[0] == i(0)) | (x[1] == i(0))) & (a < n))
                    | (((x[2] == i(0)) | (x[3] == i(0))) & (a + i(1) < n))
                )
            if i(rocdl.ballot(T.i32, m.ir_value())) == i(0):
                plain = lambda w: (w & i((1 << ID_BITS) - 1)) - i(1)
                for a, x in zip(at, two):
                    if (
                        a < n
                    ):  # n is at most NSL, an even number: a + 1 stays in the row
                        bo.buffer_store(
                            Vec.from_elements(
                                [x[0], plain(x[1]), x[2], plain(x[3])], fx.Int32
                            ),
                            rsrc(row_addr),
                            a * i(2),
                            cache_modifier=CPOL_DEV,
                        )
                q = q + i(2048)
            else:
                polls = polls + i(1)
                t0, why = watchdog(ctrl_ptr, polls, t0)
        rocdl.s_wait_storecnt(0)
        if (why != i(0)) & (lane == i(0)):
            _ = lds_atomic_add_i32(tmp, i(72), i(1))
        raw_barrier()
        if wave == i(0):
            verdict = i(0)
            if lane == i(0):
                # The ties have their own arrivals.
                n_eq = wait_total(
                    fx.Int64(idx_tab_ptr) + fx.Int64(tab + i(TAB_EQ_TOT)) * fx.Int64(4),
                    expect,
                    ctrl_ptr,
                )
                failed = (n_eq < i(0)) | (tot < i(0)) | (lds_ld_i32(tmp, i(72)) != i(0))
                lds_st_i32(tmp, i(76), failed.select(i(1), i(0)))
                if failed:
                    # The run is void. No later stage may work with these counts.
                    bo.buffer_store(
                        i(1), tab_rs, tab + i(TAB_DONE), cache_modifier=CPOL_DEV
                    )
                    verdict = i(1)
                else:
                    bo.buffer_store(
                        n_eq, tab_rs, tab + i(TAB_EQ_TOT), cache_modifier=CPOL_DEV
                    )
                    bo.buffer_store(
                        tot, tab_rs, tab + i(TAB_GT_TOT), cache_modifier=CPOL_DEV
                    )
                    bo.buffer_store(
                        (tot > i(NSL)).select(i(1), i(0)),
                        tab_rs,
                        tab + i(TAB_OVF),
                        cache_modifier=CPOL_DEV,
                    )
                    if (tot < i(TOPK)) | (tot > i(NSL)):
                        exact = (tot + n_eq == i(TOPK)) & (
                            n_eq < i(TOPK)
                        )  # Case B of the generic select, no refinement
                        verdict = exact.select(i(1), i(2))
            rocdl.s_wait_storecnt(0)
            put_verdict(ctrl_ptr, r, uni(verdict), lane)
        raw_barrier()
        fin = uni(lds_ld_i32(tmp, i(76)))
    return fin
