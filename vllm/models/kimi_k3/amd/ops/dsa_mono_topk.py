# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 DSA decode top-k in one Gluon launch (Kimi-K3.1 decode monokernel chain).

aiter's two launches (filter blocks, then a select block per row) run as one:
block j of row r filters its span, then every warp adds 1 to the row's arrival
counter; the block holding the warp that sees the last count selects the row.
No block ever waits on another one. Same sample threshold, candidates and
select as aiter, so the output is aiter's: ascending index order, ties at the
k-th value take the smallest indices, -0 < +0, every NaN above +inf, rows of at
most k entries are returned whole and -1 padded.
"""

import torch
from aiter.ops.triton._gluon_kernels.gfx1250.topk.topk_decode import (
    _INT_MAX,
    _count_below,
    _key,
    _lds_hist,
    _row_in_registers,
    _sample_threshold,
    _select_cands,
    _stream_select,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

NUM_WARPS = 16
CAP = 16384  # candidates of a split row the selecting block ranks
CH = 8192  # values a filter block loads at once
CHMIN = 4096  # fewest values of a filter block
GMAX = 64  # filter blocks per row
BLOCKS = 256  # blocks of a launch to aim at
NSL = 8192  # candidate slots of a row, shared out over its blocks
MAX_ROWS = 64  # more rows go to aiter (its one-block radix kernel)
# one int64 scratch (one buffer resource): slots, counts, overflow candidates, ties
O_TAB = MAX_ROWS * NSL
O_CAND = O_TAB + MAX_ROWS * 2 * GMAX
O_TIE = O_CAND + BLOCKS * (CAP // 4)

_scratch: dict = {}
# outgrown scratch stays allocated: captured graphs keep its addresses
_retired: list = []


@gluon.jit
def _cand1(q, valid, tp, scr, soff, coff, ls, CAP: gl.constexpr, GMAX: gl.constexpr):
    """Candidate q of a split row, from its block's slots or overflow (as aiter _cand).

    Block of q: the last one whose candidate prefix tp is <= q, by binary search
    (a scan over warps here keeps one lane mask per warp alive in SGPRs)."""
    b = gl.minimum(gl.maximum(_count_below(tp, q, GMAX, False) - 1, 0), GMAX - 1)
    p = q - tp.gather(b, 0)
    off = gl.where(
        p < (1 << ls), soff + (b << ls) + p, coff + b * (CAP // 4) + p - (1 << ls)
    )
    return gl.amd.gfx1250.buffer_load(scr, gl.where(valid, off, 0), mask=valid, other=0)


@gluon.jit
def _dsa_topk_fused_kernel(
    logits_ptr,
    seq_ptr,
    out_ptr,
    val_ptr,
    scr_ptr,
    ctr_ptr,
    stride0,
    out_stride0,
    val_stride0,
    next_n,
    width,
    K: gl.constexpr,
    CH: gl.constexpr,
    CAP: gl.constexpr,
    CHMIN: gl.constexpr,
    GMAX: gl.constexpr,
    NSL: gl.constexpr,
    VEC: gl.constexpr,
    HAS_VALS: gl.constexpr,
    O_TAB: gl.constexpr,
    O_CAND: gl.constexpr,
    O_TIE: gl.constexpr,
    num_warps: gl.constexpr,
):
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    LX: gl.constexpr = gl.BlockedLayout([CH // ROWS], [32], [W], [0])
    LK: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    LG: gl.constexpr = gl.BlockedLayout([GMAX // 32], [32], [W], [0])
    LN: gl.constexpr = gl.BlockedLayout([NSL // ROWS], [32], [W], [0])
    LW: gl.constexpr = gl.BlockedLayout([1], [32], [W], [0])
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    j = gl.program_id(0)
    r = gl.program_id(1)
    G = gl.num_programs(0)
    L = gl.minimum(
        gl.maximum(gl.load(seq_ptr + r // next_n) - next_n + r % next_n + 1, 0), width
    )
    row = logits_ptr + r.to(gl.int64) * stride0
    out_row = out_ptr + r.to(gl.int64) * out_stride0
    val_row = val_ptr + r.to(gl.int64) * val_stride0
    GE = gl.minimum(G, gl.cdiv(L, CHMIN))
    if L <= CAP // 2:
        # short row: block 0 alone, no counter
        if j == 0:
            if L <= K:
                i = gl.arange(0, K, layout=LK)
                gl.store(out_row + i, gl.where(i < L, i, -1))
                if HAS_VALS:
                    gl.store(
                        val_row + i,
                        gl.amd.gfx1250.buffer_load(
                            row, i, mask=i < L, other=float("-inf")
                        ),
                    )
            elif L <= CAP // 4:
                _row_in_registers(row, L, out_row, val_row, K, CAP // 4, VEC, HAS_VALS)
            else:
                _row_in_registers(row, L, out_row, val_row, K, CAP // 2, VEC, HAS_VALS)
    elif j < GE:
        # filter (aiter launch 1): this block's span against the sample threshold T
        span = gl.cdiv(gl.cdiv(L, GE), 4) * 4
        cs = gl.multiple_of(j * span, 4)
        ce = gl.minimum(cs + span, L)
        X2: gl.constexpr = gl.BlockedLayout(
            [CH // ROWS // VEC, VEC], [32, 1], [W, 1], [1, 0]
        )
        gv = gl.arange(0, CH // VEC, layout=gl.SliceLayout(1, X2)) * VEC
        vo = gv[:, None] + gl.arange(0, VEC, layout=gl.SliceLayout(0, X2))[None, :]
        x2 = gl.amd.gfx1250.buffer_load(
            row, cs + vo, mask=(cs + gv < ce)[:, None], other=0.0
        )
        hist, sm = _lds_hist(W)
        if L <= 65536:
            T = _sample_threshold(row, L, K, 2048, hist, sm)
        elif L <= 524288:
            T = _sample_threshold(row, L, K, 4096, hist, sm)
        else:
            T = _sample_threshold(row, L, K, 8192, hist, sm)
        ls = (
            NSL.bit_length()
            - 1
            - gl.maximum(
                ((GE - 1).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 126, 0
            )
        )
        soff = r * NSL
        coff = O_CAND + r * G * (CAP // 4)
        toff = O_TIE + r * G * K
        sb = soff + (j << ls)
        cb = coff + j * (CAP // 4) - (1 << ls)
        tb = toff + j * K
        ngt = L * 0
        neq = L * 0
        for c0 in range(cs, ce, CH):
            xn = gl.amd.gfx1250.buffer_load(
                row, c0 + CH + vo, mask=(c0 + CH + gv < ce)[:, None], other=0.0
            )
            x = gl.convert_layout(gl.reshape(x2, [CH]), LX, assert_trivial=True)
            offs = c0 + gl.arange(0, CH, layout=LX)
            inb = offs < ce
            kx = _key(x)
            c = (inb & (kx > T)).to(gl.int32) | ((inb & (kx == T)).to(gl.int32) << 16)
            ex = gl.associative_scan(c, 0, _sum_combine) - c
            gp = ngt + (ex & 0xFFFF)
            ep = neq + (ex >> 16)
            ent = x.to(gl.uint32, bitcast=True).to(gl.int64) | (offs.to(gl.int64) << 32)
            # slot, or overflow past the block's slot share: one store
            gl.amd.gfx1250.buffer_store(
                ent,
                scr_ptr,
                gl.where(gp < (1 << ls), sb, cb) + gp,
                mask=((c & 0xFFFF) != 0) & (gp - (1 << ls) < CAP // 4),
            )
            gl.amd.gfx1250.buffer_store(
                offs.to(gl.int64), scr_ptr, tb + ep, mask=(c > 0xFFFF) & (ep < K)
            )
            tot = gl.sum(c, axis=0)
            ngt += tot & 0xFFFF
            neq += tot >> 16
            x2 = xn
        tab = O_TAB + r * (2 * GMAX)
        # counts stored by every warp's lane 0: ordered before that warp's atomic
        wl = gl.arange(0, ROWS, layout=LW)
        w0 = (wl % 32) == 0
        gl.amd.gfx1250.buffer_store(
            (wl * 0 + ngt).to(gl.int64), scr_ptr, wl * 0 + tab + j, mask=w0
        )
        gl.amd.gfx1250.buffer_store(
            (wl * 0 + neq).to(gl.int64), scr_ptr, wl * 0 + tab + GMAX + j, mask=w0
        )
        # arrival: one atomic per warp, after that warp's stores; no block ever waits
        old = gl.atomic_add(ctr_ptr + r + wl * 0, wl * 0 + 1, mask=w0)
        gl.barrier()
        if gl.max(gl.where(w0, old, -1), axis=0) == GE * W - 1:
            # last arrival of the row: all stores are done; select (aiter launch 2)
            # counter back to 0, an atomic per warp: also the acquire of the stores
            gl.atomic_add(ctr_ptr + r + wl * 0, wl * 0 - GE, mask=w0)
            jj = gl.arange(0, GMAX, layout=LG)
            jm = jj < GE
            cgt = gl.amd.gfx1250.buffer_load(scr_ptr, tab + jj, mask=jm, other=0)
            ceq = gl.amd.gfx1250.buffer_load(scr_ptr, tab + GMAX + jj, mask=jm, other=0)
            cgt = cgt.to(gl.int32)
            ceq = ceq.to(gl.int32)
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
            tc.store(cgt)
            ns = tc.gather(gl.minimum(t >> ls, GMAX - 1), 0)
            vs = gl.convert_layout(
                gl.reshape((qs2 & ((1 << ls) - 1)) < ns[:, None], [NSL]),
                LN,
                assert_trivial=True,
            )
            c3 = gl.sum(
                cgt.to(gl.int64)
                | ((cgt > (1 << ls)).to(gl.int64) << 40)
                | ((cgt > (1 << ls) + CAP // 4).to(gl.int64) << 48),
                axis=0,
            )
            GT = (c3 & 0xFFFFFFFFFF).to(gl.int32)
            EQ = gl.sum(ceq, axis=0)
            if (GT >= K) & ((c3 >> 40) == 0):
                _select_cands(es, vs, T, hist, sm, out_row, val_row, K, HAS_VALS)
            else:
                pre = gl.associative_scan(cgt, 0, _sum_combine) - cgt
                tp = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
                tp.store(gl.where(jm, pre, _INT_MAX))
                kept = (c3 >> 48) == 0
                if kept & (GT >= K) & (GT < CAP // 4):
                    q = gl.arange(
                        0,
                        CAP // 4,
                        layout=gl.BlockedLayout([CAP // 4 // ROWS], [32], [W], [0]),
                    )
                    e = _cand1(q, q < GT, tp, scr_ptr, soff, coff, ls, CAP, GMAX)
                    _select_cands(e, q < GT, T, hist, sm, out_row, val_row, K, HAS_VALS)
                elif kept & (GT >= K) & (GT < CAP // 2):
                    q = gl.arange(
                        0,
                        CAP // 2,
                        layout=gl.BlockedLayout([CAP // 2 // ROWS], [32], [W], [0]),
                    )
                    e = _cand1(q, q < GT, tp, scr_ptr, soff, coff, ls, CAP, GMAX)
                    _select_cands(e, q < GT, T, hist, sm, out_row, val_row, K, HAS_VALS)
                elif kept & (GT < K) & (GT + EQ >= K):
                    # T is the K-th key: every candidate, then T's first K - GT indices
                    need = K - GT
                    te = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
                    ceqk = gl.minimum(ceq, K)
                    te.store(
                        gl.where(
                            jm,
                            gl.associative_scan(ceqk, 0, _sum_combine) - ceqk,
                            _INT_MAX,
                        )
                    )
                    q = gl.arange(0, K, layout=LK)
                    va = q < GT
                    ea = _cand1(q, va, tp, scr_ptr, soff, coff, ls, CAP, GMAX)
                    ia = gl.where(va, ((ea >> 32) & 0xFFFFFF).to(gl.int32), _INT_MAX)
                    vb = q < need
                    bt = gl.maximum(_count_below(te, q, GMAX, False) - 1, 0)
                    ib = gl.amd.gfx1250.buffer_load(
                        scr_ptr,
                        gl.where(vb, toff + bt * K + q - te.gather(bt, 0), 0),
                        mask=vb,
                        other=0,
                    )
                    ib = gl.where(vb, ib.to(gl.int32), _INT_MAX)
                    sa = gl.allocate_shared_memory(gl.int32, [K], SL)
                    sb2 = gl.allocate_shared_memory(gl.int32, [K], SL)
                    sa.store(ia)
                    sb2.store(ib)
                    oa = q + _count_below(sb2, ia, K, True)
                    ob = q + _count_below(sa, ib, K, True)
                    gl.amd.gfx1250.buffer_store(ia, out_row, oa, mask=va)
                    gl.amd.gfx1250.buffer_store(ib, out_row, ob, mask=vb)
                    if HAS_VALS:
                        gl.amd.gfx1250.buffer_store(
                            ea.to(gl.uint32).to(gl.float32, bitcast=True),
                            val_row,
                            oa,
                            mask=va,
                        )
                        gl.amd.gfx1250.buffer_store(
                            gl.amd.gfx1250.buffer_load(row, ib, mask=vb, other=0.0),
                            val_row,
                            ob,
                            mask=vb,
                        )
                else:
                    # the sample threshold missed: exact bounded passes over the row
                    _stream_select(
                        row, L, hist, sm, out_row, val_row, K, CAP // 2, HAS_VALS
                    )


def dsa_topk_decode_fused(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    k: int = 2048,
    values: torch.Tensor | None = None,
) -> torch.Tensor:
    """One-launch top-k with aiter top_k_per_row_decode_gluon's contract and output.

    Calls on one device must not run concurrently (they share scratch and the
    arrival counters); an aborted launch leaves counters to be zeroed by
    reset_dsa_topk_scratch.
    """
    from aiter.ops.triton.topk_decode import top_k_per_row_decode_gluon

    rows, width = logits.shape
    if (
        rows == 0
        or rows > MAX_ROWS
        or k & (k - 1)
        or not 32 * NUM_WARPS <= k <= CAP // 4
        or width >= 1 << 24
    ):
        return top_k_per_row_decode_gluon(logits, next_n, seq_lens, indices, k, values)
    assert logits.dtype == torch.float32 and logits.dim() == 2 and logits.stride(1) == 1
    assert indices.dtype == torch.int32 and indices.stride(1) == 1
    assert seq_lens.dtype == torch.int32
    grid0 = (
        1
        if width <= CAP // 2
        else min(GMAX, max(1, BLOCKS // rows), -(-width // CHMIN))
    )
    key = logits.device
    sc = _scratch.get(key)
    assert rows * grid0 <= BLOCKS
    if sc is None or sc[0].shape[0] < O_TIE + BLOCKS * k:
        if sc is not None:
            _retired.append(sc)
        sc = (
            torch.zeros(O_TIE + BLOCKS * k, dtype=torch.int64, device=key),
            torch.zeros(MAX_ROWS, dtype=torch.int32, device=key),
        )
        _scratch[key] = sc
    if values is None:
        values = indices
    else:
        assert values.dtype == torch.float32 and values.stride(1) == 1
    ptrs = (logits, seq_lens, indices, values, sc[0], sc[1])
    assert all(t.data_ptr() != 0 for t in ptrs), "null device pointer"
    _dsa_topk_fused_kernel[(grid0, rows)](
        logits,
        seq_lens,
        indices,
        values,
        sc[0],
        sc[1],
        logits.stride(0),
        indices.stride(0),
        values.stride(0),
        next_n,
        width,
        K=k,
        CH=CH,
        CAP=CAP,
        CHMIN=CHMIN,
        GMAX=GMAX,
        NSL=NSL,
        VEC=4 if width % 4 == 0 and logits.stride(0) % 4 == 0 else 1,
        HAS_VALS=values is not indices,
        O_TAB=O_TAB,
        O_CAND=O_CAND,
        O_TIE=O_TIE,
        num_warps=NUM_WARPS,
    )
    return indices


def reset_dsa_topk_scratch(device: torch.device) -> None:
    """Zero the arrival counters (only needed after a launch that did not finish)."""
    sc = _scratch.get(device)
    if sc is not None:
        sc[1].zero_()
