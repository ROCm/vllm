# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page scoring of the indexer sweep, software-pipelined over pages.

A page is 64 keys: 4 products of 32 heads x 16 keys, then sum_h relu(score_h) * w_h per key in the exact FP32 order of AITER.
The vector work (about 80 instructions per page) is the limit, the products take 64 clocks. So the loop must never wait: the
keys of the next page are loaded before the products of this one, and the four sums run interleaved, so that no instruction
needs the result of one of the three before it."""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir.dialects import arith as mlir_arith
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .common import lds_ld_i32, lds_ld_v4i32, lds_st_f32, traced, xor16_f32
from .front_idx import _FMF_RELU

SLOT = 5440
_ORDER = (0, 4, 2, 6, 1, 5, 3, 7)       # head order of both chains


def _load_page(slot, lane16, half):
    """Keys and scales of the four products of a page: 36 dwords per lane."""
    out = []
    for sn in range_constexpr(4):
        off = (fx.Int32(sn * 16) + lane16) * fx.Int32(80) + half * fx.Int32(16)
        out.append((lds_ld_v4i32(slot, off), lds_ld_v4i32(slot, off + fx.Int32(32)), lds_ld_i32(slot, fx.Int32(5120 + sn * 80) + lane16 * fx.Int32(4))))
    return out


def _mul(k, q_av, q_sa):
    z = Vec.filled(16, 0.0, fx.Float32)
    kv = k[0].shuffle(k[1], list(range(8)))
    return Vec(rocdl.wmma_scale_f32_32x16x128_f4(T.vec(16, T.f32), q_av.ir_value(), kv.ir_value(), z.ir_value(), q_sa.ir_value(), k[2].ir_value()))


def _relu(x):
    return fx.Float32(mlir_arith.maxnumf(fx.Float32(x).ir_value(), fx.Float32(0.0).ir_value(), fastmath=_FMF_RELU))


def _sums(res, ws):
    """Scores of several products at once, chains interleaved."""
    n = len(res)
    c0, c1 = [None] * n, [None] * n
    for s, h in enumerate(_ORDER):
        for a in range(n):
            r0, r1 = _relu(res[a][h]), _relu(res[a][h + 8])
            c0[a] = r0 * ws[h] if s == 0 else fmath.fma(r0, ws[h], c0[a])
            c1[a] = r1 * ws[h + 8] if s == 0 else fmath.fma(r1, ws[h + 8], c1[a])
    out = []
    for a in range(n):
        t = c0[a] + c1[a]
        out.append(t + xor16_f32(t))
    return out


def _sums_pk(res, ws):
    """The same with one packed instruction per pair of products."""
    n = len(res) // 2
    v2 = lambda a, b: Vec.from_elements([a, b], fx.Float32)
    c0, c1 = [None] * n, [None] * n
    for s, h in enumerate(_ORDER):
        for a in range(n):
            x, y = res[2 * a], res[2 * a + 1]
            r0, r1 = v2(_relu(x[h]), _relu(y[h])), v2(_relu(x[h + 8]), _relu(y[h + 8]))
            w0, w1 = v2(ws[h], ws[h]), v2(ws[h + 8], ws[h + 8])
            c0[a] = r0 * w0 if s == 0 else fmath.fma(r0, w0, c0[a])
            c1[a] = r1 * w1 if s == 0 else fmath.fma(r1, w1, c1[a])
    out = []
    for a in range(n):
        t = c0[a] + c1[a]
        u = t + v2(xor16_f32(fx.Float32(t[0])), xor16_f32(fx.Float32(t[1])))
        out += [fx.Float32(u[0]), fx.Float32(u[1])]
    return out


@traced
def score_pages(var, lds, n, q_av, q_sa, ws, lane, sc_base):
    """Test loop over `n` pages in LDS."""
    i = fx.Int32
    lane16, half = lane % i(16), lane // i(16)
    h0 = half == i(0)
    sums = _sums_pk if "k" in var else _sums

    def put(p, s):
        so = p * i(256) + lane * i(4)
        lds_st_f32(sc_base, so, h0.select(s[0], s[1]))
        lds_st_f32(sc_base, so + i(128), h0.select(s[2], s[3]))

    k = _load_page(lds, lane16, half)
    p = i(0)
    while p < n:
        nx = p + i(1)
        nx = (nx < n).select(nx, i(0))
        k2 = _load_page(lds + nx * i(SLOT), lane16, half)
        rocdl.sched_barrier(0)
        if const_expr("2" in var):
            # Two and two: the second pair of products runs under the sums of the first pair.
            r0, r1 = _mul(k[0], q_av, q_sa), _mul(k[1], q_av, q_sa)
            rocdl.sched_barrier(0)
            r2, r3 = _mul(k[2], q_av, q_sa), _mul(k[3], q_av, q_sa)
            rocdl.sched_barrier(0)
            s01 = sums([r0, r1], ws)
            rocdl.sched_barrier(0)
            s = s01 + sums([r2, r3], ws)
        else:
            r = [_mul(k[a], q_av, q_sa) for a in range(4)]
            rocdl.sched_barrier(0)
            s = sums(r, ws)
        put(p, s)
        k = k2
        p = p + i(1)
