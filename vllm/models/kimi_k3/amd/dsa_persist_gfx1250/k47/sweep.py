# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page scoring of the indexer sweep, interleaved over the four products of a page.

A page is 64 keys: 4 products of 32 heads x 16 keys, then sum_h relu(score_h) * w_h per key in the exact FP32 order of AITER.
The vector work (about 80 instructions per page) is the limit, the products take 64 clocks. So the loop must never wait: the
keys of the next page are loaded before the products of this one, and the four sums run interleaved, so that no instruction
needs the result of one of the three before it."""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir.dialects import arith as mlir_arith
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .common import lds_ld_i32, lds_ld_v4i32, xor16_f32
from .front_idx import _FMF_RELU

SLOT = 5440
_ORDER = (0, 4, 2, 6, 1, 5, 3, 7)  # head order of both chains


def load_page(slot, lane16, half):
    """Keys and scales of the four products of a page: 36 dwords per lane."""
    out = []
    for sn in range_constexpr(4):
        off = (fx.Int32(sn * 16) + lane16) * fx.Int32(80) + half * fx.Int32(16)
        out.append(
            (
                lds_ld_v4i32(slot, off),
                lds_ld_v4i32(slot, off + fx.Int32(32)),
                lds_ld_i32(slot, fx.Int32(5120 + sn * 80) + lane16 * fx.Int32(4)),
            )
        )
    return out


def _mul(k, q_av, q_sa):
    z = Vec.filled(16, 0.0, fx.Float32)
    kv = k[0].shuffle(k[1], list(range(8)))
    return Vec(
        rocdl.wmma_scale_f32_32x16x128_f4(
            T.vec(16, T.f32),
            q_av.ir_value(),
            kv.ir_value(),
            z.ir_value(),
            q_sa.ir_value(),
            k[2].ir_value(),
        )
    )


def _relu(x):
    return fx.Float32(
        mlir_arith.maxnumf(
            fx.Float32(x).ir_value(), fx.Float32(0.0).ir_value(), fastmath=_FMF_RELU
        )
    )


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


def score_page(k, q_av, q_sa, ws):
    """Scores of a page whose keys are in registers: four values per lane, keys 0..15, 16..31, 32..47 and 48..63."""
    rocdl.sched_barrier(0)
    r = [_mul(k[a], q_av, q_sa) for a in range_constexpr(4)]
    rocdl.sched_barrier(0)
    return _sums(r, ws)
