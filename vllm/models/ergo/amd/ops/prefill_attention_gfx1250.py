# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Whole-context attention for prefill steps from normed queries and the FP8 cache. Tiles of 16
queries (2 rows of 8 heads); the keys of a request are cut into runs, whose results are merged."""

import ctypes
import functools
import struct

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import LONG_FETCH

from .boundary_gfx1250 import _check, _hip, compile_hip
from .window_attention_gfx1250 import COMMON

GROUPS = 256
_HEAD_DIM = 128
_HEADS_PER_KV = 8
_ROWS = 64
_PART = 132

ARGS = r"""
struct Args {
  const char *q, *kv; const int *table, *seq, *start;
  float *part; char *out;
  const float *ks, *vs;
  long block, head, token;
  long qrow;
  int kvh, page, shift, stride, reqs; float scale;
};
__device__ inline int uni(int x) { return (int)__builtin_amdgcn_readfirstlane(x); }
"""

WORK = r"""
struct Total { long cost; int tiles; };
__device__ inline Total total(const Args &p) {
  Total s{0, 0};
#pragma clang loop unroll(disable)
  for (int r = 0; r < p.reqs; r++) {
    const Req q(p, r);
    s.cost += q.cost(), s.tiles += q.tiles();
  }
  return s;
}
__device__ inline long begin(const Args &p, const Total &s, int g) { return s.cost * p.kvh * g / PIECES; }
struct Place { int kh, r, t, chunk, tile; };
__device__ inline Place locate(const Args &p, const Total &s, long at) {
  int kh = 0;
  while (kh < p.kvh && at >= s.cost) at -= s.cost, kh++;
  Place o{kh, 0, 0, 0, kh * s.tiles};
  if (kh == p.kvh) return o;
#pragma clang loop unroll(disable)
  for (int r = 0; r < p.reqs; r++) {
    const Req q(p, r);
    const long c = q.cost();
    if (at < c) {
      int t = 0;
#pragma clang loop unroll(disable)
      for (int step = 1 << 20; step; step >>= 1)
        if (t + step <= q.full && q.before(t + step) <= at) t += step;
      o.r = r, o.t = t, o.tile += t, o.chunk = q.offset(at - q.before(t), t);
      return o;
    }
    at -= c, o.tile += q.tiles();
  }
  return o;
}
"""

JOIN = r"""
extern "C" __global__ __launch_bounds__(64) void attention_join(Args p) {
  const int t = threadIdx.x, row = blockIdx.x / p.kvh, kh = blockIdx.x % p.kvh, head = t / 8, d = t % 8;
  const Total s = total(p);
  int r = 0, tile = kh * s.tiles;
  long from = kh * s.cost;
#pragma clang loop unroll(disable)
  while (r < p.reqs && row >= p.start[r + 1]) {
    const Req q(p, r++);
    tile += q.tiles(), from += q.cost();
  }
  if (r == p.reqs) return;
  const Req rq(p, r);
  if (!rq.n) return;
  const int i = row - p.start[r], tg = i / ROWS;
  tile += tg, from += rq.before(tg);
  const long end = from + rq.cost(tg), all = s.cost * p.kvh;
  const float *mine = p.part + ((size_t)tile * (ROWS / 2) + i % ROWS / 2) * BLOCK;
  const int q = i % 2 * 8 + head;
  f4 acc[4] = {};
  float sum = 0, ref = -1e9f;
  int g = (int)(from * PIECES / all);
  constexpr int B = 8;
  while (g < PIECES && begin(p, s, g) < end) {
    f4 v[B][4];
    float2 e[B];
#pragma unroll
    for (int k = 0; k < B; k++) {
      const long a = begin(p, s, g + k) - from, b = begin(p, s, g + k + 1) - from;
      const int lo = a > 0 ? rq.offset(a, tg) : 0, hi = b >= end - from ? rq.chunks(tg) : b > 0 ? rq.offset(b, tg) : 0;
      e[k] = float2{0, -1e9f};
      v[k][0] = v[k][1] = v[k][2] = v[k][3] = f4{0, 0, 0, 0};
      if (g + k < PIECES && a < end - from && lo < hi) {
        const float *o = mine + (size_t)(g + k) * (ROWS / 2) * BLOCK;
#pragma unroll
        for (int n = 0; n < 4; n++) v[k][n] = ((const f4 *)o)[d * 64 + n % 2 * 32 + n / 2 * 16 + q];
        e[k] = *(const float2 *)(o + 2048 + q * 2);
      }
    }
    float top = ref;
#pragma unroll
    for (int k = 0; k < B; k++) if (e[k].x != 0) top = fmaxf(top, e[k].y);
    const float f = __builtin_amdgcn_exp2f(ref - top);
    sum *= f;
#pragma unroll
    for (int n = 0; n < 4; n++) acc[n] *= f;
#pragma unroll
    for (int k = 0; k < B; k++) {
      const float x = e[k].x != 0 ? __builtin_amdgcn_exp2f(e[k].y - top) : 0.f;
      sum += e[k].x * x;
#pragma unroll
      for (int n = 0; n < 4; n++) acc[n] += v[k][n] * x;
    }
    ref = top, g += B;
  }
  const float by = *p.vs / sum;
  u4 *out = (u4 *)(p.out + ((size_t)row * p.kvh * 8 + kh * 8 + head) * D * 2 + d * 32);
#pragma unroll
  for (int n = 0; n < 2; n++) {
    const f4 a = acc[2 * n] * by, b = acc[2 * n + 1] * by;
    out[n] = u4{pack(a.x, a.y), pack(a.z, a.w), pack(b.x, b.y), pack(b.z, b.w)};
  }
}
"""

_SOURCE = (
    LONG_FETCH
    + "#define CODE_WAVES 8\n"
    + COMMON
    + r"""
constexpr int NT = 256, NW = 8, KEYS = 256, CK = 32, RCK = KEYS / CK, PK = 17, ROWS = 64, PIECES = 256;
constexpr int BLOCK = 2112;
typedef _Float16 h16 __attribute__((vector_size(32)));
typedef _Float16 h2 __attribute__((vector_size(4)));
typedef float f2 __attribute__((vector_size(8)));
typedef int i2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(3))) u4 lu4;
typedef __attribute__((address_space(3))) i2 li2;
typedef __attribute__((address_space(3))) char lchar;
"""
    + ARGS
    + r"""__device__ inline unsigned half2(float a, float b) { return __builtin_bit_cast(unsigned, h2{(_Float16)a, (_Float16)b}); }
typedef float f4v __attribute__((vector_size(16)));
struct P8 { f4v v[2]; };
__device__ inline f4v widen(unsigned a, unsigned b) {
  return __builtin_bit_cast(f4v, i4{(int)__builtin_amdgcn_cvt_pk_f16_fp8((short)a), (int)__builtin_amdgcn_cvt_pk_f16_fp8((short)(a >> 16)),
                                    (int)__builtin_amdgcn_cvt_pk_f16_fp8((short)b), (int)__builtin_amdgcn_cvt_pk_f16_fp8((short)(b >> 16))});
}
__device__ inline h16 mma_in(const U4 &u) { return __builtin_bit_cast(h16, u); }
#define ORDER(x, y) asm volatile("" : "+v"(x), "+v"(y))
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_f16(0, a, 0, b, 0, c, 0, 0)

#define FENCE __builtin_amdgcn_sched_barrier(0)
template <int N> struct Int { static constexpr int value = N; };
template <int J, int S, class B> __device__ inline void step_from(const h16 &now, const u2 *next, int *wide, f8 *c, B b) {
  constexpr int first = J == 4 ? 1 : 0, per = J == 4 ? 3 : 4;
  c[S] = MMA(now, b(S), c[S]);
  if constexpr (S >= first && (S - first) * per < 8) {
    FENCE;
    auto one = [&](auto number) {
      constexpr int n = decltype(number)::value;
      if constexpr (n < 8) wide[n] = (int)__builtin_amdgcn_cvt_pk_f16_fp8((short)((n & 2 ? next[n / 4].y : next[n / 4].x) >> (n & 1) * 16));
    };
    one(Int<(S - first) * per>{}), one(Int<(S - first) * per + 1>{}), one(Int<(S - first) * per + 2>{});
    if constexpr (per == 4) one(Int<(S - first) * per + 3>{});
    FENCE;
  }
  if constexpr (S + 1 < J) step_from<J, S + 1>(now, next, wide, c, b);
}
template <int J, class B> __device__ inline void step(P8 &a, u2 *next, f8 *c, B b) {
  const h16 now = __builtin_bit_cast(h16, a);
  if constexpr (J == 1) {
    c[0] = MMA(now, b(0), c[0]);
    if (!next) return;
    ORDER(c[0], next[0]);
#pragma unroll
    for (int n = 0; n < 2; n++) a.v[n] = widen(next[n].x, next[n].y);
    return;
  } else {
    if (!next) {
#pragma unroll
      for (int j = 0; j < J; j++) c[j] = MMA(now, b(j), c[j]);
      return;
    }
    int wide[8];
    step_from<J, 0>(now, next, wide, c, b);
#pragma unroll
    for (int k = 0; k < 2; k++) a.v[k] = __builtin_bit_cast(f4v, i4{wide[4 * k], wide[4 * k + 1], wide[4 * k + 2], wide[4 * k + 3]});
  }
}
__device__ inline int weight(int j) { return j == 4 ? 16 : j == 2 ? 11 : 8; }
#ifndef ENDS
#define ENDS 16
#endif
constexpr int EXTRA = ENDS;
struct Req {
  int n, old, full, rest, j;
  __device__ Req(const Args &p, int r) {
    const int st = uni(p.start[r]);
    n = uni(p.start[r + 1]) - st;
    old = uni(p.seq[r]) - n;
    if (old < 0) n = 0;
    full = n / ROWS, rest = n % ROWS;
    j = rest <= 16 ? 1 : rest <= 32 ? 2 : 4;
  }
  __device__ int tiles() const { return full + (rest > 0); }
  __device__ int chunks(int t) const {
    return t < full ? (old + CK - 1) / CK + ROWS / CK * (t + 1) : (old + n + CK - 1) / CK;
  }
  __device__ int tile_j(int t) const { return t < full ? 4 : j; }
  __device__ long before(int t) const {
    return (long)weight(4) * ((long)t * ((old + CK - 1) / CK + EXTRA) + (long)(ROWS / CK) * t * (t + 1) / 2);
  }
  __device__ long cost(int t) const { return (long)weight(tile_j(t)) * (chunks(t) + EXTRA); }
  __device__ long cost() const { return before(full) + (rest ? cost(full) : 0); }
  __device__ int offset(long at, int t) const {
    const int c = (int)((unsigned)at / (unsigned)weight(tile_j(t))) - EXTRA;
    return c > 0 ? c & ~(RCK - 1) : 0;
  }
};
"""
    + WORK
    + r"""
__device__ inline int lane_again() {
  int l = threadIdx.x % 32;
  asm volatile("" : "+v"(l));
  return l;
}
typedef __attribute__((address_space(1))) char gchar;
constexpr int PAIR = 2 * PK * 16;
template <int S> __device__ inline void load_run(const gchar *from, unsigned lane, li4 *to, long more) {
  if constexpr (S < CK / 2) {
    __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(from + S * more + lane), to, S * PAIR, 0);
    load_run<S + 1>(from, lane, to, more);
  }
}
template <int J> __device__ inline void run(const Args &p, u4 *kvl, const Place &pl, const Req &rq, int c0, int c1, int piece) {
  const int w = uni(threadIdx.x / 32);
  auto key_lane = [] { const int l = lane_again(); return l % 16 * PK * 16 + l / 16 * 16; };
  auto value_lane = [] { const int l = lane_again(); return (l / 16 * 8 + (l & 3) + (l >> 3 & 1) * 4) * PK * 16 + D + (l & 4) * 2; };
  const int st = uni(p.start[pl.r]), rows = pl.t < rq.full ? ROWS : rq.rest, row0 = pl.t * ROWS;
  const int seq = rq.old + rq.n, mine = w * J * 2, limit = rq.old + row0;
  const bool work = mine < rows;
  const int *row_table = p.table + (size_t)pl.r * p.stride;
  const char *kvh = p.kv + pl.kh * p.head;
  auto load = [&](int c) {
    const int l = lane_again(), q = l % 16, h = l / 16;
    const int base = c * CK + w * CK, to = (c / RCK & 1) * KEYS + w * CK;
    const char *from = base < seq ? kvh + uni(row_table[base >> p.shift]) * p.block + (base & (p.page - 1)) * p.token : nullptr;
    if (base + CK <= seq) {
      const int lane = h * (int)p.token + q * 16;
      load_run<0>((const gchar *)from, (unsigned)lane, (li4 *)&kvl[(to + h) * PK + q], 2 * p.token - PAIR);
    } else {
#pragma clang loop unroll(disable)
      for (int e = h; e < CK; e += 2)
        kvl[(to + e) * PK + q] = base + e < seq ? *(const u4 *)(from + e * p.token + q * 16) : u4{0, 0, 0, 0};
    }
  };
  load(c0);
  constexpr float fold = 64;
  float scale = p.scale * *p.ks / fold;
  asm volatile("" : "+v"(scale));
  h16 qr[J][4];
#pragma unroll
  for (int j = 0; j < J; j++) {
    const int l = lane_again(), q = l % 16, h = l / 16, row = mine + j * 2 + q / 8;
    const char *from = p.q + (long)(st + row0 + row) * p.qrow + (pl.kh * 8 + q % 8) * D * 2 + h * 32;
    u4 raw[4][2] = {};
    if (row < rows)
#pragma unroll
      for (int k = 0; k < 4; k++) raw[k][0] = *(const u4 *)(from + k * 64), raw[k][1] = *(const u4 *)(from + k * 64 + 16);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      U4 o;
      const u4 a = raw[k][0], b = raw[k][1];
      o.a = u4{half2(lo(a.x) * fold, hi(a.x) * fold), half2(lo(a.y) * fold, hi(a.y) * fold), half2(lo(a.z) * fold, hi(a.z) * fold), half2(lo(a.w) * fold, hi(a.w) * fold)};
      o.b = u4{half2(lo(b.x) * fold, hi(b.x) * fold), half2(lo(b.y) * fold, hi(b.y) * fold), half2(lo(b.z) * fold, hi(b.z) * fold), half2(lo(b.w) * fold, hi(b.w) * fold)};
      qr[j][k] = mma_in(o);
    }
  }
  f8 acc[8][J];
  float nref[J], sum[J];
#pragma unroll
  for (int j = 0; j < J; j++) {
    nref[j] = sum[j] = 0;
#pragma unroll
    for (int d = 0; d < 8; d++) acc[d][j] = f8{};
  }
  bool fresh = true;
#pragma clang loop unroll(disable)
  for (int c = c0; c < c1; c = uni(c + RCK)) {
    __builtin_amdgcn_s_wait_asynccnt(0);
    __syncthreads();
    if (c + RCK < c1) load(c + RCK);
    const int keys_left = min(limit + mine + 2 * J, seq) - c * CK, chunks = min(RCK, (keys_left + CK - 1) / CK);
    if (!work || chunks <= 0) continue;
    u2 raw[4][2], vals[8][2];
    lchar *k_at, *v_at;
    auto keys = [&](int half) {
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const u4 x = *(lu4 *)(k_at + (half * 16 * PK + k * 2) * 16);
        raw[k][0] = x.xy, raw[k][1] = x.zw;
      }
    };
    auto values = [&](int d) {
#pragma unroll
      for (int n = 0; n < 2; n++) {
        const i2 x = __builtin_amdgcn_ds_load_tr8_b64_v2i32((li2 *)(v_at + (n * 16 * PK + d) * 16));
        vals[d][n] = u2{(unsigned)x.x, (unsigned)x.y};
      }
    };
    auto first = [&](const u2 *x) { return P8{{widen(x[0].x, x[0].y), widen(x[1].x, x[1].y)}}; };
    int i = 0;
    lchar *const buffer = (lchar *)&kvl[(c / RCK & 1) * KEYS * PK];
    k_at = buffer + key_lane(), v_at = buffer + value_lane();
    keys(0);
    P8 a = first(raw[0]);
    auto chunk = [&]() {
      const int k0 = (c + i) * CK;
      P8 weights[J];
      f2 pair[J];
      float part[J];
      auto allowed = [&](int j, int half) {
        const int l = lane_again();
        return limit + mine + j * 2 + l % 16 / 8 - (k0 + half * 16 + l / 16 * 8);
      };
      auto score = [&](auto number) {
        constexpr int half = decltype(number)::value;
        f8 x[J];
#pragma unroll
        for (int j = 0; j < J; j++) x[j] = f8{};
#pragma unroll
        for (int k = 0; k < 4; k++) step<J>(a, k < 3 ? raw[k + 1] : half ? vals[0] : nullptr, x, [&](int j) { return qr[j][k]; });
        __builtin_amdgcn_s_setprio_inc_wg(2);
        if (!half) {
          FENCE;
          keys(1), values(0), values(1);
          FENCE;
        }
        auto shift = [&](int j) {
#pragma unroll
          for (int e = 0; e < 8; e += 2) {
            const f2 y = __builtin_elementwise_fma(f2{x[j][e], x[j][e + 1]}, f2{scale, scale}, f2{nref[j], nref[j]});
            x[j][e] = y[0], x[j][e + 1] = y[1];
          }
        };
        auto add = [&](int j) {
#pragma unroll
          for (int e = 0; e < 8; e += 2) {
            const f2 y{x[j][e], x[j][e + 1]};
            pair[j] = half || e ? pair[j] + y : y;
          }
        };
        auto to_half = [&](int j) {
          f4v p;
#pragma unroll
          for (int e = 0; e < 8; e += 2) p[e / 2] = __builtin_bit_cast(float, h2{(_Float16)x[j][e], (_Float16)x[j][e + 1]});
          weights[j].v[half] = p;
        };
        shift(0);
#pragma unroll
        for (int t = 0; t < J + 2; t++) {
          FENCE;
          if (t + 1 < J) shift(t + 1);
          if (t < J)
#pragma unroll
            for (int e = 0; e < 8; e++) x[t][e] = __builtin_amdgcn_exp2f(x[t][e]);
          if (t >= 1 && t <= J) add(t - 1);
          if (t >= 2) to_half(t - 2);
          if (t == J && !half) a = first(raw[0]);
        }
        FENCE;
      };
      score(Int<0>{}), score(Int<1>{});
      unsigned over = 0;
#pragma unroll
      for (int j = 0; j < J; j++) part[j] = pair[j][0] + pair[j][1], over |= __builtin_amdgcn_ballot_w32(!(part[j] < 32768.f));
      auto score_again = [&]() {
        bool over = false;
#pragma unroll
        for (int j = 0; j < J; j++) {
          f2 pair{};
#pragma unroll
          for (int half = 0; half < 2; half++) {
            f8 x{};
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const u4 raw = *(lu4 *)(k_at + (half * 16 * PK + k * 2) * 16);
              x = MMA(__builtin_bit_cast(h16, P8{{widen(raw.x, raw.y), widen(raw.z, raw.w)}}), qr[j][k], x);
              asm volatile("" : : : "memory");
            }
            const int last = allowed(j, half);
            f4v p;
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
              const f2 y = __builtin_elementwise_fma(f2{x[e], x[e + 1]}, f2{scale, scale}, f2{nref[j], nref[j]});
              const float a = e > last ? 0.f : __builtin_amdgcn_exp2f(y[0]), b = e + 1 > last ? 0.f : __builtin_amdgcn_exp2f(y[1]);
              pair += f2{a, b};
              p[e / 2] = __builtin_bit_cast(float, h2{(_Float16)a, (_Float16)b});
            }
            weights[j].v[half] = p;
          }
          part[j] = pair[0] + pair[1], over |= !(part[j] < 32768.f);
        }
        return __ballot(over) != 0;
      };
      auto ahead = [&]() {
        FENCE;
#pragma unroll
        for (int d = 2; d < 8; d++) values(d);
        keys(2);
        FENCE;
      };
      ahead();
      const bool cut = k0 + CK - 1 > limit + mine;
      bool redo = over != 0 || fresh || cut;
      float next_sum[J];
#pragma unroll
      for (int j = 0; j < J; j++) next_sum[j] = sum[j] + part[j];
#pragma clang loop unroll(disable)
      for (int tries = 0; __builtin_expect(redo && tries < 9, 0); tries++) {
#pragma unroll
        for (int j = 0; j < 2 * J; j++) asm volatile("" : : "v"(weights[j / 2].v[j % 2]));
        if (tries || !cut) {
        bool again = false;
#pragma unroll
        for (int j = 0; j < J; j++) {
          const float all = part[j] + __shfl_xor(part[j], 16, 32);
          int up = 0;
          const bool low = fresh && all == 0 && k0 <= limit + mine + j * 2 + lane_again() % 16 / 8;
          if (!(all < HUGE_VALF)) up = 96;
          else if (low) up = -96;
          else if (all > 0 && (fresh || all >= 32768.f)) up = (int)(__builtin_bit_cast(unsigned, all) >> 23) - 127 - 8;
          again |= low || !(all < HUGE_VALF);
          nref[j] -= up;
          const float down = __builtin_ldexpf(1.f, -up);
          if (!fresh) {
            sum[j] *= down;
#pragma unroll
            for (int d = 0; d < 8; d++)
#pragma unroll
              for (int e = 0; e < 8; e++) acc[d][j][e] *= down;
          }
        }
        fresh = fresh && __ballot(again) != 0;
        }
        redo = score_again() || fresh;
#pragma unroll
        for (int j = 0; j < J; j++) next_sum[j] = sum[j] + part[j];
        values(1), ahead();
      }
#pragma unroll
      for (int j = 0; j < J; j++) sum[j] = next_sum[j];
#pragma unroll
      for (int d = 0; d < 8; d++) step<J>(a, d < 7 ? vals[d + 1] : raw[0], acc[d], [&](int j) { return __builtin_bit_cast(h16, weights[j]); });
      i = uni(i + 1), k_at += CK * PK * 16, v_at += CK * PK * 16;
    };
#pragma clang loop unroll(disable)
    while (i < chunks) chunk();
  }
  __syncthreads();
  if (!work) return;
  const int lane = lane_again();
#pragma unroll
  for (int j = 0; j < J; j++) {
    const float all = sum[j] + __shfl_xor(sum[j], 16, 32);
    f4 *to = (f4 *)(p.part + ((size_t)piece * (ROWS / 2) + w * J + j) * BLOCK) + lane;
#pragma unroll
    for (int d = 0; d < 8; d++) {
      to[d * 64] = f4{acc[d][j][0], acc[d][j][1], acc[d][j][2], acc[d][j][3]};
      to[d * 64 + 32] = f4{acc[d][j][4], acc[d][j][5], acc[d][j][6], acc[d][j][7]};
    }
    if (lane < 16) *(float2 *)(p.part + ((size_t)piece * (ROWS / 2) + w * J + j) * BLOCK + 2048 + lane * 2) = float2{all, -nref[j]};
  }
}
extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2))) void attention_pieces(Args p) {
  PREFETCH_CODE(attention_join);
  __shared__ u4 kvl[(2 * KEYS + CK) * PK];
  if (uni(threadIdx.x / 32) < 4) __builtin_amdgcn_s_setprio(3); else __builtin_amdgcn_s_setprio(1);
  const int g = blockIdx.x;
  const Total s = total(p);
  auto same = [](const Place &a) { return Place{uni(a.kh), uni(a.r), uni(a.t), uni(a.chunk), uni(a.tile)}; };
  Place at = locate(p, s, begin(p, s, g));
  const Place b = same(locate(p, s, begin(p, s, g + 1)));
#pragma clang loop unroll(disable)
  for (;;) {
    at = same(at);
    if (at.tile > b.tile || at.kh >= p.kvh) break;
    const Req rq(p, at.r);
    if (at.t >= rq.tiles()) {
      at.t = 0, at.r++;
      if (at.r == p.reqs) at.r = 0, at.kh++;
      continue;
    }
    const int hi = at.tile == b.tile ? b.chunk : rq.chunks(at.t), j = rq.tile_j(at.t);
    if (at.chunk < hi) {
      if (j == 4) run<4>(p, kvl, at, rq, at.chunk, hi, g + at.tile);
      else if (j == 2) run<2>(p, kvl, at, rq, at.chunk, hi, g + at.tile);
      else run<1>(p, kvl, at, rq, at.chunk, hi, g + at.tile);
    }
    at.t++, at.tile++, at.chunk = 0;
  }
}
"""
    + JOIN
)


@functools.cache
def _function(source: str, name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(
        hip.hipModuleLoadData(ctypes.byref(module), compile_hip(source)), "module load"
    )
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def prepare(device: torch.device, source: str = _SOURCE) -> None:
    """Compile and load ahead of the first step."""
    for name in ("attention_pieces", "attention_join"):
        _function(source, name, device.index)


def prefill_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    out: torch.Tensor,
    source: str = _SOURCE,
    tile_rows: int = _ROWS,
    threads: int = 256,
) -> None:
    """`q` [rows, heads, 128] BF16, normed."""
    kv_heads, page = kv_cache.shape[1], kv_cache.shape[2]
    heads, rows, requests = _HEADS_PER_KV * kv_heads, q.shape[0], seq_lens.shape[0]
    assert q.dtype == out.dtype == torch.bfloat16
    assert q.shape == out.shape == (rows, heads, _HEAD_DIM)
    assert q.stride()[1:] == (_HEAD_DIM, 1) and out.is_contiguous()
    assert query_start_loc.dtype == seq_lens.dtype == torch.int32
    assert k_scale.dtype == v_scale.dtype == torch.float32
    pieces = GROUPS + kv_heads * (rows // tile_rows + requests)
    part = q.new_empty(pieces, tile_rows * _HEADS_PER_KV, _PART, dtype=torch.float32)
    tensors = (q, kv_cache, block_table, seq_lens, query_start_loc, part, out)
    args = struct.pack(
        "<9Q4q5if",
        *(x.data_ptr() for x in (*tensors, k_scale, v_scale)),
        *kv_cache.stride()[:3],
        q.stride(0) * 2,
        *(kv_heads, page, page.bit_length() - 1, block_table.stride(0)),
        requests,
        scale * 1.4426950408889634,
    )
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    stream = torch.cuda.current_stream(q.device).cuda_stream
    launch = _hip().hipModuleLaunchKernel
    for name, groups, size_of_group in (
        ("attention_pieces", GROUPS, threads),
        ("attention_join", rows * kv_heads, 64),
    ):
        fn = _function(source, name, q.device.index)
        grid = (groups, 1, 1, size_of_group, 1, 1)
        rc = launch(fn, *grid, 0, stream, None, ctypes.addressof(extra))
        _check(rc, name)


def small(rows: int, longest: int) -> bool:
    return rows <= 512 and longest <= 2048


def blocker(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> str | None:
    """Why the kernel cannot run on these tensors, or None."""
    page = kv_cache.shape[2]
    if q.dtype != torch.bfloat16 or q.stride()[1:] != (_HEAD_DIM, 1):
        return f"queries {q.dtype}, strides {q.stride()}"
    if q.shape[1] != _HEADS_PER_KV * kv_cache.shape[1]:
        return f"{q.shape[1]} heads on {kv_cache.shape[1]} KV heads"
    for scale in (k_scale, v_scale):
        if scale.numel() != 1 or scale.dtype != torch.float32:
            return f"cache scales {scale.dtype} {tuple(scale.shape)}"
    if kv_cache.element_size() != 1 or kv_cache.shape[3] != 2 * _HEAD_DIM:
        return f"cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    if kv_cache.stride(3) != 1:
        return f"cache strides {kv_cache.stride()}"
    if page < 32 or page & (page - 1):
        return f"block size {page}"
    if block_table.dtype != torch.int32:
        return f"block table {block_table.dtype}"
    return None
