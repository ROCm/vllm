# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whole-context attention for decode steps from the raw QKV projection: norms, cache write and
attention over runs of keys, one run a wave; then the merge of the runs."""

import ctypes
import functools
import struct

import torch

from .boundary_gfx1250 import _check, _hip, compile_hip
from .draft_attention_gfx1250 import score_bound
from .request_shares_gfx1250 import SHARES
from .window_attention_gfx1250 import COMMON, _launcher, pack_tags

GROUPS = 256
MAX_QUERY_LEN = 8
MAX_REQUESTS = 64
FEW_REQUESTS = 16
_HEAD_DIM = 128
_HEADS_PER_KV = 8
_PART = 130
_CLAIMS = 8 * MAX_REQUESTS * 64

_SOURCE = COMMON + r"""
#ifndef LATE
#define LATE 53
#endif
constexpr int NT = 256, NW = 8, CK = 32, PK = 17, PART = 128;
constexpr int DEPTH = 4;
constexpr int PLACES = 2 * GROUPS, FEW = FEW_REQUESTS;
constexpr int CLAIMED = 6;
constexpr int LEAST = NW / 2;
typedef _Float16 h16 __attribute__((vector_size(32)));
typedef _Float16 h2 __attribute__((vector_size(4)));
typedef float f2 __attribute__((vector_size(8)));
typedef float f4v __attribute__((vector_size(16)));
typedef int i2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(3))) u4 lu4;
typedef __attribute__((address_space(3))) i2 li2;
typedef const __attribute__((address_space(4))) int cint;
typedef const __attribute__((address_space(4))) float cfloat;
struct Args {
  const char *qkv; char *kv; const int *table, *seq, *start; const long *slots;
  const float *qw, *kw; float *part; char *out;
  const float *ks, *vs;
  long block, head, token;
  int heads, kvh, page, shift, stride, reqs, per, ql; float eps, scale;
  Tags tags;
};
""" + SHARES + r"""
__device__ inline int chunks(int old) { return 1 + (old + CK - 1) / CK; }
__device__ inline int *claims(const Args &p, int kh, int r) {
  return (int *)p.part + (size_t)PLACES * 64 * (PART + 2) + (kh * 64 + r) * 64;
}
__device__ inline Shares share(const Args &p) { return share(p, chunks); }
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline unsigned half2(float a, float b) { return __builtin_bit_cast(unsigned, h2{(_Float16)a, (_Float16)b}); }
struct P8 { f4v v[2]; };
__device__ inline f4v widen(unsigned a, unsigned b) {
  return __builtin_bit_cast(f4v, i4{(int)__builtin_amdgcn_cvt_pk_f16_fp8((short)a), (int)__builtin_amdgcn_cvt_pk_f16_fp8((short)(a >> 16)),
                                    (int)__builtin_amdgcn_cvt_pk_f16_fp8((short)b), (int)__builtin_amdgcn_cvt_pk_f16_fp8((short)(b >> 16))});
}
__device__ inline unsigned fp8(float f) {
  const unsigned bits = __builtin_bit_cast(unsigned, f), sign = bits >> 24 & 0x80;
  const float a = fminf(__builtin_fabsf(f), 448.f);
  unsigned b = __builtin_bit_cast(unsigned, a);
  if (a < 0x1p-6f) b = __builtin_bit_cast(unsigned, a + 16384.f) - 0x46800000u;
  else b = (b - (120u << 23) + 0x7ffffu + (b >> 20 & 1)) >> 20;
  return b | sign;
}
__device__ inline unsigned fp8x4(const float *v, float by) {
  return fp8(v[0] * by) | fp8(v[1] * by) << 8 | fp8(v[2] * by) << 16 | fp8(v[3] * by) << 24;
}
#define ORDER(x, y) asm volatile("" : "+v"(x), "+v"(y))
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_f16(0, a, 0, b, 0, c, 0, 0)
#define FENCE __builtin_amdgcn_sched_barrier(0)
template <int J, class B> __device__ inline void step(P8 &a, u2 *next, f8 *c, B b) {
  const h16 now = __builtin_bit_cast(h16, a);
  if constexpr (J == 1) {
    c[0] = MMA(now, b(0), c[0]);
    if (!next) return;
    ORDER(c[0], next[0]);
#pragma unroll
    for (int n = 0; n < 2; n++) a.v[n] = widen(next[n].x, next[n].y);
    return;
  }
  constexpr int first = J == 4 ? 1 : 0, per = J == 4 ? 3 : 4;
  int wide[8], n = 0;
#pragma unroll
  for (int j = 0; j < J; j++) {
    c[j] = MMA(now, b(j), c[j]);
    if (!next || j < first) continue;
    FENCE;
#pragma unroll
    for (int k = 0; k < per; k++) {
      if (n == 8) break;
      const unsigned from = n & 2 ? next[n / 4].y : next[n / 4].x;
      wide[n] = (int)__builtin_amdgcn_cvt_pk_f16_fp8((short)(n & 1 ? from >> 16 : from));
      n++;
    }
    FENCE;
  }
  if (!next) return;
#pragma unroll
  for (int k = 0; k < 2; k++) a.v[k] = __builtin_bit_cast(f4v, i4{wide[4 * k], wide[4 * k + 1], wide[4 * k + 2], wide[4 * k + 3]});
}
constexpr unsigned EMPTY = 0xffffffffu;
__device__ inline void norm4(u2 raw, f4 weight, float eps, float *v) {
  v[0] = lo(raw.x), v[1] = hi(raw.x), v[2] = lo(raw.y), v[3] = hi(raw.y);
  float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int n = 16; n; n >>= 1) s += __shfl_xor(s, n, 32);
  const float r = __builtin_amdgcn_rsqf(s / D + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = bf(v[i] * (r * weight[i]));
}
template <int J, bool SUMS> __device__ inline void parts(const Args &p) {
  __shared__ u4 ring[NW * DEPTH * CK * PK];
  __shared__ u4 queries[2][J * 16 * PK];
  __shared__ float2 ends[J * 16][NW];
  const int w = uni(threadIdx.x / 32);
  const unsigned l0 = threadIdx.x % 32;
  if (w < 4) __builtin_amdgcn_s_setprio(3); else __builtin_amdgcn_s_setprio(1);
  mark_other(p.tags);
  const int id = p.kvh == 2 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int kh = p.kvh == 2 ? id >> 2 & 1 : id / p.per, rank = p.kvh == 2 ? id / 8 * 4 + id % 4 : id % p.per;
  const Shares shares = share(p);
  const bool spread = SUMS && shares.used > p.per * NW / 2;
  const int g = !spread ? rank : rank < p.per / 2 ? 2 * rank : 2 * rank - p.per + 1, begins = g * NW;
  const Plan one = shares.pick(shares.at(begins));
  if (one.r < 0) return;
  const int group = kh * p.per + g;
  const int cut = min(one.first + one.waves - begins, NW);
  const Plan two = cut < NW ? shares.pick(shares.at(begins + cut)) : Plan{-1};
  const int teams = two.r < 0 ? 1 : 2, team = w < cut ? 0 : 1;
  const Plan pl = team ? two : one;
  const int waves = pl.waves, line = chunks(pl.old);
  int early = 256, late = 256;
  if (spread && pl.r >= 0) {
    const int each = line * 16 / waves, less = LATE / 2 < each * 3 / 4 ? LATE / 2 : each * 3 / 4;
    early += 256 * less / each, late -= 256 * less / each;
  }
  auto odd = [](int k) { return k / (2 * NW) * NW + max(k % (2 * NW) - NW, 0); };
  auto weight_before = [&](int k) {
    const int slow = odd(pl.first + k) - odd(pl.first);
    return (long)(k - slow) * early + (long)slow * late;
  };
  int c0 = 0, c1 = 0;
  const int pool = pl.r >= 0 && line >= 16 * waves ? line * CLAIMED / 100 : 0, own = line - pool;
  if (pl.r >= 0) {
    const long weights_all = weight_before(waves);
    auto begin = [&](int k) { return (int)((own * weight_before(k) + weights_all - 1) / weights_all); };
    const int mine = begins + w - pl.first;
    c0 = uni(begin(mine)), c1 = uni(begin(mine + 1));
  }
  const char *kvh = p.kv + kh * p.head;
  cint *row_table = (cint *)(p.table + (size_t)(pl.r < 0 ? 0 : pl.r) * p.stride);
  const int key_lane = l0 % 16 * PK * 16 + l0 / 16 * 16;
  const int value_lane = (l0 / 16 * 8 + (l0 & 3) + (l0 >> 3 & 1) * 4) * PK * 16 + D + (l0 & 4) * 2;
  auto place = [&](int c) { return (w * DEPTH + (unsigned)c % DEPTH) * CK; };
  auto place_at = [&](int c) {
    int at = uni(place(c) * PK * 16);
    asm volatile("" : "+s"(at));
    return at;
  };
  struct Run { const char *from; unsigned to; };
  const unsigned ring_at = (unsigned)(unsigned long)(__attribute__((address_space(3))) u4 *)ring;
  auto find = [&](int c) {
    const unsigned base = (c - 1) * CK;
    return Run{kvh + row_table[base >> p.shift] * p.block + (base & (p.page - 1)) * p.token, ring_at + place_at(c)};
  };
  auto load = [&](const Run &run) { load_chunk(run.from, run.to, p.token); };
  const float k_scale = *(cfloat *)p.ks, v_scale = *(cfloat *)p.vs;
  const f4 q_weight = ((const f4 *)p.qw)[l0], k_weight = ((const f4 *)p.kw)[l0];
  const bool beside = SUMS || p.tags.gate;
  const size_t cols = (size_t)(p.heads + 2 * p.kvh) * D * 2;
  constexpr float fold = 64;
  const float scale = p.scale * k_scale / fold;
  auto prepare = [&]() {
#pragma clang loop unroll(disable)
    for (int m = 0; m < teams; m++) {
      const Plan &rq = m ? two : one;
      const int st = uni(rq.st), n = uni(rq.n), begin = uni(rq.first) - begins;
      const bool fills = begin >= 0 && w < n;
      u2 raw[2 * J + 2];
      const int slot = fills ? (int)p.slots[st + w] : -1;
      if (SUMS) {
        const long words = cols / 2;
        load_parts((const float *)p.qkv, words, raw, [&](int k) -> long {
          if (k >= 2 * J) return fills ? (st + w) * words + (p.heads + kh + (k > 2 * J) * p.kvh) * D : -1;
          const int x = w * 2 * J + k, row = x / 8;
          return row < n ? (st + row) * words + (kh * 8 + x % 8) * D : -1;
        });
      } else {
#pragma unroll
        for (int k = 0; k < 2 * J; k++) {
          const int x = w * 2 * J + k, row = x / 8;
          raw[k] = row < n ? get_dev(p.qkv + (st + row) * cols + (kh * 8 + x % 8) * D * 2 + l0 * 8) : u2{0, 0};
        }
        raw[2 * J] = raw[2 * J + 1] = u2{0, 0};
        if (fills) {
          const char *row = p.qkv + (st + w) * cols + (p.heads + kh) * D * 2 + l0 * 8;
          raw[2 * J] = get_dev(row), raw[2 * J + 1] = get_dev(row + p.kvh * D * 2);
        }
      }
#pragma unroll
      for (int k = 0; k < 2 * J; k++) {
        float v[4];
        norm4(raw[k], q_weight, p.eps, v);
        ((u2 *)&queries[m][(w * 2 * J + k) * PK])[l0] = u2{half2(v[0] * fold, v[1] * fold), half2(v[2] * fold, v[3] * fold)};
      }
      if (begin < 0) continue;
      unsigned k = 0, v = 0;
      if (fills) {
        const u2 raw_k = raw[2 * J], raw_v = raw[2 * J + 1];
        float x[4] = {lo(raw_v.x), hi(raw_v.x), lo(raw_v.y), hi(raw_v.y)};
        v = fp8x4(x, 1.f / v_scale);
        norm4(raw_k, k_weight, p.eps, x);
        k = fp8x4(x, 1.f / k_scale);
        if (slot >= 0) {
          unsigned *to = (unsigned *)(p.kv + (slot >> p.shift) * p.block + kh * p.head + (slot & (p.page - 1)) * p.token);
          to[l0] = k;
          to[l0 + 32] = v;
        }
      }
#pragma unroll
      for (int s = 0; s < CK; s += NW) {
        unsigned *to = (unsigned *)&ring[(begin * DEPTH * CK + w + s) * PK];
        to[l0] = s ? 0 : k, to[l0 + 32] = s ? 0 : v;
      }
    }
  };
#pragma clang loop unroll(disable)
  for (int c = c0 ? c0 : 1; c < c1 && c < c0 + DEPTH - 1; c = uni(c + 1)) {
    load(find(c));
  }
  if (beside) {
    const Plan &other = teams > 1 ? two : one;
    const int from = min(one.st, other.st), to = max(one.st + one.n, other.st + other.n);
    wait_qkv(p.tags.gate, p.kvh, kh, from, to - from);
  }
  prepare();
  lds_barrier();
  h16 qr[J][4];
#pragma unroll
  for (int j = 0; j < J; j++)
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const u4 *b = &queries[team][(j * 16 + l0 % 16) * PK + k * 4 + l0 / 16 * 2];
      qr[j][k] = __builtin_bit_cast(h16, U4{b[0], b[1]});
    }
  f8 acc[8][J];
  float ref[J], sum[J];
#pragma unroll
  for (int j = 0; j < J; j++) ref[j] = -HUGE_VALF, sum[j] = 0;
  P8 weights[J];
  float part[J];
  int slot = 0, last_key = 0, last_row = 0;
  int slot_at = 0;
  auto from_slot = [&](int n) { return (char *)ring + slot_at + n; };
  auto key = [&](int half, int k) { return *(lu4 *)(from_slot((half * 16 * PK + k * 2) * 16) + key_lane); };
  auto hidden = [&](int j, int half, int e) {
    const unsigned l = lane_again();
    return half * 16 + (int)(l / 16 * 8) + e > last_key + last_row * (j * 2 + (int)(l % 16 / 8));
  };
  auto wait_for = [&](int c) {
    const int later = c1 - 1 - c;
    if (later <= 0) CHUNKS_LEFT(0);
    else if (later == 1) CHUNKS_LEFT(1);
    else CHUNKS_LEFT(2);
  };
  auto show = [&](int c, int at) {
    slot = place(at), slot_at = place_at(at), last_key = CK, last_row = 0;
    if (c == 0) last_key = 0, last_row = 1;
    else if (c * CK > pl.old) {
      last_key = pl.old - (c - 1) * CK - 1;
#pragma clang loop unroll(disable)
      for (int e = lane_again() / 16; e < CK; e += 2)
        if (e > last_key) ring[(slot + e) * PK + lane_again() % 16] = u4{0, 0, 0, 0};
    }
    return last_key < CK;
  };
  auto open = [&](int c) {
    wait_for(c);
    return show(c, c);
  };
  auto fetch = [&](int half, u2 (*keys)[2]) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const u4 raw = key(half, k);
      keys[k][0] = raw.xy, keys[k][1] = raw.zw;
    }
  };
  auto product = [&](u2 (*keys)[2], f8 *x, bool cut, int half) {
#pragma unroll
    for (int j = 0; j < J; j++) x[j] = f8{};
    P8 a{{widen(keys[0][0].x, keys[0][0].y), widen(keys[0][1].x, keys[0][1].y)}};
#pragma unroll
    for (int k = 0; k < 4; k++) step<J>(a, k < 3 ? keys[k + 1] : nullptr, x, [&](int j) { return qr[j][k]; });
    __builtin_amdgcn_s_setprio_inc_wg(2);
    if (cut)
#pragma unroll
      for (int j = 0; j < J; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) x[j][e] = hidden(j, half, e) ? -HUGE_VALF : x[j][e];
  };
  auto powers = [&](f8 *x) {
    float by = scale;
    asm volatile("" : "+v"(by));
#pragma unroll
    for (int j = 0; j < J; j++)
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const f2 y = __builtin_elementwise_fma(f2{x[j][e], x[j][e + 1]}, f2{by, by}, f2{-ref[j], -ref[j]});
        x[j][e] = y[0], x[j][e + 1] = y[1];
      }
#pragma unroll
    for (int j = 0; j < J; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) x[j][e] = __builtin_amdgcn_exp2f(x[j][e]);
  };
  auto keep = [&](f8 *x, f2 *pair, int half) {
#pragma unroll
    for (int j = 0; j < J; j++) {
      f4v o;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        pair[j] += f2{x[j][e], x[j][e + 1]};
        o[e / 2] = __builtin_bit_cast(float, h2{(_Float16)x[j][e], (_Float16)x[j][e + 1]});
      }
      weights[j].v[half] = o;
    }
  };
  auto near_end = [&](f2 *pair) {
    bool over = false;
#pragma unroll
    for (int j = 0; j < J; j++) part[j] = pair[j][0] + pair[j][1], over |= part[j] >= 32768.f;
    return __ballot(over) != 0;
  };
  auto first_score = [&](bool cut) {
    f8 x[2][J];
    f2 pair[J] = {};
#pragma unroll
    for (int half = 0; half < 2; half++) {
      u2 keys[4][2];
      fetch(half, keys);
      product(keys, x[half], cut, half);
    }
#pragma unroll
    for (int j = 0; j < J; j++) {
      float m = x[0][j][0];
#pragma unroll
      for (int e = 1; e < 16; e++) m = fmaxf(m, x[e / 8][j][e % 8]);
      m = fmaxf(m, __shfl_xor(m, 16, 32));
      ref[j] = __builtin_floorf(m * scale) + 2.f;
    }
#pragma unroll
    for (int half = 0; half < 2; half++) powers(x[half]), keep(x[half], pair, half);
    near_end(pair);
  };
  auto score = [&](bool cut, auto next) {
    f2 pair[J] = {};
    u2 keys[4][2];
    fetch(0, keys);
    next();
#pragma unroll
    for (int half = 0; half < 2; half++) {
      f8 x[J];
      product(keys, x, cut, half);
      powers(x);
#pragma unroll
      for (int j = 0; j < J - 1; j++) ORDER(x[J - 1], x[j]);
      keep(x, pair, half);
      if (!half) fetch(1, keys);
    }
    return near_end(pair);
  };
  auto raise = [&](bool cut) {
    float m[J];
#pragma unroll
    for (int j = 0; j < J; j++) m[j] = -HUGE_VALF;
#pragma unroll
    for (int half = 0; half < 2; half++) {
      u2 keys[4][2];
      f8 x[J];
      fetch(half, keys);
      product(keys, x, cut, half);
#pragma unroll
      for (int j = 0; j < J; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) m[j] = fmaxf(m[j], x[j][e]);
    }
#pragma unroll
    for (int j = 0; j < J; j++) {
      const float now = fmaxf(ref[j], __builtin_floorf(fmaxf(m[j], __shfl_xor(m[j], 16, 32)) * scale) - 4.f);
      const float down = __builtin_amdgcn_exp2f(ref[j] - now);
      ref[j] = now, sum[j] *= down;
#pragma unroll
      for (int d = 0; d < 8; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) acc[d][j][e] *= down;
    }
  };
  auto add = [&]() {
    u2 vals[8][2];
#pragma unroll
    for (int j = 0; j < J; j++) sum[j] += part[j];
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
      for (int n = 0; n < 2; n++) {
        const i2 x = __builtin_amdgcn_ds_load_tr8_b64_v2i32((li2 *)(from_slot((n * 16 * PK + d) * 16) + value_lane));
        vals[d][n] = u2{(unsigned)x.x, (unsigned)x.y};
      }
    P8 v{{widen(vals[0][0].x, vals[0][0].y), widen(vals[0][1].x, vals[0][1].y)}};
#pragma unroll
    for (int d = 0; d < 8; d++) step<J>(v, d < 7 ? vals[d + 1] : nullptr, acc[d], [&](int j) { return __builtin_bit_cast(h16, weights[j]); });
    __builtin_amdgcn_s_setprio_inc_wg(2);
  };
  if (c0 < c1) {
    const bool cut = open(c0);
    if (c0 + DEPTH - 1 < c1) {
      load(find(c0 + DEPTH - 1));
    }
    first_score(cut);
  }
#pragma unroll
  for (int d = 0; d < 8; d++)
#pragma unroll
    for (int j = 0; j < J; j++) acc[d][j] = f8{};
  int c = c0;
  if (c0 < c1) add(), c++;
#pragma clang loop unroll(disable)
  for (; c + DEPTH - 1 < c1; c = uni(c + 1)) {
    const Run run = find(c + DEPTH - 1);
    static_assert(DEPTH == 4);
    CHUNKS_LEFT(2);
    slot = place(c), slot_at = place_at(c), last_key = CK, last_row = 0;
    bool first = true;
    auto next = [&]() {
      if (first) load(run);
    };
#pragma clang loop unroll(disable)
    while (__builtin_expect(score(false, next), 0)) raise(false), first = false;
    add();
  }
  int id0 = c < c1 ? c : -1, id1 = c + 1 < c1 ? c + 1 : -1, id2 = c + 2 < c1 ? c + 2 : -1;
  bool asks = pool > 0;
  int asked = 0;
  auto ask = [&]() {
    int v = 0;
    if (threadIdx.x % 32 == 0) v = __hip_atomic_fetch_add(claims(p, kh, pl.r), 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    asked = v;
  };
  if (asks) ask();
#pragma clang loop unroll(disable)
  for (int at = c; id0 >= 0; at = uni(at + 1)) {
    int id3 = -1;
    if (asks) {
      const int got = uni(asked);
      asks = got < pool;
      if (asks) id3 = own + got, ask();
    }
    const int later = (id1 >= 0) + (id2 >= 0);
    if (later == 0) CHUNKS_LEFT(0);
    else if (later == 1) CHUNKS_LEFT(1);
    else CHUNKS_LEFT(2);
    const bool cut = show(id0, at);
    bool first = id3 >= 0;
    const Run run = first ? Run{find(id3).from, ring_at + place_at(at + 3)} : Run{};
    auto next = [&]() {
      if (first) load(run);
    };
#pragma clang loop unroll(disable)
    while (__builtin_expect(score(cut, next), 0)) raise(cut), first = false;
    add();
    id0 = id1, id1 = id2, id2 = id3;
  }
  const unsigned lane = lane_again(), q = lane % 16, h = lane / 16;
  constexpr int OWN = DEPTH * CK * PK;
  static_assert(OWN >= 16 * J * 32);
  f4 *meet = (f4 *)ring;
#pragma unroll
  for (int j = 0; j < J; j++) {
    const float all = sum[j] + __shfl_xor(sum[j], 16, 32);
    if (!h) ends[j * 16 + q][w] = float2{ref[j], all};
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const unsigned c = d * 2 + e;
        meet[w * OWN + (c * J + j) * 32 + (c ^ q) * 2 + h] = f4{acc[d][j][e * 4], acc[d][j][e * 4 + 1], acc[d][j][e * 4 + 2], acc[d][j][e * 4 + 3]};
      }
  }
  lds_barrier();
  constexpr int Q = 2 * J, V = (Q + 3) / 4;
  const int mine = w * Q;
#pragma clang loop unroll(disable)
  for (int m = 0; m < teams; m++) {
    const int n = uni((m ? two : one).n), place = group * 2 + m;
    const bool counts = m ? (int)lane % 8 >= cut : (int)lane % 8 < cut;
    float factor[V], top[V], all[V];
#pragma unroll
    for (int i = 0; i < V; i++) {
      const float2 e = counts ? ends[(mine + i * 4 + lane / 8) % (J * 16)][lane % 8] : float2{-HUGE_VALF, 0.f};
      top[i] = e.x;
#pragma unroll
      for (int k = 4; k; k >>= 1) top[i] = fmaxf(top[i], __shfl_xor(top[i], k, 32));
      factor[i] = e.x > -HUGE_VALF ? __builtin_amdgcn_exp2f(e.x - top[i]) : 0.f;
      all[i] = e.y * factor[i];
#pragma unroll
      for (int k = 4; k; k >>= 1) all[i] += __shfl_xor(all[i], k, 32);
    }
    f4 o[Q] = {}, got[Q][NW];
#pragma unroll
    for (int y = 0; y < Q; y++) {
      const unsigned query = mine + y, c = lane / 4 * 2 + lane % 2;
      const f4 *from = meet + (c * J + query / 16) * 32 + (c ^ query % 16) * 2 + lane / 2 % 2;
#pragma unroll
      for (int k = 0; k < NW; k++) got[y][k] = from[k * OWN];
    }
    asm volatile("" : : : "memory");
#pragma unroll
    for (int k = 0; k < NW; k++) {
      if (m ? k < cut : k >= cut) continue;
#pragma unroll
      for (int y = 0; y < Q; y++) o[y] += got[y][k] * uni_lane(factor[y / 4], y % 4 * 8 + k);
    }
#pragma unroll
    for (int y = 0; y < Q; y++)
      if ((mine + y) / 8 < n) store_dev(p.part + ((size_t)place * 64 + mine + y) * PART + lane * 4, __builtin_bit_cast(u4, o[y]));
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
#pragma unroll
    for (int i = 0; i < V; i++) {
      const int y = i * 4 + lane / 8;
      if (lane % 8 || y >= Q || (mine + y) / 8 >= n) continue;
      const u2 end = __builtin_bit_cast(u2, float2{top[i], all[i]});
      asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"(p.part + (size_t)PLACES * 64 * PART + ((size_t)(mine + y) * PLACES + place) * 2), "v"(end) : "memory");
    }
  }
}
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
KERNEL void attention_parts1(Args p) { PREFETCH_CODE(attention_parts2); parts<1, false>(p); }
KERNEL void attention_parts2(Args p) { PREFETCH_CODE(attention_parts4); parts<2, false>(p); }
KERNEL void attention_parts4(Args p) { PREFETCH_CODE(attention_parts1_sums); parts<4, false>(p); }
KERNEL void attention_parts1_sums(Args p) { PREFETCH_CODE(attention_parts2_sums); parts<1, true>(p); }
KERNEL void attention_parts2_sums(Args p) { PREFETCH_CODE(attention_parts4_sums); parts<2, true>(p); }
KERNEL void attention_parts4_sums(Args p) { PREFETCH_CODE(attention_merge); parts<4, true>(p); }

template <int N> struct Int { static constexpr int value = N; };
extern "C" __global__ __launch_bounds__(128) void attention_merge(Args p) {
  PREFETCH_CODE(attention_merge_many);
  __shared__ float weight[128], seen[2][4];
  __shared__ f4 four[4][32];
  const int t = threadIdx.x, l = t % 32, w = uni(t / 32);
  const int id = p.heads == 16 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int row = id / p.heads, head = p.heads == 16 ? (id >> 2 & 1) * 8 + (id >> 3 & 1) * 4 + id % 4 : id % p.heads;
  const Shares shares = share(p);
  const Plan pl = shares.pick(of_row(shares, row));
  auto finish = [&]() {
    if (!p.tags.done) return;
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    if (!l) tag_add(p.tags.done + row * 32);
  };
  if (p.tags.clear && t == 0 && head == 0)
    tag_store(p.tags.clear + row * 32, 0u);
  if (pl.r < 0) {
    if (p.tags.marks && !w && row < p.start[p.reqs]) {
      const long words = (long)(p.heads + 2 * p.kvh) * D;
      u2 unused[2];
      load_parts((const float *)p.qkv, words, unused, [&](int i) -> long {
        return !i ? row * words + head * D : head < 2 * p.kvh ? row * words + (p.heads + head) * D : -1;
      });
      if (t < 16) store_dev(p.out + ((size_t)row * p.heads + head) * D * 2 + t * 16, u4{0, 0, 0, 0});
    }
    if (!w) finish();
    return;
  }
  const int query = (row - pl.st) * 8 + head % 8;
  const int second = pl.first % NW ? 1 : 0, splits = (pl.first + pl.waves - 1) / NW - pl.first / NW + 1;
  const size_t place = (size_t)(head / 8 * p.per + pl.first / NW) * 2;
  const char *ends = (const char *)(p.part + (size_t)PLACES * 64 * PART + ((size_t)query * PLACES + place + t * 2 + (t ? 0 : second)) * 2);
  const char *from = (const char *)(p.part + (place * 64 + query) * PART);
  constexpr long STEP = 64 * PART * 4;
  Deadline wait;
  u2 end{0xff800000u, 0};
#pragma clang loop unroll(disable)
  for (;;) {
    if (t < splits) end = get_dev(ends);
    if (!__ballot(end.x == EMPTY || end.y == EMPTY)) break;
    wait.check();
  }
  const float2 e = __builtin_bit_cast(float2, end);
  float s = e.y, top = e.x;
#pragma unroll
  for (int k = 16; k; k >>= 1) top = fmaxf(top, __shfl_xor(top, k, 32));
  if (!l) seen[0][w] = top;
  __syncthreads();
  top = fmaxf(fmaxf(seen[0][0], seen[0][1]), fmaxf(seen[0][2], seen[0][3]));
  const float f = __builtin_amdgcn_exp2f(e.x - top);
  weight[t] = f;
  s *= f;
#pragma unroll
  for (int k = 16; k; k >>= 1) s += __shfl_xor(s, k, 32);
  if (!l) seen[1][w] = s;
  const int mine = (splits + 3 - w) / 4;
  auto add = [&](auto most) {
    constexpr int M = decltype(most)::value;
    f4 v[M], acc{0, 0, 0, 0};
    const unsigned lane = lane_again() * 16;
#pragma unroll
    for (int k = 0; k < M; k++) {
      const int part = uni(k < mine ? w + 4 * k : splits - 1);
      const long at = STEP * (part * 2 + (part ? 0 : second));
      v[k] = __builtin_bit_cast(f4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)(from + at + lane), __ATOMIC_RELAXED, "agent"));
    }
    lds_barrier();
    const float factors = l < mine ? weight[w + 4 * l] : 0.f;
#pragma unroll
    for (int k = 0; k < M; k++) acc += v[k] * uni_lane(factors, k);
    return acc;
  };
  f4 acc = splits <= 8 ? add(Int<2>{}) : splits <= 32 ? add(Int<8>{}) : add(Int<32>{});
  four[w][l] = acc;
  if (query == 0 && t == 0) *claims(p, head / 8, pl.r) = 0;
  if (t < splits) *(u2 *)ends = u2{EMPTY, EMPTY};
  lds_barrier();
  if (w) return;
  acc = (four[0][l] + four[1][l]) + (four[2][l] + four[3][l]);
  acc *= *p.vs / ((seen[1][0] + seen[1][1]) + (seen[1][2] + seen[1][3]));
  const u2 o{pack(acc.x, acc.y), pack(acc.z, acc.w)};
  asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"((u2 *)(p.out + ((size_t)row * p.heads + head) * D * 2) + l), "v"(o) : "memory");
  finish();
}
extern "C" __global__ __launch_bounds__(256) void attention_merge_many(Args p) {
  PREFETCH_CODE(code_end);
  const int t = threadIdx.x, l = t % 32, w = uni(t / 32);
  const int id = p.kvh == 2 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int row = p.kvh == 2 ? id / 8 * 4 + id % 4 : id / p.kvh, kh = p.kvh == 2 ? id >> 2 & 1 : id % p.kvh, head = kh * 8 + w;
  if (row >= p.start[p.reqs]) return;
  const Shares shares = share(p);
  const Plan pl = shares.pick(of_row(shares, row));
  if (pl.r < 0) {
    if (p.tags.marks) {
      const long words = (long)(p.heads + 2 * p.kvh) * D;
      u2 unused[2];
      load_parts((const float *)p.qkv, words, unused, [&](int i) -> long {
        return !i ? row * words + head * D : head < 2 * p.kvh ? row * words + (p.heads + head) * D : -1;
      });
      if (l < 16) store_dev(p.out + ((size_t)row * p.heads + head) * D * 2 + l * 16, u4{0, 0, 0, 0});
    }
    return;
  }
  const int query = (row - pl.st) * 8 + w;
  const int second = pl.first % NW ? 1 : 0, splits = (pl.first + pl.waves - 1) / NW - pl.first / NW + 1;
  const size_t place = (size_t)(kh * p.per + pl.first / NW) * 2;
  const char *ends = (const char *)(p.part + (size_t)PLACES * 64 * PART + ((size_t)query * PLACES + place) * 2);
  const char *from = (const char *)(p.part + (place * 64 + query) * PART) + l * 16;
  constexpr long STEP = 64 * PART * 4;
  auto at = [&](int part) { return part * 2 + (part ? 0 : second); };
  constexpr int SETS = 4;
  float2 e[SETS];
  float top = -HUGE_VALF, s = 0;
#pragma unroll
  for (int k = 0; k < SETS; k++) {
    e[k] = float2{-HUGE_VALF, 0};
    if (k * 32 >= splits) continue;
    const int part = l + 32 * k;
    Deadline wait;
    u2 end{0xff800000u, 0};
#pragma clang loop unroll(disable)
    for (;;) {
      if (part < splits) end = get_dev(ends + at(part) * 8);
      if (!__ballot(end.x == EMPTY || end.y == EMPTY)) break;
      wait.check();
    }
    e[k] = __builtin_bit_cast(float2, end);
    if (part < splits) *(u2 *)(ends + at(part) * 8) = u2{EMPTY, EMPTY};
    top = fmaxf(top, e[k].x);
  }
  if (query == 0 && l == 0) *claims(p, kh, pl.r) = 0;
#pragma unroll
  for (int k = 16; k; k >>= 1) top = fmaxf(top, __shfl_xor(top, k, 32));
  f4 acc{0, 0, 0, 0};
#pragma unroll
  for (int k = 0; k < SETS; k++) {
    if (k * 32 >= splits) continue;
    const float f = l + 32 * k < splits ? __builtin_amdgcn_exp2f(e[k].x - top) : 0.f;
    s += e[k].y * f;
#pragma clang loop unroll(disable)
    for (int c = 0; c < 32 && k * 32 + c < splits; c += 8) {
      f4 v[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int part = min(k * 32 + c + i, splits - 1);
        v[i] = __builtin_bit_cast(f4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)(from + STEP * at(part)), __ATOMIC_RELAXED, "agent"));
      }
#pragma unroll
      for (int i = 0; i < 8; i++) acc += v[i] * uni_lane(f, c + i);
    }
  }
#pragma unroll
  for (int k = 16; k; k >>= 1) s += __shfl_xor(s, k, 32);
  acc *= *p.vs / s;
  const u2 o{pack(acc.x, acc.y), pack(acc.z, acc.w)};
  asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"((u2 *)(p.out + ((size_t)row * p.heads + head) * D * 2) + l), "v"(o) : "memory");
}
CODE_END
"""
_SOURCE = _SOURCE.replace("GROUPS", str(GROUPS)).replace("FEW_REQUESTS", str(FEW_REQUESTS))


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


@functools.cache
def _parts(device: torch.device) -> torch.Tensor:
    size = 2 * GROUPS * 64 * _PART
    parts = torch.full((size + _CLAIMS,), -1, dtype=torch.int32, device=device)
    parts[size:] = 0
    return parts


def prepare(device: torch.device) -> None:
    """Compile, load and allocate outside of graph capture."""
    for tiles in (1, 2, 4):
        _function(f"attention_parts{tiles}", device.index)
        _function(f"attention_parts{tiles}_sums", device.index)
    for name in ("attention_merge", "attention_merge_many"):
        _function(name, device.index)
    _parts(device)


def global_attention(
    qkv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_query_len: int,
    slot_mapping: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    gate: torch.Tensor | None = None,
    done: tuple | None = None,
    output: tuple | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`qkv` [rows, (8 + 1 + 1) * KV heads * 128] before the norms."""
    kv_heads, page = kv_cache.shape[1], kv_cache.shape[2]
    heads = _HEADS_PER_KV * kv_heads
    requests = seq_lens.shape[0]
    sums, marks = output is not None, None
    rows = output[0] if sums else qkv.shape[0]
    assert qkv.is_contiguous()
    assert qkv.dtype == (torch.int32 if sums else torch.bfloat16)
    assert qkv.shape[-1] == (heads + 2 * kv_heads) * _HEAD_DIM
    assert query_start_loc.dtype == seq_lens.dtype == torch.int32
    assert slot_mapping.dtype == torch.int64
    for w in (q_weight, k_weight, k_scale, v_scale):
        assert w.dtype == torch.float32
    if sums:
        assert out is None
        _, out, marks = output
    elif out is None:
        out = qkv.new_empty(rows, heads * _HEAD_DIM)
    else:
        assert out.shape == (rows, heads * _HEAD_DIM) and out.is_contiguous()
        assert out.dtype == torch.bfloat16
    per = GROUPS // kv_heads
    assert per <= 128, "the merge reads up to 128 parts"
    assert kv_heads <= 8, "counts of claimed chunks"
    beside = sums or gate is not None
    assert requests <= MAX_REQUESTS or not beside
    assert min(requests, MAX_REQUESTS) <= per, "a request has LEAST waves or more"
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    launch = _launcher()
    tiles = 1 if max_query_len <= 2 else 2 if max_query_len <= 4 else 4
    for at in range(0, requests, MAX_REQUESTS):
        tensors = (qkv, kv_cache, block_table[at:], seq_lens[at:], query_start_loc[at:])
        tensors += (slot_mapping, q_weight, k_weight, _parts(qkv.device), out)
        tensors += (k_scale, v_scale)
        args = struct.pack(
            "<12Q3q8i2f",
            *(x.data_ptr() for x in tensors),
            *kv_cache.stride()[:3],
            *(heads, kv_heads, page, page.bit_length() - 1, block_table.stride(0)),
            *(min(requests - at, MAX_REQUESTS), per, max_query_len),
            *(eps, scale * 1.4426950408889634),
        )
        args += pack_tags(gate, done, marks, per * kv_heads)
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        parts = f"attention_parts{tiles}{'_sums' if sums else ''}"
        merge = ("attention_merge", rows * heads, 128)
        if requests > FEW_REQUESTS and done is None:
            merge = ("attention_merge_many", -(-rows * kv_heads // 8) * 8, 256)
        for name, groups, threads in (
            (parts, per * kv_heads, 256),
            merge,
        ):
            fn = _function(name, qkv.device.index)
            grid = (groups * threads, 1, 1, threads, 1, 1)
            overlap = int(beside or name != parts)
            rc = launch(
                fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, overlap
            )
            _check(rc, name)
    return out


def fp16_blocker(
    q_weight: torch.Tensor, k_weight: torch.Tensor, scale: float
) -> str | None:
    query = q_weight.abs().max().item() * _HEAD_DIM**0.5 * 64
    if not query < torch.finfo(torch.float16).max:
        return f"queries to {query:.0f} in FP16"
    jump = 2 * score_bound(q_weight, k_weight, scale)
    return None if jump < 800 else f"scores that differ by 2^{jump:.0f}"


def blocker(kv_cache: torch.Tensor, block_table: torch.Tensor) -> str | None:
    """Why the kernel cannot run on this cache and batch, or None."""
    page = kv_cache.shape[2]
    if kv_cache.element_size() != 1 or kv_cache.shape[3] != 2 * _HEAD_DIM:
        return f"cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    if kv_cache.stride(3) != 1:
        return f"cache strides {kv_cache.stride()}"
    if page < 32 or page & (page - 1):
        return f"block size {page}"
    if block_table.dtype != torch.int32:
        return f"block table {block_table.dtype}"
    return None
