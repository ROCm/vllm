# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Attention for decode steps from the raw projection [Q | K | V | gate] to gated heads: norms,
rotation, cache write and attention over runs of keys; then the merge of the runs. Window and
whole-context layers."""

import ctypes
import functools
import os
import struct

import torch

from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.request_shares_gfx1250 import SHARES
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON, _launcher

from ..stages import MAX_ROWS, DecodeBatch, Rows, Turns, decode_batch, fill, starts_early
from . import attention_long_gfx1250 as long_context
from . import attention_window_gfx1250 as windows
from .attention_window_gfx1250 import FINISH, pack_output

logger = init_logger(__name__)

GROUPS = 256
MAX_QUERY_LEN = 8
MAX_REQUESTS = 64
FEW_REQUESTS = 16
LONG_BESIDE_ROWS = 128
_HEAD_DIM = 64
_HEADS_PER_KV = 8
_PART = 260
_CLAIMS = 4 * MAX_REQUESTS * 64

_SOURCE = COMMON.replace("constexpr int D = 128;", "constexpr int D = 64;") + FINISH + r"""
#ifndef LATE
#define LATE 53
#endif
constexpr int WIDE = 2 * D, H = 2;
constexpr int NT = 256, NW = 8, CK = 32, PK = 17, PART = 2 * WIDE;
constexpr int QP = 9;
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
  const char *qkv; char *kv; const int *table, *seq, *start; const long *slots, *pos;
  const float *rope; float *part; char *out;
  const float *ks, *vs;
  long block, head, token;
  int heads, kvh, page, shift, stride, reqs, per, window, rows;
  float eps, scale;
  const unsigned *tags; unsigned number; int marked;
  char *codes, *ones; int lines;
};
""" + SHARES + r"""
__device__ inline int skipped(const Args &p, int old) { return p.window && old >= p.window ? (old - p.window + 1) & -CK : 0; }
__device__ inline int chunks(int old) { return 1 + (old + CK - 1) / CK; }
__device__ inline int *claims(const Args &p, int kh, int r) {
  return (int *)p.part + (size_t)PLACES * 64 * (PART + 4) + (kh * 64 + r) * 64;
}
__device__ inline Shares share(const Args &p) {
  return share(p, [&](int old) { return chunks(old - skipped(p, old)); });
}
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
__device__ inline int piece(int lane) { return lane / 8 * 64 + lane % 8 * 4; }
__device__ inline float *sums(const Args &p) { return p.part + (size_t)PLACES * 64 * PART; }
#define ORDER(x, y) asm volatile("" : "+v"(x), "+v"(y))
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_f16(0, a, 0, b, 0, c, 0, 0)
#define HOLD(x) asm volatile("" : "+v"(x))
#define HOLD2(x, y) asm volatile("" : "+v"(x), "+v"(y))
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
__device__ inline void norm4(u2 raw, bool turns, f4 turn, float eps, float *v) {
  v[0] = lo(raw.x), v[1] = hi(raw.x), v[2] = lo(raw.y), v[3] = hi(raw.y);
  const float r = __builtin_amdgcn_rsqf(head_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / D + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] *= r;
  if (turns)
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const float a = v[2 * i], b = v[2 * i + 1], cs = turn[i], sn = turn[i + 2];
      v[2 * i] = a * cs - b * sn, v[2 * i + 1] = a * sn + b * cs;
    }
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = bf(v[i]);
}
__device__ inline f4 turn_of(const Args &p, long at) {
  const float *c = p.rope + at * D + threadIdx.x % 16 * 2;
  const float2 cs = *(const float2 *)c, sn = *(const float2 *)(c + D / 2);
  return f4{cs.x, cs.y, sn.x, sn.y};
}
__device__ inline void wait_rows(const Args &p, int from, int to) {
  if (!p.tags) return;
  const int row = from + (int)(threadIdx.x % 32);
  Deadline wait;
#pragma clang loop unroll(disable)
  for (;;) {
    const unsigned tag = row < to ? tag_load(p.tags + row * 32) : p.number;
    if (!__ballot(tag != p.number)) return;
    wait.check();
  }
}
template <int N, class At> __device__ inline void load_lines(const Args &p, u2 (&raw)[N], At at) {
  Deadline wait;
#pragma clang loop unroll(disable)
  for (;;) {
    bool missing = false;
#pragma unroll
    for (int i = 0; i < N; i++) {
      const long a = at(i);
      raw[i] = a < 0 ? u2{0, 0} : get_dev(p.qkv + a * 2 + threadIdx.x % 32 * 8);
    }
#pragma unroll
    for (int i = 0; i < N; i++) missing |= marked(raw[i]);
    if (!p.marked || !__ballot(missing)) return;
    wait.check();
  }
}
template <int J, bool BESIDE> __device__ inline void parts(const Args &p) {
  __shared__ u4 ring[NW * DEPTH * CK * PK];
  __shared__ u4 queries[2][H * J * 16 * QP];
  __shared__ float2 ends[H * J * 16][NW];
  const int w = uni(threadIdx.x / 32);
  const unsigned l0 = threadIdx.x % 32;
  if (w < 4) __builtin_amdgcn_s_setprio(3); else __builtin_amdgcn_s_setprio(1);
  const int id = p.kvh == 2 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int kh = p.kvh == 2 ? id >> 2 & 1 : id / p.per, rank = p.kvh == 2 ? id / 8 * 4 + id % 4 : id % p.per;
  const Shares shares = share(p);
  const bool spread = BESIDE && shares.used > p.per * NW / 2;
  const int g = !spread ? rank : rank < p.per / 2 ? 2 * rank : 2 * rank - p.per + 1, begins = g * NW;
  const Plan one = shares.pick(shares.at(begins));
  if (one.r < 0) return;
  const int group = kh * p.per + g;
  const int cut = min(one.first + one.waves - begins, NW);
  const Plan two = cut < NW ? shares.pick(shares.at(begins + cut)) : Plan{-1};
  const int teams = two.r < 0 ? 1 : 2, team = w < cut ? 0 : 1;
  const Plan pl = team ? two : one;
  const int skip = skipped(p, pl.old), old = pl.old - skip;
  const int lowest = p.window ? pl.old - p.window + 1 - skip : -2 * CK;
  const int waves = pl.waves, line = chunks(old);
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
    const unsigned base = skip + (c - 1) * CK;
    return Run{kvh + row_table[base >> p.shift] * p.block + (base & (p.page - 1)) * p.token, ring_at + place_at(c)};
  };
  auto load = [&](const Run &run) { load_chunk(run.from, run.to, p.token); };
  const float k_scale = *(cfloat *)p.ks, v_scale = *(cfloat *)p.vs;
  const long cols = (long)(2 * p.heads + 2 * p.kvh) * WIDE;
  constexpr float fold = 64;
  const float scale = p.scale * k_scale / fold;
  constexpr int ROWS = (J + 1) / 2;
  f4 q_turn[2][ROWS], k_turn[2];
  if (p.rope) {
    long at[2][ROWS + 1];
#pragma unroll
    for (int m = 0; m < 2; m++) {
      const Plan &rq = m ? two : one;
      const int n = rq.r < 0 ? 0 : rq.n, st = rq.r < 0 ? 0 : rq.st;
#pragma unroll
      for (int i = 0; i <= ROWS; i++) {
        const int row = i < ROWS ? w * 2 * J % (8 * J) / 4 + i : w;
        at[m][i] = ((const __attribute__((address_space(4))) long *)p.pos)[uni(row < n ? st + row : 0)];
      }
    }
#pragma unroll
    for (int m = 0; m < 2; m++) {
#pragma unroll
      for (int i = 0; i < ROWS; i++) q_turn[m][i] = turn_of(p, at[m][i]);
      k_turn[m] = turn_of(p, at[m][ROWS]);
    }
  }
  auto prepare = [&]() {
#pragma clang loop unroll(disable)
    for (int m = 0; m < teams; m++) {
      const Plan &rq = m ? two : one;
      const int st = uni(rq.st), n = uni(rq.n), begin = uni(rq.first) - begins;
      const bool fills = begin >= 0 && w < n;
      u2 raw[2 * J + 2];
      const int slot = fills ? (int)p.slots[st + w] : -1;
      load_lines(p, raw, [&](int k) -> long {
        if (k >= 2 * J) return fills ? (st + w) * cols + (p.heads + kh + (k > 2 * J) * p.kvh) * WIDE : -1;
        const int x = w * 2 * J + k, row = x % (8 * J) / 4, head = x / (8 * J) * 4 + x % 4;
        return row < n ? (st + row) * cols + (kh * 8 + head) * WIDE : -1;
      });
#pragma unroll
      for (int k = 0; k < 2 * J; k++) {
        float v[4];
        const int x = w * 2 * J + k;
        norm4(raw[k], p.rope, m ? q_turn[1][k / 4] : q_turn[0][k / 4], p.eps, v);
        ((u2 *)&queries[m][(x * 2 + l0 / 16) * QP])[l0 % 16] = u2{half2(v[0] * fold, v[1] * fold), half2(v[2] * fold, v[3] * fold)};
      }
      if (begin < 0) continue;
      const unsigned at = l0 / 16 * WIDE / 4 + l0 % 16;
      unsigned k = 0, v = 0;
      if (fills) {
        const u2 raw_k = raw[2 * J], raw_v = raw[2 * J + 1];
        float x[4] = {lo(raw_v.x), hi(raw_v.x), lo(raw_v.y), hi(raw_v.y)};
        v = fp8x4(x, 1.f / v_scale);
        norm4(raw_k, p.rope, m ? k_turn[1] : k_turn[0], p.eps, x);
        k = fp8x4(x, 1.f / k_scale);
        if (slot >= 0) {
          unsigned *to = (unsigned *)(p.kv + (slot >> p.shift) * p.block + kh * p.head + (slot & (p.page - 1)) * p.token);
          to[at] = k;
          to[at + D / 4] = v;
        }
      }
#pragma unroll
      for (int s = 0; s < CK; s += NW) {
        unsigned *to = (unsigned *)&ring[(begin * DEPTH * CK + w + s) * PK];
        to[at] = s ? 0 : k, to[at + D / 4] = s ? 0 : v;
      }
    }
  };
#pragma clang loop unroll(disable)
  for (int c = c0 ? c0 : 1; c < c1 && c < c0 + DEPTH - 1; c = uni(c + 1)) {
    load(find(c));
  }
  {
    const Plan &other = teams > 1 ? two : one;
    wait_rows(p, min(one.st, other.st), max(one.st + one.n, other.st + other.n));
  }
  prepare();
  lds_barrier();
  h16 qr[J][2];
  auto take = [&](int h) {
    const unsigned l = lane_again();
#pragma unroll
    for (int j = 0; j < J; j++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const lu4 *b = (lu4 *)&queries[team][((h * J + j) * 16 + l % 16) * QP + k * 4 + l / 16 * 2];
        qr[j][k] = __builtin_bit_cast(h16, U4{b[0], b[1]});
      }
  };
  f8 acc[H][4][J];
  float ref[H][J], sum[H][J];
#pragma unroll
  for (int h = 0; h < H; h++)
#pragma unroll
    for (int j = 0; j < J; j++) ref[h][j] = -HUGE_VALF, sum[h][j] = 0;
  P8 weights[J];
  float part[J];
  int slot = 0, last_key = 0, last_row = 0, low = -CK;
  int slot_at = 0;
  auto from_slot = [&](int n) { return (char *)ring + slot_at + n; };
  auto key = [&](int h, int half, int k) { return *(lu4 *)(from_slot((half * 16 * PK + h * (WIDE / 16) + k * 2) * 16) + key_lane); };
  auto hide = [&](f8 *x, int half) {
    const unsigned l = lane_again();
    const int at = half * 16 + (int)(l / 16 * 8);
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int row = j * 2 + (int)(l % 16 / 8);
      const int from = min(max(low + row - at, 0), 8), to = min(max(last_key + last_row * row + 1 - at, 0), 8);
      const unsigned seen = (1u << to) - 1 & ~0u << from;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const unsigned keeps = (int)(seen << (31 - e)) >> 31;
        float v = x[j][e];
        x[j][e] = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, v) & keeps | 0xff800000u & ~keeps);
      }
    }
  };
  auto wait_for = [&](int c) {
    const int later = c1 - 1 - c;
    if (later <= 0) CHUNKS_LEFT(0);
    else if (later == 1) CHUNKS_LEFT(1);
    else CHUNKS_LEFT(2);
  };
  auto show = [&](int c, int at) {
    slot = place(at), slot_at = place_at(at), last_key = CK, last_row = 0, low = c ? lowest - (c - 1) * CK : -CK;
    if (c == 0) last_key = 0, last_row = 1;
    else if (c * CK > old) {
      last_key = old - (c - 1) * CK - 1;
#pragma clang loop unroll(disable)
      for (int e = lane_again() / 16; e < CK; e += 2)
        if (e > last_key) ring[(slot + e) * PK + lane_again() % 16] = u4{0, 0, 0, 0};
    }
    return last_key < CK || low > -MAX_ROWS;
  };
  auto open = [&](int c) {
    wait_for(c);
    return show(c, c);
  };
  auto fetch = [&](int h, int half, u2 (*keys)[2]) {
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const u4 raw = key(h, half, k);
      keys[k][0] = raw.xy, keys[k][1] = raw.zw;
    }
  };
  auto product = [&](int h, u2 (*keys)[2], f8 *x, bool cut, int half) {
#pragma unroll
    for (int j = 0; j < J; j++) x[j] = f8{};
    P8 a{{widen(keys[0][0].x, keys[0][0].y), widen(keys[0][1].x, keys[0][1].y)}};
#pragma unroll
    for (int k = 0; k < 2; k++) step<J>(a, k < 1 ? keys[k + 1] : nullptr, x, [&](int j) { return qr[j][k]; });
    __builtin_amdgcn_s_setprio_inc_wg(2);
    if (cut) hide(x, half);
  };
  auto powers = [&](int h, f8 *x) {
    float by = scale;
    asm volatile("" : "+v"(by));
#pragma unroll
    for (int j = 0; j < J; j++)
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const f2 y = __builtin_elementwise_fma(f2{x[j][e], x[j][e + 1]}, f2{by, by}, f2{-ref[h][j], -ref[h][j]});
        x[j][e] = y[0], x[j][e + 1] = y[1];
      }
#pragma unroll
    for (int j = 0; j < J; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) x[j][e] = __builtin_amdgcn_exp2f(x[j][e]);
  };
  auto keep = [&](f8 *x, int half) {
#pragma unroll
    for (int j = 0; j < J; j++) {
      f4v o;
      f2 pair{x[j][0], x[j][1]};
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        if (e) pair += f2{x[j][e], x[j][e + 1]};
        o[e / 2] = __builtin_bit_cast(float, h2{(_Float16)x[j][e], (_Float16)x[j][e + 1]});
      }
      float all = (half ? part[j] : 0.f) + (pair[0] + pair[1]);
      HOLD2(o, all);
      weights[j].v[half] = o, part[j] = all;
    }
  };
  auto near_end = [&]() {
    bool over = false;
#pragma unroll
    for (int j = 0; j < J; j++) over |= part[j] >= 32768.f;
    return __ballot(over) != 0;
  };
  auto first_score = [&](int h, bool cut) {
    f8 x[2][J];
#pragma unroll
    for (int half = 0; half < 2; half++) {
      u2 keys[2][2];
      fetch(h, half, keys);
      product(h, keys, x[half], cut, half);
    }
#pragma unroll
    for (int j = 0; j < J; j++) {
      float m = x[0][j][0];
#pragma unroll
      for (int e = 1; e < 16; e++) m = fmaxf(m, x[e / 8][j][e % 8]);
      m = fmaxf(m, __shfl_xor(m, 16, 32));
      ref[h][j] = fmaxf(__builtin_floorf(m * scale) + 2.f, -0x1p20f);
    }
#pragma unroll
    for (int half = 0; half < 2; half++) powers(h, x[half]), keep(x[half], half);
  };
  auto score = [&](int h, bool cut, auto next) {
    u2 keys[2][2];
    fetch(h, 0, keys);
    next();
#pragma unroll
    for (int half = 0; half < 2; half++) {
      f8 x[J];
      product(h, keys, x, cut, half);
      powers(h, x);
#pragma unroll
      for (int j = 0; j < J - 1; j++) ORDER(x[J - 1], x[j]);
      keep(x, half);
      FENCE;
      if (!half) fetch(h, 1, keys);
    }
    return near_end();
  };
  auto raise = [&](int h, bool cut) {
    float m[J];
#pragma unroll
    for (int j = 0; j < J; j++) m[j] = -HUGE_VALF;
#pragma unroll
    for (int half = 0; half < 2; half++) {
      u2 keys[2][2];
      f8 x[J];
      fetch(h, half, keys);
      product(h, keys, x, cut, half);
#pragma unroll
      for (int j = 0; j < J; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) m[j] = fmaxf(m[j], x[j][e]);
#pragma unroll
      for (int j = 0; j < J; j++) HOLD(m[j]);
    }
#pragma unroll
    for (int j = 0; j < J; j++) {
      const float now = fmaxf(ref[h][j], __builtin_floorf(fmaxf(m[j], __shfl_xor(m[j], 16, 32)) * scale) - 4.f);
      const float down = __builtin_amdgcn_exp2f(ref[h][j] - now);
      ref[h][j] = now, sum[h][j] *= down;
#pragma unroll
      for (int d = 0; d < 4; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) acc[h][d][j][e] *= down;
    }
  };
  auto add = [&](int h) {
    u2 vals[4][2];
    FENCE;
#pragma unroll
    for (int j = 0; j < J; j++) sum[h][j] += part[j];
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int n = 0; n < 2; n++) {
        const i2 x = __builtin_amdgcn_ds_load_tr8_b64_v2i32((li2 *)(from_slot((n * 16 * PK + h * (WIDE / 16) + d) * 16) + value_lane));
        vals[d][n] = u2{(unsigned)x.x, (unsigned)x.y};
      }
    P8 v{{widen(vals[0][0].x, vals[0][0].y), widen(vals[0][1].x, vals[0][1].y)}};
#pragma unroll
    for (int d = 0; d < 4; d++) step<J>(v, d < 3 ? vals[d + 1] : nullptr, acc[h][d], [&](int j) { return __builtin_bit_cast(h16, weights[j]); });
    __builtin_amdgcn_s_setprio_inc_wg(2);
  };
  if (c0 < c1) {
    const bool cut = open(c0);
    if (c0 + DEPTH - 1 < c1) {
      load(find(c0 + DEPTH - 1));
    }
#pragma unroll
    for (int h = 0; h < H; h++) {
      take(h);
      first_score(h, cut);
#pragma unroll
      for (int d = 0; d < 4; d++)
#pragma unroll
        for (int j = 0; j < J; j++) acc[h][d][j] = f8{};
      add(h);
    }
  } else
#pragma unroll
    for (int h = 0; h < H; h++)
#pragma unroll
      for (int d = 0; d < 4; d++)
#pragma unroll
        for (int j = 0; j < J; j++) acc[h][d][j] = f8{};
  int at = c0 + 1, more = at + DEPTH - 1;
  int id0 = at < c1 ? at : -1, id1 = at + 1 < c1 ? at + 1 : -1, id2 = at + 2 < c1 ? at + 2 : -1;
  bool asks = pool > 0;
  int asked = 0;
  auto ask = [&]() {
    int v = 0;
    if (threadIdx.x % 32 == 0) v = __hip_atomic_fetch_add(claims(p, kh, pl.r), 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    asked = v;
  };
  if (asks && more >= c1) ask();
#pragma clang loop unroll(disable)
  for (; id0 >= 0; at = uni(at + 1)) {
    int id3 = -1;
    if (more < c1) {
      id3 = more++;
      if (asks && more == c1) ask();
    } else if (asks) {
      const int got = uni(asked);
      asks = got < pool;
      if (asks) id3 = own + got, ask();
    }
    static_assert(DEPTH == 4);
    const int later = (id1 >= 0) + (id2 >= 0);
    if (later == 0) CHUNKS_LEFT(0);
    else if (later == 1) CHUNKS_LEFT(1);
    else CHUNKS_LEFT(2);
    const bool cut = show(id0, at);
    bool first = id3 >= 0;
    const Run run = first ? Run{find(id3).from, ring_at + place_at(at + 3)} : Run{};
    auto next = [&]() {
      if (first) load(run);
      first = false;
    };
#pragma unroll
    for (int h = 0; h < H; h++) {
      take(h);
#pragma clang loop unroll(disable)
      while (__builtin_expect(score(h, cut, next), 0)) raise(h, cut);
      add(h);
    }
    id0 = id1, id1 = id2, id2 = id3;
  }
  const unsigned lane = lane_again(), q = lane % 16, h = lane / 16;
  constexpr int OWN = DEPTH * CK * PK, TILES = H * J;
  static_assert(OWN >= 8 * TILES * 32);
  auto spot = [&](unsigned c, unsigned tile, unsigned q, unsigned h) { return (c * TILES + tile) * 32 + (c * 2 ^ q) + h * 16; };
  f4 *meet = (f4 *)ring;
#pragma unroll
  for (int x = 0; x < TILES; x++) {
    const int kv = x / J, j = x % J;
    const float all = sum[kv][j] + __shfl_xor(sum[kv][j], 16, 32);
    if (!h) ends[x * 16 + q][w] = float2{ref[kv][j], all};
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int e = 0; e < 2; e++)
        meet[w * OWN + spot(d * 2 + e, x, q, h)] = f4{acc[kv][d][j][e * 4], acc[kv][d][j][e * 4 + 1], acc[kv][d][j][e * 4 + 2], acc[kv][d][j][e * 4 + 3]};
  }
  lds_barrier();
  constexpr int Q = 2 * J, V = J;
  const int mine = w * Q;
#pragma clang loop unroll(disable)
  for (int m = 0; m < teams; m++) {
    const int n = uni((m ? two : one).n), place = group * 2 + m;
    const bool counts = m ? (int)lane % 8 >= cut : (int)lane % 8 < cut;
    float factor[V], all[V];
#pragma unroll
    for (int i = 0; i < V; i++) {
      const float2 e = counts ? ends[mine * 2 + i * 4 + lane / 8][lane % 8] : float2{-HUGE_VALF, 0.f};
      factor[i] = __builtin_amdgcn_exp2f(e.x);
      all[i] = e.y * factor[i];
#pragma unroll
      for (int k = 4; k; k >>= 1) all[i] += __shfl_xor(all[i], k, 32);
    }
    f4 o[Q] = {}, got[Q][NW];
#pragma unroll
    for (int y = 0; y < Q; y++) {
      const unsigned query = (mine + y) * 2 + h, c = q / 4 * 2 + q % 2;
      const f4 *from = meet + spot(c, query / 16, query % 16, q / 2 % 2);
#pragma unroll
      for (int k = 0; k < NW; k++) got[y][k] = from[k * OWN];
    }
    asm volatile("" : : : "memory");
#pragma unroll
    for (int k = 0; k < NW; k++) {
      if (m ? k < cut : k >= cut) continue;
#pragma unroll
      for (int y = 0; y < Q; y++) {
        const float first = uni_lane(factor[y / 2], y % 2 * 16 + k), second = uni_lane(factor[y / 2], y % 2 * 16 + 8 + k);
        o[y] += got[y][k] * (h ? second : first);
      }
    }
    auto number = [&](int wide) { return wide / (8 * J) * 32 + wide % (8 * J); };
#pragma unroll
    for (int y = 0; y < Q; y++)
      if ((mine + y) % (8 * J) / 4 < n) store_dev(p.part + ((size_t)place * 64 + number(mine + y)) * PART + piece(lane), __builtin_bit_cast(u4, o[y]));
#pragma unroll
    for (int i = 0; i < V; i++) {
      const int y = mine * 2 + i * 4 + lane / 8, wide = y / 2;
      if (lane % 8 || wide % (8 * J) / 4 >= n) continue;
      asm volatile("global_store_b32 %0, %1, off scope:" HAND : : "v"(sums(p) + (size_t)(number(wide) * 2 + y % 2) * PLACES + place), "v"(all[i]) : "memory");
    }
  }
}
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
KERNEL void attention_parts1(Args p) { PREFETCH_CODE(attention_parts2); parts<1, false>(p); }
KERNEL void attention_parts2(Args p) { PREFETCH_CODE(attention_parts4); parts<2, false>(p); }
KERNEL void attention_parts4(Args p) { PREFETCH_CODE(attention_parts1_beside); parts<4, false>(p); }
KERNEL void attention_parts1_beside(Args p) { PREFETCH_CODE(attention_parts2_beside); parts<1, true>(p); }
KERNEL void attention_parts2_beside(Args p) { PREFETCH_CODE(attention_parts4_beside); parts<2, true>(p); }
KERNEL void attention_parts4_beside(Args p) { PREFETCH_CODE(attention_merge); parts<4, true>(p); }

template <int N> struct Int { static constexpr int value = N; };
__device__ inline float load_word(const float *p) { return __builtin_bit_cast(float, __hip_atomic_load((const unsigned *)p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)); }
__device__ inline f4 load_four(const float *p) { return __builtin_bit_cast(f4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)p, __ATOMIC_RELAXED, "agent")); }
__device__ inline bool empty(float v) { return __builtin_bit_cast(unsigned, v) == EMPTY; }
__device__ inline bool empty(f4 v) {
  const u4 w = __builtin_bit_cast(u4, v);
  return max(max(w.x, w.y), max(w.z, w.w)) == EMPTY;
}
__device__ inline Output output(const Args &p) { return Output{p.out, p.codes, p.rows, p.heads}; }
__device__ inline u2 gate_of(const Args &p, int row, int head) {
  wait_rows(p, row, row + 1);
  u2 raw[1];
  load_lines(p, raw, [&](int) -> long { return (((long)row * 2 + 1) * (p.heads + p.kvh) + p.kvh + head) * WIDE; });
  return raw[0];
}
__device__ inline void nothing(const Args &p, int row, int head) {
  if (row < p.start[p.reqs]) {
    wait_rows(p, row, row + 1);
    const long line = (long)row * (2 * p.heads + 2 * p.kvh);
    u2 raw[3];
    load_lines(p, raw, [&](int i) -> long {
      return i == 0 ? (line + head) * WIDE : i == 1 ? (line + p.heads + 2 * p.kvh + head) * WIDE : head < 2 * p.kvh ? (line + p.heads + head) * WIDE : -1;
    });
    asm volatile("" : : "v"(raw[0]), "v"(raw[1]), "v"(raw[2]));
  } else if (p.ones) return;
  store_wide(output(p), row, head, u2{0, 0});
}
extern "C" __global__ __launch_bounds__(128) void attention_merge(Args p) {
  PREFETCH_CODE(attention_merge_many);
  __shared__ float seen[4][H];
  __shared__ f4 four[4][32];
  const int t = threadIdx.x, l = t % 32, w = uni(t / 32), h = l / 16;
  fill_ones(p.ones, p.lines, p.rows * p.heads, 4);
  const int id = p.heads == 16 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int row = id / p.heads, head = p.heads == 16 ? (id >> 2 & 1) * 8 + (id >> 3 & 1) * 4 + id % 4 : id % p.heads;
  const Shares shares = share(p);
  const Plan pl = shares.pick(of_row(shares, row));
  if (pl.r < 0) {
    if (!w) nothing(p, row, head);
    return;
  }
  const int query = head % 8 / 4 * 32 + (row - pl.st) * 4 + head % 4;
  const int second = pl.first % NW ? 1 : 0, splits = (pl.first + pl.waves - 1) / NW - pl.first / NW + 1;
  const size_t place = (size_t)(head / 8 * p.per + pl.first / NW) * 2;
  float *all = sums(p) + (size_t)query * 2 * PLACES + place + t * 2 + (t ? 0 : second);
  float *from = p.part + (place * 64 + query) * PART + piece(l);
  const int mine = (splits + 3 - w) / 4;
  float s[H] = {0, 0};
  auto add = [&](auto most) {
    constexpr int M = decltype(most)::value;
    f4 v[M], acc{0, 0, 0, 0};
    Deadline wait;
    auto at = [&](int k) {
      const int part = uni(w + 4 * k);
      return from + (part * 2 + (part ? 0 : second)) * 64l * PART;
    };
#pragma clang loop unroll(disable)
    for (;;) {
      bool missing = false;
      if (t < splits) s[0] = load_word(all), s[1] = load_word(all + PLACES);
#pragma unroll
      for (int k = 0; k < M; k++) v[k] = k < mine ? load_four(at(k)) : f4{0, 0, 0, 0};
#pragma unroll
      for (int i = 0; i < H; i++) missing |= empty(s[i]);
#pragma unroll
      for (int k = 0; k < M; k++) missing |= empty(v[k]);
      if (!__ballot(missing)) break;
      wait.check();
    }
#pragma unroll
    for (int k = 0; k < M; k++) {
      if (k >= mine) break;
      acc += v[k];
      store_dev(at(k), u4{EMPTY, EMPTY, EMPTY, EMPTY});
    }
    return acc;
  };
  const u2 gate = w ? u2{0, 0} : gate_of(p, row, head);
  const f4 mine_all = splits <= 12 ? add(Int<3>{}) : splits <= 32 ? add(Int<8>{}) : add(Int<32>{});
  four[w][l] = mine_all;
#pragma unroll
  for (int i = 0; i < H; i++) {
#pragma unroll
    for (int k = 16; k; k >>= 1) s[i] += __shfl_xor(s[i], k, 32);
    if (!l) seen[w][i] = s[i];
  }
  if (query == 0 && t == 0) *claims(p, head / 8, pl.r) = 0;
  if (t < splits) *(unsigned *)all = EMPTY, *(unsigned *)(all + PLACES) = EMPTY;
  lds_barrier();
  if (w) return;
  const f4 acc = (four[0][l] + four[1][l]) + (four[2][l] + four[3][l]);
  finish(output(p), row, head, acc, (seen[0][h] + seen[1][h]) + (seen[2][h] + seen[3][h]), gate, *(cfloat *)p.vs, p.eps);
}
// For many requests, which have few parts each
extern "C" __global__ __launch_bounds__(256) void attention_merge_many(Args p) {
  PREFETCH_CODE(code_end);
  const int t = threadIdx.x, l = t % 32, w = uni(t / 32), h = l / 16;
  fill_ones(p.ones, p.lines, (p.rows * p.kvh + 7) / 8 * 8, 8);
  const int id = p.kvh == 2 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int row = p.kvh == 2 ? id / 8 * 4 + id % 4 : id / p.kvh, kh = p.kvh == 2 ? id >> 2 & 1 : id % p.kvh, head = kh * 8 + w;
  if (row >= p.rows) return;
  const Shares shares = share(p);
  const Plan pl = shares.pick(of_row(shares, row));
  if (pl.r < 0) return nothing(p, row, head);
  const int query = w / 4 * 32 + (row - pl.st) * 4 + w % 4;
  const int second = pl.first % NW ? 1 : 0, splits = (pl.first + pl.waves - 1) / NW - pl.first / NW + 1;
  const size_t place = (size_t)(kh * p.per + pl.first / NW) * 2;
  float *all = sums(p) + (size_t)query * 2 * PLACES + place, *from = p.part + (place * 64 + query) * PART + piece(l);
  auto at = [&](int part) { return part * 2 + (part ? 0 : second); };
  float s[H] = {0, 0};
  f4 acc{0, 0, 0, 0};
#pragma clang loop unroll(disable)
  for (int c = 0; c < splits; c += 8) {
    f4 v[8];
    float a[H] = {0, 0};
    const int part = c + l % 8;
    const bool sums_here = l < 8 && part < splits;
    Deadline wait;
#pragma clang loop unroll(disable)
    for (;;) {
      bool missing = false;
      if (sums_here) a[0] = load_word(all + at(part)), a[1] = load_word(all + PLACES + at(part));
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = c + i < splits ? load_four(from + at(c + i) * 64l * PART) : f4{0, 0, 0, 0};
      missing |= empty(a[0]) | empty(a[1]);
#pragma unroll
      for (int i = 0; i < 8; i++) missing |= empty(v[i]);
      if (!__ballot(missing)) break;
      wait.check();
    }
    s[0] += a[0], s[1] += a[1];
    if (sums_here) *(unsigned *)(all + at(part)) = EMPTY, *(unsigned *)(all + PLACES + at(part)) = EMPTY;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      if (c + i >= splits) break;
      acc += v[i];
      store_dev(from + at(c + i) * 64l * PART, u4{EMPTY, EMPTY, EMPTY, EMPTY});
    }
  }
  if (query == 0 && l == 0) *claims(p, kh, pl.r) = 0;
#pragma unroll
  for (int i = 0; i < H; i++)
#pragma unroll
    for (int k = 16; k; k >>= 1) s[i] += __shfl_xor(s[i], k, 32);
  finish(output(p), row, head, acc, h ? s[1] : s[0], gate_of(p, row, head), *(cfloat *)p.vs, p.eps);
}
CODE_END
"""
_SOURCE = (
    _SOURCE.replace("GROUPS", str(GROUPS))
    .replace("FEW_REQUESTS", str(FEW_REQUESTS))
    .replace("MAX_ROWS", str(MAX_QUERY_LEN))
)
_NAMES = [f"attention_parts{n}{b}" for b in ("", "_beside") for n in (1, 2, 4)]
_NAMES += ["attention_merge", "attention_merge_many"]


@functools.cache
def _functions(device: int) -> dict[str, ctypes.c_void_p]:
    hip, module, found = _hip(), ctypes.c_void_p(), {}
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    for name in _NAMES:
        fn = found[name] = ctypes.c_void_p()
        _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return found


@functools.cache
def _parts(device: torch.device) -> torch.Tensor:
    size = 2 * GROUPS * 64 * _PART
    parts = torch.full((size + _CLAIMS,), -1, dtype=torch.int32, device=device)
    parts[size:] = 0
    return parts


def attention_kernel(
    qkvg: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_query_len: int,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor | None,
    cos_sin: torch.Tensor | None,
    window: int,
    eps: float,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    out: torch.Tensor | None = None,
    comes: Rows | None = None,
    ones: torch.Tensor | None = None,
    codes: torch.Tensor | None = None,
) -> torch.Tensor:
    """`qkvg` [rows, (8 + 1 + 1 + 8) * KV heads * 64] BF16 before the norms."""
    pairs, page = kv_cache.shape[1] // 2, kv_cache.shape[2]
    heads = _HEADS_PER_KV * pairs
    requests, rows = seq_lens.shape[0], slot_mapping.shape[0]
    comes = comes or Rows(qkvg)
    assert qkvg.is_contiguous() and comes.parts == 1 and qkvg.dtype == torch.bfloat16
    assert qkvg.shape[-1] == (2 * heads + 2 * pairs) * 2 * _HEAD_DIM
    assert rows <= qkvg.shape[0]
    assert query_start_loc.dtype == seq_lens.dtype == block_table.dtype == torch.int32
    assert slot_mapping.dtype == torch.int64 and max_query_len <= MAX_QUERY_LEN
    assert k_scale.dtype == v_scale.dtype == torch.float32
    if cos_sin is None:
        positions = None
    else:
        assert cos_sin.dtype == torch.float32 and cos_sin.shape[-1] == _HEAD_DIM
        assert positions is not None and positions.dtype == torch.int64
    if out is None and codes is not None:
        out = qkvg
    if out is None:
        shape = rows, 2 * heads * _HEAD_DIM
        out = torch.empty(shape, dtype=torch.bfloat16, device=qkvg.device)
    per = GROUPS // pairs
    assert requests <= min(MAX_REQUESTS, per) and per <= 128 and pairs <= 4
    beside = comes.tags is not None or comes.marks
    tensors = (qkvg, kv_cache, block_table, seq_lens, query_start_loc, slot_mapping)
    tensors += (positions, cos_sin, _parts(qkvg.device), out, k_scale, v_scale)
    block, head, token = kv_cache.stride()[:3]
    tags = 0 if comes.tags is None else comes.tags.data_ptr()
    args = struct.pack(
        "<12Q3q9i2f4xQIi2Qi4x",
        *(0 if x is None else x.data_ptr() for x in tensors),
        *(block, 2 * head, token),
        *(heads, pairs, page, page.bit_length() - 1, block_table.stride(0)),
        *(requests, per, window, rows, eps, scale * 1.4426950408889634),
        *(tags, comes.number, int(comes.marks), *pack_output(codes, ones)),
    )
    tiles = 1 if max_query_len <= 2 else 2 if max_query_len <= 4 else 4
    parts = (f"attention_parts{tiles}{'_beside' if beside else ''}", per * pairs, 256)
    merge = ("attention_merge", rows * heads, 128)
    if requests > FEW_REQUESTS:
        merge = ("attention_merge_many", -(-rows * pairs // 8) * 8, 256)
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(qkvg.device).cuda_stream
    for name, n, threads in (parts, merge):
        grid = (n * threads, 1, 1, threads, 1, 1)
        fn, overlap = _functions(qkvg.device.index)[name], int(beside or name == merge[0])
        rc = _launcher()(
            fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, overlap
        )
        _check(rc, name)
    return out


def blocker(kv_cache: torch.Tensor, block_table: torch.Tensor) -> str | None:
    """Why the kernel cannot run on this cache and batch, or None."""
    page = kv_cache.shape[2]
    if kv_cache.element_size() != 1 or kv_cache.shape[3] != 2 * _HEAD_DIM:
        return f"cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    if kv_cache.shape[1] % 2 or kv_cache.stride(3) != 1 or kv_cache.stride(1) != 128:
        return f"cache {tuple(kv_cache.shape)} strides {kv_cache.stride()}"
    if page < 32 or page & (page - 1):
        return f"block size {page}"
    if block_table.dtype != torch.int32:
        return f"block table {block_table.dtype}"
    return None


class DecodeAttention:
    """The stage "attention" of `stages.py`."""

    def __init__(self, device: torch.device) -> None:
        _functions(device.index)
        windows._functions(device.index)
        self._long = (
            os.environ.get("VLLM_MUSE_ATTENTION_LONG") != "0"
            and long_context.blocker(device) is None
        )
        if self._long:
            long_context._functions(device.index)
        self._ones = [
            torch.full((2, MAX_ROWS * 32 * bytes_ // 4), -1, dtype=torch.int32, device=device)
            for bytes_ in (2 * _HEAD_DIM, _HEAD_DIM + _HEAD_DIM // 32)
        ]
        self._few = Turns(device, 32 * (_HEAD_DIM + _HEAD_DIM // 32))
        self._uses = [0, 0]
        self._marks = os.environ.get("VLLM_MUSE_ATTENTION_MARKS") != "0"
        self._windows = os.environ.get("VLLM_MUSE_ATTENTION_WINDOW") != "0"
        self._long_beside = os.environ.get("VLLM_MUSE_ATTENTION_LONG_BESIDE") != "0"
        self._ahead = os.environ.get("VLLM_MUSE_ATTENTION_PLAN_AHEAD") != "0"
        size = max(windows.PLAN_BYTES, long_context.PLAN_BYTES)
        self._plans = torch.zeros(6, size, dtype=torch.uint8, device=device)
        self._planned: dict[tuple, int] = {}

    def refuse_factors(self, scales: list[tuple[float, float]]) -> None:
        factors = [k * s * 1.4426950408889634 for k, s in scales]
        most = max(s for _, s in scales) * 1.4426950408889634
        fits = 0.5 <= min(factors) and max(factors) <= 32 and most <= 1.25
        if (self._long or self._windows) and not fits:
            logger.warning(
                "Muse attention: score factors %g to %g, scores times %g: BF16 queries",
                *(min(factors), max(factors), most),
            )
            self._long = self._windows = False

    def new_step(self) -> None:
        self._few.new_step()
        if self._marks and not starts_early():
            for both in self._ones:
                fill(both, -1)
        self._uses = [0, 0]
        self._planned.clear()

    def refusal(self, attention, rows: int, batch: DecodeBatch) -> str | None:
        if batch.longest > MAX_QUERY_LEN:
            return f"more than {MAX_QUERY_LEN} rows a request"
        if not 0 < batch.seq_lens.shape[0] <= MAX_REQUESTS or rows > MAX_ROWS:
            return "too many requests"
        if (rope := attention.rotary_emb) is not None:
            table = rope.cos_sin_cache
            if table.dtype != torch.float32 or table.shape[-1] != _HEAD_DIM:
                return f"rotation table {table.dtype} {tuple(table.shape)}"
        return blocker(batch.kv_cache, batch.block_table)

    def forms(self) -> tuple[bool, str]:
        return self._windows, windows.form

    def parts_users(self, layers, cache: torch.Tensor) -> list[int]:
        whole = self._windows and windows.form != "bf16" and windows.plan_blocker(cache) is None
        attentions = [layer.self_attn for layer in layers]
        return [
            i
            for i, x in enumerate(attentions)
            if not whole or x.rotary_emb is None or x.attn.sliding_window != windows.WINDOW
        ]

    def _output(self, rows: int, in_codes: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if starts_early():
            assert in_codes
            return tuple(t.view(torch.int32) for t in self._few.next())
        size = rows * 32 * (_HEAD_DIM + _HEAD_DIM // 32 if in_codes else 2 * _HEAD_DIM)
        both, mine = self._ones[in_codes][:, : size // 4], self._uses[in_codes] % 2
        self._uses[in_codes] += 1
        return both[mine], both[1 - mine]

    def _plans_for(self, attention, cache: torch.Tensor) -> bool:
        window, rope = attention.attn.sliding_window or 0, attention.rotary_emb
        serves = self._windows and window == windows.WINDOW and rope is not None
        serves |= self._long and not window and rope is None
        return serves and windows.plan_blocker(cache) is None

    def plan_ahead(self, layers, positions, rows: int) -> None:
        if not self._ahead:
            return
        for attention in (layer.self_attn for layer in layers):
            batch = decode_batch(attention.attn, rows)
            if batch is None or self.refusal(attention, rows, batch) is not None:
                continue
            if self._plans_for(attention, batch.kv_cache):
                self._plan(attention, positions, batch, beside=True)
        logger.info_once("Muse attention: %d plans beside the first launch", len(self._planned))

    def _plan(self, attention, positions, batch: DecodeBatch, beside=False):
        tensors = batch.block_table, batch.seq_lens, batch.starts, batch.slots
        key = bool(attention.attn.sliding_window), *(t.data_ptr() for t in tensors)
        if (at := self._planned.get(key)) is not None:
            return self._plans[at], False
        if (at := len(self._planned)) == self._plans.shape[0]:
            return None
        self._planned[key] = at
        attn, rope = attention.attn, attention.rotary_emb
        norms = attention.rms_norm_eps, attention.scaling, attn._k_scale, attn._v_scale
        if attn.sliding_window:
            windows.window_plan(
                self._plans[at], batch.kv_cache, *tensors, positions, rope.cos_sin_cache, *norms,
                beside=beside,
            )
        else:
            long_context.long_plan(
                self._plans[at], batch.kv_cache, *tensors, *norms, beside=beside
            )
        return self._plans[at], True

    def __call__(
        self, attention, qkvg: Rows, positions, batch: DecodeBatch, reader
    ) -> Rows:
        rope, attn, cache = attention.rotary_emb, attention.attn, batch.kv_cache
        requests, rows = batch.seq_lens.shape[0], batch.slots.shape[0]
        out = ones = codes = None
        in_codes = getattr(reader, "takes_codes", False)
        waits = reader is not None and getattr(reader, "waits", True)
        if marks := waits and self._marks:
            out, ones = self._output(rows, in_codes)
            if in_codes:
                out, codes = None, out.view(torch.uint8)
            else:
                out = out.view(torch.bfloat16).view(rows, -1)
        elif in_codes and not waits:
            codes = torch.empty(rows * 32 * 66, dtype=torch.uint8, device=cache.device)
        window = attn.sliding_window or 0
        plan = None
        if self._plans_for(attention, cache):
            plan = self._plan(attention, positions, batch)
        logger.info_once(
            "Muse attention, %s layers: %s; FP8 cache %s, strides %s; output %s",
            "window" if window else "whole-context",
            f"kernel of their own, {windows.form}" if plan else "BF16 queries, FP16 weights",
            tuple(cache.shape[1:]),
            tuple(cache.stride()),
            "in MXFP8" if codes is not None else "in BF16",
        )
        if plan is not None:
            if out is None and codes is None:
                shape = rows, 32 * _HEAD_DIM
                out = torch.empty(shape, dtype=torch.bfloat16, device=cache.device)
            parts = _parts(cache.device)
        if plan is not None and not window:
            beside = self._long_beside and rows <= LONG_BESIDE_ROWS
            if beside and (qkvg.marks or qkvg.tags is not None):
                logger.info_once("Muse attention, whole-context layers: beside the projection")
            barrier = plan[1] or not beside
            long_context.long_attention(
                *(qkvg.x, cache, plan[0], rows, parts, out, qkvg, ones, codes), barrier=barrier
            )
        elif plan is not None:
            windows.window_attention(
                *(qkvg.x, cache, plan[0], requests, rows, parts, out, qkvg, ones, codes),
                barrier=plan[1],
            )
        else:
            if window and starts_early():
                raise RuntimeError("Muse attention: more block tables than plans, VLLM_MUSE_EXPERTS_EARLY=0")
            out = attention_kernel(
                qkvg.x,
                *(cache, batch.block_table, batch.seq_lens, batch.starts, batch.longest),
                *(batch.slots, positions, None if rope is None else rope.cos_sin_cache),
                *(window, attention.rms_norm_eps, attention.scaling),
                *(attn._k_scale, attn._v_scale, out),
                comes=qkvg,
                ones=ones,
                codes=codes,
            )
        return Rows(codes if out is None else out, marks=marks, codes=codes)


def prepare(model, stages) -> DecodeAttention | None:
    first = model.layers[0].self_attn
    if first.head_dim != _HEAD_DIM or first.num_heads != 32 or first.num_kv_heads != 4:
        return None
    kernel = DecodeAttention(torch.device("cuda", torch.accelerator.current_device_index()))
    layers = [layer.self_attn for layer in model.layers]
    kernel.refuse_factors([(a.attn._k_scale.max().item(), a.scaling) for a in layers])
    return kernel
