# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sliding-window attention for prefill steps from the raw QKV projection, in two launches: keys
and values into the cache; queries and attention. A workgroup has one KV head and a strip of query
rows."""

import ctypes
import functools
import struct

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import LONG_FETCH

from .boundary_gfx1250 import _check, _hip, compile_hip
from .window_attention_gfx1250 import COMMON, WINDOW

GROUPS = 256
_HEAD_DIM = 128
_HEADS_PER_KV = 8
_ROWS = 48
KERNELS = ("prefill_window_keys", "prefill_window")

_SOURCE = LONG_FETCH + "#define CODE_WAVES 8\n" + COMMON + r"""
constexpr int NT = 256, NW = 8, W = 512, CK = 32, PK = 33, KB = PK * 16, UNITS = 256;
constexpr int MAXM = 6, START = 3;
constexpr int SLOTS = W - 1 + 8 * MAXM, MINE = SLOTS / NW + 1;
constexpr int HP = 18, ROOM = 8 * HP;
struct Args {
  const char *qkv; char *out; char *kv; const int *table, *seq, *start;
  const long *slots, *pos; const float *rope, *qw, *kw; unsigned *redone;
  long block, head, token;
  int heads, kvh, page, shift, stride, reqs, rows, groups; float eps, scale;
};
typedef float f2 __attribute__((vector_size(8)));
typedef __attribute__((address_space(3))) char lchar;
typedef __attribute__((address_space(3))) u4 lu4;
__device__ inline int uni(int x) { return (int)__builtin_amdgcn_readfirstlane(x); }
__device__ inline int lane_again() {
  int l = threadIdx.x % 32;
  asm volatile("" : "+v"(l));
  return l;
}
__device__ inline int wave_sum(int v) {
#pragma unroll
  for (int n = 16; n; n >>= 1) v += __shfl_xor(v, n, 32);
  return v;
}
__device__ inline unsigned larger(unsigned a, unsigned b, unsigned c) {
  const unsigned m = a > b ? a : b;
  return m > c ? m : c;
}
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)

struct Strip { int r, kh, a, rows, tiles, st, n, old; };
__device__ inline Strip plan(const Args &p) {
  const int l = threadIdx.x % 32;
  int count[MAXM] = {};
  struct Of { int n, st, seq; };
  auto rows_of = [&](int r) {
    if (r >= p.reqs) return Of{0, 0, 0};
    const int a = p.start[r], b = p.start[r + 1], seq = p.seq[r];
    return Of{seq < b - a ? 0 : b - a, a, seq};
  };
  const Of head = rows_of(l);
#pragma clang loop unroll(disable)
  for (int r0 = 0; r0 < p.reqs; r0 += 32) {
    const int n = r0 ? rows_of(r0 + l).n : head.n;
#pragma unroll
    for (int i = 0; i < MAXM / 2; i++) {
      const int m0 = 8 * (i + 1), m1 = 8 * (i + 1 + MAXM / 2);
      const int two = wave_sum((n + m0 - 1) / m0 | (n + m1 - 1) / m1 << 16);
      count[i] += two & 0xffff, count[i + MAXM / 2] += two >> 16;
    }
  }
  int m = MAXM, best = 1 << 30;
#pragma unroll
  for (int i = MAXM - 1; i >= 0; i--) {
    const int strips = uni(count[i]) * p.kvh, cost = (strips + UNITS - 1) / UNITS * (START + i + 1);
    if (strips <= p.groups && cost < best) m = i + 1, best = cost;
  }
#ifdef FORCE_M
  m = FORCE_M;
#endif
  const int R = 8 * m, g = by_chiplet(blockIdx.x);
  int f = g / 8 * 4 + g % 4;
  Strip s{0, g / 4 % 2, 0, 0, m, 0, 0, 0};
#pragma unroll
  for (int rest = 0; rest < 2; rest++) {
#pragma clang loop unroll(disable)
    for (int r0 = 0; r0 < p.reqs; r0 += 32) {
      const Of q = r0 ? rows_of(r0 + l) : head;
      const int n = q.n, mine = rest ? (n % R > 0) : n / R;
      int before = 0, all = mine;
#pragma unroll
      for (int k = 1; k < 32; k <<= 1) {
        const int other = __shfl_xor(all, k, 32);
        if (l & k) before += other;
        all += other;
      }
      const unsigned hit = __ballot(f >= before && f < before + mine);
      if (hit) {
        const int at = __builtin_ctz(hit);
        const int b = __builtin_amdgcn_readlane(before, at), rows = __builtin_amdgcn_readlane(n, at);
        s.r = r0 + at;
        s.a = rest ? rows / R * R : (f - b) * R;
        s.rows = rest ? rows % R : R;
        s.tiles = (s.rows + 7) / 8;
        s.st = __builtin_amdgcn_readlane(q.st, at), s.n = rows, s.old = __builtin_amdgcn_readlane(q.seq, at) - rows;
        return s;
      }
      f -= uni(all);
    }
  }
  return s;
}

struct Turn { f4 c, s; };
__device__ inline float norm_scale(const u4 &x, float eps) {
  const float a = lo(x.x), b = hi(x.x), c = lo(x.y), d = hi(x.y), e = lo(x.z), f = hi(x.z), g = lo(x.w), h = hi(x.w);
  float s = a * a + b * b + c * c + d * d + e * e + f * f + g * g + h * h;
#pragma unroll
  for (int n = 8; n; n >>= 1) s += __shfl_xor(s, n, 32);
  return __builtin_amdgcn_rsqf(s / D + eps);
}
__device__ inline u4 norm_turn(const u4 &x, const float *w, const Turn &t, float eps) {
  const float r = norm_scale(x, eps);
  const unsigned in[4] = {x.x, x.y, x.z, x.w};
  const float c[4] = {t.c.x, t.c.y, t.c.z, t.c.w}, s[4] = {t.s.x, t.s.y, t.s.z, t.s.w};
  unsigned o[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float a = lo(in[i]) * (r * w[2 * i]), b = hi(in[i]) * (r * w[2 * i + 1]);
    o[i] = pack(a * c[i] - b * s[i], a * s[i] + b * c[i]);
  }
  return u4{o[0], o[1], o[2], o[3]};
}
__device__ inline void ask_key(const char *from, unsigned to, unsigned lane) {
  asm volatile("global_load_async_to_lds_b128 %0, %1, %2" : : "v"(to), "v"(lane), "s"(from) : "memory");
}
__device__ inline void stores_landed() { asm volatile("s_wait_storecnt 0x0" : : : "memory"); }

template <int J> __device__ inline void run(const Args &p, u4 *kvl, u4 *turned, const Strip &s, int i0) {
  asm volatile(".Lrun_%c0:" : : "n"(J));
  const int w = uni(threadIdx.x / 32), l0 = threadIdx.x % 32;
  const int st = s.st, old = s.old, row0 = st + s.a + i0;
  const int pos0 = old + s.a, k0 = pos0 > W - 1 ? pos0 - (W - 1) : 0;
  const int own = pos0 - k0, N = own + s.rows;
  const char *kvh = p.kv + s.kh * p.head;
  const int *row_table = p.table + (size_t)s.r * p.stride;
  const unsigned slot0 = (unsigned)(unsigned long)(li4 *)kvl;
  const size_t cols = (size_t)(p.heads + 2 * p.kvh) * D * 2;
  constexpr int Q = J ? 2 * J : 1;
  const int page0 = k0 >> p.shift, page1 = (k0 + N - 1) >> p.shift;
  const int blocks = row_table[page0 + l0 < page1 ? page0 + l0 : page1];
  const int last = s.rows - 1, near = st + s.a + (i0 + l0 % 8 < last ? i0 + l0 % 8 : last);
  const long place = J ? p.pos[near] : 0;
  auto key_at = [&](int k) { return kvh + (long)__builtin_amdgcn_readlane(blocks, (k >> p.shift) - page0) * p.block + (long)(k & (p.page - 1)) * p.token; };
  auto ask = [&](int from, int to) {
    unsigned at = slot0 + from * KB + lane_again() * 16;
#pragma clang loop unroll(disable)
    for (int i = from; i < to;) {
      const int k = k0 + i, left = p.page - (k & (p.page - 1)), end = to - i < left ? to : i + left;
      const char *key = key_at(k);
#pragma clang loop unroll_count(4)
      for (; i < end; i++) ask_key(key, at, l0 * 16), key += p.token, at += KB;
    }
  };
  const int from = w * MINE, to = from + MINE;
  u4 raw[Q][4] = {};
  Turn turn[Q] = {};
  auto row_of = [&](int i) { return i0 + i < s.rows ? i : i0 < s.rows ? s.rows - 1 - i0 : -i0; };
  float qw[8];
#pragma unroll
  for (int i = 0; i < 8; i++) qw[i] = p.qw[l0 % 16 * 8 + i];
#pragma unroll
  for (int i = 0; i < 2 * J; i++) {
    const float *c = p.rope + __builtin_amdgcn_readlane((int)place, row_of(i)) * (long)D + l0 % 16 * 4;
    turn[i] = Turn{*(const f4 *)c, *(const f4 *)(c + D / 2)};
  }
#pragma unroll
  for (int i = 0; i < 2 * J; i++)
#pragma unroll
    for (int k = 0; k < 4; k++) raw[i][k] = *(const u4 *)(p.qkv + (row0 + row_of(i)) * cols + s.kh * 8 * D * 2 + k * 512 + l0 * 16);
  if (from < N) ask(from, to < N ? to : N);
  if (N < W + CK)
#pragma clang loop unroll(disable)
    for (int i = N > from ? N : from; i < ((N + CK - 1) & -CK) && i < to; i++) kvl[i * PK + l0] = u4{0, 0, 0, 0};
  u4 qr[J ? J : 1][4][2] = {};
  u4 *mine = turned + w * ROOM;
#pragma unroll
  for (int i = 0; i < 2 * J; i++) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      mine[(2 * k + l0 / 16) * HP + l0 % 16] = norm_turn(raw[i][k], qw, turn[i], p.eps);
    }
    if (l0 % 16 / 8 == i % 2)
#pragma unroll
      for (int k = 0; k < 4; k++)
#pragma unroll
        for (int h = 0; h < 2; h++) qr[i / 2][k][h] = mine[l0 % 8 * HP + k * 4 + l0 / 16 * 2 + h];
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  __syncthreads();
  if (w < 4) __builtin_amdgcn_s_setprio(3); else __builtin_amdgcn_s_setprio(1);
  if constexpr (J > 0) {
    if (i0 >= s.rows) return;
    const int last_row = (i0 + 2 * J < s.rows ? i0 + 2 * J : s.rows) - 1;
    const int see0 = pos0 + i0 - (W - 1) > k0 ? pos0 + i0 - (W - 1) - k0 : 0, see1 = own + last_row + 1;
    const int chunks = (see1 - see0 + CK - 1) / CK;
    const int s0 = see0 + chunks * CK <= N ? see0 : N > chunks * CK ? N - chunks * CK : 0;
    const int key_lane = (l0 % 16 * PK + l0 / 16 * 2) * 16;
    const int value_lane = ((l0 / 16 * 8 + l0 % 8) * PK + 16 + l0 / 8 % 2) * 16;
    lchar *lds = (lchar *)kvl;
    float ref[J] = {}, sum[J];
    unsigned top[J];
    f8 acc[8][J];
#pragma clang loop unroll(disable)
    for (int round = 0;; round = uni(round + 1)) {
#pragma unroll
      for (int j = 0; j < J; j++) {
        sum[j] = 0, top[j] = 0;
#pragma unroll
        for (int d = 0; d < 8; d++) acc[d][j] = f8{};
      }
      auto keys = [&](int slot, int half, b16 *a) {
        const lchar *at = lds + (slot * KB + key_lane) + half * 16 * KB;
#pragma unroll
        for (int k = 0; k < 4; k++) a[k] = __builtin_bit_cast(b16, U4{*(const lu4 *)(at + k * 64), *(const lu4 *)(at + k * 64 + 16)});
      };
      b16 next[4];
      keys(s0, 0, next);
#pragma clang loop unroll(disable)
      for (int c = 0; c < chunks; c = uni(c + 1)) {
        const int slot = s0 + c * CK;
        const bool cut = k0 + slot < pos0 + i0 + 2 * J - W || k0 + slot + CK - 1 > pos0 + i0;
        unsigned weights[J][8];
        auto softmax = [&](f8 *x, int half) {
          if (cut)
#pragma unroll
            for (int j = 0; j < J; j++) {
              const int l = lane_again();
              const int at = k0 + slot + half * 16 + l / 16 * 8 - (pos0 + i0 + 2 * j + l % 16 / 8 - (W - 1));
#pragma unroll
              for (int e = 0; e < 8; e++) if ((unsigned)(at + e) >= (unsigned)W) x[j][e] = -HUGE_VALF;
            }
#pragma unroll
          for (int j = 0; j < J; j++)
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
              const f2 y = __builtin_elementwise_fma(f2{x[j][e], x[j][e + 1]}, f2{p.scale, p.scale}, f2{-ref[j], -ref[j]});
              x[j][e] = y[0], x[j][e + 1] = y[1];
            }
#pragma unroll
          for (int j = 0; j < J; j++)
#pragma unroll
            for (int e = 0; e < 8; e++) x[j][e] = __builtin_amdgcn_exp2f(x[j][e]);
          unsigned name[8];
#pragma unroll
          for (int e = 0; e < 8; e++) {
            name[e] = c * 16 + half * 8 + e;
            asm volatile("" : "+s"(name[e]));
          }
#pragma unroll
          for (int j = 0; j < J; j++) {
            f2 two{};
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
              const unsigned v = pack(x[j][e], x[j][e + 1]), a = v << 16 | name[e], b = (v & 0xffff0000u) | name[e + 1];
              two += f2{__builtin_bit_cast(float, a), __builtin_bit_cast(float, b)}, weights[j][half * 4 + e / 2] = v;
              top[j] = larger(top[j], a, b);
            }
            sum[j] += two[0] + two[1];
          }
        };
        auto score = [&](const b16 *a, f8 *x) {
#pragma unroll
          for (int j = 0; j < J; j++) x[j] = f8{};
#pragma unroll
          for (int k = 0; k < 4; k++)
#pragma unroll
            for (int j = 0; j < J; j++) x[j] = MMA(a[k], __builtin_bit_cast(b16, qr[j][k]), x[j]);
        };
        auto values = [&](int d, b16 *v) {
          lchar *at = lds + (slot * KB + value_lane) + d * 32;
#pragma unroll
          for (int i = 0; i < 4; i++)
            v[i] = __builtin_bit_cast(b16, B8{__builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)(at + i * 32)),
                                             __builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)(at + i * 32 + 16 * KB))});
        };
        auto product = [&](int d, const b16 *v) {
#pragma unroll
          for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < J; j++) acc[d + i][j] = MMA(v[i], __builtin_bit_cast(b16, weights[j]), acc[d + i][j]);
        };
        f8 x[J], y[J];
        b16 other[4], v0[4], v1[4];
        score(next, x);
        __builtin_amdgcn_s_setprio_inc_wg(2);
        keys(slot, 1, other);
        softmax(x, 0);
        score(other, y);
        __builtin_amdgcn_s_setprio_inc_wg(2);
        values(0, v0);
        softmax(y, 1);
        product(0, v0);
        __builtin_amdgcn_s_setprio_inc_wg(2);
        values(4, v1);
        if (c + 1 < chunks) keys(slot + CK, 0, next);
        product(4, v1);
        __builtin_amdgcn_s_setprio_inc_wg(2);
      }
      bool again = false;
#pragma unroll
      for (int j = 0; j < J; j++) {
        f2 any[4] = {};
#pragma unroll
        for (int d = 0; d < 8; d++)
#pragma unroll
          for (int e = 0; e < 8; e += 2) any[e / 2] += f2{acc[d][j][e], acc[d][j][e + 1]};
        any[0] += any[1], any[2] += any[3], any[0] += any[2];
        float none = (any[0][0] + any[0][1]) * 0.f;
        sum[j] += __shfl_xor(sum[j], 16, 32), none += __shfl_xor(none, 16, 32);
        if (i0 + 2 * j + l0 % 16 / 8 >= s.rows) continue;
        const float move = !(sum[j] <= 0x1p110f) || none != 0 ? 200.f : sum[j] < 0x1p-90f ? -200.f : 0.f;
        ref[j] += move, again |= move != 0;
      }
      if (round == 3 || !__ballot(again)) break;
      if (!round && !l0) atomicAdd(p.redone, 1u);
    }
#pragma unroll
    for (int j = 0; j < J; j++) {
      const unsigned other = __shfl_xor(top[j], 16, 32);
      const bool here = l0 < 16 ? top[j] >= other : top[j] > other;
      const unsigned key = (here ? top[j] : other) & 0xffff;
      const lchar *best = lds + (s0 + key / 8 * 16 + (here == (l0 >= 16)) * 8 + key % 8) * KB;
      f8 y{};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const lchar *at = best + l0 / 16 * 32 + k * 64;
        y = MMA(__builtin_bit_cast(b16, U4{*(const lu4 *)at, *(const lu4 *)(at + 16)}), __builtin_bit_cast(b16, qr[j][k]), y);
      }
      float full = 0;
#pragma unroll
      for (int e = 0; e < 8; e++) if (l0 % 8 == e) full = y[e];
      full = l0 % 16 / 8 == l0 / 16 ? __builtin_amdgcn_exp2f(__builtin_fmaf(full, p.scale, -ref[j])) : 0.f;
      full += __shfl_xor(full, 16, 32);
      const float lost = full - (float)(__bf16)full;
      const lchar *value = best + 256 + l0 / 16 * 16;
#pragma unroll
      for (int d = 0; d < 8; d++) {
        const u4 v = *(const lu4 *)(value + d * 32);
        const f8 add{lo(v.x), hi(v.x), lo(v.y), hi(v.y), lo(v.z), hi(v.z), lo(v.w), hi(v.w)};
        acc[d][j] += lost * add;
      }
      const float by = 1.f / (sum[j] + lost);
      u4 o[8];
#pragma unroll
      for (int d = 0; d < 8; d++)
        o[d] = u4{pack(acc[d][j][0] * by, acc[d][j][1] * by), pack(acc[d][j][2] * by, acc[d][j][3] * by),
                  pack(acc[d][j][4] * by, acc[d][j][5] * by), pack(acc[d][j][6] * by, acc[d][j][7] * by)};
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int row = i0 + 2 * j + i, l = lane_again();
        if (row >= s.rows) break;
        if (l % 16 / 8 == i)
#pragma unroll
          for (int d = 0; d < 8; d++) mine[l % 8 * HP + d * 2 + l / 16] = o[d];
        u4 *to_row = (u4 *)(p.out + ((size_t)(st + s.a + row) * p.heads + s.kh * 8) * D * 2);
#pragma unroll
        for (int k = 0; k < 4; k++) to_row[k * 32 + l] = mine[(2 * k + l / 16) * HP + l % 16];
      }
    }
  }
  asm volatile(".Lrun_end_%c0:" : : "n"(J));
}
__device__ inline void fetch_run(int j) {
#ifndef NOPREFETCH
  long pc;
  int from, size;
#define RUN(J) "s_cmp_eq_u32 %3, " #J "\n\ts_cmov_b32 %1, .Lrun_" #J "-.Lfetch_%=\n\ts_cmov_b32 %2, .Lrun_end_" #J "-.Lrun_" #J "\n\t"
  asm volatile("s_getpc_b64 %0\n.Lfetch_%=:\n\ts_mov_b32 %1, 0\n\ts_mov_b32 %2, 0\n\t" RUN(1) RUN(2) RUN(3) : "=&s"(pc), "=&s"(from), "=&s"(size) : "s"(j) : "scc");
#undef RUN
  FETCH_CODE(pc + from, (unsigned)max(size, 0));
#endif
}
extern "C" __global__ __launch_bounds__(NT) void prefill_window_keys(Args p) {
  const int l0 = threadIdx.x % 32, l = l0 % 16, w = uni(threadIdx.x / 32), n = p.rows;
  const int id = by_chiplet(blockIdx.x), kh = id / 4 % 2, me = (id / 8 * 4 + id % 4) * NW + w, waves = gridDim.x / 2 * NW;
  constexpr int B = 4;
  const size_t cols = (size_t)(p.heads + 2 * p.kvh) * D * 2;
  float kw[8];
#pragma unroll
  for (int i = 0; i < 8; i++) kw[i] = p.kw[l * 8 + i];
#pragma clang loop unroll(disable)
  for (int at0 = me; 2 * at0 < n; at0 = uni(at0 + B * waves)) {
    int row[B]; long pos[B], slot[B]; u4 k[B], v[B]; Turn t[B];
#pragma unroll
    for (int i = 0; i < B; i++) {
      row[i] = 2 * (at0 + i * waves) + l0 / 16;
      const int at = row[i] < n ? row[i] : n - 1;
      pos[i] = p.pos[at], slot[i] = row[i] < n ? p.slots[at] : -1;
      const char *from = p.qkv + at * cols + (p.heads + kh) * D * 2 + l * 16;
      k[i] = *(const u4 *)from, v[i] = *(const u4 *)(from + p.kvh * D * 2);
    }
#pragma unroll
    for (int i = 0; i < B; i++) {
      const float *c = p.rope + pos[i] * D + l * 4;
      t[i] = Turn{*(const f4 *)c, *(const f4 *)(c + D / 2)};
    }
#pragma unroll
    for (int i = 0; i < B; i++) {
      const u4 o = norm_turn(k[i], kw, t[i], p.eps);
      if (slot[i] < 0) continue;
      char *to = p.kv + (slot[i] >> p.shift) * p.block + kh * p.head + (slot[i] & (p.page - 1)) * p.token + l * 16;
      *(u4 *)to = o, *(u4 *)(to + 2 * D) = v[i];
    }
  }
}
extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2))) void prefill_window(Args p) {
  __shared__ u4 kvl[SLOTS * PK];
  __shared__ u4 turned[NW * ROOM];
  Strip s = plan(p);
  s = Strip{uni(s.r), uni(s.kh), uni(s.a), uni(s.rows), uni(s.tiles), uni(s.st), uni(s.n), uni(s.old)};
  if (!s.rows) return;
  const int w = uni(threadIdx.x / 32), j0 = (s.tiles + 1) / 2, j1 = s.tiles / 2;
  const int j = w < 4 ? j0 : j1, i0 = 2 * (w < 4 ? w * j0 : 4 * j0 + (w - 4) * j1);
  CODE_FETCH_ON;
  fetch_run(j0);
  if (j1 != j0) fetch_run(j1);
  if (j == 3) run<3>(p, kvl, turned, s, i0);
  else if (j == 2) run<2>(p, kvl, turned, s, i0);
  else if (j == 1) run<1>(p, kvl, turned, s, i0);
  else run<0>(p, kvl, turned, s, 0);
}
"""


@functools.cache
def _function(device: int, name: str) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


@functools.cache
def _redone(device: int) -> torch.Tensor:
    return torch.zeros(1, dtype=torch.int32, device=torch.device("cuda", device))


def prepare(device: torch.device) -> None:
    """Compile and load ahead of the first step."""
    for name in KERNELS:
        _function(device.index, name)
    _redone(device.index)


def prefill_window(
    qkv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`qkv` [rows, (8 + 1 + 1) * KV heads * 128] before the norms."""
    kv_heads, page = kv_cache.shape[1], kv_cache.shape[2]
    heads, rows, requests = _HEADS_PER_KV * kv_heads, qkv.shape[0], seq_lens.shape[0]
    assert qkv.is_contiguous() and qkv.dtype == torch.bfloat16
    assert qkv.shape[1] == (heads + 2 * kv_heads) * _HEAD_DIM
    assert query_start_loc.dtype == seq_lens.dtype == torch.int32
    assert slot_mapping.dtype == positions.dtype == torch.int64
    for w in (cos_sin, q_weight, k_weight):
        assert w.dtype == torch.float32
    if out is None:
        out = qkv.new_empty(rows, heads * _HEAD_DIM)
    assert out.shape == (rows, heads * _HEAD_DIM) and out.is_contiguous()
    tensors = (qkv, out, kv_cache, block_table, seq_lens, query_start_loc, slot_mapping)
    tensors += (positions, cos_sin, q_weight, k_weight, _redone(qkv.device.index))
    groups = -(-kv_heads * (rows // _ROWS + requests) // GROUPS) * GROUPS
    args = struct.pack(
        "<12Q3q8i2f",
        *(x.data_ptr() for x in tensors),
        *(2 * n for n in kv_cache.stride()[:3]),
        *(heads, kv_heads, page, page.bit_length() - 1, block_table.stride(0)),
        *(requests, rows, groups, eps, scale * 1.4426950408889634),
    )
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    for name, count in zip(KERNELS, (GROUPS, groups)):
        fn = _function(qkv.device.index, name)
        grid = (count, 1, 1, 256, 1, 1)
        rc = _hip().hipModuleLaunchKernel(fn, *grid, 0, stream, None, ctypes.addressof(extra))
        _check(rc, name)
    return out


def blocker(kv_cache: torch.Tensor, block_table: torch.Tensor) -> str | None:
    """Why the kernel cannot run on this cache, or None."""
    page = kv_cache.shape[2]
    if kv_cache.dtype != torch.bfloat16 or kv_cache.shape[3] != 2 * _HEAD_DIM:
        return f"cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    if kv_cache.shape[1] != 2:
        return f"{kv_cache.shape[1]} KV heads"
    if kv_cache.stride(3) != 1:
        return f"cache strides {kv_cache.stride()}"
    if page < 32 or page & (page - 1):
        return f"block size {page}"
    if block_table.dtype != torch.int32:
        return f"block table {block_table.dtype}"
    return None
