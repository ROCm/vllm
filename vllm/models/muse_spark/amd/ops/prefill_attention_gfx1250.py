# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Attention for prompt steps, window and whole-context layers, from normed and rotated FP8
queries and the FP8 cache. Tiles of 16 queries (row and head); the keys of a request are cut into
runs."""

import ctypes
import functools
import struct

import torch

from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON

logger = init_logger(__name__)

PIECES = 256
TILES = 6
_ROWS = 8 * TILES
_HEAD_DIM = 64
_HEADS = 16

_SOURCE = "#define CODE_WAVES 8\n" + COMMON.replace("constexpr int D = 128;", "constexpr int D = 64;") + r"""
#ifndef TILES
#define TILES 6
#endif
#ifndef ENDS
#define ENDS 512
#endif
constexpr int WIDE = 2 * D, HEADS = 16, ROWS = 8 * TILES, PIECES = 256;
constexpr int NW = 8, CK = 64, PK = 17;
#ifndef ROUNDS
#define ROUNDS 8
#endif
constexpr int ROUND = ROUNDS, DEPTH = 2 * ROUND, SAMPLE = 4;
constexpr float TOP = 6.f;
constexpr int SLOT = ROWS * HEADS * (D + 1);
typedef int i2 __attribute__((ext_vector_type(2)));
typedef float f2 __attribute__((ext_vector_type(2)));
typedef int i8 __attribute__((vector_size(32)));
typedef __attribute__((address_space(3))) i2 li2;
typedef volatile __attribute__((address_space(3))) int lint;
typedef const __attribute__((address_space(4))) int cint;
typedef const __attribute__((address_space(4))) float cfloat;
#define FENCE __builtin_amdgcn_sched_barrier(0)
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x64_fp8_fp8(a, b, 0, c, 0, 0)
__device__ inline int uni(int x) { return (int)__builtin_amdgcn_readfirstlane(x); }
struct Args {
  const char *q, *kv; const int *table, *seq, *start;
  float *part; char *out;
  const float *ks, *vs;
  long block, pair, token;
  long qrow;
  int pairs, page, shift, stride, reqs, window; float scale;
  int tiles;
  const unsigned *gate; unsigned need;
  int *plan;
};
__device__ inline void lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier_signal(-1);
  __builtin_amdgcn_s_barrier_wait(-1);
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline int tiles_for(int rows) {
  const int j = (rows + 7) / 8;
  return j <= 1 ? 1 : j <= 2 ? 2 : j <= 4 ? 4 : TILES;
}
__device__ inline int weight(int j) { return 10 * j + 11; }
struct Req {
  int per, tj;
  int st, n, old, full, rest, j, edge;
  __device__ Req(const Args &p, int r) {
    st = uni(p.start[r]), n = uni(p.start[r + 1]) - st, old = uni(p.seq[r]) - n;
    if (old < 0) n = 0;
    tj = p.tiles, per = 8 * tj;
    full = n / per, rest = n % per, j = tiles_for(rest);
    edge = p.window ? old - p.window + 1 : -(1 << 30);
  }
  __device__ int tiles() const { return full + (rest > 0); }
  __device__ int tile_j(int t) const { return t < full ? tj : j; }
  __device__ int from(int t) const { return max(edge + per * t, 0); }
  __device__ int to(int t) const { return old + min(per * (t + 1), n); }
  __device__ int lo(int t) const { return from(t) / CK; }
  __device__ int hi(int t) const { return (to(t) + CK - 1) / CK; }
  __device__ long before(int t) const {
    const long ends = (long)t * (old + ENDS) + (long)per * t * (t + 1) / 2;
    const int zeros = edge >= 0 ? 0 : (int)(((long)-edge + per - 1) / per), m = max(t - zeros, 0);
    const long begins = m ? (long)m * edge + (long)per * m * (2l * zeros + m - 1) / 2 : 0;
    return weight(tj) * (ends - begins);
  }
  __device__ long cost(int t) const { return (long)weight(tile_j(t)) * (to(t) - from(t) + ENDS); }
  __device__ long cost() const { return before(full) + (rest ? cost(full) : 0); }
  __device__ int chunk(long at, int t) const {
    const int key = from(t) + max((int)((unsigned)at / (unsigned)weight(tile_j(t))) - ENDS, 0);
    return min(max(key / CK, lo(t)), hi(t));
  }
};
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
__device__ inline long begin(const Args &p, const Total &s, int g) { return s.cost * p.pairs * g / PIECES; }
struct Place { int kh, r, t, chunk, tile; long from; };
__device__ inline Place locate(const Args &p, const Total &s, long at) {
  int kh = 0;
  long from = 0;
  while (kh < p.pairs && at >= s.cost) at -= s.cost, from += s.cost, kh++;
  Place o{kh, 0, 0, 0, kh * s.tiles, from};
  if (kh == p.pairs) return o;
#pragma clang loop unroll(disable)
  for (int r = 0; r < p.reqs; r++) {
    const Req q(p, r);
    const long c = q.cost();
    if (at < c) {
      int t = 0;
#pragma clang loop unroll(disable)
      for (int step = 1 << 20; step; step >>= 1)
        if (t + step <= q.full && q.before(t + step) <= at) t += step;
      if (t == q.full && !q.rest) t--;
      const long b = q.before(t);
      o.r = r, o.t = t, o.tile += t, o.from = from + b, o.chunk = q.chunk(at - b, t);
      return o;
    }
    at -= c, from += c, o.tile += q.tiles();
  }
  return o;
}
typedef int v4s __attribute__((vector_size(16)));
typedef int v8s __attribute__((vector_size(32)));
__device__ inline void load_keys(const char *from, unsigned to, int rows, int token) {
  const unsigned long long at = (unsigned long long)from;
  const v4s where = {1, uni((int)to), uni((int)at), uni((int)((unsigned)(at >> 32) | 1u << 31))};
  const v8s shape = {3 << 25 | 5 << 22 | 1 << 20, 256 << 16, uni(rows) << 16, 256 << 16, uni(rows), token, 0, 0};
  asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
#ifndef EXPONENTIALS
#define EXPONENTIALS 1
#endif
#if EXPONENTIALS
constexpr float PER_POWER = 1.f, CODE_OF_ONE = 0.f;
__device__ inline float power(float y) { return __builtin_amdgcn_exp2f(y); }
#else
constexpr float PER_POWER = 8.f, CODE_OF_ONE = 56.f;
__device__ inline float power(float y) { return y; }
#endif
__device__ inline u2 to_fp8(const float *w) {
#if EXPONENTIALS
  const auto o = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(f8{w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]}, 1.f);
  return u2{(unsigned)o[0], (unsigned)o[1]};
#else
  unsigned o[2] = {0, 0};
#pragma unroll
  for (int e = 0; e < 8; e++) o[e / 4] = __builtin_amdgcn_cvt_pk_u8_f32(fminf(w[e], 127.f), e % 4, o[e / 4]);
  return u2{o[0], o[1]};
#endif
}
__device__ inline void store16(void *p, u4 v) { *(u4 *)p = v; }
__device__ inline unsigned sayable(unsigned w) { return min(w, ~1u); }
template <int J> __device__ inline void run(const Args &p, u4 *ring, lint *pace, const Place &pl, const Req &rq, int c0, int c1, int piece) {
  asm volatile(".Lrun_%c0:" : : "n"(J));
  const int w = uni(threadIdx.x / 32), l = threadIdx.x % 32, lane = l % 16, half = l / 16, h = w >> 2;
  const int rows = pl.t < rq.full ? rq.per : rq.rest, row0 = pl.t * rq.per, mine = (w & 3) * J * 2, seq = rq.old + rq.n;
  const int first = rq.lo(pl.t), last = rq.hi(pl.t);
  const bool work = mine < rows, whole = c0 == first && c1 == last;
  cint *row_table = (cint *)(p.table + (size_t)pl.r * p.stride);
  const char *kvh = p.kv + pl.kh * p.pair;
  const unsigned ring_at = (unsigned)(unsigned long)(__attribute__((address_space(3))) u4 *)ring;
  constexpr int PER = CK / 2;
  auto issue = [&](int c, int i, int slot) {
    const int base = c * CK + i * PER, n = min(PER, seq - base), to = slot * CK + i * PER;
    if (n > 0) load_keys(kvh + row_table[base >> p.shift] * p.block + (base & (p.page - 1)) * p.token, ring_at + to * PK * 16, n, (int)p.token);
#pragma clang loop unroll(disable)
    for (int e = max(n, 0); e < PER; e = uni(e + 1)) ring[(to + e) * PK + l % 16] = u4{0, 0, 0, 0};
  };
  auto fill = [&](int c) {
#pragma clang loop unroll(disable)
    for (int at = c + w / 2; at < c + ROUND && at < c1; at = uni(at + 4)) issue(at, w % 2, (at - c0) % DEPTH);
  };
  const int sampled[SAMPLE] = {first, first + 1, last - 2, last - 1};
  const bool samples = last - first >= SAMPLE;
  if (samples) issue(sampled[w / 2], w % 2, ROUND + w / 2);
  fill(c0);
  u4 raw[J][2];
#pragma unroll
  for (int j = 0; j < J; j++) {
    const int row = min(mine + j * 2 + lane / 8, rows - 1);
    const u4 *from = (const u4 *)(p.q + (long)(rq.st + row0 + row) * p.qrow + ((pl.kh * 2 + h) * 8 + lane % 8) * D + half * 32);
#pragma unroll
    for (int i = 0; i < 2; i++) asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SE" : "=v"(raw[j][i]) : "v"(from + i) : "memory");
  }
  asm volatile("s_wait_loadcnt 0x0" : : : "memory");
  __builtin_amdgcn_s_setprio(1);
  i8 qr[J];
#pragma unroll
  for (int j = 0; j < J; j++) {
    asm volatile("" : "+v"(raw[j][0]), "+v"(raw[j][1]));
    qr[j] = __builtin_bit_cast(i8, U4{raw[j][0], raw[j][1]});
  }
  const float by_score = p.scale * *(cfloat *)p.ks;
  f8 acc[4][J];
  float total[J], shift[J];
#pragma unroll
  for (int j = 0; j < J; j++) {
    total[j] = 0, shift[j] = 0x1p20f;
#pragma unroll
    for (int d = 0; d < 4; d++) acc[d][j] = f8{};
  }
  const int high = rq.old + row0, low = p.window ? high - p.window + 1 : -(1 << 30);
  auto key = [&](const char *chunk, int s) {
    const u4 *b = (const u4 *)(chunk + (s * 16 + lane) * PK * 16 + half * 32);
    return __builtin_bit_cast(i8, U4{b[0], b[1]});
  };
  auto hide = [&](f8 *y, int j, int base) {
    const int row = mine + j * 2 + lane / 8;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const int at = base + s * 16 + half * 8;
      const int from = min(max(low + row - at, 0), 8), to = min(max(high + row + 1 - at, 0), 8);
      const unsigned seen = (1u << to) - 1 & ~0u << from;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const unsigned keeps = (int)(seen << (31 - e)) >> 31;
        const float v = y[s][e];
        y[s][e] = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, v) & keeps | 0xff800000u & ~keeps);
      }
    }
  };
  auto partly = [&](int base) { return base < low + mine + 2 * J - 1 || base + CK - 1 > high + mine; };
  auto unseen = [&](int base) { return base > high + mine + 2 * J - 1 || base + CK <= low + mine; };
  auto refer = [&](const f8 *y, int j) {
    float top = y[0][0];
#pragma unroll
    for (int e = 1; e < 32; e++) top = fmaxf(top, y[e / 8][e % 8]);
    top = fmaxf(top, __shfl_xor(top, 16, 32));
    return fminf(shift[j], TOP - __builtin_ceilf(top * by_score));
  };
  if (samples) {
    if (c0 + ROUND <= c1 && (c0 + ROUND) * CK <= seq) asm volatile("s_wait_tensorcnt %0" : : "n"(ROUND / 4) : "memory");
    else asm volatile("s_wait_tensorcnt 0" : : : "memory");
    lds_barrier();
#pragma clang loop unroll(disable)
    for (int i = 0; i < SAMPLE && work; i = uni(i + 1)) {
      const int base = uni(sampled[i]) * CK;
      if (unseen(base)) continue;
      const char *chunk = (const char *)(ring + (ROUND + i) * CK * PK) + h * WIDE;
      const i8 keys[4] = {key(chunk, 0), key(chunk, 1), key(chunk, 2), key(chunk, 3)};
      const bool cut = partly(base);
#pragma unroll
      for (int j = 0; j < J; j++) {
        f8 y[4];
#pragma unroll
        for (int s = 0; s < 4; s++) y[s] = MMA(keys[s], qr[j], f8{});
        if (cut) hide(y, j, base);
        shift[j] = refer(y, j);
      }
    }
  }
  const int some0 = uni(max((low + mine) / CK, 0)), some1 = uni((high + mine + 2 * J - 1) / CK + 1);
  const int full0 = uni(max(low + mine + 2 * J - 1 + CK - 1, 0) / CK), full1 = uni((high + mine + 1) / CK);
#pragma clang loop unroll(disable)
  for (int c = c0; c < c1; c = uni(c + 1)) {
    if ((c - c0) % ROUND == 0) {
      asm volatile("s_wait_tensorcnt 0" : : : "memory");
      lds_barrier();
      fill(c + ROUND);
    }
    const int base = c * CK;
    if (!work || c < some0 || c >= some1) continue;
    const char *chunk = (const char *)(ring + (c - c0) % DEPTH * CK * PK) + h * WIDE;
    int partner = c;
    if constexpr (J >= 4) {
      if (l == 0) pace[w] = c;
      partner = pace[w ^ 4];
    }
    i8 keys[4], values[4], weights[J];
    const char *column = chunk + D + (half * 8 + (l & 3) + (l >> 3 & 1) * 4) * PK * 16 + (l & 4) * 2;
#pragma unroll
    for (int s = 0; s < 4; s++) keys[s] = key(chunk, s);
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const i2 v = __builtin_amdgcn_ds_load_tr8_b64_v2i32((li2 *)(column + s * 16 * PK * 16 + d * 16));
        values[d][s * 2] = v.x, values[d][s * 2 + 1] = v.y;
      }
    FENCE;
    const int lead = J >= 4 ? c - uni(partner) : 0;
    if constexpr (J >= 4) {
      if (lead > 0) __builtin_amdgcn_s_setprio(0);
      else if (lead < 0) __builtin_amdgcn_s_setprio(2);
      else __builtin_amdgcn_s_setprio(1);
    }
    FENCE;
    float part[J];
    const i8 ones = {0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838};
    const bool cut = c < full0 || c >= full1;
    const bool all_again = cut || !samples && c == max(c0, some0);
    bool again = all_again;
    if (!again) {
      f8 x[2][4];
#pragma unroll
      for (int s = 0; s < 4; s++) x[0][s] = MMA(keys[s], qr[0], f8{});
      const float by_code = by_score * PER_POWER;
      float code_shift[J];
#pragma unroll
      for (int j = 0; j < J; j++) code_shift[j] = shift[j] * PER_POWER + CODE_OF_ONE;
      auto scale = [&](int t, int s, int e) {
        f8 &v = x[t % 2][s];
        const f2 y = __builtin_elementwise_fma(f2{v[e], v[e + 1]}, f2{by_code, by_code}, f2{code_shift[t], code_shift[t]});
        v[e] = y[0], v[e + 1] = y[1];
      };
#pragma unroll
      for (int t = 0; t <= J; t++) {
        FENCE;
        if (t)
#pragma unroll
          for (int s = 0; s < 4; s++) {
            const f8 &v = x[(t - 1) % 2][s];
            const float a[8] = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
            const u2 o = to_fp8(a);
            weights[t - 1][s * 2] = (int)o.x, weights[t - 1][s * 2 + 1] = (int)o.y;
          }
        FENCE;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          if (t + 1 < J) x[(t + 1) % 2][s] = MMA(keys[s], qr[t + 1], f8{});
          if (t < J) scale(t, 0, 2 * s);
          FENCE;
        }
        if (t == J) break;
#pragma unroll
        for (int s = 0; s < 4; s++)
#pragma unroll
          for (int e = 0; e < 8; e += 2) {
            f8 &v = x[t % 2][s];
            v[e] = power(v[e]);
            FENCE;
            if (s < 3) scale(t, s + 1, e);
            FENCE;
            v[e + 1] = power(v[e + 1]);
            FENCE;
          }
      }
      float all = 0;
#pragma unroll
      for (int j = 0; j < J; j++) part[j] = MMA(ones, weights[j], f8{})[0];
#pragma unroll
      for (int j = 0; j < J; j++) all += part[j];
      again = __ballot(!(all < 0x1p30f)) != 0;
    }
    if (__builtin_expect(again, 0)) {
#pragma unroll
      for (int j = 0; j < J; j++) {
        if (!all_again && !__ballot(!(part[j] < 0x1p30f))) continue;
        f8 y[4];
#pragma unroll
        for (int s = 0; s < 4; s++) y[s] = MMA(keys[s], qr[j], f8{});
        if (cut) hide(y, j, base);
        const float now = refer(y, j), down = __builtin_amdgcn_exp2f(now - shift[j]);
        shift[j] = now;
#pragma unroll
        for (int d = 0; d < 4; d++) acc[d][j] *= down;
        total[j] *= down;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          float z[8];
#pragma unroll
          for (int e = 0; e < 8; e++) z[e] = power((y[s][e] * by_score + now) * PER_POWER + CODE_OF_ONE);
          const u2 o = to_fp8(z);
          weights[j][s * 2] = (int)o.x, weights[j][s * 2 + 1] = (int)o.y;
        }
        part[j] = MMA(ones, weights[j], f8{})[0];
      }
    }
#pragma unroll
    for (int j = 0; j < J; j++) total[j] += part[j];
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int j = 0; j < J; j++) acc[d][j] = MMA(values[d], weights[j], acc[d][j]);
  }
  if (work)
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int row = mine + j * 2 + lane / 8, head = h * 8 + lane % 8;
      if (row >= rows) continue;
      if (whole) {
        const float by = *(cfloat *)p.vs / total[j];
        char *to = p.out + ((size_t)(rq.st + row0 + row) * p.pairs * HEADS + pl.kh * HEADS + head) * D * 2 + half * 16;
#pragma unroll
        for (int d = 0; d < 4; d++) {
          const f8 v = acc[d][j] * by;
          float a[8];
#pragma unroll
          for (int e = 0; e < 8; e++) a[e] = v[e];
          const u4 o = pack8(a);
          store16(to + d * 32, u4{sayable(o.x), sayable(o.y), sayable(o.z), sayable(o.w)});
        }
      } else {
        const float by = __builtin_amdgcn_exp2f(-shift[j]);
        float *slot = p.part + (size_t)(piece + pl.tile) * SLOT, *to = slot + (row * HEADS + head) * D + half * 8;
#pragma unroll
        for (int d = 0; d < 4; d++) {
          const f8 v = acc[d][j] * by;
          store16(to + d * 16, __builtin_bit_cast(u4, f4{v[0], v[1], v[2], v[3]}));
          store16(to + d * 16 + 4, __builtin_bit_cast(u4, f4{v[4], v[5], v[6], v[7]}));
        }
        if (!half) slot[ROWS * HEADS * D + row * HEADS + head] = total[j] * by;
      }
    }
  lds_barrier();
  asm volatile(".Lrun_end_%c0:" : : "n"(J));
}
__device__ inline void fetch_run(int j) {
  long pc;
  int from, size;
#define RUN(J) "s_cmp_eq_u32 %3, " #J "\n\ts_cmov_b32 %1, .Lrun_" #J "-.Lfetch_%=\n\ts_cmov_b32 %2, .Lrun_end_" #J "-.Lrun_" #J "\n\t"
  asm volatile("s_getpc_b64 %0\n.Lfetch_%=:\n\ts_mov_b32 %1, 0\n\ts_mov_b32 %2, 0\n\t" RUN(1) RUN(2) RUN(4) : "=&s"(pc), "=&s"(from), "=&s"(size) : "s"(j) : "scc");
#undef RUN
  FETCH_CODE(pc + from, (unsigned)max(size, 0));
}
extern "C" __global__ __launch_bounds__(32) void prompt_attention_plan(Args p) {
  const Total s = total(p);
  const int g = blockIdx.x;
  Place a = locate(p, s, begin(p, s, g));
  int last = 0;
  if (a.kh < p.pairs) {
    const Req q(p, a.r);
    if (q.rest && begin(p, s, g + 1) > a.from - q.before(a.t) + q.before(q.full)) last = q.j;
    if (p.window && a.chunk > q.lo(a.t)) a.t++, a.tile++, a.chunk = 0;
  }
  const int o[6] = {a.kh, a.r, a.t, a.chunk, a.tile, last};
  if (threadIdx.x < 6) p.plan[g * 8 + threadIdx.x] = o[threadIdx.x];
}
extern "C" __global__ __launch_bounds__(NW * 32) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2))) void prompt_attention(Args p) {
  CODE_FETCH_ON;
  if (p.tiles != TILES) fetch_run(p.tiles);
  __shared__ u4 ring[DEPTH * CK * PK];
  __shared__ int paces[NW];
  lint *pace = (lint *)paces;
  const int at_ = by_chiplet(blockIdx.x), by_half = (at_ >> 2 & 1) * (PIECES / 2) + at_ / 8 * 4 + at_ % 4;
  const int g = p.window || p.pairs != 2 ? (int)blockIdx.x : by_half;
  auto same = [](const Place &a) { return Place{uni(a.kh), uni(a.r), uni(a.t), uni(a.chunk), uni(a.tile), 0}; };
  auto place = [&](int g) { cint *a = (cint *)p.plan + g * 8; return Place{a[0], a[1], a[2], a[3], a[4], 0}; };
  Place at = place(g);
  const Place b = place(g + 1);
  if (const int last = ((cint *)p.plan)[g * 8 + 5]; last && last != p.tiles) fetch_run(last);
  if (p.gate) {
#ifndef FAULT_GATE
    if (uni(threadIdx.x / 32) == 0)
      for (Deadline wait; uni(threadIdx.x == 0 ? tag_load(p.gate) != p.need : 0) != 0; wait.check()) __builtin_amdgcn_s_sleep(1);
#endif
    lds_barrier();
  }
#pragma clang loop unroll(disable)
  for (bool first = true;; first = false) {
    at = same(at);
    if (at.tile > b.tile || at.kh >= p.pairs) break;
    const Req rq(p, at.r);
    if (at.t >= rq.tiles()) {
      at.t = 0, at.r++;
      if (at.r == p.reqs) at.r = 0, at.kh++;
      continue;
    }
    const int lo = first ? max(at.chunk, rq.lo(at.t)) : rq.lo(at.t), hi = at.tile == b.tile ? b.chunk : rq.hi(at.t), j = rq.tile_j(at.t);
    if (lo < hi) {
      if (j == TILES) run<TILES>(p, ring, pace, at, rq, lo, hi, g);
      else if (j == 4) run<4>(p, ring, pace, at, rq, lo, hi, g);
      else if (j == 2) run<2>(p, ring, pace, at, rq, lo, hi, g);
      else run<1>(p, ring, pace, at, rq, lo, hi, g);
    }
    at.t++, at.tile++;
  }
}
extern "C" __global__ __launch_bounds__(NW * 32) void prompt_attention_join(Args p) {
  const int g = blockIdx.x + 1, w = uni(threadIdx.x / 32), l = threadIdx.x % 32;
  const Total s = total(p);
  const long all = s.cost * p.pairs, here = begin(p, s, g);
  if (g >= PIECES || here >= all) return;
  const Place at = locate(p, s, here);
  const Req rq(p, at.r);
  const int rows = at.t < rq.full ? rq.per : rq.rest, lo = rq.lo(at.t), hi = rq.hi(at.t);
  const long end = at.from + rq.cost(at.t);
  if (here == at.from) return;
  int g0 = g, g1 = g;
#pragma clang loop unroll(disable)
  while (g0 > 1 && begin(p, s, g0 - 1) > at.from) g0--;
#pragma clang loop unroll(disable)
  while (g1 + 1 < PIECES && begin(p, s, g1 + 1) < end) g1++;
  auto cut = [&](int k) { return k < g0 ? lo : k > g1 ? hi : rq.chunk(begin(p, s, k) - at.from, at.t); };
#pragma clang loop unroll(disable)
  for (int k = g0 - 1; k <= g1; k++) if (cut(k) == lo && cut(k + 1) == hi) return;
  const int cuts = g1 - g0 + 1, r0 = uni(rows * (g - g0) / cuts), r1 = uni(rows * (g - g0 + 1) / cuts);
  constexpr int R = 8, B = 4;
#pragma clang loop unroll(disable)
  for (int row = r0; row < r1; row = uni(row + R)) {
    f4 acc[R];
    float sum[R];
#pragma unroll
    for (int i = 0; i < R; i++) acc[i] = f4{0, 0, 0, 0}, sum[i] = 0;
#pragma clang loop unroll(disable)
    for (int k = g0 - 1; k <= g1; k = uni(k + B)) {
      f4 v[B][R];
      float t[B][R];
#pragma unroll
      for (int b = 0; b < B; b++) {
        const bool there = k + b <= g1 && cut(k + b) < cut(k + b + 1);
        const float *slot = p.part + (size_t)(k + b + at.tile) * SLOT;
#pragma unroll
        for (int i = 0; i < R; i++) {
          const int y = min(row + i, r1 - 1);
          v[b][i] = f4{0, 0, 0, 0}, t[b][i] = 0;
          if (there) v[b][i] = *(const f4 *)(slot + (y * HEADS + w * 2) * D + l * 4), t[b][i] = slot[ROWS * HEADS * D + y * HEADS + w * 2 + l / 16];
        }
      }
#pragma unroll
      for (int b = 0; b < B; b++)
#pragma unroll
        for (int i = 0; i < R; i++) acc[i] += v[b][i], sum[i] += t[b][i];
    }
#pragma unroll
    for (int i = 0; i < R; i++) {
      if (row + i >= r1) break;
      const f4 o = acc[i] * (*(cfloat *)p.vs / sum[i]);
      *(u2 *)(p.out + (((size_t)(rq.st + at.t * rq.per + row + i) * p.pairs * HEADS + at.kh * HEADS + w * 2) * D + l * 4) * 2) = u2{sayable(pack(o.x, o.y)), sayable(pack(o.z, o.w))};
    }
  }
}
"""
_NAMES = ("prompt_attention", "prompt_attention_join")
_PLAN = "prompt_attention_plan"


@functools.cache
def _functions(device: int) -> dict[str, ctypes.c_void_p]:
    hip, module, found = _hip(), ctypes.c_void_p(), {}
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    for name in (_PLAN, *_NAMES):
        fn = found[name] = ctypes.c_void_p()
        _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return found


def _window_tiles(rows: int, pairs: int) -> int:

    def time(tiles: int) -> int:
        groups = pairs * -(-rows // (8 * tiles))
        return -(-groups // PIECES) * (10 * tiles + 11)

    return min((TILES, 4, 2, 1), key=time)


def _launch(name: str, args: bytes, groups: int, threads: int, beside: bool, device: torch.device) -> None:
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    stream = torch.cuda.current_stream(device).cuda_stream
    rc = _hip().hipExtModuleLaunchKernel(
        *(_functions(device.index)[name], groups * threads, 1, 1, threads, 1, 1, 0),
        *(stream, None, ctypes.addressof(extra), None, None, int(beside)),
    )
    _check(rc, name)


def prompt_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    window: int,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    out: torch.Tensor,
    plan: torch.Tensor | None = None,
    ready: tuple[torch.Tensor, int] | None = None,
    only_plan: bool = False,
) -> torch.Tensor:
    """`q` [rows, 8 x KV heads, 64] FP8 (E4M3), normed and rotated."""
    assert (reason := blocker(q, kv_cache, block_table, out)) is None, reason
    assert query_start_loc.dtype == seq_lens.dtype == torch.int32
    assert k_scale.dtype == v_scale.dtype == torch.float32
    rows, requests, page = q.shape[0], seq_lens.shape[0], kv_cache.shape[2]
    pairs = kv_cache.shape[1] // 2
    tiles = _window_tiles(rows, pairs) if window else TILES
    slots = 0 if window or only_plan else PIECES + pairs * (rows // _ROWS + requests)
    part = torch.empty(
        slots * _ROWS * _HEADS * (_HEAD_DIM + 1), dtype=torch.float32, device=q.device
    )
    block, head, token = kv_cache.stride()[:3]
    make = plan is None or only_plan
    if plan is None:
        assert ready is None, "the plan has to be there"
        plan = torch.empty(PIECES + 1, 8, dtype=torch.int32, device=q.device)
    tensors = (q, kv_cache, block_table, seq_lens, query_start_loc, part, out)
    args = struct.pack(
        "<9Q4q6ifiQI4xQ",
        *(x.data_ptr() for x in (*tensors, k_scale, v_scale)),
        *(block, 2 * head, token, q.stride(0)),
        *(pairs, page, page.bit_length() - 1, block_table.stride(0)),
        *(requests, window, scale * 1.4426950408889634, tiles),
        *((0, 0) if ready is None else (ready[0].data_ptr(), ready[1])),
        plan.data_ptr(),
    )
    if make:
        _launch(_PLAN, args, PIECES + 1, 32, only_plan, q.device)
    for name in () if only_plan else _NAMES[:1] if window else _NAMES:
        beside = ready is not None and name == _NAMES[0]
        _launch(name, args, PIECES, 256, beside, q.device)
    return plan if only_plan else part


def blocker(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    out: torch.Tensor,
) -> str | None:
    """Why the kernel cannot run on these tensors, or None."""
    page, heads = kv_cache.shape[2], 8 * kv_cache.shape[1]
    if q.dtype != torch.float8_e4m3fn or q.shape[1:] != (heads, _HEAD_DIM):
        return f"queries {q.dtype} {tuple(q.shape)}"
    if q.stride()[1:] != (_HEAD_DIM, 1):
        return f"query strides {q.stride()}"
    if out.dtype != torch.bfloat16 or out.shape != q.shape or not out.is_contiguous():
        return f"output {out.dtype} {tuple(out.shape)}, strides {out.stride()}"
    if kv_cache.element_size() != 1 or kv_cache.shape[3] != 2 * _HEAD_DIM:
        return f"cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    if kv_cache.shape[1] % 2 or kv_cache.stride(3) != 1 or kv_cache.stride(1) != 128:
        return f"cache {tuple(kv_cache.shape)}, strides {kv_cache.stride()}"
    if page < 64 or page & (page - 1):
        return f"block size {page}"
    if block_table.dtype != torch.int32:
        return f"block table {block_table.dtype}"
    return None


def _by_heads(x: torch.Tensor) -> torch.Tensor:
    return x if x.dim() == 3 else x.view(x.shape[0], -1, _HEAD_DIM)


class PromptAttention:
    """The stage "prompt_attention" of `stages.py`."""

    def __init__(self, device: torch.device) -> None:
        _functions(device.index)
        self._plans: dict[tuple, tuple] = {}
        self._new = functools.partial(torch.empty, PIECES + 1, 8, dtype=torch.int32, device=device)
        self._buffers = [self._new() for _ in range(8)]

    def new_step(self) -> None:
        self._plans.clear()

    def refusal(self, attention, rows, query, key, value, kv_cache, meta, output, **kwargs) -> str | None:
        if query.shape[0] != rows:
            return "rows that belong to no request"
        q = _by_heads(query)
        return blocker(q, kv_cache, meta.block_table, _by_heads(output))

    def __call__(self, layer, query, key, value, kv_cache, meta, output, **kwargs) -> torch.Tensor:
        self._attend(layer, query, kv_cache, meta, output)
        return output

    def plan(self, layer, query, kv_cache, meta, output) -> torch.Tensor:
        key = id(meta), layer.sliding_window
        if key not in self._plans:
            if len(self._plans) == len(self._buffers):
                self._buffers.append(self._new())
            plan = self._buffers[len(self._plans)]
            self._attend(layer, query, kv_cache, meta, output, plan, only_plan=True)
            self._plans[key] = plan, meta
        return self._plans[key][0]

    def beside(self, layer, query, kv_cache, meta, output, ready) -> torch.Tensor:
        plan = self.plan(layer, query, kv_cache, meta, output)
        return self._attend(layer, query, kv_cache, meta, output, plan, ready)

    @staticmethod
    def _attend(layer, query, kv_cache, meta, output, *more, **options) -> torch.Tensor:
        logger.info_once(
            "Muse prompt_attention, %s layers: FP8 queries, keys, values and weights",
            "whole-context" if layer.sliding_window is None else "window",
        )
        return prompt_attention(
            *(_by_heads(query), kv_cache, meta.block_table, meta.seq_lens, meta.query_start_loc),
            *(layer.sliding_window or 0, layer.impl.scale, layer._k_scale, layer._v_scale),
            _by_heads(output),
            *more,
            **options,
        )


def prepare(model, stages) -> PromptAttention | None:
    first = model.layers[0].self_attn
    if first.head_dim != _HEAD_DIM or first.num_heads != 32 or first.num_kv_heads != 4:
        return None
    return PromptAttention(torch.device("cuda", torch.accelerator.current_device_index()))
