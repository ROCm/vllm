# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention of a draft block over a long sliding window, from the raw QKV projection: norms,
rotation, cache write and attention; then the merge of a request's runs of keys."""

import ctypes
import functools
import struct

import torch

from .boundary_gfx1250 import _check, _hip, compile_hip
from .request_shares_gfx1250 import SHARES
from .window_attention_gfx1250 import COMMON, _launcher, pack_tags

GROUPS = 256
MAX_QUERY_LEN = 8
MAX_REQUESTS = 64
FEW_REQUESTS = 32
_HEAD_DIM = 128
_HEADS_PER_KV = 8
_PART = 129
MAX_SCORE = 102.0

_SOURCE = COMMON + r"""
constexpr int NT = 256, NW = 8, CK = 32, PK = 33, PART = 128, PLACES = 2 * GROUPS, FEW = FEW_REQUESTS, LEAST = NW;
constexpr float STRONG = 1.f / 16;
constexpr int DEPTH = 2;
typedef __attribute__((address_space(3))) u4 lu4;
typedef __attribute__((address_space(3))) char lchar;
typedef const __attribute__((address_space(4))) int cint;
struct Args {
  const char *qkv; char *kv; const int *table, *seq, *start; const long *slots;
  const float *qw, *kw; float *part; char *out;
  const long *pos; const char *rope;
  long block, head, token;
  int heads, kvh, page, shift, stride, reqs, per, ql, window, causal; float eps, scale;
  Tags tags;
};
""" + SHARES + r"""
__device__ inline f4 four(const char *p) {
  const u2 v = *(const u2 *)p;
  const unsigned a = v.x, b = v.y;
  return f4{lo(a), hi(a), lo(b), hi(b)};
}
struct Turn { f4 c, n; };
__device__ inline Turn turn_of(const char *rope, long pos) {
  const int l = threadIdx.x % 32;
  return Turn{four(rope + pos * D * 2 + l % 16 * 8), four(rope + pos * D * 2 + (l % 16 + 16) * 8)};
}
__device__ inline u2 norm_turn(u2 raw, f4 weight, Turn turn, float eps) {
  const int l = threadIdx.x % 32;
  const unsigned r0 = raw.x, r1 = raw.y;
  float v[4] = {lo(r0), hi(r0), lo(r1), hi(r1)};
  float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int n = 16; n; n >>= 1) s += __shfl_xor(s, n, 32);
  const float r = __builtin_amdgcn_rsqf(s / D + eps);
  const f4 c = turn.c, n = turn.n;
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] *= r * weight[i];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float o = __shfl_xor(v[i], 16, 32);
    v[i] = l < 16 ? v[i] * c[i] - o * n[i] : v[i] * c[i] + o * n[i];
  }
  return u2{pack(v[0], v[1]), pack(v[2], v[3])};
}
__device__ inline int first_old(const Args &p, int now) { return max(now - p.window + 1, 0) / CK; }
__device__ inline int chunks(const Args &p, int now) { return 1 + (now + CK - 1) / CK - first_old(p, now); }
__device__ inline Shares share(const Args &p) { return share(p, [&](int now) { return chunks(p, now); }); }
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)
template <int J, bool SUMS> __device__ inline void parts(const Args &p) {
  constexpr int AHEAD = J < 4 ? 2 : 1;
  __shared__ u4 ring[NW * DEPTH * CK * PK];
  __shared__ u4 queries[2][J * 16 * 17];
  __shared__ float ends[J * 16][NW];
  const int w = uni(threadIdx.x / 32);
  const unsigned l = threadIdx.x % 32, q = l % 16, h = l / 16;
  if (w < 4) __builtin_amdgcn_s_setprio(3); else __builtin_amdgcn_s_setprio(1);
  mark_other(p.tags);
  const int id = p.kvh == 2 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int kh = p.kvh == 2 ? id >> 2 & 1 : id / p.per, g = p.kvh == 2 ? id / 8 * 4 + id % 4 : id % p.per;
  const Shares shares = share(p);
  const int begins = g * NW, group = kh * p.per + g;
  const Plan one = shares.pick(shares.at(begins));
  if (one.r < 0) return;
  const int cut = min(one.first + one.waves - begins, NW);
  const Plan two = !SUMS && cut < NW ? shares.pick(shares.at(begins + cut)) : Plan{-1};
  const int teams = two.r < 0 ? 1 : 2, team = w < cut ? 0 : 1;
  const Plan pl = team ? two : one;
  const int n = pl.n, now = pl.old, from = first_old(p, now);
  int c0 = 0, c1 = 0;
  if (pl.r >= 0) {
    const int line = chunks(p, now), mine = begins + w - pl.first;
    auto begin = [&](int k) { return (int)(((long)line * k + pl.waves - 1) / pl.waves); };
    c0 = uni(begin(mine)), c1 = uni(begin(mine + 1));
  }
  char *kvh = p.kv + kh * p.head;
  cint *row_table = (cint *)(p.table + (size_t)(pl.r < 0 ? 0 : pl.r) * p.stride);
  const unsigned ring_at = (unsigned)(unsigned long)(lu4 *)ring;
  auto place = [&](int c) {
    int at = uni((w * DEPTH + c % DEPTH) * CK * PK * 16);
    asm volatile("" : "+s"(at));
    return at;
  };
  auto first_key = [&](int c) { return (from + c - 1) * CK; };
  auto load = [&](int c) {
    const int key = first_key(c);
    load_chunk(kvh + row_table[key >> p.shift] * p.block + (key & (p.page - 1)) * p.token, ring_at + place(c), p.token);
  };
#pragma clang loop unroll(disable)
  for (int c = c0 ? c0 : 1; c < c1 && c < c0 + DEPTH; c = uni(c + 1)) load(c);
  const size_t cols = (p.heads + 2 * p.kvh) * D;
  const int mine = w * 2 * J;
  const f4 q_weight = ((const f4 *)p.qw)[l], k_weight = ((const f4 *)p.kw)[l];
#pragma clang loop unroll(disable)
  for (int m = 0; m < teams; m++) {
    const Plan &rq = m ? two : one;
    const int st = uni(rq.st), n = uni(rq.n), first = uni(rq.first) - begins;
    const bool fills = first >= 0 && w < n;
    Turn turn_q[2] = {}, turn_k{};
#pragma unroll
    for (int k = 0; k < 2; k++)
      if (const int row = mine / 8 + k; row < n) turn_q[k] = turn_of(p.rope, p.pos[st + row]);
    if (fills) turn_k = turn_of(p.rope, p.pos[st + w]);
    const int slot = fills ? (int)p.slots[st + w] : -1;
    u2 raw[2 * J + 2];
    auto column = [&](int k) -> long {
      if (k >= 2 * J) return fills ? (st + w) * cols + (p.heads + kh + (k > 2 * J) * p.kvh) * D : -1;
      const int row = (mine + k) / 8;
      return row < n ? (st + row) * cols + (kh * 8 + (mine + k) % 8) * D : -1;
    };
    if constexpr (SUMS) load_parts((const float *)p.qkv, cols, raw, column);
    else
#pragma unroll
      for (int k = 0; k < 2 * J + 2; k++) {
        const long at = column(k);
        raw[k] = at < 0 ? u2{0, 0} : ((const u2 *)(p.qkv + at * 2))[l];
      }
#pragma unroll
    for (int k = 0; k < 2 * J; k++) {
      const bool next = (mine + k) / 8 > mine / 8;
      const Turn turn{next ? turn_q[1].c : turn_q[0].c, next ? turn_q[1].n : turn_q[0].n};
      ((u2 *)&queries[m][(mine + k) * 17])[l] = norm_turn(raw[k], q_weight, turn, p.eps);
    }
    if (first < 0) continue;
    u2 k{0, 0}, v{0, 0};
    if (fills) {
      k = norm_turn(raw[2 * J], k_weight, turn_k, p.eps), v = raw[2 * J + 1];
      if (slot >= 0) {
        char *to = kvh + (slot >> p.shift) * p.block + (slot & (p.page - 1)) * p.token;
        ((u2 *)to)[l] = k;
        ((u2 *)(to + 2 * D))[l] = v;
      }
    }
#pragma unroll
    for (int s = 0; s < CK; s += NW) {
      u2 *to = (u2 *)&ring[(first * DEPTH * CK + w + s) * PK];
      to[l] = s ? u2{0, 0} : k, to[l + 32] = s ? u2{0, 0} : v;
    }
  }
  lds_barrier();
  b16 qr[J][4];
#pragma unroll
  for (int j = 0; j < J; j++)
#pragma unroll
    for (int d = 0; d < 4; d++) {
      const u4 *b = &queries[team][(j * 16 + q) * 17 + d * 4 + h * 2];
      qr[j][d] = __builtin_bit_cast(b16, U4{b[0], b[1]});
    }
  f8 acc[8][J];
  float sum[J], shift[J];
#pragma unroll
  for (int j = 0; j < J; j++) {
    sum[j] = shift[j] = 0;
#pragma unroll
    for (int d = 0; d < 8; d++) acc[d][j] = f8{};
  }
#pragma clang loop unroll(disable)
  for (int c = c0; c < c1; c = uni(c + 1)) {
    if (c + 1 < c1) CHUNKS_LEFT(1); else CHUNKS_LEFT(0);
    const int at = place(c), base = first_key(c);
    lchar *const place_of = (lchar *)(char *)ring + at, *const keys = place_of + (q * PK + h * 2) * 16;
    lchar *const values = place_of + ((h * 8 + l % 8) * PK + 16 + (l >> 3 & 1)) * 16;
    const bool fresh = c == 0;
    const int low = fresh ? 0 : now + 1 - p.window - base, low_row = fresh ? 0 : 1;
    const int high = !fresh ? now - 1 - base : p.causal ? 0 : n - 1, high_row = fresh && p.causal ? 1 : 0;
    const bool cut = fresh || high < CK - 1 || low + n > 1;
    if (!fresh && high < CK - 1)
#pragma clang loop unroll(disable)
      for (int k = high + 1; k < CK; k++) *(lu4 *)(place_of + (k * PK + l) * 16) = u4{0, 0, 0, 0};
    float by = p.scale;
    asm volatile("" : "+v"(by));
    u4 weights[J][2];
    auto score = [&](int half, f8 *x) {
#pragma unroll
      for (int j = 0; j < J; j++) x[j] = f8{};
#pragma unroll
      for (int d = 0; d < 4; d += 2 * AHEAD) {
        b16 a[2 * AHEAD];
#pragma unroll
        for (int i = 0; i < 2 * AHEAD; i++) {
          const lu4 *b = (const lu4 *)(keys + (half * 16 * PK + (d + i) * 4) * 16);
          a[i] = __builtin_bit_cast(b16, U4{b[0], b[1]});
        }
#pragma unroll
        for (int i = 0; i < 2 * AHEAD; i++)
#pragma unroll
          for (int j = 0; j < J; j++) x[j] = MMA(a[i], qr[j][d + i], x[j]);
      }
      if (cut)
#pragma unroll
        for (int j = 0; j < J; j++)
#pragma unroll
          for (int e = 0; e < 8; e++) {
            const unsigned l = lane_again();
            const int k = half * 16 + (int)(l / 16 * 8) + e, row = j * 2 + (int)(l % 16 / 8);
            x[j][e] = (k < low + low_row * row) | (k > high + high_row * row) ? -HUGE_VALF : x[j][e];
          }
    };
    f8 x[2][J];
    score(0, x[0]), score(1, x[1]);
    float best[J];
    bool strong[J], any = false;
#pragma unroll
    for (int j = 0; j < J; j++) {
      best[j] = x[0][j][0];
#pragma unroll
      for (int e = 1; e < 16; e++) best[j] = fmaxf(best[j], x[e / 8][j][e % 8]);
      best[j] = fmaxf(best[j], __shfl_xor(best[j], 16, 32)) * by;
      strong[j] = __builtin_amdgcn_exp2f(best[j] - shift[j]) > (sum[j] + __shfl_xor(sum[j], 16, 32)) * STRONG;
      any |= strong[j];
    }
    if (__ballot(any))
#pragma unroll
      for (int j = 0; j < J; j++) {
        const float to = strong[j] ? best[j] - __builtin_floorf(best[j]) : shift[j], f = __builtin_amdgcn_exp2f(shift[j] - to);
        shift[j] = to, sum[j] *= f;
#pragma unroll
        for (int d = 0; d < 8; d++)
#pragma unroll
          for (int e = 0; e < 8; e++) acc[d][j][e] *= f;
      }
#pragma unroll
    for (int half = 0; half < 2; half++)
#pragma unroll
      for (int j = 0; j < J; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) x[half][j][e] = __builtin_amdgcn_exp2f(__builtin_fmaf(x[half][j][e], by, -shift[j]));
#pragma unroll
    for (int half = 0; half < 2; half++)
#pragma unroll
      for (int j = 0; j < J; j++) {
        float y[8];
#pragma unroll
        for (int e = 0; e < 8; e++) y[e] = x[half][j][e];
        const u4 packed = weights[j][half] = pack8(y);
#pragma unroll
        for (int e = 0; e < 4; e++) sum[j] += lo(packed[e]) + hi(packed[e]);
      }
#pragma unroll
    for (int d = 0; d < 8; d += AHEAD) {
      b16 v[AHEAD];
#pragma unroll
      for (int i = 0; i < AHEAD; i++) {
        lchar *b = values + (d + i) * 32;
        v[i] = __builtin_bit_cast(b16, B8{__builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)b), __builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)(b + 16 * PK * 16))});
      }
#pragma unroll
      for (int i = 0; i < AHEAD; i++)
#pragma unroll
        for (int j = 0; j < J; j++) acc[d + i][j] = MMA(v[i], __builtin_bit_cast(b16, U4{weights[j][0], weights[j][1]}), acc[d + i][j]);
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (c + DEPTH < c1) load(c + DEPTH);
  }
  constexpr int OWN = DEPTH * CK * PK;
  static_assert(OWN >= 16 * J * 32);
  f4 *meet = (f4 *)ring;
#pragma unroll
  for (int j = 0; j < J; j++) {
    const float back = __builtin_amdgcn_exp2f(shift[j]), all = (sum[j] + __shfl_xor(sum[j], 16, 32)) * back;
    if (!h) ends[j * 16 + q][w] = all;
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const unsigned c = d * 2 + e;
        meet[w * OWN + (c * J + j) * 32 + (c ^ q) * 2 + h] = f4{acc[d][j][e * 4], acc[d][j][e * 4 + 1], acc[d][j][e * 4 + 2], acc[d][j][e * 4 + 3]} * back;
      }
  }
  lds_barrier();
  // Four dimensions a lane, once for each request of the group.
#pragma clang loop unroll(disable)
  for (int m = 0; m < teams; m++) {
    const int n = uni((m ? two : one).n), place = group * 2 + m;
    auto other = [&](int k) { return m ? k < cut : k >= cut; };
    f4 o[2 * J] = {}, got[2 * J][NW];
#pragma unroll
    for (int y = 0; y < 2 * J; y++) {
      const unsigned query = mine + y, c = l / 4 * 2 + l % 2;
      const f4 *from = meet + (c * J + query / 16) * 32 + (c ^ query % 16) * 2 + l / 2 % 2;
#pragma unroll
      for (int k = 0; k < NW; k++) got[y][k] = from[k * OWN];
    }
    asm volatile("" : : : "memory");
#pragma unroll
    for (int k = 0; k < NW; k++) {
      if (other(k)) continue;
#pragma unroll
      for (int y = 0; y < 2 * J; y++) o[y] += got[y][k];
    }
#pragma unroll
    for (int y = 0; y < 2 * J; y++)
      if ((mine + y) / 8 < n) store_dev(p.part + ((size_t)place * 64 + mine + y) * PART + l * 4, __builtin_bit_cast(u4, o[y]));
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    if (const int query = mine + l; l < 2 * J && query / 8 < n) {
      float all = 0;
#pragma unroll
      for (int k = 0; k < NW; k++) all += other(k) ? 0.f : ends[query][k];
      asm volatile("global_store_b32 %0, %1, off scope:" HAND : : "v"(p.part + (size_t)PLACES * 64 * PART + (size_t)query * PLACES + place), "v"(all) : "memory");
    }
  }
}
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
KERNEL void attention_parts1(Args p) { PREFETCH_CODE(attention_parts2); parts<1, false>(p); }
KERNEL void attention_parts2(Args p) { PREFETCH_CODE(attention_parts3); parts<2, false>(p); }
KERNEL void attention_parts3(Args p) { PREFETCH_CODE(attention_parts4); parts<3, false>(p); }
KERNEL void attention_parts4(Args p) { PREFETCH_CODE(attention_parts1_sums); parts<4, false>(p); }
KERNEL void attention_parts1_sums(Args p) { PREFETCH_CODE(attention_parts2_sums); parts<1, true>(p); }
KERNEL void attention_parts2_sums(Args p) { PREFETCH_CODE(attention_parts3_sums); parts<2, true>(p); }
KERNEL void attention_parts3_sums(Args p) { PREFETCH_CODE(attention_parts4_sums); parts<3, true>(p); }
KERNEL void attention_parts4_sums(Args p) { PREFETCH_CODE(attention_merge); parts<4, true>(p); }

template <int N> struct Int { static constexpr int value = N; };
extern "C" __global__ __launch_bounds__(128) void attention_merge(Args p) {
  PREFETCH_CODE(attention_merge_many);
  __shared__ float seen[4];
  __shared__ f4 four[4][32];
  const int t = threadIdx.x, l = t % 32, w = uni(t / 32);
  const int id = p.heads == 16 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int row = id / p.heads, head = p.heads == 16 ? (id >> 2 & 1) * 8 + (id >> 3 & 1) * 4 + id % 4 : id % p.heads;
  const Shares shares = share(p);
  const Plan pl = shares.pick(of_row(shares, row));
  const int splits = pl.waves / NW;
  char *const out = p.out + ((size_t)row * p.heads + head) * D * 2;
  if (pl.r < 0) {
    if (p.tags.marks && t < 16 && row < p.start[p.reqs]) store_dev(out + t * 16, u4{0, 0, 0, 0});
    return;
  }
  const int query = (row - pl.st) * 8 + head % 8;
  const size_t place = (size_t)(head / 8 * p.per + pl.first / NW) * 2;
  const unsigned *ends = (const unsigned *)p.part + (size_t)PLACES * 64 * PART + (size_t)query * PLACES + place + t * 2;
  const char *from = (const char *)(p.part + (place * 64 + query) * PART);
  constexpr long STEP = 2 * 64 * PART * 4;
  Deadline wait;
  unsigned end = 0;
#pragma clang loop unroll(disable)
  for (;;) {
    if (t < splits) end = tag_load(ends);
    if (!__ballot(end == MARK)) break;
    wait.check();
  }
  float s = __builtin_bit_cast(float, end);
#pragma unroll
  for (int k = 16; k; k >>= 1) s += __shfl_xor(s, k, 32);
  if (!l) seen[w] = s;
  lds_barrier();
  const int mine = (splits + 3 - w) / 4;
  auto add = [&](auto most) {
    constexpr int M = decltype(most)::value;
    f4 v[M], acc{0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < M; k++)
      v[k] = k < mine ? __builtin_bit_cast(f4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)(from + STEP * uni(w + 4 * k) + l * 16), __ATOMIC_RELAXED, "agent")) : f4{0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < M; k++) acc += v[k];
    return acc;
  };
  f4 acc = splits <= 8 ? add(Int<2>{}) : splits <= 32 ? add(Int<8>{}) : add(Int<32>{});
  four[w][l] = acc;
  if (t < splits) *(unsigned *)ends = MARK;
  lds_barrier();
  if (w) return;
  acc = (four[0][l] + four[1][l]) + (four[2][l] + four[3][l]);
  acc *= 1.f / ((seen[0] + seen[1]) + (seen[2] + seen[3]));
  const u2 o{pack(acc.x, acc.y), pack(acc.z, acc.w)};
  asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"((u2 *)out + l), "v"(o) : "memory");
}
// For many requests, which have few parts each
extern "C" __global__ __launch_bounds__(256) void attention_merge_many(Args p) {
  PREFETCH_CODE(code_end);
  const int t = threadIdx.x, l = t % 32, w = uni(t / 32);
  const int id = p.kvh == 2 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int row = p.kvh == 2 ? id / 8 * 4 + id % 4 : id / p.kvh, kh = p.kvh == 2 ? id >> 2 & 1 : id % p.kvh;
  if (row >= p.start[p.reqs]) return;
  const Shares shares = share(p);
  const Plan pl = shares.pick(of_row(shares, row));
  char *const out = p.out + ((size_t)row * p.heads + kh * 8 + w) * D * 2;
  if (pl.r < 0) return;
  const int query = (row - pl.st) * 8 + w, begin = pl.first / NW, second = pl.first % NW ? 1 : 0;
  const int splits = (pl.first + pl.waves - 1) / NW - begin + 1;
  const size_t place = (size_t)(kh * p.per + begin) * 2;
  unsigned *ends = (unsigned *)p.part + (size_t)PLACES * 64 * PART + (size_t)query * PLACES + place;
  const char *from = (const char *)(p.part + (place * 64 + query) * PART) + l * 16;
  constexpr long STEP = 64 * PART * 4;
  auto at = [&](int part) { return part * 2 + (part ? 0 : second); };
  f4 acc{0, 0, 0, 0};
  float s = 0;
#pragma clang loop unroll(disable)
  for (int k = 0; k < splits; k += 32) {
    const int part = k + l;
    Deadline wait;
    unsigned end = 0;
#pragma clang loop unroll(disable)
    for (;;) {
      if (part < splits) end = tag_load(ends + at(part));
      if (!__ballot(end == MARK)) break;
      wait.check();
    }
    s += __builtin_bit_cast(float, end);
    if (part < splits) ends[at(part)] = MARK;
#pragma clang loop unroll(disable)
    for (int c = k; c < k + 32 && c < splits; c += 8) {
      f4 v[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        v[i] = c + i < splits ? __builtin_bit_cast(f4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)(from + STEP * at(c + i)), __ATOMIC_RELAXED, "agent")) : f4{0, 0, 0, 0};
#pragma unroll
      for (int i = 0; i < 8; i++) acc += v[i];
    }
  }
#pragma unroll
  for (int k = 16; k; k >>= 1) s += __shfl_xor(s, k, 32);
  acc *= 1.f / s;
  const u2 o{pack(acc.x, acc.y), pack(acc.z, acc.w)};
  asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"((u2 *)out + l), "v"(o) : "memory");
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
    parts = torch.empty(2 * GROUPS, 64, _PART, dtype=torch.float32, device=device)
    parts.view(torch.int32).fill_(-1)
    return parts


def prepare(device: torch.device) -> None:
    """Compile, load and allocate outside of graph capture."""
    for tiles in (1, 2, 3, 4):
        _function(f"attention_parts{tiles}", device.index)
        _function(f"attention_parts{tiles}_sums", device.index)
    for name in ("attention_merge", "attention_merge_many"):
        _function(name, device.index)
    _parts(device)


def draft_attention(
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
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    window: int,
    causal: bool,
    output: tuple | None = None,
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
    assert positions.dtype == torch.int64 and max_query_len <= MAX_QUERY_LEN
    assert q_weight.dtype == k_weight.dtype == torch.float32
    assert cos_sin.dtype == torch.bfloat16
    if sums:
        _, out, marks = output
    else:
        out = qkv.new_empty(rows, heads * _HEAD_DIM)
    per = GROUPS // kv_heads
    assert per <= 128, "the merge reads up to 128 parts"
    assert requests <= FEW_REQUESTS or not sums
    assert min(requests, MAX_REQUESTS) <= per, "a request has a workgroup or more"
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    launch = _launcher()
    tiles = (max_query_len + 1) // 2
    merge = ("attention_merge", rows * heads, 128)
    if requests > FEW_REQUESTS:
        merge = ("attention_merge_many", -(-rows * kv_heads // 8) * 8, 256)
    for at in range(0, requests, MAX_REQUESTS):
        tensors = (qkv, kv_cache, block_table[at:], seq_lens[at:], query_start_loc[at:])
        tensors += (slot_mapping, q_weight, k_weight, _parts(qkv.device), out)
        tensors += (positions, cos_sin)
        args = struct.pack(
            "<12Q3q10i2f",
            *(x.data_ptr() for x in tensors),
            *(2 * n for n in kv_cache.stride()[:3]),
            *(heads, kv_heads, page, page.bit_length() - 1, block_table.stride(0)),
            *(min(requests - at, MAX_REQUESTS), per, max_query_len, window),
            *(int(causal), eps, scale * 1.4426950408889634),
        )
        args += pack_tags(None, None, marks, per * kv_heads)
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        for name, groups, threads in (
            (f"attention_parts{tiles}{'_sums' if sums else ''}", per * kv_heads, 256),
            merge,
        ):
            fn = _function(name, qkv.device.index)
            grid = (groups * threads, 1, 1, threads, 1, 1)
            beside = int(sums or name == merge[0])
            rc = launch(
                fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, beside
            )
            _check(rc, name)
    return out


def score_bound(q_weight: torch.Tensor, k_weight: torch.Tensor, scale: float) -> float:
    longest = q_weight.abs().max() * k_weight.abs().max() * _HEAD_DIM
    return longest.item() * scale * 1.4426950408889634


def blocker(kv_cache: torch.Tensor, block_table: torch.Tensor) -> str | None:
    """Why the kernel cannot run on this cache and batch, or None."""
    page = kv_cache.shape[2]
    if kv_cache.dtype != torch.bfloat16 or kv_cache.shape[3] != 2 * _HEAD_DIM:
        return f"cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    if kv_cache.stride(3) != 1:
        return f"cache strides {kv_cache.stride()}"
    if page < 32 or page & (page - 1):
        return f"block size {page}"
    if block_table.dtype != torch.int32:
        return f"block table {block_table.dtype}"
    return None
