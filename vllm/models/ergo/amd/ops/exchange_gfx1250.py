# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sublayer boundary of token-sharded prefill steps in one launch: reduce-scatter of the partial
rows, norms, residual, all-gather of the next projection's input. Up to 16,384 rows on four ranks."""

import ctypes
import functools
import os
import struct
from collections.abc import Callable

import torch
import torch.distributed as dist

from vllm.logger import init_logger

from .boundary_gfx1250 import (
    _UNCACHED,
    WORLD,
    H,
    _check,
    _hip,
    _IpcHandle,
    compile_hip,
)
from .chiplets_gfx1250 import let_all_chiplets_overlap
from .exchange_codes_gfx1250 import CHOICE_GROUPS, CHOICE_WORDS
from .exchange_codes_gfx1250 import CHOICES as _CHOICES
from .exchange_codes_gfx1250 import SOURCE as _CODES
from .exchange_teams_gfx1250 import SOURCE as _TEAMS
from .exchange_teams_gfx1250 import WORKERS as TEAMS_WORKERS
from .row_tags_gfx1250 import QKV_TILE_ROWS, Arriving, launch_beside, ready_order
from .shared_send_gfx1250 import launch_values_beside, prepare, send_shared_rows

logger = init_logger(__name__)

MIN_TOKENS = 257
MAX_TOKENS = 16384
WORKERS = 255
FEW_MIN_TOKENS = 3520
_FEW_GROUPS = {
    "exchange_moe_landed": (72, 96, 72),
}
LANDED_MIN_TOKENS = 768
TEAMS_MIN_TOKENS = WORLD * WORKERS + 1
TEAMS_BESIDE_TOKENS = (1600, 3200)
CODES_MIN_TOKENS = 2560
ROWS_MIN_TOKENS = 4600
TOP_K = 8
LANDED_BIT = 1 << 14
TEAMS_BIT = 1 << 13
CODES_BIT = 1 << 12
_ROW_B = 2 * H

_SOURCE = r"""
#include <hip/hip_runtime.h>
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef unsigned long long u64;
constexpr int H = 8192, W = 4, NT = 512, NW = 16, MAXG = 256;
constexpr int DONE = 0, SENT = W * MAXG, SET = SENT + W * MAXN, STOP = 2 * SET, WORDS = STOP + 1;
#define PARITY(call) (((call) & 1) * SET)
constexpr u64 EMPTY = 1ull << 63;
#define DEADLINE 6000000000ull
struct Px {
  const v4 *a, *s;
  v4 *box[W];
  v4 *full[W];
  u64 *word[W];
  u64 number;
  const f4 *res; f4 *rout;
  const f4 *pw, *bc, *rc, *nw, *ss;
  float eps;
  int me, n, tokens, workers, where;
  const v4 *rows; const f4 *scale; const float *weight; const int *ids, *row, *slot;
};
#define BOX(r) q.box[r]
#define FULL(r) q.full[r]
__device__ inline v4 *landing(const Px &q, int rank, int input, int source, int g) { return BOX(rank) + ((size_t)(input * (W - 1) + (source - rank - 1 + W) % W) * MAXN + g) * (H / 8); }
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
__device__ inline unsigned rnd(float f) { unsigned b = __builtin_bit_cast(unsigned, f); return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u; }
__device__ inline float bf(float f) { return __builtin_bit_cast(float, rnd(f)); }
__device__ inline unsigned pack(float a, float b) { return (rnd(a) >> 16) | rnd(b); }
__device__ inline float wave_sum(float v) {
  int i = __builtin_bit_cast(int, v);
  v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, true, true));
  i = __builtin_bit_cast(int, v); v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(i, i, 0x160 + 8, 15, 15, true));
  i = __builtin_bit_cast(int, v); v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(i, i, 0x160 + 4, 15, 15, true));
  i = __builtin_bit_cast(int, v); v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(i, i, 0x160 + 2, 15, 15, true));
  i = __builtin_bit_cast(int, v); v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(i, i, 0x160 + 1, 15, 15, true));
  return v;
}
__device__ inline void group_barrier() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" : : : "memory");
}
__device__ inline float parts_sum(const float *part) { const int l = threadIdx.x & 31; return wave_sum(l < NW ? part[l] : 0.f); }
__device__ inline float row_sum(float v, float *part) {
  v = wave_sum(v);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
  group_barrier();
  return parts_sum(part);
}
template <class T> __device__ inline T uni(const T *p) { T v{}; if ((threadIdx.x & 31) == 0) v = *p; return __builtin_bit_cast(T, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v))); }
__device__ inline void put(v4 *p, v4 v) { asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory"); }
__device__ inline void tell(u64 *p, u64 v) { asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory"); }
__device__ inline void landed() { asm volatile("s_wait_asynccnt 0x0\n\ts_wait_storecnt 0x0" : : : "memory"); }
typedef int vi4_ __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) vi4_ gi4_;
typedef __attribute__((address_space(3))) vi4_ li4_;
__device__ inline void push(v4 *to, const v4 *from) { __builtin_amdgcn_global_store_async_from_lds_b128((gi4_ *)to, (li4_ *)from, 0, 24); }
__device__ inline void lds_to_stores(v4 *mine) {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) < 6) asm volatile("ds_or_b32 %0, %1" : : "v"((unsigned)(unsigned long)(li4_ *)(mine - (threadIdx.x & 31))), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
template <int N> __device__ inline void landed_upto() { asm volatile("s_wait_asynccnt %0" : : "n"(N) : "memory"); }
__device__ inline void landed_but(int later) {
  later = __builtin_amdgcn_readfirstlane(later);
#define L4(n) case n: landed_upto<n>(); break; case n + 1: landed_upto<n + 1>(); break; case n + 2: landed_upto<n + 2>(); break; case n + 3: landed_upto<n + 3>(); break;
  switch (later) { L4(0) L4(4) L4(8) L4(12) L4(16) L4(20) L4(24) L4(28) L4(32) L4(36) L4(40) L4(44) L4(48) L4(52) L4(56) default: landed_upto<60>(); }
#undef L4
}
__device__ inline u64 word_of(const Px &q, unsigned call) { return (u64)(unsigned)(q.where << 16 | q.tokens) << 32 | call; }
__device__ inline void give_up(const Px &q) {
#pragma unroll
  for (int r = 0; r < W; r++) tell(q.word[r] + STOP, 1);
  asm volatile("s_wait_storecnt 0x0\n\ts_trap 2" : : : "memory");
}
__device__ inline unsigned poll(const Px &q, const u64 *p, u64 want) {
  u64 t0 = 0;
  for (unsigned k = 1;; k++) {
    u64 v, stop = 0;
    bool late = false;
    asm volatile("global_load_b64 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0" : "=&v"(v) : "v"(p) : "memory");
    if ((v & ~EMPTY) == want) return v >> 63;
    if ((k & 1023) == 0) asm volatile("global_load_b64 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0" : "=&v"(stop) : "v"(q.word[q.me] + STOP) : "memory");
    if ((k & 255) == 0) {
      const u64 now = wall_clock64();
      if (!t0) t0 = now;
      late = now - t0 > DEADLINE;
    }
    if ((unsigned)v == (unsigned)want || stop || late) give_up(q);
  }
}
struct Table { i4 route[32]; unsigned have; };
#ifdef SHARED_LANDED
constexpr bool SEND_SHARED = false;
#else
constexpr bool SEND_SHARED = true;
#endif
template <int IN, bool ROUTES>
__device__ inline unsigned send(const Px &q, int g, float (*part)[NW], Table &tab, v4 *self, v4 (*out)[W - 1][H / 8], int &stores) {
  const int t = threadIdx.x;
  unsigned empty = 0;
  v4 sh[W][2];
  if constexpr (IN == 2 && SEND_SHARED)
#pragma unroll
    for (int o = 0; o < W; o++) { const size_t tok = (size_t)o * q.n + g; if (o != q.me && (int)tok < q.tokens)
#pragma unroll
      for (int p = 0; p < 2; p++) sh[o][p] = q.s[tok * (H / 8) + t + p * NT]; }
  if constexpr (!ROUTES) {
    v4 x[W][2];
#pragma unroll
    for (int o = 0; o < W; o++) { const size_t tok = (size_t)o * q.n + g; if (o != q.me && (int)tok < q.tokens)
#pragma unroll
      for (int p = 0; p < 2; p++) x[o][p] = q.a[tok * (H / 8) + t + p * NT]; }
#pragma unroll
    for (int d = 1; d < W; d++) { const int o = (q.me + d) % W;
#pragma unroll
      for (int p = 0; p < 2; p++) if (o * q.n + g < q.tokens) out[0][d - 1][t + p * NT] = x[o][p]; }
  }
  if constexpr (IN == 2 && SEND_SHARED)
#pragma unroll
    for (int d = 1; d < W; d++) { const int o = (q.me + d) % W;
#pragma unroll
      for (int p = 0; p < 2; p++) if (o * q.n + g < q.tokens) out[1][d - 1][t + p * NT] = sh[o][p]; }
  if constexpr (!ROUTES || SEND_SHARED) lds_to_stores(&out[ROUTES ? 1 : 0][0][t]);
  auto dense = [&](int i, int o) {
    if (i == 1 && !SEND_SHARED) return;
    if (o * q.n + g < q.tokens)
#pragma unroll
      for (int p = 0; p < 2; p++) push(landing(q, o, i, q.me, g) + t + p * NT, &out[i][(o - q.me - 1 + W) % W][t + p * NT]), stores++;
  };
  if constexpr (!ROUTES)
#pragma unroll
    for (int i = 0; i < IN; i++)
#pragma unroll
      for (int d = 1; d < W; d++) dense(i, (q.me + d) % W);
  if constexpr (ROUTES) {
    constexpr int K = 8;
    if (t < W * K) {
      const int to = (q.me + 1 + t / K) % W;
      const size_t tok = (size_t)to * q.n + g;
      const int e = (int)tok < q.tokens ? q.ids[tok * K + t % K] : -1, l = e < 0 ? -1 : q.slot[e];
      const unsigned have = (unsigned)__builtin_amdgcn_ballot_w32(l >= 0);
      if (l >= 0) { const int i = __builtin_popcount(have & ((1u << t) - 1)); tab.route[i] = i4{q.row[tok * K + t % K], l, to, __builtin_bit_cast(int, q.weight[tok * K + t % K])}; }
      if (t == 0) tab.have = have;
    }
    group_barrier();
    const unsigned have = uni(&tab.have);
    const int L = __builtin_popcount(have);
#pragma unroll
    for (int o = 0; o < W; o++) if (!(have >> (o * K) & 0xff)) empty |= 1u << (q.me + 1 + o) % W;
    struct Route { v4 x[2]; f4 c[4]; int to; float w; } next, cur;
    auto load = [&](Route &r, int i) {
      i4 e{};
      if ((t & 31) == 0) e = tab.route[i];
      const size_t row = (size_t)__builtin_amdgcn_readfirstlane(e.x) * (H / 8), sc = (size_t)__builtin_amdgcn_readfirstlane(e.y) * (H / 4);
      r.to = __builtin_amdgcn_readfirstlane(e.z);
      r.w = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(e.w));
#pragma unroll
      for (int p = 0; p < 2; p++) r.x[p] = q.rows[row + t + p * NT];
#pragma unroll
      for (int j = 0; j < 4; j++) r.c[j] = q.scale[sc + (t + (j >> 1) * NT) * 2 + (j & 1)];
    };
    float acc[16] = {};
    if (L) load(next, 0);
    for (int i = 0; i < L; i++) {
      cur = next;
      if (i + 1 < L) load(next, i + 1);
      const float w = cur.w;
      const int to = cur.to;
      float v[16], z = 0;
#pragma unroll
      for (int p = 0; p < 2; p++) { const unsigned d[4] = {cur.x[p].x, cur.x[p].y, cur.x[p].z, cur.x[p].w};
#pragma unroll
        for (int j = 0; j < 4; j++) { v[p * 8 + 2 * j] = lo(d[j]); v[p * 8 + 2 * j + 1] = hi(d[j]); } }
#pragma unroll
      for (int j = 0; j < 16; j++) z += v[j] * v[j];
      const float r = __builtin_amdgcn_rsqf(row_sum(z, part[i & 1]) / H + q.eps);
#pragma unroll
      for (int j = 0; j < 16; j++) acc[j] += bf(v[j] * r * cur.c[j >> 2][j & 3]) * w;
      if (i + 1 == L || next.to != to) {
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const float *a = acc + p * 8;
          const v4 y{pack(a[0], a[1]), pack(a[2], a[3]), pack(a[4], a[5]), pack(a[6], a[7])};
          (to == q.me ? self : out[0][(to - q.me - 1 + W) % W])[t + p * NT] = y;
        }
#pragma unroll
        for (int j = 0; j < 16; j++) acc[j] = 0;
      }
    }
    if (have) {
      lds_to_stores(&out[0][0][t]);
#pragma unroll
      for (int d = 1; d < W; d++) { const int o = (q.me + d) % W; if (!(empty >> o & 1) && o * q.n + g < q.tokens) {
#pragma unroll
        for (int p = 0; p < 2; p++) push(landing(q, o, 0, q.me, g) + t + p * NT, &out[0][d - 1][t + p * NT]), stores++;
        dense(1, o); } }
    }
    if constexpr (SEND_SHARED) lds_to_stores(&self[t]);
#pragma unroll
    for (int d = 1; d < W; d++) { const int o = (q.me + d) % W; if (empty >> o & 1) dense(1, o); }
    group_barrier();
  }
  return empty;
}
template <int IN, bool ROUTES>
__device__ inline void worker(const Px &q, int o, unsigned call) {
  __shared__ float part[W][NW];
  __shared__ unsigned none[W];
  __shared__ Table tab;
  __shared__ v4 self[3][ROUTES ? H / 8 : 1];
  __shared__ v4 out[2][IN][W - 1][H / 8];
  __shared__ v4 next[2][H / 8];
  const int t = threadIdx.x, me = q.me, last = q.tokens - me * q.n, rows = last < q.n ? last : q.n;
  const u64 want = word_of(q, call);
  const int set = PARITY(call);
  const u64 *mine = q.word[me] + set;
  constexpr int AHEAD = 2, RING = AHEAD + 1;
  int stores = 0, mark[RING] = {}, rowed[2] = {};
  unsigned gone[RING] = {};
  auto ahead = [&](int turn) {
    const int g = o + turn * q.workers;
    if (g < q.n) { gone[turn % RING] = send<IN, ROUTES>(q, g, part, tab, self[turn % RING], out[turn & 1], stores); mark[turn % RING] = stores; }
  };
  auto say = [&](int turn) {
    const int g = o + turn * q.workers;
    if (g >= q.n) return;
    landed_but(stores - mark[turn % RING]);
    group_barrier();
    if (t < W && t != me && t * q.n + g < q.tokens) tell(q.word[t] + set + SENT + me * MAXN + g, want | (gone[turn % RING] >> t & 1 ? EMPTY : 0));
  };
  f4 vpb[4], vrc[4], vnw[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
    vpb[k] = q.pw[c] * q.bc[c]; vrc[k] = q.rc[c]; vnw[k] = q.nw[c];
  }
  int turn = 0;
#pragma unroll
  for (int k = 0; k < AHEAD; k++) ahead(k);
  say(0);
  for (int g = o; g < q.n; g += q.workers, turn++) {
    ahead(turn + AHEAD);
    say(turn + 1);
    if (g < rows) {
      const size_t row = (size_t)g * (H / 8), tok = ((size_t)me * q.n + g) * (H / 8) + t, src = tok;
      f4 vres[4], vss[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
        vres[k] = q.res[row * 2 + c];
        if constexpr (IN == 2) vss[k] = q.ss[c];
      }
      if (t < W) none[t] = t != me ? poll(q, mine + SENT + t * MAXN + g, want) : gone[turn % RING] >> me & 1;
      group_barrier();
      v4 in[IN][W][2];
#pragma unroll
      for (int r = 0; r < W; r++) {
        const v4 *p0 = r == me ? q.a + tok : landing(q, me, 0, r, g) + t, *p1 = r == me ? q.s + tok : landing(q, me, 1, r, g) + t;
        const bool skip = ROUTES && uni(&none[r]);
#pragma unroll
        for (int p = 0; p < 2; p++) {
          in[0][r][p] = skip ? v4{0, 0, 0, 0} : ROUTES && r == me ? self[turn % RING][t + p * NT] : p0[p * NT];
          if constexpr (IN == 2) in[1][r][p] = p1[p * NT];
        }
      }
  float a[IN][16];
#pragma unroll
  for (int i = 0; i < IN; i++)
#pragma unroll
    for (int p = 0; p < 2; p++) {
      float sum[8] = {};
#pragma unroll
      for (int r = 0; r < W; r++) {
        const unsigned w[4] = {in[i][r][p].x, in[i][r][p].y, in[i][r][p].z, in[i][r][p].w};
#pragma unroll
        for (int k = 0; k < 4; k++) { sum[2 * k] += lo(w[k]); sum[2 * k + 1] += hi(w[k]); }
      }
#pragma unroll
      for (int k = 0; k < 8; k++) a[i][p * 8 + k] = bf(sum[k]);
    }
  float *b = a[0];
  if constexpr (IN == 2) {
    float z = 0;
#pragma unroll
    for (int k = 0; k < 16; k++) z += a[1][k] * a[1][k];
    const float rms = __builtin_amdgcn_rsqf(row_sum(z, part[0]) / H + q.eps);
#pragma unroll
    for (int k = 0; k < 16; k++) b[k] = bf(b[k] + bf(a[1][k] * rms * vss[k >> 2][k & 3]));
  }
  float z = 0;
#pragma unroll
  for (int k = 0; k < 16; k++) z += b[k] * b[k];
  const float rb = __builtin_amdgcn_rsqf(row_sum(z, part[1]) / H + q.eps);
  z = 0;
#pragma unroll
  for (int k = 0; k < 16; k++) {
    const int f = k >> 2, e = k & 3;
    b[k] = b[k] * rb * vpb[f][e] + vrc[f][e] * vres[f][e];
    z += b[k] * b[k];
  }
#pragma unroll
  for (int k = 0; k < 4; k++) put((v4 *)(q.rout + row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)), __builtin_bit_cast(v4, f4{b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]}));
  const float rn = __builtin_amdgcn_rsqf(row_sum(z, part[2]) / H + q.eps);
  landed_but(stores - rowed[turn & 1]);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    unsigned w[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = p * 8 + 2 * k;
      w[k] = pack(b[e] * rn * vnw[e >> 2][e & 3], b[e + 1] * rn * vnw[(e + 1) >> 2][(e + 1) & 3]);
    }
    const v4 y{w[0], w[1], w[2], w[3]};
    next[turn & 1][t + p * NT] = y;
    put(q.full[me] + src + p * NT, y);
  }
  lds_to_stores(&next[turn & 1][t]);
#pragma unroll
  for (int d = 1; d < W; d++)
#pragma unroll
    for (int p = 0; p < 2; p++) push(FULL((me + d) % W) + src + p * NT, &next[turn & 1][t + p * NT]), stores++;
  rowed[turn & 1] = stores;
    }
  }
  landed();
  group_barrier();
  if (t < W) tell(q.word[t] + set + DONE + me * MAXG + o, want);
}
__device__ inline void finish(const Px &q, unsigned call) {
  const u64 want = word_of(q, call);
  const u64 *mine = q.word[q.me] + PARITY(call) + DONE;
  for (int i = threadIdx.x; i < W * q.workers; i += NT) poll(q, mine + (i / q.workers) * MAXG + i % q.workers, want);
}
template <int IN, bool ROUTES>
__device__ inline void exchange(const Px &q) {
  const int b = blockIdx.x;
  const unsigned call = (unsigned)q.number;
  if (b < q.workers) worker<IN, ROUTES>(q, b, call);
  else finish(q, call);
}
extern "C" __global__ __launch_bounds__(NT) void exchange_dense(Px q) { exchange<1, false>(q); }
extern "C" __global__ __launch_bounds__(NT) void exchange_moe(Px q) { exchange<2, true>(q); }
"""


_FEW = r"""
constexpr int RB = 4, PW = NW / RB, PC = H / 8 / (PW * 32);
template <bool ROUTES> struct Shape { static constexpr int RELAYS = RELAYS_, FINALIZERS = ROUTES ? (FINALIZERS_ ? FINALIZERS_ : 1) : 0, OWNERS = OWNERS_; };
// Words behind
constexpr int READY = (WORDS + 15) / 16 * 16, TAGS = READY + 2 * W * MAXN, ALL_WORDS = TAGS + W * MAXN / 2;
#define SECOND(call) (((call) & 1) * W * MAXN)
#define READY_WORD(g, o) (q.word[me] + READY + SECOND(call) + (g) * W + (o))
#define TAG(rank, token) ((unsigned *)(q.word[rank] + TAGS) + (token))
__device__ inline void mark(unsigned *p, unsigned v) { asm volatile("global_store_b32 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory"); }
// Behind the experts `a`
__device__ inline v4 *routed_rows(const Px &q) { return const_cast<v4 *>(q.a); }
__device__ inline u64 ask(const u64 *p) { return (threadIdx.x & 31) == 0 ? __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) : 0; }
template <bool ROUTES> __device__ inline void relay(const Px &q, int b, unsigned call, v4 *room) {
  const int l = threadIdx.x & 31, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), me = q.me, U = Shape<ROUTES>::RELAYS * NW;
  const int last = q.tokens - me * q.n, rows = last < q.n ? last : q.n;
  const u64 want = word_of(q, call); const int set = PARITY(call);
  v4 *mine = room + wv * 1024 + l;
  const int u = b * NW + wv;
  int at[3] = {u, u, u};
  auto there = [&](int k) {
    if (k == 2) return at[2] / 3 < rows;
    while (at[k] < 3 * q.n && (me + 1 + at[k] % 3) % W * q.n + at[k] / 3 >= q.tokens) at[k] += U;
    return at[k] < 3 * q.n; };
  auto word = [&](int k) { return k == 2 ? q.word[me] + set + SENT + me * MAXN + at[2] / 3 : READY_WORD(at[1] / 3, (me + 1 + at[1] % 3) % W); };
  auto state_of = [&](u64 v) { return __builtin_amdgcn_readfirstlane((v & ~EMPTY) != want ? 0 : v >> 63 ? 2 : 1); };
  unsigned idle = 0; u64 t0 = 0, seen[3] = {0, 0, 0};
  bool left[3] = {!ROUTES && there(0), ROUTES && there(1), there(2)};
  while (left[0] || left[1] || left[2]) {
    int kind = -1, state = 1;
    if (left[2] && (state = state_of(seen[2]))) kind = 2;
    else if (ROUTES && left[1] && (state = state_of(seen[1]))) kind = 1;
    else if (left[0]) kind = 0, state = 1;
    if (kind < 0) {
      if (left[2]) seen[2] = ask(word(2));
      if (ROUTES && left[1]) seen[1] = ask(word(1));
      if ((++idle & 255) == 0) { const u64 now = wall_clock64(); if (!t0) t0 = now; const u64 stop = ask(q.word[me] + STOP); if (__builtin_amdgcn_readfirstlane((int)stop) || now - t0 > DEADLINE) { if (l == 0) give_up(q); } }
      continue;
    }
    t0 = 0;
#ifdef PIECE_IN_SCRATCH
    const int piece = at[kind];
    at[kind] += U; left[kind] = there(kind);
#else
    const int piece = kind == 2 ? at[2] : kind == 1 ? at[1] : at[0];
    if (kind == 2) at[2] += U, left[2] = there(2);
    else if (kind == 1) at[1] += U, left[1] = there(1);
    else at[0] += U, left[0] = there(0);
#endif
    const int g = piece / 3, o = (me + 1 + piece % 3) % W;
    if (state == 2) { if (l == 0) tell(q.word[o] + set + SENT + me * MAXN + g, want | EMPTY); seen[1] = left[1] ? ask(word(1)) : 0; continue; }
    const size_t tok = ((size_t)o * q.n + g) * (H / 8) + l, fin = ((size_t)me * q.n + g) * (H / 8) + l;
    const v4 *from = kind == 2 ? q.full[me] + fin : kind == 1 ? routed_rows(q) + tok : q.a + tok;
#pragma unroll
    for (int i = 0; i < 32; i++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4_ *)(from + i * 32), (li4_ *)(mine + i * 32), 0, 16);
    asm volatile("s_wait_asynccnt 0x0" : : : "memory");
    lds_to_stores(mine);
    { v4 *to = kind == 2 ? q.full[o] + fin : landing(q, o, 0, me, g) + l;
#pragma unroll
      for (int i = 0; i < 32; i++) push(to + i * 32, mine + i * 32); }
    seen[2] = left[2] ? ask(word(2)) : 0;
    if constexpr (ROUTES) seen[1] = left[1] ? ask(word(1)) : 0;
    asm volatile("s_wait_asynccnt 0x0" : : : "memory");
    if (kind == 2) { if (l == 0) mark(TAG(o, me * q.n + g), call); }
    else if (l == 0) tell(q.word[o] + set + SENT + me * MAXN + g, want);
  }
  landed(); group_barrier();
  if (threadIdx.x < W) tell(q.word[threadIdx.x] + set + DONE + me * MAXG + b, want);
}
struct Team {
  unsigned *count; float (*sums)[PW]; unsigned met; int l, part;
  __device__ inline void meet() {
    asm volatile("s_wait_dscnt 0x0" : : : "memory"); met += PW;
    if (l == 0) __hip_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    for (;;) { unsigned v = 0; if (l == 0) v = __hip_atomic_load(count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); if (__builtin_amdgcn_readfirstlane(v) >= met) break; }
    asm volatile("" : : : "memory"); }
  __device__ inline float sum(float z, int k) { z = wave_sum(z); if (!l) sums[k][part] = z; meet(); return wave_sum(l < PW ? sums[k][l] : 0.f); }
};
__device__ inline void finalize(const Px &q, int b, unsigned call, unsigned *count, float (*sums)[4][PW]) {
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), r = wv / PW, part = wv % PW, me = q.me; const u64 want = word_of(q, call);
  if (l == 0) count[r * 32] = 0;
  group_barrier();
  Team team{&count[r * 32], sums[r], 0, l, part}; int k = 0;
  for (int g = b * RB + r; g < q.n; g += Shape<true>::FINALIZERS * RB) {
    const int to = (me + 1 + l / 8) % W; const size_t tok = (size_t)to * q.n + g;
    const int e = (int)tok < q.tokens ? q.ids[tok * 8 + l % 8] : -1, slot = e < 0 ? -1 : q.slot[e];
    const unsigned have = (unsigned)__builtin_amdgcn_ballot_w32(slot >= 0);
    int row = 0; float w = 0; if (slot >= 0) { row = q.row[tok * 8 + l % 8]; w = q.weight[tok * 8 + l % 8]; }
    unsigned empty = 0;
    for (int oi = 0; oi < W; oi++) {
      const int o = (me + 1 + oi) % W; unsigned m = have >> (8 * oi) & 0xff; if (!m) { empty |= 1u << o; continue; }
      if (o * q.n + g >= q.tokens) continue;
      float acc[8 * PC] = {};
      for (; m; m &= m - 1) {
        const int i = __builtin_ctz(m) + 8 * oi; const size_t rr = (size_t)(unsigned)__builtin_amdgcn_readlane(row, i) * (H / 8), sc = (size_t)(unsigned)__builtin_amdgcn_readlane(slot, i) * (H / 4); const float wt = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, w), i));
        v4 x[PC]; f4 c[2 * PC];
#pragma unroll
        for (int i2 = 0; i2 < PC; i2++) x[i2] = q.rows[rr + part * 32 + l + i2 * PW * 32];
#pragma unroll
        for (int i2 = 0; i2 < 2 * PC; i2++) c[i2] = q.scale[sc + (part * 32 + l + (i2 >> 1) * PW * 32) * 2 + (i2 & 1)];
        float z = 0;
#pragma unroll
        for (int i2 = 0; i2 < PC; i2++) { const unsigned y[4] = {x[i2].x, x[i2].y, x[i2].z, x[i2].w};
#pragma unroll
          for (int h = 0; h < 4; h++) { const float a = lo(y[h]), bb = hi(y[h]); z += a * a; z += bb * bb; } }
        const float rn = __builtin_amdgcn_rsqf(team.sum(z, k++ & 3) / H + q.eps);
#pragma unroll
        for (int i2 = 0; i2 < PC; i2++) { const unsigned y[4] = {x[i2].x, x[i2].y, x[i2].z, x[i2].w};
#pragma unroll
          for (int h = 0; h < 4; h++) { const int e2 = 8 * i2 + 2 * h; acc[e2] += bf(lo(y[h]) * rn * c[e2 >> 2][e2 & 3]) * wt; acc[e2 + 1] += bf(hi(y[h]) * rn * c[e2 >> 2][(e2 & 3) + 1]) * wt; } }
      }
      v4 *out = routed_rows(q) + ((size_t)o * q.n + g) * (H / 8) + part * 32 + l;
#pragma unroll
      for (int i2 = 0; i2 < PC; i2++) { const float *a = acc + 8 * i2; put(out + i2 * PW * 32, v4{pack(a[0], a[1]), pack(a[2], a[3]), pack(a[4], a[5]), pack(a[6], a[7])}); }
    }
    asm volatile("s_wait_storecnt 0x0" : : : "memory"); team.meet();
    if (part == 0 && l < W) tell(READY_WORD(g, l), want | (empty >> l & 1 ? EMPTY : 0));
  }
  landed();
}
template <bool ROUTES> __device__ inline void owner(const Px &q, int b, unsigned call, v4 *room, unsigned *count, float (*sums)[4][PW]) {
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), r = wv / PW, part = wv % PW, me = q.me, last = q.tokens - me * q.n, rows = last < q.n ? last : q.n;
  const u64 want = word_of(q, call); const int set = PARITY(call); const u64 *words = q.word[me] + set;
  f4 *wpb = (f4 *)room, *wrc = wpb + 2048, *wnw = wrc + 2048, *wss = wnw + 2048;
  if (l == 0) count[r * 32] = 0;
  for (int c = t; c < 2048; c += NT) { wpb[c] = q.pw[c] * q.bc[c]; wrc[c] = q.rc[c]; wnw[c] = q.nw[c]; if constexpr (ROUTES) wss[c] = q.ss[c]; }
  group_barrier();
  Team team{&count[r * 32], sums[r], 0, l, part};
  for (int g = b * RB + r; g < rows; g += Shape<ROUTES>::OWNERS * RB) {
    unsigned pl = part * 32 + l;
#define HIDE asm volatile("" : "+v"(pl) : : "memory")
    unsigned nm = 0;
    if constexpr (ROUTES) {
    unsigned none = 0;
    if (part == 0 && l < W) none = l == me ? poll(q, READY_WORD(g, me), want) : poll(q, words + SENT + l * MAXN + g, want);
    nm = part == 0 ? (unsigned)__builtin_amdgcn_ballot_w32(none != 0) : 0;
    if (part == 0 && l == 0) sums[r][3][0] = __builtin_bit_cast(float, nm);
    team.meet();
    { float f = 0; if (l == 0) f = sums[r][3][0]; nm = (unsigned)__builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, f)); }
    } else { if (part == 0 && l < W && l != me) poll(q, words + SENT + l * MAXN + g, want); team.meet(); }
    float b_[8 * PC], z = 0; unsigned b0[4 * PC], a1[4 * PC];
    auto add = [&](int input, unsigned *a, float &sq) {
      u64 at[W]; unsigned keep[W];
#pragma unroll
      for (int s = 0; s < W; s++) { const u64 own = (u64)((input ? q.s : ROUTES ? routed_rows(q) : q.a) + ((size_t)me * q.n + g) * (H / 8)), in_ = (u64)(q.box[me] + ((size_t)(input * (W - 1) + ((s - me - 1 + W) & 3) % (W - 1)) * MAXN + g) * (H / 8)); at[s] = s == me ? own : in_; keep[s] = input || !(nm >> s & 1) ? ~0u : 0u; }
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        HIDE; const unsigned lane = pl * 16;
        v4 in[W][PC / 2];
#pragma unroll
        for (int s = 0; s < W; s++)
#pragma unroll
          for (int i = 0; i < PC / 2; i++) in[s][i] = *(const v4 *)((const char *)at[s] + lane + (i + hf * PC / 2) * PW * 32 * 16);
#pragma unroll
        for (int i = 0; i < PC / 2; i++) {
          float f[8] = {};
#pragma unroll
          for (int s = 0; s < W; s++) { const unsigned w[4] = {in[s][i].x & keep[s], in[s][i].y & keep[s], in[s][i].z & keep[s], in[s][i].w & keep[s]};
#pragma unroll
            for (int k = 0; k < 4; k++) { f[2 * k] += lo(w[k]); f[2 * k + 1] += hi(w[k]); } }
#pragma unroll
          for (int k = 0; k < 4; k++) { const float u = bf(f[2 * k]), v = bf(f[2 * k + 1]); sq += u * u + v * v; unsigned y = pack(u, v); asm volatile("" : "+v"(y)); a[4 * (i + hf * PC / 2) + k] = y; }
        } }
    };
    if constexpr (!ROUTES) add(0, b0, z);
    else {
    float dummy = 0; add(0, b0, dummy);
    add(1, a1, z);
    { const float rs = __builtin_amdgcn_rsqf(team.sum(z, 2) / H + q.eps); z = 0;
#pragma unroll
      for (int i = 0; i < 2 * PC; i++) { if (!(i & 1)) HIDE; float f2[4]; const f4 sc = wss[(pl + (i >> 1) * PW * 32) * 2 + (i & 1)];
#pragma unroll
        for (int k = 0; k < 4; k++) { const int e = 4 * i + k; const unsigned x = b0[e >> 1], y = a1[e >> 1]; const float v = bf((e & 1 ? hi(x) : lo(x)) + bf((e & 1 ? hi(y) : lo(y)) * rs * sc[k])); f2[k] = v; z += v * v; }
        unsigned y0 = pack(f2[0], f2[1]), y1 = pack(f2[2], f2[3]); asm volatile("" : "+v"(y0), "+v"(y1)); b0[2 * i] = y0; b0[2 * i + 1] = y1; } }
    }
    const float rb = __builtin_amdgcn_rsqf(team.sum(z, 0) / H + q.eps);
    z = 0; HIDE; f4 res[2 * PC];
#pragma unroll
    for (int i = 0; i < 2 * PC; i++) res[i] = q.res[(size_t)g * 2048 + (pl + (i >> 1) * PW * 32) * 2 + (i & 1)];
#pragma unroll
    for (int i = 0; i < 2 * PC; i++) { if (!(i & 1)) HIDE; const int c = (pl + (i >> 1) * PW * 32) * 2 + (i & 1); const f4 pb = wpb[c], rc = wrc[c];
#pragma unroll
      for (int k = 0; k < 4; k++) { const unsigned x = b0[2 * i + (k >> 1)]; const float v = (k & 1 ? hi(x) : lo(x)) * rb * pb[k] + rc[k] * res[i][k]; b_[4 * i + k] = v; z += v * v; }
      put((v4 *)(q.rout + (size_t)g * 2048 + c), __builtin_bit_cast(v4, f4{b_[4 * i], b_[4 * i + 1], b_[4 * i + 2], b_[4 * i + 3]})); }
    
    const float rn = __builtin_amdgcn_rsqf(team.sum(z, 1) / H + q.eps);
#pragma unroll
    for (int i = 0; i < PC; i++) {
      if (!(i & 1)) HIDE; const size_t at = ((size_t)me * q.n + g) * (H / 8) + pl;
      unsigned w[4];
#pragma unroll
      for (int h = 0; h < 2; h++) { const f4 nw = wnw[(pl + i * PW * 32) * 2 + h]; const float *v = b_ + 8 * i + 4 * h; w[2 * h] = pack(v[0] * rn * nw.x, v[1] * rn * nw.y); w[2 * h + 1] = pack(v[2] * rn * nw.z, v[3] * rn * nw.w); }
      put(q.full[me] + at + i * PW * 32, v4{w[0], w[1], w[2], w[3]}); }
    asm volatile("s_wait_storecnt 0x0" : : : "memory"); team.meet();
    if (part == 0 && l == 0) { tell(q.word[me] + set + SENT + me * MAXN + g, want); mark(TAG(me, me * q.n + g), call); }
  }
  landed();
}
template <bool ROUTES> __device__ inline void run(Px &q, v4 *room, unsigned *count, float (*sums)[4][PW]) {
  using S = Shape<ROUTES>;
  const unsigned call = (unsigned)q.number;
  const int b = blockIdx.x;
  if (b < S::RELAYS) relay<ROUTES>(q, b, call, room);
  else if (b < S::RELAYS + S::FINALIZERS) { if constexpr (ROUTES) finalize(q, b - S::RELAYS, call, count, sums); }
  else if (b < S::RELAYS + S::FINALIZERS + S::OWNERS) owner<ROUTES>(q, b - S::RELAYS - S::FINALIZERS, call, room, count, sums);
  else { q.workers = S::RELAYS; finish(q, call); }
}
#define ROOM __shared__ v4 room[16 * 1024]; __shared__ unsigned count[RB * 32]; __shared__ float sums[RB][4][PW]
extern "C" __global__ __launch_bounds__(NT) void exchange_dense_few(Px q) { ROOM; run<false>(q, room, count, sums); }
extern "C" __global__ __launch_bounds__(NT) void exchange_moe_few(Px q) { ROOM; run<true>(q, room, count, sums); }
"""


_TAGS = _FEW[_FEW.index("// Words behind") : _FEW.index("// Behind the experts `a`")]


@functools.cache
def _function(name: str, device: int, rows: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    source, flags = _SOURCE, [f"-DMAXN={rows}"]
    if name == "exchange_teams":
        source = _SOURCE[: _SOURCE.index('extern "C" __global__')] + _TAGS + _TEAMS
    if name.startswith("exchange_codes"):
        if name != "exchange_codes":
            flags.append("-DROWS_LANDED")
        name = "exchange_codes"
        source = _SOURCE[: _SOURCE.index('extern "C" __global__')] + _TAGS + _CODES
    if name == "choices":
        source, flags = _CHOICES, [f"-DGROUPS={CHOICE_GROUPS}"]
    if name.endswith("_few"):
        source = _SOURCE[: _SOURCE.index('extern "C" __global__')] + _FEW
        relays, finalizers, owners = _FEW_GROUPS[name.removesuffix("_few")]
        flags += [f"-DRELAYS_={relays}", f"-DFINALIZERS_={finalizers}", f"-DOWNERS_={owners}"]
        if os.environ.get("VLLM_ERGO_FEW_SCRATCH") == "1":
            flags.append("-DPIECE_IN_SCRATCH")
    if "_landed" in name:
        flags.append("-DSHARED_LANDED")
        name = name.replace("_landed", "")
    code = compile_hip(source, flags=tuple(flags))
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode())
    _check(rc, f"kernel {name}")
    return fn


class PrefillExchange:
    """The memory one rank shares for the exchange, created collectively."""

    def __init__(
        self, rank: int, cpu_group, device: torch.device, max_tokens: int
    ) -> None:
        assert dist.get_world_size(cpu_group) == WORLD and max_tokens <= MAX_TOKENS
        self.rank, self.device, self.max_tokens = rank, device, max_tokens
        self.cpu_group = cpu_group
        hip = _hip()
        new = functools.partial(torch.empty, device=device)
        self.gathered = new(max_tokens, H, dtype=torch.bfloat16)
        self.rows = rows = (MAX_TOKENS if max_tokens > 8192 else 8192) // WORLD
        landing = new(2 * (WORLD - 1) * rows, H, dtype=torch.bfloat16)
        words = ctypes.c_void_p()
        words_n = 2 * WORLD * (256 + rows) + 1
        self._stop = words_n - 1
        self.shared_first = os.environ.get("VLLM_ERGO_SHARED_EARLY") != "0"
        self.teams = self.shared_first and os.environ.get("VLLM_ERGO_EXCHANGE_TEAMS") != "0"
        few = max_tokens >= (TEAMS_BESIDE_TOKENS[0] if self.teams else FEW_MIN_TOKENS)
        few = few and self.shared_first
        self.few = few and os.environ.get("VLLM_ERGO_PREFILL_BESIDE") != "0"
        few = self.few and not self.teams
        self._tags = (words_n + 15) // 16 * 16 + 2 * WORLD * rows
        self._choice_words = self._tags + WORLD * rows // 2
        words_b = 8 * (self._choice_words + CHOICE_WORDS)
        rc = hip.hipExtMallocWithFlags(ctypes.byref(words), words_b, _UNCACHED)
        _check(rc, "hand-over words")
        _check(hip.hipMemsetD32(words, 0, words_b // 4), "hand-over words")
        self.number = 0
        self._arriving: Arriving | None = None
        self._sent: torch.Tensor | None = None
        self._routed = new(max_tokens if few else 0, H, dtype=torch.bfloat16)
        self._landing = landing
        self.owners_choose = os.environ.get("VLLM_ERGO_OWNERS_CHOOSE") != "0"
        self.owners_choose &= max_tokens >= CODES_MIN_TOKENS
        coded = max_tokens if self.owners_choose else 0
        self._codes = new(coded * (H + H // 32), dtype=torch.uint8)
        self._choices = new(coded * 2 * TOP_K, dtype=torch.int32)
        self._choice = 0
        self.rows_sent = self.owners_choose and max_tokens >= ROWS_MIN_TOKENS
        self.rows_sent &= os.environ.get("VLLM_ERGO_MATRIX_SENDS") != "0"
        self._rows: torch.Tensor | None = None
        self._viewed: tuple | None = None
        torch.cuda.synchronize(device)
        own = [landing.data_ptr(), self.gathered.data_ptr(), words.value]
        if self.owners_choose:
            own += [self._codes.data_ptr(), self._choices.data_ptr()]
        self.shared = _share(own, rank, cpu_group)
        self._held: tuple = ()
        for name in ("exchange_dense", "exchange_moe", *_FEW_GROUPS):
            if "_landed" in name:
                if not self.shared_first:
                    continue
                prepare(device, rows)
            _function(name, device.index, rows)
            if few and name in _FEW_GROUPS:
                _function(name + "_few", device.index, rows)
        if self.teams:
            _function("exchange_teams", device.index, rows)
        if self.owners_choose:
            _function("exchange_codes", device.index, rows)
            _function("choices", device.index, rows)
        if self.rows_sent:
            _function("exchange_codes_landed", device.index, rows)
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        size = (self.gathered.nbytes + landing.nbytes) / 2**20
        if self.teams:
            logger.info_once(
                "Ergo prefill exchange: teams behind the experts from %d rows on, QKV beside "
                "them at %s rows.",
                TEAMS_MIN_TOKENS,
                "%d to %d" % TEAMS_BESIDE_TOKENS if self.few else "no",
            )
        if few:
            logger.info_once(
                "Ergo prefill exchange: from %d rows on it leaves compute units to the matrices "
                "beside it; %.0f MiB more a GPU.",
                FEW_MIN_TOKENS,
                self._routed.nbytes / 2**20,
            )
        logger.info_once(
            "Ergo prefill exchange: %.0f MiB shared memory a GPU. A rank stops with "
            "'unspecified launch failure' if a peer runs another exchange or does not "
            "answer for 60 s.",
            size,
        )

    def serves(self, tokens: int) -> bool:
        return (
            MIN_TOKENS <= tokens <= self.max_tokens
            and not torch.cuda.is_current_stream_capturing()
        )

    def begin(self, tokens: int) -> None:
        self._arriving = self._sent = self._rows = None
        if self._beside(tokens):
            ready_order(tokens, QKV_TILE_ROWS, self.device)

    def _beside(self, tokens: int) -> bool:
        if self.teams:
            low, high = TEAMS_BESIDE_TOKENS
            return self.few and low <= tokens <= high
        return self.few and tokens >= FEW_MIN_TOKENS

    def settle(self) -> None:
        self._arriving = None

    def arriving(self, x: torch.Tensor) -> Arriving | None:
        a = self._arriving
        if a is None or x.data_ptr() != self.gathered.data_ptr() or x.shape[0] != a.rows:
            return None
        return a

    def sends_codes(self, tokens: int) -> bool:
        return self.owners_choose and tokens >= CODES_MIN_TOKENS and self.serves(tokens)

    def takes_rows(self, tokens: int) -> bool:
        return self.rows_sent and tokens >= ROWS_MIN_TOKENS and self.sends_codes(tokens)

    def landing(self, owner: int) -> int:
        source = (self.rank - owner - 1) % WORLD
        assert source < WORLD - 1
        return self.shared[owner] + source * self.rows * _ROW_B

    def expect_rows(self, partial: torch.Tensor) -> None:
        assert self._rows is None
        self._rows = partial

    def own_rows(self, tokens: int) -> slice:
        share = -(-tokens // WORLD)
        return slice(self.rank * share, min(tokens, (self.rank + 1) * share))

    def codes(self, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._views(tokens)[:2]

    def choices(self, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._views(tokens)[2:]

    def _views(self, tokens: int) -> tuple[torch.Tensor, ...]:
        if self._viewed is None or self._viewed[0] != tokens:
            codes, scales = self._codes[: tokens * (H + H // 32)].split(
                [tokens * H, tokens * (H // 32)]
            )
            codes = codes.view(torch.float8_e4m3fn).view(tokens, H)
            ids, weights = self._choices[: tokens * 2 * TOP_K].view(2, tokens, TOP_K)
            views = codes, scales.view(tokens, H // 32), weights.view(torch.float32), ids
            self._viewed = tokens, views
        return self._viewed[1]

    def send_choices(self, weights: torch.Tensor, ids: torch.Tensor, tokens: int) -> None:
        rows = self.own_rows(tokens)
        assert ids.shape == weights.shape == (max(0, rows.stop - rows.start), TOP_K)
        assert ids.dtype == torch.int32 and weights.dtype == torch.float32
        assert ids.is_contiguous() and weights.is_contiguous()
        self._choice += 1
        tables = self.shared[4 * WORLD : 5 * WORLD]
        words = [p + 8 * self._choice_words for p in self.shared[2 * WORLD : 3 * WORLD]]
        args = struct.pack(
            "<11Q4i",
            *(ids.data_ptr(), weights.data_ptr(), *tables, *words, self._choice),
            *(self.rank, -(-tokens // WORLD), tokens, 0),
        )
        fn = _function("choices", self.device.index, self.rows)
        launch_beside(fn.value, CHOICE_GROUPS, 512, 0, args, self.device)
        self._chosen = (weights, ids)

    def sends_shared(self, tokens: int) -> bool:
        return self.shared_first and tokens >= LANDED_MIN_TOKENS and self.serves(tokens)

    def send_shared(self, shared: torch.Tensor) -> Callable:
        tokens = shared.shape[0]
        assert self.sends_shared(tokens) and self._sent is None
        assert shared.shape[1] == H and shared.is_contiguous()
        assert shared.dtype == torch.bfloat16
        n = -(-tokens // WORLD)
        send_shared_rows(shared, self.shared[:WORLD], self.rank, n, self.rows)
        self._sent = shared
        return launch_values_beside

    def __call__(
        self,
        partial: torch.Tensor | None,
        residual: torch.Tensor,
        post_weight: torch.Tensor,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        tokens: int,
        where: int,
        shared: torch.Tensor | None = None,
        shared_scale: torch.Tensor | None = None,
        routes: tuple | None = None,
        codes: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logger.info_once("Ergo prefill exchange serves.")
        n = -(-tokens // WORLD)
        assert (routes is None) == (shared is None) == (partial is not None)
        assert residual.shape == (n, H) and residual.dtype == torch.float32
        weights = [post_weight, branch_coef, residual_coef, next_weight]
        weights += [] if shared_scale is None else [shared_scale]
        assert all(w.dtype == torch.float32 and w.numel() == H for w in weights)
        partials = [x for x in (partial, shared) if x is not None]
        assert all(x.shape == (tokens, H) and x.dtype == torch.bfloat16 for x in partials)
        assert all(x.is_contiguous() for x in (*partials, *weights, residual))
        out = torch.empty_like(residual)
        if routes is not None:
            rows, scale, tw, ids, row, slot = routes
            assert rows.stride() == (H, 1) and rows.dtype == torch.bfloat16
            assert scale.is_contiguous() and scale.dtype == torch.float32
            assert tw.shape == ids.shape == row.shape == (tokens, 8)
            assert tw.dtype == torch.float32
            assert ids.dtype == row.dtype == slot.dtype == torch.int32
            assert all(x.is_contiguous() for x in (tw, ids, row, slot))
        name = "exchange_dense" if routes is None else "exchange_moe"
        landed, self._sent = self._sent, None
        if landed is not None:
            if shared is not landed or landed.shape[0] != tokens:
                raise RuntimeError("the exchange does not follow the sender of its shared rows")
            name += "_landed"
            where |= LANDED_BIT
        beside = landed is not None and self._beside(tokens)
        few = beside and not self.teams
        workers = sum(_FEW_GROUPS[name]) if few else WORKERS
        name += "_few" if few else ""
        first = 0 if partial is None else partial.data_ptr()
        if few and partial is None:
            first = self._routed.data_ptr()
        if landed is not None and self.teams and tokens >= TEAMS_MIN_TOKENS:
            name, workers = "exchange_teams", TEAMS_WORKERS
            where |= TEAMS_BIT
        if codes:
            assert routes is None and self.sends_codes(tokens)
            logger.info_once("Ergo prefill exchange: codes, and owners choose the experts.")
            name = "exchange_codes"
            where |= CODES_BIT
        rows, self._rows = self._rows, None
        if rows is not None:
            if not codes or partial is not rows:
                raise RuntimeError("the exchange does not follow the matrix that sent its rows")
            name += "_landed"
            where |= LANDED_BIT
        self.number = self.number % 0xFFFFFFFE + 1
        words = self.shared[2 * WORLD + self.rank]
        self._arriving = None
        if beside:
            tags, stop = words + 8 * self._tags, words + 8 * self._stop
            self._arriving = Arriving(tags, self.number, stop, tokens)
        behind = [0 if x is None else x.data_ptr() for x in (shared, shared_scale)]
        behind += [0] * 6 if routes is None else [x.data_ptr() for x in routes]
        if codes:
            behind[:WORLD] = self.shared[3 * WORLD : 4 * WORLD]
        args = struct.pack(
            "<22Qf5i6Q",
            first,
            behind[0],
            *self.shared[: 3 * WORLD],
            self.number,
            *(x.data_ptr() for x in (residual, out)),
            *(x.data_ptr() for x in weights[:4]),
            behind[1],
            eps,
            self.rank,
            n,
            tokens,
            workers,
            where,
            *behind[2:],
        )
        self._held = (partial, shared, residual, routes)
        fn = _function(name, self.device.index, self.rows)
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        if beside:
            let_all_chiplets_overlap(self.device)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = _hip().hipModuleLaunchKernel(
            fn, workers + 1, 1, 1, 512, 1, 1, 0, stream, None, ctypes.addressof(extra)
        )
        _check(rc, "exchange launch")
        return out, self.gathered[:tokens]


def _share(own: list[int], rank: int, cpu_group) -> list[int]:
    hip = _hip()
    get_range = hip.hipMemGetAddressRange
    get_range.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p]
    mine = []
    for p in own:
        base, size, handle = ctypes.c_void_p(), ctypes.c_size_t(), _IpcHandle()
        _check(get_range(ctypes.byref(base), ctypes.byref(size), p), "address range")
        _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), base), "IPC handle")
        raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
        mine.append((raw, p - base.value))
    everyone: list = []
    for i, r in enumerate(sorted(dist.get_process_group_ranks(cpu_group))):
        box = [mine if i == rank else None]
        dist.broadcast_object_list(box, src=r, group=cpu_group, device="cpu")
        everyone.append(box[0])
    out = []
    for b in range(len(own)):
        for r in range(WORLD):
            if r == rank:
                out.append(own[b])
                continue
            raw, offset = everyone[r][b]
            handle, p = _IpcHandle(), ctypes.c_void_p()
            ctypes.memmove(ctypes.addressof(handle), raw, ctypes.sizeof(handle))
            _check(hip.hipIpcOpenMemHandle(ctypes.byref(p), handle, 1), "IPC open")
            out.append(p.value + offset)
    return out
