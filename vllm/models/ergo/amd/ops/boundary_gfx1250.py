# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sublayer boundary with its all-reduce in one launch, four ranks, up to 448 rows: partial rows
into the peers' mailboxes, sum in rank order (FP32), norms, residual, next input in BF16. The
exchange protocol is that of amd-kernels' `norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8`
(Apache-2.0). Also loads and launches the HIP kernels of this package."""

import ctypes
import functools
import os
import struct

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.model_executor.layers.rocm_placement_gfx1250 import placement_flags
from vllm.model_executor.layers.rocm_replay_gfx1250 import build_hip

logger = init_logger(__name__)

H = 8192
WORLD = 4
MAX_ROWS = 448
NUM_CUS = 256
MAX_SPLIT = 16
BESIDE_ROWS, BESIDE_SPLIT = 32, 4
ROUTE_PARTS = 4
ROUTED_BESIDE_ROWS = 32
ROUTED_TAGS_ROWS = 128
OWNERS_FROM = 129
assert ROUTED_TAGS_ROWS < OWNERS_FROM
OWNERS = {"boundary1": "owners1", "boundary3": "owners3"}
INBOX_ROWS = 256
_ROW_B = H * 2
_DATA_B = 2 * MAX_ROWS * WORLD * 2 * _ROW_B
_UNCACHED = 0x3

DEADLINE = r"""#ifndef PATIENCE
#define PATIENCE 6000000000ull
#endif
struct Deadline {
  int looks = 0;
  unsigned long long first = 0;
  __device__ __forceinline__ void check() {
    if (++looks & 255) return;
    const unsigned long long now = wall_clock64();
    if (!first) first = now;
    if (now - first > PATIENCE) asm volatile("s_trap 2");
  }
};
"""

HELPERS = CODE_FETCH + r"""
#include <hip/hip_runtime.h>
#ifndef HAND
#define HAND "SCOPE_DEV"
#endif
__device__ inline unsigned tag_load(const unsigned *p) {
  unsigned v;
  asm volatile("global_load_b32 %0, %1, off scope:" HAND "\n\ts_wait_loadcnt 0x0" : "=v"(v) : "v"(p) : "memory");
  return v;
}
__device__ inline void tag_store(unsigned *p, unsigned v) {
  asm volatile("global_store_b32 %0, %1, off scope:" HAND : : "v"(p), "v"(v) : "memory");
}
__device__ inline void tag_add(unsigned *p) {
  asm volatile("global_atomic_add_u32 %0, %1, off scope:" HAND : : "v"(p), "v"(1u) : "memory");
}
DEADLINE_STRUCT
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) i4 gi4;
typedef __attribute__((address_space(3))) i4 li4;
constexpr int H = 8192, W = 4, NT = 512, NW = 16, ROWB = 16384, MAXR = 448;
constexpr int ALL_FIT = 72;
constexpr int BESIDE = 32;
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
typedef __bf16 b2 __attribute__((vector_size(4)));
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
__device__ inline float wave_sum(float v) {
  for (int n = 16; n; n >>= 1) v += __shfl_xor(v, n, 32);
  return v;
}
__device__ inline void meet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline float row_sum(float v, float *part) {
  v = wave_sum(v);
  int t = threadIdx.x;
  if ((t & 31) == 0) part[t >> 5] = v;
  meet();
  float s[NW];
#pragma unroll
  for (int i = 0; i < NW; i++) s[i] = part[i];
#pragma unroll
  for (int n = NW / 2; n; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
  return s[0];
}
__device__ inline void put(char *p, v4 v) {
  asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory");
}
__device__ inline void lds_to_stores(v4 *mine) {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) < 6) asm volatile("ds_or_b32 %0, %1" : : "v"((unsigned)(unsigned long)(li4 *)(mine - (threadIdx.x & 31))), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
#ifndef MB_LOAD
#define MB_LOAD "SCOPE_SYS"
#endif
#define ASK(K, OFF) "s_and_b32 exec_lo, %[all], %[m" #K "]\n\tglobal_load_b128 %[v" #K "], %[at], off offset:" #OFF " scope:" MB_LOAD "\n\t"
#define ASK8(A, B, C, D, E, F, G, H) ASK(A, 0) ASK(B, 8192) ASK(C, 32768) ASK(D, 40960) ASK(E, 65536) ASK(F, 73728) ASK(G, 98304) ASK(H, 106496)
#define ASK8B(A, B, C, D, E, F, G, H) ASK(A, 16384) ASK(B, 24576) ASK(C, 49152) ASK(D, 57344) ASK(E, 81920) ASK(F, 90112) ASK(G, 114688) ASK(H, 122880)
#define PACK(K) [v##K] "+&v"(o[K])
#define MASK(K) [m##K] "s"(open[K])
__device__ inline void ask(v4 *o, const char *at, const unsigned *open, bool two) {
  unsigned all;
  if (two)
    asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASK8(0, 1, 2, 3, 4, 5, 6, 7) ASK8B(8, 9, 10, 11, 12, 13, 14, 15)
                 "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
                 : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7), PACK(8),
                   PACK(9), PACK(10), PACK(11), PACK(12), PACK(13), PACK(14), PACK(15)
                 : [at] "v"(at), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4), MASK(5), MASK(6), MASK(7), MASK(8), MASK(9),
                   MASK(10), MASK(11), MASK(12), MASK(13), MASK(14), MASK(15)
                 : "memory", "scc");
  else
    asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASK8(0, 1, 2, 3, 4, 5, 6, 7) "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
                 : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7)
                 : [at] "v"(at), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4), MASK(5), MASK(6), MASK(7)
                 : "memory", "scc");
}
__device__ inline bool gap(v4 v) { return v.x == ~0u || v.y == ~0u || v.z == ~0u || v.w == ~0u; }
__device__ inline v4 sendable(v4 v) {
  return v4{v.x == ~0u ? ~1u : v.x, v.y == ~0u ? ~1u : v.y, v.z == ~0u ? ~1u : v.z, v.w == ~0u ? ~1u : v.w};
}

template <class T> __device__ inline T *use_of(T *uses, int i) { return uses + (size_t)i * 64; }
__device__ inline void leave(unsigned *uses, int g, unsigned use, int split) {
  if (threadIdx.x) return;
  unsigned *left = use_of(uses, MAXR + g);
  if (__hip_atomic_fetch_add(left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != (unsigned)split) return;
  __hip_atomic_store(left, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(use_of(uses, g), use + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

struct Routes {
  const v4 *rows;
  const f4 *scale;
  const float *weight;
  const int *row, *slot;
  float eps;
  const f4 *squares;
  int parts;
  int marked;
  const unsigned *tags = nullptr;
};
constexpr int NOT_YET = -2, TABLES = H / 64;
__device__ inline void shared_here(const unsigned *tags) {
  const int t = threadIdx.x;
  Deadline wait;
  if (t < TABLES)
    while (tag_load(tags + t * 64) != 1u) wait.check();
  __syncthreads();
}

#define AT(K) [a##K] "v"(at[K])
#define ASKR(K) "s_and_b32 exec_lo, %[all], %[m" #K "]\n\tglobal_load_b128 %[v" #K "], %[a" #K "], off scope:" HAND "\n\t"
__device__ inline void ask_rows(v4 *o, const v4 *const *at, const unsigned *open) {
  unsigned all;
  asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASKR(0) ASKR(1) ASKR(2) ASKR(3) ASKR(4) ASKR(5) ASKR(6) ASKR(7) ASKR(8) ASKR(9) ASKR(10) ASKR(11)
               "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
               : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7), PACK(8), PACK(9), PACK(10), PACK(11)
               : AT(0), AT(1), AT(2), AT(3), AT(4), AT(5), AT(6), AT(7), AT(8), AT(9), AT(10), AT(11), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4),
                 MASK(5), MASK(6), MASK(7), MASK(8), MASK(9), MASK(10), MASK(11)
               : "memory", "scc");
}
__device__ inline void unwrite(const v4 *p) {
  asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p), "v"(v4{~0u, ~0u, ~0u, ~0u}) : "memory");
}
template <bool ONE = false, class F>
__device__ inline void route_row(const Routes &r, int g, int q, int parts, char *const *buf, long set, int me, v4 *lds, float (*part)[NW], int to, F leaves_too) {
  const int t = threadIdx.x;
  constexpr int K = 8, B = 4;
  const int n = H / 8 / parts, first = q * n;
  const int mine = g * K + (t & 7);
  int row, slot, weight;
  asm volatile("global_load_b32 %0, %3, off\n\tglobal_load_b32 %1, %4, off\n\tglobal_load_b32 %2, %5, off\n\ts_wait_loadcnt 0x0"
               : "=&v"(row), "=&v"(slot), "=&v"(weight) : "v"(r.row + mine), "v"(r.slot + mine), "v"(r.weight + mine) : "memory");
  if (r.tags)
    for (Deadline wait; __builtin_expect(__builtin_amdgcn_ballot_w32(weight == NOT_YET) != 0, 0); wait.check())
      weight = (int)tag_load((const unsigned *)r.weight + mine);
  int live = __builtin_amdgcn_ballot_w32(row >= 0) & 255;
#ifdef SHARED_FIRST
  leaves_too();
#endif
  float acc[16] = {};
#pragma clang loop unroll(disable)
  while (live) {
    v4 got[3 * B];
    const v4 *at[3 * B];
    bool wanted[3 * B] = {};
    f4 c[B][4];
    float w[B];
    const int count = __builtin_popcount(live);
#pragma unroll
    for (int i = 0; i < 3 * B; i++) { got[i] = v4{0, 0, 0, 0}; at[i] = r.rows; }
#pragma unroll
    for (int i = 0; i < B; i++) {
      if (i >= count) continue;
      const int k = __builtin_ctz(live);
      live &= live - 1;
      const size_t from = __builtin_amdgcn_readlane(row, k);
      const f4 *scale = r.scale + (size_t)__builtin_amdgcn_readlane(slot, k) * (H / 4) + first * 2;
      w[i] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(weight, k));
      if (r.squares && (t & ~31) < n) { at[2 * B + i] = (const v4 *)r.squares + from * 32 + (t & 31); wanted[2 * B + i] = true; }
#pragma unroll
      for (int p = 0; p < 2; p++)
        if (t + p * NT < n) {
          at[2 * i + p] = r.rows + from * (H / 8) + first + t + p * NT;
          wanted[2 * i + p] = true;
          c[i][2 * p] = scale[(t + p * NT) * 2];
          c[i][2 * p + 1] = scale[(t + p * NT) * 2 + 1];
        }
    }
    Deadline wait;
    unsigned open[3 * B];
#pragma unroll
    for (int i = 0; i < 3 * B; i++) open[i] = __builtin_amdgcn_ballot_w32(wanted[i]);
#pragma clang loop unroll(disable)
    for (;;) {
      ask_rows(got, at, open);
      if (!r.marked) break;
      unsigned any = 0;
#pragma unroll
      for (int i = 0; i < 3 * B; i++) {
        open[i] = __builtin_amdgcn_ballot_w32(wanted[i] && gap(got[i]));
        any |= open[i];
      }
      if (!any) break;
      wait.check();
    }
    if (r.marked)
#pragma unroll
      for (int i = 0; i < 2 * B; i++)
        if (wanted[i]) unwrite(at[i]);
    v4 x[B][2];
    f4 sums[B];
#pragma unroll
    for (int i = 0; i < B; i++) {
      x[i][0] = got[2 * i]; x[i][1] = got[2 * i + 1];
      sums[i] = __builtin_bit_cast(f4, got[2 * B + i]);
    }
    float norm[B];
    if (r.squares) {
#pragma unroll
      for (int i = 0; i < B; i++) norm[i] = i < count ? sums[i].x + sums[i].y + sums[i].z + sums[i].w : 0;
#pragma unroll
      for (int i = 0; i < B; i++) norm[i] = __builtin_amdgcn_rsqf(wave_sum(norm[i]) / H + r.eps);
    }
#pragma unroll
    for (int i = 0; i < B; i++) {
      if (i >= count) continue;
      float v[16], sq = 0;
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const unsigned d[4] = {x[i][p].x, x[i][p].y, x[i][p].z, x[i][p].w};
#pragma unroll
        for (int j = 0; j < 4; j++) { v[p * 8 + 2 * j] = lo(d[j]); v[p * 8 + 2 * j + 1] = hi(d[j]); }
      }
      if (!r.squares) {
#pragma unroll
        for (int j = 0; j < 16; j++) sq += v[j] * v[j];
        norm[i] = __builtin_amdgcn_rsqf(row_sum(sq, part[i & 1]) / H + r.eps);
      }
#pragma unroll
      for (int j = 0; j < 16; j++) acc[j] += bf(v[j] * norm[i] * c[i][j >> 2][j & 3]) * w[i];
    }
  }
#pragma unroll
  for (int p = 0; p < 2; p++) {
    unsigned d[4];
#pragma unroll
    for (int j = 0; j < 4; j++) d[j] = pack(acc[p * 8 + 2 * j], acc[p * 8 + 2 * j + 1]);
    if (t + p * NT < n) lds[t + p * NT] = sendable(v4{d[0], d[1], d[2], d[3]});
  }
#ifndef SHARED_FIRST
  leaves_too();
#endif
  lds_to_stores(&lds[t]);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    if (t + p * NT >= n) continue;
#pragma unroll
    for (int d = 0; d < (ONE ? 1 : W); d++)
      __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(buf[ONE ? to : d] + (set + me) * 2 * ROWB + (first + t + p * NT) * 16),
                                                        (li4 *)&lds[t + p * NT], 0, 24);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
}

"""
HELPERS = HELPERS.replace("DEADLINE_STRUCT\n", DEADLINE)

_SOURCE = HELPERS + r"""
template <int IN, bool RT = false, bool PLAIN = false, bool INBOX = false>
__device__ inline void boundary(const v4 *x, const v4 *s, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout,
                                const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, const f4 *ss, v4 *next, int me,
                                float eps, int rows, int split,
                                unsigned *gate, int number, const unsigned *before, int before_number,
                                const Routes *routes = nullptr) {
  __shared__ float part[3][NW];
#ifndef REG_SEND
  __shared__ v4 lds[IN * (H / 8)];
#endif
  const int t = threadIdx.x;
  int group = blockIdx.x;
  if (rows > ALL_FIT || (RT && routes->marked)) {
    const int routed = RT ? rows * routes->parts : 0, sent = routed + rows * split;
    group += group < routed ? rows * (1 + split) : group < sent ? rows - routed : -sent;
  }
  const int others = split + (RT ? routes->parts : 0);
  if constexpr (RT) {
    if (group >= rows * (1 + split)) {
      const int j = group - rows * (1 + split), g = j / routes->parts, q = j % routes->parts;
      const unsigned *const tag = routes->tags ? routes->tags + TABLES * 64 : use_of(uses, g);
      unsigned made = __scoped_atomic_load_n(tag, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
      const unsigned use = *use_of(uses, g);
      char *buf[W];
#pragma unroll
      for (int r = 0; r < W; r++) buf[r] = bufs[r];
      if (routes->tags)
        for (Deadline wait; __builtin_expect(__builtin_amdgcn_ballot_w32(made != 1u) != 0, 0); wait.check()) made = tag_load(tag);
      asm volatile("" : : : "memory");
      route_row(*routes, g, q, routes->parts, buf, (long)((use & 1) * MAXR + g) * W, me, lds, part, 0, [] __device__() {});
      asm volatile("s_wait_storecnt 0x0" : : : "memory");
      __syncthreads();
      leave(uses, g, use, others);
      return;
    }
  }
  if (group >= rows) {
    const int j = group - rows, g = j / split, q = j % split;
    constexpr int SENT = RT ? 1 : IN;
    const int n = SENT * (H / 8) / split;
    if constexpr (RT)
      if (routes->tags) shared_here(routes->tags);
    const unsigned use = *use_of(uses, g);
    const long set = (long)((use & 1) * MAXR + g) * W;
    char *buf[W];
#pragma unroll
    for (int r = 0; r < W; r++) buf[r] = bufs[r];
#ifdef REG_SEND
    for (int k = t; k < n; k += NT) {
      const int c = q * n + k, i = RT ? 1 : c / (H / 8), o = c % (H / 8);
      const v4 v = sendable((i ? s : x)[(size_t)g * (H / 8) + o]);
#pragma unroll
      for (int d = 1; d < W; d++) put(buf[(me + d) % W] + ((set + me) * 2 + i) * ROWB + o * 16, v);
    }
#else
    for (int k = t; k < n; k += NT) {
      const int c = q * n + k, i = RT ? 1 : c / (H / 8), o = c % (H / 8);
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&(i ? s : x)[(size_t)g * (H / 8) + o], (li4 *)&lds[k], 0, 0);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    lds_to_stores(&lds[t]);
    for (int k = t; k < n; k += NT) {
      const int c = q * n + k, i = RT ? 1 : c / (H / 8), o = c % (H / 8);
      const v4 v = lds[k];
      const bool marker = gap(v);
#pragma unroll
      for (int d = 1; d < W; d++) {
        char *to = buf[(me + d) % W] + ((set + me) * 2 + i) * ROWB + o * 16;
        if (__builtin_expect(marker, 0)) put(to, sendable(v));
        else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)to, (li4 *)&lds[k], 0, 24);
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
#endif
    __syncthreads();
    leave(uses, g, use, others);
    return;
  }
  const int g = group;
  const unsigned use = INBOX ? 0 : *use_of(uses, g);
  const long set = (long)((use & 1) * MAXR + g) * W;
  char *buf[W];
#pragma unroll
  for (int r = 0; r < W; r++) buf[r] = bufs[r];
  const size_t row = (size_t)g * (H / 8);
  if constexpr (RT)
    if (routes->tags) shared_here(routes->tags);
  v4 own[IN][2];
#pragma unroll
  for (int p = 0; p < 2; p++)
    if constexpr (!RT && !INBOX) own[0][p] = x[row + t + p * NT]; else own[0][p] = v4{0, 0, 0, 0};
  if constexpr (IN == 2)
#pragma unroll
    for (int p = 0; p < 2; p++) own[1][p] = s[row + t + p * NT];
#pragma unroll
  for (int i = 0; i < IN; i++)
#pragma unroll
    for (int p = 0; p < 2; p++) own[i][p] = sendable(own[i][p]);
  f4 vpw[4], vbc[4], vrc[4], vnw[4], vss[4], vres[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
    vpw[k] = pw[c]; vbc[k] = bc[c]; vrc[k] = rc[c]; vnw[k] = nw[c];
    if constexpr (IN == 2) vss[k] = ss[c];
    if constexpr (!INBOX) vres[k] = res[row * 2 + c];
  }
  auto residual = [&](Deadline &wait) __attribute__((always_inline)) {
    if (before && (t & 31) == 0)
      while (tag_load(before + g * 32) != (unsigned)before_number) wait.check();
#pragma unroll
    for (int k = 0; k < 4; k++)
      vres[k] = __builtin_bit_cast(f4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)&res[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)], __ATOMIC_RELAXED, "agent"));
  };
  char *const mine = buf[me] + set * 2 * ROWB + t * 16;
  float a[IN][16];
  v4 in[IN * 8];
#pragma unroll
  for (int k = 0; k < IN * 8; k++) {
    const int i = k / 8, r = k / 2 % 4;
    in[k] = r == me && !(RT && i == 0) && !INBOX ? own[i][k % 2] : v4{~0u, ~0u, ~0u, ~0u};
  }
  Deadline wait;
  bool asked = !INBOX;
  for (;;) {
    unsigned open[IN * 8], any = 0, mine_open = 0;
#pragma unroll
    for (int k = 0; k < IN * 8; k++) {
      open[k] = __builtin_amdgcn_ballot_w32(max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)) == ~0u);
      any |= open[k];
      if (INBOX && k / 2 % 4 == me) mine_open |= open[k];
    }
    if (!asked && !mine_open) {
      residual(wait);
      asked = true;
    }
    if (!any) break;
    wait.check();
    ask(in, mine, open, IN == 2);
  }
  auto empty = [&]() {
#pragma unroll
    for (int k = 0; k < IN * 8; k++) {
      const int i = k / 8, r = k / 2 % 4;
      if (r != me || (RT && i == 0) || INBOX) put(mine + (r * 2 + i) * ROWB + k % 2 * NT * 16, v4{~0u, ~0u, ~0u, ~0u});
    }
  };
  const bool late = rows <= BESIDE;
  if (!late) empty();
#pragma unroll
  for (int i = 0; i < IN; i++)
#pragma unroll
    for (int p = 0; p < 2; p++) {
      float sum[8];
#pragma unroll
      for (int r = 0; r < W; r++) {
        const v4 v = in[i * 8 + r * 2 + p];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
          sum[2 * k] = r ? sum[2 * k] + lo(w[k]) : lo(w[k]);
          sum[2 * k + 1] = r ? sum[2 * k + 1] + hi(w[k]) : hi(w[k]);
        }
      }
#pragma unroll
      for (int k = 0; k < 8; k++) a[i][p * 8 + k] = bf(sum[k]);
    }
  float *b = a[0];
  if constexpr (IN == 2) {
    float q = 0;
#pragma unroll
    for (int k = 0; k < 16; k++) q += a[1][k] * a[1][k];
    const float rms = __builtin_amdgcn_rsqf(row_sum(q, part[0]) / H + eps);
#pragma unroll
    for (int k = 0; k < 16; k++) b[k] = bf(b[k] + bf(a[1][k] * rms * vss[k >> 2][k & 3]));
  }
  float q = 0;
  if constexpr (PLAIN) {
#pragma unroll
    for (int k = 0; k < 16; k++) {
      b[k] += vres[k >> 2][k & 3];
      q += b[k] * b[k];
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; k++) q += b[k] * b[k];
    const float rb = __builtin_amdgcn_rsqf(row_sum(q, part[1]) / H + eps);
    q = 0;
#pragma unroll
    for (int k = 0; k < 16; k++) {
      const int f = k >> 2, e = k & 3;
      b[k] = vbc[f][e] * (b[k] * rb * vpw[f][e]) + vrc[f][e] * vres[f][e];
      q += b[k] * b[k];
    }
  }
  float keep[16];
#pragma unroll
  for (int k = 0; k < 16; k++) keep[k] = PLAIN ? bf(b[k]) : b[k];
#pragma unroll
  for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{keep[4 * k], keep[4 * k + 1], keep[4 * k + 2], keep[4 * k + 3]};
  const float rn = __builtin_amdgcn_rsqf(row_sum(q, part[2]) / H + eps);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    unsigned w[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = p * 8 + 2 * k;
      w[k] = pack(b[e] * rn * vnw[e >> 2][e & 3], b[e + 1] * rn * vnw[(e + 1) >> 2][(e + 1) & 3]);
    }
    const v4 v{w[0], w[1], w[2], w[3]};
    if (gate)
      asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v) : "memory");
    else
      next[row + t + p * NT] = v;
  }
  if (gate) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t == 0) tag_store(gate + g * 32, (unsigned)number);
  }
  if (late) empty();
  if constexpr (RT)
    if (routes->marked && t < 256) {
      const int row = routes->row[g * 8 + t / 32];
      if (row >= 0) unwrite((const v4 *)routes->squares + (size_t)row * 32 + t % 32);
    }
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  if (!INBOX) leave(uses, g, use, others);
}
__device__ inline int not_mine(int a, int me) { return a / (W - 1) * W + a % (W - 1) + (a % (W - 1) >= me); }
template <int IN, bool RT>
__device__ inline void owners(const v4 *x, const v4 *s, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout,
                              const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, const f4 *ss, v4 *next, int me,
                              float eps, int rows, unsigned *gate, int number, const Routes *routes = nullptr) {
  constexpr int TOGETHER = 3, L = H / 8;
  __shared__ float part[3][NW];
  __shared__ v4 lds[(RT ? 2 : TOGETHER) * L];
  const int t = threadIdx.x, group = blockIdx.x;
  const int mine = (rows - me + W - 1) / W, away = rows - mine, senders = RT ? rows : (away + TOGETHER - 1) / TOGETHER;
  char *buf[W];
#pragma unroll
  for (int r = 0; r < W; r++) buf[r] = bufs[r];
  if (group < senders) {
    if constexpr (RT) {
      const int g = group, to = g % W;
      const unsigned use = *use_of(uses, g);
      const long set = (long)((use & 1) * MAXR + g) * W;
      v4 *const other = lds + L;
      const bool both = to != me;
      if (both)
#pragma unroll
        for (int p = 0; p < 2; p++)
          __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&s[(size_t)g * L + t + p * NT], (li4 *)&other[t + p * NT], 0, 0);
      route_row<true>(*routes, g, 0, 1, buf, set, me, lds, part, to, [&]() __attribute__((always_inline)) {
        __builtin_amdgcn_s_wait_asynccnt(0);
        if (!both) return;
        lds_to_stores(&other[t]);
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const v4 v = other[t + p * NT];
          char *at = buf[to] + ((set + me) * 2 + 1) * ROWB + (t + p * NT) * 16;
          if (__builtin_expect(gap(v), 0)) put(at, sendable(v));
          else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)at, (li4 *)&other[t + p * NT], 0, 24);
        }
      });
      __syncthreads();
      leave(uses, g, use, 1);
    } else {
      const int a0 = group * TOGETHER;
      unsigned use[TOGETHER];
#pragma unroll
      for (int i = 0; i < TOGETHER; i++) {
        if (a0 + i >= away) continue;
        const int g = not_mine(a0 + i, me);
        use[i] = *use_of(uses, g);
#pragma unroll
        for (int p = 0; p < 2; p++)
          __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&x[(size_t)g * L + t + p * NT], (li4 *)&lds[i * L + t + p * NT], 0, 0);
      }
      __builtin_amdgcn_s_wait_asynccnt(0);
      lds_to_stores(&lds[t]);
#pragma unroll
      for (int i = 0; i < TOGETHER; i++) {
        if (a0 + i >= away) continue;
        const int g = not_mine(a0 + i, me);
        const long set = (long)((use[i] & 1) * MAXR + g) * W;
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const v4 v = lds[i * L + t + p * NT];
          char *at = buf[g % W] + (set + me) * 2 * ROWB + (t + p * NT) * 16;
          if (__builtin_expect(gap(v), 0)) put(at, sendable(v));
          else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)at, (li4 *)&lds[i * L + t + p * NT], 0, 24);
        }
      }
      __builtin_amdgcn_s_wait_asynccnt(0);
      __syncthreads();
#pragma unroll
      for (int i = 0; i < TOGETHER; i++)
        if (a0 + i < away) leave(uses, not_mine(a0 + i, me), use[i], 1);
    }
    return;
  }
  const int b = group - senders;
  const bool owner = b < mine;
  const int g = owner ? b * W + me : not_mine(b - mine, me), from = g % W;
  const unsigned use = *use_of(uses, g);
  const long set = (long)((use & 1) * MAXR + g) * W;
  const size_t row = (size_t)g * L;
  v4 own[2] = {};
  if (owner)
#pragma unroll
    for (int p = 0; p < 2; p++) own[p] = (RT ? s : x)[row + t + p * NT];
  f4 vpw[4], vbc[4], vrc[4], vnw[4], vss[4], vres[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
    vpw[k] = pw[c]; vbc[k] = bc[c]; vrc[k] = rc[c]; vnw[k] = nw[c];
    if constexpr (IN == 2) vss[k] = ss[c];
    vres[k] = res[row * 2 + c];
  }
  char *const slot = buf[me] + set * 2 * ROWB + t * 16;
  auto wanted = [&](int k) __attribute__((always_inline)) {
    const int i = k / 8, r = k / 2 % 4;
    return owner ? !(r == me && i == IN - 1) : i == 0 && r == from;
  };
  v4 in[IN * 8];
#pragma unroll
  for (int k = 0; k < IN * 8; k++)
    in[k] = wanted(k) ? v4{~0u, ~0u, ~0u, ~0u} : owner ? sendable(own[k % 2]) : v4{0, 0, 0, 0};
  Deadline wait;
  for (;;) {
    unsigned open[IN * 8], any = 0;
#pragma unroll
    for (int k = 0; k < IN * 8; k++) {
      open[k] = __builtin_amdgcn_ballot_w32(max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)) == ~0u);
      any |= open[k];
    }
    if (!any) break;
    wait.check();
    ask(in, slot, open, IN == 2);
  }
#pragma unroll
  for (int k = 0; k < IN * 8; k++)
    if (wanted(k)) put(slot + (k / 2 % 4 * 2 + k / 8) * ROWB + k % 2 * NT * 16, v4{~0u, ~0u, ~0u, ~0u});
  float b_[16];
  if (owner) {
    float a[IN][16];
#pragma unroll
    for (int i = 0; i < IN; i++)
#pragma unroll
      for (int p = 0; p < 2; p++) {
        float sum[8];
#pragma unroll
        for (int r = 0; r < W; r++) {
          const v4 v = in[i * 8 + r * 2 + p];
          const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int k = 0; k < 4; k++) {
            sum[2 * k] = r ? sum[2 * k] + lo(w[k]) : lo(w[k]);
            sum[2 * k + 1] = r ? sum[2 * k + 1] + hi(w[k]) : hi(w[k]);
          }
        }
#pragma unroll
        for (int k = 0; k < 8; k++) a[i][p * 8 + k] = bf(sum[k]);
      }
    if constexpr (IN == 2) {
      float q = 0;
#pragma unroll
      for (int k = 0; k < 16; k++) q += a[1][k] * a[1][k];
      const float rms = __builtin_amdgcn_rsqf(row_sum(q, part[0]) / H + eps);
#pragma unroll
      for (int k = 0; k < 16; k++) a[0][k] = bf(a[0][k] + bf(a[1][k] * rms * vss[k >> 2][k & 3]));
    }
#pragma unroll
    for (int k = 0; k < 16; k++) b_[k] = a[0][k];
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const float *f = b_ + p * 8;
      lds[t + p * NT] = sendable(v4{pack(f[0], f[1]), pack(f[2], f[3]), pack(f[4], f[5]), pack(f[6], f[7])});
    }
    lds_to_stores(&lds[t]);
#pragma unroll
    for (int p = 0; p < 2; p++)
#pragma unroll
      for (int d = 1; d < W; d++)
        __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(buf[(me + d) % W] + (set + me) * 2 * ROWB + (t + p * NT) * 16), (li4 *)&lds[t + p * NT], 0, 24);
  } else {
#pragma unroll
    for (int p = 0; p < 2; p++) {
      v4 v = in[p];
#pragma unroll
      for (int r = 1; r < W; r++)
        if (r == from) v = in[r * 2 + p];
      const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; k++) { b_[p * 8 + 2 * k] = lo(w[k]); b_[p * 8 + 2 * k + 1] = hi(w[k]); }
    }
  }
  float q = 0;
#pragma unroll
  for (int k = 0; k < 16; k++) q += b_[k] * b_[k];
  const float rb = __builtin_amdgcn_rsqf(row_sum(q, part[1]) / H + eps);
  q = 0;
#pragma unroll
  for (int k = 0; k < 16; k++) {
    const int f = k >> 2, e = k & 3;
    b_[k] = vbc[f][e] * (b_[k] * rb * vpw[f][e]) + vrc[f][e] * vres[f][e];
    q += b_[k] * b_[k];
  }
#pragma unroll
  for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{b_[4 * k], b_[4 * k + 1], b_[4 * k + 2], b_[4 * k + 3]};
  const float rn = __builtin_amdgcn_rsqf(row_sum(q, part[2]) / H + eps);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    unsigned w[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = p * 8 + 2 * k;
      w[k] = pack(b_[e] * rn * vnw[e >> 2][e & 3], b_[e + 1] * rn * vnw[(e + 1) >> 2][(e + 1) & 3]);
    }
    asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v4{w[0], w[1], w[2], w[3]}) : "memory");
  }
  if (gate) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t == 0) tag_store(gate + g * 32, (unsigned)number);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  leave(uses, g, use, RT || !owner ? 1 : 0);
}
#define ARGS const v4 *x, const v4 *s, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout, const f4 *pw, \
             const f4 *bc, const f4 *rc, const f4 *nw, const f4 *ss, v4 *next, int me, float eps, int rows, int split, \
             unsigned *gate, int number, int before_number, const unsigned *before
extern "C" __global__ __launch_bounds__(NT) void boundary1(ARGS) {
  PREFETCH_CODE(boundary2);
  boundary<1>(x, s, bufs, uses, res, rout, pw, bc, rc, nw, ss, next, me, eps, rows, split, gate, number, before, before_number);
}
extern "C" __global__ __launch_bounds__(NT) void boundary2(ARGS) {
  boundary<2>(x, s, bufs, uses, res, rout, pw, bc, rc, nw, ss, next, me, eps, rows, split, gate, number, before, before_number);
}
extern "C" __global__ __launch_bounds__(NT) void boundary_in(ARGS) {
  PREFETCH_CODE(boundary_plain);
  boundary<1, false, false, true>(x, s, bufs, uses, res, rout, pw, bc, rc, nw, ss, next, me, eps, rows, split, gate, number, before, before_number);
}
extern "C" __global__ __launch_bounds__(NT) void boundary_plain(ARGS) {
  boundary<1, false, true>(x, s, bufs, uses, res, rout, pw, bc, rc, nw, ss, next, me, eps, rows, split, gate, number, before, before_number);
}
extern "C" __global__ __launch_bounds__(NT) void boundary3(ARGS, const v4 *rrows, const f4 *rscale, const float *rweight,
                                                       const int *rrow, const int *rslot, float reps, const f4 *rsquares, int rparts, int rmarked, const unsigned *rtags) {
  PREFETCH_CODE(owners1);
  const Routes q{rrows, rscale, rweight, rrow, rslot, reps, rsquares, rparts, rmarked, rtags};
  boundary<2, true>(x, s, bufs, uses, res, rout, pw, bc, rc, nw, ss, next, me, eps, rows, split, gate, number, before, before_number, &q);
}
extern "C" __global__ __launch_bounds__(NT) void owners1(ARGS) {
  owners<1, false>(x, s, bufs, uses, res, rout, pw, bc, rc, nw, ss, next, me, eps, rows, gate, number);
}
extern "C" __global__ __launch_bounds__(NT) void owners3(ARGS, const v4 *rrows, const f4 *rscale, const float *rweight,
                                                     const int *rrow, const int *rslot, float reps, const f4 *rsquares, int rparts, int rmarked) {
  const Routes q{rrows, rscale, rweight, rrow, rslot, reps, rsquares, rparts, rmarked};
  owners<2, true>(x, s, bufs, uses, res, rout, pw, bc, rc, nw, ss, next, me, eps, rows, gate, number, &q);
}
CODE_END
"""


_DEFINES: list[str] = []
if os.environ.get("VLLM_ERGO_OWNERS_LATE") == "0":
    _DEFINES.append("-DSHARED_FIRST")
_PRELOAD = ("-mllvm", "-amdgpu-kernarg-preload-count=16")


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip() -> ctypes.CDLL:
    path = os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so")
    lib = ctypes.CDLL(path if os.path.exists(path) else _loaded_hip())
    p = ctypes.c_void_p
    lib.hipExtMallocWithFlags.argtypes = [
        ctypes.POINTER(p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.hipMemsetD32.argtypes = [p, ctypes.c_int, ctypes.c_size_t]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), p]
    lib.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(p), _IpcHandle, ctypes.c_uint]
    lib.hipModuleLoadData.argtypes = [ctypes.POINTER(p), ctypes.c_char_p]
    lib.hipModuleGetFunction.argtypes = [ctypes.POINTER(p), p, ctypes.c_char_p]
    lib.hipModuleLaunchKernel.argtypes = [p] + [ctypes.c_uint] * 7 + [p, p, p]
    u32, size = ctypes.c_uint32, ctypes.c_size_t
    lib.hipExtModuleLaunchKernel.argtypes = [p, *[u32] * 6, size, *[p] * 5, u32]
    return lib


def _loaded_hip() -> str:
    with open("/proc/self/maps") as f:
        return next(x.split()[-1] for x in f if "libamdhip64.so" in x)


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed: HIP error {rc}")


@functools.cache
def compile_hip(
    source: str, spills_checked: int = 0, flags: tuple[str, ...] = ()
) -> bytes:
    options = [*_PRELOAD, *_DEFINES, *flags, *placement_flags(source)]
    return build_hip(source, options, spills_checked)


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(
        hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load"
    )
    rc = hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode())
    _check(rc, f"kernel {name}")
    return fn


class OneHopBoundary:
    """The mailboxes of one rank, created collectively."""

    def __init__(self, rank: int, cpu_group, device: torch.device) -> None:
        world = dist.get_world_size(cpu_group)
        assert world == WORLD
        self.rank, self.device = rank, device
        self.bufs = self._mailboxes(_DATA_B, cpu_group)
        self.inbox = self._mailboxes(INBOX_ROWS * WORLD * 2 * _ROW_B, cpu_group)
        self._own_part = int(self.inbox[rank]) + rank * 2 * _ROW_B
        self._held_in: tuple = ()
        self._inbox_state = "empty"
        self.gates = [
            torch.zeros(32 * MAX_ROWS, dtype=torch.int32, device=device)
            for _ in range(2)
        ]
        self._gate = self._number = 0
        self._gated: int | None = None
        self._held: tuple = ()
        self._written: tuple = ()
        self.uses = torch.zeros(2 * MAX_ROWS * 64, dtype=torch.int32, device=device)
        rows = ROUTED_TAGS_ROWS * 8
        ones = [
            torch.full((rows, n), -1, dtype=torch.int32, device=device)
            for n in (H // 2, 128)
        ]
        self._routed = (ones[0].view(torch.bfloat16), ones[1].view(torch.float32))
        self._down_reads: tuple | None = None
        self._route_tags: torch.Tensor | None = None
        from .boundary_many_gfx1250 import ManyRows

        self.many = ManyRows(rank, device)
        for name in ("boundary1", "boundary2", "boundary3", "boundary_plain", "boundary_in", "owners1", "owners3"):
            _function(name, device.index)
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def _mailboxes(self, size: int, cpu_group) -> torch.Tensor:
        rank, device, world = self.rank, self.device, WORLD
        hip = _hip()
        ptr = ctypes.c_void_p()
        rc = hip.hipExtMallocWithFlags(ctypes.byref(ptr), size, _UNCACHED)
        _check(rc, "mailbox allocation")
        _check(hip.hipMemsetD32(ptr, -1, size // 4), "mailbox reset")
        torch.cuda.synchronize(device)
        handle = _IpcHandle()
        _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "IPC handle")
        raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
        handles: list[list] = [[raw if r == rank else None] for r in range(world)]
        for i, r in enumerate(sorted(dist.get_process_group_ranks(cpu_group))):
            dist.broadcast_object_list(handles[i], src=r, group=cpu_group, device="cpu")
        addrs = []
        for r in range(world):
            if r == rank:
                addrs.append(ptr.value)
                continue
            peer, p = _IpcHandle(), ctypes.c_void_p()
            ctypes.memmove(ctypes.addressof(peer), handles[r][0], ctypes.sizeof(peer))
            _check(hip.hipIpcOpenMemHandle(ctypes.byref(p), peer, 1), "IPC open")
            addrs.append(p.value)
        return torch.tensor(addrs, dtype=torch.int64, device=device)

    def gate_of(self, x: torch.Tensor) -> tuple | None:
        if x.data_ptr() != self._gated:
            return None
        return self.gates[self._gate], self._number, None

    def _next_tags(self, edge: int, x: torch.Tensor) -> tuple[int, int]:
        self._number = self._number % 0x7FFFFFFF + 1
        self._gate, self._gated = edge, x.data_ptr()
        return self.gates[edge].data_ptr(), self._number

    def arriving(self, x: torch.Tensor) -> int:
        last = self._inbox_state == "received" and x.data_ptr() == self._gated
        return self._own_part if last else 0

    def new_step(self) -> None:
        self._gated = None
        self._refuse_open_rows()
        self._inbox_step("empty", "empty")

    def routed_rows(self, tokens: int, *reads, tags: torch.Tensor | None = None) -> tuple | None:
        self._refuse_open_rows()
        if tokens > (ROUTED_BESIDE_ROWS if tags is None else ROUTED_TAGS_ROWS):
            return None
        self._down_reads, self._route_tags = reads, tags
        return self._routed

    def _refuse_open_rows(self) -> None:
        if self._down_reads is not None:
            raise RuntimeError(
                "Ergo: no exchange took the routed rows of the last down kernel (aborted step?); "
                "their buffer is not empty, the server has to be restarted"
            )

    def add_norm(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        edge: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = next_weight
        return self(branch, residual, w, w, w, w, eps, edge=edge, plain=True)

    def serves(self, branch: torch.Tensor) -> bool:
        return 0 < branch.shape[0] <= MAX_ROWS and branch.dtype == torch.bfloat16

    def _inbox_step(self, state: str, then: str) -> None:
        if self._inbox_state != state:
            raise RuntimeError(
                f"Ergo: the mailboxes behind attention are '{self._inbox_state}', not '{state}' "
                "(aborted step?); what they hold is unknown, the server has to be restarted"
            )
        self._inbox_state = then

    def outbox(self) -> tuple[int, int, int]:
        self._inbox_step("empty", "sent")
        return self.inbox.data_ptr(), *self._last_tags()

    def _last_tags(self) -> tuple[int, int]:
        if self._gated is None:
            return 0, 0
        return self.gates[self._gate].data_ptr(), self._number

    def receive(
        self,
        residual: torch.Tensor,
        post_weight: torch.Tensor,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        edge: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._inbox_step("sent", "received")
        m = residual.shape[0]
        weights = (post_weight, branch_coef, residual_coef, next_weight)
        assert all(w.dtype == torch.float32 and w.numel() == H for w in weights)
        assert residual.shape == (m, H) and residual.is_contiguous() and m <= INBOX_ROWS
        assert residual.dtype == torch.float32
        residual_out = torch.empty_like(residual)
        next_input = torch.empty(m, H, dtype=torch.bfloat16, device=residual.device)
        self._held_in = (residual, residual_out)
        before, before_number = self._last_tags()
        assert not before or residual.data_ptr() == self._written[0].data_ptr()
        tags = self._next_tags(edge, next_input)
        ptrs = (0, 0, self.inbox.data_ptr(), 0, residual.data_ptr(), residual_out.data_ptr())
        ptrs += (*(w.data_ptr() for w in weights), 0, next_input.data_ptr())
        numbers = (self.rank, eps, m, 0, *tags, before_number, before)
        args = struct.pack("<12QifiiQ2iQ", *ptrs, *numbers)
        self._launch("boundary_in", args, m, True)
        logger.info_once("Ergo exchange: the output matrix sends its rows, up to %d", INBOX_ROWS)
        return residual_out, next_input

    def _launch(self, name: str, args: bytes, groups: int, any_order: bool) -> None:
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        fn = _function(name, self.device.index)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        launch, grid = _hip().hipExtModuleLaunchKernel, (groups * 512, 1, 1, 512, 1, 1)
        params = ctypes.addressof(extra)
        rc = launch(fn, *grid, 0, stream, None, params, None, None, int(any_order))
        _check(rc, f"{name} launch")

    def __call__(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        post_weight: torch.Tensor,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        shared: torch.Tensor | None = None,
        shared_scale: torch.Tensor | None = None,
        next_input: torch.Tensor | None = None,
        routes: tuple | None = None,
        edge: int | None = None,
        plain: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = branch.shape[0]
        residual_out = torch.empty_like(residual)
        if next_input is None:
            next_input = torch.empty_like(branch)
        weights = [post_weight, branch_coef, residual_coef, next_weight]
        rows = [branch, residual, residual_out, next_input]
        if shared is not None:
            weights.append(shared_scale)
            rows.append(shared)
        assert all(w.dtype == torch.float32 and w.numel() == H for w in weights)
        assert all(r.shape == (m, H) and r.is_contiguous() for r in rows)
        assert residual.dtype == torch.float32

        if self._inbox_state != "empty":
            self._inbox_step("received", "empty")
        beside = routes is not None and routes[0].data_ptr() == self._routed[0].data_ptr()
        if beside:
            assert self._down_reads is not None and routes[-1] is not None
        else:
            self._refuse_open_rows()
        self._held = (branch, residual, shared, routes, residual_out, self._down_reads)
        route_tags, self._down_reads, self._route_tags = self._route_tags, None, None
        self._written = (residual_out, next_input)
        self._gated = None
        tags = (0, 0) if edge is None else self._next_tags(edge, next_input)
        few = shared is None and routes is None and m <= BESIDE_ROWS
        summed = routes is not None and routes[-1] is not None
        parts = 0 if routes is None else ROUTE_PARTS if summed and m <= BESIDE_ROWS else 1
        split = min(
            BESIDE_SPLIT if few else MAX_SPLIT,
            1 << max(0, max(0, NUM_CUS // m - 1 - parts).bit_length() - 1),
        )

        if self.many.serves(m, routes, shared) and not (beside or plain):
            logger.info_once("Ergo exchange behind the experts: a unit a group, up to %d rows", MAX_ROWS)
            self.many(
                shared, self.bufs, self.uses, residual, residual_out, weights, next_input,
                routes, tags, eps,
            )
            return residual_out, next_input

        def ptr(x):
            return 0 if x is None else x.data_ptr()

        args = struct.pack(
            "<12QifiiQ2iQ",
            *map(ptr, (branch, shared, self.bufs, self.uses, residual, residual_out)),
            *map(ptr, (post_weight, branch_coef, residual_coef, next_weight)),
            *map(ptr, (shared_scale, next_input)),
            self.rank,
            eps,
            m,
            split,
            *tags,
            0,
            0,
        )
        name, groups = "boundary1" if shared is None else "boundary2", m * (1 + split)
        if plain:
            assert shared is None and routes is None
            name = "boundary_plain"
        if beside:
            logger.info_once(
                "Ergo exchange beside the experts' down kernel, up to %d rows",
                ROUTED_BESIDE_ROWS if route_tags is None else ROUTED_TAGS_ROWS,
            )
        if routes is not None:
            *tensors, route_eps, squares = routes
            name, groups = "boundary3", m * (1 + split + parts)
            tables = map(ptr, tensors)
            args += struct.pack(
                "<5Qf4xQ2i", *tables, route_eps, ptr(squares), parts, int(beside)
            )
            if m < OWNERS_FROM:
                args += struct.pack("<Q", ptr(route_tags))
        if m >= OWNERS_FROM and not plain and name in OWNERS:
            mine = (m - self.rank + WORLD - 1) // WORLD
            name = OWNERS[name]
            groups = m + (m if routes is not None else -(-(m - mine) // 3))
        self._launch(name, args, groups, beside)
        return residual_out, next_input
