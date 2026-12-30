# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Front of the MXFP4 experts for decode steps: router on three BF16 planes, top-8, norm and MXFP4
of each row, route tables and the up projection."""

import ctypes
import functools
import os
import struct
from typing import NamedTuple

import torch
import torch.distributed as dist

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.model_executor.layers.rocm_placement_gfx1250 import PLACEMENT
from vllm.models.ergo.amd.ops.boundary_gfx1250 import (
    _check,
    _hip,
    _IpcHandle,
    compile_hip,
)
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import _launcher

from ..stages import FEW_ROWS as _EARLY_ROWS
from ..stages import PAUSED_ROWS, SETS, Turns, starts_early, tag_set
from .expert_ring_gfx1250 import RING_CUT, RING_TILES, ring_defines
from .near_weights_gfx1250 import NEAR_WEIGHTS, wanted

HIDDEN = 8192
SIZE = 4096
EXPERTS, LOCAL_EXPERTS, TOP_K = 256, 64, 8
MAX_ROWS = 512
FEW_ROWS = 128
_PAUSE = 10
LARGEST_PART = 131072.0
_GROUPS = 256

_COMMON = (
    CODE_FETCH
    + PLACEMENT
    + NEAR_WEIGHTS
    + r"""
#include <hip/hip_runtime.h>
typedef int v2i __attribute__((vector_size(8)));
typedef int v4i __attribute__((vector_size(16)));
typedef int v16i __attribute__((vector_size(64)));
typedef float v8f __attribute__((vector_size(32)));
typedef float v4f __attribute__((vector_size(16)));
typedef __bf16 b16 __attribute__((vector_size(32)));
typedef __bf16 vb8 __attribute__((ext_vector_type(8)));
typedef float vf8 __attribute__((ext_vector_type(8)));
#define LD __attribute__((address_space(3)))
typedef __attribute__((address_space(1))) v4i g4;
typedef LD v4i l4;
typedef LD volatile int vi;
#define UNROLL _Pragma("unroll")
#define NOUNROLL _Pragma("nounroll")
#define ORDER asm volatile("" : : : "memory")
#define RFL __builtin_amdgcn_readfirstlane
constexpr int PARTS = 16;
constexpr float LARGEST = 131072.f;
__device__ __forceinline__ long long fixed(float x) {
  const float a = fabsf(x) < LARGEST ? fabsf(x) * 16.f : 0.f, whole = floorf(a);
  const long long v = ((long long)(int)whole << 32) + (unsigned)((a - whole) * 4294967296.f);
  return (x < 0 ? -v : v) + (1ll << 58);
}
__device__ __forceinline__ float from_fixed(long long v) {
  const unsigned long long a = v < 0 ? -v : v;
  const float f = (float)(int)(a >> 32) * 0x1p-4f + (float)(unsigned)a * 0x1p-36f;
  return v < 0 ? -f : f;
}
template <class V> __device__ __forceinline__ void add_parts(char *sums, size_t first, int expert, const V &x, int rows) {
  long long v[8];
  auto *to = (__attribute__((address_space(1))) long long *)sums + first * 256 + expert;
  if (rows <= 0) return;
  int row[8];
  UNROLL for (int q = 0; q < 8; q++) v[q] = fixed(x[q]);
  UNROLL for (int q = 0; q < 8; q++) asm volatile("" : "+v"(v[q]));
  UNROLL for (int q = 0; q < 8; q++) v[q] = q < rows ? v[q] : 0, row[q] = min(q, rows - 1);
  asm volatile("" : "+v"(to));
  UNROLL for (int q = 7; q >= 0; q--) __hip_atomic_fetch_add(to + row[q] * 256, v[q], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
constexpr int E = 64, EG = 256, TOPK = 8, MAXT = 512, NG = 256, D = 4096;
#ifdef SHARED
constexpr int INFO = 256, INFO_AT = 128, COEF_AT = 160, IDS_AT = 192, SCALES = 256;
constexpr int NO_CODES = 0x88888888;
#else
constexpr int INFO = 64;
constexpr int SCALES = 128;
#endif
constexpr int NOBODY = 254;
struct Share {
  char *const *bufs;
  int *state;
  int me, rows;
};
constexpr int USED = 64, SIGNED = 192;
constexpr size_t SET = (size_t)MAXT * (D / 2 + 256);
constexpr int PER = NEAR ? 64 : 128;
struct Dealt { int g, share, side; };
__device__ __forceinline__ Dealt dealt(int groups) {
  const int at = by_chiplet(blockIdx.x), piece = groups / 8, own = NEAR ? at : blockIdx.x,
            side = NEAR ? near_side(blockIdx.x) : 0, share = (own & (NEAR ? 3 : 7)) * piece + blockIdx.x / 8;
  return {share + side * groups / 2, share, side};
}
__device__ __forceinline__ void lbar() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ int scale_of(float amax) {
  const unsigned r = __float_as_uint(amax) + 0x200000u;
  return r >= 0x7f800000u ? 254 : max((int)(r >> 23 & 0xff) - 2, 0);
}
__device__ __forceinline__ float two_to(int s) {
  return __uint_as_float((unsigned)max(s, 1) << 23);
}
#define ASK(to, from, offset) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_load_b128 %0, %1, off offset:%2 scope:SCOPE_SE\n\ts_wait_alu depctr_vm_vsrc(0)" : "=&v"(to) : "v"(from), "i"(offset) : "memory")
#define ASKED asm volatile("s_wait_loadcnt 0x0" : : : "memory")
#define HERE(x) asm volatile("" : "+v"(x))
constexpr int SE_NT = 9;
#define INTO_L2(from) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_prefetch_b8 %0, off th:TH_LOAD_NT scope:SCOPE_SE\n\ts_wait_xcnt 0x0\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"(from) : "memory")
#ifndef DELAY
#define DELAY
#endif
""" + r"""
struct Deadline {
  int looks = 0;
  long long first = 0;
  __device__ __forceinline__ void check() {
    if (++looks & 1023) return;
    const long long now = wall_clock64();
    if (!first)
      first = now;
    else if (now - first > 6000000000ll)
      asm volatile("s_trap 2");
  }
};
__device__ __forceinline__ void ce(float &a, float &b) {
  const float x = fmaxf(a, b);
  b = fminf(a, b);
  a = x;
}

struct Ready {
  const unsigned *tags;
  unsigned number;
};
__device__ __forceinline__ void wait_row(const Ready &r, int row) {
  if (!r.tags) return;
  for (Deadline wait; RFL(__hip_atomic_load(r.tags + row * 32, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) != (int)r.number; wait.check()) __builtin_amdgcn_s_sleep(1);
  ORDER;
}
__device__ __forceinline__ void wait_rows(const Ready &r, int T) {
  if (!r.tags) return;
  NOUNROLL for (int i = threadIdx.x & 31; __builtin_amdgcn_ballot_w32(i < T); i += 32)
    for (Deadline wait; __builtin_amdgcn_ballot_w32(i < T && __hip_atomic_load(r.tags + i * 32, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != r.number); wait.check()) __builtin_amdgcn_s_sleep(1);
  ORDER;
}
"""
)

_SCORES = r"""
extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_num_vgpr(128)))
void scores(const char *planes, const char *x, char *part, int T, const int *real, Ready rx) {
  PREFETCH_CODE(code_end);
  constexpr int NW = 16, CHUNKS = 4, SLOTS = 32, PITCH = 256 + 16;
  __shared__ __align__(16) char WL[3][CHUNKS][16][PITCH];
  __shared__ __align__(16) char XL[SLOTS][16][PITCH];
  const int l = threadIdx.x & 31, m = l & 15, hk = l >> 4, w = RFL(threadIdx.x >> 5);
  const int i_ = by_chiplet(blockIdx.x), chip = i_ & 7, j = i_ >> 3, split = j >> 1,
            ct = (chip >> 2) * 8 + (chip & 3) * 2 + (j & 1);
  UNROLL for (int i = 0; i < 6; i++) {
    const int n = w * 6 + i, p = n >> 5, c = n >> 3 & 3, row = (n & 7) * 2 + hk;
    __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(planes + ((size_t)(p * EG + ct * 16 + row) * 16384) + split * 1024 + c * 256 + m * 16),
                                                   (l4 *)&WL[p][c][row][m * 16], 0, 1);
  }
  if (rx.tags) {
    if (!w) wait_rows(rx, real ? min(T, RFL(*real)) : T);
    lbar();
  }
  const int waves = min(NW, (T + 15) >> 4), ring = waves > 8 ? 2 : CHUNKS;
  const auto ask = [&](int n) __attribute__((always_inline)) {
    const int rt = (n >> 2) * NW * 16 + w * 16;
    if (w >= waves || rt >= T) return;
    UNROLL for (int i = 0; i < 8; i++) {
      const int row = i * 2 + hk;
      __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(x + (size_t)min(rt + row, T - 1) * 16384 + split * 1024 + (n & 3) * 256 + m * 16),
                                                     (l4 *)&XL[w * ring + n % ring][row][m * 16], 0, SE_NT);
    }
  };
  UNROLL for (int n = 0; n < CHUNKS; n++) if (n < ring) ask(n);
  if (ring == CHUNKS || w >= waves) __builtin_amdgcn_s_wait_asynccnt(0);
  else __builtin_amdgcn_s_wait_asynccnt(8);
  lbar();
  NOUNROLL for (int n = 0, rt = w * 16; rt < T; rt += NW * 16) {
    v8f acc = {};
    NOUNROLL for (int c = 0; c < CHUNKS; c++, n++) {
      if (n && ring < CHUNKS) {
        if (((n + 1) >> 2) * NW * 16 + w * 16 < T) __builtin_amdgcn_s_wait_asynccnt(8);
        else __builtin_amdgcn_s_wait_asynccnt(0);
      }
      const int base = (int)(LD char *)XL + (w * ring + n % ring) * 16 * PITCH + m * PITCH + hk * 32,
                wb = (int)(LD char *)WL + c * 16 * PITCH + m * PITCH + hk * 32;
      UNROLL for (int k = 0; k < 4; k++) {
        struct Pair { v4i a, b; };
        const Pair A = {*(l4 *)(base + k * 64), *(l4 *)(base + k * 64 + 16)};
        UNROLL for (int p = 0; p < 3; p++) {
          const int at = wb + p * CHUNKS * 16 * PITCH + k * 64;
          const Pair B = {*(l4 *)at, *(l4 *)(at + 16)};
          acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(
              0, __builtin_bit_cast(b16, A), 0, __builtin_bit_cast(b16, B), 0, acc, 0, 0);
        }
      }
      ORDER;
      asm volatile("s_wait_dscnt 0x0" : : : "memory");
      if (ring < CHUNKS) ask(n + ring);
    }
    add_parts(part, rt + hk * 8, ct * 16 + m, acc, T - (rt + hk * 8));
  }
}
CODE_END
"""

_SCORES_FEW = r"""
#ifdef AHEAD
#define REGISTERS 448
#else
#define REGISTERS 432
#endif
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(REGISTERS)))
void scores_few(const char *planes, const char *x, char *part, int T, const int *real, Ready rx, int pause
#ifdef AHEAD
    , const char *next, const char *next_scale, long stored
#endif
) {
  PREFETCH_CODE(code_end);
#define REST asm volatile("s_sleep_var %0" : : "s"(pause) : "memory")
  constexpr int NW = 8, TILES = 8, PITCH = 1024 + 16, K = 512, STEPS = K / 32;
  __shared__ __align__(16) char L[3 * EG / 4][PITCH];
  __shared__ int THERE[TILES];
  const int l = threadIdx.x & 31, m = l & 15, hk = l >> 4, w = RFL(threadIdx.x >> 5);
  const int i_ = by_chiplet(blockIdx.x), quarter = (i_ >> 1 & 2) | (i_ & 1), split = (i_ >> 3) * 2 + (i_ >> 1 & 1),
            block = w & 3, half = w >> 2;
  static_assert(TILES * 16 <= 3 * EG / 4);
  if (threadIdx.x < TILES) THERE[threadIdx.x] = 0;
  UNROLL for (int i = 0; i < 3 * EG / 4 * 2 / NW; i++) {
    const int n = w * (3 * EG / 4 * 2 / NW) + i, r = n >> 1, p = r / (EG / 4), e = quarter * 64 + r % (EG / 4), at = (n & 1) * 512 + l * 16;
    __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(planes + (size_t)(p * EG + e) * 16384 + split * 1024 + at), (l4 *)&L[r][at], 0, 1);
    if (i % 4 == 3) REST;
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  lbar();
  struct Pair { v4i a, b; };
  Pair W[STEPS][3];
  UNROLL for (int k = 0; k < STEPS; k++) UNROLL for (int p = 0; p < 3; p++) {
    const int at = (int)(LD char *)L + (p * (EG / 4) + block * 16 + m) * PITCH + k * 64 + hk * 32;
    W[k][p] = {*(l4 *)at, *(l4 *)(at + 16)};
  }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  lbar();
  const int tiles = (T + 15) >> 4;
#ifdef AHEAD
  if (w >= NW / 2 && tiles <= NW / 2) {
    int v[17];
#define BRING(to, at, base, offset) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_load_b32 %0, %1, %2 offset:%3 scope:SCOPE_SE\n\ts_wait_alu depctr_vm_vsrc(0)" : "=&v"(to) : "v"(at), "s"(base), "i"(offset) : "memory")
    UNROLL for (int half = 0; half < 2; half++) {
      const int piece = (w - NW / 2) * 2 + half;
      const char *const from = next + (size_t)((blockIdx.x + piece / 4 * 64) * 4 + piece % 4) * stored * 16;
      UNROLL for (int i = 0; i < 8; i++) {
        BRING(v[half * 8 + i], l * 256, from, i * 8192);
        REST;
      }
    }
    const int piece = w - NW / 2;
    BRING(v[16], m * 256, next_scale + (size_t)((blockIdx.x + piece / 2 * 64) * 2 + piece % 2) * stored, 0);
    ASKED;
    UNROLL for (int i = 0; i < 17; i++) asm volatile("" : : "v"(v[i]));
  }
#endif
  if (w < tiles) {
    if (rx.tags) {
      const int r = w * 16 + l, there = real ? min(T, RFL(*real)) : T;
      for (Deadline wait; __builtin_amdgcn_ballot_w32(l < 16 && r < there && __hip_atomic_load(rx.tags + r * 32, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != rx.number); wait.check()) __builtin_amdgcn_s_sleep(1);
      ORDER;
    }
    UNROLL for (int i = 0; i < 32; i++) {
      const int r = w * 16 + (i >> 1), at = (i & 1) * 512 + l * 16;
      __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(x + (size_t)min(r, T - 1) * 16384 + split * 1024 + at), (l4 *)&L[r][at], 0, SE_NT);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    ORDER;
    DELAY
    if (l == 0) ((vi *)THERE)[w] = 1;
  }
  NOUNROLL for (int t = half; t < tiles; t += 2) {
    ORDER;
    for (Deadline wait; !RFL(((vi *)THERE)[t]); wait.check()) __builtin_amdgcn_s_sleep(1);
    ORDER;
    const int from = (int)(LD char *)L + (t * 16 + m) * PITCH + hk * 32;
    typedef LD volatile v4i vl4;
    const auto rows = [&](int k) __attribute__((always_inline)) { return Pair{*(vl4 *)(from + k * 64), *(vl4 *)(from + k * 64 + 16)}; };
    struct Four { Pair k[4]; };
    const auto fetch = [&](int k) __attribute__((always_inline)) {
      Four f;
      UNROLL for (int i = 0; i < 4; i++) f.k[i] = rows(k + i);
      ORDER;
      return f;
    };
    v8f acc = {};
    ORDER;
    Four now = fetch(0), next = fetch(4);
    UNROLL for (int k = 0; k < STEPS; k += 4) {
      const auto product = [&](int i) __attribute__((always_inline)) {
        UNROLL for (int p = 0; p < 3; p++)
          acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, __builtin_bit_cast(b16, now.k[i]), 0, __builtin_bit_cast(b16, W[k + i][p]), 0, acc, 0, 0);
      };
      UNROLL for (int i = 0; i < 4; i++) product(i);
      now = next;
      if (k + 8 < STEPS) next = fetch(k + 8);
    }
    const int first = t * 16 + hk * 8;
    add_parts(part, first, quarter * 64 + block * 16 + m, acc, T - first);
  }
}
CODE_END
"""

_ROWS = r"""
struct Out {
  int *ids;
  float *coef;
  unsigned char *codes;
  unsigned char *scale;
  char *info;
  float multiplier, factor, division_eps, eps;
};
extern "C" __global__ __launch_bounds__(160) __attribute__((amdgpu_num_vgpr(256)))
void rows(const char *pooled, char *part, const char *norm, const char *tab, int T, unsigned number,
          const int *real, Out o, Ready rx, Ready rp, Share sh) {
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) int RT[TOPK][4];
#ifdef SHARED
  __shared__ __align__(16) unsigned char LINE[256];
  __shared__ __align__(16) unsigned char SLOTS_[4][16];
#endif
  __shared__ float SQ[4];
  const int l = threadIdx.x & 31, w = RFL(threadIdx.x >> 5), wq = w - 1;
  const int b = blockIdx.x & 127, r = gridDim.x < 128 ? (int)blockIdx.x : (blockIdx.x & ~127) + (b & 7) * 16 + (b >> 3);
  if (r >= T) return;
#ifdef SHARED
  const int row = r * 4 + sh.me;
  const int set = RFL(__hip_atomic_load(sh.state, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) & 1;
  typedef __attribute__((address_space(1))) char gc;
  gc *to[4];
  UNROLL for (int i = 0; i < 4; i++) to[i] = (gc *)sh.bufs[i] + set * SET;
  {
    gc *const last = (gc *)sh.bufs[sh.me] + (1 - set) * SET;
    const int n = RFL(sh.state[USED * (2 - set)]);
    if (blockIdx.x == 0 && threadIdx.x == 0) sh.state[USED * (1 + set)] = sh.rows;
    const v4i mark = w ? v4i{NO_CODES, NO_CODES, NO_CODES, NO_CODES} : v4i{-1, -1, -1, -1};
    NOUNROLL for (int i = r; i < n; i += T)
      if (w) *(g4 *)(last + (size_t)i * (D / 2) + wq * 512 + l * 16) = mark;
      else if (l < 16) *(g4 *)(last + (size_t)MAXT * (D / 2) + i * 256 + l * 16) = mark;
  }
#else
  const int row = r;
#endif
  v4i f[8];
  if (w) UNROLL for (int i = 0; i < 8; i++) f[i] = ((const v4i *)(norm + wq * 4096 + l * 128))[i];
#ifdef SHARED
  const int live = real ? *real : sh.rows;
#else
  const int live = real ? *real : T;
#endif
  v4i bias[4];
  if (!w) UNROLL for (int i = 0; i < 4; i++) bias[i] = ((const v4i *)tab)[l * 4 + i];
  const bool somebody = row < live;
  if (w) {
    v4i v[4];
    if (somebody) wait_row(rp, r);
    const char *at = pooled + (size_t)r * (D * 2) + wq * 2048 + l * 64;
    for (Deadline wait;; wait.check()) {
      UNROLL for (int i = 0; i < 4; i++) ASK(v[i], at, i * 16);
      ASKED;
      UNROLL for (int i = 0; i < 4; i++) HERE(v[i]);
#ifdef POOLED_MARKS
      typedef unsigned short u2 __attribute__((ext_vector_type(2)));
      u2 most = {0, 0};
      UNROLL for (int i = 0; i < 16; i++) most = __builtin_elementwise_max(most, __builtin_bit_cast(u2, v[i / 4][i % 4]));
      if (__builtin_amdgcn_ballot_w32(max((unsigned)most.x, (unsigned)most.y) == 0xffffu) && somebody) {
        __builtin_amdgcn_s_sleep(1);
        continue;
      }
#endif
      break;
    }
    float a[32], sum = 0;
    UNROLL for (int i = 0; i < 32; i++) {
      const unsigned u = v[i / 8][i / 2 % 4];
      a[i] = __uint_as_float(i & 1 ? u & 0xffff0000u : u << 16);
      sum = fmaf(a[i], a[i], sum);
    }
    UNROLL for (int q = 16; q; q >>= 1) sum += __shfl_xor(sum, q, 32);
    if (l == 0) SQ[wq] = sum;
    lbar();
    sum = SQ[0] + SQ[1] + SQ[2] + SQ[3];
    const float inv = __builtin_amdgcn_rsqf(sum * (1.f / D) + o.eps);
    vb8 y[4];
    float top = 0;
    UNROLL for (int i = 0; i < 32; i++) {
      y[i / 8][i % 8] = (__bf16)(a[i] * inv * __int_as_float(f[i / 4][i % 4]));
      top = fmaxf(top, fabsf((float)y[i / 8][i % 8]));
    }
#ifdef PLAIN
    UNROLL for (int q = 0; q < 4; q++) *(vb8 *)(o.codes + (size_t)r * (D * 2) + wq * 2048 + l * 64 + q * 16) = y[q];
    return;
#endif
    const int sc = scale_of(top);
    v4i c;
    UNROLL for (int q = 0; q < 4; q++) c[q] = __builtin_amdgcn_cvt_scalef32_pk8_fp4_bf16(y[q], two_to(sc));
#ifdef TOO_EARLY
    lbar();
    UNROLL for (int i = 0; i < 8; i++) __builtin_amdgcn_s_sleep(64);
#endif
#ifdef HEAP
    UNROLL for (int i = 0; i < 48; i++) ((volatile v4i *)HEAP)[(blockIdx.x * 128 + wq * 32 + l) * 48 + i] = c;
#endif
#ifdef SHARED
    LINE[wq * 32 + l] = sc;
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    UNROLL for (int q = 0; q < 4; q++) c[q] = c[q] == NO_CODES ? 0 : c[q];
    UNROLL for (int d = 1; d <= 4; d++) {
      DELAY
      *(g4 *)(to[(sh.me + d) & 3] + (size_t)row * (D / 2) + wq * 512 + l * 16) = c;
    }
    __builtin_amdgcn_s_barrier_wait(-1);
    return;
#endif
    *(v4i *)(o.codes + (size_t)r * (D / 2) + wq * 512 + l * 16) = c;
    o.scale[(size_t)r * (D / 32) + wq * 32 + l] = sc;
    DELAY
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
#ifndef TOO_EARLY
    lbar();
#endif
    return;
  }
  __builtin_amdgcn_s_barrier_signal(-1);
  float v[8], c[8], s[8];
  int mp[8];
  {
#if LOGITS == 16
    static_assert(LOGITS == PARTS);
    char *at = part + (size_t)r * EG * 8 + l * 64;
    v4i two[4];
    for (Deadline wait;; wait.check()) {
      UNROLL for (int i = 0; i < 4; i++) ASK(two[i], at, i * 16);
      ASKED;
      UNROLL for (int i = 0; i < 4; i++) HERE(two[i]);
      int open = 0;
      UNROLL for (int e = 0; e < 8; e++) open |= ((unsigned)(two[e / 2][e % 2 * 2 + 1] + (1 << 25)) >> 26) ^ PARTS;
      if (!__builtin_amdgcn_ballot_w32(open)) break;
      __builtin_amdgcn_s_sleep(1);
    }
    UNROLL for (int e = 0; e < 8; e++)
      v[e] = from_fixed((((long long)two[e / 2][e % 2 * 2 + 1] << 32) | (unsigned)two[e / 2][e % 2 * 2]) - ((long long)PARTS << 58));
#else
    v4i q[LOGITS][2];
    const char *at = part + (size_t)r * EG * 4 + l * 32;
    const size_t next = (size_t)T * EG * 4;
    if (somebody) wait_row(rx, r);
    UNROLL for (int i = 0; i < LOGITS; i++) UNROLL for (int h = 0; h < 2; h++) ASK(q[i][h], at + i * next, h * 16);
    ASKED;
    UNROLL for (int i = 0; i < LOGITS; i++) UNROLL for (int h = 0; h < 2; h++) HERE(q[i][h]);
    UNROLL for (int e = 0; e < 8; e++) {
      float a = __int_as_float(q[0][e / 4][e % 4]);
      UNROLL for (int i = 1; i < LOGITS; i++) a += __int_as_float(q[i][e / 4][e % 4]);
      v[e] = a;
    }
#endif
  }
  {
    float score[8];
    UNROLL for (int i = 0; i < 8; i++) score[i] = v[i];
    UNROLL for (int i = 0; i < 4; i++) asm volatile("" : "+v"(bias[i]));
    UNROLL for (int i = 0; i < 8; i++) {
      c[i] = __int_as_float(bias[i / 2][i % 2 * 2]);
      mp[i] = bias[i / 2][i % 2 * 2 + 1];
      v[i] = score[i];
    }
    UNROLL for (int i = 0; i < 8; i++) {
      const float d = 1.0f + __builtin_amdgcn_exp2f(v[i] * (-1.4426950408889634f * o.multiplier)),
                  q = __builtin_amdgcn_rcpf(d);
      s[i] = fmaf(fmaf(-d, q, 1.f), q, q);
      s[i] = d < INFINITY ? s[i] : 0.f;
      c[i] += s[i];
      v[i] = c[i];
    }
#define CE(a, b) ce(v[a], v[b]);
    CE(0, 1)
    CE(2, 3) CE(4, 5) CE(6, 7) CE(0, 2) CE(1, 3) CE(4, 6) CE(5, 7) CE(1, 2) CE(5, 6)
        CE(0, 4) CE(1, 5) CE(2, 6) CE(3, 7) CE(2, 4) CE(3, 5) CE(1, 2) CE(3, 4) CE(5, 6)
            UNROLL for (int q = 1; q < 32; q <<= 1) {
      float o[8];
      UNROLL for (int i = 0; i < 8; i++) o[i] = __shfl_xor(v[i], q, 32);
      UNROLL for (int i = 0; i < 8; i++) v[i] = fmaxf(v[i], o[7 - i]);
      CE(0, 4)
      CE(1, 5) CE(2, 6) CE(3, 7) CE(0, 2) CE(1, 3) CE(4, 6) CE(5, 7) CE(0, 1) CE(2, 3)
          CE(4, 5) CE(6, 7)
    }
    const float least = v[7];
    unsigned hit[8];
    int hits = 0;
    UNROLL for (int i = 0; i < 8; i++) {
      hit[i] = __builtin_amdgcn_ballot_w32(c[i] >= least);
      hits += __builtin_popcount(hit[i]);
    }
    if (__builtin_expect(hits != TOPK,
                         0)) {
      int left = TOPK;
      UNROLL for (int i = 0; i < 8; i++) {
        const unsigned q = __builtin_amdgcn_ballot_w32(c[i] > least);
        left -= __builtin_popcount(q);
        hit[i] ^= q;
        v[i] = __int_as_float(q);
      }
      int below = 0;
      UNROLL for (int i = 0; i < 8; i++) below =
          __builtin_amdgcn_mbcnt_lo(hit[i], below);
      unsigned keep[8];
      UNROLL for (int i = 0; i < 8; i++) {
        const int e = hit[i] >> l & 1;
        keep[i] = __builtin_amdgcn_ballot_w32(e && below < left) |
                  (unsigned)RFL(__float_as_int(v[i]));
        below += e;
      }
      UNROLL for (int i = 0; i < 8; i++) hit[i] = keep[i];
    }

#undef CE
    int at = 0;
    UNROLL for (int i = 0; i < 8; i++) at = __builtin_amdgcn_mbcnt_lo(hit[i], at);
#if !defined(SHARED) && !defined(PLAIN)
    {
      int all[2] = {0, 0}, to = at, none = 255;
      asm volatile("" : "+v"(none));
      UNROLL for (int i = 0; i < 8; i++) {
#ifdef COPIES
        const int name = l * 8 + i;
#else
        const int name = mp[i];
#endif
        const bool mine = __builtin_amdgcn_inverse_ballot_w32(hit[i]);
        const int byte = mine ? (somebody ? name & 255 : none) << (8 * to & 31) : 0;
        all[0] |= to & 4 ? 0 : byte, all[1] |= to & 4 ? byte : 0;
        to += mine;
      }
      UNROLL for (int q = 16; q; q >>= 1) UNROLL for (int i = 0; i < 2; i++) all[i] |= __shfl_xor(all[i], q, 32);
      DELAY
      if (l == 0) *(v4i *)(o.info + (size_t)r * INFO) = v4i{all[0], all[1], (int)number, 0};
    }
#endif
    UNROLL for (int i = 0; i < 8; i++) if (hit[i] >> l & 1) {
      LD int *q = (LD int *)RT[at++];
      q[0] = l * 8 + i;
      q[1] = mp[i];
      q[2] = __float_as_int(c[i]);
      q[3] = __float_as_int(s[i]);
    }
  }
#if LOGITS == 16
  {
    const v4i none = {0, 0, 0, 0};
    UNROLL for (int i = 0; i < 4; i++) ((v4i *)(part + (size_t)r * EG * 8 + l * 64))[i] = none;
  }
#endif
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  ORDER;
  int word[2] = {0, 0};
  if (l < TOPK) {
    v4i q[TOPK];
    UNROLL for (int i = 0; i < TOPK; i++) q[i] = *(l4 *)RT[i];
    const v4i me = *(l4 *)RT[l];
    int place = 0;
    float sum = 0;
    UNROLL for (int i = 0; i < TOPK; i++) {
      const float d = __int_as_float(q[i][2]), c = __int_as_float(me[2]);
      place += d > c || (d == c && i < l);
      sum += __int_as_float(q[i][3]);
    }
    if (!somebody) place = l;
#ifdef SHARED
    ((LD int *)(LINE + IDS_AT))[place] = somebody ? me[0] : -2;
    ((LD float *)(LINE + COEF_AT))[place] = somebody ? __int_as_float(me[3]) * (o.factor / (sum + o.division_eps)) : 0.f;
    UNROLL for (int d = 0; d < 4; d++) SLOTS_[d][place] = somebody && me[1] >> 8 == d ? me[1] & 255 : NOBODY;
  } else if (l < 16) {
    if (l < 12) ((LD int *)SLOTS_[l - 8])[2] = number, ((LD int *)SLOTS_[l - 8])[3] = 0;
    else ((LD v4i *)LINE)[l == 12 ? 8 : l == 13 ? 9 : l] = v4i{0, 0, 0, 0};
  }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_s_barrier_wait(-1);
  lbar();
  if (l < 16) {
    v4i q = ((LD v4i *)LINE)[l], own[4];
    UNROLL for (int d = 0; d < 4; d++) own[d] = *(l4 *)SLOTS_[d];
    UNROLL for (int d = 1; d <= 4; d++) {
      const int rank = (sh.me + d) & 3;
      DELAY
      *(g4 *)(to[rank] + (size_t)MAXT * (D / 2) + row * 256 + l * 16) = l == INFO_AT / 16 ? own[rank] : q;
    }
  }
}
#else
    o.ids[r * TOPK + place] = somebody ? me[0] : -1;
    o.coef[r * TOPK + place] = somebody ? __int_as_float(me[3]) * (o.factor / (sum + o.division_eps)) : 0.f;
#ifdef COPIES
    const int slot = (somebody ? me[0] : -1) & 255;
#else
    const int slot = (somebody ? me[1] : -1) & 255;
#endif
    word[place >> 2] = slot << 8 * (place & 3);
  }
  UNROLL for (int q = 4; q; q >>= 1) UNROLL for (int i = 0; i < 2; i++) word[i] |= __shfl_xor(word[i], q, 32);
  DELAY
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __builtin_amdgcn_s_barrier_wait(-1);
#ifndef PLAIN
  __builtin_amdgcn_s_barrier();
#endif
  if (l == 0) *(v4i *)(o.info + (size_t)r * INFO) = v4i{word[0], word[1], (int)number, (int)number};
}
#endif
CODE_END
"""

_TABLES = r"""
extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_num_vgpr(128)))
void tables(const char *info, int *row_of, int *gather, int *hist, int *start, int *tile_start, int *tiles, int T, unsigned number, int log2, int max_tiles) {
  PREFETCH_CODE(code_end);
  constexpr int WM = MAXT / 32, NW = 16;
  __shared__ __align__(16) unsigned MASK[E][WM];
  __shared__ __align__(16) int BEFORE[E][WM];
  __shared__ __align__(16) int FIRST[E];
  const int l = threadIdx.x & 31, w = RFL(threadIdx.x >> 5), r = threadIdx.x, words = (T + 31) >> 5;
  UNROLL for (int i = 0; i < 2; i++) ((LD unsigned *)MASK)[threadIdx.x + i * 512] = 0;
  lbar();
  v4i q = {-1, -1, 0, 0};
  for (Deadline wait;; wait.check()) {
    if (r < T) ASK(q, info + (size_t)r * INFO, 0);
    ASKED;
    HERE(q);
    if (!__builtin_amdgcn_ballot_w32(r < T && q[2] != number)) break;
    __builtin_amdgcn_s_sleep(1);
  }
  ORDER;
  UNROLL for (int k = 0; k < TOPK; k++) {
    const int slot = q[k >> 2] >> 8 * (k & 3) & 255;
    if (slot < E) __hip_atomic_fetch_or((LD unsigned *)&MASK[slot][w], 1u << l, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  lbar();
  const int e = l + (w & 1) * 32;
  UNROLL for (int i = 0; i < 2; i++) {
    const int at = (w >> 1) + i * 8;
    int n = 0;
    NOUNROLL for (int j = 0; j < min(at, words); j++) n += __builtin_popcount(MASK[e][j]);
    BEFORE[e][at] = n;
  }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  lbar();
  if (!w) {
    int h[2], n[2], first[2], tile[2];
    UNROLL for (int i = 0; i < 2; i++) {
      h[i] = BEFORE[l + i * 32][WM - 1] + (words == WM ? __builtin_popcount(MASK[l + i * 32][WM - 1]) : 0);
      n[i] = (h[i] + (1 << log2) - 1) >> log2, first[i] = h[i], tile[i] = n[i];
    }
    UNROLL for (int d = 1; d < 32; d <<= 1) UNROLL for (int i = 0; i < 2; i++) {
      const int a = __shfl_up(first[i], d, 32), b = __shfl_up(tile[i], d, 32);
      first[i] += l >= d ? a : 0, tile[i] += l >= d ? b : 0;
    }
    const int routes = __builtin_amdgcn_readlane(first[0], 31), some = __builtin_amdgcn_readlane(tile[0], 31),
              all = routes + __builtin_amdgcn_readlane(first[1], 31), count = some + __builtin_amdgcn_readlane(tile[1], 31);
    UNROLL for (int i = 0; i < 2; i++) {
      first[i] += i * routes - h[i], tile[i] += i * some - n[i];
      FIRST[l + i * 32] = first[i];
      hist[l + i * 32] = h[i], start[l + i * 32] = first[i], tile_start[l + i * 32] = tile[i];
    }
    if (!l) start[E] = all, tile_start[E] = count;
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    lbar();
    int done = 0;
    NOUNROLL for (int d = 0; done < count; d++) UNROLL for (int i = 0; i < 2; i++) {
      const unsigned has = __builtin_amdgcn_ballot_w32(n[i] > d);
      if (n[i] > d) tiles[done + __builtin_amdgcn_mbcnt_lo(has, 0)] = (d << 16) + l + i * 32;
      done += __builtin_popcount(has);
    }
    NOUNROLL for (int i = count + l; __builtin_amdgcn_ballot_w32(i < max_tiles); i += 32) if (i < max_tiles) tiles[i] = -1;
  } else
    lbar();
  if (r >= T) return;
  UNROLL for (int k = 0; k < TOPK; k++) {
    const int slot = q[k >> 2] >> 8 * (k & 3) & 255, s = min(slot, E - 1);
    const int at = FIRST[s] + BEFORE[s][w] + __builtin_popcount(MASK[s][w] & ((1u << l) - 1));
    row_of[r * TOPK + k] = slot < E ? at : -1;
    if (slot < E) gather[at] = r * TOPK + k;
  }
}
CODE_END
"""

_FRONT = r"""
#ifndef HEIGHT
#define HEIGHT 16
#endif
#ifndef LINE_TILE
#define LINE_TILE 92
#endif
#ifndef LINE_START
#define LINE_START 60
#define LEAD 6
#endif
constexpr bool PAIRS = HEIGHT > 32;
#ifndef EDGE
#define EDGE 100
#endif
__host__ __device__ constexpr int block_weight(int rows) { return 32 + (rows * 9 >> 5) + (PAIRS && rows > 32 ? 3 : 0); }
__host__ __device__ constexpr int tile_weight(int rows) { return rows ? PER * block_weight(rows) + (PAIRS && rows > 32 ? 2 * EDGE : 0) : 0; }
constexpr int LIGHT = PER * 32, FULL = tile_weight(HEIGHT);
constexpr int NW = CODE_WAVES, NL = 8, NM = NW - NL, NT = 8, SLOTS = 32, SLOT = 8192 + 512,
              HR = PAIRS ? 2 : HEIGHT / 16, XP = D / 2 + 72, XSP = D / 32 + 8, POOL = 280 * 1024,
              START = 1 << 20;
#ifdef COPIES
constexpr int EXPERTS_ = EG, WM = HEIGHT == 16 ? 4 : 8;
#else
constexpr int EXPERTS_ = E, WM = MAXT / 32;
#endif
struct Out {
  unsigned char *act, *scale;
  int *row_of;
  int *hist, *start, *tiles;
  int max_tiles, tile_rows;
  int *ids;
  float *coef;
  int *state;
};
extern "C" __device__ __attribute__((convergent, const)) int writelane(
    int value, int lane, int old) __asm__("llvm.amdgcn.writelane.i32");
__device__ __forceinline__ int before(int own) {
  int s = own;
  s += __builtin_amdgcn_update_dpp(0, s, 0x111, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x112, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x114, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x118, 15, 15, 1);
  const int half = __builtin_amdgcn_readlane(s, 15);
  return s + ((threadIdx.x & 31) >= 16 ? half : 0) - own;
}
""" + RING_TILES + RING_CUT + r"""
constexpr int EXPERT = 0, FIRST = 1, ROWS = 2, WORDS = 3;
constexpr int AGAIN = 256;
constexpr bool KEEP = HEIGHT > 16;
extern "C" __global__ __launch_bounds__(NW * 32)
    __attribute__((amdgpu_num_vgpr(NW == 32 ? 128 : 168)))
    void front(const char *info, const char *codes, const char *scales, const char *W,
               const char *S, int T, int number, Out out
#ifdef COPIES
               , unsigned *tally
#endif
               ) {
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) char RING[POOL];
  __shared__ __align__(16) unsigned char XS[PAIRS ? HEIGHT : 3 * HEIGHT][XSP];
  __shared__ __align__(16) unsigned MASK[EXPERTS_][WM];
#ifdef COPIES
  __shared__ __align__(16) unsigned short FRONT[PLACES][WM];
#else
  __shared__ __align__(16) unsigned short FRONT[E][WM];
#endif
  __shared__ __align__(16) int PICKS[MAXT][2];
  __shared__ int BASE[EXPERTS_];
  __shared__ __align__(16) v2i LND[NL][32];
  __shared__ __align__(16) int USED[SLOTS][32];
  __shared__ __align__(16) int USED2[PAIRS ? SLOTS : 1][32];
  __shared__ int BEHIND;
  __shared__ __align__(16) int TAB[2 * WORDS + 3];
  __shared__ int TOKEN[2][HEIGHT];
  __shared__ int CNT[8];
  const int t = threadIdx.x, l = t & 31, m = l & 15, hk = l >> 4, w = RFL(t >> 5);
  const Dealt mine = dealt(NG);
  const int g = mine.g, share = mine.share, side = mine.side;
  const int words = (T + 31) >> 5;
#ifdef SHARED
  v4i counted;
  ASK(counted, out.state, 0);
#ifndef COUNT_UNWAITED
  ASKED;
#endif
  HERE(counted);
  const int count = RFL(counted[0]);
  codes = info + (count & 1) * SET;
  scales = codes + (size_t)MAXT * (D / 2);
  info = scales + INFO_AT;
#endif
  const auto say = [&](int i) __attribute__((always_inline)) {
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (l == 0) __hip_atomic_fetch_add((int *)&CNT[i], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  };
  const auto wait_for = [&](int i, int waves) __attribute__((always_inline)) {
    ORDER;
    for (Deadline wait; RFL(((vi *)CNT)[i]) < waves; wait.check()) __builtin_amdgcn_s_sleep(1);
    ORDER;
  };
  if (w < NL) LND[w][l] = v2i{START, START};
  if (w < SLOTS / 2) UNROLL for (int i = 0; i < 2; i++) {
    USED[w + i * 16][l] = 0;
    if (PAIRS) USED2[w + i * 16][l] = 0;
  }
  if (w < 8) UNROLL for (int i = 0; i < EXPERTS_ * WM / 256; i++) ((LD unsigned *)MASK)[(w * EXPERTS_ * WM / 256 + i) * 32 + l] = 0;
  if (t < 8) CNT[t] = 0;
  if (t == 0) BEHIND = 0;
  lbar();
  if (w < NT) {
    NOUNROLL for (int i = w; i < words; i += NT) {
      const int r = i * 32 + l;
#ifdef COPIES
      v4i q[2] = {{-2, -2, -2, -2}, {-2, -2, -2, -2}};
      for (Deadline wait;; wait.check()) {
        if (r < T) UNROLL for (int k = 0; k < 2; k++) ASK(q[k], info + (size_t)r * INFO + IDS_AT - INFO_AT, k * 16);
        ASKED;
        UNROLL for (int k = 0; k < 2; k++) HERE(q[k]);
        unsigned top = 0;
        UNROLL for (int k = 0; k < TOPK; k++) top = max(top, (unsigned)q[k / 4][k % 4]);
        if (!__builtin_amdgcn_ballot_w32(top == ~0u)) break;
        __builtin_amdgcn_s_sleep(2);
      }
      ORDER;
      if (g == 0) UNROLL for (int k = 0; k < 2; k++)
        PICKS[r][k] = q[k][0] < 0 ? -1 : q[k][0] | q[k][1] << 8 | q[k][2] << 16 | q[k][3] << 24;
      UNROLL for (int k = 0; k < TOPK; k++) {
        const int e = q[k / 4][k % 4], to = e >= 0 ? (int)(LD char *)MASK + (e * WM + i) * 4 : 1 << 20;
        __hip_atomic_fetch_or((LD unsigned *)to, 1u << l, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      }
#else
      v4i q = {-1, -1, 0, 0};
      for (Deadline wait;; wait.check()) {
        if (r < T) ASK(q, info + (size_t)r * INFO, 0);
        ASKED;
        HERE(q);
#ifdef SHARED
        if (!__builtin_amdgcn_ballot_w32(r < T && max(max((unsigned)q[0], (unsigned)q[1]), (unsigned)q[2]) == ~0u)) break;
#else
        if (!__builtin_amdgcn_ballot_w32(r < T && q[3] != number)) break;
#endif
        __builtin_amdgcn_s_sleep(2);
      }
      ORDER;
      if (g == 0) {
        PICKS[r][0] = q[0];
        PICKS[r][1] = q[1];
      }
      UNROLL for (int k = 0; k < TOPK; k++) {
        const int slot = q[k >> 2] >> 8 * (k & 3) & 255;
        const int to = slot < E ? (int)(LD char *)MASK + (slot * WM + i) * 4 : 1 << 20;
        __hip_atomic_fetch_or((LD unsigned *)to, 1u << l, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      }
#endif
    }
    say(0);
#ifdef SHARED
    if (g == 0) NOUNROLL for (int i = w; i < words; i += NT) {
      const int r = i * 32 + l;
      v4i q[4] = {};
      for (Deadline wait;; wait.check()) {
        if (r < T) UNROLL for (int k = 0; k < 4; k++) ASK(q[k], info + (size_t)r * INFO + COEF_AT - INFO_AT, k * 16);
        ASKED;
        UNROLL for (int k = 0; k < 4; k++) HERE(q[k]);
        unsigned top = 0;
        UNROLL for (int k = 0; k < 16; k++) top = max(top, (unsigned)q[k / 4][k % 4]);
        if (!__builtin_amdgcn_ballot_w32(top == ~0u)) break;
        __builtin_amdgcn_s_sleep(2);
      }
      UNROLL for (int k = 0; k < 4; k++) q[2 + k / 2][k % 2] = max(q[2 + k / 2][k % 2], -1), q[2 + k / 2][2 + k % 2] = max(q[2 + k / 2][2 + k % 2], -1);
      if (r < T) UNROLL for (int k = 0; k < 2; k++) {
        ((v4i *)out.coef)[r * 2 + k] = q[k];
        ((v4i *)out.ids)[r * 2 + k] = q[2 + k];
      }
    }
#endif
  }
#ifdef COPIES
  const auto dealt_here = [&](unsigned (&all)[4][2], int (&h)[4]) __attribute__((always_inline)) {
    UNROLL for (int o = 0; o < 4; o++) UNROLL for (int p = 0; p < WM / 2; p++) {
      const v4i q = ((l4 *)MASK[o * E + l * 2])[p];
      UNROLL for (int i = 0; i < 4; i++) all[o][(p * 4 + i) / WM] += __builtin_popcount(q[i]);
    }
    deal(all, h);
  };
#endif
  if (w == NL + 1 || w == NL + 2) {
    wait_for(0, NT);
    const int j = w - (NL + 1);
#ifdef COPIES
    unsigned picked[4][2] = {};
    int h[4], b0, e0;
    dealt_here(picked, h);
    const Order o = in_order(h);
    cut(o, share, NG * PER / 128, b0, e0);
    const Found f = tile_at(o, min(b0 / PER + j, max(e0, 0) / PER));
    bool several = false;
    if constexpr (KEEP) several = f.nth || __builtin_amdgcn_readlane(f.k == 0 ? o.h[0] : f.k == 1 ? o.h[1] : f.k == 2 ? o.h[2] : o.h[3], f.lane) > HEIGHT;
    const int d = f.nth, expert = expert_of(f.lane, f.k);
    if (l == 0) {
      TAB[j * WORDS + EXPERT] = place_of(f.lane, f.k) | (several ? AGAIN : 0);
      TAB[j * WORDS + FIRST] = f.first;
      TAB[j * WORDS + ROWS] = f.rows;
      if (j == 0) TAB[2 * WORDS] = o.tiles, TAB[2 * WORDS + 1] = b0, TAB[2 * WORDS + 2] = e0 + 1 - b0;
    }
#else
    int h[2] = {0, 0};
    NOUNROLL for (int i = 0; i < words; i++) UNROLL for (int e = 0; e < 2; e++) h[e] += __builtin_popcount(MASK[l * 2 + e][i]);
    const int z0 = (h[0] + HEIGHT - 1) / HEIGHT, z1 = (h[1] + HEIGHT - 1) / HEIGHT,
              own = (h[0] + h[1]) | (z0 + z1) << 16, s = before(own),
              n = __builtin_amdgcn_readlane(s + own, 31) >> 16;
    int b0 = share * n >> 1, e0 = ((share + 1) * n >> 1) - 1;
    {
      const auto weight = [](int h) { return h / HEIGHT * FULL + tile_weight(h % HEIGHT); };
      const int q0 = weight(h[0]), q1 = weight(h[1]), p0 = before(q0 + q1), p1 = p0 + q0,
                all_ = __builtin_amdgcn_readlane(p1 + q1, 31);
      const auto block_at = [&](int at) __attribute__((always_inline)) {
        if (at >= all_) return n * PER;
        const int i = at >= p1, off = at - (i ? p1 : p0), tile = off / FULL,
                  rows = min((i ? h[1] : h[0]) - tile * HEIGHT, HEIGHT),
                  in = off - tile * FULL - (PAIRS && rows > 32 ? EDGE : 0),
                  block = ((s >> 16) + (i ? z0 : 0) + tile) * PER + min(max(in, 0) / block_weight(max(rows, 0)), PER);
        const unsigned mine = __builtin_amdgcn_ballot_w32(at >= p0 && at < p1 + q1);
        return (int)__builtin_amdgcn_readlane(block, __builtin_ctz(mine | 1u << 31));
      };
      constexpr int SHARES = NG * PER / 128;
      if (all_ <= SHARES * LIGHT) {
        b0 = block_at((int)((long long)share * all_ / SHARES));
        e0 = block_at((int)((long long)(share + 1) * all_ / SHARES)) - 1;
      }
    }
    const int want = min(b0 / PER + j, max(e0, 0) / PER);
    const int d0 = want - (s >> 16), d1 = d0 - z0, r0 = s & 0xffff, r1 = r0 + h[0];
    const unsigned in0 = __builtin_amdgcn_ballot_w32((unsigned)d0 < (unsigned)z0),
                   in1 = __builtin_amdgcn_ballot_w32((unsigned)d1 < (unsigned)z1);
    const int i = in1 != 0, win = __builtin_ctz(in0 | in1 | 1u << 31),
              d = __builtin_amdgcn_readlane(i ? d1 : d0, win),
              H = __builtin_amdgcn_readlane(i ? h[1] : h[0], win),
              first = __builtin_amdgcn_readlane(i ? r1 : r0, win) + d * HEIGHT;
    if (l == 0) {
      TAB[j * WORDS + EXPERT] = win * 2 + i | (KEEP && H > HEIGHT ? AGAIN : 0);
      TAB[j * WORDS + FIRST] = first;
      TAB[j * WORDS + ROWS] = min(HEIGHT, H - d * HEIGHT);
      if (j == 0) {
        TAB[2 * WORDS] = n;
        TAB[2 * WORDS + 1] = b0;
        TAB[2 * WORDS + 2] = e0 + 1 - b0;
      }
    }
    const int expert = win * 2 + i;
#endif
    say(4);
    int rank = -d * HEIGHT;
    NOUNROLL for (int q = 0; q < words; q++) {
      const unsigned k = RFL(MASK[expert][q]);
      const int at = __builtin_amdgcn_mbcnt_lo(k, rank);
      if ((k >> l & 1) && (unsigned)at < HEIGHT) TOKEN[j][at] = q * 32 + l;
      rank += __builtin_popcount(k);
    }
    say(1);
#ifdef SHARED
    if (!j && l == 0 && __hip_atomic_fetch_add(out.state + SIGNED, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == NG - 1) {
      __hip_atomic_store(out.state + SIGNED, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(out.state, count + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
#endif
  }
  wait_for(4, 2);
  const long long begun = w == NW - 1 || !w ? wall_clock64() : 0;
  const int tab_ = TAB[min(l, 2 * WORDS + 2)];
#define TILE(j, word) __builtin_amdgcn_readlane(tab_, (j) * WORDS + (word))
  const int n = __builtin_amdgcn_readlane(tab_, 2 * WORDS);
  const int b0 = __builtin_amdgcn_readlane(tab_, 2 * WORDS + 1),
            nb = __builtin_amdgcn_readlane(tab_, 2 * WORDS + 2),
            t0 = b0 / PER, chunks = nb * 16;
  const int two = nb > 0 && t0 != (b0 + nb - 1) / PER, n0 = TILE(0, ROWS), n1 = two ? TILE(1, ROWS) : 0;
  const bool both = !PAIRS || n0 + n1 <= HEIGHT;
  const int all = both ? n0 + n1 : max(n0, n1), ring = min(SLOTS, (POOL - all * XP) / SLOT),
            split = two ? PER - b0 % PER : nb;
  const int wm = w - NL;
  const int abreast = g ? NM : NM - 1, FETCH = PAIRS && !g ? 15 : 16;
  const auto pass = [&](int base) __attribute__((always_inline)) {
    const int second = PAIRS && base >= split, tall = PAIRS && (second ? n1 : n0) > 32,
              left = (PAIRS && !second ? split : nb) - base, most = abreast >> tall;
    if (!PAIRS || left <= most) return min(most, left);
    int passes = 2, wide = most;
    NOUNROLL while (passes * most < left) passes++;
    NOUNROLL while ((wide - 1) * passes >= left) wide--;
    return wide;
  };
#ifdef TABLES_ONLY
  return;
#endif
  const auto bring = [&](int tile) __attribute__((always_inline)) {
    const int end = both ? n0 + n1 : tile ? n1 : n0;
    NOUNROLL for (int r = wm; r < end; r += FETCH) {
      const int s = both ? r >= n0 : tile, row = RFL(TOKEN[s][r - (both && s ? n0 : 0)]);
      const char *from = codes + (size_t)row * (D / 2) + l * 16;
      const int to = (int)(LD char *)RING + POOL - (r + 1) * XP + l * 16;
#ifdef SHARED
      v4i v[4], s8 = {};
      for (Deadline wait;; wait.check()) {
        UNROLL for (int i = 0; i < 4; i++) ASK(v[i], from, i * 512);
        if (l < 8) ASK(s8, scales + (size_t)row * SCALES + l * 16, 0);
        ASKED;
        UNROLL for (int i = 0; i < 4; i++) HERE(v[i]);
        HERE(s8);
        int missing = 0;
        UNROLL for (int i = 0; i < 16; i++) missing |= v[i / 4][i % 4] == NO_CODES;
        UNROLL for (int i = 0; i < 4; i++) missing |= s8[i] == -1;
        if (!__builtin_amdgcn_ballot_w32(missing)) break;
        __builtin_amdgcn_s_sleep(1);
      }
      UNROLL for (int i = 0; i < 4; i++) *(l4 *)(to + i * 512) = v[i];
      if (l < 8) *(l4 *)&XS[r][l * 16] = s8;
#else
      UNROLL for (int i = 0; i < 4; i++) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(from + i * 512), (l4 *)(to + i * 512), 0, SE_NT);
      if (l < 8) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(scales + (size_t)row * SCALES + l * 16), (l4 *)&XS[r][l * 16], 0, SE_NT);
#endif
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    DELAY
  };
  if (nb > 0 && wm >= 0 && wm < FETCH) {
    wait_for(1, 2);
    bring(0);
    say(2);
  }
  if (g == 0 && w == NW - 1) {
#ifdef COPIES
    unsigned picked[4][2] = {};
    int h[4], n[4] = {};
    dealt_here(picked, h);
    const Order o = in_order(h);
    NOUNROLL for (int i = 0; i < words; i++) UNROLL for (int k = 0; k < 4; k++) if (exists(l, k)) {
      FRONT[place_of(l, k)][i] = n[k];
      n[k] += __builtin_popcount(MASK[expert_of(l, k)][i]);
    }
    UNROLL for (int k = 0; k < 4; k++) if (exists(l, k)) out.hist[place_of(l, k)] = h[k];
    if (l == 31) out.start[E] = o.rows;
    NOUNROLL for (int i = l; i < EXPERTS_; i += 32) BASE[i] = -1;
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    UNROLL for (int k = 0; k < 4; k++) if (exists(l, k)) BASE[expert_of(l, k)] = h[k] ? o.row[k] : -1;
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    NOUNROLL for (int k = l; k < T * TOPK; k += 32) {
      const int row = k >> 3, four = PICKS[row][k >> 2 & 1], e = four >> 8 * (k & 3) & 255, base = four == -1 ? -1 : BASE[e],
                place = e / E == ME ? e % E : E + e % E;
      out.row_of[k] = base < 0 ? -1 : base + FRONT[place][row >> 5] + __builtin_popcount(MASK[e][row >> 5] & ((1u << (row & 31)) - 1));
    }
    add_tally(MASK, o, tally);
#else
    int h[2] = {0, 0}, first[2];
    NOUNROLL for (int i = 0; i < words; i++) UNROLL for (int e = 0; e < 2; e++) {
      FRONT[l * 2 + e][i] = h[e];
      h[e] += __builtin_popcount(MASK[l * 2 + e][i]);
    }
    first[0] = before(h[0] + h[1]);
    first[1] = first[0] + h[0];
    UNROLL for (int i = 0; i < 2; i++) {
      out.hist[l * 2 + i] = h[i];
      out.start[l * 2 + i] = first[i];
    }
    if (l == 31) out.start[E] = first[1] + h[1];
    int done = 0;
    NOUNROLL for (int b = 0;; b++) {
      const int one = h[0] > b * out.tile_rows, both = one + (h[1] > b * out.tile_rows), at = before(both),
                sum = __builtin_amdgcn_readlane(at + both, 31);
      if (!sum) break;
      if (one) out.tiles[done + at] = b << 16 | l * 2;
      if (both > one) out.tiles[done + at + one] = b << 16 | l * 2 + 1;
      done += sum;
    }
    if (l == 0) out.start[E + 1] = done;
    NOUNROLL for (int i = done + l; i < out.max_tiles; i += 32) out.tiles[i] = -1;
    UNROLL for (int i = 0; i < 2; i++) BASE[l * 2 + i] = first[i];
    ORDER;
    NOUNROLL for (int k = l; k < T * TOPK; k += 32) {
      const int row = k >> 3, slot = PICKS[row][k >> 2 & 1] >> 8 * (k & 3) & 255;
      int pos = -1;
      if (slot < E) pos = BASE[slot] + FRONT[slot][row >> 5] + __builtin_popcount(MASK[slot][row >> 5] & ((1u << (row & 31)) - 1));
      out.row_of[k] = pos;
    }
#endif
  }
  if (nb <= 0) return;
  const bool spare = !PAIRS && g && nb < NM;
  const auto watch = [&]() __attribute__((always_inline)) {
    const int one = l < NL ? START - ((vi *)&LND[l][0])[0] : 0;
    int in = 0;
    UNROLL for (int i = 0; i < NL; i++) in += __builtin_amdgcn_readlane(one, i);
    if (in >= chunks) return false;
    const int now = (int)min(wall_clock64() - begun, 1ll << 20),
              due = (now - LINE_START) * 256 / (LINE_TILE * n);
    if (l == 0) *(vi *)&BEHIND = in * 256 / chunks + LEAD < due;
    ORDER;
    return true;
  };
  if (w == NW - 1 && spare) {
    for (Deadline wait; watch(); wait.check()) {}
    return;
  }
  if (w < NL) {
    const int ex[2] = {TILE(0, EXPERT), TILE(1, EXPERT)};
    int kc = 0, b = w, sl = w, freed = 0, behind = 0, base = 0, np = pass(0);
    const auto settle = [&]() __attribute__((always_inline)) {
      while (b >= np) {
        b -= np;
        if (++kc == 16) {
          kc = 0;
          base += np;
          np = pass(base);
          if (np <= 0) break;
        }
      }
    };
    settle();
    const auto freed_of = [&](int slot) __attribute__((always_inline)) {
      const int one = ((vi *)USED[slot])[l];
      return PAIRS ? min(one, (int)((vi *)USED2[slot])[l]) : one;
    };
    NOUNROLL for (int c = w; c < chunks; c += NL) {
      const int place = sl, B = b0 + base + b, e = KEEP ? ex[B / PER - t0] & AGAIN - 1 : ex[B / PER - t0];
      const bool again = KEEP && ex[B / PER - t0] & AGAIN;
      const size_t col = (B % PER + side * PER) * 64;
      const char *p = W + (NEAR ? near_block(e, col / 16, kc >> 3, 9) + (kc & 7) * 2048 : ((size_t)e << 24) + col * 2048 + kc * 2048) + l * 16,
                 *ps = S + ((size_t)e << 20) + col * 128 + (l >> 4) * 4096 + kc * 256 + m * 16;
      const int slot = (int)(LD char *)RING + place * SLOT;
      const char *from[16];
      int to[16], ts = slot + 8192 + l * 16;
      UNROLL for (int r = 0; r < 16; r++) {
        from[r] = p + (r >> 2) * 32768 + (r & 3) * 512;
        to[r] = slot + r * 512 + l * 16;
        asm volatile("" : "+v"(from[r]), "+v"(to[r]));
      }
      asm volatile("" : "+v"(ps), "+v"(ts));
      if (RFL(behind))
        __builtin_amdgcn_s_wait_asynccnt(35);
      else
        __builtin_amdgcn_s_wait_asynccnt(17);
      for (Deadline wait; __builtin_amdgcn_ballot_w32(freed < c - ring + 1);
           wait.check()) {
        __builtin_amdgcn_s_sleep(1);
        freed = freed_of(sl);
      }
      ORDER;
      DELAY
      if (again) {
        UNROLL for (int r = 0; r < 16; r++) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)from[r], (l4 *)to[r], 0, 0);
        __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)ps, (l4 *)ts, 0, 0);
      } else {
        UNROLL for (int r = 0; r < 16; r++) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)from[r], (l4 *)to[r], 0, 1);
        __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)ps, (l4 *)ts, 0, 1);
      }
      __builtin_amdgcn_ds_atomic_async_barrier_arrive_b64((LD long *)&LND[w][l]);
      sl += NL;
      if (sl >= ring) sl -= ring;
      freed = freed_of(sl);
      behind = *(vi *)&BEHIND;
      if (!w && !spare) watch();
      b += NL;
      settle();
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    return;
  }
  if (wm >= (PAIRS ? FETCH : min(nb, abreast))) return;
  wait_for(2, FETCH);
  struct Operands {
    v16i A[HR], W0, W1;
    int ka[HR], kb;
  };
  int xl = hk * 16 - (m + 1) * XP, wl = m * 16 + hk * 256, al = m * XSP, bl = l * 4;
  asm volatile("" : "+v"(xl), "+v"(wl), "+v"(al), "+v"(bl));
  struct Addresses {
    int x, w, ka, kb;
  };
  const auto addresses = [&](int sl, int kc, int b, int part) __attribute__((always_inline)) {
    const int xb = ((b0 + b) / PER == t0 || !both ? 0 : n0) + part * 32,
              at = (int)(LD char *)RING + sl * SLOT;
    return Addresses{(int)(LD char *)RING + POOL - xb * XP + kc * 128 + xl, at + wl,
                     (int)(LD unsigned char *)XS + xb * XSP + kc * 8 + al,
                     at + 8192 + bl};
  };
  const auto fetch = [&](const Addresses &a, int i) __attribute__((always_inline)) {
    Operands p;
    const int k = i >> 1, c = i & 1;
    UNROLL for (int h = 0; h < HR; h++) {
      UNROLL for (int q = 0; q < 2; q++) {
        const v4i x = *(l4 *)(a.x - h * 16 * XP + k * 64 + q * 32);
        UNROLL for (int o = 0; o < 4; o++) p.A[h][q * 4 + o] = x[o];
      }
      p.ka[h] = *(LD int *)(a.ka + h * 16 * XSP + k * 4);
    }
    UNROLL for (int q = 0; q < 2; q++) {
      const v4i v = *(l4 *)(a.w + c * 4096 + k * 1024 + q * 512),
                u = *(l4 *)(a.w + c * 4096 + 2048 + k * 1024 + q * 512);
      UNROLL for (int o = 0; o < 4; o++) {
        p.W0[q * 4 + o] = v[o];
        p.W1[q * 4 + o] = u[o];
      }
    }
    p.kb = *(LD int *)(a.kb + c * 256 + k * 128);
    return p;
  };
  const auto landed = [&](int c) __attribute__((always_inline)) {
    ORDER;
    const int v = START - ((vi *)&LND[c & (NL - 1)][l])[0];
    ORDER;
    return v;
  };
  NOUNROLL for (int base = 0, np; base < nb; base += np) {
    np = pass(base);
    if (!both && base == split) {
      say(5);
      wait_for(5, FETCH);
      bring(1);
      say(6);
      wait_for(6, FETCH);
    }
    const int tall = PAIRS && (base >= split ? n1 : n0) > 32, part = tall ? wm & 1 : 0;
    if (wm >> tall >= np) continue;
    v8f acc[HR][2][2] = {};
    const auto product = [&](const Operands &p, int c) __attribute__((always_inline)) {
      UNROLL for (int h = 0; h < HR; h++) {
        acc[h][c][0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
            4, p.A[h], 4, p.W0, 0, acc[h][c][0], 0, 0, p.ka[h], 0, 0, p.kb, 0, 0);
        acc[h][c][1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
            4, p.A[h], 4, p.W1, 0, acc[h][c][1], 0, 0, p.ka[h], 1, 0, p.kb, 0, 0);
      }
    };
    const int b = base + (wm >> tall), step = np % ring;
    int c = base * 16 + (wm >> tall), sl = c % ring, kc = 0, in = landed(c);
    const auto here = [&]() __attribute__((always_inline)) {
      return __builtin_amdgcn_ballot_w32(in < (c >> 3) + 1) == 0;
    };
    const auto wait_here = [&]() __attribute__((always_inline)) {
      for (Deadline wait; !here(); wait.check()) {
        __builtin_amdgcn_s_sleep(1);
        in = landed(c);
      }
    };
    wait_here();
#if HEIGHT <= 32
#endif
    Addresses a = addresses(sl, 0, b, part);
    Operands p = fetch(a, 0), q = fetch(a, 1);
    NOUNROLL for (;;) {
      in = landed(c + np);
      product(p, 0);
      p = fetch(a, 2);
      product(q, 1);
      q = fetch(a, 3);
      ORDER;
      if (!part) ((vi *)USED[sl])[l] = c + 1;
      if (PAIRS && (part || !tall)) ((vi *)USED2[sl])[l] = c + 1;
      ORDER;
      product(p, 0);
      if (++kc == 16) {
        product(q, 1);
        break;
      }
      c += np;
      sl += step;
      if (sl >= ring) sl -= ring;
      a = addresses(sl, kc, b, part);
      DELAY
      if (here()) {
        p = fetch(a, 0);
        product(q, 1);
      } else {
        product(q, 1);
        wait_here();
        p = fetch(a, 0);
      }
      q = fetch(a, 1);
    }
    const int B = b0 + b, ti = B / PER, rows = TILE(ti - t0, ROWS) - part * 32,
              r0 = TILE(ti - t0, FIRST) + part * 32, col = (B % PER + side * PER) * 64;
    int own = l;
    asm volatile("" : "+v"(own));
    const int lane = own & 15, first = r0 + (own >> 4) * 8;
    unsigned char *y = out.act + (size_t)first * (D / 2) + col / 4,
                  *ys = NEAR ? out.scale + ((size_t)side * T * TOPK + first) * (D / 64) + B % PER
                             : out.scale + (size_t)first * (D / 32) + col / 64;
    UNROLL for (int h = 0; h < HR; h++) UNROLL for (int r = 0; r < 8; r++) {
      if (h * 16 + r >= rows) break;
      float v[4], top = 0;
      UNROLL for (int c = 0; c < 4; c++) {
        const float own = acc[h][c / 2][c % 2][r], other = __shfl_xor(own, 1, 32),
                    gate = lane & 1 ? other : own, up = lane & 1 ? own : other,
                    d = 1.0f + __builtin_amdgcn_exp2f(gate * -1.4426950408889634f);
        v[c] = (float)(__bf16)(gate * __builtin_amdgcn_rcpf(d) * up);
        top = fmaxf(top, fabsf(v[c]));
      }
      UNROLL for (int q = 8; q > 1; q >>= 1) top = fmaxf(top, __shfl_xor(top, q, 32));
      const int sc = scale_of(top);
      v4i o;
      UNROLL for (int c = 0; c < 4; c++) {
        vf8 z = {};
        z[0] = v[c];
        z[1] = __shfl_xor(v[c], 2, 32);
        unsigned b = (__builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(z, two_to(sc)) & 255)
                     << (lane >> 2) * 8;
        b |= __shfl_xor(b, 4, 32);
        o[c] = b | __shfl_xor(b, 8, 32);
      }
#ifdef MARKED
      UNROLL for (int c = 0; c < 4; c++) o[c] = o[c] == NO_CODES ? 0 : o[c];
#endif
      if (h * 16 + hk * 8 + r < rows && lane == 0) {
        *(v4i *)(y + (h * 16 + r) * (D / 2)) = o;
        ys[(h * 16 + r) * (NEAR ? D / 64 : D / 32)] = sc;
      }
    }
  }
}
CODE_END
"""

_SOURCES = {
    "scores": "#define CODE_WAVES 16\n" + _COMMON + _SCORES,
    "scores_few": "#define CODE_WAVES 8\n" + _COMMON + _SCORES_FEW,
    "rows": "#define CODE_WAVES 5\n" + _COMMON + _ROWS,
    "tables": "#define CODE_WAVES 16\n" + _COMMON + _TABLES,
    "front": _COMMON + _FRONT,
}

_SHARED = ("-DSHARED",)
_AHEAD = ("-DAHEAD",)
_PLAIN = ("-DPLAIN",)
_NUMBERS = ("-DCOPIES=1",)
_WORLD = 4
_FLAGS = ("-mllvm", "-amdgpu-expert-scheduling-mode")
_PARTS = 16
_SPREAD_ROWS = range(33, 81) if os.environ.get("VLLM_MUSE_ROWS_SPREAD") != "0" else range(0)
_WAVES = {16: 32, 32: 24, 64: 24}


def _front_defines(height: int) -> tuple[str, ...]:
    return f"-DHEIGHT={height}", f"-DCODE_WAVES={_WAVES[height]}"


def _rows_defines(parts: int, marks: bool) -> tuple[str, ...]:
    return (f"-DLOGITS={parts}", *(("-DPOOLED_MARKS",) if marks else ()))


_BUILDS = [
    ("scores", "scores", ()),
    ("scores_few", "scores_few", ()),
    ("scores_few", "scores_few_ahead", _AHEAD),
    *(("front", f"front_{h}", _front_defines(h)) for h in _WAVES),
    *(
        ("rows", f"rows_{parts}{'_marks' if marks else ''}", _rows_defines(parts, marks))
        for parts in (1, 8, _PARTS)
        for marks in (False, True)
    ),
    *(
        ("rows", f"rows_plain{'_marks' if marks else ''}", (*_rows_defines(_PARTS, marks), *_PLAIN))
        for marks in (False, True)
    ),
    ("tables", "tables", ()),
    ("rows", "rows_shared", (*_rows_defines(_PARTS, True), *_SHARED)),
    *(("front", f"front_{h}_shared", (*_front_defines(h), *_SHARED)) for h in _WAVES),
    *(("front", f"front_{h}_marked", (*_front_defines(h), *_SHARED, "-DMARKED")) for h in _WAVES),
]
_NEAR = ("-DNEAR=1",)
RING_ROWS = 256
_NEAR_BUILDS = [
    ("front", f"{title}_near", (*defines, *_NEAR))
    for name, title, defines in _BUILDS
    if name == "front"
]


@functools.cache
def _function(device: int, name: str, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCES[name], flags=(*_FLAGS, *defines))
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(_hip().hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def _launch(fn, groups: int, threads: int, args: bytes, beside: bool, device) -> None:
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * threads, 1, 1, threads, 1, 1)
    rc = _launcher()(
        fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(beside)
    )
    _check(rc, "launch")


class RoutedRows(NamedTuple):
    codes: torch.Tensor | None
    scales: torch.Tensor | None
    picks: torch.Tensor
    coef: torch.Tensor
    info: torch.Tensor | int
    number: int
    copies: int = 0


class Marks(NamedTuple):

    codes: torch.Tensor
    scales: torch.Tensor
    hist: torch.Tensor


MARKED_ROUTES = MAX_ROWS * TOP_K


class MarkedRows:

    def __init__(self, device: torch.device) -> None:
        def full(*shape: int, value: int) -> torch.Tensor:
            return torch.full(shape, value, dtype=torch.int32, device=device)

        self.sets = [
            Marks(
                full(MARKED_ROUTES, SIZE // 8, value=0x88888888 - 2**32).view(torch.uint8),
                full(MARKED_ROUTES, SIZE // 128, value=-1).view(torch.uint8),
                full(128, value=-1),
            )
            for _ in range(2)
        ]
        self.turn = 0

    def begin(self) -> None:
        self.turn = 0

    def take(self) -> Marks:
        self.turn = 1 - self.turn
        return self.sets[1 - self.turn]


class FrontRows(NamedTuple):
    """Rows lie in order of local expert, then row; routes as in `picks`."""

    codes: torch.Tensor
    scales: torch.Tensor
    row_of_route: torch.Tensor
    hist: torch.Tensor
    start: torch.Tensor
    count: torch.Tensor
    tiles: torch.Tensor
    marks: Marks | None = None


def largest_part(router_weight: torch.Tensor, norm_weight: torch.Tensor) -> float:
    length = router_weight.detach().double().norm(dim=1).max()
    return float(length * HIDDEN**0.5 * norm_weight.detach().double().abs().max())


def route_table(bias: torch.Tensor, expert_map: torch.Tensor) -> torch.Tensor:
    """[experts, 2] int32: bits of the score's fp32 bias, local expert or -1."""
    return torch.stack(
        (bias.detach().float().view(torch.int32), expert_map.to(torch.int32)), 1
    )


class SharedRows:

    CODES, SET = MAX_ROWS * SIZE // 2, MAX_ROWS * (SIZE // 2 + 256)

    def __init__(self, rank: int, group, device: torch.device, flags: int = 0) -> None:
        assert dist.get_world_size(group) == _WORLD
        self.rank, hip = rank, _hip()
        ptr = ctypes.c_void_p()
        rc = hip.hipExtMallocWithFlags(ctypes.byref(ptr), 2 * self.SET, flags)
        _check(rc, "shared rows")
        for i in range(2):
            for at, word, size in (
                (0, 0x88888888 - 2**32, self.CODES),
                (self.CODES, -1, self.SET - self.CODES),
            ):
                to = ctypes.c_void_p(ptr.value + i * self.SET + at)
                _check(hip.hipMemsetD32(to, word, size // 4), "marks")
        torch.cuda.synchronize(device)
        handle = _IpcHandle()
        _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "IPC handle")
        raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
        handles: list = [None] * _WORLD
        dist.all_gather_object(handles, raw, group=group)
        addresses = []
        for r, theirs in enumerate(handles):
            p = ctypes.c_void_p(ptr.value)
            if r != rank:
                peer = _IpcHandle.from_buffer_copy(theirs)
                rc = hip.hipIpcOpenMemHandle(ctypes.byref(p), peer, 1)
                _check(rc, "IPC open")
            addresses.append(p.value)
        self.own = ptr.value
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)
        self.state = torch.zeros(4 * 64, dtype=torch.int32, device=device)
        dist.barrier(group=group)


def owner_map(expert_maps: list[torch.Tensor]) -> torch.Tensor:
    """All ranks' maps in one, for rows that a rank picks for all: local number, rank << 8."""
    whole = torch.full_like(expert_maps[0], -1)
    for rank, own in enumerate(expert_maps):
        whole = torch.where(own >= 0, own | rank << 8, whole)
    return whole


class Tables(NamedTuple):

    row_of_route: torch.Tensor
    gather: torch.Tensor
    hist: torch.Tensor
    start: torch.Tensor
    tile_start: torch.Tensor
    tiles: torch.Tensor


class Front:
    """Both launches, for all layers of a device."""

    def __init__(self, device: torch.device, shared: SharedRows | None = None) -> None:
        self.shared = shared
        self.info = tag_set(device, 2, MAX_ROWS, 16)
        self.number = 0
        self.parts = torch.zeros(MAX_ROWS, EXPERTS, dtype=torch.int64, device=device)
        self.few_info = tag_set(device, SETS, _EARLY_ROWS, 16)
        self.few_parts = Turns(device, EXPERTS * 8, value=0)
        self.now = self.parts
        self.builds = _BUILDS + _NEAR_BUILDS * wanted()
        for name, _, defines in self.builds:
            if shared is not None or "-DSHARED" not in defines:
                _function(device.index, name, defines)

    def share(self, shared: SharedRows) -> None:
        self.shared = shared
        for name, _, defines in self.builds:
            _function(shared.state.device.index, name, defines)

    def numbers(self) -> None:
        for marks in (False, True):
            for plain in ((), _PLAIN):
                _function(self.info.device.index, "rows", (*_rows_defines(_PARTS, marks), *plain, *_NUMBERS))

    def ring(self, copies: int) -> None:
        assert self.shared is not None
        for height in _WAVES:
            kind = *_front_defines(height), *_SHARED, "-DMARKED", *_NEAR, *ring_defines(copies, self.shared.rank)
            _function(self.shared.state.device.index, "front", kind)

    def scores(
        self,
        x: torch.Tensor,
        planes: torch.Tensor,
        real: torch.Tensor | None = None,
        x_ready: tuple[torch.Tensor, int] | None = None,
        beside: bool = False,
        defines: tuple[str, ...] = (),
        ahead: tuple[int, int, int] | None = None,
    ) -> None:
        T = x.shape[0]
        assert 0 < T <= MAX_ROWS and x.shape == (T, HIDDEN) and x.is_contiguous()
        assert planes.shape == (3, EXPERTS, HIDDEN) and planes.is_contiguous()
        assert x.dtype == planes.dtype == torch.bfloat16
        self.now = self.few_parts.next()[0] if starts_early() else self.parts
        args = struct.pack(
            "<3Qi4x2QI4x",
            *(t.data_ptr() for t in (planes, x, self.now)),
            T,
            0 if real is None else real.data_ptr(),
            *((0, 0) if x_ready is None else (x_ready[0].data_ptr(), x_ready[1])),
        )
        beside = beside or x_ready is not None
        if T <= FEW_ROWS:
            pause = x_ready is not None and starts_early() and T <= PAUSED_ROWS
            args += struct.pack("<i4x", _PAUSE if pause else 0)
            if ahead is not None:
                args, defines = args + struct.pack("<3Q", *ahead), (*_AHEAD, *defines)
            fn = _function(x.device.index, "scores_few", defines)
            _launch(fn, 64, 256, args, beside, x.device)
        else:
            fn = _function(x.device.index, "scores", defines)
            _launch(fn, _GROUPS, 512, args, beside, x.device)

    def rows(
        self,
        logits: torch.Tensor | None,
        pooled: torch.Tensor,
        table: torch.Tensor,
        norm_factor: torch.Tensor,
        norm_eps: float,
        *,
        multiplier: float = 1.0,
        factor: float = 1.0,
        division_eps: float = 0.0,
        real: torch.Tensor | None = None,
        logits_ready: tuple[torch.Tensor, int] | None = None,
        pooled_ready: tuple[torch.Tensor, int] | bool = False,
        beside: bool = False,
        shared: int = 0,
        plain: bool = False,
        copies: int = 0,
        defines: tuple[str, ...] = (),
    ) -> RoutedRows:
        T, dev = pooled.shape[0], pooled.device
        assert 0 < T <= MAX_ROWS and pooled.shape == (T, SIZE)
        assert pooled.dtype == torch.bfloat16 and pooled.is_contiguous()
        if logits is None:
            parts, logits = _PARTS, self.now
        else:
            parts = logits.shape[0] if logits.dim() == 3 else 1
            assert logits.shape[-2:] == (T, EXPERTS) and logits.dtype == torch.float32
            assert logits.is_contiguous() and parts in (1, 8)
        assert parts == 1 or logits_ready is None
        assert table.shape == (EXPERTS, 2) and table.dtype == torch.int32
        assert norm_factor.shape == (SIZE,) and norm_factor.dtype == torch.float32
        self.number = self.number % 0x7FFFFFFF + 1
        info = self.few_info if starts_early() else self.info
        info = info[self.number % len(info)]
        n = shared or T
        picks = torch.empty(n, TOP_K, dtype=torch.int32, device=dev)
        coef = torch.empty(n, TOP_K, dtype=torch.float32, device=dev)
        codes = scales = None
        share, tail = self.shared, struct.pack("<2Q2i", 0, 0, 0, 0)
        if shared:
            assert share is not None and parts == _PARTS and logits is self.parts and not starts_early()
            assert T == (shared - share.rank + _WORLD - 1) // _WORLD
            info = share.own
            pointers = share.addresses.data_ptr(), share.state.data_ptr()
            tail = struct.pack("<2Q2i", *pointers, share.rank, shared)
        elif plain:
            assert parts == _PARTS
            codes = torch.empty(T, SIZE, dtype=torch.bfloat16, device=dev)
        else:
            codes = torch.empty(T, SIZE // 2, dtype=torch.uint8, device=dev)
            scales = torch.empty(T, SIZE // 32, dtype=torch.uint8, device=dev)
        ready = [
            v
            for r in (logits_ready, pooled_ready)
            for v in ((r[0].data_ptr(), r[1]) if isinstance(r, tuple) else (0, 0))
        ]
        args = struct.pack(
            "<4QiI6Q4fQI4xQI4x",
            *(t.data_ptr() for t in (pooled, logits, norm_factor, table)),
            T,
            self.number,
            0 if real is None else real.data_ptr(),
            *((0,) * 5 if shared else (0 if t is None else t.data_ptr() for t in (picks, coef, codes, scales, info))),
            multiplier,
            factor,
            division_eps,
            norm_eps,
            *ready,
        ) + tail
        kind = _rows_defines(parts, pooled_ready is True) + _SHARED * bool(shared) + _PLAIN * plain
        assert not copies or not shared
        kind += _NUMBERS * bool(copies)
        fn = _function(dev.index, "rows", (*kind, *defines))
        groups = T if shared and T in _SPREAD_ROWS else (T + 127) // 128 * 128
        _launch(fn, groups, 160, args, beside, dev)
        return RoutedRows(codes, scales, picks, coef, info, self.number, copies)

    def tables(self, r: RoutedRows, tile_rows: int) -> Tables:
        T, E, dev = r.picks.shape[0], LOCAL_EXPERTS, r.picks.device
        assert isinstance(r.info, torch.Tensor) and tile_rows.bit_count() == 1
        n = T * TOP_K
        max_tiles = n if n <= E else E - 1 + -(-(n - E + 1) // tile_rows)
        sizes = [n, n, E, E + 1, 3, E + 1, 3, max_tiles]
        ints = torch.empty(sum(sizes), dtype=torch.int32, device=dev)
        row, gather, hist, start, _, tile_start, _, tiles = ints.split(sizes)
        out = Tables(row, gather, hist, start, tile_start, tiles)
        args = struct.pack(
            "<7Q4i", r.info.data_ptr(), *(t.data_ptr() for t in out), T, r.number, tile_rows.bit_length() - 1, max_tiles
        )
        _launch(_function(dev.index, "tables", ()), 1, 512, args, True, dev)
        return out._replace(row_of_route=out.row_of_route.view(T, TOP_K))

    def __call__(
        self,
        r: RoutedRows,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        tile_rows: int = 16,
        height: int | None = None,
        near: bool = False,
        marks: Marks | None = None,
        copies: int = 0,
        tally: torch.Tensor | None = None,
        defines: tuple[str, ...] = (),
    ) -> FrontRows:
        T, dev = r.picks.shape[0], r.picks.device
        shared = r.codes is None
        if shared:
            given = r.info, 0, 0
        else:
            given = tuple(t.data_ptr() for t in (r.info, r.codes, r.scales))
        n = T * TOP_K
        if height is None:
            low, middle = (104, 200) if near else (95, 383)
            height = 16 if T <= low else 32 if T <= middle else 64
        assert n // height + LOCAL_EXPERTS <= _GROUPS // (2 if near else 1)
        assert weight.numel() == LOCAL_EXPERTS * SIZE * SIZE
        assert weight.stride() == (SIZE * SIZE, 1, SIZE * 8)
        assert weight_scale.numel() == LOCAL_EXPERTS * SIZE * SIZE // 16
        assert weight_scale.stride() == (SIZE * SIZE // 16, 1, SIZE)
        max_tiles = min(n, LOCAL_EXPERTS + max(0, n - LOCAL_EXPERTS + tile_rows - 1) // tile_rows)
        ints = torch.empty(
            n + 2 * LOCAL_EXPERTS + 2 + max_tiles, dtype=torch.int32, device=dev
        )
        row, hist, start, count, tiles = ints.split(
            [n, LOCAL_EXPERTS, LOCAL_EXPERTS + 1, 1, max_tiles]
        )
        if marks is None:
            codes = torch.empty(n, SIZE // 2, dtype=torch.uint8, device=dev)
            scales = torch.empty(n, SIZE // 32, dtype=torch.uint8, device=dev)
        else:
            assert shared and n <= MARKED_ROUTES
            codes, scales = marks.codes[:n], marks.scales[:n]
            hist = marks.hist[: LOCAL_EXPERTS + copies]
        assert not copies or (near and marks is not None and T <= RING_ROWS)
        args = struct.pack(
            "<5Q2i6Q2i3Q",
            *given,
            *(t.data_ptr() for t in (weight, weight_scale)),
            T,
            r.number,
            *(t.data_ptr() for t in (codes, scales, row, hist, start, tiles)),
            max_tiles,
            tile_rows,
            *(t.data_ptr() for t in (r.picks, r.coef)),
            self.shared.state.data_ptr() if shared else 0,
        )
        kind = _front_defines(height) + _SHARED * shared
        kind += ("-DMARKED",) * (marks is not None) + _NEAR * near
        if copies:
            assert tally is not None
            kind += ring_defines(copies, self.shared.rank)
            args += struct.pack("<Q", tally.data_ptr())
        fn = _function(dev.index, "front", (*kind, *defines))
        _launch(fn, _GROUPS, _WAVES[height] * 32, args, True, dev)
        return FrontRows(codes, scales, row.view(T, TOP_K), hist, start, count, tiles, marks)

    def new_step(self) -> None:
        self.few_parts.new_step()
        if not starts_early():
            self.parts.zero_()
