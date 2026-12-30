# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Front of the experts for decode steps in one launch: top-8 of the router's scores, route
tables, rows in MXFP8 and the up projection with ReLU^2."""

import ctypes
import functools
import os
import struct
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.rocm_moe_down_gfx1250 import DownRows
from vllm.model_executor.layers.fused_moe.rocm_near_memory_gfx1250 import NEAR_DIE
from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.model_executor.layers.rocm_placement_gfx1250 import PLACEMENT
from vllm.model_executor.utils import refill_derived

from .boundary_gfx1250 import _check, _hip, compile_hip
from .expert_ring_gfx1250 import RING_TILES, ring_defines
from .shared_fp8_gfx1250 import QUANTIZE, SharedMxfp8

logger = init_logger(__name__)

HIDDEN = 8192
INTERMEDIATE = 4096
EXPERTS = 256
LOCAL_EXPERTS = 64
TOP_K = 8
MAX_ROWS = 32
SHARED_INTERMEDIATE = 2048
MAX_ROWS_SHARED = 16
_GROUPS = 256
_THREADS = 1024

_SOURCE = (
    f"#define CODE_WAVES {_THREADS // 32}\n"
    + CODE_FETCH
    + PLACEMENT
    + NEAR_DIE
    + r"""
#ifndef NEAR
#define NEAR 0
#endif
#include <hip/hip_runtime.h>
typedef int v2i __attribute__((vector_size(8)));
typedef int v4i __attribute__((vector_size(16)));
typedef int v16i __attribute__((vector_size(64)));
typedef float v8f __attribute__((vector_size(32)));
typedef __bf16 b8 __attribute__((ext_vector_type(8)));
#define LD __attribute__((address_space(3)))
typedef __attribute__((address_space(1))) v4i g4;
typedef LD v4i l4;
typedef LD v2i l2;
typedef LD volatile int vi;
typedef LD unsigned char lb;
#define UNROLL _Pragma("unroll")
#define NOUNROLL _Pragma("nounroll")
#define ORDER asm volatile("" : : : "memory")
#define RFL __builtin_amdgcn_readfirstlane
constexpr int E = 64, EG = 256, TOPK = 8, MAXT = 32, MAXR = MAXT * TOPK,
              NG = 256;
constexpr int LINE_START = 250, LINE_ROW = 7, LINE_TILE = 92;
constexpr int NW = 32, NL = 8, NM = 24, SLOTS = 32, WP = 264, SLOT = 32 * WP + 512,
              XP = 8192 + 72, POOL = 292 * 1024, START = 1 << 20;
#if NEAR
#define LINE_OF(output) (((output) >> 1) * WP + ((output) & 1) * 128)
#define INPUTS_OF(k) (((k) >> 1) * 16 * WP + ((k) & 1) * 64)
#else
#define LINE_OF(output) ((output) * WP)
#define INPUTS_OF(k) ((k) * 64)
#endif
__device__ __forceinline__ void lbar() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ int scale_of(float amax) {
  const unsigned r = __float_as_uint(amax) + 0x200000u;
  return r >= 0x7f800000u ? 254 : max((int)(r >> 23 & 0xff) - 8, 0);
}
__device__ __forceinline__ float two_to(int s) {
  return __uint_as_float((unsigned)max(s, 1) << 23);
}
"""
    + QUANTIZE
    + r"""
#ifndef DELAY
#define DELAY
#endif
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
struct Out {
  float *tw;
  int *ids, *row_of, *slot_of, *packed;
  int max_tiles;
  float factor;
  int renorm, unused;
  const unsigned char *padding;
#ifdef COPIES
  unsigned *tally;
#endif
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
#ifdef COPIES
constexpr int HEIGHT = 8;
#endif
"""
    + RING_TILES
    + r"""
constexpr int EXPERT = 0, FIRST = 1, ROWS = 2, TOKEN = 3, WORDS = 11;
#ifndef SHARED
#define SHARED 0
#endif
typedef __bf16 b16 __attribute__((vector_size(32)));
struct Pair {
  v4i a, b;
};
__device__ __forceinline__ void ce(float &a, float &b) {
  const float x = fmaxf(a, b);
  b = fminf(a, b);
  a = x;
}

extern "C" __global__ __launch_bounds__(NW * 32)
    __attribute__((amdgpu_num_vgpr(128)))
#if SHARED
    void up(const char *logits, const char *tab, const char *sw, const char *sx,
            const char *W, const char *S, int T, const char *x, unsigned char *act,
            __bf16 *sy, Out out, const char *sws) {
#else
    void up(const char *logits, const char *x, const char *tab, const char *W,
            const char *S, unsigned char *act, int T, Out out) {
#endif
  PREFETCH_CODE(code_end);
  __shared__ __align__(
      16) char RING[POOL];
  __shared__ __align__(16) unsigned char XS[24][256 + 8];
#ifdef COPIES
  constexpr int MASKS = EG;
#else
  constexpr int MASKS = E;
#endif
  __shared__ __align__(16) unsigned MASK[MASKS][2];
  __shared__ __align__(
      16) int RT[MAXR][4];
  __shared__ __align__(16)
      v2i LND[NL][32];
  __shared__ __align__(
      16) int USED[SLOTS][32];
  __shared__ int BEHIND;
  __shared__ __align__(16)
      int TAB[2 * WORDS + 1];
  __shared__ int CNT[8];
  const int t = threadIdx.x, l = t & 31, m = l & 15, w = RFL(t >> 5);
#if NEAR
  const int placed = by_chiplet(blockIdx.x), half = placed >> 2 & 1,
            gb = placed / 8 * 4 + placed % 4, g = half * (NG / 2) + gb;
  constexpr int TILE_BLOCKS = 64;
#define COLUMN(block) ((half * 64 | (block) & 63) * 32)
#else
  const int g = (blockIdx.x & 7) * (NG / 8) + blockIdx.x / 8, gb = g;
  constexpr int TILE_BLOCKS = 128;
#define COLUMN(block) (((block) & 127) * 32)
#endif
#if SHARED
#if SHARED == 2
  constexpr int NS = 16, STAGE = 65536, STAGE_SLOTS = (STAGE + SLOT - 1) / SLOT;
#else
  constexpr int NS = 16, STAGE_ROW = 4096 + 8,
                STAGE = 32 * STAGE_ROW, STAGE_SLOTS = (STAGE + SLOT - 1) / SLOT;
#endif
  const int AT_RING = T * NS * 128;
#else
  constexpr int AT_RING = 0;
#endif
  const auto say = [&](int i) __attribute__((always_inline)) {
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (l == 0)
      __hip_atomic_fetch_add((int *)&CNT[i], 1, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_WORKGROUP);
  };
  const auto wait_for = [&](int i, int waves) __attribute__((always_inline)) {
    ORDER;
    for (Deadline wait; RFL(((vi *)CNT)[i]) < waves; wait.check())
      __builtin_amdgcn_s_sleep(1);
    ORDER;
  };
  v4i bias[4], score[2];
  if (w < T) {
    UNROLL for (int i = 0; i < 4; i++) bias[i] = ((const v4i *)tab)[l * 4 + i];
    UNROLL for (int i = 0; i < 2; i++) score[i] =
        ((const v4i *)(logits + w * EG * 4))[l * 2 + i];
  }
  if (t < MASKS * 2) ((LD unsigned *)MASK)[t] = 0;
  if (w < NL) LND[w][l] = v2i{START, START};
  USED[w][l] = 0;
  if (t < 8) CNT[t] = 0;
  if (t == 0) BEHIND = 0;
  const long long begun = w == NW - 1 ? wall_clock64() : 0;
  lbar();
#if SHARED
  const int ws = w - (NW - NS);
#if SHARED == 2
  Pair sa[4];
  int kb = 0;
  if (ws >= 0) {
    UNROLL for (int c = 0; c < 2; c++) UNROLL for (int q = 0; q < 4; q++) {
      const int at = c * 32768 + ws * 2048 + q * 512 + l * 16;
      __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(sw + (size_t)g * 65536 + at),
          (l4 *)((int)(LD char *)RING + AT_RING + at), 0, 1);
    }
    kb = *(const int *)(sws + (size_t)g * 2048 + ws * 128 + l * 4);
    UNROLL for (int k = 0; k < 4; k++) {
      const v4i *p = (const v4i *)(sx + min(m, T - 1) * 4096 + ws * 256 + k * 64 + (l >> 4) * 32);
      sa[k].a = p[0];
      sa[k].b = p[1];
    }
  }
#else
  Pair sa[4];
  if (ws >= 0) {
    UNROLL for (int i = 0; i < 16; i++) {
      const int row = i * 2 + (l >> 4), at = ws * 256 + m * 16;
      __builtin_amdgcn_global_load_async_to_lds_b128(
          (g4 *)(sw + (size_t)(g * 32 + row) * 4096 + at),
          (l4 *)((int)(LD char *)RING + AT_RING + row * STAGE_ROW + at), 0, 1);
    }
    UNROLL for (int k = 0; k < 4; k++) {
      const v4i *p = (const v4i *)(sx + min(m, T - 1) * 4096 + ws * 256 + k * 64 +
                                   (l >> 4) * 32);
      sa[k].a = p[0];
      sa[k].b = p[1];
    }
  }
#endif
#if SHARED == 2
  const auto shared_part = [&]() __attribute__((always_inline)) {
    v16i A;
    int ka = 0;
    UNROLL for (int k = 0; k < 4; k++) {
      v4i o;
      ka |= to_fp8(sa[k].a, sa[k].b, o) << (8 * k);
      UNROLL for (int i = 0; i < 4; i++) A[k * 4 + i] = o[i];
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    v8f o[2];
    UNROLL for (int c = 0; c < 2; c++) {
      v16i B;
      UNROLL for (int q = 0; q < 4; q++) {
        const v4i v = *(l4 *)((int)(LD char *)RING + AT_RING + c * 32768 + ws * 2048 + q * 512 + l * 16);
        UNROLL for (int i = 0; i < 4; i++) B[q * 4 + i] = v[i];
      }
      o[c] = v8f{};
      if (c == 0) o[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, A, 0, B, 0, o[c], 0, 0, ka, 0, 0, kb, 0, 0);
      else o[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, A, 0, B, 0, o[c], 0, 0, ka, 1, 0, kb, 0, 0);
    }
    UNROLL for (int i = 0; i < 2; i++) UNROLL for (int q = 0; q < 8; q++) {
      const int row = (l >> 4) * 8 + q;
      *(LD float *)(row < T ? (int)(LD char *)RING + row * NS * 128 + ws * 128 + i * 64 + m * 4 : 1 << 20) = o[i][q];
    }
    say(3);
  };
#else
  const auto shared_part = [&]() __attribute__((always_inline)) {
    __builtin_amdgcn_s_wait_asynccnt(0);
    UNROLL for (int i = 0; i < 2; i++) {
      v8f o = {};
      UNROLL for (int k = 0; k < 4; k++) {
        const LD v4i *p = (l4 *)((int)(LD char *)RING + AT_RING +
                                 (i * 16 + m) * STAGE_ROW + ws * 256 + k * 64 +
                                 (l >> 4) * 32);
        const Pair b = {p[0], p[1]};
        o = __builtin_amdgcn_wmma_f32_16x16x32_bf16(
            0, __builtin_bit_cast(b16, sa[k]), 0, __builtin_bit_cast(b16, b), 0, o, 0, 0);
      }
      UNROLL for (int q = 0; q < 8; q++) {
        const int row = (l >> 4) * 8 + q;
        *(LD float *)(row < T ? (int)(LD char *)RING + row * NS * 128 + ws * 128 +
                                    i * 64 + m * 4
                              : 1 << 20) = o[q];
      }
    }
    say(3);
  };
#endif
  const auto shared_sum = [&]() __attribute__((always_inline)) {
    wait_for(3, NS);
    UNROLL for (int o = 0; o < 2; o++) {
      const int row = (w - (NW - 8)) * 2 + o;
      if (row >= T) break;
      float z[2];
      UNROLL for (int q = 0; q < 2; q++) {
        float f[8];
        UNROLL for (int i = 0; i < 8; i++) f[i] = *(LD float *)(
            (int)(LD char *)RING + row * NS * 128 + (q * 8 + i) * 128 + l * 4);
        z[q] = ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
      }
      sy[(size_t)row * 8192 + g * 32 + l] = (__bf16)(z[0] + z[1]);
    }
  };
#endif
  if (w < T) {
    float v[8], c[8], s[8];
    int mp[8];
    UNROLL for (int i = 0; i < 4; i++) asm volatile("" : "+v"(bias[i]));
    UNROLL for (int i = 0; i < 2; i++) asm volatile("" : "+v"(score[i]));
    UNROLL for (int i = 0; i < 8; i++) {
      c[i] = __int_as_float(bias[i / 2][i % 2 * 2]);
#ifdef COPIES
      mp[i] = l * 8 + i;
#else
      mp[i] = bias[i / 2][i % 2 * 2 + 1];
#endif
      v[i] = __int_as_float(score[i / 4][i % 4]);
    }
    UNROLL for (int i = 0; i < 8; i++) {
      const float d = 1.0f + __builtin_amdgcn_exp2f(v[i] * -1.4426950408889634f),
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
    int to[8];
    UNROLL for (int i = 0; i < 8; i++) to[i] =
        __builtin_amdgcn_inverse_ballot_w32(hit[i]) && mp[i] >= 0
            ? (int)(LD char *)MASK + mp[i] * 8
            : 1 << 20;
    UNROLL for (int i = 0; i < 8; i++)
        __hip_atomic_fetch_or((LD unsigned *)to[i], 1u << w, __ATOMIC_RELAXED,
                              __HIP_MEMORY_SCOPE_WORKGROUP);
    if (g == 0) {
      int at = 0;
      UNROLL for (int i = 0; i < 8; i++) at = __builtin_amdgcn_mbcnt_lo(hit[i], at);
      UNROLL for (int i = 0; i < 8; i++) if (hit[i] >> l & 1) {
        LD int *q = (LD int *)RT[w * TOPK + at++];
        q[0] = l * 8 + i;
        q[1] = mp[i];
        q[2] = __float_as_int(c[i]);
        q[3] = __float_as_int(s[i]);
      }
    }
#undef CE
    DELAY
    say(0);
  }
  const auto padding = [&]() __attribute__((always_inline)) {
    return out.padding && l < T ? out.padding[l] : 0;
  };
#ifdef COPIES
  const auto dealt = [&](unsigned gone, int (&h)[4], unsigned (&k)[4]) __attribute__((always_inline)) {
    unsigned all[4][2];
    UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) {
      const unsigned q = MASK[g * E + l * 2 + i][0] & ~gone;
      all[g][i] = __builtin_popcount(q);
      if (g == ME) k[i] = q;
      if (g == PREVIOUS) k[2 + i] = q;
    }
    deal(all, h);
  };
#endif
  if (w == NL + 1 || w == NL + 2) {
    const int skip = padding();
    wait_for(0, T);
    const int j = w - (NL + 1);
    const unsigned gone = __builtin_amdgcn_ballot_w32(skip != 0);
#ifdef COPIES
    unsigned k[4];
    int h[4];
    dealt(gone, h, k);
    const Order o = in_order(h);
    const int n = o.tiles, b0 = gb * n >> 1, e0 = ((gb + 1) * n >> 1) - 1;
    const Found f = tile_at(o, min(b0 / TILE_BLOCKS + j, max(e0, 0) / TILE_BLOCKS));
    const int expert = place_of(f.lane, f.k), first = f.first, d = f.nth;
    const auto held = [&]() __attribute__((always_inline)) { return f.rows; };
    unsigned mk = __builtin_amdgcn_readlane(f.k == 0 ? k[0] : f.k == 1 ? k[1] : f.k == 2 ? k[2] : k[3], f.lane);
#else
    unsigned k[2];
    int h[2];
    UNROLL for (int i = 0; i < 2; i++) {
      k[i] = MASK[l * 2 + i][0] & ~gone;
      h[i] = __builtin_popcount(k[i]);
    }
    const int z0 = (h[0] + 7) >> 3, z1 = (h[1] + 7) >> 3,
              own = (h[0] + h[1]) | (z0 + z1) << 16, s = before(own),
              n = __builtin_amdgcn_readlane(s + own, 31) >> 16;
    const int b0 = gb * n >> 1, e0 = ((gb + 1) * n >> 1) - 1,
              want = min(b0 / TILE_BLOCKS + j, max(e0, 0) / TILE_BLOCKS);
    const int d0 = want - (s >> 16), d1 = d0 - z0, r0 = s & 0xffff, r1 = r0 + h[0];
    const unsigned in0 = __builtin_amdgcn_ballot_w32((unsigned)d0 < (unsigned)z0),
                   in1 = __builtin_amdgcn_ballot_w32((unsigned)d1 < (unsigned)z1);
    const int i = in1 != 0, win = __builtin_ctz(in0 | in1 | 1u << 31),
              d = __builtin_amdgcn_readlane(i ? d1 : d0, win),
              H = __builtin_amdgcn_readlane(i ? h[1] : h[0], win),
              first = __builtin_amdgcn_readlane(i ? r1 : r0, win) + d * 8;
    unsigned mk = __builtin_amdgcn_readlane(i ? k[1] : k[0], win);
    const auto held = [&]() __attribute__((always_inline)) { return min(8, H - d * 8); };
#define expert (win * 2 + i)
#endif
    for (int q = 0; q < d * 8; q++) mk &= mk - 1;
    int v = 0;
    UNROLL for (int q = 0; q < 8; q++) {
      v = writelane(mk ? __builtin_ctz(mk) : 0, 3 + q, v);
      mk &= mk - 1;
    }
    v = writelane(expert, 0, v);
#undef expert
    v = writelane(first, 1, v);
    v = writelane(held(), 2, v);
    if (l < WORDS) TAB[j * WORDS + l] = v;
    if (j == 0 && l == 0) TAB[2 * WORDS] = n;
    say(4);
  }
  wait_for(4, 2);
  const int tab_ = TAB[min(l, 2 * WORDS)];
#define TILE(j, word) __builtin_amdgcn_readlane(tab_, (j) * WORDS + (word))
  const int n = __builtin_amdgcn_readlane(tab_, 2 * WORDS);
  const auto write_tables = [&]() __attribute__((always_inline)) {
    float *tw = out.tw;
    const unsigned gone = __builtin_amdgcn_ballot_w32(padding() != 0);
#ifdef COPIES
    int hh[4];
    unsigned kk[4];
    dealt(gone, hh, kk);
    const Order order = in_order(hh);
    if (out.tally) {
      unsigned own = 0, every = 0;
      UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) {
        const int e = g * E + l * 2 + i;
        const unsigned m = (MASK[e][0] & ~gone) * ((unsigned)e * 2654435761u | 1u);
        every += m;
        own += (g == ME && hh[i]) || (g == PREVIOUS && hh[2 + i]) ? m : 0;
      }
      own += before(own), every += before(every);
      const int add[4] = {(int)own, (int)every, order.rows, order.tiles};
      if (l == 31) UNROLL for (int i = 0; i < 4; i++) __hip_atomic_fetch_add(out.tally + i, (unsigned)add[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    UNROLL for (int k = 0; k < 4; k++)
        if (exists(l, k)) MASK[place_of(l, k)][1] = hh[k] ? order.row[k] : -1;
#else
    int hh[2], bb[2];
    UNROLL for (int i = 0; i < 2; i++) {
      MASK[l * 2 + i][0] &= ~gone;
      hh[i] = __builtin_popcount(MASK[l * 2 + i][0]);
    }
    int s = hh[0] + hh[1];
    const int own = s;
    UNROLL for (int q = 1; q < 32; q <<= 1) {
      const int p = __shfl_up(s, q, 32);
      s += l >= q ? p : 0;
    }
    bb[0] = s - own;
    bb[1] = bb[0] + hh[0];
    UNROLL for (int i = 0; i < 2; i++) { MASK[l * 2 + i][1] = bb[i]; }
#endif
    ORDER;
    NOUNROLL for (int row = 0; row < T;
                  row += 4) {
      const int k = row * TOPK + l;
      if (k >= T * TOPK) break;
      LD int *me = (LD int *)RT[k];
      const float c = __int_as_float(me[2]);
      int place = 0;
      float sum = 0;
      UNROLL for (int o = 0; o < TOPK; o++) {
        LD int *q = (LD int *)RT[(k & ~7) + o];
        const float d = __int_as_float(q[2]);
        place += d > c || (d == c && o < (k & 7));
        sum += __int_as_float(q[3]);
      }
      const int tok = k >> 3;
#ifndef COPIES
      const int slot = gone >> tok & 1 ? -1 : me[1];
#endif
      const int at = (k & ~7) + place;
      int pos = -1;
#ifdef COPIES
      const int e = me[0], i = e % E, of = e / E;
      int slot = of == ME ? i : of == PREVIOUS && i < COPIES ? E + i : -1;
      if (slot >= 0) {
        const int first = MASK[slot][1];
        if (first < 0 || gone >> tok & 1) slot = -1;
        else pos = first + __builtin_popcount(MASK[e][0] & ~gone & ((1u << tok) - 1));
      }
#else
      if (slot >= 0)
        pos = MASK[slot][1] + __builtin_popcount(MASK[slot][0] & ((1u << tok) - 1));
#endif
      out.ids[at] = me[0];
      tw[at] = __int_as_float(me[3]) *
               (out.renorm ? out.factor / fmaxf(sum, 1e-20f) : out.factor);
      out.row_of[at] = pos;
      out.slot_of[at] = slot;
    }
#ifdef COPIES
    int used = 0, more[4], add = 0, at[4] = {};
    NOUNROLL for (int size = 16; size; size--) UNROLL for (int k = 0; k < 4; k++) {
      const bool on = min(hh[k], 16) == size;
      const unsigned who = __builtin_amdgcn_ballot_w32(on);
      at[k] = on ? __builtin_amdgcn_mbcnt_lo(who, used) : at[k];
      used += __builtin_popcount(who);
    }
    UNROLL for (int k = 0; k < 4; k++) more[k] = add, add += max(0, (hh[k] + 15) / 16 - 1);
    const int in_front = before(add), total = used + __builtin_amdgcn_readlane(in_front + add, 31);
    UNROLL for (int k = 0; k < 4; k++)
      NOUNROLL for (int b = 0; b * 16 < hh[k]; b++)
          out.packed[b ? used + in_front + more[k] + b - 1 : at[k]] =
          place_of(l, k) | (min(16, hh[k] - b * 16) - 1) << 8 | (order.row[k] + b * 16) << 12;
#else
    int used = 0, more[2];
    {
      int e = (hh[0] > 0) + (hh[1] > 0), f = max(0, (hh[0] + 15) / 16 - 1),
          f2 = max(0, (hh[1] + 15) / 16 - 1), a = f + f2;
      UNROLL for (int q = 16; q; q >>= 1) e += __shfl_xor(e, q, 32);
      const int ow = a;
      UNROLL for (int q = 1; q < 32; q <<= 1) {
        const int p = __shfl_up(a, q, 32);
        a += l >= q ? p : 0;
      }
      used = e;
      more[0] = a - ow;
      more[1] = more[0] + f;
    }
    const int total = used + RFL(__builtin_amdgcn_readlane(
                                 more[1] + max(0, (hh[1] + 15) / 16 - 1), 31));
    UNROLL for (int i = 0; i < 2; i++) {
      const int r = min(hh[i], 16);
      int place = 0;
      NOUNROLL for (int o = 0; o < 32; o++) {
        const int p0 = min(__builtin_amdgcn_readlane(hh[0], o), 16),
                  p1 = min(__builtin_amdgcn_readlane(hh[1], o), 16);
        place += (p0 > r || (p0 == r && o * 2 < l * 2 + i)) +
                 (p1 > r || (p1 == r && o * 2 + 1 < l * 2 + i));
      }
      NOUNROLL for (int b = 0; b * 16 < hh[i]; b++)
          out.packed[b ? used + more[i] + b - 1 : place] =
          l * 2 + i | (min(16, hh[i] - b * 16) - 1) << 8 | (bb[i] + b * 16) << 12;
    }
#endif
    NOUNROLL for (int i = total + l; i < out.max_tiles; i += 32) out.packed[i] = -1;
  };
  const int b0 = gb * n >> 1, nb = ((gb + 1) * n >> 1) - b0, t0 = b0 / TILE_BLOCKS,
            chunks = nb * 16;
#if !SHARED
  if (g == 0 && w == NW - 1) write_tables();
  if (nb <= 0) return;
#endif
  const int two = t0 != (b0 + nb - 1) / TILE_BLOCKS, n0 = TILE(0, ROWS),
            all = n0 + (two ? TILE(1, ROWS) : 0),
            ring = min(SLOTS, (POOL - all * XP - AT_RING) /
                                  SLOT);
#if SHARED
  static_assert(16 * NS * 128 + STAGE + 16 * XP <= POOL);
  const int turn = ring > STAGE_SLOTS ? STAGE_SLOTS : 0;
  if (ws >= 0 && (w >= NW - 8 || nb <= 0)) shared_part();
  if (w >= NW - 8) shared_sum();
  if (g == 0 && w == NW - 1) write_tables();
  if (nb <= 0) return;
#define PLACE(sl) ((sl) + turn - ((sl) + turn >= ring ? ring : 0))
#else
#define PLACE(sl) (sl)
#endif
  if (w == NW - 1 && w - NL >= nb) {
    for (Deadline wait;; wait.check()) {
      const int one = l < NL ? START - ((vi *)&LND[l][0])[0] : 0;
      int in = 0;
      UNROLL for (int i = 0; i < NL; i++) in += __builtin_amdgcn_readlane(one, i);
      if (in >= chunks) break;
      const int now = (int)min(wall_clock64() - begun, 1ll << 20) + blockIdx.x / 8,
                due = (now - (LINE_START + LINE_ROW * min(T, 16))) * 256 / (LINE_TILE * n);
      if (l == 0) *(vi *)&BEHIND = in * 256 / chunks + 6 < due;
      ORDER;
    }
    return;
  }
  if (w >= NL + 16 && w - NL >= nb) return;
  if (w < NL) {
    wait_for(1, 16);
    const int ex[2] = {TILE(0, EXPERT), TILE(1, EXPERT)};
    int kc = 0, b = w, sl = w, freed = 0, behind = 0;
    while (b >= nb) {
      b -= nb;
      kc++;
    }
    NOUNROLL for (int c = w; c < chunks; c += NL) {
      const int place = PLACE(sl), B = b0 + b, e = ex[B / TILE_BLOCKS - t0];
      const size_t col = COLUMN(B);
      constexpr int ROW = NEAR ? 256 : 4096;
      const size_t at = NEAR ? (col >> 8 & 7) << 21 | kc << 17 | (col >> 6 & 3) << 15 |
                                   near_up_die(e, col, kc) << 14 | (col & 32) << 7
                             : col * 4096 + kc * 256;
      const char *p = W + ((size_t)e << 24) + at + (l >> 4) * ROW + m * 16,
                 *ps = S + ((size_t)e << 20) + col * 256 + kc * 512 + l * 16;
      const int slot = (int)(LD char *)RING + AT_RING + place * SLOT;
      const char *from[16];
      int to[16], ts = slot + 32 * WP + l * 16;
      UNROLL for (int r = 0; r < 16; r++) {
        from[r] = p + r * 2 * ROW + (NEAR ? (r >> 3) * 4096 : 0);
        to[r] = slot + (l >> 4) * WP + m * 16 + r * 2 * WP;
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
        freed = ((vi *)USED[sl])[l];
      }
      ORDER;
#if SHARED
      if (c < ring && place < STAGE_SLOTS) wait_for(3, NS);
#endif
      DELAY
      UNROLL for (int r = 0; r < 16; r++)
          __builtin_amdgcn_global_load_async_to_lds_b128(
              (g4 *)from[r], (l4 *)to[r], 0, 1);
      __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)ps, (l4 *)ts, 0, 1);
      __builtin_amdgcn_ds_atomic_async_barrier_arrive_b64((LD long *)&LND[w][l]);
      sl += NL;
      if (sl >= ring) sl -= ring;
      freed = ((vi *)USED[sl])[l];
      behind = *(vi *)&BEHIND;
      b += NL;
      while (b >= nb) {
        b -= nb;
        kc++;
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    return;
  }
  const int wm = w - NL;
  if (wm < 16) {
    NOUNROLL for (int r = 0; r < all; r += 8) {
      b8 v[8][2];
      UNROLL for (int i = 0; i < 8; i++) {
        if (r + i >= all) break;
        const int k = r + i, s = k >= n0, tok = TILE(s, TOKEN + k - (s ? n0 : 0));
        UNROLL for (int h = 0; h < 2; h++) v[i][h] =
            *(const b8 *)(x + (size_t)tok * 16384 + wm * 1024 + h * 512 + l * 16);
      }
      if (r + 8 >= all && l == 0)
        __hip_atomic_fetch_add((int *)&CNT[1], 1, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_WORKGROUP);
      UNROLL for (int i = 0; i < 8; i++) {
        if (r + i >= all) break;
        UNROLL for (int h = 0; h < 2; h++) {
          const v4i q = __builtin_bit_cast(v4i, v[i][h]);
          const u16x2 p = pmax(pmax(__builtin_bit_cast(u16x2, q[0] & 0x7fff7fff),
                                    __builtin_bit_cast(u16x2, q[1] & 0x7fff7fff)),
                               pmax(__builtin_bit_cast(u16x2, q[2] & 0x7fff7fff),
                                    __builtin_bit_cast(u16x2, q[3] & 0x7fff7fff)));
          unsigned mx = max((unsigned)p.x, (unsigned)p.y);
          mx = max(mx, (unsigned)__shfl_xor((int)mx, 1, 32));
          mx = max(mx, (unsigned)__shfl_xor((int)mx, 2, 32));
          const int sc = scale_of(__uint_as_float(mx << 16));
          const v2i o = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(
              __builtin_bit_cast(vb8, q), two_to(sc));
          const int k = wm * 512 + h * 256;
          *(l2 *)&RING[POOL - (r + i + 1) * XP + k + l * 8] = o;
          if ((l & 3) == 0) XS[r + i][k / 32 + (l >> 2)] = sc;
        }
      }
    }
    ORDER;
    DELAY
    say(2);
#if SHARED
    if (ws >= 0) shared_part();
#endif
  }
  if (wm >= nb) return;
  wait_for(2, 16);
  v8f acc[2][2] = {};
  struct Operands {
    v16i A, W0, W1;
    int ka, kb;
  };
  const int row = l & 15;
  int xl = (l >> 4) * 16 - (row + 1) * XP, wl = LINE_OF(row) + (l >> 4) * 16,
      al = min(row, 7) * (256 + 8), bl = l * 4;
  asm volatile("" : "+v"(xl), "+v"(wl), "+v"(al), "+v"(bl));
  struct Addresses {
    int x, w, ka, kb;
  };
  const auto addresses = [&](int sl, int kc) __attribute__((always_inline)) {
    const int xb = (b0 + wm) / TILE_BLOCKS == t0 ? 0 : n0,
              base = (int)(LD char *)RING + AT_RING + PLACE(sl) * SLOT;
    return Addresses{(int)(LD char *)RING + POOL - xb * XP + kc * 512 + xl, base + wl,
                     (int)(LD unsigned char *)XS + xb * (256 + 8) + kc * 16 + al,
                     base + 32 * WP + bl};
  };
  const auto fetch = [&](const Addresses &a, int k) __attribute__((always_inline)) {
    Operands p;
    UNROLL for (int q = 0; q < 4; q++) {
      const v4i v = *(l4 *)(a.x + k * 128 + q * 32);
      UNROLL for (int o = 0; o < 4; o++) p.A[q * 4 + o] = v[o];
    }
    UNROLL for (int q = 0; q < 2; q++) {
      const v4i v = *(l4 *)(a.w + INPUTS_OF(k) + q * 32),
                u = *(l4 *)(a.w + LINE_OF(16) + INPUTS_OF(k) + q * 32);
      UNROLL for (int o = 0; o < 4; o++) {
        p.W0[q * 4 + o] = v[o];
        p.W1[q * 4 + o] = u[o];
      }
    }
    p.ka = *(LD int *)(a.ka + k * 4);
    p.kb = *(LD int *)(a.kb + k * 128);
    return p;
  };
  const auto product = [&](const Operands &p) __attribute__((always_inline)) {
    acc[0][0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
        0, p.A, 4, p.W0, 0, acc[0][0], 0, 0, p.ka, 0, 0, p.kb, 0, 0);
    acc[0][1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
        0, p.A, 4, p.W1, 0, acc[0][1], 0, 0, p.ka, 1, 0, p.kb, 0, 0);
  };
  const auto landed = [&](int c) __attribute__((always_inline)) {
    ORDER;
    const int v = START - ((vi *)&LND[c & (NL - 1)][l])[0];
    ORDER;
    return v;
  };
  const int hk = l >> 4;
  int at[2];
  UNROLL for (int i = 0; i < 2; i++) at[i] = (wm + i * NM) % ring;
  const int step = nb % ring;
  if (nb <= NM) {
    int c = wm, sl = at[0], kc = 0, in = landed(c);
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
    Addresses a = addresses(sl, 0);
    Operands p = fetch(a, 0), q = fetch(a, 1);
    NOUNROLL for (;;) {
      in = landed(c + nb);
      product(p);
      p = fetch(a, 2);
      product(q);
      q = fetch(a, 3);
      ORDER;
      ((vi *)USED[sl])[l] = c + 1;
      ORDER;
      product(p);
      if (++kc == 16) {
        product(q);
        break;
      }
      c += nb;
      sl += step;
      if (sl >= ring) sl -= ring;
      a = addresses(sl, kc);
      DELAY
      if (here()) {
        p = fetch(a, 0);
        product(q);
      } else {
        product(q);
        wait_here();
        p = fetch(a, 0);
      }
      q = fetch(a, 1);
    }
  } else NOUNROLL for (int kc = 0; kc < 16; kc++) {
    UNROLL for (int i = 0; i < 2; i++) {
      const int b = wm + i * NM;
      if (b >= nb) break;
      const int c = kc * nb + b, j = c & (NL - 1), need = (c >> 3) + 1, B = b0 + b,
                xb = B / TILE_BLOCKS == t0 ? 0 : n0;
      for (Deadline wait;
           __builtin_amdgcn_ballot_w32(START - ((vi *)&LND[j][l])[0] < need);
           wait.check())
        __builtin_amdgcn_s_sleep(1);
      ORDER;
      const int sl = at[i], base = (int)(LD char *)RING + AT_RING + PLACE(sl) * SLOT,
                xa = (int)(LD char *)RING + POOL - (xb + m + 1) * XP + kc * 512 +
                     hk * 16,
                wa = base + LINE_OF(m) + hk * 16;
      UNROLL for (int k = 0; k < 4; k++) {
        v16i A, W0, W1;
        UNROLL for (int q = 0; q < 4; q++) {
          const v4i v = *(l4 *)(xa + k * 128 + q * 32);
          UNROLL for (int o = 0; o < 4; o++) A[q * 4 + o] = v[o];
        }
        UNROLL for (int q = 0; q < 2; q++) {
          const v4i v = *(l4 *)(wa + INPUTS_OF(k) + q * 32),
                    u = *(l4 *)(wa + LINE_OF(16) + INPUTS_OF(k) + q * 32);
          UNROLL for (int o = 0; o < 4; o++) {
            W0[q * 4 + o] = v[o];
            W1[q * 4 + o] = u[o];
          }
        }
        const int ka = *(LD int *)&XS[xb + min(m, 7)][kc * 16 + k * 4],
                  kb = *(LD int *)(base + 32 * WP + k * 128 + l * 4);
        acc[i][0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
            0, A, 4, W0, 0, acc[i][0], 0, 0, ka, 0, 0, kb, 0, 0);
        acc[i][1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
            0, A, 4, W1, 0, acc[i][1], 0, 0, ka, 1, 0, kb, 0, 0);
      }
      DELAY ORDER;
      ((vi *)USED[sl])[l] = c + 1;
      ORDER;
      at[i] += step;
      if (at[i] >= ring) at[i] -= ring;
    }
  }
  UNROLL for (int i = 0; i < 2; i++) {
    const int b = wm + i * NM;
    if (b >= nb) break;
    const int B = b0 + b, ti = B / TILE_BLOCKS, rows = TILE(ti - t0, ROWS),
              r0 = TILE(ti - t0, FIRST), col = COLUMN(B);
    v8f lo = acc[i][0], hi = acc[i][1];
    UNROLL for (int r = 0; r < 8; r++) {
      const float p = fmaxf(lo[r], 0.f), q = fmaxf(hi[r], 0.f);
      lo[r] = p * p;
      hi[r] = q * q;
    }
    if (hk == 0) {
      float mx[8];
      int sc[8], o[8];
      UNROLL for (int r = 0; r < 8; r++) mx[r] = fmaxf(lo[r], hi[r]);
      UNROLL for (int q = 8; q; q >>= 1) UNROLL for (int r = 0; r < 8; r++)
          mx[r] = fmaxf(mx[r], __shfl_xor(mx[r], q, 32));
      UNROLL for (int r = 0; r < 8; r++) sc[r] = scale_of(mx[r]);
      UNROLL for (int r = 0; r < 8; r++) {
        v8f z = {};
        z[0] = lo[r];
        z[1] = hi[r];
        o[r] = ((v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(z, two_to(sc[r])))[0];
      }
      unsigned char *y = act + (size_t)r0 * 4096 + col,
                    *ys = act + (size_t)T * TOPK * 4096 +
                          (NEAR ? (col / 2048 * T * TOPK + r0) * 64 + col / 32 % 64
                                : r0 * 128 + col / 32);
      int lane = m;
      asm volatile("" : "+v"(lane));
      UNROLL for (int r = 0; r < 8; r++) {
        if (r >= rows) break;
        y[r * 4096 + lane] = o[r];
        y[r * 4096 + 16 + lane] = o[r] >> 8;
      }
      if (lane == 0) UNROLL for (int r = 0; r < 8; r++) {
          if (r >= rows) break;
          ys[r * (NEAR ? 64 : 128)] = sc[r];
        }
    }
  }
}
CODE_END
"""
)

_FLAGS = ("-mllvm", "-amdgpu-expert-scheduling-mode")


@functools.cache
def _function(device: int, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, flags=(*_FLAGS, *defines))
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(_hip().hipModuleGetFunction(ctypes.byref(fn), module, b"up"), "kernel up")
    return fn


@dataclass(slots=True)
class ExpertRows:
    """Rows lie in order of local expert, then token; routes by falling score."""

    act: torch.Tensor
    act_scale: torch.Tensor
    weights: torch.Tensor
    ids: torch.Tensor
    row_of_route: torch.Tensor
    slot_of_route: torch.Tensor
    packed_tiles: torch.Tensor


def route_table(bias: torch.Tensor, expert_map: torch.Tensor) -> torch.Tensor:
    """[experts, 2] int32: bits of the score's fp32 bias, local expert or -1."""
    return torch.stack(
        (bias.detach().float().view(torch.int32), expert_map.to(torch.int32)), 1
    )


def expert_up(
    x: torch.Tensor,
    logits: torch.Tensor,
    table: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    factor: float = 1.0,
    renormalize: bool = True,
    shared: tuple[torch.Tensor, ...] | None = None,
    defines: tuple[str, ...] = (),
    padding: torch.Tensor | None = None,
    near: bool = False,
    copies: int = 0,
    rank: int = 0,
    tally: torch.Tensor | None = None,
) -> ExpertRows:
    """`x` [T, 8192] bf16, `logits` [T, 256] fp32."""
    T = x.shape[0]
    n = T * TOP_K
    assert 0 < T <= MAX_ROWS
    assert x.shape == (T, HIDDEN) and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert logits.shape == (T, EXPERTS) and logits.dtype == torch.float32
    assert logits.is_contiguous() and table.shape == (EXPERTS, 2)
    assert table.dtype == torch.int32 and table.is_contiguous()
    places = LOCAL_EXPERTS + copies
    assert weight.numel() >= places * INTERMEDIATE * HIDDEN // 2
    assert weight_scale.numel() >= places * INTERMEDIATE * HIDDEN // 32
    max_tiles = places + n // 16
    dev = x.device
    ints = torch.empty(3 * n + max_tiles, dtype=torch.int32, device=dev)
    ids, row, slot, tiles = ints.split([n, n, n, max_tiles])
    weights = torch.empty(T, TOP_K, dtype=torch.float32, device=dev)
    out = torch.empty(
        n * (INTERMEDIATE + INTERMEDIATE // 32), dtype=torch.uint8, device=dev
    )
    tail = (*(t.data_ptr() for t in (weights, ids, row, slot, tiles)), max_tiles)
    assert padding is None or (padding.shape == (T,) and padding.dtype == torch.uint8)
    tail += (factor, renormalize, 0, 0 if padding is None else padding.data_ptr())
    more = ""
    if copies:
        assert tally is None or (tally.shape == (4,) and tally.dtype == torch.int32)
        tail, more = (*tail, 0 if tally is None else tally.data_ptr()), "Q"
    if shared is None:
        head = (logits, x, table, weight, weight_scale, out)
        args = struct.pack(f"<6Qi4x5Qif2iQ{more}", *(t.data_ptr() for t in head), T, *tail)
    else:
        sx, *weight_, sy = shared
        fp8 = len(weight_) == 2
        assert T <= MAX_ROWS_SHARED
        assert sx.shape == (T, SHARED_INTERMEDIATE) and sy.shape == (T, HIDDEN)
        assert weight_[0].shape == (HIDDEN, SHARED_INTERMEDIATE)
        assert weight_[0].element_size() == 2 - fp8
        assert all(t.dtype == torch.bfloat16 for t in (sx, sy))
        assert all(t.is_contiguous() for t in shared)
        sw, scales = weight_[0], weight_[1].data_ptr() if fp8 else 0
        head = (logits, table, sw, sx, weight, weight_scale)
        args = struct.pack(
            f"<6Qi4x8Qif2i2Q{more}",
            *(t.data_ptr() for t in head),
            T,
            *(t.data_ptr() for t in (x, out, sy)),
            *tail,
            scales,
        )
        defines = (f"-DSHARED={1 + fp8}", *defines)
    if near:
        defines = ("-DNEAR=1", *defines)
    defines = (*ring_defines(copies, rank), *defines)
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    fn = _function(dev.index, defines)
    stream = torch.cuda.current_stream(dev).cuda_stream
    shape = (_GROUPS, 1, 1, _THREADS, 1, 1)
    rc = _hip().hipModuleLaunchKernel(
        fn, *shape, 0, stream, None, ctypes.addressof(extra)
    )
    _check(rc, "expert up launch")
    act, act_scale = out.split([n * INTERMEDIATE, n * INTERMEDIATE // 32])
    return ExpertRows(
        act=act.view(torch.float8_e4m3fn).view(n, INTERMEDIATE),
        act_scale=act_scale.view(n, INTERMEDIATE // 32),
        weights=weights,
        ids=ids.view(T, TOP_K),
        row_of_route=row.view(T, TOP_K),
        slot_of_route=slot.view(T, TOP_K),
        packed_tiles=tiles,
    )


class ExpertUp:
    """One MoE layer's experts for `expert_up`."""

    def __init__(self, moe, experts) -> None:
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            weight_mx_scale,
        )

        routed = moe.experts.routed_experts
        self.weight = routed.w13_weight_triton.storage.data
        scale = weight_mx_scale(experts.quant_config.w1_precision)
        self.weight_scale = scale.storage.data
        self.down: DownRows = routed.w2_weight_triton
        self.near = self.down.near
        self.router = moe.experts.router
        self.factor = moe.routed_scaling_factor
        self.table = refill_derived(
            moe, "_route_table", route_table(moe.router_bias, moe._expert_slot_map)
        )

        self.shared_weight: tuple[torch.Tensor, ...] | None = None
        weight = moe.shared_down_proj.weight.data
        if os.environ.get("VLLM_ERGO_EXPERT_UP_SHARED") == "0":
            pass
        elif isinstance(moe.shared_fp8, SharedMxfp8):
            down = moe.shared_fp8.down_weight
            self.shared_weight = down.codes, down.scales
        elif (
            weight.shape == (HIDDEN, SHARED_INTERMEDIATE)
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
        ):
            self.shared_weight = (weight,)
        self.copies = self.rank = 0
        self.tally: torch.Tensor | None = None
        self._compile()

    def _compile(self) -> None:
        device = self.table.device.index
        form = ring_defines(self.copies, self.rank) + ("-DNEAR=1",) * self.near
        _function(device, form)
        if self.shared_weight is not None:
            _function(device, (*form, f"-DSHARED={len(self.shared_weight)}"))

    def deal_out(self, copies: int, rank: int, tally: torch.Tensor | None) -> None:
        self.copies, self.rank, self.tally = copies, rank, tally
        self._compile()

    @staticmethod
    def blocker(moe, experts) -> str | None:
        if os.environ.get("VLLM_ERGO_EXPERT_UP") == "0":
            return "VLLM_ERGO_EXPERT_UP=0"
        routed = moe.experts.routed_experts
        slots = moe._expert_slot_map
        if moe.enable_eplb:
            return "expert balancing counts the routes in the router"
        if slots is None or slots.numel() != EXPERTS or moe.top_k != TOP_K:
            return "another number of experts"
        if not isinstance(getattr(routed, "w2_weight_triton", None), DownRows):
            return "the down weights do not lie by input row"
        weight = routed.w13_weight_triton.storage.data
        places = (LOCAL_EXPERTS, HIDDEN // 2, INTERMEDIATE)
        if weight.shape[0] < places[0] or tuple(weight.shape[1:]) != places[1:]:
            return f"up weights {tuple(weight.shape)}"
        if weight.stride() != (INTERMEDIATE * HIDDEN // 2, 1, HIDDEN // 2):
            return f"up weights with strides {weight.stride()}"
        return None

    def serves(self, x: torch.Tensor, logits: torch.Tensor) -> bool:
        if not (
            0 < x.shape[0] <= MAX_ROWS
            and x.dtype == torch.bfloat16
            and logits.dtype == torch.float32
            and x.is_contiguous()
            and logits.is_contiguous()
        ):
            return False
        replay = getattr(self.router, "_routing_replay_out", None)
        if self.router.capture_fn is not None or replay is not None:
            logger.info_once(
                "Ergo experts keep AITER's up projection: the router records routes"
            )
            return False
        return True

    def takes_shared(self, up: torch.Tensor) -> bool:
        return (
            self.shared_weight is not None
            and up.shape[0] <= MAX_ROWS_SHARED
            and up.shape[1] == SHARED_INTERMEDIATE
            and up.dtype == torch.bfloat16
            and up.is_contiguous()
        )

    def __call__(
        self,
        x: torch.Tensor,
        logits: torch.Tensor,
        shared: tuple[torch.Tensor, torch.Tensor] | None = None,
        padding: torch.Tensor | None = None,
    ) -> ExpertRows:
        logger.info_once("Ergo experts: top-8, tables and up in one launch to 32 rows.")
        if shared is not None:
            logger.info_once("Ergo experts: shared down in that launch to 16 rows.")
            shared = (shared[0], *self.shared_weight, shared[1])
        return expert_up(
            x,
            logits,
            self.table,
            self.weight,
            self.weight_scale,
            self.factor,
            shared=shared,
            padding=padding,
            near=self.near,
            copies=self.copies,
            rank=self.rank,
            tally=self.tally,
        )
