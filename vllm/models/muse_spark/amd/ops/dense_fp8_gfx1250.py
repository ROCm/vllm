# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense matrices with MXFP8 weights (blocks of 32) at decode sizes: y = x @ w.T, 8,192 inputs,
4,608 (QKV and gate) or 4,096 (pooler) columns. Weights as AITER's MXFP8 GEMM reads them."""

import ctypes
import functools
import os
import struct

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.aiter import gemm_gfx1250
from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.rocm_placement_gfx1250 import PLACEMENT
from vllm.models.ergo.amd.ops.boundary_gfx1250 import (
    DEADLINE,
    _check,
    _hip,
    compile_hip,
)

from ..stages import Rows, Stages, Turns, fill, rows_to_mark, starts_early, tag_set
from .attention_window_gfx1250 import LAID_ROWS, lay_ones
from .attention_window_gfx1250 import _functions as window_functions

logger = init_logger(__name__)

INPUTS = 8192
PARTS = 8
PARTS_ROWS = 32
COLUMN_GROUPS = 32
QKVG, POOLED = COLUMNS = 4608, 4096
MAX_ROWS = 512
OWN_ROWS = 128
WHOLE_ROWS = 128

_SOURCE = (
    "#include <hip/hip_runtime.h>\n"
    + CODE_FETCH
    + DEADLINE
    + PLACEMENT
    + r"""
typedef int v2i __attribute__((vector_size(8)));
typedef int v4i __attribute__((vector_size(16)));
typedef int v16i __attribute__((vector_size(64)));
typedef float f4 __attribute__((vector_size(16)));
typedef float f8 __attribute__((vector_size(32)));
typedef __bf16 vb8 __attribute__((vector_size(16)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) v4i gi4;
typedef __attribute__((address_space(3))) v4i li4;
typedef __attribute__((address_space(1))) int gi;
typedef __attribute__((address_space(1))) f4 gf4;
typedef __attribute__((address_space(1))) v2i gi2;
typedef __attribute__((address_space(3))) v2i li2;
constexpr int BULK = 8;
#define UNROLL _Pragma("unroll")
constexpr int MARK_ROWS = 32;
constexpr int K = 8192, PARTS = 8, KP = K / PARTS, CGROUPS = 32, NW = 4, KW = KP / NW;
__device__ __forceinline__ unsigned tag_load(const unsigned *p) {
  unsigned v;
  asm volatile("global_load_b32 %0, %1, off scope:SCOPE_DEV\n\ts_wait_loadcnt 0x0" : "=v"(v) : "v"(p) : "memory");
  return v;
}
__device__ __forceinline__ void tag_store(unsigned *p, unsigned v) {
  asm volatile("global_store_b32 %0, %1, off scope:SCOPE_DEV" : : "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ unsigned short rnd(float f) {
  const unsigned b = __float_as_uint(f);
  return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ int scale_of(float amax) {
  const unsigned r = __float_as_uint(amax) + 0x200000u;
  return r >= 0x7f800000u ? 254 : max((int)(r >> 23 & 0xff) - 8, 0);
}
__device__ __forceinline__ float two_to(int s) { return __uint_as_float((unsigned)max(s, 1) << 23); }
__device__ __forceinline__ u16x2 pmax(u16x2 a, u16x2 b) { return __builtin_elementwise_max(a, b); }
__device__ __forceinline__ u16x2 pair_of(int pair) { return __builtin_bit_cast(u16x2, pair & 0x7fff7fff); }
__device__ __forceinline__ u16x2 top(const v4i q) { return pmax(pmax(pair_of(q[0]), pair_of(q[1])), pmax(pair_of(q[2]), pair_of(q[3]))); }
__device__ __forceinline__ int to_fp8(const v4i a, const v4i b, v4i &out) {
  const u16x2 p = pmax(top(a), top(b));
  unsigned mx = max((unsigned)p.x, (unsigned)p.y);
  mx = max(mx, (unsigned)__builtin_amdgcn_permlanex16(mx, mx, 0x76543210, 0xfedcba98, true, true));
  const int sc = scale_of(__uint_as_float(mx << 16));
  const float f = two_to(sc);
  const v2i x = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(vb8, a), f),
            y = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(vb8, b), f);
  out = v4i{x[0], x[1], y[0], y[1]};
  return sc;
}
// Where a workgroup's sums lie
__device__ __forceinline__ size_t region(int rows, int columns) { return ((size_t)rows * columns * 4 + 255) & ~(size_t)255; }
__device__ __forceinline__ int tag_at(int cg, int part) { return (cg / 8 * PARTS + part) * 64 + cg % 8; }

template <int CT, bool MARKS>
__device__ __forceinline__ void parts(const char *x, const char *w, const char *ws, char *out, char *other, const unsigned *gate, const int *real, unsigned *done, int rows, int need, int number) {
  constexpr int PITCH = 33, AHEAD = 3, TILE = 16 * PITCH, SP = CT * 4 + 1, SUMS = AHEAD * TILE, ALL = SUMS + 2 * 16 * SP;
  __shared__ v4i room[NW * ALL];
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), q = l & 15, h = l >> 4;
  const int part = blockIdx.x % PARTS, cg = blockIdx.x / PARTS, k0 = part * KP + wv * KW, n = (rows + 15) / 16;
  v4i *const mine = room + wv * ALL;
  const int there = real ? __builtin_amdgcn_readfirstlane(min(rows, *real)) : rows;
  v16i b[CT][2];
  int wk[CT][2];
  const int block = cg * CT;
  const char *from = w + (size_t)block * (K * 16) + k0 * 16 + l * 16;
  const char *scale[2];
  UNROLL for (int c = 0; c < 2; c++) scale[c] = ws + (size_t)((block + c) / 2) * K + k0 + ((block + c) % 2 * 16 + q) * 4 + h * 128;
  asm volatile("" : "+v"(from), "+v"(scale[0]), "+v"(scale[1]));
  UNROLL for (int c = 0; c < CT; c++) wk[c][0] = *(const gi *)(scale[c % 2] + c / 2 * K);
  UNROLL for (int c = 0; c < CT; c++) UNROLL for (int r = 0; r < 8; r++) {
    const v4i v = *(const gi4 *)(from + c * (K * 16) + r * 512);
    UNROLL for (int i = 0; i < 4; i++) b[c][r / 4][r % 4 * 4 + i] = v[i];
  }
  asm volatile("" : : "v"(from), "v"(scale[0]), "v"(scale[1]));
  constexpr int PIECES = CT * 4, STEPS = (16 / NW * PIECES + 31) / 32;
  constexpr size_t ROW = (size_t)CT * 64 * CGROUPS;
  int to_piece[STEPS];
  if (MARKS) {
    UNROLL for (int s = 0; s < STEPS; s++) {
      const int j = s * 32 + l;
      to_piece[s] = (wv * (16 / NW) + j / PIECES) * ROW + j % PIECES * 16;
    }
    char *const base = other + part * (MARK_ROWS * ROW) + (size_t)cg * (CT * 64);
    const f4 ones = {__uint_as_float(~0u), __uint_as_float(~0u), __uint_as_float(~0u), __uint_as_float(~0u)};
    for (int i = 0; i < n; i++) UNROLL for (int s = 0; s < STEPS; s++)
      if (s * 32 + l < min(16 / NW, rows - i * 16 - wv * (16 / NW)) * PIECES) *(gf4 *)(base + i * 16 * ROW + to_piece[s]) = ones;
  }
  if (gate) {
    Deadline wait;
    _Pragma("clang loop unroll(disable)") for (int row = t; row < there; row += NW * 32)
      while (tag_load(gate + row * 32) != (unsigned)need) wait.check();
    __syncthreads();
  }
  const auto load = [&](int at) __attribute__((always_inline)) {
    const char *const first = x + (size_t)at * (16 * K * 2) + k0 * 2 + l * 16;
    li4 *const place = (li4 *)&mine[at % AHEAD * TILE + l];
    if (at * 16 + 16 <= there) {
      const char *a = first;
      asm volatile("" : "+v"(a));
      UNROLL for (int r = 0; r < 16; r++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(a + r * (K * 2)), place + r * PITCH, 0, BULK);
      asm volatile("" : : "v"(a));
    } else {
      const char *a[16];
      UNROLL for (int r = 0; r < 16; r++) a[r] = x + (size_t)max(min(at * 16 + r, there - 1), 0) * (K * 2) + k0 * 2 + l * 16;
      UNROLL for (int r = 0; r < 16; r++) asm volatile("" : "+v"(a[r]));
      UNROLL for (int r = 0; r < 16; r++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)a[r], place + r * PITCH, 0, BULK);
      UNROLL for (int r = 0; r < 16; r++) asm volatile("" : : "v"(a[r]));
    }
  };
  const auto arrived = [&](int at) __attribute__((always_inline)) {
    const int behind = min(n, at + AHEAD) - 1 - at;
    if (behind >= 2) __builtin_amdgcn_s_wait_asynccnt(32);
    else if (behind == 1) __builtin_amdgcn_s_wait_asynccnt(16);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
  };
  const auto take = [&](v4i (&raw)[2][4][2], int at) __attribute__((always_inline)) {
    const v4i *const tile = mine + at % AHEAD * TILE;
    UNROLL for (int s = 0; s < 2; s++) UNROLL for (int k = 0; k < 4; k++) UNROLL for (int o = 0; o < 2; o++)
      raw[s][k][o] = *(const li4 *)&tile[q * PITCH + (s * 4 + k) * 4 + h * 2 + o];
  };
  int sums[STEPS];
  UNROLL for (int s = 0; s < STEPS; s++) {
    const int j = min(s * 32 + l, 16 / NW * PIECES - 1);
    sums[s] = SUMS + (wv * (16 / NW) + j / PIECES) * SP + j % PIECES;
  }
  const auto read_sums = [&](f4 (&v)[STEPS][NW], int i) __attribute__((always_inline)) {
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int u = 0; u < NW; u++)
      v[s][u] = *(const f4 *)&room[u * ALL + (i & 1) * 16 * SP + sums[s]];
  };
  char *const to = MARKS ? out + part * (MARK_ROWS * ROW) + (size_t)cg * (CT * 64) : out + region(rows, CT * 16) * (cg * PARTS + part) + (size_t)(wv * (16 / NW) * PIECES + l) * 16;
  const auto finish = [&](f4 (&v)[STEPS][NW], int i) __attribute__((always_inline)) {
    f4 sum[STEPS];
    UNROLL for (int s = 0; s < STEPS; s++) {
      sum[s] = (v[s][0] + v[s][1]) + (v[s][2] + v[s][3]);
      if (i * 16 + wv * (16 / NW) + (s * 32 + l) / PIECES >= there) sum[s] = f4{};
    }
    const int pieces = min(16 / NW, rows - i * 16 - wv * (16 / NW)) * PIECES;
    if (MARKS) {
      char *const at = to + i * 16 * ROW;
      UNROLL for (int s = 0; s < STEPS; s++) if (s * 32 + l < pieces) *(gf4 *)(at + to_piece[s]) = sum[s];
      return;
    }
    char *at = to + (size_t)i * (16 * CT * 64);
    asm volatile("" : "+v"(at));
    UNROLL for (int s = 0; s < STEPS; s++) {
      if (s * 32 + 32 <= pieces) *(gf4 *)(at + s * 512) = sum[s];
      else if (s * 32 + l < pieces) *(gf4 *)(at + s * 512) = sum[s];
    }
    asm volatile("" : : "v"(at));
  };
  UNROLL for (int at = 0; at < AHEAD; at++) if (at < n) load(at);
  v4i raw[2][4][2];
  arrived(0);
  take(raw, 0);
  UNROLL for (int c = 0; c < CT; c++) {
    const int both = wk[c][0], swapped = (int)__builtin_amdgcn_permlanex16(both, both, 0x76543210, 0xfedcba98, true, true);
    wk[c][0] = h ? swapped : both, wk[c][1] = h ? both : swapped;
  }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  if (AHEAD < n) load(AHEAD);
  _Pragma("clang loop unroll(disable)") for (int i = 0; i < n; i++) {
    v16i a[2];
    int ak[2] = {};
    UNROLL for (int s = 0; s < 2; s++) UNROLL for (int k = 0; k < 4; k++) {
      v4i o;
      ak[s] |= to_fp8(raw[s][k][0], raw[s][k][1], o) << (8 * k);
      UNROLL for (int e = 0; e < 4; e++) a[s][k * 4 + e] = o[e];
    }
    f8 acc[CT];
    UNROLL for (int c = 0; c < CT; c++) {
      acc[c] = f8{};
      UNROLL for (int s = 0; s < 2; s++)
        acc[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[c][s], 0, a[s], 0, acc[c], 0, 0, wk[c][s], 0, 0, ak[s], 0, 0);
    }
    if (i) __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    UNROLL for (int c = 0; c < CT; c++) {
      f4 *at = (f4 *)&mine[SUMS + ((i & 1) * 16 + q) * SP + c * 4 + h * 2];
      at[0] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
      at[1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
    }
    if (i + 1 < n) arrived(i + 1);
    f4 v[STEPS][NW];
    read_sums(v, i ? i - 1 : 0);
    take(raw, i + 1 < n ? i + 1 : i);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (i) finish(v, i - 1);
    if (i + 1 + AHEAD < n) load(i + 1 + AHEAD);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
  }
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("" : : : "memory");
  f4 v[STEPS][NW];
  read_sums(v, n - 1);
  finish(v, n - 1);
  if (MARKS) return;
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  if (!t) tag_store(done + tag_at(cg, part), number);
}
template <int CT>
__device__ __forceinline__ void sum(const char *in, char *y, char *other, const unsigned *done, int rows, int each, int number) {
  constexpr int PIECES = CT * 4, N = CT * 16 * CGROUPS;
  const int t = threadIdx.x, quarter = blockIdx.x % 4, r0 = blockIdx.x / 4 * each, end = min(rows, r0 + each);
  if (t < 64) {
    Deadline wait;
    while (tag_load(done + tag_at(quarter * 8 + t % 8, t / 8)) != (unsigned)number) wait.check();
  }
  __syncthreads();
  if (other) for (int r = r0; r < end; r++) *(gi2 *)(other + (size_t)r * (N * 2) + (quarter * (N / 4) + t * 4) * 2) = v2i{-1, -1};
  const size_t size = region(rows, CT * 16);
  const char *const from = in + size * ((quarter * 8 + t / PIECES) * PARTS) + t % PIECES * 16;
  for (int r = r0; r < end; r += 4) {
    f4 v[4][PARTS];
    UNROLL for (int j = 0; j < 4; j++) if (r + j < end)
      UNROLL for (int p = 0; p < PARTS; p++)
        asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SE" : "=&v"(v[j][p]) : "v"(from + size * p + (size_t)(r + j) * (CT * 64)) : "memory");
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
    UNROLL for (int j = 0; j < 4; j++) if (r + j < end) {
      UNROLL for (int p = 0; p < PARTS; p++) asm volatile("" : "+v"(v[j][p]));
      const f4 s = ((v[j][0] + v[j][1]) + (v[j][2] + v[j][3])) + ((v[j][4] + v[j][5]) + (v[j][6] + v[j][7]));
      *(gi2 *)(y + (size_t)(r + j) * (N * 2) + (quarter * (N / 4) + t * 4) * 2) =
          v2i{(int)((unsigned)rnd(s[0]) | (unsigned)rnd(s[1]) << 16), (int)((unsigned)rnd(s[2]) | (unsigned)rnd(s[3]) << 16)};
    }
  }
}
template <int CT>
__device__ __forceinline__ void sum_marks(const char *in, char *y, char *other) {
  constexpr int PIECES = CT * 4, N = CT * 16 * CGROUPS;
  constexpr size_t PART = (size_t)MARK_ROWS * N * 4;
  const int t = threadIdx.x, quarter = blockIdx.x % 4, row = blockIdx.x / 4;
  const size_t at = ((size_t)row * N + quarter * (N / 4) + t * 4) * 2;
  if (other) *(gi2 *)(other + at) = v2i{-1, -1};
  const char *from = in + at * 2;
  f4 v[PARTS];
  Deadline wait;
  for (bool there = false; !there; wait.check()) {
    asm volatile("" : "+v"(from));
    UNROLL for (int p = 0; p < PARTS; p++)
      asm volatile("global_load_b128 %0, %1, off offset:%2 scope:SCOPE_SE" : "=&v"(v[p]) : "v"(from), "i"(p * PART) : "memory");
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
    there = true;
    UNROLL for (int p = 0; p < PARTS; p++) {
      asm volatile("" : "+v"(v[p]));
      UNROLL for (int i = 0; i < 4; i++) there &= __float_as_uint(v[p][i]) != ~0u;
    }
  }
  const f4 s = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
  *(gi2 *)(y + at) =
      v2i{(int)((unsigned)rnd(s[0]) | (unsigned)rnd(s[1]) << 16), (int)((unsigned)rnd(s[2]) | (unsigned)rnd(s[3]) << 16)};
}
__device__ __forceinline__ void group_barrier() {
  asm volatile("" : : : "memory");
  __builtin_amdgcn_s_barrier_signal(-1);
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("" : : : "memory");
}
typedef int v8i __attribute__((vector_size(32)));
template <int WIDE>
__device__ __forceinline__ void move_rows(const char *from, int to, int rows, int stride) {
  const unsigned long long a = (unsigned long long)from;
  const v4i where = {1, to, (int)a, (int)((unsigned)(a >> 32) | 2u << 30)};
  const v8i tile = {1 << 20 | (WIDE == 1024 ? 7 : 6) << 22 | 11 << 25, (int)0xffff0000, (int)0xffff7fff, 0x7fff | WIDE << 16, rows, stride, 0, 0};
  asm volatile("s_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(tile) : "memory");
}
// x @ w.T for up to TILES * 16 rows
template <int CT, int TILES, int K>
__device__ __forceinline__ void whole(const char *x, const char *xs, const char *w, const char *ws, char *y, char *other, const unsigned *tags, const int *real, int all_rows, int need, int columns, int groups, int each) {
  constexpr int HELD = TILES < 2 ? TILES : 2, ROWS = 16, WAVES = 8, KW = K / WAVES, STEPS = KW / 128, AHEAD = 2;
  constexpr int CODES = KW / 16, PITCH = CODES + 3, SP = CT * 4 + 2 - HELD, PIECES = CT * 4;
  constexpr int STORED = PIECES * ROWS * HELD;
  __shared__ v4i room[WAVES][HELD][ROWS][PITCH];
  __shared__ f4 sums[WAVES][HELD][ROWS][SP];
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), q = l & 15, h = l >> 4;
  const int set = blockIdx.x / groups, in_set = blockIdx.x - set * groups, group = eights_by_half(in_set);
  if (group * CT >= columns / 16) return;
  const int skip = set * each, rows = min(all_rows - skip, each), tiles = TILES == 1 ? 1 : (rows + ROWS - 1) / ROWS;
  x += (size_t)skip * K, xs += (size_t)skip * (K / 32), y += (size_t)skip * (columns * 2);
  if (other) other += (size_t)skip * (columns * 2);
  if (tags) tags += skip * 32;
  const auto stores = [&](int t) __attribute__((always_inline)) { return t / PIECES < rows && group * PIECES + t % PIECES < columns / 4; };
  const auto out = [&](int t) __attribute__((always_inline)) { return (size_t)(t / PIECES) * (columns * 2) + (group * PIECES + t % PIECES) * 8; };
  v16i b[CT][STEPS];
  int wk[CT][STEPS];
  UNROLL for (int c = 0; c < CT; c++) {
    const int ct = min(group * CT + c, columns / 16 - 1);
    const char *const from = w + ((size_t)ct * (K * 16) + wv * (KW * 16)) + (unsigned)(l * 16);
    const char *const scale = ws + ((size_t)(ct / 2) * K + wv * KW + ct % 2 * 64) + (unsigned)(q * 4 + h * 128);
    UNROLL for (int s = 0; s < STEPS; s += 2) wk[c][s] = *(const gi *)(scale + s * 128);
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int r = 0; r < 4; r++) {
      const v4i v = *(const gi4 *)(from + s * 2048 + r * 512);
      UNROLL for (int i = 0; i < 4; i++) b[c][s][r * 4 + i] = v[i];
    }
  }
  UNROLL for (int c = 0; c < CT; c++) UNROLL for (int s = 0; s < STEPS; s += 2) {
    const int both = wk[c][s], swapped = (int)__builtin_amdgcn_permlanex16(both, both, 0x76543210, 0xfedcba98, true, true);
    wk[c][s] = h ? swapped : both, wk[c][s + 1] = h ? both : swapped;
  }
  const int there = real ? __builtin_amdgcn_readfirstlane(max(min(rows, *real - skip), 0)) : rows;
  UNROLL for (int i = 0; i < PIECES * ROWS * TILES; i += WAVES * 32) if (other && stores(t + i)) *(gi2 *)(other + out(t + i)) = v2i{-1, -1};
  if (tags) {
    if (t < there) {
      Deadline wait;
      while (tag_load(tags + t * 32) != (unsigned)need) wait.check();
    }
    __syncthreads();
  }
  const auto load = [&](int tile) __attribute__((always_inline)) {
    const int first = tile * ROWS, m = min(ROWS, there - first);
    if (m <= 0) return;
    li4 *const to = (li4 *)&room[wv][tile % HELD][0][0];
    if (q < m && h * 16 < KW / 32) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(xs + (size_t)(first + q) * (K / 32) + wv * (KW / 32) + h * 16), to + q * PITCH + CODES + h, 0, BULK);
    move_rows<KW>(x + (size_t)first * K + wv * KW, (int)(__UINTPTR_TYPE__)to, m, K);
  };
  UNROLL for (int tile = 0; tile < HELD; tile++) load(tile);
  _Pragma("clang loop unroll(disable)") for (int tile = 0; tile < tiles; tile++) {
    if ((tile + 1) * ROWS < there) asm volatile("s_wait_tensorcnt 0x1\n\ts_wait_asynccnt 0x1" : : : "memory");
    else asm volatile("s_wait_tensorcnt 0x0\n\ts_wait_asynccnt 0x0" : : : "memory");
    const li4 *const mine = (const li4 *)&room[wv][tile % HELD][q][0];
    v16i a[AHEAD];
    int ak[AHEAD];
    const auto take = [&](int s) __attribute__((always_inline)) {
      UNROLL for (int i = 0; i < 4; i++) {
        const v4i v = mine[s * 8 + i * 2 + h];
        UNROLL for (int e = 0; e < 4; e++) a[s % AHEAD][i * 4 + e] = v[e];
      }
      ak[s % AHEAD] = ((const __attribute__((address_space(3))) int *)(mine + CODES))[s];
    };
    UNROLL for (int s = 0; s < AHEAD; s++) take(s);
    f8 acc[CT] = {};
    UNROLL for (int s = 0; s < STEPS; s++) {
      UNROLL for (int c = 0; c < CT; c++)
        acc[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[c][s], 0, a[s % AHEAD], 0, acc[c], 0, 0, wk[c][s], 0, 0, ak[s % AHEAD], 0, 0);
      if (s + AHEAD < STEPS) take(s + AHEAD);
    }
    if (TILES > HELD) {
      asm volatile("s_wait_dscnt 0x0" : : : "memory");
      if (tile + HELD < tiles) load(tile + HELD);
      if (tile >= HELD && tile % HELD == 0) group_barrier();
    }
    UNROLL for (int c = 0; c < CT; c++) {
      f4 *const at = &sums[wv][tile % HELD][q][c * 4 + h * 2];
      at[0] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
      at[1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
    }
    if (tile + 1 < tiles && tile % HELD + 1 < HELD) continue;
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    group_barrier();
    const int first = tile / HELD * HELD * ROWS;
    UNROLL for (int i = 0; i < STORED; i += WAVES * 32) {
      if (i + WAVES * 32 > STORED && t >= STORED - i) break;
      int at = t + i;
      asm volatile("" : "+v"(at));
      const int row = at / PIECES;
      if (!stores(first * PIECES + at)) continue;
      f4 v[WAVES];
      UNROLL for (int i = 0; i < WAVES; i++) v[i] = *(const f4 *)&sums[i][row / ROWS][row % ROWS][at % PIECES];
      const f4 all = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7])), s = first + row < there ? all : f4{};
      *(gi2 *)(y + out(first * PIECES + at)) = v2i{(int)((unsigned)rnd(s[0]) | (unsigned)rnd(s[1]) << 16), (int)((unsigned)rnd(s[2]) | (unsigned)rnd(s[3]) << 16)};
    }
  }
}
#define WHOLE(NAME, CT, TILES, K, REGISTERS, NEXT)                                                                                      \
  extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(REGISTERS), amdgpu_waves_per_eu(1, 2)))          \
  void dense_##NAME##_##CT##_##TILES(const char *x, const char *xs, const char *w, const char *ws, char *y, char *other, const unsigned *tags, const int *real, int rows, int need, int columns, int groups, int each) { \
    PREFETCH_CODE(NEXT);                                                                                                       \
    whole<CT, TILES, K>(x, xs, w, ws, y, other, tags, real, rows, need, columns, groups, each);                                   \
  }
WHOLE(whole, 2, 1, 8192, 336, dense_whole_3_1)
WHOLE(whole, 3, 1, 8192, 512, dense_whole_3_2)
WHOLE(whole, 3, 2, 8192, 512, dense_whole_3_8)
WHOLE(whole, 3, 8, 8192, 512, dense_unpool_5_1)
WHOLE(unpool, 5, 1, 4096, 512, dense_unpool_5_2)
WHOLE(unpool, 5, 2, 4096, 512, dense_unpool_5_8)
WHOLE(unpool, 5, 8, 4096, 512, dense_parts_9)
#define KERNELS(CT, SUM, NEXT)                                                                                                 \
  extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))                \
  void dense_parts_##CT(const char *x, const char *w, const char *ws, char *out, const unsigned *gate, const int *real, unsigned *done, int rows, int need, int number) { \
    PREFETCH_CODE(SUM);                                                                                                        \
    parts<CT, false>(x, w, ws, out, nullptr, gate, real, done, rows, need, number);                                                                  \
  }                                                                                                                            \
  extern "C" __global__ __launch_bounds__(CT * 32)                                                                             \
  void SUM(const char *in, char *y, char *other, const unsigned *done, int rows, int each, int number) {                                    \
    PREFETCH_CODE(dense_marks_##CT);                                                                                                       \
    sum<CT>(in, y, other, done, rows, each, number);                                                                                  \
  }                                                                                                                              \
  extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))                \
  void dense_marks_##CT(const char *x, const char *w, const char *ws, char *out, char *other, const unsigned *gate, const int *real, int rows, int need) { \
    PREFETCH_CODE(dense_sum_marks_##CT);                                                                                       \
    parts<CT, true>(x, w, ws, out, other, gate, real, nullptr, rows, need, 0);                                                       \
  }                                                                                                                            \
  extern "C" __global__ __launch_bounds__(CT * 32) void dense_sum_marks_##CT(const char *in, char *y, char *other) {                        \
    PREFETCH_CODE(NEXT);                                                                                                       \
    sum_marks<CT>(in, y, other);                                                                                                      \
  }
KERNELS(9, dense_sum_9, dense_parts_8)
KERNELS(8, dense_sum_8, code_end)
CODE_END
"""
)


def load(
    source: str, name: str, device: int, flags: tuple[str, ...] = ()
) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(source, 0, flags)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    return load(_SOURCE, name, device)


def _launch(
    name, layout, args, groups: int, threads: int, device, any_order: bool, of=None
) -> None:
    data = struct.pack(layout, *args)
    buf = ctypes.create_string_buffer(data, len(data))
    size = ctypes.c_size_t(len(data))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    fn = (of or _function)(name, device.index)
    grid = (groups * threads, 1, 1, threads, 1, 1)
    rc = _hip().hipExtModuleLaunchKernel(
        fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(any_order)
    )
    _check(rc, name)


class _Tags:

    def __init__(self, device: torch.device) -> None:
        self.tags = tag_set(device, 4 * PARTS * 64)
        self.number = 0

    def next(self) -> int:
        self.number = self.number % 0x7FFFFFFF + 1
        return self.number

    @staticmethod
    @functools.cache
    def of(device: torch.device, columns: int) -> "_Tags":
        return _Tags(device)


class _Turns:

    def __init__(self, device: torch.device, shape: tuple[int, ...], dtype) -> None:
        self.pair = torch.empty(2, *shape, dtype=dtype, device=device)
        self.turn = 0
        self.new_step()

    def new_step(self) -> None:
        fill(rows_to_mark(self.pair), -1)
        self.turn = 0

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        turn, self.turn = self.turn, 1 - self.turn
        return self.pair[turn], self.pair[1 - turn]


@functools.cache
def _parts_of(device: torch.device, columns: int) -> _Turns:
    return _Turns(device, (PARTS, PARTS_ROWS, columns), torch.float32)


@functools.cache
def _sums_of(device: torch.device, columns: int) -> _Turns:
    return _Turns(device, (OWN_ROWS, columns), torch.bfloat16)


@functools.cache
def _few_of(device: torch.device, columns: int) -> Turns:
    return Turns(device, columns * 2)


def output(rows: int, columns: int, device, marks: bool):
    if marks:
        assert rows <= OWN_ROWS
        if starts_early():
            pair = _few_of(device, columns).next()
            return tuple(t.view(torch.bfloat16).view(rows, columns) for t in pair)
        return tuple(t[:rows] for t in _sums_of(device, columns).next())
    return torch.empty(rows, columns, dtype=torch.bfloat16, device=device), None


def product(codes, scales, x: Rows, real=None, keep=None, marks=False) -> Rows:
    rows, columns, device = x.x.shape[0], codes.shape[0], codes.device
    y, other = output(rows, columns, device, marks)
    result = Rows(y, marks=marks)
    blocks = columns // (16 * COLUMN_GROUPS)
    if rows <= PARTS_ROWS:
        args = tuple(_address(t) for t in (parts(codes, scales, x, real), y, other))
        _launch(f"dense_sum_marks_{blocks}", "<3Q", args, rows * 4, blocks * 32, device, True)
        return result
    region = (rows * blocks * 64 + 255) // 256 * 64
    size = COLUMN_GROUPS * PARTS * region
    summed = torch.empty(size, dtype=torch.float32, device=device)
    if keep is not None:
        keep(summed)
    tags = _Tags.of(device, columns)
    done, number = tags.tags.data_ptr(), tags.next()
    pointers = [_address(t) for t in (x.x, codes, scales, summed, x.tags, real)]
    args = *pointers, done, rows, x.number, number
    groups, beside = COLUMN_GROUPS * PARTS, x.tags is not None
    _launch(f"dense_parts_{blocks}", "<7Q3i4x", args, groups, 128, device, beside)
    each = -(-rows // 64)
    args = summed.data_ptr(), y.data_ptr(), _address(other), done, rows, each, number
    groups = -(-rows // each) * 4
    _launch(f"dense_sum_{blocks}", "<4Q3i4x", args, groups, blocks * 32, device, True)
    return result


def whole(
    codes, scales, x: Rows, real=None, marks=False, sets=None, blocks=None, into: _Turns | None = None
) -> Rows:
    rows, columns, device = x.x.shape[0], codes.shape[0], codes.device
    if into is None:
        y, other = output(rows, columns, device, marks)
    else:
        y, other = (t[:rows] for t in into.next())
    sets = sets or (1 if rows <= 32 else 2)
    each = -(-rows // (8 * sets)) * 8
    tiles = 1 if each <= 16 else 2 if each <= 32 else 8
    blocks = blocks or (2 if tiles == 1 and columns == POOLED else 3)
    groups = -(-columns // (256 * blocks)) * 16
    first = x.codes.data_ptr()
    pointers = [_address(t) for t in (codes, scales, y, other, x.tags, real)]
    args = first, first + rows * INPUTS, *pointers, rows, x.number, columns, groups, each
    kernel, beside = f"dense_whole_{blocks}_{tiles}", x.tags is not None
    _launch(kernel, "<8Q5i4x", args, groups * sets, 256, device, beside)
    return Rows(y, marks=marks)


def unpool(codes, scales, x: Rows, y: torch.Tensor, sets: int = 2) -> None:
    columns, inputs = codes.shape
    rows, rest = divmod(x.codes.numel(), inputs + inputs // 32)
    assert not rest and rows <= 128 and (columns, inputs) == (8192, 4096)
    each = -(-rows // (8 * sets)) * 8
    tiles, groups = 1 if each <= 16 else 2 if each <= 32 else 8, -(-columns // (256 * 5)) * 16
    first = x.codes.data_ptr()
    pointers = [_address(t) for t in (codes, scales, y, None, x.tags, None)]
    args = first, first + rows * inputs, *pointers, rows, x.number, columns, groups, each
    beside = x.tags is not None
    _launch(f"dense_unpool_5_{tiles}", "<8Q5i4x", args, groups * sets, 256, codes.device, beside)


def parts(codes, scales, x: Rows, real=None) -> torch.Tensor:
    rows, columns, device = x.x.shape[0], codes.shape[0], codes.device
    assert rows <= PARTS_ROWS
    out, other = _parts_of(device, columns).next()
    pointers = [_address(t) for t in (x.x, codes, scales, out, other, x.tags, real)]
    name = f"dense_marks_{columns // (16 * COLUMN_GROUPS)}"
    args = *pointers, rows, x.number
    groups, beside = COLUMN_GROUPS * PARTS, x.tags is not None
    _launch(name, "<7Q2i", args, groups, 128, device, beside)
    return out


def _address(t: torch.Tensor | None) -> int:
    if t is None:
        return 0
    if t.is_meta:
        raise RuntimeError("Muse: a kernel asks for rows in BF16 that exist in MXFP8 only")
    return t.data_ptr()


class Dense:
    """`qkv_proj` (this rank's 4,608 columns) and `pooler` (4,096) of the decode form."""

    def __init__(self, stages: Stages, device: torch.device) -> None:
        from . import dense_wide_gfx1250 as wide

        self.stages = stages
        self.wide = wide.Wide(device) if wide.enabled(device) else None
        self.parts, self.sums, self.few = (
            [of(device, columns) for columns in COLUMNS] for of in (_parts_of, _sums_of, _few_of)
        )
        self.laid, self.uses = None, 0
        from . import dense_arrival_gfx1250 as arrival

        self.arrival = arrival.prepare(device)
        if os.environ.get("VLLM_MUSE_DENSE_MARKS") != "0":
            self.laid = torch.empty(2, LAID_ROWS, QKVG, dtype=torch.bfloat16, device=device)
            window_functions(device.index)
        for form in ("2_1", "3_1", "3_2", "3_8"):
            _function(f"dense_whole_{form}", device.index)
        for columns in COLUMNS:
            _Tags.of(device, columns)
            for name in ("parts", "sum", "marks", "sum_marks"):
                blocks = columns // (16 * COLUMN_GROUPS)
                _function(f"dense_{name}_{blocks}", device.index)

    def refusal(self, linear, rows: int) -> str | None:
        w, scales = linear.weight, getattr(linear, "packed_weight_scale", None)
        if scales is None or w.dtype != torch.float8_e4m3fn:
            return f"weights {w.dtype}, not MXFP8"
        if w.shape[0] not in COLUMNS or w.shape[1] != INPUTS or not w.is_contiguous():
            return f"weights {tuple(w.shape)}"
        if scales.shape != (w.shape[0], INPUTS // 32) or not scales.is_contiguous():
            return f"scales {tuple(scales.shape)}"
        return None if rows <= MAX_ROWS else "many rows"

    def new_step(self) -> None:
        for turns in (*self.parts, *self.few, *(() if starts_early() else self.sums)):
            turns.new_step()
        if self.wide is not None:
            self.wide.new_step()
        self.uses = 0

    def by_words(self, rows: int) -> bool:
        arrival = self.arrival if self.wide or rows <= OWN_ROWS else None
        return arrival is not None and arrival.serves(rows, QKVG)

    def __call__(self, linear, x: Rows, reader) -> Rows:
        assert x.parts == 1 and x.x.is_contiguous()
        assert x.codes is not None or not x.x.is_meta, "rows in neither form"
        rows, columns = x.x.shape[0], linear.weight.shape[0]
        weights = linear.weight.data, linear.packed_weight_scale
        stages, marks = self.stages, reader is not None
        by_words = x.own_words and (marks or x.tags is None)
        if by_words and columns == QKVG and self.by_words(rows):
            if rows <= OWN_ROWS:
                pair = output(rows, columns, x.codes.device, True)
            else:
                *pair, _ = self.wide.turn(rows)
            return self.arrival(*weights, x, stages.real, pair)._replace(marks=marks)
        assert x.tags is not None or not x.own_words, "rows from other ranks need tags"
        if x.codes is not None and rows <= WHOLE_ROWS:
            return whole(*weights, x, stages.real, marks)
        if self.wide and x.codes is not None and columns == QKVG and rows > OWN_ROWS:
            return self.wide(*weights, x, stages.real, marks)
        if x.codes is not None or rows > OWN_ROWS:
            if x.codes is None:
                codes, scales = mxfp8_e4m3_quantize(x.x)
            else:
                codes, scales = x.codes.view(-1).split([rows * INPUTS, rows * INPUTS // 32])
            codes = codes.view(rows, INPUTS).view(torch.float8_e4m3fn)
            scales = scales.view(rows, INPUTS // 32).view(torch.float8_e8m0fnu)
            if self.laid is None or not marks or columns != QKVG or rows > LAID_ROWS:
                return Rows(gemm_gfx1250(linear, codes, scales, stages.keep))
            logger.info_once("Muse dense: marks behind AITER's GEMM, QKV to %d rows", LAID_ROWS)
            pair, turn = self.laid[:, :rows], self.uses % 2
            if not self.uses:
                self.filled = rows
                pair.view(torch.int32).fill_(-1)
            assert rows == self.filled, "the marks are laid for one row count a step"
            self.uses += 1
            gemm_gfx1250(linear, codes, scales, stages.keep, pair[turn])
            lay_ones(pair[1 - turn])
            return Rows(pair[turn], marks=True)
        return product(*weights, x, stages.real, stages.keep, marks)


def prepare(model, stages: Stages) -> Dense | None:
    layer = model.layers[0]
    linears = layer.self_attn.qkv_proj, getattr(layer.feed_forward, "pooler", None)
    if any(l is None or l.weight.dtype != torch.float8_e4m3fn for l in linears):
        return None
    return Dense(stages, linears[0].weight.device)
