# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared expert with MXFP8 weights (blocks of 32): y = relu(x @ up.T)^2 @ down.T for every
step size. Weights as AITER's MXFP8 GEMM reads them."""

import ctypes
import functools
import os
import struct

import torch

from vllm.logger import init_logger
from vllm.model_executor.utils import refill_derived
from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.triton_utils.prepared_launch import FlyDSLLaunch, current_raw_stream

from . import row_tiles_gfx1250
from .boundary_gfx1250 import DEADLINE, _check, _hip, compile_hip

logger = init_logger(__name__)

HIDDEN, INTERMEDIATE = 8192, 2048
PACKED = INTERMEDIATE + 256
SMALL_ROWS = 32
MAX_ROWS_BESIDE = row_tiles_gfx1250.MAX_ROWS

QUANTIZE = r"""
typedef __bf16 vb8 __attribute__((vector_size(16)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ u16x2 pmax(u16x2 a, u16x2 b) { return __builtin_elementwise_max(a, b); }
__device__ __forceinline__ int to_fp8(const v4i a, const v4i b, v4i &out) {
  const auto top = [](const v4i q) __attribute__((always_inline)) {
    return pmax(pmax(__builtin_bit_cast(u16x2, q[0] & 0x7fff7fff), __builtin_bit_cast(u16x2, q[1] & 0x7fff7fff)),
                pmax(__builtin_bit_cast(u16x2, q[2] & 0x7fff7fff), __builtin_bit_cast(u16x2, q[3] & 0x7fff7fff)));
  };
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
"""

_SOURCE = (
    "#include <hip/hip_runtime.h>\n"
    + CODE_FETCH
    + DEADLINE
    + r"""
typedef int v2i __attribute__((vector_size(8)));
typedef int v4i __attribute__((vector_size(16)));
typedef int v16i __attribute__((vector_size(64)));
typedef float f4 __attribute__((vector_size(16)));
typedef float f8 __attribute__((vector_size(32)));
typedef __attribute__((address_space(1))) v4i gi4;
typedef __attribute__((address_space(3))) v4i li4;
typedef __attribute__((address_space(1))) v2i gi2;
typedef __attribute__((address_space(3))) v2i li2;
typedef v4i i4;
#define UNROLL _Pragma("unroll")
__device__ __forceinline__ unsigned tag_load(const unsigned *p) {
  unsigned v;
  asm volatile("global_load_b32 %0, %1, off scope:SCOPE_DEV\n\ts_wait_loadcnt 0x0" : "=v"(v) : "v"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned short rnd(float f) {
  const unsigned b = __float_as_uint(f);
  return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ void sign(unsigned *tag, int number) {
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  if (!threadIdx.x) asm volatile("global_store_b32 %0, %1, off scope:SCOPE_DEV" : : "v"(tag), "v"(number) : "memory");
}
struct Early {
  const unsigned *at = nullptr;
  unsigned seen = 1;
  __device__ __forceinline__ Early(const unsigned *tags, int count) {
    if (tags && threadIdx.x < count) at = tags + threadIdx.x * 64, seen = __scoped_atomic_load_n(at, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
  __device__ __forceinline__ void all() {
    for (Deadline wait; __builtin_amdgcn_ballot_w32(seen != 1u);) {
      wait.check();
      if (seen != 1u) seen = tag_load(at);
    }
    asm volatile("" : : : "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" : : : "memory");
  }
};
struct Tags { const unsigned *gate; const int *real; int need; };
__device__ __forceinline__ int scale_of(float amax) {
  const unsigned r = __float_as_uint(amax) + 0x200000u;
  return r >= 0x7f800000u ? 254 : max((int)(r >> 23 & 0xff) - 8, 0);
}
__device__ __forceinline__ float two_to(int s) { return __uint_as_float((unsigned)max(s, 1) << 23); }
constexpr int H = 8192, I = 2048;
constexpr int SCALES = 256, CODE_TAG = 64;
"""
    + QUANTIZE
    + r"""
// relu(x @ w.T) squared for K = 8192
extern "C" __global__ __launch_bounds__(1024) __attribute__((amdgpu_num_vgpr(128))) void up_fp8(const char *x, const char *w, char *y, int rows, int cols, int ldy, Tags tags, const char *ws, const char *hold) {
  PREFETCH_CODE(up_fp8_wide);
  constexpr int NT = 1024, NW = NT / 32, K = H, PK = K / 8, RP = PK + 1;
  __shared__ i4 room[16 * RP];
  __shared__ float part[NW][8][32];
  const int t = threadIdx.x, wv = __builtin_amdgcn_readfirstlane(t / 32), l = t % 32, q = l % 16, h = l / 16;
  const int groups = cols / 16, r0 = blockIdx.x / groups * 16;
  static_assert(I / 16 % 64 == 0);
  const int nth = blockIdx.x % groups, g = nth / 64 * 64 + nth % 8 * 8 + nth / 8 % 8;
  const int mine = rows - r0 < 16 ? rows - r0 : 16;
  if (hold) {
    if (!t) {
      Deadline wait;
      const int row = blockIdx.x % rows;
      const unsigned *part = (const unsigned *)(hold + (size_t)row * 131072 + blockIdx.x * 37 % 128 * 128);
      while (tag_load(part) == ~0u && tag_load(tags.gate + row * 32) != (unsigned)tags.need) {
        __builtin_amdgcn_s_sleep(2);
        wait.check();
      }
    }
    __syncthreads();
  }
  UNROLL
  for (int c = 0; c < 8; c++) {
    const int at = wv * 4096 + c * 512 + l * 16;
    __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(w + (size_t)g * 131072 + at), (li4 *)((int)(__attribute__((address_space(3))) char *)room + at), 0, 1);
  }
  int kb[2];
  UNROLL
  for (int s = 0; s < 2; s++) kb[s] = ((const int *)(ws + (size_t)(g / 2) * 8192 + (wv * 2 + s) * 128))[l];
  __builtin_amdgcn_s_wait_asynccnt(0);
  v16i b[2];
  UNROLL
  for (int c = 0; c < 8; c++) {
    const i4 v = *(li4 *)((int)(__attribute__((address_space(3))) char *)room + wv * 4096 + c * 512 + l * 16);
  UNROLL
    for (int i = 0; i < 4; i++) b[c / 4][c % 4 * 4 + i] = v[i];
  }
  __syncthreads();
  if (tags.gate) {
    if (t < mine && !(tags.real && r0 + t >= *tags.real)) {
      Deadline wait;
      while (tag_load(tags.gate + (r0 + t) * 32) != (unsigned)tags.need) wait.check();
    }
    __syncthreads();
  }
  for (int i = t; i < mine * PK; i += NT) {
    gi4 *from = (gi4 *)(x + (size_t)r0 * K * 2 + (size_t)i * 16);
    li4 *to = (li4 *)&room[i / PK * RP + i % PK];
    if (tags.gate) __builtin_amdgcn_global_load_async_to_lds_b128(from, to, 0, 16);
    else __builtin_amdgcn_global_load_async_to_lds_b128(from, to, 0, 0);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  __syncthreads();
  v16i a[2];
  int ka[2] = {};
  const int row = q < mine ? q : mine - 1;
  v4i in[8][2];
  UNROLL
  for (int s = 0; s < 8; s++) {
    const li4 *p = (const li4 *)&room[row * RP + wv * 32 + s * 4 + h * 2];
    in[s][0] = p[0], in[s][1] = p[1];
  }
  UNROLL
  for (int s = 0; s < 8; s++) {
    v4i o;
    ka[s / 4] |= to_fp8(in[s][0], in[s][1], o) << (8 * (s & 3));
  UNROLL
    for (int i = 0; i < 4; i++) a[s / 4][s % 4 * 4 + i] = o[i];
  }
  f8 c = {};
  if (g & 1) {
  UNROLL
    for (int s = 0; s < 2; s++) c = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, a[s], 0, b[s], 0, c, 0, 0, ka[s], 1, 0, kb[s], 0, 0);
  } else {
  UNROLL
    for (int s = 0; s < 2; s++) c = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, a[s], 0, b[s], 0, c, 0, 0, ka[s], 0, 0, kb[s], 0, 0);
  }
  asm volatile("" : : "v"(c));
  UNROLL
  for (int v = 0; v < 8; v++) part[wv][v][l] = c[v];
  __syncthreads();
  if (wv < 8) {
    const int r = h * 8 + wv;
    if (r < mine) {
      float s[NW];
  UNROLL
      for (int i = 0; i < NW; i++) s[i] = part[i][wv][l];
  UNROLL
      for (int n = NW / 2; n; n >>= 1)
  UNROLL
        for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
      const float o = s[0] > 0 ? s[0] : 0;
      ((unsigned short *)y)[(size_t)(r0 + r) * ldy + g * 16 + q] = rnd(o * o);
    }
  }
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_num_vgpr(256))) void up_fp8_wide(const char *x, const char *w, char *y, int rows, int cols, int ldy, Tags tags, const char *ws) {
  PREFETCH_CODE(down_fp8);
  constexpr int NT = 512, NW = NT / 32, K = H, PK = K / 8, RP = PK + 1, CT = 2, ST = K / NW / 128;
  __shared__ i4 room[16 * RP];
  __shared__ float part[CT][NW][8][32];
  const int t = threadIdx.x, wv = __builtin_amdgcn_readfirstlane(t / 32), l = t % 32, q = l % 16, h = l / 16;
  const int groups = cols / (16 * CT), r0 = blockIdx.x / groups * 16;
  static_assert(I / (16 * CT) == 64 && CT * 131072 <= sizeof(room));
  const int nth = blockIdx.x % groups, g = nth % 8 * 8 + nth / 8;
  const int mine = rows - r0 < 16 ? rows - r0 : 16;
  const int base = (int)(__attribute__((address_space(3))) char *)room;
  UNROLL for (int j = 0; j < CT; j++) UNROLL for (int c = 0; c < 4 * ST; c++) {
    const int at = j * 131072 + wv * (ST * 2048) + c * 512 + l * 16;
    __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(w + (size_t)g * (CT * 131072) + at), (li4 *)(base + at), 0, 1);
  }
  int kb[ST];
  UNROLL for (int s = 0; s < ST; s++) kb[s] = ((const int *)(ws + (size_t)g * 8192 + (wv * ST + s) * 128))[l];
  __builtin_amdgcn_s_wait_asynccnt(0);
  v16i b[CT][ST];
  UNROLL for (int j = 0; j < CT; j++) UNROLL for (int c = 0; c < 4 * ST; c++) {
    const i4 v = *(li4 *)(base + j * 131072 + wv * (ST * 2048) + c * 512 + l * 16);
    UNROLL for (int i = 0; i < 4; i++) b[j][c / 4][c % 4 * 4 + i] = v[i];
  }
  __syncthreads();
  if (tags.gate) {
    if (t < mine && !(tags.real && r0 + t >= *tags.real)) {
      Deadline wait;
      while (tag_load(tags.gate + (r0 + t) * 32) != (unsigned)tags.need) wait.check();
    }
    __syncthreads();
  }
  for (int i = t; i < mine * PK; i += NT) {
    gi4 *from = (gi4 *)(x + (size_t)r0 * K * 2 + (size_t)i * 16);
    li4 *to = (li4 *)&room[i / PK * RP + i % PK];
    if (tags.gate) __builtin_amdgcn_global_load_async_to_lds_b128(from, to, 0, 16);
    else __builtin_amdgcn_global_load_async_to_lds_b128(from, to, 0, 0);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  __syncthreads();
  v16i a[ST];
  int ka[ST] = {};
  const int row = q < mine ? q : mine - 1;
  v4i in[4 * ST][2];
  UNROLL for (int s = 0; s < 4 * ST; s++) {
    const li4 *p = (const li4 *)&room[row * RP + (wv * ST * 4 + s) * 4 + h * 2];
    in[s][0] = p[0], in[s][1] = p[1];
  }
  UNROLL for (int s = 0; s < 4 * ST; s++) {
    v4i o;
    ka[s / 4] |= to_fp8(in[s][0], in[s][1], o) << (8 * (s & 3));
    UNROLL for (int i = 0; i < 4; i++) a[s / 4][s % 4 * 4 + i] = o[i];
  }
  f8 c[CT] = {};
  UNROLL for (int s = 0; s < ST; s++) {
    c[0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, a[s], 0, b[0][s], 0, c[0], 0, 0, ka[s], 0, 0, kb[s], 0, 0);
    c[1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, a[s], 0, b[1][s], 0, c[1], 0, 0, ka[s], 1, 0, kb[s], 0, 0);
  }
  UNROLL for (int j = 0; j < CT; j++) asm volatile("" : : "v"(c[j]));
  UNROLL for (int j = 0; j < CT; j++) UNROLL for (int v = 0; v < 8; v++) part[j][wv][v][l] = c[j][v];
  __syncthreads();
  if (wv < 8) {
    const int r = h * 8 + wv;
    if (r < mine) UNROLL for (int j = 0; j < CT; j++) {
      float s[NW];
      UNROLL for (int i = 0; i < NW; i++) s[i] = part[j][i][wv][l];
      UNROLL for (int n = NW / 2; n; n >>= 1) UNROLL for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
      const float o = s[0] > 0 ? s[0] : 0;
      ((unsigned short *)y)[(size_t)(r0 + r) * ldy + (g * CT + j) * 16 + q] = rnd(o * o);
    }
  }
}

typedef __bf16 b2 __attribute__((ext_vector_type(2)));
typedef short s2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ u16x2 pair_of(int pair) { return __builtin_bit_cast(u16x2, pair); }
__device__ __forceinline__ int relu2(int pair) {
  const b2 v = __builtin_bit_cast(b2, __builtin_elementwise_max(__builtin_bit_cast(s2, pair), s2{0, 0}));
  return __builtin_bit_cast(int, v * v);
}
__device__ __forceinline__ v4i relu2(const v4i a) { return v4i{relu2(a[0]), relu2(a[1]), relu2(a[2]), relu2(a[3])}; }
__device__ __forceinline__ int row_operand(const v4i (&raw)[4][2], v16i &out) {
  int scales = 0;
  UNROLL for (int k = 0; k < 4; k++) {
    v4i o;
    scales |= to_fp8(raw[k][0], raw[k][1], o) << (8 * k);
    UNROLL for (int i = 0; i < 4; i++) out[k * 4 + i] = o[i];
  }
  return scales;
}
enum Input { ROWS_BF16, ROWS_CODES };
template <Input IN, int KALL, class Store>
__device__ __forceinline__ void tiles(const char *x, const char *xs, const char *w, const char *ws, int g, int rows, const unsigned *gate, int need, Store store, int tags = 0) {
  constexpr int NW = 8, CT = 4, KS = I / NW, PITCH = 33, AHEAD = 3, COUNT = 16, RC = IN == ROWS_CODES ? 9 : COUNT, TILE = 16 * PITCH,
                WT = 2, SP = CT * 4 + 1, SUMS = AHEAD * TILE, ALL = SUMS + 2 * 16 * SP;
  __shared__ i4 room[NW * ALL];
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), q = l & 15, h = l >> 4;
  const int n = (rows + 15) / 16;
  i4 *const mine = room + wv * ALL;
  Early early(tags ? gate : nullptr, tags);
  const auto load = [&](int at) __attribute__((always_inline)) {
    if (tags && at == WT) early.all();
    else if (gate && at == WT) {
      Deadline wait;
      _Pragma("clang loop unroll(disable)") for (int row = t; row < rows; row += NW * 32)
        while (tag_load(gate + row * CODE_TAG) != (unsigned)need) wait.check();
      __syncthreads();
    }
    if (IN == ROWS_CODES && at >= WT) {
      i4 *const to = &mine[at % AHEAD * TILE];
      UNROLL for (int r = 0; r < 8; r++) {
        const int row = min((at - WT) * 16 + r * 2 + h, rows - 1);
        __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(x + (size_t)row * KALL + wv * KS + q * 16), (li4 *)&to[r * PITCH + l], 0, 8);
      }
      const int row = min((at - WT) * 16 + q, rows - 1);
      __builtin_amdgcn_global_load_async_to_lds_b64((gi2 *)(xs + (size_t)row * SCALES + wv * 8), (li2 *)&((v2i *)&to[8 * PITCH])[l], 0, 8);
      return;
    }
    UNROLL for (int r = 0; r < COUNT; r++) {
      const int first = (at - WT) * 16 + r, row = first < rows ? first : rows - 1;
      const char *from = at < WT ? w + ((size_t)g * CT + at * 2 + r / 8) * (KALL * 16) + wv * (KS * 16) + r % 8 * 512
                                 : x + (size_t)row * (KALL * 2) + wv * (KS * 2);
      __builtin_amdgcn_global_load_async_to_lds_b128(
          (gi4 *)(from + l * 16), (li4 *)&mine[at % AHEAD * TILE + r * PITCH + l], 0, 8);
    }
  };
  const auto arrived = [&](int at) __attribute__((always_inline)) {
    static_assert(AHEAD == 3 && WT == 2);
    const int behind = WT + n - 1 - at;
    if (!at) __builtin_amdgcn_s_wait_asynccnt(COUNT + RC);
    else if (behind >= 2) __builtin_amdgcn_s_wait_asynccnt(2 * RC);
    else if (behind == 1) __builtin_amdgcn_s_wait_asynccnt(RC);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
  };
  int wk[2][2];
  UNROLL for (int c = 0; c < 2; c++) UNROLL for (int s = 0; s < 2; s++)
    wk[c][s] = *(const int *)(ws + ((size_t)g * 2 + c) * KALL + (wv * 2 + s) * 128 + l * 4);
  UNROLL for (int at = 0; at < AHEAD; at++) load(at);
  v16i b[CT][2];
  UNROLL for (int at = 0; at < WT; at++) {
    arrived(at);
    UNROLL for (int r = 0; r < COUNT; r++) {
      const v4i v = *(const li4 *)&mine[at * TILE + r * PITCH + l];
      UNROLL for (int i = 0; i < 4; i++) b[at * 2 + r / 8][r % 8 / 4][r % 4 * 4 + i] = v[i];
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (at + AHEAD < WT + n) load(at + AHEAD);
  }
  const auto take = [&](v4i (&raw)[2][4][2], int at) __attribute__((always_inline)) {
    const i4 *const tile = mine + at % AHEAD * TILE;
    if (IN == ROWS_CODES) {
      UNROLL for (int s = 0; s < 2; s++) UNROLL for (int k = 0; k < 4; k++)
        raw[s][k][0] = *(const li4 *)&tile[(q >> 1) * PITCH + (q & 1) * 16 + (s * 4 + k) * 2 + h];
      const v2i sc = *(const li2 *)&((const v2i *)&tile[8 * PITCH])[l];
      raw[0][0][1][0] = sc[0], raw[1][0][1][0] = sc[1];
      return;
    }
    UNROLL for (int s = 0; s < 2; s++) UNROLL for (int k = 0; k < 4; k++) UNROLL for (int o = 0; o < 2; o++)
      raw[s][k][o] = *(const li4 *)&tile[q * PITCH + (s * 4 + k) * 4 + h * 2 + o];
  };
  const auto quantize = [&](v4i (&raw)[2][4][2], v16i (&a)[2], int (&ak)[2]) __attribute__((always_inline)) {
    if (IN == ROWS_CODES) {
      UNROLL for (int s = 0; s < 2; s++) {
        UNROLL for (int k = 0; k < 4; k++) UNROLL for (int i = 0; i < 4; i++) a[s][k * 4 + i] = raw[s][k][0][i];
        ak[s] = raw[s][0][1][0];
      }
      return;
    }
    UNROLL for (int s = 0; s < 2; s++) ak[s] = row_operand(raw[s], a[s]);
  };
  static_assert(CT * 4 == 16 && NW == 8);
  const int two = wv + h * NW;
  const auto read_sums = [&](f4 (&part)[NW], int i) __attribute__((always_inline)) {
    UNROLL for (int v = 0; v < NW; v++) part[v] = *(const f4 *)&room[v * ALL + SUMS + ((i & 1) * 16 + two) * SP + q];
  };
  const auto finish = [&](f4 (&part)[NW], int i) __attribute__((always_inline)) {
    UNROLL for (int k = NW / 2; k; k >>= 1) UNROLL for (int v = 0; v < k; v++) part[v] = part[2 * v] + part[2 * v + 1];
    const int row = i * 16 + two;
    if (row < rows) store(row, q * 4, part[0]);
  };
  v4i raw[2][4][2];
  arrived(WT);
  take(raw, WT);
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  if (AHEAD < n) load(WT + AHEAD);
  _Pragma("clang loop unroll(disable)") for (int i = 0; i < n; i++) {
    v16i a[2];
    int ak[2];
    quantize(raw, a, ak);
    f8 acc[CT];
    UNROLL for (int c = 0; c < CT; c++) {
      acc[c] = f8{};
      UNROLL for (int s = 0; s < 2; s++)
        if (c & 1) acc[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[c][s], 0, a[s], 0, acc[c], 1, 0, wk[c / 2][s], 0, 0, ak[s], 0, 0);
        else acc[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[c][s], 0, a[s], 0, acc[c], 0, 0, wk[c / 2][s], 0, 0, ak[s], 0, 0);
    }
    f4 part[NW];
    if (i) __builtin_amdgcn_s_barrier_wait(-1);
    if (i + 1 < n) arrived(WT + i + 1);
    asm volatile("" : : : "memory");
    read_sums(part, i ? i - 1 : 0);
    take(raw, WT + (i + 1 < n ? i + 1 : i));
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    UNROLL for (int c = 0; c < CT; c++) {
      f4 *to = (f4 *)&mine[SUMS + ((i & 1) * 16 + q) * SP + c * 4 + h * 2];
      to[0] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
      to[1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
    }
    if (i) finish(part, i - 1);
    if (i + 1 + AHEAD < n) load(WT + i + 1 + AHEAD);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
  }
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("" : : : "memory");
  f4 part[NW];
  read_sums(part, n - 1);
  finish(part, n - 1);
}
#define DOWN(NAME, IN, NEXT)                                                                                         \
  extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))      \
  void NAME(const char *x, const char *w, const char *ws, unsigned short *y, int rows, int ldy,                      \
            const unsigned *gate, int tags, unsigned *done) {                                                        \
    PREFETCH_CODE(NEXT);                                                                                             \
    const int g = blockIdx.x % 8 * (H / 512) + blockIdx.x / 8;                          \
    tiles<IN, I>(x, x + (size_t)rows * I, w, ws, g, rows, gate, 1, [&](int row, int at, f4 s) {                                       \
      *(v2i *)(y + (size_t)row * ldy + g * 64 + at) =                                                                \
          v2i{(int)((unsigned)rnd(s[0]) | (unsigned)rnd(s[1]) << 16), (int)((unsigned)rnd(s[2]) | (unsigned)rnd(s[3]) << 16)}; \
    }, tags);                                                                                                              \
    if (done) sign(done + blockIdx.x * 64, 1);                                                                       \
  }
DOWN(down_fp8, ROWS_BF16, down_fp8_codes)
DOWN(down_fp8_codes, ROWS_CODES, up_parts_fp8)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
void up_parts_fp8(const char *x, const char *w, const char *ws, float *parts, const unsigned *gate, int rows, int cols, int need) {
  PREFETCH_CODE(row_codes);
  const int part = blockIdx.x % 4, g = blockIdx.x / 4, k0 = part * I;
  float *const to = parts + (size_t)part * rows * cols + g * 64;
  tiles<ROWS_CODES, H>(x + k0, x + (size_t)rows * H + k0 / 32, w + k0 * 16, ws + k0, g, rows, gate, need, [&](int row, int at, f4 s) {
    *(f4 *)(to + (size_t)row * cols + at) = s;
  });
}
extern "C" __global__ __launch_bounds__(H / 8) void row_codes(const char *x, char *codes, unsigned *tags, const unsigned *from, int rows, int is, int number) {
  PREFETCH_CODE(up_sum_fp8);
  const int t = threadIdx.x, row = blockIdx.x;
  if (from) {
    if (!t) {
      Deadline wait;
      while (tag_load(from + row * 32) != (unsigned)is) wait.check();
    }
    __syncthreads();
  }
  v4i a;
  asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV\n\ts_wait_loadcnt 0x0" : "=&v"(a) : "v"(x + (size_t)row * (H * 2) + t * 16) : "memory");
  const u16x2 p = pmax(pmax(pair_of(a[0] & 0x7fff7fff), pair_of(a[1] & 0x7fff7fff)),
                       pmax(pair_of(a[2] & 0x7fff7fff), pair_of(a[3] & 0x7fff7fff)));
  int mx = max((int)p.x, (int)p.y);
  mx = max(mx, (int)__builtin_amdgcn_update_dpp(mx, mx, 0x160 + 1, 15, 15, true));
  mx = max(mx, (int)__builtin_amdgcn_update_dpp(mx, mx, 0x160 + 2, 15, 15, true));
  const int sc = scale_of(__uint_as_float((unsigned)mx << 16));
  *(v2i *)(codes + (size_t)row * H + t * 8) = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(vb8, a), two_to(sc));
  static_assert(H / 32 == SCALES);
  if (!(t & 3)) codes[(size_t)rows * H + (size_t)row * SCALES + t / 4] = sc;
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  if (!t) asm volatile("global_store_b32 %0, %1, off scope:SCOPE_DEV" : : "v"(tags + row * CODE_TAG), "v"(number) : "memory");
}
extern "C" __global__ __launch_bounds__(I / 4) void up_sum_fp8(const float *parts, char *codes, unsigned *tags, int rows) {
  PREFETCH_CODE(relu2_mxfp8);
  const int t = threadIdx.x, row = blockIdx.x;
  const size_t part = (size_t)rows * I, at = (size_t)row * I + t * 4;
  f4 v[4];
  UNROLL for (int i = 0; i < 4; i++) v[i] = *(const f4 *)(parts + i * part + at);
  const f4 s = (v[0] + v[1]) + (v[2] + v[3]);
  const auto act = [](float f) __attribute__((always_inline)) { return rnd(f > 0 ? f * f : 0.f); };
  const u16x2 a = {act(s[0]), act(s[1])}, b = {act(s[2]), act(s[3])}, p = pmax(a, b);
  int mx = max((int)p.x, (int)p.y);
  mx = max(mx, (int)__builtin_amdgcn_update_dpp(mx, mx, 0x160 + 1, 15, 15, true));
  mx = max(mx, (int)__builtin_amdgcn_update_dpp(mx, mx, 0x160 + 2, 15, 15, true));
  mx = max(mx, (int)__builtin_amdgcn_update_dpp(mx, mx, 0x160 + 4, 15, 15, true));
  const int sc = scale_of(__uint_as_float((unsigned)mx << 16));
  const v4i four = {__builtin_bit_cast(int, a), __builtin_bit_cast(int, b), 0, 0};
  const v2i c = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(vb8, four), two_to(sc));
  *(int *)(codes + at) = c[0];
  if (!(t & 7)) codes[part + (size_t)row * SCALES + t / 8] = sc;
  if (tags) sign(tags + row * CODE_TAG, 1);
}
extern "C" __global__ __launch_bounds__(256) void relu2_mxfp8(const char *x, char *codes, unsigned char *scales, int rows) {
  PREFETCH_CODE(code_end);
  constexpr int ROWS = 8;
  const int t = threadIdx.x, l = t & 31, r0 = blockIdx.x * ROWS;
  v4i v[ROWS];
  UNROLL for (int r = 0; r < ROWS; r++) {
    const char *from = x + (size_t)(r0 + r < rows ? r0 + r : rows - 1) * (I * 2) + t * 16;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV" : "=&v"(v[r]) : "v"(from) : "memory");
  }
  asm volatile("s_wait_loadcnt 0x0" : : : "memory");
  UNROLL for (int r = 0; r < ROWS; r++) asm volatile("" : "+v"(v[r]));
  UNROLL for (int r = 0; r < ROWS; r++) {
    const v4i a = relu2(v[r]);
    const u16x2 p = pmax(pmax(pair_of(a[0] & 0x7fff7fff), pair_of(a[1] & 0x7fff7fff)),
                         pmax(pair_of(a[2] & 0x7fff7fff), pair_of(a[3] & 0x7fff7fff)));
    unsigned mx = max((unsigned)p.x, (unsigned)p.y);
    mx = max(mx, (unsigned)__builtin_amdgcn_update_dpp((int)mx, (int)mx, 0x160 + 1, 15, 15, true));
    mx = max(mx, (unsigned)__builtin_amdgcn_update_dpp((int)mx, (int)mx, 0x160 + 2, 15, 15, true));
    const int sc = scale_of(__uint_as_float(mx << 16));
    if (r0 + r >= rows) continue;
    *(v2i *)(codes + (size_t)((r0 + r) & ~1) * I + t / 16 * 256 + (r & 1) * 128 + t % 16 * 8) =
        (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(vb8, a), two_to(sc));
    if ((l & 3) == 0) scales[(size_t)(r0 + r) * (I / 32) + t / 4] = sc;
  }
}
CODE_END
"""
)


def load(source: str, name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(source)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    return load(_SOURCE, name, device)


@functools.cache
def _launcher():
    launch = _hip().hipExtModuleLaunchKernel
    p, z = ctypes.c_void_p, ctypes.c_size_t
    launch.argtypes = [p, *[ctypes.c_uint32] * 6, z, p, p, p, p, p, ctypes.c_uint32]
    return launch


def _launch(name, args: bytes, groups: int, threads: int, device, any_order: bool) -> None:
    launch(_function(name, device.index), args, groups, threads, device, any_order)


def launch(fn, args: bytes, groups: int, threads: int, device, any_order: bool) -> None:
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * threads, 1, 1, threads, 1, 1)
    rc = _launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(any_order))
    _check(rc, "launch")


class WeightBlock:
    """One allocation for the matrices of all layers, made when the first one moves in."""

    def __init__(self, layers: int) -> None:
        self.size = layers * 2 * (HIDDEN * INTERMEDIATE // 32 * 33)
        self.used = 0
        self.block: torch.Tensor | None = None

    def move_in(self, x: torch.Tensor) -> torch.Tensor:
        if self.block is None:
            self.block = torch.empty(self.size, dtype=torch.uint8, device=x.device)
        first, self.used = self.used, self.used + x.nbytes
        assert x.element_size() == 1 and x.nbytes % (1 << 15) == 0 and self.used <= self.size
        place = self.block[first : self.used].view(x.dtype).view(x.shape)
        return place.copy_(x)


class Mxfp8Weight:
    """A linear's online-quantized weight and its scales in the order of the kernels."""

    def __init__(self, layer: torch.nn.Module, block: WeightBlock | None = None) -> None:
        if block is not None:
            layer.weight.data = block.move_in(layer.weight.data)
        self.refill(layer)
        if block is not None:
            self.scales = block.move_in(self.scales)

    def refill(self, layer: torch.nn.Module) -> None:
        held = getattr(self, "codes", None)
        if held is not None and held.data_ptr() != layer.weight.data_ptr():
            raise RuntimeError("Ergo's shared expert: a reload moved its weights, and the captured graphs still use the old ones. Reloading weights in a running server is not supported.")
        from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale

        self.codes = layer.weight.data
        self.columns, self.inputs = self.codes.shape
        scale = layer.weight_scale.data.view(torch.uint8).contiguous()
        assert scale.shape == (self.columns, self.inputs // 32)
        scales = shuffle_mxfp8_bpreshuffle_scale(scale.view(torch.float8_e8m0fnu))
        refill_derived(self, "scales", scales)

    @staticmethod
    def blocker(layer: torch.nn.Module, shape: tuple[int, int]) -> str | None:
        from vllm.model_executor.kernels.linear.mxfp8.aiter import (
            AiterFlyDSLMxfp8LinearKernel,
        )

        kernel = getattr(layer.quant_method, "kernel", None)
        if not isinstance(kernel, AiterFlyDSLMxfp8LinearKernel):
            return f"weights not laid out by AITER's MXFP8 kernel ({type(kernel).__name__})"
        if tuple(layer.weight.shape) != shape or not layer.weight.is_contiguous():
            return f"weight {tuple(layer.weight.shape)}"
        return None


def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`x` as the experts quantize their inputs: e4m3 codes and [rows, inputs / 32] e8m0."""
    from aiter.ops.triton.quant import dynamic_mxfp8_quant

    from vllm.triton_utils.launch_memo import relaunch

    if not relaunch.serves(x.shape[0]):
        return dynamic_mxfp8_quant(x, quant_dtype=torch.float8_e4m3fn)
    return relaunch(
        "expert_quant",
        lambda x: dynamic_mxfp8_quant(x, quant_dtype=torch.float8_e4m3fn),
        x,
    )


class _Relu2Launch:

    layout = struct.Struct("<3Qi4x")

    def __init__(self, device: int) -> None:
        self.args = ctypes.create_string_buffer(self.layout.size)
        self.size = ctypes.c_size_t(self.layout.size)
        self.extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(self.args), 2, ctypes.addressof(self.size), 3
        )
        self.function, self.launch = _function("relu2_mxfp8", device), _launcher()

    @staticmethod
    @functools.cache
    def of(device: int) -> "_Relu2Launch":
        return _Relu2Launch(device)

    def __call__(
        self, stream: int, x: int, codes: int, scales: int, rows: int, beside: bool = False
    ) -> None:
        self.layout.pack_into(self.args, 0, x, codes, scales, rows)
        grid = (-(-rows // 8) * 256, 1, 1, 256, 1, 1)
        extra = ctypes.addressof(self.extra)
        rc = self.launch(
            self.function, *grid, 0, stream, None, extra, None, None, int(beside)
        )
        _check(rc, "relu2_mxfp8")


def relu2_mxfp8(x: torch.Tensor, beside: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    rows, inputs = x.shape
    assert x.is_contiguous() and inputs == INTERMEDIATE
    codes = x.new_empty(rows + rows % 2, inputs, dtype=torch.float8_e4m3fn)
    scales = x.new_empty(rows, inputs // 32, dtype=torch.uint8)
    device = x.device.index
    pointers = (t.data_ptr() for t in (x, codes, scales))
    _Relu2Launch.of(device)(current_raw_stream(device), *pointers, rows, beside)
    return codes, scales


def sum_groups(rows: int) -> int:
    """Workgroups of `SharedUpParts.add`'s launch that store rows, so its tags."""
    many = rows >= SharedUpParts.MANY_FROM
    return -(-rows // 16) * 8 if many else rows


def _sum_gate(tags: torch.Tensor | None, rows: int) -> bytes:
    if tags is None:
        return struct.pack("<Qi4x", 0, 0)
    assert sum_groups(rows) * 64 <= tags.numel()
    return struct.pack("<Qi4x", tags.data_ptr(), sum_groups(rows))


def _tags(gate) -> bytes:
    need, real = 1, None
    if isinstance(gate, tuple):
        gate, need, real = gate
    return struct.pack("<2Qi4x", *(0 if t is None else t.data_ptr() for t in (gate, real)), need)


PAIR_TILE_PREFIX = "flydsl_mxfp8_32_bpreshuffle_compute_wmma_"
PAIR_TILES = (
    (512, "t128x128x128_mw2_nw2_nb4_sk1_cm4_cn4"),
    (1280, "t128x256x128_mw2_nw2_nb4_sk1_cm2_cn2"),
    (2560, "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4"),
    (4608, "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4_ps2"),
    (6400, "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn2"),
    (8192, "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn2_ps4"),
    (12288, "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4_ps2"),
    (1 << 30, "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4_ps4"),
)


def pair_tile(rows: int) -> str:
    """AITER's tile of the second product."""
    return PAIR_TILE_PREFIX + next(tile for most, tile in PAIR_TILES if rows <= most)


def first_tile(rows: int) -> str:
    """AITER's tile of the first product."""
    from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config

    tile = get_mxscale_bpreshuffle_config(max(rows, 8), INTERMEDIATE, HIDDEN, "1x32")
    return str(tile["kernelName"])


def sizes_of_all_tiles(max_rows: int) -> set[int]:
    """The last row count of each range of rows with a kernel of its own, of both products."""
    from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import _resolved_wmma_config

    sizes, seen = {min(most, max_rows) for most, _ in PAIR_TILES}, set()
    for rows in range(max_rows, 0, -1):
        name = first_tile(rows)
        tile = dict(_resolved_wmma_config(name, rows, True, True))
        kernel = name, tile["cluster_m"] * tile["cluster_n"] > 1
        if kernel not in seen:
            seen.add(kernel)
            sizes.add(rows)
    return sizes


class _Product:

    ROWS = 5

    def __init__(self) -> None:
        self._tiles: dict[tuple, FlyDSLLaunch] = {}
        self._sizes: dict[tuple, FlyDSLLaunch] = {}
        self._missed: set[tuple] = set()

    def prepared(self, rows: int, columns: int, pairs: bool) -> FlyDSLLaunch | None:
        return self._sizes.get((rows, columns, pairs))

    def __call__(self, codes, scales, w: Mxfp8Weight, y: torch.Tensor, pairs=False) -> torch.Tensor:
        import aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 as module

        rows, device = y.shape[0], y.device.index
        assert all(t.is_contiguous() for t in (codes, scales, y))
        pointers = [t.data_ptr() for t in (codes, w.codes, scales, w.scales, y)]
        size = rows, w.columns, pairs
        if (launch := self._sizes.get(size)) is not None:
            launch(current_raw_stream(device), pointers, (rows,))
            return y
        name = pair_tile(rows) if pairs else first_tile(rows)
        config = module._resolved_wmma_config(name, rows, True, True)
        if (launch := self._tiles.get((config, *size[1:]))) is not None:
            launch(current_raw_stream(device), pointers, (rows,))
        else:
            scales = scales.view(torch.float8_e8m0fnu)
            operands = codes, w.codes, scales, w.scales, y

            def aiter():
                if not pairs:
                    return module.run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(*operands, name)
                tile = dict(config)
                sizes = (tile.pop(k) for k in ("tile_m", "tile_n", "tile_k"))
                tile.update(a_preshuffle=True, scale_block=32)
                module._run_mxfp8_bpreshuffle_gemm_a8_gfx1250(
                    *operands, *sizes, kernel_name=name, **tile
                )

            launch = FlyDSLLaunch.note(aiter, pointers, {self.ROWS: rows})
            if launch is None:
                if (config, *size[1:]) in self._missed:
                    logger.warning_once(
                        "Ergo shared expert: AITER's tile %s is no single launch: the host "
                        "sets it up in every layer.",
                        name,
                    )
                self._missed.add((config, *size[1:]))
                return y
            self._tiles[(config, *size[1:])] = launch
        if len(self._sizes) >= 4096:
            self._sizes.clear()
        self._sizes[size] = launch
        return y


class SharedMxfp8:

    product = _Product()
    DOWN_MANY_FROM = 169
    if os.environ.get("VLLM_ERGO_SHARED_DOWN_MANY") == "0":
        DOWN_MANY_FROM = 1 << 30

    def __init__(self, up: torch.nn.Module, down: torch.nn.Module, block=None) -> None:
        self.up_weight, self.down_weight = Mxfp8Weight(up, block), Mxfp8Weight(down, block)
        for name in ("up_fp8", "up_fp8_wide", "row_codes", "up_parts_fp8", "up_sum_fp8", "down_fp8", "down_fp8_codes", "relu2_mxfp8"):
            _function(name, self.up_weight.codes.device.index)
        from . import shared_down_many_gfx1250

        self.down_many = shared_down_many_gfx1250
        self.down_many.prepare(self.up_weight.codes.device.index)

    @staticmethod
    def blocker(up: torch.nn.Module, down: torch.nn.Module) -> str | None:
        return Mxfp8Weight.blocker(up, (INTERMEDIATE, HIDDEN)) or Mxfp8Weight.blocker(
            down, (HIDDEN, INTERMEDIATE)
        )

    def refill(self, up: torch.nn.Module, down: torch.nn.Module) -> None:
        if why := self.blocker(up, down):
            raise RuntimeError(f"Ergo's shared expert in MXFP8 after a reload: {why}")
        self.up_weight.refill(up)
        self.down_weight.refill(down)

    def __call__(
        self, x: torch.Tensor, quantized=None, y=None, beside=None, front=None
    ) -> torch.Tensor:
        rows, first, second = x.shape[0], self.up_weight, self.down_weight
        codes, scales = quantized or quantize(x)
        if y is None:
            y = x.new_empty(rows, HIDDEN)
        up_launch = self.product.prepared(rows, INTERMEDIATE, False)
        down_launch = self.product.prepared(rows, HIDDEN, True)
        if up_launch is None or down_launch is None:
            up = self.product(codes, scales, first, x.new_empty(rows, INTERMEDIATE))
            if beside is not None:
                beside()
            if front is not None:
                front()
            acts = relu2_mxfp8(up, beside=front is not None)
            return self.product(*acts, second, y, pairs=True)
        assert codes.is_contiguous() and scales.is_contiguous() and y.is_contiguous()
        up_bytes, code_bytes = 2 * rows * INTERMEDIATE, (rows + rows % 2) * INTERMEDIATE
        scratch = x.new_empty(up_bytes + code_bytes + rows * INTERMEDIATE // 32, dtype=torch.uint8)
        up = scratch.data_ptr()
        up_codes = up + up_bytes
        up_scales = up_codes + code_bytes
        device = x.device.index
        stream = current_raw_stream(device)
        w, w_scales = first.codes.data_ptr(), first.scales.data_ptr()
        up_launch(stream, (codes.data_ptr(), w, scales.data_ptr(), w_scales, up), (rows,))
        if beside is not None:
            beside()
        if front is not None:
            front()
        _Relu2Launch.of(device)(stream, up, up_codes, up_scales, rows, front is not None)
        w, w_scales = second.codes.data_ptr(), second.scales.data_ptr()
        down_launch(stream, (up_codes, w, up_scales, w_scales, y.data_ptr()), (rows,))
        return y

    def second(self, x, y, beside: bool = False, tags=None, done=None) -> torch.Tensor:
        w, codes = self.down_weight, x.dtype == torch.uint8
        assert x.shape[1] == (PACKED if codes else INTERMEDIATE)
        assert y.shape == (x.shape[0], HIDDEN)
        assert y.dtype == torch.bfloat16 and y.is_contiguous()
        if codes and x.shape[0] >= self.DOWN_MANY_FROM:
            assert done is None
            self.down_many.product(x, w, y, beside, gate=(tags, sum_groups(x.shape[0])))
            return y
        ptrs = (t.data_ptr() for t in (x, w.codes, w.scales, y))
        args = struct.pack("<4Q2i", *ptrs, x.shape[0], HIDDEN)
        args += _sum_gate(tags, x.shape[0]) + struct.pack("<Q", 0 if done is None else done.data_ptr())
        name = "down_fp8_codes" if codes else "down_fp8"
        _launch(name, args, HIDDEN // 64, 256, x.device, beside)
        return y


class SharedUp:
    """The first product of a decode step."""

    WIDE_FROM = 17
    if os.environ.get("VLLM_ERGO_SHARED_UP_WIDE") == "0":
        WIDE_FROM = SMALL_ROWS + 1

    def __init__(self, shared: SharedMxfp8, comm) -> None:
        self.shared, self.comm = shared, comm

    def serves(self, x: torch.Tensor) -> bool:
        return 0 < x.shape[0] <= SMALL_ROWS and x.dtype == torch.bfloat16 and x.is_contiguous()

    def __call__(self, x: torch.Tensor, relu2: bool = True, hold: int = 0) -> torch.Tensor:
        assert relu2 and x.shape[1] == HIDDEN
        w, m = self.shared.up_weight, x.shape[0]
        y = x.new_empty(m, w.columns)
        gate = self.comm.gate_of(x)
        args = struct.pack(
            "<3Q3i4x",
            *(t.data_ptr() for t in (x, w.codes, y)),
            *(m, w.columns, w.columns),
        )
        assert not hold or gate is not None
        args += _tags(gate) + struct.pack("<2Q", w.scales.data_ptr(), hold)
        if m >= self.WIDE_FROM and not hold:
            groups = -(-m // 16) * (w.columns // 32)
            _launch("up_fp8_wide", args, groups, 512, x.device, gate is not None)
            return y
        groups = -(-m // 16) * (w.columns // 16)
        _launch("up_fp8", args, groups, 1024, x.device, gate is not None)
        return y


class CodeTags:
    """A tag a row for `row_codes`, one buffer for all layers."""

    def __init__(self, device: torch.device) -> None:
        rows = row_tiles_gfx1250.SharedUp.MAX_ROWS
        self.tags = torch.zeros(rows * 64, dtype=torch.int32, device=device)
        self.number = 0

    def next(self) -> int:
        self.number = self.number % 0x7FFFFFFF + 1
        return self.number

    @staticmethod
    @functools.cache
    def of(device: torch.device) -> "CodeTags":
        return CodeTags(device)


class SharedUpParts(row_tiles_gfx1250.SharedUp):

    MANY_FROM = 105
    if os.environ.get("VLLM_ERGO_SHARED_UP_MANY") == "0":
        MANY_FROM = 1 << 30

    def __init__(self, shared: SharedMxfp8, comm) -> None:
        self.shared, self.comm = shared, comm
        self.tags = CodeTags.of(shared.up_weight.codes.device)
        self.codes: tuple[torch.Tensor, tuple] | None = None
        from . import shared_up_many_gfx1250

        self.many = shared_up_many_gfx1250
        self.many.prepare(shared.up_weight.codes.device.index)

    def parts(self, x: torch.Tensor) -> torch.Tensor:
        rows, w = x.shape[0], self.shared.up_weight
        packed = x.new_empty(rows * (HIDDEN + HIDDEN // 32), dtype=torch.uint8)
        gate, number = self.comm.gate_of(x), self.tags.next()
        tags, need = (None, 0) if gate is None else gate[:2]
        ours = self.tags.tags.data_ptr()
        pointers = x.data_ptr(), packed.data_ptr(), ours, 0 if tags is None else tags.data_ptr()
        args = struct.pack("<4Q3i4x", *pointers, rows, need, number)
        _launch("row_codes", args, rows, HIDDEN // 8, x.device, gate is not None)
        if rows >= self.MANY_FROM:
            parts = self.many.products(packed, w, self.tags.tags, number, rows)
        else:
            parts = torch.empty(self.PARTS, rows, w.columns, device=x.device)
            pointers = (t.data_ptr() for t in (packed, w.codes, w.scales, parts))
            args = struct.pack("<5Q3i4x", *pointers, ours, rows, w.columns, number)
            _launch("up_parts_fp8", args, w.columns // 64 * self.PARTS, 256, x.device, True)
        codes, scales = packed.split([rows * HIDDEN, rows * HIDDEN // 32])
        codes = codes.view(rows, HIDDEN).view(torch.float8_e4m3fn)
        self.codes = x, (codes, scales.view(rows, HIDDEN // 32))
        return parts

    def take_codes(self) -> tuple[torch.Tensor, tuple]:
        codes, self.codes = self.codes, None
        return codes

    def empty(self, parts: torch.Tensor, rows: int) -> torch.Tensor:
        return parts.new_empty(rows, PACKED, dtype=torch.uint8)

    def add(self, parts: torch.Tensor, y: torch.Tensor, beside: bool = True, tags=None) -> None:
        rows = y.shape[0]
        assert y.shape == (rows, PACKED) and y.dtype == torch.uint8 and y.is_contiguous()
        if parts.dim() == 4:
            return self.many.add(parts, y, beside, tags)
        assert parts.shape == (self.PARTS, rows, INTERMEDIATE)
        to = 0 if tags is None else tags.data_ptr()
        args = struct.pack("<3Qi4x", parts.data_ptr(), y.data_ptr(), to, rows)
        _launch("up_sum_fp8", args, rows, INTERMEDIATE // 4, y.device, beside)


class SharedDown:
    """The second product of a decode step where it is no part of the experts' front."""

    def __init__(self, shared: SharedMxfp8, comm) -> None:
        self.shared, self.comm = shared, comm

    def serves(self, x: torch.Tensor) -> bool:
        return (
            0 < x.shape[0] <= MAX_ROWS_BESIDE
            and (x.dtype == torch.bfloat16 or x.shape[1] == PACKED)
            and x.is_contiguous()
        )

    def __call__(self, x, y=None, beside: bool = False, tags=None, done=None) -> torch.Tensor:
        if y is None:
            y = x.new_empty(x.shape[0], HIDDEN)
        return self.shared.second(x, y, beside, tags, done)
