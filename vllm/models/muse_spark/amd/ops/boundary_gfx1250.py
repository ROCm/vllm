# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sublayer boundary with its all-reduce in one launch, four ranks, up to 512 rows: partial rows
into the peers' mailboxes, sum in rank order (FP32), norms, residual, next input in BF16 or MXFP8.
The exchange protocol is that of amd-kernels' `norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8`
(Apache-2.0)."""

import ctypes
import functools
import os
import struct
from collections import deque

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.models.ergo.amd.ops.boundary_gfx1250 import (
    _UNCACHED,
    DEADLINE,
    _check,
    _hip,
    _IpcHandle,
    compile_hip,
)

from ..stages import (
    BARRIER_EVERY,
    FEED_FORWARD,
    FEW_ROWS,
    SETS,
    Rows,
    Turns,
    fill,
    starts_early,
    tag_set,
)

logger = init_logger(__name__)

H = 8192
WORLD = 4
MAX_ROWS = 512
NUM_CUS = 256
MAX_SPLIT = 16
STREAM_APART = 39
BESIDE_ROWS, BESIDE_SPLIT = 32, 4
OWNERS_FROM = 129
INBOX_ROWS = 128
INBOX_SETS = 4
OWN_WORDS_ROWS = FEW_ROWS
_ROW_B = H * 2
_DATA_B = 2 * MAX_ROWS * WORLD * _ROW_B

_SOURCE = f"#define CODE_WAVES 16\n#define STREAM_APART {STREAM_APART}\n" + CODE_FETCH + r"""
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
constexpr int H = 8192, W = 4, NT = 512, NW = 16, ROWB = 16384, MAXR = 512;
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
#ifndef MB_LOAD
#define MB_LOAD "SCOPE_SYS"
#endif
#define ASK(K, OFF) "s_and_b32 exec_lo, %[all], %[m" #K "]\n\tglobal_load_b128 %[v" #K "], %[at], off offset:" #OFF " scope:" MB_LOAD "\n\t"
#define PACK(K) [v##K] "+&v"(o[K])
#define MASK(K) [m##K] "s"(open[K])
__device__ inline void ask(v4 *o, const char *at, const unsigned *open) {
  unsigned all;
  asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASK(0, 0) ASK(1, 8192) ASK(2, 16384) ASK(3, 24576) ASK(4, 32768) ASK(5, 40960) ASK(6, 49152) ASK(7, 57344)
               "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
               : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7)
               : [at] "v"(at), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4), MASK(5), MASK(6), MASK(7)
               : "memory", "scc");
}
__device__ inline void lds_to_stores(void *word) {
  asm volatile("s_wait_asynccnt 0x0\n\ts_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) < 6) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tds_or_b32 %0, %1\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"((unsigned)(unsigned long)(li4 *)word), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
__device__ inline bool gap(v4 v) { return v.x == ~0u || v.y == ~0u || v.z == ~0u || v.w == ~0u; }
__device__ inline v4 sendable(v4 v) {
  return v4{v.x == ~0u ? ~1u : v.x, v.y == ~0u ? ~1u : v.y, v.z == ~0u ? ~1u : v.z, v.w == ~0u ? ~1u : v.w};
}

struct Norms {
  f4 a[4], b[4], c[4], next[4];
  float cc;
  __device__ inline void weights(const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, int t) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int i = (t + (k >> 1) * NT) * 2 + (k & 1);
      a[k] = pw ? pw[i] : f4{1, 1, 1, 1}; b[k] = bc[i]; c[k] = rc[i]; next[k] = nw[i];
    }
  }
  __device__ inline void residual(const f4 (&res)[4]) {
    float q = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      b[k] *= a[k]; c[k] *= res[k]; a[k] *= a[k];
#pragma unroll
      for (int e = 0; e < 4; e++) q = fmaf(c[k][e], c[k][e], q);
    }
    cc = wave_sum(q);
#pragma unroll
    for (int k = 0; k < 4; k++) asm volatile("" : "+v"(a[k]), "+v"(b[k]), "+v"(c[k]), "+v"(next[k]));
    asm volatile("" : "+v"(cc));
  }
  __device__ inline void apply(float (&y)[16], v4 (&out)[2], float eps, float post_eps, f4 *part) const {
    typedef float f2 __attribute__((ext_vector_type(2)));
    f2 aa{0, 0}, bb{0, 0}, bc{0, 0};
#pragma unroll
    for (int k = 0; k < 16; k += 2) {
      const int i = k >> 2, e = k & 3;
      f2 v{y[k], y[k + 1]};
      aa = __builtin_elementwise_fma(v * v, f2{a[i][e], a[i][e + 1]}, aa);
      v *= f2{b[i][e], b[i][e + 1]};
      bb = __builtin_elementwise_fma(v, v, bb); bc = __builtin_elementwise_fma(v, f2{c[i][e], c[i][e + 1]}, bc);
      y[k] = v.x; y[k + 1] = v.y;
    }
    f4 s{aa.x + aa.y, bb.x + bb.y, bc.x + bc.y, 0};
#pragma unroll
    for (int n = 16; n; n >>= 1) { s.x += __shfl_xor(s.x, n, 32); s.y += __shfl_xor(s.y, n, 32); s.z += __shfl_xor(s.z, n, 32); }
    s.w = cc;
    if (!(threadIdx.x & 31)) part[threadIdx.x >> 5] = s;
    meet();
    s = part[threadIdx.x & (NW - 1)];
#pragma unroll
    for (int n = NW / 2; n; n >>= 1) s += f4{__shfl_xor(s.x, n, 32), __shfl_xor(s.y, n, 32), __shfl_xor(s.z, n, 32), __shfl_xor(s.w, n, 32)};
    const float u = __builtin_amdgcn_rsqf(s.x / H + post_eps), rr = s.w + u * (2 * s.z + u * s.y);
    const float v = __builtin_amdgcn_rsqf((rr < 0.f ? 0.f : rr) / H + eps);
#pragma unroll
    for (int k = 0; k < 16; k++) y[k] = fmaf(y[k], u, c[k >> 2][k & 3]);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      unsigned w[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int e = p * 8 + 2 * k;
        w[k] = pack(y[e] * next[e >> 2][e & 3] * v, y[e + 1] * next[(e + 1) >> 2][(e + 1) & 3] * v);
      }
      out[p] = v4{w[0], w[1], w[2], w[3]};
    }
  }
};

template <class T> __device__ inline T *use_of(T *uses, int i) { return uses + (size_t)i * 64; }
__device__ inline void leave(unsigned *uses, int g, unsigned use, int split) {
  if (threadIdx.x) return;
  unsigned *left = use_of(uses, MAXR + g);
  if (__hip_atomic_fetch_add(left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != (unsigned)split) return;
  __hip_atomic_store(left, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(use_of(uses, g), use + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline void added(const v4 *in, float *out) {
  unsigned upper = 0xffff0000u;
  asm volatile("" : "+v"(upper));
  const auto high = [&](unsigned w) __attribute__((always_inline)) { return __builtin_bit_cast(float, w & upper); };
  float sum[8];
#pragma unroll
  for (int r = 0; r < W; r++) {
    const v4 v = in[r * 2];
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; k++) {
      sum[2 * k] = r ? sum[2 * k] + lo(w[k]) : lo(w[k]);
      sum[2 * k + 1] = r ? sum[2 * k + 1] + high(w[k]) : high(w[k]);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; k++) out[k] = bf(sum[k]);
}

typedef int i2 __attribute__((vector_size(8)));
struct Coded { i2 codes; int scales; };
__device__ inline Coded coded(v4 v, int at) {
  typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
  typedef __bf16 b8 __attribute__((vector_size(16)));
  const auto pair = [](unsigned w) { return __builtin_bit_cast(u16x2, w & 0x7fff7fffu); };
  const auto larger = [](u16x2 a, u16x2 b) { return __builtin_elementwise_max(a, b); };
  const u16x2 p = larger(larger(pair(v.x), pair(v.y)), larger(pair(v.z), pair(v.w)));
  int top = max((int)p.x, (int)p.y);
  top = max(top, (int)__builtin_amdgcn_update_dpp(top, top, 0x160 + 1, 15, 15, true));
  top = max(top, (int)__builtin_amdgcn_update_dpp(top, top, 0x160 + 2, 15, 15, true));
  const unsigned bits = ((unsigned)top << 16) + 0x200000u;
  const int scale = bits >= 0x7f800000u ? 254 : max((int)(bits >> 23 & 0xff) - 8, 0);
  i2 c = (i2)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, v), __uint_as_float((unsigned)max(scale, 1) << 23));
#pragma unroll
  for (int i = 0; i < 2; i++) c[i] = c[i] == -1 ? 0x7f7f7f7f : c[i];
  int four = scale << 8 * (at >> 2 & 3);
  four |= __builtin_amdgcn_update_dpp(four, four, 0x160 + 4, 15, 15, true);
  four |= __builtin_amdgcn_update_dpp(four, four, 0x160 + 8, 15, 15, true);
  return {c, four};
}
__device__ inline void store_coded(const Coded &c, char *codes, int rows, int row, int at) {
  *(i2 *)(codes + (size_t)row * H + at * 8) = c.codes;
  *(int *)(codes + (size_t)rows * H + row * (H / 32) + at / 16 * 4) = c.scales;
}
__device__ inline void store_codes(v4 v, char *codes, int rows, int row, int at) {
  store_coded(coded(v, at), codes, rows, row, at);
}

// PLAIN: a pre-norm block's
template <bool PLAIN = false, bool INBOX = false>
__device__ inline void boundary(const v4 *x, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout,
                                const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, v4 *next, int me,
                                float eps, float post_eps, int rows, int split,
                                unsigned *gate, int number, const unsigned *before, int before_number, char *codes) {
  __shared__ float part[2][NW];
  __shared__ f4 sums[NW];
  __shared__ v4 lds[INBOX ? 1 : H / 8];
  const int t = threadIdx.x;
  int group = blockIdx.x;
  if (!INBOX && rows > ALL_FIT) {
    const int sent = rows * split;
    group += group < sent ? rows : -sent;
  }
  if (!INBOX && group >= rows) {
    const int j = group - rows, g = j / split, q = j % split;
    const int n = H / 8 / split;
    const unsigned use = *use_of(uses, g);
    const long set = (long)((use & 1) * MAXR + g) * W;
    char *buf[W];
#pragma unroll
    for (int r = 0; r < W; r++) buf[r] = bufs[r];
    for (int k = t; k < n; k += NT) {
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&x[(size_t)g * (H / 8) + q * n + k], (li4 *)&lds[k], 0, 0);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    lds_to_stores(&lds[t & ~31]);
    for (int k = t; k < n; k += NT) {
      const v4 v = lds[k];
      const bool marker = gap(v);
#pragma unroll
      for (int d = 1; d < W; d++) {
        char *to = buf[(me + d) % W] + (set + me) * ROWB + (q * n + k) * 16;
        if (__builtin_expect(marker, 0)) put(to, sendable(v));
        else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)to, (li4 *)&lds[k], 0, 24);
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    __syncthreads();
    leave(uses, g, use, split);
    return;
  }
  const int g = group;
  const unsigned use = INBOX ? 0 : *use_of(uses, g);
  const long set = (long)((use & 1) * MAXR + g) * W;
  char *buf[W];
#pragma unroll
  for (int r = 0; r < W; r++) buf[r] = bufs[r];
  const size_t row = (size_t)g * (H / 8);
  v4 own[2];
#pragma unroll
  for (int p = 0; p < 2; p++) own[p] = INBOX ? v4{0, 0, 0, 0} : sendable(x[row + t + p * NT]);
  Norms lane;
  f4 vres[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
    lane.a[k] = pw ? pw[c] : f4{1, 1, 1, 1}; lane.b[k] = bc[c]; lane.c[k] = rc[c]; lane.next[k] = nw[c];
    if constexpr (!INBOX) vres[k] = res[row * 2 + c];
  }
  auto residual = [&](Deadline &wait) __attribute__((always_inline)) {
    if (before && (t & 31) == 0)
      while (tag_load(before + g * 32) != (unsigned)before_number) wait.check();
#pragma unroll
    for (int k = 0; k < 4; k++)
      vres[k] = __builtin_bit_cast(f4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)&res[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)], __ATOMIC_RELAXED, "agent"));
  };
  bool made = PLAIN;
  auto make = [&]() __attribute__((always_inline)) {
    lane.residual(vres);
    made = true;
  };
  if (!PLAIN && !INBOX) make();
  char *const mine = buf[me] + set * ROWB + t * 16;
  float b[16];
  v4 in[8];
#pragma unroll
  for (int k = 0; k < 8; k++) in[k] = k / 2 == me && !INBOX ? own[k % 2] : v4{~0u, ~0u, ~0u, ~0u};
  Deadline wait;
  bool asked = !INBOX;
  unsigned open[8], mine_open = 0;
  const auto missing = [&]() __attribute__((always_inline)) {
    unsigned top[8], most = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) top[k] = max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)), most = max(most, top[k]);
    if (!__builtin_amdgcn_ballot_w32(most == ~0u)) return false;
#pragma unroll
    for (int k = 0; k < 8; k++) open[k] = __builtin_amdgcn_ballot_w32(top[k] == ~0u);
    return true;
  };
  while (!made) {
    const bool any = missing();
    if (asked) {
      make();
    } else {
      mine_open = any ? open[me * 2] | open[me * 2 + 1] : 0;
      if (!mine_open) residual(wait), asked = true;
    }
    if (!any) break;
    wait.check();
    ask(in, mine, open);
  }
  while (missing()) {
    wait.check();
    ask(in, mine, open);
  }
  if (!made) make();
  auto empty = [&]() {
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (k / 2 != me || INBOX) put(mine + k / 2 * ROWB + k % 2 * NT * 16, v4{~0u, ~0u, ~0u, ~0u});
  };
  const bool late = rows <= BESIDE;
  if (!late) empty();
#pragma unroll
  for (int p = 0; p < 2; p++) added(in + p, b + p * 8);
  const bool apart = INBOX && gate && rows <= STREAM_APART;
  if constexpr (!PLAIN) {
    v4 v[2];
    lane.apply(b, v, eps, post_eps, sums);
    if (codes) {
      const Coded c[2] = {coded(v[0], t), coded(v[1], t + NT)};
#pragma unroll
      for (int p = 0; p < 2; p++) store_coded(c[p], codes, rows, g, t + p * NT);
    }
#pragma unroll
    for (int p = 0; p < 2; p++) {
      if (gate && next) asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v[p]) : "memory");
      else if (next) next[row + t + p * NT] = v[p];
    }
    if (!apart)
#pragma unroll
    for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]};
  } else {
    float q = 0;
#pragma unroll
    for (int k = 0; k < 16; k++) {
      b[k] += vres[k >> 2][k & 3];
      q += b[k] * b[k];
    }
    float keep[16];
#pragma unroll
    for (int k = 0; k < 16; k++) keep[k] = bf(b[k]);
    const float rn = __builtin_amdgcn_rsqf(row_sum(q, part[1]) / H + eps);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      unsigned w[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int e = p * 8 + 2 * k;
        w[k] = pack(b[e] * rn * lane.next[e >> 2][e & 3], b[e + 1] * rn * lane.next[(e + 1) >> 2][(e + 1) & 3]);
      }
      const v4 v{w[0], w[1], w[2], w[3]};
      if (codes) store_codes(v, codes, rows, g, t + p * NT);
      if (gate && next)
        asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v) : "memory");
      else if (next)
        next[row + t + p * NT] = v;
    }
#pragma unroll
    for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{keep[4 * k], keep[4 * k + 1], keep[4 * k + 2], keep[4 * k + 3]};
  }
  if (gate) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t == 0) tag_store(gate + g * 32, (unsigned)number);
  }
  if (apart)
#pragma unroll
    for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]};
  if (late) empty();
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  if (apart) {
    meet();
    if (t == 0) tag_store(gate + g * 32 + 1, (unsigned)number);
  }
  if (!INBOX) leave(uses, g, use, split);
}
// Above `OWNERS_FROM` rows.
__device__ inline int not_mine(int a, int me) { return a / (W - 1) * W + a % (W - 1) + (a % (W - 1) >= me); }
__device__ inline void owners(const v4 *x, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout,
                              const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw, v4 *next, int me,
                              float eps, float post_eps, int rows, unsigned *gate, int number, char *codes) {
  constexpr int TOGETHER = 3, L = H / 8;
  __shared__ float part[2][NW];
  __shared__ v4 lds[TOGETHER * L];
  const int t = threadIdx.x, group = blockIdx.x;
  const int mine = (rows - me + W - 1) / W, away = rows - mine, senders = (away + TOGETHER - 1) / TOGETHER;
  char *buf[W];
#pragma unroll
  for (int r = 0; r < W; r++) buf[r] = bufs[r];
  if (group < senders) {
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
    lds_to_stores(&lds[t & ~31]);
#pragma unroll
    for (int i = 0; i < TOGETHER; i++) {
      if (a0 + i >= away) continue;
      const int g = not_mine(a0 + i, me);
      const long set = (long)((use[i] & 1) * MAXR + g) * W;
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const v4 v = lds[i * L + t + p * NT];
        char *at = buf[g % W] + (set + me) * ROWB + (t + p * NT) * 16;
        if (__builtin_expect(gap(v), 0)) put(at, sendable(v));
        else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)at, (li4 *)&lds[i * L + t + p * NT], 0, 24);
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TOGETHER; i++)
      if (a0 + i < away) leave(uses, not_mine(a0 + i, me), use[i], 1);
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
    for (int p = 0; p < 2; p++) own[p] = x[row + t + p * NT];
  f4 vpw[4], vbc[4], vrc[4], vnw[4], vres[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
    vpw[k] = pw ? pw[c] : f4{1, 1, 1, 1}; vbc[k] = bc[c]; vrc[k] = rc[c]; vnw[k] = nw[c];
    vres[k] = res[row * 2 + c];
  }
  char *const slot = buf[me] + set * ROWB + t * 16;
  auto wanted = [&](int k) __attribute__((always_inline)) {
    return owner ? k / 2 != me : k / 2 == from;
  };
  v4 in[8];
#pragma unroll
  for (int k = 0; k < 8; k++)
    in[k] = wanted(k) ? v4{~0u, ~0u, ~0u, ~0u} : owner ? sendable(own[k % 2]) : v4{0, 0, 0, 0};
  Deadline wait;
  for (;;) {
    unsigned open[8], any = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      open[k] = __builtin_amdgcn_ballot_w32(max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)) == ~0u);
      any |= open[k];
    }
    if (!any) break;
    wait.check();
    ask(in, slot, open);
  }
#pragma unroll
  for (int k = 0; k < 8; k++)
    if (wanted(k)) put(slot + k / 2 * ROWB + k % 2 * NT * 16, v4{~0u, ~0u, ~0u, ~0u});
  float b_[16];
  if (owner) {
#pragma unroll
    for (int p = 0; p < 2; p++) added(in + p, b_ + p * 8);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const float *f = b_ + p * 8;
      lds[t + p * NT] = sendable(v4{pack(f[0], f[1]), pack(f[2], f[3]), pack(f[4], f[5]), pack(f[6], f[7])});
    }
    lds_to_stores(&lds[t & ~31]);
#pragma unroll
    for (int p = 0; p < 2; p++)
#pragma unroll
      for (int d = 1; d < W; d++)
        __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(buf[(me + d) % W] + (set + me) * ROWB + (t + p * NT) * 16), (li4 *)&lds[t + p * NT], 0, 24);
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
  for (int k = 0; k < 16; k++) {
    b_[k] *= vpw[k >> 2][k & 3];
    q += b_[k] * b_[k];
  }
  const float rb = __builtin_amdgcn_rsqf(row_sum(q, part[0]) / H + post_eps);
  q = 0;
#pragma unroll
  for (int k = 0; k < 16; k++) {
    const int f = k >> 2, e = k & 3;
    b_[k] = vbc[f][e] * (b_[k] * rb) + vrc[f][e] * vres[f][e];
    q += b_[k] * b_[k];
  }
#pragma unroll
  for (int k = 0; k < 4; k++) rout[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{b_[4 * k], b_[4 * k + 1], b_[4 * k + 2], b_[4 * k + 3]};
  const float rn = __builtin_amdgcn_rsqf(row_sum(q, part[1]) / H + eps);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    unsigned w[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int e = p * 8 + 2 * k;
      w[k] = pack(b_[e] * rn * vnw[e >> 2][e & 3], b_[e + 1] * rn * vnw[(e + 1) >> 2][(e + 1) & 3]);
    }
    const v4 v{w[0], w[1], w[2], w[3]};
    asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v) : "memory");
    if (codes) store_codes(v, codes, rows, g, t + p * NT);
  }
  if (gate) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t == 0) tag_store(gate + g * 32, (unsigned)number);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  leave(uses, g, use, owner ? 0 : 1);
}
#define ARGS const v4 *x, char *const *bufs, unsigned *uses, const f4 *res, f4 *rout, const f4 *pw, const f4 *bc, \
             const f4 *rc, const f4 *nw, v4 *next, int me, float eps, float post_eps, int rows, int split, int number, \
             unsigned *gate, const unsigned *before, int before_number, char *codes
extern "C" __global__ __launch_bounds__(NT) void boundary1(ARGS) {
  PREFETCH_CODE(boundary_in);
  boundary(x, bufs, uses, res, rout, pw, bc, rc, nw, next, me, eps, post_eps, rows, split, gate, number, before, before_number, codes);
}
extern "C" __global__ __launch_bounds__(NT) void boundary_in(ARGS) {
  PREFETCH_CODE(boundary_plain);
  boundary<false, true>(x, bufs, uses, res, rout, pw, bc, rc, nw, next, me, eps, post_eps, rows, split, gate, number, before, before_number, codes);
}
extern "C" __global__ __launch_bounds__(NT) void boundary_plain(ARGS) {
  boundary<true>(x, bufs, uses, res, rout, pw, bc, rc, nw, next, me, eps, post_eps, rows, split, gate, number, before, before_number, codes);
}
extern "C" __global__ __launch_bounds__(NT) void owners1(ARGS) {
  PREFETCH_CODE(code_end);
  owners(x, bufs, uses, res, rout, pw, bc, rc, nw, next, me, eps, post_eps, rows, gate, number, codes);
}
CODE_END
"""
_SOURCE = _SOURCE.replace("DEADLINE_STRUCT\n", DEADLINE)


_DEFINES: list[str] = []


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(
        hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE, 0, tuple(_DEFINES))), "module load"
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
        size = INBOX_ROWS * WORLD * _ROW_B
        inbox = self._mailboxes(INBOX_SETS * size, cpu_group)
        sets = torch.arange(INBOX_SETS, device=device)
        self.inboxes = inbox + size * sets[:, None]
        size = FEW_ROWS * WORLD * _ROW_B
        assert (SETS + 1) * FEW_ROWS <= INBOX_SETS * INBOX_ROWS
        self.few_inboxes = inbox + size * torch.arange(SETS + 1, device=device)[:, None]
        self._inbox_turn = 0
        self._sent: int | None = None
        self.codes: torch.Tensor | None = None
        self.writes_codes = os.environ.get("VLLM_MUSE_BOUNDARY_CODES") != "0"
        shape = 2, OWN_WORDS_ROWS + 1, H + H // 32
        self.words = torch.empty(shape, dtype=torch.uint8, device=device)
        self.turn = 0
        self.used: tuple[int, int] | None = None
        self.few_words = Turns(device, H + H // 32, later=BARRIER_EVERY - 1)
        self.gates = [tag_set(device, 32 * MAX_ROWS) for _ in range(2)]
        self.gates += tag_set(device, 2 * SETS, 32 * FEW_ROWS).unbind()
        self._gate = self._number = 0
        self._gate_uses = [0, 0]
        self._gated: int | None = None
        self._apart = False
        self._other: tuple[torch.Tensor, int, int] | None = None
        self._held: deque = deque(maxlen=INBOX_SETS)
        self.uses = torch.zeros(2 * MAX_ROWS * 64, dtype=torch.int32, device=device)
        for name in ("boundary1", "boundary_in", "boundary_plain", "owners1"):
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
        if starts_early():
            uses = self._gate_uses[edge]
            self._gate_uses[edge] += 1
            edge = 2 + uses % SETS * 2 + edge
        self._gate, self._gated = edge, x.data_ptr()
        return self.gates[edge].data_ptr(), self._number

    def new_step(self) -> None:
        self._gated = self._other = None
        self._nothing_sent()
        self._inbox_turn = 0
        self._gate_uses = [0, 0]
        self._held = deque(self._held, maxlen=SETS if starts_early() else INBOX_SETS)
        self.few_words.new_step()
        if not starts_early():
            fill(self.words, -1)
        self.turn, self.used = 0, None

    def take_used(self) -> tuple[int, int]:
        used, self.used = self.used, None
        return used or (0, 0)

    def _nothing_sent(self) -> None:
        if self._sent is not None:
            raise RuntimeError(
                "Muse exchange: the rows that the last product sent were not used "
                "(aborted step?); restart the server"
            )

    def serves(self, branch: torch.Tensor) -> bool:
        return 0 < branch.shape[0] <= MAX_ROWS and branch.dtype == torch.bfloat16

    def follow(self, x: Rows, stream: torch.Tensor) -> None:
        self._other = x.tags, x.number, stream.data_ptr()

    def _last_tags(self) -> tuple[int, int]:
        if self._other is not None:
            return self._other[0].data_ptr(), self._other[1]
        if self._gated is None:
            return 0, 0
        return self.gates[self._gate].data_ptr(), self._number

    def _boxes(self) -> torch.Tensor:
        return self.few_inboxes if starts_early() else self.inboxes

    def outbox(self) -> tuple[int, int, int]:
        self._nothing_sent()
        self._sent = self._inbox_turn
        self._inbox_turn = (self._inbox_turn + 1) % len(self._boxes())
        return self._boxes()[self._sent].data_ptr(), *self._last_tags()

    def receive(
        self,
        residual: torch.Tensor,
        post_weight: torch.Tensor | None,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        post_eps: float,
        edge: int,
        own_words: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._sent is None:
            raise RuntimeError("Muse exchange: no product has sent rows")
        assert residual.shape[0] <= INBOX_ROWS
        weights = (post_weight, branch_coef, residual_coef, next_weight)
        box, self._sent = self._boxes()[self._sent].data_ptr(), None
        logger.info_once("Muse exchange serves rows that a product sends, up to %d", INBOX_ROWS)
        return self._exchange(
            "boundary_in", None, box, residual, weights, eps, post_eps, edge, own_words
        )

    def add_norm(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        edge: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = (next_weight,) * 4
        box = self.bufs.data_ptr()
        return self._exchange("boundary_plain", branch, box, residual, weights, eps, eps, edge)

    def __call__(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        post_weight: torch.Tensor | None,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        post_eps: float,
        edge: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = (post_weight, branch_coef, residual_coef, next_weight)
        name = "owners1" if branch.shape[0] >= OWNERS_FROM else "boundary1"
        logger.info_once("Muse exchange serves up to %d rows in one launch", MAX_ROWS)
        box = self.bufs.data_ptr()
        return self._exchange(name, branch, box, residual, weights, eps, post_eps, edge)

    def _exchange(self, name, branch, box, residual, weights, eps, post_eps, edge, own_words=False):
        m = residual.shape[0]
        self._nothing_sent()
        assert 0 < m <= MAX_ROWS and residual.dtype == torch.float32
        assert all(w is None or w.dtype == torch.float32 and w.numel() == H for w in weights)
        rows = [residual] if branch is None else [residual, branch]
        assert all(x.shape == (m, H) and x.is_contiguous() for x in rows)
        residual_out = torch.empty_like(residual)
        to = "meta" if own_words else residual.device
        next_input = torch.empty(m, H, dtype=torch.bfloat16, device=to)
        codes = None
        if own_words:
            if self.used is not None:
                raise RuntimeError("Muse exchange: the marks of this buffer were not reset before use; restart the server")
            if starts_early():
                codes, again = self.few_words.next()
            else:
                turn, self.turn = self.turn, 1 - self.turn
                codes = again = self.words[turn].view(-1)[: m * self.words.shape[2]]
            self.used = again.data_ptr(), again.numel()
            codes = codes.view(m, -1)
        elif self.writes_codes and name != "boundary_plain":
            logger.info_once("Muse boundary serves codes behind the rows, up to %d", MAX_ROWS)
            codes = torch.empty(m, H + H // 32, dtype=torch.uint8, device=residual.device)
        self.codes = codes
        before, before_number = self._last_tags() if branch is None else (0, 0)
        written = self._other[2] if self._other is not None else self._held[-1][2].data_ptr() if before else 0
        if before and residual.data_ptr() != written:
            before = before_number = 0
        if before and self._other is None and self._apart:
            before += 4
        self._apart = branch is None and edge is not None and m <= STREAM_APART
        self._gated = self._other = None
        tags = (0, 0) if edge is None else self._next_tags(edge, next_input)
        self._held.append((branch, residual, residual_out, next_input, codes))
        split = min(
            BESIDE_SPLIT if m <= BESIDE_ROWS else MAX_SPLIT,
            1 << max(0, max(0, NUM_CUS // m - 1).bit_length() - 1),
        )
        groups = m * (1 + split)
        if branch is None:
            groups = m
        elif name == "owners1":
            mine = (m - self.rank + WORLD - 1) // WORLD
            groups = m - (-(m - mine) // 3)
        tensors = (residual, residual_out, *weights, next_input)
        args = struct.pack(
            "<10QiffiiiQQi4xQ",
            0 if branch is None else branch.data_ptr(),
            box,
            self.uses.data_ptr(),
            *(0 if x is None or x.is_meta else x.data_ptr() for x in tensors),
            *(self.rank, eps, post_eps, m, split, tags[1], tags[0], before, before_number),
            0 if codes is None else codes.data_ptr(),
        )
        self._launch(name, args, groups, branch is None)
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


class Boundary:
    """The boundaries behind the two halves of a layer, for `stages.py`."""

    def __init__(self, comm: OneHopBoundary, stages) -> None:
        self.comm, self.stages = comm, stages
        self.new_step = comm.new_step
        self.words = os.environ.get("VLLM_MUSE_BOUNDARY_WORDS") != "0"

    def own_words(self, partial) -> bool:
        if not self.words or partial.x is not None or partial.crossing != FEED_FORWARD:
            return False
        kernels, rows = self.stages.kernels, partial.rows
        dense, experts = kernels.get("dense"), kernels.get("experts")
        return (
            rows <= OWN_WORDS_ROWS
            and experts is not None
            and experts.lays_marks(partial.layer + 1, rows)
            and dense is not None
            and dense.arrival is not None
            and "attention" in kernels
        )

    def refusal(self, crossing: int, rows: int) -> str | None:
        return None if rows <= MAX_ROWS else f"more than {MAX_ROWS} rows"

    def __call__(self, partial, stream, weights) -> tuple[Rows, torch.Tensor]:
        w, edge, own = weights, partial.crossing - 1, False
        factors = (w.post, w.beta, w.alpha, w.following, w.following_eps, w.post_eps)
        if partial.x is None:
            own = self.own_words(partial)
            stream, x = self.comm.receive(stream, *factors, edge, own)
        else:
            stream, x = self.comm(partial.x, stream, *factors, edge)
        tags, number, _ = self.comm.gate_of(x)
        if own:
            logger.info_once("Muse boundary: codes behind the experts are their own marks")
        return Rows(x, tags, number, codes=self.comm.codes, own_words=own), stream


def prepare(model, stages) -> Boundary | None:
    if any(w.post is not None and not w.post_first for w in stages.weights.values()):
        return None
    group = get_tp_group()
    comm = OneHopBoundary(group.rank_in_group, group.cpu_group, model.norm.weight.device)
    return Boundary(comm, stages)
