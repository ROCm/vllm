# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Boundaries behind the two halves of a layer when row g belongs to rank g % 4: the owner adds
the row's parts, applies norm and residual and hands the row on."""

import ctypes
import functools
import struct
from collections.abc import Iterator
from typing import NamedTuple

import torch
import torch.distributed as dist

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _UNCACHED, _check, _hip, _IpcHandle, compile_hip

from ..stages import Rows, tag_set
from . import boundary_gfx1250 as exchange
from . import dense_fp8_gfx1250 as dense

H, SIZE, WORLD, TOP_K = 8192, 4096, 4, 8
MAX_ROWS, OWN_ROWS = 512, 128
ROW = H + H // 32

_HEAD = exchange._SOURCE[: exchange._SOURCE.index("// PLAIN: a pre-norm")]
_SOURCE = (
    _HEAD
    + r"""
#ifndef DELAY
#define DELAY
#endif
typedef int i2 __attribute__((vector_size(8)));
constexpr int D = 4096, OWNB = D * 2;
constexpr v4 ONES{~0u, ~0u, ~0u, ~0u};
__device__ inline int owned(int rows, int me) { return (rows - me + W - 1) / W; }
__device__ inline int not_mine(int a, int me) { return a / (W - 1) * W + a % (W - 1) + (a % (W - 1) >= me); }
__device__ inline v4 load4(const char *p) {
  v4 v;
  asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SE" : "=v"(v) : "v"(p) : "memory");
  return v;
}
__device__ inline int block_of(v4 v, i2 &c) {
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
  c = (i2)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, v), __uint_as_float((unsigned)max(scale, 1) << 23));
  c[0] = c[0] == -1 ? 0x7f7f7f7f : c[0], c[1] = c[1] == -1 ? 0x7f7f7f7f : c[1];
  return scale;
}
__device__ inline int set_of(const unsigned *uses) { return *uses & 1; }
__device__ inline void done_with(unsigned *uses, int groups) {
  if (threadIdx.x || __hip_atomic_fetch_add(uses + 32, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != (unsigned)groups - 1) return;
  __hip_atomic_store(uses + 32, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_fetch_add(uses, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
struct Weights { const f4 *pw, *bc, *rc, *nw; };
extern "C" __global__ __launch_bounds__(NT) void own_sum(
    const v4 *x, char *const *box, const f4 *stream, f4 *stream_out, Weights weights, v4 *next, char *codes, unsigned *tags, const unsigned *there, int me, int rows, int number, int since, int each, float eps, float post_eps, int apart) {
  PREFETCH_CODE(sum_send);
  constexpr int MOST = 8, L = H / 8;
  __shared__ f4 part[NW];
  __shared__ v4 lds[MOST * L];
  const int t = threadIdx.x, group = blockIdx.x, mine = owned(rows, me), away = rows - mine, senders = x ? (away + each - 1) / each : 0;
  char *buf[W];
#pragma unroll
  for (int r = 0; r < W; r++) buf[r] = box[r];
  if (group < senders) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < each; i++) {
      const int a = group * each + i;
      if (a < away)
#pragma unroll
        for (int p = 0; p < 2; p++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&x[(size_t)not_mine(a, me) * L + t + p * NT], (li4 *)&lds[i * L + t + p * NT], 0, 0);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    lds_to_stores(&lds[t & ~31]);
    DELAY
#pragma clang loop unroll(disable)
    for (int i = 0; i < each; i++) {
      const int a = group * each + i;
      if (a >= away) continue;
      const int g = not_mine(a, me);
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const v4 v = lds[i * L + t + p * NT];
        char *at = buf[g % W] + ((size_t)(g / W) * W + me) * ROWB + (t + p * NT) * 16;
        if (__builtin_expect(gap(v), 0)) put(at, sendable(v));
        else __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)at, (li4 *)&lds[i * L + t + p * NT], 0, 24);
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    return;
  }
  const int b = group - senders;
  const size_t row = (size_t)b * L;
  Norms lane;
  lane.weights(weights.pw, weights.bc, weights.rc, weights.nw, t);
  Deadline wait;
  if (there && t % 32 == 0)
    while (tag_load(there + b * apart * 32) != (unsigned)since) wait.check();
  {
    v4 v[4];
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = load4((const char *)&(stream + row * 2 * apart)[(t + (k >> 1) * NT) * 2 + (k & 1)]);
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
    f4 r[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { asm volatile("" : "+v"(v[k])); r[k] = __builtin_bit_cast(f4, v[k]); }
    lane.residual(r);
  }
  char *const slot = buf[me] + (size_t)b * W * ROWB + t * 16;
  v4 in[8];
#pragma unroll
  for (int k = 0; k < 8; k++) in[k] = x && k / 2 == me ? sendable(x[((size_t)b * W + me) * L + t + k % 2 * NT]) : ONES;
  for (;;) {
    unsigned open[8], top[8], most = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) asm volatile("" : "+v"(in[k]));
#pragma unroll
    for (int k = 0; k < 8; k++) top[k] = max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)), most = max(most, top[k]);
    if (!__builtin_amdgcn_ballot_w32(most == ~0u)) break;
#pragma unroll
    for (int k = 0; k < 8; k++) open[k] = __builtin_amdgcn_ballot_w32(top[k] == ~0u);
    wait.check();
    ask(in, slot, open);
  }
  float f[16];
  v4 v[2];
#pragma unroll
  for (int p = 0; p < 2; p++) added(in + p, f + p * 8);
  lane.apply(f, v, eps, post_eps, part);
  i2 c[2];
  int scale[2];
#pragma unroll
  for (int p = 0; p < 2; p++) scale[p] = block_of(v[p], c[p]);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    *(i2 *)(codes + (size_t)b * H + (t + p * NT) * 8) = c[p];
    codes[(size_t)mine * H + b * (H / 32) + (t + p * NT) / 4] = scale[p];
    asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + row + t + p * NT), "v"(v[p]) : "memory");
  }
  DELAY
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (!t) tag_store(tags + b * 32, number);
#pragma unroll
  for (int k = 0; k < 4; k++) stream_out[row * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{f[4 * k], f[4 * k + 1], f[4 * k + 2], f[4 * k + 3]};
#pragma unroll
  for (int k = 0; k < 8; k++) if (!x || k / 2 != me) put(slot + k / 2 * ROWB + k % 2 * NT * 16, ONES);
}
struct Sum {
  const char *y;
  const int *row_of;
  const float *coef;
  const float *factor;
  char *const *box;
  unsigned *uses;
  float eps;
  int rows, me;
  char *codes, *scales, *hist;
  const int *routes;
};
__device__ __forceinline__ void lay_marks(const Sum &p, int w) {
  constexpr unsigned NO_CODES = 0x88888888u;
  const int l = threadIdx.x % 32, codes = *p.routes * 4, lines = (*p.routes + 7) / 8;
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * 8 + w; i <= codes + 2 * lines; i += p.rows * 8) {
    const int k = i - codes;
    char *const at = k < 0 ? p.codes + i * 512l : k < 2 * lines ? p.scales + (k % 2 * p.rows + k / 2) * 512l : p.hist;
    const unsigned v = k < 0 ? NO_CODES : ~0u;
    ((v4 *)at)[l] = v4{v, v, v, v};
  }
}
extern "C" __global__ __launch_bounds__(256) void sum_send(const char *y, const int *row_of, const float *coef, const float *factor, char *const *box, unsigned *uses, float eps, int rows, int me, char *codes, char *scales, char *hist, const int *routes) {
  constexpr int TOPK = 8, WAVES = 8;
  __shared__ float part[TOPK][WAVES];
  const int g = blockIdx.x, t = threadIdx.x, l = t % 32, w = __builtin_amdgcn_readfirstlane(t / 32), first = w * 64 + l;
  f4 f[4];
  const int at_ = row_of[g * TOPK + l % 8];
  const float c_ = coef[g * TOPK + l % 8];
  const unsigned use = __hip_atomic_load(uses, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  char *const both[2] = {box[g % W], box[W + g % W]};
#pragma unroll
  for (int i = 0; i < 4; i++) f[i] = ((const f4 *)factor)[(first + i / 2 * 32) * 2 + i % 2];
  PREFETCH_CODE(own_codes);
  unsigned mask = __builtin_amdgcn_ballot_w32(l < TOPK && at_ >= 0);
  const int m = __builtin_popcount(mask);
  int at[TOPK];
  float c[TOPK], z[TOPK][16];
  v4 v[TOPK][2];
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    const int j = __builtin_ctz(mask | 1u << 31);
    mask &= mask - 1;
    at[k] = __builtin_amdgcn_readlane(at_, j);
    c[k] = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(c_), j));
  }
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    if (k >= m) break;
#pragma unroll
    for (int i = 0; i < 2; i++) v[k][i] = *(const v4 *)(y + (size_t)at[k] * OWNB + (first + i * 32) * 16);
  }
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    if (k >= m) break;
    float s = 0;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const unsigned u[4] = {v[k][i].x, v[k][i].y, v[k][i].z, v[k][i].w};
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const float q = (e & 1 ? hi(u[e / 2]) : lo(u[e / 2])) * f[i * 2 + e / 4][e % 4];
        z[k][i * 8 + e] = q;
        s = fmaf(q, q, s);
      }
    }
    s = wave_sum(s);
    if (l == 0) part[k][w] = s;
  }
  meet();
  float sum[16] = {};
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    if (k >= m) break;
    float s = 0;
#pragma unroll
    for (int i = 0; i < WAVES; i++) s += part[k][i];
    s = c[k] * __builtin_amdgcn_rsqf(s * (1.f / D) + eps);
#pragma unroll
    for (int e = 0; e < 16; e++) sum[e] = fmaf(z[k][e], s, sum[e]);
  }
  DELAY
  char *const to = both[use & 1] + ((size_t)(g / W) * W + me) * OWNB + first * 16;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const float *q = sum + i * 8;
    put(to + i * 512, sendable(v4{pack(q[0], q[1]), pack(q[2], q[3]), pack(q[4], q[5]), pack(q[6], q[7])}));
  }
  asm volatile("" : : "v"(use));
  meet();
  done_with(uses, rows + owned(rows, me));
  if (codes) lay_marks({y, row_of, coef, factor, box, uses, eps, rows, me, codes, scales, hist, routes}, w);
}
extern "C" __global__ __launch_bounds__(256) void own_codes(char *const *box, unsigned *uses, char *codes, unsigned *tags, int me, int rows, int number) {
  PREFETCH_CODE(norm_share);
  const int b = blockIdx.x, t = threadIdx.x, first = t / 32 * 64 + t % 32, mine = owned(rows, me);
  char *const slot = box[set_of(uses) * W + me] + (size_t)b * W * OWNB + first * 16;
  v4 in[8] = {ONES, ONES, ONES, ONES, ONES, ONES, ONES, ONES};
  Deadline wait;
  for (;;) {
    unsigned open[8], top[8], most = 0, all;
#pragma unroll
    for (int k = 0; k < 8; k++) asm volatile("" : "+v"(in[k]));
#pragma unroll
    for (int k = 0; k < 8; k++) top[k] = max(max(in[k].x, in[k].y), max(in[k].z, in[k].w)), most = max(most, top[k]);
    if (!__builtin_amdgcn_ballot_w32(most == ~0u)) break;
#pragma unroll
    for (int k = 0; k < 8; k++) open[k] = __builtin_amdgcn_ballot_w32(top[k] == ~0u);
    wait.check();
    v4 *const o = in;
    const char *const at = slot;
    asm volatile("s_mov_b32 %[all], exec_lo\n\t" ASK(0, 0) ASK(1, 512) ASK(2, 8192) ASK(3, 8704) ASK(4, 16384) ASK(5, 16896) ASK(6, 24576) ASK(7, 25088)
                 "s_mov_b32 exec_lo, %[all]\n\ts_wait_loadcnt 0x0"
                 : [all] "=&s"(all), PACK(0), PACK(1), PACK(2), PACK(3), PACK(4), PACK(5), PACK(6), PACK(7)
                 : [at] "v"(at), MASK(0), MASK(1), MASK(2), MASK(3), MASK(4), MASK(5), MASK(6), MASK(7)
                 : "memory", "scc");
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    float f[8];
    added(in + i, f);
    i2 c;
    const int scale = block_of(v4{pack(f[0], f[1]), pack(f[2], f[3]), pack(f[4], f[5]), pack(f[6], f[7])}, c), at = first + i * 32;
    *(i2 *)(codes + (size_t)b * D + at * 8) = c;
    codes[(size_t)mine * D + b * (D / 32) + at / 4] = scale;
  }
  DELAY
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (!t) tag_store(tags + b * 32, number);
#pragma unroll
  for (int k = 0; k < 8; k++) put(slot + k / 2 * OWNB + k % 2 * 512, ONES);
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  done_with(uses, rows + mine);
}
struct Share {
  char *x, *const *next, *const *tap;
  const f4 *stream; f4 *stream_out;
  Weights weights;
  unsigned *tags;
  int me, rows, number;
  float eps, post_eps;
};
template <bool TAP> __device__ __forceinline__ void share(const Share &p_) {
  const int b = blockIdx.x;
  asm volatile("" : : "s"(b));
  const auto [x, next, tap, stream, stream_out, weights, tags, me, rows, number, eps, post_eps] = p_;
  constexpr int PACKS = (H + H / 32) / 16;
  __shared__ f4 part[NW];
  __shared__ v4 lds[PACKS], whole[TAP ? H / 4 : 1];
  const int t = threadIdx.x, g = b * W + me;
  const size_t row = (size_t)b * (H / 4);
  char *const from = x + (size_t)b * ROWB + t * 16;
  v4 in[2];
  Norms lane;
  lane.weights(weights.pw, weights.bc, weights.rc, weights.nw, t);
  {
    v4 v[4];
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = load4((const char *)&(stream + row)[(t + (k >> 1) * NT) * 2 + (k & 1)]);
#pragma unroll
    for (int p = 0; p < 2; p++) in[p] = load4(from + p * NT * 16);
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
    f4 r[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { asm volatile("" : "+v"(v[k])); r[k] = __builtin_bit_cast(f4, v[k]); }
    lane.residual(r);
  }
  char *to[W];
#pragma unroll
  for (int d = 0; d < W; d++) to[d] = next[(me + 1 + d) % W];
  char *tapped[W] = {};
  if (TAP)
#pragma unroll
    for (int d = 0; d < W; d++) tapped[d] = tap[(me + 1 + d) % W] + (size_t)g * H * 4;
  Deadline wait;
  for (;;) {
    asm volatile("" : "+v"(in[0]), "+v"(in[1]));
    if (!__builtin_amdgcn_ballot_w32(gap(in[0]) || gap(in[1]))) break;
    wait.check();
#pragma unroll
    for (int p = 0; p < 2; p++) in[p] = load4(from + p * NT * 16);
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
  }
  float f[16];
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const unsigned w[4] = {in[p].x, in[p].y, in[p].z, in[p].w};
#pragma unroll
    for (int k = 0; k < 4; k++) f[p * 8 + 2 * k] = lo(w[k]), f[p * 8 + 2 * k + 1] = hi(w[k]);
  }
  v4 v[2];
  lane.apply(f, v, eps, post_eps, part);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    i2 c;
    const int scale = block_of(v[p], c), at = t + p * NT;
    ((i2 *)lds)[at] = c;
    ((unsigned char *)&lds[H / 16])[at / 4] = scale;
  }
  if (TAP)
#pragma unroll
    for (int k = 0; k < 4; k++) ((f4 *)whole)[(t + (k >> 1) * NT) * 2 + (k & 1)] = f4{f[4 * k], f[4 * k + 1], f[4 * k + 2], f[4 * k + 3]};
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  meet();
  lds_to_stores(&lds[t & ~31]);
  if (TAP) {
#pragma unroll
    for (int d = 0; d < W; d++) {
#pragma unroll
      for (int k = 0; k < 4; k++) __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(tapped[d] + (t + k * NT) * 16), (li4 *)&whole[t + k * NT], 0, 24);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
  }
  DELAY
#pragma unroll
  for (int d = 0; d < W; d++) {
    __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(to[d] + (size_t)g * H + t * 16), (li4 *)&lds[t], 0, 24);
    if (t < H / 512) __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(to[d] + (size_t)rows * H + g * (H / 32) + t * 16), (li4 *)&lds[H / 16 + t], 0, 24);
  }
#pragma unroll
  for (int k = 0; k < 4; k++) stream_out[row + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{f[4 * k], f[4 * k + 1], f[4 * k + 2], f[4 * k + 3]};
#pragma unroll
  for (int p = 0; p < 2; p++) *(v4 *)(from + p * NT * 16) = ONES;
  __builtin_amdgcn_s_wait_asynccnt(0);
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (!t) tag_store(tags + b * 32, number);
}
extern "C" __global__ __launch_bounds__(NT) void norm_share(Share p) {
  PREFETCH_CODE(share_tap);
  share<false>(p);
}
extern "C" __global__ __launch_bounds__(NT) void share_tap(Share p) {
  PREFETCH_CODE(lay);
  share<true>(p);
}
extern "C" __global__ __launch_bounds__(256) void lay(char *both, long bytes, unsigned value) {
  PREFETCH_CODE(watch);
  const long waves = gridDim.x * 8;
#pragma clang loop unroll(disable)
  for (long i = blockIdx.x * 8 + threadIdx.x / 32; i * 512 < bytes; i += waves) ((v4 *)(both + i * 512))[threadIdx.x % 32] = v4{value, value, value, value};
}
extern "C" __global__ __launch_bounds__(256) void watch(const char *next, char *last, unsigned *tags, int rows, int number) {
  PREFETCH_CODE(code_end);
  constexpr int BYTES = H + H / 32;
  const int l = threadIdx.x % 32, waves = gridDim.x * 8, w = blockIdx.x * 8 + __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
#ifndef NO_ONES
#pragma clang loop unroll(disable)
  for (int i = w; i * 512l < (long)rows * BYTES; i += waves) ((v4 *)(last + (size_t)i * 512))[l] = ONES;
#endif
  if (!tags) return;
  Deadline wait;
#pragma clang loop unroll(disable)
  for (int row = w; row < rows; row += waves) {
    const char *const at = next + (size_t)row * H + l * 16, *const scales = next + (size_t)rows * H + row * (H / 32) + l % 16 * 16;
#pragma clang loop unroll(disable)
    for (;;) {
      v4 v[17];
#pragma unroll
      for (int i = 0; i < 16; i++) v[i] = load4(at + i * 512);
      v[16] = load4(scales);
      asm volatile("s_wait_loadcnt 0x0" : : : "memory");
      unsigned top = 0;
#pragma unroll
      for (int i = 0; i < 17; i++) {
        asm volatile("" : "+v"(v[i]));
        top = max(max(top, max(v[i].x, v[i].y)), max(v[i].z, v[i].w));
      }
      if (!__builtin_amdgcn_ballot_w32(top == ~0u)) break;
      wait.check();
    }
    if (!l) tag_store(tags + row * 32, number);
  }
}
CODE_END
"""
)
SENDERS = 48
KERNELS = {"own_sum": 512, "sum_send": 256, "own_codes": 256, "norm_share": 512, "share_tap": 512, "lay": 256, "watch": 256}
TAPS = 6


@functools.cache
def _function(name: str, device: int, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE, 0, defines)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class Behind(NamedTuple):
    stream: torch.Tensor
    x: Rows
    tapped: torch.Tensor | None
    held: list[torch.Tensor]


def _view(at: int, size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    storage = torch._C._construct_storage_from_data_pointer(at, device, size)
    return torch.empty(0, dtype=dtype, device=device).set_(storage)


def _unpooler_sets(own: int) -> int:
    return 2 if 24 < own <= 32 or own > 80 else 1


class OwnedRows:
    """Memory and launches of one rank."""

    def __init__(self, rank: int, group, device: torch.device, defines: tuple[str, ...] = ()) -> None:
        self.rank, self.device, self.defines = rank, device, defines
        parts = OWN_ROWS * WORLD * H * 2
        sums, nexts = parts // 2, MAX_ROWS * ROW
        self._parts, _ = self._sets(parts, _UNCACHED, group)
        self._sums, _ = self._sets(sums, _UNCACHED, group)
        self._nexts, own = self._sets(nexts, 0, group)
        self._next_at = own, own + nexts
        self._next_codes = [_view(at, nexts, torch.uint8, device) for at in self._next_at]
        row = H * 4
        taps = self._memory(TAPS * MAX_ROWS * row, 0, group)
        self._taps = (taps + torch.arange(TAPS)[:, None] * MAX_ROWS * row).to(device)
        self._tapped = _view(int(taps[rank]), TAPS * MAX_ROWS * row, torch.float32, device).view(TAPS, MAX_ROWS, H)
        self._uses = torch.zeros(64, dtype=torch.int32, device=device)
        self.tags = [tag_set(device, 2, 32 * n) for n in (OWN_ROWS, OWN_ROWS, MAX_ROWS, OWN_ROWS)]
        self._stream: tuple[torch.Tensor, int] | None = None
        self.number = 0
        self.sets: int | None = None
        self._turn = [0, 0]
        self._rows = torch.full((OWN_ROWS, H // 2), -1, dtype=torch.int32, device=device)
        for name in KERNELS:
            _function(name, device.index, defines)
        for tiles in (1, 2, 8):
            dense._function(f"dense_unpool_5_{tiles}", device.index)
        torch.cuda.synchronize(device)
        if group is not None:
            dist.barrier(group=group)

    def _sets(self, size: int, flags: int, group) -> tuple[torch.Tensor, int]:
        at = self._memory(2 * size, flags, group)
        return torch.stack([at, at + size]).to(self.device), int(at[self.rank])

    def begin(self) -> None:
        self._turn, self._stream = [0, 0], None
        self._launch("lay", "<QqI4x", (self._next_at[0], 2 * MAX_ROWS * ROW, 0xFFFFFFFF), 256, False)

    def _memory(self, size: int, flags: int, group) -> torch.Tensor:
        hip, ptr = _hip(), ctypes.c_void_p()
        _check(hip.hipExtMallocWithFlags(ctypes.byref(ptr), size, flags), "memory for rows")
        _check(hip.hipMemsetD32(ptr, -1, size // 4), "marks")
        torch.cuda.synchronize(self.device)
        handle = _IpcHandle()
        _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "IPC handle")
        handles: list = [None] * WORLD
        raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
        dist.all_gather_object(handles, raw, group=group)
        found = []
        for r, theirs in enumerate(handles):
            p = ctypes.c_void_p(ptr.value)
            if r != self.rank:
                peer = _IpcHandle.from_buffer_copy(theirs)
                _check(hip.hipIpcOpenMemHandle(ctypes.byref(p), peer, 1), "IPC open")
            found.append(p.value)
        return torch.tensor(found, dtype=torch.int64)

    def owned(self, rows: int) -> int:
        return len(range(self.rank, rows, WORLD))

    def _tag(self, kind: int, turn: int) -> tuple[torch.Tensor, int]:
        self.number = self.number % 0x7FFFFFFF + 1
        return self.tags[kind][turn], self.number

    def _launch(self, name: str, layout: str, args, groups: int, any_order: bool) -> None:
        data = struct.pack(layout, *(dense._address(a) if isinstance(a, torch.Tensor) else a or 0 for a in args))
        buf, size = ctypes.create_string_buffer(data, len(data)), ctypes.c_size_t(len(data))
        extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
        fn, threads = _function(name, self.device.index, self.defines), KERNELS[name]
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = _hip().hipExtModuleLaunchKernel(
            fn, groups * threads, 1, 1, threads, 1, 1, 0, stream, None, ctypes.addressof(extra), None, None, int(any_order)
        )
        _check(rc, name)

    def outbox(self) -> int:
        return self._parts[self._turn[0]].data_ptr()

    def own_sum(
        self, x, stream, weights, eps: float, post_eps: float, rows=0, there=None, beside=False
    ) -> tuple[torch.Tensor, Rows]:
        rows, turn = rows or x.shape[0], self._turn[0]
        mine = self.owned(rows)
        assert WORLD <= rows <= MAX_ROWS and stream.shape in ((mine, H), (rows, H))
        assert x is None or x.shape == (rows, H) and x.dtype == torch.bfloat16 and x.is_contiguous()
        apart, held = (1, stream) if stream.shape[0] == mine else (WORLD, stream[self.rank :])
        self._turn[0] = 1 - turn
        since, each, senders = (None, 0), 0, 0
        if x is not None:
            each = min(8, max(3, -(-(rows - mine) // SENDERS)))
            senders = -(-(rows - mine) // each)
        else:
            since = self._stream if there is None else (there.tags[32 * self.rank :], there.number)
        out = torch.empty(mine, H, dtype=torch.float32, device=self.device)
        following = torch.empty(mine, H, dtype=torch.bfloat16, device=self.device)
        codes = torch.empty(mine * ROW, dtype=torch.uint8, device=self.device)
        tags, number = self._tag(0, turn)
        pointers = x, self._parts[turn], held, out, *weights, following, codes, tags, since[0]
        args = *pointers, self.rank, rows, number, since[1], each, eps, post_eps, apart
        self._launch("own_sum", "<12Q5i2fi", args, senders + mine, beside or x is None)
        return out, Rows(following, tags, number, codes=codes)

    def behind_experts(self, *args, tap: int | None = None, marks=None, tagged: bool = True) -> "Behind":
        *_, result = self._behind_experts(*args, tap=tap, marks=marks, tagged=tagged)
        return result

    def _behind_experts(
        self, y, row_of, coef, factor, expert_eps: float, unpool, stream, weights, eps: float, post_eps: float, tap=None, marks=None, tagged=True
    ) -> Iterator:
        rows, turn = row_of.shape[0], self._turn[1]
        mine = self.owned(rows)
        assert WORLD <= rows <= MAX_ROWS and stream.shape == (mine, H)
        self._turn[1] = 1 - turn
        args = y, row_of, coef, factor, self._sums, self._uses, expert_eps, rows, self.rank
        self._launch("sum_send", "<6Qf2i4x4Q", (*args, *(marks or (None,) * 4)), rows, False)
        yield None
        pooled = torch.empty(mine * (SIZE + SIZE // 32), dtype=torch.uint8, device=self.device)
        tags, number = self._tag(1, turn)
        args = self._sums, self._uses, pooled, tags, self.rank, rows, number
        self._launch("own_codes", "<4Q3i4x", args, mine, True)
        x = Rows(pooled, tags, number, codes=pooled)
        dense.unpool(*unpool, x, self._rows[:mine], self.sets or _unpooler_sets(mine))
        out = torch.empty_like(stream)
        taps = None if tap is None else self._taps[tap]
        self._stream = tags, number = self._tag(3, turn)
        args = self._rows, self._nexts[turn], taps, stream, out, *weights, tags, self.rank, rows, number, eps, post_eps
        self._launch("norm_share" if tap is None else "share_tap", "<10Q3i2f4x", args, mine, True)
        yield None
        tags, number = self._tag(2, turn) if tagged else (None, 0)
        args = self._next_at[turn], self._next_at[1 - turn], tags, rows, number
        self._launch("watch", "<3Q2i", args, min(64, -(-rows // 8)), True)
        shape = torch.empty(rows, H, dtype=torch.bfloat16, device="meta")
        x = Rows(shape, tags, number, codes=self._next_codes[turn][: rows * ROW], own_words=True)
        yield Behind(out, x, None if tap is None else self._tapped[tap, :rows], [pooled, stream])
