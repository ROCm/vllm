# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Window attention (2,048 keys) for decode steps with FP8 queries, keys and values. A step's plan
is made once for all layers."""

import ctypes
import functools
import os
import struct

import torch

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.request_shares_gfx1250 import SHARES
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON, _launcher

from ..stages import Rows

WINDOW = 2048
MAX_QUERY_LEN = 8
MAX_REQUESTS = 64
PAIRS = 2
GROUPS = 128
_SHARES = ((7, 128), (14, 256), (21, 384), (25, 512), (32, 640), (42, 768), (64, 1088))
FEW, SOME, MANY = 16, 32, 64
AHEAD = 4
_ROOMY = 768
_HEAD_DIM = 64
_PART = 256
PLACES = 2 * GROUPS * PAIRS

FINISH = r"""
__device__ inline float head_sum(float s) {
#pragma unroll
  for (int n = 8; n; n >>= 1) s += __shfl_xor(s, n, 32);
  return s;
}
struct U2 { int a, b; };
struct Output { char *out, *codes; int rows, heads; };
__device__ inline void encode(u2 o, int &code, int &scales) {
  const int l = threadIdx.x % 32;
  int top = max(max((int)(o.x & 0x7fff), (int)(o.x >> 16 & 0x7fff)), max((int)(o.y & 0x7fff), (int)(o.y >> 16 & 0x7fff)));
#pragma unroll
  for (int n = 4; n; n >>= 1) top = max(top, __shfl_xor(top, n, 32));
  const unsigned bits = ((unsigned)top << 16) + 0x1fffffu;
  const int scale = bits >= 0x7f800000u ? 254 : max((int)(bits >> 23 & 0xff) - 8, 0);
  typedef int c2 __attribute__((vector_size(8)));
  const c2 c = (c2)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, u4{o.x, o.y, 0, 0}), __uint_as_float((unsigned)max(scale, 1) << 23));
  code = c[0] == -1 ? 0x7f7f7f7f : c[0];
  scales = l % 8 ? 0 : scale << l;
#pragma unroll
  for (int n = 16; n >= 8; n >>= 1) scales |= __shfl_xor(scales, n, 32);
}
__device__ inline char *scales_at(const Output &to, int row, int head) {
  return to.codes + ((size_t)to.rows * 32 + row) * to.heads * 4 + head * 4;
}
__device__ inline void store_wide(const Output &to, int row, int head, u2 o) {
  const int l = threadIdx.x % 32;
  const size_t at = ((size_t)row * to.heads + head) * 128;
  if (!to.codes) {
    asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"((u2 *)(to.out + at * 2) + l), "v"(o) : "memory");
    return;
  }
  int code, scales;
  encode(o, code, scales);
  asm volatile("global_store_b32 %0, %1, off scope:" HAND : : "v"((unsigned *)(to.codes + at) + l), "v"(code) : "memory");
  if (!l) asm volatile("global_store_b32 %0, %1, off scope:" HAND : : "v"(scales_at(to, row, head)), "v"(scales) : "memory");
}
template <int T> __device__ inline void store_wides(const Output &to, int row, int head, const u2 (&o)[T]) {
  if (T == 1 || !to.codes) {
#pragma unroll
    for (int i = 0; i < T; i++) store_wide(to, row, head + i, o[i]);
    return;
  }
  const int l = threadIdx.x % 32;
  int code[T + 1], scales[T + 1];
#pragma unroll
  for (int i = 0; i < T; i++) encode(o[i], code[i], scales[i]);
  const bool upper = l >= 16, second = l % 16 >= 8;
#pragma unroll
  for (int i = 0; i + 1 < T; i += 2) {
    int two[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const unsigned pick = k ? 0xfdb97531u : 0xeca86420u;
      const int a = __builtin_amdgcn_permlane16(code[i], code[i], pick, pick, true, true), ax = __builtin_amdgcn_permlanex16(code[i], code[i], pick, pick, true, true);
      const int b = __builtin_amdgcn_permlane16(code[i + 1], code[i + 1], pick, pick, true, true), bx = __builtin_amdgcn_permlanex16(code[i + 1], code[i + 1], pick, pick, true, true);
      two[k] = upper ? (second ? b : bx) : (second ? ax : a);
    }
    asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"((u2 *)(to.codes + ((size_t)row * to.heads + head + i) * 128) + l), "v"(__builtin_bit_cast(u2, U2{two[0], two[1]})) : "memory");
  }
  if (l) return;
  if (T == 2) asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"(scales_at(to, row, head)), "v"(__builtin_bit_cast(u2, U2{scales[0], scales[1]})) : "memory");
  else asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(scales_at(to, row, head)), "v"(u4{(unsigned)scales[0], (unsigned)scales[1], (unsigned)scales[T - 2], (unsigned)scales[T - 1]}) : "memory");
}
__device__ inline f4 opened(u2 gate) {
  f4 z{lo(gate.x), hi(gate.x), lo(gate.y), hi(gate.y)};
#pragma unroll
  for (int i = 0; i < 4; i++) z[i] = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(z[i] * -1.4426950408889634f));
  return z;
}
__device__ inline float quotient(float a, float b) {
  const float r = __builtin_amdgcn_rcpf(b), q = a * r;
  return __builtin_fmaf(__builtin_fmaf(-b, q, a), r, q);
}
__device__ inline u2 finished(f4 acc, float s, f4 gate, float v_scale, float eps) {
  acc *= quotient(v_scale, s);
  acc *= __builtin_amdgcn_rsqf(head_sum(acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w) / D + eps);
  acc *= gate;
  return u2{pack(acc.x, acc.y), pack(acc.z, acc.w)};
}
__device__ inline void finish(const Output &to, int row, int head, f4 acc, float s, u2 gate, float v_scale, float eps) {
  store_wide(to, row, head, finished(acc, s, opened(gate), v_scale, eps));
}
struct Arrival { const unsigned *tags; unsigned number; int marked; };
__device__ inline void wait_rows(const Arrival &a, int from, int to) {
  if (!a.tags) return;
  const int row = from + (int)(threadIdx.x % 32);
  Deadline wait;
#pragma clang loop unroll(disable)
  for (;;) {
    const unsigned tag = row < to ? tag_load(a.tags + row * 32) : a.number;
    if (!__ballot(tag != a.number)) return;
    wait.check();
  }
}
__device__ inline void fill_ones(char *ones, int lines, int groups, int waves) {
  if (!ones) return;
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * waves + (int)__builtin_amdgcn_readfirstlane(threadIdx.x / 32); i < lines; i += groups * waves)
    ((u4 *)(ones + (size_t)i * 512))[threadIdx.x % 32] = u4{MARK, MARK, MARK, MARK};
}
"""

_SOURCE = "#define CODE_WAVES 8\n" + COMMON.replace("constexpr int D = 128;", "constexpr int D = 64;") + FINISH + r"""
constexpr int WIDE = 2 * D, H = 2, W = 2048, PAIRS = 2, HEADS = 16, NW = 8, PK = 17, QP = 9;
constexpr int COLS = 4 * WIDE * (HEADS / 2 + 1), PLACES = 512, PART = 256;
typedef float f2 __attribute__((ext_vector_type(2)));
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i8 __attribute__((vector_size(32)));
typedef int i16 __attribute__((vector_size(64)));
typedef __attribute__((address_space(3))) u4 lu4;
typedef __attribute__((address_space(3))) i2 li2;
typedef __attribute__((address_space(3))) float lfloat;
typedef const __attribute__((address_space(4))) int cint;
typedef const __attribute__((address_space(4))) long clong;
typedef const __attribute__((address_space(4))) float cfloat;
constexpr unsigned EMPTY = 0xffffffffu;
constexpr int ROOMY = 768;
#define FENCE __builtin_amdgcn_sched_barrier(0)
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x64_fp8_fp8(a, b, 0, c, 0, 0)
#define SCALED(a, b, kb, c) __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, a, 0, b, 0, c, 0, 0, 0x7f7f7f7f, 0, 0, kb, 0, 0)
#ifndef FORM
#define FORM 0
#endif
typedef _Float16 h16 __attribute__((vector_size(32)));
typedef _Float16 h2 __attribute__((vector_size(4)));
__device__ inline h16 widen(u4 raw) {
  int o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = (int)__builtin_amdgcn_cvt_pk_f16_fp8((short)(raw[i / 2] >> i % 2 * 16));
  return __builtin_bit_cast(h16, i8{o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]});
}
#define MMA16(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_f16(0, a, 0, b, 0, c, 0, 0)
__device__ inline int uni(int x) { return (int)__builtin_amdgcn_readfirstlane(x); }
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline unsigned fp8(float f) {
  const unsigned bits = __builtin_bit_cast(unsigned, f), sign = bits >> 24 & 0x80;
  const float a = fminf(__builtin_fabsf(f), 448.f);
  unsigned b = __builtin_bit_cast(unsigned, a);
  if (a < 0x1p-6f) b = __builtin_bit_cast(unsigned, a + 16384.f) - 0x46800000u;
  else b = (b - (120u << 23) + 0x7ffffu + (b >> 20 & 1)) >> 20;
  return b | sign;
}
__device__ inline unsigned fp8x4(const float *v, float by) {
  return fp8(v[0] * by) | fp8(v[1] * by) << 8 | fp8(v[2] * by) << 16 | fp8(v[3] * by) << 24;
}
__device__ inline void lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier_signal(-1);
  __builtin_amdgcn_s_barrier_wait(-1);
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline int piece(int lane) { return lane / 8 * 64 + lane % 8 * 4; }
__device__ inline float *sums(float *part) { return part + (size_t)PLACES * 64 * PART; }
typedef int v4s __attribute__((vector_size(16)));
typedef int v8s __attribute__((vector_size(32)));
__device__ inline void load_keys(const char *from, unsigned to, int rows, int token) {
  const unsigned long long at = (unsigned long long)from;
  const v4s where = {1, uni(to), uni((int)at), uni((int)((unsigned)(at >> 32) | 1u << 31))};
  const v8s shape = {3 << 25 | 5 << 22 | 1 << 20, 256 << 16, uni(rows) << 16, 256 << 16, uni(rows), uni(token), 0, 0};
  asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 th:TH_LOAD_NT\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
__device__ inline void load_half_rows(const char *from, unsigned to, int rows, int token) {
  const unsigned long long at = (unsigned long long)from;
  const v4s where = {1, uni(to), uni((int)at), uni((int)((unsigned)(at >> 32) | 1u << 31))};
  const v8s shape = {3 << 25 | 4 << 22 | 1 << 20, 128 << 16, uni(rows) << 16, 128 << 16, uni(rows), uni(token), 0, 0};
  asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 th:TH_LOAD_NT\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
struct Request {
  int st, n, old, first;
  int all, shift, page, pad;
  long block, head, token;
  float eps, scale, k_code, v_code, v_scale;
  int unused[45];
  int blocks[64];
  long slots[8];
  char space[448];
  float turn[8][2 * D / 2];
};
static_assert(sizeof(Request) == 3072);
struct Row { int its, st, n, old; };
__device__ inline Row *rows_of(const Request *plan) { return (Row *)(plan + 64); }
struct PlanArgs {
  const int *start, *seq, *table; const long *slots, *pos; const float *rope, *ks, *vs; Request *plan;
  long block, head, token; int page, shift, stride, reqs, rows; float eps, scale;
};
extern "C" __global__ __launch_bounds__(64) void window_plan(PlanArgs p) {
  const int r = blockIdx.x, t = threadIdx.x;
  if (r < p.reqs) {
    const int st = p.start[r], n = p.start[r + 1] - st, old = p.seq[r] - n, first = old >= W ? old - W + 1 : 0;
    Request *q = p.plan + r;
    const float ks = *p.ks, vs = *p.vs;
    if (!t) {
      q->st = st, q->n = n, q->old = old, q->first = first, q->all = old < 0 || !n ? 0 : old - first + n, q->shift = p.shift, q->page = p.page;
      q->block = p.block, q->head = p.head, q->token = p.token, q->eps = p.eps;
      q->scale = p.scale * ks, q->k_code = 1.f / ks, q->v_code = 1.f / vs, q->v_scale = vs;
    }
    const int at = (first >> p.shift) + t;
    q->blocks[t] = old >= 0 && at <= (old + n - 1) >> p.shift ? p.table[(size_t)r * p.stride + at] : 0;
    if (n > 0) {
      long at[8];
#pragma unroll
      for (int i = 0; i < 8; i++) at[i] = p.pos[st + min(i, n - 1)];
      float turn[8];
#pragma unroll
      for (int i = 0; i < 8; i++) turn[i] = p.rope[at[i] * D + t];
#pragma unroll
      for (int i = 0; i < 8; i++) if (i < n) q->turn[i][t] = turn[i];
      if (t < n && t < 8) q->slots[t] = p.slots[st + t];
    }
    for (int i = t; old >= 0 && i < n; i += 64) rows_of(p.plan)[st + i] = Row{r, st, n, old};
  }
  if (!r) {
    const int real = p.start[p.reqs];
    for (int i = t; i < p.rows; i += 64) if (i >= real) rows_of(p.plan)[i] = Row{-1, 0, 0, -1};
  }
  if (r < p.reqs) {
    const int st = p.start[r], n = p.start[r + 1] - st;
    if (p.seq[r] < n) for (int i = t; i < n; i += 64) rows_of(p.plan)[st + i] = Row{r, st, n, -1};
  }
}
__device__ inline void norm4(u2 raw, f4 turn, float eps, float *v, float by = 1.f) {
  v[0] = lo(raw.x), v[1] = hi(raw.x), v[2] = lo(raw.y), v[3] = hi(raw.y);
  const float r = by * __builtin_amdgcn_rsqf(head_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / D + eps);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const float a = v[2 * i] * r, b = v[2 * i + 1] * r, cs = turn[i], sn = turn[i + 2];
    v[2 * i] = a * cs - b * sn, v[2 * i + 1] = a * sn + b * cs;
  }
}
typedef unsigned short s2_ __attribute__((ext_vector_type(2)));
template <int N> __device__ inline bool any_marked(const u2 (&raw)[N]) {
  s2_ top[2 * N];
#pragma unroll
  for (int i = 0; i < 2 * N; i++) top[i] = __builtin_bit_cast(s2_, i % 2 ? raw[i / 2].y : raw[i / 2].x);
#pragma unroll
  for (int n = 2 * N; n > 1; n = (n + 1) / 2)
#pragma unroll
    for (int i = 0; i < n / 2; i++) top[i] = __builtin_elementwise_max(top[i], top[n - 1 - i]);
  return __builtin_elementwise_max(top[0].x, top[0].y) == 0xffff;
}
template <int N, class At> __device__ inline void load_lines(const char *qkv, int marked_too, u2 (&raw)[N], At at) {
  Deadline wait;
#pragma clang loop unroll(disable)
  for (;;) {
#pragma unroll
    for (int i = 0; i < N; i++) {
      const long a = at(i);
      raw[i] = a < 0 ? u2{0, 0} : get_dev(qkv + a * 2 + threadIdx.x % 32 * 8);
    }
    if (!marked_too || !__ballot(any_marked(raw))) return;
    wait.check();
  }
}
__device__ inline u2 weights8(f8 x, int two_to) {
#if FORM == 1
#pragma unroll
  for (int e = 0; e < 8; e++) x[e] = __builtin_amdgcn_exp2f(x[e]);
  const auto o = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(x, __uint_as_float((unsigned)two_to << 23));
  return u2{(unsigned)o[0], (unsigned)o[1]};
#else
  unsigned o[2] = {0, 0};
#pragma unroll
  for (int e = 0; e < 8; e++) o[e / 4] = __builtin_amdgcn_cvt_pk_u8_f32((x[e] - (float)(two_to - 127)) * 8.f + 56.f, e % 4, o[e / 4]);
  return u2{o[0], o[1]};
#endif
}
extern __shared__ u4 lds[];
constexpr int KP = 9, SLOTS = W + 16;
template <int S> struct Chunk {
  i8 keys[S], values[4];
  __device__ __attribute__((always_inline)) inline void load(const u4 *ring, int c, int l) { load_keys(ring, c, l), load_values(ring, c, l); }
  __device__ __attribute__((always_inline)) inline void load_keys(const u4 *ring, int c, int l) {
    const int lane = l % 16, half = l / 16;
    const char *chunk = (const char *)(ring + c * 64 * KP);
#pragma unroll
    for (int s = 0; s < S; s++) {
      const u4 *b = (const u4 *)(chunk + (s * 16 + lane) * KP * 16 + half * 32);
      keys[s] = __builtin_bit_cast(i8, U4{b[0], b[1]});
    }
  }
  __device__ __attribute__((always_inline)) inline void load_values(const u4 *ring, int c, int l) {
    const char *column = (const char *)(ring + c * 64 * KP) + D + (l / 16 * 8 + (l & 3) + (l >> 3 & 1) * 4) * KP * 16 + (l & 4) * 2;
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const i2 v = s >= S ? i2{0, 0} : __builtin_amdgcn_ds_load_tr8_b64_v2i32((li2 *)(column + s * 16 * KP * 16 + d * 16));
        values[d][s * 2] = v.x, values[d][s * 2 + 1] = v.y;
      }
  }
};
template <int S> struct Scores { f8 of[S]; };
template <int T> struct Weights { i16 of[T]; int power[T]; };
template <int S> __device__ inline float largest(const f8 (&x)[S]) {
  float v[S * 8];
#pragma unroll
  for (int e = 0; e < S * 8; e++) v[e] = x[e / 8][e % 8];
#pragma unroll
  for (int n = S * 8; n > 1; n = (n + 2) / 3)
#pragma unroll
    for (int i = 0; i < (n + 2) / 3; i++) {
      float top = v[i * 3];
      if (i * 3 + 1 < n) top = fmaxf(top, v[i * 3 + 1]);
      if (i * 3 + 2 < n) top = fmaxf(top, v[i * 3 + 2]);
      v[i] = top;
    }
  return fmaxf(v[0], __shfl_xor(v[0], 16, 32));
}
template <int T, bool AHEAD> __device__ __attribute__((always_inline)) inline void window_whole(
    const char *qkv, char *kv, const Request *plan, char *out, char *codes, int reqs, int rows, const Arrival &arrival, char *ones, int lines, int groups) {
  __shared__ u4 ring[SLOTS * KP];
  __shared__ u4 queries[T][16 * QP];
  __shared__ float added[T][8][16];
  const int w = uni(threadIdx.x / 32), l = threadIdx.x % 32, lane = l % 16, half = l / 16;
  const int id = by_chiplet(blockIdx.x), kh = id >> 2 & 1, h = T == 1 ? id >> 3 & 1 : id & 1;
  const int two = T == 1 ? id & 3 : T == 2 ? id & 2 : 0, r = T == 1 ? id >> 4 : T == 2 ? id >> 3 : (id >> 3) * 2 + (id >> 1 & 1);
  const Output to{out, codes, rows, HEADS};
  const auto &last = *(const __attribute__((address_space(4))) Request *)&plan[reqs - 1];
  const auto others = [&]() __attribute__((always_inline)) {
    fill_ones(ones, lines, groups, 8);
    if (!ones)
#pragma clang loop unroll(disable)
      for (int i = (last.st + last.n) * HEADS + (int)blockIdx.x * 8 + w; i < rows * HEADS; i += groups * 8) store_wide(to, i / HEADS, i % HEADS, u2{0, 0});
  };
  if (r >= reqs) return others();
  const Request &q = plan[r];
  const auto &c_ = *(const __attribute__((address_space(4))) Request *)&q;
  const int blocks[2] = {q.blocks[l], q.blocks[l + 32]};
  const float *turns = q.turn[w] + lane * 2;
  const float2 cs = *(const float2 *)turns, sn = *(const float2 *)(turns + D / 2);
  const f4 turn{cs.x, cs.y, sn.x, sn.y};
  const long to_cache = q.slots[w];
  const float eps = q.eps, k_code = q.k_code, v_code = q.v_code, v_scale = q.v_scale;
  const int st = c_.st, n = c_.n, old = c_.old, first = c_.first, all = c_.all, shift = c_.shift, page = 1 << shift;
  const long block = c_.block, head = c_.head, token = c_.token;
  const float scale = c_.scale;
  const unsigned ring_at = (unsigned)(unsigned long)(__attribute__((address_space(3))) u4 *)ring;
  const char *cache_of = kv + kh * head + h * 2 * D;
  const int olds = all - n, k0 = w * (W / 8), k1 = min(k0 + W / 8, olds);
#pragma clang loop unroll(disable)
  for (int k = k0; k < k1;) {
    const int key = first + k, some = min(min(k1 - k, page - (key & (page - 1))), 64), b = (key >> shift) - (first >> shift);
    const int its = (int)__builtin_amdgcn_readlane(blocks[0], b % 32), later = (int)__builtin_amdgcn_readlane(blocks[1], b % 32);
    load_half_rows(cache_of + (b < 32 ? its : later) * block + (key & (page - 1)) * token, ring_at + k * KP * 16, some, (int)token);
    k = uni(k + some);
  }
  const int end = all > W ? SLOTS : (all + 63) & ~63;
#pragma clang loop unroll(disable)
  for (int i = threadIdx.x; i < (end - all) * 8; i += 256) ring[(all + i / 8) * KP + i % 8] = u4{0, 0, 0, 0};
  others();
  const int wide = kh * 8 + h * 4 + two, row = st + w;
  const bool mine = w < n;
  enum { NONE, EARLY, LATE };
  const auto when = [&](int i) { const int at = (w * 4 + i) * 64; return at >= all ? NONE : at + 64 <= olds ? EARLY : LATE; };
  Chunk<4> held[AHEAD ? 4 : 1];
  if constexpr (AHEAD) {
    asm volatile("s_wait_tensorcnt 0" : : : "memory");
#pragma unroll
    for (int i = 0; i < 4; i++) {
      if (when(i) == EARLY) held[i].load(ring, w * 4 + i, l);
      else held[i] = Chunk<4>{};
    }
  }
  if (mine) wait_rows(arrival, row, row + 1);
  u2 raw[2 * T + 1];
  load_lines(qkv, arrival.marked, raw, [&](int i) -> long {
    if (!mine) return -1;
    const long line = row * (long)COLS;
    if (i == T) return line + (HEADS + kh + half * PAIRS) * WIDE + h * D - half * D;
    return line + (i > T ? HEADS + 2 * PAIRS + wide + i - T - 1 : wide + i) * WIDE;
  });
  if (all > 0 && mine) {
    float v[T + 1][4], own[4] = {lo(raw[T].x), hi(raw[T].x), lo(raw[T].y), hi(raw[T].y)};
#pragma unroll
    for (int i = 0; i <= T; i++) norm4(raw[i], turn, eps, v[i], i < T ? scale : 1.f);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float value = own[e] * v_code, key = bf(v[T][e]) * k_code;
      asm volatile("" : "+v"(value), "+v"(key));
      v[T][e] = fmaxf(fminf(half ? value : key, 448.f), -448.f);
    }
    typedef int c2 __attribute__((vector_size(8)));
    unsigned code[T + 2];
#pragma unroll
    for (int i = 0; i <= T; i += 2) {
      const float *a = v[i], *b = v[min(i + 1, T)];
      const c2 two_ = (c2)__builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(f8{a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]}, 1.f);
      code[i] = two_[0], code[i + 1] = two_[1];
    }
#pragma unroll
    for (int i = 0; i < T; i++) ((unsigned *)&queries[i][(w * 2 + half) * QP])[lane] = code[i];
    ((unsigned *)&ring[(olds + w) * KP])[l] = code[T];
    if (!two && to_cache >= 0) ((unsigned *)(cache_of + (to_cache >> shift) * block + (to_cache & (page - 1)) * token))[l] = code[T];
  } else {
#pragma unroll
    for (int i = 0; i < T; i++) ((unsigned *)&queries[i][(w * 2 + half) * QP])[lane] = 0;
  }
  asm volatile("s_wait_tensorcnt 0" : : : "memory");
  lds_barrier();
  i8 qr[T];
  f8 acc[T][4], total[T];
#pragma unroll
  for (int i = 0; i < T; i++) {
    const u4 *qa = &queries[i][lane * QP + half * 2];
    qr[i] = __builtin_bit_cast(i8, U4{qa[0], qa[1]}), total[i] = f8{};
#pragma unroll
    for (int d = 0; d < 4; d++) acc[i][d] = f8{};
  }
  const int low = old - W + 1 - first, high = old - first;
  const auto score = [&]<int S>(Chunk<S> &k, int i, Scores<S> &x) __attribute__((always_inline)) {
#pragma unroll
    for (int s = 0; s < S; s++) x.of[s] = MMA(k.keys[s], qr[i], f8{});
  };
  const auto hide = [&]<int S>(int c, Scores<S> &x) __attribute__((always_inline)) {
    if (low + 7 <= c * 64 && high >= c * 64 + 63) return;
#pragma unroll
    for (int s = 0; s < S; s++) {
      if (low + 7 <= c * 64 + s * 16 && high >= c * 64 + s * 16 + 15) continue;
      const int its = lane / 2, at = c * 64 + s * 16 + half * 8;
      const int from = min(max(low + its - at, 0), 8), till = min(max(high + its + 1 - at, 0), 8);
      const unsigned seen = (1u << till) - 1 & ~0u << from;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const unsigned keeps = (int)(seen << (31 - e)) >> 31;
        float v = x.of[s][e];
        x.of[s][e] = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, v) & keeps | 0xff800000u & ~keeps);
      }
    }
  };
  const auto weigh = [&]<int S>(Scores<S> &x, int i, int part, Weights<T> &to) __attribute__((always_inline)) {
    const int two_to = (int)__builtin_ceilf(fmaxf(largest(x.of), -100.f)) + 127 - 7;
    to.power[i] = part ? to.power[i] & 0xffff | two_to << 16 | two_to << 24 : two_to | two_to << 8 | 0x7f7f0000;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const u2 o = s < S ? weights8(x.of[s], two_to) : u2{0, 0};
      to.of[i][part * 8 + s * 2] = (int)o.x, to.of[i][part * 8 + s * 2 + 1] = (int)o.y;
    }
  };
  const auto add = [&]<int S>(const Chunk<S> &a, const Chunk<S> *b, Weights<T> &x) __attribute__((always_inline)) {
    const i16 ones16 = i16{} + 0x38383838;
#pragma unroll
    for (int i = 0; i < T; i++) {
#pragma unroll
      for (int d = 0; d < 4; d++) {
        i16 values;
#pragma unroll
        for (int e = 0; e < 16; e++) values[e] = e < 8 ? a.values[d][e] : b ? b->values[d][e - 8] : 0;
        acc[i][d] = SCALED(values, x.of[i], x.power[i], acc[i][d]);
      }
      total[i] = SCALED(ones16, x.of[i], x.power[i], total[i]);
    }
  };
  const bool rest = w == 5 && all > W;
  const auto weigh_rest = [&](Chunk<1> &k, Weights<T> &y) __attribute__((always_inline)) {
    k.load(ring, W / 64, l);
#pragma unroll
    for (int i = 0; i < T; i++) {
      Scores<1> x;
      y.of[i] = i16{}, score(k, i, x), hide(W / 64, x), weigh(x, i, 0, y);
    }
  };
  if constexpr (AHEAD) {
    static_assert(T == 1);
    const auto run = [&]<bool EDGE, bool REST>() __attribute__((always_inline)) {
      Scores<4> x[4];
      Weights<T> y[3];
      Chunk<1> last_;
      if (EDGE)
#pragma unroll
        for (int i = 0; i < 4; i++) if (when(i) == LATE) held[i].load(ring, w * 4 + i, l);
#pragma unroll
      for (int i = 0; i < 4; i++) score(held[i], 0, x[i]);
      if (REST) weigh_rest(last_, y[2]);
      if (EDGE)
#pragma unroll
        for (int i = 0; i < 4; i++) hide(w * 4 + i, x[i]);
#pragma unroll
      for (int i = 0; i < 4; i++) weigh(x[i], 0, i % 2, y[i / 2]);
      add(held[0], &held[1], y[0]), add(held[2], &held[3], y[1]);
      if (REST) add(last_, (const Chunk<1> *)nullptr, y[2]);
    };
    if (w * 256 < all) {
      if (low + 7 > w * 256 || min(high + 1, olds) < w * 256 + 256) run.template operator()<true, false>();
      else if (rest) run.template operator()<false, true>();
      else run.template operator()<false, false>();
    }
  } else {
#pragma clang loop unroll(disable)
    for (int c = w * 4; c < min(w * 4 + 4, (all + 63) / 64); c = uni(c + 2)) {
      const bool two = c * 64 + 64 < all;
      Chunk<4> k[2];
      Weights<T> y;
      const auto one = [&](int part) __attribute__((always_inline)) {
        k[part].load_keys(ring, c + part, l);
#pragma unroll
        for (int i = 0; i < T; i++) {
          if (T > 2) FENCE;
          Scores<4> x;
          score(k[part], i, x), hide(c + part, x), weigh(x, i, part, y);
        }
        FENCE;
        k[part].load_values(ring, c + part, l);
      };
      one(0);
      if (two) one(1);
      else {
        k[1] = Chunk<4>{};
#pragma unroll
        for (int i = 0; i < T * 8; i++) y.of[i / 8][8 + i % 8] = 0;
      }
      add(k[0], &k[1], y);
    }
    if (rest) {
      Chunk<1> k;
      Weights<T> y;
      weigh_rest(k, y), add(k, (const Chunk<1> *)nullptr, y);
    }
  }
  lu4 *to_[8];
#pragma unroll
  for (int d = 0; d < 8; d++) {
    to_[d] = (lu4 *)ring + w * (W / 8) * KP + d * 32 + (d * 2 ^ lane) + half * 16;
    asm volatile("" : "+v"(to_[d]));
  }
#pragma unroll
  for (int i = 0; i < T; i++) {
    added[i][w][lane] = total[i][0];
#pragma unroll
    for (int d = 0; d < 8; d++) {
      const f4 v = f4{acc[i][d / 2][d % 2 * 4], acc[i][d / 2][d % 2 * 4 + 1], acc[i][d / 2][d % 2 * 4 + 2], acc[i][d / 2][d % 2 * 4 + 3]};
      to_[d][i * 256] = __builtin_bit_cast(u4, v);
    }
  }
  const int c_at = lane / 4 * 2 + lane % 2, query = w * 2 + half;
  const lu4 *sums_at[4];
  const lfloat *added_at = (const lfloat *)added + query;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    sums_at[k] = (const lu4 *)ring + c_at * 32 + (c_at * 2 ^ query) + lane / 2 % 2 * 16 + k * (W / 4) * KP;
    asm volatile("" : "+v"(sums_at[k]));
  }
  f4 gates[T];
#pragma unroll
  for (int i = 0; i < T; i++) {
    gates[i] = opened(raw[T + 1 + i]);
    asm volatile("" : "+v"(gates[i]));
  }
  asm volatile("" : "+v"(added_at));
  lds_barrier();
  if (!mine) return;
  f4 o[T], got[T][8];
  float sum[T], some[T][8];
  u2 heads[T];
#pragma unroll
  for (int i = 0; i < T; i++)
#pragma unroll
    for (int k = 0; k < 8; k++) got[i][k] = __builtin_bit_cast(f4, (u4)sums_at[k / 2][k % 2 * (W / 8) * KP + i * 256]), some[i][k] = added_at[(i * 8 + k) * 16];
  asm volatile("" : : : "memory");
#pragma unroll
  for (int i = 0; i < T; i++) {
    heads[i] = u2{0, 0};
    if (all <= 0) continue;
    o[i] = f4{0, 0, 0, 0}, sum[i] = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) o[i] += got[i][k], sum[i] += some[i][k];
  }
  if (all > 0)
#pragma unroll
    for (int i = 0; i < T; i++) heads[i] = finished(o[i], sum[i], gates[i], v_scale, eps);
  store_wides<T>(to, row, wide, heads);
}
#define WHOLE(NAME, T, AHEAD, NEXT, REGISTERS)                                                                                    \
  extern "C" __global__ __launch_bounds__(256) __attribute__((REGISTERS)) void window_whole_##NAME(                      \
      const char *qkv, char *kv, const Request *plan, char *out, char *codes, int reqs, int rows, Arrival arrival, char *ones, int lines, int groups) { \
    PREFETCH_CODE(NEXT);                                                                                              \
    window_whole<T, AHEAD>(qkv, kv, plan, out, codes, reqs, rows, arrival, ones, lines, groups);                              \
  }
#define PAIR(a, b) a, b
#if FORM == 1
WHOLE(4, 4, false, window_whole_ahead, PAIR(amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
#endif
#if FORM != 2
WHOLE(ahead, 1, true, window_whole_1, PAIR(amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
WHOLE(1, 1, false, window_whole_2, amdgpu_num_vgpr(256))
WHOLE(2, 2, false, window_ones, amdgpu_num_vgpr(256))
#endif
extern "C" __global__ __launch_bounds__(256) void window_ones(char *ones, int lines) { fill_ones(ones, lines, gridDim.x, 8); }
extern "C" __global__ __launch_bounds__(NW * 32) __attribute__((amdgpu_num_vgpr(256))) void window_parts(
    const char *qkv, char *kv, const Request *plan, float *part, int groups, int per, int reqs, Arrival arrival) {
  const int w = uni(threadIdx.x / 32), l = threadIdx.x % 32, lane = l % 16, half = l / 16;
  const int id = by_chiplet(blockIdx.x), kh = id >> 2 & 1, rank = id / 8 * 4 + id % 4, r = rank / groups, g = rank % groups;
  if (r >= reqs) return;
  const Request &q = plan[r];
  const auto &c_ = *(const __attribute__((address_space(4))) Request *)&q;
  const int row0 = w % 4 * 2;
  const int blocks[2] = {q.blocks[l], q.blocks[l + 32]};
  f4 turns[3];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const float *c = q.turn[i < 2 ? row0 + i : w] + lane * 2;
    const float2 cs = *(const float2 *)c, sn = *(const float2 *)(c + D / 2);
    turns[i] = f4{cs.x, cs.y, sn.x, sn.y};
  }
  const long to_cache = c_.slots[w];
  const int st = c_.st, n = c_.n, old = c_.old, first = c_.first, all = c_.all, shift = c_.shift, page = c_.page;
  const long block = c_.block, head = c_.head, token = c_.token;
  const float eps = c_.eps, scale = c_.scale, k_code = c_.k_code, v_code = c_.v_code;
  const int base = g * per;
  if (base >= all) return;
  const int olds = min(max(all - n - base, 0), per);
  const int place = (kh * 128 + rank) * 2 + w % 2, h = w >> 2, j2 = w >> 1 & 1;
  u4 *ring = lds, *queries = lds + per * PK, *turn = per > ROOMY ? ring : queries + 128 * QP;
  const unsigned ring_at = (unsigned)(unsigned long)(__attribute__((address_space(3))) u4 *)lds;
  const int run = per / NW, k0 = w * run, k1 = min(k0 + run, olds);
#pragma clang loop unroll(disable)
  for (int k = k0; k < k1;) {
    const int key = first + base + k, rows = min(k1 - k, page - (key & (page - 1))), b = (key >> shift) - (first >> shift);
    const int its = (int)__builtin_amdgcn_readlane(blocks[0], b % 32), later = (int)__builtin_amdgcn_readlane(blocks[1], b % 32);
    load_keys(kv + (b < 32 ? its : later) * block + kh * head + (key & (page - 1)) * token, ring_at + k * PK * 16, rows, (int)token);
    k = uni(k + rows);
  }
  const int mine = old - first + w - base;
  const bool fills = w < n && mine >= 0 && mine < per;
  wait_rows(arrival, st, st + n);
  u2 raw[10];
  load_lines(qkv, arrival.marked, raw, [&](int k) -> long {
    if (k >= 8) return fills ? (st + w) * (long)COLS + (HEADS + kh + (k - 8) * PAIRS) * WIDE : -1;
    const int row = row0 + k / 4;
    return row < n ? (st + row) * (long)COLS + (kh * 8 + h * 4 + k % 4) * WIDE : -1;
  });
#pragma unroll
  for (int k = 0; k < 8; k += 2) {
    f8 two;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      float v[4];
      norm4(raw[k + i], turns[k / 4], eps, v);
#pragma unroll
      for (int e = 0; e < 4; e++) two[i * 4 + e] = v[e];
    }
    const int at = ((h * 4 + w % 4) * 8 + k) * 2 + half;
#if FORM == 2
#pragma unroll
    for (int i = 0; i < 2; i++) {
      auto pair = [&](int e) { return __builtin_bit_cast(unsigned, h2{(_Float16)(bf(two[i * 4 + e]) * 64.f), (_Float16)(bf(two[i * 4 + e + 1]) * 64.f)}); };
      ((u2 *)&queries[(at + i * 2) * QP])[lane] = u2{pair(0), pair(2)};
    }
#else
    const auto o = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(two, 1.f);
#pragma unroll
    for (int i = 0; i < 2; i++) ((unsigned *)&queries[(at + i * 2) * QP])[lane] = (unsigned)o[i];
#endif
  }
#pragma clang loop unroll(disable)
  for (int k = max(k0, olds); k < k0 + run; k = uni(k + 1)) ring[k * PK + l % 16] = u4{0, 0, 0, 0};
  if (all > base + olds) lds_barrier();
  if (fills) {
    float x[4] = {lo(raw[9].x), hi(raw[9].x), lo(raw[9].y), hi(raw[9].y)};
    const unsigned v = fp8x4(x, v_code);
    norm4(raw[8], turns[2], eps, x);
#pragma unroll
    for (int i = 0; i < 4; i++) x[i] = bf(x[i]);
    const unsigned k = fp8x4(x, k_code), to = half * WIDE / 4 + lane;
    if (to_cache >= 0) {
      unsigned *cache = (unsigned *)(kv + (to_cache >> shift) * block + kh * head + (to_cache & (page - 1)) * token);
      cache[to] = k, cache[to + D / 4] = v;
    }
    unsigned *here = (unsigned *)&ring[mine * PK];
    here[to] = k, here[to + D / 4] = v;
  }
  asm volatile("s_wait_tensorcnt 0" : : : "memory");
  lds_barrier();
  constexpr int J = 2;
#if FORM == 2
  h16 qr[J][2];
#pragma unroll
  for (int j = 0; j < J; j++)
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const u4 *b = &queries[(h * 64 + (j2 * 2 + j) * 16 + lane) * QP + k * 4 + half * 2];
      qr[j][k] = __builtin_bit_cast(h16, U4{b[0], b[1]});
    }
  const float by_score = scale / 64.f;
#else
  i8 qr[J];
#pragma unroll
  for (int j = 0; j < J; j++) {
    const u4 *b = &queries[(h * 64 + (j2 * 2 + j) * 16 + lane) * QP + half * 2];
    qr[j] = __builtin_bit_cast(i8, U4{b[0], b[1]});
  }
  const float by_score = scale;
#endif
  f8 acc[4][J], total[J];
#pragma unroll
  for (int j = 0; j < J; j++) {
    total[j] = f8{};
#pragma unroll
    for (int d = 0; d < 4; d++) acc[d][j] = f8{};
  }
  float ref[J] = {-0x1p20f, -0x1p20f};
  const int low = old - W + 1 - first - base, high = old - first - base;
#pragma clang loop unroll(disable)
  for (int c = w % 2 * 64; c < per && c + base < all; c = uni(c + 128)) {
    const char *chunk = (const char *)(ring + c * PK) + h * WIDE;
    f8 x[4][J];
#if FORM == 2
    u4 keys[4][2];
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
      for (int k = 0; k < 2; k++) keys[s][k] = *(const u4 *)(chunk + (s * 16 + lane) * PK * 16 + k * 32 + half * 16);
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const h16 a = widen(keys[s][0]), b = widen(keys[s][1]);
#pragma unroll
      for (int j = 0; j < J; j++) x[s][j] = MMA16(b, qr[j][1], MMA16(a, qr[j][0], f8{}));
    }
#else
    i8 keys[4];
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const u4 *b = (const u4 *)(chunk + (s * 16 + lane) * PK * 16 + half * 32);
      keys[s] = __builtin_bit_cast(i8, U4{b[0], b[1]});
    }
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
      for (int j = 0; j < J; j++) x[s][j] = MMA(keys[s], qr[j], f8{});
#endif
    i8 values[4];
    const char *column = chunk + D + (half * 8 + (l & 3) + (l >> 3 & 1) * 4) * PK * 16 + (l & 4) * 2;
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const i2 v = __builtin_amdgcn_ds_load_tr8_b64_v2i32((li2 *)(column + s * 16 * PK * 16 + d * 16));
        values[d][s * 2] = v.x, values[d][s * 2 + 1] = v.y;
      }
    if (low + 7 > c || high < c + 63) {
#pragma unroll
      for (int s = 0; s < 4; s++)
#pragma unroll
        for (int j = 0; j < J; j++) {
          const int row = (j2 * 2 + j) * 2 + lane / 8, at = c + s * 16 + half * 8;
          const int from = min(max(low + row - at, 0), 8), to = min(max(high + row + 1 - at, 0), 8);
          const unsigned seen = (1u << to) - 1 & ~0u << from;
#pragma unroll
          for (int e = 0; e < 8; e++) {
            const unsigned keeps = (int)(seen << (31 - e)) >> 31;
            float v = x[s][j][e];
            x[s][j][e] = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, v) & keeps | 0xff800000u & ~keeps);
          }
        }
    }
#if FORM == 2
    h16 weights[J][2];
#else
    i8 weights[J];
#endif
#pragma unroll
    for (int j = 0; j < J; j++) {
      float top = x[0][j][0];
#pragma unroll
      for (int e = 1; e < 32; e++) top = fmaxf(top, x[e / 8][j][e % 8]);
      top = fmaxf(top, __shfl_xor(top, 16, 32));
      const float now = fmaxf(ref[j], __builtin_ceilf(top * by_score));
      const float down = __builtin_amdgcn_exp2f(ref[j] - now);
      if (__ballot(now > ref[j])) {
#pragma unroll
        for (int d = 0; d < 4; d++) acc[d][j] *= down;
        total[j] *= down;
      }
      ref[j] = now;
      const float shift = 7.f - now;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        f8 y;
#pragma unroll
        for (int e = 0; e < 8; e++) y[e] = x[s][j][e] * by_score + shift;
#if FORM == 2
        float added = 0;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const _Float16 v = (_Float16)__builtin_amdgcn_exp2f(y[e]);
          weights[j][s / 2][s % 2 * 8 + e] = v, added += (float)v;
        }
        total[j][0] += added;
#else
        const u2 o = weights8(y, 127);
        weights[j][s * 2] = (int)o.x, weights[j][s * 2 + 1] = (int)o.y;
#endif
      }
    }
#if FORM == 2
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int s = 0; s < 2; s++) {
        const h16 v = widen(u4{(unsigned)values[d][s * 4], (unsigned)values[d][s * 4 + 1], (unsigned)values[d][s * 4 + 2], (unsigned)values[d][s * 4 + 3]});
#pragma unroll
        for (int j = 0; j < J; j++) acc[d][j] = MMA16(v, weights[j][s], acc[d][j]);
      }
#else
    const i8 ones = {0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838};
#pragma unroll
    for (int j = 0; j < J; j++) total[j] = MMA(ones, weights[j], total[j]);
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int j = 0; j < J; j++) acc[d][j] = MMA(values[d], weights[j], acc[d][j]);
#endif
  }
  if (per > ROOMY) lds_barrier();
  u4 *own = turn + w * 8 * 64;
#pragma unroll
  for (int j = 0; j < J; j++) {
    const float by = __builtin_amdgcn_exp2f(ref[j] - 7.f);
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const unsigned c = d * 2 + e;
        const f4 v = f4{acc[d][j][e * 4], acc[d][j][e * 4 + 1], acc[d][j][e * 4 + 2], acc[d][j][e * 4 + 3]} * by;
        own[(c * J + j) * 32 + (c * 2 ^ lane) + half * 16] = __builtin_bit_cast(u4, v);
      }
#if FORM == 2
    total[j][0] += __shfl_xor(total[j][0], 16, 32);
#endif
    const int row = (j2 * 2 + j) * 2 + lane / 8, query = h * 64 + row * 8 + lane % 8;
    if (!half && row < n) {
      const float s = total[j][0] * by;
      asm volatile("global_store_b32 %0, %1, off scope:" HAND : : "v"(sums(part) + (size_t)query * PLACES + place), "v"(s) : "memory");
    }
  }
#pragma unroll
  for (int y = 0; y < 8 * J; y++) {
    const unsigned query = y * 2 + half, c = lane / 4 * 2 + lane % 2;
    const u4 v = own[(c * J + query / 16) * 32 + (c * 2 ^ query % 16) + lane / 2 % 2 * 16];
    const int row = j2 * 4 + y / 4;
    if (row < n) store_dev(part + ((size_t)place * 64 + h * 32 + row * 4 + y % 4) * PART + piece(l), v);
  }
}
__device__ inline float load_word(const float *p) { return __builtin_bit_cast(float, __hip_atomic_load((const unsigned *)p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)); }
__device__ inline u4 load_four(const float *p) { return __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)p, __ATOMIC_RELAXED, "agent")); }
__device__ inline bool empty(u4 w) { return max(max(w.x, w.y), max(w.z, w.w)) == EMPTY; }
extern "C" __global__ __launch_bounds__(128) void window_merge(
    const char *qkv, char *out, const Request *plan, float *part, int groups, int per, int rows, Arrival arrival, char *codes, char *ones, int lines) {
  const int t = threadIdx.x, l = t % 32, w = uni(t / 32), h = l / 16;
  const int id = by_chiplet(blockIdx.x), row = id / HEADS, head = (id >> 2 & 1) * 8 + (id >> 3 & 1) * 4 + id % 4;
  const auto &its = ((const __attribute__((address_space(4))) Row *)rows_of(plan))[row];
  const int r = its.its, st = its.st, n = its.n, old = its.old;
  const float eps = ((const __attribute__((address_space(4))) Request *)plan)->eps, v_scale = ((const __attribute__((address_space(4))) Request *)plan)->v_scale;
  fill_ones(ones, lines, rows * HEADS, 4);
  const Output to{out, codes, rows, HEADS};
  const long line = (long)row * COLS;
  if (old < 0) {
    if (w || r < 0 && ones) return;
    if (r >= 0) {
      wait_rows(arrival, row, row + 1);
      u2 raw[3];
      load_lines(qkv, arrival.marked, raw, [&](int i) -> long {
        return i == 0 ? line + head * WIDE : i == 1 ? line + (HEADS + 2 * PAIRS + head) * WIDE : head < 2 * PAIRS ? line + (HEADS + head) * WIDE : -1;
      });
      asm volatile("" : : "v"(raw[0]), "v"(raw[1]), "v"(raw[2]));
    }
    store_wide(to, row, head, u2{0, 0});
    return;
  }
  const int keys = min(old, W - 1) + n, parts = (keys + per - 1) / per * 2;
  const int query = head % 8 / 4 * 32 + (row - st) * 4 + head % 4;
  const size_t place = (size_t)(head / 8 * 128 + r * groups) * 2;
  float *all = sums(part) + (size_t)query * 2 * PLACES + place + t, *from = part + (place * 64 + query) * PART + piece(l);
  u2 gate[1] = {{0, 0}};
  if (!w) wait_rows(arrival, row, row + 1);
  if (!w) load_lines(qkv, arrival.marked, gate, [&](int) -> long { return line + (HEADS + 2 * PAIRS + head) * WIDE; });
  __shared__ f4 four[4][32];
  __shared__ float seen[4][H];
  const int mine = (parts + 3 - w) / 4;
  f4 acc{0, 0, 0, 0};
  float s[H] = {0, 0};
  for (Deadline wait; mine; wait.check())
    if (!__ballot(empty(load_four(from + (w + 4 * (mine - 1)) * 64l * PART)))) break;
#pragma clang loop unroll(disable)
  for (int c = 0; c < mine; c += 5) {
    u4 v[5];
    unsigned a[H] = {0, 0};
    Deadline wait;
#pragma clang loop unroll(disable)
    for (;;) {
      if (!c && t < parts) a[0] = __builtin_bit_cast(unsigned, load_word(all)), a[1] = __builtin_bit_cast(unsigned, load_word(all + PLACES));
#pragma unroll
      for (int k = 0; k < 5; k++) v[k] = c + k < mine ? load_four(from + (w + 4 * (c + k)) * 64l * PART) : u4{0, 0, 0, 0};
      bool missing = a[0] == EMPTY || a[1] == EMPTY;
#pragma unroll
      for (int k = 0; k < 5; k++) missing |= empty(v[k]);
      if (!__ballot(missing)) break;
      wait.check();
    }
    if (!c) {
#pragma unroll
      for (int i = 0; i < H; i++) s[i] = __builtin_bit_cast(float, a[i]);
      if (t < parts) *(unsigned *)all = EMPTY, *(unsigned *)(all + PLACES) = EMPTY;
    }
#pragma unroll
    for (int k = 0; k < 5; k++) {
      if (c + k >= mine) break;
      acc += __builtin_bit_cast(f4, v[k]);
      store_dev(from + (w + 4 * (c + k)) * 64l * PART, u4{EMPTY, EMPTY, EMPTY, EMPTY});
    }
  }
#pragma unroll
  for (int i = 0; i < H; i++) {
#pragma unroll
    for (int k = 16; k; k >>= 1) s[i] += __shfl_xor(s[i], k, 32);
    if (!l) seen[w][i] = s[i];
  }
  four[w][l] = acc;
  lds_barrier();
  if (w) return;
  acc = (four[0][l] + four[1][l]) + (four[2][l] + four[3][l]);
  finish(to, row, head, acc, (seen[0][h] + seen[1][h]) + (seen[2][h] + seen[3][h]), gate[0], v_scale, eps);
}
"""


FORMS = {"fp8": 0, "fp8_exp": 1, "bf16": 2}
_WHOLE = {"fp8": {AHEAD: "ahead", FEW: "1", SOME: "2"}, "bf16": {}}
_WHOLE["fp8_exp"] = {**_WHOLE["fp8"], MANY: "4"}
form = os.environ.get("VLLM_MUSE_ATTENTION_FORM", "fp8_exp")


@functools.cache
def _functions(device: int) -> dict[str, ctypes.c_void_p]:
    hip, module, found = _hip(), ctypes.c_void_p(), {}
    source = f"#define FORM {FORMS[form]}\n" + _SOURCE
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(source)), "module load")
    whole = [f"window_whole_{name}" for name in _WHOLE[form].values()]
    for name in ("window_plan", *whole, "window_ones", "window_parts", "window_merge"):
        fn = found[name] = ctypes.c_void_p()
        _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return found


def share_of(requests: int) -> int:
    return next(keys for most, keys in _SHARES if requests <= most)


def launch(
    fn: ctypes.c_void_p, args: bytes, groups: int, threads: int, memory=0, overlap=False
) -> None:
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream().cuda_stream
    grid = (groups * threads, 1, 1, threads, 1, 1)
    rc = _launcher()(
        *(fn, *grid, memory, stream, None, ctypes.addressof(extra), None, None, int(overlap))
    )
    _check(rc, "launch")


def pack_arrival(comes: Rows) -> bytes:
    tags = 0 if comes.tags is None else comes.tags.data_ptr()
    return struct.pack("<QIi", tags, comes.number & 0xFFFFFFFF, int(comes.marks))


def pack_output(codes: torch.Tensor | None, ones: torch.Tensor | None) -> tuple[int, int, int]:
    """Addresses of both and the lines of 512 bytes to be filled with ones."""
    if ones is None:
        return 0 if codes is None else codes.data_ptr(), 0, 0
    lines = -(-ones.numel() * ones.element_size() // 512)
    return 0 if codes is None else codes.data_ptr(), ones.data_ptr(), lines


PLAN_BYTES = 64 * 3072 + 512 * 16


def plan_blocker(kv_cache: torch.Tensor) -> str | None:
    page = kv_cache.shape[2]
    return None if page >= 64 else f"block size {page}"


def window_plan(
    plan: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    beside: bool = False,
) -> None:
    requests, rows, page = seq_lens.shape[0], slot_mapping.shape[0], kv_cache.shape[2]
    tensors = (query_start_loc, seq_lens, block_table, slot_mapping, positions, cos_sin)
    block, head, token = kv_cache.stride()[:3]
    args = struct.pack(
        "<9Q3q5i2f4x",
        *(x.data_ptr() for x in (*tensors, k_scale, v_scale, plan)),
        *(block, 2 * head, token, page, page.bit_length() - 1, block_table.stride(0)),
        *(requests, rows, eps, scale * 1.4426950408889634),
    )
    launch(_functions(plan.device.index)["window_plan"], args, requests, 64, 0, beside)


LAID_ROWS = 256


def lay_ones(words: torch.Tensor) -> None:
    _, ones, lines = pack_output(None, words)
    fn = _functions(words.device.index)["window_ones"]
    launch(fn, struct.pack("<Qi", ones, lines), 32, 256, 0, True)


def window_attention(
    qkvg: torch.Tensor,
    kv_cache: torch.Tensor,
    plan: torch.Tensor,
    requests: int,
    rows: int,
    parts: torch.Tensor,
    out: torch.Tensor | None,
    comes: Rows,
    ones: torch.Tensor | None,
    codes: torch.Tensor | None = None,
    barrier: bool = False,
    share: int | None = None,
) -> None:
    beside = (comes.marks or comes.tags is not None) and not barrier
    whole = next((name for most, name in _WHOLE[form].items() if requests <= most), None)
    if whole and not share:
        codes_at, ones_at, lines = pack_output(codes, ones)
        pointers = (qkvg, kv_cache, plan, qkvg if out is None else out)
        args = struct.pack("<4Q", *(x.data_ptr() for x in pointers))
        args += struct.pack("<Q2i", codes_at, requests, rows) + pack_arrival(comes)
        tiles = 1 if whole == "ahead" else int(whole)
        groups = -(-requests * 2 // tiles) * 8
        args += struct.pack("<Q2i", ones_at, lines, groups)
        fn = _functions(qkvg.device.index)[f"window_whole_{whole}"]
        return launch(fn, args, groups, 256, 0, beside)
    per = share or share_of(requests)
    groups = -(-(WINDOW - 1 + MAX_QUERY_LEN) // per)
    assert requests * groups <= GROUPS and comes.parts == 1
    memory = (per * 17 + 128 * 9 + (0 if per > _ROOMY else 8 * 8 * 64)) * 16
    pointers = (qkvg, kv_cache, plan, parts), (qkvg, qkvg if out is None else out, plan, parts)
    first, then = (struct.pack("<4Q", *(x.data_ptr() for x in p)) for p in pointers)
    first += struct.pack("<3i4x", groups, per, requests) + pack_arrival(comes)
    then += struct.pack("<3i4x", groups, per, rows) + pack_arrival(comes)
    then += struct.pack("<2Qi", *pack_output(codes, ones))
    units = -(-requests * groups // 4) * 8
    functions = _functions(qkvg.device.index)
    launch(functions["window_parts"], first, units, 256, memory, beside)
    launch(functions["window_merge"], then, rows * 16, 128, 0, True)
