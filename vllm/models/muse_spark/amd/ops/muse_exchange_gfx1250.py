# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Exchanges of a prompt step on four GPUs: rows to heads, heads to rows, rows to experts and
back, with norms and formats in the same launch."""

import ctypes
import functools
import struct
from typing import NamedTuple

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.models.ergo.amd.ops.boundary_gfx1250 import (
    _UNCACHED,
    _check,
    _hip,
    compile_hip,
)
from vllm.triton_utils.prepared_launch import current_raw_stream

logger = init_logger(__name__)

WORLD, HIDDEN, POOLED, HEAD = 4, 8192, 4096, 64
HEADS, KV_HEADS = 32, 4
QKVG = (2 * HEADS + 2 * KV_HEADS) * HEAD
MAX_TOKENS = 16384
EXPERTS = 64
STATES = 5

_SOURCE = CODE_FETCH + r"""
#include <hip/hip_runtime.h>
#include <type_traits>
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef unsigned v2 __attribute__((ext_vector_type(2)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
typedef __bf16 b2 __attribute__((vector_size(4)));
typedef __bf16 vb8 __attribute__((vector_size(16)));
typedef int i4_ __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) i4_ gi4;
typedef __attribute__((address_space(3))) i4_ li4;
typedef unsigned long long u64;
#define UNROLL _Pragma("unroll")
constexpr int W = 4, NW = 16, NT = 512;
#undef CODE_WAVES
#define CODE_WAVES NW
#ifndef PATIENCE
#define PATIENCE 6000000000ull
#endif
#ifndef DELAY
#define DELAY(k)
#endif
struct Link {
  u64 *word[W];
  u64 *stop;
  u64 want;
  int me, n, tokens, senders;
};
__device__ __forceinline__ float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ __forceinline__ float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
__device__ __forceinline__ unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
template <int N> __device__ __forceinline__ float dpp(float v) { const int i = __builtin_bit_cast(int, v); return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(i, i, 0x160 + N, 15, 15, true)); }
template <int N> __device__ __forceinline__ unsigned dppu(unsigned v) { return (unsigned)__builtin_amdgcn_update_dpp((int)v, (int)v, 0x160 + N, 15, 15, true); }
__device__ __forceinline__ float sum8(float v) { v += dpp<4>(v); v += dpp<2>(v); return v + dpp<1>(v); }
__device__ __forceinline__ void store(v2 *p, v2 v) { asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory"); }
__device__ __forceinline__ void store(v4 *p, v4 v) { asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory"); }
__device__ __forceinline__ void tell(u64 *p, u64 v) { asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory"); }
__device__ __forceinline__ void group_barrier() { asm volatile("s_wait_dscnt 0x0" : : : "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" : : : "memory"); }
__device__ __forceinline__ void stored() { asm volatile("s_wait_storecnt 0x0" : : : "memory"); }
__device__ __forceinline__ void async_done() { asm volatile("s_wait_asynccnt 0x0" : : : "memory"); }
#ifdef FAULT_EARLY
__device__ __forceinline__ void answered() {}
#else
__device__ __forceinline__ void answered() { async_done(); }
#endif
#ifdef FAULT_JOIN
__device__ __forceinline__ void group_answered() { if ((threadIdx.x >> 5) == 0) answered(); }
#else
__device__ __forceinline__ void group_answered() { answered(); }
#endif
__device__ __forceinline__ void push(v4 *to, const v4 *room) { __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)to, (li4 *)room, 0, 24); }
template <int N> __device__ __forceinline__ void landed_upto() {
#ifndef FAULT_EARLY
  asm volatile("s_wait_asynccnt %0" : : "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void lds_to_stores(v4 *word) {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) < 6) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tds_or_b32 %0, %1\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"((unsigned)(unsigned long)(li4 *)word), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
__device__ __forceinline__ u64 look(const u64 *p) { u64 v; asm volatile("global_load_b64 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0" : "=&v"(v) : "v"(p) : "memory"); return v; }
#ifndef NAP
#define NAP 1
#endif
__device__ __forceinline__ void await(const Link &q, const u64 *p, bool on) {
  u64 t0 = 0;
  for (unsigned k = 1;; k++) {
    const u64 v = on ? look(p) : q.want;
    if (!__builtin_amdgcn_ballot_w32(v != q.want)) return;
    __builtin_amdgcn_s_sleep(NAP);
    bool halt = (unsigned)v == (unsigned)q.want && v != q.want;
    if ((k & 255) == 0) {
      const u64 now = wall_clock64();
      if (!t0) t0 = now;
      halt |= look(q.stop) != 0 || now - t0 > PATIENCE;
    }
    if (__builtin_amdgcn_ballot_w32(halt)) {
      const long at = q.stop - q.word[q.me];
UNROLL
      for (int r = 0; r < W; r++) tell(q.word[r] + at, 1);
      asm volatile("s_wait_storecnt 0x0\n\ts_trap 2" : : : "memory");
    }
  }
}
constexpr unsigned ONES = ~0u;
constexpr v4 NOTHING = {0x5a3c96e1u, 0x0f1e2d3cu, 0x87a5b4c3u, 0xe1d2c3b4u};
__device__ __forceinline__ unsigned not_ones(unsigned w) { return min(w, ONES - 1); }
__device__ __forceinline__ v4 not_ones(v4 v) { return {not_ones(v.x), not_ones(v.y), not_ones(v.z), not_ones(v.w)}; }
struct Patience {
  u64 t0 = 0; unsigned k = 0;
  __device__ __forceinline__ void wait(const Link &q) {
    __builtin_amdgcn_s_sleep(NAP);
    if (++k & 255) return;
    const u64 now = wall_clock64();
    if (!t0) t0 = now;
    if (!__builtin_amdgcn_ballot_w32(look(q.stop) != 0 || now - t0 > PATIENCE)) return;
    const long at = q.stop - q.word[q.me];
UNROLL
    for (int r = 0; r < W; r++) tell(q.word[r] + at, 1);
    asm volatile("s_wait_storecnt 0x0\n\ts_trap 2" : : : "memory");
  }
};
__device__ __forceinline__ v4 fresh(const v4 *p) { return __builtin_bit_cast(v4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)p, __ATOMIC_RELAXED, "")); }
#ifdef FAULT_MARKS
#define LEFT_OPEN(any) ((unsigned)__builtin_amdgcn_ballot_w32(any) & 1)
#else
#define LEFT_OPEN(any) ((unsigned)__builtin_amdgcn_ballot_w32(any))
#endif
constexpr v4 ALL_ONES = {ONES, ONES, ONES, ONES};
#ifndef FAULT_LAY
#define FAULT_LAY 0
#endif
#ifndef FAULT_QUERIES
#define FAULT_QUERIES 0
#endif
template <int PLACE> __device__ __forceinline__ void lay_ones(v4 *p) { if constexpr (PLACE != FAULT_LAY) *p = ALL_ONES; }
__device__ __forceinline__ bool open_halves(const v4 &v) {
  bool any = false;
UNROLL
  for (int i = 0; i < 4; i++) any |= (v[i] & 0xffffu) == 0xffffu || v[i] >> 16 == 0xffffu;
  return any;
}
__device__ __forceinline__ bool open_words(const v4 &v) { return v.x == ONES || v.y == ONES || v.z == ONES || v.w == ONES; }
__device__ __forceinline__ int rows_of(const Link &q, int o) { const int last = q.tokens - o * q.n; return last < q.n ? last : q.n; }
__device__ __forceinline__ int wave(int group, int groups) { const int w = threadIdx.x >> 5; return __builtin_amdgcn_readfirstlane((w >> 2) * groups * 4 + group * 4 + (w & 3)); }

struct HeadsOut {
  Link q;
  const char *y;
  const long *positions;
  const f4 *turn;
  const long *slots;
  char *cache;
  long block_b, head_b, slot_b;
  int block_size;
  float eps;
  char *queries[W];
  char *kv[W];
  unsigned *arrived;
};
constexpr int QKVG_B = 4608 * 2;
__device__ __forceinline__ unsigned most(unsigned x) { const b2 v = __builtin_bit_cast(b2, x), m = {448.f, 448.f}; return __builtin_bit_cast(unsigned, __builtin_elementwise_minnum(__builtin_elementwise_maxnum(v, -m), m)); }
__device__ __forceinline__ v2 fp8(const unsigned (&w)[4]) { return __builtin_bit_cast(v2, __builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(vb8, v4{w[0], w[1], w[2], w[3]}), 1.f)); }
__device__ __forceinline__ v2 normed(const v4 x, float eps, bool turn, const f4 co, const f4 si) {
  const unsigned w[4] = {x.x, x.y, x.z, x.w};
  float a[8], z = 0;
UNROLL
  for (int i = 0; i < 4; i++) { a[2 * i] = lo(w[i]); a[2 * i + 1] = hi(w[i]); }
UNROLL
  for (int i = 0; i < 8; i++) z += a[i] * a[i];
  const float r = __builtin_amdgcn_rsqf(sum8(z) * (1.f / 64) + eps);
  unsigned o[4];
UNROLL
  for (int i = 0; i < 4; i++) {
    const float c = turn ? co[i] : 1.f, s = turn ? si[i] : 0.f, u = a[2 * i] * r, v = a[2 * i + 1] * r;
    o[i] = pack(u * c - v * s, u * s + v * c);
  }
  return fp8(o);
}
constexpr int PART = 2560 / 16, DEPTH = 3;
template <bool Q, bool KV> __device__ __forceinline__ void send_heads(const HeadsOut &p) {
  constexpr int FIRST = Q ? 0 : 8, END = KV ? 10 : 8, STORES = 4 * Q + KV;
  constexpr size_t SHARE_B = Q ? QKVG_B : 1024;
  __shared__ v4 room[NW * DEPTH * PART];
  const Link q = p.q;
  char *const queries[W] = {p.queries[0], p.queries[1], p.queries[2], p.queries[3]}, *const kv[W] = {p.kv[0], p.kv[1], p.kv[2], p.kv[3]};
  const int l = threadIdx.x & 31, u0 = wave(blockIdx.x, q.senders), step = q.senders * NW, end = 4 * rows_of(q, q.me);
  v4 *const mine = room + (threadIdx.x >> 5) * DEPTH * PART;
  const auto to = [&](int u) __attribute__((always_inline)) { return (q.me + 1 + (u & 3)) & 3; };
  struct Row { v4 x[10]; f4 co, si; };
  const auto load = [&](Row &r, int u) __attribute__((always_inline)) {
    const v4 *y = (const v4 *)(p.y + ((size_t)(u >> 2) * W + to(u)) * SHARE_B) + l;
UNROLL
    for (int i = FIRST; i < END; i++) r.x[i] = y[(i - FIRST) * 32];
    if (p.turn) { const f4 *at = p.turn + p.positions[(size_t)q.me * q.n + (u >> 2)] * 16 + (l & 7); r.co = at[0]; r.si = at[8]; }
  };
  Row next{};
  if (u0 < end) load(next, u0);
  int k = 0, u = u0;
  for (; u < end; u += step, k = k == DEPTH - 1 ? 0 : k + 1) {
    const Row now = next;
    if (u + step < end) load(next, u + step);
    v2 y[10];
UNROLL
    for (int i = FIRST; i < (KV ? 9 : 8); i++) y[i] = normed(now.x[i], p.eps, p.turn != nullptr, now.co, now.si);
    if constexpr (KV) { const unsigned v[4] = {most(now.x[9].x), most(now.x[9].y), most(now.x[9].z), most(now.x[9].w)}; y[9] = fp8(v); }
    landed_upto<STORES * (DEPTH - 1)>();
    v4 *const slot = mine + k * PART;
UNROLL
    for (int i = FIRST; i < END; i++) ((v2 *)slot)[i * 32 + l] = v2{not_ones(y[i].x), not_ones(y[i].y)};
    lds_to_stores(slot);
    const size_t tok = (size_t)q.me * q.n + (u >> 2);
    char *const a = queries[to(u)] + tok * 2048 + l * 16, *const b = kv[to(u)] + tok * 512 + l * 16;
    if constexpr (Q)
UNROLL
      for (int i = 0; i < 4; i++) push((v4 *)(a + i * 512), slot + i * 32 + l);
    if constexpr (KV) push((v4 *)b, slot + 4 * 32 + l);
    DELAY(0);
  }
  async_done();
  DELAY(1);
}
template <bool Q, bool KV> __device__ __forceinline__ void keep_kv(const HeadsOut &p) {
  const Link &q = p.q;
  const int l = threadIdx.x & 31, step = ((int)gridDim.x - q.senders) * NW, w = wave(blockIdx.x - q.senders, step / NW), blocks = (q.n + 31) / 32;
  if constexpr (KV)
  for (int j = w; j < blocks * W; j += step) {
    const int s = j & 3, g0 = j / 4 * 32, rows = min(32, rows_of(q, s) - g0);
    if (rows <= 0) continue;
    const size_t t0 = (size_t)s * q.n + g0;
    const int slot = l < rows && p.slots ? (int)p.slots[t0 + l] : -1;
    const int block = slot < 0 ? -1 : (int)((unsigned)slot / (unsigned)p.block_size), off = slot - block * p.block_size;
    v4 *const in = (v4 *)(p.kv[q.me] + t0 * 512) + l;
    v4 x[32];
    unsigned open = rows == 32 ? ~0u : (1u << rows) - 1;
    for (Patience patience; open; patience.wait(q)) {
UNROLL
      for (int i = 0; i < 32; i++) x[i] = fresh(in + (i < rows ? i : 0) * 32);
UNROLL
      for (int i = 0; i < 32; i++) if (open >> i & 1) if (!LEFT_OPEN(open_words(x[i]))) open &= ~(1u << i);
      if (!open) break;
    }
    DELAY(8);
    const unsigned keep = (unsigned)__builtin_amdgcn_ballot_w32(block >= 0);
    const long at = (l >> 2 & 3) * p.head_b + (l & 3) * 16 + (l >> 4) * 64;
    const auto cached = [&](int i) __attribute__((always_inline)) { return (v4 *)(p.cache + __builtin_amdgcn_readlane(block, i) * p.block_b + __builtin_amdgcn_readlane(off, i) * p.slot_b + at); };
    if (keep == ~0u) {
UNROLL
      for (int i = 0; i < 32; i++) *cached(i) = x[i];
UNROLL
      for (int i = 0; i < 32; i++) lay_ones<1>(in + i * 32);
    } else
UNROLL
      for (int i = 0; i < 32; i++) {
        if (keep >> i & 1) *cached(i) = x[i];
        if (i < rows) lay_ones<1>(in + i * 32);
      }
  }
  if constexpr (Q)
  for (int j = step - 1 - w; j * 8 < q.tokens; j += step) {
    const v4 *in = (const v4 *)(p.queries[q.me] + (size_t)j * 8 * 2048) + l;
    const int rows = min(8, q.tokens - j * 8);
    unsigned open = (1u << rows) - 1;
    for (Patience patience; open; patience.wait(q)) {
      v4 x[8][4];
UNROLL
      for (int i = 0; i < 8; i++)
UNROLL
        for (int k = 0; k < 4; k++) x[i][k] = fresh(in + ((i < rows ? i : 0) * 4 + k) * 32);
UNROLL
      for (int i = 0; i < 8; i++) if (open >> i & 1) if (!LEFT_OPEN(open_words(x[i][0]) || open_words(x[i][1]) || open_words(x[i][2]) || open_words(x[i][3]))) open &= ~(1u << i);
      if (!open) break;
    }
  }
#ifndef FAULT_WORD
#define FAULT_WORD 0
#endif
  DELAY(11);
  if (FAULT_WORD != 1) stored();
  if (p.arrived) {
    group_barrier();
    if (threadIdx.x == 0) {
      const unsigned before = __hip_atomic_fetch_add(p.arrived, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (before == gridDim.x - q.senders - 1) {
        __hip_atomic_store(p.arrived, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        stored();
      }
      if (before == (FAULT_WORD == 2 ? 0 : gridDim.x - q.senders - 1)) asm volatile("global_store_b32 %0, %1, off scope:SCOPE_DEV" : : "v"(p.arrived + 64), "v"((unsigned)q.want) : "memory");
    }
  }
}
extern "C" __global__ __launch_bounds__(NT) void heads_out(HeadsOut p) { PREFETCH_CODE(keys_out); if ((int)blockIdx.x < p.q.senders) send_heads<true, true>(p); else keep_kv<true, true>(p); }
extern "C" __global__ __launch_bounds__(NT) void keys_out(HeadsOut p) { PREFETCH_CODE(queries_out); if ((int)blockIdx.x < p.q.senders) send_heads<false, true>(p); else keep_kv<false, true>(p); }
extern "C" __global__ __launch_bounds__(NT) void queries_out(HeadsOut p) { PREFETCH_CODE(heads_back); if ((int)blockIdx.x < p.q.senders) send_heads<true, false>(p); else keep_kv<true, false>(p); }

struct HeadsBack {
  Link q;
  const char *o;
  char *landing[W];
  const char *y;
  char *codes, *scales;
  v4 *queries;
  float eps;
  int marks;
  int pairs;
};
constexpr int PIECE = 2;
__device__ __forceinline__ void lay_behind(const HeadsBack &p, const v4 *row, size_t token, int l) {
UNROLL
  for (int i = 0; i < 8; i++) lay_ones<6>((v4 *)row + i * 32);
UNROLL
  for (int i = 0; i < 4; i++) lay_ones<2>(p.queries + token * 128 + i * 32 + l);
}
__device__ __forceinline__ void relay_heads(const HeadsBack &p) {
  __shared__ v4 room[NW * PIECE * 256];
  const Link &q = p.q;
  const int l = threadIdx.x & 31;
  v4 *mine = room + (threadIdx.x >> 5) * PIECE * 256 + l;
  for (int u = wave(blockIdx.x, q.senders); u < 3 * ((q.n + PIECE - 1) / PIECE); u += q.senders * NW) {
    const int o = (q.me + 1 + u % 3) & 3, g = u / 3 * PIECE, rows = rows_of(q, o);
    if (g >= rows) continue;
    const v4 *from = (const v4 *)(p.o + ((size_t)o * q.n + g) * 4096) + l;
    v4 x[PIECE][8];
    if (p.marks) {
      for (Patience patience; LEFT_OPEN(open_words(fresh(from + 7 * 32)) || open_words(fresh(from + ((g + 1 < rows ? 1 : 0) * 8 + 7) * 32))); patience.wait(q)) {}
      for (Patience patience;; patience.wait(q)) {
        bool any = false;
UNROLL
        for (int r = 0; r < PIECE; r++)
UNROLL
          for (int i = 0; i < 8; i++) x[r][i] = fresh(from + ((g + r < rows ? r : 0) * 8 + i) * 32);
UNROLL
        for (int r = 0; r < PIECE; r++)
UNROLL
          for (int i = 0; i < 8; i++) any |= open_words(x[r][i]);
        if (!LEFT_OPEN(any)) break;
      }
    } else
UNROLL
    for (int r = 0; r < PIECE; r++)
UNROLL
      for (int i = 0; i < 8; i++) x[r][i] = from[((g + r < rows ? r : 0) * 8 + i) * 32];
UNROLL
    for (int r = 0; r < PIECE; r++)
UNROLL
      for (int i = 0; i < 8; i++) mine[(r * 8 + i) * 32] = not_ones(x[r][i]);
    lds_to_stores(mine - l);
    char *to = p.landing[o] + (size_t)g * 16384 + q.me * 4096 + l * 16;
UNROLL
    for (int r = 0; r < PIECE; r++) if (g + r < rows)
UNROLL
      for (int i = 0; i < 8; i++) push((v4 *)(to + r * 16384 + i * 512), mine + (r * 8 + i) * 32);
    if (p.marks)
UNROLL
      for (int r = 0; r < PIECE; r++) if (g + r < rows) lay_behind(p, from + r * 256, (size_t)o * q.n + g + r, l);
    DELAY(2);
    async_done();
    DELAY(3);
  }
  stored();
}
__device__ __forceinline__ u16x2 pmax(u16x2 a, u16x2 b) { return __builtin_elementwise_max(a, b); }
__device__ __forceinline__ int scale_of(unsigned top, int below) {
  const unsigned r = (top << 16) + 0x200000u;
  return r >= 0x7f800000u ? 254 : max((int)(r >> 23 & 0xff) - below, 0);
}
__device__ __forceinline__ float two_to(int s) { return __uint_as_float((unsigned)max(s, 1) << 23); }
__device__ __forceinline__ size_t code_at(size_t row, int piece, int l, int inputs, int pairs) {
  return pairs ? (row >> 1) * 2 * inputs + piece * 512 + (l >> 4) * 256 + (row & 1) * 128 + (l & 15) * 8 : row * inputs + piece * 256 + l * 8;
}
__device__ __forceinline__ v2 mxfp8(const unsigned (&w)[4], int &scale) {
  const u16x2 m = pmax(pmax(__builtin_bit_cast(u16x2, w[0] & 0x7fff7fffu), __builtin_bit_cast(u16x2, w[1] & 0x7fff7fffu)), pmax(__builtin_bit_cast(u16x2, w[2] & 0x7fff7fffu), __builtin_bit_cast(u16x2, w[3] & 0x7fff7fffu)));
  unsigned top = max((unsigned)m.x, (unsigned)m.y);
  top = max(top, dppu<2>(top)); top = max(top, dppu<1>(top));
  scale = scale_of(top, 8);
  return __builtin_bit_cast(v2, __builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(vb8, v4{w[0], w[1], w[2], w[3]}), two_to(scale)));
}
__device__ __forceinline__ void gate_heads(const HeadsBack &p) {
  __shared__ unsigned char bytes[NW][128];
  const Link &q = p.q;
  const int l = threadIdx.x & 31, wv = threadIdx.x >> 5, rows = rows_of(q, q.me), step = ((int)gridDim.x - q.senders) * NW, nth = wave(blockIdx.x - q.senders, step / NW);
  DELAY(10);
  if (!p.marks || FAULT_QUERIES) for (int i = nth; i < q.tokens * 4; i += step) lay_ones<2>(p.queries + i * 32 + l);
  for (int u = nth; u < 2 * rows; u += step) {
    const int g = u >> 1, s0 = (u & 1) * 2;
    const v4 *from[2];
    v4 x[16], y[16];
UNROLL
    for (int s = 0; s < 2; s++) {
      from[s] = (const v4 *)(s0 + s == q.me ? p.o + ((size_t)q.me * q.n + g) * 4096 : p.landing[q.me] + (size_t)g * 16384 + (s0 + s) * 4096) + l;
      const v4 *gate = (const v4 *)(p.y + ((size_t)g * W + s0 + s) * QKVG_B + 2560 * 2) + l;
UNROLL
      for (int i = 0; i < 8; i++) y[s * 8 + i] = gate[i * 32];
    }
    unsigned open = 3;
    for (Patience patience; open; patience.wait(q)) {
UNROLL
      for (int s = 0; s < 2; s++)
UNROLL
        for (int i = 0; i < 8; i++) x[s * 8 + i] = fresh(from[s] + i * 32);
UNROLL
      for (int s = 0; s < 2; s++) if (open >> s & 1) {
        bool any = false;
UNROLL
        for (int i = 0; i < 8; i++) any |= open_words(x[s * 8 + i]);
        if (s0 + s == q.me && !p.marks || !LEFT_OPEN(any)) open &= ~(1u << s);
      }
      if (!open) break;
    }
    DELAY(9);
UNROLL
    for (int s = 0; s < 2; s++) if (s0 + s != q.me)
UNROLL
      for (int i = 0; i < 8; i++) lay_ones<3>((v4 *)from[s] + i * 32);
    else if (p.marks) lay_behind(p, from[s], (size_t)q.me * q.n + g, l);
UNROLL
    for (int i = 0; i < 16; i++) {
      const unsigned a[4] = {x[i].x, x[i].y, x[i].z, x[i].w}, b[4] = {y[i].x, y[i].y, y[i].z, y[i].w};
      float z = 0;
UNROLL
      for (int k = 0; k < 4; k++) z += lo(a[k]) * lo(a[k]) + hi(a[k]) * hi(a[k]);
      const float r = __builtin_amdgcn_rsqf(sum8(z) * (1.f / 64) + p.eps);
      const auto sigmoid = [](float f) { return __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(f * -1.4426950408889634f)); };
      unsigned v[4];
UNROLL
      for (int k = 0; k < 4; k++) v[k] = pack(lo(a[k]) * r * sigmoid(lo(b[k])), hi(a[k]) * r * sigmoid(hi(b[k])));
      int scale;
      *(v2 *)(p.codes + code_at(g, s0 * 8 + i, l, 8192, p.pairs)) = mxfp8(v, scale);
      if ((l & 3) == 0) bytes[wv][i * 8 + (l >> 2)] = scale;
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (l < 16) *(v2 *)(p.scales + (size_t)g * 256 + (u & 1) * 128 + l * 8) = *(const v2 *)(bytes[wv] + l * 8);
  }
  stored();
}
extern "C" __global__ __launch_bounds__(NT) void heads_back(HeadsBack p) { PREFETCH_CODE(rows_out); if ((int)blockIdx.x < p.q.senders) relay_heads(p); else gate_heads(p); }
struct RowsOut {
  Link q;
  const char *x;
  const f4 *weight;
  const int *picks; const float *coef;
  const float *logits, *bias;
  char *codes[W];
  char *scales[W];
  char *all_picks[W], *all_coef[W];
  const int *slot;
  int *gather, *row;
  int *count, *first, *first_tile, *tiles;
  int *counts;
  int *kept;
  float eps, multiplier, scale, small;
  int splits, tile, max_tiles;
#if defined(COPIES) && !defined(GIVEN_PLACES)
  unsigned *tally;
#endif
};
__device__ __forceinline__ float wave_sum(float v) {
  int i = __builtin_bit_cast(int, v);
  v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, true, true));
  v += dpp<8>(v); v += dpp<4>(v); v += dpp<2>(v); return v + dpp<1>(v);
}
struct Squares {
  float z[8] = {};
  __device__ __forceinline__ void add(int i, float v) { z[i & 7] = __builtin_fmaf(v, v, z[i & 7]); }
  __device__ __forceinline__ float all() const { return wave_sum(((z[0] + z[1]) + (z[2] + z[3])) + ((z[4] + z[5]) + (z[6] + z[7]))); }
};
typedef __attribute__((address_space(1))) v2 gv2;
typedef __attribute__((address_space(3))) v2 lv2;
typedef int i2_ __attribute__((vector_size(8)));
typedef __attribute__((address_space(1))) i2_ gi2;
typedef __attribute__((address_space(3))) i2_ li2;
__device__ __forceinline__ void push8(void *to, const void *room) { __builtin_amdgcn_global_store_async_from_lds_b64((gi2 *)to, (li2 *)room, 0, 24); }
template <class F> __device__ __forceinline__ void add_parts(const RowsOut &p, int row, float (&x)[8], const F &beside) {
  const int l = threadIdx.x & 31, rows = p.q.n, splits = p.splits;
  const f4 *const from = (const f4 *)(p.logits + (size_t)row * 256 + l * 4);
  f4 v[2][8][2];
  const auto ask = [&](auto half, int s0) __attribute__((always_inline)) {
UNROLL
    for (int s = 0; s < 8; s++) { const f4 *at = from + (size_t)(s0 + s) * rows * 64; v[half][s][0] = at[0]; v[half][s][1] = at[32]; }
  };
  const auto add = [&](auto half) __attribute__((always_inline)) {
UNROLL
    for (int s = 0; s < 8; s++)
UNROLL
      for (int k = 0; k < 8; k++) x[k] += v[half][s][k >> 2][k & 3];
  };
  const std::integral_constant<int, 0> one; const std::integral_constant<int, 1> two;
  if (splits % 8) {
UNROLL
    for (int s = 0; s < 4; s++) { const f4 *at = from + (size_t)s * rows * 64; const f4 a = at[0], b = at[32]; for (int k = 0; k < 4; k++) { x[k] += a[k]; x[4 + k] += b[k]; } }
    beside();
    return;
  }
  ask(one, 0);
  if (splits == 8) { beside(); add(one); return; }
  ask(two, 8);
  for (int s0 = 16; s0 < splits; s0 += 16) { add(one); ask(one, s0); add(two); ask(two, s0 + 8); }
  add(one);
  beside();
  add(two);
}
__device__ __forceinline__ void choose(const RowsOut &p, float (&x)[8], const f4 (&bias)[2], int *picks, float *coef) {
  const int l = threadIdx.x & 31;
  float by[8];
UNROLL
  for (int k = 0; k < 8; k++) { x[k] = __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(x[k] * p.multiplier * -1.4426950408889634f)); by[k] = x[k] + bias[k >> 2][k & 3]; }
  float mine[8], sum = 0; int id[8];
UNROLL
  for (int n = 0; n < 8; n++) {
    float best = by[0]; int at = 0;
UNROLL
    for (int k = 1; k < 8; k++) { at = by[k] > best ? k : at; best = by[k] > best ? by[k] : best; }
    int i = __builtin_bit_cast(int, best);
    float top = fmaxf(best, __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, true, true)));
    top = fmaxf(top, dpp<8>(top)); top = fmaxf(top, dpp<4>(top)); top = fmaxf(top, dpp<2>(top)); top = fmaxf(top, dpp<1>(top));
    const int who = __builtin_ctz((unsigned)__builtin_amdgcn_ballot_w32(best == top) | 1u << 31);
    float score = 0;
UNROLL
    for (int k = 0; k < 8; k++) { score = at == k ? x[k] : score; by[k] = l == who && at == k ? -1e30f : by[k]; }
    mine[n] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, score), who));
    id[n] = __builtin_amdgcn_readlane((at >> 2) * 128 + l * 4 + (at & 3), who);
    sum += mine[n];
  }
  const float f = p.scale / (sum + p.small);
UNROLL
  for (int n = 0; n < 8; n++) if (l == n) { picks[n] = id[n]; coef[n] = mine[n] * f; }
}
constexpr int ROWS8 = 8;
template <bool FP4> __device__ __forceinline__ void send_rows(const RowsOut &p) {
  constexpr int ROW = FP4 ? 2048 : 8192, ROUNDS = FP4 ? 3 : 2, TEAMS = NW / ROWS8;
  struct Batch { v4 codes[ROWS8 * ROW / 16]; unsigned char scales[ROWS8 * 128]; int picks[ROWS8 * 8]; float coef[ROWS8 * 8]; };
  __shared__ Batch room[ROUNDS][TEAMS];
  const Link q = p.q;
  char *const codes[W] = {p.codes[0], p.codes[1], p.codes[2], p.codes[3]}, *const scales[W] = {p.scales[0], p.scales[1], p.scales[2], p.scales[3]};
  char *const picks[W] = {p.all_picks[0], p.all_picks[1], p.all_picks[2], p.all_picks[3]}, *const coef[W] = {p.all_coef[0], p.all_coef[1], p.all_coef[2], p.all_coef[3]};
  const int l = threadIdx.x & 31, wv = (threadIdx.x >> 5) % ROWS8, team = threadIdx.x / (32 * ROWS8), first = q.me * q.n, end = first + rows_of(q, q.me);
  const int begin = first / ROWS8 + team * q.senders + blockIdx.x, step = q.senders * TEAMS, round = q.senders * TEAMS * ROWS8;
  __shared__ f4 weights[1024];
  f4 bias[2] = {};
UNROLL
  for (int i = 0; i < 2; i++) weights[threadIdx.x + i * NT] = p.weight[threadIdx.x + i * NT];
  if (p.logits)
UNROLL
    for (int c = 0; c < 2; c++) bias[c] = *(const f4 *)(p.bias + c * 128 + l * 4);
  const auto say = [&](int batch) __attribute__((always_inline)) {
    const int tok = batch * ROWS8 + l;
    if (wv == 0 && l < ROWS8 && tok >= first && tok < end)
UNROLL
      for (int o = 0; o < W; o++) tell(q.word[o] + q.me * MAXN + tok - first, q.want);
  };
  int k = 0, said = begin, open = 0;
  for (int batch = begin, at = (first / ROWS8 + blockIdx.x) * ROWS8; at < end; at += round, batch += step, k = k == ROUNDS - 1 ? 0 : k + 1) {
    if (open == ROUNDS) { group_answered(); group_barrier(); for (; open; open--, said += step) say(said); }
    Batch &b = room[k][team];
    const int tok = batch * ROWS8 + wv;
    if (tok >= first && tok < end) {
      const v4 *from = (const v4 *)(p.x + (size_t)(tok - first) * 8192) + l;
      v4 x[16];
      float score[8] = {};
      const auto ask_row = [&]() __attribute__((always_inline)) {
UNROLL
        for (int i = 0; i < 16; i++) x[i] = from[i * 32];
      };
      if (p.logits) add_parts(p, tok - first, score, ask_row);
      else ask_row();
      if (p.logits) choose(p, score, bias, &b.picks[wv * 8], &b.coef[wv * 8]);
      else if (l < 8) { const int pick = p.picks[(tok - first) * 8 + l]; b.picks[wv * 8 + l] = pick < 0 ? -2 : pick; b.coef[wv * 8 + l] = p.coef[(tok - first) * 8 + l]; }
      Squares z;
UNROLL
      for (int i = 0; i < 16; i++) { const unsigned a[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
UNROLL
        for (int j = 0; j < 4; j++) { z.add(2 * j, lo(a[j])); z.add(2 * j + 1, hi(a[j])); } }
      const float r = __builtin_amdgcn_rsqf(z.all() * (1.f / 4096) + p.eps);
      if (batch == begin) group_barrier();
      constexpr int PART = FP4 ? 8 : 4;
      f4 weight[PART][2];
UNROLL
      for (int i = 0; i < 16; i++) {
        if (i % PART == 0)
UNROLL
          for (int j = 0; j < PART; j++) { weight[j][0] = weights[(i + j) * 64 + 2 * l]; weight[j][1] = weights[(i + j) * 64 + 2 * l + 1]; }
        const unsigned a[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
        const f4 w0 = weight[i % PART][0], w1 = weight[i % PART][1];
        const unsigned y[4] = {pack(lo(a[0]) * r * w0.x, hi(a[0]) * r * w0.y), pack(lo(a[1]) * r * w0.z, hi(a[1]) * r * w0.w), pack(lo(a[2]) * r * w1.x, hi(a[2]) * r * w1.y), pack(lo(a[3]) * r * w1.z, hi(a[3]) * r * w1.w)};
        if constexpr (FP4) {
          const u16x2 m = pmax(pmax(__builtin_bit_cast(u16x2, y[0] & 0x7fff7fffu), __builtin_bit_cast(u16x2, y[1] & 0x7fff7fffu)), pmax(__builtin_bit_cast(u16x2, y[2] & 0x7fff7fffu), __builtin_bit_cast(u16x2, y[3] & 0x7fff7fffu)));
          unsigned top = max((unsigned)m.x, (unsigned)m.y);
          top = max(top, dppu<2>(top)); top = max(top, dppu<1>(top));
          const int scale = scale_of(top, 2);
          ((unsigned *)b.codes)[(wv * 2048 + i * 128) / 4 + l] = (unsigned)__builtin_amdgcn_cvt_scalef32_pk8_fp4_bf16(__builtin_bit_cast(vb8, v4{y[0], y[1], y[2], y[3]}), two_to(scale));
          if ((l & 3) == 0) b.scales[wv * 128 + i * 8 + (l >> 2)] = scale;
        } else b.codes[wv * 512 + i * 32 + l] = v4{y[0], y[1], y[2], y[3]};
      }
      lds_to_stores(&b.codes[wv * (ROW / 16)]);
      DELAY(7);
UNROLL
      for (int d = 1; d <= W; d++) { const int o = (q.me + d) & 3;
UNROLL
        for (int i = 0; i < ROW / 512; i++) push((v4 *)(codes[o] + (size_t)tok * ROW + i * 512 + l * 16), &b.codes[wv * (ROW / 16) + i * 32 + l]); }
    } else if (batch == begin) group_barrier();
    group_barrier();
    if (wv == 0) {
      const auto have = [&](int row) __attribute__((always_inline)) { const int t = batch * ROWS8 + row; return t >= first && t < end; };
      const size_t at0 = (size_t)batch * ROWS8;
UNROLL
      for (int d = 1; d <= W; d++) { const int o = (q.me + d) & 3;
        if constexpr (FP4) {
          if (have(l >> 3)) push((v4 *)(scales[o] + at0 * 128 + l * 16), (v4 *)&b.scales[l * 16]);
          if (have(4 + (l >> 3))) push((v4 *)(scales[o] + at0 * 128 + 512 + l * 16), (v4 *)&b.scales[512 + l * 16]);
        }
        if (have(l >> 2)) { push8(picks[o] + at0 * 32 + l * 8, &b.picks[l * 2]); push8(coef[o] + at0 * 32 + l * 8, &b.coef[l * 2]); } }
    }
    DELAY(4);
    open++;
  }
  group_answered();
  group_barrier();
  for (; open; open--, said += step) say(said);
}
__device__ __forceinline__ i4_ now_there(const i4_ *p) {
  i4_ v; asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0" : "=&v"(v) : "v"(p) : "memory"); return v;
}
constexpr int EXPERTS = 64;
#ifndef COPIES
#define COPIES 0
#endif
constexpr int PLACES = EXPERTS + COPIES, PER_LANE = PLACES / 32;
static_assert(PLACES % 32 == 0);
#if COPIES && !defined(GIVEN_PLACES)
constexpr int COUNTED = 256, PASS_ROWS = 160, PASS = 512;
__device__ __forceinline__ int work_of(int routes) { return (int)((unsigned)(routes + PASS_ROWS - 1) / PASS_ROWS) * PASS + routes; }
template <int N> __device__ __forceinline__ int other_lane(int v) { return N == 16 ? (int)__builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, true, true) : (int)dppu<N & 15>(v); }
__device__ __forceinline__ int wave_max(int v) { v = max(v, other_lane<16>(v)); v = max(v, other_lane<8>(v)); v = max(v, other_lane<4>(v)); v = max(v, other_lane<2>(v)); return max(v, other_lane<1>(v)); }
__device__ __forceinline__ int wave_add(int v) { v += other_lane<16>(v); v += other_lane<8>(v); v += other_lane<4>(v); v += other_lane<2>(v); return v + other_lane<1>(v); }
__device__ __forceinline__ int lanes_before(int own) {
  int s = own;
  s += __builtin_amdgcn_update_dpp(0, s, 0x111, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x112, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x114, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x118, 15, 15, 1);
  const int half = __builtin_amdgcn_readlane(s, 15);
  return s + ((threadIdx.x & 31) >= 16 ? half : 0) - own;
}
__device__ __forceinline__ unsigned walk(int c, int rest) {
  unsigned taken = 0;
  const int l = threadIdx.x & 31;
#pragma clang loop unroll(disable)
  for (int i = 0; i < 32; i++) {
    const int best = __builtin_amdgcn_readfirstlane(wave_max(c > 0 && c <= rest && !(taken >> l & 1) ? c << 5 | (31 - l) : 0));
    if (!best) break;
    taken |= 1u << (31 - (best & 31)); rest -= best >> 5;
  }
  return taken;
}
#else
constexpr int COUNTED = PLACES;
#endif
__device__ __forceinline__ void sort_routes(const RowsOut &p) {
  constexpr int NV = NW, BLOCKS = 2;
#if COPIES && !defined(GIVEN_PLACES)
  __shared__ int count[COUNTED], start[COUNTED], total[4][2];
  __shared__ int all_[COUNTED], before_[COUNTED];
  __shared__ unsigned handed[4];
#else
  __shared__ int slots[256], count[PLACES], start[PLACES];
#endif
  __shared__ unsigned short place[NV * BLOCKS][32][8];
  const Link &q = p.q;
  const int t = threadIdx.x, l = t & 31, wv = t >> 5, me = blockIdx.x - q.senders, groups = gridDim.x - q.senders;
  const int blocks = (q.tokens + 31) / 32, share = (blocks + groups - 1) / groups;
#if COPIES && !defined(GIVEN_PLACES)
  if (t < COUNTED) count[t] = 0, start[t] = -1;
#else
  if (t < 256) slots[t] = p.slot[t];
  if (t < PLACES) count[t] = 0;
#endif
  group_barrier();
  i4_ held[BLOCKS][2];
UNROLL
  for (int j = 0; j < BLOCKS; j++) {
    const int nth = j * NV + wv, tok = (me * share + nth) * 32 + l;
    const bool on = nth < share && tok < q.tokens;
    if (nth >= share) continue;
    i4_ *const landed = (i4_ *)(p.all_picks[q.me] + (size_t)(on ? tok : 0) * 32);
    i4_ ids[2];
    for (Patience patience;; patience.wait(q)) {
      ids[0] = now_there(landed); ids[1] = now_there(landed + 1);
      bool open = false;
UNROLL
      for (int k = 0; k < 4; k++) open |= ids[0][k] == (int)ONES || ids[1][k] == (int)ONES;
      if (!LEFT_OPEN(on && open)) break;
    }
    ids[0] = ids[0] < -1 ? i4_{-1, -1, -1, -1} : ids[0]; ids[1] = ids[1] < -1 ? i4_{-1, -1, -1, -1} : ids[1];
    DELAY(12);
    if (on) { lay_ones<4>((v4 *)landed); lay_ones<4>((v4 *)landed + 1); ((i4_ *)p.kept)[tok * 2] = ids[0]; ((i4_ *)p.kept)[tok * 2 + 1] = ids[1]; }
UNROLL
    for (int c = 0; c < 2; c++) {
      const i4_ id = ids[c];
UNROLL
      for (int k = 0; k < 4; k++) {
#if COPIES && !defined(GIVEN_PLACES)
        const int e = !on || id[k] < 0 ? -1 : id[k] & 255;
#else
        const int e = !on || id[k] < 0 ? -1 : slots[id[k] & 255];
#endif
        held[j][c][k] = e;
        if (e >= 0) place[nth][l][c * 4 + k] = __hip_atomic_fetch_add(&count[e], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      }
    }
  }
  group_barrier();
  u64 *const joined = (u64 *)(p.counts + groups * COUNTED);
  DELAY(6);
#ifdef FAULT_JOIN
  if (wv == 0) { p.counts[me * COUNTED + t] = count[t]; stored(); }
  group_barrier();
  if (wv == 1) { for (int i = 0; i < 40; i++) __builtin_amdgcn_s_sleep(8); p.counts[me * COUNTED + t] = count[t]; }
#else
  if (t < COUNTED) p.counts[me * COUNTED + t] = count[t];
  stored();
  group_barrier();
#endif
  if (t == 0) tell(joined + me * 32, q.want);
#if COPIES && !defined(GIVEN_PLACES)
  if (wv < 4) {
    await(q, joined + l * 32, l < groups);
    int n[32][2] = {}, all[2] = {}, before[2] = {};
UNROLL
    for (int g = 0; g < 32; g++) if (g < groups)
UNROLL
      for (int h = 0; h < 2; h++) n[g][h] = p.counts[g * COUNTED + wv * EXPERTS + h * 32 + l];
UNROLL
    for (int g = 0; g < 32; g++)
UNROLL
      for (int h = 0; h < 2; h++) { all[h] += n[g][h]; if (g < me) before[h] += n[g][h]; }
UNROLL
    for (int h = 0; h < 2; h++) all_[wv * EXPERTS + h * 32 + l] = all[h], before_[wv * EXPERTS + h * 32 + l] = before[h];
    const int copied = l < COPIES ? work_of(all[0]) : 0, room = wave_add(copied), sum = wave_add(work_of(all[0]) + work_of(all[1]));
    if (l == 0) total[wv][0] = sum, total[wv][1] = room;
    group_barrier();
    int r[4], h[4], x[4] = {}, every = 0;
UNROLL
    for (int g = 0; g < 4; g++) r[g] = __builtin_amdgcn_readfirstlane(total[g][0]), h[g] = __builtin_amdgcn_readfirstlane(total[g][1]), every += r[g];
    const int mean = (every + 3) >> 2;
UNROLL
    for (int turn = 0; turn < 2; turn++)
UNROLL
      for (int g = 0; g < 4; g++) x[g] = min(h[g], max(0, r[g] + x[(g + 3) & 3] - mean));
    int rest = 0;
UNROLL
    for (int g = 0; g < 4; g++) rest = g == wv && x[g] ? x[g] + PASS / 2 : rest;
    const unsigned on = walk(copied, rest);
    if (l == 0) handed[wv] = on;
    group_barrier();
  } else { group_barrier(); group_barrier(); }
  if (wv == 0) {
    const int front = (q.me + 3) & 3;
    const unsigned mine = handed[q.me], theirs = handed[front];
    int all[PER_LANE], from[PER_LANE], at[PER_LANE], tile[PER_LANE], sum = 0, sums = 0;
UNROLL
    for (int h = 0; h < PER_LANE; h++) {
      from[h] = h < 2 ? q.me * EXPERTS + h * 32 + l : front * EXPERTS + (h - 2) * 32 + l;
      all[h] = (h == 0 && mine >> l & 1) || (h == 2 && !(theirs >> l & 1)) ? 0 : all_[from[h]];
    }
UNROLL
    for (int h = 0; h < PER_LANE; h++) {
      const int own = all[h] | ((all[h] + (1 << p.tile) - 1) >> p.tile) << 20, s = lanes_before(own), whole = __builtin_amdgcn_readlane(s + own, 31);
      at[h] = sum + (s & 0xfffff); tile[h] = sums + (s >> 20);
      sum += whole & 0xfffff; sums += whole >> 20;
      if (all[h]) start[from[h]] = at[h] + before_[from[h]];
    }
#else
  if (wv == 0) {
    await(q, joined + l * 32, l < groups);
    int before[PER_LANE] = {}, all[PER_LANE] = {}, n[32][PER_LANE] = {};
UNROLL
    for (int g = 0; g < 32; g++) if (g < groups)
UNROLL
      for (int h = 0; h < PER_LANE; h++) n[g][h] = p.counts[g * COUNTED + h * 32 + l];
UNROLL
    for (int g = 0; g < 32; g++)
UNROLL
      for (int h = 0; h < PER_LANE; h++) { all[h] += n[g][h]; if (g < me) before[h] += n[g][h]; }
    int at[PER_LANE], tile[PER_LANE], sum = 0, sums = 0;
UNROLL
    for (int h = 0; h < PER_LANE; h++)
UNROLL
      for (int e = 0; e < 32; e++) {
        const int n = __builtin_amdgcn_readlane(all[h], e);
        if (l == e) { at[h] = sum; tile[h] = sums; }
        sum += n; sums += (n + (1 << p.tile) - 1) >> p.tile;
      }
UNROLL
    for (int h = 0; h < PER_LANE; h++) start[h * 32 + l] = at[h] + before[h];
#endif
    group_barrier();
    if (me == 0) {
UNROLL
      for (int h = 0; h < PER_LANE; h++) {
        const int e = h * 32 + l;
        p.count[e] = all[h]; p.first[e] = at[h]; p.first_tile[e] = tile[h];
        for (int b = 0; b << p.tile < all[h]; b++) p.tiles[tile[h] + b] = b << 16 | e;
      }
      if (l == 0) { p.first[PLACES] = sum; p.first_tile[PLACES] = sums; }
      for (int i = sums + l; i < p.max_tiles; i += 32) p.tiles[i] = -1;
#if COPIES && !defined(GIVEN_PLACES)
      unsigned own = 0, asked = 0;
UNROLL
      for (int h = 0; h < PER_LANE; h++) own += all[h] * ((unsigned)from[h] * 2654435761u | 1u);
UNROLL
      for (int h = 0; h < 8; h++) asked += all_[h * 32 + l] * ((unsigned)(h * 32 + l) * 2654435761u | 1u);
      const int add[4] = {wave_add((int)own), wave_add((int)asked), sum, sums};
      if (l == 0)
UNROLL
        for (int i = 0; i < 4; i++) __hip_atomic_fetch_add(p.tally + i, (unsigned)add[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
    }
  } else group_barrier();
UNROLL
  for (int j = 0; j < BLOCKS; j++) {
    const int nth = j * NV + wv, tok = (me * share + nth) * 32 + l;
    if (nth >= share) continue;
UNROLL
    for (int c = 0; c < 2; c++) {
      i4_ to;
UNROLL
      for (int k = 0; k < 4; k++) {
        const int e = held[j][c][k];
#if COPIES && !defined(GIVEN_PLACES)
        const int first = start[e & 255];
        to[k] = e < 0 || first < 0 ? -1 : first + place[nth][l][c * 4 + k];
        if (to[k] >= 0) p.gather[to[k]] = tok * 8 + c * 4 + k;
#else
        to[k] = e < 0 ? -1 : start[e & (COPIES ? 127 : 63)] + place[nth][l][c * 4 + k];
        if (e >= 0) p.gather[to[k]] = tok * 8 + c * 4 + k;
#endif
      }
      if (tok < q.tokens) *(i4_ *)(p.row + (size_t)tok * 8 + c * 4) = to;
    }
  }
UNROLL
  for (int j = 0; j < BLOCKS; j++) {
    const int nth = j * NV + wv, tok = (me * share + nth) * 32 + l;
    if (nth >= share) continue;
    const int s = tok / q.n;
    await(q, q.word[q.me] + s * MAXN + tok - s * q.n, tok < q.tokens);
  }
}
extern "C" __global__ __launch_bounds__(NT) void rows_out(RowsOut p) { PREFETCH_CODE(rows_out_bf16); if ((int)blockIdx.x < p.q.senders) send_rows<true>(p); else sort_routes(p); }
extern "C" __global__ __launch_bounds__(NT) void rows_out_bf16(RowsOut p) { PREFETCH_CODE(sums_back); if ((int)blockIdx.x < p.q.senders) send_rows<false>(p); else sort_routes(p); }

struct SumsBack {
  Link q;
  const char *y;
  const int *row;
  const float *coef;
  const f4 *weight;
  char *landing[W];
  char *codes, *scales;
  float eps;
  int pairs;
  const u64 *ended;
  u64 number;
};
constexpr int PAIRS = NW / 2, MOST = 16;
struct Meeting {
  unsigned *count; float (*part)[2]; int l, half, n;
  __device__ __forceinline__ float sum(float z, const Link &q) {
    if (l == 0) part[n & 1][half] = z;
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (l == 0) __hip_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    n++;
    Patience patience;
    for (unsigned looks = 0;;) {
      unsigned v = 0;
      if (l == 0) v = __hip_atomic_load(count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      if (__builtin_amdgcn_readfirstlane(v) >= 2u * n) break;
      if (!(++looks & 1023)) patience.wait(q);
    }
    asm volatile("" : : : "memory");
    return wave_sum(l < 2 ? part[(n - 1) & 1][l] : 0.f);
  }
};
__device__ __forceinline__ void send_sums(const SumsBack &p) {
  constexpr int SLOTS = 2;
  __shared__ v4 room[PAIRS][SLOTS][512];
  __shared__ unsigned count[PAIRS * 32];
  __shared__ float parts[PAIRS][2][2];
  const Link q = p.q;
  char *const landing[W] = {p.landing[0], p.landing[1], p.landing[2], p.landing[3]};
  const int l = threadIdx.x & 31, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), pair = wv >> 1, half = wv & 1;
  const int first = (pair >> 1) * q.senders * 2 + blockIdx.x * 2 + (pair & 1), step = q.senders * PAIRS;
  const auto owner = [&](int u) __attribute__((always_inline)) { return (q.me + 1 + (u & 3)) & 3; };
  const auto exists = [&](int u) __attribute__((always_inline)) { return u < W * q.n && (u >> 2) < rows_of(q, owner(u)); };
  if (l == 0 && half == 0) count[pair * 32] = 0;
  f4 weight[8][2];
UNROLL
  for (int i = 0; i < 8; i++)
UNROLL
    for (int h = 0; h < 2; h++) weight[i][h] = p.weight[(half * 8 + i) * 64 + 2 * l + h];
  int row[4]; int coef[4]; unsigned have[4];
UNROLL
  for (int c = 0; c < 4; c++) {
    const int u = first + (c * 4 + l / 8) * step;
    const bool on = exists(u);
    const size_t at = on ? ((size_t)owner(u) * q.n + (u >> 2)) * 8 + l % 8 : 0;
    row[c] = p.row[at]; coef[c] = __builtin_bit_cast(int, p.coef[at]); have[c] = on;
  }
UNROLL
  for (int c = 0; c < 4; c++) have[c] = (unsigned)__builtin_amdgcn_ballot_w32(have[c] && row[c] >= 0);
  group_barrier();
  Meeting meeting{&count[pair * 32], parts[pair], l, half, 0};
  const auto routes = [&](int j) __attribute__((always_inline)) { return have[j >> 2] >> (8 * (j & 3)) & 0xffu; };
  const auto from_table = [&](const int (&t)[4], int j, int k) __attribute__((always_inline)) { return (int)__builtin_amdgcn_readlane(t[j >> 2], 8 * (j & 3) + k); };
  v4 next[8];
  const auto load = [&](int j, int k) __attribute__((always_inline)) {
    const v4 *from = (const v4 *)(p.y + (size_t)(unsigned)from_table(row, j, k) * 8192 + half * 4096) + l;
UNROLL
    for (int i = 0; i < 8; i++) next[i] = from[i * 32];
  };
  const auto after = [&](int j) __attribute__((always_inline)) { for (; j < MOST && !routes(j); j++); return j; };
  if (p.ended) {
    if (wv == 0) for (Patience patience; !__builtin_amdgcn_ballot_w32(look(p.ended) >= p.number);) patience.wait(q);
    group_barrier();
  }
  int ahead = after(0);
  if (ahead < MOST) load(ahead, __builtin_ctz(routes(ahead)));
  int k = 0;
  for (int j = 0; j < MOST; j++) {
    const int u = first + j * step;
    if (!exists(u)) { if (u >= W * q.n) break; continue; }
    unsigned left = routes(j);
    char *const to = landing[owner(u)] + ((size_t)(u >> 2) * W + q.me) * 8192 + half * 4096 + l * 16;
    if (!left) { if (l == 0) store((v4 *)to, NOTHING); continue; }
    float sum[8][8] = {};
    while (left) {
      const float c = __builtin_bit_cast(float, from_table(coef, j, __builtin_ctz(left)));
      left &= left - 1;
      v4 x[8];
UNROLL
      for (int i = 0; i < 8; i++) { x[i] = next[i]; asm volatile("" : "+v"(x[i])); }
      if (left) load(j, __builtin_ctz(left));
      else if ((ahead = after(j + 1)) < MOST) load(ahead, __builtin_ctz(routes(ahead)));
      const auto value = [&](int i, int e) __attribute__((always_inline)) { const unsigned v = x[i][e >> 1]; return (e & 1 ? hi(v) : lo(v)) * weight[i][e >> 2][e & 3]; };
      Squares z;
UNROLL
      for (int i = 0; i < 8; i++)
UNROLL
        for (int e = 0; e < 8; e++) z.add(e, value(i, e));
      const float r = __builtin_amdgcn_rsqf(meeting.sum(z.all(), q) * (1.f / 4096) + p.eps) * c;
UNROLL
      for (int i = 0; i < 8; i++)
UNROLL
        for (int e = 0; e < 8; e++) sum[i][e] += value(i, e) * r;
    }
    landed_upto<8 * (SLOTS - 1)>();
    v4 *const mine = room[pair][k] + half * 256 + l;
UNROLL
    for (int i = 0; i < 8; i++) mine[i * 32] = not_ones(v4{pack(sum[i][0], sum[i][1]), pack(sum[i][2], sum[i][3]), pack(sum[i][4], sum[i][5]), pack(sum[i][6], sum[i][7])});
    lds_to_stores(mine - l);
UNROLL
    for (int i = 0; i < 8; i++) push((v4 *)(to + i * 512), mine + i * 32);
    DELAY(5);
    k = k == SLOTS - 1 ? 0 : k + 1;
  }
  async_done();
  stored();
}
__device__ __forceinline__ void add_sums(const SumsBack &p) {
  __shared__ unsigned char bytes[NW][64];
  const Link &q = p.q;
  const int l = threadIdx.x & 31, wv = threadIdx.x >> 5, rows = rows_of(q, q.me);
  for (int u = wave(blockIdx.x - q.senders, gridDim.x - q.senders); u < 2 * rows; u += ((int)gridDim.x - q.senders) * NW) {
    const int g = u >> 1, half = u & 1;
    v4 *const box = (v4 *)(p.landing[q.me] + (size_t)g * W * 8192 + half * 4096) + l;
    v4 x[W][8];
    unsigned open = (1u << W) - 1, empty = 0;
    for (Patience patience; open; patience.wait(q)) {
UNROLL
      for (int s = 0; s < W; s++) if (open >> s & 1)
UNROLL
        for (int i = 0; i < 8; i++) x[s][i] = fresh(box + s * 512 + i * 32);
UNROLL
      for (int s = 0; s < W; s++) if (open >> s & 1) {
        bool any = false;
UNROLL
        for (int i = 0; i < 8; i++) any |= open_words(x[s][i]);
        const unsigned waiting = LEFT_OPEN(any);
        const auto begins = [&](unsigned word, unsigned with) __attribute__((always_inline)) { return (unsigned)__builtin_amdgcn_readfirstlane((int)word) == with; };
        const bool nothing = begins(x[s][0].x, NOTHING.x) && begins(x[s][0].y, NOTHING.y) && begins(x[s][0].z, NOTHING.z) && begins(x[s][0].w, NOTHING.w);
        if (!waiting || nothing) open &= ~(1u << s);
        if (nothing) empty |= 1u << s;
      }
      if (!open) break;
    }
    DELAY(11);
UNROLL
    for (int s = 0; s < W; s++)
UNROLL
      for (int i = 0; i < 8; i++) { lay_ones<5>(box + s * 512 + i * 32); if (empty >> s & 1) x[s][i] = v4{0, 0, 0, 0}; }
UNROLL
    for (int i = 0; i < 8; i++) {
      float a[8] = {};
UNROLL
      for (int s = 0; s < W; s++) { const unsigned w[4] = {x[s][i].x, x[s][i].y, x[s][i].z, x[s][i].w};
UNROLL
        for (int k = 0; k < 4; k++) { a[2 * k] += lo(w[k]); a[2 * k + 1] += hi(w[k]); } }
      unsigned v[4];
UNROLL
      for (int k = 0; k < 4; k++) v[k] = pack(a[2 * k], a[2 * k + 1]);
      int scale;
      *(v2 *)(p.codes + code_at(g, half * 8 + i, l, 4096, p.pairs)) = mxfp8(v, scale);
      if ((l & 3) == 0) bytes[wv][i * 8 + (l >> 2)] = scale;
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (l < 8) *(v2 *)(p.scales + (size_t)g * 128 + half * 64 + l * 8) = *(const v2 *)(bytes[wv] + l * 8);
  }
  stored();
}
extern "C" __global__ __launch_bounds__(NT) void sums_back(SumsBack p) { PREFETCH_CODE(cross_codes); if ((int)blockIdx.x < p.q.senders) send_sums(p); else add_sums(p); }

struct Cross {
  const char *branch;
  const f4 *stream; f4 *out;
  const f4 *post, *alpha, *beta, *following;
  char *next;
  char *codes, *scales;
  float post_eps, eps;
  int rows;
  int marks;
  int pairs;
  int states;
  char *state[W];
};
constexpr int STATES = 5;
constexpr int TEAM = 8, HELD = 2;
struct CrossRoom { f4 vectors[4][2048], streams[2][HELD][2048]; float sums[2][NW]; unsigned char bytes[2][256]; };
template <bool POST, bool NEXT, bool CODES, bool STATE> __device__ __forceinline__ void cross_rows(const Cross &p, CrossRoom &room, __amdgpu_named_workgroup_barrier_t *meetings) {
  constexpr int C = 4, VECTORS = POST ? 4 : 3;
  auto &vectors = room.vectors; auto &streams = room.streams; auto &sums = room.sums; auto &bytes = room.bytes;
  const int l = threadIdx.x & 31, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), team = wv / TEAM, part = wv % TEAM;
  const auto mine = [&](auto f) __attribute__((always_inline)) { if (team == 0) f(&meetings[1]); else f(&meetings[2]); };
  const int step = gridDim.x * 2, first = blockIdx.x * 2 + team;
  const auto ask = [](const f4 *from, const f4 *to) __attribute__((always_inline)) { __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)from, (li4 *)to, 0, 0); };
  const auto ask_stream = [&](int place, int g) __attribute__((always_inline)) {
    const f4 *from = p.stream + (size_t)g * 2048 + (part * C) * 64 + l, *to = streams[team][place] + (part * C) * 64 + l;
UNROLL
    for (int i = 0; i < 2 * C; i++) ask(from + i * 32, to + i * 32);
  };
  v4 xb[2][C];
  const auto ask_branch = [&](int place, int g) __attribute__((always_inline)) {
    const v4 *b = (const v4 *)(p.branch + (size_t)(g < p.rows ? g : first < p.rows ? first : 0) * 16384) + (part * C) * 32 + l;
UNROLL
    for (int c = 0; c < C; c++) xb[place][c] = fresh(b + c * 32);
  };
  {
    const f4 *const from[4] = {p.alpha, p.beta, p.following, p.post};
UNROLL
    for (int i = 0; i < VECTORS * 4; i++) ask(from[i / 4] + (wv * 4 + i % 4) * 32 + l, vectors[i / 4] + (wv * 4 + i % 4) * 32 + l);
  }
  int under_way = 0;
  if (first < p.rows) ask_stream(0, first), under_way++;
  if (first + step < p.rows) ask_stream(1, first + step), under_way++;
  ask_branch(0, first);
  if (part == 0) mine([](auto *b) __attribute__((always_inline)) { __builtin_amdgcn_s_barrier_init(b, TEAM); });
  const auto landed = [](int rows) __attribute__((always_inline)) { if (rows == 2) landed_upto<4 * C>(); else if (rows == 1) landed_upto<2 * C>(); else landed_upto<0>(); };
  landed(under_way);
  group_barrier();
  mine([](auto *b) __attribute__((always_inline)) { __builtin_amdgcn_s_barrier_join(b); });
  f4 wa[C][2], wb[C][2], wf[C][2], wp[C][2];
UNROLL
  for (int c = 0; c < C; c++)
UNROLL
    for (int h = 0; h < 2; h++) { const int at = (part * C + c) * 64 + 2 * l + h; wa[c][h] = vectors[0][at]; wb[c][h] = vectors[1][at]; wf[c][h] = vectors[2][at]; if constexpr (POST) wp[c][h] = vectors[3][at]; }
  group_barrier();
  const auto meet = [&]() __attribute__((always_inline)) {
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    mine([](auto *b) __attribute__((always_inline)) { __builtin_amdgcn_s_barrier_signal_var(b, TEAM); });
    __builtin_amdgcn_s_barrier_wait(1);
    asm volatile("" : : : "memory");
  };
  const auto row_of = [&](auto turn, int g) __attribute__((always_inline)) {
    constexpr int T = decltype(turn)::value;
    const auto total = [&](const Squares &of, int k) __attribute__((always_inline)) {
      const float z = of.all();
      if (l == 0) sums[k][wv] = z;
      meet();
      return wave_sum(l < TEAM ? sums[k][team * TEAM + l] : 0.f);
    };
    ask_branch(1 - T, g + step);
    f4 xr[C][2];
    const auto take_stream = [&]() __attribute__((always_inline)) {
      landed(g + step < p.rows ? 1 : 0);
UNROLL
      for (int c = 0; c < C; c++)
UNROLL
        for (int h = 0; h < 2; h++) xr[c][h] = streams[team][T][(part * C + c) * 64 + 2 * l + h];
      asm volatile("s_wait_dscnt 0x0" : : : "memory");
      if (g + 2 * step < p.rows) ask_stream(T, g + 2 * step);
    };
    if constexpr (!STATE) take_stream();
    const size_t row = g;
    if (p.marks) {
      v4 *b = (v4 *)(p.branch + row * 16384) + (part * C) * 32 + l;
      const auto open = [&]() __attribute__((always_inline)) {
        bool any = false;
UNROLL
        for (int c = 0; c < C; c++) any |= open_halves(xb[T][c]);
        return LEFT_OPEN(any) != 0;
      };
      if (__builtin_expect(open(), 0)) {
        u64 t0 = 0;
        unsigned k = 1;
        do {
          __builtin_amdgcn_s_sleep(NAP);
          if ((k++ & 255) == 0) {
            const u64 now = wall_clock64();
            if (!t0) t0 = now;
            if (__builtin_amdgcn_ballot_w32(now - t0 > PATIENCE)) asm volatile("s_trap 2");
          }
          ask_branch(T, g);
        } while (open());
      }
UNROLL
      for (int c = 0; c < C; c++) lay_ones<7>(b + c * 32);
    }
    float v[C][8];
    Squares z, y2;
UNROLL
    for (int c = 0; c < C; c++) { const unsigned w[4] = {xb[T][c].x, xb[T][c].y, xb[T][c].z, xb[T][c].w};
UNROLL
      for (int k = 0; k < 8; k++) { float f = k & 1 ? hi(w[k >> 1]) : lo(w[k >> 1]); if constexpr (POST) f *= wp[c][k >> 2][k & 3]; v[c][k] = f; z.add(k, f); } }
    const float rb = __builtin_amdgcn_rsqf(total(z, 0) * (1.f / 8192) + p.post_eps);
    if constexpr (STATE) take_stream();
UNROLL
    for (int c = 0; c < C; c++) {
UNROLL
      for (int k = 0; k < 8; k++) { const float f = __builtin_fmaf(xr[c][k >> 2][k & 3], wa[c][k >> 2][k & 3], v[c][k] * rb * wb[c][k >> 2][k & 3]); v[c][k] = f; y2.add(k, f); }
      f4 *to = p.out + row * 2048 + (part * C + c) * 64 + 2 * l; to[0] = f4{v[c][0], v[c][1], v[c][2], v[c][3]}; to[1] = f4{v[c][4], v[c][5], v[c][6], v[c][7]};
      if constexpr (STATE) if (g < p.states)
UNROLL
        for (int o = 0; o < W; o++) store((v4 *)(p.state[o] + row * (STATES * 16384) + (part * C + c) * 512 + l * 16), v4{pack(v[c][0], v[c][1]), pack(v[c][2], v[c][3]), pack(v[c][4], v[c][5]), pack(v[c][6], v[c][7])});
    }
    const float rn = __builtin_amdgcn_rsqf(total(y2, 1) * (1.f / 8192) + p.eps);
UNROLL
    for (int c = 0; c < C; c++) {
      unsigned w[4];
UNROLL
      for (int k = 0; k < 4; k++) w[k] = pack(v[c][2 * k] * rn * wf[c][k >> 1][2 * (k & 1)], v[c][2 * k + 1] * rn * wf[c][k >> 1][2 * (k & 1) + 1]);
      if constexpr (NEXT) *((v4 *)(p.next + row * 16384) + (part * C + c) * 32 + l) = v4{w[0], w[1], w[2], w[3]};
      if constexpr (CODES) {
        int scale;
        *(v2 *)(p.codes + code_at(row, part * C + c, l, 8192, p.pairs)) = mxfp8(w, scale);
        if ((l & 3) == 0) bytes[team][(part * C + c) * 8 + (l >> 2)] = scale;
      }
    }
    if constexpr (CODES) {
      meet();
      if (part == 0) *(v2 *)(p.scales + row * 256 + l * 8) = *(const v2 *)(bytes[team] + l * 8);
    }
  };
  for (int g = first; g < p.rows; g += step) {
    row_of(std::integral_constant<int, 0>{}, g);
    if ((g += step) >= p.rows) break;
    row_of(std::integral_constant<int, 1>{}, g);
  }
  asm volatile("s_nop 0\n\ts_barrier_leave" : : : "memory", "scc");
  if constexpr (STATE) stored();
}
#define CROSS(NAME, NEXT, ...) extern "C" __global__ __launch_bounds__(NT) void NAME(Cross p) {                    \
    PREFETCH_CODE(NEXT);                                                                                                \
    __shared__ __align__(16) CrossRoom room;                                                                            \
    __shared__ __amdgpu_named_workgroup_barrier_t meetings[3];           \
    if (p.post) cross_rows<true, __VA_ARGS__>(p, room, meetings); else cross_rows<false, __VA_ARGS__>(p, room, meetings); \
  }
CROSS(cross_codes, cross_next, false, true, false)
CROSS(cross_next, cross_both, true, false, false)
CROSS(cross_both, cross_state, true, true, false)
CROSS(cross_state, code_end, false, true, true)
CODE_END
"""


@functools.cache
def _module(device: int, rows: int, flags: tuple[str, ...]) -> ctypes.c_void_p:
    module = ctypes.c_void_p()
    code = compile_hip(_SOURCE, flags=(f"-DMAXN={rows}", *flags))
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    return module


@functools.cache
def _function(name: str, device: int, rows: int, flags: tuple[str, ...] = ()) -> int:
    module, fn = _module(device, rows, flags), ctypes.c_void_p()
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, name.encode())
    _check(rc, f"kernel {name}")
    return fn.value


def _launch(function: int, groups: int, args: bytes, device: torch.device, threads: int = 512, beside: bool = False) -> None:
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = current_raw_stream(device.index)
    if beside:
        grid = (groups * threads, 1, 1, threads, 1, 1)
        rc = _hip().hipExtModuleLaunchKernel(
            ctypes.c_void_p(function), *grid, 0, stream, None, ctypes.addressof(extra), None, None, 1
        )
    else:
        grid = (groups, 1, 1, threads, 1, 1)
        rc = _hip().hipModuleLaunchKernel(function, *grid, 0, stream, None, ctypes.addressof(extra))
    _check(rc, "launch")


class Routing(NamedTuple):

    slot: torch.Tensor
    picks: torch.Tensor | None = None
    coef: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    multiplier: float = 1.0
    scale: float = 1.0
    small: float = 0.0


class Arrived(NamedTuple):
    rows: torch.Tensor
    scales: torch.Tensor | None
    picks: torch.Tensor
    coef: torch.Tensor
    gather: torch.Tensor
    row: torch.Tensor
    count: torch.Tensor
    first: torch.Tensor
    first_tile: torch.Tensor
    tiles: torch.Tensor
    copies: int = 0


class Views(NamedTuple):

    queries: torch.Tensor
    attended: torch.Tensor
    attended_rows: torch.Tensor
    branches: torch.Tensor
    quantized: tuple[torch.Tensor, torch.Tensor]
    bf16: tuple[torch.Tensor, None]
    picks: tuple[torch.Tensor, torch.Tensor]
    order: tuple[torch.Tensor, torch.Tensor]
    row: torch.Tensor


class PromptExchange:
    """What one rank shares for the exchanges, created collectively."""

    groups = {
        "heads_out": (192, 64),
        "keys_out": (192, 64),
        "heads_back": (96, 160),
        "rows_out": (224, 16),
        "sums_back": (208, 48),
    }

    def __init__(self, rank: int, cpu_group, device: torch.device, max_tokens: int, flags=()) -> None:
        from vllm.models.ergo.amd.ops.exchange_gfx1250 import _share

        assert dist.get_world_size(cpu_group) == WORLD and max_tokens <= MAX_TOKENS
        self.rank, self.device, self.max_tokens, self.flags = rank, device, max_tokens, tuple(flags)
        self.rows = rows = -(-max_tokens // WORLD)
        tokens = rows * WORLD
        new = functools.partial(torch.empty, device=device, dtype=torch.uint8)
        sizes = (
            tokens * 2048,
            tokens * 512,
            rows * 16384,
            tokens * 2048,
            tokens * 8192,
            tokens * 128,
            tokens * 32,
            tokens * 32,
            rows * 32768,
            tokens * 512,
        )
        starts, end = [], 0
        for size in sizes:
            starts.append(end)
            end += -(-size // 2**21) * 2**21
        self._block = new(end).fill_(255)

        def area(i: int, dtype: torch.dtype, columns: int) -> torch.Tensor:
            part = self._block[starts[i] : starts[i] + sizes[i]]
            return part.view(dtype).view(tokens, columns)

        self.queries = area(0, torch.uint8, 2048)
        self.codes = area(3, torch.uint8, 2048)
        self.normed = area(4, torch.bfloat16, POOLED)
        self.scales = area(5, torch.uint8, 128)
        self._kept = torch.empty((tokens, 8), dtype=torch.int32, device=device)
        self.coef = area(7, torch.float32, 8)
        self.states: torch.Tensor | None = None
        self._states_at = [0] * WORLD
        words = ctypes.c_void_p()
        count = WORLD * rows + 1
        hip = _hip()
        rc = hip.hipExtMallocWithFlags(ctypes.byref(words), 8 * count, _UNCACHED)
        _check(rc, "hand-over words")
        _check(hip.hipMemsetD32(words, 0, 2 * count), "hand-over words")
        self._stop = words.value + 8 * (count - 1)
        torch.cuda.synchronize(device)
        shared = _share([self._block.data_ptr(), words.value], rank, cpu_group)
        self._landing = [[p + s for p in shared[:WORLD]] for s in starts]
        self._words = shared[WORLD:]
        self.number, self._last, self._unread = 0, "", False
        self._counts = torch.zeros(32 * (256 + 64), dtype=torch.int32, device=device)
        self._arrived = torch.zeros(128, dtype=torch.int32, device=device)
        self._arrived_word = self._arrived[64:]
        self.branches = torch.full((rows, HIDDEN // 2), -1, dtype=torch.int32, device=device).view(torch.bfloat16)
        self.attended = torch.full((tokens, HEADS * HEAD // 2), -1, dtype=torch.int32, device=device).view(torch.bfloat16)
        integers = functools.partial(torch.empty, dtype=torch.int32, device=device)
        self._gather, self._row = integers(8 * tokens), integers(8 * tokens)
        self._tables = [integers(k) for k in (EXPERTS, EXPERTS + 1, EXPERTS + 1)]
        tiles = integers(2 * EXPERTS + tokens)
        self._tiles = functools.lru_cache(maxsize=4)(lambda most: tiles[:most])
        self.views = functools.lru_cache(maxsize=4)(self._views)
        for name in (*self.groups, "queries_out", "rows_out_bf16", "cross_codes", "cross_next", "cross_both", "cross_state"):
            _function(name, device.index, rows, self.flags)
        dist.barrier(group=cpu_group)

    def _views(self, tokens: int) -> Views:
        heads = (tokens, HEADS, HEAD)
        return Views(
            self.queries[:tokens].view(torch.float8_e4m3fn).view(heads),
            self.attended[:tokens].view(heads),
            self.attended[:tokens],
            self.branches[: self.share(tokens)],
            (self.codes[:tokens], self.scales[:tokens]),
            (self.normed[:tokens], None),
            (self._kept[:tokens], self.coef[:tokens]),
            (self._gather[: 8 * tokens], self._row[: 8 * tokens]),
            self._row[: 8 * tokens].view(tokens, 8),
        )

    def make_states(self, cpu_group) -> None:
        from vllm.models.ergo.amd.ops.exchange_gfx1250 import _share

        shape = self.rows * WORLD, STATES * HIDDEN
        size, at = 2 * shape[0] * shape[1], ctypes.c_void_p()
        _check(_hip().hipMalloc(ctypes.byref(at), ctypes.c_size_t(size)), "memory for the draft's states")
        self._states_at = _share([at.value], self.rank, cpu_group)[:WORLD]
        memory = torch._C._construct_storage_from_data_pointer(at.value, self.device, size)
        self.states = torch.empty(0, dtype=torch.bfloat16, device=self.device).set_(memory, 0, shape)
        dist.barrier(group=cpu_group)

    def share(self, tokens: int) -> int:
        return -(-tokens // WORLD)

    def _link(self, kind: str, tokens: int, layer: int) -> bytes:
        if kind == self._last:
            raise RuntimeError(f"two exchanges {kind} in a row: the second could overtake")
        if self._unread and kind != "heads_back":
            raise RuntimeError(f"{kind} before `heads_back`, which clears the queries")
        assert tokens > 8 or tokens % WORLD == 0, f"{tokens} rows"
        self._last = kind
        self.number = self.number % 0xFFFFFFFE + 1
        want = (layer << 16 | tokens) << 32 | self.number
        n = self.share(tokens)
        return struct.pack("<6Q4i", *self._words, self._stop, want, self.rank, n, tokens, self.groups[kind][0])

    def _go(self, kind: str, args: bytes, name: str | None = None, threads: int = 512, beside: bool = False, groups: int | None = None, function: int | None = None) -> None:
        function = function or _function(name or kind, self.device.index, self.rows, self.flags)
        groups = sum(self.groups[kind]) if groups is None else groups
        _launch(function, groups, args, self.device, threads, beside)

    @property
    def arrived(self) -> tuple[torch.Tensor, int]:
        assert self._last == "heads_out"
        return self._arrived_word, self.number

    def heads_out(self, y, positions, turn, slots, cache, eps, tokens: int, layer: int) -> None:
        assert y.shape[1] == WORLD * QKVG
        name = "heads_out" if slots is not None else "queries_out"
        self._heads("heads_out", name, y, positions, turn, slots, cache, eps, tokens, layer)
        self._unread = True

    def keys_out(self, y, positions, turn, slots, cache, eps, tokens: int, layer: int) -> None:
        assert y.shape[1] == WORLD * 2 * KV_HEADS * HEAD
        self._heads("keys_out", "keys_out", y, positions, turn, slots, cache, eps, tokens, layer)

    def _heads(self, kind, name, y, positions, turn, slots, cache, eps, tokens, layer) -> None:
        assert y.shape[0] == self.share(tokens) and y.dtype == torch.bfloat16 and y.is_contiguous()
        assert turn is None or (turn.dtype == torch.float32 and turn.shape[-1] == 64)
        assert turn is None or (positions.dtype == torch.int64 and positions.numel() >= tokens)
        where = (0, 0, 0, 0, 1)
        if slots is not None:
            assert slots.dtype == torch.int64 and slots.numel() >= tokens
            assert cache.shape[1] == KV_HEADS and cache.shape[3] == 2 * HEAD
            assert cache.element_size() == 1 and cache.stride(3) == 1
            where = (cache.data_ptr(), *cache.stride()[:3], cache.shape[2])
        pointer = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
        args = self._link(kind, tokens, layer) + struct.pack(
            "<8Qif9Q",
            *map(pointer, (y, positions, turn, slots)),
            *where,
            eps,
            *self._landing[0],
            *self._landing[9 if kind == "keys_out" else 1],
            0 if kind == "keys_out" else self._arrived.data_ptr(),
        )
        senders, most = self.groups[kind]
        waves = WORLD * -(-self.share(tokens) // 32) + -(-tokens // 8)
        self._go(kind, args, name, groups=senders + min(most, max(4, -(-waves // 4))))

    def heads_back(self, o, y, codes, scales, eps, tokens: int, layer: int, beside: bool = False, pairs: bool = False) -> None:
        n = self.share(tokens)
        assert not beside or o.data_ptr() == self.attended.data_ptr()
        assert o.shape == (tokens, HEADS * HEAD) and o.dtype == torch.bfloat16 and o.is_contiguous()
        assert codes.shape == (n + (pairs and n % 2), HIDDEN) and scales.shape == (n, HIDDEN // 32)
        assert codes.is_contiguous() and scales.is_contiguous() and y.is_contiguous()
        args = self._link("heads_back", tokens, layer) + struct.pack(
            "<9Qf2i4x",
            o.data_ptr(),
            *self._landing[2],
            y.data_ptr(),
            codes.data_ptr(),
            scales.data_ptr(),
            self.queries.data_ptr(),
            eps,
            beside,
            pairs,
        )
        self._go("heads_back", args, beside=beside)
        self._unread = False

    def ring(self, copies: int) -> None:
        self._ring = _function("rows_out", self.device.index, self.rows, (*self.flags, f"-DCOPIES={copies}"))
        places = EXPERTS + copies
        self._copies_tables = [torch.empty(places + (i > 0), dtype=torch.int32, device=self.device) for i in range(3)]

    def rows_out(
        self, x, weight, routing: "Routing", eps, tokens: int, layer: int, quantized: bool, tile: int, copies: int = 0, tally=None
    ) -> "Arrived":
        n = self.share(tokens)
        assert x.shape == (n, POOLED) and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert weight.shape == (POOLED,) and weight.dtype == torch.float32
        r, device = routing, self.device
        assert r.slot.shape == (256,) and r.slot.dtype == torch.int32
        if r.logits is None:
            assert r.picks.shape == r.coef.shape == (n, 8)
            assert r.picks.dtype == torch.int32 and r.coef.dtype == torch.float32
            assert r.picks.is_contiguous() and r.coef.is_contiguous()
        else:
            assert r.logits.dim() == 3 and r.logits.shape[1:] == (n, 256)
            assert r.logits.shape[0] in (4, 8, 16, 32, 64)
            assert r.logits.dtype == torch.float32
            assert r.logits.is_contiguous() and r.bias.dtype == torch.float32
        assert tile & (tile - 1) == 0
        places = EXPERTS + copies
        most = places - 1 - ((places - 8 * tokens - 1) // tile)
        receivers = self.groups["rows_out"][1]
        assert most <= 2 * EXPERTS + tokens and (quantized or not copies)
        views, tables = self.views(tokens), (*self._tables, self._tiles(most))
        if copies:
            tables = *self._copies_tables, tables[-1]
        gather, row = views.order
        pointer = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
        args = self._link("rows_out", tokens, layer) + struct.pack(
            "<31Q4f3i4x",
            *map(pointer, (x, weight, r.picks, r.coef, r.logits, r.bias)),
            *self._landing[3 if quantized else 4],
            *self._landing[5],
            *self._landing[6],
            *self._landing[7],
            *map(pointer, (r.slot, gather, row, *tables, self._counts, self._kept)),
            eps,
            r.multiplier,
            r.scale,
            r.small,
            0 if r.logits is None else r.logits.shape[0],
            tile.bit_length() - 1,
            most,
        )
        assert receivers <= 32 and tokens <= receivers * 32 * 32
        if copies:
            args += struct.pack("<Q", tally.data_ptr())
            self._go("rows_out", args, function=self._ring)
        else:
            self._go("rows_out", args, None if quantized else "rows_out_bf16")
        rows = views.quantized if quantized else views.bf16
        return Arrived(*rows, *views.picks, gather, views.row, *tables, copies)

    def sums_back(self, y, row, coef, weight, eps, codes, scales, tokens: int, layer: int, pairs: bool = False, ended: tuple[torch.Tensor, int] | None = None) -> None:
        n = self.share(tokens)
        assert y.shape[1] == POOLED and y.dtype == torch.bfloat16 and y.is_contiguous()
        assert row.shape == coef.shape == (tokens, 8) and row.is_contiguous() and coef.is_contiguous()
        assert row.dtype == torch.int32 and coef.dtype == torch.float32
        assert weight.shape == (POOLED,) and weight.dtype == torch.float32
        assert codes.shape == (n + (pairs and n % 2), POOLED) and scales.shape == (n, POOLED // 32)
        assert codes.is_contiguous() and scales.is_contiguous()
        args = self._link("sums_back", tokens, layer) + struct.pack(
            "<10Qfi2Q",
            *(t.data_ptr() for t in (y, row, coef, weight)),
            *self._landing[8],
            codes.data_ptr(),
            scales.data_ptr(),
            eps,
            pairs,
            0 if ended is None else ended[0].data_ptr(),
            0 if ended is None else ended[1],
        )
        self._go("sums_back", args, beside=ended is not None)

    def cross(self, branch, stream, out, weights, rows: int, following=None, codes=None, scales=None, beside=False, pairs=False, state=None) -> None:
        assert not beside or branch.data_ptr() == self.branches.data_ptr()
        assert weights.post is None or weights.post_first
        vectors = (weights.post, weights.alpha, weights.beta, weights.following)
        for w in vectors:
            assert w is None or (w.shape == (HIDDEN,) and w.dtype == torch.float32)
        assert branch.dtype == torch.bfloat16 and stream.dtype == out.dtype == torch.float32
        assert all(t.is_contiguous() and t.shape[1] == HIDDEN for t in (branch, stream, out))
        name = "cross_next" if codes is None else "cross_codes" if following is None else "cross_both"
        states, places = 0, [0] * WORLD
        if state is not None:
            assert name == "cross_codes" and self.states is not None
            place, first, states = state
            places = [p + (first * STATES + place) * HIDDEN * 2 for p in self._states_at]
            name = "cross_state"
        pointer = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
        tensors = (branch, stream, out, *vectors)
        args = struct.pack(
            "<10Q2f4i4Q",
            *map(pointer, (*tensors, following, codes, scales)),
            weights.post_eps,
            weights.following_eps,
            rows,
            beside,
            pairs,
            states,
            *places,
        )
        function = _function(name, self.device.index, self.rows, self.flags)
        _launch(function, min(max(-(-rows // 2), 1), 256), args, self.device, beside=beside)
