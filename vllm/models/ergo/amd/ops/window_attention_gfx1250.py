# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sliding-window attention for decode steps from the raw QKV projection: norms and rotation of Q
and K, cache write, attention. A workgroup has two query rows of one KV head."""

import ctypes
import functools
import struct

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.model_executor.layers.rocm_placement_gfx1250 import PLACEMENT

from .boundary_gfx1250 import _check, _hip, compile_hip

WINDOW = 512
MAX_QUERY_LEN = 16
ROWS = 2
_THREADS = 512
_HEAD_DIM = 128
_HEADS_PER_KV = 8

PART_ROWS = 448

COMMON = CODE_FETCH + f"#define PART_ROWS {PART_ROWS}\n" + r"""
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
typedef __bf16 b16 __attribute__((vector_size(32)));
typedef __bf16 b8 __attribute__((vector_size(16)));
typedef float f8 __attribute__((vector_size(32)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned u2 __attribute__((ext_vector_type(2)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) i4 gi4;
typedef __attribute__((address_space(3))) i4 li4;
typedef __attribute__((address_space(3))) b8 lb8;
constexpr int D = 128;
struct B8 { b8 a, b; };
struct U4 { u4 a, b; };
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
typedef __bf16 b2 __attribute__((vector_size(4)));
__device__ inline unsigned pack(float a, float b) {
  return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b});
}
__device__ inline u4 pack8(const float *v) {
  return u4{pack(v[0], v[1]), pack(v[2], v[3]), pack(v[4], v[5]), pack(v[6], v[7])};
}
struct Tags { const unsigned *gate; unsigned *done, *clear; char *marks; int pieces, launched; };
""" + PLACEMENT + r"""
constexpr unsigned MARK = 0xffffffffu;
__device__ inline void mark_other(const Tags &tags) {
  if (!tags.marks) return;
  const int t = threadIdx.x, waves = blockDim.x / 32;
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * waves + t / 32; i < tags.pieces; i += tags.launched * waves)
    ((u4 *)(tags.marks + (size_t)i * 512))[t % 32] = u4{MARK, MARK, MARK, MARK};
}
__device__ inline bool marked(u2 v) {
  return (v.x & 0xffffu) == 0xffffu || v.x >= 0xffff0000u || (v.y & 0xffffu) == 0xffffu || v.y >= 0xffff0000u;
}
struct Deadline {
  int looks = 0;
  long long first = 0;
  __device__ inline void check() {
    if (++looks & 1023) return;
    const long long now = wall_clock64();
    if (!first) first = now;
    else if (now - first > 6000000000ll) asm volatile("s_trap 2");
  }
};
template <int N, class F> __device__ inline void load_written(const Tags &tags, u2 (&raw)[N], F load) {
  Deadline wait;
#pragma clang loop unroll(disable)
  for (;;) {
    load();
    if (!tags.marks) return;
    bool missing = false;
#pragma unroll
    for (int i = 0; i < N; i++) missing |= marked(raw[i]);
    if (!__ballot(missing)) return;
    wait.check();
  }
}
template <int N, class At> __device__ inline void load_parts(const float *parts, int cols, u2 (&raw)[N], At at) {
  Deadline wait;
  u4 v[N][4];
  auto word = [&](int i, int k) {
    const long a = at(i);
    return a < 0 ? u4{0, 0, 0, 0} : __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)(parts + (size_t)k * PART_ROWS * cols + a + threadIdx.x % 32 * 4), __ATOMIC_RELAXED, "agent"));
  };
  const int probe = __builtin_amdgcn_readfirstlane(threadIdx.x / 32 % 4);
#pragma clang loop unroll(disable)
  for (;;) {
    const u4 one = word(0, probe);
    if (!__ballot(max(max(one.x, one.y), max(one.z, one.w)) == MARK)) break;
    wait.check();
  }
#pragma clang loop unroll(disable)
  for (;;) {
#pragma unroll
    for (int i = 0; i < N; i++)
#pragma unroll
      for (int k = 0; k < 4; k++) v[i][k] = word(i, k);
    unsigned top = 0;
#pragma unroll
    for (int i = 0; i < N; i++)
#pragma unroll
      for (int k = 0; k < 4; k++)
#pragma unroll
        for (int e = 0; e < 4; e++) top = max(top, v[i][k][e]);
    if (!__ballot(top == MARK)) break;
    wait.check();
  }
#pragma unroll
  for (int i = 0; i < N; i++) {
    const f4 s = (__builtin_bit_cast(f4, v[i][0]) + __builtin_bit_cast(f4, v[i][1])) + (__builtin_bit_cast(f4, v[i][2]) + __builtin_bit_cast(f4, v[i][3]));
    raw[i] = u2{pack(s.x, s.y), pack(s.z, s.w)};
  }
}
__device__ inline void wait_qkv(const unsigned *gate, int kvh, int kh, int st, int n) {
  if (!gate) return;
  const int t = threadIdx.x, qb = 4 * kvh, blocks = qb + kvh, mine = 4 + kvh;
  const int tile = st / 16 + t / mine, i = t % mine;
  if (tile <= (st + n - 1) / 16) {
    const unsigned *tag = gate + (tile * blocks + (i < 4 ? kh * 4 + i : qb + i - 4)) * 32;
    Deadline wait;
    while (tag_load(tag) != 16u) wait.check();
  }
  __syncthreads();
}
__device__ inline void store_dev(void *p, u4 v) {
  asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p), "v"(v) : "memory");
}
__device__ inline u2 get_dev(const void *p) {
  return __builtin_bit_cast(u2, __scoped_atomic_load_n((const unsigned long *)p, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
}
"""

_SOURCE = COMMON + r"""
#ifndef RG
#define RG 2
#endif
constexpr int NT = 512, NW = NT / 32, W = 512, NEW = 16;
constexpr int TILES = RG / 2, QW = RG * 8 / NW;
constexpr int KC = W / 16 / NW;
constexpr int PARTS = NW / (TILES * 8), STEPS = W / 32 / PARTS;
constexpr int PQ = 23, PP = 71;
#ifndef PK
#define PK 35
#endif
#ifdef SWZ
__device__ inline int at(int u, int slot) {
  return slot * 32 + (u ^ ((slot & 7) << 2 | (slot >> 3 & 1) | (slot >> 4 & 1) << 1));
}
#else
__device__ inline int at(int u, int slot) { return slot * PK + u; }
#endif
__device__ inline void lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier_signal(-1);
  __builtin_amdgcn_s_barrier_wait(-1);
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline u2 norm_rope(u2 raw, f4 weight, bool turns, f4 turn, float eps) {
  float v[4] = {lo(raw.x), hi(raw.x), lo(raw.y), hi(raw.y)};
  float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int n = 16; n; n >>= 1) s += __shfl_xor(s, n, 32);
  const float r = __builtin_amdgcn_rsqf(s / D + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] *= r * weight[i];
  if (turns) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const float a = v[2 * i], b = v[2 * i + 1], cs = turn[i], sn = turn[i + 2];
      v[2 * i] = a * cs - b * sn;
      v[2 * i + 1] = a * sn + b * cs;
    }
  }
  return u2{pack(v[0], v[1]), pack(v[2], v[3])};
}
struct Args {
  const char *qkv; char *out; char *kv; const int *table, *seq, *start;
  const long *slots, *pos; const float *rope, *qw, *kw;
  long block, head, token;
  int heads, kvh, page, shift, stride, groups; float eps, scale;
  Tags tags;
};
template <bool SUMS> __device__ inline void window(const Args &p) {
  __shared__ u4 kvl[(W + NEW) * PK];
  __shared__ u4 prob[RG * 8 * PP];
  __shared__ u4 ql[RG * 8 * PQ];
  __shared__ f4 peak[NW / 4][32], total[NW / 4][32];
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16;
  const int w = __builtin_amdgcn_readfirstlane(t / 32);
  const int id = SUMS && p.groups * p.kvh == 8 ? by_chiplet(blockIdx.x) : blockIdx.x;
  const int g = id % p.groups, kh = id / p.groups % p.kvh, r = id / (p.groups * p.kvh);
  const int st = p.start[r], n = p.start[r + 1] - st, seq = p.seq[r];
  mark_other(p.tags);
  if (n <= g * RG) return;
  auto finish = [&]() {
    if (!p.tags.done) return;
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t < RG && g * RG + t < n)
      tag_add(p.tags.done + (st + g * RG + t) * 32);
  };
  if (p.tags.clear && kh == 0 && t < RG && g * RG + t < n)
    tag_store(p.tags.clear + (st + g * RG + t) * 32, 0u);
  if (seq < n) {
    if (SUMS) {
      const size_t words = (size_t)(p.heads + 2 * p.kvh) * D;
      u2 unused[QW + 2];
      load_parts((const float *)p.qkv, words, unused, [&](int i) -> long {
        if (i >= QW) return w < NEW && w < n ? (long)(st + w) * words + (p.heads + kh + (i > QW) * p.kvh) * D : -1;
        const int at = w * QW + i, row = g * RG + at / 8;
        return row < n ? (long)(st + row) * words + (kh * 8 + at % 8) * D : -1;
      });
      __syncthreads();
    }
    if (const int row = g * RG + t / 128; SUMS && t < RG * 128 && row < n)
      store_dev(p.out + ((size_t)(st + row) * p.heads + kh * 8 + t / 16 % 8) * D * 2 + t % 16 * 16, u4{0, 0, 0, 0});
    finish();
    return;
  }
  const int ctx = seq - n, first = ctx >= W ? ctx - W + 1 : 0, old = ctx - first;
  const long tok = p.token, block = p.block;
  const char *kvh = p.kv + kh * p.head;
  const bool fills = w < NEW && w < n;
  const f4 q_weight = ((const f4 *)p.qw)[l], k_weight = ((const f4 *)p.kw)[l];
  long q_pos[QW] = {}, k_pos = 0;
  if (p.rope) {
#pragma unroll
    for (int i = 0; i < QW; i++)
      if (const int row = g * RG + (w * QW + i) / 8; row < n) q_pos[i] = p.pos[st + row];
    if (fills) k_pos = p.pos[st + w];
  }
  const int s0 = w * KC * 16;
  const int *row_table = p.table + (size_t)r * p.stride;
#pragma unroll
  for (int c = 0; c < KC; c++) {
    const int base = s0 + c * 16, k0 = first + base, end = ctx - 1;
    const char *b0 = nullptr, *b1 = nullptr;
    const int p0 = k0 >> p.shift, p1 = (k0 + 15 < end ? k0 + 15 : end) >> p.shift;
    if (base < old) {
      b0 = kvh + row_table[p0] * block;
      b1 = kvh + row_table[p1] * block;
    }
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const int sl = base + i, k = k0 + i;
      u4 *to = &kvl[at(l, sl)];
      if (sl < old)
        __builtin_amdgcn_global_load_async_to_lds_b128(
            (gi4 *)((k >> p.shift == p0 ? b0 : b1) + (size_t)(k & (p.page - 1)) * tok + l * 16), (li4 *)to, 0, 0);
      else
        *to = u4{0, 0, 0, 0};
    }
  }
  f4 q_turn[QW] = {}, k_turn{};
  auto turn = [&](long pos) {
    const float *c = p.rope + pos * D + 2 * l;
    return f4{c[0], c[1], c[D / 2], c[D / 2 + 1]};
  };
  if (p.rope) {
#pragma unroll
    for (int i = 0; i < QW; i++) q_turn[i] = turn(q_pos[i]);
    if (fills) k_turn = turn(k_pos);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  __syncthreads();
  const int j2 = w % TILES, dt = w / TILES % 8, share = w / (TILES * 8);
  b16 va[STEPS + 1], ka[KC][4];
  auto values = [&](int slot) {
    const int sl = slot + h * 16 + l % 8, u = 16 + dt * 2 + (l >> 3 & 1);
    return __builtin_bit_cast(b16, B8{
        __builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)&kvl[at(u, sl)]),
        __builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)&kvl[at(u, sl + 8)])});
  };
  auto keys = [&](int base, int k) {
    const int sl = base + q, u = k * 4 + h * 2;
    return __builtin_bit_cast(b16, U4{kvl[at(u, sl)], kvl[at(u + 1, sl)]});
  };
#pragma unroll
  for (int k = 0; k < STEPS; k++) va[k] = values((share * STEPS + k) * 32);
#pragma unroll
  for (int c = 0; c < KC; c++)
#pragma unroll
    for (int k = 0; k < 4; k++) ka[c][k] = keys(s0 + c * 16, k);
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  wait_qkv(p.tags.gate, p.kvh, kh, st, n);
  const size_t cols = (size_t)(p.heads + 2 * p.kvh) * D * 2;
  u2 raw[QW + 2];
  if (SUMS)
    load_parts((const float *)p.qkv, cols / 2, raw, [&](int i) -> long {
      if (i >= QW) return fills ? (long)(st + w) * (cols / 2) + (p.heads + kh + (i > QW) * p.kvh) * D : -1;
      const int at = w * QW + i, row = g * RG + at / 8;
      return row < n ? (long)(st + row) * (cols / 2) + (kh * 8 + at % 8) * D : -1;
    });
  else load_written(p.tags, raw, [&]() {
#pragma unroll
    for (int i = 0; i < QW; i++) {
      const int at = w * QW + i, row = g * RG + at / 8;
      raw[i] = row < n ? get_dev(p.qkv + (st + row) * cols + (kh * 8 + at % 8) * D * 2 + l * 8) : u2{0, 0};
    }
    raw[QW] = raw[QW + 1] = u2{0, 0};
    if (fills) {
      const char *row = p.qkv + (st + w) * cols + (p.heads + kh) * D * 2 + l * 8;
      raw[QW] = get_dev(row), raw[QW + 1] = get_dev(row + p.kvh * D * 2);
    }
  });
  const u2 raw_k = raw[QW], raw_v = raw[QW + 1];
#pragma unroll
  for (int i = 0; i < QW; i++)
    ((u2 *)&ql[(w * QW + i) * PQ])[l] = norm_rope(raw[i], q_weight, p.rope, q_turn[i], p.eps);
  if (w < NEW) {
    u2 k{0, 0}, v = raw_v;
    if (fills) {
      k = norm_rope(raw_k, k_weight, p.rope, k_turn, p.eps);
      const int slot = (int)p.slots[st + w];
      if (w / RG == g && slot >= 0) {
        char *to = p.kv + (slot >> p.shift) * block + kh * p.head + (slot & (p.page - 1)) * tok;
        ((u2 *)to)[l] = k;
        ((u2 *)(to + 2 * D))[l] = v;
      }
    }
    const int s = W + w;
    ((u2 *)&kvl[at(l / 2, s)])[l & 1] = k;
    ((u2 *)&kvl[at(16 + l / 2, s)])[l & 1] = v;
  }
  lds_barrier();
  va[STEPS] = b16{};
  if (!share && !h) va[STEPS] = values(W);
  float s[KC + 1][TILES][8], top[TILES];
#pragma unroll
  for (int j = 0; j < TILES; j++) top[j] = -HUGE_VALF;
#pragma unroll
  for (int c = 0; c <= KC; c++) {
    if (c == KC && w) break;
    const int base = c == KC ? W : s0 + c * 16;
    b16 a[4];
#pragma unroll
    for (int k = 0; k < 4; k++) a[k] = c == KC ? keys(base, k) : ka[c < KC ? c : 0][k];
#pragma unroll
    for (int j = 0; j < TILES; j++) {
      f8 acc{};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const u4 *b = &ql[(j * 16 + q) * PQ + k * 4 + h * 2];
        acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a[k], 0, __builtin_bit_cast(b16, U4{b[0], b[1]}), 0, acc, 0, 0);
      }
      const int row = g * RG + j * 2 + q / 8;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int k = base + h * 8 + e;
        const bool sees = row < n && (c == KC ? k - W <= row : k < old && first + k > ctx + row - W);
        s[c][j][e] = sees ? acc[e] : -HUGE_VALF;
        top[j] = fmaxf(top[j], s[c][j][e]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < TILES; j++) {
    top[j] = fmaxf(top[j], __shfl_xor(top[j], 16, 32));
    if (!h) ((float *)&peak[w / 4][j * 16 + q])[w % 4] = top[j];
  }
  lds_barrier();
  float most = -HUGE_VALF;
#pragma unroll
  for (int i = 0; i < NW / 4; i++) {
    const f4 v = peak[i][l];
    most = fmaxf(most, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
  }
  const float swapped = __shfl_xor(most, 16, 32);
#pragma unroll
  for (int j = 0; j < TILES; j++) {
    const float m = j == h ? most : swapped;
    float sum = 0;
#pragma unroll
    for (int c = 0; c <= KC; c++) {
      if (c == KC && w) break;
      float e[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float x = s[c][j][i];
        e[i] = x == -HUGE_VALF ? 0.f : __builtin_amdgcn_exp2f((x - m) * p.scale);
        sum += e[i];
      }
      prob[(j * 16 + q) * PP + (c == KC ? W : s0 + c * 16) / 8 + h] = pack8(e);
    }
    sum += __shfl_xor(sum, 16, 32);
    if (!h) ((float *)&total[w / 4][j * 16 + q])[w % 4] = sum;
  }
  lds_barrier();
  f8 acc{};
  auto probs = [&](int unit16) {
    const u4 *b = &prob[(j2 * 16 + q) * PP + unit16 + h * 2];
    return __builtin_bit_cast(b16, U4{b[0], b[1]});
  };
#pragma unroll
  for (int k = 0; k <= STEPS; k++) {
    b16 pb = k < STEPS ? probs((share * STEPS + k) * 4) : b16{};
    if (k == STEPS && !share && !h) pb = probs(W / 8);
    acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, va[k], 0, pb, 0, acc, 0, 0);
  }
  asm volatile("" : : "v"(acc));
  if constexpr (PARTS == 2) {
    f4 *other = (f4 *)kvl + w % (TILES * 8) * 64;
    if (share) {
      other[l] = f4{acc[0], acc[1], acc[2], acc[3]};
      other[32 + l] = f4{acc[4], acc[5], acc[6], acc[7]};
    }
    lds_barrier();
    if (share) { finish(); return; }
    const f4 o0 = other[l], o1 = other[32 + l];
#pragma unroll
    for (int e = 0; e < 8; e++) acc[e] += e < 4 ? o0[e & 3] : o1[e & 3];
  }
  const int row = g * RG + j2 * 2 + q / 8;
  float sum = 0;
#pragma unroll
  for (int i = 0; i < NW / 4; i++) {
    const f4 v = total[i][j2 * 16 + q];
    sum += (v.x + v.y) + (v.z + v.w);
  }
  if (row < n) {
    float o[8];
    const float inv = 1.f / sum;
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = acc[e] * inv;
    u4 *to = (u4 *)(p.out + ((size_t)(st + row) * p.heads + kh * 8 + q % 8) * D * 2);
    store_dev(to + dt * 2 + h, pack8(o));
  }
  finish();
}
extern "C" __global__ __launch_bounds__(NT) void window_attention(Args p) { PREFETCH_CODE(window_attention_parts); window<false>(p); }
extern "C" __global__ __launch_bounds__(NT) void window_attention_parts(Args p) { PREFETCH_CODE(code_end); window<true>(p); }
CODE_END
"""


def pack_tags(gate, done: tuple | None, marks=None, launched: int = 0) -> bytes:
    done, clear = done or (None, None)
    return struct.pack(
        "<4Q2i",
        *(0 if t is None else t.data_ptr() for t in (gate, done, clear, marks)),
        0 if marks is None else marks.numel() * marks.element_size() // 512,
        launched,
    )


@functools.cache
def _launcher():
    launch = _hip().hipExtModuleLaunchKernel
    p, z, u = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
    launch.argtypes = [p, *[u] * 6, z, p, p, p, p, p, u]
    return launch


@functools.cache
def _function(device: int, parts: bool = False) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    name = b"window_attention_parts" if parts else b"window_attention"
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name), "kernel")
    return fn


def window_attention(
    qkv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_query_len: int,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor | None,
    cos_sin: torch.Tensor | None,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    scale: float,
    gate: torch.Tensor | None = None,
    done: tuple | None = None,
    marks: torch.Tensor | None = None,
    output: tuple | None = None,
) -> torch.Tensor:
    """`qkv` [rows, (8 + 1 + 1) * KV heads * 128] before the norms."""
    kv_heads, page = kv_cache.shape[1], kv_cache.shape[2]
    heads = _HEADS_PER_KV * kv_heads
    requests = seq_lens.shape[0]
    parts = output is not None
    assert qkv.is_contiguous()
    assert qkv.dtype == (torch.int32 if parts else torch.bfloat16)
    assert qkv.shape[-1] == (heads + 2 * kv_heads) * _HEAD_DIM
    assert query_start_loc.dtype == seq_lens.dtype == torch.int32
    assert slot_mapping.dtype == torch.int64
    assert positions is None or positions.dtype == torch.int64
    for w in (cos_sin, q_weight, k_weight):
        assert w is None or w.dtype == torch.float32
    if parts:
        _, out, marks = output
    else:
        out = qkv.new_empty(qkv.shape[0], heads * _HEAD_DIM)
    groups = -(-max_query_len // ROWS)

    def ptr(x):
        return 0 if x is None else x.data_ptr()

    args = struct.pack(
        "<11Q3q6i2f",
        *map(ptr, (qkv, out, kv_cache, block_table, seq_lens, query_start_loc)),
        *map(ptr, (slot_mapping, positions, cos_sin, q_weight, k_weight)),
        *(2 * n for n in kv_cache.stride()[:3]),
        *(heads, kv_heads, page, page.bit_length() - 1, block_table.stride(0), groups),
        *(eps, scale * 1.4426950408889634),
    )
    launched = requests * kv_heads * groups
    args += pack_tags(gate, done, marks, launched)
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    launch = _launcher()
    grid = (launched * _THREADS, 1, 1, _THREADS, 1, 1)
    beside = int(gate is not None or marks is not None)
    fn = _function(qkv.device.index, parts)
    rc = launch(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, beside)
    _check(rc, "attention launch")
    return out


def blocker(kv_cache: torch.Tensor, block_table: torch.Tensor) -> str | None:
    """Why the kernel cannot run on this cache and batch, or None."""
    page = kv_cache.shape[2]
    if kv_cache.dtype != torch.bfloat16 or kv_cache.shape[3] != 2 * _HEAD_DIM:
        return f"cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    if kv_cache.stride(3) != 1:
        return f"cache strides {kv_cache.stride()}"
    if page < 16 or page & (page - 1):
        return f"block size {page}"
    if block_table.dtype != torch.int32:
        return f"block table {block_table.dtype}"
    return None


def prepare(device: torch.device) -> None:
    """Compile and load outside of graph capture."""
    _function(device.index)
    _function(device.index, True)
