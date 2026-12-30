# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention half of a window layer in one launch, 1 to 4 requests of up to 8 rows: QKV product,
norms and rotation, cache write, window attention, output product."""

import ctypes
import functools
import struct

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.rocm_placement_gfx1250 import first_chiplet

from .boundary_gfx1250 import _check, _hip, compile_hip
from .window_attention_gfx1250 import COMMON, WINDOW, _launcher

logger = init_logger(__name__)

MAX_ROWS = 32
SERVED_ROWS = 16
MAX_REQUESTS = 4
MAX_QUERY_LEN = 8
_THREADS = 256
_HEADS, _KV_HEADS, _HEAD_DIM, _HIDDEN = 16, 2, 128, 8192
_PART, _OUT = 20 * 4 * MAX_ROWS * 1024, MAX_ROWS * 4096

_SOURCE = "#define CODE_WAVES 8\n" + COMMON + r"""
constexpr int NT = 256, NW = 8, NA = 160, PI = 33;
constexpr int H = 8192, W = 512, KO = 2048;
#ifndef GRACE
#define GRACE 100000
#endif
#define FINISH()
#define DELAY(i)
#define BEFORE_REPORT()
#define EXPIRED(where) *(volatile int *)(((unsigned long)(where) << 8 | blockIdx.x) << 12) = 1
struct Args {
  const char *x; char *x_old; const unsigned *gate; const char *w1, *w2; char *kv;
  const int *table, *seq, *start; const long *slots, *pos; const float *rope, *qw, *kw;
  char *part, *o; unsigned *notes; char *y;
  long block, head, token;
  long limit;
  char *const *box; const unsigned *front;
  int rows, reqs, stride, page, shift, turn, chip, x_old_rows; float eps, scale;
  int need, me;
  unsigned *left;
};
constexpr long SLICE = 32 * 1024, UNIT = 4 * SLICE, PART = 20 * UNIT, OUT = 32 * 4096;
constexpr int NOTES = 64 + 256;
__device__ inline void lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier_signal(-1);
  __builtin_amdgcn_s_barrier_wait(-1);
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline int uni(int x) { return (int)__builtin_amdgcn_readfirstlane(x); }
__device__ inline float uni_lane(float x, int lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), lane)); }
struct Watch {
  long long limit;
  int looks = 0;
  long long first = 0;
  __device__ inline void check(int where) {
    if (++looks & 1023) return;
    const long long now = wall_clock64();
    if (!first) first = now;
    else if (now - first > limit) EXPIRED(where);
  }
};
__device__ inline unsigned lds_at(const i4 *p) { return (unsigned)(unsigned long)(__attribute__((address_space(3))) const i4 *)p; }
__device__ inline void run(const char *from, unsigned off, unsigned to) { asm volatile("global_load_async_to_lds_b128 %0, %1, %2" : : "v"(to), "v"(off), "s"(from) : "memory"); }
__device__ inline void run_dev(const char *from, unsigned off, unsigned to) { asm volatile("global_load_async_to_lds_b128 %0, %1, %2 scope:" HAND : : "v"(to), "v"(off), "s"(from) : "memory"); }
__device__ inline void word_dev(const void *from, unsigned to) { asm volatile("global_load_async_to_lds_b32 %0, %1, off scope:" HAND : : "v"(to), "v"(from) : "memory"); }
__device__ inline unsigned look(const char *base, unsigned off, bool on) {
  unsigned v = 0;
  if (on) asm volatile("global_load_b32 %0, %1, %2 scope:" HAND "\n\ts_wait_loadcnt 0x0" : "=v"(v) : "v"(off), "s"(base) : "memory");
  return v;
}
__device__ inline void store8(void *p, u2 v) { asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"(p), "v"(v) : "memory"); }
__device__ inline unsigned top(u4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }
__device__ inline unsigned unlike_mark(unsigned v) { return v == MARK ? 0x7fc07fc0u : v; }
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline b16 operand(const i4 *at) { return __builtin_bit_cast(b16, U4{__builtin_bit_cast(u4, at[0]), __builtin_bit_cast(u4, at[1])}); }
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)
__device__ inline void slices(u4 (&v)[4], unsigned lane, const char *from) {
  asm volatile("global_load_b128 %0, %4, %5 scope:" HAND "\n\tglobal_load_b128 %1, %4, %6 scope:" HAND "\n\tglobal_load_b128 %2, %4, %7 scope:" HAND "\n\tglobal_load_b128 %3, %4, %8 scope:" HAND "\n\ts_wait_loadcnt 0x0"
    : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]) : "v"(lane), "s"(from), "s"(from + SLICE), "s"(from + 2 * SLICE), "s"(from + 3 * SLICE) : "memory");
}
__device__ inline float part_of(u4 v, int i) { const unsigned w = v[i]; return __builtin_bit_cast(float, w); }
template <bool MAX> __device__ inline float tree(const f8 (&s)[5]) {
  float v[40];
#pragma unroll
  for (int i = 0; i < 40; i++) v[i] = s[i / 8][i % 8];
#pragma unroll
  for (int n = 40; n > 1; n = (n + 1) / 2)
#pragma unroll
    for (int i = 0; i < n / 2; i++) {
      v[i] = MAX ? fmaxf(v[i], v[n - 1 - i]) : v[i] + v[n - 1 - i];
    }
  return v[0];
}
__device__ inline u2 norm_rope(const float *raw, f4 weight, bool turns, f4 turn, float eps) {
  float v[4] = {raw[0], raw[1], raw[2], raw[3]};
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
template <int N> struct Count { static constexpr int value = N; };
template <int RT> __device__ inline void half(const Args &p) {
  __shared__ i4 room[8 * 64 * PI + 1024];
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, g = blockIdx.x, w = uni(t / 32), m = p.rows, per = gridDim.x / 2;
  const int at_chip = (g + p.chip) % 8, hh = at_chip / 4, hi = g / 8 * 4 + at_chip % 4;
  const unsigned base = lds_at(room), piece = l / 8 * 256 + l % 8 * 16;
  char *part = p.part + p.turn * PART, *o = p.o + p.turn * OUT, *part_ = p.part + (1 - p.turn) * PART, *o_ = p.o + (1 - p.turn) * OUT;
  unsigned *notes = p.notes + p.turn * NOTES, *notes_ = p.notes + (1 - p.turn) * NOTES;
  const int nb = 16 * p.reqs, b = g - NA, r = b / 16, hd = hh * 8 + b % 16 / 8 * 4 + at_chip % 4, kh = hd / 8;
  const bool isA = g < NA, isB = !isA && b < nb;
  const int first_roles = NA + nb;
  const int u_ = hi / 8, u = u_ < 8 ? hh * 8 + u_ : 16 + (u_ - 8) * 2 + hh, cols = (u * 2 + hi % 2) * 64, sl = hi / 2 % 4;
  const long mine = u * UNIT + sl * SLICE + hi % 2 * 512;
  const int idle = per - first_roles / 2, helpers = 64 - idle;
  auto tasks_of = [&](int hi) { return hi < helpers || hi >= per - idle ? 2 : 0; };
  auto task_of = [&](int hh, int hi) { return hh * 128 + (hi < helpers ? hi : helpers + hi - (per - idle)) * 2; };
  const int tasks = tasks_of(hi), task = task_of(hh, hi);
  auto note = [&](int i) { const int c = (i + p.chip) % 8; return 64 + c / 4 * 128 + i / 8 * 4 + c % 4; };
  const u4 mk{MARK, MARK, MARK, MARK};
  if (g < 32) store_dev(o_ + g * 4096l + t * 16, mk);
  if (isA)
#pragma unroll
    for (int i = 0; i < 2; i++) store_dev(part_ + mine + (t / 16 + i * 16) * 1024 + t % 16 / 8 * 256 + t % 8 * 16, mk);
  if (t == 0) { tag_store(notes_ + note(g), MARK); if (g == 0) tag_store(notes_, 0u); }
#pragma clang loop unroll(disable)
  for (int i = g * NT + t; i < p.x_old_rows * (H / 8); i += gridDim.x * NT) store_dev(p.x_old + i * 16l, mk);

  i4 *rest = room + 8 * 32 * PI + w * 32 * PI, *few = room + 8 * 64 * PI;
  const unsigned to = lds_at(rest) + l * 16;
  Watch wait{p.limit};
  auto output_weights = [&](int task) {
    const char *from = p.w2 + (task * 32l * KO + w * 256) * 2;
#pragma unroll
    for (int c = 0; c < 32; c++) run(from + c * (KO * 2l), l * 16, base + ((w * 32 + c) * PI + l) * 16);
  };
  auto wait_x = [&](const char *slice) {
    if (p.gate) {
#pragma clang loop unroll(disable)
      while (__ballot(look((const char *)p.gate, l * 128, l < m) != (unsigned)p.need && l < m)) wait.check(1);
      return;
    }
#pragma clang loop unroll(disable)
    for (int i = 0; i < m * 2; i += 32)
#pragma clang loop unroll(disable)
      while (__ballot(look(slice, (i + l) / 2 * (H * 2) + (i + l) % 2 * 256 + 252, i + l < m * 2) == MARK)) wait.check(2);
  };
  bool left = false;
  auto decide = [&](const unsigned *seen) {
    bool full = __ballot(l == 0 && *seen >= (unsigned)first_roles) != 0;
    long long from = 0;
#pragma clang loop unroll(disable)
    for (int looks = 1; !full; looks++) {
      full = __ballot(l == 0 && look((const char *)notes, 0, l == 0) >= (unsigned)first_roles) != 0;
      if (looks & 63) continue;
      const long long now = wall_clock64();
      if (!from) from = now;
      if (now - from >= GRACE) break;
    }
    left = !full;
  };
  bool last_in = false;
  auto report = [&]() {
    BEFORE_REPORT();
    if (w) return;
    unsigned before = 0;
    if (l == 0) before = __hip_atomic_fetch_add(notes, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    bool open = true;
    if (uni(before) == first_roles - 1) {
      if (p.gate) open = __ballot(l < m && look((const char *)p.gate, l * 128, l < m) != (unsigned)p.need) != 0;
      else
#pragma unroll
        for (int s = 0; s < 4; s++) {
          unsigned gaps = 0;
#pragma clang loop unroll(disable)
          for (int i = 0; i < m * 2; i += 32) gaps |= __ballot(look(p.x + s * 4096l, (i + l) / 2 * (H * 2) + (i + l) % 2 * 256 + 252, i + l < m * 2) == MARK);
          open &= gaps != 0;
        }
    }
    few[2][0] = !open;
  };
  if (isA) {
    const char *from = p.w1 + ((size_t)cols * H + sl * 2048 + w * 256) * 2;
#pragma unroll
    for (int c = 0; c < 64; c++) run(from + c * (H * 2l), l * 16, base + ((w * 64 + c) * PI + l) * 16);
    __builtin_amdgcn_s_wait_asynccnt(0);
    b16 weight[4][8];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
      for (int k = 0; k < 8; k++) weight[c][k] = operand(&room[(w * 64 + c * 16 + q) * PI + k * 4 + h * 2]);
    lds_barrier();
    report();
    if (tasks) output_weights(task);
#pragma clang loop unroll(disable)
    for (int i = m; i < 16 * RT; i++) rest[i * PI + l] = i4{0, 0, 0, 0};
    __builtin_amdgcn_s_wait_asynccnt(0);
    lds_barrier();
    last_in = __ballot(few[2][0] != 0) != 0;
    const char *xw = p.x + (sl * 2048 + w * 256) * 2;
    if (!p.gate || w == 0) wait_x(xw);
    if (p.gate) lds_barrier();
    DELAY(1);
    if (w == 0 && l == 0) word_dev(notes, lds_at(few));
    b16 x[RT][8];
#pragma clang loop unroll(disable)
    for (;;) {
#pragma clang loop unroll(disable)
      for (int i = 0; i < m; i++) run_dev(xw + i * (H * 2l), l * 16, to + i * PI * 16);
      __builtin_amdgcn_s_wait_asynccnt(0);
      unsigned most = 0;
#pragma unroll
      for (int j = 0; j < RT; j++)
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const i4 *at = &rest[(j * 16 + q) * PI + k * 4 + h * 2];
          const U4 v{__builtin_bit_cast(u4, at[0]), __builtin_bit_cast(u4, at[1])};
          most = max(most, max(top(v.a), top(v.b)));
          x[j][k] = __builtin_bit_cast(b16, v);
        }
      if (p.gate || !__ballot(most == MARK)) break;
      wait.check(3);
    }
#pragma unroll
    for (int j = 0; j < RT; j++) {
      f8 c[4] = {};
#pragma unroll
      for (int k = 0; k < 8; k++)
#pragma unroll
        for (int i = 0; i < 4; i++) c[i] = MMA(weight[i][k], x[j][k], c[i]);
#pragma unroll
      for (int i = 0; i < 4; i++) asm volatile("" : : "v"(c[i]));
      f4 *sums = (f4 *)rest + (j * 16 + q) * 17 + h * 2;
#pragma unroll
      for (int i = 0; i < 4; i++) sums[i * 4] = f4{c[i][0], c[i][1], c[i][2], c[i][3]}, sums[i * 4 + 1] = f4{c[i][4], c[i][5], c[i][6], c[i][7]};
    }
    lds_barrier();
    DELAY(2);
#pragma unroll
    for (int i = w; i < 16 * RT; i += NW) {
      typedef float f2v __attribute__((ext_vector_type(2)));
      f2v s[NW];
#pragma unroll
      for (int k = 0; k < NW; k++) s[k] = ((const f2v *)((const f4 *)(room + (8 + k) * 32 * PI) + i * 17))[l];
#pragma unroll
      for (int n = NW / 2; n; n >>= 1)
#pragma unroll
        for (int k = 0; k < n; k++) s[k] = s[2 * k] + s[2 * k + 1];
      if (i < m) store8(part + mine + i * 1024 + h * 256 + q * 8, u2{unlike_mark(__builtin_bit_cast(unsigned, (float)s[0].x)), unlike_mark(__builtin_bit_cast(unsigned, (float)s[0].y))});
    }
    if (w == 0) {
      if (tasks) decide((const unsigned *)few);
      few[1][0] = left;
    }
    lds_barrier();
    left = few[1][0] != 0;
    left = __ballot(left) != 0;
    if (t == 0) tag_store(notes + note(g), left ? 2u : 1u);
    if (t == 0 && left) __hip_atomic_fetch_add(p.left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (left || (!tasks && !last_in)) { FINISH(); return; }
  } else if (isB) {
    const int st = p.start[r], n = p.start[r + 1] - st, seq = p.seq[r], ctx = seq - n;
    const bool real = n > 0 && ctx >= 0;
    const int first = ctx >= W ? ctx - W + 1 : 0, k0 = first + w * 64, newest = ctx - 1;
    const f4 q_weight = ((const f4 *)p.qw)[l], k_weight = ((const f4 *)p.kw)[l];
    f4 turn{};
    const bool has = real && w < n;
    int slot_ = -1;
    if (has) {
      slot_ = (int)p.slots[st + w];
      if (p.rope) {
        const float *c = p.rope + p.pos[st + w] * D + 2 * l;
        turn = f4{c[0], c[1], c[D / 2], c[D / 2 + 1]};
      }
    }
    const int slot = uni(slot_);
    if (real && ctx > 0) {
      const int *blocks = p.table + (size_t)r * p.stride;
      const int b0 = min(k0, newest) >> p.shift, b1 = min(k0 + 63, newest) >> p.shift;
      const long v0 = uni(blocks[b0]) * p.block, v1 = uni(blocks[b1]) * p.block;
      const char *from = p.kv + kh * p.head;
#pragma unroll
      for (int c = 0; c < 64; c++) {
        const int k = uni(min(k0 + c, newest));
        run(from + ((k >> p.shift) == b0 ? v0 : v1) + (k & (p.page - 1)) * p.token, l * 16, base + ((w * 64 + c) * PI + l) * 16);
      }
      __builtin_amdgcn_s_wait_asynccnt(0);
    } else
#pragma clang loop unroll(disable)
      for (int c = 0; c < 64; c++) room[(w * 64 + c) * PI + l] = i4{0, 0, 0, 0};
    b16 key[4][4], value[2][8];
    float hidden[4][8];
    auto values = [&](const i4 *at, int pitch) {
      return __builtin_bit_cast(b16, B8{__builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)(at + l % 8 * pitch)), __builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)(at + (l % 8 + 8) * pitch))});
    };
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const i4 *at = &room[(w * 64 + i / 2 * 32 + q / 8 * 16 + i % 2 * 8 + q % 8) * PI + h * 2];
#pragma unroll
      for (int k = 0; k < 4; k++) key[i][k] = operand(at + k * 4);
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int k = k0 + i / 2 * 32 + h * 16 + i % 2 * 8 + e;
        hidden[i][e] = k < ctx && k > ctx + q - W ? 0.f : -HUGE_VALF;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) asm volatile("" : "+v"(hidden[i][e]));
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int d = 0; d < 8; d++) value[j][d] = values(&room[(w * 64 + j * 32 + h * 16) * PI + 16 + d * 2 + l / 8 % 2], PI);
    i4 *ql = few + 16, *kl = ql + 16 * 17, *vl = kl + 16 * 17;
    f2_ends *ends = (f2_ends *)(vl + 16 * 17);
#pragma unroll
    for (int i = w; i < 16; i += NW)
      if (l < 17) ql[i * 17 + l] = kl[i * 17 + l] = vl[i * 17 + l] = i4{0, 0, 0, 0};
    float hidden_new[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      hidden_new[e] = w == NW - 1 && !h && e <= q && e < n ? 0.f : -HUGE_VALF;
      asm volatile("" : "+v"(hidden_new[e]));
    }
    lds_barrier();
    report();
    lds_barrier();
    last_in = __ballot(few[2][0] != 0) != 0;
    const char *from = part + (st + w) * 1024l;
    unsigned kv_to = to + 8 * PI * 16;
    auto fetch_kv = [&]() {
#pragma unroll
      for (int i = 0; i < 8; i++) run_dev(from + (i < 4 ? 16 + kh : 18 + kh) * UNIT + i % 4 * SLICE, piece, kv_to + i * PI * 16);
    };
    auto total = [&](const u4 *v, float *f) {
#pragma unroll
      for (int e = 0; e < 4; e++) f[e] = bf((part_of(v[0], e) + part_of(v[1], e)) + (part_of(v[2], e) + part_of(v[3], e)));
    };
    if (has) {
      u4 v[4];
#pragma clang loop unroll(disable)
      for (;;) {
        slices(v, piece, from + hd * UNIT);
        if (!__ballot(max(max(top(v[0]), top(v[1])), max(top(v[2]), top(v[3]))) == MARK)) break;
        wait.check(4);
      }
      fetch_kv();
      if (w == 0 && l == 0) word_dev(notes, lds_at(few));
      float f[4];
      total(v, f);
      ((u2 *)(ql + w * 17))[l] = norm_rope(f, q_weight, p.rope, turn, p.eps);
    } else if (w == 0) {
      wait_x(p.x);
      if (l == 0) word_dev(notes, lds_at(few));
    }
    DELAY(3);
    lds_barrier();
    b16 query[4];
#pragma unroll
    for (int k = 0; k < 4; k++) query[k] = operand(ql + q * 17 + k * 4 + h * 2);
    f8 acc[8] = {}, s[5] = {};
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
      for (int i = 0; i < 4; i++) s[i] = MMA(key[i][k], query[k], s[i]);
    if (has) {
      u4 v[8];
      const i4 *at = rest + 8 * PI + l;
#pragma clang loop unroll(disable)
      for (;;) {
        __builtin_amdgcn_s_wait_asynccnt(0);
        unsigned most = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = __builtin_bit_cast(u4, at[i * PI]), most = max(most, top(v[i]));
        if (!__ballot(most == MARK)) break;
        wait.check(5);
        fetch_kv();
      }
      float f[4], x[4];
      total(v, f), total(v + 4, x);
      const u2 k = norm_rope(f, k_weight, p.rope, turn, p.eps), y{pack(x[0], x[1]), pack(x[2], x[3])};
      ((u2 *)(kl + w * 17))[l] = k;
      ((u2 *)(vl + w * 17))[l] = y;
      if (hd % 8 == 0 && slot >= 0) {
        char *cell = p.kv + (slot >> p.shift) * p.block + kh * p.head + (slot & (p.page - 1)) * p.token;
        ((u2 *)cell)[l] = k;
        ((u2 *)(cell + 2 * D))[l] = y;
      }
    }
    DELAY(4);
    lds_barrier();
    if (w == NW - 1) {
#pragma unroll
      for (int k = 0; k < 4; k++) s[4] = MMA(operand(kl + q * 17 + k * 4 + h * 2), query[k], s[4]);
      asm volatile("" : : "v"(s[4]));
    }
    float ref = -1e30f, sum = 0;
#pragma unroll
    for (int i = 0; i < 5; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const float bias = i < 4 ? hidden[i & 3][e] : hidden_new[e];
        s[i][e] = __builtin_fmaf(s[i][e], p.scale, bias);
      }
    ref = fmaxf(fmaxf(ref, tree<true>(s)), -1e30f);
    ref = fmaxf(ref, __shfl_xor(ref, 16, 32));
#pragma unroll
    for (int i = 0; i < 5; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) s[i][e] = __builtin_amdgcn_exp2f(s[i][e] - ref);
    sum = tree<false>(s);
    b16 weight[3];
#pragma unroll
    for (int j = 0; j < 2; j++) weight[j] = __builtin_bit_cast(b16, U4{pack8((float *)&s[2 * j]), pack8((float *)&s[2 * j + 1])});
    weight[2] = __builtin_bit_cast(b16, U4{pack8((float *)&s[4]), u4{0, 0, 0, 0}});
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int d = 0; d < 8; d++) acc[d] = MMA(value[j][d], weight[j], acc[d]);
    if (w == NW - 1) {
#pragma unroll
      for (int d = 0; d < 8; d++) {
        b16 v = values(vl + d * 2 + l / 8 % 2, 17);
        if (h) v = b16{};
        acc[d] = MMA(v, weight[2], acc[d]);
      }
    }
#pragma unroll
    for (int d = 0; d < 8; d++) asm volatile("" : : "v"(acc[d]));
    sum += __shfl_xor(sum, 16, 32);
    if (q < 8) {
      if (!h) ends[w * 8 + q] = f2_ends{ref, sum};
      f4 *mine = (f4 *)rest + q * PI + h * 2;
#pragma unroll
      for (int d = 0; d < 8; d++) mine[d * 4] = f4{acc[d][0], acc[d][1], acc[d][2], acc[d][3]}, mine[d * 4 + 1] = f4{acc[d][4], acc[d][5], acc[d][6], acc[d][7]};
    }
    if (w == 0) __builtin_amdgcn_s_wait_asynccnt(0);
    lds_barrier();
    const f2_ends end = ends[l % 8 * 8 + w];
    float most = end.x;
#pragma unroll
    for (int k = 4; k; k >>= 1) most = fmaxf(most, __shfl_xor(most, k, 32));
    const float factor = __builtin_amdgcn_exp2f(end.x - most);
    float all = end.y * factor;
#pragma unroll
    for (int k = 4; k; k >>= 1) all += __shfl_xor(all, k, 32);
    f4 got[NW], out{0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < NW; k++) got[k] = ((const f4 *)(room + (8 + k) * 32 * PI))[w * PI + l];
#pragma unroll
    for (int k = 0; k < NW; k++) out += got[k] * uni_lane(factor, k);
    out *= __builtin_amdgcn_rcpf(all);
    if (w < n) {
      if (!real) out = f4{0, 0, 0, 0};
      store8(o + (st + w) * 4096l + hd * 256 + l * 8, u2{unlike_mark(pack(out.x, out.y)), unlike_mark(pack(out.z, out.w))});
    }
    if (w == 0) {
      if (tasks) decide((const unsigned *)few);
      few[1][0] = left;
    }
    lds_barrier();
    left = __ballot(few[1][0] != 0) != 0;
    if (t == 0) tag_store(notes + note(g), left ? 2u : 1u);
    if (t == 0 && left) __hip_atomic_fetch_add(p.left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (left || (!tasks && !last_in)) { FINISH(); return; }
  } else {
    output_weights(task);
    __builtin_amdgcn_s_wait_asynccnt(0);
  }

  typedef b16 Columns[2][8];
  auto take = [&](Columns &c) {
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int k = 0; k < 8; k++) c[i][k] = operand(&room[(w * 32 + i * 16 + q) * PI + k * 4 + h * 2]);
    lds_barrier();
  };
  Columns weight[2];
  if (tasks) {
    take(weight[0]);
    output_weights(task + 1);
    __builtin_amdgcn_s_wait_asynccnt(0);
    take(weight[1]);
  }
  const int real = p.start[p.reqs];
  char *box[4] = {};
  if (p.box)
#pragma unroll
    for (int d = 0; d < 4; d++) box[d] = p.box[d];
  if (p.front && t == 0)
    while (look((const char *)p.front, g % m * 128, true) != (unsigned)p.need) wait.check(10);
#pragma clang loop unroll(disable)
  for (int i = uni(real); i < 16 * RT; i++) rest[i * PI + l] = i4{0, 0, 0, 0};
  const char *ow = o + w * 512;
#pragma clang loop unroll(disable)
  for (int i = 0; i < real * 2; i += 32)
#pragma clang loop unroll(disable)
    while (__ballot(look(ow, (i + l) / 2 * 4096 + (i + l) % 2 * 256 + 252, i + l < real * 2) == MARK)) wait.check(6);
  DELAY(5);
  b16 in[RT][8];
#pragma clang loop unroll(disable)
  for (;;) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < real; i++) run_dev(ow + i * 4096l, l * 16, to + i * PI * 16);
    __builtin_amdgcn_s_wait_asynccnt(0);
    unsigned most = 0;
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const i4 *at = &rest[(j * 16 + q) * PI + k * 4 + h * 2];
        const U4 v{__builtin_bit_cast(u4, at[0]), __builtin_bit_cast(u4, at[1])};
        most = max(most, max(top(v.a), top(v.b)));
        in[j][k] = __builtin_bit_cast(b16, v);
      }
    if (!__ballot(most == MARK)) break;
    wait.check(7);
  }
  auto product = [&](const Columns *c, auto count, int task) {
    constexpr int T = decltype(count)::value, PS = T * 8 + 1;
#pragma unroll
    for (int j = 0; j < RT; j++) {
      f8 s[2 * T] = {};
#pragma unroll
      for (int k = 0; k < 8; k++)
#pragma unroll
        for (int i = 0; i < 2 * T; i++) s[i] = MMA(c[i / 2][i % 2][k], in[j][k], s[i]);
#pragma unroll
      for (int i = 0; i < 2 * T; i++) asm volatile("" : : "v"(s[i]));
      f4 *sums = (f4 *)rest + (j * 16 + q) * PS + h * 2;
#pragma unroll
      for (int i = 0; i < 2 * T; i++) sums[i * 4] = f4{s[i][0], s[i][1], s[i][2], s[i][3]}, sums[i * 4 + 1] = f4{s[i][4], s[i][5], s[i][6], s[i][7]};
    }
    lds_barrier();
#pragma clang loop unroll(disable)
    for (int i = t; i < m * 8 * T; i += NT) {
      const int row = i / (8 * T), four = i % (8 * T);
      f4 s[NW];
#pragma unroll
      for (int k = 0; k < NW; k++) s[k] = ((const f4 *)(room + (8 + k) * 32 * PI))[row * PS + four];
#pragma unroll
      for (int n = NW / 2; n; n >>= 1)
#pragma unroll
        for (int k = 0; k < n; k++) s[k] = s[2 * k] + s[2 * k + 1];
      const u2 v{pack(s[0].x, s[0].y), pack(s[0].z, s[0].w)};
      if (!p.box) {
        store8(p.y + ((size_t)row * H + task * 32 + four * 4) * 2, v);
        continue;
      }
      const u2 sent{min(v.x, ~1u), min(v.y, ~1u)};
      const long at = ((long)row * 4 + p.me) * 2 * 16384 + (task * 32 + four * 4) * 2;
#pragma unroll
      for (int d = 1; d <= 4; d++)
        asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(box[(p.me + d) % 4] + at), "v"(sent) : "memory");
    }
    lds_barrier();
  };
  if (tasks) product(weight, Count<2>{}, task);
  FINISH();
  if (last_in) {
    unsigned what;
#pragma clang loop unroll(disable)
    while (__ballot((what = t < first_roles ? tag_load(notes + note(t)) : 1u) == MARK)) wait.check(9);
    few[4 + w][0] = __ballot(what == 2) != 0;
    lds_barrier();
    last_in = false;
#pragma unroll
    for (int k = 0; k < NW; k++) last_in |= __ballot(few[4 + k][0] != 0) != 0;
    lds_barrier();
  }
  if (__builtin_expect(last_in, 0))
#pragma clang loop unroll(disable)
    for (int other = 0; other < first_roles; other = uni(other + 1)) {
      if (t == 0) {
        unsigned v;
        while ((v = tag_load(notes + note(other))) == MARK) wait.check(8);
        few[3][0] = v;
      }
      lds_barrier();
      if (!__ballot(few[3][0] == 2)) { lds_barrier(); continue; }
      lds_barrier();
      const int chip = (other + p.chip) % 8, number = other / 8 * 4 + chip % 4;
#pragma clang loop unroll(disable)
      for (int k = 0; k < tasks_of(number); k = uni(k + 1)) {
        output_weights(uni(task_of(chip / 4, number) + k));
        __builtin_amdgcn_s_wait_asynccnt(0);
        take(weight[0]);
        product(weight, Count<1>{}, task_of(chip / 4, number) + k);
      }
    }
}
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
KERNEL void attention_half1(Args p) { PREFETCH_CODE(attention_half2); half<1>(p); }
KERNEL void attention_half2(Args p) { PREFETCH_CODE(code_end); half<2>(p); }
extern "C" __global__ void code_end() {}
"""
_SOURCE = _SOURCE.replace("struct Args {", "typedef float f2_ends __attribute__((ext_vector_type(2)));\nstruct Args {", 1)


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def _launch(name: str, groups: int, threads: int, args: bytes, device, beside: int) -> None:
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * threads, 1, 1, threads, 1, 1)
    fn = _function(name, device.index)
    rc = _launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, beside)
    _check(rc, name)


class LeftCount:
    """Counts the workgroups that handed their output columns to the last workgroup."""

    _COHERENT = 0x40000000

    def __init__(self, name: str) -> None:
        self.name, self._seen = name, 0
        word, address = ctypes.c_void_p(), ctypes.c_void_p()
        hip = _hip()
        _check(hip.hipHostMalloc(ctypes.byref(word), ctypes.c_size_t(256), self._COHERENT), "host")
        _check(hip.hipHostGetDevicePointer(ctypes.byref(address), word, 0), "host pointer")
        ctypes.memset(word, 0, 256)
        self._word, self.address = ctypes.c_uint32.from_address(word.value), address.value

    def __int__(self) -> int:
        return self._word.value

    def report(self) -> None:
        if (now := int(self)) != self._seen:
            logger.warning(
                "Ergo one-launch attention %s: the last workgroup finished the columns of %d others so far. "
                "Results are the same.",
                self.name,
                now,
            )
            self._seen = now


class HandOver:
    """The regions through which the groups of a launch hand over, shared by all layers."""

    def __init__(
        self, device: torch.device, marked_inputs: bool = False, deadline: float = 60.0
    ) -> None:
        self.deadline = deadline

        def marked(size: int) -> torch.Tensor:
            t = torch.empty(2 * size // 4 + 64, dtype=torch.int32, device=device).fill_(-1)
            return t[(-t.data_ptr() % 256) // 4 :]

        self.part, self.out = marked(_PART), marked(_OUT)
        self.notes = marked(320 * 4)
        self.notes[0] = self.notes[320] = 0
        self.left = LeftCount("to 16 rows")
        self.inputs = None
        if marked_inputs:
            rows = [marked(MAX_ROWS * _HIDDEN * 2 // 2) for _ in range(2)]
            size = MAX_ROWS * _HIDDEN // 2
            self.inputs = [r[:size].view(torch.bfloat16).view(MAX_ROWS, _HIDDEN) for r in rows]
        self.turn = 1
        self.chip = first_chiplet()

    def next(self, first: bool) -> int:
        if first and self.turn != 1:
            raise RuntimeError("Ergo: a step used the attention hand-over an odd number of times; restart the server")
        self.turn = 0 if first else 1 - self.turn
        return self.turn


def device_refusal(units: int) -> str | None:
    """Why a GPU with so many compute units cannot hold all groups at once, or None."""
    return None if units >= 256 else f"needs 256 compute units, the GPU has {units} (partitioned?)"


def groups_for(rows: int) -> int:
    return 256 - 16 * -(-rows // 16)


def attention_half(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    out_weight: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor | None,
    cos_sin: torch.Tensor | None,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    scale: float,
    hand_over: HandOver,
    turn: int,
    gate: torch.Tensor | None = None,
    x_old: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    beside: bool = True,
    need: int = 1,
    comm=None,
) -> torch.Tensor | None:
    """`x` [rows, 8192] BF16 -> [rows, 8192], this rank's part of the attention branch."""
    rows, requests = x.shape[0], seq_lens.shape[0]
    assert x.is_contiguous() and x.shape[1] == _HIDDEN and 0 < rows <= MAX_ROWS
    if y is None and comm is None:
        y = torch.empty_like(x)
    box, front, number = (0, 0, need) if comm is None else comm.outbox()
    assert gate is None or number == need

    def ptr(t):
        return 0 if t is None else t.data_ptr()

    args = struct.pack(
        "<18Q4q2Q8i2f2iQ",
        *map(ptr, (x, x_old, gate, qkv_weight, out_weight, kv_cache, block_table)),
        *map(ptr, (seq_lens, query_start_loc, slot_mapping, positions, cos_sin)),
        *map(ptr, (q_weight, k_weight, hand_over.part, hand_over.out, hand_over.notes, y)),
        *(2 * n for n in kv_cache.stride()[:3]),
        int(hand_over.deadline * 1e8),
        *(box, front),
        *(rows, requests, block_table.stride(0), kv_cache.shape[2]),
        *(kv_cache.shape[2].bit_length() - 1, turn, hand_over.chip),
        0 if x_old is None else x_old.shape[0],
        *(eps, scale * 1.4426950408889634),
        *(number, 0 if comm is None else comm.rank),
        hand_over.left.address,
    )
    name = f"attention_half{1 if rows <= 16 else 2}"
    _launch(name, groups_for(rows), _THREADS, args, x.device, int(beside))
    return y


def blocker(
    qkv_weight: torch.Tensor,
    out_weight: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
) -> str | None:
    """Why the launch cannot serve this layer, or None."""
    columns = (_HEADS + 2 * _KV_HEADS) * _HEAD_DIM
    for w, shape in ((qkv_weight, (columns, _HIDDEN)), (out_weight, (_HIDDEN, _HEADS * _HEAD_DIM))):
        if w.dtype != torch.bfloat16 or tuple(w.shape) != shape or not w.is_contiguous():
            return f"weight {w.dtype} {tuple(w.shape)}"
    page = kv_cache.shape[2]
    if kv_cache.dtype != torch.bfloat16 or kv_cache.shape[1] != _KV_HEADS or kv_cache.shape[3] != 2 * _HEAD_DIM:
        return f"cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    if kv_cache.stride(3) != 1:
        return f"cache strides {kv_cache.stride()}"
    if page < 64 or page & (page - 1):
        return f"block size {page}"
    if block_table.dtype != torch.int32:
        return f"block table {block_table.dtype}"
    return None


def prepare(device: torch.device) -> None:
    """Compile and load outside of graph capture."""
    for name in ("attention_half1", "attention_half2"):
        _function(name, device.index)
