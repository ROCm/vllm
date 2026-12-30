# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Feed-forward half of a DFlash2 block for up to 64 rows: convolution, gate and value, down
projection, in launches that overlap."""

import ctypes
import functools
import itertools
import struct

import torch

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON, _launcher

from ..stages import tag_set
from .draft_exchange_gfx1250 import SEND_ROWS

H = 8192
INNER = 7168
MAX_ROWS = 64
_THREADS = 256
_STRIPS = 128
_KERNELS = tuple(f"half_{x}_{n}" for x in ("in", "up", "down") for n in (1, 2, 4))

STREAM = COMMON + SEND_ROWS + r"""
#include <utility>
constexpr int NT = 256, NW = 8, H = 8192, INNER = 7168, MAXR = 64, STRIPS = 128, BLOCK = 8;
constexpr int KS = 128, ST = KS / 32, PITCH = KS * 2 / 16 + 1;
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
__device__ inline int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ inline void meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline float coef(const unsigned short *p) { return lo(__scoped_atomic_load_n(p, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)); }
__device__ inline float bf(float f) { return (float)(__bf16)f; }
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)
__device__ __forceinline__ b16 operand(const i4 *tile, int s) {
  const int l = threadIdx.x % 32;
  const i4 *at = &tile[l % 16 * PITCH + s * 4 + l / 16 * 2];
  return __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])});
}
template <int LEFT = 0> __device__ __forceinline__ void landed() { __builtin_amdgcn_s_wait_asynccnt(LEFT); asm volatile("" : : : "memory"); }
__device__ inline void await_tags(const unsigned *tags, int first, int n, unsigned need) {
  const int l = threadIdx.x % 32;
  Deadline wait;
#pragma clang loop unroll(disable)
  while (__ballot(l < n && tag_load(tags + (first + l) * 32) != need)) wait.check();
}
__device__ inline void done(unsigned *tags, unsigned number, int group = -1) {
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (threadIdx.x == 0) tag_store(tags + (group < 0 ? (int)blockIdx.x : group) * 32, number);
}

typedef int v4s __attribute__((vector_size(16)));
typedef int v8s __attribute__((vector_size(32)));
template <bool ONCE = true> __device__ __forceinline__ void move_rows(const char *from, const i4 *to, int rows, int pitch) {
  static_assert(PITCH == 17);
  const unsigned long long at = (unsigned long long)from;
  const v4s where = {1, uni((int)(unsigned long)(const li4 *)to), uni((int)at), uni((int)((unsigned)(at >> 32) | 1u << 31))};
  const v8s shape = {3 << 25 | 5 << 22 | 1 << 20, 256 << 16, rows << 16, 256 << 16, rows, pitch, 0, 0};
  if constexpr (ONCE) asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 th:TH_LOAD_NT\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
  else asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
#define MOVES_LEFT(N) do { constexpr int n_ = N; asm volatile("s_wait_tensorcnt %0" : : "n"(n_) : "memory"); } while (0)
#define APART() __builtin_amdgcn_sched_barrier(0)
template <int N> struct Int { static constexpr int value = N; };
template <class F, int... P> __device__ __forceinline__ void each_portion(F f, std::integer_sequence<int, P...>) { (f(Int<P>{}), ...); }
constexpr int WU = 2 * 16 * PITCH;
template <int RT, int SHARE> constexpr int SETS = SHARE > 1 || RT == 1 ? 2 : 1;
template <int CT, int RT, int QUEUED, int SHARE> constexpr int room_of() {
  constexpr int LOADS = QUEUED * WU + SETS<RT, SHARE> / SHARE * RT * 16 * PITCH, SUMS = RT * 16 * (CT * 4 + 1);
  return NW * (LOADS > SUMS ? LOADS : SUMS);
}
template <int CT, int RT, int K, int HELD, int QUEUED, int SHARE, int PITCH_X = K * 2, int PITCH_W = K * 2, bool THERE = false, class C, class W, class B>
__device__ inline void stream(const char *x, int rows, i4 *room, C column, W wait_rows, B pair) {
  constexpr int KP = NW / SHARE, PORT = CT / 2, STEPS = K / KP / KS, ALL = STEPS * PORT, XU = RT * 16 * PITCH, XS = SETS<RT, SHARE>, AHEAD = SHARE > 1 ? 1 : XS;
  static_assert(K % (KP * KS) == 0 && ALL >= HELD + QUEUED);
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = uni(t / 32), part = wv % KP;
  i4 *const mine = room + wv * QUEUED * WU, *const its_rows = room + NW * QUEUED * WU + part * XS * XU;
  const long k0 = (long)part * (K / KP) * 2;
  const int turn = uni(blockIdx.x) % STEPS;
  auto step_at = [&](int j) { return k0 + (j + turn - (j + turn >= STEPS ? STEPS : 0)) * (KS * 2); };
  auto load_w = [&](int p) { move_rows(column(p % PORT * 32) + step_at(p / PORT), &mine[p % QUEUED * WU], 32, PITCH_W); };
  constexpr int MINE = RT * 8 / SHARE;
  unsigned at[MINE];
  const unsigned to = (unsigned)(unsigned long)(li4 *)&its_rows[(wv / KP * 2 + h) * PITCH + q];
#pragma unroll
  for (int i = 0; i < MINE; i++) {
    const int two = i * SHARE + wv / KP;
    at[i] = min(two * 2 + h, rows - 1) * PITCH_X + q * 16;
  }
  auto load_x = [&](int j) {
    const char *row = x + step_at(j);
    asm volatile("" : "+s"(row));
#pragma unroll
    for (int i = 0; i < MINE; i++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(row + (size_t)at[i]), (li4 *)(unsigned long)(to + (i * SHARE * 2 * PITCH + j % XS * XU) * 16), 0, 8);
  };
  b16 a[HELD][2][ST], b[RT][ST];
  auto take_w = [&](int p) {
    asm volatile("" : : : "memory");
#pragma unroll
    for (int c = 0; c < 2; c++)
#pragma unroll
      for (int s = 0; s < ST; s++) a[p % HELD][c][s] = operand(&mine[p % QUEUED * WU + c * 16 * PITCH], s);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
  };
  auto first_rows = [&]() {
    load_x(0);
    if constexpr (AHEAD > 1) load_x(1);
  };
  if constexpr (THERE) first_rows();
#pragma unroll
  for (int p = 0; p < QUEUED; p++) load_w(p);
  each_portion([&](auto which) __attribute__((always_inline)) {
    constexpr int P = decltype(which)::value;
    MOVES_LEFT(QUEUED - 1);
    take_w(P);
    load_w(P + QUEUED);
  }, std::make_integer_sequence<int, HELD>{});
  if constexpr (!THERE) {
    wait_rows(part);
    first_rows();
  }
  f8 acc[RT][CT];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int c = 0; c < CT; c++) acc[r][c] = f8{};
  each_portion([&](auto which) __attribute__((always_inline)) {
    constexpr int P = decltype(which)::value, J = P / PORT, C0 = P % PORT * 2, NEXT = P + HELD;
    if constexpr (P % PORT == 0) {
      landed<(AHEAD > 1 && J + 1 < STEPS ? MINE : 0)>();
      if constexpr (SHARE > 1) {
        pair();
        if constexpr (J + 1 < STEPS) load_x(J + 1);
      }
#pragma unroll
      for (int r = 0; r < RT; r++)
#pragma unroll
        for (int s = 0; s < ST; s++) b[r][s] = operand(&its_rows[J % XS * XU + r * 16 * PITCH], s);
      asm volatile("s_wait_dscnt 0x0" : : : "memory");
      if constexpr (SHARE == 1 && J + AHEAD < STEPS) load_x(J + AHEAD);
    }
    APART();
#pragma unroll
    for (int s = 0; s < ST; s++)
#pragma unroll
      for (int r = 0; r < RT; r++)
#pragma unroll
        for (int c = 0; c < 2; c++) acc[r][C0 + c] = MMA(a[P % HELD][c][s], b[r][s], acc[r][C0 + c]);
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int c = 0; c < 2; c++) asm volatile("" : "+v"(acc[r][C0 + c]));
    APART();
    if constexpr (NEXT < ALL) {
      MOVES_LEFT((NEXT - 1 + QUEUED < ALL - 1 ? QUEUED - 1 : ALL - 1 - NEXT));
      take_w(NEXT);
      if constexpr (NEXT + QUEUED < ALL) load_w(NEXT + QUEUED);
    }
  }, std::make_integer_sequence<int, ALL>{});
  meet();
  constexpr int SP = CT * 4 + 1;
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int c = 0; c < CT; c++) {
      f4 *at = (f4 *)room + ((wv * RT * 16 + r * 16 + q) * SP + c * 4 + h * 2);
      at[0] = f4{acc[r][c][0], acc[r][c][1], acc[r][c][2], acc[r][c][3]}, at[1] = f4{acc[r][c][4], acc[r][c][5], acc[r][c][6], acc[r][c][7]};
    }
  meet();
}
template <int CT, int RT, int N> __device__ inline f4 total(const i4 *room, int first, int row, int pack_) {
  constexpr int SP = CT * 4 + 1;
  f4 s[N];
#pragma unroll
  for (int v = 0; v < N; v++) s[v] = ((const f4 *)room)[((first + v) * RT * 16 + row) * SP + pack_];
#pragma unroll
  for (int n = N / 2; n; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
  return s[0];
}

template <int RT> constexpr int ROOM16 = 16 * (KS * NW * 2 / 16 + 1) > 2 * RT * 16 * PITCH ? 16 * (KS * NW * 2 / 16 + 1) : 2 * RT * 16 * PITCH;
template <int RT, class C, class R, class M>
__device__ inline void columns16(const char *x, int rows, i4 *room, float (*sums)[RT * 16 * 17], C column, R ready, M more) {
  constexpr int KW = H / NW, STEPS = KW / 32, UNITS = KW * 2 / 16 + 1, XU = RT * 16 * PITCH;
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = uni(t / 32);
  i4 *const mine = room + wv * ROOM16<RT>;
  constexpr int PIECES = KW * 2 / 512;
  unsigned to[PIECES * 16];
#pragma unroll
  for (int j = 0; j < PIECES * 16; j++) {
    to[j] = (unsigned)(unsigned long)(li4 *)&mine[j % 16 * UNITS + j / 16 * 32 + l];
    asm volatile("" : "+v"(to[j]));
  }
  const unsigned from = l * 16;
#pragma unroll
  for (int c = 0; c < 16; c++)
#pragma unroll
    for (int k = 0; k < PIECES; k++) {
      const char *piece = column(c) + wv * (KW * 2) + k * 512;
      asm volatile("" : "+s"(piece));
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(piece + (size_t)from), (li4 *)to[k * 16 + c], 0, 8);
    }
  landed();
  b16 w[STEPS];
#pragma unroll
  for (int s = 0; s < STEPS; s++) {
    const i4 *at = &mine[q * UNITS + s * 4 + h * 2];
    w[s] = __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])});
  }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  ready();
  auto load_x = [&](int j) { move_rows<false>(x + wv * (KW * 2) + j * (KS * 2), &mine[j % 2 * XU], rows, H * 2); };
  load_x(0), load_x(1);
  more();
  f8 acc[RT]{};
  each_portion([&](auto which) __attribute__((always_inline)) {
    constexpr int J = decltype(which)::value;
    b16 x[RT][ST];
    MOVES_LEFT((J + 1 < STEPS / ST ? 1 : 0));
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int s = 0; s < ST; s++) x[r][s] = operand(&mine[J % 2 * XU + r * 16 * PITCH], s);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if constexpr (J + 2 < STEPS / ST) load_x(J + 2);
    APART();
#pragma unroll
    for (int s = 0; s < ST; s++)
#pragma unroll
      for (int r = 0; r < RT; r++) acc[r] = MMA(w[J * ST + s], x[r][s], acc[r]);
#pragma unroll
    for (int r = 0; r < RT; r++) asm volatile("" : "+v"(acc[r]));
    APART();
  }, std::make_integer_sequence<int, STEPS / ST>{});
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int e = 0; e < 8; e++) sums[wv][(r * 16 + q) * 17 + h * 8 + e] = acc[r][e];
  landed();
  meet();
}
__device__ inline void await_rows(const unsigned *gate, int need, int rows) {
  if (!gate) return;
  Deadline wait;
  const int t = threadIdx.x;
  if (t < rows)
#pragma clang loop unroll(disable)
    while (tag_load(gate + t * 32) != (unsigned)need) wait.check();
  meet();
}
"""

_SOURCE = STREAM + r"""
struct InArgs { const char *x, *w; const f4 *table; char *y, *coefs; const unsigned *gate; unsigned *tags; int need, number, rows; };
template <int RT> __device__ inline void enter(const InArgs &p) {
  __shared__ __align__(16) i4 room[NW * ROOM16<RT>], strip[RT * 16 * 8];
  __shared__ __align__(16) float sums[NW][RT * 16 * 17];
  static_assert(NW == BLOCK);
  const int t = threadIdx.x, l = t % 32, wv = uni(t / 32), g = by_chiplet(blockIdx.x);
  const float *t0 = (const float *)(p.table + g * 16) + l * 2, *t1 = t0 + H;
  const float base[4] = {t0[0], t0[1], t1[0], t1[1]};
  columns16<RT>(p.x, p.rows, room, sums, [&](int c) { return p.w + (size_t)(c / 8 * 1024 + c / 4 % 2 * 512 + g * 4 + c % 4) * (H * 2); },
                [&]() { await_rows(p.gate, p.need, p.rows); }, [&]() {
#pragma unroll
    for (int i = 0; i < RT * 4; i += NW)
      if (const int four = i + wv; four * 4 < p.rows)
        __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(p.x + (size_t)(four * 4 + l / 8) * (H * 2) + g * 128 + l % 8 * 16), (li4 *)&strip[(four * 4 + l / 8) * 8 + l % 8], 0, 0);
  });
  __shared__ float coefs[RT * 16 * 17];
#pragma unroll
  for (int i = 0; i < RT; i++) {
    const int at = i * 16 * 17 + t / 16 * 17 + t % 16;
    float v[NW];
#pragma unroll
    for (int w = 0; w < NW; w++) v[w] = sums[w][at];
#pragma unroll
    for (int n = NW / 2; n; n >>= 1)
#pragma unroll
      for (int k = 0; k < n; k++) v[k] = v[2 * k] + v[2 * k + 1];
    coefs[at] = bf(v[0]);
  }
  meet();
  const int group = l / 8;
  const char *const own = (const char *)strip + l * 4;
  float c[RT * 2][4];
  unsigned a[RT * 2], b[RT * 2], y[RT * 2];
#pragma unroll
  for (int i = 0; i < RT * 2; i++) {
    const int r = i * NW + wv;
#pragma unroll
    for (int k = 0; k < 4; k++)
      c[i][k] = coefs[r * 17 + (k < 2 ? k * 4 + group : k * 4 + l % 4)];
    a[i] = *(const unsigned *)(own + r * 128), b[i] = *(const unsigned *)(own + (r % BLOCK ? r - 1 : r) * 128);
  }
  APART();
  const float back = wv % BLOCK ? 1.f : 0.f;
#pragma unroll
  for (int i = 0; i < RT * 2; i++)
    y[i] = pack((base[0] + c[i][0]) * lo(a[i]) + back * (base[2] + c[i][1]) * lo(b[i]), (base[1] + c[i][0]) * hi(a[i]) + back * (base[3] + c[i][1]) * hi(b[i]));
  APART();
#pragma unroll
  for (int i = 0; i < RT * 2; i++) {
    const int r = i * NW + wv;
    if (r >= p.rows) break;
    ((unsigned *)(p.y + (size_t)r * (H * 2) + g * 128))[l] = y[i];
  }
  if (l < 4)
#pragma unroll
    for (int i = 0; i < RT * 2; i++) {
      const int r = i * NW + wv;
      if (r >= p.rows) break;
      unsigned short *to = (unsigned short *)(p.coefs + ((size_t)g * MAXR + r) * 16) + l;
      to[0] = __builtin_bit_cast(unsigned short, (__bf16)c[i][2]), to[4] = __builtin_bit_cast(unsigned short, (__bf16)c[i][3]);
    }
  done(p.tags, p.number, g);
}
KERNEL void half_in_1(InArgs p) { PREFETCH_CODE(half_in_2); enter<1>(p); }
KERNEL void half_in_2(InArgs p) { PREFETCH_CODE(half_in_4); enter<2>(p); }
KERNEL void half_in_4(InArgs p) { PREFETCH_CODE(half_up_1); enter<4>(p); }

template <class F> __device__ __forceinline__ void in_pairs(F f) {
  __shared__ __amdgpu_named_workgroup_barrier_t pairs[5];
  const int wv = uni(threadIdx.x / 32), part = wv % 4;
  auto mine = [&](auto g) __attribute__((always_inline)) {
    if (part == 0) g(&pairs[1]); else if (part == 1) g(&pairs[2]); else if (part == 2) g(&pairs[3]); else g(&pairs[4]);
  };
  if (wv < 4) mine([](auto *b) { __builtin_amdgcn_s_barrier_init(b, 2); });
  meet();
  mine([](auto *b) { __builtin_amdgcn_s_barrier_join(b); });
  meet();
  f([&]() __attribute__((always_inline)) {
    asm volatile("" : : : "memory");
    mine([](auto *b) { __builtin_amdgcn_s_barrier_signal_var(b, 2); });
    __builtin_amdgcn_s_barrier_wait(1);
    asm volatile("" : : : "memory");
  });
  asm volatile("s_nop 0\n\ts_barrier_leave" : : : "memory", "scc");
}

struct UpArgs { const char *x, *w; char *y; const unsigned *before; unsigned *tags; int need, number, rows; };
template <int RT, int HELD, int QUEUED, int SHARE, class B> __device__ inline void up(const UpArgs &p, B pair) {
  constexpr int CT = 8 / SHARE, KP = NW / SHARE;
  __shared__ __align__(16) i4 room[room_of<CT, RT, QUEUED, SHARE>()];
  const int t = threadIdx.x, l = t % 32, wv = uni(t / 32), g = by_chiplet(blockIdx.x), k = l % 16;
  const int half = wv / KP * 64;
  stream<CT, RT, H, HELD, QUEUED, SHARE>(p.x, p.rows, room, [&](int i) { i += half; return p.w + (size_t)((i < 64 ? 0 : INNER - 64) + g * 64 + i) * (H * 2); },
                                         [&](int part) { await_tags(p.before, part * (STRIPS / KP), STRIPS / KP, p.need); }, pair);
  u2 out[RT];
#pragma unroll
  for (int i = 0; i < RT; i++) {
    const int r = i * 16 + wv * 2 + l / 16;
    const f4 a = total<CT, RT, KP>(room, 0, r, k), b = total<CT, RT, KP>(room, NW - KP, r, (SHARE > 1 ? 0 : 16) + k);
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float s = bf(a[e]);
      v[e] = bf(s / (1.f + __builtin_amdgcn_exp2f(-s * 1.44269504088896341f))) * bf(b[e]);
    }
    out[i] = u2{pack(v[0], v[1]), pack(v[2], v[3])};
  }
  APART();
#pragma unroll
  for (int i = 0; i < RT; i++) {
    const int r = i * 16 + wv * 2 + l / 16;
    if (r < p.rows) *(u2 *)(p.y + (size_t)r * (INNER * 2) + g * 128 + k * 8) = out[i];
  }
  done(p.tags, p.number, g);
}
KERNEL void half_up_1(UpArgs p) { PREFETCH_CODE(half_up_2); up<1, 4, 3, 1>(p, [] {}); }
KERNEL void half_up_2(UpArgs p) { PREFETCH_CODE(half_up_4); up<2, 2, 3, 1>(p, [] {}); }
KERNEL void half_up_4(UpArgs p) { PREFETCH_CODE(half_down_1); in_pairs([&](auto pair) __attribute__((always_inline)) { up<4, 2, 2, 2>(p, pair); }); }

struct DownArgs { const char *x, *w; const f4 *table; const char *coefs; const unsigned *before; char *const *box; const unsigned *emptied; int need, rows, me, emptied_need; };
template <int RT, int HELD, int QUEUED, int SHARE, class B> __device__ inline void down(const DownArgs &p, B pair) {
  constexpr int CT = 4 / SHARE, KP = NW / SHARE;
  __shared__ __align__(16) i4 room[room_of<CT, RT, QUEUED, SHARE>()];
  __shared__ __align__(16) u2 rows[RT][NT];
  const int t = threadIdx.x, l = t % 32, wv = uni(t / 32), g = by_chiplet(blockIdx.x), k = l % 16;
  char *box[4];
#pragma unroll
  for (int d = 0; d < 4; d++) box[d] = p.box[d];
  const f4 t0 = p.table[g * 16 + k], t1 = p.table[H / 4 + g * 16 + k];
  stream<CT, RT, INNER, HELD, QUEUED, SHARE>(p.x, p.rows, room, [&](int i) { return p.w + (size_t)(g * 64 + wv / KP * 32 + i) * (INNER * 2); },
                                             [&](int part) {
                                               await_tags(p.before, part * (INNER / 64 / KP), INNER / 64 / KP, p.need);
                                               if (p.emptied) await_tags(p.emptied, wv * 8, min(p.rows - wv * 8, 8), p.emptied_need);
                                             }, pair);
#pragma unroll
  for (int i = 0; i < RT; i++) {
    const int r = min(i * 16 + wv * 2 + l / 16, p.rows - 1);
    const bool first = r % BLOCK == 0;
    const unsigned short *co = (const unsigned short *)(p.coefs + ((size_t)g * MAXR + r) * 16) + k / 4;
    const float c0 = coef(co), c1 = coef(co + 4);
    const int from = k / (CT * 4) * KP, at = k % (CT * 4);
    const f4 a = total<CT, RT, KP>(room, from, r, at), b = total<CT, RT, KP>(room, from, first ? r : r - 1, at);
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) v[e] = (t0[e] + c0) * a[e] + (first ? 0.f : (t1[e] + c1) * b[e]);
    rows[i][t] = u2{min(pack(v[0], v[1]), ~1u), min(pack(v[2], v[3]), ~1u)};
  }
  lds_to_stores(rows[0] + wv * 32);
#pragma unroll
  for (int i = 0; i < RT; i += 2) {
    const int tile = i + l / 16, r = tile * 16 + wv * 2 + k / 8;
    if (r < p.rows) send16(box, p.me, r, g * 128 + k % 8 * 16, &rows[tile % RT][wv * 32 + k * 2]);
  }
  sent_all();
}
KERNEL void half_down_1(DownArgs p) { PREFETCH_CODE(half_down_2); down<1, 4, 3, 1>(p, [] {}); }
KERNEL void half_down_2(DownArgs p) { PREFETCH_CODE(half_down_4); down<2, 4, 3, 1>(p, [] {}); }
KERNEL void half_down_4(DownArgs p) { PREFETCH_CODE(code_end); in_pairs([&](auto pair) __attribute__((always_inline)) { down<4, 3, 2, 2>(p, pair); }); }
CODE_END
"""


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def tiles(rows: int) -> int:
    """Tiles of 16 rows: every kernel is there for 1, 2 and 4."""
    return 1 if rows <= 16 else 2 if rows <= 32 else 4


class FeedForwardHalf:
    """The three launches and the buffers between them, shared by all layers of the draft."""

    SERVES = MAX_ROWS

    def __init__(self, comm, device: torch.device) -> None:
        self.comm, self.device = comm, device
        new = functools.partial(torch.zeros, device=device)
        self.rows = new(MAX_ROWS, H, dtype=torch.bfloat16)
        self.coefs = new(_STRIPS, MAX_ROWS, 8, dtype=torch.bfloat16)
        self.inner = new(MAX_ROWS, INNER, dtype=torch.bfloat16)
        self.tags_in = tag_set(device, _STRIPS * 32)
        self.tags_up = tag_set(device, INNER // 64 * 32)
        self.numbers = itertools.count(1)
        for name in _KERNELS:
            _function(name, device.index)
        self.one = None

    @staticmethod
    def takes(project: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> bool:
        weights = (project, gate_up, down)
        return (
            all(w.dtype == torch.bfloat16 and w.is_contiguous() for w in weights)
            and project.shape == (2048, H)
            and gate_up.shape == (2 * INNER, H)
            and down.shape == (H, INNER)
        )

    def serves(self, rows: int) -> bool:
        return 0 < rows <= self.SERVES and rows % 8 == 0

    def _launch(self, name: str, args: bytes, groups: int, beside: bool) -> None:
        assert len(args) % 8 == 0
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        grid = (groups * _THREADS, 1, 1, _THREADS, 1, 1)
        fn = _function(name, self.device.index)
        params = ctypes.addressof(extra)
        rc = _launcher()(fn, *grid, 0, stream, None, params, None, None, int(beside))
        _check(rc, name)

    def enter(
        self, x: torch.Tensor, project: torch.Tensor, before: torch.Tensor, barrier: bool
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, int]]:
        n = x.shape[0]
        assert 0 < n <= MAX_ROWS and x.is_contiguous() and x.dtype == torch.bfloat16
        number = next(self.numbers)
        gate, need = (0, 0) if barrier else self.comm.gate(x)
        self.comm.keep(x)
        tensors = (x, project, before, self.rows, self.coefs)
        pointers = (*(t.data_ptr() for t in tensors), gate, self.tags_in.data_ptr())
        args = struct.pack("<7Q3i4x", *pointers, need, number, n)
        self._launch(f"half_in_{tiles(n)}", args, _STRIPS, bool(gate))
        return self.rows, self.coefs, (self.tags_in, number)

    def __call__(
        self,
        x: torch.Tensor,
        project: torch.Tensor,
        before: torch.Tensor,
        behind: torch.Tensor,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        chained: bool = False,
    ) -> None:
        n = x.shape[0]
        assert self.serves(n)
        emptied = self.comm.emptied() if chained else (0, 0)
        first = self.enter(x, project, before, barrier=False)[2][1]
        second = next(self.numbers)
        if self.one is not None:
            matrices = (gate_up, self.inner, down)
            tensors = (self.rows, n, *matrices, behind, self.coefs, self.tags_in)
            self.one(*tensors, (first, second), emptied)
            return
        size = tiles(n)
        tensors = (self.rows, gate_up, self.inner, self.tags_in, self.tags_up)
        address = [t.data_ptr() for t in tensors]
        args = struct.pack("<5Q3i4x", *address, first, second, n)
        self._launch(f"half_up_{size}", args, INNER // 64, True)
        tensors = (self.inner, down, behind, self.coefs, self.tags_up)
        address = [*(t.data_ptr() for t in tensors), self.comm.outbox(1), emptied[0]]
        args = struct.pack("<7Q4i", *address, second, n, self.comm.rank, emptied[1])
        self._launch(f"half_down_{size}", args, H // 64, True)
