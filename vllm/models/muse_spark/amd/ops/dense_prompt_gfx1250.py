# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Dense MXFP8 matrices for a rank's own rows of a prompt step: y = x @ w.T, tiles by number of
rows and columns."""

import ctypes
import functools
import os
import struct

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.model_executor.layers.rocm_placement_gfx1250 import PLACEMENT
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.triton_utils.prepared_launch import current_raw_stream

GROUPS = 256
_WAVES = 4

_SOURCE = r"""
#include <hip/hip_runtime.h>
#define CODE_WAVES 4
CODE_FETCH_TEXT
PLACEMENT_TEXT
typedef int v4i __attribute__((vector_size(16)));
typedef int v8i __attribute__((vector_size(32)));
typedef int v16i __attribute__((vector_size(64)));
typedef long v4l __attribute__((vector_size(32)));
typedef float f8 __attribute__((vector_size(32)));
typedef float f4 __attribute__((vector_size(16)));
typedef __bf16 b2 __attribute__((vector_size(4)));
#define LDS __attribute__((address_space(3)))
#define GLOBAL __attribute__((address_space(1)))
typedef LDS v4i l4;
typedef GLOBAL v4i g4;
#define RFL __builtin_amdgcn_readfirstlane
#define UNROLL _Pragma("unroll")
#define NOUNROLL _Pragma("nounroll")
#define MEMORY asm volatile("" : : : "memory");
#define FENCE __builtin_amdgcn_sched_barrier(0);
#define SIGNAL __builtin_amdgcn_s_barrier_signal(-1);
#define WAIT __builtin_amdgcn_s_barrier_wait(-1);
#define HIDE_S(x) asm volatile("" : "+s"(x));
#define HIDE_V(x) asm volatile("" : "+v"(x));
#define CONST32(c) ({ int r_; asm volatile("s_mov_b32 %0, %1" : "=s"(r_) : "i"((int)(c))); r_; })
#define CONST64(c) ({ long r_; asm volatile("s_mov_b64 %0, %1" : "=s"(r_) : "i"((long)(c))); r_; })
#ifndef WHOLE_LINES
#define WHOLE_LINES 1
#endif
#ifndef DELAY
#define DELAY
#endif

constexpr int KB = 1024, ROWS = WM * RB * 16, COLS = WN * CB * 16, STEPS = INPUTS / 128, ROUNDS = STEPS / KH, HELD = STEPS_HELD / KH;
static_assert(SHARE * ACROSS <= 16 && SHARE <= 5 && ACROSS <= 5);
static_assert(WM * WN * KH == 4 && (KH == 1 || (WM == 2 && WN == 1)) && STEPS_HELD % KH == 0 && HELD > 2);
constexpr int ROOM = 256 + 16;
constexpr int ROWS_AT = 0, A_STEP = ROWS / 2 * ROOM, B_STEP = COLS / 16 * 2048;
constexpr int WEIGHTS_AT = ROWS_AT + STEPS_HELD * A_STEP;
constexpr bool RING = STEPS_HELD == 4 && 4 * (A_STEP + B_STEP) + ROWS * (INPUTS / 32 + 4) + 2 * (COLS / 32 + 1) * 512 > 320 * KB;
constexpr int ROW_SCALES = INPUTS / 32, SCALE_ROOM = RING ? 112 : ROW_SCALES + 4 * ((ROW_SCALES + 255) / 256);
constexpr int PANELS = 2, OF_32 = COLS / 32 + 1, PANEL = OF_32 * 512;
constexpr int ROW_SCALES_AT = WEIGHTS_AT + STEPS_HELD * B_STEP, PANELS_AT = ROW_SCALES_AT + ROWS * SCALE_ROOM, END = PANELS_AT + KH * PANELS * PANEL;
constexpr int LINE = COLS * 2 + 16;
constexpr int RESULTS_AT = KH > 1 ? 160 * KB : 0;
static_assert(END <= 320 * KB && RESULTS_AT + ROWS * LINE <= 320 * KB && (KH == 1 || 2 * RB * (CB / 2 + 1) * KB <= RESULTS_AT) && ROUNDS % 4 == 0);
#ifndef BLOCKS
#define BLOCKS 23
#define GAP 0
#endif
constexpr bool ALTERNATE = RB * CB * 8 + 2 * (RB + CB) * 16 > 912;
constexpr int ASKING = 4 / KH, PIECES = (OF_32 + ASKING - 1) / ASKING;

#define MM(W, X, S, kw, wh, kx, xh) __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, W, 0, X, 0, S, wh, 0, kw, xh, 0, kx, 0, 0)

template <int I> struct constant { static constexpr int value = I; constexpr operator int() const { return I; } };
template <int N, int I = 0, class F> __device__ __forceinline__ void every(const F &f) { if constexpr (I < N) { f(constant<I>{}); every<N, I + 1>(f); } }

__device__ __forceinline__ void load_lines(const char *from, int to, int bytes, int rows, int stride, int mask, int pad) {
  const unsigned long long a = (unsigned long long)from;
  const v4i where = {1, RFL(to), RFL((int)a), RFL((int)((unsigned)(a >> 32) | 2u << 30))};
  const v8i tile = {RFL(pad | mask), (int)0xffff0000, (int)0xffffffff, RFL((int)(0x7fffu | (unsigned)bytes << 16)), RFL(rows), RFL(stride), 0, 0};
  asm volatile("s_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(tile) : "memory");
}
constexpr int PAD_16 = 0x07500000, PAD_4 = ROW_SCALES == 128 ? 0x01100000 : 0x01500000;
static_assert(ROW_SCALES == 128 || ROW_SCALES == 256);
__device__ __forceinline__ void store_lines(int from, const char *to, int bytes, int room, int rows, int stride) {
  const unsigned long long a = (unsigned long long)to;
  const v4i where = {1, RFL(from), RFL((int)a), RFL((int)((unsigned)(a >> 32) | 2u << 30))};
  const v8i tile = {0, RFL(bytes << 16), (int)0xffff0000, RFL((int)(0x7fffu | (unsigned)room << 16)), RFL(rows), RFL(stride), 0, 0};
  asm volatile("s_wait_tensorcnt 10\n\ttensor_store_from_lds %0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(tile) : "memory");
}
__device__ __forceinline__ void lds_to_stores(int at) {
  asm volatile("s_mov_b32 exec_lo, 0x3f\n\tds_or_b32 %0, %1\n\ts_mov_b32 exec_lo, -1\n\ts_wait_dscnt 0x0" : : "v"(at), "v"(0) : "memory");
}

extern "C" __global__ __launch_bounds__(4 * 32) CLUSTER __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1)))
void dense_prompt(const char *x, const char *xs, const char *w, const char *ws, char *y, int rows, int each, int tiles, int columns) {
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) char memory[320 * KB];
  asm volatile("" : : "s"((int)(LDS char *)memory) : "memory");
  const int t = threadIdx.x, wv = RFL(t >> 5), wm = KH > 1 ? wv >> 1 : wv / WN, wn = KH > 1 ? 0 : wv % WN, kh = KH > 1 ? wv & 1 : 0;
  int l = t & 31;
  HIDE_V(l)
  const int q = l & 15, h = l >> 4;
  const int g = RFL(blockIdx.x), member = g % (SHARE * ACROSS), at = by_chiplet(g / (SHARE * ACROSS)), in_half = at / 8 * 4 + at % 4, times = tiles / SHARE;
  const int cluster_col = (at >> 2 & 1) * (columns / COLS / ACROSS / 2) + in_half / times, across = member / SHARE, cg = cluster_col * ACROSS + across, tile = in_half % times * SHARE + member % SHARE, first_row = RFL(tile * each), own = RFL(max(min(each, rows - first_row), 0));
  const int first_col = cg * COLS, in_32 = first_col & 31;
  constexpr int SAME_ROWS = ACROSS == 1 ? 0 : ((1 << SHARE * ACROSS) - 1) / ((1 << SHARE) - 1);
  const int of_columns = SHARE > 1 ? ((1 << SHARE) - 1) << across * SHARE : 0, of_tile = SAME_ROWS << member % SHARE;
  const int turn = RFL((RING ? cluster_col * 48 + 8 : cluster_col * 20) & (STEPS - 1));
  const auto step_at = [=](int round) __attribute__((always_inline)) { return ((round + turn) & (ROUNDS - 1)) + kh * ROUNDS; };
  constexpr int PAIRS = KH > 1 ? ROWS / 2 : ROWS / 4, SOME = KH > 1 ? COLS / 16 : (COLS / 16 + 1) / 2;
  const bool of_rows = KH > 1 ? wv < 2 : !(wv & 1);
  const int half = KH > 1 ? 0 : wv >> 1;
  const int pairs = (own + 1) / 2 - half * PAIRS;
  const char *const first_of = of_rows ? x + (size_t)(first_row / 2 + (pairs > 0 ? half * PAIRS : 0)) * (2 * INPUTS) : w + (size_t)(first_col / 16 + half * SOME) * (16 * INPUTS);
  const long from = (long)RFL((int)((unsigned long)first_of >> 32)) << 32 | (unsigned)RFL((int)(unsigned long)first_of);
  const int to = RFL(of_rows ? ROWS_AT + kh * A_STEP + half * PAIRS * ROOM : WEIGHTS_AT + kh * B_STEP + half * SOME * 2048);
  const int a_step = RFL(of_rows ? 256 : 2048), a_place = RFL(KH * (of_rows ? A_STEP : B_STEP));
  const v8i lines = {RFL(of_rows ? PAD_16 | of_tile : of_columns), (int)0xffff0000, (int)0xffffffff, RFL((int)(0x7fffu | (unsigned)a_step << 16)),
                     RFL(of_rows ? max(min(pairs, PAIRS), 1) : half ? COLS / 16 - SOME : SOME), RFL((of_rows ? 2 : 16) * INPUTS), 0, 0};
  const auto wanted = [=](int round, int place, int on) __attribute__((always_inline)) {
    const long a = from + step_at(round) * a_step;
#ifdef NO_LOADS
    on = 0;
#endif
    return v4i{on, to + place * a_place, (int)a, (int)((unsigned)(a >> 32) | 2u << 30)};
  };
  const auto send = [=](v4i where) __attribute__((always_inline)) {
    asm volatile("s_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(lines) : "memory");
  };
  const auto send_scales = [=](int panel, int i) __attribute__((always_inline)) {
    const int s = step_at(panel * 4) >> 2, at = PANELS_AT + (kh * PANELS + panel % PANELS) * PANEL;
    const int of = min((KH > 1 ? wm : wv) + i * ASKING, OF_32 - 1), block = min(first_col / 32 + of, columns / 32 - 1);
    const char *const line = ws + (size_t)block * INPUTS + s * 512;
    __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(line + l * 16), (l4 *)(at + of * 512 + l * 16), 0, 0);
  };
  const auto send_row_scales = [=](int panel, int eight, bool two) __attribute__((always_inline)) {
    const int row = eight * 8 + (l >> 2), part = l >> 1 & 1, slot = (panel + part) % 3, s = step_at((panel + part) * 8) >> 3;
    const char *const from = xs + (size_t)(first_row + min(row, own - 1)) * ROW_SCALES + s * 32 + (l & 1) * 16;
    const int to = ROW_SCALES_AT + row * SCALE_ROOM + slot * 32 + (l & 1) * 16;
    if (two || !part) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)from, (l4 *)to, 0, 0);
  };
  constexpr int A_WAVE = RING ? ROWS / 32 : 0;
#define UNDER_WAY(tensors, asyncs) asm volatile("s_wait_tensorcnt %0\n\ts_wait_asynccnt %1" : : "i"(tensors), "i"(asyncs) : "memory");
  send(wanted(0, 0, 1));
  if constexpr (!RING) {
    const int part = (ROWS + 3) / 4, first = wv * part, n = max(min(part, own - first), 1);
    const int from = own > first ? first : 0;
    load_lines(xs + (size_t)(first_row + from) * ROW_SCALES, ROW_SCALES_AT + first * SCALE_ROOM, ROW_SCALES, n, ROW_SCALES, of_tile, PAD_4);
  }
  send(wanted(1, 1, 1));
  UNROLL for (int i = 0; i < PIECES; i++) send_scales(0, i);
  UNROLL for (int i = 0; i < A_WAVE; i++) send_row_scales(0, i * 4 + wv, false);
  UNROLL for (int i = 0; i < PIECES; i++) send_scales(1, i);
  UNROLL for (int i = 0; i < A_WAVE; i++) send_row_scales(1, i * 4 + wv, true);

  f8 acc[RB][CB];
  UNROLL for (int a = 0; a < RB; a++) UNROLL for (int b = 0; b < CB; b++) acc[a][b] = f8{};
  v16i X[2][RB], W[2][CB];
  int kx[2][(RB + 1) / 2], kw[2][(CB + 1) / 2];
  int row_at = ROWS_AT + kh * A_STEP + wm * (RB * 8) * ROOM + (q >> 1) * ROOM + (q & 1) * 128 + h * 16;
  int weight_at = WEIGHTS_AT + kh * B_STEP + wn * CB * 2048 + l * 16;
  int row_scale_at = ROW_SCALES_AT + (wm * RB * 16 + l) * SCALE_ROOM;
  const int column = in_32 + wn * CB * 16 + l;
  int weight_scale_at = PANELS_AT + kh * PANELS * PANEL + (column >> 5) * 512 + (column & 31) * 4;
  constexpr int SCALES_X = (RB + 1) / 2, SCALES_W = (CB + 1) / 2, READS = SCALES_X + SCALES_W + 4 * CB + 4 * RB;
  int a_, b_, kx_, kw_;
  const auto places = [&](int i, int place) __attribute__((always_inline)) {
    const int s = step_at(i);
    int to_a = place * KH * A_STEP, to_b = place * KH * B_STEP, to_x = RING ? (i >> 3) % 3 * 32 + (i & 7) * 4 : s * 4 + (s >> 6) * 4, to_w = (i >> 2) % PANELS * PANEL + (i & 3) * 128;
    HIDE_S(to_a) HIDE_S(to_b) HIDE_S(to_x) HIDE_S(to_w)
    a_ = row_at + to_a, b_ = weight_at + to_b, kx_ = row_scale_at + to_x, kw_ = weight_scale_at + to_w;
    HIDE_V(a_) HIDE_V(b_) HIDE_V(kx_) HIDE_V(kw_)
  };
#ifdef BEHIND_COLUMNS
  static constexpr int ORDER[2][RB + CB] = {{BEHIND_COLUMNS}, {BEHIND_ROWS}};
#define BLOCK_OF(k) ORDER[decltype(parity)::value][k]
#else
#define BLOCK_OF(k) (!decltype(odd)::value ? k : k < RB ? k + CB : k - RB)
#endif
  const auto read = [&](auto odd, auto parity, int p, auto number) __attribute__((always_inline)) {
    constexpr int first = SCALES_X + SCALES_W, asked = decltype(number)::value;
    constexpr int block = (asked - first) / 4, n = asked < first || asked >= READS ? asked : first + 4 * BLOCK_OF(block) + (asked - first) % 4;
    if constexpr (n < SCALES_X) kx[p][n] = *(LDS int *)(kx_ + n * 32 * SCALE_ROOM);
    else if constexpr (n < SCALES_X + SCALES_W) kw[p][n - SCALES_X] = *(LDS int *)(kw_ + (n - SCALES_X) * 512);
    else if constexpr (n < SCALES_X + SCALES_W + 4 * CB) {
      constexpr int m = n - SCALES_X - SCALES_W, b = m / 4, j = m % 4;
      const v4i v = *(l4 *)(b_ + b * 2048 + j * 512);
      UNROLL for (int e = 0; e < 4; e++) W[p][b][j * 4 + e] = v[e];
    } else if constexpr (n < READS) {
      constexpr int m = n - SCALES_X - SCALES_W - 4 * CB, a = m / 4, j = m % 4;
      const v4i v = *(l4 *)(a_ + a * 8 * ROOM + j * 32);
      UNROLL for (int e = 0; e < 4; e++) X[p][a][j * 4 + e] = v[e];
    }
  };
  constexpr int PRODUCTS = RB * CB, FREE = PRODUCTS / 8, LAST = ALTERNATE ? 1 : PRODUCTS / 6, WITH = PRODUCTS - FREE - LAST;
  constexpr int AT_ONCE = (READS + WITH - 2) / (WITH - 1);
  const auto live = [](bool by_rows, int n) constexpr {
    const int outer = by_rows ? RB : CB, inner = by_rows ? CB : RB, i = n / inner;
    return outer - i + (i < outer - 1 ? inner : inner - n % inner);
  };
  const auto asked_by = [live](bool by_rows, int n) constexpr {
    if (n < FREE) return 0;
    if (n >= PRODUCTS - LAST - 1) return READS;
    const int even = READS * (n - FREE + 1) / WITH, room = SCALES_X + SCALES_W + 4 * (BLOCKS - live(by_rows, n + 1 - GAP));
    return even < room ? even : room;
  };
  const auto products = [&](auto odd, auto parity, int p, auto from, auto count, auto between) __attribute__((always_inline)) {
    constexpr int FROM = decltype(from)::value;
    every<decltype(count)::value>([&](auto number) __attribute__((always_inline)) {
      constexpr int n = FROM + decltype(number)::value;
      constexpr bool BY_ROWS = ALTERNATE && decltype(parity)::value;
      constexpr int b = BY_ROWS ? n % CB : n / RB, a = BY_ROWS ? n / CB : n % RB;
      acc[a][b] = MM(W[p][b], X[p][a], acc[a][b], kw[p][b / 2], (b & 1), kx[p][a / 2], (a & 1));
      FENCE
      if constexpr (n >= FREE && n < PRODUCTS - LAST) {
        constexpr int asked = ALTERNATE ? asked_by(BY_ROWS, n - 1) : (n - FREE) * AT_ONCE, now = ALTERNATE ? asked_by(BY_ROWS, n) - asked : AT_ONCE;
        every<now>([&](auto e) __attribute__((always_inline)) { read(odd, parity, 1 - p, constant<asked + decltype(e)::value>{}); });
        between(constant<n - FREE>{});
        FENCE
      }
    });
  };
  UNDER_WAY(1, PIECES + A_WAVE)
  SIGNAL WAIT DELAY MEMORY
  UNROLL for (int i = 2; i < HELD; i++) send(wanted(i, i, 1));
  places(0, 0);
  every<READS>([&](auto n) __attribute__((always_inline)) { read(constant<0>{}, constant<1>{}, 0, n); });
  asm volatile("s_wait_dscnt 0x0\n\ts_wait_tensorcnt %0" : : "i"(HELD - 2) : "memory");
  SIGNAL
  const auto nothing = [](auto) __attribute__((always_inline)) {};
  const auto step = [&](auto odd, int i, int p, int place, int next, auto quarter) __attribute__((always_inline)) {
    places(i + 1, next);
    const v4i where = wanted(i + HELD, place, i + HELD < ROUNDS);
    FENCE
    const constant<(decltype(quarter)::value & 1)> parity;
    products(odd, parity, p, constant<0>{}, constant<FREE>{}, nothing);
    WAIT DELAY MEMORY
    send(where);
    FENCE
    products(odd, parity, p, constant<FREE>{}, constant<WITH>{}, [&](auto n) __attribute__((always_inline)) {
      constexpr int m = decltype(n)::value;
      if constexpr (decltype(quarter)::value == 3 && m < PIECES) send_scales(i / 4 + 2, m);
      if constexpr (RING && decltype(quarter)::value == 3 && m >= PIECES && m < PIECES + A_WAVE)
        if ((i / 4 & 3) == 3 && i + 1 < ROUNDS) send_row_scales(i / 8 + 2, (m - PIECES) * 4 + wv, true);
    });
    asm volatile("s_wait_dscnt 0x0\n\ts_wait_tensorcnt %0" : : "i"(HELD - 2) : "memory");
    if constexpr (decltype(quarter)::value == 2) {
      if (RING && (i / 4 & 3) == 0) __builtin_amdgcn_s_wait_asynccnt(A_WAVE);
      else __builtin_amdgcn_s_wait_asynccnt(0);
    }
    MEMORY
    SIGNAL
    FENCE
    products(odd, parity, p, constant<PRODUCTS - LAST>{}, constant<LAST>{}, nothing);
  };
  const auto rounds = [&](auto odd) __attribute__((always_inline)) {
    int place = 0;
    NOUNROLL for (int i = 0; i < ROUNDS; i += 4) {
      every<4>([&](auto e) __attribute__((always_inline)) {
        const int next = place + 1 == HELD ? 0 : place + 1;
        step(odd, i + e, e & 1, place, next, e);
        place = next;
      });
    }
  };
  if (wv & 1) rounds(constant<1>{});
  else rounds(constant<0>{});
  WAIT
  UNDER_WAY(0, 0)
  DELAY SIGNAL WAIT DELAY MEMORY
  constexpr int LOWER = (CB + 1) / 2;
  if constexpr (KH > 1) {
    const int to = (wm * 2 + kh) * RB * LOWER * KB + l * 16, from = (wm * 2 + 1 - kh) * RB * LOWER * KB + l * 16;
    UNROLL for (int b = 0; b < LOWER; b++) UNROLL for (int a = 0; a < RB; a++) {
      const int other = kh ? b : min(b + LOWER, CB - 1);
      const f8 v = kh ? acc[a][b] : acc[a][min(b + LOWER, CB - 1)];
      *(LDS f4 *)(to + (b * RB + a) * KB) = f4{v[0], v[1], v[2], v[3]};
      *(LDS f4 *)(to + (b * RB + a) * KB + 512) = f4{v[4], v[5], v[6], v[7]};
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    __syncthreads();
    UNROLL for (int b = 0; b < LOWER; b++) UNROLL for (int a = 0; a < RB; a++) {
      const f4 u = *(LDS f4 *)(from + (b * RB + a) * KB), v = *(LDS f4 *)(from + (b * RB + a) * KB + 512);
      const f8 mine = kh ? acc[a][min(b + LOWER, CB - 1)] : acc[a][b];
      acc[a][b] = mine + f8{u[0], u[1], u[2], u[3], v[0], v[1], v[2], v[3]};
    }
  }
  UNROLL for (int a = 0; a < RB; a++) UNROLL for (int b = 0; b < (KH > 1 ? LOWER : CB); b++) {
    v4i v;
    UNROLL for (int e = 0; e < 4; e++) v[e] = __builtin_bit_cast(int, b2{(__bf16)acc[a][b][2 * e], (__bf16)acc[a][b][2 * e + 1]});
    *(l4 *)(RESULTS_AT + (wm * RB * 16 + a * 16 + q) * LINE + (wn * CB + (kh ? min(b + LOWER, CB - 1) : b)) * 32 + h * 16) = v;
  }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __syncthreads();
  constexpr int PART = ROWS / 4;
  if (own > wv * PART) {
    const int from = RESULTS_AT + wv * PART * LINE, rows = min(own - wv * PART, PART);
    char *const to = y + ((size_t)(first_row + wv * PART) * columns + first_col) * 2;
    lds_to_stores(from);
    if constexpr (COLS * 2 % 256 == 0 || !WHOLE_LINES) store_lines(from, to, COLS * 2, LINE, rows, columns * 2);
    else {
      const int front = -(first_col * 2) & 255, lines = (COLS * 2 - front) & ~255, rest = COLS * 2 - front - lines;
      if (front) store_lines(from, to, front, LINE, rows, columns * 2);
      if (lines) store_lines(from + front, to + front, lines, LINE, rows, columns * 2);
      if (rest) store_lines(from + front + lines, to + front + lines, rest, LINE, rows, columns * 2);
    }
    asm volatile("s_wait_tensorcnt 0x0" : : : "memory");
  }
}
CODE_END
""".replace("CODE_FETCH_TEXT\n", CODE_FETCH).replace("PLACEMENT_TEXT\n", PLACEMENT)

_FLAGS = ("-std=c++20", "-mllvm", "-amdgpu-expert-scheduling-mode")
_LARGEST_FIRST = ("-mllvm", "-greedy-regclass-priority-trumps-globalness=1")
_LAST_FIRST = ("-mllvm", "-greedy-reverse-local-assignment")


def _room(blocks: int, gap: int, behind_columns: str, behind_rows: str, *flags: str) -> tuple[str, ...]:
    return (f"-DBLOCKS={blocks}", f"-DGAP={gap}", f"-DBEHIND_COLUMNS={behind_columns}", f"-DBEHIND_ROWS={behind_rows}", *flags)


_ROOM = {
    (7, 9, 8192): _room(19, 2, "15,14,13,12,11,10,9,0,1,2,3,4,5,6,7,8", "0,1,2,9,3,10,4,11,5,12,6,13,7,14,8,15", *_LAST_FIRST),
    (8, 8, 8192): _room(20, 3, "15,14,13,12,11,10,9,8,0,1,2,3,4,5,6,7", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15", *_LARGEST_FIRST),
    (8, 9, 8192): _room(19, 3, "16,15,14,13,12,11,0,1,2,3,4,5,10,6,7,8,9", "8,7,6,5,4,3,2,1,0,9,10,11,12,13,15,14,16", *_LARGEST_FIRST, *_LAST_FIRST),
}


_NAMES = ("WM", "WN", "KH", "RB", "CB", "INPUTS", "SHARE", "STEPS_HELD", "ACROSS")


def _held(wm: int, wn: int, kh: int, rb: int, cb: int, inputs: int) -> int:
    rows, of_weights = wm * rb * 16, kh * 2 * (wn * cb // 2 + 1) * 512
    step = wm * rb * 8 * 272 + wn * cb * 2048
    held = min(8, (320 * 1024 - of_weights - rows * (inputs // 32 + 4)) // step) // kh * kh
    return 4 if held == 3 and 4 * step + rows * 112 + of_weights <= 320 * 1024 else held


@functools.cache
def plan(rows: int, columns: int, inputs: int) -> tuple[int, int, tuple]:
    best = None
    for times, tiles in ((1, 2), (1, 4), (1, 8), (2, 8), (2, 16)):
        cols = columns * tiles // (GROUPS * times)
        each = -(-rows // (2 * tiles)) * 2
        if (tiles - 1) * each >= rows or cols < 64:
            continue
        for wm, wn, kh in ((2, 1, 2), (2, 2, 1)):
            if cols % (16 * wn):
                continue
            rb, cb = -(-each // (16 * wm)), cols // (16 * wn)
            if not (1 <= rb <= (6 if kh > 1 else 8) and 2 <= cb <= 9):
                continue
            if tiles == 4 and rb == 8 and cb == 4:
                continue
            cost = times * (each + cols)
            if best is None or cost < best[0]:
                best = cost, tiles, each, (wm, wn, kh, rb, cb, inputs)
    if best is None:
        raise ValueError(f"no tile for {rows} x {columns} x {inputs}")
    _, tiles, each, shape = best
    across = 4 if tiles == 8 and shape[3:5] == (8, 9) else 1
    return tiles, each, (*shape, min(tiles, 4), _held(*shape), across)


_ROWS = {
    (18432, 8192): ((65, 2048),),
    (8192, 8192): ((65, 2048),),
    (4096, 8192): ((129, 160), (257, 2048)),
    (8192, 4096): ((65, 2048),),
}
SERVES = os.environ.get("VLLM_MUSE_PROMPT_DENSE") != "0"


@functools.cache
def serves(rows: int, columns: int, inputs: int) -> bool:
    return SERVES and any(first <= rows <= last for first, last in _ROWS.get((columns, inputs), ()))


def warm_up(max_rows: int, columns: int, inputs: int, device: int) -> None:
    """Builds and loads every kernel that up to `max_rows` own rows need."""
    served = (n for n in range(1, max_rows + 1) if serves(n, columns, inputs))
    for build in dict.fromkeys(plan(n, columns, inputs)[2] for n in served):
        _function(build, device)


def _options(build: tuple) -> tuple[str, ...]:
    share = build[6] * build[8]
    cluster = f"__attribute__((cluster_dims({share},1,1)))" if share > 1 else ""
    return (*_FLAGS, *_ROOM.get(build[3:6], _LARGEST_FIRST), *(f"-D{n}={v}" for n, v in zip(_NAMES, build)), f"-DCLUSTER={cluster}")


@functools.cache
def _function(build: tuple, device: int, flags: tuple[str, ...] = ()) -> ctypes.c_void_p:
    code = compile_hip(_SOURCE, flags=(*_options(build), *flags))
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(_hip().hipModuleGetFunction(ctypes.byref(fn), module, b"dense_prompt"), "dense_prompt")
    return fn


def pairs(codes: torch.Tensor) -> torch.Tensor:
    """Row-major codes [rows, inputs] in the kernel's order; an odd last row gets a partner of zeros."""
    rows, inputs = codes.shape
    even = torch.zeros((rows + rows % 2, inputs), dtype=torch.uint8, device=codes.device)
    even[:rows] = codes.view(torch.uint8)
    return even.view(-1, 2, inputs // 128, 128).transpose(1, 2).reshape(-1, inputs).contiguous()


def product(x, x_scale, w, w_scale, y, flags: tuple[str, ...] = (), build=None) -> None:
    """`y` [rows, columns] BF16 = x @ w.T."""
    rows, columns = y.shape
    inputs = x_scale.shape[1] * 32
    tiles, each, shape = build or plan(rows, columns, inputs)
    device = y.device.index
    pointers = [t.data_ptr() for t in (x, x_scale, w, w_scale, y)]
    args = struct.pack("<5Q4i", *pointers, rows, each, tiles, columns)
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    groups = tiles * columns // (shape[1] * shape[4] * 16)
    grid = (groups, 1, 1, _WAVES * 32, 1, 1, 0, current_raw_stream(device), None)
    _check(_hip().hipModuleLaunchKernel(_function(shape, device, flags), *grid, ctypes.addressof(extra)), "launch")
