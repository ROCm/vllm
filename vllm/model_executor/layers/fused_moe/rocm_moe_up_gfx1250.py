# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Up projection of the experts for prefill steps: act = relu(W1[e] x[token])^2 with MXFP4 weights
and MXFP8 rows, one MXFP8 row a route. Same operands and layouts as AITER's GEMM."""

import ctypes
import functools
import struct

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.rocm_placement_gfx1250 import placement_flags
from vllm.model_executor.layers.rocm_replay_gfx1250 import build_hip

from .rocm_moe_down_gfx1250 import _check, _hip

logger = init_logger(__name__)

HIDDEN = 8192
INTERMEDIATE = 4096
LOCAL_EXPERTS = 64
TOP_K = 8
MIN_ROWS = 900
_GROUPS = 256
_THREADS = 256
_TILE_ROWS = 160
_SLICES = 8
_PASSES = 64
def max_rows(places: int) -> int:
    return (_PASSES * _GROUPS // _SLICES - places) * _TILE_ROWS // TOP_K


MAX_ROWS = max_rows(LOCAL_EXPERTS)
KEEP_ROWS = 4608


def _step() -> str:
    registers = [0, 1, 2, 0, 3]
    fence = "FENCE\n"
    out = []
    for part in range(4):
        third, back = part >> 1, part & 1
        n = (part + 1) % 4

        def products(slot):
            return _products(slot, registers[slot], back, 4 * back)

        def inputs(slot, later=False):
            a, at, x = registers[slot], third, "x0"
            if later:
                at, x = 1 - third, "x1" if third else "x0"
            block = slot if slot < 4 else 0
            return f"ROWS(A{a}, ka{a}, {block}, {at}, {x}, {int(slot == 4)})\n" + fence

        place = "other" if part == 3 else "place"
        weights = f"WEIGHTS(W{1 - back}, kb{1 - back}, {place}, {n & 1}, {n >> 1})\n" + fence
        if not back:
            out.append(products(4) + products(0))
            out.append("if (R > 4) {\n" + inputs(3) + "}\n")
            out.append("if (R > 2) {\n" + products(1) + "}\n")
            out.append(weights)
            out.append("if (R > 3) {\n" + products(2) + "}\n")
            out.append("if (R > 4) {\n" + products(3) + "}\n")
        else:
            if part == 3:
                out.append("LANDED\n" + fence)
            out.append("if (R > 4) {\n" + products(3) + inputs(0) + "}\n")
            out.append(products(4))
            if part == 3:
                out.append("ALL_LANDED\nLEFT\n" + fence)
            out.append(inputs(4, True))
            out.append("if (R > 2) {\n" + products(1) + inputs(1, True) + "}\n")
            out.append(weights)
            if part == 3:
                out.append("REFILL\n" + fence)
            out.append(products(0) + inputs(0, True))
            out.append("if (R > 3) {\n" + products(2) + inputs(2, True) + "}\n")
    return "".join(out)


def _products(slot: int, a: int, weights: int, sums: int, pairs=(0, 1)) -> str:
    text = ""
    for i in (2 * pair + j for pair in pairs for j in (0, 1)):
        acc = f"acc[{slot}][{sums + i}]"
        text += f"{acc} = MM(A{a}, W{weights}[{i}], {acc}, ka{a}, {i & 1}, kb{weights}[{i >> 1}]);\n"
        text += "FENCE\n" if i & 1 else ""
    return text


def _half_step() -> str:
    registers = [0, 1, 2, 1, 3]
    fence = "FENCE\n"
    out = []
    for part in range(2):

        def products(slot, *pairs):
            return _products(slot, registers[slot], part, 0, pairs or (0, 1))

        def inputs(slot):
            a = registers[slot]
            block = slot if slot < 4 else 0
            return f"ROWS(A{a}, ka{a}, {block}, {part}, x0, {int(slot == 4)})\n" + fence

        out.append(products(0, 0) + inputs(1) + products(0, 1) + inputs(4))
        if part:
            out.append("LANDED\n" + fence)
        out.append("if (R > 2) {\n" + products(1, 0) + inputs(2) + products(1, 1) + "}\n")
        if part:
            out.append("ALL_LANDED\n" + fence)
        out.append("if (R > 3) {\n" + products(2, 0) + inputs(3) + products(2, 1) + "}\n")
        if part:
            out.append("LEFT\n" + fence)
        out.append(f"ROWS(A0, ka0, 0, {1 - part}, x{part}, 0)\n" + fence)
        place = "other, (k + 1) >> 1 & 1" if part else "place, k >> 1 & 1"
        out.append(f"WEIGHTS(W{1 - part}, kb{1 - part}, {place}, {1 - part})\n" + fence)
        out.append("if (R > 4) {\n" + products(3) + "}\n")
        if part:
            out.append("REFILL\n" + fence)
        out.append(products(4))
    return "".join(out)


_SOURCE = r"""
#include <hip/hip_runtime.h>
typedef int v2i __attribute__((vector_size(8)));
typedef int v4i __attribute__((vector_size(16)));
typedef int v8i __attribute__((vector_size(32)));
typedef int v16i __attribute__((vector_size(64)));
typedef float v8f __attribute__((vector_size(32)));
typedef short v8s __attribute__((vector_size(16)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
#define LDS __attribute__((address_space(3)))
#define GLOBAL __attribute__((address_space(1)))
typedef LDS v2i l2;
typedef LDS v4i l4;
typedef GLOBAL v2i g2;
#define RFL __builtin_amdgcn_readfirstlane
#define RL __builtin_amdgcn_readlane
#define LANE ((int)__builtin_amdgcn_mbcnt_lo(~0u, 0))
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
#ifndef FIRST_CHIPLET
#define FIRST_CHIPLET 7
#endif
#ifndef DELAY
#define DELAY
#define DELAY_READS
#endif

#ifndef PLACES
#define PLACES 64
#endif
constexpr int PARTS = (PLACES + 31) / 32, TILE = 160, WAVES = 8, STEPS = 32;
constexpr int ROOM = 256 + 16;
constexpr int WEIGHT_PIECE = 256 * ROOM, INPUT_PIECE = TILE * ROOM;
constexpr int WEIGHT_SCALES = 4096, INPUT_SCALES = TILE * 8;
constexpr int TURN = 2560;

__device__ __forceinline__ v16i low_half(v8i x) {
  return __builtin_shufflevector(x, x, 0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1);
}
#define MM(A, W, S, ka, i, kb) \
  __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, A, 4, low_half(W), 0, S, 0, 0, ka, i, 0, kb, 0, 0)

__device__ __forceinline__ int before(int own, int *sum) {
  int s = own;
  s += __builtin_amdgcn_update_dpp(0, s, 0x111, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x112, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x114, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x118, 15, 15, 1);
  const int half = RL(s, 15);
  s += (threadIdx.x & 31) >= 16 ? half : 0;
  *sum = RL(s, 31);
  return s - own;
}

constexpr int SEVERAL = 1 << 16;
struct Pass {
  int expert;
  int row, rows, output;
  int half;
};

typedef long v4l __attribute__((vector_size(32)));
#define TILE_OF(pad, bytes, rows, stride) \
  __builtin_bit_cast(v8i, v4l{CONST64(((pad) ? 0x07500000ul : 0ul) | 0xffff000000000000ul), \
                              CONST64(0xffff7ffful | (0x7ffful | (unsigned long)(bytes) << 16) << 32), \
                              (long)(rows) | (long)CONST32(stride) << 32, 0l})
__device__ __forceinline__ v4i from_to(int first, const char *from, int to) {
  const unsigned long long a = (unsigned long long)from;
  return v4i{first, to, (int)a, (int)((unsigned)(a >> 32) | 2u << 30)};
}
#define TENSOR_BEHIND "s_wait_tensorcnt 10\n\ttensor_load_to_lds "
__device__ __forceinline__ void load_lines(v4i where, v8i tile, bool keep) {
  if (keep)
    asm volatile(TENSOR_BEHIND "%0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(tile) : "memory");
  else
    asm volatile(TENSOR_BEHIND "%0, %1 th:TH_LOAD_NT\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(tile) : "memory");
}
__device__ __forceinline__ void load_named_lines(v4i where, v8i tile, v4i rows0, v4i rows1) {
  asm volatile(TENSOR_BEHIND "%0, %1, %2, %3\n\tv_nop_e32\n\tv_nop_e32"
               : : "s"(where), "s"(tile), "s"(rows0), "s"(rows1) : "memory");
}
#define NAMED CONST32(0x80000001u)
#define UNDER_WAY(tensors, asyncs) \
  asm volatile("s_wait_tensorcnt %0\n\ts_wait_asynccnt %1" : : "i"(tensors), "i"(asyncs) : "memory");

extern "C" __global__ __launch_bounds__(WAVES * 32) void expert_up(
    unsigned long long a0, unsigned long long a1, unsigned long long a2, unsigned long long a3,
    unsigned long long a4, unsigned long long a5, unsigned long long a6) {
  const unsigned long long low[5] = {a0, a1, a2, a3, a4};
  const unsigned long long high[3] = {a4 >> 32 | a5 << 32, a5 >> 32 | a6 << 32, a6 >> 32};
#define ADDRESS(i) \
  (((i) & 1 ? low[(i) / 2] >> 32 : low[(i) / 2] & 0xffffffffull) | (high[(i) / 4] >> ((i) % 4 * 16) & 0xffff) << 32)
  const int *hist = (const int *)ADDRESS(0), *first_row = (const int *)ADDRESS(1);
  const int *route_of_row = (const int *)ADDRESS(5);
#ifdef GUESTS
  static_assert(PLACES == 65);
  unsigned long long room = 0;
  if (threadIdx.x == 0) room = *(const unsigned long long *)(hist - 2);
#endif
  __shared__ __align__(16) char weights[2 * WEIGHT_PIECE];
  __shared__ __align__(16) char inputs[3 * INPUT_PIECE];
  __shared__ __align__(16) char weight_scales[2 * WEIGHT_SCALES];
  __shared__ __align__(16) char input_scales[3 * INPUT_SCALES];
  __shared__ __align__(16) char turn_[WAVES * TURN];
  __shared__ __align__(16) unsigned short token[PASSES][TILE];
  __shared__ __align__(16) v4i list[PASSES];
  __shared__ __align__(16) unsigned long long base[8];
  const int w = RFL(threadIdx.x >> 5), g = blockIdx.x;

  const int chiplet = (g + FIRST_CHIPLET) & 7, side = chiplet >> 2, p = (g >> 3) * 4 + (chiplet & 3);
  {
    int rows_[PARTS], first[PARTS], tiles[PARTS], height[PARTS];
    const int l = LANE;
    UNROLL for (int h = 0; h < PARTS; h++) {
      const bool here = PLACES % 32 == 0 || l + h * 32 < PLACES;
      rows_[h] = here ? hist[l + h * 32] : 0;
      first[h] = here ? first_row[l + h * 32] : 0;
      tiles[h] = (int)((unsigned)(rows_[h] + TILE - 1) / TILE);
      const int blocks = (rows_[h] + 15) >> 4;
      height[h] = tiles[h] ? (int)((unsigned)(blocks + tiles[h] - 1) / (unsigned)max(tiles[h], 1)) : 0;
    }
    int at_height = TILE / 16 + 1, sum = 0, passed = 0, before_[PARTS] = {}, all = 0;
    UNROLL for (int h = 0; h < PARTS; h++) {
      int some;
      before(tiles[h] * 4, &some);
      all += some;
    }
    const int last_round = all >> 7, rest = all & 127;
    NOUNROLL for (int round = w; round < PASSES; round += WAVES) {
      const int turn = round & 1 ? 127 - p : p;
      const bool shared = round == last_round && rest <= 64;
      const int rank = round * 128 + (shared ? turn >> 1 : turn);
      bool end = false;
      NOUNROLL while (rank >= passed + sum) {
        passed += sum;
        if (--at_height == 0) { end = true; break; }
        sum = 0;
        UNROLL for (int h = 0; h < PARTS; h++) {
          int some;
          before_[h] = before(height[h] == at_height ? tiles[h] * 4 : 0, &some) + sum;
          sum += some;
        }
      }
      v4i pass = {-1, 0, 0, 0};
      if (!end) {
        const int x = rank - passed;
        unsigned in = 0;
        int part = 0, n_ = 0, y_ = 0, first_ = 0, rows = 0;
        UNROLL for (int h = 0; h < PARTS; h++) {
          const unsigned here = __builtin_amdgcn_ballot_w32(height[h] == at_height && before_[h] <= x);
          const bool it = here != 0;
          in = it ? here : in; part = it ? h : part;
          n_ = it ? tiles[h] : n_; y_ = it ? before_[h] : y_; first_ = it ? first[h] : first_; rows = it ? rows_[h] : rows;
        }
        const int e = 31 - __builtin_clz(in | 1), n = RL(n_, e), y = x - RL(y_, e);
        const int slice = (unsigned)y / n, tile = y - slice * n, q = at_height * 16;
        pass = v4i{(part * 32 + e) | (n > 1 && a6 >> 48 ? SEVERAL : 0), RL(first_, e) + tile * q,
                   min(q, RL(rows, e) - tile * q), (side * 4 + slice) * 512 + (shared ? 1 + (turn & 1) : 0)};
      }
      if (l == 0) *(volatile l4 *)&list[round] = pass;
      if (end) {
        if (l == 0) for (int z = round + WAVES; z < PASSES; z += WAVES) *(volatile l4 *)&list[z] = v4i{-1, 0, 0, 0};
        break;
      }
    }
  }
  __syncthreads();
  {
    const int l = LANE;
    NOUNROLL for (int n = w; n < PASSES; n += WAVES) {
      const v4i q = *(l4 *)&list[n];
      const int e = RFL(q[0]), row = RFL(q[1]), rows = RFL(q[2]);
      if (e < 0) break;
      UNROLL for (int j = 0; j < TILE / 32; j++)
        token[n][j * 32 + l] = (unsigned short)(route_of_row[row + min(j * 32 + l, rows - 1)] >> 3);
    }
  }
  enum { ACT, ACT_SCALE, X_SCALE, W_SCALE, W1, X, GUEST_W1, GUEST_W_SCALE };
  if (threadIdx.x == 0) {
    base[W1] = ADDRESS(3); base[X] = ADDRESS(2); base[ACT] = ADDRESS(7);
    base[ACT_SCALE] = ADDRESS(8); base[X_SCALE] = ADDRESS(6); base[W_SCALE] = ADDRESS(4);
#ifdef GUESTS
    base[GUEST_W1] = room + GUEST_UP - (64ull << 24); base[GUEST_W_SCALE] = room + GUEST_UP_SCALE - (64ull << 20);
#endif
  }
  __syncthreads();
  int bases = ((LDS int *)base)[LANE & 15];
  HIDE_V(bases)
#ifdef GUESTS
#define WEIGHTS_OF(e, name) ((e) == 64 ? BASE(GUEST_##name) : BASE(name))
#else
#define WEIGHTS_OF(e, name) BASE(name)
#endif
#define BASE(name) __builtin_bit_cast(const char *, v2i{RL(bases, 2 * (name)), RL(bases, 2 * (name) + 1)})
  const int at_weights = (int)(LDS char *)weights, at_inputs = (int)(LDS char *)inputs;
  const int at_weight_scales = (int)(LDS char *)weight_scales, at_input_scales = (int)(LDS char *)input_scales;

  const auto pass_of = [&](int n) __attribute__((always_inline)) {
    MEMORY
    const v4i q = n < PASSES ? *(l4 *)&list[n] : v4i{-1, 0, 0, 0};
    const int o = RFL(q[3]);
    return Pass{RFL(q[0]), RFL(q[1]), RFL(q[2]), o & ~3, o & 3};
  };
  const auto tokens_of = [=](int n) __attribute__((always_inline)) {
    const int l = LANE, block = (l & 2) && w < 2 ? w + WAVES : w;
    return *(l4 *)((LDS char *)token + min(n, PASSES - 1) * (TILE * 2) + (block * 16 + (l & 1) * 8) * 2);
  };
  const auto scales_of = [&](int n) __attribute__((always_inline)) {
    const int id = w > 2 ? token[min(n, PASSES - 1)][(w - 3) * 32 + LANE] : 0;
    return __builtin_bit_cast(v2i, *(LDS unsigned long long *)(base + X_SCALE) + (unsigned long long)id * 256);
  };
  const auto word = [=](v4i q, int lane) __attribute__((always_inline)) {
    v4i r;
    UNROLL for (int i = 0; i < 4; i++) r[i] = RL(q[i], lane);
    return r;
  };
  const auto send_weights = [=](const Pass &p, int step) __attribute__((always_inline)) {
    const int expert = p.expert, o = p.output, k = step >> 1, half = step & 1;
    const int e = expert & (SEVERAL - 1);
    const int line = o + w * 64;
    const int die = (line >> 11 ^ k ^ k >> 3 ^ (line >> 10 & 1) ^ e >> 2) & 1;
    const size_t from = (size_t)e << 24 | (line >> 8 & 7) << 21 | k << 17 | (line >> 6 & 3) << 15 | die << 14 | half << 13;
    const int slot = p.half ? k & 1 : w & 1;
    if (!p.half || (w & 1) == p.half - 1)
      load_lines(from_to(1, WEIGHTS_OF(e, W1) + from, at_weights + half * WEIGHT_PIECE + (w & 6 | slot) * 32 * ROOM), TILE_OF(1, 256, CONST32(32), 256), expert >= SEVERAL);
    if (w == 2) {
      if (!half) { DELAY }
      const char *scales = WEIGHTS_OF(e, W_SCALE) + ((size_t)e << 20) + (size_t)(o >> 5) * 8192 + k * 512 + half * 256;
      const int to = at_weight_scales + half * WEIGHT_SCALES;
      if (p.half) {
        const int i = p.half == 2 ? CONST32(0x30002) : CONST32(0x10000), four = CONST32(0x40004);
        load_named_lines(from_to(NAMED, scales, to + slot * (WEIGHT_SCALES / 2)), TILE_OF(0, 256, CONST32(8), 8192), v4i{i, i + four, i + 2 * four, i + 3 * four}, v4i{});
      } else {
        load_lines(from_to(1, scales, to), TILE_OF(0, 256, CONST32(16), 8192), true);
      }
    }
  };
  const auto send_inputs = [=](int rows, int piece, int at, v4i tokens, v2i scales) __attribute__((always_inline)) {
    const char *from = BASE(X) + piece * 256;
    int v = w;
    HIDE_S(v)
    const v8i tile = TILE_OF(1, 256, 0, 8192);
    const auto block = [&](int b, int lane) __attribute__((always_inline)) {
      int n = min(16, rows - b * 16);
      HIDE_S(n)
      v8i mine = tile;
      mine[4] = max(n, 1);
      load_named_lines(from_to(NAMED, from, at_inputs + at * INPUT_PIECE + b * 16 * ROOM), mine, word(tokens, lane), word(tokens, lane + 1));
    };
    block(v, 0);
    if (v < 2) block(v + WAVES, 2);
    if (v > 2)
      __builtin_amdgcn_global_load_async_to_lds_b64((g2 *)(__builtin_bit_cast(const char *, scales) + piece * 8),
                                                    (l2 *)(at_input_scales + at * INPUT_SCALES + ((v - 3) * 32 + LANE) * 8), 0, 0);
  };

  Pass now = pass_of(0), next = {-1, 0, 0, 0, 0};
  if (now.expert < 0) return;
  v4i tokens = tokens_of(0);
  v2i scales = scales_of(0);
  int sent_rows = now.rows;
  int ring = 0;
  send_inputs(sent_rows, 0, 0, tokens, scales);
  send_inputs(sent_rows, 1, 1, tokens, scales);
  send_weights(now, 0);
  send_weights(now, 1);
  if (now.half) { send_weights(now, 2); send_weights(now, 3); }
  send_inputs(sent_rows, 2, 2, tokens, scales);
#define LANDED_FIRST if (w < 2) { UNDER_WAY(3, 1) } else { UNDER_WAY(2, 1) }
#define LANDED_LATER if (w < 2) { UNDER_WAY(2, 1) } else { UNDER_WAY(1, 1) }
#define LANDED_HALF { \
      const int open = (w < 2 ? 2 : 1) + ((w & 1) == now.half - 1) + (w == 2); \
      if (open == 3) { UNDER_WAY(3, 1) } else if (open == 2) { UNDER_WAY(2, 1) } else { UNDER_WAY(1, 1) } }
  LANDED_FIRST SIGNAL WAIT

  int n = 0;
  if (!now.half) NOUNROLL for (;; n++) {
    constexpr bool HALF = false;
    PASS
    if (next.expert < 0) return;
    now = next;
    if (now.half) { n++; break; }
  }
  {
    constexpr bool HALF = true;
    HALF_PASS
  }
}
"""

_PASS = r"""    int v = w;
    HIDE_S(v)
    const int upper = (v >> 2) ^ (n & 1), blocks = (now.rows + 15) / 16, own = (blocks + 1 - upper) / 2;
    const int R = max(own, 2), first_block = upper ? (blocks + 1) / 2 : 0;
    v8f acc[5][8];
    UNROLL for (int a = 0; a < 5; a++) UNROLL for (int b = 0; b < 8; b++) acc[a][b] = v8f{};
    v16i A0, A1, A2, A3;
    v8i W0[4], W1[4];
    int ka0, ka1, ka2, ka3, kb0[2], kb1[2];
    int wl, sl, xl, ql;
    {
      int l = LANE;
      HIDE_V(l)
      const int row = first_block * 16 + (l & 15);
      wl = at_weights + ((v & 3) * 64 + (l >> 1 & 7)) * ROOM + (l & 1) * 128 + (l >> 4) * 16;
      sl = at_weight_scales + (v & 3) * (HALF ? 512 : 1024) + l * 4;
      xl = at_inputs + row * ROOM + (l >> 4) * 16;
      ql = at_input_scales + row * 8;
      HIDE_V(wl) HIDE_V(sl) HIDE_V(xl) HIDE_V(ql)
    }
#define ROWS(A, ka, block, part, x, last) { \
      const int b_ = last ? R - 1 : block, f_ = x + b_ * 16 * ROOM + (part) * 128; \
      UNROLL for (int q = 0; q < 4; q++) { const v4i r_ = *(l4 *)(f_ + q * 32); UNROLL for (int o = 0; o < 4; o++) A[q * 4 + o] = r_[o]; } \
      ka = *(LDS int *)(x##_scales + b_ * 16 * 8 + (part) * 4); }
#define WEIGHTS(W, kb, piece, outputs, third) { \
      UNROLL for (int b = 0; b < 4; b++) UNROLL for (int q = 0; q < 2; q++) { \
        const v4i r_ = *(l4 *)(wl + (piece) * WEIGHT_PIECE + ((outputs) * 32 + b * 8) * ROOM + (third) * 64 + q * 32); \
        UNROLL for (int o = 0; o < 4; o++) W[b][q * 4 + o] = r_[o]; } \
      UNROLL for (int j = 0; j < 2; j++) kb[j] = *(LDS int *)(sl + (piece) * WEIGHT_SCALES + (HALF ? (outputs) * (WEIGHT_SCALES / 2) + j * 256 : ((outputs) * 2 + j) * 256) + (third) * 128); }
#define NEXT_PASS { next = pass_of(n + 1); tokens = tokens_of(n + 1); scales = scales_of(n + 1); sent_rows = next.rows; more = next.expert >= 0; }
#define REFILL { \
      WAIT DELAY \
      if (HALF) { \
        if (k < STEPS - 4) { send_weights(now, k + 4); } \
        if (k < STEPS - 3) { send_inputs(sent_rows, k + 3, ring, tokens, scales); } \
      } else { \
        if (k == STEPS - 3) NEXT_PASS \
        if (k < STEPS - 2) { send_weights(now, k + 2); } else if (more) { \
          send_weights(next, k + 2 - STEPS); \
          if (next.half) { send_weights(next, k + 4 - STEPS); } } \
        if (more) send_inputs(sent_rows, (k + 3) & 31, ring, tokens, scales); } }
#define LANDED { if (HALF ? k > STEPS - 4 : !more) { UNDER_WAY(0, 0) } else if (HALF) { LANDED_HALF } else { LANDED_LATER } SIGNAL }
#define ALL_LANDED WAIT DELAY_READS
#define LEFT asm volatile("s_wait_dscnt 0x0" : : : "memory"); DELAY SIGNAL
    const auto third = [=](int x) __attribute__((always_inline)) { return x < 3 ? x : x < 6 ? x - 3 : x - 6; };
    int x0 = xl + ring * INPUT_PIECE, x0_scales = ql + ring * INPUT_SCALES, x1, x1_scales;
    if (HALF) {
      ROWS(A0, ka0, 0, 0, x0, 0)
    } else {
      ROWS(A3, ka3, 0, 0, x0, 1)
      ROWS(A0, ka0, 0, 0, x0, 0)
      ROWS(A1, ka1, 1, 0, x0, 0)
      ROWS(A2, ka2, 2, 0, x0, 0)
    }
    WEIGHTS(W0, kb0, 0, 0, 0)
    bool more = true;
    NOUNROLL for (int k = 0; k < STEPS; k++) {
      const int place = k & 1, other = 1 - place, near = third(ring + 1);
      x1 = xl + near * INPUT_PIECE; x1_scales = ql + near * INPUT_SCALES;
      STEP
      ring = near; x0 = x1; x0_scales = x1_scales;
    }

    {
      int l = LANE, v = w;
      HIDE_V(l) HIDE_S(v)
      const int m = l & 15, hk = l >> 4, turn = (int)(LDS char *)turn_ + v * TURN;
      const int from = (l & 3) | (l & 4) << 1 | (l & 8) >> 1;
      int put_at = turn + hk * 8 * 136 + m * 8, get_at = turn + hk * 8 * 136 + from * 8;
      HIDE_V(put_at) HIDE_V(get_at)
      NOUNROLL for (int a = 0; a < R; a++) {
        if (a < own) {
          v8f T[8];
#define TAKE(slot) UNROLL for (int b = 0; b < 8; b++) T[b] = acc[slot][b];
          switch (a && a == R - 1 ? 4 : a) {
            case 0: TAKE(0) break;
            case 1: TAKE(1) break;
            case 2: TAKE(2) break;
            case 3: TAKE(3) break;
            default: TAKE(4)
          }
          if (HALF) UNROLL for (int b = 4; b < 8; b++) T[b] = v8f{};
          const int row = (first_block + a) * 16, left = now.rows - row - hk * 8, outputs = now.output + (v & 3) * 128 + (HALF && now.half == 2 ? 64 : 0);
          FENCE
          const v4i to = *(l4 *)base;
          GLOBAL char *y = (GLOBAL char *)__builtin_bit_cast(unsigned long long, v2i{to[0], to[1]}) + (size_t)(now.row + row + hk * 8) * 4096 + outputs + (m & 7) * 16 + (m >> 3) * 8;
          GLOBAL char *ys = (GLOBAL char *)__builtin_bit_cast(unsigned long long, v2i{to[2], to[3]}) + (size_t)(now.row + row + hk * 8) * 128 + outputs / 32;
          HIDE_V(y) HIDE_V(ys)
          const bool whole = now.rows - row >= 16;
          float z[8][8];
          v4i put[4];
          UNROLL for (int j = 0; j < 4; j++) {
            FENCE
            unsigned h[8];
            UNROLL for (int r = 0; r < 8; r++) {
              UNROLL for (int b = 2 * j; b < 2 * j + 2; b++) { const float x = fmaxf(T[b][r], 0.f); z[r][b] = x * x; }
              h[r] = __float_as_uint(fmaxf(z[r][2 * j], z[r][2 * j + 1]));
            }
            UNROLL for (int r = 0; r < 4; r++) put[j][r] = (int)(h[2 * r] >> 16 | (h[2 * r + 1] & 0xffff0000u));
          }
          const int largest = turn + hk * 1024 + m * 16;
          UNROLL for (int j = 0; j < 4; j++) *(l4 *)(largest + j * 256) = put[j];
          const int e0 = l & 7, pair = (l >> 3) * 2, factors = turn + 2176;
          UNROLL for (int s = pair; s < pair + 2; s++) {
            const v4i p0 = __builtin_bit_cast(v4i, __builtin_amdgcn_ds_load_tr16_b128_v8i16((LDS v8s *)(turn + s * 256 + e0 * 16)));
            const v4i p1 = __builtin_bit_cast(v4i, __builtin_amdgcn_ds_load_tr16_b128_v8i16((LDS v8s *)(turn + s * 256 + 128 + e0 * 16)));
            u16x2 q[4];
            UNROLL for (int i = 0; i < 4; i++) {
              const int x0 = p0[i], x1 = p1[i];
              q[i] = __builtin_elementwise_max(__builtin_bit_cast(u16x2, x0), __builtin_bit_cast(u16x2, x1));
            }
            const u16x2 top = __builtin_elementwise_max(__builtin_elementwise_max(q[0], q[1]), __builtin_elementwise_max(q[2], q[3]));
            const unsigned e = ((unsigned)max(top.x, top.y) << 16) + 0x200000u;
            const int scale = e >= 0x7f800000u ? 254 : max((int)(e >> 23) - 8, 0);
            *(LDS unsigned *)(factors + s * 32 + e0 * 4) = (unsigned)(254 - max(scale, 1)) << 23;
            *(LDS unsigned char *)(factors + 256 + (s >> 2) * 32 + e0 * 4 + (s & 3)) = scale;
          }
          UNROLL for (int j = 0; j < 4; j++) {
            FENCE
            const v4i f0 = *(l4 *)(factors + hk * 128 + j * 32), f1 = *(l4 *)(factors + hk * 128 + j * 32 + 16);
            UNROLL for (int r = 0; r < 8; r++) {
              const float f = __int_as_float(r < 4 ? f0[r] : f1[r - 4]);
              z[r][2 * j] *= f;
              z[r][2 * j + 1] *= f;
            }
          }
          const v4i scale0 = *(l4 *)(factors + 256 + hk * 32), scale1 = *(l4 *)(factors + 256 + hk * 32 + 16);
          FENCE
          UNROLL for (int r = 0; r < 8; r++) {
            v8f line;
            UNROLL for (int b = 0; b < 8; b++) line[b] = z[r][b];
            *(l2 *)(put_at + r * 136) = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(line, 1.f);
          }
          MEMORY
          v2i u[8];
          UNROLL for (int r = 0; r < 8; r++) u[r] = __builtin_amdgcn_ds_load_tr8_b64_v2i32((l2 *)(get_at + r * 136));
#define SCALE(r) ((r) < 4 ? scale0[(r) & 3] : scale1[(r) & 3])
          if (HALF) {
            UNROLL for (int r = 0; r < 8; r++) if ((m & 7) < 4 && r < left) *(g2 *)(y + r * 4096) = u[r];
            UNROLL for (int r = 0; r < 8; r++) if (m == 0 && r < left) *(GLOBAL unsigned short *)(ys + r * 128) = (unsigned short)SCALE(r);
          } else if (whole) UNROLL for (int r = 0; r < 8; r++) *(g2 *)(y + r * 4096) = u[r];
          else UNROLL for (int r = 0; r < 8; r++) if (r < left) *(g2 *)(y + r * 4096) = u[r];
          if (m == 0 && !HALF) {
            if (whole) UNROLL for (int r = 0; r < 8; r++) *(GLOBAL unsigned *)(ys + r * 128) = SCALE(r);
            else UNROLL for (int r = 0; r < 8; r++) if (r < left) *(GLOBAL unsigned *)(ys + r * 128) = SCALE(r);
          }
          MEMORY
        }
      }
    }
"""
_SOURCE = _SOURCE.replace("    HALF_PASS\n", _PASS.replace("      STEP\n", _half_step())).replace("    PASS\n", _PASS.replace("      STEP\n", _step()))

_FLAGS = [
    "-std=c++20",
    f"-DPASSES={_PASSES}",
    "-mllvm",
    "-amdgpu-kernarg-preload-count=16",
    "-mllvm",
    "-amdgpu-expert-scheduling-mode",
    "-mllvm",
    "-unswitch-threshold=0",
]


def serves(num_tokens: int, top_k: int, weight: torch.Tensor) -> bool:
    from vllm.platforms.rocm import on_gfx1250

    return (
        MIN_ROWS <= num_tokens <= max_rows(weight.shape[0])
        and top_k == TOP_K
        and weight.shape[1:] == (HIDDEN // 2, INTERMEDIATE)
        and weight.stride() == (INTERMEDIATE * HIDDEN // 2, 1, HIDDEN // 2)
        and on_gfx1250()
    )


@functools.cache
def _function(device: int, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = build_hip(_SOURCE, [*_FLAGS, *defines, *placement_flags(_SOURCE)])
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, b"expert_up")
    _check(rc, "kernel expert_up")
    return fn


def _launch(at: list[int], device: int, keep: bool, defines: tuple[str, ...] = ()) -> None:
    args = struct.pack(
        "<9I10H", *(a & 0xFFFFFFFF for a in at), *(a >> 32 for a in at), keep
    )
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    fn = _function(device, defines)
    stream = torch.cuda.current_stream(device).cuda_stream
    rc = _hip().hipModuleLaunchKernel(
        *(fn, _GROUPS, 1, 1, _THREADS, 1, 1, 0, stream, None),
        ctypes.addressof(extra),
    )
    _check(rc, "expert up launch")


def up(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    hist: torch.Tensor,
    first_row: torch.Tensor,
    route_of_row: torch.Tensor,
    defines: tuple[str, ...] = (),
    guest: tuple[str, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, routes = x.shape[0], route_of_row.shape[0]
    held = weight.shape[0]
    places = held + bool(guest)
    assert not guest or (held == LOCAL_EXPERTS and hist.shape == (places,))
    if tokens > (most := max_rows(places)):
        raise ValueError(f"expert up kernel: {tokens} tokens, at most {most}")
    assert x.shape[1] == HIDDEN and x.is_contiguous() and x_scale.is_contiguous()
    assert x_scale.shape == (tokens, HIDDEN // 32) and routes == tokens * TOP_K
    assert weight.shape == (held, HIDDEN // 2, INTERMEDIATE)
    assert weight.stride() == (INTERMEDIATE * HIDDEN // 2, 1, HIDDEN // 2)
    assert weight_scale.numel() == held * INTERMEDIATE * HIDDEN // 32
    assert hist.dtype == first_row.dtype == route_of_row.dtype == torch.int32
    logger.info_once("Expert up kernel with a fixed schedule serves prefill steps.")
    act = torch.empty(
        routes, INTERMEDIATE, dtype=torch.float8_e4m3fn, device=x.device
    )
    act_scale = torch.empty(
        routes, INTERMEDIATE // 32, dtype=torch.uint8, device=x.device
    )
    tensors = (
        *(hist, first_row, x, weight, weight_scale, route_of_row, x_scale),
        *(act, act_scale),
    )
    if places != LOCAL_EXPERTS:
        defines = (*defines, f"-DPLACES={places}", *guest)
    _launch([t.data_ptr() for t in tensors], x.device.index, tokens >= KEEP_ROWS, defines)
    return act, act_scale
