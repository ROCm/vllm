# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Up projection of the experts for prefill steps: act = relu(W1[e] x[token])^2 with MXFP4 weights
and MXFP8 rows, one MXFP8 row a route. Same operands and layouts as AITER's GEMM."""

import ctypes
import functools
import hashlib
import os
import re
import struct
import subprocess
import tempfile

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.rocm_placement_gfx1250 import placement_flags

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
MAX_ROWS = (_PASSES * _GROUPS // _SLICES - LOCAL_EXPERTS) * _TILE_ROWS // TOP_K


def _step() -> str:
    registers = [0, 1, 2, 1, 3]
    fence = "FENCE\n"
    out = []
    for phase in range(4):
        half = phase >> 1
        out.append(f"PLACES({phase})\n")
        for part in range(2):
            now, then = part, 1 - part
            n = (phase * 2 + part + 1) % 8

            def products(slot, pair):
                a = registers[slot]
                text = ""
                for i in (0, 1):
                    acc = f"acc[{slot}][{4 * half + 2 * pair + i}]"
                    text += f"{acc} = MM(A{a}, W{now}[{2 * pair + i}], {acc}, ka{a}, {i}, kb{now}[{pair}]);\n"
                return text + fence

            def inputs(slot):
                last = int(slot == 4)
                row = 0 if last else slot
                a = registers[slot]
                return f"ROWS(A{a}, ka{a}, {row}, {part}, x0, {last})\n" + fence

            next_inputs = f"ROWS(A0, ka0, 0, {n & 1}, x{part}, 0)\n" + fence
            next_weights = f"WEIGHTS(W{then}, kb{then}, {n >> 2}, {n & 3})\n" + fence
            out.append(products(0, 0) + inputs(1) + products(0, 1) + inputs(4))
            out.append(f"{'LANDED' if part else 'REFILL'}({phase})\n" + fence)
            out.append("if (R > 2) {\n" + products(1, 0) + inputs(2) + products(1, 1) + "}\n")
            if part == 1:
                out.append(f"ALL_LANDED({phase})\n" + fence)
            out.append("if (R > 3) {\n" + products(2, 0) + inputs(3) + products(2, 1) + "}\n")
            out.append(next_inputs + next_weights)
            out.append("if (R > 4) {\n" + products(3, 0) + products(3, 1) + "}\n")
            out.append(products(4, 0) + products(4, 1))
            if part == 1:
                out.append(f"LEFT({phase})\n" + fence)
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
#ifndef NEAR
#define NEAR 0
#endif
#ifndef FIRST_CHIPLET
#define FIRST_CHIPLET 7
#endif
#ifndef DELAY
#define DELAY
#define DELAY_READS
#endif

constexpr int EXPERTS = 64, TILE = 160, WAVES = 8, STEPS = 16;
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

struct Pass {
  int expert, row, rows, output;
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
__device__ __forceinline__ void load_lines(v4i where, v8i tile) {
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
    int rows_[2], first[2], tiles[2], height[2];
    const int l = LANE;
    UNROLL for (int h = 0; h < 2; h++) {
      rows_[h] = hist[l + h * 32];
      first[h] = first_row[l + h * 32];
      tiles[h] = (int)((unsigned)(rows_[h] + TILE - 1) / TILE);
      const int blocks = (rows_[h] + 15) >> 4;
      height[h] = tiles[h] ? (int)((unsigned)(blocks + tiles[h] - 1) / (unsigned)max(tiles[h], 1)) : 0;
    }
    int at_height = TILE / 16 + 1, sum = 0, passed = 0, p0 = 0, p1 = 0, all0, all1;
    before(tiles[0] * 4, &all0);
    before(tiles[1] * 4, &all1);
    const int last_round = (all0 + all1) >> 7, rest = (all0 + all1) & 127;
    NOUNROLL for (int round = w; round < PASSES; round += WAVES) {
      const int turn = round & 1 ? 127 - p : p;
      const bool shared = round == last_round && rest <= 64;
      const int rank = round * 128 + (shared ? turn >> 1 : turn);
      bool end = false;
      NOUNROLL while (rank >= passed + sum) {
        passed += sum;
        if (--at_height == 0) { end = true; break; }
        int s0, s1;
        p0 = before(height[0] == at_height ? tiles[0] * 4 : 0, &s0);
        p1 = before(height[1] == at_height ? tiles[1] * 4 : 0, &s1) + s0;
        sum = s0 + s1;
      }
      v4i pass = {-1, 0, 0, 0};
      if (!end) {
        const int x = rank - passed;
        const unsigned in0 = __builtin_amdgcn_ballot_w32(height[0] == at_height && p0 <= x);
        const unsigned in1 = __builtin_amdgcn_ballot_w32(height[1] == at_height && p1 <= x);
        const int upper = in1 != 0, e = 31 - __builtin_clz(in1 ? in1 : in0);
        const int n = RL(upper ? tiles[1] : tiles[0], e), y = x - RL(upper ? p1 : p0, e);
        const int slice = (unsigned)y / n, tile = y - slice * n, q = at_height * 16;
        pass = v4i{upper * 32 + e, RL(upper ? first[1] : first[0], e) + tile * q,
                   min(q, RL(upper ? rows_[1] : rows_[0], e) - tile * q), (side * 4 + slice) * 512 + (shared ? 1 + (turn & 1) : 0)};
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
  enum { ACT, ACT_SCALE, X_SCALE, W_SCALE, W1, X };
  if (threadIdx.x == 0) {
    base[W1] = ADDRESS(3); base[X] = ADDRESS(2); base[ACT] = ADDRESS(7);
    base[ACT_SCALE] = ADDRESS(8); base[X_SCALE] = ADDRESS(6); base[W_SCALE] = ADDRESS(4);
  }
  __syncthreads();
  int bases = ((LDS int *)base)[LANE & 15];
  HIDE_V(bases)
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
  const auto send_weights = [=](int e, int o, int k, int half, int at) __attribute__((always_inline)) {
    const int line = o + (w >> 1) * 128 + half * 64 + (w & 1) * 32;
#if NEAR
    const int die = (line >> 11 ^ k ^ k >> 3 ^ (line >> 10 & 1) ^ e >> 2) & 1;
    const size_t from = (size_t)e << 24 | (line >> 8 & 7) << 21 | k << 17 | (line >> 6 & 3) << 15 | die << 14 | (line & 63) << 8;
    const int stride = 256;
#else
    const size_t from = ((size_t)e << 24) + line * 4096 + k * 256;
    const int stride = 4096;
#endif
    load_lines(from_to(1, BASE(W1) + from, at_weights + at * WEIGHT_PIECE + w * 32 * ROOM), TILE_OF(1, 256, CONST32(32), stride));
    if (w == 2) {
      const int i = half ? CONST32(0x30002) : CONST32(0x10000), four = CONST32(0x40004);
      load_named_lines(from_to(NAMED, BASE(W_SCALE) + ((size_t)e << 20) + (size_t)(o >> 5) * 8192 + k * 512, at_weight_scales + at * WEIGHT_SCALES),
                       TILE_OF(0, 512, CONST32(8), 8192), v4i{i, i + four, i + 2 * four, i + 3 * four}, v4i{});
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
#define FIRST_WEIGHTS(p) send_weights(p.expert, p.output, 0, p.half == 2, 0);
#define SECOND_WEIGHTS(p) send_weights(p.expert, p.output, p.half ? 1 : 0, p.half != 1, 1);
  FIRST_WEIGHTS(now)
  SECOND_WEIGHTS(now)
  send_inputs(sent_rows, 2, 2, tokens, scales);
#define LANDED_FIRST if (w < 3) { UNDER_WAY(3, 1) } else { UNDER_WAY(2, 1) }
#define LANDED_LATER if (w < 2) { UNDER_WAY(2, 1) } else { UNDER_WAY(1, 1) }
  LANDED_FIRST SIGNAL WAIT

  NOUNROLL for (int n = 0;; n++) {
    int v = w;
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
      wl = at_weights + ((v & 3) * 64 + (l & 15)) * ROOM + (l >> 4) * 16;
      sl = at_weight_scales + (v & 3) * 1024 + l * 4;
      xl = at_inputs + row * ROOM + (l >> 4) * 16;
      ql = at_input_scales + row * 8;
      HIDE_V(wl) HIDE_V(sl) HIDE_V(xl) HIDE_V(ql)
    }
#define ROWS(A, ka, block, part, x, last) { \
      const int b_ = last ? R - 1 : block, f_ = x + b_ * 16 * ROOM + (part) * 128; \
      UNROLL for (int q = 0; q < 4; q++) { const v4i r_ = *(l4 *)(f_ + q * 32); UNROLL for (int o = 0; o < 4; o++) A[q * 4 + o] = r_[o]; } \
      ka = *(LDS int *)(x##_scales + b_ * 16 * 8 + (part) * 4); }
#define WEIGHTS(W, kb, half, quarter) { \
      UNROLL for (int b = 0; b < 4; b++) UNROLL for (int q = 0; q < 2; q++) { \
        const v4i r_ = *(l4 *)(wl + (half) * WEIGHT_PIECE + b * 16 * ROOM + (quarter) * 64 + q * 32); \
        UNROLL for (int o = 0; o < 4; o++) W[b][q * 4 + o] = r_[o]; } \
      UNROLL for (int j = 0; j < 2; j++) kb[j] = *(LDS int *)(sl + (half) * WEIGHT_SCALES + j * 512 + (quarter) * 128); }
#define NEXT_PASS { next = pass_of(n + 1); tokens = tokens_of(n + 1); scales = scales_of(n + 1); sent_rows = next.rows; more = next.expert >= 0; }
#define REFILL(phase) if ((phase || k) && (phase != 1 || half)) { \
      WAIT DELAY \
      if (phase == 2) { \
        if (half && k == last) NEXT_PASS \
        if (k < last) { send_weights(now.expert, now.output, half ? 2 * k + 2 : k + 1, half == 2, 0); } else if (more) { FIRST_WEIGHTS(next) } } \
      if (phase == 0) { send_weights(now.expert, now.output, half ? 2 * k + 1 : k, half != 1, 1); } \
      if (more && (phase != 2 || half)) send_inputs(sent_rows, (half ? 4 * k + phase + 2 : phase ? 2 * k + 3 : 2 * k + 2) & 31, third(ring + (half ? phase + 2 : phase ? 0 : 2)), tokens, scales); }
#define LANDED(phase) if (phase != 2 || half) { if (!more) { UNDER_WAY(0, 0) } else if (phase == 0 || phase == 2) { LANDED_FIRST } else { LANDED_LATER } SIGNAL }
#define ALL_LANDED(phase) if (phase != 2 || half) { WAIT DELAY_READS }
#define LEFT(phase) if (phase || half) { DELAY SIGNAL }
#define PLACES(phase) { x0 = x1; x0_scales = x1_scales; \
      const int r_ = third(ring + (half ? phase + 1 : phase == 0 || phase == 2 ? 1 : phase == 1 ? 0 : 2)); \
      x1 = xl + r_ * INPUT_PIECE; x1_scales = ql + r_ * INPUT_SCALES; }
    const auto third = [=](int x) __attribute__((always_inline)) { return x < 3 ? x : x < 6 ? x - 3 : x - 6; };
    const int half = now.half, last = half ? STEPS / 2 - 1 : STEPS - 1;
    int x0 = xl + ring * INPUT_PIECE, x0_scales = ql + ring * INPUT_SCALES, x1 = x0, x1_scales = x0_scales;
    ROWS(A0, ka0, 0, 0, x0, 0)
    WEIGHTS(W0, kb0, 0, 0)
    bool more = true;
    NOUNROLL for (int k = 0; k <= last; k++) {
      if (!half && k == last) NEXT_PASS
      STEP
      ring = third(ring + (half ? 1 : 2));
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
          if (half) UNROLL for (int b = 0; b < 4; b++) { T[b] += T[b + 4]; T[b + 4] = v8f{}; }
          const int row = (first_block + a) * 16, left = now.rows - row - hk * 8, outputs = now.output + (v & 3) * 128 + (half == 2 ? 64 : 0);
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
          if (half) {
            UNROLL for (int r = 0; r < 8; r++) if ((m & 7) < 4 && r < left) *(g2 *)(y + r * 4096) = u[r];
            UNROLL for (int r = 0; r < 8; r++) if (m == 0 && r < left) *(GLOBAL unsigned short *)(ys + r * 128) = (unsigned short)SCALE(r);
          } else if (whole) UNROLL for (int r = 0; r < 8; r++) *(g2 *)(y + r * 4096) = u[r];
          else UNROLL for (int r = 0; r < 8; r++) if (r < left) *(g2 *)(y + r * 4096) = u[r];
          if (m == 0 && !half) {
            if (whole) UNROLL for (int r = 0; r < 8; r++) *(GLOBAL unsigned *)(ys + r * 128) = SCALE(r);
            else UNROLL for (int r = 0; r < 8; r++) if (r < left) *(GLOBAL unsigned *)(ys + r * 128) = SCALE(r);
          }
          MEMORY
        }
        if (a == 0) {
          WAIT DELAY
          if (next.expert >= 0) {
            SECOND_WEIGHTS(next)
            send_inputs(sent_rows, 2, ring == 0 ? 2 : ring - 1, tokens, scales);
          }
        }
      }
    }
    if (next.expert < 0) break;
    now = next;
  }
}
""".replace("      STEP\n", _step())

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

    shape = (LOCAL_EXPERTS, HIDDEN // 2, INTERMEDIATE)
    return (
        MIN_ROWS <= num_tokens <= MAX_ROWS
        and top_k == TOP_K
        and weight.shape == shape
        and weight.stride() == (INTERMEDIATE * HIDDEN // 2, 1, HIDDEN // 2)
        and on_gfx1250()
    )


@functools.cache
def _code_object(defines: tuple[str, ...]) -> bytes:
    flags = [*_FLAGS, *defines, *placement_flags(_SOURCE)]
    flags += ["-Rpass-analysis=kernel-resource-usage"]
    key = hashlib.sha256((_SOURCE + repr(flags)).encode()).hexdigest()[:16]
    root = os.path.join(tempfile.gettempdir(), f"vllm_moe_up_{os.getuid()}")
    path = os.path.join(root, f"{key}.co")
    if not os.path.exists(path):
        os.makedirs(root, mode=0o700, exist_ok=True)
        base = os.path.join(root, f"{key}.{os.getpid()}")
        with open(base + ".hip", "w") as f:
            f.write(_SOURCE)
        cmd = ["hipcc", "--genco", "--offload-arch=gfx1250", "-O3", "-w", *flags]
        cmd += [base + ".hip", "-o", base + ".co"]
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"hipcc failed:\n{run.stderr[-4000:]}")
        spills = [int(n) for n in re.findall(r"VGPRs Spill: (\d+)", run.stderr)]
        if not spills or max(spills):
            raise RuntimeError(f"Expert up kernel {key}: spilled registers {spills}")
        os.replace(base + ".co", path)
    with open(path, "rb") as f:
        return f.read()


@functools.cache
def _function(device: int, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = _code_object(defines)
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, b"expert_up")
    _check(rc, "kernel expert_up")
    return fn


def _launch(at: list[int], device: int, defines: tuple[str, ...] = ()) -> None:
    args = struct.pack("<9I9H2x", *(a & 0xFFFFFFFF for a in at), *(a >> 32 for a in at))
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
    near: bool = False,
    defines: tuple[str, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, routes = x.shape[0], route_of_row.shape[0]
    if tokens > MAX_ROWS:
        raise ValueError(f"expert up kernel: {tokens} tokens, at most {MAX_ROWS}")
    assert x.shape[1] == HIDDEN and x.is_contiguous() and x_scale.is_contiguous()
    assert x_scale.shape == (tokens, HIDDEN // 32) and routes == tokens * TOP_K
    assert weight.shape == (LOCAL_EXPERTS, HIDDEN // 2, INTERMEDIATE)
    assert weight.stride() == (INTERMEDIATE * HIDDEN // 2, 1, HIDDEN // 2)
    assert weight_scale.numel() == LOCAL_EXPERTS * INTERMEDIATE * HIDDEN // 32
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
    if near:
        defines = (*defines, "-DNEAR=1")
    _launch([t.data_ptr() for t in tensors], x.device.index, defines)
    return act, act_scale
