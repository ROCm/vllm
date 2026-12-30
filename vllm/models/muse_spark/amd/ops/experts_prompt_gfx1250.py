# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Up and down matrices of the experts for prompt steps: act = silu(gate) * up, MXFP4 rows and
weights, one row a route. Same operands and layouts as AITER's GEMM."""

import ctypes
import functools
import struct

import torch

from vllm.model_executor.layers.fused_moe.rocm_moe_down_gfx1250 import _check, _hip
from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.model_executor.layers.rocm_placement_gfx1250 import PLACEMENT
from vllm.models.ergo.amd.ops.boundary_gfx1250 import compile_hip
from vllm.triton_utils.prepared_launch import current_raw_stream

from .near_weights_gfx1250 import NEAR_WEIGHTS

INPUTS, EXPERTS, TOP_K = 4096, 64, 8
_GROUPS = 256
_THREADS = 256
_TILE_ROWS = 160
_SLICES = 2 * INPUTS // 512
_PASSES = 32
MAX_ROWS = (_PASSES * _GROUPS // _SLICES - EXPERTS) * _TILE_ROWS // TOP_K


def max_rows(copies: int) -> int:
    return MAX_ROWS - copies * _TILE_ROWS // TOP_K


def _step(R: int, C: int) -> str:
    fence = "FENCE\n"
    out = []
    for part in range(4):
        odd, half = divmod(part, 2)
        for block in range(R):

            def products(pair):
                text = ""
                for b in (2 * pair, 2 * pair + 1):
                    acc = f"acc[{block}][{b}]"
                    text += f"{acc} = MM(A{part}{block}, W{part}[{b}], {acc}, ka{part}{block}, {b & 1}, kb{part}[{pair}]);\n"
                return text + fence

            out.append(products(0))
            if (half, block) == (0, 0):
                out.append(f"REFILL({odd})\n" + fence)
            if (half, block) == ((1, 0) if R > 3 else (0, R - 1)):
                out.append(f"LANDED({odd})\n" + fence)
            if (half, block) == (1, R - 2):
                out.append("ALL_LANDED\n" + fence)
            then, ahead = divmod(part * R + block + 2, R)
            out.append(f"ROWS(A{then}{ahead}, ka{then}{ahead}, {ahead}, {then % 4})\n" + fence)
            if block == R - 2:
                then = part + 1
                out.append(f"WEIGHTS(W{then}, kb{then}, {1 - half})\n" + fence)
                if half == 0:
                    out.append("NEXT_WEIGHTS\n")
            if (part, block) == ((3, R - 3) if R > 2 else (2, 1)):
                out.append("FAR_STEP\n")
            if (part, block) == (2, R - 1):
                out.append("NEAR_STEP\n")
            if C == 4:
                out.append(products(1))
        if half == 1:
            out.append("LEFT\nplace = third(place + 1);\n" + fence)
    out.append("A00 = A40; A01 = A41; ka00 = ka40; ka01 = ka41;\n")
    out.append("UNROLL for (int b = 0; b < C; b++) W0[b] = W4[b];\nUNROLL for (int b = 0; b < C / 2; b++) kb0[b] = kb4[b];\n")
    names = [f"{p}{b}" for p in range(5) for b in range(R) if (p, b) > (0, 1) and (p < 4 or b < 2)]
    head = f"v16i {', '.join('A' + n for n in names)};\nint {', '.join('ka' + n for n in names)};\n"
    head += "v8i W1[C], W2[C], W3[C], W4[C];\nint kb1[C / 2], kb2[C / 2], kb3[C / 2], kb4[C / 2];\n"
    return head + "".join(out)


def _loop() -> str:
    text = "".join(
        f"if constexpr (R == {R} && C == {C}) {{\n{_step(R, C)}}}\n"
        for R in (2, 3, 5)
        for C in (2, 4)
    )
    return "NOUNROLL for (int k = 0; k < STEPS; k++) {\n" + text + "}\n"


_SOURCE = r"""
#include <hip/hip_runtime.h>
#define CODE_WAVES 8
CODE_FETCH_TEXT
typedef int v2i __attribute__((vector_size(8)));
typedef int v4i __attribute__((vector_size(16)));
typedef int v8i __attribute__((vector_size(32)));
typedef int v16i __attribute__((vector_size(64)));
typedef float v16f __attribute__((vector_size(64)));
typedef __bf16 b2 __attribute__((vector_size(4)));
typedef __bf16 vb8 __attribute__((vector_size(16)));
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
PLACEMENT_TEXT
NEAR_WEIGHTS_TEXT
#ifndef DELAY
#define DELAY
#define DELAY_READS
#endif

#ifndef DOWN
#define DOWN 0
#endif
#ifndef COPIES
#define COPIES 0
#endif
constexpr int EXPERTS = 64, TILE = 160, WAVES = 8, STEPS = 8;
constexpr int PER_LANE = (EXPERTS + COPIES + 31) / 32;
constexpr int SLICES = DOWN ? 4 : 8;
constexpr int EXPERT = DOWN ? 23 : 24;
constexpr int WEIGHT_SCALES = 4096;
constexpr int WAVE_WEIGHTS = 8192 + 16;
constexpr int ROOM = 256 + 16;
constexpr int INPUT_SCALES = TILE * 16;
constexpr size_t SCALES_HALF = (size_t)MOST_ROUTES * 64;
constexpr int TURN = 1024;
constexpr int KB = 1024, FAR = 12 * WAVE_WEIGHTS + 64, LAST = 256 * KB + 2 * 64 * ROOM;
constexpr int AT_WEIGHT_SCALES = LAST, AT_TOKENS = AT_WEIGHT_SCALES + 3 * WEIGHT_SCALES, AT_TURN = AT_TOKENS + PASSES * TILE * 2;
constexpr int AT_INPUT_SCALES = FAR + 96 * ROOM, AT_LIST = AT_INPUT_SCALES + 2 * INPUT_SCALES, AT_BASE = AT_LIST + PASSES * 16;
constexpr int AT_LINES = FAR + 128 * KB + 96 * ROOM, AT_LINE_SCALES = AT_LINES + 32 * 128;
static_assert(AT_LINE_SCALES + TILE * 8 <= 256 * KB && AT_TURN + WAVES * TURN <= 320 * KB && AT_BASE + 6 * 16 <= 128 * KB);
__device__ __forceinline__ int place_of_weights(int piece, int wave) { return (wave & 1) * 128 * KB + (piece * 4 + (wave >> 1)) * WAVE_WEIGHTS; }
__device__ __forceinline__ int place_of_rows(int piece, int row) {
  return row < 64 ? 256 * KB + piece * 64 * ROOM + row * ROOM : FAR + piece * 128 * KB + (row - 64) * ROOM;
}

#define MM(A, W, S, ka, half, kb) __builtin_amdgcn_wmma_scale_f32_32x16x128_f4(A, W, 0, S, 0, 0, ka, half, 0, kb, 0, 0)
__device__ __forceinline__ unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
template <int N> __device__ __forceinline__ unsigned neighbour(unsigned v) { return (unsigned)__builtin_amdgcn_update_dpp((int)v, (int)v, 0x160 + N, 15, 15, true); }
__device__ __forceinline__ u16x2 magnitude(int x) { return __builtin_bit_cast(u16x2, x & 0x7fff7fff); }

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
#define TENSOR_BEHIND "s_wait_tensorcnt 10\n\ttensor_load_to_lds "
__device__ __forceinline__ void load_lines(v4i where, v8i tile) {
  asm volatile(TENSOR_BEHIND "%0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(tile) : "memory");
}
__device__ __forceinline__ void load_named_lines(v4i where, v8i tile, v4i rows0, v4i rows1) {
  asm volatile(TENSOR_BEHIND "%0, %1, %2, %3\n\tv_nop_e32\n\tv_nop_e32"
               : : "s"(where), "s"(tile), "s"(rows0), "s"(rows1) : "memory");
}
#define NAMED CONST32(0x80000001u)
#define UNDER_WAY(tensors, asyncs) \
  asm volatile("s_wait_tensorcnt %0\n\ts_wait_asynccnt %1" : : "i"(tensors), "i"(asyncs) : "memory");

extern "C" __global__ __launch_bounds__(WAVES * 32) void expert_matrix(
    unsigned long long a0, unsigned long long a1, unsigned long long a2, unsigned long long a3,
    unsigned long long a4, unsigned long long a5, unsigned long long a6) {
  PREFETCH_CODE(code_end);
  const unsigned long long low[5] = {a0, a1, a2, a3, a4};
  const unsigned long long high[3] = {a4 >> 32 | a5 << 32, a5 >> 32 | a6 << 32, a6 >> 32};
#define ADDRESS(i) \
  (((i) & 1 ? low[(i) / 2] >> 32 : low[(i) / 2] & 0xffffffffull) | (high[(i) / 4] >> ((i) % 4 * 16) & 0xffff) << 32)
  const int *hist = (const int *)ADDRESS(0), *first_row = (const int *)ADDRESS(1);
  const int *route_of_row = (const int *)ADDRESS(5);
  __shared__ __align__(16) char memory[320 * KB];
  asm volatile("" : : "s"((int)(LDS char *)memory) : "memory");
  LDS unsigned short (*const token)[TILE] = (LDS unsigned short (*)[TILE])AT_TOKENS;
  LDS unsigned long long *const base = (LDS unsigned long long *)AT_BASE;
  const int w = RFL(threadIdx.x >> 5), g = blockIdx.x;

  const int side = near_side(g), p = (g >> 3) * 4 + (by_chiplet(g) & 3);
  {
    int rows_[PER_LANE], first[PER_LANE], tiles[PER_LANE], height[PER_LANE];
    const int l = LANE;
    UNROLL for (int h = 0; h < PER_LANE; h++) {
      const bool is = COPIES % 32 == 0 || h * 32 + l < EXPERTS + COPIES;
      rows_[h] = is ? hist[l + h * 32] : 0;
      first[h] = is ? first_row[l + h * 32] : 0;
      tiles[h] = (int)((unsigned)(rows_[h] + TILE - 1) / TILE);
      const int blocks = (rows_[h] + 15) >> 4;
      height[h] = tiles[h] ? (int)((unsigned)(blocks + tiles[h] - 1) / (unsigned)max(tiles[h], 1)) : 0;
    }
#if COPIES
    int at_height = TILE / 16 + 1, sum = 0, passed = 0, p_[PER_LANE] = {}, all_ = 0;
    UNROLL for (int h = 0; h < PER_LANE; h++) {
      int one;
      before(tiles[h] * SLICES, &one);
      all_ += one;
    }
    const int last_round = all_ >> 7, rest = all_ & 127;
#else
    int at_height = TILE / 16 + 1, sum = 0, passed = 0, p0 = 0, p1 = 0, all0, all1;
    before(tiles[0] * SLICES, &all0);
    before(tiles[1] * SLICES, &all1);
    const int last_round = (all0 + all1) >> 7, rest = (all0 + all1) & 127;
#endif
    NOUNROLL for (int round = w; round < PASSES; round += WAVES) {
      const int turn = round & 1 ? 127 - p : p;
      const bool shared = DOWN && round == last_round && rest <= 64;
      const int rank = round * 128 + (shared ? turn >> 1 : turn);
      bool end = false;
      NOUNROLL while (rank >= passed + sum) {
        passed += sum;
        if (--at_height == 0) { end = true; break; }
#if COPIES
        sum = 0;
        UNROLL for (int h = 0; h < PER_LANE; h++) {
          int one;
          p_[h] = before(height[h] == at_height ? tiles[h] * SLICES : 0, &one) + sum;
          sum += one;
        }
#else
        int s0, s1;
        p0 = before(height[0] == at_height ? tiles[0] * SLICES : 0, &s0);
        p1 = before(height[1] == at_height ? tiles[1] * SLICES : 0, &s1) + s0;
        sum = s0 + s1;
#endif
      }
      v4i pass = {-1, 0, 0, 0};
      if (!end) {
        const int x = rank - passed;
#if COPIES
        int which = 0, e = 0;
        UNROLL for (int h = 0; h < PER_LANE; h++) {
          const unsigned in = __builtin_amdgcn_ballot_w32(height[h] == at_height && p_[h] <= x);
          which = in ? h : which, e = in ? 31 - __builtin_clz(in | 1u) : e;
        }
        int of[4];
        UNROLL for (int h = 0; h < PER_LANE; h++) {
          const int v[4] = {RL(tiles[h], e), RL(p_[h], e), RL(first[h], e), RL(rows_[h], e)};
          UNROLL for (int i = 0; i < 4; i++) of[i] = h == 0 || which == h ? v[i] : of[i];
        }
        const int n = of[0], y = x - of[1], slice = (unsigned)y / n, tile = y - slice * n, q = at_height * 16;
        pass = v4i{which * 32 + e, of[2] + tile * q, min(q, of[3] - tile * q), (side * SLICES + slice) * 512 + (shared ? 1 + (turn & 1) : 0)};
      }
#else
        const unsigned in0 = __builtin_amdgcn_ballot_w32(height[0] == at_height && p0 <= x);
        const unsigned in1 = __builtin_amdgcn_ballot_w32(height[1] == at_height && p1 <= x);
        const int upper = in1 != 0, e = 31 - __builtin_clz(in1 ? in1 : in0);
        const int n = RL(upper ? tiles[1] : tiles[0], e), y = x - RL(upper ? p1 : p0, e);
        const int slice = (unsigned)y / n, tile = y - slice * n, q = at_height * 16;
        pass = v4i{upper * 32 + e, RL(upper ? first[1] : first[0], e) + tile * q,
                   min(q, RL(upper ? rows_[1] : rows_[0], e) - tile * q), (side * SLICES + slice) * 512 + (shared ? 1 + (turn & 1) : 0)};
      }
#endif
      if (l == 0) *(volatile l4 *)(AT_LIST + round * 16) = pass;
      if (end) {
        if (l == 0) for (int z = round + WAVES; z < PASSES; z += WAVES) *(volatile l4 *)(AT_LIST + z * 16) = v4i{-1, 0, 0, 0};
        break;
      }
    }
  }
  __syncthreads();
  if (!DOWN) {
    const int l = LANE;
    NOUNROLL for (int n = w; n < PASSES; n += WAVES) {
      const v4i q = *(l4 *)(AT_LIST + n * 16);
      const int e = RFL(q[0]), row = RFL(q[1]), rows = RFL(q[2]);
      if (e < 0) break;
      UNROLL for (int j = 0; j < TILE / 32; j++)
        token[n][j * 32 + l] = (unsigned short)(route_of_row[row + min(j * 32 + l, rows - 1)] >> 3);
    }
  }
  enum { ACT, ACT_SCALE, X_SCALE, W_SCALE, W1, X };
  if (threadIdx.x == 0) {
    base[2 * W1] = ADDRESS(3); base[2 * X] = ADDRESS(2); base[2 * ACT] = ADDRESS(7);
    base[2 * ACT_SCALE] = ADDRESS(8); base[2 * X_SCALE] = ADDRESS(6); base[2 * W_SCALE] = ADDRESS(4);
  }
  __syncthreads();
  v4i tokens;
#define BASE(name) __builtin_bit_cast(const char *, v2i{RL(tokens[0], 16 + (name)), RL(tokens[1], 16 + (name))})

  const auto pass_of = [&](int n) __attribute__((always_inline)) {
    MEMORY
    const v4i q = n < PASSES ? *(l4 *)(AT_LIST + n * 16) : v4i{-1, 0, 0, 0};
    const int o = RFL(q[3]);
    return Pass{RFL(q[0]), RFL(q[1]), RFL(q[2]), o & ~3, o & 3};
  };
  const auto tokens_of = [=](int n) __attribute__((always_inline)) {
    const int l = LANE, block = (l & 2) && w < 2 ? w + WAVES : w;
    return *(l4 *)(l < 16 ? AT_TOKENS + min(n, PASSES - 1) * (TILE * 2) + (block * 16 + (l & 1) * 8) * 2 : AT_BASE + min(l - 16, 5) * 16);
  };
  const auto scales_of = [&](int n, const Pass &p) __attribute__((always_inline)) {
    const int at = (w - 3) * 32 + LANE, id = w < 3 ? 0 : DOWN ? p.row + max(min(at, p.rows - 1), 0) : token[min(n, PASSES - 1)][at];
    return __builtin_bit_cast(v2i, *(LDS unsigned long long *)(AT_BASE + X_SCALE * 16) + (unsigned long long)id * (DOWN ? 64 : 128));
  };
  const auto word = [=](v4i q, int lane) __attribute__((always_inline)) {
    v4i r;
    UNROLL for (int i = 0; i < 4; i++) r[i] = RL(q[i], lane);
    return r;
  };
  size_t weights_from = 0, later_weights = 0, weight_scales_from = 0;
  size_t rows_from = 0, more_rows_from = 0;
  int weights_to = place_of_weights(0, w), weight_scales_to = AT_WEIGHT_SCALES, rows_to = place_of_rows(0, w * 16);
  int strips = 2, rows_here = 1, more_rows = 1;
  v4i names[4] = {};
  v2i scales;
  const int weights_end = place_of_weights(3, w), both_places = place_of_rows(0, w * 16) + place_of_rows(1, w * 16);
  const auto start_pass = [&](const Pass &p) __attribute__((always_inline)) {
    constexpr size_t TOP = (size_t)1 << 63;
    const int output = p.output + (p.half == 2 ? 256 : 0), first = output + w * (p.half ? 32 : 64);
    const size_t weights = (size_t)BASE(W1) | TOP, rows = (size_t)BASE(X) | TOP;
    weights_from = weights + near_block(p.expert, first / 16, 0, EXPERT - 15);
    later_weights = weights + near_block(p.expert, first / 16, 1, EXPERT - 15);
    weight_scales_from = ((size_t)BASE(W_SCALE) | TOP) + ((size_t)p.expert << (EXPERT - 4)) + (size_t)output * 128;
    strips = p.half ? 1 : 2;
    int n = min(16, p.rows - w * 16), m = min(16, p.rows - (w + WAVES) * 16);
    HIDE_S(n) HIDE_S(m)
    rows_here = max(n, 1), more_rows = max(m, 1);
    if constexpr (DOWN) {
      rows_from = rows + ((size_t)p.row + (n > 0 ? w * 16 : 0)) * 2048;
      more_rows_from = rows + ((size_t)p.row + (m > 0 ? (w + WAVES) * 16 : 0)) * 2048;
    } else {
      rows_from = rows;
      UNROLL for (int i = 0; i < 4; i++) names[i] = word(tokens, i);
    }
  };
  const auto from_to = [](int first, size_t from, int to) __attribute__((always_inline)) { return v4i{first, to, (int)from, (int)(from >> 32)}; };
  const auto send_weights = [&]() __attribute__((always_inline)) {
    load_lines(from_to(1, weights_from, weights_to), TILE_OF(0, 2048, strips, 65536));
    load_lines(from_to(1, weights_from + 32768, weights_to + 4096 + 16), TILE_OF(0, 2048, strips, 65536));
    if (w == 2) load_lines(from_to(1, weight_scales_from, weight_scales_to), TILE_OF(0, 256, strips * 8, 4096));
    weights_from += 2048, weight_scales_from += 256;
    weights_to += 4 * WAVE_WEIGHTS, weight_scales_to += WEIGHT_SCALES;
    weights_to = weights_to >= weights_end ? weights_to - 12 * WAVE_WEIGHTS : weights_to;
    weight_scales_to = weight_scales_to >= AT_WEIGHT_SCALES + 3 * WEIGHT_SCALES ? AT_WEIGHT_SCALES : weight_scales_to;
  };
  const auto send_inputs = [&](int step, int at) __attribute__((always_inline)) {
    int v = w;
    HIDE_S(v)
    v8i tile = TILE_OF(1, 256, 0, 2048);
    tile[4] = rows_here;
    if constexpr (DOWN) load_lines(from_to(1, rows_from, rows_to), tile);
    else load_named_lines(from_to(NAMED, rows_from, rows_to), tile, names[0], names[1]);
    if (v < 2) {
      v8i second = TILE_OF(1, 256, 0, 2048);
      second[4] = more_rows;
      const int to = place_of_rows(0, WAVES * 16) + v * 16 * ROOM + at * 128 * KB;
      if constexpr (DOWN) load_lines(from_to(1, more_rows_from, to), second);
      else load_named_lines(from_to(NAMED, rows_from, to), second, names[2], names[3]);
    } else if (v > 2)
      __builtin_amdgcn_global_load_async_to_lds_b128((GLOBAL v4i *)(__builtin_bit_cast(const char *, scales) + (DOWN ? (step >> 2) * SCALES_HALF + (step & 3) * 16 : step * 16)),
                                                     (l4 *)(AT_INPUT_SCALES + at * INPUT_SCALES + ((v - 3) * 32 + LANE) * 16), 0, 0);
    rows_from += 256;
    if constexpr (DOWN) more_rows_from += 256;
    rows_to = both_places - rows_to;
  };
  const auto third = [=](int x) __attribute__((always_inline)) { return x < 3 ? x : x < 6 ? x - 3 : x - 6; };

  const auto through = [&]() __attribute__((always_inline)) {
    if constexpr (DOWN) {
      asm volatile("s_wait_storecnt 0x0" : : : "memory");
      __builtin_amdgcn_s_barrier();
      if (threadIdx.x == 0) __hip_atomic_fetch_add((unsigned long long *)*(LDS unsigned long long *)(AT_BASE + ACT_SCALE * 16), 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  };
  Pass now = pass_of(0), next = {-1, 0, 0, 0, 0};
  if (now.expert < 0) { through(); return; }
  tokens = tokens_of(0);
  scales = scales_of(0, now);
  int ring = 0;
  start_pass(now);
  send_inputs(0, 0);
  send_weights();
  send_weights();
  send_weights();
  send_inputs(1, 1);
  if (w == 2) { UNDER_WAY(7, 1) } else if (w < 2) { UNDER_WAY(6, 1) } else { UNDER_WAY(5, 1) }
#define LANDED_EVEN if (w < 3) { UNDER_WAY(4, 1) } else { UNDER_WAY(3, 1) }
#define LANDED_ODD if (w == 2) { UNDER_WAY(3, 0) } else { UNDER_WAY(2, 0) }
  SIGNAL WAIT

  int n = 0;
  const auto work = [&]<int R, int C>() __attribute__((always_inline)) {
    int v = w;
    HIDE_S(v)
    v16f acc[R][C];
    UNROLL for (int a = 0; a < R; a++) UNROLL for (int b = 0; b < C; b++) acc[a][b] = v16f{};
    v16i A00 = {}, A01 = {};
    v8i W0[C] = {};
    int ka00 = 0, ka01 = 0, kb0[C / 2] = {};
    int weights_at, factors_at, near_, far_, ql;
    {
      int l = LANE;
      HIDE_V(l)
      weights_at = place_of_weights(0, v) + ring * 4 * WAVE_WEIGHTS + (DOWN ? l * 16 : (l >> 4) * 256 + (l & 7) * 32 + (l >> 3 & 1) * (4096 + 16));
      factors_at = AT_WEIGHT_SCALES + v * C * 128 + ring * WEIGHT_SCALES + (DOWN ? l : (l >> 3 & 1) * 16 + (l & 7) * 2 + (l >> 4)) * 4;
      near_ = place_of_rows(0, 0) + (l & 15) * ROOM + (l >> 4) * 16;
      far_ = place_of_rows(0, 64) + (l & 15) * ROOM + (l >> 4) * 16;
      ql = AT_INPUT_SCALES + l * 16;
      HIDE_V(weights_at) HIDE_V(factors_at) HIDE_V(near_) HIDE_V(far_) HIDE_V(ql)
    }
#define NEXT_WEIGHTS { const int on_ = place == 2 ? -2 : 1; weights_at += on_ * 4 * WAVE_WEIGHTS; factors_at += on_ * WEIGHT_SCALES; HIDE_V(weights_at) HIDE_V(factors_at) }
#define NEXT_STEP(x, further) { x += k & 1 ? -(further) : (further); HIDE_V(x) }
#define NEAR_STEP NEXT_STEP(near_, place_of_rows(1, 0) - place_of_rows(0, 0))
#define FAR_STEP NEXT_STEP(far_, place_of_rows(1, 64) - place_of_rows(0, 64)) NEXT_STEP(ql, INPUT_SCALES)
#define ROWS(A, ka, block, quarter) { \
      const int f_ = ((block) < 2 ? near_ : far_) + (block) % 2 * 32 * ROOM + ((block) == 4 ? 64 * ROOM : 0) + (quarter) * 64; \
      UNROLL for (int q = 0; q < 4; q++) { const v4i r_ = *(l4 *)(f_ + (q >> 1) * 16 * ROOM + (q & 1) * 32); UNROLL for (int o = 0; o < 4; o++) A[q * 4 + o] = r_[o]; } \
      ka = *(LDS int *)(ql + (block) * 512 + (quarter) * 4); }
#define WEIGHTS(W, kb, half) { \
      UNROLL for (int b = 0; b < C; b++) UNROLL for (int q = 0; q < 2; q++) { \
        const v4i r_ = *(l4 *)(weights_at + (b >> 1) * 2048 + (b & 1) * (DOWN ? 4096 + 16 : 16) + (half) * 1024 + q * 512); \
        UNROLL for (int o = 0; o < 4; o++) W[b][q * 4 + o] = r_[o]; } \
      UNROLL for (int j = 0; j < C / 2; j++) kb[j] = *(LDS int *)(factors_at + j * 256 + (half) * 128); }
#define NEXT_PASS { next = pass_of(n + 1); tokens = tokens_of(n + 1); scales = scales_of(n + 1, next); more = next.expert >= 0; start_pass(next); }
#define REFILL(odd) if (odd || k) { \
      WAIT DELAY \
      if (!odd && k == STEPS - 1) NEXT_PASS \
      if (!odd && k == 3) weights_from = later_weights; \
      if (more) { send_weights(); if (!odd) send_inputs((k + 1) & (STEPS - 1), (k + 1) & 1); } }
#ifdef FAULT_LANDED
#define LANDED(odd) SIGNAL
#else
#define LANDED(odd) if (!more) { UNDER_WAY(0, 0) } else if (odd) { LANDED_ODD } else { LANDED_EVEN } SIGNAL
#endif
#define ALL_LANDED WAIT DELAY_READS
#define LEFT DELAY SIGNAL
    bool more = true;
    int place = ring;
    ROWS(A00, ka00, 0, 0)
    ROWS(A01, ka01, 1, 0)
    WEIGHTS(W0, kb0, 0)
    LOOP
    ring = place;

    if constexpr (DOWN && C == 4) {
      int lane = LANE;
      HIDE_V(lane)
      const int own = weights_to, pair = own - (v & 1) * 128 * KB;
      WAIT DELAY
      if (next.expert >= 0) send_inputs(1, 1);
      const auto store_lines = [&](int block) __attribute__((always_inline)) {
        int l = lane;
        HIDE_V(l)
        const int row = block * 32 + (v & 1) * 16, of_two = l >> 4;
        const int from = pair + (l >> 3 & 1) * 128 * KB + (block & 1) * 4096 + ((v & 1) * 16 + of_two) * 128 + (l & 7) * 16;
        v4i line[8];
        UNROLL for (int q = 0; q < 8; q++) line[q] = *(l4 *)(from + q * 256);
        int offset = (now.row + row + of_two) * 8192 + (now.output + (v >> 1) * 128) * 2 + (l & 15) * 16;
        HIDE_V(offset)
        GLOBAL char *y = (GLOBAL char *)(BASE(ACT) + offset);
        if (now.rows - row >= 16) {
          UNROLL for (int q = 0; q < 8; q++) *(GLOBAL v4i *)(y + q * 2 * 8192) = line[q];
        } else UNROLL for (int q = 0; q < 8; q++) if (row + q * 2 + of_two < now.rows) *(GLOBAL v4i *)(y + q * 2 * 8192) = line[q];
        MEMORY
      };
      const auto put_down = [&](int block, int s, const v4i *half) __attribute__((always_inline)) {
        int l = lane;
        HIDE_V(l)
        const int at = own + (block & 1) * 4096 + s * 2048 + ((l >> 4) * 8 + (l & 7)) * 128 + (l >> 3 & 1) * 16;
        UNROLL for (int b = 0; b < C; b++) *(l4 *)(at + b * 32) = half[b];
        MEMORY
      };
      UNROLL for (int block = 0; block < R; block++) {
        int l = lane;
        HIDE_V(l)
        v4i put[2][C];
        UNROLL for (int s = 0; s < 2; s++) {
          FENCE
          const int turned = AT_TOKENS + v * 2048 + l * 16;
          UNROLL for (int b = 0; b < C; b++) UNROLL for (int r = 0; r < 4; r++) put[s][b][r] = (int)pack(acc[block][b][s * 8 + 2 * r], acc[block][b][s * 8 + 2 * r + 1]);
          UNROLL for (int b = 0; b < C; b++) *(l4 *)(turned + b * 512) = put[s][b];
          MEMORY
          UNROLL for (int b = 0; b < C; b++) put[s][b] = __builtin_bit_cast(v4i, __builtin_amdgcn_ds_load_tr16_b128_v8i16((LDS v8s *)(turned + b * 512)));
          MEMORY
          if (!block) put_down(block, s, put[s]);
        }
        if (block) { WAIT DELAY }
        UNROLL for (int s = 0; s < 2; s++) if (block) put_down(block, s, put[s]);
        if (block) store_lines(block - 1);
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
        DELAY SIGNAL
      }
      WAIT DELAY
      store_lines(R - 1);
      if (next.expert >= 0) {
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
        SIGNAL WAIT DELAY
        int nothing = 0;
        HIDE_V(nothing)
        if (LANE < 6) {
          __hip_atomic_fetch_or((LDS int *)own, nothing, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
          __hip_atomic_fetch_or((LDS int *)(own + 8192 - 4), nothing, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
        send_weights();
      }
    } else if constexpr (DOWN) {
      int lane = LANE;
      HIDE_V(lane)
      const v2i to = *(l2 *)(AT_BASE + ACT * 16);
      constexpr int LINE = C * 32, ROWS_ = 512 / LINE;
      WAIT DELAY
      if (next.expert >= 0) {
        send_weights();
        send_inputs(1, 1);
      }
      UNROLL for (int block = 0; block < R; block++) UNROLL for (int s = 0; s < 2; s++) {
        FENCE
        const int row = block * 32 + s * 16;
        int l = lane;
        HIDE_V(l)
        const int turned = AT_TOKENS + v * 2048 + l * 16;
        v4i put[C], line[C];
        UNROLL for (int b = 0; b < C; b++) UNROLL for (int r = 0; r < 4; r++) put[b][r] = (int)pack(acc[block][b][s * 8 + 2 * r], acc[block][b][s * 8 + 2 * r + 1]);
        UNROLL for (int b = 0; b < C; b++) *(l4 *)(turned + b * 512) = put[b];
        MEMORY
        UNROLL for (int b = 0; b < C; b++) put[b] = __builtin_bit_cast(v4i, __builtin_amdgcn_ds_load_tr16_b128_v8i16((LDS v8s *)(turned + b * 512)));
        MEMORY
        const int in_order = AT_TOKENS + v * 2048 + ((l >> 4) * 8 + (l & 7)) * LINE + (l >> 3 & 1) * 16;
        UNROLL for (int b = 0; b < C; b++) *(l4 *)(in_order + b * 32) = put[b];
        MEMORY
        UNROLL for (int q = 0; q < C; q++) line[q] = *(l4 *)(turned + q * 512);
        const int of_row = l / (LINE / 16);
        GLOBAL char *y = (GLOBAL char *)__builtin_bit_cast(unsigned long long, to) + (size_t)(now.row + row + of_row) * 8192 + (now.output + (now.half == 2 ? 256 : 0) + v * C * 16) * 2 + l % (LINE / 16) * 16;
        if (now.rows - row >= 16) {
          UNROLL for (int q = 0; q < C; q++) *(GLOBAL v4i *)(y + q * ROWS_ * 8192) = line[q];
        } else UNROLL for (int q = 0; q < C; q++) if (row + q * ROWS_ + of_row < now.rows) *(GLOBAL v4i *)(y + q * ROWS_ * 8192) = line[q];
        MEMORY
      }
    } else if constexpr (C == 4) {
    {
      int lane = LANE;
      HIDE_V(lane)
      const v2i to = *(l2 *)(AT_BASE + ACT * 16), to_scale = *(l2 *)(AT_BASE + ACT_SCALE * 16);
      UNROLL for (int block = 0; block < R; block++) {
        FENCE
        const auto &T = acc[block];
        int l = lane;
        HIDE_V(l)
        const int e = l & 7, side = l >> 3 & 1, first = (l >> 4) * 8 + e;
        UNROLL for (int s = 0; s < 2; s++) {
          FENCE
          v4i put[2];
          UNROLL for (int p = 0; p < 2; p++) {
            float z[8];
            UNROLL for (int r = 0; r < 8; r++) {
              const float gate = T[2 * p][s * 8 + r], up = T[2 * p + 1][s * 8 + r];
              z[r] = gate * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(gate * -1.44269504089f)) * up;
            }
            UNROLL for (int r = 0; r < 4; r++) put[p][r] = (int)pack(z[2 * r], z[2 * r + 1]);
          }
          const int put_at = AT_TURN + v * TURN + l * 16, get_at = AT_TURN + v * TURN + side * 512 + (l >> 4) * 256 + e * 16;
          *(l4 *)put_at = put[0];
          *(l4 *)(put_at + 512) = put[1];
          MEMORY
          const v4i p0 = __builtin_bit_cast(v4i, __builtin_amdgcn_ds_load_tr16_b128_v8i16((LDS v8s *)get_at));
          const v4i p1 = __builtin_bit_cast(v4i, __builtin_amdgcn_ds_load_tr16_b128_v8i16((LDS v8s *)(get_at + 128)));
          u16x2 m = magnitude(p0[0]);
          UNROLL for (int i = 1; i < 4; i++) m = __builtin_elementwise_max(m, magnitude(p0[i]));
          UNROLL for (int i = 0; i < 4; i++) m = __builtin_elementwise_max(m, magnitude(p1[i]));
          unsigned top = max((unsigned)m.x, (unsigned)m.y);
          top = (max(top, neighbour<8>(top)) << 16) + 0x200000u;
          const int scale = top >= 0x7f800000u ? 254 : max((int)(top >> 23) - 2, 0);
          const float by = __uint_as_float((unsigned)max(scale, 1) << 23);
          const v2i codes = {(int)__builtin_amdgcn_cvt_scalef32_pk8_fp4_bf16(__builtin_bit_cast(vb8, p0), by), (int)__builtin_amdgcn_cvt_scalef32_pk8_fp4_bf16(__builtin_bit_cast(vb8, p1), by)};
          if (s == 0) {
            WAIT DELAY
            if (block == 0 && next.expert >= 0) {
              send_weights();
              send_inputs(1, 1);
            }
          }
          *(l2 *)(AT_LINES + (s * 16 + first) * 128 + v * 16 + side * 8) = codes;
          *(LDS char *)(AT_LINE_SCALES + (block * 32 + s * 16 + first) * 8 + v) = (char)scale;
          MEMORY
        }
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
        SIGNAL WAIT DELAY_READS
        const v4i line = *(l4 *)(AT_LINES + v * 512 + l * 16);
        const int row = block * 32, own = v * 4 + (l >> 3);
        GLOBAL char *y = (GLOBAL char *)__builtin_bit_cast(unsigned long long, to) + (size_t)(now.row + row + own) * 2048 + now.output / 4 + (l & 7) * 16;
        if (now.rows - row >= 32) *(GLOBAL v4i *)y = line;
        else if (row + own < now.rows) *(GLOBAL v4i *)y = line;
        MEMORY
        SIGNAL
      }
      {
        const int l = lane, row = v * 20 + l;
        const v2i line = *(l2 *)(AT_LINE_SCALES + min(row, TILE - 1) * 8);
        if (l < 20 && row < now.rows) *(GLOBAL v2i *)((GLOBAL char *)__builtin_bit_cast(unsigned long long, to_scale) + (now.output >> 12) * SCALES_HALF + (size_t)(now.row + row) * 64 + (now.output / 64 & 63)) = line;
        MEMORY
      }
      WAIT
    }
    }
  };
  NOUNROLL for (;; n++) {
    const int blocks = (now.rows + 31) / 32;
    if constexpr (DOWN) if (now.half) {
      if (blocks > 3) work.template operator()<5, 2>();
      else if (blocks > 2) work.template operator()<3, 2>();
      else work.template operator()<2, 2>();
    }
    if (!DOWN || !now.half) {
      if (blocks > 3) work.template operator()<5, 4>();
      else if (blocks > 2) work.template operator()<3, 4>();
      else work.template operator()<2, 4>();
    }
    if (next.expert < 0) break;
    now = next;
  }
  through();
}
CODE_END
""".replace("    LOOP\n", _loop()).replace("CODE_FETCH_TEXT\n", CODE_FETCH).replace("PLACEMENT_TEXT\nNEAR_WEIGHTS_TEXT\n", PLACEMENT + NEAR_WEIGHTS)

_FLAGS = (
    "-std=c++20",
    f"-DPASSES={_PASSES}",
    f"-DMOST_ROUTES={MAX_ROWS * TOP_K}",
    "-mllvm",
    "-amdgpu-expert-scheduling-mode",
    "-mllvm",
    "-unswitch-threshold=0",
    "-mllvm",
    "-greedy-regclass-priority-trumps-globalness=1",
)
_NEAR = {False: (), True: ("-DNEAR=1",)}


def _copies(copies: int) -> tuple[str, ...]:
    return (f"-DCOPIES={copies}",) if copies else ()


@functools.cache
def _function(device: int, flags: tuple[str, ...] = ()) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, flags=(*_FLAGS, *flags))
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, b"expert_matrix")
    _check(rc, "kernel expert_matrix")
    return fn


def ring(copies: int, device: int) -> None:
    """Builds both kernels for experts with a second place, outside any step."""
    for down_ in ((), ("-DDOWN=1",)):
        _function(device, (*_NEAR[True], *_copies(copies), *down_))


@functools.cache
def _ended(device: torch.device) -> list:
    return [torch.zeros(1, dtype=torch.int64, device=device), 0]


def ended(device: torch.device) -> tuple[torch.Tensor, int]:
    assert not torch.cuda.is_current_stream_capturing()
    word, number = _ended(device)
    return word, number


def _launch(tensors: tuple[torch.Tensor, ...], flags: tuple[str, ...]) -> None:
    at, device = [t.data_ptr() for t in tensors], tensors[0].device.index
    args = struct.pack("<9I9H2x", *(a & 0xFFFFFFFF for a in at), *(a >> 32 for a in at))
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    grid = (_GROUPS, 1, 1, _THREADS, 1, 1, 0, current_raw_stream(device), None)
    rc = _hip().hipModuleLaunchKernel(
        _function(device, flags), *grid, ctypes.addressof(extra)
    )
    _check(rc, "expert launch")


def _check_operands(x, x_scale, weight, weight_scale, outputs, *tables) -> None:
    assert x.shape[1] == INPUTS // 2 and x.is_contiguous()
    if x_scale is not None:
        assert x_scale.shape == (x.shape[0], INPUTS // 32) and x_scale.is_contiguous()
    assert weight.numel() == EXPERTS * outputs * INPUTS // 2
    assert weight_scale.numel() == EXPERTS * outputs * INPUTS // 32
    assert all(t.dtype == torch.int32 for t in tables)


def up(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    count: torch.Tensor,
    first_row: torch.Tensor,
    gather: torch.Tensor,
    near: bool = False,
    copies: int = 0,
    flags: tuple[str, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, routes = x.shape[0], gather.shape[0]
    if tokens > max_rows(copies):
        raise ValueError(f"expert up kernel: {tokens} tokens, at most {max_rows(copies)}")
    assert near or not copies
    flags = (*_copies(copies), *flags)
    assert routes == tokens * TOP_K
    _check_operands(x, x_scale, weight, weight_scale, 2 * INPUTS, count, first_row, gather)
    act = torch.empty((routes, INPUTS // 2), dtype=torch.uint8, device=x.device)
    size = (2, MAX_ROWS * TOP_K, INPUTS // 64)
    scale = torch.empty(size, dtype=torch.uint8, device=x.device)
    _launch((count, first_row, x, weight, weight_scale, gather, x_scale, act, scale), (*_NEAR[near], *flags))
    return act, scale


def down(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    count: torch.Tensor,
    first_row: torch.Tensor,
    near: bool = False,
    copies: int = 0,
    flags: tuple[str, ...] = (),
) -> torch.Tensor:
    routes = act.shape[0]
    if routes > max_rows(copies) * TOP_K:
        raise ValueError(f"expert down kernel: {routes} routes")
    flags = (*_copies(copies), *flags)
    assert act_scale.shape == (2, MAX_ROWS * TOP_K, INPUTS // 64)
    _check_operands(act, None, weight, weight_scale, INPUTS, count, first_row)
    out = torch.empty((routes, INPUTS), dtype=torch.bfloat16, device=act.device)
    word = _ended(act.device)
    tables = (count, first_row, act, weight, weight_scale, count, act_scale, out, word[0])
    _launch(tables, (*_NEAR[near], *flags, "-DDOWN=1"))
    word[1] += _GROUPS
    return out
