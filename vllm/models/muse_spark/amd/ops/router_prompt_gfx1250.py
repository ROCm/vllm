# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Router for a rank's own rows of a prompt step: x @ (p0 + p1 + p2).T in FP32, three BF16 planes
that sum exactly to the FP32 weight."""

import ctypes
import functools
import os
import struct

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.model_executor.layers.rocm_placement_gfx1250 import PLACEMENT
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.triton_utils.prepared_launch import current_raw_stream

EXPERTS, INPUTS = 256, 8192

_SOURCE = (
    r"""
#include <hip/hip_runtime.h>
#define CODE_WAVES 4
"""
    + CODE_FETCH
    + PLACEMENT
    + r"""
typedef int v4i __attribute__((vector_size(16)));
typedef int v8i __attribute__((vector_size(32)));
typedef __bf16 b16 __attribute__((vector_size(32)));
typedef float f8 __attribute__((vector_size(32)));
typedef float f4 __attribute__((vector_size(16)));
#define LDS __attribute__((address_space(3)))
typedef LDS v4i l4;
#define RFL __builtin_amdgcn_readfirstlane
#define UNROLL _Pragma("unroll")
#define NOUNROLL _Pragma("nounroll")
#define MEMORY asm volatile("" : : : "memory");
#define FENCE __builtin_amdgcn_sched_barrier(0);
#define SIGNAL __builtin_amdgcn_s_barrier_signal(-1);
#define WAIT __builtin_amdgcn_s_barrier_wait(-1);
#define HIDE_S(x) asm volatile("" : "+s"(x));
#define HIDE_V(x) asm volatile("" : "+v"(x));
#ifndef DELAY
#define DELAY
#endif
constexpr int ROWS = 32 * RB, COLS = 32 * CB, UNITS = 3 * STEPS, PITCH = 256 + 16;
constexpr int X_HELD = 2, W_HELD = 5;
constexpr int X_STEP = ROWS * PITCH, W_STEP = COLS * PITCH, W_AT = X_HELD * X_STEP;
constexpr int LINE = COLS * 4 + 16;
static_assert(W_AT + W_HELD * W_STEP <= 320 * 1024 && ROWS * LINE <= 320 * 1024);

template <int I> struct constant { static constexpr int value = I; constexpr operator int() const { return I; } };
template <int N, int I = 0, class F> __device__ __forceinline__ void every(const F &f) { if constexpr (I < N) { f(constant<I>{}); every<N, I + 1>(f); } }

__device__ __forceinline__ void lds_to_stores(int at) {
  asm volatile("s_wait_alu depctr_va_vdst(0)\n\ts_mov_b32 exec_lo, 0x3f\n\tds_or_b32 %0, %1\n\ts_wait_alu depctr_vm_vsrc(0)\n\ts_mov_b32 exec_lo, -1\n\ts_wait_dscnt 0x0" : : "v"(at), "v"(0) : "memory");
}
constexpr int PAD_16 = 0x07500000;

extern "C" __global__ __launch_bounds__(4 * 32) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 1)))
void router_prompt(const char *x, const char *planes, char *parts, int rows, int each, int tiles) {
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) char memory[320 * 1024];
  asm volatile("" : : "s"((int)(LDS char *)memory) : "memory");
  const int t = threadIdx.x, wv = RFL(t >> 5), wm = wv >> 1, wn = wv & 1;
  int l = t & 31;
  HIDE_V(l)
  const int m = l & 15, h = l >> 4;
  constexpr int SPLIT = 64 / STEPS, ACROSS = 256 / COLS;
  const int at = by_chiplet(RFL(blockIdx.x)), in_half = at / 8 * 4 + at % 4, of_part = tiles * ACROSS;
  const int part = RFL((at >> 2 & 1) * (SPLIT / 2) + in_half / of_part), in_part = in_half % of_part, tile = in_part / ACROSS, first_col = RFL(in_part % ACROSS * COLS);
  const int first_row = RFL(tile * each), own = RFL(max(min(each, rows - first_row), 0));
  const int turn = RFL((tile + in_part % ACROSS * (STEPS / 2)) & (STEPS - 1));
  constexpr int X_LINES = ROWS / 4, W_LINES = COLS / 4;
  const int behind = own > wv * X_LINES ? wv * X_LINES : 0;
  const auto scalar = [](const char *p) __attribute__((always_inline)) { return (long)RFL((int)((unsigned long)p >> 32)) << 32 | (unsigned)RFL((int)(unsigned long)p); };
  const long x_from = scalar(x + (size_t)(first_row + behind) * 16384 + part * STEPS * 256), w_from = scalar(planes + (size_t)(first_col + wv * W_LINES) * 16384 + part * STEPS * 256);
  const int x_to = RFL(wv * X_LINES * PITCH), w_to = RFL(W_AT + wv * W_LINES * PITCH);
  const auto lines = [](int n) __attribute__((always_inline)) { return v8i{PAD_16, (int)0xffff0000, (int)0xffffffff, (int)(0x7fffu | 256u << 16), n, 16384, 0, 0}; };
  const v8i x_lines = lines(RFL(max(min(own - behind, X_LINES), 1))), w_lines = lines(W_LINES);
  const auto send = [&](int on, int to, long from, const v8i &tile) __attribute__((always_inline)) {
#ifdef NO_LOADS
    on = 0;
#endif
    const v4i where = {on, to, (int)from, (int)((unsigned)(from >> 32) | 2u << 30)};
    asm volatile("s_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(tile) : "memory");
  };
  const auto step_at = [=](int s) __attribute__((always_inline)) { return ((s + turn) & (STEPS - 1)) * 256; };
  const auto send_rows = [&](int s) __attribute__((always_inline)) { send(s < STEPS, x_to + (s & 1) * X_STEP, x_from + step_at(s), x_lines); };
  const auto send_plane = [&](int s, int p, int place) __attribute__((always_inline)) { send(s < STEPS, w_to + place * W_STEP, w_from + (long)p * (256l * 16384) + step_at(s), w_lines); };
  send_plane(0, 0, 0);
  send_rows(0);
  send_plane(0, 1, 1);
  send_plane(0, 2, 2);
  send_plane(1, 0, 3);
  send_rows(1);
  send_plane(1, 1, 4);

  f8 acc[RB][CB];
  UNROLL for (int a = 0; a < RB; a++) UNROLL for (int b = 0; b < CB; b++) acc[a][b] = f8{};
  v8i X[2][RB], W[2][CB];
  int x_lane = (wm * RB * 16 + m) * PITCH + h * 32, w_lane = W_AT + (wn * CB * 16 + m) * PITCH + h * 32;
  constexpr int READS = 2 * (RB + CB), PRODUCTS = RB * CB, FREE = PRODUCTS / 8, LAST = PRODUCTS / 6 > 0 ? PRODUCTS / 6 : 1, WITH = PRODUCTS - FREE - LAST;
  constexpr int AT_ONCE = (READS + WITH - 2) / (WITH - 1);
  int x_ = 0, w_ = 0;
  const auto places = [&](int s, int place, int k) __attribute__((always_inline)) {
    int to_x = (s & 1) * X_STEP + k * 64, to_w = place * W_STEP + k * 64;
    HIDE_S(to_x) HIDE_S(to_w)
    x_ = x_lane + to_x, w_ = w_lane + to_w;
    HIDE_V(x_) HIDE_V(w_)
  };
  const auto put = [](v8i &to, int half, v4i v) __attribute__((always_inline)) { UNROLL for (int e = 0; e < 4; e++) to[half * 4 + e] = v[e]; };
  const auto read = [&](auto odd, int p, auto number) __attribute__((always_inline)) {
    constexpr int asked = decltype(number)::value;
    if constexpr (asked < READS) {
      constexpr int n = decltype(odd)::value ? (asked + 2 * CB) % READS : asked;
      if constexpr (n < 2 * CB) put(W[p][n / 2], n & 1, *(l4 *)(w_ + n / 2 * 16 * PITCH + (n & 1) * 16));
      else { constexpr int i = n - 2 * CB; put(X[p][i / 2], i & 1, *(l4 *)(x_ + i / 2 * 16 * PITCH + (i & 1) * 16)); }
    }
  };
  const auto products = [&](auto odd, int p, auto from, auto count, bool ahead) __attribute__((always_inline)) {
    constexpr int FROM = decltype(from)::value;
    every<decltype(count)::value>([&](auto number) __attribute__((always_inline)) {
      constexpr int n = FROM + decltype(number)::value, b = n / RB, a = n % RB;
      acc[a][b] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, __builtin_bit_cast(b16, W[p][b]), 0, __builtin_bit_cast(b16, X[p][a]), 0, acc[a][b], 0, 0);
      FENCE
      if (ahead) {
        every<AT_ONCE>([&](auto e) __attribute__((always_inline)) { read(odd, 1 - p, constant<(n - FREE) * AT_ONCE + decltype(e)::value>{}); });
        FENCE
      }
    });
  };
  asm volatile("s_wait_tensorcnt 5" : : : "memory");
  SIGNAL WAIT DELAY MEMORY
  const auto rounds = [&](auto odd) __attribute__((always_inline)) {
    places(0, 0, 0);
    every<READS>([&](auto n) __attribute__((always_inline)) { read(odd, 0, n); });
    int place = 0;
    NOUNROLL for (int s = 0; s < STEPS; s++)
      every<3>([&](auto plane) __attribute__((always_inline)) {
        constexpr int p = decltype(plane)::value;
        const int next = place == W_HELD - 1 ? 0 : place + 1;
        every<4>([&](auto quarter) __attribute__((always_inline)) {
          constexpr int k = decltype(quarter)::value;
          if constexpr (k < 3) places(s, place, k + 1);
          else places(s + (p == 2), next, 0);
          FENCE
          products(odd, k & 1, constant<0>{}, constant<FREE>{}, false);
          if constexpr (k == 3) {
            WAIT DELAY MEMORY
            if constexpr (p == 2) send_rows(s + 2);
            send_plane(p == 0 ? s + 1 : s + 2, (p + 2) % 3, place);
            FENCE
          }
          products(odd, k & 1, constant<FREE>{}, constant<WITH>{}, true);
          if constexpr (k == 2) {
            asm volatile("s_wait_dscnt 0x0\n\ts_wait_tensorcnt %0" : : "i"(p == 2 ? 3 : 4) : "memory");
            MEMORY
            SIGNAL
            FENCE
          }
          products(odd, k & 1, constant<FREE + WITH>{}, constant<LAST>{}, false);
        });
        place = next;
      });
  };
  if (wv & 1) rounds(constant<1>{});
  else rounds(constant<0>{});
  asm volatile("s_wait_dscnt 0x0\n\ts_wait_tensorcnt 0x0" : : : "memory");
  __syncthreads();
  DELAY
  UNROLL for (int a = 0; a < RB; a++) UNROLL for (int b = 0; b < CB; b++) {
    const f8 v = acc[a][b];
    const int to = (wm * RB * 16 + a * 16 + m) * LINE + (wn * CB + b) * 64 + h * 32;
    *(LDS f4 *)to = f4{v[0], v[1], v[2], v[3]};
    *(LDS f4 *)(to + 16) = f4{v[4], v[5], v[6], v[7]};
  }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __syncthreads();
  const int first = wv * X_LINES, n = RFL(min(own - first, X_LINES));
  if (n > 0) {
    lds_to_stores(first * LINE);
    const long to = scalar(parts + ((size_t)part * rows + first_row + first) * 1024 + first_col * 4);
    const v4i where = {1, RFL(first * LINE), (int)to, (int)((unsigned)(to >> 32) | 2u << 30)};
    const v8i tile = {0, (COLS * 4) << 16, (int)0xffff0000, (int)(0x7fffu | (unsigned)LINE << 16), n, 1024, 0, 0};
    asm volatile("s_wait_tensorcnt 10\n\ttensor_store_from_lds %0, %1\n\tv_nop_e32\n\tv_nop_e32\n\ts_wait_tensorcnt 0x0" : : "s"(where), "s"(tile) : "memory");
  }
}
CODE_END
"""
)

_FLAGS = ("-std=c++20", "-mllvm", "-amdgpu-expert-scheduling-mode", "-mllvm", "-greedy-regclass-priority-trumps-globalness=1")
_NAMES = ("RB", "CB", "STEPS")

_PLANS = ((512, 2, 2, 2), (1024, 4, 4, 2), (2048, 8, 4, 4))
FIRST_ROWS, MAX_ROWS = 257, _PLANS[-1][0]
SERVES = os.environ.get("VLLM_MUSE_PROMPT_ROUTER") != "0"


def serves(rows: int) -> bool:
    return SERVES and FIRST_ROWS <= rows <= MAX_ROWS


@functools.cache
def plan(rows: int) -> tuple[int, int, tuple[int, int, int]]:
    """Tiles of rows, rows of each, and the build."""
    tiles, cb, steps = next(p[1:] for p in _PLANS if rows <= p[0])
    each = -(-rows // tiles)
    return tiles, each, (-(-each // 32), cb, steps)


def _options(build: tuple) -> tuple[str, ...]:
    return (*_FLAGS, *(f"-D{n}={v}" for n, v in zip(_NAMES, build)))


@functools.cache
def _function(build: tuple, device: int, flags: tuple[str, ...] = ()) -> ctypes.c_void_p:
    code = compile_hip(_SOURCE, flags=(*_options(build), *flags))
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(_hip().hipModuleGetFunction(ctypes.byref(fn), module, b"router_prompt"), "router_prompt")
    return fn


def warm_up(max_rows: int, device: int) -> None:
    for build in dict.fromkeys(plan(n)[2] for n in range(1, max_rows + 1) if serves(n)):
        _function(build, device)


def scores(x: torch.Tensor, planes: torch.Tensor, flags: tuple[str, ...] = (), build=None) -> torch.Tensor:
    rows, device = x.shape[0], x.device.index
    assert x.shape[1] == INPUTS and x.dtype == planes.dtype == torch.bfloat16
    assert planes.shape == (3, EXPERTS, INPUTS) and x.is_contiguous() and planes.is_contiguous()
    tiles, each, shape = build or plan(rows)
    split = 64 // shape[2]
    parts = torch.empty((split, rows, EXPERTS), dtype=torch.float32, device=x.device)
    args = struct.pack("<3Q3i", x.data_ptr(), planes.data_ptr(), parts.data_ptr(), rows, each, tiles)
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    groups = tiles * (EXPERTS // (32 * shape[1])) * split
    grid = (groups, 1, 1, 128, 1, 1, 0, current_raw_stream(device), None)
    _check(_hip().hipModuleLaunchKernel(_function(shape, device, flags), *grid, ctypes.addressof(extra)), "launch")
    return parts
