# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 GEMM y = f(x @ w.T) at decode sizes. A workgroup has all rows and 16 to 64 columns."""

import ctypes
import functools
import hashlib
import os
import struct

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH

from .boundary_gfx1250 import DEADLINE, _check, _hip, compile_hip

MAX_ROWS = 32
MAX_ROWS_BESIDE = 448
_THREADS = 1024

_SOURCE = CODE_FETCH + r"""
#include <hip/hip_runtime.h>
DEADLINE_STRUCT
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
__device__ inline void lds_meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
typedef __bf16 b16 __attribute__((vector_size(32)));
typedef float f8 __attribute__((vector_size(32)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) i4 gi4;
typedef __attribute__((address_space(3))) i4 li4;
constexpr int NT = 1024, NW = NT / 32;
__device__ inline int eights_by_chiplet(int i) { return (i & ~63) | (i & 7) << 3 | (i >> 3 & 7); }
__device__ inline unsigned short rnd(float f) {
  unsigned b = __builtin_bit_cast(unsigned, f);
  return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}
struct U8 { u4 a, b; };
struct I8 { i4 a, b; };
struct Tags { const unsigned *gate; const int *real; unsigned *done, *clear; int need, cleared; const char *hold; };
template <int K, int ACT, int OUT32>
__device__ inline void gemm(const char *x, const char *w, char *y, int rows, int cols, int ldy, int passes, const Tags &tags) {
  const unsigned *gate = tags.gate;
  constexpr int CT = K >= 8192 ? 1 : 2, SL = NW / CT, KC = K / SL, RT = CT;
  constexpr int ST = KC / 32, PK = K / 8;
  constexpr int RP = PK + 1;
  static_assert(KC % 32 == 0);
  constexpr int RU = KC / 8, WP = RU + 1;
  constexpr bool SHARE = K == 8192;
  constexpr int WU = NW * 16 * WP, IU = RT * 16 * RP;
  __shared__ i4 room[SHARE ? (WU > IU ? WU : IU) : WU + IU];
  static_assert(SHARE || WU * 16 >= RT * NW * 8 * 32 * 4);
  __shared__ float extra[SHARE ? NW * 8 * 32 : 1];
  float (*part)[8][32] = (float (*)[8][32])(SHARE ? extra : (float *)room);
  i4 (*in)[RP] = (i4 (*)[RP])(room + (SHARE ? 0 : WU));
  const int t = threadIdx.x, wv = t / 32, l = t % 32, q = l % 16, h = l / 16;
  const int groups = cols / (16 * CT), column = blockIdx.x % groups, g = groups % 64 ? column : eights_by_chiplet(column);
  int r0 = blockIdx.x / groups * (16 * RT * passes);
  const int tile = g * CT + wv / SL, sl = wv % SL;
  int mine = rows - r0 < 16 * RT ? rows - r0 : 16 * RT;
  const int block = r0 / 16 * (cols / 256) + g / 16;
  if (tags.clear && blockIdx.x == 0 && t < tags.cleared) tag_store(tags.clear + t * 32, 0u);
  if (K == 8192 && tags.hold) {
    if (!t) {
      Deadline wait;
      const int row = blockIdx.x % rows;
      const unsigned *part = (const unsigned *)(tags.hold + (size_t)row * 131072 + blockIdx.x * 37 % 128 * 128);
      while (tag_load(part) == ~0u && tag_load(gate + row * 32) != (unsigned)tags.need) {
        __builtin_amdgcn_s_sleep(2);
        wait.check();
      }
    }
    __syncthreads();
  }
  b16 b[ST];
  const int wave = __builtin_amdgcn_readfirstlane(wv);
#pragma unroll
  for (int c = 0; c < 16 * RU / 32; c++) {
    const int u = c * 32 + l, row = u / RU, col = u % RU;
    const char *from = w + ((size_t)((g * CT + wave / SL) * 16 + row) * K + wave % SL * KC) * 2 + col * 16;
    __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)from, (li4 *)&room[(wave * 16 + row) * WP + col], 0, 0);
  }
  auto weights = [&]() {
    __builtin_amdgcn_s_wait_asynccnt(0);
#pragma unroll
    for (int s = 0; s < ST; s++) {
      const i4 *at = &room[(wave * 16 + q) * WP + s * 4 + h * 2];
      b[s] = __builtin_bit_cast(b16, I8{at[0], at[1]});
    }
    __syncthreads();
  };
  if (SHARE) weights();
  if (gate) {
    const int all = rows - r0 < 16 * RT * passes ? rows - r0 : 16 * RT * passes;
    if (t < all && !(tags.real && r0 + t >= *tags.real)) {
      Deadline wait;
      while (tag_load(gate + (r0 + t) * 32) != (unsigned)tags.need) wait.check();
    }
    __syncthreads();
  }
  auto ask = [&]() __attribute__((always_inline)) {
    const char *xr = x + (size_t)r0 * K * 2;
    for (int i = t; i < mine * PK; i += NT) {
      gi4 *from = (gi4 *)(xr + (size_t)i * 16);
      li4 *to = (li4 *)&in[i / PK][i % PK];
      if (gate) __builtin_amdgcn_global_load_async_to_lds_b128(from, to, 0, HAND[6] == 'D' ? 16 : 8);
      else __builtin_amdgcn_global_load_async_to_lds_b128(from, to, 0, 0);
    }
  };
  ask();
#pragma clang loop unroll(disable)
  for (int pass = 0;; pass++) {
    __builtin_amdgcn_s_wait_asynccnt(0);
    if (!SHARE) weights();
    if (!pass) __syncthreads();
    else lds_meet();
    static_assert(NT >= 64);
    f8 c[RT];
#pragma unroll
    for (int j = 0; j < RT; j++) {
      c[j] = f8{};
      const int row = j * 16 + q;
#pragma unroll
      for (int s = 0; s < ST; s++) {
        const int k = (sl * KC + s * 32 + h * 16) / 8;
        const b16 a = row < mine ? __builtin_bit_cast(b16, I8{in[row][k], in[row][k + 1]}) : b16{};
        c[j] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b[s], 0, c[j], 0, 0);
      }
    }
#pragma unroll
    for (int j = 0; j < RT; j++) asm volatile("" : : "v"(c[j]));
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int v = 0; v < 8; v++) part[j * NW + wv][v][l] = c[j][v];
    lds_meet();
    const int at_row = r0, done = mine;
    const bool more = SHARE && pass + 1 < passes && r0 + 16 * RT < rows;
    if (more) {
      r0 += 16 * RT;
      mine = rows - r0 < 16 * RT ? rows - r0 : 16 * RT;
      ask();
    }
#pragma unroll
    for (int j = 0; j < RT; j++) {
      const int r = j * 16 + h * 8 + sl, first = j * NW + wv - sl;
      if (sl >= 8 || r >= done) continue;
      float s[SL];
#pragma unroll
      for (int i = 0; i < SL; i++) s[i] = part[first + i][sl][l];
#pragma unroll
      for (int n = SL / 2; n; n >>= 1)
#pragma unroll
        for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
      float o = s[0];
      if (ACT) { o = o > 0 ? o : 0; o *= o; }
      const size_t at = (size_t)(at_row + r) * ldy + tile * 16 + q;
      if (OUT32) ((float *)y)[at] = o;
      else if (tags.done) asm volatile("global_store_b16 %0, %1, off scope:" HAND : : "v"((unsigned short *)y + at), "v"((unsigned)rnd(o)) : "memory");
      else ((unsigned short *)y)[at] = rnd(o);
    }
    if (!more) break;
  }
  if (tags.done) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t == 0) tag_add(tags.done + block * 32);
  }
}
#define E(K, ACT, O, NEXT)                                                                                 \
  extern "C" __global__ __launch_bounds__(NT) void gemm_##K##_##ACT##_##O(                                 \
      const char *x, const char *w, char *y, int rows, int cols, int ldy, int passes, Tags tags) {          \
    PREFETCH_CODE(NEXT);                                                                                   \
    gemm<K, ACT, O>(x, w, y, rows, cols, ldy, passes, tags);                                               \
  }
E(8192, 0, 0, gemm_8192_1_0)
E(8192, 1, 0, gemm_8192_0_1)
E(8192, 0, 1, gemm_2048_0_0)
E(2048, 0, 0, gemm_2048_1_0)
E(2048, 1, 0, gemm_2048_0_1)
E(2048, 0, 1, code_end)
CODE_END
"""
_SOURCE = _SOURCE.replace("DEADLINE_STRUCT\n", DEADLINE)


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    rc = hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode())
    _check(rc, f"kernel {name}")
    return fn


def serves(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.dim() == 2
        and w.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS_BESIDE
        and x.shape[1] in (8192, 2048)
        and w.shape[0] % 32 == 0
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.is_contiguous()
    )


def gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor | None = None,
    relu2: bool = False,
    fp32: bool = False,
    gate: "torch.Tensor | tuple | None" = None,
    done: tuple | None = None,
    beside: bool = False,
    hold: int = 0,
) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    dtype = torch.float32 if fp32 else torch.bfloat16
    if y is None:
        y = torch.empty(m, n, dtype=dtype, device=x.device)
    assert y.shape == (m, n) and y.dtype == dtype and y.stride(1) == 1
    assert not hold or gate is not None
    need, real = 1, None
    if isinstance(gate, tuple):
        gate, need, real = gate
    tile = 16 if k >= 8192 else 32
    passes = 2 if k >= 8192 and (m > 128 or (m > 16 and relu2)) else 1
    assert passes == 1 or done is None, "finished blocks are counted for one tile of rows"
    args = struct.pack(
        "<3Q4i4Q2iQ",
        *(x.data_ptr(), w.data_ptr(), y.data_ptr(), m, n, y.stride(0), passes),
        *(0 if t is None else t.data_ptr() for t in (gate, real, *(done or (None, None)))),
        need,
        0 if done is None else done[1].numel() // 32,
        hold,
    )
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    name = f"gemm_{k}_{int(relu2)}_{int(fp32)}"
    groups = -(-m // (tile * passes)) * (n // tile)
    fn = _function(name, x.device.index)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    launch = _hip().hipExtModuleLaunchKernel
    p, z = ctypes.c_void_p, ctypes.c_size_t
    launch.argtypes = [p, *[ctypes.c_uint32] * 6, z, p, p, p, p, p, ctypes.c_uint32]
    grid = (groups * _THREADS, 1, 1, _THREADS, 1, 1)
    any_order = int(beside or gate is not None)
    rc = launch(
        fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, any_order
    )
    _check(rc, "GEMM launch")
    return y


class DecodeGemm:
    """A linear's weight for steps of up to `max_rows` rows."""

    def __init__(self, weight: torch.Tensor, comm, max_rows: int = MAX_ROWS) -> None:
        self.weight = weight.data
        self.comm = comm
        self.max_rows = max_rows

    @staticmethod
    def takes(weight: torch.Tensor) -> bool:
        return (
            weight.dim() == 2
            and weight.dtype == torch.bfloat16
            and weight.shape[1] in (8192, 2048)
            and weight.shape[0] % 32 == 0
        )

    def serves(self, x: torch.Tensor, alone: bool = False) -> bool:
        rows = 16 if alone else self.max_rows
        return x.shape[0] <= rows and serves(x, self.weight)

    def __call__(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        kwargs.setdefault("gate", self.comm.gate_of(x))
        return gemm(x, self.weight, **kwargs)


class LayerTags:
    """Tags of the overlapping launches around attention, shared by all layers."""

    def __init__(self, columns: int, device: torch.device) -> None:
        self.blocks = -(-MAX_ROWS // 16) * (columns // 256)
        n = (self.blocks + MAX_ROWS) * 32
        self.sets = [torch.zeros(n, dtype=torch.int32, device=device) for _ in range(2)]
        self.turn = 1

    def next(self, first: bool) -> tuple[tuple, tuple]:
        if first and self.turn != 1:
            raise RuntimeError("Ergo: a step used the layer tags an odd number of times; restart the server")
        e = self.turn = 0 if first else 1 - self.turn
        used = self.sets[e]
        return (used, self.sets[1 - e]), (used[self.blocks * 32 :], None)


class MarkedProjection:
    """AITER's QKV product for attention that runs beside it (33 to 72 rows)."""

    MIN_ROWS, MAX_ROWS = MAX_ROWS + 1, 72
    STORE_ONCE = ("bandwidth_bound", "compute_bound")

    def __init__(self, columns: int, device: torch.device) -> None:
        assert columns % 256 == 0
        shape = (self.MAX_ROWS, columns)
        self.buffers = [
            torch.full(shape, -1, dtype=torch.int16, device=device).view(torch.bfloat16)
            for _ in range(2)
        ]
        self.turn = 1

    @classmethod
    def blocker(cls, weight: torch.Tensor) -> str | None:
        from vllm.model_executor.layers.utils import use_aiter_triton_gemm

        if not use_aiter_triton_gemm(cls.MIN_ROWS, *weight.shape, weight.dtype):
            return "AITER's Triton products are off"
        from aiter.ops.triton.gemm.basic import gemm_a16w16 as aiter_gemm

        if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            return f"weight {weight.dtype}, strides {weight.stride()}"
        if not aiter_gemm._is_gluon_available():
            return "no gluon kernel"
        for rows in range(cls.MIN_ROWS, cls.MAX_ROWS + 1):
            config, _ = aiter_gemm.get_gemm_config(
                "GEMM-A16W16", rows, *weight.shape, backend="gluon"
            )
            kernel = config.get("kernel_type", "bandwidth_bound")
            if kernel not in cls.STORE_ONCE or config.get("NUM_KSPLIT", 1) > 1:
                return f"AITER's kernel for {rows} rows: {config}"
        return None

    def next(self, first: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if first and self.turn != 1:
            raise RuntimeError("Ergo: a step used the marked buffers an odd number of times; restart the server")
        e = self.turn = 0 if first else 1 - self.turn
        return self.buffers[e], self.buffers[1 - e]

    def serves(self, x: torch.Tensor) -> bool:
        return self.MIN_ROWS <= x.shape[0] <= self.MAX_ROWS

    @staticmethod
    def product(x: torch.Tensor, weight: torch.Tensor, buffer: torch.Tensor):
        from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

        return gemm_a16w16(x, weight, y=buffer[: x.shape[0]], backend="gluon")


def decode_gemm(weight, comm, max_rows: int = MAX_ROWS) -> DecodeGemm | None:
    return DecodeGemm(weight, comm, max_rows) if DecodeGemm.takes(weight) else None
