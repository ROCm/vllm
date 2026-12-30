# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Norm behind each expert and weighted sum over the top k for decode steps, one workgroup a row.
Output in BF16 or MXFP8."""

import ctypes
import functools
import struct

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.models.ergo.amd.ops.boundary_gfx1250 import (
    _check,
    _hip,
    compile_hip,
)

from ..stages import MAX_ROWS, Rows, tag_set

SIZE, TOP_K = 4096, 8
_THREADS = 256

_SOURCE = (
    f"#define CODE_WAVES {_THREADS // 32}\n"
    + CODE_FETCH
    + r"""
#include <hip/hip_runtime.h>
#ifndef DELAY
#define DELAY
#endif
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef __bf16 b8 __attribute__((vector_size(16)));
typedef int i2 __attribute__((vector_size(8)));
constexpr int D = 4096, TOPK = 8, NT = 256, NW = NT / 32, OWN = D / NT;
__device__ __forceinline__ unsigned round_(float f) {
  const unsigned b = __float_as_uint(f);
  return (b + 0x7fffu + (b >> 16 & 1u)) >> 16;
}
template <int Q> __device__ __forceinline__ int across(int v) {
  if (Q == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, true, false);
  return __builtin_amdgcn_update_dpp(v, v, 0x160 + (Q & 15), 15, 15, true);
}
template <int Q> __device__ __forceinline__ float plus(float v) { return v + __int_as_float(across<Q>(__float_as_int(v))); }
struct Args {
  char *y;
  const int *row_of;
  const float *coef;
  const float *factor;
  unsigned short *out;
  char *codes;
  unsigned *tags;
  float eps;
  int rows, number;
};
extern "C" __global__ __launch_bounds__(NT) void experts_sum(Args p) {
  PREFETCH_CODE(code_end);
  __shared__ float part[TOPK][NW];
  const int row = blockIdx.x, t = threadIdx.x, w = __builtin_amdgcn_readfirstlane(t / 32);
  int at[TOPK];
  float c[TOPK];
  v4u v[TOPK][2];
  v4f f[OWN / 4];
#pragma unroll
  for (int i = 0; i < OWN / 4; i++) f[i] = ((const v4f *)(p.factor + t * OWN))[i];
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    at[k] = p.row_of[row * TOPK + k];
    c[k] = p.coef[row * TOPK + k];
  }
#pragma unroll
  for (int k = 0; k < TOPK; k++)
#pragma unroll
    for (int i = 0; i < 2; i++) v[k][i] = at[k] >= 0 ? ((const v4u *)(p.y + (size_t)at[k] * D * 2 + t * OWN * 2))[i] : v4u{};
  float z[TOPK][OWN];
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    float s = 0;
#pragma unroll
    for (int i = 0; i < OWN; i++) {
      const unsigned u = v[k][i / 8][i / 2 % 4];
      z[k][i] = __uint_as_float(i & 1 ? u & 0xffff0000u : u << 16) * f[i / 4][i % 4];
      s = fmaf(z[k][i], z[k][i], s);
    }
    s = plus<16>(plus<8>(plus<4>(plus<2>(plus<1>(s)))));
    if (t % 32 == 0) part[k][w] = s;
  }
  __syncthreads();
  float sum[OWN] = {};
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    float s = 0;
#pragma unroll
    for (int i = 0; i < NW; i++) s += part[k][i];
    s = c[k] * __builtin_amdgcn_rsqf(s * (1.f / D) + p.eps);
#pragma unroll
    for (int i = 0; i < OWN; i++) sum[i] = fmaf(z[k][i], s, sum[i]);
  }
  v4u o[2];
  unsigned top = 0;
#pragma unroll
  for (int i = 0; i < OWN; i += 2) {
    const unsigned a = round_(sum[i]), b = round_(sum[i + 1]);
    o[i / 8][i / 2 % 4] = b << 16 | a;
    top = max(top, max(a & 0x7fffu, b & 0x7fffu));
  }
#pragma unroll
  for (int i = 0; i < 2; i++) ((v4u *)(p.out + (size_t)row * D + t * OWN))[i] = o[i];
  if (p.codes) {
    top = max(top, (unsigned)across<1>((int)top));
    const unsigned bits = (top << 16) + 0x200000u;
    const int scale = bits >= 0x7f800000u ? 254 : max((int)(bits >> 23) - 8, 0);
    const float by = __uint_as_float((unsigned)max(scale, 1) << 23);
#pragma unroll
    for (int i = 0; i < 2; i++) ((i2 *)(p.codes + (size_t)row * D + t * OWN))[i] =
        (i2)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, o[i]), by);
    if (!(t & 1)) p.codes[(size_t)p.rows * D + row * (D / 32) + t / 2] = scale;
  }
  if (p.tags) {
    DELAY
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (t == 0) asm volatile("global_store_b32 %0, %1, off scope:SCOPE_DEV" : : "v"(p.tags + row * 32), "v"(p.number) : "memory");
  }
}
CODE_END
"""
)


@functools.cache
def _function(device: int, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, flags=defines)
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, b"experts_sum")
    _check(rc, "experts_sum")
    return fn


class ExpertsSum:

    def __init__(self, device: torch.device) -> None:
        _function(device.index)
        self.tags = tag_set(device, 2, 32 * MAX_ROWS)
        self.number = 0

    def __call__(
        self,
        rows: torch.Tensor,
        row_of_route: torch.Tensor,
        coef: torch.Tensor,
        factor: torch.Tensor,
        eps: float,
        *,
        codes: bool = False,
        defines: tuple[str, ...] = (),
    ) -> Rows:
        T, dev = row_of_route.shape[0], rows.device
        assert row_of_route.shape == coef.shape == (T, TOP_K) and T <= MAX_ROWS
        assert row_of_route.is_contiguous() and coef.is_contiguous()
        assert rows.is_contiguous() and rows.shape[1] == SIZE
        assert factor.shape == (SIZE,) and factor.dtype == torch.float32
        out = torch.empty(T, SIZE, dtype=torch.bfloat16, device=dev)
        coded = None
        if codes:
            coded = torch.empty(T * (SIZE + SIZE // 32), dtype=torch.uint8, device=dev)
        self.number = self.number % 0x7FFFFFFF + 1
        tags = self.tags[self.number % 2]
        pointers = (rows, row_of_route, coef, factor, out, coded, tags)
        args = struct.pack(
            "<7Qf2i4x",
            *(0 if t is None else t.data_ptr() for t in pointers),
            *(eps, T, self.number),
        )
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(dev).cuda_stream
        fn, grid = _function(dev.index, defines), (T * _THREADS, 1, 1, _THREADS, 1, 1)
        rc = _hip().hipExtModuleLaunchKernel(
            fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, 0
        )
        _check(rc, "experts_sum launch")
        return Rows(out, tags, self.number, codes=coded)
