# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gathers the auxiliary states of a decode step in one launch: FP32 residuals of the tapped
layers, rounded to BF16, side by side in one row."""

import struct

import torch

from .markov_gfx1250 import function, launch

H = 8192
MAX_TAPS = 8
_THREADS = 1024

_SOURCE = r"""
#include <hip/hip_runtime.h>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned u2 __attribute__((ext_vector_type(2)));
constexpr int NT = 1024, H = 8192, TAPS = COUNT, N = H / 4 / NT;
struct Args { const f4 *tap[TAPS]; u2 *out; };
__device__ inline unsigned rnd(float f) {
  const unsigned b = __builtin_bit_cast(unsigned, f);
  return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
}
extern "C" __global__ __launch_bounds__(NT) void gather(Args a) {
  const int t = threadIdx.x;
  const size_t row = (size_t)blockIdx.x * (H / 4);
  f4 x[TAPS][N];
#pragma unroll
  for (int i = 0; i < TAPS; i++)
#pragma unroll
    for (int k = 0; k < N; k++) x[i][k] = a.tap[i][row + k * NT + t];
#pragma unroll
  for (int i = 0; i < TAPS; i++)
#pragma unroll
    for (int k = 0; k < N; k++) {
      const f4 v = x[i][k];
      a.out[row * TAPS + i * (H / 4) + k * NT + t] = u2{(rnd(v.x) >> 16) | rnd(v.y), (rnd(v.z) >> 16) | rnd(v.w)};
    }
}
"""


def _function(taps: int, device: torch.device):
    return function(_SOURCE.replace("COUNT", str(taps), 1), "gather", device.index)


def prepare(taps: int, device: torch.device) -> None:
    """Compile and load outside of graph capture."""
    _function(taps, device)


def serves(taps: int, out: torch.Tensor) -> bool:
    return 0 < taps <= MAX_TAPS and out.dtype == torch.bfloat16 and out.is_contiguous()


def gather(taps: list[torch.Tensor], out: torch.Tensor, beside: bool = False) -> None:
    """`out` [rows, taps * 8192] = the taps' BF16 values."""
    n = out.shape[0]
    assert serves(len(taps), out) and out.shape[1] == len(taps) * H
    for x in taps:
        assert x.shape == (n, H) and x.dtype == torch.float32 and x.is_contiguous()
    args = struct.pack(f"<{len(taps) + 1}Q", *(x.data_ptr() for x in (*taps, out)))
    launch(_function(len(taps), out.device), args, n, _THREADS, out.device, beside)
