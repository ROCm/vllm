# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels for moving experts between GPUs: copy of 16 KB blocks, checksums, counts of picks."""

import struct

import torch

from vllm.models.ergo.amd.ops.markov_gfx1250 import function, launch

BLOCK = 16384
_A_GROUP = 4

_SOURCE = r"""
#include <hip/hip_runtime.h>
typedef unsigned long long u64;
typedef uint4 v4;
#define NT 512
#define BLOCKS 4
#define WORDS 2048

extern "C" __global__ __launch_bounds__(NT) void copy_blocks(const u64 *blocks, long n) {
  v4 x[2 * BLOCKS];
  const long first = (long)blockIdx.x * BLOCKS;
  const int t = threadIdx.x, many = (int)min((long)BLOCKS, n - first);
  u64 to[BLOCKS];
#pragma unroll
  for (int i = 0; i < BLOCKS; i++) {
    const u64 *b = blocks + 2 * (first + min(i, many - 1));
    to[i] = b[1];
    const char *p = (const char *)b[0] + t * 16;
    if (i < many)
      asm volatile("global_load_b128 %0, %2, off scope:SCOPE_SYS\n\tglobal_load_b128 %1, %2, off offset:8192 scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0"
                   : "=&v"(x[2 * i]), "=&v"(x[2 * i + 1]) : "v"(p) : "memory");
  }
#pragma unroll
  for (int i = 0; i < BLOCKS; i++)
    if (i < many) ((v4 *)to[i])[t] = x[2 * i], ((v4 *)to[i])[NT + t] = x[2 * i + 1];
}

extern "C" __global__ __launch_bounds__(NT) void sum_blocks(const u64 *blocks, u64 *sums, long n) {
  __shared__ u64 part[BLOCKS];
  const long first = (long)blockIdx.x * BLOCKS;
  const int t = threadIdx.x, many = (int)min((long)BLOCKS, n - first);
  if (t < BLOCKS) part[t] = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < BLOCKS; i++) {
    if (i >= many) break;
    const u64 *b = blocks + 3 * (first + i);
    const u64 *x = (const u64 *)b[0], k = b[1];
    u64 sum = 0;
#pragma unroll
    for (int j = 0; j < WORDS / NT; j++) sum += x[j * NT + t] * (2 * (k + j * NT + t) + 1);
    atomicAdd(&part[i], sum * 0xA0761D6478BD642Full);
  }
  __syncthreads();
  if (t < many) atomicAdd(sums + blocks[3 * (first + t) + 2], part[t]);
}

extern "C" __global__ __launch_bounds__(NT) void count_picks(const int *picks, int *counts, int rows, int step) {
  for (long i = (long)blockIdx.x * NT + threadIdx.x; i / 8 * step < rows; i += (long)gridDim.x * NT) {
    const int e = picks[i / 8 * step * 8 + i % 8];
    if (e >= 0 && e < 256) atomicAdd(counts + e, 1);
  }
}
"""


def prepare(device: torch.device) -> None:
    for name in ("copy_blocks", "sum_blocks", "count_picks"):
        function(_SOURCE, name, device.index)


def copy_blocks(blocks: torch.Tensor) -> None:
    """`blocks` [n, 2] int64: addresses, from and to."""
    assert blocks.dtype == torch.int64 and blocks.shape[1:] == (2,) and len(blocks)
    fn = function(_SOURCE, "copy_blocks", blocks.device.index)
    args = struct.pack("<Qq", blocks.data_ptr(), len(blocks))
    launch(fn, args, -(-len(blocks) // _A_GROUP), 512, blocks.device)


def sum_blocks(blocks: torch.Tensor, sums: torch.Tensor) -> None:
    """`blocks` [n, 3] int64: address, number of its first 8-byte word, place in `sums`."""
    assert blocks.dtype == torch.int64 and blocks.shape[1:] == (3,) and len(blocks)
    assert sums.dtype == torch.int64 and sums.is_contiguous()
    fn = function(_SOURCE, "sum_blocks", blocks.device.index)
    args = struct.pack("<QQq", blocks.data_ptr(), sums.data_ptr(), len(blocks))
    launch(fn, args, -(-len(blocks) // _A_GROUP), 512, blocks.device)


def count_picks(picks: torch.Tensor, counts: torch.Tensor, step: int, beside: bool = False) -> None:
    """Adds one row in `step` of `picks` [rows, 8] int32 to `counts` [256] int32."""
    assert picks.dtype == counts.dtype == torch.int32 and picks.is_contiguous()
    assert picks.shape[1:] == (8,) and counts.shape == (256,)
    fn = function(_SOURCE, "count_picks", picks.device.index)
    args = struct.pack("<QQii", picks.data_ptr(), counts.data_ptr(), len(picks), step)
    launch(fn, args, 16, 512, picks.device, beside)
