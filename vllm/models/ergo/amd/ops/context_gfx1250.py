# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K and V of the draft's context for decode steps: K norm, rotation and cache writes of all draft
layers in one launch, one workgroup a row."""

import struct

import torch

from .markov_gfx1250 import function, launch

_THREADS = 1024

_SOURCE = r"""
#include <hip/hip_runtime.h>
typedef __bf16 b2 __attribute__((vector_size(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned u2 __attribute__((ext_vector_type(2)));
constexpr int NT = 1024, D = 128, LAYERS = 8;
struct Args {
  const char *kv;
  const long long *pos, *slot;
  const float *weight;
  const char *turn;
  char *cache[LAYERS];
  long long block, head, token;
  int layers, heads, page, shift; float eps;
};
__device__ inline f4 four(const char *p) {
  const u2 v = *(const u2 *)p;
  const unsigned a = v.x, b = v.y;
  return f4{__builtin_bit_cast(float, a << 16), __builtin_bit_cast(float, a & 0xffff0000u),
            __builtin_bit_cast(float, b << 16), __builtin_bit_cast(float, b & 0xffff0000u)};
}
extern "C" __global__ __launch_bounds__(NT) void insert(Args a) {
  const int t = threadIdx.x, wv = t / 32, l = t % 32, row = blockIdx.x;
  const int layer = wv / (2 * a.heads), side = wv / a.heads % 2, head = wv % a.heads;
  const long long slot = a.slot[row];
  if (slot < 0 || layer >= a.layers) return;
  const u2 raw = ((const u2 *)(a.kv + ((((size_t)row * a.layers + layer) * 2 + side) * a.heads + head) * D * 2))[l];
  const unsigned r0 = raw.x, r1 = raw.y;
  u2 out = raw;
  if (side == 0) {
    float v[4] = {__builtin_bit_cast(float, r0 << 16), __builtin_bit_cast(float, r0 & 0xffff0000u),
                  __builtin_bit_cast(float, r1 << 16), __builtin_bit_cast(float, r1 & 0xffff0000u)};
    const f4 w = ((const f4 *)(a.weight + layer * D))[l];
    const char *turn = a.turn + a.pos[row] * D * 2;
    const f4 c = four(turn + l % 16 * 8), n = four(turn + (l % 16 + 16) * 8);
    float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
    for (int d = 16; d; d >>= 1) s += __shfl_xor(s, d, 32);
    const float r = __builtin_amdgcn_rsqf(s / D + a.eps);
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] *= r * w[i];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float o = __shfl_xor(v[i], 16, 32);
      v[i] = l < 16 ? v[i] * c[i] - o * n[i] : v[i] * c[i] + o * n[i];
    }
    out = u2{__builtin_bit_cast(unsigned, b2{(__bf16)v[0], (__bf16)v[1]}), __builtin_bit_cast(unsigned, b2{(__bf16)v[2], (__bf16)v[3]})};
  }
  char *to = a.cache[layer] + (slot >> a.shift) * a.block + head * a.head + (slot & (a.page - 1)) * a.token + side * D * 2;
  ((u2 *)to)[l] = out;
}
"""


def prepare(device: torch.device) -> None:
    """Compile and load outside of graph capture."""
    function(_SOURCE, "insert", device.index)


def insert_blocker(caches: list[torch.Tensor]) -> str | None:
    c = caches[0]
    if len(caches) > 8 or len(caches) * 2 * c.shape[1] > _THREADS // 32:
        return f"{len(caches)} layers of {c.shape[1]} KV heads"
    if any(x.shape[1:] != c.shape[1:] or x.stride() != c.stride() for x in caches):
        return "layers with different caches"
    if c.dtype != torch.bfloat16 or c.shape[3] != 256 or c.stride(3) != 1:
        return f"cache {c.dtype} {tuple(c.shape)} {c.stride()}"
    page = c.shape[2]
    return f"block size {page}" if page & (page - 1) else None


def insert(
    kv: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
    cos_sin: torch.Tensor,
    caches: list[torch.Tensor],
    eps: float,
) -> None:
    """`kv` [rows, layers * 2 * KV heads * 128], K then V of each layer."""
    c, n = caches[0], kv.shape[0]
    assert kv.is_contiguous() and kv.dtype == torch.bfloat16
    assert kv.shape[1] == len(caches) * 2 * c.shape[1] * 128
    assert positions.dtype == slots.dtype == torch.int64
    assert weights.dtype == torch.float32 and cos_sin.dtype == torch.bfloat16
    pointers = [x.data_ptr() for x in caches] + [0] * (8 - len(caches))
    page = c.shape[2]
    args = struct.pack(
        "<13Q3q4if4x",
        *(x.data_ptr() for x in (kv, positions, slots, weights, cos_sin)),
        *pointers,
        *(2 * s for s in c.stride()[:3]),
        *(len(caches), c.shape[1], page, page.bit_length() - 1),
        eps,
    )
    launch(function(_SOURCE, "insert", kv.device.index), args, n, _THREADS, kv.device)
