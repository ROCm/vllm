# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token embedding and the first layer's RMS norm in one launch, one workgroup a token. Rows are
read from the rank that holds them."""

import struct

import torch
import torch.distributed as dist

from .markov_gfx1250 import function, launch, map_tensor

H = 8192

_SOURCE = r"""
#include <hip/hip_runtime.h>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef unsigned u2 __attribute__((ext_vector_type(2)));
constexpr int H = 8192, NT = 512, NW = 16;
__device__ inline unsigned rnd(float f) {
  const unsigned b = __builtin_bit_cast(unsigned, f);
  return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
}
struct Args {
  const int *ids;
  const char *const *shards;
  const f4 *weight;
  f4 *residual;
  u2 *out;
  int rows, ranks, narrow;
  float eps;
  const f4 *kept;
  int kept_id;
};
extern "C" __global__ __launch_bounds__(NT) void embed(Args a) {
  __shared__ float part[NW];
  constexpr int N = H / NT / 4;
  const int t = threadIdx.x, g = blockIdx.x;
  const int id = a.ids[g];
  const bool known = id >= 0 && id < a.rows * a.ranks;
  const f4 *row = nullptr;
  if (known) row = id == a.kept_id ? a.kept : (const f4 *)a.shards[id / a.rows] + (size_t)(id % a.rows) * (H / 4);
  f4 x[N], w[N];
  float s = 0;
#pragma unroll
  for (int k = 0; k < N; k++) {
    w[k] = a.weight[k * NT + t];
    x[k] = f4{0, 0, 0, 0};
  }
  if (known)
#pragma unroll
    for (int k = 0; k < N; k++) x[k] = row[k * NT + t];
  if (a.narrow)
#pragma unroll
    for (int k = 0; k < N; k++) {
      const f4 v = x[k];
      const float p = v.x, q = v.y, r = v.z, u = v.w;
      x[k] = f4{__builtin_bit_cast(float, rnd(p)), __builtin_bit_cast(float, rnd(q)),
                __builtin_bit_cast(float, rnd(r)), __builtin_bit_cast(float, rnd(u))};
    }
#pragma unroll
  for (int k = 0; k < N; k++) {
    a.residual[(size_t)g * (H / 4) + k * NT + t] = x[k];
    s += x[k].x * x[k].x + x[k].y * x[k].y + x[k].z * x[k].z + x[k].w * x[k].w;
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) s += __shfl_xor(s, d, 32);
  if (t % 32 == 0) part[t / 32] = s;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
  s = 0;
#pragma unroll
  for (int i = 0; i < NW; i++) s += part[i];
  const float r = __builtin_amdgcn_rsqf(s / H + a.eps);
#pragma unroll
  for (int k = 0; k < N; k++) {
    const f4 y = x[k] * r * w[k];
    a.out[(size_t)g * (H / 4) + k * NT + t] = u2{(rnd(y.x) >> 16) | rnd(y.y), (rnd(y.z) >> 16) | rnd(y.w)};
  }
}
"""


class VocabShards:
    """Every rank's shard of an FP32 embedding table, mapped (collective)."""

    def __init__(self, shard: torch.Tensor, cpu_group) -> None:
        assert shard.dtype == torch.float32 and shard.is_contiguous()
        assert shard.shape[1] == H
        self.shard = shard
        self.rows, self.ranks = shard.shape[0], dist.get_world_size(cpu_group)
        self.addresses = map_tensor(shard, cpu_group, shard.device)
        self.kept, self.kept_id = None, -1
        function(_SOURCE, "embed", shard.device.index)

    def keep(self, token: int) -> None:
        assert 0 <= token < self.rows * self.ranks
        ids = torch.tensor([token], dtype=torch.int32, device=self.shard.device)
        ones = torch.ones(H, dtype=torch.float32, device=self.shard.device)
        self.kept_id = -1
        self.kept = embed_norm(ids, self, ones, 1.0)[0]
        self.kept_id = token


def embed_norm(
    ids: torch.Tensor,
    table: "VocabShards",
    weight: torch.Tensor,
    eps: float,
    round_rows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = ids.shape[0]
    assert ids.dtype == torch.int32 and ids.is_contiguous()
    assert weight.dtype == torch.float32 and weight.numel() == H
    residual = torch.empty(n, H, dtype=torch.float32, device=ids.device)
    out = torch.empty(n, H, dtype=torch.bfloat16, device=ids.device)
    args = struct.pack(
        "<5Q3ifQi4x",
        *(x.data_ptr() for x in (ids, table.addresses, weight, residual, out)),
        *(table.rows, table.ranks, int(round_rows)),
        eps,
        0 if table.kept is None else table.kept.data_ptr(),
        table.kept_id,
    )
    launch(function(_SOURCE, "embed", ids.device.index), args, n, 512, ids.device)
    return residual, out
