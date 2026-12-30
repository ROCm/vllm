# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Start of a recorded decode step in one launch: embedding, norm and first input of each row;
buffers of the step set to their start values."""

import struct

import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.models.ergo.amd.ops import chiplets_gfx1250 as chiplets
from vllm.models.ergo.amd.ops.markov_gfx1250 import function, launch, map_tensor

from ..stages import MAX_ROWS, Rows

logger = init_logger(__name__)

H = 8192
FILLS = 16
PIECE = 256 * 1024

_SOURCE = (
    r"""
#include <hip/hip_runtime.h>
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef __bf16 b2 __attribute__((vector_size(4)));
constexpr int H = 8192, NT = 512, NW = 16, FILLS = FILLS_;
constexpr long PIECE = PIECE_;
__device__ inline float lo(unsigned w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float hi(unsigned w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
__device__ inline unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, b2{(__bf16)a, (__bf16)b}); }
struct Fill { char *to; long bytes, value, count, step; };
struct Args {
  const int *ids; const v4 *const *shards; const f4 *weight; f4 *stream; v4 *out;
  int rows, tokens, ranks, fills; float eps, first_eps;
  Fill fill[FILLS];
};
__device__ inline float scale(const float *x, float *part, float eps) {
  const int t = threadIdx.x;
  float s = 0;
#pragma unroll
  for (int k = 0; k < 16; k++) s += x[k] * x[k];
#pragma unroll
  for (int k = 16; k; k >>= 1) s += __shfl_xor(s, k, 32);
  if (t % 32 == 0) part[t / 32] = s;
  __syncthreads();
  s = 0;
#pragma unroll
  for (int i = 0; i < NW; i++) s += part[i];
  return __builtin_amdgcn_rsqf(s / H + eps);
}
extern "C" __global__ __launch_bounds__(NT) void step_start(Args a) {
  __shared__ float part[2][NW];
  const int t = threadIdx.x;
  if (blockIdx.x >= a.rows) {
    const auto *const fill = (const __attribute__((address_space(4))) Fill *)((const __attribute__((address_space(4))) char *)__builtin_amdgcn_kernarg_segment_ptr() + __builtin_offsetof(Args, fill));
    long piece = blockIdx.x - a.rows;
    int i = 0;
#pragma clang loop unroll(disable)
    for (; i < a.fills; i++) {
      const long n = (fill[i].bytes + PIECE - 1) / PIECE * fill[i].count;
      if (piece < n) break;
      piece -= n;
    }
    if (i >= a.fills) return;
    const long each = (fill[i].bytes + PIECE - 1) / PIECE;
    char *const to = fill[i].to + piece / each * fill[i].step + piece % each * PIECE;
    piece %= each;
    const long end = min(fill[i].bytes - piece * PIECE, PIECE);
    const unsigned v = (unsigned)fill[i].value;
#pragma clang loop unroll_count(4)
    for (long at = t * 16; at < end; at += NT * 16) *(v4 *)(to + at) = v4{v, v, v, v};
    return;
  }
  const size_t g = blockIdx.x;
  int each = 0;
  asm volatile("" : "+v"(each));
  const unsigned long shard = (unsigned long)a.shards[min(t % 32, a.ranks - 1)];
  const f4 w[4] = {a.weight[t * 2], a.weight[t * 2 + 1], a.weight[(NT + t) * 2], a.weight[(NT + t) * 2 + 1]};
  const int id = __builtin_amdgcn_readfirstlane(a.ids[g + each]);
  const bool known = id >= 0 && id < a.tokens * a.ranks;
  const int rank = known ? id / a.tokens : 0;
  const unsigned long base = (unsigned long)(unsigned)__builtin_amdgcn_readlane((int)(shard >> 32), rank) << 32 | (unsigned)__builtin_amdgcn_readlane((int)shard, rank);
  const v4 *row = (const v4 *)base + (size_t)(known ? id % a.tokens : 0) * (H / 8);
  const v4 p0 = row[t], p1 = row[NT + t];
  const unsigned d[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float x[16];
#pragma unroll
  for (int k = 0; k < 8; k++) x[2 * k] = known ? lo(d[k]) : 0.f, x[2 * k + 1] = known ? hi(d[k]) : 0.f;
  float r = scale(x, part[0], a.eps);
#pragma unroll
  for (int k = 0; k < 16; k++) x[k] *= r;
  r = scale(x, part[1], a.first_eps);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const size_t at = g * (H / 8) + p * NT + t;
    const f4 u = w[p * 2], v = w[p * 2 + 1];
    const float *y = x + p * 8;
    a.stream[at * 2] = f4{y[0], y[1], y[2], y[3]}, a.stream[at * 2 + 1] = f4{y[4], y[5], y[6], y[7]};
    a.out[at] = v4{pack(y[0] * r * u.x, y[1] * r * u.y), pack(y[2] * r * u.z, y[3] * r * u.w), pack(y[4] * r * v.x, y[5] * r * v.y), pack(y[6] * r * v.z, y[7] * r * v.w)};
  }
}
"""
).replace("FILLS_", str(FILLS)).replace("PIECE_", str(PIECE))


def stretches(x: torch.Tensor) -> tuple[int, int, int]:
    """`x` as stretches of memory: their number, distance and size in bytes."""
    inner = x.dim()
    while inner and x.stride(inner - 1) == x[(0,) * inner].numel():
        inner -= 1
    size = x[(0,) * inner].nbytes
    outer = [(n, x.stride(i) * x.element_size()) for i, n in enumerate(x.shape[:inner]) if n > 1]
    count = 1
    for n, step in reversed(outer):
        assert step == outer[-1][1] * count, "stretches at uneven distances"
        count *= n
    return count, outer[-1][1] if outer else size, size


class StepStart:
    def __init__(self, model) -> None:
        table = model.embed_tokens.weight.data
        group = get_tp_group()
        self.table, self.ranks = table, group.world_size
        self.addresses = map_tensor(table, group.cpu_group, table.device)
        self.eps = model.tok_embeddings_norm.variance_epsilon
        first = model.layers[0].self_attn.pre_qkv_proj_norm
        weight = first.weight.detach().float()
        self.weight = weight + first.fused_gain_center if first.fused_gain_center else weight
        self.first_eps = first.variance_epsilon
        self.fn = function(_SOURCE, "step_start", table.device.index)
        chiplets.prepare(table.device)

    def refusal(self, model, rows: int) -> str | None:
        if not torch.cuda.is_current_stream_capturing():
            return "a step that is not recorded"
        return None if 0 < rows <= MAX_ROWS else "many rows"

    def __call__(self, ids, fills) -> tuple[torch.Tensor, Rows]:
        assert ids.dtype == torch.int32 and ids.is_contiguous() and len(fills) <= FILLS
        n, device = ids.shape[0], ids.device
        stream = torch.empty(n, H, dtype=torch.float32, device=device)
        out = torch.empty(n, H, dtype=torch.bfloat16, device=device)
        tensors = (ids, self.addresses, self.weight, stream, out)
        numbers = (n, self.table.shape[0], self.ranks, len(fills), self.eps, self.first_eps)
        args = struct.pack("<5Q4i2f", *(t.data_ptr() for t in tensors), *numbers)
        groups = n
        for x, value in fills:
            count, step, size = stretches(x)
            assert size % 16 == 0 and x.data_ptr() % 16 == 0
            args += struct.pack("<5q", x.data_ptr(), size, value & 0xFFFFFFFF, count, step)
            groups += -(-size // PIECE) * count
        args += bytes(40 * (FILLS - len(fills)))
        launch(self.fn, args, groups, 512, device)
        logger.info_once("Muse start: %d fills, %d workgroups for them", len(fills), groups - n)
        return stream, Rows(out)


def prepare(model, stages) -> StepStart | None:
    table = model.embed_tokens.weight.data
    norm, first = model.tok_embeddings_norm, model.layers[0].self_attn.pre_qkv_proj_norm
    if table.dtype != torch.bfloat16 or table.shape[1] != H or not table.is_contiguous():
        return None
    if norm.has_weight or not first.has_weight or first.applies_weight_before_norm:
        return None
    return StepStart(model)
