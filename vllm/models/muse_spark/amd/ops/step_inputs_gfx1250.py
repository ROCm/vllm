# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inputs of a decode step in one launch: positions, lengths, tokens from the last samples and
drafts, block tables and cache slots."""

import struct

import numpy as np
import torch

from vllm.models.ergo.amd.ops.markov_gfx1250 import function, launch

MAX_REQS = 64
MAX_ROWS = 8

_SOURCE = r"""
#include <hip/hip_runtime.h>
struct Req { int slot, start, len, pad; };
struct Args {
  const int *computed; const long long *last, *drafts;
  int *ids; long long *pos; int *lens;
  const int *const *from; int *const *to; const long long *widths;
  const int *blocks, *sizes, *reach; const bool *mapped;
  long long *slots;
  int blocks_stride, slots_stride, tokens, most_tokens, most_reqs, reqs, rows, kinds;
  Req req[64];
};
extern "C" __global__ __launch_bounds__(512) void step_inputs(Args a) {
  const auto *const reqs = (const __attribute__((address_space(4))) Req *)((const __attribute__((address_space(4))) char *)__builtin_amdgcn_kernarg_segment_ptr() + __builtin_offsetof(Args, req));
  const int t = threadIdx.x, k = blockIdx.x % a.kinds, me = blockIdx.x / a.kinds;
  long long *const slots = a.slots + (size_t)k * a.slots_stride;
  if (me >= a.rows) {
#pragma clang loop unroll(disable)
    for (int i = a.tokens + t; i < a.most_tokens; i += 512) slots[i] = -1;
    if (!k && t >= a.reqs && t < a.most_reqs) a.lens[t] = 0;
    return;
  }
  const int width = (int)a.widths[k];
  int *const to = a.to[k] + (size_t)me * width;
  if (me >= a.reqs) {
#pragma clang loop unroll(disable)
    for (int i = t; i < width; i += 512) to[i] = 0;
    return;
  }
  const int slot = reqs[me].slot, start = reqs[me].start, len = reqs[me].len;
  const int first = a.computed[slot], size = a.sizes[k], reach = a.reach[k], n = a.blocks[(size_t)k * a.blocks_stride + slot];
  const int *const from = a.from[k] + (size_t)slot * width;
  const int gone = reach > 0 ? max(first - reach, 0) / size : 0;
#pragma clang loop unroll(disable)
  for (int i = t; i < n; i += 512) to[i] = i >= gone ? from[i] : 0;
  if (t >= len) return;
  const int p = first + t;
  slots[start + t] = a.mapped[k] ? (long long)from[p / size] * size + p % size : -1;
  if (k) return;
  a.pos[start + t] = p;
  a.ids[start + t] = (int)(t ? a.drafts[(size_t)slot * 7 + t - 1] : a.last[slot]);
  if (!t) a.lens[me] = first + len;
}
"""


class StepInputs:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.fn = function(_SOURCE, "step_inputs", device.index)
        self.rows = torch.arange(MAX_REQS * MAX_ROWS, dtype=torch.int64, device=device)

    @staticmethod
    def takes(requests, buffers, tables) -> bool:
        kinds = [
            *((x, torch.int32) for x in (requests.num_computed_tokens.gpu, buffers.input_ids)),
            *((x, torch.int64) for x in (requests.last_sampled_tokens, requests.draft_tokens)),
            *((x, torch.int64) for x in (buffers.positions, tables.slot_mappings)),
            *((x, torch.int32) for x in (buffers.seq_lens, tables.num_blocks.gpu)),
        ]
        return (
            all(x.dtype == kind for x, kind in kinds)
            and requests.draft_tokens.shape[1] == MAX_ROWS - 1
            and requests.draft_tokens.is_contiguous()
            and tables.cp_size == 1
            and tables.num_kv_cache_groups > 0
        )

    def __call__(self, requests, buffers, tables, slots, starts, tokens_padded, reqs_padded):
        n, tokens = len(slots), int(starts[-1])
        rows = max(reqs_padded, tables._num_dirty_rows)
        tables._num_dirty_rows = n
        kinds = tables.num_kv_cache_groups
        blocks = tables.num_blocks.gpu
        tensors = (requests.num_computed_tokens.gpu, requests.last_sampled_tokens)
        tensors += (requests.draft_tokens, buffers.input_ids, buffers.positions, buffers.seq_lens)
        tensors += (tables.block_table_ptrs, tables.input_block_table_ptrs)
        tensors += (tables.block_table_strides, blocks, tables.block_sizes_tensor)
        tensors += (tables.sliding_window_reach, tables.slot_mapping_enabled, tables.slot_mappings)
        numbers = (blocks.stride(0), tables.slot_mappings.stride(0), tokens)
        numbers += (tables.slot_mappings.shape[1], buffers.seq_lens.shape[0], n, rows, kinds)
        args = struct.pack("<14Q8i", *(x.data_ptr() for x in tensors), *numbers)
        table = np.zeros((MAX_REQS, 4), dtype=np.int32)
        table[:n, 0], table[:n, 1], table[:n, 2] = slots, starts[:-1], np.diff(starts)
        launch(self.fn, args + table.tobytes(), kinds * (rows + 1), 512, self.device)
        out = tuple(bt[:reqs_padded] for bt in tables.input_block_tables)
        return self.rows[:tokens], (out, tables.slot_mappings[:, :tokens_padded])
