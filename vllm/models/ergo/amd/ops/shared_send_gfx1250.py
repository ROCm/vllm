# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sends the shared expert's partial rows to the ranks that own them, in a launch of its own."""

import ctypes
import functools

import torch

from .boundary_gfx1250 import WORLD, H, _check, _hip, compile_hip
from .chiplets_gfx1250 import let_all_chiplets_overlap
from .row_tags_gfx1250 import launch_beside, packed

GROUPS = 24

_SOURCE = r"""
#include <hip/hip_runtime.h>
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) i4 gi4;
typedef __attribute__((address_space(3))) i4 li4;
constexpr int ROW = 1024, W = 4, WAVES = 16;
#ifndef DELAY
#define DELAY(k)
#endif
extern "C" __global__ __launch_bounds__(WAVES * 32) void shared_send(const v4 *rows, v4 *box0, v4 *box1, v4 *box2, v4 *box3, int me, int n, int tokens) {
  __shared__ v4 room[WAVES * ROW];
  v4 *const box[W] = {box0, box1, box2, box3};
  const int l = threadIdx.x & 31, w = threadIdx.x >> 5;
  v4 *mine = room + w * ROW + l;
  for (int j = blockIdx.x * WAVES + w; j < n * (W - 1); j += gridDim.x * WAVES) {
    const int g = j / (W - 1), o = (me + 1 + j % (W - 1)) % W;
    const size_t token = (size_t)o * n + g;
    if (token >= (size_t)tokens) continue;
    const v4 *from = rows + token * ROW + l;
    v4 *to = box[o] + ((size_t)((W - 1) + (me - o - 1 + W) % W) * MAXN + g) * ROW + l;
#pragma unroll
    for (int i = 0; i < ROW; i += 32) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(from + i), (li4 *)(mine + i), 0, 16);
    asm volatile("s_wait_asynccnt 0x0" : : : "memory");
    if (l < 6) asm volatile("ds_or_b32 %0, %1" : : "v"((unsigned)(unsigned long)(li4 *)(mine - l)), "v"(0) : "memory");
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    DELAY(0);
#pragma unroll
    for (int i = 0; i < ROW; i += 32) __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(to + i), (li4 *)(mine + i), 0, 24);
    asm volatile("s_wait_asynccnt 0x0" : : : "memory");
    DELAY(1);
  }
}
"""


@functools.cache
def _function(device: int, slots: int) -> int:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, flags=(f"-DMAXN={slots}",))
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, b"shared_send")
    _check(rc, "kernel shared_send")
    return fn.value


def prepare(device: torch.device, slots: int) -> None:
    _function(device.index, slots)


def send_shared_rows(
    rows: torch.Tensor, landing: list[int], rank: int, share: int, slots: int
) -> None:
    assert len(landing) == WORLD and rows.shape[1] == H
    device = rows.device
    let_all_chiplets_overlap(device)
    pointers = [("Q", p) for p in (rows.data_ptr(), *landing)]
    args = packed([*pointers, ("i", rank), ("i", share), ("i", rows.shape[0])])
    launch_beside(_function(device.index, slots), GROUPS, 512, 0, args, device, barrier=True)


def launch_values_beside(
    function: int, groups: int, lanes: int, group_memory: int, values: list, device: torch.device
) -> None:
    """`launch_beside` for a remembered Triton launch (`LaunchMemo`)."""
    launch_beside(function, groups, lanes, group_memory, packed(values), device)
