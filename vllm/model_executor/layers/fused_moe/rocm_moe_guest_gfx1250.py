# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Loads the weights of one expert from another GPU's memory for the length of a layer. The expert
is chosen by `rocm_moe_sort_gfx1250`. Off by default."""

import ctypes
import functools
import struct

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH

from . import rocm_moe_down_gfx1250 as down_kernel

GROUPS, _THREADS = 256, 256
VALUES, SCALES, NORM = 16 << 20, 1 << 20, 8192 * 4
UP, DOWN, UP_SCALES, DOWN_SCALES = 0, VALUES, 2 * VALUES, 2 * VALUES + SCALES
ROOM = 2 * (VALUES + SCALES)
UP_DEFINES = ("-DGUESTS=1", f"-DGUEST_UP={UP}ull", f"-DGUEST_UP_SCALE={UP_SCALES}ull")

_SOURCE = (
    CODE_FETCH
    + r"""
#include <hip/hip_runtime.h>
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int vi4 __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) vi4 gi4;
typedef __attribute__((address_space(3))) vi4 li4;
typedef unsigned long long u64;
#define RFL __builtin_amdgcn_readfirstlane
#define RL __builtin_amdgcn_readlane
#define UNROLL _Pragma("unroll")
#define NOUNROLL _Pragma("nounroll")
#ifndef DELAY
#define DELAY(k)
#endif
constexpr int BLOCK = 16384, VALUE_BLOCKS = VALUES / BLOCK, SCALE_BLOCKS = SCALES / BLOCK, NORM_BLOCKS = NORM / BLOCK;
static_assert(VALUES == 1 << 24 && SCALES % BLOCK == 0 && NORM % BLOCK == 0);
extern "C" __global__ __launch_bounds__(256) void bring_guest(const i4 *guest, const u64 *from, char *room, int down, int swap) {
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) vi4 mine[8][1024];
  const int l = threadIdx.x & 31, w = RFL(threadIdx.x >> 5), blocks = VALUE_BLOCKS + SCALE_BLOCKS + (down ? NORM_BLOCKS : 0);
  const u64 at = l < 12 ? from[l] : 0;
  i4 who;
  asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV\n\ts_wait_loadcnt 0x0" : "=&v"(who) : "v"(guest) : "memory");
  const int word = RFL(who.x);
  if (word < 0) return;
  const int e = word & 63, owner = word >> 8 & 3, helper = word >> 16 & 3;
  if (helper != ME) return;
  if (owner == ME) __builtin_trap();
  const auto address = [&](int tensor, int gpu) __attribute__((always_inline)) {
    const int k = tensor * 4 + gpu;
    return (u64)(unsigned)RL((int)at, k) | (u64)(unsigned)RL((int)(at >> 32), k) << 32;
  };
  NOUNROLL for (int i = w * GROUPS + blockIdx.x; i < blocks; i += GROUPS * 8) {
    DELAY(0);
    const int tensor = i < VALUE_BLOCKS ? 0 : i < VALUE_BLOCKS + SCALE_BLOCKS ? 1 : 2;
    const int n = i - (tensor == 0 ? 0 : tensor == 1 ? VALUE_BLOCKS : VALUE_BLOCKS + SCALE_BLOCKS);
    const int there = tensor == 0 && swap ? n ^ (e >> 2 & 1) : n;
    const u64 size = tensor == 0 ? VALUES : tensor == 1 ? SCALES : NORM;
    const char *a = (const char *)address(tensor, owner) + e * size + (u64)there * BLOCK;
    const int in_room = down ? (tensor ? ROOM_DOWN_SCALES : ROOM_DOWN) : tensor ? ROOM_UP_SCALES : ROOM_UP;
    char *b = (tensor == 2 ? (char *)address(tensor, ME) + 64 * size : room + in_room) + (u64)n * BLOCK;
    vi4 *const m = mine[w] + l;
    UNROLL for (int k = 0; k < 32; k++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(a + (k * 32 + l) * 16), (li4 *)(m + k * 32), 0, 16);
    asm volatile("s_wait_asynccnt 0x0" : : : "memory");
    if (l < 6) asm volatile("ds_or_b32 %0, %1" : : "v"((unsigned)(unsigned long)(li4 *)mine[w]), "v"(0) : "memory");
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    DELAY(1);
    UNROLL for (int k = 0; k < 32; k++) __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(b + (k * 32 + l) * 16), (li4 *)(m + k * 32), 0, 24);
    asm volatile("s_wait_asynccnt 0x0" : : : "memory");
  }
}
CODE_END
"""
)
_OPTIONS = ("-mllvm", "-amdgpu-kernarg-preload-count=16")


def defines(rank: int, groups: int = GROUPS) -> tuple[str, ...]:
    return (
        *(f"-DME={rank}", f"-DGROUPS={groups}", "-DCODE_WAVES=8"),
        *(f"-DVALUES={VALUES}", f"-DSCALES={SCALES}", f"-DNORM={NORM}"),
        *(f"-DROOM_UP={UP}", f"-DROOM_UP_SCALES={UP_SCALES}"),
        *(f"-DROOM_DOWN={DOWN}", f"-DROOM_DOWN_SCALES={DOWN_SCALES}"),
    )


@functools.cache
def _function(device: int, rank: int, groups: int, more: tuple[str, ...]) -> ctypes.c_void_p:
    options = (*_OPTIONS, *defines(rank, groups), *more)
    return down_kernel.load_kernel(_SOURCE, "bring_guest", options)


class Loader:

    layout = struct.Struct("<3Q2i")

    def __init__(
        self,
        rank: int,
        addresses: torch.Tensor,
        room: torch.Tensor,
        near: bool,
        more: tuple[str, ...] = (),
        groups: int = GROUPS,
    ) -> None:
        assert addresses.shape == (2, 3, 4) and addresses.dtype == torch.int64
        assert addresses.is_contiguous() and room.numel() * room.itemsize == ROOM
        self.addresses, self.room, self.near = addresses, room, near
        self.down_weights = room[DOWN : DOWN + VALUES], room[DOWN_SCALES : DOWN_SCALES + SCALES]
        self.groups = groups
        self.function = _function(room.device.index, rank, groups, more)

    def __call__(self, guest: torch.Tensor, down: bool, barrier: bool) -> None:
        from vllm.models.ergo.amd.ops.row_tags_gfx1250 import launch_beside

        pointers = guest, self.addresses[int(down)], self.room
        args = self.layout.pack(*(t.data_ptr() for t in pointers), down, self.near)
        launch_beside(self.function, self.groups, _THREADS, 0, args, self.room.device, barrier)
