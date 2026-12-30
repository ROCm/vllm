# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How a launch beside a prefill exchange waits for its rows: a tag for each row, equal to the
number of the launch that writes it. `WAIT_ROWS` for HIP, `wait_rows` for Gluon."""

import ctypes
import struct
from collections import OrderedDict
from typing import NamedTuple

import torch

from vllm.triton_utils import gl, gluon

from .boundary_gfx1250 import WORLD, _check, _hip

QKV_TILE_ROWS = 128
DEADLINE_TICKS = 6_000_000_000


class Arriving(NamedTuple):
    """Addresses on this GPU, and the number that the tags of all `rows` rows will carry."""

    tags: int
    number: int
    stop: int
    rows: int


WAIT_ROWS = r"""
__device__ inline void wait_rows(const unsigned *tags, unsigned number, const unsigned long long *stop, int first, int end) {
  const int l = threadIdx.x & 31;
  unsigned long long t0 = 0;
  for (int at = first; at < end; at += 32)
    for (unsigned looks = 1;; looks++) {
      const unsigned v = at + l < end ? __hip_atomic_load(tags + at + l, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) : number;
      if (!__builtin_amdgcn_ballot_w32(v != number)) break;
      if (looks & 255) continue;
      const unsigned long long now = wall_clock64();
      if (!t0) t0 = now;
      const unsigned long long halt = __hip_atomic_load(stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      if (__builtin_amdgcn_readfirstlane((int)halt) || now - t0 > %dull) asm volatile("s_trap 2" : : : "memory");
    }
}
""" % DEADLINE_TICKS


@gluon.jit
def wait_rows(
    tags_ptr,
    number,
    stop_ptr,
    first,
    ROWS: gl.constexpr,
    end,
    LIMIT: gl.constexpr,
):
    rows = first + gl.arange(0, ROWS, layout=gl.BlockedLayout([1], [32], [4], [0]))
    looks = 0
    start = (looks * 0).to(gl.int64)
    late = 1
    while late > 0:
        tags = gl.load(tags_ptr + rows, mask=rows < end, other=number, volatile=True)
        late = gl.sum((tags != number).to(gl.int32), axis=0)
        looks += 1
        if (late > 0) & (looks % 256 == 0):
            now = gl.inline_asm_elementwise(
                "s_sendmsg_rtn_b64 $0, 0x83\n\ts_wait_kmcnt 0x0",
                "=s,v",
                [looks],
                dtype=gl.int64,
                is_pure=False,
                pack=1,
            )
            if start == 0:
                start = now
            halt = gl.load(stop_ptr, volatile=True)
            if (halt != 0) | (now - start > LIMIT):
                gl.inline_asm_elementwise(
                    "s_trap 2\n\tv_mov_b32 $0, 0",
                    "=v,v",
                    [looks],
                    dtype=gl.int32,
                    is_pure=False,
                    pack=1,
                )


_orders: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()


def order_is_there(rows: int, tile: int, device: torch.device) -> bool:
    return (rows, tile, device) in _orders


def ready_order(rows: int, tile: int, device: torch.device) -> torch.Tensor:
    """Tiles of `tile` rows, those whose last row gets ready first in front."""
    key = rows, tile, device
    if key in _orders:
        _orders.move_to_end(key)
        return _orders[key][1]
    share = -(-rows // WORLD)

    def ready(i: int) -> int:
        first, end = i * tile, min(rows, (i + 1) * tile)
        whole = first // share != (end - 1) // share
        return share - 1 if whole else (end - 1) % share

    order = sorted(range(-(-rows // tile)), key=lambda i: (ready(i), i))
    host = torch.tensor(order, dtype=torch.int32).pin_memory()
    _orders[key] = host, host.to(device, non_blocking=True)
    if len(_orders) > 256:
        _orders.popitem(last=False)
    return _orders[key][1]


def packed(values: list[tuple[str, int | float]]) -> bytes:
    """Kernel arguments as (struct format, value), each at a multiple of its size."""
    out = b""
    for form, value in values:
        item = struct.pack("<" + form, value)
        out += b"\0" * (-len(out) % len(item)) + item
    return out


def launch_beside(
    function: int,
    groups: int,
    threads: int,
    group_memory: int,
    args: bytes,
    device: torch.device,
    barrier: bool = False,
) -> None:
    """Launch without the barrier bit in front (hipExtAnyOrderLaunch), unless `barrier`."""
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * threads, 1, 1, threads, 1, 1)
    any_order = int(not barrier)
    rc = _hip().hipExtModuleLaunchKernel(
        function,
        *grid,
        group_memory,
        stream,
        None,
        ctypes.addressof(extra),
        None,
        None,
        any_order,
    )
    _check(rc, "launch beside the exchange")
