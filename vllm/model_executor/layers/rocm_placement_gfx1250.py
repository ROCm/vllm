# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP text shared by the gfx1250 kernels: maps a workgroup's number to its chiplet and its half
of the L2. The first chiplet is read once, before the first kernel is built."""

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_PROBE = r"""#include <hip/hip_runtime.h>
extern "C" __global__ __launch_bounds__(32) void chiplets(int *out) {
  if (threadIdx.x) return;
  unsigned engine;
  asm volatile("s_sendmsg_rtn_b32 %0, 0x87\n\ts_wait_kmcnt 0x0" : "=s"(engine));
  out[blockIdx.x] = engine >> 16 & 7;
}
"""
_first: int | None = None


def first_chiplet() -> int:
    if _first is None:
        set_first_chiplet(_measure())
    return _first


def set_first_chiplet(first: int) -> None:
    global _first
    if _first not in (None, first):
        raise RuntimeError(f"Kernels may have been built for chiplet {_first} already")
    _first = first
    try:
        from aiter.ops.triton.utils import first_chiplet as aiter
    except ImportError:
        return
    aiter.FIRST_CHIPLET = first


def placement_flags(source: str) -> list[str]:
    """What a kernel text with `PLACEMENT` in it is to be compiled with."""
    return [f"-DFIRST_CHIPLET={first_chiplet()}"] if "FIRST_CHIPLET" in source else []


def _measure() -> int:
    from .fused_moe.rocm_moe_down_gfx1250 import launch_kernel, load_kernel

    groups = 256
    out = torch.full((groups,), -1, dtype=torch.int32, device="cuda")
    launch_kernel(load_kernel(_PROBE, "chiplets"), "<Q", (out.data_ptr(),), groups, 32)
    seen = out.cpu()
    if int(seen.min()) < 0:
        raise RuntimeError("The workgroups' chiplets could not be read")
    first = (seen - torch.arange(groups)) % 8
    if not bool((first == first[0]).all()):
        logger.warning(
            "The placement of workgroups differs from the expected order. Results are the "
            "same, steps can be slower."
        )
    logger.info("Workgroup 0 runs on chiplet %d", int(first[0]))
    return int(first[0])


PLACEMENT = r"""
__device__ inline int by_chiplet(int i) { return (i & ~7) | ((i + FIRST_CHIPLET) & 7); }
__device__ inline int eights_by_half(int i) {
  const int at = by_chiplet(i), in_half = at / 8 * 4 + at % 4;
  return in_half / 8 * 16 + (at >> 2 & 1) * 8 + in_half % 8;
}
"""
