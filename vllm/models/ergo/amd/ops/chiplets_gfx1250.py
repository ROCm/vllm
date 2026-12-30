# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One empty launch in front of launches that are to overlap."""

import ctypes
import functools

import torch

from .boundary_gfx1250 import _check, _hip, compile_hip

_SOURCE = r"""
#include <hip/hip_runtime.h>
extern "C" __global__ __launch_bounds__(32) void nothing(int *p) { if (p) *p = 0; }
"""


@functools.cache
def _function(device: int) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(_hip().hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    _check(_hip().hipModuleGetFunction(ctypes.byref(fn), module, b"nothing"), "nothing")
    return fn


def prepare(device: torch.device) -> None:
    _function(device.index)


def let_all_chiplets_overlap(device: torch.device) -> None:
    args = ctypes.create_string_buffer(8)
    size = ctypes.c_size_t(8)
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(args), 2, ctypes.addressof(size), 3)
    grid, stream = (32, 1, 1, 32, 1, 1), torch.cuda.current_stream(device).cuda_stream
    rc = _hip().hipExtModuleLaunchKernel(
        _function(device.index), *grid, 0, stream, None, ctypes.addressof(extra), None, None, 1
    )
    _check(rc, "empty launch")
