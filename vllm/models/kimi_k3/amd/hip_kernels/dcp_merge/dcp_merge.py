# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ctypes wrapper of dcp_merge.hip: select_dcp_candidates(gathered, out), same call and the same ids per row as vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm.

The HIP kernel takes 2, 4 or 8 ranks x 2,048 candidates and 2,048 results. Everything else goes to the installed function. No state between launches."""

import ctypes
import functools
import os

import torch
from aiter.ops.triton.utils._triton import arch_info

from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
    select_dcp_candidates as _installed,
)

K = 2048
# Window half-width in sampled keys. R8 doubles the LDS capacity so its
# expected population stays below NB. The exact fallback handles misses.
MARGINS = {2: 70, 4: 70, 8: 70}


class _Args(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("stride", ctypes.c_int64),
        ("ostride", ctypes.c_int64),
        ("rows", ctypes.c_int),
        ("margin", ctypes.c_int),
        ("dbg", ctypes.c_void_p),
    ]


_lib = None


@functools.cache
def _flydsl():
    """AITER's module if the kernel runs from there, else None."""
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

    if not flydsl_kernel("dcp_merge"):
        return None
    from aiter.ops.flydsl import dcp_merge_gfx1250

    dcp_merge_gfx1250.preload_dcp_merge()
    return dcp_merge_gfx1250


def load():
    # Compile AITER's kernels during warm-up, before any graph capture.
    _flydsl()
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "libdcp_merge.so")
        )
        lib.launch_merge.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(_Args),
            ctypes.c_void_p,
        ]
        lib.launch_merge.restype = None
        _lib = lib
    return _lib


def _disjoint(x, out):
    def end(t):
        return (
            t.data_ptr()
            + ((t.shape[0] - 1) * t.stride(0) + t.shape[1]) * t.element_size()
        )

    return end(x) <= out.data_ptr() or end(out) <= x.data_ptr()


def _fits(x, out):
    return (
        x.dim() == out.dim() == 2
        and x.dtype == torch.int64
        and out.dtype == torch.int32
        and x.shape[1] % K == 0
        and x.shape[1] // K in MARGINS
        and out.shape[1] == K
        and x.shape[0] == out.shape[0]
        and x.stride(1) == out.stride(1) == 1
        and x.device == out.device
        and x.is_cuda
        and 0 < x.shape[0] <= 0x7FFFFFFF
        and not (x.is_neg() or out.is_neg())
        and x.stride(0) >= x.shape[1]
        and out.stride(0) >= K
        and x.stride(0) % 2 == 0
        and out.stride(0) % 4 == 0
        and (x.data_ptr() | out.data_ptr()) % 16 == 0
        and _disjoint(x, out)
        and x.device.index == torch.cuda.current_device()
        and arch_info.get_arch() == "gfx1250"
    )


def select_dcp_candidates(gathered: torch.Tensor, out: torch.Tensor) -> None:
    if (fly := _flydsl()) is not None and fly.try_dcp_merge(gathered, out):
        return
    if not _fits(gathered, out):
        return _installed(gathered, out)
    if out.shape[0]:
        ranks = gathered.shape[1] // K
        args = _Args(
            gathered.data_ptr(),
            out.data_ptr(),
            gathered.stride(0),
            out.stride(0),
            out.shape[0],
            MARGINS[ranks],
            None,
        )
        load().launch_merge(
            ranks << 8,
            ctypes.byref(args),
            torch.cuda.current_stream(out.device).cuda_stream,
        )
