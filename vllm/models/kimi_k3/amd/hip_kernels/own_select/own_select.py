# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ctypes wrapper for own_select.hip: own_select(keys, ids, out, me)."""

import ctypes
import functools
import os

import torch

K = 2048
DEFAULT_MARGINS = {2: 140, 4: 140, 8: 88}


class _Args(ctypes.Structure):
    _fields_ = [
        ("keys", ctypes.c_void_p),
        ("ids", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("k_rank_stride", ctypes.c_int64),
        ("k_row_stride", ctypes.c_int64),
        ("id_row_stride", ctypes.c_int64),
        ("out_row_stride", ctypes.c_int64),
        ("rows", ctypes.c_int),
        ("me", ctypes.c_int),
        ("ranks", ctypes.c_int),
        ("margin", ctypes.c_int),
    ]


@functools.cache
def _flydsl():
    """AITER's module if the kernel runs from there, else None."""
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

    if not flydsl_kernel("own_select"):
        return None
    from aiter.ops.flydsl import dcp_own_select_gfx1250

    dcp_own_select_gfx1250.preload_dcp_own_select()
    return dcp_own_select_gfx1250


@functools.cache
def load():
    # Compile AITER's kernels during warm-up, before any graph capture.
    _flydsl()
    lib = ctypes.CDLL(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "libown_select.so")
    )
    lib.launch_own.argtypes = [ctypes.POINTER(_Args), ctypes.c_void_p]
    lib.launch_own.restype = None
    return lib


def _span(t: torch.Tensor):
    end = (
        t.data_ptr()
        + (sum((s - 1) * st for s, st in zip(t.shape, t.stride())) + 1)
        * t.element_size()
    )
    return t.data_ptr(), end


def _disjoint(a: torch.Tensor, b: torch.Tensor) -> bool:
    a0, a1 = _span(a)
    b0, b1 = _span(b)
    return a1 <= b0 or b1 <= a0


def own_select(
    keys: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, me: int, margin: int = 0
) -> None:
    """Select own-rank top-2048 winners in place from rank-major int32 keys [R, M, 2048] and own low words [M, 2048]."""
    if (fly := _flydsl()) is not None and fly.try_dcp_own_select(keys, ids, out, me):
        return
    assert keys.dim() == 3 and ids.dim() == 2 and out.dim() == 2
    R, M, width = keys.shape
    assert R in (2, 4, 8) and 0 <= me < R and 0 < M < (1 << 24) and width == K
    assert 0 <= margin <= 1024, f"margin out of range [0, 1024]: {margin}"
    assert ids.shape == (M, K) and out.shape == (M, K)
    assert keys.dtype == ids.dtype == out.dtype == torch.int32
    assert keys.is_cuda and ids.device == keys.device and out.device == keys.device
    assert not (keys.is_neg() or ids.is_neg() or out.is_neg())
    assert keys.stride(2) == 1 and ids.stride(1) == 1 and out.stride(1) == 1
    assert keys.stride(1) >= K and ids.stride(0) >= K and out.stride(0) >= K
    assert keys.stride(0) >= M * keys.stride(1)
    assert (keys.data_ptr() | ids.data_ptr() | out.data_ptr()) % 16 == 0
    assert (keys.stride(0) % 4 == 0) and (keys.stride(1) % 4 == 0)
    assert (ids.stride(0) % 4 == 0) and (out.stride(0) % 4 == 0)
    assert _disjoint(out, keys) and _disjoint(out, ids), (
        "out must be disjoint from keys and ids"
    )
    args = _Args(
        keys.data_ptr(),
        ids.data_ptr(),
        out.data_ptr(),
        keys.stride(0) * 4,
        keys.stride(1) * 4,
        ids.stride(0) * 4,
        out.stride(0) * 4,
        M,
        me,
        R,
        margin,
    )
    load().launch_own(
        ctypes.byref(args), torch.cuda.current_stream(out.device).cuda_stream
    )
