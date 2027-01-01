# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 pack of the queries of the sparse MLA prefill, with AITER's FlyDSL kernel or the
HIP kernel in qpack.hip (see flydsl_kernel).

k3_mla_640_q_pack has the call and the result bytes of the installed function in
aiter.ops.triton.quant.fused_mxfp8_quant. The kernels do contiguous BF16 q_nope
and a BF16 q_pe. The installed function does the rest.
"""

import ctypes
import functools
import os

import torch
from aiter.ops.triton.quant.fused_mxfp8_quant import k3_mla_640_q_pack as _installed
from aiter.ops.triton.utils._triton import arch_info

from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

NOPE, ROPE, RECORD = 512, 64, 640
# HIP kernel only: with fewer records (rows x heads) the installed one is up to 1 us faster
FEW = 20000
BATCHES = 1  # batches of 4 records per wave
LDS = 11000  # only limits the waves per CU to 29


class _Args(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("nope", "rope", "out")),
        ("rope_stride", ctypes.c_int64),
        ("records", ctypes.c_int),
    ]


@functools.cache
def _flydsl():
    """AITER's kernel, compiled and loaded: a graph capture must not compile."""
    from aiter.ops.flydsl import k3_mla_640_q_pack_gfx1250 as flydsl

    flydsl.preload_k3_mla_640_q_pack()
    return flydsl


@functools.cache
def load():
    if flydsl_kernel("q_pack"):
        return _flydsl()
    here = os.path.dirname(os.path.abspath(__file__))
    launch = ctypes.CDLL(os.path.join(here, "libqpack.so")).launch_qpack
    launch.argtypes = [
        ctypes.POINTER(_Args),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    launch.restype = None
    return launch


def _fits(q_nope, q_pe, out):
    rows = q_nope.numel() // NOPE
    if q_nope.dtype != torch.bfloat16 or q_pe.dtype != torch.bfloat16:
        return False
    if q_nope.dim() < 1 or q_nope.shape[-1] != NOPE or q_pe.numel() != rows * ROPE:
        return False
    if not FEW <= rows < 1 << 26 or not q_nope.is_contiguous():
        return False
    if q_nope.is_neg() or q_pe.is_neg():
        return False
    if out is not None:
        if out.shape != (*q_nope.shape[:-1], RECORD) or out.dtype != torch.uint8:
            return False
        if not out.is_contiguous() or out.device != q_nope.device:
            return False
    return (
        q_nope.is_cuda
        and q_nope.device == q_pe.device
        and q_nope.device.index == torch.cuda.current_device()
        and arch_info.get_arch() == "gfx1250"
    )


def _apart(a, a_bytes, b, b_bytes):
    return a + a_bytes <= b or b + b_bytes <= a


def k3_mla_640_q_pack(q_nope, q_pe, out=None):
    """Pack bf16 q_nope [..., 512] and q_pe [..., 64] into uint8 [..., 640] records."""
    if flydsl_kernel("q_pack"):
        return _flydsl().k3_mla_640_q_pack(q_nope, q_pe, out)
    if not _fits(q_nope, q_pe, out):
        return _installed(q_nope, q_pe, out)
    rows = q_nope.numel() // NOPE
    rope = q_pe.reshape(rows, ROPE)
    if rope.stride(1) != 1:
        rope = rope.contiguous()
    pitch = rope.stride(0) * 2 if rows > 1 else ROPE * 2
    if out is None:
        res = torch.empty(
            (*q_nope.shape[:-1], RECORD), dtype=torch.uint8, device=q_nope.device
        )
    else:
        res = out
        ends = (rows - 1) * pitch + ROPE * 2
        if not (
            _apart(out.data_ptr(), rows * RECORD, q_nope.data_ptr(), rows * NOPE * 2)
            and _apart(out.data_ptr(), rows * RECORD, rope.data_ptr(), ends)
        ):
            return _installed(q_nope, q_pe, out)
    args = _Args(q_nope.data_ptr(), rope.data_ptr(), res.data_ptr(), pitch, rows)
    stream = torch.cuda.current_stream(q_nope.device).cuda_stream
    load()(ctypes.byref(args), BATCHES, LDS, stream)
    return res
