# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP correction of the attention output of the sparse MLA prefill, with the HIP kernels in lse.hip.

correct_attn_out has the call and the result bits of the installed function in
vllm.v1.attention.ops.dcp. The HIP kernels do [B, H, 512] BF16 outputs with H in (48, 96), 2/4/8 ranks
and natural-log lses. The installed function does the rest.
"""

import ctypes
import functools
import os

import torch
from aiter.ops.triton.utils._triton import arch_info

from vllm.v1.attention.ops.dcp import correct_attn_out as _installed

HEADS, DIM, RANKS = (48, 96), 512, (2, 4, 8)
BIG_ROWS = 2200  # 96 heads per wave above this many 96-head rows


class _Args(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("out", "lses", "lse")),
        ("pitch", ctypes.c_int64),
        ("rank", ctypes.c_int),
    ]


@functools.cache
def load():
    here = os.path.dirname(os.path.abspath(__file__))
    launch = ctypes.CDLL(os.path.join(here, "liblse.so")).launch_lse
    launch.argtypes = [
        ctypes.POINTER(_Args),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    launch.restype = None
    return launch


def _fits(out, lses, cp_rank):
    if out.dim() != 3 or lses.dim() != 3:
        return False
    rows, heads, dim = out.shape
    ranks = lses.shape[0]
    if (
        heads not in HEADS
        or ranks not in RANKS
        or dim != DIM
        or lses.shape[1:] != (rows, heads)
    ):
        return False
    if out.dtype != torch.bfloat16 or lses.dtype != torch.float32:
        return False
    if not (0 < rows < 1 << 24 and 0 <= cp_rank < ranks):
        return False
    if (
        not (out.is_contiguous() and lses.is_contiguous())
        or out.is_neg()
        or lses.is_neg()
    ):
        return False
    # in place: the lses must not be a part of the output
    a, b = out.data_ptr(), lses.data_ptr()
    if a % 256 or b % 4 or not (b + lses.numel() * 4 <= a or a + out.numel() * 2 <= b):
        return False
    return (
        out.is_cuda
        and out.device == lses.device
        and out.device.index == torch.cuda.current_device()
        and arch_info.get_arch() == "gfx1250"
    )


def _mode(rows, heads, ranks):
    # Target at least four waves per CU when splitting a small batch.
    work = rows * heads
    if heads == 96 and rows >= BIG_ROWS:
        j = 96
    elif heads == 96 and work >= 32 * 1024:
        j = 32
    elif work >= 8 * 1024:
        j = 8
    elif work >= 4 * 1024:
        j = 4
    elif work >= 2 * 1024:
        j = 2
    else:
        j = 1
    return (ranks << 8) | j


def correct_attn_out(out, lses, cp_rank, ctx, is_lse_base_on_e=True):
    """out[b, h] *= exp(lses[cp_rank, b, h] - logsumexp(lses[:, b, h])), in place.

    Returns (out, lse) with the logsumexp of the ranks.
    """
    o = out.squeeze(1) if out.ndim == 4 and out.shape[1] == 1 else out
    x = lses.squeeze(-1) if lses.ndim == 4 and lses.shape[-1] == 1 else lses
    x = x.squeeze(1) if x.ndim == 4 and x.shape[1] == 1 else x
    if not (is_lse_base_on_e and _fits(o, x, cp_rank)):
        return _installed(out, lses, cp_rank, ctx, is_lse_base_on_e)
    rows, heads, _ = o.shape
    lse = torch.empty(rows, heads, device=o.device, dtype=torch.float32)
    args = _Args(o.data_ptr(), x.data_ptr(), lse.data_ptr(), rows * heads * 4, cp_rank)
    stream = torch.cuda.current_stream(o.device).cuda_stream
    load()(ctypes.byref(args), rows, _mode(rows, heads, x.shape[0]), stream)
    return o, lse
