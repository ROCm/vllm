# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Order of an all-gather over an inner dimension, with the HIP kernel in gather_order.hip.

RCCL gathers over dimension 0. The kernel moves the pieces of the ranks to their place in one
launch, 512 bytes per access of a wave, instead of element by element. The bits are the same.
"""

import ctypes
import functools
import math
import os

import torch

LIMIT = 1 << 27  # pieces per launch
SHORTEST = 512  # bytes of a piece: below, a wave is not full


class _Args(ctypes.Structure):
    _fields_ = [
        ("gathered", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("rows", ctypes.c_int64),
        ("ranks", ctypes.c_int),
        ("piece", ctypes.c_int),
    ]


@functools.cache
def load():
    here = os.path.dirname(os.path.abspath(__file__))
    launch = ctypes.CDLL(os.path.join(here, "libgather_order.so")).launch_gather_order
    launch.argtypes = [ctypes.POINTER(_Args), ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def takes(tensor, dim, ranks):
    """True if the kernel can order the gather of this tensor over dim. Only the shape and type decide."""
    if (
        dim <= 0
        or not tensor.numel()
        or not tensor.is_cuda
        or tensor.is_neg()
        or tensor.is_conj()
    ):
        return False
    piece = math.prod(tensor.shape[dim:]) * tensor.element_size()
    rows = math.prod(tensor.shape[:dim])
    return piece % 16 == 0 and SHORTEST <= piece < 1 << 30 and rows * ranks < LIMIT


def ordered(gathered, dim, ranks):
    """gathered [ranks * n0, n1, ..] (over dimension 0) -> the gather over dim. Contiguous, takes() is true."""
    size = (gathered.shape[0] // ranks, *gathered.shape[1:])
    out = gathered.new_empty((*size[:dim], ranks * size[dim], *size[dim + 1 :]))
    if (gathered.data_ptr() | out.data_ptr()) % 16:
        return torch.cat(gathered.chunk(ranks), dim)
    args = _Args(
        gathered.data_ptr(),
        out.data_ptr(),
        math.prod(size[:dim]),
        ranks,
        math.prod(size[dim:]) * gathered.element_size(),
    )
    with torch.cuda.device(gathered.device):
        if error := load()(args, torch.cuda.current_stream().cuda_stream):
            raise RuntimeError(f"gather_order: HIP error {error}")
    return out
