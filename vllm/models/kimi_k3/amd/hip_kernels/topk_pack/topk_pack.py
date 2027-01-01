# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-2048 of each row of the DSA prefill, packed for the DCP merge, with the HIP kernels in topk_pack.hip.

top_k_and_pack gives what pack_dcp_candidates makes from the ids of top_k_per_row_prefill:
one int64 per winner, score in the high word and ~global id in the low word. The order of
a row is free, as the order of the ids of the top-k. The ids themselves are not written:
the merge overwrites them. None: the caller must run the two installed functions.
"""

import ctypes
import functools
import os

import torch
from aiter.ops.triton.utils._triton import arch_info

K = 2048
MIN_WIDTH, MAX_WIDTH = (
    1,
    524288,
)  # tested range. Never slower than the installed pair in it
# 8 waves per row up to FEW_ROWS rows, and up to LONG_ROWS rows with at least LONG scores, else 4. Speed only
FEW_ROWS, LONG_ROWS, LONG = 450, 2048, 98304
RANK, RANK_LONG = (
    1.41,
    1.65,
)  # the first threshold lets about RANK * K scores of a row pass. Speed only


class _Args(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("logits", "starts", "ends", "out")),
        ("stride", ctypes.c_int64),
        ("rows", ctypes.c_int),
        ("margin", ctypes.c_float),
        ("rank", ctypes.c_int),
        ("world", ctypes.c_int),
        ("times", ctypes.c_void_p),
    ]


@functools.cache
def _flydsl():
    """AITER's module if the kernel runs from there, else None."""
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

    if not flydsl_kernel("topk_pack"):
        return None
    from aiter.ops.flydsl import topk_prefill_gfx1250

    return topk_prefill_gfx1250


@functools.cache
def _launcher(waves, planar=False):
    here = os.path.dirname(os.path.abspath(__file__))
    name = f"libtopk_pack_{'planar_' if planar else ''}w{waves}.so"
    launch = ctypes.CDLL(os.path.join(here, name)).launch_topk_pack
    launch.argtypes = [ctypes.c_int, ctypes.POINTER(_Args), ctypes.c_void_p]
    launch.restype = None
    return launch


@functools.cache
def load():
    # Resolve both functions during warm-up, before any graph capture.
    if (fly := _flydsl()) is not None:
        return fly.preload_topk_prefill(("packed", "planar"))
    _launcher(8)
    return _launcher(4)


def _waves(rows, width):
    # With 8 waves 1,024 rows are at work at once, with 4 waves 2,048.
    return 8 if rows <= FEW_ROWS or (rows <= LONG_ROWS and width >= LONG) else 4


def _fits(logits, starts, ends):
    """The kernel can use these tensors."""
    if logits.dim() != 2 or logits.dtype != torch.float32:
        return False
    rows, width = logits.shape
    if not (0 < rows < 1 << 24 and MIN_WIDTH <= width <= MAX_WIDTH):
        return False
    if logits.stride(1) != 1 or logits.stride(0) < width:
        return False
    for t in (starts, ends):
        if t.dtype != torch.int32 or t.shape != (rows,) or not t.is_contiguous():
            return False
    if any(t.is_neg() or t.device != logits.device for t in (logits, starts, ends)):
        return False
    # The stream rounds the row start down to 128 B and its final load up to 16 B.
    storage = logits.untyped_storage()
    end = logits.data_ptr() + ((rows - 1) * logits.stride(0) + width) * 4
    return (
        logits.data_ptr() & ~127 >= storage.data_ptr()
        and (end + 15) & ~15 <= storage.data_ptr() + storage.nbytes()
        and logits.is_cuda
        and logits.device.index == torch.cuda.current_device()
        and arch_info.get_arch() == "gfx1250"
    )


def takes(logits, row_starts, row_ends, k, rank, world_size, interleave):
    """This kernel does the call. It is faster than the installed kernels at any size."""
    if (fly := _flydsl()) is not None:
        return fly.takes_topk_prefill_pack(
            logits, row_starts, row_ends, k, rank, world_size, interleave
        )
    return (
        k == K
        and interleave == 1
        and 0 <= rank < world_size
        and 1 < world_size <= 64
        and row_starts is not None
        and _fits(logits, row_starts, row_ends)
    )


def top_k_and_pack(
    logits, row_starts, row_ends, k, rank, world_size, interleave, planar=False
):
    """int64 [rows, k] for the all-gather of the DCP merge, or None.

    planar: int32 [2, rows, k] instead, the high words (scores), then the low words.

    Callers must supply 0 <= start <= end <= width for every row, as for the top-k.
    """
    if (fly := _flydsl()) is not None:
        return fly.try_topk_prefill_pack(
            logits, row_starts, row_ends, k, rank, world_size, interleave, planar
        )
    if not takes(logits, row_starts, row_ends, k, rank, world_size, interleave):
        return None
    rows, width = logits.shape
    if planar:
        packed = torch.empty((2, rows, K), dtype=torch.int32, device=logits.device)
    else:
        packed = torch.empty((rows, K), dtype=torch.int64, device=logits.device)
    args = _Args(
        *(t.data_ptr() for t in (logits, row_starts, row_ends, packed)),
        logits.stride(0),
        rows,
        RANK_LONG if width > 200000 else RANK,
        rank,
        world_size,
        None,
    )
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    _launcher(_waves(rows, width), planar)(0, ctypes.byref(args), stream)
    return packed
