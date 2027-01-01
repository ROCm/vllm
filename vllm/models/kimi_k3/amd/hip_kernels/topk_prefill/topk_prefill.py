# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-2048 of each row of the DSA prefill, with the HIP kernel in topk_prefill.hip.

top_k_per_row_prefill has the call and the rules of the installed function in
aiter.ops.triton.topk_prefill: ids relative to the row start in any order, any choice
among equal scores, -0 == +0, NaN lowest, -1 behind a row with fewer than 2,048 scores.
The HIP kernel does k = 2048 with the default flags. The installed function does the
rest.
"""

import ctypes
import functools
import os

import torch
from aiter.ops.triton.topk_prefill import top_k_per_row_prefill as _installed
from aiter.ops.triton.utils._triton import arch_info

K = 2048
# Range with an exact test. The installed function packs 18-bit ids and gives wrong
# rows above 262,144 scores, so the tests use their own oracle.
MAX_WIDTH = 1048576
# 8 waves per row up to FEW_ROWS rows, and up to LONG_ROWS rows with at least LONG scores, else 4. Speed only
FEW_ROWS, LONG_ROWS, LONG = 352, 2048, 98304
RANK, RANK_LONG = (
    1.41,
    1.65,
)  # the first threshold lets about RANK * K scores of a row pass. Speed only


class _Args(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("logits", "starts", "ends", "indices")),
        *((n, ctypes.c_int64) for n in ("stride", "out_stride")),
        ("rows", ctypes.c_int),
        ("rank", ctypes.c_float),
        ("times", ctypes.c_void_p),
    ]


@functools.cache
def _flydsl():
    """AITER's module if the kernel runs from there, else None."""
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

    if not flydsl_kernel("topk_prefill"):
        return None
    from aiter.ops.flydsl import topk_prefill_gfx1250

    return topk_prefill_gfx1250


@functools.cache
def _launcher(wide):
    here = os.path.dirname(os.path.abspath(__file__))
    name = "libtopk_prefill_wide.so" if wide else "libtopk_prefill.so"
    launch = ctypes.CDLL(os.path.join(here, name)).launch_topk
    launch.argtypes = [ctypes.c_int, ctypes.POINTER(_Args), ctypes.c_void_p]
    launch.restype = None
    return launch


@functools.cache
def load():
    # Resolve both functions during warm-up, before any graph capture.
    if (fly := _flydsl()) is not None:
        return fly.preload_topk_prefill(("indices",))
    _launcher(True)
    return _launcher(False)


def _wide(rows, width):
    return rows <= FEW_ROWS or (rows <= LONG_ROWS and width >= LONG)


def _on_gpu(x):
    return (
        x.is_cuda
        and x.device.index == torch.cuda.current_device()
        and arch_info.get_arch() == "gfx1250"
    )


def _bounds_ok(logits, starts, ends, indices):
    # The stream rounds the row start down to 128 B and its final load up to 16 B.
    # Check storage extents without reading any device data.
    storage = logits.untyped_storage()
    start = logits.data_ptr()
    end = start + ((logits.shape[0] - 1) * logits.stride(0) + logits.shape[1]) * 4
    if (start & ~127) < storage.data_ptr() or (
        (end + 15) & ~15
    ) > storage.data_ptr() + storage.nbytes():
        return False
    lo = indices.data_ptr()
    hi = lo + ((indices.shape[0] - 1) * indices.stride(0) + K) * 4
    for tensor in (logits, starts, ends):
        storage = tensor.untyped_storage()
        base = storage.data_ptr()
        if lo < base + storage.nbytes() and base < hi:
            return False
    return True


def _fits(logits, starts, ends, indices):
    """The kernel can use these tensors."""
    if logits.dim() != 2 or indices.dim() != 2:
        return False
    rows, width = logits.shape
    return (
        0 < rows < 1 << 24
        and 0 < width <= MAX_WIDTH
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and starts.dtype == ends.dtype == indices.dtype == torch.int32
        and starts.shape == ends.shape == (rows,)
        and starts.is_contiguous()
        and ends.is_contiguous()
        and indices.shape[0] == rows
        and indices.shape[1] >= K
        and indices.stride(0) >= K
        and indices.stride(1) == 1
        and logits.device == starts.device == ends.device == indices.device
        and not any(t.is_neg() for t in (logits, starts, ends, indices))
        and _bounds_ok(logits, starts, ends, indices)
    )


def takes(logits, row_starts, row_ends, indices, k):
    """This kernel does the call and is faster than AITER's radix top-k.

    The radix kernel spreads a row over the GPU, so it wins with few very long rows.
    """
    if (fly := _flydsl()) is not None:
        return fly.takes_topk_prefill(logits, row_starts, row_ends, indices, k)
    return (
        k == K
        and _fits(logits, row_starts, row_ends, indices)
        and (logits.shape[0] >= 16 or logits.shape[1] <= 524288)
        and _on_gpu(logits)
    )


def top_k_per_row_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    k: int = 2048,
    short_rows_classify: bool = True,
    route_few: bool = True,
    zero_agg: bool = False,
) -> torch.Tensor:
    """Ids of the k largest of logits[r, row_starts[r]:row_ends[r]] into indices[r, :k].

    Callers must supply 0 <= start <= end <= width for every row.
    Host dispatch does not read device-side bounds during graph capture.
    """
    tensors = (logits, row_starts, row_ends, indices)
    flags = (short_rows_classify, route_few, zero_agg)
    default = k == K and flags == (True, True, False)
    if (fly := _flydsl()) is not None:
        if default and fly.try_topk_prefill(*tensors):
            return indices
        return _installed(*tensors, k, *flags)
    if not (default and _fits(*tensors) and _on_gpu(logits)):
        return _installed(*tensors, k, *flags)
    rows, width = logits.shape
    args = _Args(
        *(t.data_ptr() for t in tensors),
        logits.stride(0),
        indices.stride(0),
        rows,
        RANK_LONG if width > 200000 else RANK,
        None,
    )
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    _launcher(_wide(rows, width))(0, ctypes.byref(args), stream)
    return indices
