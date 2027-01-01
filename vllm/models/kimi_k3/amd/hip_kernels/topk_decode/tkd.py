# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode top-2048 per row on gfx1250, one workgroup per row, with AITER's FlyDSL kernel
or the HIP kernel in tkd.hip (see flydsl_kernel and HIP_WIDTH).

Contract of aiter's top_k_per_row_decode(stable=True): ids ascending, equal scores by smallest id,
every NaN above +inf, -0 < +0, padding -1 and -inf, values keep their exact bits.
"""

import ctypes
import functools
import math
import os

import torch

K = 2048
MAX_WIDTH = 524287  # the bitmap over the row needs 128 KB of the 320 KB LDS there, twice that above
MIN_ROWS, MAX_ROWS = 1, 1024
# Rows of at most this many scores always run from tkd.hip. AITER's kernel is slower
# there: 240 rows of 1,000 scores take 2.56 us, 2.34 us here, 1,000 rows of 1,500
# scores 5.71 us and 5.45 us.
HIP_WIDTH = 2048

_PTRS = ("x", "seq", "out", "val")
_INTS = ("stride", "ostride", "vstride", "width", "nn", "rows")


class Args(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_void_p) for n in _PTRS),
        *((n, ctypes.c_int) for n in _INTS),
        ("zs", ctypes.c_float),
        ("zl", ctypes.c_float),
    ]


@functools.cache
def _flydsl():
    """AITER's module if the kernel runs from there, else None."""
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

    if not flydsl_kernel("topk_decode"):
        return None
    from aiter.ops.flydsl import topk_decode_gfx1250

    return topk_decode_gfx1250


def _aiter(logits):
    """AITER's module if this call runs from there, else None."""
    return _flydsl() if logits.dim() == 2 and logits.shape[1] > HIP_WIDTH else None


_libs = {}


def lib(name=None):
    """The library stays loaded, a CUDA graph may replay its kernels."""
    name = name or "libtkd.so"
    if name not in _libs:
        so = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
        for fn in (so.launch_tkd, so.launch_tkd_nop):
            fn.argtypes, fn.restype = [ctypes.POINTER(Args), ctypes.c_void_p], None
        so.tkd_lds.argtypes, so.tkd_lds.restype = [ctypes.c_int], ctypes.c_int
        assert so.tkd_lds(MAX_WIDTH) <= 327680 and so.tkd_abi() == ctypes.sizeof(Args)
        _libs[name] = so
    return _libs[name]


@functools.lru_cache(None)
def _on_gfx1250(index):
    return torch.cuda.get_device_properties(index).gcnArchName.startswith("gfx1250")


def _plain(t, dtype, dim, dev):
    return (
        t.dtype == dtype
        and t.dim() == dim
        and t.device == dev
        and not t.is_neg()
        and not t.is_conj()
    )


def _matrix(t, cols):
    """Rows of `cols` items, 16-byte aligned starts."""
    s, storage = t.stride(0), t.untyped_storage()
    end = t.data_ptr() + 4 * (
        (t.shape[0] - 1) * s + (cols + 3 & ~3)
    )  # loads go up to the next 16 bytes
    return (
        t.stride(1) == 1
        and s % 4 == 0
        and cols <= s < 1 << 30
        and t.data_ptr() % 16 == 0
        and end <= storage.data_ptr() + storage.nbytes()
    )


def takes(logits, next_n, seq_lens, indices, k=K, values=None):
    """True if the kernel can do this call."""
    if (fly := _aiter(logits)) is not None:
        return fly.takes_topk_decode(logits, next_n, seq_lens, indices, k, values)
    dev = logits.device
    if (
        k != K
        or indices is None
        or not isinstance(next_n, int)
        or not 1 <= next_n <= 4096
    ):
        return False
    if not logits.is_cuda or torch.cuda.current_device() != dev.index:
        return False
    if not _on_gfx1250(dev.index):
        return False
    if not _plain(logits, torch.float32, 2, dev) or not _plain(
        seq_lens, torch.int32, 1, dev
    ):
        return False
    rows, width = logits.shape
    if (
        not 0 < rows <= MAX_ROWS
        or not 0 < width <= MAX_WIDTH
        or not _matrix(logits, width)
    ):
        return False
    if not seq_lens.is_contiguous() or seq_lens.numel() < -(-rows // next_n):
        return False
    spans = [
        (
            logits.data_ptr(),
            logits.data_ptr() + 4 * ((rows - 1) * logits.stride(0) + width),
        ),
        (seq_lens.data_ptr(), seq_lens.data_ptr() + 4 * seq_lens.numel()),
    ]
    for t, dtype in ((indices, torch.int32), (values, torch.float32)):
        if t is None:
            continue
        if (
            not _plain(t, dtype, 2, dev)
            or t.shape[0] < rows
            or t.shape[1] < k
            or not _matrix(t, k)
        ):
            return False
        a, b = t.data_ptr(), t.data_ptr() + 4 * ((rows - 1) * t.stride(0) + k)
        if any(p < b and a < q for p, q in spans):
            return False  # overlap
        spans.append((a, b))
    return True


def top_k_per_row_decode(
    logits,
    next_n,
    seq_lens,
    indices,
    k=K,
    values=None,
    zs=4.5,
    zl=8.0,
    name=None,
    nop=False,
):
    """Launch the kernel. False, and nothing launched, for inputs it does not take.

    zs, zl: safety margin of the sampled threshold in sigma, short and long rows. They change the time only.
    """
    if (fly := _aiter(logits)) is not None:
        done = fly.try_topk_decode(logits, next_n, seq_lens, indices, k, values)
        return indices if done else False
    if not takes(logits, next_n, seq_lens, indices, k, values):
        return False
    zs, zl = (min(max(z, 0.0), 64.0) if math.isfinite(z) else 8.0 for z in (zs, zl))
    args = Args(
        *(
            logits.data_ptr(),
            seq_lens.data_ptr(),
            indices.data_ptr(),
            None if values is None else values.data_ptr(),
        ),
        *(
            logits.stride(0),
            indices.stride(0),
            0 if values is None else values.stride(0),
        ),
        *(logits.shape[1], next_n, logits.shape[0], zs, zl),
    )
    so = lib(name)
    (so.launch_tkd_nop if nop else so.launch_tkd)(
        ctypes.byref(args), torch.cuda.current_stream(logits.device).cuda_stream
    )
    return indices


def try_top_k_decode(logits, next_n, seq_lens, indices, k=K, values=None):
    """Entry for the installed wrappers: True if the call is done, False if the installed kernel must do it."""
    if not MIN_ROWS <= logits.shape[0] <= MAX_ROWS:
        return False
    return (
        top_k_per_row_decode(
            logits, next_n, seq_lens, indices, k, values, zs=3.5, zl=6.0
        )
        is not False
    )


def load():
    # Before any graph capture: neither can be done there.
    if (fly := _flydsl()) is not None:
        fly.preload_topk_decode()
    return lib()
