# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional packed-query DCP4 sparse MLA prefill, gfx1250.

The caller supplies the same valid compact CSR stream as AITER with has_invalid=False.
For the DCP4 path, slots already address physical 640-byte KV records. No conversion,
host read of indices, workspace or synchronization is required. LSE uses the FP32
softmax sum. PV uses the matching sum of its rounded BF16 probabilities.
"""

import ctypes
import functools
import math
import os

import torch
from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd as _stock
from aiter.ops.triton.utils._triton import arch_info

_P = ctypes.c_void_p


class _Args(ctypes.Structure):
    _fields_ = [
        *((n, _P) for n in ("q", "kv", "idx", "indptr", "out", "lse")),
        *((n, ctypes.c_int) for n in ("rows", "slots", "lbs", "blk_rows", "tot_rows")),
        ("scale", ctypes.c_float),
    ]


@functools.cache
def load():
    root = os.path.dirname(os.path.abspath(__file__))
    launch = ctypes.CDLL(os.path.join(root, "libsm97.so")).launch_sm96
    launch.argtypes = [ctypes.POINTER(_Args), _P]
    launch.restype = None
    return launch


_OPTIONS = {
    "kv_format": "fp8_k3_mla_640",
    "return_lse": True,
    "has_invalid": False,
    "skip_reduce": False,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64,
    "dot_precision": "bf16",
}
_NONE = {
    "kv_scale",
    "q_scale",
    "attn_sink",
    "extra_kv",
    "extra_indptr",
    "extra_indices",
    "extra_kv_scale",
    "inv_rope_positions",
    "inv_rope_cos_sin_cache",
    "out_mxfp8",
    "req_topk",
}


MAX_ROWS = 8192  # the kernel reads at most 16 blocks of 16 row lengths per lane

# A row is the work of one workgroup. AITER splits the keys of a row, which wins for few rows: with about 512 keys (4 ranks) up
# to 8 rows (8 rows 11.4 us there, 12.0 us here, 9 rows 12.8 and 11.9), with 2,048 keys up to 23 (1 row 18 and 26, 24 rows 30 and 28).
FEW_ROWS, SPLIT_ROWS, SPLIT_KEYS = 9, 24, 1024


def _fits(q, kv, ip, idx, scale, opts):
    if not isinstance(q, torch.Tensor) or not q.is_cuda or q.ndim != 3:
        return False
    if (
        not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or not 0 < scale <= 1
    ):
        return False
    if any(opts.get(k) != _OPTIONS[k] for k in ("kv_format", "return_lse")):
        return False
    keys = opts.get(
        "keys_per_row"
    )  # what the caller expects per row on this rank, None: unknown
    for key, value in opts.items():
        if key in _OPTIONS:
            if value != _OPTIONS[key]:
                return False
        elif key in _NONE:
            if value is not None:
                return False
        elif key == "kv_splits":
            if value not in (None, 1):
                return False
        elif key not in ("out", "keys_per_row"):
            return False
    out = opts.get("out")
    rows = q.shape[0]
    if rows < FEW_ROWS or rows < SPLIT_ROWS and (keys is None or keys > SPLIT_KEYS):
        return False
    if (
        not 1 <= rows <= MAX_ROWS
        or not isinstance(idx, torch.Tensor)
        or idx.ndim != 1
        or kv.ndim != 3
        or not 0 < kv.shape[0] < 2**31
    ):
        return False
    tensors = (
        (q, (rows, 96, 640), torch.uint8, 16),
        (kv, (kv.shape[0], 1, 640), torch.uint8, 16),
        (ip, (rows + 1,), torch.int32, 4),
        (idx, idx.shape, torch.int32, 4),
        (out, (rows, 96, 512), torch.bfloat16, 16),
    )
    for t, shape, dtype, align in tensors:
        if (
            not isinstance(t, torch.Tensor)
            or t.shape != shape
            or t.dtype != dtype
            or t.device != q.device
            or not t.is_contiguous()
            or t.is_neg()
            or t.data_ptr() % align
        ):
            return False
    lo = out.data_ptr()
    hi = lo + out.numel() * out.element_size()
    for t, *_ in tensors[:-1]:
        beg = t.data_ptr()
        if beg < hi and lo < beg + t.numel() * t.element_size():
            return False
    return (
        q.device.index == torch.cuda.current_device()
        and arch_info.get_arch() == "gfx1250"
    )


@functools.wraps(_stock)
def sparse_mla_fwd(q, kv_buffer, kv_indptr, kv_indices, softmax_scale, **kwargs):
    if not _fits(q, kv_buffer, kv_indptr, kv_indices, softmax_scale, kwargs):
        return _stock(q, kv_buffer, kv_indptr, kv_indices, softmax_scale, **kwargs)
    out = kwargs["out"]
    rows, slots = q.shape[0], kv_buffer.shape[0]
    lse = torch.empty((rows, 96), dtype=torch.float32, device=q.device)
    a = _Args(
        *(x.data_ptr() for x in (q, kv_buffer, kv_indices, kv_indptr, out, lse)),
        rows,
        slots,
        0,
        1,
        slots,
        float(softmax_scale) * 1.4426950408889634,
    )
    load()(ctypes.byref(a), _P(torch.cuda.current_stream(q.device).cuda_stream))
    return out, lse
