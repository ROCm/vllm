# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP score selection and local sparse attention for 2, 4 or 8 ranks, with AITER's
FlyDSL kernels for 4 and 8 ranks or the HIP kernels here (see flydsl_kernel).

Any number of rows, any number of rows per request, any KV page. A row is the
work of three independent workgroups of 32 heads (few rows) or of one workgroup
of 96 heads (many rows), so the row count changes nothing but the grid.

Both entry points operate after gathers. The caller still owns the empty-shard
mask, global LSE correction and head reduce-scatter. Never read device metadata
on the host. The selected slots live in LDS and cannot alias caller buffers.
"""

import ctypes as c
import functools
import math
from pathlib import Path

import torch
from vllm.distributed.parallel_state import get_dcp_world_size_and_rank
from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

_P = c.c_void_p
MAX_ROWS = 512  # two rounds on 256 compute units; with a third one the merge and the sparse kernel of the prefill are as fast
SPLIT_ROWS = (
    256 // 3
)  # up to here three workgroups per row fit the 256 compute units at once
FLYDSL_RANKS = (4, 8)


class _Args(c.Structure):
    _fields_ = [
        *(
            (n, _P)
            for n in [
                "q",
                "kv",
                "scores",
                "local",
                "req",
                "pages",
                "seq",
                "out",
                "lse",
                "debug",
            ]
        ),
        *(
            (n, c.c_int)
            for n in [
                "rows",
                "slots",
                "rank",
                "reqs",
                "maxblocks",
                "btstride",
                "page",
                "phys",
                "prod",
            ]
        ),
        ("scale", c.c_float),
        ("drop", c.c_int),
        ("bf16", c.c_int),
        ("ranks", c.c_int),
        ("inv", c.c_uint),  # set by the launcher
    ]


@functools.cache
def _flydsl(ranks, packed):
    """AITER's kernels, compiled and loaded: a graph capture must not compile."""
    from aiter.ops.flydsl import sparse_mla_decode_gfx1250 as flydsl

    flydsl.preload_sparse_mla_decode(ranks, packed=packed)
    return flydsl


@functools.cache
def load(*, small=False):
    ranks, _ = get_dcp_world_size_and_rank()
    if ranks in FLYDSL_RANKS and flydsl_kernel("sparse_decode"):
        for packed in (False, True):
            _flydsl(ranks, packed)
        return None
    root = Path(__file__).parent
    if small:
        root = root / "small"
    else:
        # Resolve both shared objects in eager warmup before graph capture.
        load(small=True)
    f = c.CDLL(str(root / "libfused.so")).launch_fused
    f.argtypes = [c.POINTER(_Args), _P]
    f.restype = None
    return f


def run(
    q, kv, scores, local, req, pages, rank, page, phys, scale, prod, *, next_n=None
):
    """Return (partial, natural-log LSE) or None if the caller should use stock.

    q: BF16 [ranks, rows, 96 / ranks, 576] with scores [ranks, rows, 2048], or
    with prod packed records [rows, 96, 640] with scores [rows, ranks * 2048].
    req: request of each row.
    next_n: only the persistent stage gives it.
    """
    if (
        not isinstance(q, torch.Tensor)
        or not q.is_cuda
        or scores.ndim != (2 if prod else 3)
    ):
        return None
    ranks = scores.shape[1] // 2048 if prod else scores.shape[0]
    m = q.shape[0] if prod else q.shape[1] if q.ndim == 4 else 0
    if (
        ranks not in (2, 4, 8)
        or not 1 <= m <= MAX_ROWS
        or not isinstance(page, int)
        or page < 2
    ):
        return None
    if ranks in FLYDSL_RANKS and flydsl_kernel("sparse_decode"):
        flydsl = _flydsl(ranks, bool(prod))
        args = (q, kv, scores, local, req, pages, rank, page, phys, scale)
        if not flydsl.takes_sparse_mla_decode(*args):
            return None
        # Only the persistent stage leaves out keys without a page.
        return flydsl.sparse_mla_decode(*args, drop=next_n is not None, checked=True)
    i32, u8, bf16 = torch.int32, torch.uint8, torch.bfloat16
    if (
        not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or not 0 < scale <= 1
        or not isinstance(rank, int)
        or not 0 <= rank < ranks
        or not page <= phys < 2**31
        or kv.ndim != 2
        or not page <= kv.shape[0] < 2**31
        or (kv.shape[0] - page) % phys != 0
        or pages.ndim != 2
        or pages.stride(1) != 1
        or not 1 <= pages.shape[0] < 2**31
        or not 1 <= pages.shape[1] <= pages.stride(0) < 2**31
        or q.device.index != torch.cuda.current_device()
    ):
        return None
    tensors = (
        (
            q,
            (m, 96, 640) if prod else (ranks, m, 96 // ranks, 576),
            u8 if prod else bf16,
            16,
        ),
        (kv, (kv.shape[0], 640), u8, 16),
        (scores, (m, ranks * 2048) if prod else (ranks, m, 2048), torch.float32, 4),
        (local, (m, 2048), i32, 4),
        (req, (m,), i32, 4),
        (pages, pages.shape, i32, 4),
    )
    for t, shape, dtype, align in tensors:
        if (
            t.shape != shape
            or t.dtype != dtype
            or t.device != q.device
            or t.is_neg()
            or t.data_ptr() % align
            or (t is not pages and not t.is_contiguous())
        ):
            return None
    out = torch.empty((m, 96, 512), dtype=bf16, device=q.device)
    lse = torch.empty((m, 96), dtype=torch.float32, device=q.device)
    args = _Args(
        *(x.data_ptr() for x in (q, kv, scores, local, req, pages)),
        None,
        out.data_ptr(),
        lse.data_ptr(),
        None,
        m,
        kv.shape[0],
        rank,
        *pages.shape,
        pages.stride(0),
        page,
        phys,
        int(prod),
        scale * math.log2(math.e),
        # The persistent stage leaves out keys without a page, the others read record 0, as stock does.
        int(next_n is not None),
        int(
            not prod
        ),  # BF16 queries are packed inside the kernel, with the bytes of k3_mla_640_q_pack
        ranks,
    )
    launch = load(small=m <= SPLIT_ROWS)
    launch(c.byref(args), _P(torch.cuda.current_stream().cuda_stream))
    return out, lse
