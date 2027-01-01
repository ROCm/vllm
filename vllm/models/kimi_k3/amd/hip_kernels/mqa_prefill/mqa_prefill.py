# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP4 index scores of the DSA prefill, with the HIP kernel in mqa_prefill.hip.

mxfp4_mqa_logits has the call and the result bits of the installed function in
aiter.ops.triton.attention.mqa_logits_mxfp4. The HIP kernel does launches with
clean_logits=False and 32 rows or more. The installed function does the rest.
"""

import ctypes
import functools
import math
import os

import torch
import triton
from aiter.ops.triton.attention.mqa_logits_mxfp4 import (
    mxfp4_mqa_logits as _installed,
)
from aiter.ops.triton.utils._triton import arch_info

MIN_ROWS = 32  # with fewer rows (SMALL_ROWS) the installed kernel adds in FP32
BLOCK_ROWS, TILE_KEYS = 8, 256  # rows of a workgroup, keys of a tile
# AITER's kernel can take up to 3% longer than ours with more rows of several prompts.
# From about 33 M logits on, a GPU under steady load can lower its clock for that kernel
# and not for ours: up to 8% longer. The limit is well below that.
FLYDSL_ROWS, FLYDSL_LOGITS = 4096, 24_000_000


class _Args(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("q", "q_scale", "kv", "kv_scale", "weights")),
        *((n, ctypes.c_void_p) for n in ("starts", "ends", "out")),
        *((n, ctypes.c_int64) for n in ("q_row", "q_head", "w_row", "w_head")),
        ("out_row", ctypes.c_int64),  # like the four above: a stride in bytes
        *(
            (n, ctypes.c_int)
            for n in ("rows", "keys", "blocks", "groups", "launch", "size", "splits")
        ),
    ]


@functools.cache
def _flydsl():
    """AITER's module, with its kernel loaded, if it runs from there, else None."""
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

    if not flydsl_kernel("mqa_prefill"):
        return None
    from aiter.ops.flydsl import mxfp4_mqa_logits_gfx1250

    mxfp4_mqa_logits_gfx1250.preload_mxfp4_mqa_logits()
    return mxfp4_mqa_logits_gfx1250


@functools.cache
def load():
    """Load the kernels during warm-up."""
    _flydsl()
    here = os.path.dirname(os.path.abspath(__file__))
    launch = ctypes.CDLL(os.path.join(here, "libmqa_prefill.so")).launch_pf
    launch.argtypes = [ctypes.POINTER(_Args), ctypes.c_void_p]
    launch.restype = None
    return launch


def _on_gpu(x):
    return (
        x.is_cuda
        and x.device.index == torch.cuda.current_device()
        and arch_info.get_arch() == "gfx1250"
    )


def _fits(rows, keys, q, q_scale, kv, kv_scale, weights, starts, ends, out):
    """The kernel can use these tensors. out None: a new tensor, which always fits."""
    if q.dim() != 3 or kv.dim() != 2:
        return False
    # above: groups * blocks and key offsets no longer fit the 32 bits of the kernel
    if not (MIN_ROWS <= rows < 1 << 18 and 0 < keys < 1 << 28):
        return False
    tensors = [
        (q, (rows, 32, 64), torch.uint8),
        (q_scale, (rows, 32, 4), torch.uint8),
        (kv, (keys, 64), torch.uint8),
        (kv_scale, (keys, 4), torch.uint8),
        (weights, (rows, 32), torch.float32),
        (starts, (rows,), torch.int32),
        (ends, (rows,), torch.int32),
    ]
    if out is not None:
        tensors.append((out, (rows, keys), torch.float32))
        if (
            out.stride(1) != 1
            or out.data_ptr() % 16
            or out.stride(0) % 4
            or not keys <= out.stride(0) < 1 << 28
        ):
            return False
    if any(
        t.shape != shape or t.dtype != dtype or t.device != q.device or t.is_neg()
        for t, shape, dtype in tensors
    ):
        return False
    if out is not None:
        lo = out.data_ptr()
        hi = lo + ((rows - 1) * out.stride(0) + keys) * 4
        for t, _, _ in tensors[:-1]:
            storage = t.untyped_storage()
            base = storage.data_ptr()
            if lo < base + storage.nbytes() and base < hi:
                return False
    # tiles have rows of 4 keys: up to 3 keys behind the last one are read
    kv_end = kv.storage_offset() + (keys + -keys % 4) * 64
    return (
        all(t.is_contiguous() for t in (q_scale, kv, kv_scale, starts, ends))
        and q.stride(2) == 1
        and (q.data_ptr() | q.stride(0) | q.stride(1)) % 16 == 0
        # strides in bytes are ints in the kernel
        and max(q.stride(0), q.stride(1), *(4 * s for s in weights.stride())) < 1 << 31
        and (kv.data_ptr() | kv_scale.data_ptr()) % 16 == 0
        and q_scale.data_ptr() % 4 == 0
        and kv_end <= kv.untyped_storage().nbytes()
    )


@functools.cache
def _places(device):
    """Room for workgroups: 4 per compute unit."""
    return 4 * torch.cuda.get_device_properties(device).multi_processor_count


def _groups(blocks, tiles, places):
    """Speed only, the kernel cuts the window of every block into equal shares. Whole
    rounds of groups leave no place empty at the end. About 20 tiles per group are best:
    fewer cost more starts, with more the groups end further apart. Never above 64
    rounds: groups * blocks stays below 2^32, which the kernel needs."""
    work = blocks * tiles
    rounds = max(1, triton.cdiv(blocks, places), min(64, round(work / places / 20)))
    return min(work, rounds * places)


def _mixed(blocks, tiles, places, groups):
    """What the kernel does when the rows belong to several prompts, which only the GPU
    knows. Speed only. Returns the groups for equal shares, the groups to launch, the
    piece size and the pieces per block. Size -1 shares the groups out by the work, 0
    changes nothing. Sharing out reads the windows of all blocks in every group: too slow
    for many blocks. It uses two rounds of groups at most, and one prompt with so few
    blocks loses less than 2% with two."""
    if 2 * blocks <= places:
        groups = min(groups, 2 * places)
        few, spare = groups // blocks, groups - blocks
        return (
            groups,
            groups,
            -1 if tiles > 3 * few and 4 * spare >= blocks else 0,
            places,
        )
    # a piece grows with the square root of the work; launch * blocks stays below 2^32
    size = min(tiles, max(1, round(math.sqrt(blocks * tiles / 360))))
    size = max(size, triton.cdiv(tiles, max(1, (2**32 - 1) // blocks**2)))
    splits = triton.cdiv(tiles, size)
    return groups, max(groups, blocks * splits), size, splits


def mxfp4_mqa_logits(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_starts: torch.Tensor,
    cu_ends: torch.Tensor,
    clean_logits: bool = True,
    out: torch.Tensor | None = None,
    max_window: int | None = None,
    prompts: int | None = None,
) -> torch.Tensor:
    """out[r, k] = sum_h relu(q[r, h] . kv[k]) * weights[r, h], cu_starts <= k < cu_ends.
    prompts: how many prompts the rows belong to, if known. Only the speed depends on it.
    """
    tensors = (q, q_scale, kv, kv_scale, weights, cu_starts, cu_ends)
    rows, keys = q.shape[0], kv.shape[0]
    fits = (rows <= FLYDSL_ROWS or prompts == 1) and rows * keys <= FLYDSL_LOGITS
    if fits and (fly := _flydsl()) is not None:
        call = *tensors, clean_logits, out, max_window, prompts
        if (plan := fly.plan_mxfp4_mqa_logits(*call)) is not None:
            return fly.mxfp4_mqa_logits(*call, plan=plan)
    if clean_logits or not (_fits(rows, keys, *tensors, out) and _on_gpu(q)):
        return _installed(*tensors, clean_logits, out, max_window)
    if out is None:
        cols = triton.cdiv(keys, 256) * 256
        out = torch.empty(rows, cols, dtype=torch.float32, device=q.device)[:, :keys]
    blocks = triton.cdiv(rows, BLOCK_ROWS)
    window = keys if max_window is None else max(1, min(keys, max_window + BLOCK_ROWS))
    tiles = triton.cdiv(window, TILE_KEYS)
    places = _places(q.device)
    groups = _groups(blocks, tiles, places)
    plan = (groups, groups, 0, 1)
    if prompts != 1:
        plan = _mixed(blocks, tiles, places, groups)
    args = _Args(
        *(t.data_ptr() for t in (*tensors, out)),
        q.stride(0),
        q.stride(1),
        weights.stride(0) * 4,
        weights.stride(1) * 4,
        out.stride(0) * 4,
        rows,
        keys,
        blocks,
        *plan,
    )
    stream = torch.cuda.current_stream(q.device).cuda_stream
    load()(ctypes.byref(args), stream)
    return out
