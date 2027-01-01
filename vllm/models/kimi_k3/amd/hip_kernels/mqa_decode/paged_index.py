# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools

import torch
from aiter.ops.triton.attention import mqa_logits_mxfp4 as aiter_mqa

from .paged_index_lib import BY_PAGES, BY_REQUEST, NOT_TAKEN, UNEVEN, Args
from .paged_index_lib import load as _library

MAX_ROWS = 8  # per request, one kernel for each number
MOST = 128  # requests in a launch that finds its pages with a prefix sum (BY_PAGES, UNEVEN)
installed = aiter_mqa.mxfp4_paged_mqa_logits


@functools.cache
def _flydsl():
    """AITER's module, with its kernels loaded, if they run from there, else None."""
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

    if not flydsl_kernel("mqa_decode"):
        return None
    from aiter.ops.flydsl import mxfp4_paged_mqa_logits_gfx1250

    mxfp4_paged_mqa_logits_gfx1250.preload_mxfp4_paged_mqa_logits()
    return mxfp4_paged_mqa_logits_gfx1250


def load():
    """Load the kernels during warm-up, before any graph capture."""
    _flydsl()
    return _library()


def parts(requests: int) -> list[tuple[int, int]]:
    """As few ranges of at most MOST requests as possible, nearly equal."""
    count = -(-requests // MOST)
    return [(requests * i // count, requests * (i + 1) // count) for i in range(count)]


def cut(requests: int, n: int, length: int) -> int:
    """How the pages are cut into workgroups. Pieces of one size (BY_PAGES) need a prefix sum over at most
    MOST requests. From about 4,000 pages on they are up to 40% faster when the lengths differ, and at most
    8% slower than equal pieces of every request (BY_REQUEST) when all lengths are the same."""
    long = length >= (16_384 if n > 2 else 32_768) and requests * length >= 250_000
    return BY_PAGES if long and 3 <= requests <= MOST else BY_REQUEST


def fits(
    q, q_scale, kv_cache, weights, context_lens, block_tables, length, out, starts, n
):
    """Types and layouts of paged_index.hip. Its launcher checks sizes and alignment.
    starts: None, or the first row of each request (then every row has its own q, context and table row)."""
    if (
        not q.is_cuda
        or q.ndim != 4
        or not 1 <= n <= MAX_ROWS
        or min(*q.shape[:2], length) < 1
    ):
        return False
    if not torch.cuda.get_device_properties(q.device).gcnArchName.startswith("gfx1250"):
        return False
    batch, per = q.shape[:2]
    rows, here = batch * per, torch.cuda.current_device()
    u8, i32, f32 = torch.uint8, torch.int32, torch.float32
    types = [
        *((q, u8), (q_scale, u8), (kv_cache, u8), (weights, f32)),
        *((context_lens, i32), (block_tables, i32), (out, f32)),
    ]
    if starts is not None:
        types.insert(0, (starts, i32))
        if (
            per != 1
            or starts.ndim != 1
            or starts.numel() < 2
            or not starts.is_contiguous()
        ):
            return False
    if any(
        t.dtype != dtype
        or t.get_device() != here
        or t.is_neg()
        or t.is_conj()
        or t.layout != torch.strided
        for t, dtype in types
    ):
        return False
    if any(torch._C._overlaps(t, out) for t, _ in types[:-1]):
        return False
    return (
        kv_cache.ndim == 4
        and 1 <= kv_cache.shape[0] < 2**31
        and kv_cache.stride(0) >= 4352
        and q.stride(0) >= 2048 * per
        and q.shape[2:] == (32, 64)
        and q.stride()[2:] == (64, 1)
        and (per == 1 or q.stride(1) == 2048)
        and q_scale.shape == (batch, per, 32, 4)
        and q_scale.is_contiguous()
        and kv_cache.shape[1:] == (64, 1, 68)
        and (kv_cache.stride(1), kv_cache.stride(3)) == (68, 1)
        and weights.shape == (rows, 32)
        and weights.is_contiguous()
        and context_lens.numel() in (batch, rows)
        and context_lens.is_contiguous()
        and block_tables.dim() == out.dim() == 2
        and 1 <= block_tables.shape[1] < 2**31
        and block_tables.shape[0] >= batch
        and block_tables.stride(0) >= block_tables.shape[1]
        and out.stride(0) >= length
        and out.shape[0] >= rows
        and out.shape[1] >= length
        and (block_tables.stride(1) == 1 or block_tables.shape[1] == 1)
        and (out.stride(1) == 1 or out.shape[1] == 1)
    )


def mxfp4_paged_mqa_logits(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    out: torch.Tensor | None = None,
    starts: torch.Tensor | None = None,
    rows_per_request: int = 0,
) -> torch.Tensor:
    """See the installed function. Only a scale byte of 0xFF (NaN), which its quantizers never write, scores differently.

    starts, rows_per_request: for q of [rows, 1, 32, 64] where neighbouring rows belong to one request. starts holds the first row
    of each request and the number of rows at the end, rows_per_request the most rows of a request. Its rows then share the key loads.
    """
    args = q, q_scale, kv_cache, weights, context_lens, block_tables, max_model_len
    if q.ndim != 4:
        return installed(*args, out=out)
    batch, n = q.shape[:2]
    if out is None:
        out = torch.empty(
            batch * n, max_model_len, dtype=torch.float32, device=q.device
        )
    if (fly := _flydsl()) is not None:
        call = *args, out, starts, rows_per_request
        if (plan := fly.plan_mxfp4_paged_mqa_logits(*call)) is not None:
            return fly.mxfp4_paged_mqa_logits(*call, plan=plan)
    mixed = starts is not None  # requests with different numbers of rows
    if mixed:
        requests = starts.numel() - 1
        # Shared key loads pay from two rows per request and about 8,000 pages in a launch on. A captured
        # graph keeps the number of requests, its replays can have more of them.
        if (
            2 <= rows_per_request <= MAX_ROWS
            and 0 < requests <= 4 * MOST
            and batch >= 2 * requests
            and requests // -(-requests // MOST) * max_model_len >= 500_000
            and not torch.cuda.is_current_stream_capturing()
        ):
            batch, n = requests, rows_per_request
        else:
            starts = None
    ranges, split = [(0, batch)], cut(batch, n, max_model_len)
    if starts is not None:
        ranges, split = parts(batch), UNEVEN
    elif batch > MOST:
        # Several launches that share out the work by the real lengths, instead of one with equal pieces of
        # every request: 1.3 to 2 times as fast when the lengths differ, up to 35% slower when they are equal,
        # never slower than the installed kernel. Mixed steps of more rows are faster with that one.
        most = 4 if mixed else 2 if n > 2 else 1
        if (
            batch <= most * MOST
            and cut(batch // len(parts(batch)), n, max_model_len) == BY_PAGES
        ):
            ranges, split = parts(batch), BY_PAGES
        elif mixed and batch > most * MOST:
            return installed(*args, out=out)
    if not fits(*args, out, starts, n):
        return installed(*args, out=out)
    lens = 1 if starts is None and context_lens.numel() == batch else n  # per request
    groups = max(
        4, 12 // ((n + 1) // 2)
    )  # per CU: 12 to 16 waves, best or within 3% at all sizes
    for a, b in ranges:
        if (
            starts is not None
        ):  # the rows of the whole step, starts tells which ones are meant
            heads, first, to = args[:6], starts.data_ptr() + 4 * a, out
        else:
            heads = [q[a:], q_scale[a:], kv_cache, weights[a * n :]]
            heads += [context_lens.view(-1)[a * lens :], block_tables[a:]]
            first, to = None, out[a * n :]
        launch = Args(
            *(t.data_ptr() for t in heads),
            first,
            to.data_ptr(),
            *(t.stride(0) for t in (q, kv_cache, block_tables, out)),
            *(b - a, n, block_tables.shape[1], kv_cache.shape[0], max_model_len),
            int(lens == n),
        )
        rc = load().paged_index(
            launch, split, groups, torch.cuda.current_stream().cuda_stream
        )
        if rc == NOT_TAKEN:
            return installed(*args, out=out)
        if rc:
            raise RuntimeError(f"paged_index: launch error {rc}")
    return out
