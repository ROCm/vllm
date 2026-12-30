# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whole-context attention for steps that hold prompts and decoding requests: the rows of decoding
requests run in the decode kernel, the others in the prefill kernel."""

import os
from collections.abc import Callable
from typing import Any

import torch

from . import global_attention_gfx1250 as decode
from . import prefill_attention_gfx1250 as general
from . import prefill_attention_long_gfx1250 as long


def _pays(leading: list[int], prompts: list[int]) -> bool:
    keys = sum(leading)
    return keys >= 60_000 and keys + 1.5 * max(prompts) >= 200_000


class _Split:

    def __init__(self, meta: Any) -> None:
        self.meta, self.requests = meta, 0
        starts, lens = meta.query_start_loc_cpu, meta.seq_lens_cpu
        if starts is None or lens is None:
            return
        rows = (starts[1:] - starts[:-1]).tolist()
        lens = lens.tolist()
        if len(rows) != len(lens):
            return
        few = [0 < n <= decode.MAX_QUERY_LEN for n in rows]
        first = few.index(False) if False in few else len(few)
        if not 0 < first < len(few) or not _pays(lens[:first], lens[first:]):
            return
        if max(rows[first:]) <= decode.MAX_QUERY_LEN:
            return
        self.requests, self.rows = first, sum(rows[:first])
        self.longest = max(rows[:first])
        self.starts = (meta.query_start_loc[first:] - self.rows).to(torch.int32)
        self.kernel = general
        allowed = os.environ.get("VLLM_ERGO_PREFILL_LONG") != "0"
        if allowed and long._faster(starts[first:], meta.seq_lens_cpu[first:]):
            self.kernel = long


_last: _Split | None = None


def split(meta: Any) -> _Split | None:
    """The division of a step, or None if one kernel is to take all of it."""
    global _last
    if _last is None or _last.meta is not meta:
        _last = _Split(meta)
    return _last if _last.requests else None


def mixed_attention(
    part: _Split,
    qkv: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    store: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """`qkv` [rows, (8 + 1 + 1) * KV heads * 128] before the norms."""
    meta, r, n = part.meta, part.requests, part.rows
    kv_heads, dim = kv_cache.shape[1], kv_cache.shape[3] // 2
    heads = qkv.shape[1] // dim - 2 * kv_heads
    table, lens = meta.block_table, meta.seq_lens
    out = qkv.new_empty(qkv.shape[0], heads * dim)
    decode.global_attention(
        qkv[:n],
        kv_cache,
        table[:r],
        lens[:r],
        meta.query_start_loc[: r + 1],
        part.longest,
        slot_mapping[:n],
        *(q_weight, k_weight, eps, scale, k_scale, v_scale),
        out=out[:n],
    )
    rest = qkv[n:]
    q = store(rest, slot_mapping[n:])
    part.kernel.prefill_attention(
        q,
        kv_cache,
        table[r:],
        lens[r:],
        part.starts,
        *(scale, k_scale, v_scale),
        out[n:].view(-1, heads, dim),
    )
    return out
