# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No-RoPE FP4 indexer quantization for the AITER row-group layout (gfx950)
or the natural one (gfx1250).

Each 128-element head has four UE8M0 scales and 64 E2M1 payload bytes.
Cache writes preserve the physical page stride of the merged MLA cache. A
natural page holds its 64 keys' payloads token-major, then their scales.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.triton_utils.launch_plans import LaunchPlans


def decode_tile_size(max_model_len: int, width: int, topk: int, heads: int) -> int:
    """Bound logits, selection scratch and queries while grouping verify rows."""
    row_bytes = 4 * width + 24 * min(topk, width) + 64 * heads + 256
    return max(32, 32 * 4 * max_model_len // max(1, row_bytes))


def decode_layout(
    seq_lens: torch.Tensor,
    query_lens: torch.Tensor,
    num_rows: int,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    interleave: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group verify rows by request and bound scores in rank-local key space.

    seq_lens are global, uncompressed sequence lengths from indexer metadata.
    Graph padding remains outside the last query boundary, with zero key bounds.
    No device-to-host reads are needed, including for nonuniform verify lengths.
    """
    if not 0 <= dcp_rank < dcp_world_size or interleave < 1 or num_rows < 0:
        raise ValueError("Invalid DCP geometry or query row count")
    if seq_lens.ndim != 1 or query_lens.ndim != 1:
        raise ValueError("Sequence and query lengths must be one-dimensional")
    if seq_lens.numel() < query_lens.numel():
        raise ValueError("Each decode request requires a global sequence length")
    starts = torch.cat(
        (query_lens.new_zeros(1), query_lens.cumsum(0, dtype=torch.int32))
    ).to(torch.int32)
    rows = torch.arange(num_rows, device=query_lens.device, dtype=torch.int32)
    if query_lens.numel() == 0:
        return starts, torch.zeros_like(rows)
    request = torch.searchsorted(starts[1:], rows, right=True).clamp_max(
        query_lens.numel() - 1
    )
    ends = (
        seq_lens[request] - query_lens[request] + rows - starts[request] + 1
    ).clamp_min(0)
    if dcp_world_size > 1:
        full = ends // (dcp_world_size * interleave) * interleave
        ends = full + (ends - full * dcp_world_size - dcp_rank * interleave).clamp(
            0, interleave
        )
    return starts, torch.where(rows < starts[-1], ends, 0).to(torch.int32)


@triton.jit
def _quantize(values):
    values = tl.reshape(values, (4, 32))
    scale = tl.maximum(tl.max(tl.abs(values), 1) / 6.0, 1.0e-4)
    bits = scale.to(tl.int32, bitcast=True)
    exponent = tl.minimum(((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0), 254)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    x = values / scale[:, None]
    a = tl.abs(x)
    # E2M1 levels: 0, .5, 1, 1.5, 2, 3, 4, 6. Ties choose even codes.
    code = (a > 0.25).to(tl.uint8)
    code += (a >= 0.75).to(tl.uint8)
    code += (a > 1.25).to(tl.uint8)
    code += (a >= 1.75).to(tl.uint8)
    code += (a > 2.5).to(tl.uint8)
    code += (a >= 3.5).to(tl.uint8)
    code += (a > 5.0).to(tl.uint8)
    code |= ((x < 0) & (code != 0)).to(tl.uint8) << 3
    low, high = tl.split(tl.reshape(code, (64, 2)))
    return low | (high << 4), exponent.to(tl.uint8)


@triton.jit
def _quantize_query(
    Q,
    Payload,
    Scales,
    QS: tl.constexpr,
    QH: tl.constexpr,
    H: tl.constexpr,
    NATURAL: tl.constexpr = False,
):
    row, head = tl.program_id(0), tl.program_id(1)
    group = tl.arange(0, 4)
    if NATURAL:
        scale_offsets = (row * H + head) * 4 + group
    else:
        scale_offsets = row * 256 + group * 64 + (head % 16) * 4 + head // 16
    if head < H:
        values = tl.load(Q + row * QS + head * QH + tl.arange(0, 128)).to(tl.float32)
        packed, scales = _quantize(values)
        tl.store(Payload + (row * H + head) * 64 + tl.arange(0, 64), packed)
        tl.store(Scales + scale_offsets, scales)
    elif not NATURAL:
        tl.store(Scales + scale_offsets, tl.full((4,), 0, tl.uint8))


@triton.jit
def _quantize_key(
    K, Cache, Slots, KS: tl.constexpr, CS: tl.constexpr, NATURAL: tl.constexpr = False
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot >= 0:
        values = tl.load(K + row * KS + tl.arange(0, 128)).to(tl.float32)
        packed, scales = _quantize(values)
        page, offset = slot // 64, slot % 64
        byte = tl.arange(0, 64)
        if NATURAL:
            tl.store(Cache + page * CS + offset * 64 + byte, packed)
            tl.store(Cache + page * CS + 4096 + offset * 4 + tl.arange(0, 4), scales)
        else:
            tl.store(
                Cache + page * CS + (byte // 16) * 1024 + offset * 16 + byte % 16,
                packed,
            )
            # AITER's 64-slot scale axis is a transposed 16 x 4 tile.
            shuffled = (offset % 16) * 4 + offset // 16
            tl.store(Cache + page * CS + 4096 + tl.arange(0, 4) * 64 + shuffled, scales)


@triton.jit
def _welford_pair(mean, m2, OFF: tl.constexpr, COUNT: tl.constexpr):
    # torch's cuWelfordCombine of lanes i and i + OFF, each holding COUNT values
    own_mean, other_mean = tl.split(tl.permute(tl.reshape(mean, (2, OFF)), (1, 0)))
    own_m2, other_m2 = tl.split(tl.permute(tl.reshape(m2, (2, OFF)), (1, 0)))
    delta = own_mean - other_mean
    mean = 0.5 * other_mean + 0.5 * own_mean
    return mean, (other_m2 + own_m2) + delta * delta * (COUNT * 0.5)


@triton.jit
def _quantize_prologue(
    Q,
    K,
    V,
    NormW,
    NormB,
    Cache,
    Slots,
    Payload,
    Scales,
    Weights,
    num_keys,
    eps,
    weight_scale,
    softmax_scale,
    QS: tl.constexpr,
    QH: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    CS: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    if head < H:
        values = tl.load(Q + row * QS + head * QH + tl.arange(0, 128)).to(tl.float32)
        packed, scales = _quantize(values)
        tl.store(Payload + (row * H + head) * 64 + tl.arange(0, 64), packed)
        tl.store(Scales + (row * H + head) * 4 + tl.arange(0, 4), scales)
    else:
        heads = tl.arange(0, BLOCK_H)
        value = tl.load(V + row * VS + heads, heads < H, 0)
        value = (value.to(tl.float32) * weight_scale).to(V.dtype.element_ty)
        weight = value.to(tl.float32) * softmax_scale
        tl.store(Weights + row * H + heads, weight, heads < H)
        slot = tl.load(Slots + row, row < num_keys, -1).to(tl.int64)
        if slot >= 0:
            # Bitwise torch 2.13 gfx1250 F.layer_norm: Welford, 32 lanes x 4, tree
            x = tl.load(K + row * KS + tl.arange(0, 128)).to(tl.float32)
            lanes = tl.reshape(x, (32, 4))
            col = tl.arange(0, 4)[None, :]
            mean = tl.zeros((32,), tl.float32)
            m2 = tl.zeros((32,), tl.float32)
            for j in tl.static_range(4):
                v = tl.sum(tl.where(col == j, lanes, 0.0), 1)
                delta = v - mean
                # v_rcp_f32 reciprocals; only 1/3 is inexact
                rcp = 0.3333333134651184 if j == 2 else 1.0 / (j + 1.0)
                mean = tl.fma(delta, rcp, mean)
                m2 = tl.fma(delta, v - mean, m2)
            mean, m2 = _welford_pair(mean, m2, 16, 4)
            mean, m2 = _welford_pair(mean, m2, 8, 8)
            mean, m2 = _welford_pair(mean, m2, 4, 16)
            mean, m2 = _welford_pair(mean, m2, 2, 32)
            mean, m2 = _welford_pair(mean, m2, 1, 64)
            mean = tl.sum(mean, 0)
            rstd = tl.math.rsqrt(tl.sum(m2, 0) / 128.0 + eps)
            w = tl.load(NormW + tl.arange(0, 128)).to(tl.bfloat16).to(tl.float32)
            b = tl.load(NormB + tl.arange(0, 128)).to(tl.bfloat16).to(tl.float32)
            t = rstd * (x - mean)
            y = tl.fma(w, t, b)
            bits = y.to(tl.int32, bitcast=True)
            # torch rounds element 2 of each 4 once (v_fma_mixlo_bf16): break ties
            exact = tl.fma(w.to(tl.float64), t.to(tl.float64), b.to(tl.float64) - y)
            tie = ((bits & 0xFFFF) == 0x8000) & (tl.arange(0, 128) % 4 == 2)
            step = tl.where((exact > 0) == (y > 0), 1, -1)
            bits = tl.where(tie & (exact != 0), bits + step, bits)
            bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
            packed, scales = _quantize(bits.to(tl.float32, bitcast=True))
            page, offset = slot // 64, slot % 64
            tl.store(Cache + page * CS + offset * 64 + tl.arange(0, 64), packed)
            tl.store(Cache + page * CS + 4096 + offset * 4 + tl.arange(0, 4), scales)


_PROLOGUE_PLANS = LaunchPlans(_quantize_prologue)


def quantize_prologue(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    cache: torch.Tensor,
    slots: torch.Tensor | None,
    weight_scale: float,
    softmax_scale: float,
    payload: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    """One launch for quantize_queries(natural=True), the index weights and
    LayerNorm + store_keys(natural=True) of the raw keys; same bytes as those.
    slots=None (profiling run) skips the cache write."""
    tensors = (
        q,
        keys,
        values,
        norm_weight,
        norm_bias,
        weights if slots is None else cache,
        weights if slots is None else slots,
        payload,
        scales,
        weights,
    )
    key = _PROLOGUE_PLANS.key(*tensors, slots is None, eps, weight_scale, softmax_scale)
    if _PROLOGUE_PLANS.repeat(key, *tensors):
        return
    rows, heads, _ = q.shape
    if q.stride(2) != 1 or keys.stride(1) != 1 or values.stride(1) != 1:
        raise ValueError("FP4 prologue requires unit-stride heads, keys and values")
    if keys.shape[1] != 128 or q.shape[2] != 128 or values.shape[1] != heads:
        raise ValueError("FP4 prologue requires 128-element heads and keys")
    if keys.dtype != torch.bfloat16:
        raise ValueError("FP4 prologue reproduces the bf16 LayerNorm only")
    if slots is not None:
        cache_views(cache)
        if slots.ndim != 1 or slots.numel() > rows or slots.stride(0) != 1:
            raise ValueError("Each key requires at most one slot entry")
    if rows:
        _PROLOGUE_PLANS.launch(
            key,
            (rows, heads + 1),
            *tensors,
            0 if slots is None else slots.numel(),
            eps,
            weight_scale,
            softmax_scale,
            q.stride(0),
            q.stride(1),
            keys.stride(0),
            values.stride(0),
            0 if slots is None else cache.stride(0),
            heads,
            triton.next_power_of_2(heads),
            num_warps=1,
        )


def quantize_queries(
    q: torch.Tensor, natural: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [rows, heads, 128] without folding scales into head weights.
    Natural scales are [rows, heads, 4]; the row-group ones a shuffled tile."""
    if q.ndim != 3 or q.shape[2] != 128 or q.stride(2) != 1:
        raise ValueError("FP4 index queries require contiguous 128-element heads")
    rows, heads, _ = q.shape
    if heads not in (16, 32, 64):
        raise ValueError("FP4 row-group queries support 16, 32 or 64 heads")
    payload = torch.empty((rows, heads, 64), device=q.device, dtype=torch.uint8)
    shape = (rows, heads, 4) if natural else (rows, 1, 4, 16, 4)
    scales = torch.empty(shape, device=q.device, dtype=torch.uint8)
    if rows:
        _quantize_query[(rows, heads if natural else 64)](
            q, payload, scales, q.stride(0), q.stride(1), heads, natural
        )
    return payload, scales


def cache_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """View index sections as payload/scales without copying across MLA pages."""
    if (
        cache.dtype != torch.uint8
        or cache.ndim != 3
        or cache.shape[1:] != (64, 68)
        or cache.stride(2) != 1
        or cache.stride(1) != 68
        or cache.stride(0) < 4352
    ):
        raise ValueError("FP4 index cache requires uint8 [pages, 64, 68] sections")
    pages, stride, start = cache.shape[0], cache.stride(0), cache.storage_offset()
    payload = cache.as_strided(
        (pages, 1, 4, 64, 16), (stride, 4096, 1024, 16, 1), start
    )
    scales = cache.as_strided((pages, 1, 4, 64), (stride, 256, 64, 1), start + 4096)
    return payload, scales


def store_keys(
    keys: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor, natural: bool = False
) -> None:
    """Quantize normalized keys into merged cache pages; negative slots are padding."""
    cache_views(cache)
    if keys.ndim != 2 or keys.shape[1] != 128 or keys.stride(1) != 1:
        raise ValueError("FP4 index keys require contiguous 128-element rows")
    if slots.ndim != 1 or slots.numel() != keys.shape[0] or slots.stride(0) != 1:
        raise ValueError("Each key requires one contiguous slot entry")
    if keys.shape[0]:
        _quantize_key[(keys.shape[0],)](
            keys, cache, slots, keys.stride(0), cache.stride(0), natural
        )


def score_paged(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    query_starts: torch.Tensor,
    row_ends: torch.Tensor,
    max_query_len: int,
) -> torch.Tensor:
    """Score one bounded query tile using shared-key row-group FP4 MLA logits.

    Weights include the model's head/softmax factors, but not FP4 group scales.
    The AITER reader must support physical page strides for merged caches.
    """
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
        flydsl_pa_mqa_logits_fp4_rowgroup,
        make_fp4_mqa_plan,
    )

    width = block_table.shape[1] * 64
    output = torch.empty(
        (query.shape[0], width), dtype=torch.float32, device=query.device
    )
    if not output.numel() or query_starts.numel() <= 1:
        return output
    payload, scales = cache_views(cache)
    q_payload, q_scales = quantize_queries(query)
    plan = make_fp4_mqa_plan(
        num_seqs=query_starts.numel() - 1,
        max_qlen=max_query_len,
        num_rows=query.shape[0],
        heads=query.shape[1],
        page_size=64,
        max_seq_len=width,
    )
    return flydsl_pa_mqa_logits_fp4_rowgroup(
        plan,
        q_payload,
        q_scales,
        payload,
        scales,
        block_table,
        weights,
        query_starts,
        row_ends,
        out=output,
    )
