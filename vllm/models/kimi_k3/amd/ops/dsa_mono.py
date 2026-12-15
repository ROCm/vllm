# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 Kimi-K3.1 DSA fused indexer prologue + fp8_k3_mla_640 KV-cache pack."""

import torch
from aiter.ops.triton._triton_kernels.quant.fused_mxfp8_quant import (
    _k3_mla_640_pack_kernel,
)

from vllm.triton_utils import tl, triton

from .fp4_indexer import _quantize_prologue, cache_views


@triton.jit
def _dsa_prologue_pack_kernel(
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
    Nope,
    Rope,
    MlaSlots,
    MlaCache,
    num_keys,
    eps,
    weight_scale,
    softmax_scale,
    stride_nope,
    stride_rope,
    mla_blk_stride,
    QS: tl.constexpr,
    QH: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    CS: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MLA_BLOCK: tl.constexpr,
):
    # roles on grid axis 1: [0, H) query heads, H weights + key, H + 1 the MLA KV record
    if tl.program_id(1) <= H:
        _quantize_prologue(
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
            QS,
            QH,
            KS,
            VS,
            CS,
            H,
            BLOCK_H,
        )
    else:
        _k3_mla_640_pack_kernel(
            Nope,
            Rope,
            MlaSlots,
            MlaCache,
            stride_nope,
            stride_rope,
            mla_blk_stride,
            MLA_BLOCK,
            True,
        )


def dsa_prologue_pack(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    cache: torch.Tensor,
    slots: torch.Tensor,
    weight_scale: float,
    softmax_scale: float,
    payload: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    mla_cache: torch.Tensor,
    mla_slots: torch.Tensor,
) -> None:
    """quantize_prologue(...) and k3_mla_640_concat_and_cache(kv_c, k_pe, mla_cache,
    mla_slots) in one launch. mla_cache: uint8 [blocks, block, 640]; slots int64."""
    rows, heads, _ = q.shape
    assert q.stride(2) == 1 and keys.stride(1) == 1 and values.stride(1) == 1
    assert keys.shape[1] == 128 and q.shape[2] == 128 and values.shape[1] == heads
    assert keys.dtype == torch.bfloat16 and q.dtype == torch.bfloat16
    cache_views(cache)
    assert slots.ndim == 1 and slots.numel() == rows and slots.stride(0) == 1
    assert mla_slots.dtype == torch.int64 and mla_slots.shape == (rows,)
    assert mla_slots.is_contiguous()
    assert mla_cache.dtype == torch.uint8 and mla_cache.shape[2] == 640
    assert kv_c.shape == (rows, 512) and k_pe.shape == (rows, 64)
    assert kv_c.dtype == torch.bfloat16 and k_pe.dtype == torch.bfloat16
    assert kv_c.stride(1) == 1 and k_pe.stride(1) == 1
    ptrs = (q, keys, values, norm_weight, norm_bias, cache, slots, payload, scales)
    ptrs += (weights, kv_c, k_pe, mla_slots, mla_cache)
    assert rows and all(t.data_ptr() != 0 for t in ptrs), "null device pointer"
    _dsa_prologue_pack_kernel[(rows, heads + 2)](
        q,
        keys,
        values,
        norm_weight,
        norm_bias,
        cache,
        slots,
        payload,
        scales,
        weights,
        kv_c,
        k_pe,
        mla_slots,
        mla_cache,
        rows,
        eps,
        weight_scale,
        softmax_scale,
        kv_c.stride(0),
        k_pe.stride(0),
        mla_cache.stride(0),
        QS=q.stride(0),
        QH=q.stride(1),
        KS=keys.stride(0),
        VS=values.stride(0),
        CS=cache.stride(0),
        H=heads,
        BLOCK_H=triton.next_power_of_2(heads),
        MLA_BLOCK=mla_cache.shape[1],
        num_warps=1,
    )
