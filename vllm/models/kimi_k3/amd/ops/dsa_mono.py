# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 Kimi-K3.1 DSA decode chain: the two fused Triton launches.

`dsa_prologue_pack` is the indexer prologue (query MXFP4 quant, head weights,
key LayerNorm + MXFP4 cache write) and the fp8_k3_mla_640 KV-cache write in one
launch: the production kernel bodies, one per program role, same bytes.
`dsa_epilogue` is the sparse-attention split reduce, the W_UV up-projection
and the sigmoid output gate in one launch, a program per head and row. Programs
never wait on each other.
"""

import torch
from aiter.ops.triton._triton_kernels.fusions.fused_sigmoid_mul import _sigmoid
from aiter.ops.triton._triton_kernels.quant.fused_mxfp8_quant import (
    _k3_mla_640_pack_kernel,
)

from vllm.triton_utils import tl, triton

from .fp4_indexer import _quantize_prologue, cache_views

EPI_BLOCK_K = 128
EPI_WARPS = 8
_SINK2 = tl.constexpr(-1.0e30 * 1.4426950408889634)  # aiter "no sink" logit, base 2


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


@triton.jit
def _dsa_epilogue_kernel(
    m_ptr,
    l_ptr,
    acc_ptr,
    att_ptr,
    w_ptr,
    gate_ptr,
    out_ptr,
    live_splits,
    mp_stride_t,
    mp_stride_k,
    ap_stride_t,
    ap_stride_k,
    ap_stride_h,
    att_stride_t,
    att_stride_h,
    w_stride_h,
    gate_stride,
    out_stride,
    W_SL: tl.constexpr,
    W_SV: tl.constexpr,
    S_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    L: tl.constexpr,
    V: tl.constexpr,
    HAS_PARTS: tl.constexpr,
):
    # one program per (head, row): all splits of a K block in one load
    h = tl.program_id(0)
    r = tl.program_id(1)
    v = tl.arange(0, V)
    s = tl.arange(0, S_PAD)
    alpha = tl.zeros((S_PAD,), tl.float32)
    alpha_kv = 0.0
    l_final = 0.0
    if HAS_PARTS:
        # aiter _pa_decode_sparse_reduce: base-2 partials
        m_off = r * mp_stride_t + s * mp_stride_k + h
        m_s = tl.load(m_ptr + m_off, mask=s < live_splits, other=float("-inf"))
        l_s = tl.load(l_ptr + m_off, mask=s < live_splits, other=0.0)
        m_max = tl.max(m_s, 0)
        m_ref = tl.where(m_max == float("-inf"), 0.0, m_max)
        alpha = tl.where(m_s == float("-inf"), 0.0, tl.exp2(m_s - m_ref))
        l_sum = tl.sum(tl.where(alpha > 0.0, l_s * alpha, 0.0), 0)
        m_final = tl.maximum(m_max, _SINK2)
        alpha_kv = tl.exp2(m_max - m_final)
        l_final = l_sum * alpha_kv + tl.exp2(_SINK2 - m_final)
    y = tl.zeros((V,), tl.float32)
    for k0 in range(0, L, BLOCK_K):
        d = k0 + tl.arange(0, BLOCK_K)
        if HAS_PARTS:
            a_off = r * ap_stride_t + h * ap_stride_h + s[:, None] * ap_stride_k
            a = tl.load(
                acc_ptr + a_off + d[None, :],
                mask=(s < live_splits)[:, None],
                other=0.0,
            )
            acc = tl.sum(tl.where(alpha[:, None] > 0.0, a * alpha[:, None], 0.0), 0)
            att = tl.where(
                l_final > 0.0, acc * alpha_kv / tl.maximum(l_final, 1.0e-30), 0.0
            )
            att = att.to(tl.bfloat16).to(tl.float32)
        else:
            att = tl.load(att_ptr + r * att_stride_t + h * att_stride_h + d)
            att = att.to(tl.float32)
        w = tl.load(w_ptr + h * w_stride_h + d[:, None] * W_SL + v[None, :] * W_SV)
        y += tl.sum(att[:, None] * w.to(tl.float32), 0)
    cols = h * V + v
    gate = tl.load(gate_ptr + r * gate_stride + cols).to(tl.float32)
    y = y.to(tl.bfloat16).to(tl.float32) * _sigmoid(gate)
    tl.store(out_ptr + r * out_stride + cols, y.to(tl.bfloat16))


def dsa_epilogue(
    attn: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    w_uv: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """out[M, N * V] = bf16(reduce(attn) @ W_UV) * sigmoid(gate).

    attn: sparse_mla_fwd's output, bf16 [M, N, L], or its skip_reduce partials
    (acc fp32 [M, S, Hp, L], m and l fp32 [M, S, Hp]). w_uv: bf16 [N, L, V]."""
    num_heads, lora, v_dim = w_uv.shape
    rows = out.shape[0]
    parts = isinstance(attn, tuple)
    if parts:
        acc, m_part, l_part = attn
        splits = acc.shape[1]
        assert acc.dtype == torch.float32 and acc.shape[3] == lora
        assert acc.stride(3) == 1 and m_part.stride(2) == 1
        assert m_part.stride() == l_part.stride() and m_part.shape[0] == rows
        att = out
    else:
        acc = m_part = l_part = att = attn
        splits = 0
        assert att.dtype == torch.bfloat16 and att.stride(2) == 1
        assert att.shape == (rows, num_heads, lora)
    assert w_uv.dtype == torch.bfloat16
    assert gate.dtype == torch.bfloat16 and gate.stride(1) == 1
    assert out.dtype == torch.bfloat16 and out.stride(1) == 1
    assert gate.shape == out.shape == (rows, num_heads * v_dim)
    ptrs = (acc, m_part, l_part, att, w_uv, gate, out)
    assert rows and all(t.data_ptr() != 0 for t in ptrs), "null device pointer"
    _dsa_epilogue_kernel[(num_heads, rows)](
        m_part,
        l_part,
        acc,
        att,
        w_uv,
        gate,
        out,
        splits,
        m_part.stride(0),
        m_part.stride(1),
        acc.stride(0),
        acc.stride(1),
        acc.stride(2),
        att.stride(0),
        att.stride(1),
        w_uv.stride(0),
        gate.stride(0),
        out.stride(0),
        W_SL=w_uv.stride(1),
        W_SV=w_uv.stride(2),
        S_PAD=triton.next_power_of_2(max(splits, 1)),
        BLOCK_K=EPI_BLOCK_K,
        L=lora,
        V=v_dim,
        HAS_PARTS=parts,
        num_warps=EPI_WARPS,
    )
    return out
