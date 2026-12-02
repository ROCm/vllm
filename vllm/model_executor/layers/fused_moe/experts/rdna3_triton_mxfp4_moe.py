# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Triton MXFP4 Fused MoE experts optimized for AMD RDNA3.5 (gfx115x).

Consumes native OCP MXFP4 checkpoints directly without load-time weight
repacking or 256-element alignment padding:
  - w1 (w13_weight): [E, 2*I, H//2] uint8 packed E2M1 (low nibble = even k)
  - w1_scale: [E, 2*I, H//32] uint8 UE8M0 block scale (group size 32)
  - w2 (w2_weight): [E, H, I//2] uint8 packed E2M1
  - w2_scale: [E, H, I//32] uint8 UE8M0 block scale (group size 32)

Dispatches across three hardware-tuned regimes on RDNA3.5 (Wave32, 64 KiB LDS):
  1. Direct Wave32 GEMV (M <= 2): zero token sorting, 2D coalesced loads,
     fused gate/up + SwiGLU-OAI/SiLU in w13, fused bias + top-k combine in w2.
  2. Adaptive 1/2/4-row Grouped Wave32 GEMV (2 < M <= 6): moe_align_block_size(4)
     with uniform CTA row-count branches to avoid dead-row work while streaming
     each active expert weight once across shared tokens.
  3. Grouped WMMA (M > 6): Triton tl.dot_scaled(bf16, mxfp4) with
     matrix_instr_nonkdim=16, EVEN_K/EVEN_N unmasked fast path, opt-in
     K_ROTATE K-tile staggering for K % 1024 == 0 channel-camping avoidance,
     and dynamic (16x64x256 / 32x64x256 / 64x128x128) tiling with L2 GROUP_M
     swizzle.
"""

from collections.abc import Callable

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

__all__ = [
    "Rdna3TritonMxfp4Experts",
    "rdna3_triton_mxfp4_available",
    "rdna3_triton_mxfp4_moe_forward",
]


def rdna3_triton_mxfp4_available() -> bool:
    """Return True on ROCm RDNA3.5 (gfx115x) GPUs."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx115x

    return on_gfx115x()


# ---------------------------------------------------------------------------
# Triton device helpers
# ---------------------------------------------------------------------------


@triton.jit
def _decode_e2m1_to_fp32(code):
    """Bit-exact branchless software decode of 4-bit E2M1 codes to fp32."""
    mag = code & 0x7
    fp32_mag = tl.where(
        mag >= 2,
        (mag + 252) << 22,
        tl.where(mag == 1, 0x3F000000, 0),
    )
    sign = (code & 0x8) << 28
    return (sign | fp32_mag).to(tl.float32, bitcast=True)


@triton.jit
def _decode_ue8m0_to_fp32(s_u32):
    """Exact software decode of UE8M0 scale exponents (uint32) to fp32."""
    normal = (s_u32 << 23).to(tl.float32, bitcast=True)
    return tl.where(s_u32 == 0, 5.877471754111438e-39, normal)


@triton.jit
def _load_dequant_mxfp4_pair(
    w_base,
    s_base,
    kh,
    ks,
    n_mask,
    k_half_dim,
    k_grp_dim,
    BLOCK_N: tl.constexpr,
    GROUPS_K: tl.constexpr,
    HALF_K: tl.constexpr,
):
    """Load packed MXFP4 weights and UE8M0 scales and decode even/odd lanes."""
    p = tl.load(
        w_base + kh[None, :],
        mask=n_mask[:, None] & (kh[None, :] < k_half_dim),
        other=0,
    ).to(tl.uint32)
    s = _decode_ue8m0_to_fp32(
        tl.load(
            s_base + ks[None, :],
            mask=n_mask[:, None] & (ks[None, :] < k_grp_dim),
            other=127,
        ).to(tl.uint32)
    )
    sb = tl.reshape(
        tl.broadcast_to(s[:, :, None], (BLOCK_N, GROUPS_K, 16)),
        (BLOCK_N, HALF_K),
    )
    return (
        _decode_e2m1_to_fp32(p & 0xF) * sb,
        _decode_e2m1_to_fp32((p >> 4) & 0xF) * sb,
    )


@triton.jit
def _load_activation_pair(a_base, k_lo, k_hi, k_dim, active):
    """Load even and odd K-elements of an activation row as fp32."""
    a_lo = tl.load(a_base + k_lo, mask=(k_lo < k_dim) & active, other=0.0).to(
        tl.float32
    )
    a_hi = tl.load(a_base + k_hi, mask=(k_hi < k_dim) & active, other=0.0).to(
        tl.float32
    )
    return a_lo, a_hi


@triton.jit
def _apply_gated_act_fp32(
    gate,
    up,
    ACT_TYPE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """Apply gated MoE activation in fp32 registers."""
    if ACT_TYPE == 0 or ACT_TYPE == 2:
        g = tl.minimum(gate, LIMIT)
        u = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)
        return g * tl.sigmoid(g * ALPHA) * (u + BETA)
    return gate * tl.sigmoid(gate) * up


@triton.jit
def _finalize_gemv_row(
    acc,
    slot,
    valid,
    eid,
    n_offs,
    n_mask,
    bias_ptr,
    stride_b_e,
    topk_weights_ptr,
    out_ptr,
    stride_o_slot,
    HAS_BIAS: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    MUL_TOPK_WEIGHT_OUT: tl.constexpr,
):
    """Apply optional router weight, bias, and store a GEMV output row."""
    if MUL_TOPK_WEIGHT_IN:
        acc *= tl.load(topk_weights_ptr + slot, mask=valid, other=0.0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(
            bias_ptr + eid.to(tl.int64) * stride_b_e + n_offs,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)
    if MUL_TOPK_WEIGHT_OUT:
        acc *= tl.load(topk_weights_ptr + slot, mask=valid, other=0.0).to(tl.float32)
    if valid:
        tl.store(
            out_ptr + slot.to(tl.int64) * stride_o_slot + n_offs,
            acc.to(out_ptr.dtype.element_ty),
            mask=n_mask,
        )


# ---------------------------------------------------------------------------
# Regime 1: Direct Wave32 Decode GEMV (zero token sorting, 2D coalesced loads)
# ---------------------------------------------------------------------------


@triton.jit
def _rdna3_mxfp4_w13_act_gemv_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_map_ptr,
    out_ptr,
    i_dim,
    k_dim,
    stride_a_m,
    stride_w_e,
    stride_w_n,
    stride_s_e,
    stride_s_n,
    stride_b_e,
    stride_o_slot,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    ACT_TYPE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """Direct Wave32 GEMV for w13 MXFP4 + bias + fused gated activation."""
    slot = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    tok = slot // TOP_K

    eid = tl.load(topk_ids_ptr + slot).to(tl.int32)
    if HAS_EXPERT_MAP:
        eid = tl.where(
            eid >= 0,
            tl.load(expert_map_ptr + eid, mask=eid >= 0, other=-1),
            -1,
        )

    j_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    j_mask = j_offs < i_dim
    if eid < 0:
        tl.store(
            out_ptr + slot * stride_o_slot + j_offs,
            tl.zeros((BLOCK_N,), dtype=out_ptr.dtype.element_ty),
            mask=j_mask,
        )
        return

    g_rows = 2 * j_offs if INTERLEAVED else j_offs
    u_rows = 2 * j_offs + 1 if INTERLEAVED else j_offs + i_dim

    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 32
    k_half = tl.arange(0, HALF_K)
    k_scale = tl.arange(0, GROUPS_K)
    k_half_dim = k_dim >> 1
    k_grp_dim = k_dim >> 5

    w_e = w_ptr + eid.to(tl.int64) * stride_w_e
    s_e = s_ptr + eid.to(tl.int64) * stride_s_e
    wg_base = w_e + g_rows[:, None].to(tl.int64) * stride_w_n
    wu_base = w_e + u_rows[:, None].to(tl.int64) * stride_w_n
    sg_base = s_e + g_rows[:, None].to(tl.int64) * stride_s_n
    su_base = s_e + u_rows[:, None].to(tl.int64) * stride_s_n
    a_base = a_ptr + tok * stride_a_m

    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k0 in range(0, k_dim, BLOCK_K):
        k_lo = k0 + 2 * k_half
        a_lo, a_hi = _load_activation_pair(a_base, k_lo, k_lo + 1, k_dim, True)
        kh = (k0 >> 1) + k_half
        ks = (k0 >> 5) + k_scale
        wg_lo, wg_hi = _load_dequant_mxfp4_pair(
            wg_base,
            sg_base,
            kh,
            ks,
            j_mask,
            k_half_dim,
            k_grp_dim,
            BLOCK_N,
            GROUPS_K,
            HALF_K,
        )
        wu_lo, wu_hi = _load_dequant_mxfp4_pair(
            wu_base,
            su_base,
            kh,
            ks,
            j_mask,
            k_half_dim,
            k_grp_dim,
            BLOCK_N,
            GROUPS_K,
            HALF_K,
        )
        acc_g += tl.sum(wg_lo * a_lo[None, :] + wg_hi * a_hi[None, :], axis=1)
        acc_u += tl.sum(wu_lo * a_lo[None, :] + wu_hi * a_hi[None, :], axis=1)

    if MUL_TOPK_WEIGHT_IN:
        tw = tl.load(topk_weights_ptr + slot).to(tl.float32)
        acc_g *= tw
        acc_u *= tw
    if HAS_BIAS:
        b_base = bias_ptr + eid.to(tl.int64) * stride_b_e
        acc_g += tl.load(b_base + g_rows, mask=j_mask, other=0.0).to(tl.float32)
        acc_u += tl.load(b_base + u_rows, mask=j_mask, other=0.0).to(tl.float32)

    act = _apply_gated_act_fp32(acc_g, acc_u, ACT_TYPE, ALPHA, BETA, LIMIT)
    tl.store(
        out_ptr + slot * stride_o_slot + j_offs,
        act.to(out_ptr.dtype.element_ty),
        mask=j_mask,
    )


@triton.jit
def _rdna3_mxfp4_w2_combine_gemv_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_map_ptr,
    out_ptr,
    h_dim,
    i_dim,
    stride_a_slot,
    stride_w_e,
    stride_w_n,
    stride_s_e,
    stride_s_n,
    stride_b_e,
    stride_o_m,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    MUL_TOPK_WEIGHT_OUT: tl.constexpr,
):
    """Direct Wave32 GEMV for w2 MXFP4 + bias + fused top-k combine."""
    tok = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < h_dim

    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 32
    k_half = tl.arange(0, HALF_K)
    k_scale = tl.arange(0, GROUPS_K)
    k_half_dim = i_dim >> 1
    k_grp_dim = i_dim >> 5

    out_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_idx in range(0, TOP_K):
        slot = tok * TOP_K + k_idx
        eid = tl.load(topk_ids_ptr + slot).to(tl.int32)
        if HAS_EXPERT_MAP:
            eid = tl.where(
                eid >= 0,
                tl.load(expert_map_ptr + eid, mask=eid >= 0, other=-1),
                -1,
            )
        if eid >= 0:
            w_base = (
                w_ptr
                + eid.to(tl.int64) * stride_w_e
                + n_offs[:, None].to(tl.int64) * stride_w_n
            )
            s_base = (
                s_ptr
                + eid.to(tl.int64) * stride_s_e
                + n_offs[:, None].to(tl.int64) * stride_s_n
            )
            a_base = a_ptr + slot * stride_a_slot
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

            for k0 in range(0, i_dim, BLOCK_K):
                k_lo = k0 + 2 * k_half
                a_lo, a_hi = _load_activation_pair(a_base, k_lo, k_lo + 1, i_dim, True)
                w_lo, w_hi = _load_dequant_mxfp4_pair(
                    w_base,
                    s_base,
                    (k0 >> 1) + k_half,
                    (k0 >> 5) + k_scale,
                    n_mask,
                    k_half_dim,
                    k_grp_dim,
                    BLOCK_N,
                    GROUPS_K,
                    HALF_K,
                )
                acc += tl.sum(w_lo * a_lo[None, :] + w_hi * a_hi[None, :], axis=1)

            if HAS_BIAS:
                acc += tl.load(
                    bias_ptr + eid.to(tl.int64) * stride_b_e + n_offs,
                    mask=n_mask,
                    other=0.0,
                ).to(tl.float32)
            if MUL_TOPK_WEIGHT_OUT:
                out_acc += tl.load(topk_weights_ptr + slot).to(tl.float32) * acc
            else:
                out_acc += acc

    tl.store(
        out_ptr + tok * stride_o_m + n_offs,
        out_acc.to(out_ptr.dtype.element_ty),
        mask=n_mask,
    )


# ---------------------------------------------------------------------------
# Regime 2: Adaptive 1/2/4-row Grouped Wave32 GEMV (2 < M <= 6)
# ---------------------------------------------------------------------------


@triton.jit
def _rdna3_mxfp4_grouped_gemv4_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    topk_weights_ptr,
    sorted_tok_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    out_ptr,
    n_dim,
    k_dim,
    num_valid_slots,
    stride_a_m,
    stride_w_e,
    stride_w_n,
    stride_s_e,
    stride_s_n,
    stride_b_e,
    stride_o_slot,
    TOP_K_DIV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    MUL_TOPK_WEIGHT_OUT: tl.constexpr,
):
    """Grouped 4-row Wave32 GEMV with uniform 1/2/4-row CTA branching."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_m * 4 >= tl.load(num_tokens_post_padded_ptr):
        return
    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int32)
    if eid < 0:
        return

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < n_dim
    t0 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 0).to(tl.int32)
    t1 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 1).to(tl.int32)
    t2 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 2).to(tl.int32)
    t3 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 3).to(tl.int32)
    v0, v1 = t0 < num_valid_slots, t1 < num_valid_slots
    v2, v3 = t2 < num_valid_slots, t3 < num_valid_slots

    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 32
    k_half = tl.arange(0, HALF_K)
    k_scale = tl.arange(0, GROUPS_K)
    k_half_dim = k_dim >> 1
    k_grp_dim = k_dim >> 5

    w_base = w_ptr + eid.to(tl.int64) * stride_w_e + (n_offs * stride_w_n)[:, None]
    s_base = s_ptr + eid.to(tl.int64) * stride_s_e + (n_offs * stride_s_n)[:, None]
    a0 = a_ptr + tl.where(v0, t0 // TOP_K_DIV, 0).to(tl.int64) * stride_a_m

    if v1 == 0:
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            k_lo = k0 + 2 * k_half
            a0_lo, a0_hi = _load_activation_pair(a0, k_lo, k_lo + 1, k_dim, True)
            w_lo, w_hi = _load_dequant_mxfp4_pair(
                w_base,
                s_base,
                (k0 >> 1) + k_half,
                (k0 >> 5) + k_scale,
                n_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
            )
            acc0 += tl.sum(w_lo * a0_lo[None, :] + w_hi * a0_hi[None, :], axis=1)
        _finalize_gemv_row(
            acc0,
            t0,
            v0,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
    elif v2 == 0:
        a1 = a_ptr + (t1 // TOP_K_DIV).to(tl.int64) * stride_a_m
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            k_lo = k0 + 2 * k_half
            a0_lo, a0_hi = _load_activation_pair(a0, k_lo, k_lo + 1, k_dim, True)
            a1_lo, a1_hi = _load_activation_pair(a1, k_lo, k_lo + 1, k_dim, True)
            w_lo, w_hi = _load_dequant_mxfp4_pair(
                w_base,
                s_base,
                (k0 >> 1) + k_half,
                (k0 >> 5) + k_scale,
                n_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
            )
            acc0 += tl.sum(w_lo * a0_lo[None, :] + w_hi * a0_hi[None, :], axis=1)
            acc1 += tl.sum(w_lo * a1_lo[None, :] + w_hi * a1_hi[None, :], axis=1)
        _finalize_gemv_row(
            acc0,
            t0,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
        _finalize_gemv_row(
            acc1,
            t1,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
    else:
        a1 = a_ptr + (t1 // TOP_K_DIV).to(tl.int64) * stride_a_m
        a2 = a_ptr + (t2 // TOP_K_DIV).to(tl.int64) * stride_a_m
        a3 = a_ptr + tl.where(v3, t3 // TOP_K_DIV, 0).to(tl.int64) * stride_a_m
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            k_lo = k0 + 2 * k_half
            a0_lo, a0_hi = _load_activation_pair(a0, k_lo, k_lo + 1, k_dim, True)
            a1_lo, a1_hi = _load_activation_pair(a1, k_lo, k_lo + 1, k_dim, True)
            a2_lo, a2_hi = _load_activation_pair(a2, k_lo, k_lo + 1, k_dim, True)
            a3_lo, a3_hi = _load_activation_pair(a3, k_lo, k_lo + 1, k_dim, v3)
            w_lo, w_hi = _load_dequant_mxfp4_pair(
                w_base,
                s_base,
                (k0 >> 1) + k_half,
                (k0 >> 5) + k_scale,
                n_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
            )
            acc0 += tl.sum(w_lo * a0_lo[None, :] + w_hi * a0_hi[None, :], axis=1)
            acc1 += tl.sum(w_lo * a1_lo[None, :] + w_hi * a1_hi[None, :], axis=1)
            acc2 += tl.sum(w_lo * a2_lo[None, :] + w_hi * a2_hi[None, :], axis=1)
            acc3 += tl.sum(w_lo * a3_lo[None, :] + w_hi * a3_hi[None, :], axis=1)
        _finalize_gemv_row(
            acc0,
            t0,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
        _finalize_gemv_row(
            acc1,
            t1,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
        _finalize_gemv_row(
            acc2,
            t2,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
        _finalize_gemv_row(
            acc3,
            t3,
            v3,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )


# ---------------------------------------------------------------------------
# Regime 3: Grouped WMMA using Triton tl.dot_scaled (mid-batch and prefill)
# ---------------------------------------------------------------------------


@triton.jit
def _rdna3_mxfp4_grouped_wmma_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    topk_weights_ptr,
    sorted_tok_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    out_ptr,
    n_dim,
    k_dim,
    num_valid_slots,
    num_pid_m,
    stride_a_m,
    stride_w_e,
    stride_w_n,
    stride_s_e,
    stride_s_n,
    stride_b_e,
    stride_o_m,
    TOP_K_DIV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    K_ROTATE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FUSE_INTERLEAVED_ACT: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    MUL_TOPK_WEIGHT_OUT: tl.constexpr,
    ACT_TYPE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """RDNA3.5 MXFP4 grouped WMMA GEMM backed by Triton tl.dot_scaled."""
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(n_dim, BLOCK_N)
    if GROUP_M > 0:
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    if pid_m * BLOCK_M >= tl.load(num_tokens_post_padded_ptr):
        return
    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int32)
    if eid < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    slots = tl.load(sorted_tok_ids_ptr + offs_m).to(tl.int32)
    m_mask = slots < num_valid_slots
    a_row_off = tl.where(m_mask, slots // TOP_K_DIV, 0) * stride_a_m

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < n_dim
    w_row_off = offs_n * stride_w_n
    s_row_off = offs_n * stride_s_n

    w_e = w_ptr + eid.to(tl.int64) * stride_w_e
    s_e = s_ptr + eid.to(tl.int64) * stride_s_e
    k_half_dim = k_dim >> 1
    k_grp_dim = k_dim >> 5

    k_offs = tl.arange(0, BLOCK_K)
    kh_offs = tl.arange(0, BLOCK_K // 2)
    ks_offs = tl.arange(0, BLOCK_K // 32)
    num_k_iter = tl.cdiv(k_dim, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if K_ROTATE:
        k0_rot = (pid_n + pid_m * 7) % tl.maximum(num_k_iter, 1)

    for k_it in range(0, num_k_iter):
        if K_ROTATE:
            k_idx = k_it + k0_rot
            k_idx = tl.where(k_idx >= num_k_iter, k_idx - num_k_iter, k_idx)
        else:
            k_idx = k_it
        k0 = k_idx * BLOCK_K
        k_cur = k0 + k_offs
        kh_cur = (k0 >> 1) + kh_offs
        ks_cur = (k0 >> 5) + ks_offs

        a_mask = (
            m_mask[:, None]
            if EVEN_K
            else (m_mask[:, None] & (k_cur[None, :] < k_dim))
        )
        a_tile = tl.load(
            a_ptr + a_row_off[:, None] + k_cur[None, :],
            mask=a_mask,
            other=0.0,
        ).to(tl.bfloat16)

        if EVEN_K and EVEN_N:
            w_nk = tl.load(w_e + w_row_off[:, None] + kh_cur[None, :])
            s_nk = tl.load(s_e + s_row_off[:, None] + ks_cur[None, :])
        else:
            w_mask = (
                (kh_cur[None, :] < k_half_dim)
                if EVEN_N
                else (
                    n_mask[:, None]
                    if EVEN_K
                    else (n_mask[:, None] & (kh_cur[None, :] < k_half_dim))
                )
            )
            s_mask = (
                (ks_cur[None, :] < k_grp_dim)
                if EVEN_N
                else (
                    n_mask[:, None]
                    if EVEN_K
                    else (n_mask[:, None] & (ks_cur[None, :] < k_grp_dim))
                )
            )
            w_nk = tl.load(
                w_e + w_row_off[:, None] + kh_cur[None, :],
                mask=w_mask,
                other=0,
            )
            s_nk = tl.load(
                s_e + s_row_off[:, None] + ks_cur[None, :],
                mask=s_mask,
                other=0,
            )

        acc = tl.dot_scaled(
            a_tile,
            None,
            "bf16",
            tl.trans(w_nk),
            s_nk,
            "e2m1",
            acc=acc,
            fast_math=True,
        )

    # Reload slots after K-loop so 64-bit store offsets do not inflate VGPRs.
    slots_out = tl.load(sorted_tok_ids_ptr + offs_m).to(tl.int64)
    m_mask_out = slots_out < num_valid_slots

    if MUL_TOPK_WEIGHT_IN:
        tw = tl.load(topk_weights_ptr + slots_out, mask=m_mask_out, other=0.0).to(
            tl.float32
        )
        acc = acc * tw[:, None]
    if HAS_BIAS:
        b = tl.load(
            bias_ptr + eid.to(tl.int64) * stride_b_e + offs_n,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)
        acc = acc + b[None, :]

    if FUSE_INTERLEAVED_ACT:
        gate, up = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N // 2, 2)))
        act_out = _apply_gated_act_fp32(gate, up, ACT_TYPE, ALPHA, BETA, LIMIT)
        out_n = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        tl.store(
            out_ptr + slots_out[:, None] * stride_o_m + out_n[None, :],
            act_out.to(out_ptr.dtype.element_ty),
            mask=m_mask_out[:, None] & (out_n[None, :] < (n_dim // 2)),
        )
    else:
        if MUL_TOPK_WEIGHT_OUT:
            tw = tl.load(topk_weights_ptr + slots_out, mask=m_mask_out, other=0.0).to(
                tl.float32
            )
            acc = acc * tw[:, None]
        tl.store(
            out_ptr + slots_out[:, None] * stride_o_m + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask_out[:, None] & n_mask[None, :],
        )


@triton.jit
def _rdna3_mxfp4_topk_reduce_kernel(
    w2_out_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    out_ptr,
    h_dim,
    stride_in_slot,
    stride_o_m,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
):
    """Sum TOP_K per-slot weighted w2 outputs into output[tok, :]."""
    pid_n = tl.program_id(0)
    tok = tl.program_id(1).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < h_dim
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k_idx in range(0, TOP_K):
        slot = tok * TOP_K + k_idx
        valid = True
        if HAS_EXPERT_MAP:
            eid = tl.load(topk_ids_ptr + slot).to(tl.int32)
            local_eid = tl.where(
                eid >= 0,
                tl.load(expert_map_ptr + eid, mask=eid >= 0, other=-1),
                -1,
            )
            valid = local_eid >= 0
        acc += tl.load(
            w2_out_ptr + slot * stride_in_slot + n_offs,
            mask=n_mask & valid,
            other=0.0,
        ).to(tl.float32)

    tl.store(
        out_ptr + tok * stride_o_m + n_offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=n_mask,
    )


def _get_activation_params(
    activation: MoEActivation,
    quant_config: FusedMoEQuantConfig,
) -> tuple[int, bool, float, float, float]:
    """Return (act_type, is_interleaved, alpha, beta, limit) for Triton kernels."""
    alpha = quant_config.gemm1_alpha
    beta = quant_config.gemm1_beta
    limit = quant_config.gemm1_clamp_limit
    if activation == MoEActivation.SWIGLUOAI:
        return (
            0,
            True,
            float(alpha) if alpha is not None else 1.702,
            float(beta) if beta is not None else 1.0,
            float(limit) if limit is not None else 7.0,
        )
    if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
        return (
            2,
            False,
            float(alpha) if alpha is not None else 1.0,
            float(beta) if beta is not None else 0.0,
            float(limit) if limit is not None else 7.0,
        )
    if activation == MoEActivation.SILU:
        if limit is not None:
            return (2, False, 1.0, 0.0, float(limit))
        return (1, False, 1.0, 0.0, 0.0)
    return (-1, False, 1.0, 0.0, 0.0)


def rdna3_triton_mxfp4_moe_forward(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
    quant_config: FusedMoEQuantConfig,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    apply_router_weight_on_input: bool,
    activation_fn: (
        Callable[[MoEActivation, torch.Tensor, torch.Tensor], None] | None
    ) = None,
) -> None:
    """Execute 3-regime pure-Triton MXFP4 MoE forward on RDNA3.5 (gfx115x)."""
    num_experts, w13_dim, _ = w1.shape
    num_tokens, hidden_dim = hidden_states.shape
    if num_tokens == 0:
        return
    w2_dim = w2.shape[1]
    top_k = topk_ids.shape[1]
    inter_dim = w13_dim // 2 if activation.is_gated else w13_dim
    if global_num_experts == -1:
        global_num_experts = num_experts

    w1_bias = quant_config.w1_bias
    w2_bias = quant_config.w2_bias
    has_w1_bias = w1_bias is not None
    has_w2_bias = w2_bias is not None
    has_emap = expert_map is not None
    act_type, is_interleaved, alpha, beta, limit = _get_activation_params(
        activation,
        quant_config,
    )
    can_fuse_act = act_type >= 0 and activation.is_gated

    topk_ids_flat = topk_ids.reshape(-1).contiguous()
    topk_w_flat = topk_weights.reshape(-1).contiguous()
    num_slots = num_tokens * top_k
    dummy_ptr = hidden_states

    # Keep act_buf and w2_buf in workspace2 because modular_kernel aliases
    # output with workspace13.
    ws2_flat = workspace2.view(-1)
    act_elems = num_slots * inter_dim
    act_buf = ws2_flat[:act_elems].view(num_slots, inter_dim)
    w2_buf = ws2_flat[act_elems : act_elems + num_slots * w2_dim].view(
        num_slots,
        w2_dim,
    )

    # Regime 1: Direct Wave32 GEMV for low-M decode (M <= 2).
    if num_tokens <= 2 and can_fuse_act:
        bn_w13 = 8 if inter_dim >= 128 else 4
        bk_w13 = 512 if hidden_dim >= 512 else (256 if hidden_dim >= 256 else 64)
        _rdna3_mxfp4_w13_act_gemv_kernel[(num_slots, triton.cdiv(inter_dim, bn_w13))](
            hidden_states,
            w1,
            w1_scale,
            w1_bias if has_w1_bias else dummy_ptr,
            topk_ids_flat,
            topk_w_flat,
            expert_map if has_emap else dummy_ptr,
            act_buf,
            inter_dim,
            hidden_dim,
            hidden_states.stride(0),
            w1.stride(0),
            w1.stride(1),
            w1_scale.stride(0),
            w1_scale.stride(1),
            w1_bias.stride(0) if has_w1_bias else 0,
            act_buf.stride(0),
            TOP_K=top_k,
            BLOCK_N=bn_w13,
            BLOCK_K=bk_w13,
            INTERLEAVED=is_interleaved,
            HAS_BIAS=has_w1_bias,
            HAS_EXPERT_MAP=has_emap,
            MUL_TOPK_WEIGHT_IN=apply_router_weight_on_input,
            ACT_TYPE=act_type,
            ALPHA=alpha,
            BETA=beta,
            LIMIT=limit,
            num_warps=4,
            num_stages=1,
        )
        bk_w2 = 512 if inter_dim >= 512 else (256 if inter_dim >= 256 else 64)
        _rdna3_mxfp4_w2_combine_gemv_kernel[(num_tokens, triton.cdiv(w2_dim, 8))](
            act_buf,
            w2,
            w2_scale,
            w2_bias if has_w2_bias else dummy_ptr,
            topk_ids_flat,
            topk_w_flat,
            expert_map if has_emap else dummy_ptr,
            output,
            w2_dim,
            inter_dim,
            act_buf.stride(0),
            w2.stride(0),
            w2.stride(1),
            w2_scale.stride(0),
            w2_scale.stride(1),
            w2_bias.stride(0) if has_w2_bias else 0,
            output.stride(0),
            TOP_K=top_k,
            BLOCK_N=8,
            BLOCK_K=bk_w2,
            HAS_BIAS=has_w2_bias,
            HAS_EXPERT_MAP=has_emap,
            MUL_TOPK_WEIGHT_OUT=not apply_router_weight_on_input,
            num_warps=2,
            num_stages=1,
        )
        return

    def _run_topk_reduce() -> None:
        reduce_bn = 256 if w2_dim >= 256 else 64
        _rdna3_mxfp4_topk_reduce_kernel[(triton.cdiv(w2_dim, reduce_bn), num_tokens)](
            w2_buf,
            topk_ids_flat,
            expert_map if has_emap else dummy_ptr,
            output,
            w2_dim,
            w2_buf.stride(0),
            output.stride(0),
            TOP_K=top_k,
            BLOCK_N=reduce_bn,
            HAS_EXPERT_MAP=has_emap,
            num_warps=4,
            num_stages=1,
        )

    # Regime 2: Adaptive 1/2/4-row grouped Wave32 GEMV (2 < M <= 6).
    if num_tokens <= 6 and activation_fn is not None:
        sorted_ids, expert_ids, num_post = moe_align_block_size(
            topk_ids,
            4,
            global_num_experts,
            expert_map,
        )
        num_m_blocks = expert_ids.shape[0]
        bn_g4 = 16

        def _launch_gemv4(
            a: torch.Tensor,
            w: torch.Tensor,
            s: torch.Tensor,
            b: torch.Tensor | None,
            out_t: torch.Tensor,
            n_dim: int,
            k_dim: int,
            tk_div: int,
            mul_in: bool,
            mul_out: bool,
        ) -> None:
            has_b = b is not None
            bk = 256 if k_dim >= 256 else 64
            _rdna3_mxfp4_grouped_gemv4_kernel[
                (triton.cdiv(n_dim, bn_g4), num_m_blocks)
            ](
                a,
                w,
                s,
                b if has_b else dummy_ptr,
                topk_w_flat,
                sorted_ids,
                expert_ids,
                num_post,
                out_t,
                n_dim,
                k_dim,
                num_slots,
                a.stride(0),
                w.stride(0),
                w.stride(1),
                s.stride(0),
                s.stride(1),
                b.stride(0) if has_b else 0,
                out_t.stride(0),
                TOP_K_DIV=tk_div,
                BLOCK_N=bn_g4,
                BLOCK_K=bk,
                HAS_BIAS=has_b,
                MUL_TOPK_WEIGHT_IN=mul_in,
                MUL_TOPK_WEIGHT_OUT=mul_out,
                num_warps=2,
                num_stages=1,
            )

        w13_out = workspace13.view(-1)[: num_slots * w13_dim].view(num_slots, w13_dim)
        _launch_gemv4(
            hidden_states,
            w1,
            w1_scale,
            w1_bias,
            w13_out,
            w13_dim,
            hidden_dim,
            top_k,
            apply_router_weight_on_input,
            False,
        )
        activation_fn(activation, act_buf, w13_out)
        _launch_gemv4(
            act_buf,
            w2,
            w2_scale,
            w2_bias,
            w2_buf,
            w2_dim,
            inter_dim,
            1,
            False,
            not apply_router_weight_on_input,
        )
        _run_topk_reduce()
        return

    # Regime 3: Grouped WMMA (tl.dot_scaled) with matrix_instr_nonkdim=16 and
    # K_ROTATE staggering for K % 1024 == 0 channel-camping avoidance.
    est_m_per_expert = num_slots / max(num_experts, 1)
    if est_m_per_expert <= 8.0:
        block_m, block_n, block_k, group_m, wpe = 16, 64, 256, 0, 1
    elif est_m_per_expert <= 24.0:
        block_m, block_n, block_k, group_m, wpe = 32, 64, 256, 0, 1
    else:
        block_m, block_n, block_k, group_m, wpe = 64, 128, 128, 4, 2

    sorted_ids, expert_ids, num_post = moe_align_block_size(
        topk_ids,
        block_m,
        global_num_experts,
        expert_map,
    )
    num_m_blocks = expert_ids.shape[0]

    def _launch_wmma(
        a: torch.Tensor,
        w: torch.Tensor,
        s: torch.Tensor,
        b: torch.Tensor | None,
        out_t: torch.Tensor,
        n_dim: int,
        k_dim: int,
        tk_div: int,
        fuse_act: bool,
        mul_in: bool,
        mul_out: bool,
    ) -> None:
        has_b = b is not None
        bk = 64 if k_dim < 128 else (min(block_k, 128) if k_dim < block_k else block_k)
        grid = (triton.cdiv(n_dim, block_n) * num_m_blocks,)
        _rdna3_mxfp4_grouped_wmma_kernel[grid](
            a,
            w,
            s,
            b if has_b else dummy_ptr,
            topk_w_flat,
            sorted_ids,
            expert_ids,
            num_post,
            out_t,
            n_dim,
            k_dim,
            num_slots,
            num_m_blocks,
            a.stride(0),
            w.stride(0),
            w.stride(1),
            s.stride(0),
            s.stride(1),
            b.stride(0) if has_b else 0,
            out_t.stride(0),
            TOP_K_DIV=tk_div,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=bk,
            GROUP_M=group_m,
            EVEN_K=(k_dim % bk == 0),
            EVEN_N=(n_dim % block_n == 0),
            K_ROTATE=(k_dim >= 1024 and k_dim % 1024 == 0),
            HAS_BIAS=has_b,
            FUSE_INTERLEAVED_ACT=fuse_act,
            MUL_TOPK_WEIGHT_IN=mul_in,
            MUL_TOPK_WEIGHT_OUT=mul_out,
            ACT_TYPE=act_type if fuse_act else 0,
            ALPHA=alpha if fuse_act else 1.0,
            BETA=beta if fuse_act else 0.0,
            LIMIT=limit if fuse_act else 0.0,
            num_warps=4,
            num_stages=1,
            waves_per_eu=wpe,
            matrix_instr_nonkdim=16,
        )

    fuse_interleaved = is_interleaved and can_fuse_act
    w13_out = (
        act_buf
        if fuse_interleaved
        else workspace13.view(-1)[: num_slots * w13_dim].view(num_slots, w13_dim)
    )
    _launch_wmma(
        hidden_states,
        w1,
        w1_scale,
        w1_bias,
        w13_out,
        w13_dim,
        hidden_dim,
        top_k,
        fuse_interleaved,
        apply_router_weight_on_input,
        False,
    )
    if not fuse_interleaved:
        assert activation_fn is not None
        activation_fn(activation, act_buf, w13_out)

    _launch_wmma(
        act_buf,
        w2,
        w2_scale,
        w2_bias,
        w2_buf,
        w2_dim,
        inter_dim,
        1,
        False,
        False,
        not apply_router_weight_on_input,
    )
    _run_topk_reduce()


class Rdna3TritonMxfp4Experts(mk.FusedMoEExpertsModular):
    """Pure-Triton W4A16 MXFP4 MoE experts for ROCm RDNA3.5 (gfx115x)."""

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def _supports_current_device() -> bool:
        return rdna3_triton_mxfp4_available()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim % 32 == 0

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        assert w1.dim() == 3 and w2.dim() == 3 and a1.dim() == 2
        assert topk_ids.size(0) == a1.size(0), f"{topk_ids.size(0)} != {a1.size(0)}"
        return w1.size(0), a1.size(0), w1.size(1), a1.size(-1), topk_ids.size(1)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # FusedMoEModularKernel aliases output with workspace13, so keep both
        # act_buf and w2_buf in workspace2 to prevent reduce/output races.
        act_dim = self.adjust_N_for_activation(N, activation)
        return ((M * topk, max(N, K)), (M * topk, act_dim + K), (M, K))

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        assert isinstance(self.w1_scale, torch.Tensor)
        assert isinstance(self.w2_scale, torch.Tensor)
        rdna3_triton_mxfp4_moe_forward(
            output=output,
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            quant_config=self.quant_config,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            workspace13=workspace13,
            workspace2=workspace2,
            apply_router_weight_on_input=apply_router_weight_on_input,
            activation_fn=self.activation,
        )
