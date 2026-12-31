# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fused_moe_kernel_gptq_awq for symmetric int4 group-32 weights: each packed
byte is loaded once, dequantized in fp32 and rounded to bf16 as the
stock kernel does, and its two nibbles feed separate dot
products against the even and odd activation columns."""

from vllm.triton_utils import tl, triton


@triton.jit
def fused_moe_kernel_gptq_awq_packed(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    b_zp_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_bze,
    stride_bzk,
    stride_bzn,
    block_k_diviable: tl.constexpr,
    group_size: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    has_zp: tl.constexpr,
    use_int4_w4a16: tl.constexpr,
    use_int8_w8a16: tl.constexpr,
    USE_TD: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if off_experts == -1:
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
        tl.store(
            c_ptrs,
            tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type),
            mask=c_mask,
        )
        return

    BKH: tl.constexpr = BLOCK_SIZE_K // 2
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_kp = tl.arange(0, BKH)
    # B tile [BKH, BN] of packed bytes; memory-contiguous along dim0 (K)
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_kp[:, None] * stride_bk
        + offs_bn[None, :] * stride_bn
    )
    s_ptrs = (
        b_scale_ptr
        + off_experts * stride_bse
        + (offs_kp[:, None] // (group_size // 2)) * stride_bsk
        + offs_bn[None, :] * stride_bsn
    )
    a_base = a_ptr + (offs_token[:, None] // top_k) * stride_am
    a_ptrs0 = a_base + (2 * offs_kp[None, :]) * stride_ak
    a_ptrs1 = a_ptrs0 + stride_ak
    amask = token_mask[:, None]
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_SIZE_K):
        b = tl.load(b_ptrs)
        s = tl.load(s_ptrs)
        a0 = tl.load(a_ptrs0, mask=amask, other=0.0)
        a1 = tl.load(a_ptrs1, mask=amask, other=0.0)
        # OR-ing a nibble n into the bits of bf16 128.0 gives exactly 128 + n.
        # Activations stay bf16: fp16 would turn large values into inf.
        lo = ((b & 0xF).to(tl.uint16) | 0x4300).to(tl.bfloat16, bitcast=True)
        hi = ((b >> 4).to(tl.uint16) | 0x4300).to(tl.bfloat16, bitcast=True)
        s32 = s.to(tl.float32)
        wlo = ((lo.to(tl.float32) - 136.0) * s32).to(tl.bfloat16)
        whi = ((hi.to(tl.float32) - 136.0) * s32).to(tl.bfloat16)
        acc = tl.dot(a0, wlo, acc=acc)
        acc = tl.dot(a1, whi, acc=acc)
        b_ptrs += BKH * stride_bk
        s_ptrs += (BLOCK_SIZE_K // group_size) * stride_bsk
        a_ptrs0 += BLOCK_SIZE_K * stride_ak
        a_ptrs1 += BLOCK_SIZE_K * stride_ak
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        acc = acc * moe_weight[:, None]
    acc = acc.to(compute_type)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)
