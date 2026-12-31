# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton decode GEMM for symmetric group-32 int4 weights in the ExLlama-shuffle
layout [N, K // 8] int32. BKW packed words are read per K step, so BLOCK_K is
not limited to the group size."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def w4a16_dec_kernel(
    a_ptr,
    b_ptr,
    s_ptr,
    c_ptr,
    M,
    N,
    K8,
    stride_am,
    stride_bn,
    stride_sn,
    G8: tl.constexpr,
    ZP_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BKW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_i = tl.arange(0, BKW)
    nmask = offs_n < N
    mmask = offs_m < M
    b_ptrs = b_ptr + offs_n[None, :].to(tl.int64) * stride_bn + offs_i[:, None]
    s_ptrs = s_ptr + offs_n[None, :].to(tl.int64) * stride_sn + (offs_i[:, None] // G8)
    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_i[None, :] * 8
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K8, BKW):
        b = tl.load(b_ptrs, mask=nmask[None, :], other=0)
        sc = tl.load(s_ptrs, mask=nmask[None, :], other=1.0)
        for j in tl.static_range(8):
            q = (b >> ((j // 2) * 4 + (j % 2) * 16)) & 0xF
            w = (q - ZP_BIAS).to(sc.dtype) * sc
            a = tl.load(a_ptrs + j, mask=mmask[:, None], other=0.0)
            acc = tl.dot(a, w, acc=acc)
        b_ptrs += BKW
        s_ptrs += BKW // G8
        a_ptrs += BKW * 8
    c_ptrs = c_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
    tl.store(
        c_ptrs, acc.to(c_ptr.type.element_ty), mask=mmask[:, None] & nmask[None, :]
    )


def w4a16_dec(
    a,
    b_q,
    scales,
    group_size,
    zp_bias=8,
    BLOCK_M=None,
    BLOCK_N=16,
    BKW=16,
    num_warps=2,
    num_stages=None,
):
    M, K = a.shape
    N = b_q.shape[0]
    if BLOCK_M is None:
        BLOCK_M = 16 if M <= 16 else 32 if M <= 32 else 64
    c = torch.empty((M, N), dtype=a.dtype, device=a.device)
    grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))
    kw = {} if num_stages is None else dict(num_stages=num_stages)
    w4a16_dec_kernel[grid](
        a,
        b_q,
        scales,
        c,
        M,
        N,
        K // 8,
        a.stride(0),
        b_q.stride(0),
        scales.stride(0),
        G8=group_size // 8,
        ZP_BIAS=zp_bias,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BKW=BKW,
        num_warps=num_warps,
        **kw,
    )
    return c


# (N, K) -> per M-bucket (BLOCK_N, BKW, num_warps, num_stages), tuned on gfx1201.
_DEFAULT = {16: (64, 32, 4, None), 32: (64, 16, 4, 2), 64: (64, 16, 8, 2)}
_TABLE = {
    (1344, 2048): {16: (64, 32, 4, None), 32: (64, 16, 4, 2), 64: (64, 16, 8, 2)},
    (5120, 768): {16: (64, 32, 4, 2), 32: (64, 16, 4, 2), 64: (64, 16, 8, None)},
    (8960, 512): {16: (64, 32, 4, 2), 32: (64, 16, 4, 2), 64: (64, 16, 8, 2)},
    (2048, 5120): {16: (64, 32, 4, None), 32: (64, 64, 8, None), 64: (64, 16, 8, 2)},
}


def w4a16_dec_supported(a, b_q, group_size, has_zp, bias):
    if has_zp or bias is not None or group_size != 32:
        return False
    M, K = a.shape
    if (
        not (6 <= M <= 64)
        or a.dtype != torch.bfloat16
        or a.stride(1) != 1
        or b_q.stride(1) != 1
    ):
        return False
    return (K // 8) % 16 == 0


def w4a16_dec_dispatch(a, b_q, scales, group_size):
    M, K = a.shape
    N = b_q.shape[0]
    bucket = 16 if M <= 16 else 32 if M <= 32 else 64
    bn, bkw, nw, ns = _TABLE.get((N, K), _DEFAULT)[bucket]
    if (K // 8) % bkw:
        bkw = 16
    return w4a16_dec(
        a,
        b_q.view(torch.int32),
        scales,
        group_size,
        BLOCK_N=bn,
        BKW=bkw,
        num_warps=nw,
        num_stages=ns,
    )
