# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton fp32 GEMM y = x @ w.T for a few rows of x and of w, such as a MoE
router gate, on RDNA4."""

import torch

from vllm.triton_utils import tl, triton

_BLOCK_K = 64
_MAX_M = 64
_MAX_N = 256


@triton.jit
def _fp32_gemv_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm,
    stride_wn,
    stride_ym,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per output column (row of w).
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + pid_n * stride_wn + offs_k
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        w = tl.load(w_ptrs)
        acc += tl.sum(x * w[None, :], axis=1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    tl.store(y_ptr + offs_m * stride_ym + pid_n, acc, mask=offs_m < M)


def fp32_small_gemv_supported(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    return (
        bias is None
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
        and x.dim() == 2
        and weight.dim() == 2
        and x.shape[0] <= _MAX_M
        and weight.shape[0] <= _MAX_N
        # The kernel has no K tail.
        and weight.shape[1] % _BLOCK_K == 0
        and x.stride(1) == 1
        and weight.is_contiguous()
    )


def fp32_small_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    N = weight.shape[0]
    y = torch.empty((M, N), dtype=torch.float32, device=x.device)
    _fp32_gemv_kernel[(N,)](
        x,
        weight,
        y,
        M,
        N,
        K,
        x.stride(0),
        weight.stride(0),
        y.stride(0),
        BLOCK_M=triton.next_power_of_2(max(M, 1)),
        BLOCK_K=_BLOCK_K,
        num_warps=8,
    )
    return y
