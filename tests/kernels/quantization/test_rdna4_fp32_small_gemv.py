# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for the RDNA4 fp32 small-batch GEMV used by MoE router gates."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm.platforms.rocm import on_rdna4

if not on_rdna4():
    pytest.skip("RDNA4 only", allow_module_level=True)

from vllm.model_executor.layers.fp32_small_gemm import (
    fp32_small_gemv,
    fp32_small_gemv_supported,
)


@pytest.mark.parametrize("m", [1, 5, 15, 33, 64])
@pytest.mark.parametrize("n, k", [(64, 2048), (3, 64), (256, 128)])
def test_fp32_router_gemv(m: int, n: int, k: int):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.float32)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)

    assert fp32_small_gemv_supported(x, w, None)
    expected = (x.double() @ w.double().T).float()
    # The error of an fp32 dot product grows with the sum of |x_i * w_i|.
    bound = (x.abs() @ w.abs().T) * 1e-6
    assert ((fp32_small_gemv(x, w) - expected).abs() <= bound).all()


@pytest.mark.parametrize("k", [32, 96])
def test_fp32_router_gemv_rejects_k_tail(k: int):
    x = torch.zeros(4, k, device="cuda", dtype=torch.float32)
    w = torch.zeros(8, k, device="cuda", dtype=torch.float32)
    assert not fp32_small_gemv_supported(x, w, None)
