# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for the RDNA4 group-32 W4A16 decode GEMM."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx12x

if not on_gfx12x():
    pytest.skip("gfx12 only", allow_module_level=True)

from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (
    pack_int4_exllama_shuffle,
)
from vllm.model_executor.kernels.linear.mixed_precision.w4a16_dec import (
    w4a16_dec_dispatch,
    w4a16_dec_supported,
)

GROUP_SIZE = 32


# (N, K): the tuned shapes and one that takes the default entry.
@pytest.mark.parametrize(
    "n, k", [(1344, 2048), (5120, 768), (8960, 512), (2048, 5120), (100, 640)]
)
@pytest.mark.parametrize("m", [6, 15, 16, 17, 33, 64])
def test_w4a16_group32_decode(m: int, n: int, k: int):
    torch.manual_seed(0)
    nibbles = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.uint8)
    scales = (torch.rand(n, k // GROUP_SIZE, device="cuda") * 0.01).to(torch.bfloat16)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    packed = pack_int4_exllama_shuffle(nibbles)

    assert w4a16_dec_supported(x, packed, GROUP_SIZE, False, None)
    out = w4a16_dec_dispatch(x, packed, scales, GROUP_SIZE)

    weight = (nibbles.float() - 8) * scales.float().repeat_interleave(GROUP_SIZE, 1)
    expected = x.float() @ weight.T
    # Weights and the output are each rounded to bf16.
    bound = (x.float().abs() @ weight.abs().T + expected.abs()) * 2**-8
    assert ((out.float() - expected).abs() <= bound).all()
