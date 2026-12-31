# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for the packed-dequant int4 W4A16 fused MoE kernel on gfx12."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx12x

if not on_gfx12x():
    pytest.skip("gfx12 only", allow_module_level=True)

from vllm.model_executor.layers.fused_moe import fused_moe, moe_wna16_packed
from vllm.model_executor.layers.fused_moe.fused_moe import (
    invoke_fused_moe_wna16_triton_kernel,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.triton_utils import tl

NUM_EXPERTS = 6
TOP_K = 4


class _Spy:
    def __init__(self, kernel):
        self.kernel = kernel
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append(kwargs)
            self.kernel[grid](*args, **kwargs)

        return launch


def _run(
    a, packed, scales, topk_ids, topk_weights, mul_routed_weight, config, group_size=32
):
    m, n = a.shape[0], packed.shape[1]
    sorted_ids, expert_ids, num_post_padded = moe_align_block_size(
        topk_ids, config["BLOCK_SIZE_M"], NUM_EXPERTS
    )
    c = torch.full((m, TOP_K, n), float("nan"), device="cuda", dtype=a.dtype)
    invoke_fused_moe_wna16_triton_kernel(
        a,
        packed,
        c,
        scales,
        None,
        topk_weights.view(-1),
        sorted_ids,
        expert_ids,
        num_post_padded,
        mul_routed_weight,
        TOP_K,
        dict(config),
        tl.bfloat16,
        False,
        True,
        [0, group_size],
    )
    return c


def _check(
    m, n, k, block_n, block_k, mul_routed_weight, spike, monkeypatch, group_size=32
):
    torch.manual_seed(0)
    nibbles = torch.randint(
        0, 16, (NUM_EXPERTS, n, k), device="cuda", dtype=torch.uint8
    )
    packed = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
    scales = (torch.rand(NUM_EXPERTS, n, k // group_size, device="cuda") * 0.01).to(
        torch.bfloat16
    )
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    if spike is not None:
        a[:, 3] = spike
    topk_ids = torch.stack([torch.randperm(NUM_EXPERTS)[:TOP_K] for _ in range(m)]).to(
        "cuda", torch.int32
    )
    topk_weights = torch.rand(m, TOP_K, device="cuda", dtype=torch.float32)

    packed_spy = _Spy(moe_wna16_packed.fused_moe_kernel_gptq_awq_packed)
    monkeypatch.setattr(
        moe_wna16_packed, "fused_moe_kernel_gptq_awq_packed", packed_spy
    )
    stock_spy = _Spy(fused_moe.fused_moe_kernel_gptq_awq)
    monkeypatch.setattr(fused_moe, "fused_moe_kernel_gptq_awq", stock_spy)
    config = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": 1,
        "SPLIT_K": 1,
        "num_warps": 4,
        "num_stages": 2,
        "PACKED_DEQUANT": 1,
    }
    out = _run(
        a, packed, scales, topk_ids, topk_weights, mul_routed_weight, config, group_size
    )
    if group_size == 32:
        assert len(packed_spy.launches) == 1 and not stock_spy.launches
    else:
        # The stock kernel must not inherit the packed kernel's tiles.
        assert len(stock_spy.launches) == 1 and not packed_spy.launches
        assert stock_spy.launches[0]["BLOCK_SIZE_N"] == 64
        assert stock_spy.launches[0]["BLOCK_SIZE_K"] == 32

    weight = (nibbles.double() - 8) * scales.double().repeat_interleave(group_size, -1)
    selected = weight[topk_ids.long()]  # [m, TOP_K, n, k]
    expected = torch.einsum("mk,mtnk->mtn", a.double(), selected)
    magnitude = torch.einsum("mk,mtnk->mtn", a.double().abs(), selected.abs())
    if mul_routed_weight:
        expected = expected * topk_weights[..., None].double()
        magnitude = magnitude * topk_weights[..., None].double()
    assert torch.isfinite(out).all()
    # Weights and the output are each rounded to 16 bits.
    bound = (magnitude + expected.abs()) * 2**-8
    assert ((out.double() - expected).abs() <= bound).all()


@pytest.mark.parametrize("m", [1, 6, 16, 33, 128])
@pytest.mark.parametrize("block_n, block_k", [(128, 64), (64, 64), (64, 128)])
@pytest.mark.parametrize("mul_routed_weight", [False, True])
def test_packed_dequant_moe(m, block_n, block_k, mul_routed_weight, monkeypatch):
    _check(m, 192, 512, block_n, block_k, mul_routed_weight, None, monkeypatch)


# The stock kernel keeps activations in bf16, so values beyond the fp16 range
# must not turn into inf here either.
@pytest.mark.parametrize("spike", [6e4, 1e5, -3e5])
def test_packed_dequant_moe_large_activations(spike, monkeypatch):
    _check(6, 192, 512, 64, 128, False, spike, monkeypatch)


def test_other_group_size_uses_stock_tiles(monkeypatch):
    _check(6, 192, 512, 64, 128, False, None, monkeypatch, group_size=64)
