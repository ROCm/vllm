# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 routed MoE layer: aiter_gluon_a8w4 against aiter_flydsl_mxfp4_bf16."""

import pytest
import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    KernelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1250  # noqa: E402

if not on_gfx1250():
    pytest.skip("gfx1250 only", allow_module_level=True)

E, TOPK, D, N = 64, 16, 3584, 768


def _layer(backend, weights, bias):
    config = VllmConfig(
        parallel_config=ParallelConfig(),
        kernel_config=KernelConfig(moe_backend=backend),
    )
    with set_current_vllm_config(config):
        if not torch.distributed.is_initialized():
            init_distributed_environment(1, 0, "tcp://127.0.0.1:29541", 0, "nccl")
            initialize_model_parallel(1)
            from vllm.v1.worker.workspace import init_workspace_manager

            init_workspace_manager(torch.device("cuda"))
        layer = FusedMoEFactory(
            num_experts=E,
            top_k=TOPK,
            hidden_size=D,
            intermediate_size=N,
            activation="situ",
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            renormalize=True,
            quant_config=Mxfp4Config(),
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            prefix=f"{backend}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=bias,
            params_dtype=torch.bfloat16,
        ).cuda()
        routed = layer.routed_experts
        for name, value in weights.items():
            getattr(routed, name).data.copy_(value)
        routed.quant_method.process_weights_after_loading(routed)
    return layer, config


def _forward(layer, config, x, logits):
    with set_current_vllm_config(config), set_forward_context(None, config):
        return layer.forward(hidden_states=x, router_logits=logits)


@pytest.mark.parametrize("num_tokens", [8, 1024])
def test_gluon_matches_flydsl(monkeypatch, num_tokens):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("AITER_FORCE_A8W4", "1")
    rocm_aiter_ops.refresh_env_variables()
    torch.manual_seed(0)
    weights = {
        "w13_weight": torch.randint(0, 256, (E, 2 * N, D // 2), dtype=torch.uint8),
        "w13_weight_scale": torch.randint(119, 122, (E, 2 * N, D // 32)),
        "w2_weight": torch.randint(0, 256, (E, D, N // 2), dtype=torch.uint8),
        "w2_weight_scale": torch.randint(119, 122, (E, D, N // 32)),
    }
    weights = {k: v.to(torch.uint8).cuda() for k, v in weights.items()}
    bias = torch.randn(E, device="cuda") * 0.1
    flydsl = _layer("aiter_flydsl_mxfp4_bf16", weights, bias)
    gluon = _layer("aiter_gluon_a8w4", weights, bias)
    experts = gluon[0].routed_experts.quant_method.moe_kernel.fused_experts
    # Run the Gluon chain at every size (small batches default to FlyDSL).
    experts.gluon_min_tokens = 1
    x = torch.randn(num_tokens, D, device="cuda").to(torch.bfloat16)
    logits = torch.randn(num_tokens, E, device="cuda")
    ref = _forward(*flydsl, x, logits).float()
    out = _forward(*gluon, x, logits).float()
    assert ((out - ref).norm() / ref.norm()).item() < 1e-2
