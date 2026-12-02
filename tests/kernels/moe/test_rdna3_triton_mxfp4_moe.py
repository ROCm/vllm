# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for RDNA3.5 (gfx115x) pure-Triton MXFP4 Fused MoE experts."""

from unittest.mock import patch

import pytest
import torch

from tests.quantization.reference_mxfp4 import dq_mxfp4_torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    mxfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.rdna3_triton_mxfp4_moe import (
    Rdna3TritonMxfp4Experts,
    rdna3_triton_mxfp4_available,
    rdna3_triton_mxfp4_moe_forward,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_kernel,
    make_mxfp4_moe_quant_config,
    mxfp4_round_up_hidden_size_and_intermediate_size,
    select_mxfp4_moe_backend,
)
from vllm.platforms import current_platform
from vllm.v1.worker.workspace import init_workspace_manager

requires_rdna3 = pytest.mark.skipif(
    not rdna3_triton_mxfp4_available(),
    reason="Requires ROCm RDNA3.5 (gfx115x) GPU",
)


def _make_moe_config(
    num_experts: int = 8,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    top_k: int = 2,
    activation: MoEActivation = MoEActivation.SWIGLUOAI,
    has_bias: bool = True,
    moe_backend: str = "auto",
) -> FusedMoEConfig:
    parallel = FusedMoEParallelConfig.make_no_parallel()
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        intermediate_size_per_partition=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        activation=activation,
        has_bias=has_bias,
        moe_backend=moe_backend,
    )


def _ref_mxfp4_moe(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_s: torch.Tensor,
    w2_s: torch.Tensor,
    topk_w: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
    w1_b: torch.Tensor | None = None,
    w2_b: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    apply_router_weight_on_input: bool = False,
    alpha: float = 1.702,
    beta: float = 1.0,
    limit: float = 7.0,
) -> torch.Tensor:
    M, H = x.shape
    top_k = topk_ids.shape[1]
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)

    for t in range(M):
        for k in range(top_k):
            gid = int(topk_ids[t, k].item())
            if gid < 0:
                continue
            eid = int(expert_map[gid].item()) if expert_map is not None else gid
            if eid < 0:
                continue
            tw = float(topk_w[t, k].item())
            w1_e = dq_mxfp4_torch(w1[eid], w1_s[eid], torch.bfloat16).float()
            w2_e = dq_mxfp4_torch(w2[eid], w2_s[eid], torch.bfloat16).float()

            inp = x[t].float() * (tw if apply_router_weight_on_input else 1.0)
            h = inp @ w1_e.T
            if w1_b is not None:
                h = h + w1_b[eid].float()

            if activation == MoEActivation.SWIGLUOAI:
                g = h[0::2].clamp(max=limit)
                u = h[1::2].clamp(-limit, limit)
                act = (g * torch.sigmoid(alpha * g) * (u + beta)).to(torch.bfloat16)
            elif activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
                d = h.shape[0] // 2
                g = h[:d].clamp(max=limit)
                u = h[d:].clamp(-limit, limit)
                act = (g * torch.sigmoid(alpha * g) * (u + beta)).to(torch.bfloat16)
            elif activation == MoEActivation.SILU:
                d = h.shape[0] // 2
                act = (torch.nn.functional.silu(h[:d]) * h[d:]).to(torch.bfloat16)
            else:
                raise ValueError(f"Unsupported test activation: {activation}")

            y = act.float() @ w2_e.T
            if w2_b is not None:
                y = y + w2_b[eid].float()
            out[t] += y * (1.0 if apply_router_weight_on_input else tw)
    return out.to(torch.bfloat16)


def _random_mxfp4_tensors(
    E: int,
    H: int,
    I: int,
    has_bias: bool,
    device: str = "cuda",
):
    w1 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    w1_s = torch.randint(
        121, 128, (E, 2 * I, H // 32), dtype=torch.uint8, device=device
    )
    w2_s = torch.randint(
        121, 128, (E, H, I // 32), dtype=torch.uint8, device=device
    )
    w1_b = (
        torch.randn(E, 2 * I, dtype=torch.bfloat16, device=device) * 0.1
        if has_bias
        else None
    )
    w2_b = (
        torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.1
        if has_bias
        else None
    )
    return w1, w2, w1_s, w2_s, w1_b, w2_b


def _run_and_assert_close(
    experts: Rdna3TritonMxfp4Experts,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_s: torch.Tensor,
    w2_s: torch.Tensor,
    w1_b: torch.Tensor | None,
    w2_b: torch.Tensor | None,
    tw: torch.Tensor,
    tid: torch.Tensor,
    activation: MoEActivation,
    apply_on_input: bool = False,
    alpha: float = 1.702,
    beta: float = 1.0,
    limit: float = 7.0,
    min_cos: float = 0.9998,
) -> None:
    M, H = x.shape
    E, N_w13, _ = w1.shape
    top_k = tid.shape[1]
    ws13_shape, ws2_shape, out_shape = experts.workspace_shapes(
        M, N_w13, H, top_k, E, E, None, activation
    )
    ws13 = torch.empty(ws13_shape, dtype=torch.bfloat16, device="cuda")
    ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device="cuda")
    # Alias output with workspace13 to mirror FusedMoEModularKernel.
    out = ws13.view(-1)[: out_shape[0] * out_shape[1]].view(out_shape)

    experts.apply(
        out,
        x,
        w1,
        w2,
        tw,
        tid,
        activation,
        E,
        None,
        None,
        None,
        ws13,
        ws2,
        None,
        apply_on_input,
    )
    ref = _ref_mxfp4_moe(
        x,
        w1,
        w2,
        w1_s,
        w2_s,
        tw,
        tid,
        activation,
        w1_b,
        w2_b,
        apply_router_weight_on_input=apply_on_input,
        alpha=alpha,
        beta=beta,
        limit=limit,
    )
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert not torch.isnan(out).any()
    assert cos >= min_cos, f"M={M}, act={activation}: cos={cos:.6f}"


@requires_rdna3
@pytest.mark.parametrize("M", [1, 4, 16, 64, 128])
def test_rdna3_triton_mxfp4_all_regimes(M: int):
    """Verify accuracy across Direct GEMV, Adaptive GEMV4, and all WMMA tiers."""
    torch.manual_seed(100 + M)
    E, H, I, top_k = 16, 512, 512, 4
    w1, w2, w1_s, w2_s, w1_b, w2_b = _random_mxfp4_tensors(E, H, I, has_bias=True)
    moe_cfg = _make_moe_config(
        E, H, I, top_k, MoEActivation.SWIGLUOAI, True, "rdna3_triton"
    )
    qcfg = mxfp4_w4a16_moe_quant_config(
        w1_bias=w1_b,
        w2_bias=w2_b,
        w1_scale=w1_s,
        w2_scale=w2_s,
        gemm1_alpha=1.702,
        gemm1_beta=1.0,
        gemm1_clamp_limit=7.0,
    )
    experts = Rdna3TritonMxfp4Experts(moe_cfg, qcfg)
    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.2
    probs = torch.softmax(torch.randn(M, E, device="cuda"), dim=-1)
    tw, tid = torch.topk(probs, top_k, dim=-1)
    tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.float32)
    tid = tid.to(torch.int32)
    _run_and_assert_close(
        experts,
        x,
        w1,
        w2,
        w1_s,
        w2_s,
        w1_b,
        w2_b,
        tw,
        tid,
        MoEActivation.SWIGLUOAI,
        min_cos=0.9999,
    )


@requires_rdna3
@pytest.mark.parametrize(
    "activation,has_bias,apply_on_input,top_k",
    [
        (MoEActivation.SWIGLUOAI, False, False, 4),
        (MoEActivation.SWIGLUOAI, True, True, 4),
        (MoEActivation.SILU, False, False, 6),
        (MoEActivation.SWIGLUOAI_UNINTERLEAVE, True, False, 4),
    ],
)
@pytest.mark.parametrize("M", [1, 4, 16])
def test_rdna3_triton_mxfp4_activations_and_options(
    activation: MoEActivation,
    has_bias: bool,
    apply_on_input: bool,
    top_k: int,
    M: int,
):
    """Verify activations, non-pow2 top_k, bias, and weight-on-input."""
    torch.manual_seed(7)
    E, H, I = 12, 288, 288  # Non-256-multiple shape (divisible by 32).
    w1, w2, w1_s, w2_s, w1_b, w2_b = _random_mxfp4_tensors(E, H, I, has_bias=has_bias)
    alpha = 1.702 if activation == MoEActivation.SWIGLUOAI else 1.0
    beta = 1.0 if activation == MoEActivation.SWIGLUOAI else 0.0
    limit = 7.0 if activation != MoEActivation.SILU else None
    moe_cfg = _make_moe_config(E, H, I, top_k, activation, has_bias, "rdna3_triton")
    qcfg = mxfp4_w4a16_moe_quant_config(
        w1_bias=w1_b,
        w2_bias=w2_b,
        w1_scale=w1_s,
        w2_scale=w2_s,
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=limit,
    )
    experts = Rdna3TritonMxfp4Experts(moe_cfg, qcfg)
    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.2
    probs = torch.softmax(torch.randn(M, E, device="cuda"), dim=-1)
    tw, tid = torch.topk(probs, top_k, dim=-1)
    tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.float32)
    tid = tid.to(torch.int32)
    _run_and_assert_close(
        experts,
        x,
        w1,
        w2,
        w1_s,
        w2_s,
        w1_b,
        w2_b,
        tw,
        tid,
        activation,
        apply_on_input,
        alpha,
        beta,
        limit or 7.0,
    )


@requires_rdna3
@pytest.mark.parametrize("M", [1, 4, 16])
def test_rdna3_triton_mxfp4_expert_map_and_aliased_modular_kernel(M: int):
    """Verify EP expert_map remapping and aliased workspace13/output."""
    init_workspace_manager("cuda")
    torch.manual_seed(19)
    global_E, local_E, H, I, top_k = 16, 8, 256, 256, 4
    w1, w2, w1_s, w2_s, w1_b, w2_b = _random_mxfp4_tensors(local_E, H, I, has_bias=True)
    expert_map = torch.full((global_E,), -1, dtype=torch.int32, device="cuda")
    expert_map[4:12] = torch.arange(local_E, dtype=torch.int32, device="cuda")

    moe_cfg = _make_moe_config(
        global_E, H, I, top_k, MoEActivation.SWIGLUOAI, True, "rdna3_triton"
    )
    qcfg = make_mxfp4_moe_quant_config(
        Mxfp4MoeBackend.RDNA3_TRITON,
        w1_scale=w1_s,
        w2_scale=w2_s,
        w1_bias=w1_b,
        w2_bias=w2_b,
        gemm1_alpha=1.702,
        gemm1_beta=1.0,
        swiglu_limit=7.0,
    )
    assert qcfg is not None
    kernel = make_mxfp4_moe_kernel(
        moe_quant_config=qcfg,
        moe_config=moe_cfg,
        experts_cls=Rdna3TritonMxfp4Experts,
        mxfp4_backend=Mxfp4MoeBackend.RDNA3_TRITON,
    )

    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.2
    tw, tid = torch.topk(
        torch.softmax(torch.randn(M, global_E, device="cuda"), dim=-1), top_k, dim=-1
    )
    tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.float32)
    tid = tid.to(torch.int32)

    out = kernel.apply(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weights=tw,
        topk_ids=tid,
        activation=MoEActivation.SWIGLUOAI,
        global_num_experts=global_E,
        apply_router_weight_on_input=False,
        expert_map=expert_map,
    )
    ref = _ref_mxfp4_moe(
        x,
        w1,
        w2,
        w1_s,
        w2_s,
        tw,
        tid,
        MoEActivation.SWIGLUOAI,
        w1_b,
        w2_b,
        expert_map=expert_map,
    )
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos >= 0.9998, f"EP M={M}: cos={cos:.6f}"


@requires_rdna3
@pytest.mark.parametrize("M", [1, 4, 16])
def test_rdna3_triton_mxfp4_hip_graph_capture(M: int):
    """Verify Direct GEMV (M=1), Adaptive GEMV4 (M=4), and WMMA (M=16) HIP Graphs."""
    torch.manual_seed(99)
    E, H, I, top_k = 8, 256, 256, 4
    w1, w2, w1_s, w2_s, w1_b, w2_b = _random_mxfp4_tensors(E, H, I, has_bias=True)
    moe_cfg = _make_moe_config(
        E, H, I, top_k, MoEActivation.SWIGLUOAI, True, "rdna3_triton"
    )
    qcfg = mxfp4_w4a16_moe_quant_config(
        w1_bias=w1_b,
        w2_bias=w2_b,
        w1_scale=w1_s,
        w2_scale=w2_s,
        gemm1_alpha=1.702,
        gemm1_beta=1.0,
        gemm1_clamp_limit=7.0,
    )
    experts = Rdna3TritonMxfp4Experts(moe_cfg, qcfg)
    ws13_shape, ws2_shape, out_shape = experts.workspace_shapes(
        M, 2 * I, H, top_k, E, E, None, MoEActivation.SWIGLUOAI
    )
    ws13 = torch.empty(ws13_shape, dtype=torch.bfloat16, device="cuda")
    ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device="cuda")
    out_graph = ws13.view(-1)[: out_shape[0] * out_shape[1]].view(out_shape)

    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 0.2
    probs = torch.softmax(torch.randn(M, E, device="cuda"), dim=-1)
    tw, tid = torch.topk(probs, top_k, dim=-1)
    tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.float32)
    tid = tid.to(torch.int32)

    experts.apply(
        out_graph,
        x,
        w1,
        w2,
        tw,
        tid,
        MoEActivation.SWIGLUOAI,
        E,
        None,
        None,
        None,
        ws13,
        ws2,
        None,
        False,
    )
    torch.accelerator.synchronize()
    expected = out_graph.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        experts.apply(
            out_graph,
            x,
            w1,
            w2,
            tw,
            tid,
            MoEActivation.SWIGLUOAI,
            E,
            None,
            None,
            None,
            ws13,
            ws2,
            None,
            False,
        )
    out_graph.zero_()
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out_graph, expected)


def test_rdna3_triton_mxfp4_oracle_selection_and_alignment():
    """Verify oracle selects RDNA3_TRITON on gfx115x and aligns to 32."""
    h, i = mxfp4_round_up_hidden_size_and_intermediate_size(
        Mxfp4MoeBackend.RDNA3_TRITON, 2880, 2880
    )
    assert (h, i) == (2880, 2880)
    h2, i2 = mxfp4_round_up_hidden_size_and_intermediate_size(
        Mxfp4MoeBackend.RDNA3_TRITON, 2880, 720
    )
    assert (h2, i2) == (2880, 736)

    w1 = torch.empty((2, 64, 16), dtype=torch.uint8)
    w2 = torch.empty((2, 32, 16), dtype=torch.uint8)
    w1_s = torch.empty((2, 64, 1), dtype=torch.uint8)
    w2_s = torch.empty((2, 32, 1), dtype=torch.uint8)
    conv = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
        Mxfp4MoeBackend.RDNA3_TRITON, torch.nn.Module(), w1, w2, w1_s, w2_s
    )
    assert conv[0] is w1 and conv[1] is w2 and conv[2] is w1_s and conv[3] is w2_s

    if rdna3_triton_mxfp4_available():
        with patch(
            "vllm.model_executor.layers.fused_moe.oracle.mxfp4."
            "_user_moe_activation_override",
            return_value=None,
        ):
            moe_cfg = _make_moe_config(
                32, 2880, 2880, 4, MoEActivation.SWIGLUOAI, True, "auto"
            )
            backend, cls = select_mxfp4_moe_backend(moe_cfg)
            assert backend == Mxfp4MoeBackend.RDNA3_TRITON
            assert cls is Rdna3TritonMxfp4Experts

            moe_cfg_oai = _make_moe_config(
                32, 2880, 2880, 4, MoEActivation.SWIGLUOAI, True, "triton"
            )
            backend_oai, _ = select_mxfp4_moe_backend(moe_cfg_oai)
            assert backend_oai == Mxfp4MoeBackend.TRITON

    if current_platform.is_rocm():
        with patch("vllm.platforms.rocm.on_gfx115x", return_value=False):
            assert not Rdna3TritonMxfp4Experts._supports_current_device()


@requires_rdna3
@pytest.mark.parametrize("K", [768, 1024, 2880])
def test_rdna3_triton_mxfp4_k_rotate_and_empty_batch(K: int):
    """Verify EVEN_K/non-EVEN_K, K_ROTATE (K % 1024 == 0), and M=0 guard."""
    torch.manual_seed(300 + K)
    E, I, top_k, M = 8, 256, 4, 16
    w1, w2, w1_s, w2_s, w1_b, w2_b = _random_mxfp4_tensors(E, K, I, has_bias=True)
    moe_cfg = _make_moe_config(
        E, K, I, top_k, MoEActivation.SWIGLUOAI, True, "rdna3_triton"
    )
    qcfg = mxfp4_w4a16_moe_quant_config(
        w1_bias=w1_b,
        w2_bias=w2_b,
        w1_scale=w1_s,
        w2_scale=w2_s,
        gemm1_alpha=1.702,
        gemm1_beta=1.0,
        gemm1_clamp_limit=7.0,
    )
    experts = Rdna3TritonMxfp4Experts(moe_cfg, qcfg)

    # Empty batch M=0 must return cleanly without launching kernels.
    empty_x = torch.empty((0, K), dtype=torch.bfloat16, device="cuda")
    empty_out = torch.empty((0, K), dtype=torch.bfloat16, device="cuda")
    empty_tw = torch.empty((0, top_k), dtype=torch.float32, device="cuda")
    empty_tid = torch.empty((0, top_k), dtype=torch.int32, device="cuda")
    rdna3_triton_mxfp4_moe_forward(
        empty_out,
        empty_x,
        w1,
        w2,
        w1_s,
        w2_s,
        empty_tw,
        empty_tid,
        MoEActivation.SWIGLUOAI,
        qcfg,
        E,
        None,
        empty_out,
        empty_out,
        False,
    )

    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.2
    probs = torch.softmax(torch.randn(M, E, device="cuda"), dim=-1)
    tw, tid = torch.topk(probs, top_k, dim=-1)
    tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.float32)
    tid = tid.to(torch.int32)
    _run_and_assert_close(
        experts,
        x,
        w1,
        w2,
        w1_s,
        w2_s,
        w1_b,
        w2_b,
        tw,
        tid,
        MoEActivation.SWIGLUOAI,
    )

