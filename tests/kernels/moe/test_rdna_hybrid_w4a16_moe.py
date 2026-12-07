# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for RDNAHybridW4A16Experts (HIP decode + Triton prefill).

Compares both paths against torch_experts on dequantized int4 weights,
symmetric or with zero points, loaded through the same repack as
compressed-tensors and MoeWNA16 (AWQ) checkpoints.
"""

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from tests.kernels.utils import torch_experts
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import fused_topk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import int4_w4a16_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts.rdna_hybrid_w4a16_moe import (
    RDNAHybridW4A16Experts,
    _process_weights_rdna_hybrid,
    rdna_hybrid_w4a16_moe_kernel_available,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32,
)
from vllm.scalar_type import scalar_types
from vllm.triton_utils import tl


def _wmma_gemm1_available() -> bool:
    return hasattr(torch.ops, "_rocm_C") and hasattr(
        torch.ops._rocm_C, "fused_moe_wmma_int4_gemm"
    )


def _make_weights(
    E: int,
    K: int,
    N: int,
    group_size: int,
    dtype: torch.dtype,
    moe_wna16_layout: bool = False,
    asym: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Returns the checkpoint-layout weights, [E, N, K//G] scales, zero points
    (None unless asym) and the dequantized [E, N, K] reference.

    compressed-tensors: [E, N, K//8] int32 weights, [E, N//8, K//G] int32
    zero points. MoeWNA16: [E, N, K//2] uint8 weights, [E, N//2, K//G] uint8
    zero points, the even index in the low nibble.
    """
    G = K // group_size
    w = torch.randn(E, N, G, group_size, device="cuda") / 10
    if asym:
        w_min = w.amin(dim=-1, keepdim=True)
        w_max = w.amax(dim=-1, keepdim=True)
        scales = ((w_max - w_min) / 15).clamp(min=1e-5)
        zp = torch.round(-w_min / scales).clamp(0, 15).to(torch.int32)
        w_q = (torch.round(w / scales).to(torch.int32) + zp).clamp(0, 15)
    else:
        scales = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 7
        zp = torch.full_like(scales, 8, dtype=torch.int32)
        w_q = torch.round(w / scales).clamp(-7, 7).to(torch.int32) + 8
    w_ref = ((w_q - zp) * scales).reshape(E, N, K).to(dtype)
    w_q = w_q.reshape(E, N, K)
    zp = zp.reshape(E, N, G)
    scales = scales.reshape(E, N, G).to(dtype)

    if moe_wna16_layout:
        w_packed = (w_q[..., 1::2] << 4 | w_q[..., ::2]).to(torch.uint8)
        zp_packed = (zp[:, 1::2] << 4 | zp[:, ::2]).to(torch.uint8)
    else:
        w_packed = torch.stack(
            [
                pack_quantized_values_into_int32(w_q[e], scalar_types.uint4, 1)
                for e in range(E)
            ]
        )
        zp_packed = torch.stack(
            [
                pack_quantized_values_into_int32(zp[e], scalar_types.uint4, 0)
                for e in range(E)
            ]
        )
    return w_packed, scales, zp_packed if asym else None, w_ref


def _make_experts(
    e: int,
    topk: int,
    k: int,
    n: int,
    group_size: int,
    dtype: torch.dtype,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
) -> RDNAHybridW4A16Experts:
    quant_config = int4_w4a16_moe_quant_config(
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_zp=w1_zp,
        w2_zp=w2_zp,
        block_shape=[0, group_size],
    )
    moe_config = make_dummy_moe_config(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        in_dtype=dtype,
    )
    return RDNAHybridW4A16Experts(moe_config=moe_config, quant_config=quant_config)


def _run(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    group_size: int,
    dtype: torch.dtype = torch.float16,
    apply_router_weight_on_input: bool = False,
    moe_wna16_layout: bool = False,
    asym: bool = False,
):
    torch.manual_seed(1)
    w1, w1_scale, w1_zp, w1_ref = _make_weights(
        e, k, 2 * n, group_size, dtype, moe_wna16_layout, asym
    )
    w2, w2_scale, w2_zp, w2_ref = _make_weights(
        e, n, k, group_size, dtype, moe_wna16_layout, asym
    )
    w1, w2, w1_scale, w2_scale, w1_zp, w2_zp, *_ = _process_weights_rdna_hybrid(
        w1, w2, w1_scale, w2_scale, w1_zp, w2_zp
    )

    hidden = torch.randn(m, k, device="cuda", dtype=dtype) / 10
    scores = torch.randn(m, e, device="cuda", dtype=dtype)
    topk_weights, topk_ids, _ = fused_topk(hidden, scores, topk, False)

    kernel = mk.FusedMoEKernel(
        MoEPrepareAndFinalizeNoDPEPModular(),
        _make_experts(
            e, topk, k, n, group_size, dtype, w1_scale, w2_scale, w1_zp, w2_zp
        ),
    )

    with set_current_vllm_config(VllmConfig()):
        ref = torch_experts(
            hidden,
            w1_ref,
            w2_ref,
            topk_weight=topk_weights,
            topk_ids=topk_ids,
            global_num_experts=e,
            apply_router_weights_on_input=apply_router_weight_on_input,
        )
        out = kernel.apply(
            hidden_states=hidden,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )
    atol = 2e-2 if dtype == torch.float16 else 4e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=0)
    # Outputs are small, so atol alone misses scale errors (e.g. a router
    # weight applied twice).
    assert (out - ref).float().norm() <= 0.02 * ref.float().norm()


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize("m", [1, 4, 16, 64])
@pytest.mark.parametrize(
    "n,k",
    [
        (256, 256),
        (512, 256),
        # Qwen3.5-A3B gate_up (K=2048) and down (K=512): tuned decode paths.
        (1024, 2048),
        (2048, 512),
    ],
)
@pytest.mark.parametrize("e,topk", [(8, 1), (8, 2), (16, 4), (16, 8)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_rdna_hybrid_w4a16_moe(m, n, k, e, topk, dtype, group_size, workspace_init):
    """HIP for decode (m <= 5); WMMA GEMM1 (bf16, top_k=8, group size 128) or
    Triton for prefill."""
    _run(m, n, k, e, topk, group_size, dtype)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize("group_size", [32, 64])
def test_rdna_hybrid_w4a16_moe_small_group_large_alignment(group_size, workspace_init):
    """Experts average a full large block: the large small-group alignment."""
    m, n, k, e, topk = 512, 768, 2048, 8, 2
    assert m * topk / e >= RDNAHybridW4A16Experts.TRITON_SMALL_GROUP_BLOCK_SIZE_M_LARGE
    _run(m, n, k, e, topk, group_size)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize("asym", [False, True])
def test_rdna_hybrid_w4a16_moe_k_tile_does_not_divide_k(asym, workspace_init):
    """K = 96 is three groups of 32, so the multi-group K tiles of both GEMMs
    do not divide it and the launch falls back to one group per tile."""
    _run(64, 96, 96, 8, 2, 32, asym=asym)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize("m", [1, 4, 16])
def test_rdna_hybrid_w4a16_moe_small_group_force_triton(m, monkeypatch, workspace_init):
    """Tiny batches on Triton: the launch cap must count alignment blocks,
    not BLOCK_SIZE_M blocks."""
    monkeypatch.setattr(RDNAHybridW4A16Experts, "MAX_SKINNY_BATCH_SIZE", 0)
    _run(m, 256, 256, 8, 2, 32)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize("m", [1, 64])
@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("asym", [False, True])
def test_rdna_hybrid_w4a16_moe_moe_wna16_layout(
    m, group_size, dtype, asym, workspace_init
):
    """MoeWNA16 (AWQ) uint8 weights and zero points through the same repack."""
    _run(m, 256, 512, 8, 2, group_size, dtype, moe_wna16_layout=True, asym=asym)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
# m=64 and m=512 reach both small-group prefill alignments.
@pytest.mark.parametrize("m", [1, 4, 64, 512])
@pytest.mark.parametrize("n,k", [(256, 256), (1024, 2048), (2048, 512)])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rdna_hybrid_w4a16_moe_asym(m, n, k, group_size, dtype, workspace_init):
    """Per-group zero points on both the HIP decode and Triton paths."""
    _run(m, n, k, 16, 4, group_size, dtype, asym=True)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize("m", [1, 64, 512])
def test_rdna_hybrid_w4a16_moe_asym_wmma_shape(m, workspace_init):
    """Zero points on a shape the symmetric-only WMMA GEMM1 would otherwise
    take (bf16, group size 128, top_k 8, N % 256 == 0): Triton must run it."""
    _run(m, 1024, 2048, 16, 8, 128, torch.bfloat16, asym=True)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize("m", [1, 4, 16, 64])
def test_rdna_hybrid_w4a16_moe_router_weight_on_input(m, workspace_init):
    """Router weight is applied once (topk == 1 only): HIP and Triton."""
    _run(m, 256, 256, 8, 1, 128, apply_router_weight_on_input=True)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize(
    "m,k",
    [
        (1, 256),
        # block_size_m 2 and 4.
        (8, 256),
        (16, 256),
        (64, 256),
        # K * block_size_m exceeds the MoE LDS budget: the non-sml kernel.
        (16, 4096),
    ],
)
@pytest.mark.parametrize("group_size", [32, 128])
def test_rdna_hybrid_w4a16_moe_force_hip(m, k, group_size, monkeypatch, workspace_init):
    monkeypatch.setattr(RDNAHybridW4A16Experts, "MAX_SKINNY_BATCH_SIZE", 10000)
    _run(m, 256, k, 8, 2, group_size)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available() or not _wmma_gemm1_available(),
    reason="WMMA GEMM1 op is not available",
)
@pytest.mark.parametrize("padded_rows", [False, True])
@pytest.mark.parametrize("K,N", [(2048, 1024), (1024, 512)])
@pytest.mark.parametrize("num_tokens", [6, 33, 256, 2048])
def test_fused_moe_wmma_int4_gemm_matches_triton(num_tokens, K, N, padded_rows):
    from vllm import _custom_ops as ops
    from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (  # noqa: E501
        pack_int4_exllama_shuffle,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        invoke_fused_moe_kernel_hybrid_triton,
    )

    E, top_k, group_size, block_m = 64, 8, 128, 32
    torch.manual_seed(0)
    device = "cuda"

    w_q = torch.randint(0, 16, (E, N, K), dtype=torch.int32, device=device)
    packed = torch.stack([pack_int4_exllama_shuffle(w_q[e]) for e in range(E)])
    if padded_rows:
        buf = torch.zeros((E, N, K // 8 + 32), dtype=torch.int32, device=device)
        buf[:, :, : K // 8].copy_(packed)
        w = buf[:, :, : K // 8]
        assert w.stride(1) > K // 8
    else:
        w = packed
    scales = (
        torch.rand(E, N, K // group_size, device=device, dtype=torch.bfloat16) * 0.02
        + 0.005
    )
    a = torch.randn(num_tokens, K, device=device, dtype=torch.bfloat16) / 10

    topk_ids = torch.topk(
        torch.randn(num_tokens, E, device=device), top_k, dim=-1
    ).indices.to(torch.int32)
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, block_m, E, ignore_invalid_experts=True
    )
    P = num_tokens * top_k
    num_slots = sorted_token_ids.size(0)

    ref = torch.zeros(num_slots, N, device=device, dtype=torch.bfloat16)
    out = torch.zeros_like(ref)

    unit_scale = torch.ones(1, device=device, dtype=torch.bfloat16)
    experts = _make_experts(
        E, top_k, K, N // 2, group_size, torch.bfloat16, unit_scale, unit_scale
    )
    config = experts._triton_config(K, N, P, block_m)
    invoke_fused_moe_kernel_hybrid_triton(
        A=a,
        B=w,
        C=ref,
        B_scale=scales,
        topk_weights=None,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        top_k=top_k,
        config=config,
        compute_type=tl.bfloat16,
        group_size=group_size,
        align_block_size_m=block_m,
    )
    ops.fused_moe_wmma_int4_gemm(
        a,
        w,
        scales,
        out,
        sorted_token_ids,
        expert_ids,
        P,
        top_k,
        block_m,
        expert_ids.numel(),
    )

    ref_f, out_f = ref[:P].float(), out[:P].float()
    rel = (out_f - ref_f).norm() / ref_f.norm()
    assert rel < 1e-2, f"relative error {rel.item():.4e}"
