# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The AITER WNA16 MoE backend on gfx11 (aiter.fused_moe's a16wi4 path on
AITER's FlyDSL WMMA kernels): selection, and checkpoint weights through the
repacking and the experts. The kernels themselves are tested in AITER."""

import dataclasses

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs

from tests.kernels.moe.utils import make_dummy_moe_config
from tests.kernels.utils import torch_experts
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import fused_topk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import int4_w4a16_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    WNA16MoEBackend,
    _int4_values,
    _process_weights_aiter,
    select_wna16_moe_backend,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kInt4Static,
    kInt4Static32,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.workspace import init_workspace_manager

AITER = WNA16MoEBackend.AITER


def _select(
    hidden: int,
    group_size: int,
    has_bias: bool = False,
    zero_points: bool = False,
    activation: MoEActivation = MoEActivation.SILU,
    router_weight_on_input: bool = False,
) -> WNA16MoEBackend:
    args = QuantizationArgs(
        num_bits=4,
        type="int",
        symmetric=not zero_points,
        strategy="group",
        group_size=group_size,
    )
    key = kInt4Static32 if group_size == 32 else kInt4Static
    moe = make_dummy_moe_config(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=256,
        activation=activation,
    )
    moe = dataclasses.replace(
        moe,
        has_bias=has_bias,
        apply_router_weight_on_input=router_weight_on_input,
    )
    return select_wna16_moe_backend(moe, key, args, zero_points, False)[0]


def _on_gfx11() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx11

    return on_gfx11()


needs_aiter_gfx11 = pytest.mark.skipif(
    not _on_gfx11() or not rocm_aiter_moe._aiter_has_a16wi4_gfx11(),
    reason="needs gfx11 and an AITER whose fused_moe runs int4 there",
)


@needs_aiter_gfx11
@pytest.mark.parametrize("group_size", [32, 128])
def test_aiter_is_the_default(monkeypatch: pytest.MonkeyPatch, group_size: int):
    """Without an explicit --moe-backend, and without VLLM_ROCM_USE_AITER,
    symmetric 4-bit layers in groups of 32 or 128 select AITER; what
    aiter.fused_moe does not run on gfx11 falls back to another backend.
    """
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", False)
    assert _select(512, group_size) == AITER
    if group_size == 32:
        # Not a multiple of the 64-column tile.
        assert _select(544, group_size) != AITER
    assert _select(512, group_size, has_bias=True) != AITER
    assert _select(512, group_size, zero_points=True) != AITER
    assert _select(512, group_size, activation=MoEActivation.GELU) != AITER
    assert _select(512, 64) != AITER


@needs_aiter_gfx11
def test_router_weight_on_input_keeps_the_previous_backend(
    monkeypatch: pytest.MonkeyPatch,
):
    """Layers that apply the router weights to the input (top-1 models such
    as Llama 4) keep the backend they had without AITER: AiterInt4Experts
    asserts on them."""
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", False)
    selected = _select(512, 128, router_weight_on_input=True)
    monkeypatch.setattr(rocm_aiter_ops, "_FMOE_ENABLED", False)
    assert selected == _select(512, 128, router_weight_on_input=True) != AITER


@needs_aiter_gfx11
def test_aiter_opt_out(monkeypatch: pytest.MonkeyPatch):
    """VLLM_ROCM_USE_AITER_MOE=0 turns the backend off on gfx11."""
    monkeypatch.setattr(rocm_aiter_ops, "_FMOE_ENABLED", False)
    assert _select(512, 128) != AITER


@pytest.mark.skipif(not _on_gfx11(), reason="needs gfx11")
def test_aiter_needs_the_gfx11_path(monkeypatch: pytest.MonkeyPatch):
    """An AITER without the gfx11 a16wi4 path is not selected: its CDNA
    kernels do not run there."""
    monkeypatch.setattr(rocm_aiter_moe, "_aiter_has_a16wi4_gfx11", lambda: False)
    assert _select(512, 128) != AITER


def _no_rocminfo():
    raise RuntimeError("rocminfo not found")


@needs_aiter_gfx11
@pytest.mark.parametrize(
    "name, fake",
    [("is_gfx11", lambda gfx: False), ("get_gfx_runtime", _no_rocminfo)],
)
def test_aiter_probe_follows_aiters_gfx11_list(
    monkeypatch: pytest.MonkeyPatch, name, fake
):
    """A gfx11 GPU that AITER's a16wi4 dispatch does not list, or cannot
    identify, is not selected."""
    from aiter.jit.utils import chip_info

    monkeypatch.setattr(chip_info, name, fake)
    rocm_aiter_moe._aiter_has_a16wi4_gfx11.cache_clear()
    try:
        assert not rocm_aiter_moe._aiter_has_a16wi4_gfx11()
    finally:
        rocm_aiter_moe._aiter_has_a16wi4_gfx11.cache_clear()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="needs ROCm")
def test_aiter_checks_the_gpu_before_importing_aiter(
    monkeypatch: pytest.MonkeyPatch,
):
    """On other GPUs the backend is skipped without importing AITER."""
    import vllm.platforms.rocm as rocm

    def no_import():
        raise AssertionError("aiter imported on a GPU other than gfx11")

    for name in ("gfx942", "gfx11"):
        monkeypatch.setattr(rocm, f"on_{name}", lambda: False)
    monkeypatch.setattr(rocm_aiter_moe, "_aiter_has_a16wi4_gfx11", no_import)
    assert not rocm_aiter_moe.AiterInt4Experts._supports_current_device()
    assert _select(512, 128) != AITER


def test_int4_values_of_int32_and_uint8_weights():
    """compressed-tensors int32 and MoeWNA16 uint8 weights with the same bytes
    unpack to the same signed values, element 2i in the low nibble."""
    q = torch.randint(0, 16, (2, 4, 16), dtype=torch.int64)
    packed_u8 = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8)
    shifts = torch.arange(0, 32, 4)
    packed = (q.view(2, 4, 2, 8) << shifts).sum(-1)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    for weights in (packed_u8, packed):
        assert torch.equal(_int4_values(weights), (q - 8).to(torch.int8))


def _symmetric_int32_weights(E: int, N: int, K: int, group_size: int):
    """Symmetric compressed-tensors tensors: int32 weights [E, N, K // 8] with
    the nibbles of a row in little-endian order (value + 8), no zero points."""
    G = K // group_size
    q = torch.randint(0, 16, (E, N, K), dtype=torch.int32)
    scales = torch.rand(E, N, G) / 50 + 1e-3
    ref = (q - 8) * scales.repeat_interleave(group_size, 2)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    packed = (q.view(E, N, K // 8, 8) << shifts).sum(-1, dtype=torch.int64)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    return packed, scales, None, ref


def _check_experts(
    m: int,
    group_size: int,
    pad: int,
    topk: int = 2,
    dtype: torch.dtype = torch.bfloat16,
):
    set_random_seed(0)
    device = torch.device("cuda")
    E, K, N = 8, 256, 128

    w13, s13, _, w13_ref = _symmetric_int32_weights(E, 2 * N, K, group_size)
    w2, s2, _, w2_ref = _symmetric_int32_weights(E, K, N, group_size)
    moe_config = make_dummy_moe_config(
        num_experts=E,
        experts_per_token=topk,
        hidden_dim=K,
        intermediate_size=N,
        in_dtype=dtype,
    )
    # Parameters as loaded, replaced the way process_weights_after_loading
    # does: AITER's layout tag has to survive.
    layer = torch.nn.Module()
    names = ("w13", "w2", "s13", "s2")
    for name, t in zip(names, (w13, w2, s13, s2)):
        param = torch.nn.Parameter(t.to(device, dtype=t.dtype), requires_grad=False)
        layer.register_parameter(name, param)
    packed = _process_weights_aiter(layer.w13, layer.w2, layer.s13, layer.s2)
    assert packed[4:] == (None,) * 4
    for name, t in zip(names, packed):
        replace_parameter(layer, name, t)
    quant_config = int4_w4a16_moe_quant_config(
        w1_scale=layer.s13,
        w2_scale=layer.s2,
        w1_zp=None,
        w2_zp=None,
        block_shape=[0, group_size],
    )
    kernel = FusedMoEKernelModularImpl(
        fused_experts=rocm_aiter_moe.AiterInt4Experts(moe_config, quant_config),
        prepare_finalize=MoEPrepareAndFinalizeNoDPEPModular(),
    )

    x = torch.randn(m, K, device=device, dtype=dtype) / 10
    scores = torch.randn(m, E, device=device, dtype=dtype)
    topk_weights, topk_ids, _ = fused_topk(x, scores, topk, False)
    x_in = torch.cat([x, x.new_full((pad, K), float("nan"))])
    w_in = torch.cat([topk_weights, topk_weights.new_zeros(pad, topk)])
    ids_in = torch.cat([topk_ids, topk_ids.new_full((pad, topk), -1)])
    init_workspace_manager(device)
    with set_current_vllm_config(VllmConfig()):
        ref = torch_experts(
            x,
            w13_ref.to(device, dtype),
            w2_ref.to(device, dtype),
            topk_weight=topk_weights,
            topk_ids=topk_ids,
            global_num_experts=E,
        )
        out = kernel.apply(
            hidden_states=x_in,
            w1=layer.w13,
            w2=layer.w2,
            topk_weights=w_in,
            topk_ids=ids_in,
            global_num_experts=E,
            expert_map=None,
            activation=MoEActivation.SILU,
            apply_router_weight_on_input=False,
        )
    assert isinstance(out, torch.Tensor)
    assert torch.equal(out[m:], torch.zeros_like(out[m:]))
    out, ref = out[:m].float(), ref.float()
    # Both round the GEMM1 output to bf16, at different points: a few
    # elements near zero differ by up to ~5% of the output's std. A wrong
    # weight layout gives errors of the size of the outputs everywhere.
    assert (out - ref).norm() < 1e-2 * ref.norm()
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=0.1 * ref.std().item())


@needs_aiter_gfx11
@pytest.mark.parametrize("m", [1, 5, 6, 64])
@pytest.mark.parametrize("topk", [1, 2])
@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.parametrize("pad", [0, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_aiter_experts(
    m: int, topk: int, group_size: int, pad: int, dtype: torch.dtype
):
    """Symmetric checkpoint weights packed by _process_weights_aiter, set as
    layer parameters by replace_parameter and run by AiterInt4Experts match
    dequantize-then-matmul, on the path for up to 5 tokens and on the grouped
    path above.

    `pad` rows follow the real ones like CUDA-graph padding with
    VLLM_MOE_SKIP_PADDING: expert ids -1, weights 0 and NaN activations. They
    must not change the real rows and come out as zeros."""
    _check_experts(m, group_size, pad, topk, dtype)
