# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import inspect

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.model_executor.utils import refill_derived, replace_parameter
from vllm.platforms import current_platform

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

logger = init_logger(__name__)


class AiterFlyDSLMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 linear on AITER's tuned FlyDSL GEMM (gfx950).

    Weights are (16, 16)-preshuffled once at load; activation and weight
    scales stay row-major E8M0, [M, K / 32] and [N, K / 32]. Activations are
    MXFP8-quantized here, or arrive pre-quantized as a `QuantizedActivation`
    with the same row-major scales.
    """

    backend = "aiter"

    supports_pre_processed_weights = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "AITER is only supported on ROCm"
        if not current_platform.supports_mx():
            return False, "native MX requires CDNA4 (gfx95x)"
        if envs.VLLM_BATCH_INVARIANT:
            return False, "tuned buckets use split K; not batch invariant"
        if not rocm_aiter_ops.is_linear_enabled():
            return False, "AITER linear is disabled or not supported"
        return True, None

    @classmethod
    def can_implement(cls, config: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        N, K = config.weight_shape
        if config.bmm_batch_size is not None:
            return False, "batched MXFP8 GEMM is not supported"
        # The FlyDSL GEMM writes bf16 only.
        if torch.get_default_dtype() != torch.bfloat16:
            return False, "requires a bf16 model"
        if not rocm_aiter_ops.is_mxfp8_bpreshuffle_gemm_tuned(N, K):
            return False, f"AITER has no tuned MXFP8 config for N={N}, K={K}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        N, K = weight.shape
        weight_scale = layer.weight_scale.data[:N, : K // MXFP8_BLOCK_SIZE]
        replace_parameter(
            layer, "weight", rocm_aiter_ops.shuffle_weight(weight.contiguous())
        )
        replace_parameter(
            layer,
            "weight_scale",
            weight_scale.contiguous().view(torch.float8_e8m0fnu),
        )
        if _tiles_take_strides():
            from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale

            packed = shuffle_mxfp8_bpreshuffle_scale(layer.weight_scale.data)
            refill_derived(layer, "packed_weight_scale", packed)
        elif _on_gfx1250():
            logger.info_once("MXFP8 matrices: this AITER's tiles have no stride, its own entry serves.")

    def input_quant_key(self) -> QuantKey:
        # Row-major [M, K // 32] E8M0 scales, as RocmDotScaledMxfp8LinearKernel
        # reads them (FlashInfer's are swizzled under the same key).
        return kMxfp8Dynamic

    @staticmethod
    def supports_quantized_input(layer: torch.nn.Module) -> bool:
        """Whether `apply_weights` reads a `QuantizedActivation` for `layer`
        as is; always, since the weight stays fp8."""
        return True

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        keep = None
        if _tiles_take_strides() and not torch.compiler.is_compiling():
            _held.clear()
            keep = _hold
        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            out_dtype, in_shape = qa.orig_dtype, qa.orig_shape
            x_q, x_scale = qa.data.reshape(-1, in_shape[-1]), qa.scale
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, in_shape = x.dtype, x.shape
            x_q, x_scale = mxfp8_e4m3_quantize(x.reshape(-1, in_shape[-1]))
        # AITER only takes its MXFP8 path for [M, K / 32] E8M0 scales.
        assert x_scale.shape == (x_q.shape[0], x_q.shape[1] // MXFP8_BLOCK_SIZE), (
            f"MXFP8 activation scale {tuple(x_scale.shape)} for {tuple(x_q.shape)}"
        )
        x_scale = x_scale.view(torch.float8_e8m0fnu)
        if _tiles_take_strides():
            out = gemm_gfx1250(layer, x_q, x_scale, keep)
        else:
            out = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
                x_q, layer.weight, x_scale, layer.weight_scale, out_dtype
            )
        out = out.reshape(*in_shape[:-1], layer.weight.shape[0])
        if bias is not None:
            out = out + bias
        return out


def _on_gfx1250() -> bool:
    from vllm.platforms.rocm import on_gfx1250

    return on_gfx1250()


@functools.cache
def _tiles_take_strides() -> bool:
    if not _on_gfx1250():
        return False
    from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250,
    )

    takes = inspect.signature(run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250).parameters
    return "ldb" in takes and "keep" in takes


_held: list[torch.Tensor] = []


def _hold(*tensors: torch.Tensor) -> None:
    _held.extend(tensors)


def gemm_gfx1250(
    layer: torch.nn.Module, x: torch.Tensor, x_scale: torch.Tensor, keep=None, out=None
) -> torch.Tensor:
    from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250,
    )
    from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config

    (m, k), n = x.shape, layer.weight.shape[0]
    weight, w_scale = layer.weight.data, layer.packed_weight_scale
    row = get_mxscale_bpreshuffle_config(max(m, 8), n, k, "1x32")
    if row is None:
        row = get_mxscale_bpreshuffle_config(8192, n, k, "1x32")
    stride = {} if keep is None else {"keep": keep}
    if (inputs := weight.shape[1]) != k:
        blocks, own = inputs // k, layer.tp_rank
        if "_compute_" in str(row["kernelName"]):
            weight = weight.view(-1)[own * k * 16 :][: n * k].view(n, k)
            w_scale = w_scale.view(-1)[own * k :][: n * k // 32].view(n, k // 32)
            stride["ldb"] = inputs
        else:
            weight = weight.view(n // 16, blocks, k * 16)[:, own].reshape(n, k)
            w_scale = w_scale.view(n // 32, blocks, k)[:, own].reshape(n, k // 32)
    x, x_scale = x.contiguous(), x_scale.contiguous()
    if keep is not None:
        keep(x, x_scale, weight, w_scale)
    return run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
        x,
        weight,
        x_scale,
        w_scale,
        x.new_empty(m, n, dtype=torch.bfloat16) if out is None else out,
        str(row["kernelName"]),
        **stride,
    )


def row_major_weight(layer: torch.nn.Module) -> torch.Tensor:
    """`layer`'s fp8 weight as row-major [N, K], for code that reads MXFP8
    linear weights directly: a copy without the (16, 16) shuffle when
    `AiterFlyDSLMxfp8LinearKernel` runs the layer, else the weight itself."""
    # Quark keeps the kernel on the layer's scheme, ModelOpt on the method.
    kernel = getattr(getattr(layer, "scheme", None), "ocp_mx_linear", None)
    if kernel is None:
        kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    w = layer.weight.data
    if not isinstance(kernel, AiterFlyDSLMxfp8LinearKernel):
        return w
    # Inverse of aiter's shuffle_weight(layout=(16, 16)) on 1-byte elements:
    # [N/16, 16, K/32, 2, 16] was stored as [N/16, K/32, 2, 16, 16].
    n, k = w.shape
    return w.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)


def _aiter_backend_forced() -> bool:
    """Whether `--linear-backend` explicitly requests AITER for MXFP8."""
    from vllm.model_executor.kernels.linear import _get_linear_backend

    return _get_linear_backend(quantization="mxfp8") == "aiter"


def _monokernel_enabled() -> bool:
    """Whether `--monokernel` is on; DSV4.1's reads 32x32 block scales."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    return config is not None and config.kernel_config.monokernel


class AiterTritonMxfp8LinearKernel(Mxfp8LinearKernel):
    """AITER Triton MXFP8 GEMM on ROCm."""

    backend = "aiter"

    supports_pre_processed_weights = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "AITER is only supported on ROCm"

        if not current_platform.supports_mx():
            return False, "requires platform with MX support"

        if envs.VLLM_BATCH_INVARIANT:
            return False, "tuned buckets use split K; not batch invariant"

        if rocm_aiter_ops.is_linear_enabled():
            return True, None
        return False, "AITER not found or not supported on the current platform"

    @classmethod
    def can_implement(cls, config: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        N, K = config.weight_shape
        if config.bmm_batch_size is not None:
            return False, "batched MXFP8 GEMM is not supported"
        if K % MXFP8_BLOCK_SIZE != 0:
            return False, f"K={K} is not a multiple of {MXFP8_BLOCK_SIZE}"
        if _monokernel_enabled():
            return False, "--monokernel reads the 32x32 block scales"
        if rocm_aiter_ops.is_triton_gemm_afp8wfp8_tuned(N, K):
            return True, None
        # Untuned shapes are slower than native, so take them only when forced.
        if not _aiter_backend_forced():
            return False, f"AITER has no tuned MXFP8 config for N={N}, K={K}"
        logger.info_once(
            "--linear-backend=aiter: MXFP8 shapes without a tuned AITER config "
            "use AITER's default tile, which is slower than the native kernel."
        )
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        N, K = weight.shape
        scale_k = K // MXFP8_BLOCK_SIZE
        weight_scale = layer.weight_scale.data[:N, :scale_k]

        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale.contiguous())

    def input_quant_key(self) -> QuantKey:
        # Row-major [M, K // 32] E8M0 scales, as RocmDotScaledMxfp8LinearKernel
        # reads them (FlashInfer's are swizzled under the same key).
        return kMxfp8Dynamic

    @staticmethod
    def supports_quantized_input(layer: torch.nn.Module) -> bool:
        """Whether `apply_weights` reads a `QuantizedActivation` for `layer`
        as is; always, since the weight stays fp8."""
        return True

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if layer.weight_scale.dtype != MXFP8_SCALE_DTYPE:
            raise ValueError(
                f"Expected {MXFP8_SCALE_DTYPE} weight_scale, got "
                f"{layer.weight_scale.dtype}."
            )
        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            out_dtype, in_shape = qa.orig_dtype, qa.orig_shape
            x_q, x_scale = qa.data.reshape(-1, in_shape[-1]), qa.scale
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, in_shape = x.dtype, x.shape
            x_q, x_scale = mxfp8_e4m3_quantize(x.reshape(-1, in_shape[-1]))
        out = rocm_aiter_ops.triton_mxfp8_gemm(
            x_q, x_scale, layer.weight, layer.weight_scale, out_dtype
        )
        out = out.reshape(*in_shape[:-1], layer.weight.shape[0])
        if bias is not None:
            out = out + bias
        return out
