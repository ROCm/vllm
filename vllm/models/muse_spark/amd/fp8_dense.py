# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 W8A8 dense linears for Muse Spark's target decoder on ROCm.

The online `fp8_per_channel` quantization (`--quantization-config`) of the target
model's fused qkv+o-gate (`qkv_proj`), MoE `pooler` and `unpooler` runs on vLLM's
FP8 linear kernels. Where the selected kernel takes pre-quantized per-token FP8
input (`QuantizedActivation`), the norm that precedes the GEMM quantizes it instead
of a separate kernel:

* pre-qkv norm: FP8 and scales only;
* pre-FFN norm: BF16 (the router needs it), FP8 and scales;
* unpooler: its input is the experts' BF16 output, which the kernel quantizes.

On gfx1250 the target is `mxfp8` instead (one scale for 32 values, on both sides).
"""

from typing import NamedTuple

import torch

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.model_executor.kernels.linear import (
    AiterPerTokenFp8LinearKernel,
    RowWiseTorchFp8LinearKernel,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.platforms import current_platform

# Quick all-reduce levels whose error on top of the FP8 GEMMs costs too much accuracy.
_UNSUPPORTED_QUICK_REDUCE = ("INT4", "INT3")
# Kernels that keep the `[N, K]` FP8 weight bytes the Ulysses prefill gathers.
_PLAIN_LAYOUT_KERNELS = (
    AiterPerTokenFp8LinearKernel,
    RowWiseTorchFp8LinearKernel,
)


def on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms import rocm

    return rocm.on_gfx950()


def on_gfx1250() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms import rocm

    return rocm.on_gfx1250()


def online_quant_config(
    quant_config: QuantizationConfig | None,
) -> OnlineQuantizationConfig | None:
    """The online part of `quant_config`, for layers the checkpoint keeps BF16."""
    if isinstance(quant_config, OnlineQuantizationConfig):
        return quant_config
    return getattr(quant_config, "online_quantization_config", None)


def online_target(layer: LinearBase, quant_config: QuantizationConfig | None) -> bool:
    """Whether an online quantization target applies to `layer`."""
    online = online_quant_config(quant_config)
    return (
        online is not None
        and online.resolve_quant_method_cls(type(layer), layer.prefix) is not None
    )


def use_online_fp8(layer: LinearBase, quant_config: QuantizationConfig | None) -> bool:
    """Check an online FP8 layer for the Muse FP8 paths: `fp8_per_channel`, on
    gfx1250 `mxfp8`.

    Returns:
        Whether the layer is FP8; False if no online target applies to it.

    Raises:
        NotImplementedError: For another online target (including a Hadamard
            wrapper or weight-only FP8), a requantized checkpoint layer, or on
            another GPU / without AITER.
        ValueError: With LoRA (its wrappers do not take the fused norms' FP8
            input) or a coarse quick all-reduce (INT4 / INT3), whose quantization
            error on top of FP8 GEMMs costs too much accuracy.

    """
    if not online_target(layer, quant_config):
        return False
    method = layer.quant_method
    if on_gfx1250():
        supported = type(method) is Mxfp8OnlineLinearMethod
        wanted = "'mxfp8'"
    else:
        supported = (
            type(method) is Fp8PtpcOnlineLinearMethod
            and method.activation_quant_key == kFp8DynamicTokenSym
        )
        wanted = "'fp8_per_channel' (per-token FP8 activations)"
    if not supported or method.requantization_source is not None:
        raise NotImplementedError(
            f"Muse Spark supports only the {wanted} online quantization of BF16 "
            f"weights on {layer.prefix}; got {type(method).__name__}."
        )
    from vllm._aiter_ops import is_aiter_found_and_supported

    supported = on_gfx1250() or on_gfx950()
    if not supported or not is_aiter_found_and_supported():
        raise NotImplementedError(
            "Muse Spark FP8 dense linears need ROCm gfx950 or gfx1250 with AITER."
        )
    vllm_config = get_current_vllm_config()
    if vllm_config.lora_config is not None:
        raise ValueError(
            "Muse Spark FP8 dense linears do not support LoRA: the fused norms feed "
            "the base layers pre-quantized FP8 input."
        )
    level = envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION
    if level in _UNSUPPORTED_QUICK_REDUCE:
        raise ValueError(
            f"Muse Spark FP8 dense linears do not support "
            f"VLLM_ROCM_QUICK_REDUCE_QUANTIZATION={level}: INT4 / INT3 all-reduce "
            "quantization on top of FP8 GEMMs collapses accuracy. Use INT8, FP or "
            "NONE."
        )
    return True


def is_fp8(layer: torch.nn.Module | None) -> bool:
    return isinstance(getattr(layer, "quant_method", None), Fp8PtpcOnlineLinearMethod)


def takes_fp8_input(layer: torch.nn.Module | None) -> bool:
    """Whether `layer`'s kernel takes per-token FP8 rows (`fp8_input`)."""
    return layer is not None and get_input_quant_key(layer) == kFp8DynamicTokenSym


def fp8_input(
    xq: torch.Tensor, xs: torch.Tensor, dtype: torch.dtype
) -> QuantizedActivation:
    """Per-token FP8 rows `xq` and their scales `xs` as a linear layer's input."""
    return QuantizedActivation(
        data=xq,
        scale=xs.view(-1, 1),
        orig_dtype=dtype,
        orig_shape=xq.shape,
        quant_key=kFp8DynamicTokenSym,
    )


def require_plain_layout(layer: torch.nn.Module) -> None:
    """Refuse an FP8 kernel that reorders the weight bytes the Ulysses prefill
    gathers."""
    kernel = getattr(layer.quant_method, "fp8_linear", None)
    if not isinstance(kernel, _PLAIN_LAYOUT_KERNELS):
        raise NotImplementedError(
            f"Muse Spark ulysses_prefill gathers the FP8 {layer.prefix} weight in "
            f"[N, K] layout, which {type(kernel).__name__} does not keep."
        )


def nk_weight(layer: torch.nn.Module) -> torch.Tensor:
    """The layer's `[N, K]` weight: RowWise keeps the `[K, N]` view of the
    `[N, K]` FP8 tensor; AiterPerToken (and BF16) store it directly."""
    w = layer.weight.data
    return w if w.is_contiguous() else w.t()


def alias_weight_rows(layer: torch.nn.Module, full: torch.Tensor, rank: int) -> None:
    """Make the layer's `[N, K]` FP8 weight the view of rows `[rank*N, (rank+1)*N)`
    of `full`, the rank-major concatenation of all ranks' weights, keeping its
    layout (a `[K, N]` view for RowWise)."""
    w = layer.weight.data
    wq = nk_weight(layer)
    rows = wq.shape[0]
    own = full[rank * rows : (rank + 1) * rows]
    if (
        own.shape != wq.shape
        or own.dtype != wq.dtype
        or not torch.equal(own.view(torch.uint8), wq.view(torch.uint8))
    ):
        raise RuntimeError(
            f"Rows {rank * rows}:{(rank + 1) * rows} of the fused FP8 weight are not "
            f"the {tuple(wq.shape)} {wq.dtype} weight of "
            f"{getattr(layer, 'prefix', type(layer).__name__)}."
        )
    layer.weight.data = own if w.is_contiguous() else own.t()


def full_weight_parts(layer: torch.nn.Module, group, world: int):
    """All-gather the `[N, K]` FP8 shards and their row scales: `([wq_r], [ws_r])`
    in rank order.
    """
    wq = nk_weight(layer)
    assert wq.is_contiguous()
    ws = layer.weight_scale.data.view(-1)
    wparts = [torch.empty_like(wq.view(torch.uint8)) for _ in range(world)]
    torch.distributed.all_gather(wparts, wq.view(torch.uint8), group=group)
    sparts = [torch.empty_like(ws) for _ in range(world)]
    torch.distributed.all_gather(sparts, ws, group=group)
    return [p.view(wq.dtype) for p in wparts], sparts


class Mxfp8Matrix(NamedTuple):
    """`y = x @ w.T`."""

    codes: torch.Tensor
    scales: torch.Tensor

    @classmethod
    def pack(cls, codes: torch.Tensor, scales: torch.Tensor) -> "Mxfp8Matrix":
        from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale

        scales = scales.contiguous().view(torch.float8_e8m0fnu)
        return cls(codes, shuffle_mxfp8_bpreshuffle_scale(scales))

    @classmethod
    def quantize(cls, weight: torch.Tensor) -> "Mxfp8Matrix":
        codes, scales = mxfp8_e4m3_quantize(weight.contiguous())
        return cls.pack(rocm_aiter_ops.shuffle_weight(codes.contiguous()), scales)

    @property
    def nbytes(self) -> int:
        return self.codes.nbytes + self.scales.nbytes


class Matrices(NamedTuple):
    """A layer's dense matrices, whole on every rank."""

    qkvg: Mxfp8Matrix
    output: Mxfp8Matrix
    pooler: Mxfp8Matrix
    unpooler: Mxfp8Matrix


def is_mxfp8(layer: torch.nn.Module) -> bool:
    return isinstance(layer.quant_method, Mxfp8OnlineLinearMethod)


def _gathered(part: torch.Tensor, dim: int) -> torch.Tensor:
    tp, part = get_tp_group(), part.contiguous()
    parts = [torch.empty_like(part) for _ in range(tp.world_size)]
    torch.distributed.all_gather(parts, part, group=tp.device_group)
    return torch.cat(parts, dim)


def _whole(layer: torch.nn.Module, dim: int | None) -> Mxfp8Matrix:
    weight = layer.weight.data
    if not is_mxfp8(layer):
        return Mxfp8Matrix.quantize(weight if dim is None else _gathered(weight, dim))
    codes, scales = (
        weight.view(torch.uint8),
        layer.packed_weight_scale.view(torch.uint8),
    )
    if dim is not None:
        columns, inputs = weight.shape
        world = get_tp_group().world_size
        codes = _gathered(codes.view(columns // 16, inputs // 32, 512), dim)
        scales = _gathered(scales.view(columns // 32, inputs // 128, 128), dim)
        columns, inputs = (
            (columns * world, inputs) if dim == 0 else (columns, inputs * world)
        )
        codes, scales = codes.view(columns, inputs), scales.view(columns, inputs // 32)
    return Mxfp8Matrix(
        codes.view(weight.dtype), scales.view(layer.packed_weight_scale.dtype)
    )


def whole_matrices(model: torch.nn.Module) -> list[Matrices]:
    """The dense matrices of all layers as MXFP8, whole on every rank; collective, made once."""
    if (held := getattr(model, "_whole_matrices", None)) is not None:
        return held
    rank, held = get_tp_group().rank_in_group, []
    for layer in model.layers:
        attention, moe = layer.self_attn, layer.feed_forward
        qkv_proj, o_proj = attention.qkv_proj, attention.o_proj
        matrices = Matrices(
            _whole(qkv_proj, 0),
            _whole(o_proj, 1),
            _whole(moe.pooler, None),
            _whole(moe.unpooler, None),
        )
        if is_mxfp8(qkv_proj):
            columns = qkv_proj.weight.shape[0]
            own = slice(rank * columns, (rank + 1) * columns)
            if not torch.equal(
                matrices.qkvg.codes[own].view(torch.uint8),
                qkv_proj.weight.data.view(torch.uint8),
            ):
                raise RuntimeError(f"{qkv_proj.prefix}: gathered in another rank order")
            qkv_proj.weight.data = matrices.qkvg.codes[own]
            qkv_proj.packed_weight_scale = matrices.qkvg.scales[own]
        if is_mxfp8(o_proj):
            o_proj.weight.data = matrices.output.codes
            o_proj.packed_weight_scale = matrices.output.scales
        held.append(matrices)
    torch.cuda.empty_cache()
    model._whole_matrices = held
    return held
