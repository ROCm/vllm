# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A16 GEMM through AITER (`aiter.hipb_w4a16_mm`).

AITER runs the GEMM on hipBLASLt's W4A16 kernels and picks the kernel per
layer and batch (its tuned table for known layers, hipBLASLt's heuristic
otherwise). Those kernels read the int4 weights in plain K order, while the
in-tree RDNA kernels read the ExLlama shuffle, so the two cannot share a
weight buffer: a layer this kernel accepts runs both prefill and decode
through AITER.

Weight rows use the gfx115x row stride of `padded_row_stride_bytes` (an odd
multiple of 128 B, as RDNAHybrid's), and so do the activation rows of prefill
batches and the output rows; scales and zero-points stay dense. The
zero-points are handed over as vLLM packs them: [ceil(N/8), K/G] int32 words
with row n in nibble n % 8.
"""

import torch

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    unpack_quantized_values_into_int32,
)
from vllm.model_executor.parameter import permute_param_layout_
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType, scalar_types

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig
from .rdna_hybrid_w4a16 import (
    MAX_SKINNY_BATCH_SIZE,
    _on_gfx115x,
    padded_row_stride_bytes,
)

logger = init_logger(__name__)

# Batch bound for kernel selection outside an engine (no current VllmConfig).
_DEFAULT_MAX_BATCHED_TOKENS = 8192
# Probe at least this far: encoder towers can exceed max_num_batched_tokens.
_MIN_PROBE_M = 1 << 16
# Decode batches (up to this many rows) keep dense activations.
MAX_DENSE_ACTIVATION_M = MAX_SKINNY_BATCH_SIZE


def _batch_buckets() -> tuple[int, ...]:
    """Powers of two up to the largest batch a call can bring.

    AITER answers support per batch, and its fallback for a batch is the
    kernel of the batch's power-of-two bucket, so a layer is accepted only
    when every bucket it can meet has a kernel.
    """
    vllm_config = get_current_vllm_config_or_none()
    max_tokens = (
        vllm_config.scheduler_config.max_num_batched_tokens
        if vllm_config is not None
        else _DEFAULT_MAX_BATCHED_TOKENS
    )
    last = 1 << (max(max_tokens, _MIN_PROBE_M) - 1).bit_length()
    return tuple(1 << i for i in range(last.bit_length()))


def weight_row_bytes(k: int) -> int:
    """Row stride in bytes of the packed [N, K // 2] weight: padded on gfx115x,
    dense elsewhere."""
    return padded_row_stride_bytes(k // 2) if _on_gfx115x() else k // 2


def k_order_bytes(w_q: torch.Tensor, weight_type: ScalarType) -> torch.Tensor:
    """The [N, K] uint4 weight as [N, K // 2] uint8, element 2j in the low
    nibble of byte j (hipBLASLt's UNSIGNED_BIAS8 int4 encoding, no shuffle)."""
    if (
        w_q.dtype == torch.int32
        and getattr(w_q, "packed_factor", None) == 8
        and getattr(w_q, "packed_dim", None) == getattr(w_q, "input_dim", None)
    ):
        # Packed along K with element j at bits 4j of each word (GPTQ,
        # compressed-tensors): the little-endian bytes are already in K order.
        w = permute_param_layout_(w_q, input_dim=1, output_dim=0, packed_dim=1)
        return w.data.contiguous().view(torch.uint8)
    unpacked = unpack_quantized_values_into_int32(
        w_q.data, weight_type, packed_dim=w_q.packed_dim
    )
    # AWQ weights arrive as (K, N) with output_dim=1.
    if getattr(w_q, "output_dim", 0) != 0:
        unpacked = unpacked.t()
    return (unpacked[:, 0::2] | (unpacked[:, 1::2] << 4)).to(torch.uint8)


def pad_weight_rows(packed: torch.Tensor) -> torch.Tensor:
    """[N, K // 2] uint8 -> the same bytes as int8, rows `weight_row_bytes`
    apart."""
    n, row_bytes = packed.shape
    stride = weight_row_bytes(2 * row_bytes)
    buf = torch.empty((n, stride), dtype=torch.uint8, device=packed.device)
    buf[:, :row_bytes].copy_(packed)
    return buf[:, :row_bytes].view(torch.int8)


def activation_row_elems(k: int, elem_bytes: int) -> int:
    """Row stride in elements of the [M, K] activations: padded on gfx115x,
    dense elsewhere."""
    if not _on_gfx115x():
        return k
    return padded_row_stride_bytes(k * elem_bytes) // elem_bytes


def pads_activation_rows() -> bool:
    """Whether this kernel can be selected and row-pads its activations."""
    return _on_gfx115x() and rocm_aiter_ops.is_linear_w4a16_enabled()


def pad_activation_rows(x: torch.Tensor) -> torch.Tensor:
    """[M, K] prefill activations with rows `activation_row_elems` apart.

    Done in traced code rather than inside the GEMM op, so the compiler can
    have the producer of `x` write the padded rows. A traced graph serves
    every batch size, so it always pads and AiterW4A16DenseDecodePass takes
    the pad out of the decode graphs.
    """
    m, k = x.shape
    stride = activation_row_elems(k, x.element_size())
    if stride == k:
        return x
    if not torch.compiler.is_compiling() and m <= MAX_DENSE_ACTIVATION_M:
        return x
    buf = x.new_empty((m, stride))
    buf[:, :k] = x
    return buf[:, :k]


def output_row_elems(n: int, elem_bytes: int) -> int:
    """Row stride in elements of the [M, N] output: padded on gfx115x, dense
    elsewhere.

    Only compiled prefill graphs use it, where AiterW4A16OutputRowPadPass
    checks that every reader honours strides. It stays dense when TP/PP would
    send the output to a collective, which needs contiguous tensors.
    """
    if not (_on_gfx115x() and envs.VLLM_ROCM_W4A16_PAD_OUTPUT):
        return n
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None and (
        vllm_config.parallel_config.tensor_parallel_size > 1
        or vllm_config.parallel_config.pipeline_parallel_size > 1
    ):
        return n
    return padded_row_stride_bytes(n * elem_bytes) // elem_bytes


def _caches_dense_prefill() -> bool:
    """Whether the user asked RDNAHybrid to cache a dense prefill copy, which
    beats this kernel for prefill (and wvSplitK_int4_g for decode)."""
    vllm_config = get_current_vllm_config_or_none()
    return (
        vllm_config is not None
        and vllm_config.kernel_config.rdna_hybrid_w4a16_prefill_dequant == "enable"
    )


class AiterW4A16LinearKernel(MPLinearKernel):
    """W4A16 through AITER, for every batch size of the layer.

    Selected only when AITER has kernels for the layer on this GPU, which
    `can_implement` asks AITER directly.
    """

    SUPPORTED_QUANT_TYPES = [
        scalar_types.uint4b8,  # symmetric GPTQ (bias=8)
        scalar_types.uint4,  # asymmetric (zero_points)
    ]
    SUPPORTED_GROUP_SIZES = (32, 64, 128)
    SCALE_BUFFER_NAME = "_aiter_w4a16_scale"

    @classmethod
    def get_min_capability(cls) -> int:
        # Arch support is AITER's answer, asked in can_implement.
        return 0

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "AiterW4A16LinearKernel only targets ROCm"
        if not rocm_aiter_ops.is_linear_w4a16_enabled():
            return (
                False,
                "requires `VLLM_ROCM_USE_AITER=1`, `VLLM_ROCM_USE_AITER_LINEAR=1`, "
                "`VLLM_ROCM_USE_AITER_LINEAR_W4A16=1` and an AITER with "
                "aiter.hipb_w4a16_mm",
            )
        if c.weight_type not in cls.SUPPORTED_QUANT_TYPES:
            return (
                False,
                f"Quant type {c.weight_type} not supported; "
                f"supported: {cls.SUPPORTED_QUANT_TYPES}",
            )
        if c.act_type not in (torch.float16, torch.bfloat16):
            return False, "requires float16 or bfloat16 activations"
        if c.out_type is not None and c.out_type != c.act_type:
            return False, "requires the output dtype to match the activations"
        if c.group_size not in cls.SUPPORTED_GROUP_SIZES:
            return (
                False,
                f"Group size {c.group_size} not supported; "
                f"supported: {cls.SUPPORTED_GROUP_SIZES}",
            )
        K, N = c.partition_weight_shape
        if K % c.group_size != 0:
            return False, f"K={K} must be divisible by group_size={c.group_size}"
        if _caches_dense_prefill():
            return (
                False,
                "rdna_hybrid_w4a16_prefill_dequant=enable keeps the layer on "
                "RDNAHybridW4A16LinearKernel",
            )
        elem_bytes = c.act_type.itemsize
        try:
            # Activations and output are dense or row-padded per graph.
            supported = all(
                rocm_aiter_ops.hipb_w4a16_is_supported(
                    c.act_type,
                    N,
                    K,
                    c.group_size,
                    c.zero_points,
                    2 * weight_row_bytes(K),
                    _batch_buckets(),
                    ldb,
                    ldd,
                )
                for ldb in {K, activation_row_elems(K, elem_bytes)}
                for ldd in {N, output_row_elems(N, elem_bytes)}
            )
        except Exception as e:
            # A broken AITER install (JIT build, kernel table) must not stop
            # the layer from loading on the in-tree kernels.
            logger.warning_once(
                "AITER's W4A16 support query failed, using the next W4A16 kernel: %s",
                e,
            )
            return False, f"AITER's W4A16 support query failed: {e}"
        if not supported:
            return (
                False,
                f"AITER has no W4A16 kernel on this GPU for N={N} K={K} "
                f"group_size={c.group_size} zero_points={c.zero_points} "
                f"{c.act_type}",
            )
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        c = self.config
        self._transform_param(
            layer,
            self.w_q_name,
            lambda x: pad_weight_rows(k_order_bytes(x, c.weight_type)),
        )
        self._transform_param(
            layer,
            self.w_s_name,
            lambda x: permute_param_layout_(
                x, input_dim=1, output_dim=0
            ).data.contiguous(),
        )
        if c.zero_points:
            self._transform_param(
                layer,
                self.w_zp_name,
                lambda x: permute_param_layout_(
                    x, input_dim=1, output_dim=0, packed_dim=0
                ).data.contiguous(),
            )
        _, w_s, w_zp = self._get_weight_params(layer)
        scale = rocm_aiter_ops.hipb_w4a16_scale_buffer(
            w_s.data, w_zp.data if w_zp is not None else None
        )
        if w_zp is not None:
            # The buffer holds the scales, then the zero-points at its tail;
            # alias both params into it so they are stored once.
            scale_bytes = w_s.numel() * w_s.element_size()
            zp_bytes = w_zp.numel() * w_zp.element_size()
            s_shape, s_dtype, zp_shape = w_s.shape, w_s.dtype, w_zp.shape
            self._transform_param(
                layer,
                self.w_s_name,
                lambda x: scale[:scale_bytes].view(s_dtype).view(s_shape),
            )
            self._transform_param(
                layer,
                self.w_zp_name,
                lambda x: scale[-zp_bytes:].view(torch.int32).view(zp_shape),
            )
        layer.register_buffer(self.SCALE_BUFFER_NAME, scale, persistent=False)
        # Fixed here, where the config that selected the kernel is current.
        N = getattr(layer, self.w_q_name).shape[0]
        self.out_row_elems = output_row_elems(N, c.act_type.itemsize)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        w_q = getattr(layer, self.w_q_name)
        x_2d = pad_activation_rows(x.reshape(-1, x.shape[-1]))
        n = w_q.shape[0]
        out = None
        if self.out_row_elems != n and torch.compiler.is_compiling():
            # No copy: the GEMM writes the rows `out_row_elems` apart.
            out = x_2d.new_empty((x_2d.shape[0], self.out_row_elems))[:, :n]
        output = rocm_aiter_ops.hipb_w4a16_mm(
            x_2d,
            w_q,
            getattr(layer, self.SCALE_BUFFER_NAME),
            c.group_size,
            c.zero_points,
            bias,
            out,
        )
        return output.reshape(x.shape[:-1] + (n,))
