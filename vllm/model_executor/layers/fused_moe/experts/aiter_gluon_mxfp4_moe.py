# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 SiTU MoE on AITER's Gluon a8w4 chain (gfx1250, Kimi-K3): sigmoid
routing, per-row MXFP8 activation quant, GEMM1 with fused SiTU + MXFP8 output,
GEMM2 with router weights, scatter and the grouped reduce.

The weights stay in the FlyDSL layout of `convert_weight_to_mxfp4_moe_kernel_format`;
on gfx1250 the Gluon kernels read the same bytes through zero-copy views, so
graph capture and small batches run the FlyDSL kernel on the same weights.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.aiter_flydsl_mxfp4_moe import (
    AiterFlydslMxfp4Experts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
)
from vllm.triton_utils import triton


class AiterGluonMxfp4ExpertsMonolithic(mk.FusedMoEExpertsMonolithic):
    """Kimi-K3 routed experts on the AITER Gluon a8w4 MoE kernels (gfx1250).

    Batches below `kernel_config.aiter_gluon_moe_min_tokens` tokens run the
    FlyDSL kernel with AITER's biased top-k, as do CUDA graph captures when
    the AITER build's Gluon "omar" maps still sync with the host.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        self.topk = moe_config.experts_per_token
        self.flydsl = AiterFlydslMxfp4Experts(moe_config, quant_config)
        self.gluon_min_tokens = (
            get_current_vllm_config().kernel_config.aiter_gluon_moe_min_tokens
        )
        from aiter.ops.triton.moe import moe_op_gemm_a8w4

        # AITER builds with moe_a8w4_forward build the omar maps on the GPU.
        self.gluon_capturable = hasattr(moe_op_gemm_a8w4, "moe_a8w4_forward")

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        if not rocm_aiter_ops.is_enabled():
            return False
        from vllm.platforms.rocm import on_gfx1250

        return on_gfx1250()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, None)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SITU

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            not moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.use_ep
            and not moe_parallel_config.enable_eplb
            and moe_parallel_config.dp_size <= 1
        )

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # Sigmoid + correction bias + renorm, one expert group.
        return routing_method in (
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.MiniMax2,
        )

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        return router_logits_dtype in (None, torch.float32, torch.bfloat16)

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        is_supported, reason = super().is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if is_supported and moe_config.experts_per_token != 16:
            return False, "Gluon routing_sigmoid only has top-16"
        if is_supported:
            return AiterFlydslMxfp4Experts.is_supported_config(
                AiterFlydslMxfp4Experts,
                moe_config,
                weight_key,
                activation_key,
                activation_format,
            )
        return is_supported, reason

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from aiter.ops.triton.utils.shuffle import moe_weight_decode_view

        # Zero-copy Gluon views of the FlyDSL-layout params: (E, K*16, N/16)
        # weights and (E, K/32, N) n32k4 scales.
        self.gluon_weights = {
            "w13": moe_weight_decode_view(layer.w13_weight),
            "w13_scale": layer.w13_weight_scale.view(torch.uint8).transpose(-1, -2),
            "w2": moe_weight_decode_view(layer.w2_weight),
            "w2_scale": layer.w2_weight_scale.view(torch.uint8).transpose(-1, -2),
        }

    def apply(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        router_logits: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert e_score_correction_bias is not None
        assert not apply_router_weight_on_input
        assert (num_expert_group or 1) == 1, "Gluon routing has no expert groups"
        num_tokens = hidden_states.shape[0]
        scale = 1.0 if routed_scaling_factor is None else routed_scaling_factor
        if num_tokens < self.gluon_min_tokens or (
            not self.gluon_capturable and torch.cuda.is_current_stream_capturing()
        ):
            topk_weights = torch.empty(
                (num_tokens, self.topk),
                dtype=torch.float32,
                device=router_logits.device,
            )
            topk_ids = torch.empty(
                (num_tokens, self.topk), dtype=torch.int32, device=router_logits.device
            )
            rocm_aiter_ops.biased_grouped_topk(
                router_logits,
                e_score_correction_bias,
                topk_weights,
                topk_ids,
                1,
                1,
                True,
                scale,
            )
            output = torch.empty_like(hidden_states)
            self.flydsl.apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                None,
                None,
                None,
                None,
                False,
            )
            return output

        from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
        from aiter.ops.triton.moe.moe_routing.routing_gluon import routing_sigmoid
        from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp8_rows

        moe_config = self.moe_config

        routing_data, gather_idx, scatter_idx = routing_sigmoid(
            router_logits,
            self.topk,
            bias=e_score_correction_bias,
            renorm=True,
            routed_scaling_factor=scale,
            # GEMM1's SiTU epilogue needs the prefill kernel (block_m >= 32).
            block_m=max(
                32,
                min(
                    triton.next_power_of_2(
                        max(1, num_tokens * self.topk // global_num_experts)
                    ),
                    128,
                ),
            ),
        )
        x_q, x_scale = downcast_to_mxfp8_rows(
            hidden_states, torch.float8_e4m3fn, pow2_scale=True
        )
        mid_q, mid_scale = moe_gemm_a8w4(
            x_q,
            self.gluon_weights["w13"],
            x_scale,
            self.gluon_weights["w13_scale"],
            routing_data=routing_data,
            gather_indx=gather_idx,
            swizzle_mx_scale="GFX1250_SCALE",
            preshuffled=True,
            apply_situ=True,
            situ_beta=moe_config.activation_situ_beta,
            situ_linear_beta=moe_config.activation_situ_linear_beta,
            out_mx_quant=True,
            x_scale_tdm=True,
            prefill_variant="omar",
            omar_auto=True,
        )
        return moe_gemm_a8w4(
            mid_q,
            self.gluon_weights["w2"],
            mid_scale,
            self.gluon_weights["w2_scale"],
            routing_data=routing_data,
            scatter_indx=scatter_idx,
            gammas=routing_data.gate_scal,
            swizzle_mx_scale="GFX1250_SCALE",
            preshuffled=True,
            prefill_variant="omar",
            omar_auto=True,
        )
