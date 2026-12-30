# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import os
from collections.abc import Callable
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import rocm_moe_decode_glue as decode_glue
from vllm.model_executor.layers.fused_moe import rocm_moe_down_gfx1250 as row_skip
from vllm.model_executor.layers.fused_moe import rocm_moe_down_stays_gfx1250 as down_stays
from vllm.model_executor.layers.fused_moe import rocm_moe_guest_gfx1250 as guest_expert
from vllm.model_executor.layers.fused_moe import rocm_near_memory_gfx1250 as near_memory
from vllm.model_executor.layers.fused_moe import rocm_moe_sort_gfx1250 as route_sort
from vllm.model_executor.layers.fused_moe import rocm_moe_up_gfx1250 as up_kernel
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.triton_utils.launch_memo import relaunch

logger = init_logger(__name__)

__all__ = [
    "AiterTritonMxfp4Mxfp8Experts",
    "AiterW4A8ExpertsMonolithic",
    "aiter_triton_kernel_w4a8_moe_forward",
]


def _kernel_weights(w, precision) -> tuple[torch.Tensor, torch.Tensor, dict]:
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        weight_mx_scale,
    )

    if isinstance(w, row_skip.DownRows):
        logger.info_once("AITER's expert down kernel reads the weights by input row.")
        layout = {"w_by_input": True, **({"near": True} if w.near else {})}
        return w.values, w.scales, layout
    layout = {"near": True, "w_pairs": True} if getattr(w, "near", False) else {}
    return w.storage.data, weight_mx_scale(precision).storage.data, layout


def _live(rows, hist: torch.Tensor, split: bool = False) -> tuple[torch.Tensor, ...]:
    n = int(hist.sum())
    rows = rows if isinstance(rows, tuple) else (rows,)
    if split and len(rows) == 2:
        scales = rows[1].view(2, -1, 64)
        return rows[0][:n], scales[:, :n]
    return tuple(x[:n] for x in rows)


def aiter_triton_kernel_w4a8_moe_forward(
    hidden_states: torch.Tensor,
    w1,  # Tensor or triton_kernels.Tensor
    w2,  # Tensor or triton_kernels.Tensor
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    activation: MoEActivation = MoEActivation.SWIGLUOAI,
    quant_config: FusedMoEQuantConfig | None = None,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    unpadded_N_w1=None,
    unpadded_K_w1=None,
    unpadded_N_w2=None,
    unpadded_K_w2=None,
    routing_replay_out: torch.Tensor | None = None,
):
    assert (
        quant_config is not None
        and quant_config.use_mxfp4_w4a8
        and rocm_aiter_ops.is_enabled()
    )
    from vllm.platforms.rocm import on_gfx1250

    try:
        from aiter.ops.triton.moe.moe_routing import routing as _routing_mod
    except ImportError:
        from aiter.ops.triton.moe_routing import routing as _routing_mod

    if on_gfx1250():
        _routing_mod.is_tdm_avail = lambda: False
    aiter_routing = _routing_mod.routing

    routing_data, gather_idx, scatter_idx = aiter_routing(
        gating_output, topk, sm_first=not renormalize
    )

    if routing_replay_out is not None:
        topk_ids = routing_data.topk_ids
        assert topk_ids is not None, "aiter routing must expose topk_ids"
        routing_replay_out[: topk_ids.shape[0]].copy_(topk_ids)

    return triton_kernel_fused_mxfp4_w4a8_experts(
        None,
        hidden_states,
        w1,
        w2,
        routing_data,
        gather_idx,
        scatter_idx,
        activation=activation.value,
        quant_config=quant_config,
        apply_router_weight_on_input=apply_router_weight_on_input,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        unpadded_N_w1=unpadded_N_w1,
        unpadded_K_w1=unpadded_K_w1,
        unpadded_N_w2=unpadded_N_w2,
        unpadded_K_w2=unpadded_K_w2,
    )


def triton_kernel_fused_mxfp4_w4a8_experts(
    output_tensor: torch.Tensor,
    hidden_states: torch.Tensor,
    w1,  # Tensor or triton_kernels.Tensor
    w2,  # Tensor or triton_kernels.Tensor
    routing_data,  # RoutingData
    gather_indx,  # GatherIndx
    scatter_indx,  # ScatterIndx
    activation: str = "silu",
    quant_config: FusedMoEQuantConfig | None = None,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    a1q_scale: torch.Tensor | None = None,
    unpadded_N_w1=None,
    unpadded_K_w1=None,
    unpadded_N_w2=None,
    unpadded_K_w2=None,
) -> torch.Tensor:
    assert quant_config is not None
    # type check, uint8 means mxfp4
    assert hidden_states.dtype == torch.bfloat16
    assert quant_config.w1_bias is None or quant_config.w1_bias.dtype == torch.float32
    assert quant_config.w2_bias is None or quant_config.w2_bias.dtype == torch.float32

    # Shape check: weights are padded (e.g. hidden_size padded for
    # GFX950 swizzle).
    assert hidden_states.shape[-1] == w1.shape[-2]
    assert w2.shape[-1] == w1.shape[1]

    E, _, N = w1.shape

    if global_num_experts == -1:
        global_num_experts = E

    gammas = routing_data.gate_scal if routing_data else None

    from aiter.ops.triton.moe_op_gemm_a8w4 import moe_gemm_a8w4
    from aiter.ops.triton.quant_moe import downcast_to_static_fp8

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        get_aiter_mx_scale_swizzle,
        weight_mx_scale,
    )

    _swizzle_mx_scale = get_aiter_mx_scale_swizzle()

    assert quant_config.w1_precision is not None, (
        "w1_precision in quant config can't be None"
    )
    assert quant_config.w2_precision is not None, (
        "w2_precision in quant config can't be None"
    )

    hidden_states = downcast_to_static_fp8(
        hidden_states, quant_config.w1_precision.flex_ctx.lhs_data.scale
    )

    intermediate_cache1 = moe_gemm_a8w4(
        hidden_states,
        w1.storage.data,
        None,
        weight_mx_scale(quant_config.w1_precision).storage.data,
        quant_config.w1_precision.flex_ctx.lhs_data.scale,
        quant_config.w2_precision.flex_ctx.lhs_data.scale,
        quant_config.w1_bias,
        routing_data,
        gather_indx=gather_indx,
        gammas=gammas if apply_router_weight_on_input else None,
        swizzle_mx_scale=_swizzle_mx_scale,
        out_dtype=torch.float8_e4m3fn,
        apply_swiglu=True,
        alpha=swiglu_alpha,
        limit=swiglu_limit,
        unpadded_N=unpadded_N_w1,
        unpadded_K=unpadded_K_w1,
    )

    intermediate_cache3 = moe_gemm_a8w4(
        intermediate_cache1,
        w2.storage.data,
        None,
        weight_mx_scale(quant_config.w2_precision).storage.data,
        quant_config.w2_precision.flex_ctx.lhs_data.scale,
        None,
        quant_config.w2_bias,
        routing_data,
        scatter_indx=scatter_indx,
        gammas=None if apply_router_weight_on_input else gammas,
        swizzle_mx_scale=_swizzle_mx_scale,
        unpadded_N=unpadded_N_w2,
        unpadded_K=unpadded_K_w2,
    )

    return intermediate_cache3


class AiterW4A8ExpertsMonolithic(mk.FusedMoEExpertsMonolithic):
    """Monolithic MXFP4 W4A8 expert using AITER triton kernels.

    This backend uses:
    - aiter.ops.triton.moe_routing.routing for routing
    - aiter.ops.triton.moe_op_gemm_a8w4.moe_gemm_a8w4 for computation

    Weight format: MXFP4 weights with GFX950 swizzle
    Activation: Static FP8 quantization
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        self.topk = moe_config.experts_per_token
        self.renormalize = moe_config.routing_method in (
            RoutingMethodType.Renormalize,
            RoutingMethodType.RenormalizeNaive,
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_current_device() -> bool:
        if not rocm_aiter_ops.is_enabled():
            return False
        from vllm.platforms.rocm import on_gfx950, on_gfx1250

        return on_gfx950() or on_gfx1250()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # W4A8: MXFP4 weights with static FP8 activations
        SUPPORTED_W_A = [
            (kMxfp4Static, kFp8StaticTensorSym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # Only SILU activation (swiglu) is supported
        return activation == MoEActivation.SWIGLUOAI

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            not moe_parallel_config.use_ep
            and not moe_parallel_config.enable_eplb
            and moe_parallel_config.dp_size <= 1
        )

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return routing_method in [
            RoutingMethodType.Renormalize,
            RoutingMethodType.RenormalizeNaive,
        ]

    @staticmethod
    def _supports_router_logits_dtype(
        router_logits_dtype: torch.dtype | None,
        routing_method: RoutingMethodType,
    ) -> bool:
        return True

    def supports_routing_replay_capture(self) -> bool:
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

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
        # grouped topk + fused topk bias parameters
        num_expert_group: int | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
        topk_group: int | None = None,
        routing_replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.moe_config.intermediate_size_per_partition_unpadded is not None
        assert self.moe_config.hidden_dim_unpadded is not None
        return aiter_triton_kernel_w4a8_moe_forward(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            gating_output=router_logits,
            topk=self.topk,
            renormalize=self.renormalize,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            quant_config=self.quant_config,
            apply_router_weight_on_input=apply_router_weight_on_input,
            unpadded_N_w1=self.moe_config.intermediate_size_per_partition_unpadded * 2,
            unpadded_K_w1=self.moe_config.hidden_dim_unpadded,
            unpadded_N_w2=self.moe_config.hidden_dim_unpadded,
            unpadded_K_w2=self.moe_config.intermediate_size_per_partition_unpadded,
            routing_replay_out=routing_replay_out,
        )


class AiterTritonMxfp4Mxfp8Experts(mk.FusedMoEExpertsModular):
    """Non-gated ReLU² MXFP4 experts with MXFP8 activations on AITER's
    Triton/Gluon `moe_gemm_a8w4` (gfx1250).

    With a `post_gemm2_hook`, hands it one unweighted GEMM2 row per route;
    otherwise GEMM2 applies the router weights and reduces over top-k.
    """

    pre_dispatch_hook: Callable[[], None] | None = None
    beside_gemm2_hook: Callable[[], None] | None = None
    quantized_input: tuple[torch.Tensor, tuple] | None = None
    only_quantized: bool = False
    lead_gemm2_hook: Callable[[], Callable] | None = None
    deal_places: Callable[[torch.Tensor, int, bool], torch.Tensor] | None = None
    dealt_map: torch.Tensor | None = None
    tables_rank: int | None = None
    ring: tuple[int, torch.Tensor] | None = None
    beside_deal_hook: Callable[[Callable[[], None]], None] | None = None
    route_sort: "route_sort.RouteSort | None" = None
    sorted_routes: "route_sort.Sorted | None" = None
    beside_sort_hook: Callable[[Callable[[], None]], None] | None = None
    front: Any = None
    guest_loader: "guest_expert.Loader | None" = None

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
            PrecisionConfig,
            prepare_triton_mxfp4_weight,
            prepare_triton_mxfp4_weights,
        )
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            weight_mx_scale,
        )

        by_input = os.environ.get("VLLM_ERGO_ROW_SKIP") != "0"
        if by_input and row_skip.fits(w2_weight.shape[1], w2_weight.shape[2] * 2):
            assert w13_bias is None and w2_bias is None
            from vllm.platforms.rocm import on_gfx1250

            weights = (w13_weight, w2_weight, w13_weight_scale, w2_weight_scale)
            sample = near_memory.take_sample(*weights) if on_gfx1250() else None
            w13, w13_precision = prepare_triton_mxfp4_weight(
                layer, "w13_weight", w13_weight, w13_weight_scale
            )
            w2 = row_skip.relayout_(w2_weight, w2_weight_scale)
            if on_gfx1250() and (copies := near_memory.copies_wanted()):
                scale = weight_mx_scale(w13_precision).storage
                for name, held in (("w13_weight", w13.storage), ("w13_weight_scale", scale)):
                    held.data = near_memory.with_room(held.data, copies)
                    replace_parameter(layer, name, held.data)
                w2.values = near_memory.with_room(w2.values, copies)
                w2.scales = near_memory.with_room(w2.scales, copies)
            replace_parameter(layer, "w2_weight", w2.values)
            replace_parameter(layer, "w2_weight_scale", w2.scales)
            logger.info_once("Expert down weights lie by input row, for all readers.")
            if on_gfx1250() and w13.storage.data.numel() == w2.values.numel():
                w2.near = near_memory.place_(
                    w13.storage.data, w2.values, sample.expert
                )
                w13.near = w2.near
                w2.sample = sample if w2.near else None
                near_memory.note(w2.near)
            return w13, w2, w13_precision, PrecisionConfig(), None, None
        return prepare_triton_mxfp4_weights(
            layer,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm.platforms.rocm import on_gfx1250

        return rocm_aiter_ops.is_enabled() and on_gfx1250()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.RELU2_NO_MUL

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            not moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.enable_eplb
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
            TopKWeightAndReduceNoOP,
        )

        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # The AITER kernels allocate their own intermediates.
        return (0,), (0,), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
        from aiter.ops.triton.quant import dynamic_mxfp8_quant

        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
            _aiter_ep_sort,
        )
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            get_aiter_mx_scale_swizzle,
        )

        assert not apply_router_weight_on_input
        num_tokens, top_k = topk_ids.shape
        if num_tokens == 0:
            return
        num_local_experts = w1.storage.data.shape[0]
        if expert_map is None:
            expert_map = torch.arange(num_local_experts, device=topk_ids.device)
        if self.post_gemm2_hook is not None and decode_glue.serves(
            num_tokens, top_k, hidden_states.shape[1], expert_map.numel()
        ):
            if (hook := self.pre_dispatch_hook) is not None:
                self.pre_dispatch_hook = None
                hook()
            quantized, d = self._take_quantized(hidden_states), None
            front, self.front = self.front, None
            if front is not None:
                assert quantized is not None
                d = front.dispatch(num_tokens, quantized)
            arriving = d is not None
            if not arriving:
                d = decode_glue.decode_dispatch(
                    hidden_states.to(torch.bfloat16),
                    topk_ids.to(torch.int32).contiguous(),
                    expert_map.to(torch.int32),
                    num_local_experts,
                    quantized,
                    self.tables_rank,
                    self.ring,
                )
            self.dealt_map = d.places

            def sorted_gemm(x, x_scale, w, w_precision, gather_indx=None, **kwargs):
                values, scales, layout = _kernel_weights(w, w_precision)
                if "near" in layout:
                    layout["split_scales"] = True
                if gather_indx is not None and out is None and relaunch.serves(num_tokens):
                    from aiter.ops.triton.moe.moe_routing.routing import (
                        ExptData,
                        RoutingData,
                    )

                    r = d.routing_data
                    block_m, n, K = r.block_m, num_local_experts, top_k

                    def launch(x, x_scale, values, scales, gather, *tables):
                        expt = ExptData(*tables)
                        return moe_gemm_a8w4(
                            x,
                            values,
                            x_scale,
                            scales,
                            routing_data=decode_glue.up_routing(
                                RoutingData(block_m, None, tables[0], n, K, expt),
                                num_tokens,
                                arriving,
                            ),
                            swizzle_mx_scale=get_aiter_mx_scale_swizzle(),
                            gather_indx=gather,
                            **layout,
                            **kwargs,
                        )

                    e = r.expt_data
                    return relaunch(
                        ("decode_up", num_tokens, arriving, get_aiter_mx_scale_swizzle(), *layout),
                        launch,
                        *(x, x_scale, values, scales, gather_indx),
                        *(e.hist, e.token_offs_raw, e.token_offs_pad, e.block_pid_map),
                        written=lambda out: _live(out, e.hist, "near" in layout),
                    )
                if gather_indx is not None:
                    kwargs["gather_indx"] = gather_indx
                return moe_gemm_a8w4(
                    x,
                    values,
                    x_scale,
                    scales,
                    routing_data=d.routing_data,
                    swizzle_mx_scale=get_aiter_mx_scale_swizzle(),
                    **layout,
                    **kwargs,
                )

            marks = front.marks_for(num_tokens) if arriving else None
            out = None if marks is None else marks.rows(num_tokens)
            hook = self.beside_gemm2_hook
            if hook is not None and marks is not None and front.handing is not None:
                self.beside_gemm2_hook = None
                hook()
            with front.beside(out) if arriving else contextlib.nullcontext():
                act, act_scale = sorted_gemm(
                    d.rows,
                    d.scales,
                    w1,
                    self.quant_config.w1_precision,
                    gather_indx=d.gather_idx,
                    apply_relu2=True,
                    out_mx_quant=True,
                )
            act, act_scale = out or (act, act_scale)
            square_sums = None
            if isinstance(w2, row_skip.DownRows) and row_skip.serves(num_tokens):
                to = front.down_out(num_tokens, act, act_scale, d) if arriving else None
                rows, square_sums = row_skip.down(
                    act,
                    act_scale,
                    w2,
                    d.packed_tiles,
                    out=to,
                    keep=num_tokens >= decode_glue.KEEP_ROWS,
                    beside=marks is not None,
                )
            else:
                rows = sorted_gemm(act, act_scale, w2, self.quant_config.w2_precision)
            if (hook := self.beside_gemm2_hook) is not None:
                self.beside_gemm2_hook = None
                hook()
            if arriving:
                front.done()
                front.hold(quantized, d, act, act_scale, topk_weights, topk_ids)
            self._run_post_gemm2_hook(
                UnfinalizedMoEOutput(
                    gemm2_permuted=rows,
                    expert_weights=topk_weights,
                    expanded_idx_to_permuted_idx=d.row_of_route,
                    topk_ids=topk_ids,
                    slot_of_route=d.slot_of_route,
                    square_sums=square_sums,
                ),
                output,
            )
            return
        if self.post_gemm2_hook is not None and relaunch.serves(num_tokens):
            rows, row_of_route = self._relaunched_rows(
                hidden_states, w1, w2, topk_weights, topk_ids, expert_map
            )
            self._run_post_gemm2_hook(
                UnfinalizedMoEOutput(
                    gemm2_permuted=rows,
                    expert_weights=topk_weights,
                    expanded_idx_to_permuted_idx=row_of_route,
                    topk_ids=topk_ids,
                ),
                output,
            )
            return
        routing_data, gather_idx, row_of_route, gate_valid = _aiter_ep_sort(
            topk_weights.to(torch.float32),
            topk_ids.to(torch.int32),
            expert_map.to(torch.int32),
            num_local_experts,
            expert_map.numel(),
            None,
        )

        def gemm(x, x_scale, w, w_precision, **kwargs):
            values, scales, layout = _kernel_weights(w, w_precision)
            return moe_gemm_a8w4(
                x,
                values,
                x_scale,
                scales,
                routing_data=routing_data,
                swizzle_mx_scale=get_aiter_mx_scale_swizzle(),
                **layout,
                **kwargs,
            )

        x, x_scale = dynamic_mxfp8_quant(
            hidden_states.to(torch.bfloat16), quant_dtype=torch.float8_e4m3fn
        )
        act, act_scale = gemm(
            x,
            x_scale,
            w1,
            self.quant_config.w1_precision,
            gather_indx=gather_idx,
            apply_relu2=True,
            out_mx_quant=True,
        )
        w2_precision = self.quant_config.w2_precision
        if self.post_gemm2_hook is None:
            # gate_valid skips the routes to other ranks' experts.
            output.copy_(
                gemm(
                    act,
                    act_scale,
                    w2,
                    w2_precision,
                    scatter_indx=row_of_route,
                    gammas=routing_data.gate_scal,
                    gate_valid=gate_valid,
                )
            )
            return
        # Without scatter indices the kernel returns the rows unreduced.
        rows = gemm(act, act_scale, w2, w2_precision)
        self._run_post_gemm2_hook(
            UnfinalizedMoEOutput(
                gemm2_permuted=rows,
                expert_weights=topk_weights,
                expanded_idx_to_permuted_idx=row_of_route.to(torch.int32).view(
                    num_tokens, top_k
                ),
                topk_ids=topk_ids,
            ),
            output,
        )

    def _take_quantized(self, x: torch.Tensor) -> tuple | None:
        given, self.quantized_input = self.quantized_input, None
        same = given is not None and (
            (given[0].data_ptr(), given[0].shape) == (x.data_ptr(), x.shape)
        )
        if self.only_quantized and not same:
            raise RuntimeError("the experts were to run on codes that are not there")
        return given[1] if same else None

    def _relaunched_rows(
        self,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
        from aiter.ops.triton.moe.moe_routing.routing import (
            ExptData,
            RoutingData,
            _ep_sort_scratch,
        )
        from aiter.ops.triton.quant import dynamic_mxfp8_quant

        from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
            _aiter_ep_sort,
        )
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            get_aiter_mx_scale_swizzle,
        )
        from vllm.triton_utils import triton

        T, K = topk_ids.shape
        E = w1.storage.data.shape[0]

        def sort(tw, ids, emap, *scratch):
            rd, gather, rows, valid = _aiter_ep_sort(
                tw, ids, emap, E, emap.numel(), None
            )
            assert rd.block_m == block_m
            e = rd.expt_data
            tables = (e.hist, e.token_offs_raw, e.token_offs_pad, e.block_pid_map)
            return (gather, rows.to(torch.int32).view(T, K), *tables)

        def gemm(guest: bool = False, **kwargs):

            def run(x, x_scale, w, w_scale, hist, raw, pad, pid, *gather):
                expt = ExptData(hist, raw, pad, pid)
                if guest:
                    kwargs["guest"], gather = gather[-2:], gather[:-2]
                return moe_gemm_a8w4(
                    x,
                    w,
                    x_scale,
                    w_scale,
                    routing_data=RoutingData(block_m, None, hist, E, K, expt),
                    swizzle_mx_scale=get_aiter_mx_scale_swizzle(),
                    gather_indx=gather[0] if gather else None,
                    **kwargs,
                )

            return run

        scratch = _ep_sort_scratch(topk_ids.device, triton.next_power_of_2(E + 1))
        emap = expert_map.to(torch.int32)
        block_m = triton.next_power_of_2(max(1, T * K // emap.numel()))
        block_m = max(16, min(block_m, 128))
        sorted_routes, self.sorted_routes = self.sorted_routes, None
        sorts = self.route_sort is not None and self.route_sort.serves(T, K)
        deals = self.deal_places is not None and T >= self.deal_places.MIN_TOKENS
        if sorts or deals:
            picks = topk_ids
            if picks.dtype != torch.int32 or not picks.is_contiguous():
                picks = picks.to(torch.int32).contiguous()
        if sorts:

            def sort_picks() -> None:
                nonlocal sorted_routes
                assert sorted_routes is None
                sorted_routes = self.route_sort(picks)

            if sorted_routes is not None:
                if sorted_routes.ids.data_ptr() != picks.data_ptr():
                    raise RuntimeError("the sorted routes are of other picks")
            elif (hook := self.beside_sort_hook) is not None:
                self.beside_sort_hook = None
                hook(sort_picks)
            passed = sorted_routes is not None
            if sorted_routes is None:
                sort_picks()
            assert sorted_routes.tile == block_m and sorted_routes.ids.shape == picks.shape
            self.dealt_map = sorted_routes.places
        elif deals:

            def deal(beside: bool = True) -> None:
                self.dealt_map = self.deal_places(picks, block_m, beside)

            if (hook := self.beside_deal_hook) is not None:
                self.beside_deal_hook = None
                hook(deal)
            else:
                deal(beside=False)
            emap = self.dealt_map
        else:
            self.dealt_map = None
        guest = None if sorted_routes is None else sorted_routes.guest
        if guest is not None:
            E += 1
        size = (T, K, E, emap.numel())
        if sorted_routes is not None:
            gather, row_of_route = sorted_routes.route_of_row, sorted_routes.row_of_route
            tables = sorted_routes.tables
        else:
            gather, row_of_route, *tables = relaunch(
                ("expert_sort", *size),
                sort,
                topk_weights.to(torch.float32),
                topk_ids.to(torch.int32),
                emap,
                *scratch,
                temps=True,
            )
        q, q_scale = self._take_quantized(x) or relaunch(
            "expert_quant",
            lambda x: dynamic_mxfp8_quant(x, quant_dtype=torch.float8_e4m3fn),
            x.to(torch.bfloat16),
        )
        up, up_scale, up_layout = _kernel_weights(w1, self.quant_config.w1_precision)
        down, down_scale, down_layout = _kernel_weights(
            w2, self.quant_config.w2_precision
        )
        known = get_aiter_mx_scale_swizzle() and "near" in up_layout
        if known and up_kernel.serves(T, K, up):
            if guest is not None:
                self.guest_loader(guest, down=False, barrier=not passed)
            act = up_kernel.up(
                *(q, q_scale, up, up_scale, *tables[:2], gather),
                guest=() if guest is None else guest_expert.UP_DEFINES,
            )
            if guest is not None:
                self.guest_loader(guest, down=True, barrier=False)
        elif guest is not None:
            raise RuntimeError("AITER's up kernel knows no guest expert")
        else:
            act = relaunch(
                ("expert_up", *size, get_aiter_mx_scale_swizzle(), *up_layout),
                gemm(apply_relu2=True, out_mx_quant=True, **up_layout),
                *(q, q_scale, up, up_scale),
                *tables,
                gather,
                written=lambda out: _live(out, tables[0]),
            )
        beside = None
        if (hook := self.lead_gemm2_hook) is not None:
            self.lead_gemm2_hook = None
            beside = hook()
        if down_stays.serves(act[0], down, tables[0], block_m, down_layout, guest is not None):
            rows = down_stays.down(
                *(*act, down, down_scale, tables, block_m, size),
                written=lambda out: _live(out, tables[0]),
                beside=beside,
            )
            return rows, row_of_route
        its_weights = () if guest is None else self.guest_loader.down_weights
        rows = relaunch(
            ("expert_down", *size, get_aiter_mx_scale_swizzle(), *down_layout, guest is not None),
            gemm(guest is not None, **down_layout),
            *(*act, down, down_scale),
            *tables,
            *its_weights,
            written=lambda out: _live(out, tables[0]),
            beside=beside,
        )
        return rows, row_of_route
