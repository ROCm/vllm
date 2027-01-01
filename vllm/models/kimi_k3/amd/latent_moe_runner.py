# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.aiter_gluon_mxfp4_moe import (
    AiterGluonMxfp4ExpertsMonolithic,
    _TailCall,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
    MoEPrepareAndFinalizeNoDPEPMonolithic,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner,
    _layer_name_type,
    _moe_forward_shared,
    _resolve_layer_name,
    get_layer_from_name,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod
from vllm.model_executor.layers.quantization.online.mxfp4 import Mxfp4OnlineLinearMethod
from vllm.utils.torch_utils import direct_register_custom_op, is_plain_eager

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.linear import KimiRoutedInputLinear

logger = init_logger(__name__)

# 1: the all-reduce and the norm in one launch, 2: with the sum over the experts too.
_mode = os.environ.get("VLLM_K31_TAIL_NORM", "0")
FUSE_TAIL = 2 if _mode == "2" else int(_mode == "1")


def _fused_tail_comm(norm: RMSNorm | None) -> Any:
    """AITER's communicator of the TP group, None where the tail runs unfused."""
    comm = get_tp_group().device_communicator
    aiter_ar = getattr(comm, "aiter_ar_comm", None)
    if (
        FUSE_TAIL
        and norm is not None
        and norm.has_weight
        and norm.variance_size_override is None
        and aiter_ar is not None
        and getattr(comm, "use_aiter_allreduce", False)
        and not aiter_ar.disabled
    ):
        return aiter_ar.aiter_ca
    return None


def _reduce_and_norm(partial: torch.Tensor, norm: RMSNorm | None) -> torch.Tensor:
    """The TP all-reduce of this rank's partial, then norm: one launch for the
    row counts aiter has it for. That depends on shapes only, so all ranks agree."""
    # Declined mode 2 must use the original three-launch math.
    comm = _fused_tail_comm(norm) if FUSE_TAIL == 1 else None
    if comm is not None and comm.should_lamport_ar_attn_res(partial, 0):
        assert norm is not None
        # An attention residual without blocks is its output norm. With no blocks
        # the kernel reads neither the rows of the blocks nor the first two weights.
        return comm.lamport_fused_ar_attn_res(
            partial,
            None,
            partial.unsqueeze(1),
            norm.weight,
            norm.weight,
            norm.weight,
            0,
            -1,
            norm.variance_epsilon,
            norm.variance_epsilon,
        )[0]
    reduced = tensor_model_parallel_all_reduce(partial)
    return reduced if norm is None else norm(reduced)


class ROCmLatentMoERunner(MoERunner):
    """MoE runner for latent MoE with a replicated routed up-projection.

    Mirrors CUDA's LatentMoERunner, but currently only the up projection
    -sharded path is implemented. (Tier 2)

    Native path: the replicated up-proj produces the full hidden dim on every
    rank, so the base runner combines routed + shared correctly at any TP size.
    """

    merged_front_core: (
        Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None
    ) = None

    def __init__(
        self,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        transform = self.routed_output_transform
        up_proj = getattr(transform, "up_proj", None)
        tp_size = get_tensor_model_parallel_world_size()

        self._up_proj_preshard = bool(getattr(transform, "row_sharded", False))
        self._up_proj_shard_size = 0
        self._tail_shardable = (
            up_proj is not None
            and tp_size > 1
            and (self._up_proj_preshard or up_proj.weight.shape[0] % tp_size == 0)
            and self._shared_experts is not None
            and not self.moe_config.is_sequence_parallel
            and self.routed_scaling_factor == 1.0
        )
        if self._tail_shardable:
            assert up_proj is not None
            self._up_proj_shard_size = (
                up_proj.weight.shape[0]
                if self._up_proj_preshard
                else up_proj.weight.shape[0] // tp_size
            )
        else:
            logger.warning_once(
                "K3 latent-MoE tail is not shardable under this config, "
                "falling back to the replicated up-projection.",
                scope="global",
            )
        self._logged_sharded_tail = False
        self._quantized_routed_input: bool | None = None
        self._mono_state: dict | None = None
        from vllm.platforms.rocm import on_gfx1250

        kernel_config = get_current_vllm_config().kernel_config
        self._gluon_up_proj = kernel_config.rocm_gluon_latent_up_proj and on_gfx1250()
        if self._shared_experts is not None:
            self._shared_experts.launch_after_routed = (
                kernel_config.rocm_latent_moe_routed_first
            )

    def _tail_front(self, op, x, *args):
        """Return the ordinary outputs plus any expert rows held by this call."""
        if (
            FUSE_TAIL == 2
            and is_plain_eager(x)
            and (op is _moe_forward_shared or op is _kimi_k3_moe_front)
            and self._tail_shardable
            and not self._fused_output_is_reduced
            and self.moe_config.pcp_size == self.moe_config.dp_size == 1
            and not self.do_naive_dispatch_combine
            and x.dtype == torch.bfloat16
            and x.shape[0] > 0
        ):
            kernel = getattr(self._quant_method, "moe_kernel", None)
            experts = getattr(kernel, "fused_experts", None)
            norm = getattr(self.routed_output_transform, "norm", None)
            comm = _fused_tail_comm(norm)
            if (
                hasattr(comm, "should_expert_reduce_norm_hip")
                and type(experts) is AiterGluonMxfp4ExpertsMonolithic
                and type(kernel.prepare_finalize)
                is MoEPrepareAndFinalizeNoDPEPMonolithic
                and experts.use_a4w4
                and experts.topk == 16
                and norm.weight.shape == (3584,)
                and norm.weight.dtype == torch.bfloat16
                and norm.weight.device == x.device
                and norm.weight.is_contiguous()
            ):
                return _TailCall(experts, comm, x).run(op, x, *args)
        return op(x, *args), None

    def _shard_up_proj_tail(
        self,
        fused_output: torch.Tensor,
        shared_output: torch.Tensor,
        trunc_size: int | None,
        deferred=None,
    ) -> torch.Tensor:
        """Tier 2: column-parallel up-projection folded into the final reduce."""
        if not self._logged_sharded_tail:
            self._logged_sharded_tail = True
            logger.info_once(
                "Kimi-K3 latent-MoE tail: up-projecting only this rank's "
                "hidden shard into the shared output.",
                scope="global",
            )

        transform = self.routed_output_transform
        assert transform is not None

        if deferred is not None:
            comm, outputs = deferred
            latent = comm.expert_reduce_norm(
                *outputs, transform.norm.weight, transform.norm.variance_epsilon
            )
        else:
            latent = _reduce_and_norm(fused_output, transform.norm)

        shard_size = self._up_proj_shard_size
        shard_start = get_tensor_model_parallel_rank() * shard_size
        weight = transform.up_proj.weight
        up_proj_shard = (
            weight
            if self._up_proj_preshard
            else weight.narrow(0, shard_start, shard_size)
        )
        hidden_shard = shared_output.narrow(-1, shard_start, shard_size)

        # hidden_shard += latent @ up_proj_shard.T, accumulated in the GEMM's
        # beta-add epilogue so folding in the shared partial costs no kernel.
        if self._gluon_up_proj:
            up_proj_add = (
                _kimi_k3_latent_up_proj_add
                if is_plain_eager(latent)
                else torch.ops.vllm.kimi_k3_latent_up_proj_add
            )
            up_proj_add(latent, up_proj_shard, shared_output, shard_start)
        else:
            hidden_shard.addmm_(latent, up_proj_shard.t())

        return self._maybe_reduce_final_output(
            shared_output, trunc_size, output_is_reduced=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._tail_shardable and not self._fused_output_is_reduced:
            return self._fused_forward(
                hidden_states, router_logits, input_ids, shared_experts_input
            )
        return super().forward(
            hidden_states, router_logits, input_ids, shared_experts_input
        )

    def _fused_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        # The modular kernel is selected after weight loading. Resolve its
        # compatible prepare adapter once, during warmup before graph capture.
        if self._quantized_routed_input is None:
            self._quantized_routed_input = enable_quantized_routed_input(self)
        transform = self.routed_input_transform
        defer_projection = (
            self._quantized_routed_input
            and shared_experts_input is None
            and transform is not None
            and transform._token_group is not None
            and hidden_states.shape[0] >= transform.min_sharded_tokens
            and hidden_states.dtype == torch.bfloat16
        )
        # When the caller pre-applies the routed input transform outside the
        # runner (e.g. to overlap it on a separate stream), it passes the
        # already-transformed routed input as ``hidden_states`` and the original
        # hidden states as ``shared_experts_input``; skip the transform then.
        if defer_projection:
            shared_experts_input = hidden_states
            og_hidden_dim_pre_xform: int | None = self.moe_config.hidden_dim
            og_hidden_dim_post_xform: int | None = hidden_states.shape[-1]
        elif shared_experts_input is None:
            hidden_states, shared_experts_input = self.apply_routed_input_transform(
                hidden_states
            )

        if not defer_projection:
            hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = (
                self._maybe_pad_hidden_states(
                    shared_experts_input,
                    hidden_states,
                )
            )

        # _tail_shardable implies shared experts, so the entry is moe_forward_shared.
        forward_entry = (
            _moe_forward_shared
            if is_plain_eager(hidden_states)
            else self._forward_entry
        )
        result, deferred = self._tail_front(
            forward_entry,
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
            self._encode_layer_name(),
            self.moe_config.hidden_dim_unpadded
            if defer_projection or self._quant_method.has_unpadded_output
            else 0,
        )

        shared_output, fused_output = cast(tuple[torch.Tensor, torch.Tensor], result)

        if og_hidden_dim_pre_xform is not None:
            fused_output = fused_output[..., :og_hidden_dim_pre_xform]

        result = self._shard_up_proj_tail(
            fused_output, shared_output, og_hidden_dim_post_xform, deferred
        )

        return self._maybe_add_zero_expert_output(result)

    def forward_merged_front(self, hidden_states: torch.Tensor) -> torch.Tensor:
        moe_front = (
            _kimi_k3_moe_front
            if is_plain_eager(hidden_states)
            else torch.ops.vllm.kimi_k3_moe_front
        )
        (shared_output, fused_output), deferred = self._tail_front(
            moe_front,
            hidden_states,
            self._encode_layer_name(),
            self.moe_config.hidden_dim,
        )
        result = self._shard_up_proj_tail(fused_output, shared_output, None, deferred)
        return self._maybe_add_zero_expert_output(result)

    def forward_monokernel(self, hidden_states: torch.Tensor) -> torch.Tensor:
        import vllm.models.kimi_k3.amd.ops.latent_moe_mono_gfx1250  # noqa: F401

        result = torch.ops.vllm.kimi_k3_latent_moe_mono(
            hidden_states, self._encode_layer_name()
        )
        return self._maybe_add_zero_expert_output(result)


class KimiLatentAiterExperts(AiterMxfp4Experts):
    def output_hidden_dim(self, hidden_dim: int) -> int:
        # Input may still be in model space when prepare owns the projection.
        return self.moe_config.hidden_dim

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        experts, rows, intermediate, width, topk = super().moe_problem_size(
            a1, w1, w2, topk_ids
        )
        if a1.dtype == torch.float4_e2m1fn_x2:
            width *= 2
        return experts, rows, intermediate, width, topk


class KimiLatentPrepare(MoEPrepareAndFinalizeNoDPEPModular):
    def __init__(self, projection: "KimiRoutedInputLinear"):
        self.projection = projection

    def prepare(
        self,
        a1,
        topk_weights,
        topk_ids,
        num_experts,
        expert_map,
        apply_router_weight_on_input,
        quant_config,
        defer_input_quant=False,
    ):
        if a1.shape[-1] == self.projection.input_size:
            assert a1.shape[0] >= self.projection.min_sharded_tokens
            assert not apply_router_weight_on_input
            values, scales = self.projection.forward_quantized(a1)
            return values, scales, None, None, None
        return super().prepare(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant,
        )


def enable_quantized_routed_input(runner) -> bool:
    """Use the existing modular prepare/scale interface for Kimi A4 prefill."""
    # linear.py imports this module, so import the layer class here.
    from vllm.models.kimi_k3.amd.linear import KimiRoutedInputLinear

    projection = runner.routed_input_transform
    if (
        not isinstance(projection, KimiRoutedInputLinear)
        or projection._token_group is None
        # These methods return BF16 activations. Their existing A4 quantization
        # can happen on the local token shard before gathering values/scales.
        or (
            projection.weight.dtype != torch.bfloat16
            and not isinstance(
                projection.quant_method,
                (Mxfp4OnlineLinearMethod, Fp8PtpcOnlineLinearMethod),
            )
        )
        or get_current_vllm_config().lora_config is not None
        or runner.routed_experts.activation != MoEActivation.SITU
        or not rocm_aiter_ops.is_fused_moe_situv2_enabled()
        or rocm_aiter_ops.is_fused_moe_situv2_gate_up_interleaved()
        or runner.routed_experts.apply_router_weight_on_input
    ):
        return False
    method = runner._quant_method
    kernel = getattr(method, "moe_kernel", None)
    if (
        kernel is None
        or type(kernel.fused_experts) is not AiterMxfp4Experts
        or type(kernel.prepare_finalize) is not MoEPrepareAndFinalizeNoDPEPModular
        or kernel.fused_experts.post_gemm2_hook is not None
        or runner.moe_config.hidden_dim != projection.output_size
        or runner.moe_config.hidden_dim_unpadded != projection.output_size
    ):
        return False
    method.moe_kernel = FusedMoEKernel(
        KimiLatentPrepare(projection),
        KimiLatentAiterExperts(
            kernel.fused_experts.moe_config, kernel.fused_experts.quant_config
        ),
    )
    return True


def _kimi_k3_moe_front(
    hidden_states: torch.Tensor, layer_name: _layer_name_type, latent_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    runner = get_layer_from_name(_resolve_layer_name(layer_name))
    assert isinstance(runner, ROCmLatentMoERunner)
    assert runner.merged_front_core is not None
    return runner.merged_front_core(hidden_states)


def _kimi_k3_moe_front_fake(
    hidden_states: torch.Tensor, layer_name: _layer_name_type, latent_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), hidden_states.new_empty(
        (hidden_states.shape[0], latent_size)
    )


direct_register_custom_op(
    op_name="kimi_k3_moe_front",
    op_func=_kimi_k3_moe_front,
    fake_impl=_kimi_k3_moe_front_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _kimi_k3_latent_up_proj_add(
    latent: torch.Tensor,
    weight: torch.Tensor,
    shared_output: torch.Tensor,
    shard_start: int,
) -> None:
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16_

    # Skip AITER's op too: this runs below a custom op or as a plain eager call.
    gemm = getattr(gemm_a16w16_, "_eager_body", gemm_a16w16_)
    hidden_shard = shared_output.narrow(-1, shard_start, weight.shape[0])
    gemm(latent, weight, y=hidden_shard, add_residual=True)


def _kimi_k3_latent_up_proj_add_fake(
    latent: torch.Tensor,
    weight: torch.Tensor,
    shared_output: torch.Tensor,
    shard_start: int,
) -> None:
    return None


direct_register_custom_op(
    op_name="kimi_k3_latent_up_proj_add",
    op_func=_kimi_k3_latent_up_proj_add,
    mutates_args=["shared_output"],
    fake_impl=_kimi_k3_latent_up_proj_add_fake,
)
