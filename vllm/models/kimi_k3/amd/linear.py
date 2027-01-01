# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections.abc import Iterable
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_dcp_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul, SituAndMul
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    KimiK3MergedQKVGateLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    KimiGatedDeltaNetAttention as KimiLinearGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mla import MLAModules
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    get_spec_layer_idx_from_weight_name,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.utils import refill_derived
from vllm.models.kimi_k3.amd.dsa import KimiK3DSAAttention
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner
from vllm.models.kimi_k3.amd.mla import KimiK3MultiHeadLatentAttentionWrapper
from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
from vllm.models.kimi_k3.amd.ops.latent_moe_persist_select import (
    MERGE_DSA,
    MERGE_KDA,
    SHORT_A4W4,
    SHORT_MAX_ROWS,
    check_ranks_agree,
    prewarm_short_kernels,
    short_module,
)
from vllm.models.kimi_k3.amd.specialized_decode.hooks import SpecializedDecodeMixin
from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    specialized_decode_config,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

# TP4 K2 wins through the 48-row bucket. Keep the 64-row fallback.
# Share the tested limit between the warmup and both dispatch sites.
_STAGEB_K2_MAX_ROWS = 48
# True: the captured hidden states of the draft model are kept without a copy.
AUX_WITHOUT_COPY = os.environ.get("VLLM_ROCM_K3_AUX_WITHOUT_COPY", "0") == "1"
# True: the MoE launch in front of a captured layer runs the residual mix of the next
# layer too, as in front of every other layer. The kernel stores the captured sum
# itself, in a spare row of the block bank.
MERGE_AUX = os.environ.get("VLLM_K31_MERGE_AUX", "0") == "1"

# DSA indexer weight rename mapping. Specific rules must come before the
# generic ".self_attn.indexer." rule: the loop breaks on the first match.
_DSA_RENAME_PARAMS_MAPPING = [
    (".self_attn.dsa_indexer.wq_index.", ".self_attn.indexer.wq_b."),
    (".self_attn.dsa_indexer.wk_index.", ".self_attn.indexer.wk."),
    (".self_attn.dsa_indexer.wv_index.", ".self_attn.indexer.weights_proj."),
    (".self_attn.dsa_indexer.k_index_norm.", ".self_attn.indexer.k_norm."),
    # Generic fallback for already-nested indexer names
    (".self_attn.dsa_indexer.", ".self_attn.indexer."),
]


class KimiMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        activation_situ_beta: float | None = None,
        activation_situ_linear_beta: float | None = None,
    ) -> None:
        super().__init__()

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act == "silu":
            self.act_fn = SiluAndMul()
        elif hidden_act == "situ":
            self.act_fn = SituAndMul(
                beta=activation_situ_beta or 1.0,
                linear_beta=activation_situ_linear_beta,
            )
        else:
            raise ValueError(
                f"Unsupported activation: {hidden_act}. "
                "Only silu and situ are supported."
            )
        self._interleaved_gate_up = False
        self._fast_situ_and_mul = None
        if get_current_vllm_config().kernel_config.rocm_fast_situ_and_mul:
            from vllm.platforms.rocm import on_gfx1250

            if (
                on_gfx1250()
                and rocm_aiter_ops.is_enabled()
                and isinstance(self.act_fn, SituAndMul)
                and (self.act_fn.beta, self.act_fn.linear_beta) == (4.0, 25.0)
            ):
                from aiter.ops.flydsl.situ_and_mul_gfx1250 import situ_and_mul_gfx1250

                self._fast_situ_and_mul = situ_and_mul_gfx1250
                init_logger(__name__).info_once(
                    "Kimi-K3 MLP activation: AITER situ_and_mul_gfx1250"
                )

    def get_input_quant_key(self) -> QuantKey | None:
        return get_input_quant_key(self.gate_up_proj)

    def forward(self, x):
        if (
            not isinstance(x, torch.Tensor)
            or x.shape[-1] == self.gate_up_proj.input_size
        ):
            gate_up, _ = self.gate_up_proj(x)
            if self._fast_situ_and_mul is not None:
                x = self._fast_situ_and_mul(
                    gate_up, interleaved=self._interleaved_gate_up
                )
            else:
                if self._interleaved_gate_up:
                    gate_up = (
                        gate_up.view(*gate_up.shape[:-1], -1, 2, 16)
                        .transpose(-3, -2)
                        .reshape_as(gate_up)
                    )
                x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class KimiRoutedInputLinear(ReplicatedLinear):
    """Distribute large prefill projections over identical TP/DCP groups."""

    # Measured crossover on MI355X: smaller batches lose to gather overhead.
    min_sharded_tokens = 8192
    _token_group = None

    def enable_token_sharding(self) -> None:
        from vllm.platforms.rocm import on_gfx950

        config = get_current_vllm_config()
        parallel = config.parallel_config
        if (
            not on_gfx950()
            or config.lora_config is not None
            or parallel.use_ubatching
            or parallel.tensor_parallel_size != 8
            or parallel.decode_context_parallel_size != 8
            or self.input_size != 7168
            or self.output_size != 3584
        ):
            return
        tp, dcp = get_tp_group(), get_dcp_group()
        if tp.ranks == dcp.ranks and tp.rank_in_group == dcp.rank_in_group:
            self._token_group = dcp

    def forward(self, x: torch.Tensor):
        group = self._token_group
        # Small batches keep replicated GEMM: gathering costs more than it saves.
        if (
            group is None
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.shape[0] < self.min_sharded_tokens
        ):
            return super().forward(x)

        projected, bias = self._project_local(x)
        return group.all_gather(projected, dim=0)[: x.shape[0]], bias

    def _project_local(self, x: torch.Tensor):
        group = self._token_group
        assert group is not None
        tokens = x.shape[0]
        chunk = (tokens + group.world_size - 1) // group.world_size
        start = group.rank_in_group * chunk
        local = x[start : min(start + chunk, tokens)]
        if local.shape[0] != chunk:
            local = F.pad(local, (0, 0, 0, chunk - local.shape[0]))
        return super().forward(local)

    def forward_quantized(self, x: torch.Tensor):
        """Exchange the same MXFP4 activations consumed by the routed experts."""
        from aiter import dtypes
        from aiter.ops.quant import per_1x32_mx_quant_hip

        group = self._token_group
        assert group is not None
        projected, bias = self._project_local(x)
        assert bias is None
        values, scales = per_1x32_mx_quant_hip(
            projected, quant_dtype=dtypes.fp4x2, shuffle=False
        )
        packed = torch.cat((values.view(torch.uint8), scales.view(torch.uint8)), dim=1)
        gathered = group.all_gather(packed.view(torch.int32), dim=0)
        gathered = gathered.view(torch.uint8)[: x.shape[0]]
        split = self.output_size // 2
        values = gathered[:, :split].contiguous().view(dtypes.fp4x2)
        scales = gathered[:, split:].contiguous().view(dtypes.fp8_e8m0)
        return values, scales


class KimiRoutedOutputTransform(nn.Module):
    def __init__(
        self,
        norm: RMSNorm | None,
        up_proj: ReplicatedLinear | ColumnParallelLinear,
        row_sharded: bool = False,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj
        self.row_sharded = row_sharded

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)
        hidden_states, _ = self.up_proj(hidden_states)
        return hidden_states


def _apply_attn_res(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj: ReplicatedLinear,
    norm: RMSNorm,
    num_valid_blocks: int,
    *,
    delta: torch.Tensor | None = None,
    output_norm: RMSNorm | None = None,
    block_write_idx: int = -1,
    quant_key: QuantKey | None = None,
    schedule: dict[str, Any] | None = None,
    call_idx: int = -1,
) -> torch.Tensor | QuantizedActivation:
    fuse_quant = quant_key == kFp8DynamicTokenSym and not envs.VLLM_BATCH_INVARIANT
    result = attn_res(
        prefix_sum,
        delta,
        block_residual,
        norm.weight,
        proj.weight.squeeze(0),
        None if output_norm is None else output_norm.weight,
        num_valid_blocks,
        block_write_idx,
        norm.variance_epsilon,
        0.0 if output_norm is None else output_norm.variance_epsilon,
        quant_dtype=cast(torch.dtype, kFp8DynamicTokenSym.dtype)
        if fuse_quant
        else None,
        schedule=schedule,
        call_idx=call_idx,
    )
    if fuse_quant:
        assert isinstance(result, tuple)
        data, scale = result
        return QuantizedActivation(
            data, scale, prefix_sum.dtype, prefix_sum.shape, kFp8DynamicTokenSym
        )
    assert isinstance(result, torch.Tensor)
    return result


def _all_reduce_attn_res(
    partial: torch.Tensor,
    prefix_sum: torch.Tensor | None,
    block_residual: torch.Tensor,
    proj: ReplicatedLinear,
    norm: RMSNorm,
    num_valid_blocks: int,
    *,
    output_norm: RMSNorm | None = None,
    block_write_idx: int = -1,
    quant_key: QuantKey | None = None,
    schedule: dict[str, Any] | None = None,
    call_idx: int = -1,
) -> tuple[torch.Tensor | QuantizedActivation, torch.Tensor]:
    """AttnRes whose delta (or, without prefix_sum, prefix) is the TP all-reduce
    of this rank's partial: aiter's fused Lamport all-reduce + AttnRes where it
    takes the shape (up to 128 rows), else all-reduce, then _apply_attn_res.
    Returns (output, prefix_sum after the update)."""
    comm = get_tp_group().device_communicator
    aiter_ar = getattr(comm, "aiter_ar_comm", None)
    if (
        aiter_ar is not None
        and getattr(comm, "use_aiter_allreduce", False)
        and not aiter_ar.disabled
        and (prefix_sum is None or prefix_sum.is_contiguous())
        and aiter_ar.aiter_ca.should_lamport_ar_attn_res(partial, num_valid_blocks)
    ):
        fuse_quant = quant_key == kFp8DynamicTokenSym
        result, ar_out = aiter_ar.aiter_ca.lamport_fused_ar_attn_res(
            partial,
            prefix_sum,
            block_residual,
            norm.weight,
            proj.weight.squeeze(0),
            None if output_norm is None else output_norm.weight,
            num_valid_blocks,
            block_write_idx,
            norm.variance_epsilon,
            0.0 if output_norm is None else output_norm.variance_epsilon,
            quant_dtype=cast(torch.dtype, kFp8DynamicTokenSym.dtype)
            if fuse_quant
            else None,
        )
        new_prefix = ar_out if prefix_sum is None else prefix_sum
        if fuse_quant:
            data, scale = result
            result = QuantizedActivation(
                data, scale, new_prefix.dtype, new_prefix.shape, kFp8DynamicTokenSym
            )
        return result, new_prefix
    reduced = tensor_model_parallel_all_reduce(partial)
    new_prefix = reduced if prefix_sum is None else prefix_sum
    return _apply_attn_res(
        new_prefix,
        block_residual,
        proj,
        norm,
        num_valid_blocks,
        delta=None if prefix_sum is None else reduced,
        output_norm=output_norm,
        block_write_idx=block_write_idx,
        quant_key=quant_key,
        schedule=schedule,
        call_idx=call_idx,
    ), new_prefix


class KimiMoE(nn.Module):
    def __init__(
        self,
        config: KimiLinearConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        layer_idx: int = 0,
    ):
        super().__init__()
        hidden_size = config.hidden_size
        moe_intermediate_size = config.moe_intermediate_size
        num_experts = config.num_experts
        num_experts_per_token = config.num_experts_per_token
        assert moe_intermediate_size is not None
        assert num_experts is not None
        assert num_experts_per_token is not None
        moe_renormalize = config.moe_renormalize
        routed_expert_hidden_size = config.routed_expert_hidden_size
        self.use_latent_moe = routed_expert_hidden_size is not None
        self.moe_hidden_size = (
            routed_expert_hidden_size
            if routed_expert_hidden_size is not None
            else hidden_size
        )
        self.latent_moe_use_norm = config.latent_moe_use_norm
        self.tp_size = get_tensor_model_parallel_world_size()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_shared_experts = config.num_shared_experts
        self.layer_idx = layer_idx
        self.padded_moe_intermediate_size = moe_intermediate_size
        min_moe_intermediate_per_partition = getattr(
            config, "min_moe_intermediate_per_partition", 256
        )
        enable_ep = get_current_vllm_config().parallel_config.enable_expert_parallel
        if self.tp_size > 1 and not enable_ep:
            moe_intermediate_per_partition = moe_intermediate_size // self.tp_size
            if moe_intermediate_per_partition < min_moe_intermediate_per_partition:
                self.padded_moe_intermediate_size = (
                    min_moe_intermediate_per_partition * self.tp_size
                )
        activation_situ_beta = (
            config.activation_situ_beta if config.hidden_act == "situ" else None
        )
        activation_situ_linear_beta = (
            config.activation_situ_linear_beta if config.hidden_act == "situ" else None
        )

        # Route with fp32 logits for numerically stable expert selection.
        self.gate = GateLinear(
            input_size=hidden_size,
            output_size=num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        # Preserve FP32 checkpoint values and match FP32 router logits.
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32)
        )

        if self.num_shared_experts is not None:
            shared_intermediate_size = moe_intermediate_size * self.num_shared_experts
            self.shared_experts = KimiMLP(
                hidden_size=config.hidden_size,
                intermediate_size=shared_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
                activation_situ_beta=activation_situ_beta,
                activation_situ_linear_beta=activation_situ_linear_beta,
            )
        else:
            self.shared_experts = None

        self.routed_expert_down_proj: ReplicatedLinear | None
        self.routed_expert_norm: RMSNorm | None
        self.routed_expert_up_proj: ReplicatedLinear | ColumnParallelLinear | None
        self.routed_output_transform: KimiRoutedOutputTransform | None
        if self.use_latent_moe:
            # The checkpoint stores this projection in BF16; only an explicit
            # online quantization config may change its weight precision.
            down_quant_config = quant_config
            if quant_config is not None and quant_config.get_name() != "online":
                down_quant_config = quant_config.online_quantization_config
            input_linear = (
                KimiRoutedInputLinear
                if getattr(config, "dsa_config", None) is not None
                else ReplicatedLinear
            )
            self.routed_expert_down_proj = input_linear(
                hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=down_quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)
                if self.latent_moe_use_norm
                else None
            )
            shard_up_proj = (
                self.tp_size > 1
                and hidden_size % self.tp_size == 0
                and self.num_shared_experts is not None
                and self.routed_scaling_factor == 1.0
            )
            if shard_up_proj:
                # gather_output is a fallback restoring the full hidden dim for
                # the unfused tail. The fused tail reads from .weight directly
                # so it is not triggered
                self.routed_expert_up_proj = ColumnParallelLinear(
                    self.moe_hidden_size,
                    hidden_size,
                    bias=False,
                    gather_output=True,
                    quant_config=None,
                    prefix=f"{prefix}.routed_expert_up_proj",
                )
            else:
                self.routed_expert_up_proj = ReplicatedLinear(
                    self.moe_hidden_size,
                    hidden_size,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.routed_expert_up_proj",
                )
            self.routed_output_transform = KimiRoutedOutputTransform(
                self.routed_expert_norm,
                self.routed_expert_up_proj,
                row_sharded=shard_up_proj,
            )
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_norm = None
            self.routed_expert_up_proj = None
            self.routed_output_transform = None

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=num_experts,
            top_k=num_experts_per_token,
            hidden_size=self.moe_hidden_size,
            intermediate_size=self.padded_moe_intermediate_size,
            intermediate_size_unpadded=moe_intermediate_size,
            activation=config.hidden_act,
            activation_situ_beta=activation_situ_beta,
            activation_situ_linear_beta=activation_situ_linear_beta,
            renormalize=moe_renormalize,
            quant_config=quant_config,
            use_grouped_topk=config.use_grouped_topk,
            num_expert_group=config.num_expert_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.moe_router_activation_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_input_transform=self.routed_expert_down_proj,
            routed_output_transform=self.routed_output_transform,
            runner_cls=ROCmLatentMoERunner if self.use_latent_moe else None,
        )
        moe_parallel = self.experts.moe_config.moe_parallel_config
        if (
            isinstance(self.routed_expert_down_proj, KimiRoutedInputLinear)
            and not moe_parallel.is_sequence_parallel
            and moe_parallel.dp_size
            == moe_parallel.pcp_size
            == moe_parallel.ep_size
            == 1
        ):
            # The sharded path adds an all_gather, so all ranks must take it or none.
            self.routed_expert_down_proj.enable_token_sharding()
        if self.padded_moe_intermediate_size != moe_intermediate_size:
            # Zero what a direct reload zero-fills at begin (weights and scales,
            # whatever their names), so a cold start matches a reload.
            for param in self.experts.routed_experts.parameters(recurse=False):
                if getattr(param, "fill_on_reload", False):
                    param.data.zero_()
        self.merged_front_weight: torch.Tensor | None = None
        self._merged_front_gluon = False
        self._front_gemm_weight: torch.Tensor | None = None
        self._front_gemm_max_tokens = 0
        self._mono_max_tokens = 0

    def _maybe_init_monokernel(self) -> None:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.platforms.rocm import on_gfx1250

        kcfg = get_current_vllm_config().kernel_config
        runner, shared = self.experts, self.shared_experts
        if (
            not (on_gfx1250() and kcfg.rocm_latent_moe_monokernel)
            or not rocm_aiter_ops.is_enabled()
            or envs.VLLM_BATCH_INVARIANT
            or self.tp_size != 4
            or not isinstance(runner, ROCmLatentMoERunner)
            or not runner._tail_shardable
            or runner._up_proj_shard_size != 1792
            or shared is None
            or self.routed_expert_down_proj is None
            or self.routed_expert_norm is None
            or self.routed_expert_up_proj is None
            or not isinstance(shared.act_fn, SituAndMul)
            or shared.act_fn.beta != 4.0
            or shared.act_fn.linear_beta != 25.0
            or runner.moe_config.is_lora_enabled
            or runner.moe_config.is_sequence_parallel
            or runner.moe_config.dp_size > 1
            or runner.moe_config.pcp_size > 1
            or runner.moe_config.ep_size > 1
            or runner._fused_output_is_reduced
            or runner._quant_method.has_unpadded_output
            or runner.moe_config.num_experts != 896
            or runner.moe_config.experts_per_token != 16
        ):
            return
        rexp = runner.routed_experts
        if (
            rexp.activation != MoEActivation.SITU
            or rexp.scoring_func != "sigmoid"
            or not rexp.renormalize
            or (rexp.num_expert_group or 1) != 1
            or rexp.apply_router_weight_on_input
        ):
            return
        linears = (
            shared.gate_up_proj,
            shared.down_proj,
            self.gate,
            self.routed_expert_down_proj,
            self.routed_expert_up_proj,
        )
        if not all(
            isinstance(ly.quant_method, UnquantizedLinearMethod)
            and ly.weight.dtype == torch.bfloat16
            and ly.weight.is_contiguous()
            for ly in linears
        ):
            return
        from vllm.distributed import get_tensor_model_parallel_rank

        shard_start = get_tensor_model_parallel_rank() * runner._up_proj_shard_size
        up_w = self.routed_expert_up_proj.weight
        if not runner._up_proj_preshard:
            if up_w.shape[0] < shard_start + 1792:
                return
            up_w = up_w.narrow(0, shard_start, 1792).contiguous()
        if [
            tuple(shared.gate_up_proj.weight.shape),
            tuple(shared.down_proj.weight.shape),
            tuple(self.gate.weight.shape),
            tuple(self.routed_expert_down_proj.weight.shape),
            tuple(up_w.shape),
        ] != [
            (3072, 7168),
            (7168, 1536),
            (896, 7168),
            (3584, 7168),
            (1792, 3584),
        ]:
            return
        w13 = getattr(rexp, "w13_weight", None)
        w13_s = getattr(rexp, "w13_weight_scale", None)
        w2 = getattr(rexp, "w2_weight", None)
        w2_s = getattr(rexp, "w2_weight_scale", None)
        if any(x is None for x in (w13, w13_s, w2, w2_s)) or (
            w13.dtype != torch.float4_e2m1fn_x2 or w2.dtype != torch.float4_e2m1fn_x2
        ):
            return
        from aiter.ops.triton.utils.shuffle import moe_weight_decode_view

        from vllm.models.kimi_k3.amd.ops.latent_moe_mono_gfx1250 import (
            make_folded_up_weight,
            make_interleaved_front_weight,
        )

        moe_k = runner._quant_method.moe_kernel
        gluon_weights = getattr(moe_k, "gluon_weights", None) or getattr(
            getattr(moe_k, "fused_experts", None), "gluon_weights", None
        )
        if gluon_weights is None:
            gluon_weights = {
                "w13": moe_weight_decode_view(w13),
                "w13_scale": w13_s.view(torch.uint8).transpose(-1, -2),
                "w2": moe_weight_decode_view(w2),
                "w2_scale": w2_s.view(torch.uint8).transpose(-1, -2),
            }
        # Rebind all 3 front weights into w_front_ilv (0 extra front VRAM).
        w_front_ilv = refill_derived(
            self,
            "_mono_w_front_ilv",
            make_interleaved_front_weight(
                shared.gate_up_proj.weight,
                self.gate.weight,
                self.routed_expert_down_proj.weight,
            ),
        )
        shared.gate_up_proj.weight.data = w_front_ilv[:3072]
        self.gate.weight.data = w_front_ilv[3072:3968]
        self.routed_expert_down_proj.weight.data = w_front_ilv[3968:7552]
        shared._interleaved_gate_up = True
        w_up_eff = refill_derived(
            self,
            "_mono_w_up_eff",
            make_folded_up_weight(up_w, self.routed_expert_norm.weight),
        )
        persist_weights = (
            {
                "w13_sh": w13,
                "w13_scale_sh": w13_s,
                "w2_sh": w2,
                "w2_scale_sh": w2_s,
            }
            if all(t.is_contiguous() for t in (w13, w13_s, w2, w2_s))
            else None
        )
        peer_ctx = short_peer_ctx = None
        use_persist = False
        if (
            persist_weights is not None
            and self.gate.e_score_correction_bias is not None
            and self.gate.e_score_correction_bias.is_cuda
            and self.gate.e_score_correction_bias.is_contiguous()
            and self.gate.e_score_correction_bias.dtype == torch.float32
        ):
            from vllm.distributed import get_tp_group
            from vllm.models.kimi_k3.amd.ops.latent_moe_persist_gfx1250 import (
                get_stageb_peer_context,
            )
            from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
                tp_agree,
            )

            tp = get_tp_group()
            check_ranks_agree(tp.cpu_group)
            if tp_agree(True, tp.cpu_group):
                try:
                    peer_ctx = get_stageb_peer_context(
                        w_front_ilv.device,
                        group=tp.cpu_group,
                        rank=tp.rank_in_group,
                        tp_ranks=tp.world_size,
                    )
                    if SHORT_A4W4:
                        short_peer_ctx = short_module().get_stageb_peer_context(
                            w_front_ilv.device,
                            group=tp.cpu_group,
                            rank=tp.rank_in_group,
                            tp_ranks=tp.world_size,
                        )
                    use_persist = True
                except RuntimeError as err:
                    init_logger(__name__).warning_once(
                        "Stage B peer context init failed (%s); falling back to Gluon MoE",
                        err,
                    )
        runner._mono_state = {
            "w_front_ilv": w_front_ilv,
            "b_gate": self.gate.e_score_correction_bias,
            "w_sdown": shared.down_proj.weight,
            "gluon_weights": gluon_weights,
            "persist_weights": persist_weights,
            "w_lnorm": self.routed_expert_norm.weight,
            "w_up": up_w,
            "w_up_eff": w_up_eff,
            "norm_eps": float(self.routed_expert_norm.variance_epsilon),
            "routed_scaling_factor": float(self.routed_scaling_factor),
            "use_persist": use_persist,
            "shard_front": False,
            "peer_ctx": peer_ctx,
            "short_peer_ctx": short_peer_ctx,
            "persist_act_mode": "a8w4",
        }
        self._stageb_ready = bool(use_persist and peer_ctx is not None)
        self._mono_max_tokens = kcfg.rocm_latent_moe_monokernel_max_tokens
        if kcfg.rocm_moe_front_gemm:
            self._front_gemm_weight = w_front_ilv
            self._enable_front_gemm()
        if use_persist and self._mono_max_tokens > 0:
            from vllm.models.kimi_k3.amd.ops.latent_moe_persist_gfx1250 import (
                _m_bucket,
                prewarm_persist_moe_kernels,
            )

            max_b = _m_bucket(min(_STAGEB_K2_MAX_ROWS, self._mono_max_tokens))
            buckets = tuple(b for b in (16, 32, 48) if b <= max_b)
            tp_r = peer_ctx.tp_ranks if peer_ctx is not None else 1
            sf = bool(runner._mono_state.get("shard_front", False))
            act_m = runner._mono_state.get("persist_act_mode", "a8w4")
            if self._stageb_ready:
                if SHORT_A4W4:
                    prewarm_short_kernels(w_front_ilv.device, tp_r)
                # Prewarm both final_attn_res=True (normal layers) and
                # final_attn_res=False (aux_hidden_state_layers / non-last PP
                # rank) across all M-buckets so live inference / small prefill
                # chunks never trigger mid-run FlyDSL JIT compilation.
                prewarm_persist_moe_kernels(
                    device=w_front_ilv.device,
                    act_mode=act_m,
                    buckets=buckets,
                    tp_ranks=tp_r,
                    shard_front=sf,
                    k2_entry=True,
                    final_attn_res=True,
                )
                prewarm_persist_moe_kernels(
                    device=w_front_ilv.device,
                    act_mode=act_m,
                    buckets=buckets,
                    tp_ranks=tp_r,
                    shard_front=sf,
                    k2_entry=True,
                    final_attn_res=False,
                )
            prewarm_persist_moe_kernels(
                device=w_front_ilv.device,
                act_mode=act_m,
                buckets=buckets,
                tp_ranks=tp_r,
                shard_front=sf,
                k2_entry=False,
                final_attn_res=False,
            )
        init_logger(__name__).info_once(
            "Kimi-K3.1 latent MoE %s monokernel enabled on gfx1250 (max_m=%d)",
            "Stage B persistent FlyDSL TP4" if self._stageb_ready else "Gluon TDM",
            self._mono_max_tokens,
        )

    def process_weights_after_loading(self) -> None:
        self._maybe_init_monokernel()
        if self._mono_max_tokens > 0:
            return
        from vllm.platforms.rocm import on_gfx950, on_gfx1250

        runner, shared = self.experts, self.shared_experts
        # gfx1250: merged GEMM on aiter Gluon (hipBLASLt fp32-out takes ~340 us)
        kcfg = get_current_vllm_config().kernel_config
        front_gemm = on_gfx1250() and kcfg.rocm_moe_front_gemm
        gluon = on_gfx1250() and kcfg.rocm_merged_moe_front and not front_gemm
        if (
            not (on_gfx950() or gluon or front_gemm)
            or not rocm_aiter_ops.is_enabled()
            or envs.VLLM_BATCH_INVARIANT
            or not isinstance(runner, ROCmLatentMoERunner)
            or shared is None
            or not isinstance(shared.act_fn, SituAndMul)
            or shared.act_fn.linear_beta is None
            or runner.moe_config.is_lora_enabled
            or runner.moe_config.is_sequence_parallel
            or runner.moe_config.dp_size > 1
            or runner.moe_config.pcp_size > 1
            or runner.moe_config.ep_size > 1
            or not runner._tail_shardable
            or runner._fused_output_is_reduced
            or runner._quant_method.has_unpadded_output
        ):
            return
        assert self.routed_expert_down_proj is not None
        layers = (shared.gate_up_proj, self.gate, self.routed_expert_down_proj)
        # shared gate_up shard: 1536 rows at TP8 (gfx950), 3072 at TP4 (gfx1250)
        if [tuple(layer.weight.shape) for layer in layers] != [
            (3072 if gluon or front_gemm else 1536, 7168),
            (896, 7168),
            (3584, 7168),
        ] or not all(
            isinstance(layer.quant_method, UnquantizedLinearMethod)
            and layer.weight.dtype == torch.bfloat16
            for layer in layers
        ):
            return
        if front_gemm:
            from vllm.models.kimi_k3.amd.ops.latent_moe_mono_gfx1250 import (
                make_interleaved_front_weight,
            )

            merged = refill_derived(
                self,
                "_front_gemm_weight",
                make_interleaved_front_weight(*(layer.weight for layer in layers)),
            )
            shared._interleaved_gate_up = True
        else:
            merged = refill_derived(
                self,
                "merged_front_weight",
                torch.cat([layer.weight for layer in layers]),
            )
        start = 0
        for layer in layers:
            end = start + layer.weight.shape[0]
            layer.weight.data = merged[start:end]
            start = end
        if front_gemm:
            self._enable_front_gemm()
            return
        runner.merged_front_core = self._merged_front_core
        self._merged_front_gluon = gluon
        if gluon:
            init_logger(__name__).info_once(
                "Kimi-K3 merged MoE front: Gluon gemm_a16w16 (gfx1250), <=16 tokens"
            )

    def _merged_front_core(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        runner = cast(ROCmLatentMoERunner, self.experts)
        num_tokens = hidden_states.shape[0]
        # Above 4096 tokens the GEMMs are compute-bound and the merged GEMM's fp32
        # output round trip makes it slower. When shared experts run on the aux
        # stream, their gate_up already overlaps the router and latent GEMMs.
        # gfx1250 (Gluon): merged wins at decode sizes even with the aux stream.
        if (
            (num_tokens > 16)
            if self._merged_front_gluon
            else (
                num_tokens > 4096
                or (
                    not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
                    and num_tokens <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
                )
            )
        ):
            router_logits, _ = self.gate(hidden_states)
            routed_input, shared_input = runner.apply_routed_input_transform(
                hidden_states
            )
        else:
            from aiter.ops.triton.moe.moe_situ_epilogue import moe_situ_epilogue

            shared = self.shared_experts
            assert shared is not None and self.merged_front_weight is not None
            act = cast(SituAndMul, shared.act_fn)
            if self._merged_front_gluon:
                from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

                merged = gemm_a16w16(
                    hidden_states, self.merged_front_weight, dtype=torch.float32
                )
            else:
                merged = torch.mm(
                    hidden_states, self.merged_front_weight.t(), out_dtype=torch.float32
                )
            shared_input, router_logits, routed_input = moe_situ_epilogue(
                merged,
                shared_intermediate_size=shared.gate_up_proj.weight.shape[0] // 2,
                num_experts=self.gate.weight.shape[0],
                routed_latent_size=self.moe_hidden_size,
                situ_beta=act.beta,
                situ_linear_beta=act.linear_beta,
            )
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            runner._forward_impl(routed_input, router_logits, shared_input),
        )

    def _enable_front_gemm(self) -> None:
        kcfg = get_current_vllm_config().kernel_config
        runner = cast(ROCmLatentMoERunner, self.experts)
        runner.merged_front_core = self._front_gemm_core
        self._front_gemm_max_tokens = kcfg.rocm_moe_front_gemm_max_tokens
        init_logger(__name__).info_once(
            "Kimi-K3.1 MoE front: one AITER GEMM launch for steps of %d to %d tokens",
            self._mono_max_tokens + 1,
            self._front_gemm_max_tokens,
        )

    def _front_gemm_core(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """gate_up with its activation, router and latent projection in one GEMM."""
        from aiter.ops.flydsl.moe_front_gemm import moe_front_gemm

        runner = cast(ROCmLatentMoERunner, self.experts)
        shared = self.shared_experts
        assert shared is not None and self._front_gemm_weight is not None
        act = cast(SituAndMul, shared.act_fn)
        num_tokens = hidden_states.shape[0]
        shared_input = hidden_states.new_empty(
            num_tokens, shared.gate_up_proj.weight.shape[0] // 2
        )
        router_logits = hidden_states.new_empty(
            num_tokens, self.gate.weight.shape[0], dtype=torch.float32
        )
        routed_input = hidden_states.new_empty(num_tokens, self.moe_hidden_size)
        if not moe_front_gemm(
            hidden_states,
            self._front_gemm_weight,
            shared_input,
            router_logits,
            routed_input,
            beta=act.beta,
            linear_beta=act.linear_beta,
        ):  # nothing was launched: no tile for this step or an unfit tensor
            router_logits, _ = self.gate(hidden_states)
            routed_input, shared_input = runner.apply_routed_input_transform(
                hidden_states
            )
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            runner._forward_impl(routed_input, router_logits, shared_input),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        if (
            self._mono_max_tokens > 0
            and 1 <= hidden_states.shape[0] <= self._mono_max_tokens
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
        ):
            runner = cast(ROCmLatentMoERunner, self.experts)
            final_hidden_states = runner.forward_monokernel(hidden_states)
            return final_hidden_states.view(num_tokens, hidden_size)
        if (
            self.merged_front_weight is not None
            or num_tokens <= self._front_gemm_max_tokens
        ):
            runner = cast(ROCmLatentMoERunner, self.experts)
            final_hidden_states = runner.forward_merged_front(hidden_states)
            return final_hidden_states.view(num_tokens, hidden_size)
        router_logits, _ = self.gate(hidden_states)
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=router_logits
        )
        return final_hidden_states.view(num_tokens, hidden_size)


class KimiMLAAttention(nn.Module):
    """Main reference: DeepseekV2 vllm Implementation."""

    def __init__(
        self,
        config: KimiLinearConfig,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        use_nope: bool = False,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        **kwargs,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.num_heads = num_heads
        tp_size = get_tensor_model_parallel_world_size()
        self.num_local_heads = num_heads // tp_size
        self.scaling = self.qk_head_dim**-0.5
        self.use_nope = use_nope
        assert self.use_nope is True
        assert num_heads % tp_size == 0
        self.use_output_gate = config.mla_use_output_gate
        if self.q_lora_rank is not None and self.use_output_gate:
            self.fused_qkv_a_proj = KimiK3MergedQKVGateLinear(
                hidden_size=self.hidden_size,
                q_lora_rank=self.q_lora_rank,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                total_num_heads=num_heads,
                v_head_dim=self.v_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
            )
        elif self.q_lora_rank is not None:
            self.fused_qkv_a_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
                disable_tp=True,
            )
        else:
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                self.hidden_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.kv_a_proj_with_mqa",
            )
        if self.q_lora_rank is not None:
            self.q_a_layernorm = RMSNorm(
                self.q_lora_rank,
                eps=config.rms_norm_eps,
            )
            self.q_b_proj = ColumnParallelLinear(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_b_proj",
            )
        else:
            self.q_proj = ColumnParallelLinear(
                self.hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
        self.kv_a_layernorm = RMSNorm(
            self.kv_lora_rank,
            eps=config.rms_norm_eps,
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        if self.use_output_gate and self.q_lora_rank is None:
            projection_size = self.num_heads * self.v_head_dim
            self.g_proj = ColumnParallelLinear(
                self.hidden_size,
                projection_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )

        # TODO: Remove this mypy workaround once the K3 PR is fully merged.
        mla_modules = MLAModules(  # type: ignore[call-arg]
            kv_a_layernorm=self.kv_a_layernorm,
            kv_b_proj=self.kv_b_proj,
            rotary_emb=None,
            o_proj=self.o_proj,
            fused_qkv_a_proj=self.fused_qkv_a_proj
            if self.q_lora_rank is not None
            else None,
            kv_a_proj_with_mqa=self.kv_a_proj_with_mqa
            if self.q_lora_rank is None
            else None,
            q_a_layernorm=self.q_a_layernorm if self.q_lora_rank is not None else None,
            q_b_proj=self.q_b_proj if self.q_lora_rank is not None else None,
            q_proj=self.q_proj if self.q_lora_rank is None else None,
            indexer=None,
            is_sparse=False,
            topk_indices_buffer=None,
            g_proj=getattr(self, "g_proj", None),
        )
        self.mla_attn = KimiK3MultiHeadLatentAttentionWrapper(
            self.hidden_size,
            self.num_local_heads,
            self.scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            mla_modules,
            cache_config,
            quant_config,
            prefix,
        )

    def get_input_quant_key(self) -> QuantKey | None:
        return self.mla_attn.get_input_quant_key()

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
        skip_o_proj: bool = False,
    ) -> torch.Tensor:
        return self.mla_attn(positions, hidden_states, skip_o_proj=skip_o_proj)


class KimiDecoderLayer(nn.Module):
    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])

        self.is_moe = config.is_moe
        layer_idx = self.layer_idx
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        if config.is_kda_layer(layer_idx):
            # Kimi-K3 sets use_full_rank_gate and uses the ROCm-specific K3 KDA
            # layer; Kimi-Linear keeps the shared low-rank-gate implementation.
            kda_config = config.linear_attn_config
            assert kda_config is not None
            if kda_config.get("use_full_rank_gate", False):
                self.self_attn = KimiK3DeltaAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                )
            else:
                self.self_attn = KimiLinearGatedDeltaNetAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                )
        else:
            qk_nope_head_dim = config.qk_nope_head_dim
            qk_rope_head_dim = config.qk_rope_head_dim
            v_head_dim = config.v_head_dim
            kv_lora_rank = config.kv_lora_rank
            mla_use_nope = config.mla_use_nope
            assert qk_nope_head_dim is not None
            assert qk_rope_head_dim is not None
            assert v_head_dim is not None
            assert kv_lora_rank is not None
            assert mla_use_nope, "Kimi-K3 MLA (MultiHeadLatentAttention) is NoPE-only"
            if config.is_dsa_layer(layer_idx):
                self.self_attn = KimiK3DSAAttention(
                    config=config,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    topk_indices_buffer=topk_indices_buffer,
                )
            else:
                self.self_attn = KimiMLAAttention(
                    layer_idx=layer_idx,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    quant_config=quant_config,
                    cache_config=cache_config,
                    model_config=model_config,
                    prefix=f"{prefix}.self_attn",
                    config=config,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    use_nope=mla_use_nope,
                )

        if (
            self.is_moe
            and config.num_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        ):
            self.block_sparse_moe = KimiMoE(
                config=config,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                layer_idx=layer_idx,
            )
            self.mlp = self.block_sparse_moe
        else:
            self.mlp = KimiMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        attn_res_block_size = config.attn_res_block_size
        self.use_attn_residuals = attn_res_block_size is not None
        if attn_res_block_size is not None:
            self.attn_res_block_size = attn_res_block_size
            self.is_block_write_layer = layer_idx % self.attn_res_block_size == 0
            self.block_write_idx = layer_idx // self.attn_res_block_size
            self.prev_valid_blocks = cdiv(layer_idx, self.attn_res_block_size)
            self.self_attention_res_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.mlp_res_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.self_attention_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.self_attention_res_proj",
            )
            self.mlp_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.mlp_res_proj",
            )

        from vllm.platforms.rocm import on_gfx1250

        # gfx1250: o_proj and routed-MoE all-reduces fused into the next AttnRes
        self.fused_ar_attn_res = (
            self.use_attn_residuals
            and vllm_config.kernel_config.rocm_fused_ar_attn_res
            and on_gfx1250()
            and get_tensor_model_parallel_world_size() > 1
            and not envs.VLLM_BATCH_INVARIANT
            and isinstance(
                self.self_attn,
                (KimiK3DeltaAttention, KimiK3DSAAttention, KimiMLAAttention),
            )
        )
        if self.fused_ar_attn_res:
            self.self_attn.o_proj.reduce_results = False
        moe_config = (
            self.mlp.experts.moe_config if isinstance(self.mlp, KimiMoE) else None
        )
        # True when mlp returns this rank's partial sum (the next AttnRes reduces)
        self.mlp_output_is_partial = (
            self.fused_ar_attn_res
            and moe_config is not None
            and moe_config.dp_size == moe_config.ep_size == moe_config.pcp_size == 1
            and not moe_config.is_sequence_parallel
        )
        if self.mlp_output_is_partial:
            assert moe_config is not None
            moe_config.skip_final_all_reduce = True
        self._stageb_k2_max_m = _STAGEB_K2_MAX_ROWS
        self._last_stageb_k2_ran = False
        self._last_next_core: torch.Tensor | None = None

    def _stageb_k2_ready(self) -> bool:
        if (
            not self.fused_ar_attn_res
            or not isinstance(self.mlp, KimiMoE)
            or not getattr(self.mlp, "_stageb_ready", False)
            or self.mlp._mono_max_tokens <= 0
        ):
            return False
        o_proj = getattr(self.self_attn, "o_proj", None)
        return (
            o_proj is not None
            and o_proj.bias is None
            and isinstance(o_proj.quant_method, UnquantizedLinearMethod)
            and o_proj.weight.dtype == torch.bfloat16
            and o_proj.weight.is_contiguous()
            and tuple(o_proj.weight.shape) == (7168, 3072)
            and self.mlp_res_norm.weight.dtype == torch.bfloat16
            and self.mlp_res_proj.weight.dtype == torch.bfloat16
            and self.post_attention_layernorm.weight.dtype == torch.bfloat16
        )

    def _run_self_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
        skip_o_proj: bool = False,
    ) -> torch.Tensor:
        if skip_o_proj:
            return self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
                skip_o_proj=True,
            )
        return self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        prefix_delta: torch.Tensor | None = None,
        delta_is_partial: bool = False,
        **kwargs,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        if self.use_attn_residuals:
            assert residual is not None
            return self.forward_attn_residual(
                positions, hidden_states, residual, prefix_delta, delta_is_partial
            )

        assert prefix_delta is None
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self._run_self_attn(positions, hidden_states)

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

    def forward_attn_residual(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        prefix_delta: torch.Tensor | None,
        delta_is_partial: bool = False,
        *,
        attn_in_precomputed: torch.Tensor | None = None,
        next_attn_res: tuple | None = None,
        core_precomputed: torch.Tensor | None = None,
        next_kda: dict | None = None,
        next_dsa=None,
        schedule: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prefix_sum = hidden_states
        attention_quant_key = (
            self.self_attn.get_input_quant_key()
            if isinstance(self.self_attn, (KimiK3DeltaAttention, KimiMLAAttention))
            else None
        )
        block_write_idx = self.block_write_idx if self.is_block_write_layer else -1
        if attn_in_precomputed is not None:
            # Previous layer's Stage B K2 Stage 6 already ran Final AR + Attention AttnRes!
            hidden_states = attn_in_precomputed
        elif delta_is_partial:
            # the previous layer's MoE output: its TP all-reduce fused in here
            assert prefix_delta is not None
            hidden_states, _ = _all_reduce_attn_res(
                prefix_delta,
                prefix_sum,
                block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.prev_valid_blocks,
                output_norm=self.input_layernorm,
                block_write_idx=block_write_idx,
                quant_key=attention_quant_key,
                schedule=schedule,
                call_idx=2 * self.layer_idx,
            )
        else:
            hidden_states = _apply_attn_res(
                prefix_sum,
                block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.prev_valid_blocks,
                delta=prefix_delta,
                output_norm=self.input_layernorm,
                block_write_idx=block_write_idx,
                quant_key=attention_quant_key,
                schedule=schedule,
                call_idx=2 * self.layer_idx,
            )

        mlp_valid_blocks = self.prev_valid_blocks + (
            1 if self.is_block_write_layer else 0
        )
        m_tokens = prefix_sum.shape[0]
        use_stageb_k2 = (
            self._stageb_k2_ready()
            and 1 <= m_tokens <= min(self._stageb_k2_max_m, self.mlp._mono_max_tokens)
            and prefix_sum.is_cuda
            and prefix_sum.is_contiguous()
            and prefix_sum.dtype == torch.bfloat16
            and prefix_sum.shape[1] == 7168
            and isinstance(hidden_states, torch.Tensor)
        )
        self._last_stageb_k2_ran = False
        self._last_next_core = None
        # A precomputed core has already updated this layer's state or KV cache.
        if core_precomputed is not None and not use_stageb_k2:
            raise RuntimeError(
                "merged attention core without a Stage B launch to use it"
            )
        if use_stageb_k2:
            # K1: KDA/DSA returns core [M, 3072] (skipping standalone o_proj + AR!)
            core = (
                self._run_self_attn(positions, hidden_states, skip_o_proj=True)
                if core_precomputed is None
                else core_precomputed
            )
            if (
                core.is_cuda
                and core.dtype == torch.bfloat16
                and core.shape == (m_tokens, 3072)
            ):
                if not core.is_contiguous():
                    core = core.contiguous()
                import vllm.models.kimi_k3.amd.ops.latent_moe_mono_gfx1250  # noqa: F401

                runner = cast(ROCmLatentMoERunner, self.mlp.experts)
                if next_attn_res is not None:
                    (
                        next_norm,
                        next_proj,
                        next_out_norm,
                        next_nblk,
                        next_bwi,
                    ) = next_attn_res
                    next_nw = next_norm.weight
                    next_qk = next_proj.weight.squeeze(0).contiguous()
                    next_onw = None if next_out_norm is None else next_out_norm.weight
                    next_aeps = float(next_norm.variance_epsilon)
                    next_oeps = (
                        0.0
                        if next_out_norm is None
                        else float(next_out_norm.variance_epsilon)
                    )
                else:
                    next_nw = next_qk = next_onw = None
                    next_nblk, next_bwi, next_aeps, next_oeps = 0, -1, 1e-5, 1e-5

                k2_args = (
                    core,
                    self.self_attn.o_proj.weight,
                    prefix_sum,
                    block_residual,
                    self.mlp_res_norm.weight,
                    self.mlp_res_proj.weight.squeeze(0).contiguous(),
                    self.post_attention_layernorm.weight,
                    next_nw,
                    next_qk,
                    next_onw,
                    runner._encode_layer_name(),
                    mlp_valid_blocks,
                    bool(self.is_block_write_layer),
                    float(self.mlp_res_norm.variance_epsilon),
                    float(self.post_attention_layernorm.variance_epsilon),
                    next_nblk,
                    next_bwi,
                    next_aeps,
                    next_oeps,
                )
                if next_dsa is not None:
                    from vllm.models.kimi_k3.amd.ops.latent_moe_mono_gfx1250 import (
                        run_stageb_k2_with_dsa,
                    )

                    out_k2, self._last_next_core = run_stageb_k2_with_dsa(
                        *k2_args, dsa=next_dsa, layer_idx=self.layer_idx
                    )
                elif next_kda is None:
                    out_k2 = torch.ops.vllm.kimi_k3_stageb_k2_post(*k2_args)
                else:
                    from vllm.models.kimi_k3.amd.ops.latent_moe_mono_gfx1250 import (
                        run_stageb_k2_with_kda,
                    )

                    out_k2, self._last_next_core = run_stageb_k2_with_kda(
                        *k2_args, kda=next_kda, layer_idx=self.layer_idx
                    )
                self._last_stageb_k2_ran = True
                return prefix_sum, block_residual, out_k2
            # Rare fallback if core wasn't expected shape: run o_proj normally
            hidden_states = self.self_attn.o_proj(core)[0]
            if self.is_block_write_layer:
                prefix_sum = None
        else:
            if self.is_block_write_layer:
                prefix_sum = None
            hidden_states = self._run_self_attn(positions, hidden_states)

        mlp_quant_key = (
            self.mlp.get_input_quant_key() if isinstance(self.mlp, KimiMLP) else None
        )
        if self.fused_ar_attn_res:
            # o_proj left its output unreduced: the all-reduce is fused in here
            hidden_states, prefix_sum = _all_reduce_attn_res(
                hidden_states,
                prefix_sum,
                block_residual,
                self.mlp_res_proj,
                self.mlp_res_norm,
                mlp_valid_blocks,
                output_norm=self.post_attention_layernorm,
                quant_key=mlp_quant_key,
                schedule=schedule,
                call_idx=2 * self.layer_idx + 1,
            )
            hidden_states = self.mlp(hidden_states)
            return prefix_sum, block_residual, hidden_states

        if prefix_sum is None:
            prefix_sum = hidden_states
            prefix_delta = None
        else:
            prefix_delta = hidden_states

        hidden_states = _apply_attn_res(
            prefix_sum,
            block_residual,
            self.mlp_res_proj,
            self.mlp_res_norm,
            mlp_valid_blocks,
            delta=prefix_delta,
            output_norm=self.post_attention_layernorm,
            quant_key=mlp_quant_key,
            schedule=schedule,
            call_idx=2 * self.layer_idx + 1,
        )

        hidden_states = self.mlp(hidden_states)
        return prefix_sum, block_residual, hidden_states


class KimiLinearModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        self.config = config

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Single model-level top-k buffer shared by all DSA layers; required
        # by KimiK3DSAAttention.
        self.topk_indices_buffer: torch.Tensor | None = None
        if config.dsa_config is not None and any(
            config.is_dsa_layer(layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ):
            topk_buffer_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.topk_indices_buffer = torch.empty(
                (
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.dsa_config.index_topk,
                ),
                dtype=torch.int32,
                device=topk_buffer_device,
            )

        def get_layer(prefix: str):
            return KimiDecoderLayer(
                config,
                vllm_config,
                prefix,
                topk_indices_buffer=self.topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )

        if config.dsa_config is not None:
            # A DSA layer silently built as dense MLA would be invisible in
            # outputs; check the wiring matches dsa_config.
            n_dsa_built = sum(
                isinstance(layer.self_attn, KimiK3DSAAttention)
                for layer in self.layers[self.start_layer : self.end_layer]
            )
            n_dsa_expected = sum(
                config.is_dsa_layer(layer_idx)
                for layer_idx in range(self.start_layer, self.end_layer)
            )
            assert n_dsa_built == n_dsa_expected, (
                f"DSA wiring broken: built {n_dsa_built} DSA attention layers "
                f"but dsa_config expects {n_dsa_expected}."
            )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = RMSNorm(
                    config.hidden_size, eps=config.rms_norm_eps
                )
                self.output_attn_res_proj = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.output_attn_res_proj",
                )
        else:
            self.norm = PPMissingLayer()
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = PPMissingLayer()
                self.output_attn_res_proj = PPMissingLayer()

        world_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % world_size == 0, (
            "num_attention_heads must be divisible by world_size"
        )
        self.max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )

        self._k3_sp_prefill = None
        extra = vllm_config.additional_config
        if isinstance(extra, dict) and extra.get("k3_sp_prefill") is True:
            from vllm.models.kimi_k3.amd.sequence_parallel import SPPrefill

            self._k3_sp_prefill = SPPrefill(vllm_config)

        self._attn_res_schedule = None
        if vllm_config.kernel_config.rocm_attn_res_schedule:
            from vllm.models.kimi_k3.amd.ops.attn_res_schedule import AttnResSchedule

            self._attn_res_schedule = AttnResSchedule(vllm_config)

    def _new_block_residual(
        self, hidden_states: torch.Tensor, num_blocks: int
    ) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        if not is_workspace_manager_initialized():
            return hidden_states.new_empty(num_tokens, num_blocks, hidden_size)
        assert num_tokens <= self.max_num_batched_tokens
        return self._block_bank(num_blocks, hidden_size, hidden_states.dtype)[
            :num_tokens
        ]

    def _block_bank(
        self, num_blocks: int, hidden_size: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """The blocks of all rows, then (MERGE_AUX) spare rows for captured sums."""
        rows = self.max_num_batched_tokens
        if MERGE_AUX:
            groups = cdiv(len(self.aux_hidden_state_layers), num_blocks)
            rows += groups * _STAGEB_K2_MAX_ROWS
        return current_workspace_manager().get_persistent(
            "kimi_k3_attn_res_block_residual", (rows, num_blocks, hidden_size), dtype
        )

    def _aux_slots(
        self, block_residual: torch.Tensor
    ) -> dict[int, tuple[int, torch.Tensor]] | None:
        """Per captured layer: the block index (counted from the first block of the
        first row) and the rows where a MoE launch can store the captured sum. None
        if this forward cannot use them."""
        num_tokens, num_blocks, hidden_size = block_residual.shape
        if (
            not MERGE_AUX
            or not self.aux_hidden_state_layers
            or num_tokens > _STAGEB_K2_MAX_ROWS
            or get_pp_group().world_size != 1
            or not is_workspace_manager_initialized()
        ):
            return None
        bank = self._block_bank(num_blocks, hidden_size, block_residual.dtype)
        if bank.data_ptr() != block_residual.data_ptr():
            return None
        slots = {}
        for i, layer_idx in enumerate(sorted(self.aux_hidden_state_layers)):
            row = self.max_num_batched_tokens + i // num_blocks * _STAGEB_K2_MAX_ROWS
            col = i % num_blocks
            slots[layer_idx] = row * num_blocks + col, bank[row : row + num_tokens, col]
        return slots

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        residual_shape: tuple[int, ...] = (batch_size, self.config.hidden_size)
        if self.config.attn_res_block_size is not None:
            residual_shape = (
                batch_size,
                cdiv(self.start_layer, self.config.attn_res_block_size),
                self.config.hidden_size,
            )
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.config.hidden_size), dtype=dtype, device=device
                ),
                "residual": torch.zeros(residual_shape, dtype=dtype, device=device),
            }
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _maybe_add_hidden_state(
        self,
        aux_hidden_states: list[torch.Tensor],
        layer_idx: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        if self.config.attn_res_block_size is not None:
            # attn-res `residual` is a block-state bank, not an additive
            # residual; None makes the mixin capture the prefix sum directly.
            residual = None
            if AUX_WITHOUT_COPY and layer_idx > self.start_layer:
                # Behind a layer every caller passes a sum or a gather made for this
                # call, so there is no other holder that could write into it. The
                # input of the first layer is still copied.
                if (
                    layer_idx >= self._aux_first_local_layer
                    and layer_idx in self.aux_hidden_state_layers
                ):
                    aux_hidden_states.append(hidden_states)
                return aux_hidden_states
        return super()._maybe_add_hidden_state(
            aux_hidden_states, layer_idx, hidden_states, residual
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        step=None,  # specialized_decode's plan
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        schedule = None
        if self._attn_res_schedule is not None:
            # Ahead of the sequence-parallel branch: the first step allocates.
            schedule = self._attn_res_schedule.start(self, hidden_states, step)

        sp = self._k3_sp_prefill
        if sp is not None and sp.eligible(
            hidden_states, positions, intermediate_tensors, step
        ):
            return sp.forward(self, hidden_states, positions)

        aux_hidden_states = self._maybe_add_hidden_state(
            [], self.start_layer, hidden_states, residual
        )

        if self.config.attn_res_block_size is None:
            for layer_idx, layer in enumerate(
                self.layers[self.start_layer : self.end_layer],
                start=self.start_layer,
            ):
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                )
                self._maybe_add_hidden_state(
                    aux_hidden_states, layer_idx + 1, hidden_states, residual
                )

            if not get_pp_group().is_last_rank:
                return IntermediateTensors(
                    {"hidden_states": hidden_states, "residual": residual}
                )

            # NOTE: the final norm is applied in compute_logits instead of here.
            if residual is not None:
                hidden_states = hidden_states + residual
            if aux_hidden_states:
                return hidden_states, aux_hidden_states
            return hidden_states

        attn_res_block_num = cdiv(self.end_layer, self.config.attn_res_block_size)
        block_residual = self._new_block_residual(hidden_states, attn_res_block_num)
        if residual is not None:
            block_residual[:, : residual.size(1), :].copy_(residual)
        residual = block_residual
        aux_slots = self._aux_slots(block_residual)
        prefix_delta = None
        # prefix_delta is the last MoE's unreduced partial (rocm_fused_ar_attn_res)
        delta_is_partial = False
        # When Stage B K2 fuses Final AR + Next-Layer Attention AttnRes, this holds
        # the already-normalized attention input for the next layer (or final output).
        attn_in_precomputed: torch.Tensor | None = None
        # A merged KDA or DSA also provides the core for the next layer.
        core_precomputed: torch.Tensor | None = None

        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            kernel = step.layer(layer_idx) if step is not None else None
            if kernel is not None:
                hidden_states, residual, prefix_delta = kernel(
                    positions, hidden_states, residual, prefix_delta
                )
                delta_is_partial = False
                attn_in_precomputed = None
                assert core_precomputed is None
            else:
                m_tok = hidden_states.shape[0]
                stageb_active = (
                    layer._stageb_k2_ready()
                    and 1
                    <= m_tok
                    <= min(layer._stageb_k2_max_m, layer.mlp._mono_max_tokens)
                    and hidden_states.is_cuda
                    and hidden_states.is_contiguous()
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.shape[1] == 7168
                )
                next_attn_res = None
                next_kda = None
                next_dsa = None
                captured = (layer_idx + 1) in self.aux_hidden_state_layers
                sum_idx = -1
                if captured and aux_slots is not None:
                    sum_idx = aux_slots[layer_idx + 1][0]
                if stageb_active and (not captured or sum_idx >= 0):
                    if layer_idx + 1 < self.end_layer:
                        nxt = self.layers[layer_idx + 1]
                        nxt_qkey = (
                            nxt.self_attn.get_input_quant_key()
                            if isinstance(
                                nxt.self_attn, (KimiK3DeltaAttention, KimiMLAAttention)
                            )
                            else None
                        )
                        if (
                            nxt.use_attn_residuals
                            and nxt_qkey is None
                            and nxt.self_attention_res_norm.weight.dtype
                            == torch.bfloat16
                            and nxt.self_attention_res_proj.weight.dtype
                            == torch.bfloat16
                            and nxt.input_layernorm.weight.dtype == torch.bfloat16
                        ):
                            next_attn_res = (
                                nxt.self_attention_res_norm,
                                nxt.self_attention_res_proj,
                                nxt.input_layernorm,
                                nxt.prev_valid_blocks,
                                nxt.block_write_idx
                                if nxt.is_block_write_layer
                                else sum_idx,
                            )
                            if (
                                (MERGE_KDA or MERGE_DSA)
                                and m_tok <= SHORT_MAX_ROWS
                                and nxt._stageb_k2_ready()
                                and m_tok
                                <= min(nxt._stageb_k2_max_m, nxt.mlp._mono_max_tokens)
                                and (step is None or step.layer(layer_idx + 1) is None)
                            ):
                                if MERGE_KDA and isinstance(
                                    nxt.self_attn, KimiK3DeltaAttention
                                ):
                                    next_kda = nxt.self_attn.merged_decode_inputs(m_tok)
                                elif MERGE_DSA and isinstance(
                                    nxt.self_attn, KimiK3DSAAttention
                                ):
                                    next_dsa = nxt.self_attn.mla_attn._dsa_mono
                    elif get_pp_group().is_last_rank:
                        next_attn_res = (
                            self.output_attn_res_norm,
                            self.output_attn_res_proj,
                            None,
                            attn_res_block_num,
                            sum_idx,
                        )

                hidden_states, residual, prefix_delta = layer.forward_attn_residual(
                    positions,
                    hidden_states,
                    residual,
                    prefix_delta,
                    delta_is_partial,
                    attn_in_precomputed=attn_in_precomputed,
                    next_attn_res=next_attn_res,
                    core_precomputed=core_precomputed,
                    next_kda=next_kda,
                    next_dsa=next_dsa,
                    schedule=schedule,
                )
                core_precomputed = layer._last_next_core
                if stageb_active and layer._last_stageb_k2_ran:
                    if next_attn_res is not None:
                        attn_in_precomputed = prefix_delta
                        prefix_delta = None
                    else:
                        attn_in_precomputed = None
                    delta_is_partial = False
                else:
                    attn_in_precomputed = None
                    delta_is_partial = layer.mlp_output_is_partial
            if (
                attn_in_precomputed is not None
                and (layer_idx + 1) in self.aux_hidden_state_layers
            ):
                # The launch stored the sum: as the block that the next layer starts,
                # or in the spare rows. Nothing writes there before the next forward.
                assert aux_slots is not None
                value = aux_slots[layer_idx + 1][1]
                if layer_idx + 1 < self.end_layer:
                    nxt = self.layers[layer_idx + 1]
                    if nxt.is_block_write_layer:
                        value = residual[:, nxt.block_write_idx]
                value.outlives_forward = True  # type: ignore[attr-defined]
                aux_hidden_states.append(value)
            elif (layer_idx + 1) in self.aux_hidden_state_layers:
                if delta_is_partial:
                    prefix_delta = tensor_model_parallel_all_reduce(prefix_delta)
                    delta_is_partial = False
                self._maybe_add_hidden_state(
                    aux_hidden_states,
                    layer_idx + 1,
                    hidden_states + prefix_delta,
                    residual,
                )

        if not get_pp_group().is_last_rank:
            if delta_is_partial:
                prefix_delta = tensor_model_parallel_all_reduce(prefix_delta)
            hidden_states = hidden_states + prefix_delta
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        if attn_in_precomputed is not None:
            # Final layer's Stage B K2 Stage 6 already ran Final AR + output_attn_res!
            hidden_states = attn_in_precomputed
        elif delta_is_partial:
            hidden_states, _ = _all_reduce_attn_res(
                prefix_delta,
                hidden_states,
                residual,
                self.output_attn_res_proj,
                self.output_attn_res_norm,
                attn_res_block_num,
                schedule=schedule,
                call_idx=2 * self.end_layer,
            )
        else:
            hidden_states = _apply_attn_res(
                hidden_states,
                residual,
                self.output_attn_res_proj,
                self.output_attn_res_norm,
                attn_res_block_num,
                delta=prefix_delta,
                schedule=schedule,
                call_idx=2 * self.end_layer,
            )
        # NOTE: the final norm is applied in compute_logits instead of here.
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(
        self,
        weights: Iterable[
            tuple[str, torch.Tensor] | tuple[str, torch.Tensor, dict[str, Any]]
        ],
    ) -> set[str]:
        kda_config = self.config.linear_attn_config
        use_full_rank_gate = bool(
            kda_config and kda_config.get("use_full_rank_gate", False)
        )
        beta_shard_id = 5 if use_full_rank_gate else 3
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".in_proj_qkvgfab", ".q_proj", 0),
            (".in_proj_qkvgfab", ".k_proj", 1),
            (".in_proj_qkvgfab", ".v_proj", 2),
            (".in_proj_qkvgfab", ".b_proj", beta_shard_id),
            (".in_proj_qkvgfab", ".f_a_proj", 4),
            (".conv1d", ".q_conv1d", 0),
            (".conv1d", ".k_conv1d", 1),
            (".conv1d", ".v_conv1d", 2),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        if use_full_rank_gate:
            stacked_params_mapping.append((".in_proj_qkvgfab", ".g_proj", 3))
        if getattr(self.config, "q_lora_rank", None) is not None:
            stacked_params_mapping += [
                (".fused_qkv_a_proj", ".q_a_proj", 0),
                (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
            ]
            if self.config.mla_use_output_gate:
                stacked_params_mapping.append((".fused_qkv_a_proj", ".g_proj", 2))
        if self.config.dsa_config is not None:
            stacked_params_mapping += [
                (".dsa_indexer.wkv_index", ".indexer.wk", 0),
                (".dsa_indexer.wkv_index", ".indexer.weights_proj", 1),
            ]
        if self.config.is_moe:
            # Params for weights, fp8 weight scales, fp8 activation scales
            # (param_name, weight_name, expert_id, shard_id)
            expert_params_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=self.config.num_experts,
            )
        else:
            expert_params_mapping = []
        params_dict = dict(self.named_parameters())
        # Under the MXFP4 quant interface the routed experts register unpacked
        # params (``w13_weight``), while the compressed-tensors checkpoint names
        # them ``.weight_packed``. Rebind so the expert mapping resolves; scales
        # already share the ``.weight_scale`` suffix.
        experts_unpacked = not any(n.endswith("w13_weight_packed") for n in params_dict)
        loaded_params: set[str] = set()
        for args in weights:
            name, loaded_weight = args[0], args[1]
            kwargs: dict[str, Any] = args[2] if len(args) > 2 else {}
            if "rotary_emb.inv_freq" in name:
                continue
            if experts_unpacked and name.endswith(".weight_packed"):
                name = name.replace(".weight_packed", ".weight")

            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # DSA keeps its output gate separate from the fused Q/KV.
                if weight_name == ".g_proj" and name in params_dict:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                # Packed projections are only present on compatible layers.
                if name_mapped not in params_dict:
                    continue
                name = name_mapped
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for (
                    expert_param_name,
                    expert_weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_mapping:
                    if expert_weight_name not in name:
                        continue
                    name = name.replace(expert_weight_name, expert_param_name)
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        expert_id=expert_id,
                        shard_id=expert_shard_id,
                    )
                    break
                else:
                    if self.config.dsa_config is not None:
                        for param_name, weight_name in _DSA_RENAME_PARAMS_MAPPING:
                            if weight_name in name:
                                name = name.replace(weight_name, param_name)
                                break
                    # The bf16 indexer projections (wk/wv) cannot take an fp8
                    # checkpoint weight: default_weight_loader would cast it
                    # and silently drop the companion weight_scale_inv. (Only
                    # wq_index is fp8-capable, via quant_config.)
                    if name.endswith(
                        (".dsa_indexer.wk_index.weight", ".dsa_indexer.wv_index.weight")
                    ) and loaded_weight.dtype in (
                        torch.float8_e4m3fn,
                        torch.float8_e4m3fnuz,
                        torch.float8_e5m2,
                        torch.float8_e5m2fnuz,
                    ):
                        raise ValueError(
                            f"{name}: fp8 indexer wk/wv checkpoint weights are "
                            "not supported (bf16 projections; the scale would "
                            "be dropped). Convert the checkpoint to bf16."
                        )
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias")
                        and name not in params_dict
                        and not self.config.is_linear_attn
                    ):  # noqa: E501
                        continue
                    # Remapping the name of FP8 kv-scale.
                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped_name is None:
                        continue
                    name = remapped_name
                    if is_pp_missing_parameter(name, self):
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight, **kwargs)
            loaded_params.add(name)
        return loaded_params


class KimiLinearForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsPP,
    MixtureOfExperts,
    IsHybrid,
    SpecializedDecodeMixin,
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # raises for an unsupported deployment before any weight is allocated
        decode_config = specialized_decode_config(vllm_config)
        super().__init__()
        self.init_specialized_decode(decode_config)
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.quant_config = quant_config
        self.model = KimiLinearModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size, scale=logit_scale
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        return self.model.make_empty_intermediate_tensors(batch_size, dtype, device)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        step = self.plan_specialized_decode(positions, intermediate_tensors)
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, step, **kwargs
        )
        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.kda_state_shape(
            tp_size,
            hf_config.linear_attn_config["num_heads"],
            hf_config.linear_attn_config["head_dim"],
            conv_kernel_size=hf_config.linear_attn_config["short_conv_kernel_size"],
            num_spec=num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        # The model's final norm is applied here, not at the end of forward.
        self.after_specialized_decode_step()
        hidden_states = self.model.norm(hidden_states, None)
        pair = getattr(self, "_tp4_pair", None)
        if pair is not None:
            output = pair.logits(self, hidden_states)
            if output is not None:
                return output
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
