# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert."""

import functools
import os
from contextlib import nullcontext
from collections.abc import Iterable
from dataclasses import replace

import torch
from torch import nn

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import VllmConfig
from vllm.config.quantization import user_activation_override
from vllm.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe import rocm_moe_down_gfx1250 as row_skip
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
    AiterTritonMxfp4Mxfp8Experts,
)
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
    AiterW4A16Experts,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.moe_output import (
    UnfinalizedMoEOutput,
    route_major_moe_output,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    resolve_default_moe_activation_key,
)
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.fused_moe.rocm_moe_decode_glue import finalize_routes
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.router import (
    rocm_sigmoid_bias_flat_topk as flat_topk,
)
from vllm.model_executor.layers.fused_moe.router.rocm_sigmoid_bias_flat_topk import (
    graph_padding,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.triton_utils.launch_memo import relaunch
from vllm.utils.torch_utils import aux_stream

from ..configs import ErgoConfig
from .norm import ErgoNormScale
from .ops.boundary_gfx1250 import MAX_ROWS as ONE_HOP_MAX_ROWS
from .ops.expert_up_gfx1250 import ExpertUp
from .ops.shared_fp8_gfx1250 import SharedMxfp8, WeightBlock, quantize
from .ops.moe import (
    ROUTES,
    AkrExperts,
    AkrFusedEp,
    AkrRelu2Mlp,
    ReplicatedSharedExpert,
    ffn_packed_weights,
    pack_routes,
    rocm_aiter_relu2_mxfp4_routes,
)
from .ops.sequence_parallel import sp_reduce_scatter_fp32

logger = init_logger(__name__)

JOINT_MAX_ROWS = 448


def fused_ep_prefill_enabled(vllm_config: VllmConfig) -> bool:
    """Whether sequence-parallel MoE steps use `amd_kernels` fused EP."""
    akr = vllm_config.kernel_config.amd_kernels
    if not (akr.enabled and akr.ergo_fused_ep_prefill):
        return False
    from .model import sequence_parallel_supported

    if not sequence_parallel_supported(vllm_config):
        logger.warning(
            "Ergo ergo_fused_ep_prefill is ignored: it needs the token-sharded "
            "stream (TP > 1 with expert parallelism, VLLM_RESIDUAL_SP_MIN_TOKENS "
            "> 0, no QuickReduce quantization, DP / PP / context parallel 1)."
        )
        return False
    if vllm_config.parallel_config.enable_eplb:
        logger.warning("Ergo ergo_fused_ep_prefill is ignored: unsupported with EPLB.")
        return False
    return True


def fused_ep_shared_mxfp8_enabled(vllm_config: VllmConfig) -> bool:
    """Whether replicated prefill shared-expert weights prefer MXFP8."""
    return vllm_config.kernel_config.amd_kernels.ergo_fused_ep_shared_mxfp8


def non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Pre-quantized Ergo MXFP8 checkpoints only quantize routed experts;
    attention, dense FFN and shared-expert linears stay BF16 even though
    `config.json` omits `ignored_layers`."""
    if isinstance(quant_config, ModelOptMxFp8Config):
        return None
    return quant_config


class ErgoMLP(nn.Module):
    """Dense ReLU² FFN of the leading layers of MoE models."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down",
        )
        self.act_fn = ReLUSquaredActivation()
        self.prefill = None
        # amd_kernels route `dense_ffn`, set at load
        self.akr: AkrRelu2Mlp | None = None
        self.akr_weights = ffn_packed_weights() and ROUTES.on("dense_ffn")

    def process_weights_after_loading(self) -> None:
        if self.akr_weights:
            self.akr = AkrRelu2Mlp.prepare("dense_ffn", self.up, self.down)

    def forward(self, x: torch.Tensor, sequence_parallel: bool = False) -> torch.Tensor:
        """With `sequence_parallel`, `x` and the output hold the current rank's
        `sp_shard` rows."""
        if sequence_parallel:
            return sp_reduce_scatter_fp32(self.forward(sp_all_gather(x)))
        if self.akr is not None and self.akr.serves(x):
            # amd_kernels route `dense_ffn` (decoder relu2_mlp). The partial is
            # left unreduced when the `ergo_boundary_ffn` route reduces it.
            out = self.akr(x)
            if self.down.reduce_results:
                out = tensor_model_parallel_all_reduce(out)
            return out
        if self.prefill is not None and self.prefill.serves(x):
            out = self.act_fn(self.prefill(x, self.up.weight))
            out = self.prefill(out, self.down.weight)
            if self.down.reduce_results:
                out = tensor_model_parallel_all_reduce(out)
            return out
        up, _ = self.up(x)
        output, _ = self.down(self.act_fn(up))
        return output


class ErgoAiterMxfp4Experts(AiterMxfp4Experts):
    """AITER MXFP4 experts handing one unweighted GEMM2 row per route to the
    post-GEMM2 hook."""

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
    ):
        num_tokens, top_k = topk_ids.shape
        if not self._uses_post_gemm2_hook(num_tokens):
            return super().apply(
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
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
        assert not apply_router_weight_on_input
        if self._splits_routes(hidden_states, a1q_scale, expert_tokens_meta):
            logger.info_once("Running ReLU² MXFP4 routes as split AITER stages.")
            assert self.quant_config.w1_scale is not None
            assert self.quant_config.w2_scale is not None
            routes = rocm_aiter_relu2_mxfp4_routes(
                hidden_states,
                w1,
                w2,
                self.quant_config.w1_scale,
                self.quant_config.w2_scale,
                topk_ids,
                expert_map,
            )
        else:
            # AITER's stage 2 sums the top-k routes, so run every route as its
            # own top-1 row with weight 1.
            if (
                expert_tokens_meta is not None
                and expert_tokens_meta.expert_num_tokens is not None
            ):
                expert_tokens_meta = replace(
                    expert_tokens_meta,
                    expert_num_tokens=expert_tokens_meta.expert_num_tokens * top_k,
                )
            routes = output.new_empty(num_tokens * top_k, output.shape[-1])
            super().apply(
                routes,
                hidden_states.repeat_interleave(top_k, dim=0),
                w1,
                w2,
                torch.ones_like(topk_weights, dtype=torch.float32).view(-1, 1),
                topk_ids.reshape(-1, 1),
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                False,
            )
        unfinalized = route_major_moe_output(
            routes.view(num_tokens, top_k, -1), topk_weights, topk_ids, None
        )
        if expert_map is not None:
            # AITER takes the 0/1 expert mask, not the -1/local-slot map, so
            # mark the routes to other ranks here. AITER leaves their rows zero.
            remote = expert_map[topk_ids.clamp(min=0)] == 0
            unfinalized.expanded_idx_to_permuted_idx.masked_fill_(remote, -1)
        self._run_post_gemm2_hook(unfinalized, output)

    def _splits_routes(
        self,
        hidden_states: torch.Tensor,
        a1q_scale: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
    ) -> bool:
        """Whether `rocm_aiter_relu2_mxfp4_routes` can produce the per-route
        rows without expanding the input."""
        moe = self.moe_config
        quant_config = self.quant_config
        intermediate_is_unpadded = (
            moe.intermediate_size_per_partition
            == moe.intermediate_size_per_partition_unpadded
            if moe.intermediate_pad is None
            else moe.intermediate_pad == 0
        )
        return (
            quant_config.w1_bias is None
            and quant_config.w2_bias is None
            and a1q_scale is None
            and expert_tokens_meta is None
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[1] == moe.hidden_dim_unpadded
            and intermediate_is_unpadded
        )


@functools.cache
def prompt_sort(device: torch.device, places: int, rank: int, copies: int = 0, tally=None):
    from vllm.model_executor.layers.fused_moe import rocm_moe_sort_gfx1250 as sort

    if os.environ.get("VLLM_ERGO_PROMPT_SORT") == "0":
        logger.info_once("Ergo prompts: AITER's sort of the routes (VLLM_ERGO_PROMPT_SORT=0).")
        return None
    logger.info_once(
        "Ergo prompts: routes sorted in one launch at %d to %d rows; other sizes and "
        "VLLM_ERGO_PROMPT_SORT=0: AITER's sort.",
        *(sort.MIN_TOKENS, sort.MAX_TOKENS),
    )
    if copies:
        logger.info_once(
            "Ergo expert copies: %d dealt out in the prompts' sort from %d rows on.",
            *(copies, sort.RouteSort.DEAL_TOKENS),
        )
    return sort.RouteSort(device.index, places, rank, copies, tally)


class ErgoMoE(nn.Module, WeightReloadValidator):
    """Sigmoid-routed ReLU² experts plus a tensor-parallel shared expert.
    Each expert's output is RMS-normalized with its own scale before the
    weighted sum."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        self.hidden_size = hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size
        self.eps = config.rms_norm_eps
        parallel_config = vllm_config.parallel_config
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        enable_eplb = self.enable_eplb = parallel_config.enable_eplb
        if parallel_config.enable_elastic_ep:
            # A reconfigured experts kernel would drop the per-expert norm hook.
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts if enable_eplb else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        # The stock gfx9 experts run BF16 activations, the higher-precision
        # fallback of MXFP8 (`oracle.mxfp4`); the gfx1250 experts, the amd_kernels
        # routes and the monokernel run MXFP8.
        if user_activation_override("moe", vllm_config)[0] not in (
            None,
            kMxfp8Dynamic,
        ):
            raise NotImplementedError(
                "Ergo's ROCm experts run on BF16 or MXFP8 activations; "
                "quantization_config.moe.activation must be null or mxfp8."
            )
        is_prequant_experts = isinstance(
            vllm_config.quant_config, (Mxfp4Config, ModelOptMxFp8Config)
        )

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        self.experts: MoERunner = FusedMoEFactory(
            num_experts=num_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.ROUTER,
            activation="relu2_no_mul",
            is_sequence_parallel=self.is_sequence_parallel,
            ckpt_names=("up_proj", "down_proj", None),
            router_logits_dtype=torch.float32,
            enable_eplb=enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            # The reference runs its MXFP8 and MXFP4 experts on MXFP8
            # activations.
            qat_activation_key=kMxfp8Dynamic if is_prequant_experts else None,
            # Pre-quantized experts are stored `[E, out, in]`, others `[E, in, out]`.
            is_fused_checkpoint_transposed=not is_prequant_experts,
        )
        routed_experts = self.experts.routed_experts
        # The amd_kernels MoE routes run MXFP8 activations.
        self.mxfp8_activations = (
            resolve_default_moe_activation_key(
                routed_experts.moe_config.qat_activation_key
            )
            == kMxfp8Dynamic
        )
        quant_method = routed_experts.quant_method
        if getattr(quant_method, "experts_cls", None) is AiterMxfp4Experts:
            quant_method.experts_cls = ErgoAiterMxfp4Experts
        moe_parallel = routed_experts.moe_config.moe_parallel_config
        # Without EP the experts are TP-sharded and their rows partial: the
        # hook all-reduces them with the shared expert's before the norm.
        self.tp_experts = moe_parallel.tp_size > 1
        if self.tp_experts:
            if moe_parallel.dp_size > 1 or self.is_sequence_parallel:
                raise NotImplementedError(
                    "Ergo's TP-sharded experts need DP=1 without sequence "
                    "parallelism; enable expert parallelism instead."
                )
            routed_experts.moe_config.skip_final_all_reduce = True
        self._tp_shared: torch.Tensor | None = None
        self._routed_out: torch.Tensor | None = None
        self.joint_partials = False
        self.decode_gemms: dict | None = None
        self.shared_up = None
        self.expert_up: ExpertUp | None = None
        self.expert_front = None
        self.shared_fp8: SharedMxfp8 | None = None
        self.shared_block: WeightBlock | None = None
        self.defer_routes = False
        self._routes: tuple | None = None
        self._keep_routes = False
        self.moves = None
        self.n_local_physical_experts = routed_experts.local_num_experts
        # Logical expert of each local slot in the initial EPLB arrangement.
        physical_to_logical = EplbState.build_initial_global_physical_to_logical_map(
            num_experts, self.n_redundant_experts
        )
        expert_map = self._expert_slot_map
        local_physical = (
            range(self.n_physical_experts)
            if expert_map is None
            # Remote experts (-1) sort first, then local slots in order.
            else expert_map.argsort()[-self.n_local_physical_experts :].tolist()
        )
        local_logical = [physical_to_logical[p] for p in local_physical]
        # One row per local expert slot, on the routed experts so that EPLB
        # moves it with the expert weights.
        expert_output_norm_scale = nn.Parameter(
            torch.empty(
                self.n_local_physical_experts, hidden_size, dtype=torch.float32
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            expert_output_norm_scale,
            {
                "weight_loader": lambda param, weight: default_weight_loader(
                    param, weight[local_logical]
                )
            },
        )
        routed_experts.register_parameter(
            "expert_output_norm_scale", expert_output_norm_scale
        )
        # TP-sharded: its output is reduced before the norm, which needs
        # whole rows, together with the routes' when the experts are too.
        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=not self.tp_experts,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_act_fn = ReLUSquaredActivation()
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)
        # amd_kernels routes `moe_experts` / `moe_router` and `shared_ffn`,
        # set at load
        self.akr_experts: AkrExperts | None = None
        self.akr_shared: AkrRelu2Mlp | None = None
        self.akr_fused_ep: AkrFusedEp | None = None
        self.replicated_shared: ReplicatedSharedExpert | None = None
        self.akr_shared_weights = ffn_packed_weights() and ROUTES.on("shared_ffn")
        self.use_fused_ep_prefill = fused_ep_prefill_enabled(vllm_config) and ROUTES.on(
            "moe_fused_ep"
        )
        self.use_fused_ep_shared_mxfp8 = fused_ep_shared_mxfp8_enabled(vllm_config)
        self.overlap_shared = False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            if name.startswith(("up_proj", "down_proj")):
                # Stacked `[E, ...]` routed experts and their scales.
                experts_loaded = self.experts.load_weights([(name, weight)])
                loaded.update(f"experts.{n}" for n in experts_loaded)
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded

    def validate_weight_reload(self) -> None:
        if self.expert_up is not None and self.expert_up.copies:
            raise RuntimeError(
                "Weight reload is unsupported with expert copies (`expert_copies`): start "
                "with VLLM_ERGO_EXPERT_COPIES=0"
            )
        kernel = getattr(self.experts.routed_experts.quant_method, "moe_kernel", None)
        fused = getattr(kernel, "fused_experts", None)
        if getattr(fused, "guest_loader", None) is not None:
            raise RuntimeError(
                "Weight reload is unsupported with guest experts, which read other GPUs' weights "
                "where they lay at the start: start with VLLM_ERGO_GUEST_EXPERT=0"
            )
        # The routes' weight copies are made once, and captured graphs hold them.
        if (
            self.akr_experts is not None
            or self.akr_shared is not None
            or self.akr_fused_ep is not None
        ):
            raise RuntimeError(
                "Weight reload is unsupported with the Ergo amd_kernels MoE routes; "
                'disable them with {"amd_kernels": {"enabled": false}}'
            )

    def process_weights_after_loading(self) -> None:
        quant_method = self.experts.routed_experts.quant_method
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = None if moe_kernel is None else moe_kernel.fused_experts
        hookable = (
            ErgoAiterMxfp4Experts,
            AiterTritonMxfp4Mxfp8Experts,
            AiterW4A16Experts,
            TritonExperts,
        )
        if not isinstance(experts, hookable):
            raise NotImplementedError(
                "Ergo needs an expert backend with unweighted GEMM2 rows; got "
                f"{type(experts).__name__} from {type(quant_method).__name__}."
            )
        if isinstance(experts, ErgoAiterMxfp4Experts):
            if self.tp_experts:
                raise NotImplementedError(
                    "Ergo's AITER MXFP4 experts must use expert parallelism "
                    "when serving on multiple ranks."
                )
            if not experts.quant_config.use_mxfp4_w4a16:
                raise NotImplementedError(
                    "Ergo's AITER MXFP4 experts only run on BF16 activations."
                )
        experts.post_gemm2_hook = self._finalize_routes
        self.prepare_shared_fp8()
        self.joint_partials = self._can_join_partials(experts)
        if self.joint_partials:
            self.experts.router.skip_padding = True
            why = ExpertUp.blocker(self, experts)
            self.expert_up = ExpertUp(self, experts) if why is None else None
            if why is not None:
                logger.info_once("Ergo experts keep AITER's up projection: %s", why)
            self._prepare_tables(experts)
        self._check_near_weights(experts)
        self._prepare_amd_kernels(experts)

    def _prepare_tables(self, experts) -> None:
        from vllm.model_executor.layers.fused_moe import rocm_moe_tables_gfx1250

        from . import moves

        slots, tp = self._expert_slot_map, get_tp_group()
        if os.environ.get("VLLM_ERGO_EXPERT_TABLES") == "0" or tp.world_size != 4:
            return
        if moves.enabled():
            return
        if slots is None or slots.numel() != 256:
            return
        ids = torch.arange(256) - tp.rank_in_group * 64
        own = torch.where((ids >= 0) & (ids < 64), ids, -1)
        if torch.equal(slots.cpu().long(), own):
            places = self.experts.routed_experts.w13_weight_triton.storage.data.shape[0]
            rocm_moe_tables_gfx1250.prepare(slots.device, places, tp.rank_in_group)
            experts.tables_rank = tp.rank_in_group
            logger.info_once("Ergo experts: tables in a launch of their own from 33 rows.")
            experts.route_sort = prompt_sort(slots.device, places, tp.rank_in_group)
            from vllm.model_executor.layers.fused_moe import rocm_moe_picks_gfx1250 as picks

            near = getattr(self.experts.routed_experts.w2_weight_triton, "near", False)
            near = near and places == picks.LOCAL
            if near and picks.wanted() and self.expert_front is None:
                self.expert_front = picks.Front(slots.device, places, tp.rank_in_group)
                logger.info_once("Ergo experts: top-8 and tables in one launch from 33 rows, up beside it.")

    @torch.no_grad()
    def _check_near_weights(self, experts) -> None:
        routed = self.experts.routed_experts
        w1 = getattr(routed, "w13_weight_triton", None)
        w2 = getattr(routed, "w2_weight_triton", None)
        sample = getattr(w2, "sample", None)
        if sample is None:
            return
        from vllm.model_executor.layers.fused_moe.rocm_near_memory_gfx1250 import (
            check_sample,
        )
        from vllm.model_executor.layers.rocm_placement_gfx1250 import first_chiplet

        first_chiplet()
        w2.sample = None
        slots, K, rows = self._expert_slot_map, self.top_k, []
        number = slots.numel()
        expert = int((slots == sample.expert).nonzero())

        def keep(made, ids, row_of_route) -> None:
            routes = row_of_route.view(-1)[ids.view(-1) == expert].long()
            rows.append(made[routes])

        def tokens(n: int) -> tuple[torch.Tensor, torch.Tensor]:
            ids = torch.arange(n * K, dtype=torch.int32, device=slots.device) % number
            return sample.x.expand(n, -1).contiguous(), ids.view(n, K)

        fp32 = {"dtype": torch.float32, "device": slots.device}
        hook = experts.post_gemm2_hook
        experts.post_gemm2_hook = lambda made, _: keep(
            made.gemm2_permuted, made.topk_ids, made.expanded_idx_to_permuted_idx
        )
        try:
            for n in (64, 256, 600, 2048):
                x, ids = tokens(n)
                if experts.tables_rank is not None:
                    experts.quantized_input = x, quantize(x)
                experts.apply(
                    *(torch.empty_like(x), x, w1, w2),
                    *(torch.full(ids.shape, 1 / K, **fp32), ids),
                    *(MoEActivation.RELU2_NO_MUL, number, slots),
                    *(None, None, None, None, None, False),
                )
                check_sample(sample, f"{n} tokens", rows.pop())
            for n in (64, 256, 64) if self.expert_front is not None else ():
                x, ids = tokens(n)
                scores = torch.full((n, number), -20.0, **fp32).scatter_(1, ids.long(), 20.0)
                weights, picks = torch.empty(ids.shape, **fp32), torch.empty_like(ids)
                with self.expert_front.arm(n) as experts.front:
                    flat_topk.sigmoid_bias_flat_topk(
                        scores, torch.zeros(number, **fp32), weights, picks, False
                    )
                    experts.quantized_input = x, quantize(x)
                    experts.apply(
                        *(torch.empty_like(x), x, w1, w2, weights, picks),
                        *(MoEActivation.RELU2_NO_MUL, number, slots),
                        *(None, None, None, None, None, False),
                    )
                check_sample(sample, f"{n} tokens, picks and tables in one launch", rows.pop())
        finally:
            experts.post_gemm2_hook, experts.front = hook, None
        if self.expert_up is not None:
            x, ids = tokens(32)
            logits = torch.full((32, number), -20.0, **fp32)
            logits.scatter_(1, ids.long(), 20.0)
            made = self.expert_up(x, logits)
            down = (made.act, made.act_scale, self.expert_up.down, made.packed_tiles)
            keep(row_skip.down(*down)[0], made.ids, made.row_of_route)
            check_sample(sample, "32 tokens in one launch", rows.pop())

    def prepare_shared_fp8(self) -> None:
        from vllm.platforms.rocm import on_gfx1250

        up, down = self.shared_up_proj, self.shared_down_proj
        if not on_gfx1250() or torch.bfloat16 in (up.weight.dtype, down.weight.dtype):
            return
        if self.shared_fp8 is not None:
            return self.shared_fp8.refill(up, down)
        if why := SharedMxfp8.blocker(up, down):
            raise NotImplementedError(f"Ergo's shared expert in MXFP8: {why}")
        self.shared_fp8 = SharedMxfp8(up, down, self.shared_block)
        logger.info_once("Ergo shared expert: MXFP8 weights, quantized at load.")

    def _can_join_partials(self, experts) -> bool:
        from vllm.platforms.rocm import on_gfx1250

        down = self.shared_down_proj
        return (
            on_gfx1250()
            and isinstance(experts, AiterTritonMxfp4Mxfp8Experts)
            and self.experts.routed_experts.moe_config.skip_final_all_reduce
            and not down.reduce_results
            and down.tp_size > 1
            and not self.tp_experts
            and not self.is_sequence_parallel
            and down.weight.dim() == 2
            and (down.weight.dtype == torch.bfloat16 or self.shared_fp8 is not None)
        )

    def reads_codes(self) -> bool:
        return self.shared_fp8 is not None

    def forward_partials(
        self, x: torch.Tensor, exchange, coded: bool = False
    ) -> tuple[torch.Tensor, tuple]:
        if coded:
            return self._forward_coded(x, exchange)
        w = self.gate.weight
        experts = self.experts.routed_experts.quant_method.moe_kernel.fused_experts
        router_logits = relaunch("router", lambda x, w: self.gate(x)[0], x, w)
        shared = None
        fp8 = self.shared_fp8

        def make_shared(deal=None, sort=None) -> None:
            nonlocal shared
            if fp8 is None:
                shared = self._shared_expert(x)
                return
            codes = quantize(x)
            if deal is not None:
                deal()
            shared = fp8(x, codes, front=sort)
            experts.quantized_input = x, codes

        deals, sorts = experts.deal_places, self._sorts_beside(experts, x.shape[0])
        if sorts:
            experts.beside_sort_hook = lambda sort: make_shared(sort=sort)
        elif fp8 is None or deals is None or x.shape[0] < deals.MIN_TOKENS:
            make_shared()
        else:
            experts.beside_deal_hook = make_shared
        if exchange.sends_shared(x.shape[0]):
            experts.lead_gemm2_hook = lambda: exchange.send_shared(shared)
        self._keep_routes = True
        try:
            self.experts(hidden_states=x, router_logits=router_logits)
        finally:
            self._keep_routes = False
            if fp8 is not None:
                experts.quantized_input = None
            experts.lead_gemm2_hook = None
        if (experts.beside_deal_hook or experts.beside_sort_hook) is not None:
            experts.beside_deal_hook = experts.beside_sort_hook = None
            make_shared()
            experts.quantized_input = None
        routes = self.take_routes()
        assert routes is not None and shared is not None
        if self.moves is not None and self.moves.keep_picks:
            self.moves.picks = routes[3]
        return shared, routes

    def _sorts_beside(self, experts, tokens: int) -> bool:
        sort = experts.route_sort
        return self.shared_fp8 is not None and sort is not None and sort.serves(tokens, self.top_k)

    def _forward_coded(self, x: torch.Tensor, exchange) -> tuple[torch.Tensor, tuple]:
        tokens, router = x.shape[0], self.experts.router
        assert router.selected is None
        experts = self.experts.routed_experts.quant_method.moe_kernel.fused_experts
        own = x[exchange.own_rows(tokens)]
        logits = relaunch("router", lambda x, w: self.gate(x)[0], own, self.gate.weight)
        weights, ids = router.select_experts(own, logits, topk_indices_dtype=torch.int32)
        codes = exchange.codes(tokens)
        send = functools.partial(exchange.send_choices, weights, ids, tokens)
        selected, sort = exchange.choices(tokens), None
        if self._sorts_beside(experts, tokens):

            def sort() -> None:
                experts.sorted_routes = experts.route_sort(selected[1])

        shared = self.shared_fp8(x, codes, beside=send, front=sort)
        experts.quantized_input, experts.only_quantized = (x, codes), True
        if exchange.sends_shared(tokens):
            experts.lead_gemm2_hook = functools.partial(exchange.send_shared, shared)
        self._keep_routes = True
        router.selected = selected
        deals = experts.deal_places
        if sort is None and deals is not None and tokens >= deals.MIN_TOKENS:
            experts.beside_deal_hook = lambda deal: deal()
        try:
            self.experts(hidden_states=x, router_logits=logits)
            left = router.selected, experts.quantized_input, experts.sorted_routes
            if any(x is not None for x in left):
                raise RuntimeError("the experts ran without the owners' choices or codes")
        finally:
            self._keep_routes = experts.only_quantized = False
            router.selected = experts.quantized_input = experts.lead_gemm2_hook = None
            experts.beside_deal_hook = experts.sorted_routes = None
        routes = self.take_routes()
        assert routes is not None
        if self.moves is not None and self.moves.keep_picks:
            self.moves.picks = routes[3].clone()
        return shared, routes

    def take_routes(self) -> tuple | None:
        routes, self._routes = self._routes, None
        return routes

    def _forward_joint(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

        num_tokens = x.shape[0]
        rows = x.new_empty(2 * num_tokens, x.shape[1])
        fast, parts = self.decode_gemms, None
        if fast is not None and fast["up"].serves(x):
            if num_tokens > 16:
                router_logits = fast["router"](x, fp32=True)
                up = fast["up"](x, relu2=True)
            else:
                hold = fast["up"].comm.arriving(x)
                up = fast["up"](x, relu2=True, hold=hold)
                router_logits = fast["router"](x, fp32=True, hold=hold)
        elif fast is not None and self.shared_up is not None and self.shared_up.serves(x):
            parts = self.shared_up.parts(x)
            router_logits = fast["router"](x, fp32=True, beside=True)
            up = self.shared_up.empty(parts, num_tokens)
        elif (fp8 := self.shared_fp8) is not None:
            codes, up = quantize(x), None
            fp8(x, codes, y=rows[num_tokens:])
            if fast is not None and fast["router"].serves(x):
                router_logits = fast["router"](x, fp32=True, gate=None)
            else:
                router_logits, _ = self.gate(x)
        elif relaunch.serves(num_tokens):

            def product(x, w):
                return gemm_a16w16(x, w, activation="relu2")

            up = relaunch("shared_up", product, x, self.shared_up_proj.weight)
            w = self.gate.weight
            router_logits = relaunch("router", lambda x, w: self.gate(x)[0], x, w)
        else:
            up = gemm_a16w16(x, self.shared_up_proj.weight, activation="relu2")
            if fast is not None and fast["router"].serves(x):
                router_logits = fast["router"](x, fp32=True, beside=True, gate=None)
            else:
                router_logits, _ = self.gate(x)
        front = self.expert_up
        if (
            front is not None
            and fast is not None
            and up is not None
            and fast["down"].serves(up)
            and front.serves(x, router_logits)
        ):
            padding = graph_padding(num_tokens)
            if front.takes_shared(up):
                shared = (up, rows[num_tokens:])
                routes = front(x, router_logits, shared, padding=padding)
            else:
                routes = front(x, router_logits, padding=padding)
                fast["down"](up, y=rows[num_tokens:], beside=True)
            inputs = (routes.act, routes.act_scale, front.down, routes.packed_tiles)
            comm = fast["down"].comm
            out = comm.routed_rows(num_tokens, inputs) if self.defer_routes else None
            routed, square_sums = row_skip.down(*inputs, out=out)
            self._routed_out = rows[:num_tokens]
            try:
                self._finalize_routes(
                    UnfinalizedMoEOutput(
                        gemm2_permuted=routed,
                        expert_weights=routes.weights,
                        expanded_idx_to_permuted_idx=routes.row_of_route,
                        topk_ids=routes.ids,
                        slot_of_route=routes.slot_of_route,
                        square_sums=square_sums,
                    ),
                    rows[:num_tokens],
                )
            finally:
                self._routed_out = None
            return rows[:num_tokens], rows[num_tokens:]
        experts = self.experts.routed_experts.quant_method.moe_kernel.fused_experts
        exchange = None
        if up is None:
            experts.quantized_input = x, codes
        elif fast is not None and fast["down"].serves(up):

            def sum_tags() -> dict:
                front = self.expert_front
                tags = None if front is None or parts is None else front.sum_tags(num_tokens)
                return {} if tags is None else {"tags": tags}

            def signs() -> dict:
                front = self.expert_front
                done = None if front is None or parts is None else front.shared_done()
                return {} if done is None else {"done": done}

            if parts is not None:
                if self.shared_fp8 is not None:
                    experts.quantized_input = self.shared_up.take_codes()
                experts.pre_dispatch_hook = lambda: self.shared_up.add(parts, up, **sum_tags())
            experts.beside_gemm2_hook = lambda: fast["down"](
                up, y=rows[num_tokens:], beside=True, **sum_tags(), **signs()
            )
            if parts is not None and self.defer_routes:
                exchange = fast["down"].comm
        elif relaunch.serves(num_tokens):

            def down(x, w, y):
                return gemm_a16w16(x, w, y=y)

            args = (up, self.shared_down_proj.weight, rows[num_tokens:])
            relaunch("shared_down_into", down, *args)
        else:
            gemm_a16w16(up, self.shared_down_proj.weight, y=rows[num_tokens:])
        self._routed_out = rows[:num_tokens]
        front = self.expert_front if experts.quantized_input is not None else None
        try:
            with front.arm(num_tokens, exchange) if front is not None else nullcontext() as experts.front:
                self.experts(hidden_states=x, router_logits=router_logits)
                if front is not None:
                    front.hold(x, router_logits, up, parts, rows)
        finally:
            self._routed_out = experts.front = None
            if self.shared_fp8 is not None:
                experts.quantized_input = None
        if (hook := experts.beside_gemm2_hook) is not None:
            experts.beside_gemm2_hook = None
            if experts.pre_dispatch_hook is not None:
                experts.pre_dispatch_hook = None
                self.shared_up.add(parts, up)
                fast["down"](up, y=rows[num_tokens:])
            else:
                hook()
        return rows[:num_tokens], rows[num_tokens:]

    def _prepare_amd_kernels(self, experts) -> None:
        if self.tp_experts or self.is_sequence_parallel:
            return
        if self.akr_shared_weights:
            self.akr_shared = AkrRelu2Mlp.prepare(
                "shared_ffn", self.shared_up_proj, self.shared_down_proj
            )
        run_experts = ROUTES.on("moe_experts")
        run_fused_ep = self.use_fused_ep_prefill and ROUTES.on("moe_fused_ep")
        if not (run_experts or run_fused_ep):
            return
        moe_parallel = self.experts.routed_experts.moe_config.moe_parallel_config
        if not isinstance(experts, ErgoAiterMxfp4Experts):
            reason = f"{type(experts).__name__} experts, not AITER MXFP4"
        elif not self.mxfp8_activations:
            reason = "the routed activations resolve to BF16, not MXFP8"
        elif moe_parallel.use_all2all_kernels:
            # the route takes the rank's own tokens only: no dispatch / combine
            reason = "data or context parallel experts (all-to-all dispatch)"
        elif self.enable_eplb:
            # EPLB can run without redundant experts (expert count divisible by
            # EP); the route's fixed slot map would miss its rebalancing either way.
            reason = "EPLB"
        else:
            reason = None
        if run_experts:
            self.akr_experts = AkrExperts.prepare(self, experts, reason)
            self.overlap_shared = self.akr_experts is not None and ROUTES.on(
                "shared_overlap"
            )
        if (
            run_fused_ep
            and reason is None
            and isinstance(experts, ErgoAiterMxfp4Experts)
        ):
            self.akr_fused_ep = AkrFusedEp.prepare(self, experts)
            if self.akr_fused_ep is not None:
                self.replicated_shared = ReplicatedSharedExpert.prepare(
                    self.shared_up_proj,
                    self.shared_down_proj,
                    self.shared_act_fn,
                    prefer_mxfp8=self.use_fused_ep_shared_mxfp8,
                )

    @property
    def _expert_slot_map(self) -> torch.Tensor | None:
        # AITER consumes a mask, but expert RMSNorm needs the local slot IDs.
        return self.experts.routed_experts._expert_map

    def _finalize_routes(
        self, unfinalized: UnfinalizedMoEOutput, output: torch.Tensor
    ) -> None:
        slots = self._expert_slot_map
        experts = self.experts.routed_experts.quant_method.moe_kernel.fused_experts
        if (dealt := getattr(experts, "dealt_map", None)) is not None:
            slots, experts.dealt_map = dealt, None
        if self._keep_routes:
            ids = unfinalized.topk_ids
            assert slots is not None and ids is not None
            self._routes = (
                unfinalized.gemm2_permuted,
                self.experts.routed_experts.expert_output_norm_scale,
                unfinalized.expert_weights.to(torch.float32).contiguous(),
                ids.to(torch.int32).contiguous(),
                unfinalized.expanded_idx_to_permuted_idx.contiguous(),
                slots.to(torch.int32).contiguous(),
            )
            return
        if self._routed_out is not None:
            if (
                self.defer_routes
                and unfinalized.slot_of_route is not None
                and output.shape[0] <= ONE_HOP_MAX_ROWS
            ):
                self._routes = (
                    unfinalized.gemm2_permuted.contiguous(),
                    self.experts.routed_experts.expert_output_norm_scale,
                    unfinalized.expert_weights,
                    unfinalized.expanded_idx_to_permuted_idx,
                    unfinalized.slot_of_route,
                    self.eps,
                    unfinalized.square_sums,
                )
                return
            output = self._routed_out
        routed_experts = self.experts.routed_experts
        routed = unfinalized.gemm2_permuted
        permuted_idx: torch.Tensor | None = unfinalized.expanded_idx_to_permuted_idx
        if self.tp_experts:
            assert self._tp_shared is not None
            rows = tensor_model_parallel_all_reduce(
                pack_routes(routed, permuted_idx, self._tp_shared)
            )
            self._tp_shared = rows[-1]
            routed, permuted_idx = rows[:-1].transpose(0, 1), None
        elif unfinalized.slot_of_route is not None:
            finalize_routes(
                routed,
                routed_experts.expert_output_norm_scale,
                unfinalized.expert_weights,
                unfinalized.expanded_idx_to_permuted_idx,
                unfinalized.slot_of_route,
                self.eps,
                output,
                unfinalized.square_sums,
            )
            return

        def finalize(routed, scale, weights, output, ids, slots, rows):
            return fused_post_expert_finalize(
                routed,
                scale,
                weights,
                self.eps,
                0.0,
                False,
                output,
                topk_ids=ids,
                expert_map=slots,
                permuted_idx=rows,
                round_routes=True,
            )

        args = (routed, routed_experts.expert_output_norm_scale)
        args += (unfinalized.expert_weights, output, unfinalized.topk_ids)
        args += (slots, permuted_idx)
        if relaunch.serves(output.shape[0]) and all(x is not None for x in args):
            relaunch(("finalize", self.eps), finalize, *args)
        else:
            finalize(*args)

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """The TP-sharded shared expert before its norm, on the rows of `x`."""
        if self.shared_fp8 is not None:
            shared = self.shared_fp8(x)
            if self.shared_down_proj.reduce_results:
                shared = tensor_model_parallel_all_reduce(shared)
            return shared
        if self.akr_shared is not None and self.akr_shared.serves(x):
            shared = self._shared_partial(x)
            if self.shared_down_proj.reduce_results:
                shared = tensor_model_parallel_all_reduce(shared)
            return shared
        if self.joint_partials:
            from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

            def relu2(x, w):
                return gemm_a16w16(x, w, activation="relu2")

            w1, w2 = self.shared_up_proj.weight, self.shared_down_proj.weight
            if relaunch.serves(x.shape[0]) and not self.shared_down_proj.reduce_results:
                up = relaunch("shared_up", relu2, x, w1)
                return relaunch(
                    "shared_down",
                    lambda x, w: self.shared_down_proj(x)[0],
                    up,
                    w2,
                )
            up = relu2(x, w1)
        else:
            up = self.shared_act_fn(self.shared_up_proj(x)[0])
        shared, _ = self.shared_down_proj(up)
        return shared

    def _shared_partial(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's partial of the shared expert (before the all-reduce)."""
        mlp = self.akr_shared
        if mlp is not None and mlp.serves(x):
            # amd_kernels route `shared_ffn` (decoder relu2_mlp)
            return mlp(x)
        up, _ = self.shared_up_proj(x)
        down = self.shared_down_proj
        return down.quant_method.apply(down, self.shared_act_fn(up))

    def _routing(
        self, x: torch.Tensor, router_logits: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """(rows, MXFP8 scales or None for bf16 rows, top-k weights, top-k
        global expert ids) for the `moe_experts` route."""
        akr = self.akr_experts
        assert akr is not None
        if router_logits is None:
            r = akr.route(x)
            if r is not None:
                # amd_kernels route `moe_router` (moe.expert_routing)
                return r.codes, r.scales, r.topk_weights, r.topk_ids
            router_logits, _ = self.gate(x)
        router = self.experts.router
        topk_weights, topk_ids = router.select_experts(
            hidden_states=x,
            router_logits=router_logits,
            topk_indices_dtype=torch.int32,
        )
        is_padding = get_moe_padding_mask(x.shape[0])
        if is_padding is not None and not router.masks_padding:
            topk_ids = topk_ids.masked_fill(is_padding.unsqueeze(1), -1)
        return x, None, topk_weights, topk_ids

    def _forward_amd_kernels(
        self, x: torch.Tensor, router_logits: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward` with the routed experts on amd_kernels (MXFP8 rows, each
        expert's output norm and the weighted top-k sum in the kernel)."""
        akr = self.akr_experts
        assert akr is not None
        stream = None
        if self.overlap_shared:
            # amd_kernels route `shared_overlap`: the shared expert's GEMMs on
            # the aux stream beside the routing and the experts; both
            # all-reduces stay on the main stream. The routed chain, the
            # critical path, is issued first: a HIP graph launch runs a fork's
            # first captured branch on the launch stream's queue.
            stream = aux_stream()
            assert stream is not None
            stream.wait_stream(torch.cuda.current_stream())
        else:
            shared = self._shared_partial(x)
        rows, scales, topk_weights, topk_ids = self._routing(x, router_logits)
        routed = akr(rows, scales, topk_weights, topk_ids, self.eps)
        if stream is not None:
            with torch.cuda.stream(stream):
                shared = self._shared_partial(x)
            torch.cuda.current_stream().wait_stream(stream)
        # The `ergo_boundary_ffn` route (model.py `defer_reductions`) reduces
        # both partials itself in its fused boundary.
        if not self.experts.routed_experts.moe_config.skip_final_all_reduce:
            routed = tensor_model_parallel_all_reduce(routed)
        if self.shared_down_proj.reduce_results:
            shared = tensor_model_parallel_all_reduce(shared)
        return routed, shared

    def _forward_fused_ep(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused-EP MoE on this rank's `sp_shard` rows: no TP collective for
        the routed experts, and none for the shared expert when it is
        replicated. Padding rows are routed like any row; their outputs are
        dropped with the stream's padding."""
        assert self.akr_fused_ep is not None
        x = x.contiguous()
        router_logits, _ = self.gate(x)
        topk_weights, topk_ids = self.experts.router.select_experts(
            hidden_states=x,
            router_logits=router_logits,
            topk_indices_dtype=torch.int32,
        )
        routed = self.akr_fused_ep(x, topk_weights, topk_ids, self.eps)
        if self.replicated_shared is not None:
            shared = self.replicated_shared(x, self.shared_act_fn)
        else:
            shared = sp_reduce_scatter_fp32(self._shared_partial(sp_all_gather(x)))
        return routed, shared

    def forward(
        self, x: torch.Tensor, sequence_parallel: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies. With `sequence_parallel`, `x` and both
        outputs hold the current rank's `sp_shard` rows."""
        if sequence_parallel:
            if self.akr_fused_ep is not None and self.akr_fused_ep.serves(x.shape[0]):
                return self._forward_fused_ep(x)
            if self.joint_partials and relaunch.serves(x.shape[0]):
                w = self.gate.weight
                router_logits = relaunch("router", lambda x, w: self.gate(x)[0], x, w)
            else:
                router_logits, _ = self.gate(x)
            router_logits = sp_all_gather(router_logits)
            x_full = sp_all_gather(x)
            if self.replicated_shared is not None:
                # every rank holds the whole shared expert: no shared collective
                shared = self.replicated_shared(x, self.shared_act_fn)
                if self.akr_experts is not None and self.akr_experts.serves(x_full):
                    rows, scales, topk_weights, topk_ids = self._routing(
                        x_full, router_logits
                    )
                    routed = self.akr_experts(
                        rows, scales, topk_weights, topk_ids, self.eps
                    )
                else:
                    routed = self.experts(
                        hidden_states=x_full, router_logits=router_logits
                    )
                return sp_reduce_scatter_fp32(routed), shared
            if self.akr_experts is not None and self.akr_experts.serves(x_full):
                routed, shared = self._forward_amd_kernels(x_full, router_logits)
            else:
                shared = self._shared_expert(x_full)
                routed = self.experts(hidden_states=x_full, router_logits=router_logits)
            return sp_reduce_scatter_fp32(routed), sp_reduce_scatter_fp32(shared)
        if self.akr_experts is not None and self.akr_experts.serves(x):
            return self._forward_amd_kernels(x)
        if self.joint_partials and 0 < x.shape[0] <= JOINT_MAX_ROWS:
            return self._forward_joint(x)
        shared = self._shared_expert(x)
        # The hook swaps the partial shared row for the reduced one.
        self._tp_shared = shared if self.tp_experts else None
        num_tokens = x.shape[0]
        routed_input = sequence_parallel_chunk(x) if self.is_sequence_parallel else x
        if self.joint_partials and relaunch.serves(num_tokens):
            w = self.gate.weight
            router_logits = relaunch("router", lambda x, w: self.gate(x)[0], x, w)
        else:
            router_logits, _ = self.gate(routed_input)
        routed = self.experts(hidden_states=routed_input, router_logits=router_logits)
        if self.is_sequence_parallel:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        if self.tp_experts:
            shared, self._tp_shared = self._tp_shared, None
        return routed, shared
