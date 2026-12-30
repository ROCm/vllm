# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE text model.

The residual stream stays in fp32 and is rounded to the model dtype only at
projection inputs. Module names follow the checkpoint.
"""

import functools
import os
from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch import nn

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.forward_context import override_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.rocm_moe_decode_glue import (
    MAX_ROWS as DISPATCH_MAX_ROWS,
)
from vllm.model_executor.layers.fused_moe.rocm_moe_up_gfx1250 import (
    MIN_ROWS as EXPERT_UP_MIN_ROWS,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rocm_replay_gfx1250 import refuse_replay
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.models.common.ops.sequence_parallel import (
    is_sequence_parallel_active,
    sp_all_gather,
    sp_shard,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset, dbo_enabled

from ..configs import ErgoConfig
from . import expert_copies, guest_expert, moves, read_rows, tail
from .akr_glue import (
    ROUTES,
    check_package,
    prepared,
    replicated_vocab_table_enabled,
)
from .akr_spec import ROUTES as spec_routes
from .akr_spec import install_lm_head_method, model_state_cls, register_drafter
from .attention import ErgoAttention
from .moe import ErgoMLP, ErgoMoE, non_expert_linear_quant_config
from .norm import ErgoResidual
from .ops.norm import AllReduceBoundary, residual_norm
from .ops.sequence_parallel import sp_select_rows
from .ops.shared_fp8_gfx1250 import WeightBlock, sizes_of_all_tiles
from .prefill_stamps import stamp

logger = init_logger(__name__)

refuse_replay()

# From this many rows the FlyDSL aux store beats a strided `copy_`.
AUX_STORE_KERNEL_MIN_ROWS = 1024


def sequence_parallel_supported(vllm_config: VllmConfig) -> bool:
    """Whether large forwards may shard the residual stream by token across
    the TP ranks."""
    pc = vllm_config.parallel_config
    return (
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0
        and pc.enable_expert_parallel
        and pc.tensor_parallel_size > 1
        and pc.data_parallel_size == 1
        and pc.pipeline_parallel_size == 1
        and pc.prefill_context_parallel_size == 1
        and pc.decode_context_parallel_size == 1
        and not pc.use_sequence_parallel_moe
        # QuickReduce only implements all-reduce.
        and envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION == "NONE"
    )


def ulysses_prefill_enabled(vllm_config: VllmConfig) -> bool:
    """Whether the sequence-parallel steps run Ulysses attention: two all-to-all
    exchanges swap tokens for heads, and full QKV and O weights replace the
    all-gather and reduce-scatter around attention."""
    extra = vllm_config.additional_config
    mode = extra.get("ulysses_prefill", "off") if isinstance(extra, dict) else "off"
    if mode not in ("off", "full"):
        raise ValueError(f'ulysses_prefill must be "off" or "full", got {mode!r}.')
    if mode == "off":
        return False
    if not sequence_parallel_supported(vllm_config):
        logger.warning(
            "Ergo ulysses_prefill is ignored: it needs sequence parallelism "
            "(TP > 1 with expert parallelism, VLLM_RESIDUAL_SP_MIN_TOKENS > 0, no "
            "QuickReduce quantization, DP / PP / context parallel 1)."
        )
        return False
    return True


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        prefix: str,
    ) -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        quant_config = vllm_config.quant_config
        linear_quant_config = non_expert_linear_quant_config(quant_config)
        self.attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.attention = ErgoAttention(
            config,
            layer_id,
            vllm_config.cache_config,
            linear_quant_config,
            prefix=f"{prefix}.attention",
        )
        self.post_attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.feed_forward: nn.Module
        if not config.num_experts:
            raise NotImplementedError("Dense Ergo models are not supported yet")
        if config.is_moe_layer(layer_id):
            self.feed_forward = ErgoMoE(
                vllm_config,
                config,
                prefix=f"{prefix}.feed_forward",
            )
        else:
            self.feed_forward = ErgoMLP(
                config,
                linear_quant_config,
                prefix=f"{prefix}.feed_forward",
            )
        self.post_ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_ffn_residual = ErgoResidual(hidden_size)
        self.layer_id = layer_id
        # `--monokernel`: the launch that runs this MoE layer on the steps it
        # serves, set after loading (`mono.runtime.ErgoMono`)
        self.mono = None
        self.attn_boundary: AllReduceBoundary | None = None
        self.ffn_boundary: AllReduceBoundary | None = None

    def defer_reductions(self, attn: bool, ffn: bool) -> None:
        """Have `wo` (`attn`) and the FFN's row-parallel outputs (`ffn`) return
        their TP partials, which the boundaries reduce."""
        if attn:
            self.attention.wo.reduce_results = False
            self.attn_boundary = AllReduceBoundary("ergo_boundary_attn")
        if not ffn:
            return
        ffn_module = self.feed_forward
        if isinstance(ffn_module, ErgoMoE):
            # Without EP the routes are reduced with the shared row in the
            # experts' hook.
            if ffn_module.tp_experts or ffn_module.is_sequence_parallel:
                return
            ffn_module.experts.routed_experts.moe_config.skip_final_all_reduce = True
            ffn_module.shared_down_proj.reduce_results = False
        else:
            ffn_module.down.reduce_results = False
        self.ffn_boundary = AllReduceBoundary("ergo_boundary_ffn")

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: RMSNorm,
        next_input: torch.Tensor | None = None,
        sequence_parallel: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes the normed attention input, returns the new residual and the
        input of `next_norm`'s projection (the next block or the head), into
        `next_input` when given. With `sequence_parallel`, all of them hold the current
        rank's tokens and the branches arrive reduce-scattered."""
        if self.mono is not None and not sequence_parallel:
            out = self.mono(self, positions, residual, attention_input)
            if out is not None:
                return out
        branch = self.attention(positions, attention_input, sequence_parallel)
        return self._behind_attention(
            branch, residual, next_norm, next_input, sequence_parallel
        )

    def _behind_attention(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        next_norm: RMSNorm,
        next_input: torch.Tensor | None = None,
        sequence_parallel: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_boundary = None if sequence_parallel else self.attn_boundary
        ffn_boundary = None if sequence_parallel else self.ffn_boundary
        residual, ffn_input = (attn_boundary or residual_norm)(
            branch,
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.variance_epsilon,
        )
        shared = shared_scale = routes = None
        if isinstance(self.feed_forward, ErgoMoE):
            ffn_output, shared = self.feed_forward(ffn_input, sequence_parallel)
            shared_scale = self.feed_forward.shared_expert_output_norm.scale
            routes = self.feed_forward.take_routes()
        else:
            ffn_output = self.feed_forward(ffn_input, sequence_parallel)
        return (ffn_boundary or residual_norm)(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.variance_epsilon,
            shared=shared,
            shared_scale=shared_scale,
            next_input=next_input,
            **({} if routes is None else {"routes": routes}),
        )

    def forward_read_rows(
        self,
        residual: torch.Tensor,
        x: torch.Tensor,
        next_norm: RMSNorm,
        read: read_rows.ReadRows,
    ) -> torch.Tensor | None:
        self.attention.store_kv(x)
        if read.rows is None:
            return None
        residual = sp_select_rows(residual, read.rows)
        with override_forward_context(read.context(self.attention.attn.layer_name)):
            branch = self.attention.attend_stored(x[read.rows])
            return self._behind_attention(branch, residual, next_norm)[1]

    def forward_exchange(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        x: torch.Tensor,
        next_norm: RMSNorm,
        exchange,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, eps = positions.shape[0], self.post_attention_norm.variance_epsilon
        where = 2 * self.layer_id
        ffn = self.feed_forward
        coded = isinstance(ffn, ErgoMoE) and ffn.reads_codes() and exchange.sends_codes(tokens)
        owners = exchange if coded and exchange.takes_rows(tokens) else None
        residual, x = exchange(
            self.attention(positions, x, arriving=exchange.arriving(x), owners=owners),
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            eps,
            tokens,
            where,
            codes=coded,
        )
        more = {}
        if isinstance(ffn, ErgoMoE):
            partial = None
            more["shared"], more["routes"] = ffn.forward_partials(x, exchange, coded)
            more["shared_scale"] = ffn.shared_expert_output_norm.scale
        else:
            partial = ffn(x)
        return exchange(
            partial,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            eps,
            tokens,
            where + 1,
            **more,
        )


class ErgoModel(nn.Module, EagleModelMixin, WeightReloadValidator):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        check_package()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            ErgoDecoderLayer(
                vllm_config,
                layer_id,
                prefix=f"{prefix}.layers.{layer_id}",
            )
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=torch.float32
        )
        moes = [m.feed_forward for m in self.layers if isinstance(m.feed_forward, ErgoMoE)]
        shared_block = WeightBlock(len(moes))
        for f in moes:
            f.shared_block = shared_block
        # `--monokernel`: built after loading (`mono.runtime.ErgoMonoModelState`)
        self.mono = None
        parallel_config = vllm_config.parallel_config
        self.num_ubatches = (
            parallel_config.num_ubatches if parallel_config.enable_dbo else 1
        )
        self.max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.parallel_config = parallel_config
        self.wait_deadline = min(60.0, vllm_config.watchdog_config.timeout / 2)
        attn, ffn = (ROUTES.on(f"ergo_boundary_{r}") for r in ("attn", "ffn"))
        multi_rank = parallel_config.tensor_parallel_size > 1
        self.sequence_parallel = sequence_parallel_supported(vllm_config)
        if multi_rank and (attn or ffn or self.sequence_parallel):
            for layer in self.layers:
                layer.defer_reductions(
                    attn or self.sequence_parallel, ffn or self.sequence_parallel
                )
        self.sp_min_tokens = envs.VLLM_RESIDUAL_SP_MIN_TOKENS
        self.exchange = None
        self.ulysses_prefill = ulysses_prefill_enabled(vllm_config)
        for layer in self.layers:
            layer.attention.ulysses = self.ulysses_prefill
        self.vocab_table = None
        self.use_vocab_table = ROUTES.on("ergo_vocab_embed")
        if self.use_vocab_table and not replicated_vocab_table_enabled():
            logger.info(
                "amd_kernels ergo_vocab_embed: stock path (needs "
                "kernel_config.amd_kernels.ergo_replicated_vocab_table)"
            )
            self.use_vocab_table = False
        self.embed_table = None
        self.use_embed_table = tail.embed_supported(vllm_config)
        self.no_guest = guest_expert.unfit(vllm_config)
        self.use_aux_staging = ROUTES.on("ergo_aux_staging")
        self.aux_buffer: torch.Tensor | None = None
        self.gather_taps = False
        # Persistent outputs of `ergo_aux_staging`, allocated at the first
        # forward outside graph capture.
        self.aux_staging: torch.Tensor | None = None
        self.final_staging: torch.Tensor | None = None

    def process_weights_after_loading(self) -> None:
        from vllm.model_executor.layers.fused_moe import rocm_near_memory_gfx1250

        rocm_near_memory_gfx1250.report()
        moes = [m.feed_forward for m in self.layers if isinstance(m.feed_forward, ErgoMoE)]
        self.dealt = expert_copies.fill(moes)
        if self.dealt is None:
            self.dealt = guest_expert.fill(moes, self.no_guest)
            self.dealt_by = guest_expert.SWITCH
        self._link_fronts(moes)
        self._prepare_boundaries()
        if self.ulysses_prefill:
            nbytes = sum(
                w.nbytes for m in self.layers for w in m.attention.ulysses_weights
            )
            logger.info_once(
                "Ergo Ulysses prefill: full QKV/O weights %.2f GiB.", nbytes / 2**30
            )
        if self.use_vocab_table:
            self._prepare_vocab_table()
        elif self.use_embed_table:
            self.embed_table = tail.vocabulary_shards(self.embed_tokens)

    @staticmethod
    def _link_fronts(moes: list[ErgoMoE]) -> None:
        from vllm.model_executor.layers.fused_moe import rocm_moe_picks_gfx1250 as picks

        fronts = [m.expert_front for m in moes]
        linked = any(fronts) and all(fronts) and picks.link(fronts)
        group, routes = get_tp_group(), bool(linked and fronts[0].routes is not None)
        answers: list = [routes]
        if group.world_size > 1 and moes:
            answers = [None] * group.world_size
            dist.all_gather_object(answers, routes, group=group.cpu_group)
        if routes and not all(answers):
            logger.warning(
                "Ergo exchange behind the experts: with a barrier, only some GPUs have picks and "
                "tables in one launch: %s",
                answers,
            )
            picks.part_from_exchange(fronts)
        if not any(fronts):
            return
        if not linked:
            logger.warning(
                "Ergo experts: picks and tables in launches of their own: %d of %d layers could "
                "have one, and three has to divide their number",
                *(sum(f is not None for f in fronts), len(fronts)),
            )
            for m in moes:
                m.expert_front = None
        elif fronts[0].marks is not None and fronts[0].beside_rows:
            logger.info_once(
                "Ergo experts: down starts beside up to %d rows.", fronts[0].beside_rows
            )
        else:
            logger.info_once(
                "Ergo experts: down starts behind up (expert copies or VLLM_ERGO_DOWN_BESIDE=0)."
            )

    one_hop = None
    moves = None
    dealt = None
    dealt_by = "VLLM_ERGO_EXPERT_COPIES"
    left_counts = ()

    def _prepare_one_hop(self, layers: list[ErgoDecoderLayer]) -> bool:
        from vllm.platforms import current_platform
        from vllm.platforms.rocm import on_gfx1250

        from vllm.model_executor.layers.rocm_placement_gfx1250 import first_chiplet

        from .ops import (
            attention_half_gfx1250,
            attention_wide_gfx1250,
            chiplets_gfx1250,
            exchange_gfx1250,
            global_attention_gfx1250,
            prefill_attention_gfx1250,
            prefill_attention_long_gfx1250,
            prefill_gemm_gfx1250,
            prefill_store_gfx1250,
            prefill_window_gfx1250,
            row_tiles_gfx1250,
            shared_fp8_gfx1250,
            window_attention_gfx1250,
        )
        from .ops.boundary_gfx1250 import (
            MAX_ROWS,
            WORLD,
            OneHopBoundary,
        )
        from .ops.attention_products_gfx1250 import AttentionProducts
        from .ops.gemm_gfx1250 import (
            MAX_ROWS_BESIDE,
            LayerTags,
            MarkedProjection,
            decode_gemm,
        )

        if on_gfx1250():
            first_chiplet()
        tp = get_tp_group()
        if (
            not on_gfx1250()
            or tp.world_size != WORLD
            or self.num_ubatches != 1
            or self.config.hidden_size != 8192
            or len(layers) < 2
        ):
            return False
        boundaries = [
            b for m in layers for b in (m.attn_boundary, m.ffn_boundary) if b is not None
        ]
        if boundaries and boundaries[0].one_hop is None:
            device = torch.device("cuda", torch.accelerator.current_device_index())
            comm = OneHopBoundary(tp.rank_in_group, tp.cpu_group, device)
            self.one_hop = comm
            tail.set_exchange(comm)
            tail.set_target(self)
            for b in boundaries:
                b.one_hop = comm
            for m in layers:
                if isinstance(m.feed_forward, ErgoMoE) and m.ffn_boundary is not None:
                    m.feed_forward.defer_routes = True
            columns = layers[0].attention.wqkv.weight.shape[0]
            tags = LayerTags(columns, device)
            windows = [m.attention for m in layers if m.attention.rotary_emb is not None]
            why = MarkedProjection.blocker(layers[0].attention.wqkv.weight)
            if not windows or windows[0] is not layers[0].attention or len(windows) % 2:
                why = f"{len(windows)} window layers"
            if why is None:
                marked = MarkedProjection(columns, device)
                windows[0].first = True
                for a in windows:
                    a.marked = marked
            else:
                logger.warning_once("Ergo attention waits for AITER's QKV: %s", why)
            whole = [m.attention for m in layers if m.attention.rotary_emb is None]
            range_blocker = None
            for a in whole:
                norms = a.q_norm.weight, a.k_norm.weight
                range_blocker = range_blocker or global_attention_gfx1250.fp16_blocker(
                    *norms, a.attn.impl.scale
                )
            a = layers[0].attention
            products = None
            if range_blocker:
                logger.warning_once(
                    "Ergo attention: no chain, whole-context layers by the stock kernels: %s",
                    range_blocker,
                )
            elif os.environ.get("VLLM_ERGO_ATTENTION_CHAIN") == "0":
                logger.info_once("Ergo attention: chain with marks is switched off")
            elif len(windows) % 2 or len(layers) % 2 or a.rotary_emb is None:
                logger.warning_once("Ergo attention: no chain, odd number of layers")
            elif not AttentionProducts.takes(a.wqkv.weight, a.wo.weight):
                shapes = tuple(a.wqkv.weight.shape), tuple(a.wo.weight.shape)
                logger.warning_once("Ergo attention: no chain for weights %s %s", *shapes)
            else:
                products = AttentionProducts(columns, a.q_size, device)
            matrix = prefill_gemm_gfx1250.PromptMatrix.of
            prefill_qkv = prefill_wo = None
            if os.environ.get("VLLM_ERGO_PREFILL_QKV") == "0":
                logger.info_once("Ergo prompt matrices: AITER's Triton kernel, as asked")
            else:
                prefill_qkv, no_qkv = matrix(a.wqkv.weight)
                prefill_wo, no_wo = matrix(a.wo.weight)
                say = logger.warning_once if no_qkv or no_wo else logger.info_once
                say(
                    "Ergo prompt matrices on AITER's FlyDSL kernel: QKV %s, output %s",
                    *(no_qkv or "on", no_wo or "on"),
                )
            sends = os.environ.get("VLLM_ERGO_OUTPUT_SENDS") != "0"
            half = wide = None
            if os.environ.get("VLLM_ERGO_ONE_LAUNCH") == "0":
                logger.info_once("Ergo window attention in one launch: switched off")
            elif sends and products is not None:
                refusal = attention_half_gfx1250.device_refusal(
                    current_platform.num_compute_units(device.index)
                )
                if refusal is not None:
                    raise RuntimeError(f"Ergo one-launch attention {refusal}")
                attention_half_gfx1250.prepare(device)
                half = attention_half_gfx1250.HandOver(
                    device, deadline=self.wait_deadline
                )
                self.left_counts = [half.left]
                if os.environ.get("VLLM_ERGO_WIDE_LAUNCH") == "0":
                    logger.info_once("Ergo window attention in one launch: to 16 rows only")
                else:
                    attention_wide_gfx1250.prepare(device)
                    wide = attention_wide_gfx1250.Notes(device)
                    self.left_counts.append(wide.left)
            for i, m in enumerate(layers):
                a, f = m.attention, m.feed_forward
                a.prefill_qkv = prefill_qkv
                a.decode_qkv = decode_gemm(a.wqkv.weight, comm)
                a.decode_wo = decode_gemm(a.wo.weight, comm)
                if not a.wo.reduce_results:
                    a.prefill_wo = prefill_wo
                if isinstance(f, ErgoMLP) and prefill_qkv is not None:
                    f.prefill, why = matrix(f.up.weight)
                    if f.down.weight.shape != f.up.weight.shape:
                        f.prefill, why = None, "two shapes"
                    logger.info_once("Ergo prompt matrices, dense layer: %s", why or "on")
                if a.decode_qkv and a.decode_wo:
                    a.tags, a.first = tags, i == 0
                    a.products = products
                    if m.attn_boundary is not None and sends:
                        a.sends = comm
                        if a.rotary_emb is not None:
                            a.half, a.wide = half, wide
                if (
                    self.config.local_attention_window == window_attention_gfx1250.WINDOW
                    and self.config.head_dim == 128
                    and a.wqkv.num_heads == 8 * a.wqkv.num_kv_heads
                    and not (range_blocker and a.rotary_emb is None)
                ):
                    a.fuse_attention()
                if isinstance(f, ErgoMoE):
                    f.prepare_shared_fp8()
                    router = decode_gemm(f.gate.weight, comm, MAX_ROWS_BESIDE)
                    if f.shared_fp8 is not None:
                        up = shared_fp8_gfx1250.SharedUp(f.shared_fp8, comm)
                        down = shared_fp8_gfx1250.SharedDown(f.shared_fp8, comm)
                        if router is None:
                            continue
                        f.decode_gemms = dict(up=up, router=router, down=down)
                        f.shared_up = shared_fp8_gfx1250.SharedUpParts(f.shared_fp8, comm)
                        logger.info_once(
                            "Ergo shared expert in MXFP8 beside other launches: %d rows",
                            f.shared_up.MAX_ROWS,
                        )
                        continue
                    gemms = dict(
                        up=decode_gemm(f.shared_up_proj.weight, comm),
                        router=router,
                        down=decode_gemm(f.shared_down_proj.weight, comm),
                    )
                    down = f.shared_down_proj.weight
                    if os.environ.get("VLLM_ERGO_SHARED_DOWN_72") == "0":
                        logger.info_once("Ergo shared down beside the experts' down: switched off")
                    elif row_tiles_gfx1250.SharedDown.takes(down):
                        gemms["down"] = row_tiles_gfx1250.SharedDown(down, comm)
                        logger.info_once(
                            "Ergo shared down beside the experts' down: %d rows",
                            row_tiles_gfx1250.MAX_ROWS,
                        )
                    f.decode_gemms = gemms if all(gemms.values()) else None
                    up = f.shared_up_proj.weight
                    if os.environ.get("VLLM_ERGO_SHARED_UP_72") == "0":
                        logger.info_once("Ergo shared up beside the exchange: 32 rows")
                    elif (
                        isinstance(gemms["down"], row_tiles_gfx1250.SharedDown)
                        and row_tiles_gfx1250.SharedUp.takes(up)
                    ):
                        f.shared_up = row_tiles_gfx1250.SharedUp(up, comm)
                        logger.info_once(
                            "Ergo shared up beside the exchange: %d rows",
                            f.shared_up.MAX_ROWS,
                        )
            if (
                self.sequence_parallel
                and not self.parallel_config.enable_eplb
                and self.max_num_tokens <= exchange_gfx1250.MAX_TOKENS
                and os.environ.get("VLLM_ERGO_PREFILL_EXCHANGE") != "0"
            ):
                self.exchange = exchange_gfx1250.PrefillExchange(
                    tp.rank_in_group, tp.cpu_group, device, self.max_num_tokens
                )
                self._prepare_beside(self.exchange)
                self._prepare_owned_matrix(self.exchange)
                if (
                    not self.ulysses_prefill
                    and "VLLM_RESIDUAL_SP_MIN_TOKENS" not in os.environ
                ):
                    self.sp_min_tokens = exchange_gfx1250.MIN_TOKENS
            chiplets_gfx1250.prepare(comm.device)
            window_attention_gfx1250.prepare(comm.device)
            global_attention_gfx1250.prepare(comm.device)
            prefill_attention_gfx1250.prepare(comm.device)
            prefill_attention_long_gfx1250.prepare(comm.device)
            prefill_store_gfx1250.prepare(comm.device)
            prefill_window_gfx1250.prepare(comm.device)
            logger.info_once("Ergo boundaries: one-hop exchange up to %d rows.", MAX_ROWS)
        return True

    def _prepare_owned_matrix(self, exchange) -> None:
        from .ops import exchange_gfx1250, owned_matrix_gfx1250

        attentions = [layer.attention for layer in self.layers]
        matrix = owned_matrix_gfx1250.OwnedMatrix()
        whys = [matrix.blocker(a.wo.weight) for a in attentions]
        why = "switched off" if not exchange.rows_sent else next(filter(None, whys), None)
        why = why or matrix.prepare(attentions[0].wo.weight)
        every: list = [None] * exchange_gfx1250.WORLD
        dist.all_gather_object(every, why, group=exchange.cpu_group)
        if any(every):
            exchange.rows_sent = False
            level = logger.info if every == ["switched off"] * len(every) else logger.warning
            level("Ergo output matrix: the exchange carries its rows: %s", every)
            return
        for a in attentions:
            a.owned_wo = matrix
        logger.info_once(
            "Ergo output matrix: stores the rows of prompt steps from %d rows on with their "
            "owners; VLLM_ERGO_MATRIX_SENDS=0: the exchange carries them.",
            exchange_gfx1250.ROWS_MIN_TOKENS,
        )

    def _prepare_beside(self, exchange) -> None:
        if not exchange.few:
            return
        from .ops.beside_gemm_gfx1250 import BesideGemm

        device = exchange.device
        qkv = BesideGemm(2560, device)
        reasons = [qkv.blocker(layer.attention.wqkv.weight) for layer in self.layers]
        every: list = [None] * dist.get_world_size(exchange.cpu_group)
        why = next((r for r in reasons if r is not None), None)
        dist.all_gather_object(every, why, group=exchange.cpu_group)
        if any(every):
            logger.warning("Ergo prefill: nothing beside the exchange: %s", every)
            exchange.few = False
            return
        for layer in self.layers:
            layer.attention.beside_qkv = qkv

    def _prepare_boundaries(self) -> None:
        layers = [m for m in self.layers if m.attn_boundary or m.ffn_boundary]
        if not layers or (layers[0].attn_boundary or layers[0].ffn_boundary).comms:
            return  # off, or a reload
        for layer in layers:
            ffn = layer.feed_forward
            if isinstance(ffn, ErgoMoE) and ffn.experts._fused_output_is_reduced:
                # An experts kernel that reduces its own output has no partial.
                if ROUTES.on("ergo_boundary_ffn"):
                    ROUTES.fail("ergo_boundary_ffn", "the experts reduce their output")
                if self.sequence_parallel:
                    logger.warning_once(
                        "Ergo sequence parallelism disabled: the "
                        "experts reduce their output"
                    )
                    self.sequence_parallel = self.ulysses_prefill = False
                    for m in self.layers:
                        m.attention.ulysses = False
                        m.attention.ulysses_weights = None
                ffn.experts.routed_experts.moe_config.skip_final_all_reduce = False
                ffn.shared_down_proj.reduce_results = True
                layer.ffn_boundary = None
        if self._prepare_one_hop(layers):
            return
        layers = [
            m
            for m in layers
            if any(
                b is not None and ROUTES.on(b.route)
                for b in (m.attn_boundary, m.ffn_boundary)
            )
        ]
        if not layers:
            return  # only sequence parallelism defers the reductions
        from amd_kernels.norm import prepare_ergo_boundary_comm

        tp = get_tp_group()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        comms = []
        for _ in range(self.num_ubatches):
            comm = prepared(
                "ergo_boundary",
                prepare_ergo_boundary_comm(
                    tp.rank_in_group,
                    tp.cpu_group,
                    device,
                    hidden=self.config.hidden_size,
                ),
            )
            if comm is None:
                # The boundaries keep reducing the partials on the stock path.
                return
            comms.append(comm)
        for layer in layers:
            for boundary in (layer.attn_boundary, layer.ffn_boundary):
                if boundary is not None and ROUTES.on(boundary.route):
                    boundary.comms = comms
        self._warm_up_boundaries(layers[-1])

    @torch.inference_mode()
    def _warm_up_boundaries(self, layer: ErgoDecoderLayer) -> None:
        """Compile every variant the routes run (collective: every rank makes
        the same calls) before graph capture."""
        hidden = self.config.hidden_size
        weight = layer.post_ffn_norm.weight
        for boundary in (layer.attn_boundary, layer.ffn_boundary):
            if boundary is None or not boundary.comms:
                continue
            for comm in boundary.comms:
                # Below and from the combined variant's first row count.
                for rows, with_shared in ((1, False), (1, True), (32, True)):
                    x = torch.zeros(
                        rows, hidden, dtype=torch.bfloat16, device=weight.device
                    )
                    residual = torch.zeros(
                        rows, hidden, dtype=torch.float32, device=weight.device
                    )
                    comm.allreduce_residual_norm(
                        x,
                        residual,
                        weight,
                        weight,
                        weight,
                        weight,
                        1e-6,
                        x.clone() if with_shared else None,
                        weight if with_shared else None,
                    )
        torch.accelerator.synchronize()

    def _prepare_vocab_table(self) -> None:
        from amd_kernels.embedding.vocab_embed_rmsnorm_f32_h8192 import (
            VocabTable,
            warmup_vocab_embed_rmsnorm,
        )

        shard = self.embed_tokens.weight.data
        vocab = self.config.vocab_size
        if self.vocab_table is None:
            if shard.shape[0] * get_tensor_model_parallel_world_size() != vocab:
                ROUTES.fail("ergo_vocab_embed", "padded vocabulary shards")
                self.use_vocab_table = False
                return
            table = tensor_model_parallel_all_gather(shard.contiguous(), dim=0)
            self.vocab_table = VocabTable(table)
        else:
            self.vocab_table.table.copy_(
                tensor_model_parallel_all_gather(shard.contiguous(), dim=0)
            )
        norm = self.layers[0].attention_norm
        warmup_vocab_embed_rmsnorm(self.vocab_table, norm.weight, norm.variance_epsilon)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _staging(
        self, num_tokens: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """This micro-batch's rows of the aux buffer and, under DBO, of the
        output buffer (`ergo_aux_staging`); None where they do not hold it."""
        start = dbo_current_ubatch_token_offset()
        if not self.use_aux_staging or start + num_tokens > self.max_num_tokens:
            return None, None
        width = len(self.aux_hidden_state_layers) * self.config.hidden_size
        # Allocated at the first eager forward that needs them (the profile
        # run), never under graph capture.
        if not torch.cuda.is_current_stream_capturing():
            new = functools.partial(
                torch.empty, dtype=self.dtype, device=self.norm.weight.device
            )
            if width and (
                self.aux_staging is None or self.aux_staging.shape[1] != width
            ):
                self.aux_staging = new(self.max_num_tokens, width)
            if self.num_ubatches > 1 and self.final_staging is None:
                self.final_staging = new(self.max_num_tokens, self.config.hidden_size)
        rows = slice(start, start + num_tokens)
        aux = self.aux_staging
        final = self.final_staging if dbo_enabled() else None
        return (
            aux[rows] if width and aux is not None and aux.shape[1] == width else None,
            None if final is None else final[rows],
        )

    def validate_weight_reload(self) -> None:
        """Refuses a reload before any weight is written (`reload_weights`
        resets the layers before it calls `load_weights`)."""
        if self.moves is not None:
            raise NotImplementedError(
                "Ergo expert moves (VLLM_ERGO_MOVES): a weight reload would put experts "
                "into the places of the first load"
            )
        if self.mono is not None:
            # built after the first load (`ErgoMonoModelState`)
            raise NotImplementedError(
                "Ergo --monokernel keeps copies of weights it derives once "
                "after loading (the MXFP8 shared expert, TP-sharded experts); "
                "reloading or updating weights (e.g. for RL) is not supported. "
                "--monokernel refuses a weight-transfer config at startup; "
                "restart the engine (without --monokernel to update weights)."
            )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        read: "read_rows.ReadRows | None" = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if self.one_hop is not None:
            from .ops.chiplets_gfx1250 import let_all_chiplets_overlap

            self.one_hop.new_step()
            let_all_chiplets_overlap(positions.device)
        num_tokens = positions.shape[-1]
        if inputs_embeds is None and self.vocab_table is not None:
            from amd_kernels.embedding.vocab_embed_rmsnorm_f32_h8192 import (
                vocab_embed_rmsnorm,
            )

            # amd_kernels route `ergo_vocab_embed`
            norm = self.layers[0].attention_norm
            residual, hidden_states = vocab_embed_rmsnorm(
                input_ids, self.vocab_table, norm.weight, norm.variance_epsilon
            )
        elif inputs_embeds is None and self.embed_table is not None:
            from .ops.embed_gfx1250 import embed_norm

            norm = self.layers[0].attention_norm
            residual, hidden_states = embed_norm(
                input_ids, self.embed_table, norm.weight, norm.variance_epsilon
            )
        else:
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            residual = inputs_embeds.float()
            hidden_states = self.layers[0].attention_norm(residual).to(self.dtype)
        for left in self.left_counts:
            left.report()
        aux_rows, out_rows = self._staging(num_tokens)
        if aux_rows is None and self.aux_buffer is not None:
            if num_tokens <= self.aux_buffer.shape[0]:
                aux_rows = self.aux_buffer[:num_tokens]
        sequence_parallel = is_sequence_parallel_active(
            self.sequence_parallel, num_tokens, self.sp_min_tokens
        )
        exchange = self.exchange
        if exchange is not None and torch.cuda.is_current_stream_capturing():
            sequence_parallel = False
        if (
            not sequence_parallel
            or exchange is None
            or self.ulysses_prefill
            or not exchange.serves(num_tokens)
            or not all(
                m.feed_forward.joint_partials
                for m in self.layers
                if isinstance(m.feed_forward, ErgoMoE)
            )
        ):
            exchange = None
        if exchange is not None:
            exchange.begin(num_tokens)
        if sequence_parallel:
            residual = sp_shard(residual)
            if exchange is None:
                hidden_states = sp_shard(hidden_states)
        aux_hidden_states: list[torch.Tensor] = []
        hidden = self.config.hidden_size
        taps: list[torch.Tensor] | None = None
        short = read is not None and exchange is not None
        short = short and self.layers[-1].attention.serves_stored()
        if self.gather_taps and aux_rows is not None and not sequence_parallel:
            if aux_rows.data_ptr() == self.aux_buffer.data_ptr():
                taps = []
        for layer_id, layer in enumerate(self.layers):
            # The aux state of layer i is the output of layer i - 1.
            if layer_id in self.aux_hidden_state_layers:
                if sequence_parallel:
                    aux = sp_all_gather(residual.to(self.dtype))[:num_tokens]
                    if aux_rows is not None:
                        j = len(aux_hidden_states)
                        aux = aux_rows[:, j * hidden : (j + 1) * hidden].copy_(aux)
                    aux_hidden_states.append(aux)
                elif aux_rows is None:
                    aux_hidden_states.append(residual.to(self.dtype))
                elif taps is not None:
                    j = len(taps)
                    taps.append(residual)
                    aux_hidden_states.append(aux_rows[:, j * hidden : (j + 1) * hidden])
                else:
                    # amd_kernels route `ergo_aux_staging`
                    j = len(aux_hidden_states)
                    aux = aux_rows[:, j * hidden : (j + 1) * hidden]
                    aux_hidden_states.append(store_aux_hidden_state(residual, aux))
                if exchange is not None:
                    exchange.settle()
            last = layer_id + 1 == len(self.layers)
            next_norm = self.norm if last else self.layers[layer_id + 1].attention_norm
            if last and short:
                logger.info_once("Ergo last layer: only the rows that are read")
                rows = layer.forward_read_rows(residual, hidden_states, next_norm, read)
                hidden_states = torch.empty_like(hidden_states)
                if read.unread is not None:
                    hidden_states.index_fill_(0, read.unread, 0)
                if rows is not None:
                    hidden_states.index_copy_(0, read.rows, rows)
                break
            if exchange is not None:
                residual, hidden_states = layer.forward_exchange(
                    positions, residual, hidden_states, next_norm, exchange
                )
                continue
            # Under DBO the micro-batches' outputs land in one buffer.
            residual, hidden_states = layer(
                positions,
                residual,
                hidden_states,
                next_norm,
                out_rows if last and not sequence_parallel else None,
                sequence_parallel,
            )
        if taps:
            from .ops.taps_gfx1250 import gather

            gather(taps, aux_rows, beside=True)
        if sequence_parallel:
            if exchange is None:
                hidden_states = sp_all_gather(hidden_states)[:num_tokens]
            elif out_rows is None and not short:
                hidden_states = hidden_states.clone()
            if out_rows is not None:
                hidden_states = out_rows.copy_(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


def store_aux_hidden_state(residual: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """`out = residual.to(out.dtype)` into a column slice of the aux buffer."""
    if residual.shape[0] >= AUX_STORE_KERNEL_MIN_ROWS:
        from amd_kernels.decoder.aux_hidden_store_bf16_h8192 import (
            aux_hidden_store,
        )

        return aux_hidden_store(residual, out)
    return out.copy_(residual)


@functools.cache
def _mono_model_state_cls(mono: type, base: type) -> type:
    """The mono's model state on top of the routes' (the DSpark drafter routes'
    warm-up and health check): both extend DefaultModelState."""
    return type("ErgoMonoRocmModelState", (mono, base), {})


class ErgoForCausalLM(nn.Module, SupportsEagle3, MixtureOfExperts):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "tok_embeddings.": "model.embed_tokens.",
            "layers.": "model.layers.",
            "norm.": "model.norm.",
            "output.": "lm_head.",
        },
        orig_to_new_suffix={
            ".gate_kernel": ".gate.weight",
            ".shared_up_proj": ".shared_up_proj.weight",
            ".shared_down_proj": ".shared_down_proj.weight",
            ".expert_output_norm.scale": (
                ".experts.routed_experts.expert_output_norm_scale"
            ),
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.use_mono = vllm_config.kernel_config.monokernel
        if self.use_mono:
            from .mono.runtime import config_refusals

            if reasons := config_refusals(vllm_config):
                raise ValueError("Ergo --monokernel: " + "; ".join(reasons))
        self.model = ErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        if self.use_mono:
            from .mono.runtime import expert_refusals

            # before the weights load
            if reasons := expert_refusals(self.model):
                raise ValueError("Ergo --monokernel: " + "; ".join(reasons))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}lm_head",
        )
        install_lm_head_method(self.lm_head)
        spec = vllm_config.speculative_config
        if spec is not None and spec.method == "dspark" and spec_routes.routes():
            # The draft loads after this target: build it with the drafter
            # routes.
            register_drafter()
        self.shard_tail = not self.use_mono and tail.supported(vllm_config)
        if self.shard_tail:
            tail.register_drafter()
        self.logits_processor = LogitsProcessor(config.vocab_size)

        moe_ffns = [m for m in self.modules() if isinstance(m, ErgoMoE)]
        self.moe_layers = [m.experts for m in moe_ffns]
        example = moe_ffns[0]
        self.num_moe_layers = len(moe_ffns)
        self.num_expert_groups = 1
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_logical_experts
        # The shared expert is never a routed (EPLB) expert slot.
        self.num_shared_experts = 0
        self.num_redundant_experts = example.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        raise NotImplementedError("Ergo does not support elastic EP.")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        read_rows: "read_rows.ReadRows | None" = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        rows = positions.shape[-1]
        with stamp(rows, rows >= self.model.sp_min_tokens):
            return self.model(input_ids, positions, inputs_embeds, read_rows)

    def get_model_state_cls(self):
        # the DSpark drafter routes' warm-up and health check (see akr_spec)
        base = model_state_cls()
        if moves.enabled() and not self.shard_tail:
            logger.warning("Ergo expert moves: off, they need the tail on shards")
        if not self.use_mono:
            base = read_rows.model_state_cls(base)
            return tail.model_state_cls(base) if self.shard_tail else base
        from .mono.runtime import ErgoMonoModelState

        return _mono_model_state_cls(ErgoMonoModelState, base)

    def prefill_warmup_sizes(self, max_tokens: int) -> list[int]:
        from .ops.exchange_gfx1250 import CODES_MIN_TOKENS

        sizes = {2**i for i in range(max_tokens.bit_length())}
        sizes |= {2**i - 1 for i in range(11, max_tokens.bit_length())}
        sizes |= {self.model.sp_min_tokens - 1, max_tokens, EXPERT_UP_MIN_ROWS - 1}
        sizes |= {(DISPATCH_MAX_ROWS >> i) - 1 for i in range(5)}
        sizes |= {CODES_MIN_TOKENS - 16, CODES_MIN_TOKENS - 1}
        sizes = {n for n in sizes if 0 < n <= max_tokens}
        return sorted(sizes | self._other_gemm_ranges(sizes, max_tokens))

    def _other_gemm_ranges(self, sizes: set[int], max_tokens: int) -> set[int]:
        from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

        layer = self.model.layers[self.model.start_layer]
        shapes = {p.shape for p in layer.parameters() if p.dtype == torch.bfloat16}
        missed = set()
        for n, k in (shape for shape in shapes if len(shape) == 2):

            def tile(m: int) -> str:
                config, _ = get_gemm_config("GEMM-A16W16", m, n, k, backend="gluon")
                return repr(config)

            seen = {tile(m) for m in sizes}
            for m in range(max_tokens, 0, -1):
                if (t := tile(m)) not in seen:
                    seen.add(t)
                    missed.add(m)
        layers = (m.feed_forward for m in self.model.layers)
        if any(getattr(f, "shared_fp8", None) is not None for f in layers):
            missed |= sizes_of_all_tiles(max_tokens)
        return missed

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of `compute_logits`, not gathered."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    @staticmethod
    def _transpose_in_out(
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        # The router and shared-expert weights are stored `[in, out]`.
        for name, weight in weights:
            if name.endswith((".gate_kernel", ".shared_up_proj", ".shared_down_proj")):
                weight = weight.t()
            yield name, weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self.model.validate_weight_reload()
        return AutoWeightsLoader(self).load_weights(
            self._transpose_in_out(weights), mapper=self.hf_to_vllm_mapper
        )
