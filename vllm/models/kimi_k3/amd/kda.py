# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from types import SimpleNamespace

import torch
from einops import rearrange
from torch import nn

from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import divide, tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_num_speculative_blocks,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention

# Generic KDA helpers, shared with Kimi-Linear. They are neither ROCm- nor
# K3-specific, so they are imported rather than duplicated. (nvidia/kda.py keeps
# its own copies; duplicating here instead would be a one-line change.)
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    _KDA_GATE_LOGBOUND_MIN,
    _KimiGDNMergedColumnParallelLinear,
    _make_fused_conv1d_weight_loader,
    a_log_weight_loader,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.kimi_k3.amd.kda_metadata import (
    PREFILL_CONV_BLOCK_M,
    KimiK3ROCmKDABackend,
)
from vllm.models.kimi_k3.amd.ops.kda_checkpoint import (
    KimiK3ROCmKDAPrefillCheckpointExporter,
)
from vllm.models.kimi_k3.amd.ops.kda_chunk import (
    KDA_CHECKPOINT_ALIGNMENT,
    is_fused_kda_chunk_supported,
)
from vllm.models.kimi_k3.amd.ops.kda_decode import (
    is_fused_kda_decode_supported,
)
from vllm.models.kimi_k3.amd.ops.kda_prefill import chunk_kda_prefill
from vllm.models.kimi_k3.amd.ops.third_party.kda import (
    fused_recurrent_kda,
    fused_recurrent_kda_packed_decode,
)
from vllm.platforms.rocm import on_gfx1250
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

logger = init_logger(__name__)

# True: the HIP kernel of the prefill convolution also runs with speculative decoding.
KDA_CONV_WITH_DRAFTS = os.environ.get("VLLM_ROCM_KDA_CONV_WITH_DRAFTS", "0") == "1"
# True: the HIP decode kernel runs without the option rocm_kda_decode_monokernel, in
# steps without prefill. A call that it does not take goes to the AITER kernel.
KDA_DECODE_HIP = os.environ.get("VLLM_ROCM_KDA_DECODE_HIP", "0") == "1"
# True: the HIP decode kernel also takes the leading draft rows of steps with prefill.
KDA_DECODE_HIP_MIXED = os.environ.get("VLLM_ROCM_KDA_DECODE_HIP_MIXED", "0") == "1"
# True: with rocm_kda_decode_monokernel, the persistent kernel only runs for steps
# whose MoE layers run on rocm_latent_moe_monokernel. The others take the core kernel.
KDA_PERSIST_WITH_MOE = os.environ.get("VLLM_ROCM_KDA_PERSIST_WITH_MOE", "0") == "1"


class _NotCovered(Exception):
    """The HIP decode kernel does not take this call. Nothing was launched."""


def _refuse(*args) -> None:
    raise _NotCovered


class KimiK3DeltaAttention(GatedDeltaNetAttention):
    def get_attn_backend(self) -> type[AttentionBackend]:
        return KimiK3ROCmKDABackend

    def get_state_dtype(self) -> tuple[torch.dtype, torch.dtype]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def get_cache_checkpoint_alignment(self) -> int | None:
        # Only the fused path exports the checkpoint snapshots. AITER's
        # chunk_kda cannot, so the gluon backend hands the steps that carry a
        # checkpoint to the fused kernel when the build has it.
        can_checkpoint = (
            self.use_prefill_checkpoint
            and (self.kda_prefill_backend in ("fused", "gluon"))
            and self.use_safe_gate
        )
        return KDA_CHECKPOINT_ALIGNMENT if can_checkpoint else None

    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__(config, vllm_config, prefix)

        kda_config = config.linear_attn_config  # type: ignore[attr-defined]
        assert kda_config is not None, "linear_attn_config must be set"
        assert kda_config.get("use_full_rank_gate", False), (
            "KimiK3DeltaAttention requires use_full_rank_gate; the low-rank "
            "gate path belongs to the shared Kimi-Linear layer."
        )

        self.head_dim = kda_config["head_dim"]
        self.num_heads = kda_config["num_heads"]
        assert self.num_heads % self.tp_size == 0
        self.local_num_heads = divide(self.num_heads, self.tp_size)

        self.projection_size = self.head_dim * self.num_heads
        self.local_projection_size = divide(self.projection_size, self.tp_size)
        self.conv_size = kda_config["short_conv_kernel_size"]

        self._fused_qkv_conv_fn = None
        if rocm_aiter_ops.is_enabled():
            from aiter.ops.triton.gated_delta_net import (
                causal_conv1d_split_qkv_triton_tile_fn,
            )

            self._fused_qkv_conv_fn = causal_conv1d_split_qkv_triton_tile_fn
            from vllm.models.kimi_k3.amd.hip_kernels import hip_kernel

            # Prefill uses only the first entries of the conv state, not those of
            # the speculative tokens.
            if (not self.num_spec or KDA_CONV_WITH_DRAFTS) and (
                kernel := hip_kernel("kda_conv")
            ) is not None:
                self._fused_qkv_conv_fn = kernel.causal_conv1d_split_qkv

        # Keep f_a before the narrow beta shard, then pad each TP-local row to
        # select the aligned BF16 GEMM path. The padding also avoids an Inductor
        # correctness issue seen with the row-strided G view.
        qkvg_output_sizes = [self.projection_size] * 4
        in_proj_output_sizes = qkvg_output_sizes + [self.head_dim, self.num_heads]
        local_output_size = (
            4 * self.local_projection_size + self.head_dim + self.local_num_heads
        )
        self.in_proj_padding = -local_output_size % 16

        self.in_proj_qkvgfab = _KimiGDNMergedColumnParallelLinear(
            self.hidden_size,
            in_proj_output_sizes,
            replicated_shard_id=4,
            tp_size=self.tp_size,
            padding_size=self.in_proj_padding,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_qkvgfab",
        )

        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            self.projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_projection_size, dtype=torch.float32)
        )
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        # One packed parameter and cache let decode run a single conv update.
        # Prefill slices them back into Q/K/V to obtain dense outputs cheaply.
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=3 * self.projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        delattr(self.conv1d.weight, "weight_loader")
        # ROCm can fuse the whole decode step (conv + recurrence + gated norm)
        # into one kernel, which wants a width-major fp32 conv weight staged at
        # load time. Everything else keeps the [channel, width] layout.
        conv_state_dtype, recurrent_state_dtype = self.get_state_dtype()
        # AITER's Gluon kernels currently require FP32 recurrent states.
        self.use_aiter_decode = recurrent_state_dtype == torch.float32 and bool(
            rocm_aiter_ops.is_kda_gluon_decode_available()
        )
        self.aiter_supports_strided_state = False
        if self.use_aiter_decode:
            from aiter.ops.triton.attention.kda import fused_recurrent_kda as aiter_kda

            self.aiter_supports_strided_state = bool(
                getattr(aiter_kda, "supports_unaligned_state_stride", False)
            )
        # Without the strided-state flag AITER cannot read the packed DSA
        # cache's recurrent states; the HIP kernel honours the slot stride.
        use_hip_decode = (
            not self.use_aiter_decode or not self.aiter_supports_strided_state
        ) and is_fused_kda_decode_supported(
            self.local_num_heads,
            self.head_dim,
            self.conv_size,
            self.num_spec,
            vllm_config.model_config.dtype,
            conv_state_dtype,
            recurrent_state_dtype,
        )
        if use_hip_decode:
            logger.info_once("Fused KDA decode kernel (conv+KDA+norm) is enabled.")
        # --use-replayssm: spec verify stores one state slab plus per-token (a, k, err)
        # records; the next verify replays the accepted ones (aiter cache_state_updates)
        self.use_kda_replay = (
            vllm_config.cache_config.use_replayssm and self.num_spec > 0
        )
        if self.use_kda_replay:
            if not self.use_aiter_decode:
                raise ValueError(
                    "--use-replayssm on ROCm Kimi-K3 needs the AITER Gluon KDA decode "
                    "(gfx950/gfx1250) with an fp32 recurrent state"
                )
            logger.info_once("Kimi-K3 KDA ReplaySSM: AITER cache_state_updates verify.")
        # records sit at i_v * (2K + BV) per head: pin BV so every bucket (fused
        # spec-only and mixed-batch verifies, align commit) reads one layout
        self.kda_replay_config = (
            {"BV": self.head_dim, "num_warps": 4} if self.use_kda_replay else None
        )
        # Opt-in: (a, k, err) replay records keyed by request state index, outside
        # the KV cache (get_mamba_num_speculative_blocks gives no draft blocks)
        kda_replay_records = None
        if self.use_kda_replay and get_mamba_num_speculative_blocks(vllm_config) == 0:
            kda_replay_records = torch.zeros(
                vllm_config.scheduler_config.max_num_seqs,
                self.local_num_heads,
                self.num_spec,
                3 * self.head_dim,
                dtype=torch.float32,
                device=self.conv1d.weight.device,
            )
        self.register_buffer("kda_replay_records", kda_replay_records, persistent=False)
        decode_conv1d_weight = None
        if use_hip_decode or self.use_aiter_decode:
            decode_conv1d_weight = torch.empty(
                3,
                self.conv_size,
                self.local_projection_size,
                dtype=self.conv1d.weight.dtype,
                device=self.conv1d.weight.device,
            )
        self.register_buffer(
            "decode_conv1d_weight", decode_conv1d_weight, persistent=False
        )
        conv1d_weight_loader = _make_fused_conv1d_weight_loader(
            [self.projection_size] * 3,
            self.tp_size,
            self.tp_rank,
        )
        set_weight_attrs(self.conv1d.weight, {"weight_loader": conv1d_weight_loader})

        self.A_log = nn.Parameter(
            torch.empty(self.local_num_heads, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": a_log_weight_loader(0)})

        self.gate_lower_bound: float | None = kda_config.get("gate_lower_bound", None)
        if self.gate_lower_bound is not None:
            assert _KDA_GATE_LOGBOUND_MIN <= self.gate_lower_bound < 0, (
                "KDA gate lower bound must be in "
                f"[{_KDA_GATE_LOGBOUND_MIN}, 0). "
                f"Got {self.gate_lower_bound}."
            )
        self.use_safe_gate = self.gate_lower_bound is not None

        additional_config = vllm_config.additional_config
        backend = (
            additional_config.get("kda_prefill_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto"
        )
        assert backend in ("auto", "triton", "fused"), (
            "The ROCm Kimi-K3 KDA prefill backend must be one of "
            f"'auto', 'triton' or 'fused', got {backend!r}."
        )
        if backend == "fused" and not is_fused_kda_chunk_supported():
            raise RuntimeError(
                "The fused KDA chunk kernel requires gfx950 and a build that "
                "includes it."
            )
        self.kda_prefill_backend = backend
        if backend == "auto":
            if (
                recurrent_state_dtype == torch.float32
                and self.use_safe_gate
                and rocm_aiter_ops.is_kda_gluon_prefill_available()
            ):
                self.kda_prefill_backend = "gluon"
            elif is_fused_kda_chunk_supported():
                self.kda_prefill_backend = "fused"
            else:
                self.kda_prefill_backend = "triton"
        logger.info_once("Kimi-K3 KDA prefill backend: %s", self.kda_prefill_backend)
        # TODO: Remove the extra config arg once tested
        self.use_prefill_checkpoint = (
            additional_config.get("kda_prefill_checkpoint", True)
            if isinstance(additional_config, dict)
            else True
        )
        if (
            vllm_config.cache_config.enable_prefix_caching
            and self.get_cache_checkpoint_alignment() is not None
        ):
            logger.info_once("Kimi-K3 KDA prefill checkpoint enabled.")
        self._checkpoint_exporter = KimiK3ROCmKDAPrefillCheckpointExporter(
            state_len=self.conv_size - 1
        )

        self.o_norm = FusedRMSNormGated(self.head_dim, activation="sigmoid")
        decode_norm_weight = None
        if use_hip_decode:
            # Upcast once at load time; a BF16 norm weight slows the fused
            # decode kernel's epilogue.
            decode_norm_weight = torch.empty(
                self.head_dim,
                dtype=torch.float32,
                device=self.o_norm.weight.device,
            )
        self.register_buffer("decode_norm_weight", decode_norm_weight, persistent=False)
        self.o_proj = RowParallelLinear(
            self.projection_size,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Opt-in gfx1250 K3.1 decode monokernel (f_b_proj + conv + recurrence + norm)
        # plus true 1-launch persistent FlyDSL monokernel (in_proj + kda_core + o_proj)
        self._kda_mono = None
        self._kda_persist = None
        self._kda_mixed = None
        self._kda_mono_is_hip = False
        use_mono = vllm_config.kernel_config.rocm_kda_decode_monokernel
        if (
            (use_mono or KDA_DECODE_HIP or KDA_DECODE_HIP_MIXED)
            and on_gfx1250()
            and self.use_aiter_decode
            and self.use_safe_gate
            and self.conv1d.bias is None
            and self.decode_conv1d_weight is not None
            and self.f_b_proj.bias is None
            and self.hidden_size == 7168
            and self.head_dim == 128
            and self.conv_size == 4
            and conv_state_dtype == torch.bfloat16
            and vllm_config.model_config.dtype == torch.bfloat16
        ):
            from vllm.models.kimi_k3.amd.kda_mono import (
                MAX_DECODE_TOKENS,
                MAX_PERSIST_TOKENS,
                MAX_TOKENS_PER_SEQ,
                is_kda_persist_available,
                load_kda_mono,
                load_kda_persist,
            )

            kernel = None
            if KDA_DECODE_HIP or KDA_DECODE_HIP_MIXED or KDA_PERSIST_WITH_MOE:
                from vllm.models.kimi_k3.amd.hip_kernels import hip_kernel

                kernel = hip_kernel("kda_decode")
            if kernel is not None:
                core = kernel.wrap(SimpleNamespace(kda_mono_core=_refuse)).kda_mono_core
                if KDA_DECODE_HIP_MIXED:
                    self._kda_mixed = core
                if KDA_DECODE_HIP and not use_mono:
                    self._kda_mono = SimpleNamespace(kda_mono_core=core)
                    self._kda_mono_is_hip = True
            if use_mono:
                self._kda_mono = load_kda_mono()  # wrapped by the same HIP kernel
                self._kda_mono_is_hip = kernel is not None
            self._kda_mono_max_m = MAX_DECODE_TOKENS
            self._kda_mono_max_t = MAX_TOKENS_PER_SEQ
            self._kda_mono_none = torch.empty(0, dtype=torch.int32)
            self._kda_mono_none_f32 = torch.empty(0, dtype=torch.float32)
            if self._kda_mono is not None:
                logger.info_once(
                    "Kimi-K3.1 KDA decode monokernel (gfx1250) is enabled."
                )
            persist_max_rows = None
            if KDA_PERSIST_WITH_MOE:
                kcfg = vllm_config.kernel_config
                persist_max_rows = (
                    kcfg.rocm_latent_moe_monokernel_max_tokens
                    if kcfg.rocm_latent_moe_monokernel
                    else 0
                )
            if (
                use_mono
                and persist_max_rows != 0
                and self.local_num_heads == 24
                and self.in_proj_qkvgfab.bias is None
                and self.o_proj.bias is None
                and is_kda_persist_available()
            ):
                self._kda_persist = load_kda_persist()
                self._kda_persist_max_m = MAX_PERSIST_TOKENS
                # Rows of the step with padding, as the MoE layers count them
                self._kda_persist_max_rows = persist_max_rows
                logger.info_once(
                    "Kimi-K3.1 persistent FlyDSL KDA decode monokernel "
                    "(gfx1250, 1-launch in_proj+kda_core+o_proj, M<=%d) is enabled.",
                    self._kda_persist_max_m,
                )

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        if self.decode_conv1d_weight is not None:
            self.decode_conv1d_weight.copy_(
                self.conv1d.weight.view(
                    3, self.local_projection_size, self.conv_size
                ).transpose(1, 2)
            )
        if self.decode_norm_weight is not None:
            self.decode_norm_weight.copy_(self.o_norm.weight)

    def rearrange_mixed_qkv(
        self, mixed_qkv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = mixed_qkv.shape[0]
        qkv = mixed_qkv.view(seq_len, 3, self.local_num_heads, self.head_dim)
        # Materialize all three row-strided inputs with one token-major to
        # QKV-major permutation. Each unbound tensor is then contiguous.
        qkv = qkv.permute(1, 0, 2, 3).contiguous().unsqueeze(1)
        return qkv.unbind(0)

    def get_input_quant_key(self) -> QuantKey | None:
        return get_input_quant_key(self.in_proj_qkvgfab)

    def forward(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        positions: torch.Tensor,
        skip_o_proj: bool = False,
    ) -> torch.Tensor:
        # Not in a prefill graph: it replays any batch, so the choice between this
        # launch and the path below cannot be recorded.
        if (
            self._kda_persist is not None
            and isinstance(hidden_states, torch.Tensor)
            and not in_piecewise_cudagraph()
            and (
                self._kda_persist_max_rows is None
                or hidden_states.shape[0]
                <= min(self._kda_persist_max_rows, self._kda_persist_max_m)
            )
        ):
            persist_out = self._forward_persist(hidden_states, skip_o_proj=skip_o_proj)
            if persist_out is not None:
                if skip_o_proj:
                    return persist_out
                if self.o_proj.reduce_results and self.o_proj.tp_size > 1:
                    persist_out = tensor_model_parallel_all_reduce(persist_out)
                return persist_out

        projected_qkvgfab = self.in_proj_qkvgfab(hidden_states)[0]
        num_tokens = projected_qkvgfab.shape[0]

        split_sizes = [
            3 * self.local_projection_size,
            self.local_projection_size,
            self.head_dim,
            self.local_num_heads,
        ]
        if self.in_proj_padding:
            split_sizes.append(self.in_proj_padding)
        projected = projected_qkvgfab.split(split_sizes, dim=-1)
        mixed_qkv, g_proj_states, f_a, beta = projected[:4]

        # With the monokernel on, f_b_proj runs inside it (or in _forward's fallback)
        g1 = None
        heads = self.local_num_heads, self.head_dim
        if self._kda_mono is None:
            g1 = self.f_b_proj(f_a)[0].reshape(1, num_tokens, *heads)
        beta = beta.unsqueeze(0)
        g2 = g_proj_states.reshape(num_tokens, *heads)

        core_attn_out = torch.empty(
            (1, num_tokens, *heads),
            dtype=projected_qkvgfab.dtype,
            device=projected_qkvgfab.device,
        )

        self._forward(
            mixed_qkv=mixed_qkv,
            g1=g1,
            g2=g2,
            beta=beta,
            core_attn_out=core_attn_out,
            projected=(
                projected_qkvgfab if g1 is None or self._kda_mixed is not None else None
            ),
        )
        core_attn_out = core_attn_out.reshape(num_tokens, self.local_projection_size)
        if skip_o_proj:
            return core_attn_out.contiguous()
        return self.o_proj(core_attn_out)[0]

    def _persist_inputs(self, m: GDNAttentionMetadata, n: int) -> dict | None:
        """Weights, states and step metadata for the persistent kernels, or None if
        one of them does not fit."""
        spec = m.spec_sequence_masks is not None
        w_in = getattr(self.in_proj_qkvgfab, "weight", None)
        w_fb = getattr(self.f_b_proj, "weight", None)
        w_o = getattr(self.o_proj, "weight", None)
        if (
            w_in is None
            or w_fb is None
            or w_o is None
            or not (w_in.is_cuda and w_fb.is_cuda and w_o.is_cuda)
            or w_in.dtype != torch.bfloat16
            or w_fb.dtype != torch.bfloat16
            or w_o.dtype != torch.bfloat16
            or not (
                w_in.is_contiguous() and w_fb.is_contiguous() and w_o.is_contiguous()
            )
            or w_in.shape != (self._kda_persist.N_IN, self.hidden_size)
            or w_fb.shape != (self.local_projection_size, self.head_dim)
            or w_o.shape != (self.hidden_size, self.local_projection_size)
            or (w_in.data_ptr() & 15) != 0
            or (w_fb.data_ptr() & 15) != 0
            or (w_o.data_ptr() & 15) != 0
        ):
            return None

        conv_state, recurrent_state = self.kv_cache
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        if (
            conv_state.dtype != torch.bfloat16
            or conv_state.dim() != 3
            or conv_state.shape[1] != 3 * self.local_projection_size
            or recurrent_state.dtype != torch.float32
            or recurrent_state.dim() != 4
            or recurrent_state.stride(1) != self.head_dim * self.head_dim
            or recurrent_state.stride(2) != self.head_dim
            or recurrent_state.stride(3) != 1
            or (recurrent_state.stride(0) & 3) != 0
            or (recurrent_state.data_ptr() & 15) != 0
            or self.o_norm.weight.dtype != torch.bfloat16
            or not self.o_norm.weight.is_contiguous()
            or not self.A_log.is_contiguous()
            or not self.dt_bias.is_contiguous()
            or not self.decode_conv1d_weight.is_contiguous()
        ):
            return None

        if spec:
            idx, cu, acc = (
                m.spec_state_indices_tensor,
                m.spec_query_start_loc,
                m.num_accepted_tokens,
            )
            if (
                idx is None
                or idx.dim() != 2
                or idx.stride(1) != 1
                or idx.shape[0] < m.num_spec_decodes
                or idx.shape[-1] < 1
                or idx.shape[-1] > self._kda_mono_max_t
                or cu is None
                or not cu.is_contiguous()
                or cu.numel() < m.num_spec_decodes + 1
                or acc is None
                or not acc.is_contiguous()
                or acc.numel() < m.num_spec_decodes
                or conv_state.shape[-1] < 2 + idx.shape[-1]
            ):
                return None
            num_seqs, num_slots, cu = (
                m.num_spec_decodes,
                idx.shape[-1],
                cu[: m.num_spec_decodes + 1],
            )
        else:
            idx = m.non_spec_state_indices_tensor
            if (
                idx is None
                or idx.dim() != 1
                or idx.shape[0] < n
                or conv_state.shape[-1] < 3
            ):
                return None
            idx, cu, acc, num_seqs, num_slots = idx[:n], None, None, n, 1

        if idx.dtype != torch.int32 or any(
            t is not None and t.dtype != torch.int32 for t in (cu, acc)
        ):
            return None

        cache_updates = spec and self.use_kda_replay
        rec = None
        rec_rows = None
        if cache_updates and self.kda_replay_records is not None:
            r = self.kda_replay_records
            rr = m.spec_record_rows
            if (
                rr is None
                or rr.dtype != torch.int32
                or not rr.is_contiguous()
                or rr.numel() < num_seqs
                or r.dtype != torch.float32
                or r.dim() != 4
                or r.stride(-1) != 1
                or r.shape[0] < 1
                or r.shape[1] != self.local_num_heads
                or r.shape[2] < num_slots - 1
                or r.shape[3] != 3 * self.head_dim
            ):
                return None
            rec, rec_rows = r, rr

        return dict(
            w_in=w_in,
            w_fb=w_fb,
            a_log=self.A_log,
            dt_bias=self.dt_bias,
            conv_w=self.decode_conv1d_weight,
            conv_state=conv_state,
            rstate=recurrent_state,
            state_idx=idx,
            cu_seqlens=cu,
            num_acc=acc,
            norm_w=self.o_norm.weight,
            num_seqs=num_seqs,
            num_slots=num_slots,
            lower_bound=self.gate_lower_bound,
            norm_eps=self.o_norm.eps,
            cache_updates=cache_updates,
            replay_records=rec,
            replay_record_rows=rec_rows,
        )

    def merged_decode_inputs(self, rows: int) -> dict | None:
        """Arguments of pack_kda_desc if this layer's KDA can run in the MoE launch
        of the layer before it: one request whose verify step fills all rows, and
        replay records outside the KV slots. Otherwise None."""
        if self._kda_persist is None or not 1 <= rows <= self._kda_mono_max_t:
            return None
        context = get_forward_context()
        metadata = context.attn_metadata
        m = metadata.get(self.prefix) if isinstance(metadata, dict) else None
        if (
            context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
            or not isinstance(m, GDNAttentionMetadata)
            or m.num_actual_tokens != rows
            or m.num_prefills != 0
            or m.num_decodes != 0
            or m.spec_sequence_masks is None
            or m.num_spec_decodes != 1
            or m.num_spec_decode_tokens != rows
        ):
            return None
        kda = self._persist_inputs(m, rows)
        if (
            kda is None
            or kda["num_slots"] != rows
            or not kda.pop("cache_updates")
            or kda["replay_records"] is None
        ):
            return None
        return kda

    @eager_break_during_capture
    def _forward_persist(
        self,
        hidden_states: torch.Tensor,
        skip_o_proj: bool = False,
    ) -> torch.Tensor | None:
        """Run the 1-launch persistent FlyDSL KDA monokernel (in_proj+kda_core+o_proj).

        Returns None to fall back to the multi-launch path (e.g. prefill, M > 48,
        non-BF16 weights, or non-matching strides).
        """
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        if attn_metadata_raw is None or not isinstance(attn_metadata_raw, dict):
            return None
        m = attn_metadata_raw.get(self.prefix)
        if not isinstance(m, GDNAttentionMetadata):
            return None

        n = m.num_actual_tokens
        spec = m.spec_sequence_masks is not None
        if (
            n <= 0
            or n > self._kda_persist_max_m
            or m.num_prefills != 0
            or (spec and (m.num_decodes != 0 or m.num_spec_decodes <= 0))
            or (not spec and m.num_decodes <= 0)
            or not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or hidden_states.dim() != 2
            or hidden_states.shape[0] < n
            or hidden_states.shape[1] != self.hidden_size
            or (hidden_states.data_ptr() & 15) != 0
        ):
            return None

        kda = self._persist_inputs(m, n)
        if kda is None:
            return None
        w_o = self.o_proj.weight
        out_cols = self.local_projection_size if skip_o_proj else self.hidden_size
        out = torch.empty(
            (hidden_states.shape[0], out_cols),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._kda_persist.run_kda_persist(
            x=hidden_states[:n],
            w_o=w_o,
            out=out[:n],
            stage_mode="k1_pre" if skip_o_proj else "full",
            gate_rows=hidden_states.shape[0],
            **kda,
        )
        if n < hidden_states.shape[0]:
            out[n:].zero_()
        return out

    def _forward_mono(
        self,
        m: GDNAttentionMetadata,
        projected: torch.Tensor,
        core_attn_out: torch.Tensor,
        num_leading: int | None = None,
    ) -> bool:
        """Run the decode monokernel; False leaves the batch to the production path.

        num_leading: only these leading draft rows, of a batch with other rows.
        """
        if num_leading is None and m.num_prefills != 0:
            return False
        conv_state, recurrent_state = self.kv_cache
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        n = m.num_actual_tokens if num_leading is None else num_leading
        spec = m.spec_sequence_masks is not None
        if (
            n <= 0
            or n > self._kda_mono_max_m
            or (spec and (m.num_decodes != 0 or m.num_spec_decodes <= 0))
            or (not spec and m.num_decodes <= 0)
            or projected.dtype != torch.bfloat16
            or projected.shape[0] < n
            or projected.stride(1) != 1
            or (projected.stride(0) & 3) != 0
            or core_attn_out.shape[1] < n
            or not core_attn_out.is_contiguous()
            or self.f_b_proj.weight.dtype != torch.bfloat16
            or not self.f_b_proj.weight.is_contiguous()
            or self.f_b_proj.weight.shape != (self.local_projection_size, self.head_dim)
            or conv_state.dtype != torch.bfloat16
            or conv_state.dim() != 3
            or conv_state.shape[1] != 3 * self.local_projection_size
            or recurrent_state.dtype != torch.float32
            or recurrent_state.stride(1) != self.head_dim * self.head_dim
            or recurrent_state.stride(2) != self.head_dim
            or recurrent_state.stride(3) != 1
            or self.o_norm.weight.dtype != torch.bfloat16
            or not self.o_norm.weight.is_contiguous()
        ):
            return False
        none = self._kda_mono_none
        if spec:
            idx, cu, acc = (
                m.spec_state_indices_tensor,
                m.spec_query_start_loc,
                m.num_accepted_tokens,
            )
            if (
                idx is None
                or idx.dim() != 2
                or idx.stride(1) != 1
                or idx.shape[0] < m.num_spec_decodes
                or idx.shape[-1] < 1
                or idx.shape[-1] > self._kda_mono_max_t
                or cu is None
                or not cu.is_contiguous()
                or cu.numel() < m.num_spec_decodes + 1
                or acc is None
                or not acc.is_contiguous()
                or acc.numel() < m.num_spec_decodes
                or conv_state.shape[-1] < 2 + idx.shape[-1]
            ):
                return False
            num_seqs, num_slots, cu = (
                m.num_spec_decodes,
                idx.shape[-1],
                cu[: m.num_spec_decodes + 1],
            )
        else:
            idx = m.non_spec_state_indices_tensor
            if (
                idx is None
                or idx.dim() != 1
                or idx.shape[0] < n
                or conv_state.shape[-1] < 3
            ):
                return False
            idx, cu, acc, num_seqs, num_slots = idx[:n], none, none, n, 1
        if idx.dtype != torch.int32 or any(
            t.numel() and t.dtype != torch.int32 for t in (cu, acc)
        ):
            return False
        cache_updates = spec and self.use_kda_replay
        rec = self._kda_mono_none_f32
        rec_rows = none
        if cache_updates and self.kda_replay_records is not None:
            r = self.kda_replay_records
            rr = m.spec_record_rows
            if (
                rr is None
                or rr.dtype != torch.int32
                or not rr.is_contiguous()
                or rr.numel() < num_seqs
                or r.dtype != torch.float32
                or r.dim() != 4
                or r.stride(-1) != 1
                or r.shape[0] < 1
                or r.shape[1] != self.local_num_heads
                or r.shape[2] < num_slots - 1
                or r.shape[3] != 3 * self.head_dim
            ):
                return False
            rec, rec_rows = r, rr
        core = (
            self._kda_mixed if num_leading is not None else self._kda_mono.kda_mono_core
        )
        args = (
            projected[:n],
            self.f_b_proj.weight,
            self.A_log,
            self.dt_bias,
            self.decode_conv1d_weight,
            conv_state,
            recurrent_state,
            idx,
            cu,
            acc,
            self.o_norm.weight,
            core_attn_out.view(core_attn_out.shape[1], -1)[:n],
            num_seqs,
            num_slots,
            self.gate_lower_bound,
            self.o_norm.eps,
            cache_updates,
            rec,
            rec_rows,
        )
        # The HIP kernel adds the products of a gate as f_b_proj does at this row count
        by_hip = num_leading is not None or self._kda_mono_is_hip
        rows = {"gate_rows": projected.shape[0]} if by_hip else {}
        try:
            core(*args, **rows)
        except _NotCovered:
            return False
        return True

    @eager_break_during_capture
    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor | None,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        projected: torch.Tensor | None = None,
    ) -> None:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        if attn_metadata_raw is None:
            return

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata_narrowed = attn_metadata_raw.get(self.prefix)
        if attn_metadata_narrowed is None:
            return
        assert isinstance(attn_metadata_narrowed, GDNAttentionMetadata)
        m = attn_metadata_narrowed
        has_initial_state = m.has_initial_state
        non_spec_query_start_loc = m.non_spec_query_start_loc
        non_spec_state_indices_tensor = m.non_spec_state_indices_tensor
        spec_sequence_masks = m.spec_sequence_masks
        spec_token_indx = m.spec_token_indx
        non_spec_token_indx = m.non_spec_token_indx
        num_spec_tokens = m.num_spec_tokens
        spec_state_indices_tensor = m.spec_state_indices_tensor
        spec_query_start_loc = m.spec_query_start_loc
        num_accepted_tokens = m.num_accepted_tokens
        num_actual_tokens = m.num_actual_tokens
        if num_actual_tokens < core_attn_out.shape[1]:
            # Padded rows of a graph: nothing writes them, but the layers after
            # this one read them.
            core_attn_out[:, num_actual_tokens:].zero_()
        if g1 is None:
            # Monokernel on: it takes the in_proj rows directly, else f_b_proj here
            assert projected is not None
            if self._forward_mono(m, projected, core_attn_out):
                return
            f_a_start = 4 * self.local_projection_size
            g1 = self.f_b_proj(projected[:, f_a_start : f_a_start + self.head_dim])[0]
            g1 = g1.reshape(1, g1.shape[0], self.local_num_heads, self.head_dim)
        if num_actual_tokens != mixed_qkv.shape[0]:
            mixed_qkv = mixed_qkv[:num_actual_tokens]
            g1 = g1[:, :num_actual_tokens]
            beta = beta[:, :num_actual_tokens]

        constant_caches = self.kv_cache

        conv_state, recurrent_state = constant_caches
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)

        # The packed DSA block row gives state slots a fractional-row pitch.
        # Older AITER versions address states by whole rows and cannot take
        # that, so only fuse when the installed kernel declares support.
        use_aiter_decode = self.use_aiter_decode and (
            self.aiter_supports_strided_state
            or recurrent_state.stride(0) % recurrent_state.shape[-1] == 0
        )
        if self.use_aiter_decode and not use_aiter_decode:
            logger.info_once(
                "KDA recurrent state is strided and AITER lacks "
                "supports_unaligned_state_stride: fused AITER decode skipped "
                "(HIP fused decode %s).",
                "on" if self.decode_norm_weight is not None else "off",
            )

        if (
            use_aiter_decode
            and spec_sequence_masks is None
            and m.num_prefills == 0
            and m.num_decodes > 0
        ):
            assert non_spec_state_indices_tensor is not None
            rocm_aiter_ops.kda_fused_recurrent_packed_decode(
                mixed_qkv=mixed_qkv,
                g=g1[0],
                beta=beta[0],
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=self.gate_lower_bound,
                initial_state=recurrent_state,
                ssm_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],
                conv_state=conv_state,
                conv_weight=self.decode_conv1d_weight,
                out_gate=g2[:num_actual_tokens],
                norm_weight=self.o_norm.weight,
                norm_eps=self.o_norm.eps,
                out=core_attn_out[0, :num_actual_tokens],
            )
            return

        if self.use_kda_replay and not use_aiter_decode:
            raise RuntimeError(
                "ReplaySSM needs the AITER KDA decode, but the recurrent state stride "
                "is unsupported by the installed AITER"
            )
        if use_aiter_decode and spec_sequence_masks is not None and m.num_prefills == 0:
            # Spec-only batch (gdn_attn never mixes spec and plain decodes).
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            q, k, v = (
                rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim)
                for x in mixed_qkv.split(self.local_projection_size, dim=-1)
            )
            n_spec = q.shape[1]
            rocm_aiter_ops.kda_fused_recurrent_spec_decode(
                q=q,
                k=k,
                v=v,
                g=g1,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=self.gate_lower_bound,
                initial_state=recurrent_state,
                cu_seqlens=spec_query_start_loc[: m.num_spec_decodes + 1],
                ssm_state_indices=spec_state_indices_tensor,
                num_accepted_tokens=num_accepted_tokens,
                conv_state=conv_state,
                conv_weight=self.decode_conv1d_weight,
                out_gate=g2[:n_spec].unsqueeze(0),
                norm_weight=self.o_norm.weight,
                norm_eps=self.o_norm.eps,
                out=core_attn_out[:, :n_spec],
                cache_state_updates=self.use_kda_replay,
                config=self.kda_replay_config,
                replay_records=self.kda_replay_records,
                replay_record_rows=m.spec_record_rows,
            )
            return

        if (
            self.decode_conv1d_weight is not None
            and self.decode_norm_weight is not None
            and spec_sequence_masks is None
            and m.num_prefills == 0
            and m.num_decodes > 0
        ):
            assert non_spec_state_indices_tensor is not None
            ops.fused_kda_decode(
                x=mixed_qkv,
                weight=self.decode_conv1d_weight,
                bias=self.conv1d.bias,
                conv_state=conv_state,
                raw_g=g1,
                raw_beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                state_indices=non_spec_state_indices_tensor[:num_actual_tokens],
                state=recurrent_state,
                out=core_attn_out[:, :num_actual_tokens],
                lower_bound=self.gate_lower_bound,
                output_gate=g2[:num_actual_tokens],
                norm_weight=self.decode_norm_weight,
                norm_eps=self.o_norm.eps,
            )
            return

        conv_weights = self.conv1d.weight
        conv_weights = conv_weights.view(conv_weights.size(0), conv_weights.size(2))

        # Split tokens into the multi-query spec-decode part and the remaining
        # (prefill / plain decode) part.
        if spec_sequence_masks is not None:
            if m.num_prefills == 0 and m.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                g1_spec, beta_spec = g1, beta
                mixed_qkv_ns = g1_ns = beta_ns = None
            elif num_spec_tokens is not None:
                # Spec tokens lead the batch: split with views, no gathers
                s = num_spec_tokens
                mixed_qkv_spec, mixed_qkv_ns = mixed_qkv[:s], mixed_qkv[s:]
                g1_spec, g1_ns = g1[:, :s], g1[:, s:]
                beta_spec, beta_ns = beta[:, :s], beta[:, s:]
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                g1_spec = g1.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                mixed_qkv_ns = mixed_qkv.index_select(0, non_spec_token_indx)
                g1_ns = g1.index_select(1, non_spec_token_indx)
                beta_ns = beta.index_select(1, non_spec_token_indx)
        else:
            mixed_qkv_spec = g1_spec = beta_spec = None
            mixed_qkv_ns, g1_ns, beta_ns = mixed_qkv, g1, beta

        # ---------- spec-decode multi-query path ----------
        core_attn_out_spec = None
        fuse_norm = False
        # Leading draft rows that the HIP kernel finished, output norm included
        num_done = 0
        if (
            self._kda_mixed is not None
            and spec_sequence_masks is not None
            and num_spec_tokens
            and m.num_prefills > 0
            and self._fused_qkv_conv_fn is not None
            and self.kda_prefill_backend == "gluon"
            and self._forward_mono(m, projected, core_attn_out, num_spec_tokens)
        ):
            num_done = num_spec_tokens
            core_attn_out_spec = core_attn_out[:, :num_done]
        elif spec_sequence_masks is not None:
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            spec_conv_indices = spec_state_indices_tensor[:, 0][: m.num_spec_decodes]
            spec_max_query_len = spec_state_indices_tensor.size(-1)

            # Sibling beta and, for full-rank gates, output-gate views remain
            # live, so write the convolution output separately.
            spec_conv_out = torch.empty(
                mixed_qkv_spec.shape,
                dtype=mixed_qkv_spec.dtype,
                device=mixed_qkv_spec.device,
            )
            mixed_qkv_spec = causal_conv1d_update(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                activation="silu",
                conv_state_indices=spec_conv_indices,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=spec_max_query_len,
                validate_data=False,
                out=spec_conv_out,
            )
            q_spec, k_spec, v_spec = (
                rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim)
                for x in mixed_qkv_spec.split(self.local_projection_size, dim=-1)
            )
            spec_cu_seqlens = spec_query_start_loc[: m.num_spec_decodes + 1]
            uniform_sequence_length = m.uniform_spec_sequence_length
            # Token padding can make the packed tensor larger than the
            # request-local metadata represented by this length.
            if (
                uniform_sequence_length is not None
                and q_spec.shape[1] != m.num_spec_decodes * uniform_sequence_length
            ):
                uniform_sequence_length = None
            # Spec-only batches and batches with leading spec tokens write
            # directly into core_attn_out.
            spec_out = (
                core_attn_out[:, : q_spec.shape[1]]
                if (m.num_prefills == 0 and m.num_decodes == 0)
                or num_spec_tokens is not None
                else None
            )
            if self.use_kda_replay:
                # the replay records are only understood by the AITER kernel
                from aiter.ops.triton.attention.kda import (
                    fused_recurrent_kda as aiter_kda,
                )

                core_attn_out_spec, _ = aiter_kda(
                    q=q_spec,
                    k=k_spec,
                    v=v_spec,
                    g=g1_spec,
                    beta=beta_spec,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    initial_state=recurrent_state,
                    cu_seqlens=spec_cu_seqlens,
                    ssm_state_indices=spec_state_indices_tensor,
                    num_accepted_tokens=num_accepted_tokens,
                    use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                    pad_slot_guard=True,
                    cache_state_updates=True,
                    config=self.kda_replay_config,
                    out=spec_out,
                    **(
                        {
                            "replay_records": self.kda_replay_records,
                            "replay_record_rows": m.spec_record_rows,
                        }
                        if self.kda_replay_records is not None
                        else {}
                    ),
                )
            else:
                core_attn_out_spec, _ = fused_recurrent_kda(
                    q=q_spec,
                    k=k_spec,
                    v=v_spec,
                    raw_g=g1_spec,
                    raw_beta=beta_spec,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    initial_state=recurrent_state,
                    cu_seqlens=spec_cu_seqlens,
                    ssm_state_indices=spec_state_indices_tensor,
                    num_accepted_tokens=num_accepted_tokens,
                    uniform_sequence_length=uniform_sequence_length,
                    out=spec_out,
                )

        # ---------- non-spec path (prefill or plain decode) ----------
        core_attn_out_non_spec = None
        if mixed_qkv_ns is not None:
            assert g1_ns is not None and beta_ns is not None
            if m.num_prefills > 0:
                if self._fused_qkv_conv_fn is not None:
                    # One launch (fused qkv) instead of 3
                    prefill_conv_state = conv_state
                    if KDA_CONV_WITH_DRAFTS:
                        prefill_conv_state = conv_state[..., : self.conv_size - 1]
                    q_ns, k_ns, v_ns = self._fused_qkv_conv_fn(
                        mixed_qkv_ns.transpose(0, 1),
                        conv_weights,
                        None,
                        prefill_conv_state,
                        non_spec_query_start_loc,
                        self.local_projection_size,
                        self.local_projection_size,
                        cache_indices=non_spec_state_indices_tensor,
                        has_initial_state=has_initial_state,
                        activation="silu",
                        block_m=PREFILL_CONV_BLOCK_M,
                        metadata=m,
                        preserve_input_dtype=True,
                    )
                else:
                    q_ns, k_ns, v_ns = mixed_qkv_ns.split(
                        self.local_projection_size, dim=-1
                    )
                    q_conv_weight, k_conv_weight, v_conv_weight = conv_weights.split(
                        self.local_projection_size, dim=0
                    )
                    q_conv_state, k_conv_state, v_conv_state = conv_state.split(
                        self.local_projection_size, dim=-2
                    )

                    def _prefill_conv(
                        x: torch.Tensor,
                        state: torch.Tensor,
                        weight: torch.Tensor,
                    ) -> torch.Tensor:
                        return causal_conv1d_fn(
                            x.transpose(0, 1),
                            weight,
                            None,
                            activation="silu",
                            conv_states=state,
                            has_initial_state=has_initial_state,
                            cache_indices=non_spec_state_indices_tensor,
                            query_start_loc=non_spec_query_start_loc,
                            metadata=m,
                        ).transpose(0, 1)

                    q_ns = _prefill_conv(q_ns, q_conv_state, q_conv_weight)
                    k_ns = _prefill_conv(k_ns, k_conv_state, k_conv_weight)
                    v_ns = _prefill_conv(v_ns, v_conv_state, v_conv_weight)
                q_ns, k_ns, v_ns = (
                    x.reshape(1, x.shape[0], self.local_num_heads, self.head_dim)
                    for x in (q_ns, k_ns, v_ns)
                )

                assert non_spec_state_indices_tensor is not None
                assert has_initial_state is not None

                # Decode-first, so peel the length-1 decodes to the recurrent
                # kernel. A spec batch interleaves its non-spec rows, so the
                # peel cannot apply and the chunk kernel takes them.
                core_attn_out_decode = None
                split_non_spec = spec_sequence_masks is None and m.num_decodes > 0
                # The non-spec tokens are core_attn_out[:, non_spec_start:
                # num_actual_tokens] in order when there is no spec split
                # (non_spec_start = 0) or the spec tokens lead the batch
                # (non_spec_start = num_spec_tokens), so both kernels can write
                # their slice straight into it. Otherwise the tokens are
                # interleaved and have to be scattered by index afterwards.
                direct = spec_sequence_masks is None or num_spec_tokens is not None
                non_spec_start = num_spec_tokens or 0
                if split_non_spec:
                    assert non_spec_query_start_loc is not None
                    nd_tok = m.num_decode_tokens
                    core_attn_out_decode, _ = fused_recurrent_kda(
                        q=q_ns[:, :nd_tok],
                        k=k_ns[:, :nd_tok],
                        v=v_ns[:, :nd_tok],
                        raw_g=g1_ns[:, :nd_tok],
                        raw_beta=beta_ns[:, :nd_tok],
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        lower_bound=self.gate_lower_bound,
                        initial_state=recurrent_state,
                        cu_seqlens=non_spec_query_start_loc[: m.num_decodes + 1],
                        ssm_state_indices=non_spec_state_indices_tensor[
                            : m.num_decodes
                        ],
                        out=core_attn_out[:, :nd_tok] if direct else None,
                    )
                    q_ns = q_ns[:, nd_tok:]
                    k_ns = k_ns[:, nd_tok:]
                    v_ns = v_ns[:, nd_tok:]
                    g1_ns = g1_ns[:, nd_tok:]
                    beta_ns = beta_ns[:, nd_tok:]
                    prefill_query_start_loc = m.prefill_query_start_loc
                    prefill_state_indices = m.prefill_state_indices
                    prefill_has_initial_state = m.prefill_has_initial_state
                    assert prefill_query_start_loc is not None
                    assert prefill_state_indices is not None
                    assert prefill_has_initial_state is not None
                else:
                    prefill_query_start_loc = non_spec_query_start_loc
                    prefill_state_indices = non_spec_state_indices_tensor
                    prefill_has_initial_state = has_initial_state
                    nd_tok = 0

                checkpoint = getattr(m, "checkpoint", None)
                checkpoint_state = None
                checkpoint_offsets = None
                checkpoint_state_indices = None
                if checkpoint is not None:
                    assert prefill_query_start_loc is not None
                    checkpoint_state = recurrent_state
                    checkpoint_offsets = checkpoint.checkpoint_offsets
                    checkpoint_state_indices = checkpoint.state_indices
                    self._checkpoint_exporter.export(
                        checkpoint,
                        raw_qkv=mixed_qkv_ns[nd_tok:],
                        conv_state=conv_state,
                        cu_seqlens=prefill_query_start_loc,
                    )

                # FlashKDA fuses o_norm when the prefill rows are contiguous.
                fuse_norm = direct and self.kda_prefill_backend == "gluon"
                # Rows before the prefill run: leading spec tokens and peeled
                # decodes, normed after the merge.
                num_unfused = non_spec_start + nd_tok
                norm = {}
                if fuse_norm:
                    norm = dict(
                        out_gate=g2[num_unfused:num_actual_tokens].unsqueeze(0),
                        norm_weight=self.o_norm.weight,
                        norm_eps=self.o_norm.eps,
                    )
                (
                    core_attn_out_non_spec,
                    _,
                ) = chunk_kda_prefill(
                    q=q_ns,
                    k=k_ns,
                    v=v_ns,
                    raw_g=g1_ns,
                    raw_beta=beta_ns,
                    A_log=self.A_log,
                    g_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    state_cache=recurrent_state,
                    state_indices=prefill_state_indices,
                    has_initial_state=prefill_has_initial_state,
                    use_qk_l2norm_in_kernel=True,
                    cu_seqlens=prefill_query_start_loc,
                    chunk_indices=m.chunk_indices,
                    chunk_offsets=m.chunk_offsets,
                    backend=self.kda_prefill_backend,
                    out=(
                        core_attn_out[:, num_unfused:num_actual_tokens]
                        if direct
                        else None
                    ),
                    checkpoint_state=checkpoint_state,
                    checkpoint_offsets=checkpoint_offsets,
                    checkpoint_state_indices=checkpoint_state_indices,
                    cu_seqlens_cpu=m.prefill_query_start_loc_cpu,
                    checkpoint_rows=m.checkpoint_rows,
                    **norm,
                )
                # chunk_kda_prefill updates `recurrent_state` in place, so
                # there is no final state to write back here.

                if direct:
                    # Both slices already landed in core_attn_out.
                    core_attn_out_non_spec = core_attn_out[
                        :, non_spec_start:num_actual_tokens
                    ]
                elif split_non_spec:
                    # Restore decode-first token order for the merge below.
                    core_attn_out_non_spec = torch.cat(
                        [core_attn_out_decode, core_attn_out_non_spec], dim=1
                    )

            else:
                # pure-decode non-spec batch
                assert non_spec_state_indices_tensor is not None
                decode_conv_indices = non_spec_state_indices_tensor[
                    : mixed_qkv_ns.size(0)
                ]
                # Sibling beta and, for full-rank gates, output-gate views
                # remain live, so write the conv output separately.
                packed_conv_out = torch.empty(
                    mixed_qkv_ns.shape,
                    dtype=mixed_qkv_ns.dtype,
                    device=mixed_qkv_ns.device,
                )
                mixed_qkv_ns = causal_conv1d_update(
                    mixed_qkv_ns,
                    conv_state,
                    conv_weights,
                    self.conv1d.bias,
                    activation="silu",
                    conv_state_indices=decode_conv_indices,
                    validate_data=True,
                    out=packed_conv_out,
                )
                core_attn_out_non_spec, _ = fused_recurrent_kda_packed_decode(
                    mixed_qkv=mixed_qkv_ns,
                    raw_g=g1_ns,
                    raw_beta=beta_ns,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    initial_state=recurrent_state,
                    state_indices=decode_conv_indices,
                )

        # ---------- merge spec and non-spec outputs ----------
        if core_attn_out_spec is not None and core_attn_out_non_spec is not None:
            # With leading spec tokens both paths already wrote core_attn_out
            if num_spec_tokens is None:
                merged = core_attn_out[:, :num_actual_tokens]
                merged.index_copy_(1, spec_token_indx, core_attn_out_spec)
                merged.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
        elif core_attn_out_non_spec is not None:
            if core_attn_out_non_spec.data_ptr() != core_attn_out.data_ptr():
                core_attn_out[0, :num_actual_tokens] = core_attn_out_non_spec[
                    0, :num_actual_tokens
                ]
        else:
            assert core_attn_out_spec is not None
        if not fuse_norm:
            core_attn_out.copy_(self.o_norm(core_attn_out, g2))
        elif num_unfused > num_done:
            # FlashKDA normed the prefill rows; norm the spec and peeled decodes.
            core_attn_out[:, :num_unfused] = self.o_norm(
                core_attn_out[:, :num_unfused].clone(), g2[:num_unfused].unsqueeze(0)
            )
