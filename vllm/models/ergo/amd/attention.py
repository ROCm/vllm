# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention: GQA with per-head QK RMSNorm; sliding-window layers use
interleaved RoPE, global layers use no position encoding."""

import os
from dataclasses import replace

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    get_attention_context,
    unified_kv_cache_update,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.triton_utils.launch_memo import relaunch

from ..configs import ErgoConfig
from .akr_attention import ErgoAttentionKernels, decode_only
from .ops import attention_half_gfx1250 as attention_half
from .ops import attention_wide_gfx1250 as attention_wide
from .ops import global_attention_gfx1250 as global_attention
from .ops import prefill_attention_gfx1250 as prefill_attention
from .ops import prefill_attention_long_gfx1250 as prefill_attention_long
from .ops import prefill_mixed_gfx1250 as prefill_mixed
from .ops import prefill_store_gfx1250 as prefill_store
from .ops import prefill_window_gfx1250 as prefill_window
from .ops import window_attention_gfx1250 as window_attention
from .ops.norm import ROWS_SENT
from .ops.sequence_parallel import sp_reduce_scatter_fp32

logger = init_logger(__name__)

# Smaller token-sharded steps all-gather and reduce-scatter around attention:
# Ulysses only gets ahead from about 3k tokens at TP8 on MI355X.
ULYSSES_MIN_TOKENS = 4096


class ErgoAttention(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        is_local = config.is_local_layer(layer_id)
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wo",
        )
        self.decode_qkv = None
        self.decode_wo = None
        self.fused_decode = False
        self.warm_up_general = None
        self.fused_prefill = False
        self.joint_store = False
        self.tags = None
        self.first = False
        self.marked = None
        self.products = None
        self.sends = None
        self.half = None
        self.wide = None
        self.prefill_qkv = None
        self.prefill_wo = None
        self.owned_wo = None
        self.mixed_attention = False
        self.beside_qkv = None
        self._wo_gate: tuple | None = None
        self.q_size = self.wqkv.num_heads * self.head_dim
        self.kv_size = self.wqkv.num_kv_heads * self.head_dim
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                max_position=config.max_position_embeddings,
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": config.rope_theta,
                },
                # fp32 cos/sin and rotation, as in the reference implementation.
                dtype=torch.float32,
            )
            if is_local
            else None
        )
        scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.wqkv.num_heads,
            config.head_dim,
            scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            # vLLM's window counts the current token.
            per_layer_sliding_window=config.local_attention_window
            if is_local
            else None,
            prefix=f"{prefix}.attn",
        )
        from vllm.platforms.rocm import on_gfx1250

        self.attn.same_step_hits = not on_gfx1250()
        self.attn.query_quant = None
        # `--monokernel`: the launch of the MoE layer before this one writes
        # this layer's k / v to the cache and runs attention with key=None
        # (`mono.runtime`), where the backend supports a model-written cache.
        if get_current_vllm_config().kernel_config.monokernel:
            from .mono.runtime import launch_writes_kv

            backend = self.attn.attn_backend
            self.attn.kv_cache_update_bypass = (
                launch_writes_kv(config, layer_id)
                and backend.supports_kv_cache_update_bypass
                and not backend.forward_includes_kv_cache_update
            )
        self.akr = ErgoAttentionKernels(self, is_local)
        # Set by `ErgoModel` for `ulysses_prefill`.
        self.ulysses = False
        self.ulysses_min_tokens = ULYSSES_MIN_TOKENS
        self.ulysses_weights: tuple[torch.Tensor, torch.Tensor] | None = None

    def process_weights_after_loading(self) -> None:
        if self.ulysses:
            self._gather_ulysses_weights()
        self.akr.load(self)

    def _gather_ulysses_weights(self) -> None:
        """Gather the full QKV (per rank `[q|k|v]`, in rank order) and O weights,
        before `akr.load` packs them. A reload refills them in place."""
        if {self.wqkv.weight.dtype, self.wo.weight.dtype} != {torch.bfloat16}:
            raise ValueError("Ergo ulysses_prefill needs BF16 attention weights.")
        qkv = tensor_model_parallel_all_gather(self.wqkv.weight.data.contiguous(), 0)
        o = tensor_model_parallel_all_gather(self.wo.weight.data.contiguous(), 1)
        if self.ulysses_weights is None:
            self.ulysses_weights = (qkv, o)
        else:
            for held, new in zip(self.ulysses_weights, (qkv, o)):
                held.copy_(new)

    def forward(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        sequence_parallel: bool = False,
        arriving=None,
        owners=None,
    ) -> torch.Tensor:
        """With `sequence_parallel`, `x` and the output hold the current rank's
        `sp_shard` rows. `arriving` (`ops.row_tags_gfx1250`): the last launch still writes
        `x`, and QKV runs beside it. `owners`: the exchange behind, to which the output matrix
        sends the other ranks' rows itself."""
        num_tokens = positions.shape[0]
        if (
            sequence_parallel
            and self.ulysses_weights is not None
            and num_tokens >= self.ulysses_min_tokens
        ):
            qkv_weight, o_weight = self.ulysses_weights
            qkv = _to_heads(torch.ops.vllm.rocm_unquantized_gemm(x, qkv_weight))
            qkv = qkv[:num_tokens]
            if self.fused_prefill and (args := self._prefill_args()) is not None:
                output = self._prefill_window(qkv, positions, args)
            else:
                self.qk_norm_rope(qkv, positions)
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                output = self.attn(q, k, v)
            return torch.ops.vllm.rocm_unquantized_gemm(
                _to_tokens(output, x.shape[0]), o_weight
            )
        if sequence_parallel:
            x = sp_all_gather(x)[:num_tokens]
        elif (args := self._half_args(x)) is not None:
            return self._one_launch(positions, x, args)
        elif (args := self._wide_args(x)) is not None:
            return self._wide_launch(positions, x, args)
        self._wo_gate = None
        output = self._chain(positions, x, None if sequence_parallel else self.sends)
        if output is not None:
            return sp_reduce_scatter_fp32(output) if sequence_parallel else output
        output = self.core(positions, x, arriving)
        if owners is not None:
            assert self._wo_gate is None and not sequence_parallel
            return self.owned_wo(output, self.wo.weight, owners)
        if self._wo_gate is not None:
            output = self.decode_wo(output, gate=self._wo_gate)
        elif self.decode_wo is not None and self.decode_wo.serves(output, alone=True):
            output = self.decode_wo(output)
        elif self.prefill_wo is not None and self.prefill_wo.serves(output):
            output = self.prefill_wo(output, self.wo.weight)
        elif self.fused_decode and relaunch.serves(num_tokens):
            w = self.wo.weight
            output = relaunch("wo", lambda x, w: self.wo(x)[0], output, w)
        else:
            output = self.akr.wo_proj(self, output)
        return sp_reduce_scatter_fp32(output) if sequence_parallel else output

    def _chain(self, positions: torch.Tensor, x: torch.Tensor, sends) -> torch.Tensor | None:
        products = self.products
        if products is None or not self.fused_decode or not products.serves(x):
            return None
        if in_piecewise_cudagraph():
            return None
        if (args := self._decode_args(x)) is None:
            return None
        if args[2].shape[0] > global_attention.MAX_REQUESTS:
            return None
        logger.info_once("Ergo attention: chain with marks, up to %d rows", products.MAX_ROWS)
        gate = self.decode_qkv.comm.gate_of(x)
        real = args[3][args[2].shape[0] :]
        whole = x.shape[0] <= products.MAX_ROWS_OUTPUT
        qkv = products.qkv(
            x, self.wqkv.weight, gate, self.first, None if whole else real
        )
        output = (x.shape[0], *products.attention_output())
        norms = (self.q_norm.weight, self.k_norm.weight, self.eps)
        scale = self.attn.impl.scale
        if self.rotary_emb is None:
            kv = (self.attn._k_scale, self.attn._v_scale)
            global_attention.global_attention(
                qkv, *args, *norms, scale, *kv, output=output
            )
        else:
            rope = (positions, self.rotary_emb.cos_sin_cache)
            window_attention.window_attention(
                qkv, *args, *rope, *norms, scale, output=output
            )
        if whole:
            output = products.output(self.wo.weight, x.shape[0], real, comm=sends)
            return output if sends is None else ROWS_SENT
        rows = output[1].view(torch.bfloat16)[: x.shape[0]]
        return self.akr.wo_proj(self, rows)

    def _half_args(self, x: torch.Tensor) -> tuple | None:
        rows = x.shape[0]
        if self.half is None or rows > attention_half.SERVED_ROWS or in_piecewise_cudagraph():
            return None
        if (args := self._decode_args(x)) is None:
            return None
        cache, blocks, lengths, _, longest, _ = args
        if (
            longest > attention_half.MAX_QUERY_LEN
            or lengths.shape[0] > attention_half.MAX_REQUESTS
        ):
            return None
        why = attention_half.blocker(self.wqkv.weight, self.wo.weight, cache, blocks)
        if why is not None:
            logger.warning_once("Ergo attention_half_gfx1250 does not serve: %s", why)
            return None
        logger.info_once(
            "Ergo window attention with its projections in one launch, up to %d rows",
            attention_half.SERVED_ROWS,
        )
        return args

    def _wide_args(self, x: torch.Tensor) -> tuple | None:
        rows, products = x.shape[0], self.products
        if self.wide is None or not attention_wide.MIN_ROWS <= rows <= attention_wide.MAX_ROWS:
            return None
        if in_piecewise_cudagraph() or not products.serves(x):
            return None
        if (args := self._decode_args(x)) is None:
            return None
        cache, blocks, lengths, _, longest, _ = args
        if (
            longest > attention_wide.MAX_QUERY_LEN
            or lengths.shape[0] > attention_wide.MAX_REQUESTS
        ):
            return None
        why = attention_half.blocker(self.wqkv.weight, self.wo.weight, cache, blocks)
        if why is not None:
            logger.warning_once("Ergo attention_wide_gfx1250 does not serve: %s", why)
            return None
        logger.info_once(
            "Ergo window attention with its projections in one launch, %d to %d rows",
            attention_wide.MIN_ROWS,
            attention_wide.MAX_ROWS,
        )
        return args

    def _wide_launch(self, positions, x: torch.Tensor, args: tuple):
        cache, blocks, lengths, starts, _, slots = args
        products, gate = self.products, self.sends.gate_of(x)
        real = starts[lengths.shape[0] :]
        qkv = products.qkv_args(x, self.wqkv.weight, gate, self.first, real)
        attention_wide.attention_wide(
            qkv,
            (products.outputs[products.turn], products.outputs[1 - products.turn]),
            self.wo.weight,
            cache,
            blocks,
            lengths,
            starts,
            slots,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.q_norm.weight,
            self.k_norm.weight,
            self.eps,
            self.attn.impl.scale,
            x.shape[0],
            beside=gate is not None,
            notes=self.wide.next(self.first),
            comm=self.sends,
        )
        return ROWS_SENT

    def _one_launch(self, positions, x: torch.Tensor, args: tuple):
        cache, blocks, lengths, starts, _, slots = args
        gate = self.sends.gate_of(x)
        attention_half.attention_half(
            x,
            self.wqkv.weight,
            self.wo.weight,
            cache,
            blocks,
            lengths,
            starts,
            slots,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.q_norm.weight,
            self.k_norm.weight,
            self.eps,
            self.attn.impl.scale,
            self.half,
            self.half.next(self.first),
            gate=None if gate is None else gate[0],
            need=0 if gate is None else gate[1],
            beside=gate is not None,
            comm=self.sends,
        )
        return ROWS_SENT

    def core(
        self, positions: torch.Tensor, x: torch.Tensor, arriving=None
    ) -> torch.Tensor:
        """The attention output before `wo` (its input)."""
        if self.fused_decode and in_piecewise_cudagraph():
            if self.decode_qkv is not None and self.decode_qkv.serves(x):
                qkv = self.decode_qkv(x)
            else:
                qkv, _ = self.wqkv(x)
            output = qkv.new_empty(x.shape[0], self.q_size)
            _attention_between_graphs(self, qkv, positions, output)
            return output
        if self.fused_decode and (args := self._decode_args(x)) is not None:
            fast, wo, beside = self.decode_qkv, self.decode_wo, {}
            if self.tags is not None and fast.serves(x) and x.shape[0] <= wo.max_rows:
                qkv_tags, row_tags = self.tags.next(self.first)
                qkv = fast(x, done=qkv_tags)
                beside = dict(gate=qkv_tags[0], done=row_tags)
                starts, requests = args[3], args[2].shape[0]
                attn = self.wqkv
                count = attn.num_heads if self.rotary_emb is None else attn.num_kv_heads
                self._wo_gate = (row_tags[0], count, starts[requests:])
            elif fast is not None and fast.serves(x):
                qkv = fast(x)
            elif self.marked is not None and self.marked.serves(x):
                logger.info_once("Ergo window attention runs beside AITER's QKV product")
                buffer, other = self.marked.next(self.first)
                qkv = self.marked.product(x, self.wqkv.weight, buffer)
                beside = dict(marks=other)
            else:
                qkv, _ = self.wqkv(x)
            norms = (self.q_norm.weight, self.k_norm.weight, self.eps)
            scale = self.attn.impl.scale
            if self.rotary_emb is None:
                kv = (self.attn._k_scale, self.attn._v_scale)
                return global_attention.global_attention(
                    qkv, *args, *norms, scale, *kv, **beside
                )
            rope = (positions, self.rotary_emb.cos_sin_cache)
            return window_attention.window_attention(
                qkv, *args, *rope, *norms, scale, **beside
            )
        if self.fused_prefill and (args := self._prefill_args()) is not None:
            if arriving is not None:
                qkv = self.beside_qkv(x, self.wqkv.weight, arriving)
            elif self.decode_qkv is not None and self.decode_qkv.serves(x):
                qkv = self.decode_qkv(x)
            elif self.prefill_qkv is not None and self.prefill_qkv.serves(x):
                qkv = self.prefill_qkv(x, self.wqkv.weight)
            elif relaunch.serves(x.shape[0]):
                qkv = relaunch("qkv", lambda x, w: self.wqkv(x)[0], x, self.wqkv.weight)
            else:
                qkv, _ = self.wqkv(x)
            return self._prefill_window(qkv, positions, args)
        kv_inserted = raw = False
        if arriving is not None:
            qkv, raw = self.beside_qkv(x, self.wqkv.weight, arriving), True
        elif self.decode_qkv is not None and self.decode_qkv.serves(x):
            qkv, raw = self.decode_qkv(x), True
        elif self.prefill_qkv is not None and self.prefill_qkv.serves(x):
            qkv, raw = self.prefill_qkv(x, self.wqkv.weight), True
        elif self.fused_decode and relaunch.serves(x.shape[0]):
            w, raw = self.wqkv.weight, True
            qkv = relaunch("qkv", lambda x, w: self.wqkv(x)[0], x, w)
        else:
            qkv, kv_inserted = self.akr.qkv_proj(self, positions, x)
        if raw:
            if (output := self._mixed(qkv)) is not None:
                return output
            if (q := self._norm_and_store(qkv)) is not None:
                return self.attn(q, None, None)
            self.qk_norm_rope(qkv, positions)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if kv_inserted and decode_only(self.attn.layer_name):
            k = v = None
        return self.attn(q, k, v)

    def _norm_and_store(
        self, qkv: torch.Tensor, slots: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        if self.rotary_emb is not None or not self.joint_store:
            return None
        meta, layer, kv_cache, step_slots = get_attention_context(self.attn.layer_name)
        if meta is None or step_slots is None or kv_cache.numel() == 0:
            return None
        if slots is None:
            if meta.num_actual_tokens != qkv.shape[0]:
                return None
            slots = step_slots
        why = prefill_store.blocker(qkv, kv_cache)
        if why is not None:
            logger.warning_once("Ergo prefill_store does not serve: %s", why)
            return None
        logger.info_once("Ergo prompts: norms and cache insert of whole-context layers in one launch")
        weights = (self.q_norm.weight, self.k_norm.weight, self.eps)
        return prefill_store.prefill_store(
            qkv, kv_cache, slots, *weights, layer._k_scale, layer._v_scale
        )

    def _mixed(self, qkv: torch.Tensor) -> torch.Tensor | None:
        if self.rotary_emb is not None or not self.mixed_attention:
            return None
        meta, _, kv_cache, slots = get_attention_context(self.attn.layer_name)
        if meta is None or slots is None or kv_cache.numel() == 0 or not meta.causal:
            return None
        if meta.num_actual_tokens != qkv.shape[0]:
            return None
        if (part := prefill_mixed.split(meta)) is None:
            return None
        if global_attention.blocker(kv_cache, meta.block_table) is not None:
            return None
        logger.info_once("Ergo prefill attention: decoding rows in the decode kernel")
        impl, layer = self.attn.impl, self.attn

        def store(rows: torch.Tensor, to: torch.Tensor) -> torch.Tensor:
            if (q := self._norm_and_store(rows, to)) is not None:
                return q
            self.qk_norm_rope(rows, None)
            heads = rows.view(rows.shape[0], -1, self.head_dim)
            k, v = heads[:, self.wqkv.num_heads :].chunk(2, dim=1)
            impl.do_kv_cache_update(layer, k, v, kv_cache, to)
            return heads[:, : self.wqkv.num_heads]

        return prefill_mixed.mixed_attention(
            part,
            qkv,
            kv_cache,
            slots[: qkv.shape[0]],
            *(self.q_norm.weight, self.k_norm.weight, self.eps),
            *(impl.scale, layer._k_scale, layer._v_scale),
            store=store,
        )

    def serves_stored(self) -> bool:
        if get_forward_context().attn_metadata is None:
            return False
        meta, _, kv_cache, slots = get_attention_context(self.attn.layer_name)
        if meta is None or slots is None or kv_cache.numel() == 0 or not meta.causal:
            return False
        if meta.max_query_len <= global_attention.MAX_QUERY_LEN:
            return False
        why = global_attention.blocker(kv_cache, meta.block_table)
        if why is not None:
            logger.warning_once("Ergo last layer runs on all rows: %s", why)
        return why is None

    def kv_product(self, x: torch.Tensor) -> torch.Tensor:
        gemm, w = torch.ops.vllm.rocm_unquantized_gemm, self.wqkv.weight[self.q_size :]
        if relaunch.serves(x.shape[0]):
            return relaunch("kv", lambda x, w: gemm(x, w), x, w)
        return gemm(x, w)

    def store_kv(self, x: torch.Tensor) -> None:
        heads = self.wqkv.num_kv_heads
        assert self.rotary_emb is None and heads > 1
        kv = self.kv_product(x)
        if self._norm_and_store(kv) is not None:
            return
        k_weight = self.k_norm.weight
        kinds = (heads - 1, 1, heads, self.head_dim, self.eps, k_weight, k_weight)
        ops.fused_qk_norm_rope(kv, *kinds, None, False, None)
        k, v = kv.view(-1, 2 * heads, self.head_dim).split(heads, dim=1)
        unified_kv_cache_update(k, v, self.attn.layer_name)

    def attend_stored(self, x: torch.Tensor) -> torch.Tensor:
        args = self._decode_args(x)
        assert args is not None and self.rotary_emb is None
        if self.decode_qkv is not None and self.decode_qkv.serves(x):
            qkv = self.decode_qkv(x)
        else:
            qkv = relaunch("qkv", lambda x, w: self.wqkv(x)[0], x, self.wqkv.weight)
        norms = (self.q_norm.weight, self.k_norm.weight, self.eps)
        scales = (self.attn.impl.scale, self.attn._k_scale, self.attn._v_scale)
        output = global_attention.global_attention(qkv, *args, *norms, *scales)
        if self.decode_wo is not None and self.decode_wo.serves(output, alone=True):
            return self.decode_wo(output)
        return relaunch("wo", lambda x, w: self.wo(x)[0], output, self.wo.weight)

    def _decode_args(self, x: torch.Tensor) -> tuple | None:
        meta, _, kv_cache, slots = get_attention_context(self.attn.layer_name)
        if meta is None or slots is None or kv_cache.numel() == 0:
            return None
        longest = meta.max_query_len
        kernel = global_attention if self.rotary_emb is None else window_attention
        if longest > kernel.MAX_QUERY_LEN:
            return None
        if not meta.causal or meta.num_actual_tokens != x.shape[0]:
            why = f"causal {meta.causal}, {meta.num_actual_tokens} of {x.shape[0]} rows"
        else:
            why = kernel.blocker(kv_cache, meta.block_table)
        name = kernel.__name__.rsplit(".", 1)[-1]
        if why is not None:
            logger.warning_once("Ergo %s does not serve: %s", name, why)
            return None
        logger.info_once("Ergo decode attention: %s", name)
        if self.warm_up_general and not torch.cuda.is_current_stream_capturing():
            self.warm_up_general(kv_cache, meta)
            self.warm_up_general = None
        starts = meta.query_start_loc
        return kv_cache, meta.block_table, meta.seq_lens, starts, longest, slots

    def _prefill_args(self) -> tuple | None:
        meta, _, kv_cache, slots = get_attention_context(self.attn.layer_name)
        if meta is None or slots is None or kv_cache.numel() == 0:
            return None
        if meta.max_query_len <= window_attention.MAX_QUERY_LEN:
            return None
        if not meta.causal:
            why = "not causal"
        else:
            why = prefill_window.blocker(kv_cache, meta.block_table)
        if why is not None:
            logger.warning_once("Ergo prefill_window does not serve: %s", why)
            return None
        logger.info_once("Ergo prefill attention of window layers: prefill_window_gfx1250")
        return kv_cache, meta.block_table, meta.seq_lens, meta.query_start_loc, slots

    def _prefill_window(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        args: tuple,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return prefill_window.prefill_window(
            qkv,
            *args,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.q_norm.weight,
            self.k_norm.weight,
            self.eps,
            self.attn.impl.scale,
            out,
        )

    def fuse_attention(self) -> None:
        self.fused_decode = True
        self.mixed_attention = os.environ.get("VLLM_ERGO_PREFILL_MIXED") != "0"
        impl = self.attn.impl
        stock = impl.forward
        insert = impl.do_kv_cache_update

        def do_kv_cache_update(layer, key, value, kv_cache, slot_mapping):
            if not relaunch.serves(slot_mapping.shape[0]):
                return insert(layer, key, value, kv_cache, slot_mapping)
            scales = (layer._k_scale, layer._v_scale)

            def launch(key, value, kv_cache, slots, *scales):
                insert(layer, key, value, kv_cache, slots)
                return key

            relaunch("cache_insert", launch, key, value, kv_cache, slot_mapping, *scales)

        impl.do_kv_cache_update = do_kv_cache_update
        if self.rotary_emb is not None:
            self.fused_prefill = os.environ.get("VLLM_ERGO_PREFILL_WINDOW") != "0"
            impl.forward = self._window_forward(stock)
            return
        self.joint_store = os.environ.get("VLLM_ERGO_PREFILL_STORE") != "0"

        def forward(layer, query, key, value, kv_cache, attn_metadata, output, **kw):
            args = (layer, query, key, value, kv_cache, attn_metadata, output)
            meta = attn_metadata
            if (
                meta is None
                or meta.max_query_len <= global_attention.MAX_QUERY_LEN
                or kv_cache.numel() == 0
                or prefill_attention.small(meta.num_actual_tokens, meta.max_seq_len)
            ):
                return stock(*args, **kw)
            rows = meta.num_actual_tokens
            scales = (layer._k_scale, layer._v_scale)
            if not meta.causal or any(v is not None for v in kw.values()):
                why = f"causal {meta.causal}, {[k for k in kw if kw[k] is not None]}"
            else:
                why = prefill_attention.blocker(
                    query, kv_cache, meta.block_table, *scales
                )
            if why is not None:
                logger.warning_once("Ergo prefill_attention does not serve: %s", why)
                return stock(*args, **kw)
            kernel = prefill_attention
            if (
                prefill_attention_long.serves(
                    meta.query_start_loc_cpu, meta.seq_lens_cpu
                )
                and os.environ.get("VLLM_ERGO_PREFILL_LONG") != "0"
            ):
                kernel = prefill_attention_long
            logger.info_once("Ergo prefill attention: %s", kernel.__name__)
            kernel.prefill_attention(
                query[:rows],
                kv_cache,
                meta.block_table,
                meta.seq_lens,
                meta.query_start_loc,
                impl.scale,
                *scales,
                output[:rows],
            )
            return output

        def warm_up_general(kv_cache, meta) -> None:
            rows = global_attention.MAX_QUERY_LEN + 1
            meta = replace(
                meta,
                num_actual_tokens=rows,
                max_query_len=rows,
                max_seq_len=rows,
                query_start_loc=meta.query_start_loc.new_tensor([0, rows]),
                seq_lens=meta.seq_lens.new_tensor([rows]),
                block_table=meta.block_table[:1],
            )
            heads = (rows, self.attn.num_heads, self.head_dim)
            q = torch.zeros(heads, dtype=torch.bfloat16, device=kv_cache.device)
            stock(self.attn, q, q, q, kv_cache, meta, torch.empty_like(q))

        self.warm_up_general = warm_up_general
        impl.forward = forward

    def _window_forward(self, stock):

        def forward(layer, query, key, value, kv_cache, attn_metadata, output, **kw):
            args = (layer, query, key, value, kv_cache, attn_metadata, output)
            meta = attn_metadata
            if (
                meta is None
                or kv_cache.numel() == 0
                or not relaunch.serves(meta.num_actual_tokens)
                or meta.causal is not True
                or any(v is not None for v in kw.values())
            ):
                return stock(*args, **kw)

            def launch(query, output, kv_cache, *rest):
                stock(layer, query, key, value, kv_cache, meta, output)
                return output

            rows = meta.num_actual_tokens
            relaunch(
                ("window", rows, meta.max_query_len, meta.max_seq_len),
                launch,
                *(query, output, kv_cache, meta.block_table, meta.seq_lens),
                *(meta.query_start_loc, layer._k_scale, layer._v_scale),
            )
            return output

        return forward

    def qk_norm_rope(self, qkv: torch.Tensor, positions: torch.Tensor) -> None:
        rope = self.rotary_emb
        ops.fused_qk_norm_rope(
            qkv,
            self.wqkv.num_heads,
            self.wqkv.num_kv_heads,
            self.wqkv.num_kv_heads,
            self.head_dim,
            self.eps,
            self.q_norm.weight,
            self.k_norm.weight,
            None if rope is None else rope.cos_sin_cache,
            False,
            None if rope is None else positions,
        )


@eager_break_during_capture
def _attention_between_graphs(
    attention: ErgoAttention,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
) -> None:
    meta = get_attention_context(attention.attn.layer_name)[0]
    rows = qkv.shape[0] if meta is None else meta.num_actual_tokens
    qkv, positions, out = qkv[:rows], positions[:rows], out[:rows]
    rope = attention.rotary_emb
    if (args := attention._decode_args(qkv)) is not None:
        *cache, slots = args
        args = (*cache, slots[:rows])
        norms = (attention.q_norm.weight, attention.k_norm.weight, attention.eps)
        scale = attention.attn.impl.scale
        if rope is None:
            scales = (attention.attn._k_scale, attention.attn._v_scale)
            result = global_attention.global_attention(qkv, *args, *norms, scale, *scales)
        else:
            turn = (positions, rope.cos_sin_cache)
            result = window_attention.window_attention(qkv, *args, *turn, *norms, scale)
        out.copy_(result.view_as(out))
    elif attention.fused_prefill and (args := attention._prefill_args()) is not None:
        *cache, slots = args
        attention._prefill_window(qkv, positions, (*cache, slots[:rows]), out)
    elif (output := attention._mixed(qkv)) is not None:
        out.copy_(output.view_as(out))
    else:
        if (q := attention._norm_and_store(qkv)) is not None:
            k = v = None
        else:
            attention.qk_norm_rope(qkv, positions)
            sizes = [attention.q_size, attention.kv_size, attention.kv_size]
            q, k, v = qkv.split(sizes, dim=-1)
        out.copy_(attention.attn(q, k, v).view_as(out))


def _to_heads(x: torch.Tensor) -> torch.Tensor:
    """`[rows, tp * cols]` `sp_shard` rows, columns grouped by owning rank ->
    `[tp * rows, cols]`: every token's columns of the current rank, padding last."""
    tp = get_tensor_model_parallel_world_size()
    send = x.view(x.shape[0], tp, -1).transpose(0, 1).contiguous()
    return _all_to_all(send).flatten(0, 1)


def _to_tokens(x: torch.Tensor, rows: int) -> torch.Tensor:
    """`[num_tokens, cols]` -> `[rows, tp * cols]`: the current rank's `sp_shard`
    rows with every rank's columns, in rank order."""
    tp = get_tensor_model_parallel_world_size()
    x = torch.nn.functional.pad(x, (0, 0, 0, rows * tp - x.shape[0]))
    send = x.view(tp, rows, -1).contiguous()
    recv = _all_to_all(send)
    return recv.transpose(0, 1).reshape(rows, -1)


def _all_to_all(x: torch.Tensor) -> torch.Tensor:
    comm = get_tp_group().device_communicator
    assert comm is not None
    return comm.all_to_all_single(x)
