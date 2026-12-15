# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The stock Qwen3 DSpark drafter with its decode steps on the gfx1250 monokernels.

Same weights and names as `Qwen3DSparkForCausalLM`. Each hook serves only the
shapes the kernels are built for (one TP4 rank of Kimi-K3.1's draft, BF16, causal
sliding window, at most 8 query tokens per request) and otherwise runs the stock
path. Numerics: the same rounding points as production; only FP32 summation
orders differ (see csrc/dspark_mono_gfx1250.cu).
"""

import torch

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)

from . import runtime as rt

logger = init_logger(__name__)

MAX_ROWS = 128
MAX_CONTEXT_ROWS = 16


class MonoQwen3DSparkModel(Qwen3DSparkModel):
    """`Qwen3DSparkModel` whose forward and context K/V run the monokernels."""

    mono: rt.DSparkMono | None = None
    # Stages on the monokernels; the others measured slower than the stock kernels.
    mono_stages = frozenset({"qkv", "ctx_kv", "final_norm"})
    # Largest draft step (rows = requests x query tokens) on the monokernels:
    # measured faster than the stock kernels up to 12 rows, slower from 16.
    mono_max_rows = 12

    def _mono_attention(self, rows: int) -> list[dict] | None:
        """Per-layer cache views and metadata, or None for a batch the kernels skip."""
        if not is_forward_context_available():
            return None
        if get_forward_context().attn_metadata is None:
            return None
        metas = []
        for layer in self.layers:
            attn = layer.self_attn
            md, _, kv_cache, slots = get_attention_context(attn.attn.layer_name)
            if md is None or kv_cache is None or slots is None or kv_cache.dim() != 4:
                return None
            qsl, seq_lens, table = md.query_start_loc, md.seq_lens, md.block_table
            num_seqs = seq_lens.shape[0]
            ok = (
                getattr(md, "causal", None) is True
                and kv_cache.dtype == torch.bfloat16
                and attn.sliding_window is not None
                and md.max_query_len <= rt.MAX_QUERY_LEN
                and 1 <= num_seqs <= self.mono.max_seqs
                and qsl.dtype == seq_lens.dtype == table.dtype == torch.int32
                and slots.dtype == torch.int64
                and slots.shape[0] >= rows
            )
            if not ok:
                return None
            key_cache, value_cache = kv_cache.transpose(1, 2).split(rt.HEAD_DIM, dim=-1)
            metas.append(
                {
                    "key_cache": key_cache,
                    "value_cache": value_cache,
                    "slot_mapping": slots,
                    "block_table": table,
                    "query_start_loc": qsl,
                    "seq_lens": seq_lens,
                    "num_seqs": num_seqs,
                    "max_query_len": md.max_query_len,
                    "max_seq_len": md.max_seq_len,
                }
            )
        return metas

    def _mono_attention_stock(
        self, q: torch.Tensor, meta: dict, out: torch.Tensor
    ) -> None:
        """The aiter swa_split attention the Triton backend runs for this drafter."""
        from aiter.ops.triton.attention.swa_split_attention import swa_split_attention

        window = self.layers[0].self_attn.sliding_window
        swa_split_attention(
            q,
            meta["key_cache"],
            meta["value_cache"],
            out,
            meta["query_start_loc"],
            meta["max_query_len"],
            meta["seq_lens"],
            meta["max_seq_len"],
            rt.HEAD_DIM**-0.5,
            True,
            (window - 1, 0),
            meta["block_table"],
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.mono is None:
            return super().forward(input_ids, positions, input_embeds)
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)
        rows = input_embeds.shape[0]
        ok = (
            1 <= rows <= self.mono_max_rows
            and input_embeds.dtype == torch.bfloat16
            and input_embeds.is_contiguous()
            and positions.dtype == torch.int64
        )
        metas = self._mono_attention(rows) if ok else None
        if metas is None:
            return super().forward(input_ids, positions, input_embeds)
        # Default hybrid: the fused qkv launch per layer; stock attention, o_proj
        # (+ all-reduce), post norm, MLP and final norm, which measured faster.
        mono, res, h = self.mono, input_embeds, None
        for i, (layer, meta) in enumerate(zip(self.layers, metas, strict=True)):
            kv = mono._kv_view(
                meta["key_cache"], meta["value_cache"], meta["slot_mapping"]
            )
            res_out = mono.res[i & 1][:rows] if h is not None else None
            mono.qkv(
                self._mono_layers[i],
                self._mono_cos_sin,
                res,
                h,
                res_out,
                positions,
                kv,
                self._rms_norm_eps,
            )
            res = res if res_out is None else res_out
            attn_out = mono.attn_out[:rows]
            self._mono_attention_stock(
                mono.q[:rows].view(rows, rt.Q_HEADS, rt.HEAD_DIM),
                meta,
                attn_out.view(rows, rt.Q_HEADS, rt.HEAD_DIM),
            )
            h, _ = layer.self_attn.o_proj(attn_out)
            hidden, res = layer.post_attention_layernorm(h, res)
            h = layer.mlp(hidden)
        if "final_norm" in self.mono_stages:
            # A copy: the kernel's output buffer is reused by the next step.
            return mono.final_norm(res, h, self.norm.weight, self._rms_norm_eps).clone()
        out, _ = self.norm(h, res)
        return out

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        rows = context_states.shape[0]
        per_layer = (
            list(context_slot_mapping)
            if isinstance(context_slot_mapping, (list, tuple))
            else [context_slot_mapping] * len(self.layers)
        )
        ok = (
            self.mono is not None
            and "ctx_kv" in self.mono_stages
            and self._fused_kv_weight is not None
            and self._fused_kv_bias is None
            and 1 <= rows <= MAX_CONTEXT_ROWS
            and context_states.dtype == torch.bfloat16
            and context_states.is_contiguous()
            and context_positions.dtype == torch.int64
            and all(s is not None and s.dtype == torch.int64 for s in per_layer)
            and all(
                a.kv_cache is not None and a.kv_cache.dim() == 4
                for a in self._attn_layers
            )
        )
        if not ok:
            super().precompute_and_store_context_kv(
                context_states, context_positions, context_slot_mapping
            )
            return
        caches = []
        for attn, slots in zip(self._attn_layers, per_layer, strict=True):
            key_cache, value_cache = attn.kv_cache.transpose(1, 2).split(
                rt.HEAD_DIM, dim=-1
            )
            caches.append((key_cache, value_cache, slots))
        self.mono.context_kv(
            context_states,
            context_positions,
            self._hidden_norm_weight,
            self._fused_kv_weight,
            self._k_norm_weights,
            self._mono_cos_sin,
            caches,
            self._rms_norm_eps,
        )


class MonoQwen3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    """Built in place of `Qwen3DSparkForCausalLM` when the monokernel flag is on."""

    model_cls = MonoQwen3DSparkModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._mono_max_seqs = vllm_config.scheduler_config.max_num_seqs

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        model = self.model
        layers = [
            {
                "input_norm": layer.input_layernorm.weight,
                "qkv": layer.self_attn.qkv_proj.weight,
                "q_norm": layer.self_attn.q_norm.weight,
                "k_norm": layer.self_attn.k_norm.weight,
                "o_proj": layer.self_attn.o_proj.weight,
                "post_norm": layer.post_attention_layernorm.weight,
                "gate_up": layer.mlp.gate_up_proj.weight,
                "down": layer.mlp.down_proj.weight,
            }
            for layer in model.layers
        ]
        attn0 = model.layers[0].self_attn
        shapes = {
            "qkv": (rt.QKV_ROWS, rt.HIDDEN),
            "o_proj": (rt.HIDDEN, rt.Q_SIZE),
            "gate_up": (2 * rt.INTER, rt.HIDDEN),
            "down": (rt.HIDDEN, rt.INTER),
        }
        ok = (
            len(layers) == rt.NUM_LAYERS
            and all(tuple(w[k].shape) == v for w in layers for k, v in shapes.items())
            and all(
                t.dtype == torch.bfloat16 and t.is_contiguous()
                for w in layers
                for t in w.values()
            )
            and attn0.qkv_proj.bias is None
            and attn0.o_proj.bias is None
            and attn0.v_scale is None
            and attn0.attention_sink_bias is None
            and model._rope_is_neox
            and model._rope_head_size == rt.HEAD_DIM
            and model._rope_cos_sin_cache.shape[1] == rt.HEAD_DIM
            and all(layer.self_attn.causal for layer in model.layers)
        )
        if not ok:
            logger.warning(
                "DSpark draft monokernel off: not Kimi-K3.1's TP4 draft shapes."
            )
            return
        device = layers[0]["qkv"].device
        model._mono_layers = layers
        model._mono_cos_sin = model._rope_cos_sin_cache.to(torch.bfloat16).contiguous()
        model.mono = rt.DSparkMono(
            rt.build_library(), device, MAX_ROWS, self._mono_max_seqs, MAX_CONTEXT_ROWS
        )
        # The monokernel path launches through ctypes, which torch.compile cannot trace.
        model.do_not_compile = True
        logger.info("DSpark draft monokernel enabled (gfx1250, %d-row cap).", MAX_ROWS)

    def sample_sequential(
        self, speculator, num_reqs: int, head_hidden: torch.Tensor
    ) -> bool:
        """The Markov loop as one launch per draft position; False = stock loop."""
        mono, head = self.model.mono, self.model.markov_head
        cache = speculator.draft_logits
        n_spec = speculator.num_speculative_steps
        ok = (
            mono is not None
            and "markov" in self.model.mono_stages
            and 1 <= num_reqs <= rt.MAX_MARKOV_REQS
            and self.draft_id_to_target_id is None
            and self.logits_processor.scale == 1.0
            and not speculator.use_confidence_head
            and speculator.draft_watermarker is None
            and speculator.acceptance_estimator is None
            and not speculator.use_fp64_gumbel
            and head.markov_w1.weight.dtype == torch.bfloat16
            and head.markov_w2.weight.dtype == torch.bfloat16
            and (
                cache is None
                or (cache.row_mapping is None and cache.values.dtype == torch.bfloat16)
            )
        )
        if not ok:
            return False
        num_sample = num_reqs * n_spec
        hidden = head_hidden[speculator.sample_indices[:num_sample]]
        base_logits = self.compute_draft_logits(hidden)
        if (
            base_logits.dtype != torch.bfloat16
            or base_logits.shape[1] != head.markov_w2.weight.shape[0]
        ):
            raise RuntimeError("dspark monokernel: unexpected draft logits")
        mono.markov(
            head.markov_w1.weight,
            head.markov_w2.weight,
            base_logits.contiguous(),
            speculator.input_buffers.input_ids,
            speculator._anchor_idx,
            speculator.draft_tokens,
            speculator.sample_idx_mapping,
            speculator.sample_pos,
            None if cache is None else speculator.temperature,
            speculator.seeds,
            None if cache is None else cache.values,
            num_reqs,
            n_spec,
        )
        return True
