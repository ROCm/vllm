# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 DSpark drafter running decode steps on gfx1250 Gluon TDM monokernels.

Preserves exact weights and names of `Qwen3DSparkForCausalLM`. Each hook serves
only the Kimi-K3.1 TP4 BF16 causal sliding-window shapes within the verified
crossover range (`mono_max_rows = 128`) and falls back to the stock path otherwise.
"""

from __future__ import annotations

import torch

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)
from vllm.v1.attention.backends.utils import set_triton_ptr_range

from . import runtime as rt
from .draft_head_gfx1250 import OWN, RANKS, VOCAB

logger = init_logger(__name__)

MAX_ROWS = 128
MAX_CONTEXT_ROWS = 128


class MonoQwen3DSparkModel(Qwen3DSparkModel):
    """`Qwen3DSparkModel` whose forward and context K/V run Gluon TDM monokernels."""

    mono: rt.DSparkMono | None = None
    mono_stages = frozenset({"qkv", "gate_up", "ctx_kv", "final_norm", "markov"})
    mono_max_rows = MAX_ROWS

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
            qsl = getattr(md, "query_start_loc", None)
            seq_lens = getattr(md, "seq_lens", None)
            table = getattr(md, "block_table", None)
            max_q = getattr(md, "max_query_len", None)
            max_k = getattr(md, "max_seq_len", None)
            n_act = getattr(md, "num_actual_tokens", rows)
            if (
                qsl is None
                or seq_lens is None
                or table is None
                or max_q is None
                or max_k is None
            ):
                return None
            num_seqs = seq_lens.shape[0]
            ok = (
                getattr(md, "causal", None) is True
                and getattr(md, "rswa_window", None) is None
                and getattr(md, "mm_prefix_range_tensor", None) is None
                and kv_cache.dtype == torch.bfloat16
                and kv_cache.shape[1] == rt.KV_HEADS
                and kv_cache.shape[3] == 2 * rt.HEAD_DIM
                and attn.sliding_window is not None
                and attn.sliding_window >= 1
                and 1 <= max_q <= rt.MAX_QUERY_LEN
                and 1 <= num_seqs <= self.mono.max_seqs
                and 1 <= n_act <= rows
                and qsl.dtype == seq_lens.dtype == table.dtype == torch.int32
                and qsl.shape[0] >= num_seqs + 1
                and table.shape[0] >= num_seqs
                and slots.dtype == torch.int64
                and slots.is_contiguous()
                and slots.shape[0] >= rows
            )
            if not ok:
                return None
            key_cache, value_cache = kv_cache.transpose(1, 2).split(rt.HEAD_DIM, dim=-1)
            set_triton_ptr_range(kv_cache, key_cache, value_cache)
            metas.append(
                {
                    "key_cache": key_cache,
                    "value_cache": value_cache,
                    "slot_mapping": slots,
                    "block_table": table,
                    "query_start_loc": qsl,
                    "seq_lens": seq_lens,
                    "num_seqs": num_seqs,
                    "num_actual_tokens": n_act,
                    "max_query_len": max_q,
                    "max_seq_len": max_k,
                    "sliding_window": attn.sliding_window,
                }
            )
        return metas

    def _mono_attention_stock(
        self, q: torch.Tensor, meta: dict, out: torch.Tensor
    ) -> None:
        """Stock aiter swa_split_attention for causal sliding-window draft decode."""
        fn = getattr(self, "_mono_swa_split_fn", None)
        if fn is None:
            from aiter.ops.triton.attention.swa_split_attention import (
                swa_split_attention,
            )

            fn = swa_split_attention
            self._mono_swa_split_fn = fn

        n_act = meta["num_actual_tokens"]
        fn(
            q[:n_act],
            meta["key_cache"],
            meta["value_cache"],
            out[:n_act],
            meta["query_start_loc"],
            meta["max_query_len"],
            meta["seq_lens"],
            meta["max_seq_len"],
            rt.HEAD_DIM**-0.5,
            True,
            (meta["sliding_window"] - 1, 0),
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
            and positions.is_contiguous()
            and positions.shape[0] >= rows
        )
        pair = getattr(self, "_tp4_pair", None)
        ar = pair.draft_reduce(rows) if pair is not None else None
        metas = self._mono_attention(rows) if ok else None
        if metas is None:
            if ar is not None:
                raise RuntimeError("Invalid DSpark metadata during TP4 capture")
            return super().forward(input_ids, positions, input_embeds)

        mono, res, h = self.mono, input_embeds, None
        flip = 0
        fused = all(
            mono.fuses_attention(
                m["num_seqs"], rows, m["max_query_len"], m["sliding_window"]
            )
            for m in metas
        )
        for i, (layer, meta) in enumerate(zip(self.layers, metas, strict=True)):
            res_out = mono.res[flip][:rows] if h is not None else None
            if fused:
                h = mono.attention_half(
                    self._mono_layers[i],
                    self._mono_cos_sin,
                    res,
                    h,
                    res_out,
                    positions,
                    meta,
                    self._rms_norm_eps,
                )
                # With `ar` the next kernel sums over the ranks.
                if ar is None:
                    h = tensor_model_parallel_all_reduce(h)
            else:
                mono.qkv(
                    self._mono_layers[i],
                    self._mono_cos_sin,
                    res,
                    h,
                    res_out,
                    positions,
                    meta["key_cache"],
                    meta["value_cache"],
                    meta["slot_mapping"],
                    self._rms_norm_eps,
                    ar=ar,
                )
                attn_out = mono.attn_out[:rows]
                self._mono_attention_stock(
                    mono.q[:rows].view(rows, rt.Q_HEADS, rt.HEAD_DIM),
                    meta,
                    attn_out.view(rows, rt.Q_HEADS, rt.HEAD_DIM),
                )
                if ar is None:
                    h, _ = layer.self_attn.o_proj(attn_out)
                else:
                    proj = layer.self_attn.o_proj
                    h = proj.quant_method.apply(proj, attn_out, bias=None)
            if res_out is not None:
                res, flip = res_out, flip ^ 1

            if "gate_up" in self.mono_stages:
                res_out = mono.res[flip][:rows]
                act = mono.gate_up(
                    self._mono_layers[i], res, h, res_out, self._rms_norm_eps, ar=ar
                )
                res, flip = res_out, flip ^ 1
                # The attention launch adds an already summed input. The other
                # kernels behind this projection sum over the ranks themselves.
                if ar is None or (fused and i + 1 < len(metas)):
                    h, _ = layer.mlp.down_proj(act)
                else:
                    proj = layer.mlp.down_proj
                    h = proj.quant_method.apply(proj, act, bias=None)
            else:
                hidden, res = layer.post_attention_layernorm(h, res)
                h = layer.mlp(hidden)

        if "final_norm" in self.mono_stages:
            return mono.final_norm(
                res,
                h,
                self.norm.weight,
                self._rms_norm_eps,
                out=torch.empty_like(h),
                ar=ar,
            )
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
        kv0 = self._attn_layers[0].kv_cache if self._attn_layers else None
        ok = (
            self.mono is not None
            and "ctx_kv" in self.mono_stages
            and self._fused_kv_weight is not None
            and self._fused_kv_bias is None
            and self._fused_kv_weight.dtype == torch.bfloat16
            and self._fused_kv_weight.is_contiguous()
            and tuple(self._fused_kv_weight.shape) == (rt.CTX_ROWS, rt.HIDDEN)
            and self._k_norm_weights.is_contiguous()
            and tuple(self._k_norm_weights.shape) == (rt.NUM_LAYERS, rt.HEAD_DIM)
            and 1 <= rows <= MAX_CONTEXT_ROWS
            and context_states.dtype == torch.bfloat16
            and context_states.is_contiguous()
            and context_positions.dtype == torch.int64
            and context_positions.is_contiguous()
            and context_positions.shape[0] >= rows
            and len(per_layer) == rt.NUM_LAYERS
            and all(
                s is not None
                and s.dtype == torch.int64
                and s.is_contiguous()
                and s.shape[0] >= rows
                for s in per_layer
            )
            and kv0 is not None
            and kv0.dtype == torch.bfloat16
            and kv0.dim() == 4
            and kv0.shape[1] == rt.KV_HEADS
            and kv0.shape[3] == 2 * rt.HEAD_DIM
            and all(
                a.kv_cache is not None
                and a.kv_cache.dtype == torch.bfloat16
                and a.kv_cache.shape == kv0.shape
                and a.kv_cache.stride() == kv0.stride()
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
            set_triton_ptr_range(attn.kv_cache, key_cache, value_cache)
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
        spec = vllm_config.speculative_config
        self._mono_n_spec = (
            spec.num_speculative_tokens
            if spec is not None and vllm_config.kernel_config.rocm_dspark_markov_loop
            else None
        )

    def process_weights_after_loading(self) -> None:
        if getattr(self, "_tp4_pair", None) is not None:
            raise RuntimeError("Reloading the TP4 draft requires fresh graphs")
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
            and model.norm.weight.dtype == torch.bfloat16
            and model.norm.weight.is_contiguous()
            and tuple(model.norm.weight.shape) == (rt.HIDDEN,)
            and model.hidden_norm.weight.dtype == torch.bfloat16
            and model.hidden_norm.weight.is_contiguous()
            and tuple(model.hidden_norm.weight.shape) == (rt.HIDDEN,)
            and all(
                layer.self_attn.qkv_proj.bias is None
                and layer.self_attn.o_proj.bias is None
                and layer.self_attn.v_scale is None
                and layer.self_attn.attention_sink_bias is None
                and layer.self_attn.sliding_window is not None
                and layer.self_attn.causal
                and layer.mlp.gate_up_proj.bias is None
                and layer.mlp.down_proj.bias is None
                for layer in model.layers
            )
            and model._rope_is_neox
            and model._rope_head_size == rt.HEAD_DIM
            and model._rope_cos_sin_cache.shape[1] == rt.HEAD_DIM
        )
        if not ok:
            logger.warning(
                "DSpark draft monokernel off: not Kimi-K3.1's TP4 draft shapes."
            )
            return
        for w in layers:
            w["gate_up_ilv"] = rt.make_interleaved_gate_up_weight(w["gate_up"])
        device = layers[0]["qkv"].device
        model._mono_layers = layers
        model._mono_cos_sin = model._rope_cos_sin_cache.to(torch.bfloat16).contiguous()
        model.mono = rt.DSparkMono(
            device, MAX_ROWS, max(self._mono_max_seqs, 16), MAX_CONTEXT_ROWS
        )
        tp = get_tp_group()
        if tp.world_size == RANKS:
            model.mono.connect_head(tp.cpu_group, tp.rank_in_group)
        if self._mono_n_spec is not None:
            group = tp.cpu_group if tp.world_size > 1 else None
            model.mono.prewarm_loop(self._mono_n_spec, group)
        model.do_not_compile = True
        logger.info(
            "DSpark draft Gluon TDM monokernel enabled (gfx1250, %d-row cap).", MAX_ROWS
        )

    def bind_tp4_collectives(self, target, cfg):
        from .tp4_pair import bind

        bind(target, self, cfg)

    def refresh_derived_weights(self):
        from .tp4_pair import refresh

        refresh(self)

    def sample_sequential(
        self, speculator, num_reqs: int, head_hidden: torch.Tensor
    ) -> bool:
        """LM head and Markov loop in one launch, or the Gluon TDM Markov loop
        (1 launch/position); False = stock fallback."""
        mono, head = self.model.mono, self.model.markov_head
        cache = speculator.draft_logits
        n_spec = speculator.num_speculative_steps
        w1, w2 = head.markov_w1.weight, head.markov_w2.weight
        vocab = w2.shape[0]
        ok = (
            mono is not None
            and "markov" in self.model.mono_stages
            and 1 <= num_reqs <= rt.MAX_MARKOV_REQS
            and n_spec >= 1
            and self.draft_id_to_target_id is None
            and self.logits_processor.scale == 1.0
            and not speculator.use_confidence_head
            and speculator.draft_watermarker is None
            and speculator.acceptance_estimator is None
            and not speculator.use_fp64_gumbel
            and w1.dtype == torch.bfloat16
            and w2.dtype == torch.bfloat16
            and w1.is_contiguous()
            and w2.is_contiguous()
            and w2.shape == (vocab, rt.MARKOV_RANK)
            and w1.shape[1] == rt.MARKOV_RANK
            and w1.shape[0] >= vocab
            and vocab % 16 == 0
            and speculator.draft_tokens.dtype == torch.int64
            and speculator.draft_tokens.shape[1] >= n_spec
            and speculator.input_buffers.input_ids.is_contiguous()
            and speculator._anchor_idx.is_contiguous()
            and speculator.sample_idx_mapping.is_contiguous()
            and speculator.sample_pos.is_contiguous()
            and speculator.seeds.is_contiguous()
            and (
                cache is None
                or (
                    cache.row_mapping is None
                    and cache.values.dtype == torch.bfloat16
                    and cache.values.stride(-1) == 1
                    and cache.values.shape[1] >= n_spec
                    and cache.values.shape[2] >= vocab
                    and speculator.temperature.is_contiguous()
                )
            )
        )
        if not ok:
            return False
        num_sample = num_reqs * n_spec
        # Keep the vocabulary sharded for the sampled TP4 shapes.
        # Only bypass the post-gather vocabulary slice for an unpadded head.
        processor = self.logits_processor
        sharded = (
            cache is not None
            and vocab == VOCAB
            and self.lm_head.tp_size == RANKS
            and self.lm_head.num_embeddings_per_partition == OWN
            and processor.use_all_gather
            and processor.org_vocab_size == vocab
            and not processor.logits_as_input
            and processor.soft_cap is None
            and processor.head_dtype in (None, torch.bfloat16)
        )
        weight = self.lm_head.weight
        if (
            sharded
            and mono.head is not None
            and mono.head.bucket(num_reqs, n_spec) is not None
            and not mono.prefers_loop(num_reqs, n_spec)
            and weight.dtype == head_hidden.dtype == torch.bfloat16
            and weight.shape == (OWN, rt.HIDDEN)
            and weight.is_contiguous()
            and head_hidden.is_contiguous()
            # Row (request, step) of the output is the one sampled for that step.
            and speculator.sample_from_anchor
            and speculator.num_query_per_req == n_spec
        ):
            mono.head.forward(
                head_hidden,
                weight,
                w1,
                w2,
                speculator.input_buffers.input_ids,
                speculator._anchor_idx,
                speculator.draft_tokens,
                speculator.sample_idx_mapping,
                speculator.sample_pos,
                speculator.temperature,
                speculator.seeds,
                cache.values,
                num_reqs,
                n_spec,
            )
            return True
        hidden = head_hidden[speculator.sample_indices[:num_sample]]
        rank_major = sharded and 2 <= num_reqs <= 8 and n_spec in (4, 5, 7)
        base_tp = 4 if rank_major else 1
        pair = getattr(self, "_tp4_pair", None)
        gathered = None
        if pair is not None and num_reqs == 1 and not rank_major:
            gathered = pair.logits(self, hidden, draft=True)
        if gathered is not None:
            base_logits = gathered
        elif rank_major:
            local_logits = self.compute_draft_logits_local(hidden)
            base_logits = tensor_model_parallel_all_gather(local_logits, dim=0)
        else:
            base_logits = self.compute_draft_logits(hidden)
        if base_logits.dtype != torch.bfloat16 or base_logits.shape != (
            num_sample * base_tp,
            vocab // base_tp,
        ):
            return False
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
            base_tp=base_tp,
        )
        return True
