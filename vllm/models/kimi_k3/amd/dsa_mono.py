# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1 DSA decode layer on gfx1250 with fused launches (opt-in).

A decode-only step of up to 64 rows runs the production kernels with the
indexer prologue and the MLA KV-cache write as one launch (same bytes), and
the request-local top-k mapped inside the sparse attention kernel. Default
off, each on its own flag because they have not beaten production yet:
fused_topk (aiter's filter + select as one Gluon launch, same indices),
fused_epilogue (split reduce + W_UV + sigmoid gate as one launch, bf16-level
difference) and merged_gemm (two merged projection GEMMs; changes cache bytes
and top-k picks). Stages hand off at launch boundaries; no kernel waits on
another workgroup.
"""

from typing import TYPE_CHECKING, cast

import torch

from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.linear import (
    KimiK3MergedQKVGateLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.sparse_attn_indexer import dcp_decode_logits_width
from vllm.model_executor.utils import refill_derived
from vllm.platforms.rocm import on_gfx1250
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

if TYPE_CHECKING:
    from .mla import KimiK3MultiHeadLatentAttentionWrapper

_MAX_ROWS = 64  # the one-launch top-k's row limit


class KimiK3DSADecodeMono:
    """Decode-only DSA layer chain; `forward` returns None for any other step."""

    def __init__(
        self,
        wrapper: "KimiK3MultiHeadLatentAttentionWrapper",
        merged_gemm: bool = False,
        fused_topk: bool = False,
        fused_epilogue: bool = False,
    ) -> None:
        self.wrapper = wrapper
        self.merged_gemm = merged_gemm
        self.fused_topk = fused_topk
        self.fused_epilogue = fused_epilogue
        self.w_front: torch.Tensor | None = None
        self.w_mid: torch.Tensor | None = None

    @staticmethod
    def supported(wrapper: "KimiK3MultiHeadLatentAttentionWrapper") -> bool:
        from .dsa import KimiK3DSAIndexer, KimiK3DSAIndexerKNorm

        attn, idx = wrapper.mla_attn, wrapper.indexer
        if not (on_gfx1250() and isinstance(idx, KimiK3DSAIndexer)):
            return False
        linears = (wrapper.fused_qkv_a_proj, wrapper.q_b_proj, idx.wq_index)
        return (
            idx.fp4_native
            and idx.dcp_scores is None
            and idx.index_head_dim == 128
            and isinstance(idx.k_index_norm, KimiK3DSAIndexerKNorm)
            and isinstance(wrapper.fused_qkv_a_proj, KimiK3MergedQKVGateLinear)
            and all(
                isinstance(m.quant_method, UnquantizedLinearMethod)
                and m.weight.dtype == torch.bfloat16
                for m in (*linears, idx.wkv_index)
            )
            and wrapper.rotary_emb is None
            and not wrapper.dcp_q_replicate
            and wrapper.kv_lora_rank == 512
            and wrapper.qk_rope_head_dim == 64
            and attn.kv_cache_dtype == "fp8_k3_mla_640"
            and attn.use_aiter_bf16_bmm
            and attn.impl.fuse_req_topk
            and attn.impl.sinks is None
            and not attn.use_pcp
            and attn.hisparse_cache is None
        )

    @torch.no_grad()
    def build_weights(self) -> None:
        """Merged GEMM weights, refilled in place so captured graphs keep them."""
        w = self.wrapper
        if not self.merged_gemm:
            return
        front = torch.cat([w.fused_qkv_a_proj.weight, w.indexer.wkv_index.weight])
        mid = torch.cat([w.q_b_proj.weight, w.indexer.wq_index.weight])
        refill_derived(self, "w_front", front.contiguous())
        refill_derived(self, "w_mid", mid.contiguous())

    def forward(self, hidden: torch.Tensor) -> torch.Tensor | None:
        w = self.wrapper
        attn, idx = w.mla_attn, w.indexer
        rows = hidden.shape[0]
        attn_metadata, _, kv_cache, slot_mapping = get_attention_context(
            attn.layer_name
        )
        metadata = get_forward_context().attn_metadata
        if (
            attn_metadata is None
            or slot_mapping is None
            or not isinstance(metadata, dict)
            or kv_cache.numel() == 0
            or attn_metadata.num_actual_tokens != attn_metadata.num_decode_tokens
            or attn_metadata.block_size & (attn_metadata.block_size - 1)
            or in_piecewise_cudagraph()
            or hidden.dtype != torch.bfloat16
            or not 0 < rows <= _MAX_ROWS
        ):
            return None
        m = cast(DeepseekV32IndexerMetadata, metadata[idx.k_cache.prefix])
        decode = m.decode
        if (
            m.num_prefills
            or decode is None
            or decode.requires_padding
            or m.num_decode_tokens != rows
            or m.slot_mapping.numel() != rows
            or slot_mapping.numel() != rows
            or decode.seq_lens.numel() != rows
        ):
            return None
        from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
            fit_kpool_indices_to_aiter,
        )
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
            rocm_mxfp4_paged_mqa_logits,
        )

        from .ops.dsa_mono import dsa_epilogue, dsa_prologue_pack

        N, P, R = w.num_heads, w.qk_nope_head_dim, w.qk_rope_head_dim
        L, V, Lq = w.kv_lora_rank, w.v_head_dim, w.q_lora_rank
        H, D = idx.index_num_heads, idx.index_head_dim
        if self.merged_gemm:
            from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
            from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

            if self.w_front is None:
                self.build_weights()
            assert self.w_front is not None and self.w_mid is not None
            # the larger GEMM's tuned config (the merged shapes have none)
            cfg = get_gemm_config(
                "GEMM-A16W16",
                rows,
                Lq + L + R + N * V,
                hidden.shape[1],
                backend="gluon",
            )[0]
            front = gemm_a16w16(hidden, self.w_front, config=dict(cfg))
            q_c, kv_c, k_pe, gate, index_k, index_v = front.split(
                [Lq, L, R, N * V, D, H], dim=-1
            )
            q_c, kv_c_normed = w._normalize_q_kv(q_c, kv_c)
            cfg = get_gemm_config(
                "GEMM-A16W16", rows, N * (P + R), Lq, backend="gluon"
            )[0]
            mid = gemm_a16w16(q_c, self.w_mid, config=dict(cfg))
            q = mid[:, : N * (P + R)].view(rows, N, P + R)
            index_q = mid[:, N * (P + R) :].view(rows, H, D)
        else:
            # 1-5: production projections and norm, unchanged
            qkv = w.fused_qkv_a_proj(hidden)[0]
            q_c, kv_c, k_pe, gate = qkv.split([Lq, L, R, N * V], dim=-1)
            q_c, kv_c_normed = w._normalize_q_kv(q_c, kv_c)
            q = w.q_b_proj(q_c)[0].view(rows, N, P + R)
            index_q = idx.wq_index(q_c)[0].view(rows, H, D)
            index_k, index_v = idx.wkv_index(hidden)[0].split([D, H], dim=-1)
        # 6: indexer prologue and the MLA KV record of the new tokens
        payload = hidden.new_empty((rows, H, D // 2), dtype=torch.uint8)
        scales = hidden.new_empty((rows, H, 4), dtype=torch.uint8)
        weights = hidden.new_empty((rows, H), dtype=torch.float32)
        norm = idx.k_index_norm
        dsa_prologue_pack(
            index_q,
            index_k,
            index_v,
            norm.weight,
            norm.bias,
            norm.eps,
            idx.k_cache.kv_cache,
            m.slot_mapping,
            idx.indexer_weight_scale,
            idx.index_softmax_scale,
            payload,
            scales,
            weights,
            kv_c_normed,
            k_pe,
            rocm_aiter_ops.k3_mla_640()._k3_mla_640_cache(kv_cache),
            slot_mapping.flatten().to(torch.int64),
        )
        # 7: MXFP4 logits over the indexer cache
        batch = decode.decode_lens.shape[0]
        logits = rocm_mxfp4_paged_mqa_logits(
            payload.reshape(batch, -1, H, D // 2),
            scales.reshape(batch, -1, H, 4),
            idx.k_cache.kv_cache.unsqueeze(-2),
            weights,
            decode,
            dcp_decode_logits_width(idx.max_model_len, 1, 1),
        )
        # 8: top-k: ascending indices, smallest-index ties (aiter's Gluon contract)
        topk = idx.topk_indices_buffer[:rows, : idx.topk_tokens]
        if self.fused_topk:
            from .ops.dsa_mono_topk import dsa_topk_decode_fused as topk_fn
        else:
            from aiter.ops.triton.topk_decode import (
                top_k_per_row_decode_gluon as topk_fn,
            )
        topk_fn(logits, 1, decode.seq_lens.reshape(-1), topk, idx.topk_tokens)
        # 9: absorb W_UK into q_nope
        q_nope, q_pe = q.split([P, R], dim=-1)
        ql_nope = q.new_empty((rows, N, L))
        attn._bf16_bmm(q_nope.transpose(0, 1), attn.W_UK_T, ql_nope.transpose(0, 1))
        # 10: sparse MLA over the fp8 cache, request-local top-k
        out = hidden.new_empty((rows, N * V))
        att = sparse_mla_fwd(
            (ql_nope, q_pe),
            kv_cache.view(torch.uint8),
            attn_metadata.paged_kv_indptr,
            attn_metadata.paged_kv_indices,
            attn.impl.scale,
            kv_lora_rank=L,
            qk_rope_head_dim=R,
            skip_reduce=self.fused_epilogue,
            has_invalid=False,
            kv_format="fp8_k3_mla_640",
            req_topk=(
                fit_kpool_indices_to_aiter(
                    attn.impl.topk_indices_buffer[:rows], attn_metadata.topk_tokens
                ),
                attn_metadata.req_id_per_token[:rows],
                attn_metadata.block_table,
            ),
        )
        if self.fused_epilogue:
            # 11: split reduce + W_UV + sigmoid gate
            return dsa_epilogue(att, attn.W_UV, gate, out)
        from aiter.ops.triton.fusions.fused_sigmoid_mul import fused_sigmoid_mul

        attn._v_up_proj(att, out=out)
        return fused_sigmoid_mul(out, gate)
