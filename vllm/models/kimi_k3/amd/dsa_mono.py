# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1 DSA decode monokernel chain on gfx1250 (opt-in, up to 128 rows).

Replaces the 16-launch production decode path with a fused Gluon/Triton chain:
  1. Merged front GEMM `w_front` [5344, 7168] (qkv_a + gate + wkv_index) with
     per-M tuned Gluon TDM configs.
  2. Dual Q/KV RMSNorm.
  3. Merged mid GEMM `w_mid` [8704, 1536] (q_b + wq_index) with per-M tuned
     Gluon TDM configs.
  4. Fused `dsa_prologue_pack` (MXFP4 indexer prologue + fp8_k3_mla_640 KV pack).
  5. Fused zero-logits-HBM, zero-atomic `dsa_mxfp4_logits_topk` (exact ascending
     top-2048 across all M = 1..128, with exact on-device fallback).
  6. W_UK batched GEMM (Gluon TDM).
  7. Tuned `fp8_k3_mla_640` sparse MLA (BLOCK_H=16, power-of-2 splits, optimal
     warps) + TDM split-K reduce.
  8. Fused Gluon TDM+WMMA `dsa_vup_gate_tdm` (W_UV + sigmoid output gate).
  (o_proj runs immediately after in KimiK3MultiHeadLatentAttentionWrapper.)

All stages hand off at kernel boundaries; zero cross-workgroup spin-waits and
zero VGPR/SGPR spills across all custom kernels. Steps above 128 rows or
non-decode batches return None and fall back to production.
"""

from typing import TYPE_CHECKING, cast

import torch

from vllm import envs
from vllm.distributed import get_dcp_group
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

_MAX_ROWS = 128  # verified crossover M* = 128 on gfx1250 (auto-fallback above)
# Persistent FlyDSL monokernel M-thresholds (rows = batch * next_n). Above them the
# persistent kernels are not faster than the production Gluon/Triton chain, so
# forward_decode falls through to the production path. Merge rule: min() with any
# other per-stage threshold (e.g. indexer). DCP1 above 16 rows also asks
# dsa_persist_gfx1250.faster_than_chain for the number of requests.
_PERSIST_DSA_DCP1_MAX_ROWS = 48
_PERSIST_DSA_DCP_MAX_ROWS = 16
# Off: its sampled threshold misses on real contexts (many near-equal scores) and the
# exact fallback then takes 3.5-4.4 ms a layer at 340K keys (production: 0.05 ms).
_FUSED_LOGITS_TOPK_MIN_ROWS = 1 << 30


def _front_gemm_cfg(M: int) -> dict:
    """Per-M tuned Gluon TDM config for merged w_front (N=5344, K=7168)."""
    if M <= 4:
        return dict(
            BLOCK_M=16,
            BLOCK_N=32,
            BLOCK_K=512,
            NUM_BUFFERS=6,
            num_warps=2,
            kernel_type="compute_bound",
            waves_per_eu=1,
            REGISTER_STORE=1,
            SLICED_K=1,
            num_ctas=1,
        )
    if M <= 6:
        return dict(
            BLOCK_M=16,
            BLOCK_N=32,
            BLOCK_K=512,
            NUM_BUFFERS=4,
            num_warps=2,
            kernel_type="bandwidth_bound",
            waves_per_eu=1,
        )
    if M <= 16:
        return dict(
            BLOCK_M=16,
            BLOCK_N=64,
            BLOCK_K=512,
            NUM_BUFFERS=5,
            num_warps=2,
            kernel_type="compute_bound",
            waves_per_eu=1,
            REGISTER_STORE=1,
            SLICED_K=1,
            B2B_WMMA=1,
            num_ctas=2,
        )
    if M <= 32:
        return dict(
            BLOCK_M=32,
            BLOCK_N=64,
            BLOCK_K=256,
            NUM_BUFFERS=8,
            num_warps=4,
            kernel_type="compute_bound",
            waves_per_eu=4,
            REGISTER_STORE=1,
            SLICED_K=1,
            B2B_WMMA=0,
            num_ctas=2,
        )
    if M <= 64:
        return dict(
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=256,
            NUM_BUFFERS=6,
            num_warps=4,
            kernel_type="compute_bound",
            waves_per_eu=1,
            REGISTER_STORE=1,
            SLICED_K=1,
            num_ctas=2,
        )
    if M <= 96:
        return dict(
            BLOCK_M=128,
            BLOCK_N=64,
            BLOCK_K=256,
            NUM_BUFFERS=4,
            num_warps=4,
            kernel_type="compute_bound",
            waves_per_eu=1,
            REGISTER_STORE=1,
            SLICED_K=1,
            B2B_WMMA=1,
            num_ctas=2,
        )
    return dict(
        BLOCK_M=128,
        BLOCK_N=64,
        BLOCK_K=128,
        NUM_BUFFERS=6,
        num_warps=4,
        kernel_type="compute_bound",
        waves_per_eu=2,
        REGISTER_STORE=1,
        SLICED_K=1,
        B2B_WMMA=1,
        num_ctas=2,
    )


def _mid_gemm_cfg(M: int) -> dict:
    """Per-M tuned Gluon TDM config for merged w_mid (N=8704, K=1536)."""
    if M <= 12:
        return dict(
            BLOCK_M=16,
            BLOCK_N=32,
            BLOCK_K=256,
            NUM_BUFFERS=6,
            num_warps=2,
            kernel_type="bandwidth_bound",
            waves_per_eu=1,
        )
    if M <= 16:
        return dict(
            BLOCK_M=16,
            BLOCK_N=64,
            BLOCK_K=256,
            NUM_BUFFERS=6,
            num_warps=2,
            kernel_type="bandwidth_bound",
            waves_per_eu=1,
            num_ctas=2,
        )
    if M <= 64:
        return dict(
            BLOCK_M=64,
            BLOCK_N=128,
            BLOCK_K=128,
            NUM_BUFFERS=6,
            num_warps=4,
            kernel_type="compute_bound",
            waves_per_eu=1,
            REGISTER_STORE=1,
            SLICED_K=1,
            num_ctas=2,
        )
    return dict(
        BLOCK_M=128,
        BLOCK_N=128,
        BLOCK_K=128,
        NUM_BUFFERS=8,
        num_warps=4,
        kernel_type="compute_bound",
        waves_per_eu=4,
        REGISTER_STORE=1,
        SLICED_K=1,
        B2B_WMMA=1,
        num_ctas=4,
    )


def _smla_k3_plan(
    num_queries: int, num_heads: int, keys_per_row: int = 2048
) -> tuple[int, int, int] | None:
    """Tuned (BLOCK_H, kv_splits, num_warps) for K3.1 fp8_k3_mla_640."""
    if num_heads == 24 and keys_per_row >= 512:
        if num_queries <= 4:
            return (16, 32, 2)
        if num_queries <= 16:
            return (16, 16, 2)
        if num_queries <= 24:
            return (16, 16, 1)
        if num_queries <= 32:
            return (16, 8, 2)
        if num_queries <= 64:
            return (16, 8, 1)
        return (16, 4, 1)
    if num_heads == 96 and keys_per_row >= 256:
        if num_queries <= 4:
            return (16, 8, 2)
        if num_queries <= 8:
            return (16, 8, 1)
        if num_queries <= 12:
            return (16, 4, 1)
        if num_queries <= 16:
            return (16, 4, 2)
        if num_queries <= 32:
            return (16, 2, 1)
        if num_queries <= 64:
            return (16, 1, 2)
        return (32, 1, 2)
    return None


def dsa_sparse_mla_fwd(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    scale: float,
    topk: torch.Tensor,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    out: torch.Tensor,
    return_lse: bool = False,
    keys_per_row: int = 2048,
    req_topk: bool = True,
    plan_override: tuple[int, int, int] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Tuned fp8_k3_mla_640 sparse MLA decode (DCP1 H=24 & DCP4 H=96, optional LSE)."""
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.pa_decode_sparse import (
        _pa_decode_sparse_reduce as _pa_decode_sparse_reduce_gfx1250,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.attention.pa_decode_sparse_fp8 import (
        _pa_decode_sparse_fp8 as _pa_decode_sparse_fp8_gfx1250,
    )
    from aiter.ops.triton.attention.sparse_mla import (
        _K3_LAZY_TH,
        _k3_no_sink,
        sparse_mla_fwd,
    )
    from aiter.ops.triton.quant.fused_mxfp8_quant import (
        K3_MLA_640_NOPE,
        K3_MLA_640_REC,
        _k3_mla_640_cache,
    )

    num_queries, num_heads, nope = q_nope.shape
    plan = (
        plan_override
        if plan_override is not None
        else _smla_k3_plan(num_queries, num_heads, keys_per_row)
    )
    if plan is None or nope != K3_MLA_640_NOPE or (req_topk and topk.shape[1] < 512):
        kv_in = kv_cache.view(torch.uint8)
        if not req_topk:
            from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

            kv_in = flat_kv_row_view(kv_cache, kv_cache.shape[1])[0].view(torch.uint8)
            kv_in = kv_in.unsqueeze(1)
        res = sparse_mla_fwd(
            (q_nope, q_pe),
            kv_in,
            kv_indptr,
            kv_indptr if req_topk else topk,
            scale,
            kv_lora_rank=nope,
            qk_rope_head_dim=q_pe.shape[2],
            has_invalid=False,
            return_lse=return_lse,
            kv_format="fp8_k3_mla_640",
            keys_per_row=keys_per_row,
            req_topk=(topk, req_id, block_table) if req_topk else None,
            out=out,
        )
        return (res[0], res[1]) if return_lse else res[0]

    block_h, kv_splits, num_warps = plan
    if req_topk:
        cache = _k3_mla_640_cache(kv_cache.view(torch.uint8), "kv_buffer")
        num_blocks, block_size, _ = cache.shape
        blk_rows = cache.stride(0) // K3_MLA_640_REC
        rows_total = (num_blocks - 1) * blk_rows + block_size
        kv_indices_arg = topk
        req_id_arg, bt_arg = req_id, block_table
        bt_stride, max_blocks, topk_stride = (
            block_table.stride(0),
            block_table.shape[1],
            topk.stride(0),
        )
    else:
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        flat_kv = flat_kv_row_view(kv_cache, kv_cache.shape[1])[0].view(torch.uint8)
        cache = _k3_mla_640_cache(flat_kv.unsqueeze(1), "kv_buffer")
        num_blocks, block_size, _ = cache.shape
        blk_rows = cache.stride(0) // K3_MLA_640_REC
        rows_total = (num_blocks - 1) * blk_rows + block_size
        kv_indices_arg = topk
        req_id_arg = bt_arg = kv_indptr
        bt_stride = max_blocks = topk_stride = 0

    kv_nope = cache[..., :nope].view(torch.float8_e4m3fn)
    no_sink = _k3_no_sink(num_heads, q_nope.device)
    lse = (
        torch.empty((num_queries, num_heads), dtype=torch.float32, device=q_nope.device)
        if return_lse
        else None
    )

    heads_blocks = -(-num_heads // block_h)
    h_padded = heads_blocks * block_h
    if kv_splits == 1:
        part_m = part_l = part_acc = out
        pm_strides, pa_strides = (0, 0, 0), (0, 0, 0, 0)
    else:
        s_pad = 1 << (kv_splits - 1).bit_length()
        part_m = torch.empty(
            (num_queries, s_pad, h_padded), dtype=torch.float32, device=q_nope.device
        )
        part_l = torch.empty_like(part_m)
        part_acc = torch.empty(
            (num_queries, s_pad, h_padded, nope),
            dtype=torch.float32,
            device=q_nope.device,
        )
        pm_strides, pa_strides = part_m.stride(), part_acc.stride()

    _pa_decode_sparse_fp8_gfx1250[(num_queries, heads_blocks, kv_splits)](
        q_nope,
        kv_nope,
        kv_indices_arg,
        kv_indptr,
        part_m,
        part_l,
        part_acc,
        no_sink,
        out,
        lse if kv_splits == 1 else None,
        rows_total,
        blk_rows,
        num_blocks * block_size,
        req_id_arg,
        bt_arg,
        bt_stride,
        max_blocks,
        topk_stride,
        q_nope.stride(0),
        q_nope.stride(1),
        *pm_strides,
        *pa_strides,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_heads,
        kv_splits,
        float(scale),
        BLOCK_H=block_h,
        BLOCK_K=32,
        MAIN_BLOCK_SIZE=block_size,
        HAS_INVALID=False,
        HAS_LSE=return_lse and kv_splits == 1,
        NBUF=3,
        LAZY_TH=_K3_LAZY_TH,
        IDENT_ROWS=blk_rows == block_size,
        REQ_TOPK=req_topk,
        num_warps=num_warps,
        q_pe_ptr=q_pe,
        qpe_stride_t=q_pe.stride(0),
        qpe_stride_h=q_pe.stride(1),
        Q_BF16=True,
        waves_per_eu=1,
        num_ctas=1,
    )
    if kv_splits == 1:
        return (out, lse) if return_lse else out

    red_split = 2 if num_queries <= 16 else 1
    red_d = nope // red_split
    _pa_decode_sparse_reduce_gfx1250[(num_queries, num_heads, red_split)](
        part_m,
        part_l,
        part_acc,
        no_sink,
        kv_indptr,
        kv_indptr,
        out,
        *pm_strides,
        *pm_strides,
        *pa_strides,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_heads,
        nope,
        s_pad,
        BLOCK_H=1,
        BLOCK_D=red_d,
        BLOCK_K=32,
        HAS_EXTRA=False,
        lse_ptr=lse,
        HAS_LSE=return_lse,
        ALL_SPLITS=True,
        live_splits=kv_splits,
        num_warps=max(1, min(4 if s_pad >= 16 else 1, red_d // 32)),
        waves_per_eu=4,
    )
    return (out, lse) if return_lse else out


def _k31_dcp_output(
    group, partial, lse, seq_lens, qsl, rank, base_e, num_decodes=None, page_size=None
):
    from .hip_kernels.exchange import on, try_exchange
    from .ops.dsa_mono_dcp import dsa_correct_attn_out_hm, dsa_mask_empty_shards_

    if on():
        out = try_exchange(
            group, partial, lse, seq_lens, qsl, rank, base_e, num_decodes, page_size
        )
        if out is not None:
            return out
    dsa_mask_empty_shards_(lse, seq_lens, qsl)
    lses = group.all_gather(lse, dim=0).view(group.world_size, *lse.shape)
    corr_hm = dsa_correct_attn_out_hm(partial, lses, rank, is_base_e=base_e)
    return group.reduce_scatter(corr_hm, dim=0)


class KimiK3DSADecodeMono:
    """Decode-only DSA layer chain; `forward` returns None for any other step."""

    def __init__(
        self,
        wrapper: "KimiK3MultiHeadLatentAttentionWrapper",
    ) -> None:
        self.wrapper = wrapper
        self.w_front: torch.Tensor | None = None
        self.w_mid: torch.Tensor | None = None

    @staticmethod
    def supported(wrapper: "KimiK3MultiHeadLatentAttentionWrapper") -> bool:
        from .dsa import KimiK3DSAIndexer, KimiK3DSAIndexerKNorm

        attn, idx = wrapper.mla_attn, wrapper.indexer
        if not (on_gfx1250() and isinstance(idx, KimiK3DSAIndexer)):
            return False
        if envs.VLLM_BATCH_INVARIANT:
            return False
        dcp_ws = attn.impl.dcp_world_size
        dcp_ok = (
            dcp_ws == 1 and idx.dcp_scores is None and attn.impl.fuse_req_topk
        ) or (
            dcp_ws in (2, 4, 8)
            and idx.dcp_scores is not None
            and attn.dcp_manager is not None
            and attn.impl.can_return_lse_for_decode
        )
        linears = (wrapper.fused_qkv_a_proj, wrapper.q_b_proj, idx.wq_index)
        return (
            idx.fp4_native
            and dcp_ok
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
            and attn.impl.sinks is None
            and not attn.use_pcp
            and attn.hisparse_cache is None
        )

    @torch.no_grad()
    def build_weights(self) -> None:
        """Build merged weights and rebind originals (0 extra VRAM, reload-safe)."""
        w = self.wrapper
        n_qkv = w.fused_qkv_a_proj.weight.shape[0]
        w_front = refill_derived(
            self,
            "w_front",
            torch.cat(
                [w.fused_qkv_a_proj.weight, w.indexer.wkv_index.weight]
            ).contiguous(),
        )
        w.fused_qkv_a_proj.weight.data = w_front[:n_qkv]
        w.indexer.wkv_index.weight.data = w_front[n_qkv:]

        n_qb = w.q_b_proj.weight.shape[0]
        w_mid = refill_derived(
            self,
            "w_mid",
            torch.cat([w.q_b_proj.weight, w.indexer.wq_index.weight]).contiguous(),
        )
        w.q_b_proj.weight.data = w_mid[:n_qb]
        w.indexer.wq_index.weight.data = w_mid[n_qb:]

        from .dsa_persist_gfx1250.monokernel import clear_weight_caches

        clear_weight_caches()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor | None:
        out, _ = self.forward_decode(hidden, o_proj_weight=None)
        return out

    def forward_decode(
        self,
        hidden: torch.Tensor,
        *,
        o_proj_weight: torch.Tensor | None = None,
        merged_front=None,
        merged_core: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, bool]:
        w = self.wrapper
        attn, idx = w.mla_attn, w.indexer
        rows = hidden.shape[0]
        if merged_front is not None and (
            o_proj_weight is not None
            or merged_core is None
            or attn.impl.dcp_world_size != 1
            or not 1 <= rows <= 8
        ):
            return None, False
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
            or attn_metadata.num_actual_tokens != rows
            or attn_metadata.num_prefills != 0
            or getattr(attn_metadata, "shardq", None) is not None
            or in_piecewise_cudagraph()
            or hidden.dtype != torch.bfloat16
            or not 0 < rows <= _MAX_ROWS
        ):
            return None, False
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
            or decode.decode_lens.shape[0] == 0
            or rows % decode.decode_lens.shape[0] != 0
        ):
            return None, False
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
            fit_kpool_indices_to_aiter,
            triton_convert_req_index_to_global_index,
        )
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
            rocm_mxfp4_paged_mqa_logits,
        )

        from .ops.dsa_mono import dsa_prologue_pack
        from .ops.dsa_mono_epilogue import dsa_vup_gate_tdm
        from .ops.dsa_mono_logits_topk import dsa_mxfp4_logits_topk

        N, P, R = w.num_heads, w.qk_nope_head_dim, w.qk_rope_head_dim
        L, V, Lq = w.kv_lora_rank, w.v_head_dim, w.q_lora_rank
        H, D = idx.index_num_heads, idx.index_head_dim

        # 1-3: merged front/mid projections with per-M tuned Gluon TDM configs
        use_merged = (
            hidden.shape[1] == 7168
            and Lq + L + R + N * V + D + H == 5344
            and N * (P + R) + H * D == 8704
            and Lq == 1536
        )

        # Persistent FlyDSL gfx1250 monokernel branching cleanly on dcp_ws == 1 vs dcp_ws in (2, 4, 8):
        #   - DCP1 uses L1a (projections), L1b (index and select) and
        #     L2 (sparse MLA, reduce, W_UV, gate and optional output projection).
        #   - DCP2/4/8 split both L1 and L2 around the DCP collectives.
        #   - M > _PERSIST_DSA_DCP1_MAX_ROWS / _PERSIST_DSA_DCP_MAX_ROWS or non-uniform decode:
        #     cleanly falls back to existing Gluon/Triton path below.
        dcp_ws = attn.impl.dcp_world_size
        dcp_persist_ok = (dcp_ws == 1) or (
            dcp_ws in (2, 4, 8)
            and idx.dcp_scores is not None
            and attn.dcp_manager is not None
        )
        if (
            dcp_persist_ok
            and use_merged
            and hidden.is_cuda
            and hidden.is_contiguous()
            and 1
            <= rows
            <= (
                _PERSIST_DSA_DCP1_MAX_ROWS if dcp_ws == 1 else _PERSIST_DSA_DCP_MAX_ROWS
            )
            and N == 24
            and P == 128
            and R == 64
            and L == 512
            and V == 128
            and H == 32
            and D == 128
            and idx.topk_tokens == 2048
            and attn_metadata.topk_tokens == 2048
            and idx.k_cache.kv_cache.shape[1] == 64
            and w.q_a_layernorm is not None
            and w.kv_a_layernorm is not None
            and attn.W_UK_T is not None
            and attn.W_UV is not None
            and w.q_a_layernorm.weight.dtype == torch.bfloat16
            and w.kv_a_layernorm.weight.dtype == torch.bfloat16
            and idx.k_index_norm.weight.dtype == torch.float32
            and idx.k_index_norm.bias.dtype == torch.float32
            and attn.W_UK_T.dtype == torch.bfloat16
            and attn.W_UV.dtype == torch.bfloat16
        ):
            p_batch = decode.decode_lens.shape[0]
            p_next_n = rows // p_batch
            p_bt_idx = decode.block_table
            p_per_req = decode.write_max_decode_len
            if (
                p_next_n == 1
                and decode.decode_is_uniform
                and 1 < p_per_req <= 8
                and rows % p_per_req == 0
                and p_bt_idx.shape[0] == rows
            ):
                p_batch = rows // p_per_req
                p_next_n = p_per_req
                p_bt_idx = p_bt_idx[::p_per_req]
            mla_cache_u8 = rocm_aiter_ops.k3_mla_640()._k3_mla_640_cache(kv_cache)
            mla_bt = attn_metadata.block_table
            from .dsa_persist_gfx1250 import (
                faster_than_chain,
                run_persist_dsa_dcp_back,
                run_persist_dsa_dcp_front,
                run_persist_dsa_dcp_mla,
                run_persist_dsa_decode,
            )

            if (
                1 <= p_next_n <= 8
                and 1 <= p_batch <= 32
                and p_batch * p_next_n == rows
                and (p_next_n == 1 or decode.decode_is_uniform)
                and attn_metadata.num_decodes == p_batch
                and p_bt_idx.ndim == 2
                and p_bt_idx.stride(1) == 1
                and p_bt_idx.shape[0] >= p_batch
                and mla_bt.ndim == 2
                and mla_bt.stride(1) == 1
                and mla_bt.shape[0] >= p_batch
                and mla_cache_u8.ndim == 3
                and mla_cache_u8.shape[2] == 640
                and mla_cache_u8.stride(1) == 640
                and mla_cache_u8.stride(2) == 1
                and (mla_cache_u8.stride(0) * mla_cache_u8.element_size()) % 640 == 0
                and (
                    dcp_ws > 1
                    or faster_than_chain(
                        rows, p_batch, mla_bt.shape[1], o_proj_weight is not None
                    )
                )
            ):
                if merged_front is not None:
                    # Only k47 has the matching L1a and L1b ABI. Stable addresses
                    # are required in a descriptor shared by warmup and capture.
                    if (
                        p_batch != 1
                        or p_next_n != rows
                        or m.slot_mapping.dtype != torch.int64
                        or slot_mapping.dtype != torch.int64
                        or decode.seq_lens.dtype != torch.int32
                        or p_bt_idx.dtype != torch.int32
                        or mla_bt.dtype != torch.int32
                        or not m.slot_mapping.is_contiguous()
                        or not slot_mapping.is_contiguous()
                        or not decode.seq_lens.is_contiguous()
                    ):
                        return None, False
                if self.w_front is None:
                    self.build_weights()
                assert self.w_front is not None and self.w_mid is not None

                idx_slots = m.slot_mapping.reshape(-1)
                # DCP1 L1a can read the live int64 mapping on every graph replay.
                if idx_slots.dtype != torch.int32 and not (
                    dcp_ws == 1 and idx_slots.dtype == torch.int64
                ):
                    idx_slots = idx_slots.to(torch.int32)
                idx_slots = idx_slots.contiguous()
                mla_slots = slot_mapping.reshape(-1)
                if mla_slots.dtype != torch.int64:
                    mla_slots = mla_slots.to(torch.int64)
                mla_slots = mla_slots.contiguous()
                seq_lens = decode.seq_lens.reshape(-1)
                if seq_lens.dtype != torch.int32:
                    seq_lens = seq_lens.to(torch.int32)
                seq_lens = seq_lens.contiguous()

                topk_buf = idx.topk_indices_buffer[:rows, :2048]
                topk_out = (
                    topk_buf
                    if (
                        topk_buf.is_cuda
                        and topk_buf.is_contiguous()
                        and topk_buf.dtype == torch.int32
                    )
                    else None
                )
                fuse_o = o_proj_weight is not None
                norm = idx.k_index_norm
                if dcp_ws == 1:
                    out = run_persist_dsa_decode(
                        hidden_states=hidden,
                        **(
                            dict(merged_front=merged_front, core_out=merged_core)
                            if merged_front is not None
                            else {}
                        ),
                        w_front=self.w_front,
                        q_norm_w=w.q_a_layernorm.weight,
                        kv_norm_w=w.kv_a_layernorm.weight,
                        w_mid=self.w_mid,
                        k_norm_w=norm.weight,
                        k_norm_b=norm.bias,
                        w_uk_t=attn.W_UK_T,
                        w_uv=attn.W_UV,
                        w_o=o_proj_weight if fuse_o else None,
                        idx_cache=idx.k_cache.kv_cache,
                        idx_slots=idx_slots,
                        idx_bt=p_bt_idx,
                        seq_lens=seq_lens,
                        mla_cache=mla_cache_u8,
                        mla_slots=mla_slots,
                        mla_bt=mla_bt,
                        batch_size=p_batch,
                        next_n=p_next_n,
                        eps_q=w.q_a_layernorm.variance_epsilon,
                        eps_kv=w.kv_a_layernorm.variance_epsilon,
                        eps_idx=norm.eps,
                        idx_softmax_scale=idx.index_softmax_scale,
                        mla_sm_scale=attn.impl.scale,
                        skip_o_proj=not fuse_o,
                        topk_out=topk_out,
                        two_launch=True,
                        idx_weight_scale=idx.indexer_weight_scale,
                    )
                    return out, fuse_o
                else:
                    from .ops.dsa_mono_dcp import dsa_correct_attn_out_hm

                    dcp_group = get_dcp_group()
                    dcp_mgr = attn.dcp_manager
                    assert dcp_mgr is not None and idx.dcp_scores is not None
                    dcp_sc_buf = idx.dcp_scores[:rows, :2048]
                    dcp_sc_out = (
                        dcp_sc_buf
                        if (
                            dcp_sc_buf.is_cuda
                            and dcp_sc_buf.is_contiguous()
                            and dcp_sc_buf.dtype == torch.float32
                        )
                        else None
                    )
                    # DCP-L1: Front + Dual RMSNorm/KV pack + Mid + Sample/W_UK(packed BF16) + Indexer + Top-2048 w/ scores
                    local_topk, local_scores, mqa_q_local = run_persist_dsa_dcp_front(
                        hidden_states=hidden,
                        w_front=self.w_front,
                        q_norm_w=w.q_a_layernorm.weight,
                        kv_norm_w=w.kv_a_layernorm.weight,
                        w_mid=self.w_mid,
                        k_norm_w=norm.weight,
                        k_norm_b=norm.bias,
                        w_uk_t=attn.W_UK_T,
                        idx_cache=idx.k_cache.kv_cache,
                        idx_slots=idx_slots,
                        idx_bt=p_bt_idx,
                        seq_lens=seq_lens,
                        mla_cache=mla_cache_u8,
                        mla_slots=mla_slots,
                        batch_size=p_batch,
                        next_n=p_next_n,
                        eps_q=w.q_a_layernorm.variance_epsilon,
                        eps_kv=w.kv_a_layernorm.variance_epsilon,
                        eps_idx=norm.eps,
                        idx_softmax_scale=idx.index_softmax_scale,
                        topk_out=topk_out,
                        dcp_scores_out=dcp_sc_out,
                        idx_weight_scale=idx.indexer_weight_scale,
                    )
                    # Collective 1 & 2: score all-gather + query all-gather
                    scores_rm = (
                        dcp_group.all_gather(local_scores.view(torch.int32), dim=0)
                        .view(torch.float32)
                        .view(dcp_ws, rows, 2048)
                    )
                    if (
                        dcp_mgr.direct_query_gather_max_tokens == 0
                        and dcp_mgr.query_storage_heads is None
                    ):
                        q_src = dcp_group.all_gather(mqa_q_local, dim=0).view(
                            dcp_ws, rows, N, L + R
                        )
                        q_is_ag = True
                    else:
                        assert dcp_mgr.query_gather is not None
                        q_src = dcp_mgr.query_gather(mqa_q_local)
                        q_is_ag = False

                    # DCP-L2a: Fused score merge + native block_size slot map + q_ag unpack/FP8 + Sparse MLA + Reduce + Empty-Shard Mask
                    partial = None
                    if (
                        dcp_ws in (2, 4, 8)
                        and q_is_ag
                        and dcp_mgr.is_lse_base_on_e
                        and not dcp_mgr.use_a2a
                        and attn_metadata.block_size == mla_cache_u8.shape[1]
                        and attn_metadata.req_id_per_token is not None
                    ):
                        from .hip_kernels import hip_kernel

                        kernel = hip_kernel("sparse_decode")
                        if kernel is not None:
                            flat, phys = flat_kv_row_view(
                                mla_cache_u8, attn_metadata.block_size
                            )
                            partial = kernel.run(
                                q_src,
                                flat,
                                scores_rm,
                                local_topk,
                                attn_metadata.req_id_per_token[:rows],
                                mla_bt[:p_batch],
                                attn.impl.dcp_rank,
                                attn_metadata.block_size,
                                phys,
                                attn.impl.scale,
                                prod=False,
                                next_n=p_next_n,
                            )
                    if partial is None:
                        partial = run_persist_dsa_dcp_mla(
                            scores_rm=scores_rm,
                            local_topk=local_topk,
                            q_src=q_src,
                            mla_cache=mla_cache_u8,
                            mla_bt=mla_bt,
                            dcp_rank=attn.impl.dcp_rank,
                            next_n=p_next_n,
                            mla_sm_scale=attn.impl.scale,
                            is_lse_base_e=dcp_mgr.is_lse_base_on_e,
                            q_is_ag=q_is_ag,
                        )
                    att_partial, lse_partial = partial

                    # Collective 3 & 4: LSE combine + head reduce-scatter (or A2A combine)
                    if not dcp_mgr.use_a2a:
                        lses = dcp_group.all_gather(lse_partial, dim=0).view(
                            dcp_ws, rows, dcp_ws * N
                        )
                        corr_hm = dsa_correct_attn_out_hm(
                            att_partial,
                            lses,
                            attn.impl.dcp_rank,
                            is_base_e=dcp_mgr.is_lse_base_on_e,
                        )
                        att_in = dcp_group.reduce_scatter(corr_hm, dim=0)
                        att_is_hm = True
                    else:
                        decode_meta = attn_metadata.decode
                        dcp_sl = (
                            decode_meta.seq_lens
                            if decode_meta is not None
                            else attn_metadata.seq_lens[: attn_metadata.num_decodes]
                        )
                        qsl = attn_metadata.query_start_loc[
                            : attn_metadata.num_decodes + 1
                        ]
                        att_in = dcp_mgr.combine(
                            att_partial,
                            lse_partial,
                            seq_lens=dcp_sl,
                            query_start_loc=qsl,
                        )
                        att_is_hm = False

                    # DCP-L2b: Zero-transpose W_UV + Sigmoid Gate + optional fused o_proj (or core for K2!)
                    out = run_persist_dsa_dcp_back(
                        att=att_in,
                        w_uv=attn.W_UV,
                        w_o=o_proj_weight if fuse_o else None,
                        skip_o_proj=not fuse_o,
                        att_is_hm=att_is_hm,
                    )
                    return out, fuse_o
        if merged_front is not None:
            # No K2 has run yet. Never run the separate chain on unwritten x.
            return None, False
        if use_merged:
            from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

            if self.w_front is None:
                self.build_weights()
            assert self.w_front is not None and self.w_mid is not None
            front = gemm_a16w16(hidden, self.w_front, config=_front_gemm_cfg(rows))
            q_c, kv_c, k_pe, gate, index_k, index_v = front.split(
                [Lq, L, R, N * V, D, H], dim=-1
            )
            q_c, kv_c_normed = w._normalize_q_kv(q_c, kv_c)
            mid = gemm_a16w16(q_c, self.w_mid, config=_mid_gemm_cfg(rows))
            q = mid[:, : N * (P + R)].view(rows, N, P + R)
            index_q = mid[:, N * (P + R) :].view(rows, H, D)
        else:
            qkv = w.fused_qkv_a_proj(hidden)[0]
            q_c, kv_c, k_pe, gate = qkv.split([Lq, L, R, N * V], dim=-1)
            q_c, kv_c_normed = w._normalize_q_kv(q_c, kv_c)
            q = w.q_b_proj(q_c)[0].view(rows, N, P + R)
            index_q = idx.wq_index(q_c)[0].view(rows, H, D)
            index_k, index_v = idx.wkv_index(hidden)[0].split([D, H], dim=-1)

        # 4: fused indexer prologue + fp8_k3_mla_640 KV pack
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

        # 5: fused zero-logits-HBM MXFP4 logits + exact top-2048 (+ values for DCP)
        dcp_ws = attn.impl.dcp_world_size
        batch = decode.decode_lens.shape[0]
        next_n = rows // batch
        cp_interleave = idx.cp_interleave if dcp_ws > 1 else 1
        logits_width = dcp_decode_logits_width(idx.max_model_len, dcp_ws, cp_interleave)
        topk = idx.topk_indices_buffer[:rows, : idx.topk_tokens]
        dcp_scores = (
            idx.dcp_scores[:rows, : idx.topk_tokens]
            if dcp_ws > 1 and idx.dcp_scores is not None
            else None
        )
        q_idx = payload.reshape(batch, next_n, H, D // 2)
        qs_idx = scales.reshape(batch, next_n, H, 4)
        bt = decode.block_table
        per_req = decode.write_max_decode_len
        if (
            next_n == 1
            and decode.decode_is_uniform
            and 1 < per_req <= 8
            and rows % per_req == 0
            and bt.shape[0] == rows
        ):
            q_idx = q_idx.reshape(rows // per_req, per_req, H, D // 2)
            qs_idx = qs_idx.reshape(rows // per_req, per_req, H, 4)
            bt = bt[::per_req]
        can_fuse_lt = (
            rows >= _FUSED_LOGITS_TOPK_MIN_ROWS
            and H == 32
            and idx.topk_tokens == 2048
            and idx.k_cache.kv_cache.shape[1] == 64
            and q_idx.shape[1] <= 8
            and (logits_width > 0 if dcp_ws > 1 else logits_width > 16384)
        )
        if can_fuse_lt:
            dsa_mxfp4_logits_topk(
                q_idx,
                qs_idx,
                idx.k_cache.kv_cache,
                weights,
                decode.seq_lens.reshape(-1),
                bt,
                logits_width,
                topk,
                k=idx.topk_tokens,
                out_values=dcp_scores,
            )
        else:
            from vllm.models.kimi_k3.amd.hip_kernels import top_k_per_row_decode_gluon

            lengths = decode.seq_lens.reshape(-1)
            index_cache = idx.k_cache.kv_cache.unsqueeze(-2)
            verify_batch, verify_n = q_idx.shape[:2]
            if (
                dcp_ws == 1
                and 8192 < logits_width < (1 << 24)
                and verify_n in (6, 8)
                and 3 <= verify_batch <= 8
                and q_idx.dtype == torch.uint8
                and q_idx.is_contiguous()
                and qs_idx.dtype == torch.uint8
                and qs_idx.is_contiguous()
                and weights.dtype == torch.float32
                and weights.is_contiguous()
                and weights.shape == (rows, 32)
                and bt.shape[1] > 0
                and index_cache.shape[0] > 0
                and H == 32
                and D == 128
                and lengths.numel() == rows
                and lengths.is_contiguous()
                and lengths.dtype == torch.int32
                and index_cache.shape[1:] == (64, 1, 68)
                and index_cache.dtype == torch.uint8
                and index_cache.stride(1) == 68
                and index_cache.stride(-1) == 1
                and bt.shape[0] >= verify_batch
                and bt.stride(1) == 1
            ):
                # q_idx and bt already group flattened uniform decode rows
                # by request. Reuse the usual logits scratch across layers.
                from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
                    _decode_logits_workspace,
                )

                from .ops.dsa_split_logits import launch_split_logits

                logits = _decode_logits_workspace(rows, logits_width)
                launch_split_logits(
                    q_idx, qs_idx, index_cache, weights, lengths, bt, logits
                )
            else:
                logits = rocm_mxfp4_paged_mqa_logits(
                    payload.reshape(batch, -1, H, D // 2),
                    scales.reshape(batch, -1, H, 4),
                    index_cache,
                    weights,
                    decode,
                    logits_width,
                )
            if (
                dcp_ws == 1
                and (
                    rows in (18, 24, 30, 32, 36, 42, 48)
                    or (verify_n == 8 and rows in (40, 56, 64))
                )
                and idx.topk_tokens == 2048
                and 8192 < logits.shape[1] < (1 << 24)
                and lengths.is_contiguous()
            ):
                # Keep the DCP1 filter from overflowing on long rows with
                # concentrated high scores. Decisions use capture-time shapes.
                from .ops.dsa_split_topk import run_split_topk

                run_split_topk(logits, lengths, topk)
            else:
                top_k_per_row_decode_gluon(
                    logits,
                    1,
                    lengths,
                    topk,
                    idx.topk_tokens,
                    values=dcp_scores,
                )

        q_nope, q_pe = q.split([P, R], dim=-1)
        if dcp_ws == 1:
            # 6: absorb W_UK into q_nope
            ql_nope = q.new_empty((rows, N, L))
            attn._bf16_bmm(q_nope.transpose(0, 1), attn.W_UK_T, ql_nope.transpose(0, 1))

            # 7: tuned fp8_k3_mla_640 sparse MLA + TDM reduce
            att = hidden.new_empty((rows, N, L))
            kv_indices = fit_kpool_indices_to_aiter(
                attn.impl.topk_indices_buffer[:rows], attn_metadata.topk_tokens
            )
            # The attention kernel maps positions to slots with shifts: other block
            # sizes (2560) convert first, as production does.
            bs = attn_metadata.block_size
            req_topk = bs & (bs - 1) == 0
            if not req_topk:
                triton_convert_req_index_to_global_index(
                    attn_metadata.req_id_per_token[:rows],
                    attn_metadata.block_table,
                    kv_indices,
                    attn_metadata.paged_kv_indptr,
                    attn_metadata.paged_kv_indices,
                    BLOCK_STRIDE_ROWS=flat_kv_row_view(kv_cache, bs)[1],
                    BLOCK_SIZE=bs,
                    NUM_TOPK_TOKENS=attn_metadata.topk_tokens,
                )
                kv_indices = attn_metadata.paged_kv_indices
            dsa_sparse_mla_fwd(
                ql_nope,
                q_pe,
                kv_cache,
                attn_metadata.paged_kv_indptr,
                attn.impl.scale,
                kv_indices,
                attn_metadata.req_id_per_token[:rows],
                attn_metadata.block_table,
                att,
                req_topk=req_topk,
            )
        else:
            from .ops.dsa_mono_dcp import (
                dsa_correct_attn_out_hm,
                dsa_dcp_merge_scores,
                dsa_mask_empty_shards_,
                dsa_q_ag_unpack,
            )

            assert dcp_scores is not None
            dcp_group = get_dcp_group()
            dcp_mgr = attn.dcp_manager
            assert dcp_mgr is not None

            # 5b: DCP score dim=0 all-gather + fused Gluon owned-slot selection
            scores_rm = (
                dcp_group.all_gather(dcp_scores.view(torch.int32), dim=0)
                .view(torch.float32)
                .view(dcp_ws, rows, idx.topk_tokens)
            )
            from .hip_kernels import hip_kernel

            flat_kv, blk_stride_rows = flat_kv_row_view(
                kv_cache, attn_metadata.block_size
            )
            local_mla = None
            if (
                dcp_ws in (2, 4, 8)
                and idx.topk_tokens == 2048
                and hidden.dtype == torch.bfloat16
                and not dcp_mgr.use_a2a
                and dcp_mgr.direct_query_gather_max_tokens == 0
                and dcp_mgr.query_storage_heads is None
            ):
                local_mla = hip_kernel("sparse_decode")
            merge_args = (
                scores_rm,
                topk,
                attn_metadata.req_id_per_token[:rows],
                attn_metadata.block_table,
                attn.impl.dcp_rank,
                attn_metadata.block_size,
                blk_stride_rows,
            )
            fused_partial = None
            if local_mla is None:
                packed_slots, kv_indptr = dsa_dcp_merge_scores(*merge_args)

            # 6: in-place W_UK absorb into [M, N, L+R] + DCP query all-gather
            mqa_q_local = q.new_empty((rows, N, L + R))
            attn._bf16_bmm(
                q_nope.transpose(0, 1),
                attn.W_UK_T,
                mqa_q_local[..., :L].transpose(0, 1),
            )
            mqa_q_local[..., L:].copy_(q_pe)
            if (
                dcp_mgr.direct_query_gather_max_tokens == 0
                and dcp_mgr.query_storage_heads is None
            ):
                q_ag = dcp_group.all_gather(mqa_q_local, dim=0).view(
                    dcp_ws, rows, N, L + R
                )
                if local_mla is not None:
                    fused_partial = local_mla.run(
                        q_ag,
                        flat_kv,
                        *merge_args,
                        attn.impl.scale,
                        False,
                    )
                    if fused_partial is None:
                        packed_slots, kv_indptr = dsa_dcp_merge_scores(*merge_args)
                if fused_partial is None:
                    mqa_q = dsa_q_ag_unpack(q_ag)
            else:
                assert dcp_mgr.query_gather is not None
                mqa_q = dcp_mgr.query_gather(mqa_q_local)

            # 7: tuned fp8_k3_mla_640 sparse MLA (H = dcp_ws * N, return_lse=True)
            if fused_partial is not None:
                att_partial, lse_partial = fused_partial
            else:
                att_partial = hidden.new_empty((rows, dcp_ws * N, L))
                att_partial, lse_partial = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    dsa_sparse_mla_fwd(
                        mqa_q[..., :L],
                        mqa_q[..., L:],
                        kv_cache,
                        kv_indptr,
                        attn.impl.scale,
                        packed_slots,
                        attn_metadata.req_id_per_token[:rows],
                        attn_metadata.block_table,
                        att_partial,
                        return_lse=True,
                        keys_per_row=-(-attn_metadata.topk_tokens // dcp_ws),
                        req_topk=False,
                    ),
                )

            # 8a: DCP empty-shard mask + LSE combine + head reduce-scatter
            decode_meta = attn_metadata.decode
            seq_lens = (
                decode_meta.seq_lens
                if decode_meta is not None
                else attn_metadata.seq_lens[: attn_metadata.num_decodes]
            )
            qsl = attn_metadata.query_start_loc[: attn_metadata.num_decodes + 1]
            if not dcp_mgr.use_a2a:
                att = _k31_dcp_output(
                    dcp_group,
                    att_partial,
                    lse_partial,
                    seq_lens,
                    qsl,
                    attn.impl.dcp_rank,
                    dcp_mgr.is_lse_base_on_e,
                    attn_metadata.num_decodes,
                    attn_metadata.block_size,
                ).transpose(0, 1)
            else:
                att = dcp_mgr.combine(
                    att_partial,
                    lse_partial,
                    seq_lens=seq_lens,
                    query_start_loc=qsl,
                )

        # 8: fused Gluon TDM+WMMA W_UV + sigmoid output gate
        out = hidden.new_empty((rows, N * V))
        return dsa_vup_gate_tdm(att, attn.W_UV, gate, out), False
