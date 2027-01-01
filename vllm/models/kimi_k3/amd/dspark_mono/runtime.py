# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime buffer manager and dispatch helpers for gfx1250 DSpark draft monokernels."""

from __future__ import annotations

import torch
import triton

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.dspark_mono.draft_head_gfx1250 import DraftHead
from vllm.models.kimi_k3.amd.dspark_mono.draft_persist_gfx1250 import (
    WINDOW,
    DraftKey,
    DraftPersist,
)
from vllm.models.kimi_k3.amd.dspark_mono.markov_loop_gfx1250 import MarkovLoop
from vllm.models.kimi_k3.amd.dspark_mono.ops_gfx1250 import (
    CTX_ROWS,
    HEAD_DIM,
    HIDDEN,
    INTER,
    KV_HEADS,
    KV_SIZE,
    MARKOV_RANK,
    NUM_LAYERS,
    Q_HEADS,
    Q_SIZE,
    QKV_ROWS,
    ctx_kv_tdm,
    fast_add_rmsnorm,
    gate_up_silu_tdm,
    make_interleaved_gate_up_weight,
    markov_tdm,
    qkv_rope_kv_tdm,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

logger = init_logger(__name__)

MAX_QUERY_LEN = 8
MAX_MARKOV_REQS = 16
# Request buckets where one launch for the attention half of a layer beats four.
FUSED_ATTENTION_REQS = (1, 2)
# Request counts where gather + Markov loop beat the head kernel. Each step of the head
# kernel waits for the keys of the other GPUs, the loop runs on each GPU alone.
LOOP_REQS = (1, 4, 5, 6, 7, 8)
# Draft lengths whose loop kernels were read and tested.
LOOP_SPECS = (7,)


class DSparkMono:
    """Pre-allocated scratch buffers and Gluon TDM kernel dispatch for one TP4 rank."""

    def __init__(
        self,
        device: torch.device,
        max_rows: int = 128,
        max_seqs: int = 16,
        max_ctx: int = 128,
    ) -> None:
        self.device = device
        self.max_rows = max_rows
        self.max_seqs = max_seqs
        self.max_ctx = max_ctx

        def buf(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype, device=device)

        self.res = [buf(max_rows, HIDDEN), buf(max_rows, HIDDEN)]
        self.xn = buf(max(max_rows, max_ctx), HIDDEN)
        self.out = buf(max_rows, HIDDEN)
        self.q = buf(max_rows, Q_SIZE)
        self.attn_out = buf(max_rows, Q_SIZE)
        self.act = buf(max_rows, INTER)
        self.part_qkv = buf(max_rows * QKV_ROWS)
        self.part_ctx = buf(max_ctx * CTX_ROWS)
        self.cnt_qkv = buf(triton.cdiv(max_rows, 16) * 32 * 32, dtype=torch.int32)
        self.cnt_ctx = buf(triton.cdiv(max_ctx, 16) * 40 * 32, dtype=torch.int32)
        self.mk_emb = (
            buf(MAX_MARKOV_REQS, MARKOV_RANK),
            buf(MAX_MARKOV_REQS, MARKOV_RANK),
        )
        self.mk_best = buf(MAX_MARKOV_REQS * 16, dtype=torch.uint64)
        self.mk_cnt = buf(MAX_MARKOV_REQS * 32, dtype=torch.int32)
        self.persist = DraftPersist(device)
        for reqs in FUSED_ATTENTION_REQS:
            for first_layer in (True, False):
                self.persist.prepare(DraftKey(reqs, first_layer))
        self.head: DraftHead | None = None
        self.loop: MarkovLoop | None = None

    def connect_head(self, group, rank: int) -> None:
        """Set up the shared head on all ranks of the CPU group `group`, or on none."""
        ready = False
        try:
            head = DraftHead(self.device, group, rank)
            head.prewarm()
            ready = True
        except RuntimeError as err:
            logger.warning("DSpark draft head in one launch is off: %s", err)
        if tp_agree(ready, group):
            self.head = head

    def prewarm_loop(self, n_spec: int, group) -> None:
        """Build the Markov loop in one launch on all ranks of the CPU group, or on none."""
        if n_spec not in LOOP_SPECS:
            logger.warning("DSpark Markov loop is off for %d draft tokens", n_spec)
            return
        ready = False
        try:
            loop = MarkovLoop(self.device)
            loop.prewarm(n_spec)
            ready = True
        except Exception as err:
            logger.warning("DSpark Markov loop in one launch is off: %s", err)
        if tp_agree(ready, group):
            self.loop = loop
            logger.info("DSpark Markov loop in one launch enabled")

    def prefers_loop(self, num_reqs: int, n_spec: int) -> bool:
        """Whether gather and Markov loop serve a batch, not the shared head."""
        return (
            self.loop is not None
            and num_reqs in LOOP_REQS
            and self.loop.has(n_spec, 1 if num_reqs == 1 else 4)
        )

    @staticmethod
    def _check_kv(
        key_cache: torch.Tensor, value_cache: torch.Tensor, slot_map: torch.Tensor
    ) -> None:
        ok = (
            key_cache.is_cuda
            and value_cache.is_cuda
            and slot_map.is_cuda
            and key_cache.dtype == torch.bfloat16
            and value_cache.dtype == torch.bfloat16
            and key_cache.shape[2:] == (KV_HEADS, HEAD_DIM)
            and value_cache.shape == key_cache.shape
            and value_cache.stride() == key_cache.stride()
        )
        if not ok:
            raise RuntimeError(
                f"dspark monokernel bad KV cache view {tuple(key_cache.shape)}"
            )

    def qkv(
        self,
        w: dict[str, torch.Tensor],
        cos_sin: torch.Tensor,
        res_in: torch.Tensor,
        h_in: torch.Tensor | None,
        res_out: torch.Tensor | None,
        positions: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_map: torch.Tensor,
        eps: float,
        ar=None,
    ) -> None:
        """Residual add + input RMSNorm + TDM QKV GEMM + q/k norm + RoPE + KV insert."""
        rows = positions.shape[0]
        if not 1 <= rows <= self.max_rows or (h_in is not None) != (
            res_out is not None
        ):
            raise RuntimeError(f"dspark monokernel bad qkv call: {rows} rows")
        self._check_kv(key_cache, value_cache, slot_map)
        xn = self.xn[:rows]
        if ar is not None and h_in is not None:
            ar(h_in, res_in, w["input_norm"], xn, res_out, 1, eps)
        else:
            fast_add_rmsnorm(
                res_in,
                h_in,
                res_out,
                w["input_norm"],
                xn,
                eps,
                w_first=(h_in is not None),
            )
        qkv_rope_kv_tdm(
            xn,
            w["qkv"],
            w["q_norm"],
            w["k_norm"],
            cos_sin,
            positions,
            slot_map,
            self.q[:rows],
            key_cache,
            value_cache,
            self.part_qkv,
            self.cnt_qkv,
            eps,
        )

    def fuses_attention(
        self, num_seqs: int, rows: int, max_query_len: int, window: int
    ) -> bool:
        """Whether `attention_half` serves a batch."""
        bucket = self.persist.bucket(num_seqs, rows, max_query_len)
        return bucket in FUSED_ATTENTION_REQS and window == WINDOW

    def attention_half(
        self,
        w: dict[str, torch.Tensor],
        cos_sin: torch.Tensor,
        res_in: torch.Tensor,
        h_in: torch.Tensor | None,
        res_out: torch.Tensor | None,
        positions: torch.Tensor,
        meta: dict,
        eps: float,
    ) -> torch.Tensor:
        """`qkv`, attention and this rank's part of o_proj in one launch."""
        self._check_kv(meta["key_cache"], meta["value_cache"], meta["slot_mapping"])
        return self.persist.attention_half(
            w,
            cos_sin,
            res_in,
            h_in,
            res_out,
            positions,
            meta["slot_mapping"],
            meta["key_cache"],
            meta["value_cache"],
            meta["block_table"],
            meta["seq_lens"],
            meta["query_start_loc"],
            meta["num_seqs"],
            meta["max_query_len"],
            self.out[: res_in.shape[0]],
            eps,
        )

    def gate_up(
        self,
        w: dict[str, torch.Tensor],
        res_in: torch.Tensor,
        h_in: torch.Tensor,
        res_out: torch.Tensor,
        eps: float,
        ar=None,
    ) -> torch.Tensor:
        """Residual add + post RMSNorm + TDM gate_up GEMM + SiLU*mul."""
        rows = res_in.shape[0]
        if not 1 <= rows <= self.max_rows:
            raise RuntimeError(f"dspark monokernel bad gate_up call: {rows} rows")
        xn = self.xn[:rows]
        if ar is not None:
            ar(h_in, res_in, w["post_norm"], xn, res_out, 0, eps)
        else:
            fast_add_rmsnorm(
                res_in, h_in, res_out, w["post_norm"], xn, eps, w_first=True
            )
        gate_up_silu_tdm(xn, w["gate_up_ilv"], self.act[:rows])
        return self.act[:rows]

    def final_norm(
        self,
        res_in: torch.Tensor,
        h_in: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: torch.Tensor | None = None,
        ar=None,
    ) -> torch.Tensor:
        """Final residual add + RMSNorm; writes into `out` or `self.out[:rows]`."""
        rows = h_in.shape[0]
        if not 1 <= rows <= self.max_rows:
            raise RuntimeError(f"dspark monokernel bad final norm shape: {rows} rows")
        dst = self.out[:rows] if out is None else out
        if ar is not None:
            # The final residual is dead. Reuse the consumed gate/up workspace.
            ar(h_in, res_in, weight, dst, self.xn[:rows], 1, eps)
        else:
            fast_add_rmsnorm(res_in, h_in, None, weight, dst, eps, w_first=True)
        return dst

    def context_kv(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        w_hidden_norm: torch.Tensor,
        w_fused_kv: torch.Tensor,
        w_k_norms: torch.Tensor,
        cos_sin: torch.Tensor,
        caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        eps: float,
    ) -> None:
        """Hidden RMSNorm + 5-layer TDM K/V GEMM + k norm + RoPE + cache insert."""
        rows = x.shape[0]
        if not 1 <= rows <= self.max_ctx or len(caches) != NUM_LAYERS:
            raise RuntimeError(f"dspark monokernel bad context shape: {rows} rows")
        for kc, vc, sm in caches:
            self._check_kv(kc, vc, sm)
        xn = self.xn[:rows]
        fast_add_rmsnorm(x, None, None, w_hidden_norm, xn, eps, w_first=False)
        ctx_kv_tdm(
            xn,
            w_fused_kv,
            w_k_norms,
            cos_sin,
            positions,
            caches,
            self.part_ctx,
            self.cnt_ctx,
            eps,
        )

    def markov(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        base_logits: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_idx: torch.Tensor,
        draft_tokens: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        temperature: torch.Tensor | None,
        seeds: torch.Tensor,
        cache: torch.Tensor | None,
        num_reqs: int,
        n_spec: int,
        base_tp: int = 1,
    ) -> None:
        """Fused Gluon TDM Markov sampling loop (1 launch per speculative position)."""
        vocab = w2.shape[0]
        ok = (
            1 <= num_reqs <= MAX_MARKOV_REQS
            and w2.shape == (vocab, MARKOV_RANK)
            and w1.shape[1] == MARKOV_RANK
            and w1.shape[0] >= vocab
            and vocab % 16 == 0
            and base_tp in (1, 4)
            and base_logits.shape == (num_reqs * n_spec * base_tp, vocab // base_tp)
            and base_logits.is_contiguous()
            and draft_tokens.shape[1] >= n_spec
            and (
                cache is None or (cache.shape[1] >= n_spec and cache.shape[2] >= vocab)
            )
        )
        if not ok:
            raise RuntimeError("dspark monokernel bad Markov shapes")
        if self.loop is not None and self.loop.serves(
            w1,
            w2,
            input_ids,
            (anchor_idx, draft_tokens, idx_map, sample_pos, seeds),
            base_tp,
            temperature,
            cache,
            num_reqs,
            n_spec,
        ):
            self.loop.forward(
                w1,
                w2,
                base_logits,
                input_ids,
                anchor_idx,
                draft_tokens,
                idx_map,
                sample_pos,
                temperature,
                seeds,
                cache,
                num_reqs,
                n_spec,
                base_tp,
            )
            return
        markov_tdm(
            w1,
            w2,
            base_logits,
            input_ids,
            anchor_idx,
            draft_tokens,
            idx_map,
            sample_pos,
            temperature,
            seeds,
            cache,
            self.mk_emb,
            self.mk_best,
            self.mk_cnt,
            num_reqs,
            n_spec,
            base_tp=base_tp,
        )


__all__ = [
    "CTX_ROWS",
    "DSparkMono",
    "HEAD_DIM",
    "HIDDEN",
    "INTER",
    "KV_HEADS",
    "KV_SIZE",
    "MARKOV_RANK",
    "MAX_MARKOV_REQS",
    "MAX_QUERY_LEN",
    "NUM_LAYERS",
    "Q_HEADS",
    "Q_SIZE",
    "QKV_ROWS",
    "make_interleaved_gate_up_weight",
]
