# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent FlyDSL gfx1250 DSA / MLA Decode Monokernel (DCP1).

Collapses all 14 per-layer DSA decode launches (qkv_a -> o_proj) into 2 co-resident
persistent FlyDSL launches (`L1 + L2`, default — ABBA-proven 7–14 us faster than 1L
because `L2` is 22 KB and 100% L1 I-cache resident!) or 1 single persistent launch
(`two_launch=False`), using `256 CTAs` (occ=1/2) for M<=16 and `512 CTAs` (occ=2) for
M=17..48, 160 KB LDS, 0 VGPR spills, and bounded `s_memrealtime()` watchdogs:

  Launch 1 (`L1` — Front + Indexer + Tie-Safe Exact Top-2048):
    1. w_front [5344, 7168] BF16 TDM WMMA (Split-K=3)
    2. Dual Q/KV RMSNorm + fp8_k3_mla_640 KV pack (native block_size=2560/2304/pow2/any,
       arbitrary interleaved stride_mla_blk) + Indexer K LayerNorm/MXFP4 + V weights +
       Dynamic Heterogeneous-ISL Proportional Split Planner
    3. w_mid [8704, 1536] BF16 TDM WMMA (q_b + wq_index w/ fused MXFP4 Q quant)
    4. Parallel Per-Row Sample Threshold (S=1024 double-buffered) OVERLAPPED with W_UK +
       Fused MX-FP8 Q quantization directly into `q_fp8_buf [M, 24, 640]`
    5. Zero-HBM-Logits MXFP4 Paged MQA Indexer (pipelined FP4 WMMA + fastmath ReLU+FMA,
       BM=3 for M_PAD>=48) + 1024-bin LDS Exact Top-2048 Select + Parallel Refinement

  Launch 2 (`L2` — Sparse MLA + Fused Back, ~22 KB ELF):
    6. Native block_size & interleaved-stride Sparse MLA (`fp8_k3_mla_640`, 1-TDM Q load,
       4-wave parallel TDM gather, 4-stage KV ring, 4-way K-split QK, BF16 split-K partial)
    7. Fused Split-K LSE Reduce + W_UV [24, 128, 512] BF16 TDM WMMA + Sigmoid Output Gate
    8. Optional Fused o_proj [7168, 3072] BF16 TDM WMMA (`skip_o_proj=True` exposes
       `core [M, 3072]` directly for Stage B 4-GPU K2 handoff!)
"""

from __future__ import annotations

import functools
import math
from typing import Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int32, Int64, T

from . import common as _cm
from .common import (
    back_to_back_wmma,
    CPOL_DEV,
    CTRL_BAR0,
    CTRL_EPOCH,
    CTRL_REF_EPOCH,
    CTRL_WORDS,
    FRONT_N,
    HIDDEN,
    IDX_H,
    KV_LORA,
    LQ,
    N_HEADS,
    QK_NOPE,
    QK_ROPE,
    THREADS,
    TOPK,
    V_DIM,
    check_residency_and_spills,
    code_label,
    compile_launch,
    gptr_i32,
    grid_barrier,
    lds_ld_i32,
    lds_st_i32,
    probe,
    prefetch_code,
    prefetch_code_range,
    probe_begin,
    probe_remap,
    raw_barrier,
    rsrc,
    uni,
    wait_grid_counter,
)
from . import front_async as _fa
from . import front_direct as _fd
from . import front_idx as _fi
from . import pairs as _pairs
from .front_idx import (
    CTRL_ANY_LONG,
    H_BINS,
    NSL,
    TAB_STRIDE,
    run_front_and_indexer,
    stage_indexer_pass1,
    stage_indexer_refine_pass,
    stage_norms_and_packs,
    stage_refine_possible,
    stage_sample_thresh,
    stage_select_pass1,
    stage_select_refine,
    stage_w_front,
    stage_w_mid,
    stage_w_uk,
)
from . import mla_back
from .mla_back import run_mla_and_back

# L1a with independent wave groups (M <= 8, grid 256, see `front_async`).
L1A_ASYNC = 1
L1A_GATES = 1  # gate columns inside L1a
# L1a with 16-column front tiles and Q normalized inside W_MID (M <= 16, grid 256). 0 = split-K=3 build.
L1A_DIRECT = 0  # measured Dec 22: 5 us slower than the split-K build at 2x8
L1A_SLOTS = 6  # tiles of 256 columns in flight per K split
L1A_B2B = 1  # back-to-back matrix products
L1A_NAP = 40  # units of 64 clocks the gate tiles wait at the start
L2_IN_L1B = 1  # M <= 8 without o_proj: the attention runs inside L1b, on workgroups that are done with their first work
SPLIT_AHEAD = 1  # the attention splits start on their row's tokens, without waiting for the verdicts of all rows
L2_RED_FIRST = 64  # its reducers follow the sweep on workgroups 64..64+24*M-1, its splits the columns on 256..511
MAX_PERSIST_M = 48
MAX_PERSIST_NEXT_N = 8
MAX_PERSIST_BATCH = 32
_PERSIST_LDS_BYTES = 163840  # 160 KB <= 320 KB / 2 -> allows occ >= 2 (512 CTAs)!
_L2_ROWS_LDS_BYTES = mla_back.L2_ROWS_LDS_BYTES
_L1A_LDS_BYTES = (
    319488  # 312 KB <= 320 KB -> occ == 1 at grid=256 (5-6 stage TDM rings!)
)


class _PersistDsaWorkspace:
    """Compact per-device singleton scratch workspace (~28.3 MB = 0.028 GB VRAM).
    Zero per-call allocations; 100% CUDA-graph safe."""

    def __init__(self, device: torch.device):
        self.device = device
        self.sk_front = torch.empty(
            (84, 6, MAX_PERSIST_M, 64), dtype=torch.float32, device=device
        )
        self.front_out = torch.empty(
            (MAX_PERSIST_M, FRONT_N), dtype=torch.bfloat16, device=device
        )
        # Two hand-off copies of `front_async`; a zero dword means "not stored yet".
        self.front_xq = torch.zeros((_fa.XQ_WORDS,), dtype=torch.int32, device=device)
        self.q_c_norm = torch.empty(
            (MAX_PERSIST_M, LQ), dtype=torch.bfloat16, device=device
        )
        self.q_nope = torch.empty(
            (MAX_PERSIST_M, N_HEADS, QK_NOPE), dtype=torch.bfloat16, device=device
        )
        self.q_pe = torch.empty(
            (MAX_PERSIST_M, N_HEADS, QK_ROPE), dtype=torch.bfloat16, device=device
        )
        self.q_fp8 = torch.empty(
            (MAX_PERSIST_M, N_HEADS, 640), dtype=torch.uint8, device=device
        )
        self.q_payload = torch.empty(
            (MAX_PERSIST_M, IDX_H, 64), dtype=torch.uint8, device=device
        )
        self.q_scales = torch.empty(
            (MAX_PERSIST_M, IDX_H, 4), dtype=torch.uint8, device=device
        )
        self.weights = torch.empty(
            (MAX_PERSIST_M, IDX_H), dtype=torch.float32, device=device
        )
        self.cand_buf = torch.empty(
            (MAX_PERSIST_M, NSL, 2), dtype=torch.int32, device=device
        )
        self.ovf_buf = torch.zeros((1,), dtype=torch.int32, device=device)
        self.mail = torch.empty(
            (_pairs.MAIL_WORDS,), dtype=torch.int32, device=device
        )  # see pairs.py
        self.tie_buf = torch.empty(
            (MAX_PERSIST_M, TOPK), dtype=torch.int32, device=device
        )
        self.smp_keys = torch.empty(
            (_fa.ROWS, _fi.SMP_WORDS), dtype=torch.int32, device=device
        )  # see front_idx.store_sample_keys
        self.hist_buf = torch.empty(
            (MAX_PERSIST_M, H_BINS), dtype=torch.int32, device=device
        )
        self.idx_tab = torch.empty(
            (MAX_PERSIST_M, TAB_STRIDE), dtype=torch.int32, device=device
        )
        self.topk_out = torch.empty(
            (MAX_PERSIST_M, TOPK), dtype=torch.int32, device=device
        )
        self.mla_partial = torch.empty(
            (512, N_HEADS, KV_LORA), dtype=torch.bfloat16, device=device
        )
        self.mla_lse = torch.empty((512, N_HEADS), dtype=torch.float32, device=device)
        self.core_tmp = torch.empty(
            (MAX_PERSIST_M, N_HEADS * V_DIM), dtype=torch.bfloat16, device=device
        )
        # Dedicated monotonic barrier control words per kernel variant so switching
        # grid=256/512, 1L/2L, or skip_o_proj=False/True never drifts barrier counters.
        self.ctrls = {
            (g, op): torch.zeros((CTRL_WORDS,), dtype=torch.int32, device=device)
            for g in (256, 512)
            for op in (False, True)
        }
        self.ctrls_l1 = {
            g: torch.zeros((CTRL_WORDS,), dtype=torch.int32, device=device)
            for g in (256, 512)
        }
        self.ctrls_l1a = {
            g: torch.zeros((CTRL_WORDS,), dtype=torch.int32, device=device)
            for g in (256, 512)
        }
        # More than 16 rows wait on barrier slots that the path for up to 16 rows never advances: a buffer for each.
        self.ctrls_l1b = {
            (g, wide): torch.zeros((CTRL_WORDS,), dtype=torch.int32, device=device)
            for g in (256, 512)
            for wide in (False, True)
        }
        self.ctrls_l2 = {
            (g, op): torch.zeros((CTRL_WORDS,), dtype=torch.int32, device=device)
            for g in (256, 512)
            for op in (False, True)
        }
        self.ctrls_l1_dcp: dict[int, torch.Tensor] = {}
        self.ctrls_l1a_dcp: dict[int, torch.Tensor] = {}
        self.ctrls_l1b_dcp: dict[int, torch.Tensor] = {}
        self.ctrls_dcp_l2a: dict[tuple, torch.Tensor] = {}
        self.ctrls_dcp_l2b: dict[tuple, torch.Tensor] = {}
        self._dcp_ready = False
        self.ctrl = self.ctrls[(256, True)]

    def ensure_dcp(self) -> None:
        """Lazily allocate ~34 MB DCP scratch buffers on first DCP > 1 call (0 VRAM overhead for DCP1!)."""
        if self._dcp_ready:
            return
        d = self.device
        self.tie_vals = torch.empty((MAX_PERSIST_M, TOPK), dtype=torch.int32, device=d)
        self.dcp_scores = torch.empty(
            (MAX_PERSIST_M, TOPK), dtype=torch.float32, device=d
        )
        self.dcp_q_local = torch.empty(
            (MAX_PERSIST_M, N_HEADS, KV_LORA + QK_ROPE), dtype=torch.bfloat16, device=d
        )
        self.dcp_owned_slots = torch.empty(
            (MAX_PERSIST_M, TOPK), dtype=torch.int32, device=d
        )
        self.dcp_owned_cnt = torch.empty((MAX_PERSIST_M,), dtype=torch.int32, device=d)
        self.dcp_q_fp8 = torch.empty(
            (MAX_PERSIST_M, 8 * N_HEADS, 640), dtype=torch.uint8, device=d
        )
        self.dcp_mla_partial = torch.empty(
            (512, 32, KV_LORA), dtype=torch.bfloat16, device=d
        )
        self.dcp_mla_lse = torch.empty((512, 32), dtype=torch.float32, device=d)
        self.dcp_att_partial = torch.empty(
            (MAX_PERSIST_M, 8 * N_HEADS, KV_LORA), dtype=torch.bfloat16, device=d
        )
        self.dcp_lse_partial = torch.empty(
            (MAX_PERSIST_M, 8 * N_HEADS), dtype=torch.float32, device=d
        )
        for g in (256, 512):
            self.ctrls_l1_dcp[g] = torch.zeros(
                (CTRL_WORDS,), dtype=torch.int32, device=d
            )
            self.ctrls_l1a_dcp[g] = torch.zeros(
                (CTRL_WORDS,), dtype=torch.int32, device=d
            )
            self.ctrls_l1b_dcp[g] = torch.zeros(
                (CTRL_WORDS,), dtype=torch.int32, device=d
            )
        self._dcp_ready = True

    def get_ctrl(self, grid_blocks: int, has_o_proj: bool) -> torch.Tensor:
        return self.ctrls[(grid_blocks, has_o_proj)]

    def get_ctrl_l1(self, grid_blocks: int) -> torch.Tensor:
        return self.ctrls_l1[grid_blocks]

    def get_ctrl_l1a(self, grid_blocks: int) -> torch.Tensor:
        return self.ctrls_l1a[grid_blocks]

    def get_ctrl_l1b(self, grid_blocks: int, wide: bool = False) -> torch.Tensor:
        return self.ctrls_l1b[grid_blocks, wide]

    def get_ctrl_l2(self, grid_blocks: int, has_o_proj: bool) -> torch.Tensor:
        return self.ctrls_l2[(grid_blocks, has_o_proj)]

    def get_ctrl_l1_dcp(self, grid_blocks: int) -> torch.Tensor:
        self.ensure_dcp()
        return self.ctrls_l1_dcp[grid_blocks]

    def get_ctrl_l1a_dcp(self, grid_blocks: int) -> torch.Tensor:
        self.ensure_dcp()
        return self.ctrls_l1a_dcp[grid_blocks]

    def get_ctrl_l1b_dcp(self, grid_blocks: int) -> torch.Tensor:
        self.ensure_dcp()
        return self.ctrls_l1b_dcp[grid_blocks]

    def get_ctrl_dcp_l2a(self, key: tuple) -> torch.Tensor:
        self.ensure_dcp()
        c = self.ctrls_dcp_l2a.get(key)
        if c is None:
            c = torch.zeros((CTRL_WORDS,), dtype=torch.int32, device=self.device)
            self.ctrls_dcp_l2a[key] = c
        return c

    def get_ctrl_dcp_l2b(self, key: tuple) -> torch.Tensor:
        self.ensure_dcp()
        c = self.ctrls_dcp_l2b.get(key)
        if c is None:
            c = torch.zeros((CTRL_WORDS,), dtype=torch.int32, device=self.device)
            self.ctrls_dcp_l2b[key] = c
        return c

    def any_health_fault(self) -> bool:
        all_ctrls = (
            *self.ctrls.values(),
            *self.ctrls_l1.values(),
            *self.ctrls_l1a.values(),
            *self.ctrls_l1b.values(),
            *self.ctrls_l2.values(),
            *self.ctrls_l1_dcp.values(),
            *self.ctrls_l1a_dcp.values(),
            *self.ctrls_l1b_dcp.values(),
            *self.ctrls_dcp_l2a.values(),
            *self.ctrls_dcp_l2b.values(),
        )
        return any(int(c[30].item()) != 0 for c in all_ctrls)


_WORKSPACES: dict[int, _PersistDsaWorkspace] = {}
_W_UK_NK_CACHE: dict[tuple[int, tuple[int, ...], tuple[int, ...]], torch.Tensor] = {}
_W_UV_KN_CACHE: dict[tuple[int, tuple[int, ...], tuple[int, ...]], torch.Tensor] = {}


def clear_weight_caches() -> None:
    """Clear transposed W_UK / W_UV weight caches (safe across weight reloads)."""
    _W_UK_NK_CACHE.clear()
    _W_UV_KN_CACHE.clear()


def get_workspace(device: torch.device) -> _PersistDsaWorkspace:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACES.get(idx)
    if ws is None:
        ws = _PersistDsaWorkspace(torch.device("cuda", idx))
        _WORKSPACES[idx] = ws
    return ws


def get_w_uk_nk(w_uk_t: torch.Tensor) -> torch.Tensor:
    """Cache contiguous [24, 512, 128] BF16 layout for W_UK (accepts [24, 512, 128] or vLLM [24, 128, 512])."""
    if w_uk_t.shape == (N_HEADS, KV_LORA, QK_NOPE) and w_uk_t.is_contiguous():
        return w_uk_t
    assert w_uk_t.shape == (N_HEADS, QK_NOPE, KV_LORA), (
        f"Unexpected w_uk_t shape: {w_uk_t.shape}"
    )
    key = (w_uk_t.data_ptr(), tuple(w_uk_t.shape), tuple(w_uk_t.stride()))
    cached = _W_UK_NK_CACHE.get(key)
    if cached is None:
        cached = w_uk_t.transpose(1, 2).contiguous()
        _W_UK_NK_CACHE[key] = cached
    return cached


def get_w_uv_kn(w_uv: torch.Tensor) -> torch.Tensor:
    """Cache contiguous [24, 128, 512] BF16 transpose of W_UV [24, 512, 128] (zero per-call copy)."""
    if w_uv.shape == (N_HEADS, V_DIM, KV_LORA) and w_uv.is_contiguous():
        return w_uv
    assert w_uv.shape == (N_HEADS, KV_LORA, V_DIM), (
        f"Unexpected w_uv shape: {w_uv.shape}"
    )
    key = (w_uv.data_ptr(), tuple(w_uv.shape), tuple(w_uv.stride()))
    cached = _W_UV_KN_CACHE.get(key)
    if cached is None:
        cached = w_uv.transpose(1, 2).contiguous()
        _W_UV_KN_CACHE[key] = cached
    return cached


# ---------------------------------------------------------------------------
# L1-I-Cache-Resident 3-Launch Split (DEFAULT — L1a [23 KB] + L1b + L2 [23 KB]!)
#   ABBA-proven -6 to -15 us faster than 2L by eliminating L1 cold I-cache thrash
#   AND decoupling L1a (always g=256) from L1b (g=512 at B>=2 or M>=6 for DCP1)!
# ---------------------------------------------------------------------------
@functools.cache
def build_persist_dsa_l1a(
    m_pad: int,
    mla_block_size: int,
    grid_blocks: int,
    plan_grid: int,
    has_vals: bool = False,
    idx_slot_words: int = 1,
):
    """L1a (~23 KB ELF, 100% L1 I-cache resident!): Front GEMM + Dual RMSNorm/Packs/SplitPlan + Mid GEMM."""
    assert m_pad in (16, 32, 48)
    assert grid_blocks in (256, 512) and plan_grid in (256, 512)
    req_occ = grid_blocks // 256
    use_large_lds = grid_blocks == 256
    bulk_mid = use_large_lds and m_pad == 16 and not has_vals
    if L1A_DIRECT and bulk_mid:
        return build_persist_dsa_l1a_direct(mla_block_size, plan_grid, idx_slot_words)
    kname = f"k3_dsa_l1a_mp{m_pad}_g{grid_blocks}_pg{plan_grid}_bs{mla_block_size}_hv{int(has_vals)}_gfx1250"
    assert idx_slot_words in (1, 2)
    if idx_slot_words == 2:
        kname += "_slots64"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        idx_tab_ptr: Int64,
        ctrl_ptr: Int64,
        plan_ctrl_ptr: Int64,
        pair_ptr: Int64,
        mail_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        probe_begin(0, bid, wave, lane)
        prefetch_code(0)
        if fx.const_expr(m_pad == 16 and not has_vals):
            _pairs.clear_mail(pair_ptr, mail_ptr, plan_ctrl_ptr, m_rows, bid, tid)

        if fx.const_expr(use_large_lds):

            @fx.struct
            class SharedArenaLarge:
                buf: fx.Array[fx.Int8, _L1A_LDS_BYTES, 16]

            arena = fx.SharedAllocator(static=True).allocate(SharedArenaLarge).peek()
            lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))
        else:

            @fx.struct
            class SharedArena:
                buf: fx.Array[fx.Int8, _PERSIST_LDS_BYTES, 16]

            arena = fx.SharedAllocator(static=True).allocate(SharedArena).peek()
            lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))
        gen = fx.Int32(
            bo.buffer_load(
                rsrc(ctrl_ptr),
                fx.Int32(CTRL_EPOCH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        target = (gen + fx.Int32(1)) * fx.Int32(grid_blocks)

        ready = stage_w_front(
            lds_base,
            hidden_ptr,
            w_front_ptr,
            sk_front_ptr,
            front_out_ptr,
            ctrl_ptr,
            m_rows,
            bid,
            tid,
            wave,
            lane,
            M_PAD=m_pad,
            GRID_BLOCKS=grid_blocks,
            USE_LARGE_LDS=use_large_lds,
            RELEASE_FRONT=use_large_lds,
        )
        probe(1)
        if fx.const_expr(use_large_lds):
            # Q/KV and the two indexer projections use CTAs 0, 64, 128
            # plus the row offset. No other CTA reads front_out here.
            if (bid < fx.Int32(192)) & ((bid % fx.Int32(64)) < m_rows):
                wait_grid_counter(ctrl_ptr, 672, ready, tid)
        else:
            grid_barrier(ctrl_ptr, 0, target, tid, bid, bump_epoch_gen=gen)
        probe(2)

        stage_norms_and_packs(
            lds_base,
            front_out_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            q_c_norm_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            weights_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            seq_lens_ptr,
            idx_tab_ptr,
            ctrl_ptr,
            stride_idx_blk,
            stride_mla_blk,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
            m_rows,
            batch_size,
            next_n,
            bid,
            tid,
            wave,
            lane,
            MLA_BLOCK_SIZE=mla_block_size,
            GRID_BLOCKS=plan_grid,
            HAS_VALS=has_vals,
            plan_ctrl_ptr=plan_ctrl_ptr,
            EARLY_Q=use_large_lds,
            IDX_SLOT_WORDS=idx_slot_words,
        )
        probe(3)
        mid_bid = bid
        if fx.const_expr(bulk_mid):
            # Give the 24 potentially late norm/pack CTAs' mid tiles to
            # CTAs 224..247. Each has a live W_FRONT generation tag.
            if m_rows <= fx.Int32(8):
                src = (bid < fx.Int32(192)) & ((bid & fx.Int32(63)) < fx.Int32(8))
                dst = (bid >= fx.Int32(224)) & (bid < fx.Int32(248))
                mapped = ((bid - fx.Int32(224)) >> fx.Int32(3)) * fx.Int32(64) + (
                    bid & fx.Int32(7)
                )
                mid_bid = src.select(fx.Int32(224), dst.select(mapped, bid))
        if fx.const_expr(use_large_lds):
            if mid_bid < fx.Int32(224):
                wait_grid_counter(
                    ctrl_ptr, 1, ready * fx.Int32(2), tid, A_OWNER_ONLY=bulk_mid
                )
        else:
            grid_barrier(ctrl_ptr, 1, target, tid, bid)
        probe(4)

        stage_w_mid(
            lds_base,
            q_c_norm_ptr,
            w_mid_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_payload_ptr,
            q_scales_ptr,
            m_rows,
            mid_bid,
            tid,
            wave,
            lane,
            M_PAD=m_pad,
            GRID_BLOCKS=grid_blocks,
            USE_LARGE_LDS=use_large_lds,
            BULK_MID=bulk_mid,
        )
        probe(5)
        probe(31, with_real=True)

    @flyc.jit
    def launch(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        idx_tab_ptr: Int64,
        ctrl_ptr: Int64,
        plan_ctrl_ptr: Int64,
        pair_ptr: Int64,
        mail_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            hidden_ptr,
            w_front_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            w_mid_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            sk_front_ptr,
            front_out_ptr,
            q_c_norm_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            idx_tab_ptr,
            ctrl_ptr,
            plan_ctrl_ptr,
            pair_ptr,
            mail_ptr,
            stride_idx_blk,
            stride_mla_blk,
            m_rows,
            batch_size,
            next_n,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
        ).launch(grid=(grid_blocks,), block=(THREADS,), stream=stream)

    compiled = compile_launch(
        0,
        launch,
        *([0] * 25 + [1] * 5 + [1e-6, 1e-6, 1e-6, 0.1, 0.1, fx.Stream(None)]),
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= req_occ, (
        f"{kname} occupancy {info['occ']} < required {req_occ}! ({info})"
    )
    assert info["spill"] == 0, f"{kname} has {info['spill']} VGPR spills! ({info})"
    return compiled, info


@functools.cache
def build_persist_dsa_l1a_direct(
    mla_block_size: int, plan_grid: int, idx_slot_words: int = 1
):
    """L1a for M <= 16 on 256 workgroups: 16-column front tiles, Q first, normalized inside W_MID (`front_direct`)."""
    assert plan_grid in (256, 512) and idx_slot_words in (1, 2)
    kname = f"k3_dsa_l1ad_pg{plan_grid}_bs{mla_block_size}_sw{idx_slot_words}_gfx1250"
    nw_off = _L1A_LDS_BYTES - 3072
    assert 3 * L1A_SLOTS * _fd.STAGE_F <= nw_off

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        idx_tab_ptr: Int64,
        ctrl_ptr: Int64,
        plan_ctrl_ptr: Int64,
        pair_ptr: Int64,
        mail_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        probe_begin(0, bid, wave, lane)
        prefetch_code(0)

        @fx.struct
        class SharedArenaLarge:
            buf: fx.Array[fx.Int8, _L1A_LDS_BYTES, 16]

        arena = fx.SharedAllocator(static=True).allocate(SharedArenaLarge).peek()
        lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))
        nw_lds = lds_base + fx.Int32(nw_off)
        # The start counter names the launch: 256 workgroups per launch, so no epoch word has to be bumped.
        prev = fx.Int32(0)
        if tid == fx.Int32(0):
            prev = fx.Int32(
                fx.atomic_add(
                    gptr_i32(ctrl_ptr + fx.Int64(_fd.W_START * 4)),
                    fx.Int32(1),
                    syncscope="agent",
                )
            )
        _pairs.clear_mail(pair_ptr, mail_ptr, plan_ctrl_ptr, m_rows, bid, tid)
        t1, t2, mid_bid = _fd.l1a_roles(bid)
        if fx.const_expr(L1A_B2B):
            back_to_back_wmma()
        if fx.const_expr(L1A_NAP > 0):
            # Gate tiles start behind the tiles that later stages wait for.
            if (bid >= fx.Int32(_fd.N_EARLY)) & (wave < fx.Int32(3)):
                rocdl.s_sleep(L1A_NAP)
        _fd.preload_q_norm_w(nw_lds, q_nw_ptr, wave, lane)
        if (bid == fx.Int32(255)) & (wave == fx.Int32(7)):
            _fd.plan_split(
                plan_ctrl_ptr,
                seq_lens_ptr,
                batch_size,
                next_n,
                lane,
                GRID_BLOCKS=plan_grid,
            )
        _fd.front_tile16(
            lds_base,
            hidden_ptr,
            w_front_ptr,
            front_out_ptr,
            ctrl_ptr,
            m_rows,
            t1,
            tid,
            wave,
            lane,
            SLOTS=L1A_SLOTS,
            COUNT=True,
            stamp=lambda: probe(6),
        )
        probe(7)
        kv_row = bid - fx.Int32(96)
        if (kv_row >= fx.Int32(0)) & (kv_row < m_rows):
            wait_grid_counter(ctrl_ptr, _fd.SLOT_KV, _fd.launch_target(prev), tid)
            _fd.kv_pack(
                lds_base,
                front_out_ptr,
                kv_nw_ptr,
                mla_cache_ptr,
                mla_slots_ptr,
                idx_tab_ptr,
                stride_mla_blk,
                eps_kv,
                kv_row,
                tid,
                wave,
                lane,
                MLA_BLOCK_SIZE=mla_block_size,
            )
        ix_row = bid - fx.Int32(112)
        if (ix_row >= fx.Int32(0)) & (ix_row < m_rows):
            wait_grid_counter(ctrl_ptr, _fd.SLOT_IDX, _fd.launch_target(prev), tid)
            _fd.idx_packs(
                front_out_ptr,
                k_norm_w_ptr,
                k_norm_b_ptr,
                idx_cache_ptr,
                idx_slots_ptr,
                weights_ptr,
                stride_idx_blk,
                eps_idx,
                weight_scale,
                idx_softmax_scale,
                ix_row,
                wave,
                lane,
                IDX_SLOT_WORDS=idx_slot_words,
            )
        probe(3)

        def fill_a(stage_a_addr, a_pitch):
            wait_grid_counter(ctrl_ptr, _fd.SLOT_Q, _fd.launch_target(prev), tid)
            probe(4)
            _fd.fill_q_norm(
                stage_a_addr, a_pitch, front_out_ptr, nw_lds, eps_q, m_rows, wave, lane
            )

        stage_w_mid(
            lds_base,
            q_c_norm_ptr,
            w_mid_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_payload_ptr,
            q_scales_ptr,
            m_rows,
            mid_bid,
            tid,
            wave,
            lane,
            M_PAD=16,
            GRID_BLOCKS=256,
            USE_LARGE_LDS=True,
            BULK_MID=True,
            FILL_A=fill_a,
        )
        probe(5)
        if t2 >= fx.Int32(0):
            # W_MID reduced its partial sums in LDS: the ring reuses that memory.
            raw_barrier()
            _fd.front_tile16(
                lds_base,
                hidden_ptr,
                w_front_ptr,
                front_out_ptr,
                ctrl_ptr,
                m_rows,
                t2,
                tid,
                wave,
                lane,
                SLOTS=L1A_SLOTS,
                COUNT=False,
            )
        probe(1)
        probe(31, with_real=True)

    @flyc.jit
    def launch(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        idx_tab_ptr: Int64,
        ctrl_ptr: Int64,
        plan_ctrl_ptr: Int64,
        pair_ptr: Int64,
        mail_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            hidden_ptr,
            w_front_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            w_mid_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            sk_front_ptr,
            front_out_ptr,
            q_c_norm_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            idx_tab_ptr,
            ctrl_ptr,
            plan_ctrl_ptr,
            pair_ptr,
            mail_ptr,
            stride_idx_blk,
            stride_mla_blk,
            m_rows,
            batch_size,
            next_n,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
        ).launch(grid=(256,), block=(THREADS,), stream=stream)

    compiled = compile_launch(
        0,
        launch,
        *([0] * 25 + [1] * 5 + [1e-6, 1e-6, 1e-6, 0.1, 0.1, fx.Stream(None)]),
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= 1 and info["spill"] == 0, f"{kname}: {info}"
    return compiled, info


@functools.cache
def build_persist_dsa_l1a_async(
    mla_block_size: int, plan_grid: int, idx_slot_words: int = 1
):
    """L1a for M <= 8 on 256 workgroups with independent wave groups (`front_async`). `front_xq` takes the `sk_front` slot."""
    assert plan_grid in (256, 512) and idx_slot_words in (1, 2)
    kname = f"k3_dsa_l1as_pg{plan_grid}_bs{mla_block_size}_sw{idx_slot_words}_gfx1250"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        xq_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        idx_tab_ptr: Int64,
        ctrl_ptr: Int64,
        plan_ctrl_ptr: Int64,
        pair_ptr: Int64,
        mail_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
        idx_bt_ptr: Int64,
        smp_ptr: Int64,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
    ):
        i = fx.Int32
        tid = i(fx.thread_idx.x)
        bid = i(fx.block_idx.x)
        wave = tid // i(32)
        lane = tid % i(32)
        probe_begin(0, bid, wave, lane)
        prefetch_code(0)

        @fx.struct
        class AsyncArena:
            buf: fx.Array[fx.Int8, _fa.LDS_BYTES, 16]

        lds = i(
            fx.ptrtoint(
                fx.SharedAllocator(static=True).allocate(AsyncArena).peek().buf.ptr
            )
        )
        back_to_back_wmma()
        _pairs.clear_mail(pair_ptr, mail_ptr, plan_ctrl_ptr, m_rows, bid, tid)
        mid = _fa.has_mid(bid)
        front = bid < i(_fa.N_FRONT)
        if front & (wave < i(3)):
            _fa.front_issue(lds, hidden_ptr, w_front_ptr, m_rows, bid, uni(wave))
        if wave == i(7):
            _fa.clear_flags(lds, bid, lane)
        raw_barrier()
        if wave == i(7):
            _fa.helper_wave(lds, ctrl_ptr, xq_ptr, q_nw_ptr, bid, lane)
            if bid == i(255):
                _fd.plan_split(
                    plan_ctrl_ptr,
                    seq_lens_ptr,
                    batch_size,
                    next_n,
                    lane,
                    GRID_BLOCKS=_fa.L1B_FIRST if _fa.BG_IN_L1B else plan_grid,
                )
        spare = bid - i(
            _fa.B_REC + _fa.ROWS
        )  # workgroups without W_MID and records: waves 3..6 have nothing to do
        if (spare >= i(0)) & (bid < i(_fa.B_QB)) & (wave >= i(3)) & (wave < i(7)):
            part = uni(spare + (wave - i(3)) * i(_fa.B_QB - _fa.B_REC - _fa.ROWS))
            _fi.store_sample_keys(
                smp_ptr,
                idx_cache_ptr,
                idx_bt_ptr,
                seq_lens_ptr,
                stride_idx_blk,
                stride_idx_bt,
                max_idx_blocks,
                num_idx_blocks,
                batch_size,
                next_n,
                part >> i(3),
                part & i(7),
                lane,
            )
        if mid & (wave >= i(3)) & (wave < i(6)):
            _fa.mid_weights(lds, w_mid_ptr, ctrl_ptr, bid, uni(wave - i(3)), lane)
        if mid & (wave == i(6)):
            _fa.wait_q(
                lds,
                xq_ptr,
                ctrl_ptr,
                bid,
                _fa.lds_wait(lds, _fa.C_TAG, i(1), ctrl_ptr, lane),
                lane,
            )
        if wave < i(3):
            if front:
                _fa.front_tile(lds, xq_ptr, ctrl_ptr, m_rows, bid, uni(wave), lane)
            g = _fa.early_kv(bid) if not _fa.BG_IN_L1B else i(-1)
            if (g >= i(0)) & fx.Boolean(not _fa.BG_IN_L1B):
                _fa.lds_wait(lds, _fa.C_F, i(3), ctrl_ptr, lane)
                tag = _fa.lds_wait(lds, _fa.C_TAG, i(1), ctrl_ptr, lane)
                if fx.const_expr(_fa.MID_LAG > 0):
                    if bid >= i(_fa.N_FRONT):
                        rocdl.s_sleep(_fa.MID_LAG)
                _fa.bg_tile(
                    lds,
                    front.select(i(0), i(_fa.L_BG0)),
                    i(_fa.L_PQ + 1536),
                    i(_fa.C_B0),
                    hidden_ptr,
                    w_front_ptr,
                    front_out_ptr,
                    xq_ptr,
                    (tag & i(1)) * i(_fa.XQ_COPY),
                    m_rows,
                    g,
                    uni(wave),
                    lane,
                )
        if mid:
            _fa.mid_stage(
                lds,
                xq_ptr,
                q_nope_ptr,
                q_pe_ptr,
                q_payload_ptr,
                q_scales_ptr,
                ctrl_ptr,
                eps_q,
                m_rows,
                bid,
                wave,
                lane,
            )
        row = bid - i(_fa.B_REC)
        if (row >= i(0)) & (row < m_rows) & (wave >= i(3)) & (wave < i(6)):
            tag = _fa.lds_wait(lds, _fa.C_TAG, i(1), ctrl_ptr, lane)
            copy = (tag & i(1)) * i(_fa.XQ_COPY)
            if fx.const_expr(_fa.BG_IN_L1B):
                if wave == i(3):
                    _fa.clear_row(idx_tab_ptr, row, lane)
            elif wave == i(3):
                _fa.kv_record(
                    xq_ptr,
                    copy,
                    ctrl_ptr,
                    kv_nw_ptr,
                    mla_cache_ptr,
                    mla_slots_ptr,
                    idx_tab_ptr,
                    stride_mla_blk,
                    eps_kv,
                    row,
                    lane,
                    MLA_BLOCK_SIZE=mla_block_size,
                )
            if wave == i(4):
                _fa.idx_k_record(
                    xq_ptr,
                    copy,
                    ctrl_ptr,
                    k_norm_w_ptr,
                    k_norm_b_ptr,
                    idx_cache_ptr,
                    idx_slots_ptr,
                    stride_idx_blk,
                    eps_idx,
                    row,
                    lane,
                    IDX_SLOT_WORDS=idx_slot_words,
                )
            if wave == i(5):
                _fa.idx_v_record(
                    xq_ptr,
                    copy,
                    ctrl_ptr,
                    weights_ptr,
                    weight_scale,
                    idx_softmax_scale,
                    row,
                    lane,
                )
            probe(2)
        if fx.const_expr(L1A_GATES and not _fa.BG_IN_L1B):
            if mid:
                raw_barrier()
                group = wave // i(3)
                g = _fa.gate_tile(bid, group)
                if (group < i(2)) & (g >= i(0)):
                    _fa.bg_tile(
                        lds,
                        group * i(_fa.BG_REGION),
                        i(_fa.L_PQ) + group * i(1536),
                        i(_fa.C_B1) + group * i(4),
                        hidden_ptr,
                        w_front_ptr,
                        front_out_ptr,
                        xq_ptr,
                        i(0),
                        m_rows,
                        g,
                        uni(wave % i(3)),
                        lane,
                    )
                    probe(9)
        probe(31, with_real=True)

    @flyc.jit
    def launch(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        xq_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        idx_tab_ptr: Int64,
        ctrl_ptr: Int64,
        plan_ctrl_ptr: Int64,
        pair_ptr: Int64,
        mail_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
        idx_bt_ptr: Int64,
        smp_ptr: Int64,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            hidden_ptr,
            w_front_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            w_mid_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            xq_ptr,
            front_out_ptr,
            q_c_norm_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            idx_tab_ptr,
            ctrl_ptr,
            plan_ctrl_ptr,
            pair_ptr,
            mail_ptr,
            stride_idx_blk,
            stride_mla_blk,
            m_rows,
            batch_size,
            next_n,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
            idx_bt_ptr,
            smp_ptr,
            stride_idx_bt,
            max_idx_blocks,
            num_idx_blocks,
        ).launch(grid=(256,), block=(THREADS,), stream=stream)

    compiled = compile_launch(
        0,
        launch,
        *(
            [0] * 25
            + [1] * 5
            + [1e-6, 1e-6, 1e-6, 0.1, 0.1, 0, 0, 1, 1, 1, fx.Stream(None)]
        ),
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= 1 and info["spill"] == 0, f"{kname}: {info}"
    return compiled, info


@functools.cache
def build_persist_dsa_l1b(
    m_pad: int,
    grid_blocks: int,
    idx_mode: str = "bm1",
    has_vals: bool = False,
    bg_block_size: int = 0,
    with_l2: Optional[bool] = None,
):
    """L1b (~28 KB hot / ~52 KB ELF): Overlapped (Sample || W_UK) + MXFP4 Indexer + Exact Top-2048 + Refine."""
    assert m_pad in (16, 32, 48)
    assert grid_blocks in (256, 512)
    assert idx_mode in ("bm1", "bm2", "bm3", "bm4", "auto")
    req_occ = grid_blocks // 256
    sampler_only = m_pad == 16 and not has_vals
    early = sampler_only and idx_mode == "bm1" and bool(_fi.EARLY_SWEEP)
    bg = (
        bg_block_size > 0
    )  # KV and gate columns of W_FRONT behind pass 1 (M <= 8, see front_async)
    assert not bg or (early and grid_blocks == 512)
    with_l2 = bg and bool(
        L2_IN_L1B if with_l2 is None else with_l2
    )  # the attention too (see mla_back.run_mla_rows)
    CUT = _cm.CUT
    kname = (
        f"k3_dsa_l1b_mp{m_pad}_g{grid_blocks}_{idx_mode}_hv{int(has_vals)}{f'_bg{bg_block_size}' if bg else ''}{'_l2' if with_l2 else ''}_gfx1250"
        + ("" if CUT == 255 else f"_cut{CUT}")
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        w_uk_t_ptr: Int64,
        q_out_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        cand_buf_ptr: Int64,
        ovf_buf_ptr: Int64,
        tie_buf_ptr: Int64,
        tie_vals_ptr: Int64,
        hist_buf_ptr: Int64,
        idx_tab_ptr: Int64,
        topk_out_ptr: Int64,
        topk_vals_ptr: Int64,
        ctrl_ptr: Int64,
        stride_idx_blk: Int32,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        front_out_ptr: Int64,
        xq_ptr: Int64,
        ctrl_l1a_ptr: Int64,
        kv_nw_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        stride_mla_blk: Int32,
        eps_kv: fx.Float32,
        mla_bt_ptr: Int64,
        w_uv_kn_ptr: Int64,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        core_ptr: Int64,
        l2_cfg0: Int32,
        l2_cfg1: Int32,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        mla_sm_scale: fx.Float32,
        smp_ptr: Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        # Every lane in a wave shares this ID. Keep wave-level branches scalar.
        wave = fx.Int32(rocdl.readfirstlane(T.i32, (tid // fx.Int32(32)).ir_value()))
        lane = tid % fx.Int32(32)
        probe_begin(1, bid, wave, lane)
        prefetch_code(1)

        @fx.struct
        class SharedArena:
            buf: fx.Array[fx.Int8, _PERSIST_LDS_BYTES, 16]

        arena = fx.SharedAllocator(static=True).allocate(SharedArena).peek()
        lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))

        gen_e = None
        any_e = None
        if fx.const_expr(CUT == 0):
            if m_rows > fx.Int32(1000):  # never: keeps the LDS in the empty launch
                lds_st_i32(lds_base, tid * fx.Int32(4), bid)
                raw_barrier()
                if lds_ld_i32(lds_base, fx.Int32(4)) != fx.Int32(0):
                    bo.buffer_store(bid, rsrc(ctrl_ptr), fx.Int32(0))
            return
        if fx.const_expr(early):
            gen_e, any_e, expect = _fi.stage_early_sweep(
                lds_base,
                q_nope_ptr,
                q_pe_ptr,
                w_uk_t_ptr,
                q_out_ptr,
                q_payload_ptr,
                q_scales_ptr,
                weights_ptr,
                idx_cache_ptr,
                idx_bt_ptr,
                seq_lens_ptr,
                cand_buf_ptr,
                tie_buf_ptr,
                idx_tab_ptr,
                topk_out_ptr,
                ctrl_ptr,
                ovf_buf_ptr,
                stride_idx_blk,
                stride_idx_bt,
                max_idx_blocks,
                num_idx_blocks,
                m_rows,
                batch_size,
                next_n,
                bid,
                tid,
                wave,
                lane,
                M_PAD=m_pad,
                GROUP_MIN_CTX=262144,
                UK_FIRST=grid_blocks - 192 if bg else 64,
                smp_ptr=smp_ptr if bg else None,
            )
        else:
            stage_sample_thresh(
                lds_base,
                q_payload_ptr,
                q_scales_ptr,
                weights_ptr,
                idx_cache_ptr,
                idx_bt_ptr,
                seq_lens_ptr,
                idx_tab_ptr,
                topk_out_ptr,
                stride_idx_blk,
                stride_idx_bt,
                max_idx_blocks,
                num_idx_blocks,
                m_rows,
                next_n,
                bid,
                tid,
                wave,
                lane,
                HAS_VALS=has_vals,
                topk_vals_ptr=topk_vals_ptr,
                GROUP_MIN_CTX=(262144 if sampler_only else 0x7FFFFFFF),
                FROM_PREV_LAUNCH=True,
            )
            probe(1)
            stage_w_uk(
                lds_base,
                q_nope_ptr,
                w_uk_t_ptr,
                q_out_ptr,
                m_rows,
                bid,
                wave,
                lane,
                M_PAD=m_pad,
                WRITE_Q_FP8=(not has_vals),
                WRITE_Q_PACKED_BF16=has_vals,
                q_pe_ptr=q_pe_ptr,
                q_fp8_ptr=q_out_ptr,
            )
            probe(2)

        # Behind the sweep every owner selects its row alone and every other workgroup computes KV and gate columns.
        # The grid barriers and the refinement below run only if a verdict asks for them.
        join = fx.Int32(1)
        slow = fx.Int32(1)
        split_done = fx.Int32(0)
        left_lds = lds_base + fx.Int32(_PERSIST_LDS_BYTES - 960)

        def attention(role, name, b, **kw):
            probe_remap({4: 20, 5: 21, 1: 22, 2: 23, 7: 24, 8: 25})
            code_label(f"{name}_beg")
            done = mla_back.run_mla_rows(
                lds_base,
                q_out_ptr,
                fx.Int64(0),
                topk_out_ptr,
                mla_bt_ptr,
                seq_lens_ptr,
                mla_cache_ptr,
                mla_partial_ptr,
                mla_lse_ptr,
                w_uv_kn_ptr,
                front_out_ptr,
                core_ptr,
                ctrl_ptr,
                stride_mla_bt,
                max_mla_blocks,
                num_mla_blocks,
                m_rows,
                next_n,
                mla_sm_scale,
                fx.Int32(0),
                b,
                tid,
                wave,
                lane,
                MLA_BLOCK_SIZE=bg_block_size,
                mla_blk_stride_rows=mla_blk_stride_rows,
                cfg=(l2_cfg0, l2_cfg1),
                ROLE=role,
                mail_ptr=ovf_buf_ptr,
                **kw,
            )
            code_label(f"{name}_end")
            probe_remap()
            return done

        if fx.const_expr(early):
            fin = fx.Int32(1)
            long_row = (bid < m_rows) & (expect > fx.Int32(0)) & (any_e != fx.Int32(0))
            if fx.const_expr(not CUT & 8):
                long_row = fx.Int32(0) != fx.Int32(0)
            if long_row:
                fin = _pairs.select_row(
                    lds_base,
                    cand_buf_ptr,
                    ovf_buf_ptr,
                    idx_tab_ptr,
                    topk_out_ptr,
                    ctrl_ptr,
                    bid,
                    expect,
                    tid,
                    wave,
                    lane,
                    SEND=with_l2,
                )
            elif (bid < m_rows) & (wave == fx.Int32(0)):
                _pairs.put_verdict(ctrl_ptr, bid, fx.Int32(1), lane)
            if fx.const_expr(bg):
                if bid >= fx.Int32(_fa.L1B_FIRST):
                    if (wave == fx.Int32(3)) & (lane == fx.Int32(0)):
                        lds_st_i32(lds_base, fx.Int32(_fa.L1B_CNT), fx.Int32(0))
                        lds_st_i32(left_lds, fx.Int32(0), fx.Int32(0))
                    raw_barrier()
                    if fx.const_expr(bool(CUT & 16)):
                        _fa.l1b_background(
                            lds_base,
                            hidden_ptr,
                            w_front_ptr,
                            front_out_ptr,
                            xq_ptr,
                            ctrl_l1a_ptr,
                            ctrl_ptr,
                            kv_nw_ptr,
                            mla_cache_ptr,
                            mla_slots_ptr,
                            idx_tab_ptr,
                            stride_mla_blk,
                            eps_kv,
                            m_rows,
                            bid,
                            wave,
                            lane,
                            GRID=grid_blocks,
                            MLA_BLOCK_SIZE=bg_block_size,
                            mail_ptr=ovf_buf_ptr if with_l2 else None,
                        )
                if fx.const_expr(with_l2):
                    # Everything of the attention that needs no result of this launch, before the wait for the verdicts.
                    red_bid = bid - fx.Int32(L2_RED_FIRST)
                    reducer = (red_bid >= fx.Int32(0)) & (
                        red_bid < m_rows * fx.Int32(N_HEADS)
                    )
                    l_wuv = lds_base + fx.Int32(mla_back.L2_RED_WUV)
                    if fx.const_expr(bool(_fa.GATE_LATE and CUT & 32)):
                        if (bid >= fx.Int32(_fa.GATE_FIRST)) & (
                            bid < fx.Int32(_fa.L1B_FIRST)
                        ):
                            _fa.l1b_gates(
                                lds_base,
                                hidden_ptr,
                                w_front_ptr,
                                front_out_ptr,
                                xq_ptr,
                                m_rows,
                                bid,
                                wave,
                                lane,
                                ovf_buf_ptr,
                            )
                    if reducer if CUT & 128 else fx.Boolean(False):
                        raw_barrier()  # the other waves are done with the pages
                        prefetch_code_range("l2red", wave)
                        mla_back.load_w_uv(w_uv_kn_ptr, l_wuv, red_bid // m_rows, wave)
                    elif bid >= fx.Int32(_fa.L1B_FIRST):
                        prefetch_code_range("l2att", wave)
                        if fx.const_expr(bool(SPLIT_AHEAD and CUT & 64)):
                            # A split only needs the tokens of its own row. It looks at the verdicts of the others afterwards.
                            split_done = attention(
                                "split",
                                "l2att",
                                bid - fx.Int32(_fa.L1B_FIRST),
                                left_lds=left_lds,
                            )
            join = fx.Int32(0)
            if any_e != fx.Int32(0):
                join = _pairs.wait_verdicts(
                    ctrl_ptr,
                    m_rows,
                    bid,
                    lds_base + fx.Int32(_PERSIST_LDS_BYTES - 1024),
                    wave,
                    lane,
                )
                probe(4)
            slow = join | (fin ^ fx.Int32(1))
            if fx.const_expr(with_l2):
                if reducer & (join != fx.Int32(0)):
                    mla_back.tdm_ops.tensor_wait(0)  # the refinement needs the LDS

        # Short-context fast exit: when all rows have ctx <= TOPK (or 0 for DCP), stage_sample_thresh
        # already wrote topk_out + TAB_DONE=1, so skip ALL 3 grid barriers + idx_pass1 + select_pass1!
        ctrl_rs = rsrc(ctrl_ptr)
        any_long = (
            any_e
            if fx.const_expr(early)
            else fx.Int32(
                bo.buffer_load(
                    ctrl_rs,
                    fx.Int32(CTRL_ANY_LONG),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
        )
        if (any_long != fx.Int32(0)) & (slow != fx.Int32(0)):
            gen = (
                gen_e
                if fx.const_expr(early)
                else fx.Int32(
                    bo.buffer_load(
                        ctrl_rs,
                        fx.Int32(CTRL_EPOCH),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
            )
            target = (gen + fx.Int32(1)) * fx.Int32(grid_blocks)

            # Only the first m_rows CTAs publish thresholds. Their thread 0
            # drains its threshold stores before signaling. CTA 0 contributes
            # the non-producers' credits too, keeping the epoch stride fixed.
            if fx.const_expr(sampler_only and not early):
                if bid < m_rows:
                    rocdl.s_wait_storecnt(0)
                    if tid == fx.Int32(0):
                        addr = ctrl_ptr + fx.Int64((CTRL_BAR0 + 3) * 4)
                        credit = (bid == fx.Int32(0)).select(
                            fx.Int32(grid_blocks + 1) - m_rows, fx.Int32(1)
                        )
                        _ = fx.atomic_add(gptr_i32(addr), credit, syncscope="agent")

            if fx.const_expr(not early):
                # Stage 1 issues its first page reads before the uniform
                # sampler barrier (slot 3), then consumes the thresholds.
                stage_indexer_pass1(
                    lds_base,
                    q_payload_ptr,
                    q_scales_ptr,
                    weights_ptr,
                    idx_cache_ptr,
                    idx_bt_ptr,
                    seq_lens_ptr,
                    cand_buf_ptr,
                    ovf_buf_ptr,
                    tie_buf_ptr,
                    idx_tab_ptr,
                    ctrl_ptr,
                    stride_idx_blk,
                    stride_idx_bt,
                    max_idx_blocks,
                    num_idx_blocks,
                    batch_size,
                    next_n,
                    bid,
                    wave,
                    lane,
                    sync_gen=gen,
                    sync_target=target,
                    sync_tid=tid,
                    SAMPLE_ONLY=sampler_only,
                    M_PAD=m_pad,
                    HAS_VALS=has_vals,
                    IDX_MODE=idx_mode,
                )
            probe(4)
            # Advance the generation only after every CTA read it. Slot 3
            # has only sampler arrivals in this path, slot 4 has every CTA.
            if fx.const_expr(early):
                if join != fx.Int32(0):
                    grid_barrier(ctrl_ptr, 4, target, tid, bid, bump_epoch_gen=gen)
            elif fx.const_expr(sampler_only):
                grid_barrier(ctrl_ptr, 4, target, tid, bid, bump_epoch_gen=gen)
            else:
                grid_barrier(ctrl_ptr, 4, target, tid, bid)

            # Every row's Pass-1 totals are final after barrier 4. When no row can take Case C the select
            # CTAs finish on their own: skip the last grid barrier (~1 us of poll latency for the whole
            # grid) and the refine check, and only keep the monotonic barrier-5 counter in step.
            may_refine = fx.Int32(0)
            if fx.const_expr(early):
                may_refine = join
            elif fx.const_expr(sampler_only):
                # A single wave covers all 16 rows. The final 1 KiB of the
                # arena is above the select scratch, including OFF_PAIRS.
                ref_scratch = lds_base + fx.Int32(_PERSIST_LDS_BYTES - 1024)
                if wave == fx.Int32(0):
                    rf_may = stage_refine_possible(
                        idx_tab_ptr, m_rows, lane, M_PAD=m_pad
                    )
                    if lane == fx.Int32(0):
                        lds_st_i32(ref_scratch, fx.Int32(0), rf_may)
                raw_barrier()
                may_refine = lds_ld_i32(ref_scratch, fx.Int32(0))
            else:
                may_refine = stage_refine_possible(idx_tab_ptr, m_rows, lane)
            probe(6)
            stage_select_pass1(
                lds_base,
                cand_buf_ptr,
                ovf_buf_ptr,
                tie_buf_ptr,
                hist_buf_ptr,
                idx_tab_ptr,
                topk_out_ptr,
                ctrl_ptr,
                m_rows,
                next_n,
                bid,
                tid,
                wave,
                lane,
                HAS_VALS=has_vals,
                topk_vals_ptr=topk_vals_ptr,
            )
            probe(7)
            rf_cur = fx.Int32(0)
            if may_refine != fx.Int32(0):
                grid_barrier(ctrl_ptr, 5, target, tid, bid)
                rf_cur = fx.Int32(
                    bo.buffer_load(
                        ctrl_rs,
                        fx.Int32(120),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
            elif (tid == fx.Int32(0)) & fx.Boolean(not early):
                _ = fx.atomic_add(
                    gptr_i32(ctrl_ptr + fx.Int64((CTRL_BAR0 + 5) * 4)),
                    fx.Int32(1),
                    syncscope="agent",
                )
            if rf_cur != fx.Int32(0):
                rgen = fx.Int32(
                    bo.buffer_load(
                        ctrl_rs,
                        fx.Int32(CTRL_REF_EPOCH),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                rf_iter = fx.Int32(0)
                while (rf_iter < fx.Int32(10)) & (rf_cur != fx.Int32(0)):
                    rtarget = (rgen + rf_iter + fx.Int32(1)) * fx.Int32(grid_blocks)
                    nxt_slot = fx.Int32(120) + ((rf_iter + fx.Int32(1)) & fx.Int32(1))
                    sh_bits = fx.Int32(0)
                    stage_indexer_refine_pass(
                        lds_base,
                        q_payload_ptr,
                        q_scales_ptr,
                        weights_ptr,
                        idx_cache_ptr,
                        idx_bt_ptr,
                        seq_lens_ptr,
                        cand_buf_ptr,
                        ovf_buf_ptr,
                        tie_buf_ptr,
                        hist_buf_ptr,
                        idx_tab_ptr,
                        ctrl_ptr,
                        stride_idx_blk,
                        stride_idx_bt,
                        max_idx_blocks,
                        num_idx_blocks,
                        batch_size,
                        next_n,
                        bid,
                        wave,
                        lane,
                        sh_bits,
                        nxt_slot,
                        HAS_VALS=has_vals,
                        tie_vals_ptr=tie_vals_ptr,
                    )
                    grid_barrier(ctrl_ptr, 6, rtarget, tid, bid)
                    stage_select_refine(
                        lds_base,
                        cand_buf_ptr,
                        ovf_buf_ptr,
                        tie_buf_ptr,
                        hist_buf_ptr,
                        idx_tab_ptr,
                        topk_out_ptr,
                        ctrl_ptr,
                        m_rows,
                        next_n,
                        bid,
                        tid,
                        wave,
                        lane,
                        sh_bits,
                        nxt_slot,
                        HAS_VALS=has_vals,
                        topk_vals_ptr=topk_vals_ptr,
                        tie_vals_ptr=tie_vals_ptr,
                    )
                    grid_barrier(ctrl_ptr, 7, rtarget, tid, bid)
                    rf_iter = rf_iter + fx.Int32(1)
                    rf_cur = fx.Int32(
                        bo.buffer_load(
                            ctrl_rs,
                            nxt_slot,
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                if (bid == fx.Int32(0)) & (tid == fx.Int32(0)):
                    bo.buffer_store(
                        rgen + rf_iter,
                        ctrl_rs,
                        fx.Int32(CTRL_REF_EPOCH),
                        cache_modifier=CPOL_DEV,
                    )
        if fx.const_expr(with_l2):
            if reducer & (join != fx.Int32(0)):
                raw_barrier()
                mla_back.load_w_uv(w_uv_kn_ptr, l_wuv, red_bid // m_rows, wave)
            if long_row & (fin == fx.Int32(0)):
                _pairs.send_ids(topk_out_ptr, ovf_buf_ptr, bid, tid)
            if reducer if CUT & 128 else fx.Boolean(False):
                attention("reduce", "l2red", red_bid)
            elif (
                (bid >= fx.Int32(_fa.L1B_FIRST)) & (split_done == fx.Int32(0))
                if CUT & 64
                else fx.Boolean(False)
            ):
                attention(
                    "split",
                    "l2late" if SPLIT_AHEAD else "l2att",
                    bid - fx.Int32(_fa.L1B_FIRST),
                )
        probe(31, with_real=True)

    @flyc.jit
    def launch(
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        w_uk_t_ptr: Int64,
        q_out_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        cand_buf_ptr: Int64,
        ovf_buf_ptr: Int64,
        tie_buf_ptr: Int64,
        tie_vals_ptr: Int64,
        hist_buf_ptr: Int64,
        idx_tab_ptr: Int64,
        topk_out_ptr: Int64,
        topk_vals_ptr: Int64,
        ctrl_ptr: Int64,
        stride_idx_blk: Int32,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        front_out_ptr: Int64,
        xq_ptr: Int64,
        ctrl_l1a_ptr: Int64,
        kv_nw_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        stride_mla_blk: Int32,
        eps_kv: fx.Float32,
        mla_bt_ptr: Int64,
        w_uv_kn_ptr: Int64,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        core_ptr: Int64,
        l2_cfg0: Int32,
        l2_cfg1: Int32,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        mla_sm_scale: fx.Float32,
        smp_ptr: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            q_nope_ptr,
            q_pe_ptr,
            w_uk_t_ptr,
            q_out_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            idx_cache_ptr,
            idx_bt_ptr,
            seq_lens_ptr,
            cand_buf_ptr,
            ovf_buf_ptr,
            tie_buf_ptr,
            tie_vals_ptr,
            hist_buf_ptr,
            idx_tab_ptr,
            topk_out_ptr,
            topk_vals_ptr,
            ctrl_ptr,
            stride_idx_blk,
            stride_idx_bt,
            max_idx_blocks,
            num_idx_blocks,
            m_rows,
            batch_size,
            next_n,
            hidden_ptr,
            w_front_ptr,
            front_out_ptr,
            xq_ptr,
            ctrl_l1a_ptr,
            kv_nw_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            stride_mla_blk,
            eps_kv,
            mla_bt_ptr,
            w_uv_kn_ptr,
            mla_partial_ptr,
            mla_lse_ptr,
            core_ptr,
            l2_cfg0,
            l2_cfg1,
            stride_mla_bt,
            max_mla_blocks,
            num_mla_blocks,
            mla_blk_stride_rows,
            mla_sm_scale,
            smp_ptr,
        ).launch(grid=(grid_blocks,), block=(THREADS,), stream=stream)

    compiled = compile_launch(
        1,
        launch,
        *(
            [0] * 19
            + [1] * 7
            + [0] * 8
            + [1, 1e-6]
            + [0] * 5
            + [1] * 6
            + [0.1, 0, fx.Stream(None)]
        ),
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= req_occ, (
        f"{kname} occupancy {info['occ']} < required {req_occ}! ({info})"
    )
    assert info["spill"] == 0, f"{kname} has {info['spill']} VGPR spills! ({info})"
    return compiled, info


# ---------------------------------------------------------------------------
# 2-Launch Persistent Kernels (available for 2L vs 3L ablation)
# ---------------------------------------------------------------------------
@functools.cache
def build_persist_dsa_l1(
    m_pad: int,
    mla_block_size: int,
    grid_blocks: int,
    idx_mode: str = "bm1",
):
    """Launch 1: Front + Dual RMSNorm + KV Pack + Mid + Sample/W_UK + MXFP4 Indexer + Exact Top-2048."""
    assert m_pad in (16, 32, 48)
    assert grid_blocks in (256, 512)
    assert idx_mode in ("bm1", "bm2", "bm3", "bm4", "auto")
    req_occ = grid_blocks // 256
    kname = f"k3_dsa_l1_mp{m_pad}_g{grid_blocks}_bs{mla_block_size}_{idx_mode}_gfx1250"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        w_uk_t_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        idx_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_fp8_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        cand_buf_ptr: Int64,
        ovf_buf_ptr: Int64,
        tie_buf_ptr: Int64,
        hist_buf_ptr: Int64,
        idx_tab_ptr: Int64,
        topk_out_ptr: Int64,
        ctrl_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)

        @fx.struct
        class SharedArena:
            buf: fx.Array[fx.Int8, _PERSIST_LDS_BYTES, 16]

        arena = fx.SharedAllocator(static=True).allocate(SharedArena).peek()
        lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))

        gen = fx.Int32(
            bo.buffer_load(
                rsrc(ctrl_ptr),
                fx.Int32(CTRL_EPOCH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        target = (gen + fx.Int32(1)) * fx.Int32(grid_blocks)

        run_front_and_indexer(
            lds_base,
            hidden_ptr,
            w_front_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            w_mid_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            w_uk_t_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            idx_bt_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            sk_front_ptr,
            front_out_ptr,
            q_c_norm_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_fp8_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            cand_buf_ptr,
            ovf_buf_ptr,
            tie_buf_ptr,
            hist_buf_ptr,
            idx_tab_ptr,
            topk_out_ptr,
            ctrl_ptr,
            stride_idx_blk,
            stride_mla_blk,
            stride_idx_bt,
            max_idx_blocks,
            num_idx_blocks,
            m_rows,
            batch_size,
            next_n,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
            gen,
            target,
            bid,
            tid,
            wave,
            lane,
            M_PAD=m_pad,
            MLA_BLOCK_SIZE=mla_block_size,
            GRID_BLOCKS=grid_blocks,
            WRITE_Q_FP8=True,
            IDX_MODE=idx_mode,
        )

    @flyc.jit
    def launch(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        w_uk_t_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        idx_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_fp8_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        cand_buf_ptr: Int64,
        ovf_buf_ptr: Int64,
        tie_buf_ptr: Int64,
        hist_buf_ptr: Int64,
        idx_tab_ptr: Int64,
        topk_out_ptr: Int64,
        ctrl_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            hidden_ptr,
            w_front_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            w_mid_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            w_uk_t_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            idx_bt_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            sk_front_ptr,
            front_out_ptr,
            q_c_norm_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_fp8_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            cand_buf_ptr,
            ovf_buf_ptr,
            tie_buf_ptr,
            hist_buf_ptr,
            idx_tab_ptr,
            topk_out_ptr,
            ctrl_ptr,
            stride_idx_blk,
            stride_mla_blk,
            stride_idx_bt,
            max_idx_blocks,
            num_idx_blocks,
            m_rows,
            batch_size,
            next_n,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
        ).launch(grid=(grid_blocks,), block=(THREADS,), stream=stream)

    compiled = flyc.compile(
        launch,
        *([0] * 30 + [1] * 8 + [1e-6, 1e-6, 1e-6, 0.1, 0.1, fx.Stream(None)]),
        compile_only=True,
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= req_occ, (
        f"{kname} occupancy {info['occ']} < required {req_occ}! ({info})"
    )
    assert info["spill"] == 0, f"{kname} has {info['spill']} VGPR spills! ({info})"
    return compiled, info


@functools.cache
def build_persist_dsa_l2(
    m_pad: int,
    mla_block_size: int,
    has_o_proj: bool,
    grid_blocks: int,
):
    """Launch 2 (~22 KB ELF): Native block_size Sparse MLA + LSE Reduce + W_UV + Gate + optional o_proj."""
    assert m_pad in (16, 32, 48)
    assert grid_blocks in (256, 512)
    req_occ = grid_blocks // 256
    kname = f"k3_dsa_l2_mp{m_pad}_g{grid_blocks}_bs{mla_block_size}_op{int(has_o_proj)}_gfx1250"
    by_rows = (
        bool(mla_back.L2_ROWS) and m_pad == 16 and grid_blocks == 256 and not has_o_proj
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        q_fp8_ptr: Int64,
        q_pe_ptr: Int64,
        topk_out_ptr: Int64,
        mla_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        w_uv_kn_ptr: Int64,
        front_out_ptr: Int64,
        core_ptr: Int64,
        w_o_ptr: Int64,
        out_ptr: Int64,
        sk_front_ptr: Int64,
        ctrl_ptr: Int64,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        m_rows: Int32,
        next_n: Int32,
        mla_sm_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        probe_begin(2, bid, wave, lane)
        prefetch_code(2)

        if fx.const_expr(by_rows):

            @fx.struct
            class SharedArenaRows:
                buf: fx.Array[fx.Int8, _L2_ROWS_LDS_BYTES, 16]

            arena = fx.SharedAllocator(static=True).allocate(SharedArenaRows).peek()
            lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))
        else:

            @fx.struct
            class SharedArena:
                buf: fx.Array[fx.Int8, _PERSIST_LDS_BYTES, 16]

            arena = fx.SharedAllocator(static=True).allocate(SharedArena).peek()
            lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))

        gen = fx.Int32(
            bo.buffer_load(
                rsrc(ctrl_ptr),
                fx.Int32(CTRL_EPOCH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        if fx.const_expr(by_rows):
            mla_back.run_mla_rows(
                lds_base,
                q_fp8_ptr,
                q_pe_ptr,
                topk_out_ptr,
                mla_bt_ptr,
                seq_lens_ptr,
                mla_cache_ptr,
                mla_partial_ptr,
                mla_lse_ptr,
                w_uv_kn_ptr,
                front_out_ptr,
                core_ptr,
                ctrl_ptr,
                stride_mla_bt,
                max_mla_blocks,
                num_mla_blocks,
                m_rows,
                next_n,
                mla_sm_scale,
                gen,
                bid,
                tid,
                wave,
                lane,
                MLA_BLOCK_SIZE=mla_block_size,
                mla_blk_stride_rows=mla_blk_stride_rows,
            )
        else:
            target = (gen + fx.Int32(1)) * fx.Int32(grid_blocks)

            run_mla_and_back(
                lds_base,
                q_fp8_ptr,
                q_pe_ptr,
                topk_out_ptr,
                mla_bt_ptr,
                seq_lens_ptr,
                mla_cache_ptr,
                mla_partial_ptr,
                mla_lse_ptr,
                w_uv_kn_ptr,
                front_out_ptr,
                core_ptr,
                w_o_ptr,
                out_ptr,
                ctrl_ptr,
                stride_mla_bt,
                max_mla_blocks,
                num_mla_blocks,
                m_rows,
                next_n,
                mla_sm_scale,
                target,
                bid,
                tid,
                wave,
                lane,
                M_PAD=m_pad,
                MLA_BLOCK_SIZE=mla_block_size,
                HAS_O_PROJ=has_o_proj,
                BAR_BASE=0,
                BUMP_EPOCH_GEN=gen,
                GRID_BLOCKS=grid_blocks,
                Q_IS_FP8=True,
                PARTIAL_BF16=True,
                sk_buf_ptr=sk_front_ptr,
                mla_blk_stride_rows=mla_blk_stride_rows,
            )
        probe(31, with_real=True)

    @flyc.jit
    def launch(
        q_fp8_ptr: Int64,
        q_pe_ptr: Int64,
        topk_out_ptr: Int64,
        mla_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        w_uv_kn_ptr: Int64,
        front_out_ptr: Int64,
        core_ptr: Int64,
        w_o_ptr: Int64,
        out_ptr: Int64,
        sk_front_ptr: Int64,
        ctrl_ptr: Int64,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        m_rows: Int32,
        next_n: Int32,
        mla_sm_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            q_fp8_ptr,
            q_pe_ptr,
            topk_out_ptr,
            mla_bt_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_partial_ptr,
            mla_lse_ptr,
            w_uv_kn_ptr,
            front_out_ptr,
            core_ptr,
            w_o_ptr,
            out_ptr,
            sk_front_ptr,
            ctrl_ptr,
            stride_mla_bt,
            max_mla_blocks,
            num_mla_blocks,
            mla_blk_stride_rows,
            m_rows,
            next_n,
            mla_sm_scale,
        ).launch(grid=(grid_blocks,), block=(THREADS,), stream=stream)

    compiled = compile_launch(
        2,
        launch,
        *([0] * 15 + [1] * 6 + [0.1, fx.Stream(None)]),
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= req_occ, (
        f"{kname} occupancy {info['occ']} < required {req_occ}! ({info})"
    )
    assert info["spill"] == 0, f"{kname} has {info['spill']} VGPR spills! ({info})"
    if by_rows and mla_back.L2_PRO:
        rows, info = build_persist_dsa_l2_rows(mla_block_size)

        def call(*args):
            (
                q_fp8,
                _,
                topk,
                bt,
                seq,
                cache,
                part,
                lse,
                w_uv,
                front,
                core,
                _,
                _,
                _,
                ctrl,
                stride_bt,
                max_blk,
                num_blk,
                blk_stride,
                m,
                n,
                sm,
                stream,
            ) = args
            if not 4 <= max_blk <= mla_back.L2_BT_MAX:
                return compiled(*args)
            cfg0, cfg1 = mla_back.l2_rows_config(m, n)
            rows(
                topk,
                bt,
                seq,
                ctrl,
                cfg0,
                cfg1,
                stride_bt,
                max_blk,
                q_fp8,
                w_uv,
                front,
                cache,
                num_blk,
                blk_stride,
                part,
                lse,
                core,
                sm,
                stream,
            )

        return call, info
    return compiled, info


@functools.cache
def build_persist_dsa_l2_rows(mla_block_size: int):
    """L2 for M <= 16 without o_proj (see mla_back.run_mla_rows). The arguments that the first loads need
    come first, because only the leading ones arrive in SGPRs."""
    kname = f"k3_dsa_l2r_mp16_g256_bs{mla_block_size}_gfx1250"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        topk_out_ptr: Int64,
        mla_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        ctrl_ptr: Int64,
        cfg0: Int32,
        cfg1: Int32,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        q_fp8_ptr: Int64,
        w_uv_kn_ptr: Int64,
        front_out_ptr: Int64,
        mla_cache_ptr: Int64,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        core_ptr: Int64,
        mla_sm_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)
        probe_begin(2, bid, wave, lane)
        prefetch_code(2)

        @fx.struct
        class SharedArenaRows:
            buf: fx.Array[fx.Int8, _L2_ROWS_LDS_BYTES, 16]

        arena = fx.SharedAllocator(static=True).allocate(SharedArenaRows).peek()
        lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))
        gen = fx.Int32(
            bo.buffer_load(
                rsrc(ctrl_ptr),
                fx.Int32(CTRL_EPOCH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        mla_back.run_mla_rows(
            lds_base,
            q_fp8_ptr,
            fx.Int64(0),
            topk_out_ptr,
            mla_bt_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_partial_ptr,
            mla_lse_ptr,
            w_uv_kn_ptr,
            front_out_ptr,
            core_ptr,
            ctrl_ptr,
            stride_mla_bt,
            max_mla_blocks,
            num_mla_blocks,
            cfg0 & fx.Int32(31),
            (cfg0 >> fx.Int32(5)) & fx.Int32(15),
            mla_sm_scale,
            gen,
            bid,
            tid,
            wave,
            lane,
            MLA_BLOCK_SIZE=mla_block_size,
            mla_blk_stride_rows=mla_blk_stride_rows,
            cfg=(cfg0, cfg1),
        )
        probe(31, with_real=True)

    @flyc.jit
    def launch(
        topk_out_ptr: Int64,
        mla_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        ctrl_ptr: Int64,
        cfg0: Int32,
        cfg1: Int32,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        q_fp8_ptr: Int64,
        w_uv_kn_ptr: Int64,
        front_out_ptr: Int64,
        mla_cache_ptr: Int64,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        core_ptr: Int64,
        mla_sm_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            topk_out_ptr,
            mla_bt_ptr,
            seq_lens_ptr,
            ctrl_ptr,
            cfg0,
            cfg1,
            stride_mla_bt,
            max_mla_blocks,
            q_fp8_ptr,
            w_uv_kn_ptr,
            front_out_ptr,
            mla_cache_ptr,
            num_mla_blocks,
            mla_blk_stride_rows,
            mla_partial_ptr,
            mla_lse_ptr,
            core_ptr,
            mla_sm_scale,
        ).launch(grid=(256,), block=(THREADS,), stream=stream)

    compiled = compile_launch(
        2,
        launch,
        *([0] * 4 + [1] * 4 + [0] * 4 + [1] * 2 + [0] * 3 + [0.1, fx.Stream(None)]),
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["spill"] == 0, f"{kname} has {info['spill']} VGPR spills! ({info})"
    return compiled, info


# ---------------------------------------------------------------------------
# 1-Launch Persistent Kernel (available for 1L vs 2L ABBA / ultra-low-launch mode)
# ---------------------------------------------------------------------------
@functools.cache
def build_persist_dsa_kernel(
    m_pad: int,
    mla_block_size: int,
    has_o_proj: bool,
    grid_blocks: int,
):
    """Offline-compile (`compile_only=True`) and verify residency (`occ >= grid_blocks // 256`) & 0 spills."""
    assert m_pad in (16, 32, 48)
    assert grid_blocks in (256, 512)
    req_occ = grid_blocks // 256
    kname = f"k3_dsa_persist_mp{m_pad}_g{grid_blocks}_bs{mla_block_size}_op{int(has_o_proj)}_gfx1250"

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        w_uk_t_ptr: Int64,
        w_uv_kn_ptr: Int64,
        w_o_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        idx_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        mla_bt_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_fp8_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        cand_buf_ptr: Int64,
        ovf_buf_ptr: Int64,
        tie_buf_ptr: Int64,
        hist_buf_ptr: Int64,
        idx_tab_ptr: Int64,
        topk_out_ptr: Int64,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        core_ptr: Int64,
        out_ptr: Int64,
        ctrl_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
        mla_sm_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)

        @fx.struct
        class SharedArena:
            buf: fx.Array[fx.Int8, _PERSIST_LDS_BYTES, 16]

        arena = fx.SharedAllocator(static=True).allocate(SharedArena).peek()
        lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))

        gen = fx.Int32(
            bo.buffer_load(
                rsrc(ctrl_ptr),
                fx.Int32(CTRL_EPOCH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        target = (gen + fx.Int32(1)) * fx.Int32(grid_blocks)

        run_front_and_indexer(
            lds_base,
            hidden_ptr,
            w_front_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            w_mid_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            w_uk_t_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            idx_bt_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            sk_front_ptr,
            front_out_ptr,
            q_c_norm_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_fp8_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            cand_buf_ptr,
            ovf_buf_ptr,
            tie_buf_ptr,
            hist_buf_ptr,
            idx_tab_ptr,
            topk_out_ptr,
            ctrl_ptr,
            stride_idx_blk,
            stride_mla_blk,
            stride_idx_bt,
            max_idx_blocks,
            num_idx_blocks,
            m_rows,
            batch_size,
            next_n,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
            gen,
            target,
            bid,
            tid,
            wave,
            lane,
            M_PAD=m_pad,
            MLA_BLOCK_SIZE=mla_block_size,
            GRID_BLOCKS=grid_blocks,
            WRITE_Q_FP8=True,
            IDX_MODE="auto",
        )

        run_mla_and_back(
            lds_base,
            q_fp8_ptr,
            q_pe_ptr,
            topk_out_ptr,
            mla_bt_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_partial_ptr,
            mla_lse_ptr,
            w_uv_kn_ptr,
            front_out_ptr,
            core_ptr,
            w_o_ptr,
            out_ptr,
            ctrl_ptr,
            stride_mla_bt,
            max_mla_blocks,
            num_mla_blocks,
            m_rows,
            next_n,
            mla_sm_scale,
            target,
            bid,
            tid,
            wave,
            lane,
            M_PAD=m_pad,
            MLA_BLOCK_SIZE=mla_block_size,
            HAS_O_PROJ=has_o_proj,
            BAR_BASE=14,
            BUMP_EPOCH_GEN=None,
            GRID_BLOCKS=grid_blocks,
            Q_IS_FP8=True,
            PARTIAL_BF16=True,
            sk_buf_ptr=sk_front_ptr,
            mla_blk_stride_rows=mla_blk_stride_rows,
        )

    @flyc.jit
    def launch(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        w_uk_t_ptr: Int64,
        w_uv_kn_ptr: Int64,
        w_o_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        idx_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        mla_bt_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_fp8_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        cand_buf_ptr: Int64,
        ovf_buf_ptr: Int64,
        tie_buf_ptr: Int64,
        hist_buf_ptr: Int64,
        idx_tab_ptr: Int64,
        topk_out_ptr: Int64,
        mla_partial_ptr: Int64,
        mla_lse_ptr: Int64,
        core_ptr: Int64,
        out_ptr: Int64,
        ctrl_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
        stride_mla_bt: Int32,
        max_mla_blocks: Int32,
        num_mla_blocks: Int32,
        mla_blk_stride_rows: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
        mla_sm_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            hidden_ptr,
            w_front_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            w_mid_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            w_uk_t_ptr,
            w_uv_kn_ptr,
            w_o_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            idx_bt_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            mla_bt_ptr,
            sk_front_ptr,
            front_out_ptr,
            q_c_norm_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_fp8_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            cand_buf_ptr,
            ovf_buf_ptr,
            tie_buf_ptr,
            hist_buf_ptr,
            idx_tab_ptr,
            topk_out_ptr,
            mla_partial_ptr,
            mla_lse_ptr,
            core_ptr,
            out_ptr,
            ctrl_ptr,
            stride_idx_blk,
            stride_mla_blk,
            stride_idx_bt,
            max_idx_blocks,
            num_idx_blocks,
            stride_mla_bt,
            max_mla_blocks,
            num_mla_blocks,
            mla_blk_stride_rows,
            m_rows,
            batch_size,
            next_n,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
            mla_sm_scale,
        ).launch(grid=(grid_blocks,), block=(THREADS,), stream=stream)

    compiled = flyc.compile(
        launch,
        *([0] * 37 + [1] * 12 + [1e-6, 1e-6, 1e-6, 0.1, 0.1, 0.1, fx.Stream(None)]),
        compile_only=True,
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= req_occ, (
        f"{kname} occupancy {info['occ']} < required {req_occ}! ({info})"
    )
    assert info["spill"] == 0, f"{kname} has {info['spill']} VGPR spills! ({info})"
    return compiled, info


def _assert_cuda_contig(t: torch.Tensor, name: str) -> None:
    if not (t.is_cuda and t.is_contiguous()):
        raise ValueError(
            f"dsa_persist_gfx1250: {name} must be CUDA contiguous, got device={t.device} stride={t.stride()}"
        )


def _assert_cuda_2d_row_contig(t: torch.Tensor, name: str) -> None:
    if not (t.is_cuda and t.ndim == 2 and t.stride(1) == 1):
        raise ValueError(
            f"dsa_persist_gfx1250: {name} must be CUDA 2D row-contiguous, got device={t.device} shape={t.shape} stride={t.stride()}"
        )


def run_persist_dsa_decode(
    *,
    hidden_states: torch.Tensor,  # [M, 7168] bf16
    w_front: torch.Tensor,  # [5344, 7168] bf16
    q_norm_w: torch.Tensor,  # [1536] bf16
    kv_norm_w: torch.Tensor,  # [512] bf16
    w_mid: torch.Tensor,  # [8704, 1536] bf16
    k_norm_w: torch.Tensor,  # [128] fp32
    k_norm_b: torch.Tensor,  # [128] fp32
    w_uk_t: torch.Tensor,  # [24, 512, 128] or [24, 128, 512] bf16
    w_uv: torch.Tensor,  # [24, 512, 128] or [24, 128, 512] bf16
    w_o: Optional[torch.Tensor],  # [7168, 3072] bf16 or None when skip_o_proj=True
    idx_cache: torch.Tensor,  # [num_idx_blocks, 64, 1, 68] or [num_idx_blocks, 64, 68] uint8
    idx_slots: torch.Tensor,  # [M] int32 or int64
    idx_bt: torch.Tensor,  # [B, max_idx_blocks] int32 (row-contiguous, strided dim 0 OK)
    seq_lens: torch.Tensor,  # [M] int32
    mla_cache: torch.Tensor,  # [num_mla_blocks, block_size, 640] uint8 (interleaved stride(0) OK)
    mla_slots: torch.Tensor,  # [M] int64
    mla_bt: torch.Tensor,  # [B, max_mla_blocks] int32 (row-contiguous, strided dim 0 OK)
    batch_size: int,
    next_n: int,
    eps_q: float,
    eps_kv: float,
    eps_idx: float,
    idx_softmax_scale: float,
    mla_sm_scale: float,
    skip_o_proj: bool = False,
    out: Optional[torch.Tensor] = None,
    core_out: Optional[torch.Tensor] = None,
    topk_out: Optional[torch.Tensor] = None,
    grid_blocks_override: Optional[int] = None,
    two_launch: bool = True,
    three_launch: bool = True,
    idx_weight_scale: Optional[float] = None,
    merged_front=None,
) -> Optional[torch.Tensor]:
    """Execute the persistent FlyDSL gfx1250 DSA DCP1 decode monokernel.

    Default `two_launch=True` runs `L1 + L2` (2 launches vs 14 baseline launches; ABBA-proven
    7–14 us faster than 1L). Pass `two_launch=False` for 1-launch mode.

    When `skip_o_proj=False`, returns `out [M, 7168]` bf16 (fused o_proj).
    When `skip_o_proj=True`, returns `core [M, 3072]` bf16 (for Stage B K2 handoff).
    """
    m_rows = int(hidden_states.shape[0])
    assert 1 <= m_rows <= MAX_PERSIST_M, f"M={m_rows} out of [1, {MAX_PERSIST_M}]"
    assert 1 <= next_n <= MAX_PERSIST_NEXT_N, (
        f"next_n={next_n} out of [1, {MAX_PERSIST_NEXT_N}]"
    )
    assert 1 <= batch_size <= MAX_PERSIST_BATCH and batch_size * next_n == m_rows
    assert idx_slots.dtype in (torch.int32, torch.int64) and idx_slots.numel() >= m_rows
    if merged_front is not None and not (
        two_launch
        and three_launch
        and skip_o_proj
        and core_out is not None
        and grid_blocks_override is None
        and batch_size == 1
        and next_n == m_rows
        and idx_slots.dtype == torch.int64
        and m_rows <= _fa.ROWS
        and L1A_ASYNC
        and _fa.BG_IN_L1B
        and L2_IN_L1B
        and 4 <= int(mla_bt.shape[1]) <= mla_back.L2_BT_MAX
    ):
        return None
    if idx_slots.dtype == torch.int64 and not (two_launch and three_launch):
        idx_slots = idx_slots.to(torch.int32)

    # Strict anti-fault checks before any raw pointer handoff (amdgpu.noretry=1)
    for t, nm in (
        (hidden_states, "hidden_states"),
        (w_front, "w_front"),
        (q_norm_w, "q_norm_w"),
        (kv_norm_w, "kv_norm_w"),
        (w_mid, "w_mid"),
        (k_norm_w, "k_norm_w"),
        (k_norm_b, "k_norm_b"),
        (idx_slots, "idx_slots"),
        (seq_lens, "seq_lens"),
        (mla_slots, "mla_slots"),
    ):
        _assert_cuda_contig(t, nm)
    _assert_cuda_2d_row_contig(idx_bt, "idx_bt")
    _assert_cuda_2d_row_contig(mla_bt, "mla_bt")
    assert idx_bt.shape[0] >= batch_size and mla_bt.shape[0] >= batch_size
    assert idx_cache.is_cuda and mla_cache.is_cuda
    assert mla_cache.ndim == 3 and mla_cache.shape[2] == 640
    assert mla_cache.stride(1) == 640 and mla_cache.stride(2) == 1
    assert (mla_cache.stride(0) * mla_cache.element_size()) % 640 == 0

    w_uk_nk = get_w_uk_nk(w_uk_t)
    w_uv_kn = get_w_uv_kn(w_uv)
    _assert_cuda_contig(w_uk_nk, "w_uk_nk")
    _assert_cuda_contig(w_uv_kn, "w_uv_kn")

    has_o_proj = not skip_o_proj
    if has_o_proj:
        assert w_o is not None
        _assert_cuda_contig(w_o, "w_o")
        if out is None:
            out = torch.empty(
                (m_rows, HIDDEN), dtype=torch.bfloat16, device=hidden_states.device
            )
        else:
            _assert_cuda_contig(out, "out")
            assert out.shape == (m_rows, HIDDEN)

    ws = get_workspace(hidden_states.device)
    if core_out is None:
        core = (
            ws.core_tmp[:m_rows]
            if has_o_proj
            else torch.empty(
                (m_rows, N_HEADS * V_DIM),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
        )
    else:
        _assert_cuda_contig(core_out, "core_out")
        assert core_out.shape == (m_rows, N_HEADS * V_DIM)
        core = core_out

    if topk_out is None:
        topk_buf = ws.topk_out
    else:
        _assert_cuda_contig(topk_out, "topk_out")
        assert (
            topk_out.shape[0] >= m_rows
            and topk_out.shape[1] == TOPK
            and topk_out.dtype == torch.int32
        )
        topk_buf = topk_out

    m_pad = 16 if m_rows <= 16 else (32 if m_rows <= 32 else 48)
    grid_blocks = (
        grid_blocks_override
        if grid_blocks_override is not None
        else (256 if m_pad == 16 else 512)
    )
    mla_block_size = int(mla_cache.shape[1])

    stride_idx_blk = int(idx_cache.stride(0) * idx_cache.element_size())
    stride_mla_blk = int(mla_cache.stride(0) * mla_cache.element_size())
    mla_blk_stride_rows = stride_mla_blk // 640
    w_o_ptr = w_o.data_ptr() if has_o_proj else core.data_ptr()
    out_ptr = out.data_ptr() if has_o_proj else core.data_ptr()
    w_scale = (
        float(1.0 / math.sqrt(IDX_H))
        if idx_weight_scale is None
        else float(idx_weight_scale)
    )
    stream = torch.cuda.current_stream()

    if two_launch and three_launch:
        grid_l1a = grid_blocks_override if grid_blocks_override is not None else 256
        grid_l1b = (
            grid_blocks_override
            if grid_blocks_override is not None
            else (512 if (batch_size >= 2 or m_rows >= 6) else 256)
        )
        grid_l2 = grid_blocks
        # BM1 overlaps its page prefetch with sampling. At M <= 16 this
        # beats BM2/3 even for 4/6-token groups with interleaved K/V weights.
        idx_mode = "bm1"
        if m_pad > 16:
            idx_mode = "bm3" if next_n == 6 else ("bm2" if next_n == 4 else "bm1")
        slot_words = idx_slots.element_size() // 4
        front_async = bool(L1A_ASYNC) and m_rows <= _fa.ROWS and grid_l1a == 256
        bg_l1b = front_async and bool(_fa.BG_IN_L1B)
        if bg_l1b:
            grid_l1b = 512
        if merged_front is not None:
            # Same argument list, scratch and stream. Only the caller of L1a changes.
            c_l1a = merged_front
        elif front_async:
            c_l1a, _ = build_persist_dsa_l1a_async(mla_block_size, grid_l1b, slot_words)
        else:
            c_l1a, _ = build_persist_dsa_l1a(
                m_pad,
                mla_block_size,
                grid_l1a,
                grid_l1b,
                False,
                idx_slot_words=slot_words,
            )
        l2_in_l1b = (
            bg_l1b
            and bool(L2_IN_L1B)
            and not has_o_proj
            and 4 <= int(mla_bt.shape[1]) <= mla_back.L2_BT_MAX
        )
        c_l1b, _ = build_persist_dsa_l1b(
            m_pad, grid_l1b, idx_mode, False, mla_block_size if bg_l1b else 0, l2_in_l1b
        )
        if not l2_in_l1b:
            c_l2, _ = build_persist_dsa_l2(m_pad, mla_block_size, has_o_proj, grid_l2)
        ctrl_l1a = ws.get_ctrl_l1a(grid_l1a)
        ctrl_l1b = ws.get_ctrl_l1b(grid_l1b, m_pad > 16)
        ctrl_l2 = ws.get_ctrl_l2(grid_l2, has_o_proj)

        c_l1a(
            hidden_states.data_ptr(),
            w_front.data_ptr(),
            q_norm_w.data_ptr(),
            kv_norm_w.data_ptr(),
            w_mid.data_ptr(),
            k_norm_w.data_ptr(),
            k_norm_b.data_ptr(),
            idx_cache.data_ptr(),
            idx_slots.data_ptr(),
            seq_lens.data_ptr(),
            mla_cache.data_ptr(),
            mla_slots.data_ptr(),
            (ws.front_xq if front_async else ws.sk_front).data_ptr(),
            ws.front_out.data_ptr(),
            ws.q_c_norm.data_ptr(),
            ws.q_nope.data_ptr(),
            ws.q_pe.data_ptr(),
            ws.q_payload.data_ptr(),
            ws.q_scales.data_ptr(),
            ws.weights.data_ptr(),
            ws.idx_tab.data_ptr(),
            ctrl_l1a.data_ptr(),
            ctrl_l1b.data_ptr(),
            ws.cand_buf.data_ptr(),
            ws.mail.data_ptr(),
            stride_idx_blk,
            stride_mla_blk,
            m_rows,
            batch_size,
            next_n,
            float(eps_q),
            float(eps_kv),
            float(eps_idx),
            w_scale,
            float(idx_softmax_scale),
            *(
                (
                    idx_bt.data_ptr(),
                    ws.smp_keys.data_ptr(),
                    int(idx_bt.stride(0)),
                    int(idx_bt.shape[1]),
                    int(idx_cache.shape[0]),
                )
                if front_async
                else ()
            ),
            stream,
        )
        c_l1b(
            ws.q_nope.data_ptr(),
            ws.q_pe.data_ptr(),
            w_uk_nk.data_ptr(),
            ws.q_fp8.data_ptr(),
            ws.q_payload.data_ptr(),
            ws.q_scales.data_ptr(),
            ws.weights.data_ptr(),
            idx_cache.data_ptr(),
            idx_bt.data_ptr(),
            seq_lens.data_ptr(),
            ws.cand_buf.data_ptr(),
            ws.mail.data_ptr(),
            ws.tie_buf.data_ptr(),
            ws.tie_buf.data_ptr(),
            ws.hist_buf.data_ptr(),
            ws.idx_tab.data_ptr(),
            topk_buf.data_ptr(),
            topk_buf.data_ptr(),
            ctrl_l1b.data_ptr(),
            stride_idx_blk,
            int(idx_bt.stride(0)),
            int(idx_bt.shape[1]),
            int(idx_cache.shape[0]),
            m_rows,
            batch_size,
            next_n,
            hidden_states.data_ptr(),
            w_front.data_ptr(),
            ws.front_out.data_ptr(),
            ws.front_xq.data_ptr(),
            ctrl_l1a.data_ptr(),
            kv_norm_w.data_ptr(),
            mla_cache.data_ptr(),
            mla_slots.data_ptr(),
            stride_mla_blk,
            float(eps_kv),
            mla_bt.data_ptr(),
            w_uv_kn.data_ptr(),
            ws.mla_partial.data_ptr(),
            ws.mla_lse.data_ptr(),
            core.data_ptr(),
            *(mla_back.l2_rows_config(m_rows, next_n) if l2_in_l1b else (0, 0)),
            int(mla_bt.stride(0)),
            int(mla_bt.shape[1]),
            int(mla_cache.shape[0]),
            mla_blk_stride_rows,
            float(mla_sm_scale),
            ws.smp_keys.data_ptr(),
            stream,
        )
        if not l2_in_l1b:
            c_l2(
                ws.q_fp8.data_ptr(),
                ws.q_pe.data_ptr(),
                topk_buf.data_ptr(),
                mla_bt.data_ptr(),
                seq_lens.data_ptr(),
                mla_cache.data_ptr(),
                ws.mla_partial.data_ptr(),
                ws.mla_lse.data_ptr(),
                w_uv_kn.data_ptr(),
                ws.front_out.data_ptr(),
                core.data_ptr(),
                w_o_ptr,
                out_ptr,
                ws.sk_front.data_ptr(),
                ctrl_l2.data_ptr(),
                int(mla_bt.stride(0)),
                int(mla_bt.shape[1]),
                int(mla_cache.shape[0]),
                mla_blk_stride_rows,
                m_rows,
                next_n,
                float(mla_sm_scale),
                stream,
            )
    elif two_launch:
        idx_mode = "bm3" if next_n == 6 else ("bm2" if next_n == 4 else "bm1")
        c_l1, _ = build_persist_dsa_l1(m_pad, mla_block_size, grid_blocks, idx_mode)
        c_l2, _ = build_persist_dsa_l2(m_pad, mla_block_size, has_o_proj, grid_blocks)
        ctrl_l1 = ws.get_ctrl_l1(grid_blocks)
        ctrl_l2 = ws.get_ctrl_l2(grid_blocks, has_o_proj)

        c_l1(
            hidden_states.data_ptr(),
            w_front.data_ptr(),
            q_norm_w.data_ptr(),
            kv_norm_w.data_ptr(),
            w_mid.data_ptr(),
            k_norm_w.data_ptr(),
            k_norm_b.data_ptr(),
            w_uk_nk.data_ptr(),
            idx_cache.data_ptr(),
            idx_slots.data_ptr(),
            idx_bt.data_ptr(),
            seq_lens.data_ptr(),
            mla_cache.data_ptr(),
            mla_slots.data_ptr(),
            ws.sk_front.data_ptr(),
            ws.front_out.data_ptr(),
            ws.q_c_norm.data_ptr(),
            ws.q_nope.data_ptr(),
            ws.q_pe.data_ptr(),
            ws.q_fp8.data_ptr(),
            ws.q_payload.data_ptr(),
            ws.q_scales.data_ptr(),
            ws.weights.data_ptr(),
            ws.cand_buf.data_ptr(),
            ws.ovf_buf.data_ptr(),
            ws.tie_buf.data_ptr(),
            ws.hist_buf.data_ptr(),
            ws.idx_tab.data_ptr(),
            topk_buf.data_ptr(),
            ctrl_l1.data_ptr(),
            stride_idx_blk,
            stride_mla_blk,
            int(idx_bt.stride(0)),
            int(idx_bt.shape[1]),
            int(idx_cache.shape[0]),
            m_rows,
            batch_size,
            next_n,
            float(eps_q),
            float(eps_kv),
            float(eps_idx),
            w_scale,
            float(idx_softmax_scale),
            stream,
        )
        c_l2(
            ws.q_fp8.data_ptr(),
            ws.q_pe.data_ptr(),
            topk_buf.data_ptr(),
            mla_bt.data_ptr(),
            seq_lens.data_ptr(),
            mla_cache.data_ptr(),
            ws.mla_partial.data_ptr(),
            ws.mla_lse.data_ptr(),
            w_uv_kn.data_ptr(),
            ws.front_out.data_ptr(),
            core.data_ptr(),
            w_o_ptr,
            out_ptr,
            ws.sk_front.data_ptr(),
            ctrl_l2.data_ptr(),
            int(mla_bt.stride(0)),
            int(mla_bt.shape[1]),
            int(mla_cache.shape[0]),
            mla_blk_stride_rows,
            m_rows,
            next_n,
            float(mla_sm_scale),
            stream,
        )
    else:
        compiled, _ = build_persist_dsa_kernel(
            m_pad, mla_block_size, has_o_proj, grid_blocks
        )
        ctrl_buf = ws.get_ctrl(grid_blocks, has_o_proj)

        compiled(
            hidden_states.data_ptr(),
            w_front.data_ptr(),
            q_norm_w.data_ptr(),
            kv_norm_w.data_ptr(),
            w_mid.data_ptr(),
            k_norm_w.data_ptr(),
            k_norm_b.data_ptr(),
            w_uk_nk.data_ptr(),
            w_uv_kn.data_ptr(),
            w_o_ptr,
            idx_cache.data_ptr(),
            idx_slots.data_ptr(),
            idx_bt.data_ptr(),
            seq_lens.data_ptr(),
            mla_cache.data_ptr(),
            mla_slots.data_ptr(),
            mla_bt.data_ptr(),
            ws.sk_front.data_ptr(),
            ws.front_out.data_ptr(),
            ws.q_c_norm.data_ptr(),
            ws.q_nope.data_ptr(),
            ws.q_pe.data_ptr(),
            ws.q_fp8.data_ptr(),
            ws.q_payload.data_ptr(),
            ws.q_scales.data_ptr(),
            ws.weights.data_ptr(),
            ws.cand_buf.data_ptr(),
            ws.ovf_buf.data_ptr(),
            ws.tie_buf.data_ptr(),
            ws.hist_buf.data_ptr(),
            ws.idx_tab.data_ptr(),
            topk_buf.data_ptr(),
            ws.mla_partial.data_ptr(),
            ws.mla_lse.data_ptr(),
            core.data_ptr(),
            out_ptr,
            ctrl_buf.data_ptr(),
            stride_idx_blk,
            stride_mla_blk,
            int(idx_bt.stride(0)),
            int(idx_bt.shape[1]),
            int(idx_cache.shape[0]),
            int(mla_bt.stride(0)),
            int(mla_bt.shape[1]),
            int(mla_cache.shape[0]),
            mla_blk_stride_rows,
            m_rows,
            batch_size,
            next_n,
            float(eps_q),
            float(eps_kv),
            float(eps_idx),
            w_scale,
            float(idx_softmax_scale),
            float(mla_sm_scale),
            stream,
        )
    return out if has_o_proj else core


# ---------------------------------------------------------------------------
# DCP > 1 (DCP2 / DCP4 / DCP8) Persistent Entry Points
# ---------------------------------------------------------------------------
@functools.cache
def build_persist_dsa_l1_dcp(
    m_pad: int,
    mla_block_size: int,
    grid_blocks: int,
    idx_mode: str = "bm1",
):
    """DCP-L1: Front + Dual RMSNorm/KV Pack + Mid + Sample/W_UK(packed BF16 [M,24,576]) +
    MXFP4 Indexer + Exact Top-2048 WITH fp32 scores (`HAS_VALS=True`). Replaces 8 launches!"""
    assert m_pad in (16, 32, 48)
    assert grid_blocks in (256, 512)
    assert idx_mode in ("bm1", "bm2", "bm3", "bm4", "auto")
    req_occ = grid_blocks // 256
    kname = (
        f"k3_dsa_dcp_l1_mp{m_pad}_g{grid_blocks}_bs{mla_block_size}_{idx_mode}_gfx1250"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kernel(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        w_uk_t_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        idx_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_packed_bf16_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        cand_buf_ptr: Int64,
        ovf_buf_ptr: Int64,
        tie_buf_ptr: Int64,
        tie_vals_ptr: Int64,
        hist_buf_ptr: Int64,
        idx_tab_ptr: Int64,
        topk_out_ptr: Int64,
        topk_vals_ptr: Int64,
        ctrl_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave = tid // fx.Int32(32)
        lane = tid % fx.Int32(32)

        @fx.struct
        class SharedArena:
            buf: fx.Array[fx.Int8, _PERSIST_LDS_BYTES, 16]

        arena = fx.SharedAllocator(static=True).allocate(SharedArena).peek()
        lds_base = fx.Int32(fx.ptrtoint(arena.buf.ptr))

        gen = fx.Int32(
            bo.buffer_load(
                rsrc(ctrl_ptr),
                fx.Int32(CTRL_EPOCH),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        target = (gen + fx.Int32(1)) * fx.Int32(grid_blocks)

        run_front_and_indexer(
            lds_base,
            hidden_ptr,
            w_front_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            w_mid_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            w_uk_t_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            idx_bt_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            sk_front_ptr,
            front_out_ptr,
            q_c_norm_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_packed_bf16_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            cand_buf_ptr,
            ovf_buf_ptr,
            tie_buf_ptr,
            hist_buf_ptr,
            idx_tab_ptr,
            topk_out_ptr,
            ctrl_ptr,
            stride_idx_blk,
            stride_mla_blk,
            stride_idx_bt,
            max_idx_blocks,
            num_idx_blocks,
            m_rows,
            batch_size,
            next_n,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
            gen,
            target,
            bid,
            tid,
            wave,
            lane,
            M_PAD=m_pad,
            MLA_BLOCK_SIZE=mla_block_size,
            GRID_BLOCKS=grid_blocks,
            WRITE_Q_FP8=False,
            WRITE_Q_PACKED_BF16=True,
            HAS_VALS=True,
            topk_vals_ptr=topk_vals_ptr,
            tie_vals_ptr=tie_vals_ptr,
            IDX_MODE=idx_mode,
        )

    @flyc.jit
    def launch(
        hidden_ptr: Int64,
        w_front_ptr: Int64,
        q_nw_ptr: Int64,
        kv_nw_ptr: Int64,
        w_mid_ptr: Int64,
        k_norm_w_ptr: Int64,
        k_norm_b_ptr: Int64,
        w_uk_t_ptr: Int64,
        idx_cache_ptr: Int64,
        idx_slots_ptr: Int64,
        idx_bt_ptr: Int64,
        seq_lens_ptr: Int64,
        mla_cache_ptr: Int64,
        mla_slots_ptr: Int64,
        sk_front_ptr: Int64,
        front_out_ptr: Int64,
        q_c_norm_ptr: Int64,
        q_nope_ptr: Int64,
        q_pe_ptr: Int64,
        q_packed_bf16_ptr: Int64,
        q_payload_ptr: Int64,
        q_scales_ptr: Int64,
        weights_ptr: Int64,
        cand_buf_ptr: Int64,
        ovf_buf_ptr: Int64,
        tie_buf_ptr: Int64,
        tie_vals_ptr: Int64,
        hist_buf_ptr: Int64,
        idx_tab_ptr: Int64,
        topk_out_ptr: Int64,
        topk_vals_ptr: Int64,
        ctrl_ptr: Int64,
        stride_idx_blk: Int32,
        stride_mla_blk: Int32,
        stride_idx_bt: Int32,
        max_idx_blocks: Int32,
        num_idx_blocks: Int32,
        m_rows: Int32,
        batch_size: Int32,
        next_n: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        eps_idx: fx.Float32,
        weight_scale: fx.Float32,
        idx_softmax_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel(
            hidden_ptr,
            w_front_ptr,
            q_nw_ptr,
            kv_nw_ptr,
            w_mid_ptr,
            k_norm_w_ptr,
            k_norm_b_ptr,
            w_uk_t_ptr,
            idx_cache_ptr,
            idx_slots_ptr,
            idx_bt_ptr,
            seq_lens_ptr,
            mla_cache_ptr,
            mla_slots_ptr,
            sk_front_ptr,
            front_out_ptr,
            q_c_norm_ptr,
            q_nope_ptr,
            q_pe_ptr,
            q_packed_bf16_ptr,
            q_payload_ptr,
            q_scales_ptr,
            weights_ptr,
            cand_buf_ptr,
            ovf_buf_ptr,
            tie_buf_ptr,
            tie_vals_ptr,
            hist_buf_ptr,
            idx_tab_ptr,
            topk_out_ptr,
            topk_vals_ptr,
            ctrl_ptr,
            stride_idx_blk,
            stride_mla_blk,
            stride_idx_bt,
            max_idx_blocks,
            num_idx_blocks,
            m_rows,
            batch_size,
            next_n,
            eps_q,
            eps_kv,
            eps_idx,
            weight_scale,
            idx_softmax_scale,
        ).launch(grid=(grid_blocks,), block=(THREADS,), stream=stream)

    compiled = flyc.compile(
        launch,
        *([0] * 32 + [1] * 8 + [1e-6, 1e-6, 1e-6, 0.1, 0.1, fx.Stream(None)]),
        compile_only=True,
    )
    info = check_residency_and_spills(compiled, kname, THREADS)
    assert info["occ"] >= req_occ, (
        f"{kname} occupancy {info['occ']} < required {req_occ}! ({info})"
    )
    assert info["spill"] == 0, f"{kname} has {info['spill']} VGPR spills! ({info})"
    return compiled, info


def run_persist_dsa_dcp_front(
    *,
    hidden_states: torch.Tensor,
    w_front: torch.Tensor,
    q_norm_w: torch.Tensor,
    kv_norm_w: torch.Tensor,
    w_mid: torch.Tensor,
    k_norm_w: torch.Tensor,
    k_norm_b: torch.Tensor,
    w_uk_t: torch.Tensor,
    idx_cache: torch.Tensor,
    idx_slots: torch.Tensor,
    idx_bt: torch.Tensor,
    seq_lens: torch.Tensor,
    mla_cache: torch.Tensor,
    mla_slots: torch.Tensor,
    batch_size: int,
    next_n: int,
    eps_q: float,
    eps_kv: float,
    eps_idx: float,
    idx_softmax_scale: float,
    topk_out: Optional[torch.Tensor] = None,
    dcp_scores_out: Optional[torch.Tensor] = None,
    mqa_q_local_out: Optional[torch.Tensor] = None,
    idx_weight_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DCP-L1: Returns `(local_topk [M, 2048] i32, local_scores [M, 2048] fp32, mqa_q_local [M, 24, 576] bf16)`."""
    m_rows = int(hidden_states.shape[0])
    assert 1 <= m_rows <= MAX_PERSIST_M
    assert 1 <= next_n <= MAX_PERSIST_NEXT_N
    assert 1 <= batch_size <= MAX_PERSIST_BATCH and batch_size * next_n == m_rows
    for t, nm in (
        (hidden_states, "hidden_states"),
        (w_front, "w_front"),
        (q_norm_w, "q_norm_w"),
        (kv_norm_w, "kv_norm_w"),
        (w_mid, "w_mid"),
        (k_norm_w, "k_norm_w"),
        (k_norm_b, "k_norm_b"),
        (idx_slots, "idx_slots"),
        (seq_lens, "seq_lens"),
        (mla_slots, "mla_slots"),
    ):
        _assert_cuda_contig(t, nm)
    _assert_cuda_2d_row_contig(idx_bt, "idx_bt")
    assert idx_cache.is_cuda and mla_cache.is_cuda

    w_uk_nk = get_w_uk_nk(w_uk_t)
    _assert_cuda_contig(w_uk_nk, "w_uk_nk")
    ws = get_workspace(hidden_states.device)
    ws.ensure_dcp()

    topk_buf = ws.topk_out[:m_rows] if topk_out is None else topk_out
    scores_buf = ws.dcp_scores[:m_rows] if dcp_scores_out is None else dcp_scores_out
    q_loc_buf = ws.dcp_q_local[:m_rows] if mqa_q_local_out is None else mqa_q_local_out
    for t, nm in (
        (topk_buf, "topk_buf"),
        (scores_buf, "scores_buf"),
        (q_loc_buf, "q_loc_buf"),
    ):
        _assert_cuda_contig(t, nm)

    m_pad = 16 if m_rows <= 16 else (32 if m_rows <= 32 else 48)
    grid_l1a = 256
    grid_l1b = 512 if (batch_size >= 2 or m_rows > 16) else 256
    mla_block_size = int(mla_cache.shape[1])
    idx_mode = "bm3" if next_n == 6 else ("bm2" if next_n == 4 else "bm1")
    c_l1a, _ = build_persist_dsa_l1a(m_pad, mla_block_size, grid_l1a, grid_l1b, True)
    c_l1b, _ = build_persist_dsa_l1b(m_pad, grid_l1b, idx_mode, True)
    ctrl_l1a = ws.get_ctrl_l1a_dcp(grid_l1a)
    ctrl_l1b = ws.get_ctrl_l1b_dcp(grid_l1b)

    stride_idx_blk = int(idx_cache.stride(0) * idx_cache.element_size())
    stride_mla_blk = int(mla_cache.stride(0) * mla_cache.element_size())
    w_scale = (
        float(1.0 / math.sqrt(IDX_H))
        if idx_weight_scale is None
        else float(idx_weight_scale)
    )
    stream = torch.cuda.current_stream()

    c_l1a(
        hidden_states.data_ptr(),
        w_front.data_ptr(),
        q_norm_w.data_ptr(),
        kv_norm_w.data_ptr(),
        w_mid.data_ptr(),
        k_norm_w.data_ptr(),
        k_norm_b.data_ptr(),
        idx_cache.data_ptr(),
        idx_slots.data_ptr(),
        seq_lens.data_ptr(),
        mla_cache.data_ptr(),
        mla_slots.data_ptr(),
        ws.sk_front.data_ptr(),
        ws.front_out.data_ptr(),
        ws.q_c_norm.data_ptr(),
        ws.q_nope.data_ptr(),
        ws.q_pe.data_ptr(),
        ws.q_payload.data_ptr(),
        ws.q_scales.data_ptr(),
        ws.weights.data_ptr(),
        ws.idx_tab.data_ptr(),
        ctrl_l1a.data_ptr(),
        ctrl_l1b.data_ptr(),
        ws.cand_buf.data_ptr(),
        ws.mail.data_ptr(),
        stride_idx_blk,
        stride_mla_blk,
        m_rows,
        batch_size,
        next_n,
        float(eps_q),
        float(eps_kv),
        float(eps_idx),
        w_scale,
        float(idx_softmax_scale),
        stream,
    )
    c_l1b(
        ws.q_nope.data_ptr(),
        ws.q_pe.data_ptr(),
        w_uk_nk.data_ptr(),
        q_loc_buf.data_ptr(),
        ws.q_payload.data_ptr(),
        ws.q_scales.data_ptr(),
        ws.weights.data_ptr(),
        idx_cache.data_ptr(),
        idx_bt.data_ptr(),
        seq_lens.data_ptr(),
        ws.cand_buf.data_ptr(),
        ws.ovf_buf.data_ptr(),
        ws.tie_buf.data_ptr(),
        ws.tie_vals.data_ptr(),
        ws.hist_buf.data_ptr(),
        ws.idx_tab.data_ptr(),
        topk_buf.data_ptr(),
        scores_buf.data_ptr(),
        ctrl_l1b.data_ptr(),
        stride_idx_blk,
        int(idx_bt.stride(0)),
        int(idx_bt.shape[1]),
        int(idx_cache.shape[0]),
        m_rows,
        batch_size,
        next_n,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0.0,
        *[0] * 11,
        0.0,
        0,
        stream,
    )
    return topk_buf, scores_buf, q_loc_buf


def run_persist_dsa_dcp_mla(
    *,
    scores_rm: torch.Tensor,  # fp32 [W_DCP, M, 2048] contiguous
    local_topk: torch.Tensor,  # int32 [M, 2048] contiguous
    q_src: torch.Tensor,  # bf16 [W_DCP, M, 24, 576] (q_is_ag=True) or [M, W_DCP*24, 576] (q_is_ag=False)
    mla_cache: torch.Tensor,  # u8 [num_mla_blocks, block_size, 640]
    mla_bt: torch.Tensor,  # int32 [B, max_mla_blocks]
    dcp_rank: int,
    next_n: int,
    mla_sm_scale: float,
    is_lse_base_e: bool = True,
    q_is_ag: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DCP-L2a: Returns `(att_partial [M, W_DCP*24, 512] bf16, lse_partial [M, W_DCP*24] fp32)`."""
    from .dcp import build_persist_dsa_dcp_mla

    dcp_size, m_rows, k = (
        int(scores_rm.shape[0]),
        int(scores_rm.shape[1]),
        int(scores_rm.shape[2]),
    )
    assert dcp_size in (2, 4, 8) and 1 <= m_rows <= MAX_PERSIST_M and k == TOPK
    _assert_cuda_contig(scores_rm, "scores_rm")
    _assert_cuda_contig(local_topk, "local_topk")
    _assert_cuda_contig(q_src, "q_src")
    _assert_cuda_2d_row_contig(mla_bt, "mla_bt")
    assert mla_cache.is_cuda and mla_cache.ndim == 3 and mla_cache.shape[2] == 640
    assert (mla_cache.stride(0) * mla_cache.element_size()) % 640 == 0

    ws = get_workspace(scores_rm.device)
    ws.ensure_dcp()
    grid_blocks = 256 if m_rows <= 16 else 512
    mla_block_size = int(mla_cache.shape[1])
    mla_blk_stride_rows = int(mla_cache.stride(0) * mla_cache.element_size()) // 640

    compiled, _ = build_persist_dsa_dcp_mla(
        dcp_size, mla_block_size, is_lse_base_e, q_is_ag, grid_blocks
    )
    ctrl_buf = ws.get_ctrl_dcp_l2a((dcp_size, grid_blocks, is_lse_base_e, q_is_ag))
    h_dcp = dcp_size * N_HEADS
    # Exact contiguous view using flat prefix of workspace buffers (0 per-call allocation!)
    att_p = ws.dcp_att_partial.view(-1)[: m_rows * h_dcp * KV_LORA].view(
        m_rows, h_dcp, KV_LORA
    )
    lse_p = ws.dcp_lse_partial.view(-1)[: m_rows * h_dcp].view(m_rows, h_dcp)

    compiled(
        scores_rm.data_ptr(),
        local_topk.data_ptr(),
        mla_bt.data_ptr(),
        q_src.data_ptr(),
        mla_cache.data_ptr(),
        ws.dcp_owned_slots.data_ptr(),
        ws.dcp_owned_cnt.data_ptr(),
        ws.dcp_q_fp8.data_ptr(),
        ws.dcp_mla_partial.data_ptr(),
        ws.dcp_mla_lse.data_ptr(),
        att_p.data_ptr(),
        lse_p.data_ptr(),
        ctrl_buf.data_ptr(),
        int(dcp_rank),
        int(mla_bt.stride(0)),
        int(mla_bt.shape[1]),
        int(mla_cache.shape[0]),
        mla_blk_stride_rows,
        m_rows,
        int(next_n),
        float(mla_sm_scale),
        torch.cuda.current_stream(),
    )
    return att_p, lse_p


def run_persist_dsa_dcp_back(
    *,
    att: torch.Tensor,  # bf16 [24, M, 512] (att_is_hm=True) or [M, 24, 512] (att_is_hm=False)
    w_uv: torch.Tensor,  # bf16 [24, 512, 128] or [24, 128, 512]
    w_o: Optional[torch.Tensor],  # bf16 [7168, 3072] or None when skip_o_proj=True
    skip_o_proj: bool = False,
    att_is_hm: bool = True,
    front_out: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    core_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """DCP-L2b: Fused W_UV + Sigmoid Gate (reads gate from ws.front_out) + optional fused o_proj."""
    from .dcp import build_persist_dsa_dcp_back

    _assert_cuda_contig(att, "att")
    m_rows = int(att.shape[1]) if att_is_hm else int(att.shape[0])
    assert 1 <= m_rows <= MAX_PERSIST_M
    w_uv_kn = get_w_uv_kn(w_uv)
    _assert_cuda_contig(w_uv_kn, "w_uv_kn")

    ws = get_workspace(att.device)
    ws.ensure_dcp()
    fo = ws.front_out if front_out is None else front_out
    _assert_cuda_contig(fo, "front_out")

    has_o_proj = not skip_o_proj
    if has_o_proj:
        assert w_o is not None
        _assert_cuda_contig(w_o, "w_o")
        if out is None:
            out = torch.empty((m_rows, HIDDEN), dtype=torch.bfloat16, device=att.device)
        else:
            _assert_cuda_contig(out, "out")
    if core_out is None:
        core = (
            ws.core_tmp[:m_rows]
            if has_o_proj
            else torch.empty(
                (m_rows, N_HEADS * V_DIM), dtype=torch.bfloat16, device=att.device
            )
        )
    else:
        _assert_cuda_contig(core_out, "core_out")
        core = core_out

    m_pad = 16 if m_rows <= 16 else (32 if m_rows <= 32 else 48)
    grid_blocks = 256  # vup_gate (192 CTAs) + o_proj (224 CTAs) both <= 256; avoids 2x weight reads
    compiled, _ = build_persist_dsa_dcp_back(m_pad, has_o_proj, att_is_hm, grid_blocks)
    ctrl_buf = ws.get_ctrl_dcp_l2b((grid_blocks, has_o_proj, att_is_hm))

    compiled(
        att.data_ptr(),
        w_uv_kn.data_ptr(),
        fo.data_ptr(),
        core.data_ptr(),
        (w_o.data_ptr() if has_o_proj else core.data_ptr()),
        (out.data_ptr() if has_o_proj else core.data_ptr()),
        ctrl_buf.data_ptr(),
        m_rows,
        torch.cuda.current_stream(),
    )
    return out if has_o_proj else core
