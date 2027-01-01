# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""True single-launch persistent FlyDSL KDA decode monokernel for MI455X (gfx1250).

Collapses a full Kimi-K3.1-Pro TP4 KDA decode layer:
    in_proj [M, 7168] x [12448, 7168]^T  (BF16, hardware TDM + Wave32 WMMA)
 -> kda_core (f_b WMMA + conv1d + lower-bound gate + ReplaySSM + FP32 recurrence + gated RMSNorm)
 -> o_proj  [M, 3072] x [7168, 3072]^T   (BF16, hardware TDM + Wave32 WMMA)
into ONE persistent 256-CTA launch (1 CTA/CU, 256 threads = 8 Wave32 warps, <=320 KB LDS/CU).

Key MI455X (gfx1250) optimizations:
  - XCD-balanced CTA permutation (`(bid & 31) * 8 + (bid >> 5)`) distributes 195 in_proj,
    144..192 kda_core, and 224 o_proj CTAs evenly across all 8 XCDs / HBM channels.
  - Parallel wave-role KDA prologue: waves 0..3 run f_b WMMA + ReplaySSM loads while
    waves 4..7 run batched Q/K/V conv1d (all 8 tokens loaded in one burst, zero serial waits),
    all overlapping with Cycle-1 FP32 state loads into VGPRs.
  - Pre-barrier W_o TDM preload: active o_proj CTAs fire W_o TDM loads right after arriving
    at bar2 (while spinning for kda_core completion), hiding bar2 + HBM startup latency.
  - Wave-uniform SGPR promotion (`uniform()`) eliminates all buffer-resource waterfalls.
  - Rolled recurrence loop + DPP 2/4-row reduce-scatter keeps code size compact (<32 KB)
    and eliminates 95%+ of ds_bpermute / s_wait_dscnt stalls.
  - Modular generation barriers retire old normalization tags on-device at
    rollover. HIP graph replays keep bounded `llvm.readsteadycounter` watchdogs.
"""

import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import prefetch_kernel_code
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_arg,
    ptr_buf_tensor,
)
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.typing import T, as_ir_value

from vllm.models.minimax_m3.amd.specialized_decode.mono.residency import (
    active_workgroups_per_cu,
    code_object,
)

# MI455X (gfx1250) hardware & Kimi-K3.1 TP4 KDA constants
BLOCKS = 256
WAVE_SIZE = 32
NUM_WARPS = 8
BLOCK_THREADS = NUM_WARPS * WAVE_SIZE  # 256 threads = 8 Wave32 warps (default export)
WMMA_M, WMMA_N, WMMA_K = 16, 16, 32
LDS_PAD = 8

# Tunable dispatch flags (for controlled Phase-2 ablation & production locking)
_ENABLE_K1_PER_HEAD_BAR = True
_K1_PER_HEAD_MAX_M = 16
_REC_WAVES = 8  # recurrence waves for one or two draft sequences
_FORCE_NUM_WARPS: int | None = None
CPOL_NT = 0x01  # th:TH_LOAD_NT / th:TH_STORE_NT (stream without evicting L2)
CPOL_HT = 0x02  # th:TH_LOAD_HT / th:TH_STORE_HT (pin hot tensors in L2)
CPOL_DEV = 0x10  # scope:SCOPE_DEV
CPOL_DEV_HT = 0x12  # th:TH_STORE_HT scope:SCOPE_DEV (write-through & pin in GL2!)
WAIT_TICKS = 5 * 100_000_000  # 5 s watchdog at 100 MHz

HIDDEN = 7168
HV = 24
HD = 128
PROJ = HV * HD  # 3072
N_IN = 12448  # 4 * 3072 + 128 + 24 + 8 pad
N_OUT = 7168
CONV_W = 4
MAXT = 8
MAX_DECODE_TOKENS = 48
LOG2E = 1.0 / math.log(2.0)
Q_SCALE = HD**-0.5  # 0.08838834764831845

traced = ASTRewriter.transform


# ---------------------------------------------------------------------------
# gfx1250 Wave32 device primitives
# ---------------------------------------------------------------------------


def _clock64():
    return fx.Int64(
        llvm.InlineAsmOp(
            res=T.i64,
            operands_=[],
            asm_string="s_get_shader_cycles_u64 $0",
            constraints="=s",
            has_side_effects=True,
        ).res
    )


@ASTRewriter.transform
def _guarded(load, tries=4):
    """Tensor load that survives a queue stop, see tdm_load in the MoE file."""
    if const_expr(tries == 4):
        tdm_ops.tensor_wait(
            10
        )  # depth limit: the compiler does not count the loads that the MoE file issues in asm blocks
    t0 = _clock64()
    load()
    if const_expr(tries > 1):
        if ((_clock64() - t0) >> 18) != 0:
            tdm_ops.tensor_wait(0)
            fx.rocdl.sched_barrier(0)
            _guarded(load, tries - 1)


def memrealtime():
    """100 MHz constant-rate device clock on gfx1250 (s_sendmsg_rtn_b64 REALTIME)."""
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.readsteadycounter", [], [], []))


def uniform(v):
    """Promote a wave-uniform i32 to an SGPR (prevents buffer-resource waterfalls)."""
    return fx.Int32(rocdl.readfirstlane(T.i32, as_ir_value(fx.Int32(v))))


def xcd_balanced_id(bid):
    """Bijective 0..255 permutation spreading contiguous [0..K) prefixes evenly across 8 XCDs."""
    return uniform((bid & fx.Int32(31)) * fx.Int32(8) + (bid >> fx.Int32(5)))


def xcc_tile_in(bid, short_spec=False):
    """XCC-local contiguous mapping for 195 in_proj tiles across 8 XCCs (block b -> XCC b & 7)."""
    xcc = uniform(bid & fx.Int32(7))
    slot = uniform(bid >> fx.Int32(3))
    cap = (xcc < fx.Int32(3)).select(fx.Int32(25), fx.Int32(24))
    base = (xcc < fx.Int32(3)).select(
        xcc * fx.Int32(25), fx.Int32(75) + (xcc - fx.Int32(3)) * fx.Int32(24)
    )
    if short_spec:
        # The three f_a and beta tiles at the end of the last XCC release
        # every head. Assign those to the first local slots.
        return uniform(
            (slot < cap).select(base + cap - fx.Int32(1) - slot, fx.Int32(N_IN))
        )
    return uniform((slot < cap).select(base + slot, fx.Int32(N_IN)))


def xcc_tile_count():
    """Tiles of 64 output columns in the input projection."""
    return (N_IN + 63) // 64


def xcc_tile_out(bid):
    """XCC-local contiguous mapping for 224 o_proj tiles (exact 28 tiles/XCC)."""
    xcc = uniform(bid & fx.Int32(7))
    slot = uniform(bid >> fx.Int32(3))
    return uniform(
        (slot < fx.Int32(28)).select(xcc * fx.Int32(28) + slot, fx.Int32(N_OUT))
    )


def lds_barrier():
    """LDS-only workgroup barrier on gfx1250 (avoids draining loadcnt/storecnt)."""
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def hw_exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, as_ir_value(fx.Float32(x))))


def hw_rcp(x):
    return fx.Float32(rocdl.rcp(T.f32, as_ir_value(fx.Float32(x))))


def hw_rsq(x):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.rsq.f32", [as_ir_value(fx.Float32(x))], [], []
        )
    )


def hw_fma(a, b, c):
    return fx.Float32(fx.fma(fx.Float32(a), fx.Float32(b), fx.Float32(c)))


def hw_sigmoid(x):
    return hw_rcp(fx.Float32(1.0) + hw_exp2(fx.Float32(x) * fx.Float32(-LOG2E)))


def bf16_round(x):
    return fx.Float32(fx.Float32(x).to(fx.BFloat16))


def dpp_xshfl_f32(v, off: int):
    """In-row Wave32 xor-shuffle via DPP (1-cycle VALU, ZERO ds_bpermute/s_wait_dscnt)."""
    x = fx.Float32(v).bitcast(fx.Int32)
    if off == 8:
        y = fx.Int32(update_dpp_i32(x, x, 0x118, 0xF, 0xC, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x108, 0xF, 0x3, False))
    elif off == 4:
        y = fx.Int32(update_dpp_i32(x, x, 0x114, 0xF, 0xA, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x104, 0xF, 0x5, False))
    elif off == 2:
        y = fx.Int32(update_dpp_i32(x, x, 0x4E, 0xF, 0xF, False))
    else:
        y = fx.Int32(update_dpp_i32(x, x, 0xB1, 0xF, 0xF, False))
    return y.bitcast(fx.Float32)


def dpp_add_shr_f32(v, shift: int):
    """Single-instruction gfx1250 v_add_f32_dpp row_shr (ZERO v_mov_b32_dpp!)."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [as_ir_value(fx.Float32(v))],
            f"v_add_f32_dpp $0, $1, $1 row_shr:{shift} row_mask:0xf bank_mask:0xf bound_ctrl:1",
            "=v,v",
            has_side_effects=False,
        )
    )


def dpp16_sum_f32(v):
    """4-instruction one-way 16-lane sum to lanes 15 (half 0) & 31 (half 1)."""
    v = dpp_add_shr_f32(v, 1)
    v = dpp_add_shr_f32(v, 2)
    v = dpp_add_shr_f32(v, 4)
    v = dpp_add_shr_f32(v, 8)
    return v


def wave_sum_f32(v):
    """7-instruction zero-ds_bpermute Wave32 sum (4 v_add_f32_dpp + 2 readlane + s_add_f32)."""
    hi = dpp16_sum_f32(v).bitcast(fx.Int32)
    s0 = fx.Int32(
        rocdl.readlane(T.i32, as_ir_value(hi), as_ir_value(fx.Int32(15)))
    ).bitcast(fx.Float32)
    s1 = fx.Int32(
        rocdl.readlane(T.i32, as_ir_value(hi), as_ir_value(fx.Int32(31)))
    ).bitcast(fx.Float32)
    return s0 + s1


def dpp16_sum_batch_f32(vs):
    """Interleaved 7-inst/row zero-ds_bpermute Wave32 sums across a batch of values."""
    cur = [fx.Float32(x) for x in vs]
    for shift in (1, 2, 4, 8):
        cur = [dpp_add_shr_f32(x, shift) for x in cur]
    out = []
    for x in cur:
        xi = x.bitcast(fx.Int32)
        s0 = fx.Int32(
            rocdl.readlane(T.i32, as_ir_value(xi), as_ir_value(fx.Int32(15)))
        ).bitcast(fx.Float32)
        s1 = fx.Int32(
            rocdl.readlane(T.i32, as_ir_value(xi), as_ir_value(fx.Int32(31)))
        ).bitcast(fx.Float32)
        out.append(s0 + s1)
    return out


def shfl_xor16_f32(v, lane):
    """Cross-half Wave32 xor-16 shuffle via ds_bpermute."""
    return fx.Int32(
        rocdl.ds_bpermute(
            T.i32,
            as_ir_value((lane ^ fx.Int32(16)) * fx.Int32(4)),
            as_ir_value(fx.Float32(v).bitcast(fx.Int32)),
        )
    ).bitcast(fx.Float32)


def reduce_scatter2(v0, v1, lane):
    """2-row reduce-scatter over Wave32 (1 ds_bpermute + 4 DPP ops for BOTH rows)."""
    b4 = (lane & fx.Int32(16)) != fx.Int32(0)
    mine = b4.select(v1, v0)
    send = b4.select(v0, v1)
    x = mine + shfl_xor16_f32(send, lane)
    x = x + dpp_xshfl_f32(x, 8)
    x = x + dpp_xshfl_f32(x, 4)
    x = x + dpp_xshfl_f32(x, 2)
    x = x + dpp_xshfl_f32(x, 1)
    return x


def all_gather2(x, lane):
    """Companion 2-row all-gather matching reduce_scatter2."""
    b4 = (lane & fx.Int32(16)) != fx.Int32(0)
    p = shfl_xor16_f32(x, lane)
    return b4.select(p, x), b4.select(x, p)


def reduce_scatter2_fast(v0, v1, lane):
    """2-row reduce-scatter: 1 ds_bpermute + 4 v_add_f32_dpp -> lane 15=row0, lane 31=row1!"""
    b4 = (lane & fx.Int32(16)) != fx.Int32(0)
    x = b4.select(v1, v0) + shfl_xor16_f32(b4.select(v0, v1), lane)
    for shift in (1, 2, 4, 8):
        x = dpp_add_shr_f32(x, shift)
    return x


def _use_wide_xor(key):
    return (
        key.stage_mode == "k1_pre"
        and not key.single_tok
        and key.external_records
        and key.cache_updates
        and key.num_warps == 8
        and not key.per_head_bar
        and key.m_bucket == 32
        and key.nvch == 2
    )


def reduce_scatter4_batch_fast(vs, lane, wide_xor):
    """Batched 4-row reduce-scatter across ROWS=4/8/16:
    The compile-time wide_xor flag only selects a bit-preserving lane shuffle.
    Output group g has sum(row 4g+0..3) in lanes (7, 15, 23, 31) with ZERO contamination!"""
    ng = len(vs) // 4
    b4 = (lane & fx.Int32(16)) != fx.Int32(0)
    b3 = (lane & fx.Int32(8)) != fx.Int32(0)
    # 1) Gather the same two opposite-half values before each pair of adds.
    s0s, s1s = [], []
    for g in range_constexpr(ng):
        v = vs[4 * g : 4 * g + 4]
        if wide_xor:
            s0s.append(fx.Float32(b4.select(v[0], v[2])).shuffle_xor(16, 32))
            s1s.append(fx.Float32(b4.select(v[1], v[3])).shuffle_xor(16, 32))
        else:
            s0s.append(shfl_xor16_f32(b4.select(v[0], v[2]), lane))
            s1s.append(shfl_xor16_f32(b4.select(v[1], v[3]), lane))
    # 2) Fold cross-16 + cross-8 across all groups
    xs = []
    for g in range_constexpr(ng):
        v = vs[4 * g : 4 * g + 4]
        a0 = b4.select(v[2], v[0]) + s0s[g]
        a1 = b4.select(v[3], v[1]) + s1s[g]
        if wide_xor:
            xs.append(
                b3.select(a1, a0) + fx.Float32(b3.select(a0, a1)).shuffle_xor(8, 32)
            )
        else:
            xs.append(b3.select(a1, a0) + dpp_xshfl_f32(b3.select(a0, a1), 8))
    # 3) 3-inst row_shr:1,2,4 across all groups -> lanes 7,15,23,31 hold exact 4-row sums!
    for shift in (1, 2, 4):
        xs = [dpp_add_shr_f32(x, shift) for x in xs]
    return xs


def reduce_kd_batch_f32(vs, lane, wide_xor):
    """Adaptive Wave32 sum broadcast for kd:
    - ROWS <= 4 (M=12, 16): zero-ds_bpermute 7-inst DPP+readlane (no ds_bpermute latency!).
    - ROWS >= 8 (M=6, 8, 24..48): 4-row batched reduce_scatter4_fast (5.4x fewer DPP & 4x fewer readlane!)."""
    n = len(vs)
    if n <= 4:
        return dpp16_sum_batch_f32(vs)
    xs = reduce_scatter4_batch_fast(vs, lane, wide_xor)
    out = []
    for x in xs:
        xi = x.bitcast(fx.Int32)
        for ln in (7, 15, 23, 31):
            out.append(
                fx.Int32(
                    rocdl.readlane(T.i32, as_ir_value(xi), as_ir_value(fx.Int32(ln)))
                ).bitcast(fx.Float32)
            )
    return out


@traced
def reduce_store_qd_f32(vs, lane, s_o_ptr, o_base, wide_xor):
    """Adaptive Wave32 qd reduction + LDS store (zero readlane/s_add for ROWS>=8!)."""
    n = len(vs)
    if const_expr(n <= 4):
        qd_all = dpp16_sum_batch_f32(vs)
        if lane == 0:
            for r in range_constexpr(n):
                fx.ptr_store(bf16_round(qd_all[r]), s_o_ptr + (o_base + fx.Int32(r)))
    else:
        xs = reduce_scatter4_batch_fast(vs, lane, wide_xor)
        if (lane & fx.Int32(7)) == fx.Int32(7):
            r_in4 = lane >> fx.Int32(3)
            for g in range_constexpr(n // 4):
                fx.ptr_store(
                    bf16_round(xs[g]),
                    s_o_ptr + (o_base + fx.Int32(g * 4) + r_in4),
                )


def all_gather4(x, lane):
    """Companion 4-row all-gather matching reduce_scatter4."""
    b4 = (lane & fx.Int32(16)) != fx.Int32(0)
    b3 = (lane & fx.Int32(8)) != fx.Int32(0)
    p = dpp_xshfl_f32(x, 8)
    g0 = b3.select(p, x)
    g1 = b3.select(x, p)
    h0 = shfl_xor16_f32(g0, lane)
    h1 = shfl_xor16_f32(g1, lane)
    return [
        b4.select(h0, g0),
        b4.select(h1, g1),
        b4.select(g0, h0),
        b4.select(g1, h1),
    ]


@traced
def grid_barrier_arrive(bar_addr_i64, tid, lds_gen_ptr):
    """Legacy 1-level arrive (kept for compatibility)."""
    comm_ops.waitcnt_stores()
    lds_barrier()
    if tid == 0:
        prev = fx.Int32(comm_ops.atomic_add_agent(bar_addr_i64, fx.Int32(1)))
        gen = prev >> fx.Int32(8)
        fx.ptr_store(gen, lds_gen_ptr)
    lds_barrier()
    return uniform(fx.ptr_load(lds_gen_ptr))


@traced
def grid_barrier_wait(bar_addr_i64, health_addr_i64, tid, gen):
    """Legacy 1-level wait (kept for compatibility)."""
    if tid == 0:
        target = (gen + fx.Int32(1)) << fx.Int32(8)
        t0 = memrealtime()
        bbuf = ptr_buf_tensor(bar_addr_i64, fx.Int32)
        hbuf = ptr_buf_tensor(health_addr_i64, fx.Int32)
        cur = fx.Int32(
            buf_copy_load(bbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
        )
        done = (cur - target) >= fx.Int32(0)
        timed_out = fx.Int32(0)
        while (~done) & (timed_out == 0):
            rocdl.s_sleep(1)
            cur = fx.Int32(
                buf_copy_load(bbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
            )
            h = fx.Int32(
                buf_copy_load(hbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
            )
            late = (memrealtime() - t0) > WAIT_TICKS
            done = (cur - target) >= fx.Int32(0)
            timed_out = (h != 0).select(
                fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0))
            )
        if timed_out == 1:
            buf_copy_store(
                hbuf, fx.Int32(0), fx.Int32(1), fx.Int32, cache_modifier=CPOL_DEV
            )
            comm_ops.waitcnt_stores()
    lds_barrier()


@traced
def grid_barrier_arrive_fast(bar_addr_i64, tid, lds_gen_ptr):
    """1-level fast monotonic arrive: 1 lds_barrier + 1 atomic_add_agent (no 2nd barrier!)."""
    comm_ops.waitcnt_stores()
    lds_barrier()
    if tid == 0:
        prev = fx.Int32(comm_ops.atomic_add_agent(bar_addr_i64, fx.Int32(1)))
        gen = prev >> fx.Int32(8)
        fx.ptr_store(gen, lds_gen_ptr)


@traced
def grid_barrier_wait_fast(
    bar_addr_i64, health_addr_i64, tid, lds_gen_ptr, do_inv_l1: bool = False
):
    """1-level fast monotonic wait with lazy bounded watchdog + optional CU L0/L1 inv (SCOPE_SE)."""
    if tid == 0:
        gen = fx.ptr_load(lds_gen_ptr)
        target = (gen + fx.Int32(1)) << fx.Int32(8)
        bbuf = ptr_buf_tensor(bar_addr_i64, fx.Int32)
        hbuf = ptr_buf_tensor(health_addr_i64, fx.Int32)
        cur = fx.Int32(
            buf_copy_load(bbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
        )
        done = (cur - target) >= fx.Int32(0)
        timed_out = fx.Int32(0)
        t0 = fx.Int64(0)
        spin = fx.Int32(0)
        while (~done) & (timed_out == 0):
            if spin == fx.Int32(0):
                t0 = memrealtime()
            spin = spin + fx.Int32(1)
            rocdl.s_sleep(1)
            cur = fx.Int32(
                buf_copy_load(bbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
            )
            done = (cur - target) >= fx.Int32(0)
            if (~done) & ((spin & fx.Int32(63)) == fx.Int32(0)):
                h = fx.Int32(
                    buf_copy_load(hbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
                )
                late = (memrealtime() - t0) > WAIT_TICKS
                timed_out = (h != 0).select(
                    fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0))
                )
        if timed_out == 1:
            buf_copy_store(
                hbuf, fx.Int32(0), fx.Int32(1), fx.Int32, cache_modifier=CPOL_DEV
            )
            comm_ops.waitcnt_stores()
        if const_expr(do_inv_l1):
            llvm.InlineAsmOp(
                None,
                [],
                "global_inv scope:SCOPE_SE\ns_wait_loadcnt 0",
                "",
                has_side_effects=True,
            )
    lds_barrier()
    return uniform(fx.ptr_load(lds_gen_ptr))


@traced
def _retire_onrm_tags(arg_onrm, start, count, stale):
    # NVCH > 1 requires S * HV * NVCH <= BLOCKS. Each task owns up
    # to MAXT pairs, including invalid rows. Retire two pairs per store.
    buf = ptr_buf_tensor(arg_onrm, fx.Int32, unit_elems=4)
    v4 = fx.Vector.from_elements([fx.Int32(0), stale, fx.Int32(0), stale], fx.Int32)
    for off in range(fx.Int32(0), count, fx.Int32(1)):
        buf_copy_store(
            buf, start + off, v4, fx.Int32, unit_elems=4, cache_modifier=CPOL_DEV
        )
    comm_ops.waitcnt_stores()


@traced
def grid_barrier_arrive_xcc(
    bar_xcc_i64, bar_glb_i64, tid, lds_gen_ptr, arg_onrm=None, xcc=None
):
    """2-level XCC-hierarchical monotonic arrive: 32 local atomics/XCC -> 8 global atomics!
    Only 1 lds_barrier() (gen is stored to LDS for tid==0; broadcast happens in wait's barrier).
    """
    comm_ops.waitcnt_stores()
    lds_barrier()
    if tid == 0:
        prev_x = fx.Int32(comm_ops.atomic_add_agent(bar_xcc_i64, fx.Int32(1)))
        gen = fx.Int32(fx.Uint32(prev_x) >> 5)  # 32 CTAs per XCC
        fx.ptr_store(gen, lds_gen_ptr)
        if (prev_x & fx.Int32(31)) == fx.Int32(31):
            if const_expr(arg_onrm is not None):
                if prev_x == fx.Int32(-1):
                    # The final XCC leaders cover the entire buffer before
                    # global bar1 releases. Tags 1..2**27 never equal zero.
                    count = fx.Int32(BLOCKS * MAXT // (2 * 8))
                    _retire_onrm_tags(arg_onrm, xcc * count, count, fx.Int32(0))
            comm_ops.atomic_add_agent(bar_glb_i64, fx.Int32(1))


@traced
def grid_barrier_wait_xcc(
    bar_glb_i64, health_addr_i64, tid, lds_gen_ptr, do_inv_l1: bool = False
):
    """2-level XCC-hierarchical monotonic wait with lazy bounded watchdog + optional CU L0/L1 inv."""
    if tid == 0:
        gen = fx.ptr_load(lds_gen_ptr)
        # Local counters advance 32 per launch, global advances 8.
        # Compare the signed delta in their common 30-bit domain.
        target = (gen + fx.Int32(1)) << fx.Int32(3)  # 8 XCCs
        bbuf = ptr_buf_tensor(bar_glb_i64, fx.Int32)
        hbuf = ptr_buf_tensor(health_addr_i64, fx.Int32)
        cur = fx.Int32(
            buf_copy_load(bbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
        )
        done = ((cur - target) & fx.Int32(1 << 29)) == fx.Int32(0)
        timed_out = fx.Int32(0)
        t0 = fx.Int64(0)
        spin = fx.Int32(0)
        while (~done) & (timed_out == 0):
            if spin == fx.Int32(0):
                t0 = memrealtime()
            spin = spin + fx.Int32(1)
            rocdl.s_sleep(1)
            cur = fx.Int32(
                buf_copy_load(bbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
            )
            done = ((cur - target) & fx.Int32(1 << 29)) == fx.Int32(0)
            if (~done) & ((spin & fx.Int32(63)) == fx.Int32(0)):
                h = fx.Int32(
                    buf_copy_load(hbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
                )
                late = (memrealtime() - t0) > WAIT_TICKS
                timed_out = (h != 0).select(
                    fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0))
                )
        if timed_out == 1:
            buf_copy_store(
                hbuf, fx.Int32(0), fx.Int32(1), fx.Int32, cache_modifier=CPOL_DEV
            )
            comm_ops.waitcnt_stores()
        if const_expr(do_inv_l1):
            llvm.InlineAsmOp(
                None,
                [],
                "global_inv scope:SCOPE_SE\ns_wait_loadcnt 0",
                "",
                has_side_effects=True,
            )
    lds_barrier()
    return uniform(fx.ptr_load(lds_gen_ptr))


@traced
def grid_barrier(bar_addr_i64, health_addr_i64, tid, lds_gen_ptr):
    """Combined 256-CTA monotonic device-scope barrier."""
    gen = grid_barrier_arrive(bar_addr_i64, tid, lds_gen_ptr)
    grid_barrier_wait(bar_addr_i64, health_addr_i64, tid, gen)
    return gen


@traced
def bar_head_arrive_k1(
    tile_in,
    bar_head0_i64,
    bar_fa_i64,
    bar_fa_xcc0_i64,
    tid,
    lds_gen_ptr,
    arg_onrm,
):
    """Per-head in_proj arrival for k1_pre (NO global bar1, NO W_o contention!):
    - Tiles 0..191: each signals its head h = (tile_in % 48) // 2 (8 tiles/head: Q,K,V,G).
    - Tiles 192..194 (f_a, beta): 3rd arriving tile broadcasts tag_k1 to 8 4KB-strided per-XCC flags.
    """
    if tile_in < fx.Int32(195):
        comm_ops.waitcnt_stores()
        lds_barrier()
        if tid == 0:
            if tile_in < fx.Int32(192):
                h_prod = (tile_in % fx.Int32(48)) // fx.Int32(2)
                bh_i64 = bar_head0_i64 + fx.Int64(h_prod) * fx.Int64(4096)
                comm_ops.atomic_add_agent(bh_i64, fx.Int32(1))
            else:
                tag_k1 = fx.ptr_load(lds_gen_ptr)
                prev_fa = fx.Int32(comm_ops.atomic_add_agent(bar_fa_i64, fx.Int32(1)))
                if prev_fa == (tag_k1 * fx.Int32(3) - fx.Int32(1)):
                    # At each half-range boundary retire any inactive
                    # slots before releasing f_a. The preceding tag cannot
                    # be used again within the next half-range.
                    if (tag_k1 & fx.Int32(0x7FFFFFFF)) == fx.Int32(0):
                        _retire_onrm_tags(
                            arg_onrm,
                            fx.Int32(0),
                            fx.Int32(BLOCKS * MAXT // 2),
                            tag_k1 - fx.Int32(1),
                        )
                    for x_i in range_constexpr(8):
                        fb = ptr_buf_tensor(
                            bar_fa_xcc0_i64 + fx.Int64(x_i * 4096), fx.Int32
                        )
                        buf_copy_store(
                            fb, fx.Int32(0), tag_k1, fx.Int32, cache_modifier=CPOL_DEV
                        )
                    comm_ops.waitcnt_stores()


@traced
def bar_head_wait_k1(
    i_h,
    xcc_u,
    bar_head0_i64,
    bar_fa_xcc0_i64,
    health_addr_i64,
    tid,
    lds_gen_ptr,
):
    """Per-head kda_core wait for k1_pre: polls ONLY own head's 8 tiles + own XCC's f_a/beta flag,
    then executes global_inv scope:SCOPE_SE for 100% bit-exact L0/L1 coherence."""
    if tid == 0:
        tag_k1 = fx.ptr_load(lds_gen_ptr)
        target_h = tag_k1 * fx.Int32(8)
        bh_buf = ptr_buf_tensor(
            bar_head0_i64 + fx.Int64(i_h) * fx.Int64(4096), fx.Int32
        )
        fa_buf = ptr_buf_tensor(
            bar_fa_xcc0_i64 + fx.Int64(xcc_u) * fx.Int64(4096), fx.Int32
        )
        hbuf = ptr_buf_tensor(health_addr_i64, fx.Int32)
        cur_h = fx.Int32(
            buf_copy_load(bh_buf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
        )
        cur_fa = fx.Int32(
            buf_copy_load(fa_buf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
        )
        done = ((cur_h - target_h) >= fx.Int32(0)) & ((cur_fa - tag_k1) >= fx.Int32(0))
        timed_out = fx.Int32(0)
        t0 = fx.Int64(0)
        spin = fx.Int32(0)
        while (~done) & (timed_out == 0):
            if spin == fx.Int32(0):
                t0 = memrealtime()
            spin = spin + fx.Int32(1)
            rocdl.s_sleep(1)
            cur_h = fx.Int32(
                buf_copy_load(bh_buf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
            )
            cur_fa = fx.Int32(
                buf_copy_load(fa_buf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
            )
            done = ((cur_h - target_h) >= fx.Int32(0)) & (
                (cur_fa - tag_k1) >= fx.Int32(0)
            )
            if (~done) & ((spin & fx.Int32(63)) == fx.Int32(0)):
                h = fx.Int32(
                    buf_copy_load(hbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
                )
                late = (memrealtime() - t0) > WAIT_TICKS
                timed_out = (h != 0).select(
                    fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0))
                )
        if timed_out == 1:
            buf_copy_store(
                hbuf, fx.Int32(0), fx.Int32(1), fx.Int32, cache_modifier=CPOL_DEV
            )
            comm_ops.waitcnt_stores()
        llvm.InlineAsmOp(
            None,
            [],
            "global_inv scope:SCOPE_SE\ns_wait_loadcnt 0",
            "",
            has_side_effects=True,
        )
    lds_barrier()
    return uniform(fx.ptr_load(lds_gen_ptr))


@traced
def poll_onrm_sum(onrm_buf, base_pair_idx, nvch, expected_tag, health_addr_i64):
    """Poll `nvch` tagged (f32_bits, tag) pairs for one (seq, head, t) and return f32 sum."""
    hbuf = ptr_buf_tensor(health_addr_i64, fx.Int32)

    def load_all():
        vals, tags = [], []
        for q in range_constexpr(nvch):
            pair = buf_copy_load(
                onrm_buf,
                base_pair_idx + fx.Int32(q),
                fx.Int32,
                unit_elems=2,
                cache_modifier=CPOL_DEV,
            )
            vals.append(pair[0])
            tags.append(pair[1])
        return fx.Vector.from_elements(vals, fx.Int32), fx.Vector.from_elements(
            tags, fx.Int32
        )

    vs, ts = load_all()

    def any_stale(tag_vec):
        bad = tag_vec[0] != expected_tag
        for q in range_constexpr(1, nvch):
            bad = bad | (tag_vec[q] != expected_tag)
        return bad

    stale = any_stale(ts)
    timed_out = fx.Int32(0)
    t0 = fx.Int64(0)
    spin = fx.Int32(0)
    while stale & (timed_out == 0):
        if spin == fx.Int32(0):
            t0 = memrealtime()
        spin = spin + fx.Int32(1)
        rocdl.s_sleep(1)
        vs, ts = load_all()
        stale = any_stale(ts)
        if stale & ((spin & fx.Int32(63)) == fx.Int32(0)):
            h = fx.Int32(
                buf_copy_load(hbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
            )
            late = (memrealtime() - t0) > WAIT_TICKS
            timed_out = (h != 0).select(
                fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0))
            )
    if timed_out == 1:
        buf_copy_store(
            hbuf, fx.Int32(0), fx.Int32(2), fx.Int32, cache_modifier=CPOL_DEV
        )
        comm_ops.waitcnt_stores()
    acc = vs[0].bitcast(fx.Float32)
    for q in range_constexpr(1, nvch):
        acc = acc + vs[q].bitcast(fx.Float32)
    return acc


# ---------------------------------------------------------------------------
# Build configuration & bucket selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KdaPersistKey:
    m_bucket: int  # 16, 32, or 48
    nvch: int  # V-chunks per head: 8 (S=1), 4 (S=2), 2 (S=3..4), 1 (S>=5)
    single_tok: bool
    external_records: bool
    cache_updates: bool
    stage_mode: str = "full"  # "full" | "k1_pre" | "k2a_oproj"
    num_warps: int = 8  # 8 (256T) or 16 (512T, k1_pre M<=16 only)
    per_head_bar: bool = False  # k1_pre M<=16 only (see run_kda_persist)


def select_num_warps(
    m_bucket: int, nvch: int, stage_mode: str, single_tok: bool
) -> int:
    if _FORCE_NUM_WARPS is not None:
        return _FORCE_NUM_WARPS
    # Measured (cold-L2 ABBA vs polish_base): 16w wins for k1_pre M<=16 (-0.2..-0.7 us, bit-exact state).
    # k1_pre M=18..32: 16w is -0.1..-0.5 us but NOT bit-exact vs the 8w build (k_warp 2->4 in_proj split and
    # ROWS 8->4 kd reduction order) -> stays 8w. k1_pre M>=36: 16w loses +0.5..+1.0 us. full: neutral/negative.
    if stage_mode == "k1_pre" and m_bucket <= 16:
        return 16
    return 8


def _gemm_cfg_in(m_bucket: int, num_warps: int = 8):
    """Tuned 8-wave (256T) or 16-wave (512T) TDM+WMMA config for in_proj (N=12448, K=7168, 195 CTAs)."""
    if num_warps == 16:
        if m_bucket <= 16:
            return dict(
                tile_m=16, tile_n=64, tile_k=256, m_warp=1, n_warp=4, k_warp=4, nb=7
            )
        if m_bucket <= 32:
            return dict(
                tile_m=32, tile_n=64, tile_k=256, m_warp=1, n_warp=4, k_warp=4, nb=6
            )
        return dict(
            tile_m=48, tile_n=64, tile_k=256, m_warp=1, n_warp=4, k_warp=4, nb=5
        )
    if m_bucket <= 16:
        return dict(
            tile_m=16, tile_n=64, tile_k=256, m_warp=1, n_warp=2, k_warp=4, nb=7
        )
    if m_bucket <= 32:
        return dict(
            tile_m=32, tile_n=64, tile_k=256, m_warp=2, n_warp=2, k_warp=2, nb=6
        )
    return dict(tile_m=48, tile_n=64, tile_k=256, m_warp=1, n_warp=2, k_warp=4, nb=5)


def _gemm_cfg_out(m_bucket: int, num_warps: int = 8):
    """Tuned 8-wave (256T) or 16-wave (512T) TDM+WMMA config for o_proj (N=7168, K=3072, 224 CTAs)."""
    if num_warps == 16:
        if m_bucket <= 16:
            return dict(
                tile_m=16, tile_n=32, tile_k=512, m_warp=1, n_warp=2, k_warp=8, nb=5
            )
        if m_bucket <= 32:
            return dict(
                tile_m=32, tile_n=32, tile_k=256, m_warp=2, n_warp=2, k_warp=4, nb=7
            )
        return dict(
            tile_m=48, tile_n=32, tile_k=256, m_warp=1, n_warp=2, k_warp=8, nb=6
        )
    if m_bucket <= 16:
        return dict(
            tile_m=16, tile_n=32, tile_k=512, m_warp=1, n_warp=2, k_warp=4, nb=5
        )
    if m_bucket <= 32:
        return dict(
            tile_m=32, tile_n=32, tile_k=256, m_warp=2, n_warp=2, k_warp=2, nb=7
        )
    return dict(tile_m=48, tile_n=32, tile_k=256, m_warp=1, n_warp=2, k_warp=4, nb=6)


def select_m_bucket(M: int) -> int:
    if M <= 16:
        return 16
    if M <= 32:
        return 32
    if M <= 48:
        return 48
    raise ValueError(f"M={M} exceeds MAX_DECODE_TOKENS={MAX_DECODE_TOKENS}")


def select_nvch(num_seqs: int, single_tok: bool) -> int:
    if num_seqs == 1 and (not single_tok):
        return 8
    if num_seqs <= 2:
        return 4
    if num_seqs <= 4:
        return 2
    return 1


# ---------------------------------------------------------------------------
# Reusable GEMM TDM+WMMA stage emitter (with optional pre-barrier B preload!)
# ---------------------------------------------------------------------------


def _emit_tdm_gemm_stage(
    *,
    tile_id,
    tid,
    wave,
    lane,
    arg_y,
    arg_x,
    arg_w,
    i32_m,
    N: int,
    K: int,
    cfg: dict,
    big_a_mem,
    big_b_mem,
    red_ptr,
    store_cpol: int = CPOL_DEV,
    bar_wait_fn=None,
    publish_gen=None,
):
    """Emit one 8-wave TDM+WMMA BF16 GEMM stage: Y[M, N] = X[M, K] @ W[N, K]^T.

    When `bar_wait_fn` is provided (e.g. o_proj after bar2_arrive), B weight tiles
    0..prefetch_n-1 are pre-loaded into LDS BEFORE `bar_wait_fn()`, completely hiding
    grid-barrier + HBM latency behind kda_core completion!
    """
    tile_m = cfg["tile_m"]
    tile_n = cfg["tile_n"]
    tile_k = cfg["tile_k"]
    m_warp = cfg["m_warp"]
    n_warp = cfg["n_warp"]
    k_warp = cfg["k_warp"]
    num_warps = m_warp * n_warp * k_warp
    num_buffers = cfg["nb"]

    n_tiles = (N + tile_n - 1) // tile_n
    k_tiles = K // tile_k
    wmma_m_rep = (tile_m // m_warp) // WMMA_M
    wmma_n_rep = (tile_n // n_warp) // WMMA_N
    k_per_warp = tile_k // k_warp
    k_wmma_steps = k_per_warp // WMMA_K
    n_accs = wmma_m_rep * wmma_n_rep

    lds_a_stride = tile_k + LDS_PAD
    lds_a_elems = tile_m * lds_a_stride + LDS_PAD
    lds_b_stride = tile_k + LDS_PAD
    lds_b_elems = tile_n * lds_b_stride + LDS_PAD

    lane_kgrp = lane // 16
    lane16 = lane % 16
    wave_m = wave // (n_warp * k_warp)
    rem_w = wave % (n_warp * k_warp)
    wave_n = rem_w // k_warp
    wave_k = rem_w % k_warp
    warp_m_base = wave_m * (tile_m // m_warp)
    warp_n_base = wave_n * (tile_n // n_warp)
    warp_k_base = wave_k * k_per_warp

    gt_a = fx.Tensor(fx.make_view(arg_x, fx.make_layout((i32_m, K), (K, 1))))
    atom_a, coord_a = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(
            cache_modifier=2
        ),  # TH_LOAD_HT: pin A (X / core_out) in L2!
        gt_a,
        fx.make_layout((tile_m, tile_k), (lds_a_stride, 1)),
        (tile_m, tile_k),
        num_warps=num_warps,
    )
    blk_a = fx.zipped_divide(coord_a, (tile_m, tile_k))[None, (0, None)]

    gt_b = fx.Tensor(fx.make_view(arg_w, fx.make_layout((N, K), (K, 1))))
    atom_b, coord_b = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(
            cache_modifier=1
        ),  # TH_LOAD_NT: stream 178MB/44MB weights without evicting L2!
        gt_b,
        fx.make_layout((tile_n, tile_k), (lds_b_stride, 1)),
        (tile_n, tile_k),
        num_warps=num_warps,
    )
    blk_b = fx.zipped_divide(coord_b, (tile_n, tile_k))[None, (tile_id, None)]

    wmma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, fx.BFloat16, fx.Float32)
    )
    y_buf = ptr_buf_tensor(arg_y, fx.BFloat16, unit_elems=8)
    vec8_bf16 = T.vec(8, fx.BFloat16.ir_type)

    def issue_tdm_a(buf_idx, k_tile):
        a_box = fx.Tensor(
            fx.make_view(
                fx.add_offset(big_a_mem, fx.Uint64(buf_idx * lds_a_elems)),
                fx.make_layout(
                    ((tile_m, tile_k), 1), ((lds_a_stride, 1), tile_m * lds_a_stride)
                ),
            )
        )
        ts_a, tg_a = fx.rocdl.cdna5.tdm_partition(
            atom_a, wave, fx.make_layout(num_warps, 1), a_box, blk_a
        )

        def _one():
            fx.rocdl.sched_barrier(0)
            fx.copy(atom_a, tg_a[None, fx.Int32(k_tile)], ts_a[None, 0])
            llvm.InlineAsmOp(None, [], "v_nop", "~{vcc}", has_side_effects=True)
            fx.rocdl.sched_barrier(0)

        _guarded(_one)

    def issue_tdm_b(buf_idx, k_tile):
        b_box = fx.Tensor(
            fx.make_view(
                fx.add_offset(big_b_mem, fx.Uint64(buf_idx * lds_b_elems)),
                fx.make_layout(
                    ((tile_n, tile_k), 1), ((lds_b_stride, 1), tile_n * lds_b_stride)
                ),
            )
        )
        ts_b, tg_b = fx.rocdl.cdna5.tdm_partition(
            atom_b, wave, fx.make_layout(num_warps, 1), b_box, blk_b
        )

        def _one():
            fx.rocdl.sched_barrier(0)
            fx.copy(atom_b, tg_b[None, fx.Int32(k_tile)], ts_b[None, 0])
            llvm.InlineAsmOp(None, [], "v_nop", "~{vcc}", has_side_effects=True)
            fx.rocdl.sched_barrier(0)

        _guarded(_one)

    def issue_tdm(buf_idx, k_tile):
        issue_tdm_a(buf_idx, k_tile)
        issue_tdm_b(buf_idx, k_tile)

    def _rmem_vec(v, n, dtype):
        t = fx.make_rmem_tensor(n, dtype)
        t.store(v if isinstance(v, fx.Vector) else fx.Vector(v))
        return t

    def load_all(buf_idx):
        a_off_base = fx.Uint64(buf_idx * lds_a_elems)
        b_off_base = fx.Uint64(buf_idx * lds_b_elems)
        af, bf = [], []
        for ks in range_constexpr(k_wmma_steps):
            k_col = warp_k_base + ks * WMMA_K + lane_kgrp * 8
            for wm in range_constexpr(wmma_m_rep):
                row = warp_m_base + wm * WMMA_M + lane16
                off0 = a_off_base + fx.Uint64(row * lds_a_stride + k_col)
                h0 = fx.ptr_load(fx.add_offset(big_a_mem, off0), result_type=vec8_bf16)
                h1 = fx.ptr_load(
                    fx.add_offset(big_a_mem, off0 + 16), result_type=vec8_bf16
                )
                af.append(h0.shuffle(h1, list(range(16))))
            for wn in range_constexpr(wmma_n_rep):
                row = warp_n_base + wn * WMMA_N + lane16
                off0 = b_off_base + fx.Uint64(row * lds_b_stride + k_col)
                h0 = fx.ptr_load(fx.add_offset(big_b_mem, off0), result_type=vec8_bf16)
                h1 = fx.ptr_load(
                    fx.add_offset(big_b_mem, off0 + 16), result_type=vec8_bf16
                )
                bf.append(h0.shuffle(h1, list(range(16))))
        return af, bf

    def wmma_all(accs_in, af, bf):
        acc_ts = [_rmem_vec(a, 8, fx.Float32) for a in accs_in]
        a_ts = [_rmem_vec(f, 16, fx.BFloat16) for f in af]
        b_ts = [_rmem_vec(f, 16, fx.BFloat16) for f in bf]
        for ks in range_constexpr(k_wmma_steps):
            for wm in range_constexpr(wmma_m_rep):
                for wn in range_constexpr(wmma_n_rep):
                    idx = wm * wmma_n_rep + wn
                    fx.gemm(
                        wmma_atom,
                        acc_ts[idx],
                        b_ts[ks * wmma_n_rep + wn],
                        a_ts[ks * wmma_m_rep + wm],
                        acc_ts[idx],
                    )
        return [t.load() for t in acc_ts]

    def load_ks(buf_idx, ks: int):
        a_off_base = fx.Uint64(buf_idx * lds_a_elems)
        b_off_base = fx.Uint64(buf_idx * lds_b_elems)
        k_col = warp_k_base + ks * WMMA_K + lane_kgrp * 8
        af, bf = [], []
        for wm in range_constexpr(wmma_m_rep):
            row = warp_m_base + wm * WMMA_M + lane16
            off0 = a_off_base + fx.Uint64(row * lds_a_stride + k_col)
            h0 = fx.ptr_load(fx.add_offset(big_a_mem, off0), result_type=vec8_bf16)
            h1 = fx.ptr_load(fx.add_offset(big_a_mem, off0 + 16), result_type=vec8_bf16)
            af.append(h0.shuffle(h1, list(range(16))))
        for wn in range_constexpr(wmma_n_rep):
            row = warp_n_base + wn * WMMA_N + lane16
            off0 = b_off_base + fx.Uint64(row * lds_b_stride + k_col)
            h0 = fx.ptr_load(fx.add_offset(big_b_mem, off0), result_type=vec8_bf16)
            h1 = fx.ptr_load(fx.add_offset(big_b_mem, off0 + 16), result_type=vec8_bf16)
            bf.append(h0.shuffle(h1, list(range(16))))
        return af, bf

    def wmma_ks(accs_in, af, bf):
        acc_ts = [_rmem_vec(a, 8, fx.Float32) for a in accs_in]
        a_ts = [_rmem_vec(f, 16, fx.BFloat16) for f in af]
        b_ts = [_rmem_vec(f, 16, fx.BFloat16) for f in bf]
        for wm in range_constexpr(wmma_m_rep):
            for wn in range_constexpr(wmma_n_rep):
                idx = wm * wmma_n_rep + wn
                fx.gemm(wmma_atom, acc_ts[idx], b_ts[wn], a_ts[wm], acc_ts[idx])
        return [t.load() for t in acc_ts]

    def compute_tile(accs_in, buf_idx):
        """Zero-copy ks-pipelined tile compute: eliminates 40 v_dual_mov copies & halves VGPRs for M>=32!"""
        af, bf = load_ks(buf_idx, 0)
        cur = accs_in
        for ks in range_constexpr(k_wmma_steps):
            if const_expr(ks + 1 < k_wmma_steps):
                naf, nbf = load_ks(buf_idx, ks + 1)
                cur = wmma_ks(cur, af, bf)
                af, bf = naf, nbf
            else:
                cur = wmma_ks(cur, af, bf)
        return cur

    # Adaptive K-loop:
    # - Small/medium M (n_accs <= 2, M<=32): K-tile double-buffer hides 100% of LDS latency.
    # - Large M (n_accs > 2, M=48): zero-copy ks-pipeline kills 40 v_dual_mov copies + 3,034-cyc stall & drops 41 VGPRs!
    use_ks_pipe = (n_accs > 2) and (k_wmma_steps > 1)
    prefetch_n = min(num_buffers - 1, k_tiles)
    main_iters = k_tiles - prefetch_n
    p_pre = min(2, prefetch_n)
    vec4_f32_g = T.vec(4, fx.Float32.ir_type)

    @traced
    def _run_stage():
        if const_expr(publish_gen is not None):
            if tile_id < n_tiles:
                for i in range_constexpr(prefetch_n):
                    issue_tdm(fx.Uint32(i), fx.Int32(i))
            publish_gen()
        if const_expr(bar_wait_fn is not None):
            # Pre-issue B[0..1] (W_o) TDM loads BEFORE waiting on bar2 (compact rolled loop!).
            if tile_id < n_tiles:
                for i in range_constexpr(p_pre):
                    issue_tdm_b(fx.Uint32(i), fx.Int32(i))
            bar_wait_fn()

        if tile_id < n_tiles:
            acc_zero = fx.full(8, 0.0, fx.Float32)
            accs = [acc_zero] * n_accs
            if const_expr(bar_wait_fn is not None):
                for i in range_constexpr(p_pre):
                    issue_tdm_a(fx.Uint32(i), fx.Int32(i))
                for i in range_constexpr(p_pre, prefetch_n):
                    issue_tdm(fx.Uint32(i), fx.Int32(i))
                tdm_ops.tensor_wait(2 * prefetch_n - p_pre - 1)
            else:
                if const_expr(publish_gen is None):
                    for i in range_constexpr(prefetch_n):
                        issue_tdm(fx.Uint32(i), fx.Int32(i))
                tdm_ops.tensor_wait((prefetch_n - 1) * 2)
            lds_barrier()
            if const_expr(use_ks_pipe):
                if const_expr(main_iters > 0):
                    init_state = list(accs) + [fx.Uint32(prefetch_n), fx.Uint32(0)]
                    results = init_state
                    for step, state in range(0, main_iters, 1, init=init_state):
                        p_accs = list(state[:n_accs])
                        lidx, cidx = fx.Uint32(state[-2]), fx.Uint32(state[-1])
                        issue_tdm(lidx % num_buffers, fx.Int32(lidx))
                        p_accs = compute_tile(p_accs, cidx % num_buffers)
                        tdm_ops.tensor_wait((prefetch_n - 1) * 2)
                        lds_barrier()
                        results = yield list(p_accs) + [lidx + 1, cidx + 1]
                    accs = list(results[:n_accs])
                for j in range_constexpr(prefetch_n):
                    accs = compute_tile(accs, fx.Uint32((main_iters + j) % num_buffers))
                    if const_expr(j < prefetch_n - 1):
                        tdm_ops.tensor_wait((prefetch_n - 2 - j) * 2)
                        lds_barrier()
            else:
                cur_a, cur_b = load_all(fx.Uint32(0))
                n_af, n_bf = len(cur_a), len(cur_b)
                if const_expr(main_iters > 0):
                    init_state = (
                        list(accs)
                        + list(cur_a)
                        + list(cur_b)
                        + [fx.Uint32(prefetch_n), fx.Uint32(0)]
                    )
                    results = init_state
                    for step, state in range(0, main_iters, 1, init=init_state):
                        p_accs = list(state[:n_accs])
                        ca = list(state[n_accs : n_accs + n_af])
                        cb = list(state[n_accs + n_af : n_accs + n_af + n_bf])
                        lidx, cidx = fx.Uint32(state[-2]), fx.Uint32(state[-1])
                        issue_tdm(lidx % num_buffers, fx.Int32(lidx))
                        tdm_ops.tensor_wait((prefetch_n - 1) * 2)
                        lds_barrier()
                        na, nb = load_all((cidx + 1) % num_buffers)
                        p_accs = wmma_all(p_accs, ca, cb)
                        results = (
                            yield list(p_accs)
                            + list(na)
                            + list(nb)
                            + [
                                lidx + 1,
                                cidx + 1,
                            ]
                        )
                    accs = list(results[:n_accs])
                    cur_a = list(results[n_accs : n_accs + n_af])
                    cur_b = list(results[n_accs + n_af : n_accs + n_af + n_bf])
                for j in range_constexpr(prefetch_n):
                    if const_expr(j < prefetch_n - 1):
                        tdm_ops.tensor_wait((prefetch_n - 2 - j) * 2)
                        lds_barrier()
                        na, nb = load_all(fx.Uint32((main_iters + j + 1) % num_buffers))
                        accs = wmma_all(accs, cur_a, cur_b)
                        cur_a, cur_b = na, nb
                    else:
                        accs = wmma_all(accs, cur_a, cur_b)

            if const_expr(k_warp > 1):
                lds_barrier()
                for idx in range_constexpr(n_accs):
                    slot = (
                        ((wave_m * n_warp + wave_n) * k_warp + wave_k) * n_accs + idx
                    ) * (WAVE_SIZE * 8) + lane * 8
                    v = fx.Vector(accs[idx])
                    for e in range_constexpr(8):
                        fx.ptr_store(v[e], red_ptr + (slot + e))
                lds_barrier()

            # Parallel wave_k epilogue + ds_load_b128 (vec4_f32): distributes n_accs tiles across k_warp!
            for wm in range_constexpr(wmma_m_rep):
                row = warp_m_base + wm * WMMA_M + lane16
                for wn in range_constexpr(wmma_n_rep):
                    idx = wm * wmma_n_rep + wn
                    if wave_k == fx.Int32(idx % k_warp):
                        col_global = (
                            tile_id * tile_n + warp_n_base + wn * WMMA_N + lane_kgrp * 8
                        )
                        if const_expr(k_warp > 1):
                            base_mn = (wave_m * n_warp + wave_n) * k_warp
                            s_lo = fx.ptr_load(
                                red_ptr
                                + ((base_mn + 0) * n_accs + idx) * (WAVE_SIZE * 8)
                                + lane * 8,
                                result_type=vec4_f32_g,
                            )
                            s_hi = fx.ptr_load(
                                red_ptr
                                + ((base_mn + 0) * n_accs + idx) * (WAVE_SIZE * 8)
                                + lane * 8
                                + 4,
                                result_type=vec4_f32_g,
                            )
                            s_e = [
                                s_lo[0],
                                s_lo[1],
                                s_lo[2],
                                s_lo[3],
                                s_hi[0],
                                s_hi[1],
                                s_hi[2],
                                s_hi[3],
                            ]
                            for kw in range_constexpr(1, k_warp):
                                off_kw = ((base_mn + kw) * n_accs + idx) * (
                                    WAVE_SIZE * 8
                                ) + lane * 8
                                k_lo = fx.ptr_load(
                                    red_ptr + off_kw, result_type=vec4_f32_g
                                )
                                k_hi = fx.ptr_load(
                                    red_ptr + (off_kw + 4), result_type=vec4_f32_g
                                )
                                s_e = [
                                    s_e[0] + k_lo[0],
                                    s_e[1] + k_lo[1],
                                    s_e[2] + k_lo[2],
                                    s_e[3] + k_lo[3],
                                    s_e[4] + k_hi[0],
                                    s_e[5] + k_hi[1],
                                    s_e[6] + k_hi[2],
                                    s_e[7] + k_hi[3],
                                ]
                            acc_v = fx.Vector.from_elements(s_e, fx.Float32)
                        else:
                            acc_v = fx.Vector(accs[idx])
                        if (row < i32_m) & (col_global < N):
                            hv = acc_v.to(fx.BFloat16)
                            buf_copy_store(
                                y_buf,
                                fx.Int32(row * N + col_global) // 8,
                                hv,
                                fx.BFloat16,
                                unit_elems=8,
                                cache_modifier=store_cpol,
                            )

    _run_stage()


# ---------------------------------------------------------------------------
# Reusable V-chunked KDA core stage (PARALLEL WAVE-ROLE PROLOGUE + ZERO-STALL!)
# ---------------------------------------------------------------------------


def _emit_kda_core_stage(
    *,
    bid,
    tid,
    wave,
    lane,
    key: KdaPersistKey,
    klds,
    plds,
    arg_proj,
    arg_w_fb,
    arg_a_log,
    arg_dt_bias,
    arg_conv_w,
    arg_conv_state,
    arg_rstate,
    arg_state_idx,
    arg_cu_seqlens,
    arg_num_acc,
    arg_norm_w,
    arg_core_out,
    arg_replay_rec,
    arg_rec_rows,
    arg_onrm,
    arg_health,
    i32_num_seqs,
    i32_num_slots,
    i32_num_state_slots,
    i32_num_tokens,
    i32_num_rec_rows,
    i32_rec_toks,
    i32_stride_idx_seq,
    i32_stride_state_slot,
    i32_stride_cs_slot,
    i32_stride_cs_dim,
    i32_stride_cs_pos,
    i32_stride_rec_row,
    i32_stride_rec_head,
    i32_stride_rec_tok,
    f32_lower_bound,
    f32_norm_eps,
    tag_i32,
    metadata=None,
    bar1_wait_fn=None,
    per_head_wait_fn=None,
    bar2_arrive_fn=None,
    defer_phase_c: bool = False,
):
    """Emit XCC-local TDM + decoupled-rstate + 2-RT Phase A + 8/16-wave parallel KDA core:
    - Phase A (BEFORE bar1_wait): 2-RT preload:
      RT1 (zero metadata deps): TDM w_fb (FIFO#0) + conv_w/dtb/nw/alog + cu/acc/raw0/rec_row/s_slots/rslot.
      RT2: TDM rstate (FIFO#1, decoupled!) + parallel conv_state || replay_rec (zero serialization!).
    - Phase B (AFTER bar1_wait / per_head_wait): tensor_wait(1) waits ONLY for w_fb while rstate streams
      through parallel f_b || Q/K/V conv1d + Q/K L2-norm, then tensor_wait(0) -> ROWS=1/2/4/8/16 recurrence!
    - bar2_arrive -> Phase C (w0..6 replay_rec || w8..15 conv_state in 16w) overlapped with o_proj W_o TDM!
    """
    NVCH = key.nvch
    NWARPS = key.num_warps
    short_spec = metadata is not None
    VCH = HD // NVCH
    REC_ROWS = VCH // _REC_WAVES
    WIDE_XOR = _use_wide_xor(key)
    ROWS = VCH // NWARPS  # 1..16 depending on (NVCH, NWARPS)
    SINGLE_TOK = key.single_tok
    CACHE_UPD = (not SINGLE_TOK) and key.cache_updates
    EXT_REC = CACHE_UPD and key.external_records
    T_LIMIT = 1 if SINGLE_TOK else MAXT
    WFB_STRIDE = HD + LDS_PAD  # 136 BF16 = 272 B
    CONV_SAVE_STRIDE = 256 + VCH

    xcc = uniform(bid & fx.Int32(7))
    # Reverse slot order vs in_proj (in_proj uses slot 0..24; kda_core starts at 31..0)
    # so the 61 idle in_proj CTAs fire their w_fb + rstate TDM loads immediately at t=0.2us!
    slot = uniform(fx.Int32(31) - (bid >> fx.Int32(3)))
    tasks_per_xcc = uniform(i32_num_seqs * fx.Int32(3 * NVCH))

    lane_h = lane // 16
    lane_r = lane % 16
    k0 = lane * 4
    v_wave_local = wave * fx.Int32(ROWS)
    vec8_bf16 = T.vec(8, fx.BFloat16.ir_type)
    vec4_f32 = T.vec(4, fx.Float32.ir_type)

    proj_bf16_1 = ptr_buf_tensor(arg_proj, fx.BFloat16, unit_elems=1)
    proj_bf16_8 = ptr_buf_tensor(arg_proj, fx.BFloat16, unit_elems=8)
    dtb_buf = ptr_buf_tensor(arg_dt_bias, fx.Float32)
    convw_buf = ptr_buf_tensor(arg_conv_w, fx.Float32)
    idx_buf = ptr_buf_tensor(arg_state_idx, fx.Int32)
    cu_buf = ptr_buf_tensor(arg_cu_seqlens, fx.Int32)
    acc_buf = ptr_buf_tensor(arg_num_acc, fx.Int32)
    nw_buf = ptr_buf_tensor(arg_norm_w, fx.BFloat16, unit_elems=1)
    core_bf16_1 = ptr_buf_tensor(arg_core_out, fx.BFloat16, unit_elems=1)
    core_bf16_8 = ptr_buf_tensor(arg_core_out, fx.BFloat16, unit_elems=8)
    rec_rows_buf = ptr_buf_tensor(arg_rec_rows, fx.Int32)
    onrm_buf = ptr_buf_tensor(arg_onrm, fx.Int32, unit_elems=2)
    health_i64 = fx.Int64(fx.ptrtoint(arg_health))
    conv_st_base = fx.Int64(fx.ptrtoint(arg_conv_state))
    rstate_base = fx.Int64(fx.ptrtoint(arg_rstate))
    rec_base = fx.Int64(fx.ptrtoint(arg_replay_rec))

    gt_wfb = fx.Tensor(fx.make_view(arg_w_fb, fx.make_layout((PROJ, HD), (HD, 1))))
    atom_wfb, coord_wfb = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(
            cache_modifier=2
        ),  # TH_LOAD_HT: w_fb reused across S*NVCH CTAs!
        gt_wfb,
        fx.make_layout((HD, HD), (WFB_STRIDE, 1)),
        (HD, HD),
        num_warps=NWARPS,
    )

    wmma_atom = fx.make_mma_atom(
        fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, fx.BFloat16, fx.Float32)
    )

    def _rmem_vec(v, n, dtype):
        t = fx.make_rmem_tensor(n, dtype)
        t.store(v if isinstance(v, fx.Vector) else fx.Vector(v))
        return t

    def _rstate_slot_buf4(slot_sgpr):
        s_u = uniform(slot_sgpr)
        addr = rstate_base + fx.Int64(s_u) * fx.Int64(i32_stride_state_slot) * 4
        return ptr_buf_tensor(addr, fx.Float32, unit_elems=4)

    def _conv_slot_buf1(slot_sgpr):
        s_u = uniform(slot_sgpr)
        addr = conv_st_base + fx.Int64(s_u) * fx.Int64(i32_stride_cs_slot) * 2
        return ptr_buf_tensor(addr, fx.BFloat16, unit_elems=1)

    def _conv_slot_buf2(slot_sgpr):
        s_u = uniform(slot_sgpr)
        addr = conv_st_base + fx.Int64(s_u) * fx.Int64(i32_stride_cs_slot) * 2
        return ptr_buf_tensor(addr, fx.BFloat16, unit_elems=2)

    def _store_v4_lds(ptr_base, v4):
        for e in range_constexpr(4):
            fx.ptr_store(v4[e], ptr_base + fx.Int32(e))

    def _store_rstate_rows(st_buf4, st_head_base, rows_list):
        """Zero-s_wait_xcnt streaming FP32 state store (TH_STORE_NT avoids evicting L2!)."""
        r_base4_lo = (st_head_base + k0) // 4
        for r in range_constexpr(ROWS):
            buf_copy_store(
                st_buf4,
                r_base4_lo + fx.Int32(r * (HD // 4)),
                rows_list[r],
                fx.Float32,
                unit_elems=4,
                cache_modifier=CPOL_NT,
            )

    def _issue_tdm_wfb(i_h_u):
        blk_wfb = fx.zipped_divide(coord_wfb, (HD, HD))[None, (i_h_u, None)]
        wfb_box = fx.Tensor(
            fx.make_view(
                klds.s_wfb.ptr,
                fx.make_layout(((HD, HD), 1), ((WFB_STRIDE, 1), HD * WFB_STRIDE)),
            )
        )
        ts_wfb, tg_wfb = fx.rocdl.cdna5.tdm_partition(
            atom_wfb, wave, fx.make_layout(NWARPS, 1), wfb_box, blk_wfb
        )

        def _one():
            fx.rocdl.sched_barrier(0)
            fx.copy(atom_wfb, tg_wfb[None, fx.Int32(0)], ts_wfb[None, 0])
            llvm.InlineAsmOp(None, [], "v_nop", "~{vcc}", has_side_effects=True)
            fx.rocdl.sched_barrier(0)

        _guarded(_one)

    def _issue_tdm_rstate(slot_in_u, i_h_u, v0_u):
        rs_off = fx.Int64(slot_in_u) * fx.Int64(i32_stride_state_slot) + fx.Int64(
            (i_h_u * fx.Int32(HD) + v0_u) * fx.Int32(HD)
        )
        rs_ptr = fx.add_offset(arg_rstate, fx.Uint64(rs_off))
        gt_rs = fx.Tensor(fx.make_view(rs_ptr, fx.make_layout((VCH, HD), (HD, 1))))
        atom_rs, coord_rs = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorLoad(
                cache_modifier=1
            ),  # TH_LOAD_NT: stream FP32 state without evicting L2!
            gt_rs,
            fx.make_layout((VCH, HD), (HD, 1)),
            (VCH, HD),
            num_warps=NWARPS,
        )
        blk_rs = fx.zipped_divide(coord_rs, (VCH, HD))[None, (fx.Int32(0), None)]
        rs_box = fx.Tensor(
            fx.make_view(
                klds.s_rstate.ptr,
                fx.make_layout(((VCH, HD), 1), ((HD, 1), VCH * HD)),
            )
        )
        ts_rs, tg_rs = fx.rocdl.cdna5.tdm_partition(
            atom_rs, wave, fx.make_layout(NWARPS, 1), rs_box, blk_rs
        )

        def _one():
            fx.rocdl.sched_barrier(0)
            fx.copy(atom_rs, tg_rs[None, fx.Int32(0)], ts_rs[None, 0])
            llvm.InlineAsmOp(None, [], "v_nop", "~{vcc}", has_side_effects=True)
            fx.rocdl.sched_barrier(0)

        _guarded(_one)

    @traced
    def _do_replay_rec_wave(i_h, v0, rec_row_u, raw_rs_v):
        rw = uniform(wave - fx.Int32(1))
        k4_off = k0 // 4
        rl_cl = fx.min(lane, fx.Int32(VCH // 4 - 1))
        if const_expr(EXT_REC):
            rp_addr = (
                rec_base
                + (
                    fx.Int64(rec_row_u) * fx.Int64(i32_stride_rec_row)
                    + fx.Int64(i_h) * fx.Int64(i32_stride_rec_head)
                    + fx.Int64(rw) * fx.Int64(i32_stride_rec_tok)
                )
                * 4
            )
            rp_b4 = ptr_buf_tensor(rp_addr, fx.Float32, unit_elems=4)
            re4_off = (fx.Int32(2 * HD) + v0) // 4 + rl_cl
            ra_v = buf_copy_load(rp_b4, k4_off, fx.Float32, unit_elems=4)
            rk_v = buf_copy_load(
                rp_b4, k4_off + fx.Int32(HD // 4), fx.Float32, unit_elems=4
            )
            re_v = buf_copy_load(rp_b4, re4_off, fx.Float32, unit_elems=4)
            _store_v4_lds(klds.s_ra.ptr + (rw * fx.Int32(HD) + k0), ra_v)
            _store_v4_lds(klds.s_rk.ptr + (rw * fx.Int32(HD) + k0), rk_v)
            if lane < fx.Int32(VCH // 4):
                _store_v4_lds(
                    klds.s_re.ptr + (rw * fx.Int32(VCH) + lane * fx.Int32(4)),
                    re_v,
                )
        else:
            raw_rs = uniform(raw_rs_v)
            rslot = uniform(
                (
                    ((rw + fx.Int32(1)) < i32_num_slots)
                    & (raw_rs > 0)
                    & (raw_rs < i32_num_state_slots)
                ).select(raw_rs, fx.Int32(0))
            )
            if rslot > 0:
                isr_buf4 = _rstate_slot_buf4(rslot)
                rh_off4 = (i_h * fx.Int32(HD * HD)) // 4
                isr_k4_off = rh_off4 + k4_off
                isr_ra = buf_copy_load(isr_buf4, isr_k4_off, fx.Float32, unit_elems=4)
                isr_rk = buf_copy_load(
                    isr_buf4,
                    isr_k4_off + fx.Int32(HD // 4),
                    fx.Float32,
                    unit_elems=4,
                )
                isr_re = buf_copy_load(
                    isr_buf4,
                    rh_off4 + (fx.Int32(2 * HD) + v0) // 4 + rl_cl,
                    fx.Float32,
                    unit_elems=4,
                )
                _store_v4_lds(klds.s_ra.ptr + (rw * fx.Int32(HD) + k0), isr_ra)
                _store_v4_lds(klds.s_rk.ptr + (rw * fx.Int32(HD) + k0), isr_rk)
                if lane < fx.Int32(VCH // 4):
                    _store_v4_lds(
                        klds.s_re.ptr + (rw * fx.Int32(VCH) + lane * fx.Int32(4)),
                        isr_re,
                    )
            else:
                for e in range_constexpr(4):
                    fx.ptr_store(
                        fx.Float32(1.0),
                        klds.s_ra.ptr + (rw * fx.Int32(HD) + k0 + fx.Int32(e)),
                    )
                    fx.ptr_store(
                        fx.Float32(0.0),
                        klds.s_rk.ptr + (rw * fx.Int32(HD) + k0 + fx.Int32(e)),
                    )
                if lane < fx.Int32(VCH // 4):
                    for e in range_constexpr(4):
                        fx.ptr_store(
                            fx.Float32(0.0),
                            klds.s_re.ptr
                            + (rw * fx.Int32(VCH) + lane * fx.Int32(4) + fx.Int32(e)),
                        )

    @traced
    def _phase_a_preload(task_i32):
        """Zero-stall Phase A (BEFORE bar1_wait / per_head_wait):
        - 16w: 2-RT preload with instant TDM w_fb + v_readlane_b32 + non-overlapping w1..7 replay || w8..15 conv_state.
        - 8w: scalar SMEM metadata -> immediate TDM(w_fb, rstate) -> conv_w/h -> w1..7 replay (zero VMEM wait before TDM!)."""
        task = uniform(task_i32)
        i_n = uniform(task // fx.Int32(HV * NVCH))
        rem = uniform(task % fx.Int32(HV * NVCH))
        i_h = uniform(rem // fx.Int32(NVCH))
        ch = uniform(rem % fx.Int32(NVCH))
        v0 = uniform(ch * fx.Int32(VCH))
        h_off = uniform(i_h * fx.Int32(HD))
        idx_base = uniform(i_n * i32_stride_idx_seq)

        if const_expr(NWARPS == 8):
            if const_expr(SINGLE_TOK):
                raw0 = uniform(buf_copy_load(idx_buf, idx_base, fx.Int32))
                slot0 = uniform(
                    ((raw0 > 0) & (raw0 < i32_num_state_slots)).select(
                        raw0, fx.Int32(0)
                    )
                )
                if tid == 0:
                    fx.ptr_store(slot0, plds.s_slots.ptr + fx.Int32(0))
                bos = i_n
                n_tok = uniform((bos < i32_num_tokens).select(fx.Int32(1), fx.Int32(0)))
                seed = fx.Int32(0)
                slot_seed = slot0
            else:
                cu0 = uniform(buf_copy_load(cu_buf, i_n, fx.Int32))
                cu1 = uniform(buf_copy_load(cu_buf, i_n + fx.Int32(1), fx.Int32))
                raw_acc = uniform(buf_copy_load(acc_buf, i_n, fx.Int32))
                raw0 = uniform(buf_copy_load(idx_buf, idx_base, fx.Int32))
                slot0 = uniform(
                    ((raw0 > 0) & (raw0 < i32_num_state_slots)).select(
                        raw0, fx.Int32(0)
                    )
                )
                bos = cu0
                n_tok_raw = fx.min(
                    fx.min(cu1 - cu0, i32_num_slots), i32_num_tokens - bos
                )
                n_tok = uniform(
                    ((bos >= 0) & (bos < i32_num_tokens)).select(
                        fx.max(n_tok_raw, fx.Int32(0)), fx.Int32(0)
                    )
                )
                seed = uniform(
                    fx.min(
                        fx.max(raw_acc - fx.Int32(1), fx.Int32(0)),
                        i32_num_slots - fx.Int32(1),
                    )
                )
                raw_sd = uniform(buf_copy_load(idx_buf, idx_base + seed, fx.Int32))
                slot_seed = uniform(
                    ((raw_sd > 0) & (raw_sd < i32_num_state_slots)).select(
                        raw_sd, fx.Int32(0)
                    )
                )
                if tid < fx.Int32(MAXT):
                    s_valid = tid < i32_num_slots
                    raw_s = fx.Int32(
                        buf_copy_load(
                            idx_buf,
                            idx_base + s_valid.select(tid, fx.Int32(0)),
                            fx.Int32,
                        )
                    )
                    clamped = (
                        s_valid & (raw_s > 0) & (raw_s < i32_num_state_slots)
                    ).select(raw_s, fx.Int32(0))
                    fx.ptr_store(clamped, plds.s_slots.ptr + tid)

            valid_i = ((slot0 > 0) & (slot_seed > 0) & (n_tok > 0)).select(
                fx.Int32(1), fx.Int32(0)
            )
            rec_row_u = fx.Int32(0)
            if const_expr(EXT_REC):
                if valid_i != 0:
                    raw_rr = uniform(buf_copy_load(rec_rows_buf, i_n, fx.Int32))
                    rec_row_u = uniform(
                        fx.min(
                            fx.max(raw_rr, fx.Int32(0)),
                            i32_num_rec_rows - fx.Int32(1),
                        )
                    )

            if tid == 0:
                fx.ptr_store(valid_i, plds.s_meta.ptr + fx.Int32(0))
                fx.ptr_store(i_n, plds.s_meta.ptr + fx.Int32(1))
                fx.ptr_store(i_h, plds.s_meta.ptr + fx.Int32(2))
                fx.ptr_store(ch, plds.s_meta.ptr + fx.Int32(3))
                fx.ptr_store(v0, plds.s_meta.ptr + fx.Int32(4))
                fx.ptr_store(h_off, plds.s_meta.ptr + fx.Int32(5))
                fx.ptr_store(bos, plds.s_meta.ptr + fx.Int32(6))
                fx.ptr_store(n_tok, plds.s_meta.ptr + fx.Int32(7))
                fx.ptr_store(seed, plds.s_meta.ptr + fx.Int32(8))
                fx.ptr_store(slot0, plds.s_meta.ptr + fx.Int32(9))
                fx.ptr_store(slot_seed, plds.s_meta.ptr + fx.Int32(10))
                fx.ptr_store(rec_row_u, plds.s_meta.ptr + fx.Int32(11))

            if valid_i != 0:
                _issue_tdm_wfb(i_h)
                slot_in = slot0 if const_expr(CACHE_UPD) else slot_seed
                _issue_tdm_rstate(slot_in, i_h, v0)

                convw_buf4 = ptr_buf_tensor(arg_conv_w, fx.Float32, unit_elems=4)
                dtb_buf4 = ptr_buf_tensor(arg_dt_bias, fx.Float32, unit_elems=4)
                cs_buf_a = _conv_slot_buf1(slot0)
                if wave < fx.Int32(4):
                    c_id = tid  # 0..127
                    if tid == 0:
                        alog_s = fx.ptr_load(fx.add_offset(arg_a_log, fx.Uint64(i_h)))
                        fx.ptr_store(alog_s, klds.s_alog.ptr + fx.Int32(0))
                    t_q = uniform(wave)
                    col_q = h_off + c_id
                    kv_cl = fx.min(k0, fx.Int32(VCH - 4))
                    wq_v4 = buf_copy_load(
                        convw_buf4,
                        (t_q * fx.Int32(PROJ) + h_off + k0) // 4,
                        fx.Float32,
                        unit_elems=4,
                    )
                    wk_v4 = buf_copy_load(
                        convw_buf4,
                        (fx.Int32(CONV_W * PROJ) + t_q * fx.Int32(PROJ) + h_off + k0)
                        // 4,
                        fx.Float32,
                        unit_elems=4,
                    )
                    wv_v4 = buf_copy_load(
                        convw_buf4,
                        (
                            fx.Int32(2 * CONV_W * PROJ)
                            + t_q * fx.Int32(PROJ)
                            + h_off
                            + v0
                            + kv_cl
                        )
                        // 4,
                        fx.Float32,
                        unit_elems=4,
                    )
                    cs_q0 = col_q * i32_stride_cs_dim + seed * i32_stride_cs_pos
                    hq_l = [
                        buf_copy_load(
                            cs_buf_a,
                            cs_q0 + fx.Int32(q) * i32_stride_cs_pos,
                            fx.BFloat16,
                            unit_elems=1,
                        )
                        for q in range_constexpr(3)
                    ]
                    _store_v4_lds(klds.s_conv_w.ptr + (t_q * fx.Int32(HD) + k0), wq_v4)
                    _store_v4_lds(
                        klds.s_conv_w.ptr
                        + ((fx.Int32(CONV_W) + t_q) * fx.Int32(HD) + k0),
                        wk_v4,
                    )
                    if k0 < fx.Int32(VCH):
                        _store_v4_lds(
                            klds.s_conv_w.ptr
                            + ((fx.Int32(2 * CONV_W) + t_q) * fx.Int32(HD) + k0),
                            wv_v4,
                        )
                    for q in range_constexpr(3):
                        fx.ptr_store(
                            hq_l[q], klds.s_conv_h.ptr + (fx.Int32(q * HD) + c_id)
                        )
                else:
                    t4 = tid - fx.Int32(128)  # 0..127
                    col_k = h_off + t4
                    c_vl = fx.min(t4, fx.Int32(VCH - 1))
                    col_v = h_off + v0 + c_vl
                    cs_k0 = (
                        fx.Int32(PROJ) + col_k
                    ) * i32_stride_cs_dim + seed * i32_stride_cs_pos
                    cs_v0 = (
                        fx.Int32(2 * PROJ) + col_v
                    ) * i32_stride_cs_dim + seed * i32_stride_cs_pos
                    hk_l = [
                        buf_copy_load(
                            cs_buf_a,
                            cs_k0 + fx.Int32(q) * i32_stride_cs_pos,
                            fx.BFloat16,
                            unit_elems=1,
                        )
                        for q in range_constexpr(3)
                    ]
                    hv_l = [
                        buf_copy_load(
                            cs_buf_a,
                            cs_v0 + fx.Int32(q) * i32_stride_cs_pos,
                            fx.BFloat16,
                            unit_elems=1,
                        )
                        for q in range_constexpr(3)
                    ]
                    nw_v = fx.Float32(
                        buf_copy_load(nw_buf, v0 + c_vl, fx.BFloat16, unit_elems=1)
                    )
                    if wave == fx.Int32(4):
                        dtb_v4 = buf_copy_load(
                            dtb_buf4, (h_off + k0) // 4, fx.Float32, unit_elems=4
                        )
                        _store_v4_lds(klds.s_dtb.ptr + k0, dtb_v4)
                    for q in range_constexpr(3):
                        fx.ptr_store(
                            hk_l[q], klds.s_conv_h.ptr + (fx.Int32((3 + q) * HD) + t4)
                        )
                        fx.ptr_store(
                            hv_l[q], klds.s_conv_h.ptr + (fx.Int32((6 + q) * HD) + t4)
                        )
                    if t4 < fx.Int32(VCH):
                        fx.ptr_store(nw_v, klds.s_nw.ptr + t4)

                if const_expr(CACHE_UPD):
                    if (
                        (seed > 0)
                        & (wave >= fx.Int32(1))
                        & ((wave - fx.Int32(1)) < seed)
                    ):
                        rw = uniform(wave - fx.Int32(1))
                        raw_rs_8 = (
                            fx.Int32(0)
                            if const_expr(EXT_REC)
                            else uniform(
                                buf_copy_load(
                                    idx_buf, idx_base + rw + fx.Int32(1), fx.Int32
                                )
                            )
                        )
                        _do_replay_rec_wave(i_h, v0, rec_row_u, raw_rs_8)
        else:
            # ---- 16w RT1: Issue TDM w_fb + ALL static weight & metadata loads IMMEDIATELY in parallel! ----
            _issue_tdm_wfb(i_h)

            convw_buf4 = ptr_buf_tensor(arg_conv_w, fx.Float32, unit_elems=4)
            dtb_buf4 = ptr_buf_tensor(arg_dt_bias, fx.Float32, unit_elems=4)

            raw0_v = fx.Int32(0)
            slot_raw_lane = fx.Int32(0)
            cu0_v = fx.Int32(0)
            cu1_v = fx.Int32(0)
            raw_acc_v = fx.Int32(0)
            raw_rr_v = fx.Int32(0)
            if const_expr(SINGLE_TOK):
                raw0_v = buf_copy_load(idx_buf, idx_base, fx.Int32)
            else:
                if const_expr(short_spec):
                    cu0_v, cu1_v, raw_acc_v, slot_raw_lane = metadata
                else:
                    slot_lane_ok = (lane < fx.Int32(MAXT)) & (lane < i32_num_slots)
                    slot_raw_lane = fx.Int32(
                        buf_copy_load(
                            idx_buf,
                            idx_base + slot_lane_ok.select(lane, fx.Int32(0)),
                            fx.Int32,
                        )
                    )
                    cu0_v = buf_copy_load(cu_buf, i_n, fx.Int32)
                    cu1_v = buf_copy_load(cu_buf, i_n + fx.Int32(1), fx.Int32)
                    raw_acc_v = buf_copy_load(acc_buf, i_n, fx.Int32)
                if const_expr(EXT_REC):
                    raw_rr_v = buf_copy_load(rec_rows_buf, i_n, fx.Int32)

            if wave < fx.Int32(4):
                t_q = uniform(wave)
                kv_cl = fx.min(k0, fx.Int32(VCH - 4))
                wq_v4 = buf_copy_load(
                    convw_buf4,
                    (t_q * fx.Int32(PROJ) + h_off + k0) // 4,
                    fx.Float32,
                    unit_elems=4,
                )
                wk_v4 = buf_copy_load(
                    convw_buf4,
                    (fx.Int32(CONV_W * PROJ) + t_q * fx.Int32(PROJ) + h_off + k0) // 4,
                    fx.Float32,
                    unit_elems=4,
                )
                wv_v4 = buf_copy_load(
                    convw_buf4,
                    (
                        fx.Int32(2 * CONV_W * PROJ)
                        + t_q * fx.Int32(PROJ)
                        + h_off
                        + v0
                        + kv_cl
                    )
                    // 4,
                    fx.Float32,
                    unit_elems=4,
                )
                if tid == 0:
                    alog_s = fx.ptr_load(fx.add_offset(arg_a_log, fx.Uint64(i_h)))
                    fx.ptr_store(alog_s, klds.s_alog.ptr + fx.Int32(0))
                _store_v4_lds(klds.s_conv_w.ptr + (t_q * fx.Int32(HD) + k0), wq_v4)
                _store_v4_lds(
                    klds.s_conv_w.ptr + ((fx.Int32(CONV_W) + t_q) * fx.Int32(HD) + k0),
                    wk_v4,
                )
                if k0 < fx.Int32(VCH):
                    _store_v4_lds(
                        klds.s_conv_w.ptr
                        + ((fx.Int32(2 * CONV_W) + t_q) * fx.Int32(HD) + k0),
                        wv_v4,
                    )
            elif wave < fx.Int32(8):
                t4 = tid - fx.Int32(128)  # 0..127
                c_vl = fx.min(t4, fx.Int32(VCH - 1))
                nw_v = fx.Float32(
                    buf_copy_load(nw_buf, v0 + c_vl, fx.BFloat16, unit_elems=1)
                )
                if wave == fx.Int32(4):
                    dtb_v4 = buf_copy_load(
                        dtb_buf4, (h_off + k0) // 4, fx.Float32, unit_elems=4
                    )
                    _store_v4_lds(klds.s_dtb.ptr + k0, dtb_v4)
                if t4 < fx.Int32(VCH):
                    fx.ptr_store(nw_v, klds.s_nw.ptr + t4)

            raw_rs_v = fx.Int32(0)
            if const_expr(SINGLE_TOK):
                raw0 = uniform(raw0_v)
                slot0 = uniform(
                    ((raw0 > 0) & (raw0 < i32_num_state_slots)).select(
                        raw0, fx.Int32(0)
                    )
                )
                if tid == 0:
                    fx.ptr_store(slot0, plds.s_slots.ptr + fx.Int32(0))
                bos = i_n
                n_tok = uniform((bos < i32_num_tokens).select(fx.Int32(1), fx.Int32(0)))
                seed = fx.Int32(0)
                slot_seed = slot0
            else:
                raw0 = fx.Int32(
                    rocdl.readlane(
                        T.i32, as_ir_value(slot_raw_lane), as_ir_value(fx.Int32(0))
                    )
                )
                slot0 = uniform(
                    ((raw0 > 0) & (raw0 < i32_num_state_slots)).select(
                        raw0, fx.Int32(0)
                    )
                )
                cu0 = uniform(cu0_v)
                cu1 = uniform(cu1_v)
                raw_acc = uniform(raw_acc_v)
                bos = cu0
                n_tok_raw = fx.min(
                    fx.min(cu1 - cu0, i32_num_slots), i32_num_tokens - bos
                )
                n_tok = uniform(
                    ((bos >= 0) & (bos < i32_num_tokens)).select(
                        fx.max(n_tok_raw, fx.Int32(0)), fx.Int32(0)
                    )
                )
                seed = uniform(
                    fx.min(
                        fx.max(raw_acc - fx.Int32(1), fx.Int32(0)),
                        i32_num_slots - fx.Int32(1),
                    )
                )
                raw_sd = fx.Int32(
                    rocdl.readlane(T.i32, as_ir_value(slot_raw_lane), as_ir_value(seed))
                )
                slot_seed = uniform(
                    ((raw_sd > 0) & (raw_sd < i32_num_state_slots)).select(
                        raw_sd, fx.Int32(0)
                    )
                )
                if tid < fx.Int32(MAXT):
                    s_valid = tid < i32_num_slots
                    clamped = (
                        s_valid
                        & (slot_raw_lane > 0)
                        & (slot_raw_lane < i32_num_state_slots)
                    ).select(slot_raw_lane, fx.Int32(0))
                    fx.ptr_store(clamped, plds.s_slots.ptr + tid)
                if const_expr(CACHE_UPD and (not EXT_REC)):
                    rw_idx = uniform(
                        fx.min(fx.max(wave, fx.Int32(1)), fx.Int32(MAXT - 1))
                    )
                    raw_rs_v = fx.Int32(
                        rocdl.readlane(
                            T.i32, as_ir_value(slot_raw_lane), as_ir_value(rw_idx)
                        )
                    )

            valid_i = ((slot0 > 0) & (slot_seed > 0) & (n_tok > 0)).select(
                fx.Int32(1), fx.Int32(0)
            )
            rec_row_u = fx.Int32(0)
            if const_expr(EXT_REC):
                raw_rr = uniform(raw_rr_v)
                rec_row_u = uniform(
                    fx.min(
                        fx.max(raw_rr, fx.Int32(0)),
                        i32_num_rec_rows - fx.Int32(1),
                    )
                )

            if tid == 0:
                fx.ptr_store(valid_i, plds.s_meta.ptr + fx.Int32(0))
                fx.ptr_store(i_n, plds.s_meta.ptr + fx.Int32(1))
                fx.ptr_store(i_h, plds.s_meta.ptr + fx.Int32(2))
                fx.ptr_store(ch, plds.s_meta.ptr + fx.Int32(3))
                fx.ptr_store(v0, plds.s_meta.ptr + fx.Int32(4))
                fx.ptr_store(h_off, plds.s_meta.ptr + fx.Int32(5))
                fx.ptr_store(bos, plds.s_meta.ptr + fx.Int32(6))
                fx.ptr_store(n_tok, plds.s_meta.ptr + fx.Int32(7))
                fx.ptr_store(seed, plds.s_meta.ptr + fx.Int32(8))
                fx.ptr_store(slot0, plds.s_meta.ptr + fx.Int32(9))
                fx.ptr_store(slot_seed, plds.s_meta.ptr + fx.Int32(10))
                fx.ptr_store(rec_row_u, plds.s_meta.ptr + fx.Int32(11))

            if valid_i != 0:
                slot_in = slot0 if const_expr(CACHE_UPD) else slot_seed
                _issue_tdm_rstate(slot_in, i_h, v0)
                cs_buf_a = _conv_slot_buf1(slot0)
                if wave < fx.Int32(8):
                    if const_expr(CACHE_UPD):
                        if (
                            (seed > 0)
                            & (wave >= fx.Int32(1))
                            & ((wave - fx.Int32(1)) < seed)
                        ):
                            _do_replay_rec_wave(i_h, v0, rec_row_u, raw_rs_v)
                elif wave < fx.Int32(12):
                    c_id = tid - fx.Int32(256)  # 0..127
                    col_q = h_off + c_id
                    cs_q0 = col_q * i32_stride_cs_dim + seed * i32_stride_cs_pos
                    hq_l = [
                        buf_copy_load(
                            cs_buf_a,
                            cs_q0 + fx.Int32(q) * i32_stride_cs_pos,
                            fx.BFloat16,
                            unit_elems=1,
                        )
                        for q in range_constexpr(3)
                    ]
                    for q in range_constexpr(3):
                        fx.ptr_store(
                            hq_l[q], klds.s_conv_h.ptr + (fx.Int32(q * HD) + c_id)
                        )
                else:
                    t4 = tid - fx.Int32(384)  # 0..127
                    col_k = h_off + t4
                    c_vl = fx.min(t4, fx.Int32(VCH - 1))
                    col_v = h_off + v0 + c_vl
                    cs_k0 = (
                        fx.Int32(PROJ) + col_k
                    ) * i32_stride_cs_dim + seed * i32_stride_cs_pos
                    cs_v0 = (
                        fx.Int32(2 * PROJ) + col_v
                    ) * i32_stride_cs_dim + seed * i32_stride_cs_pos
                    hk_l = [
                        buf_copy_load(
                            cs_buf_a,
                            cs_k0 + fx.Int32(q) * i32_stride_cs_pos,
                            fx.BFloat16,
                            unit_elems=1,
                        )
                        for q in range_constexpr(3)
                    ]
                    hv_l = [
                        buf_copy_load(
                            cs_buf_a,
                            cs_v0 + fx.Int32(q) * i32_stride_cs_pos,
                            fx.BFloat16,
                            unit_elems=1,
                        )
                        for q in range_constexpr(3)
                    ]
                    for q in range_constexpr(3):
                        fx.ptr_store(
                            hk_l[q], klds.s_conv_h.ptr + (fx.Int32((3 + q) * HD) + t4)
                        )
                        fx.ptr_store(
                            hv_l[q], klds.s_conv_h.ptr + (fx.Int32((6 + q) * HD) + t4)
                        )
        return valid_i, i_n, i_h, ch, v0, h_off, bos, n_tok, seed

    @traced
    def _gated_norm_out(tag_u, i_n, i_h, ch, v0, h_off, bos, n_tok):
        """Gated RMSNorm across the NVCH workgroups of one head."""
        vecs_per_tok = VCH // 8
        t_o = tid // fx.Int32(vecs_per_tok)
        v_blk = (tid % fx.Int32(vecs_per_tok)) * fx.Int32(8)
        g_v8 = fx.Vector.from_elements([fx.BFloat16(0.0)] * 8, fx.BFloat16)
        if tid < n_tok * fx.Int32(vecs_per_tok):
            g_v8 = buf_copy_load(
                proj_bf16_8,
                ((bos + t_o) * fx.Int32(N_IN) + fx.Int32(3 * PROJ) + h_off + v0 + v_blk)
                // 8,
                fx.BFloat16,
                unit_elems=8,
                cache_modifier=0,
            )
        lds_barrier()
        if wave < n_tok:
            ss_p = fx.Float32(0.0)
            if const_expr(VCH == 16):
                if lane < fx.Int32(16):
                    ov = fx.ptr_load(klds.s_o.ptr + (wave * fx.Int32(16) + lane))
                    ss_p = ov * ov
                ss = fx.Int32(
                    rocdl.readlane(
                        T.i32,
                        as_ir_value(dpp16_sum_f32(ss_p).bitcast(fx.Int32)),
                        as_ir_value(fx.Int32(15)),
                    )
                ).bitcast(fx.Float32)
            else:
                for r in range_constexpr(VCH // WAVE_SIZE):
                    ov = fx.ptr_load(
                        klds.s_o.ptr
                        + (wave * fx.Int32(VCH) + fx.Int32(r * WAVE_SIZE) + lane)
                    )
                    ss_p = hw_fma(ov, ov, ss_p)
                ss = wave_sum_f32(ss_p)

            if lane == 0:
                onrm_base = (
                    (i_n * fx.Int32(HV) + i_h) * fx.Int32(MAXT) + wave
                ) * fx.Int32(NVCH)
                buf_copy_store(
                    onrm_buf,
                    onrm_base + ch,
                    fx.Vector.from_elements([ss.bitcast(fx.Int32), tag_u], fx.Int32),
                    fx.Int32,
                    unit_elems=2,
                    cache_modifier=CPOL_DEV,
                )
                tot_ss = poll_onrm_sum(onrm_buf, onrm_base, NVCH, tag_u, health_i64)
                fx.ptr_store(tot_ss, klds.s_onrm.ptr + wave)

        lds_barrier()

        if tid < n_tok * fx.Int32(vecs_per_tok):
            ss_tot = fx.ptr_load(klds.s_onrm.ptr + t_o)
            rstd = hw_rsq(ss_tot * fx.Float32(1.0 / HD) + f32_norm_eps)
            o_lo = fx.ptr_load(
                klds.s_o.ptr + (t_o * fx.Int32(VCH) + v_blk), result_type=vec4_f32
            )
            o_hi = fx.ptr_load(
                klds.s_o.ptr + (t_o * fx.Int32(VCH) + v_blk + fx.Int32(4)),
                result_type=vec4_f32,
            )
            nw_lo = fx.ptr_load(klds.s_nw.ptr + v_blk, result_type=vec4_f32)
            nw_hi = fx.ptr_load(
                klds.s_nw.ptr + (v_blk + fx.Int32(4)), result_type=vec4_f32
            )
            y_el = []
            for e in range_constexpr(4):
                y_el.append(
                    (o_lo[e] * rstd * nw_lo[e] * hw_sigmoid(fx.Float32(g_v8[e]))).to(
                        fx.BFloat16
                    )
                )
            for e in range_constexpr(4):
                y_el.append(
                    (
                        o_hi[e] * rstd * nw_hi[e] * hw_sigmoid(fx.Float32(g_v8[e + 4]))
                    ).to(fx.BFloat16)
                )
            buf_copy_store(
                core_bf16_8,
                ((bos + t_o) * fx.Int32(PROJ) + h_off + v0 + v_blk) // 8,
                fx.Vector.from_elements(y_el, fx.BFloat16),
                fx.BFloat16,
                unit_elems=8,
                cache_modifier=CPOL_DEV_HT,
            )

    @traced
    def _conv_state_wb(t256):
        """Store the conv history after the last token, 256 threads."""
        ch = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(3)))
        v0 = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(4)))
        h_off = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(5)))
        n_tok = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(7)))
        slot0 = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(9)))
        n_cs = uniform(n_tok + fx.Int32(2))
        fast_cs = uniform(
            (
                (i32_stride_cs_pos == fx.Int32(1))
                & ((i32_stride_cs_dim & fx.Int32(1)) == fx.Int32(0))
                & ((i32_stride_cs_slot & fx.Int32(1)) == fx.Int32(0))
            ).select(fx.Int32(1), fx.Int32(0))
        )
        if fast_cs != 0:
            cs_buf2 = _conv_slot_buf2(slot0)
            cs_buf1_t = _conv_slot_buf1(slot0)
            if const_expr(NVCH == 1) or (ch == 0):
                qkv_w = t256 // fx.Int32(HD)
                c_w = t256 % fx.Int32(HD)
                cs_w2 = (
                    (qkv_w * fx.Int32(PROJ) + h_off + c_w) * i32_stride_cs_dim
                ) // 2
                for p2 in range_constexpr(0, 2 + T_LIMIT - 1, 2):
                    if fx.Int32(p2 + 1) < n_cs:
                        v_a = fx.ptr_load(
                            plds.s_conv_save.ptr
                            + (fx.Int32(p2 * CONV_SAVE_STRIDE) + t256)
                        )
                        v_b = fx.ptr_load(
                            plds.s_conv_save.ptr
                            + (fx.Int32((p2 + 1) * CONV_SAVE_STRIDE) + t256)
                        )
                        buf_copy_store(
                            cs_buf2,
                            cs_w2 + fx.Int32(p2 // 2),
                            fx.Vector.from_elements([v_a, v_b], fx.BFloat16),
                            fx.BFloat16,
                            unit_elems=2,
                        )
                if (n_cs & fx.Int32(1)) != fx.Int32(0):
                    p_last = n_cs - fx.Int32(1)
                    buf_copy_store(
                        cs_buf1_t,
                        (qkv_w * fx.Int32(PROJ) + h_off + c_w) * i32_stride_cs_dim
                        + p_last,
                        fx.ptr_load(
                            plds.s_conv_save.ptr
                            + (p_last * fx.Int32(CONV_SAVE_STRIDE) + t256)
                        ),
                        fx.BFloat16,
                        unit_elems=1,
                    )
            if t256 < fx.Int32(VCH):
                cs_wv2 = (
                    (fx.Int32(2 * PROJ) + h_off + v0 + t256) * i32_stride_cs_dim
                ) // 2
                for p2 in range_constexpr(0, 2 + T_LIMIT - 1, 2):
                    if fx.Int32(p2 + 1) < n_cs:
                        v_a = fx.ptr_load(
                            plds.s_conv_save.ptr
                            + (fx.Int32(p2 * CONV_SAVE_STRIDE + 256) + t256)
                        )
                        v_b = fx.ptr_load(
                            plds.s_conv_save.ptr
                            + (fx.Int32((p2 + 1) * CONV_SAVE_STRIDE + 256) + t256)
                        )
                        buf_copy_store(
                            cs_buf2,
                            cs_wv2 + fx.Int32(p2 // 2),
                            fx.Vector.from_elements([v_a, v_b], fx.BFloat16),
                            fx.BFloat16,
                            unit_elems=2,
                        )
                if (n_cs & fx.Int32(1)) != fx.Int32(0):
                    p_last = n_cs - fx.Int32(1)
                    buf_copy_store(
                        cs_buf1_t,
                        (fx.Int32(2 * PROJ) + h_off + v0 + t256) * i32_stride_cs_dim
                        + p_last,
                        fx.ptr_load(
                            plds.s_conv_save.ptr
                            + (
                                p_last * fx.Int32(CONV_SAVE_STRIDE)
                                + fx.Int32(256)
                                + t256
                            )
                        ),
                        fx.BFloat16,
                        unit_elems=1,
                    )
        else:
            cs_buf_c = _conv_slot_buf1(slot0)
            if const_expr(NVCH == 1) or (ch == 0):
                qkv_w = t256 // fx.Int32(HD)
                c_w = t256 % fx.Int32(HD)
                cs_w = (qkv_w * fx.Int32(PROJ) + h_off + c_w) * i32_stride_cs_dim
                for pw_idx in range(fx.Int32(0), n_cs, fx.Int32(1)):
                    pw = fx.Int32(pw_idx)
                    buf_copy_store(
                        cs_buf_c,
                        cs_w + pw * i32_stride_cs_pos,
                        fx.ptr_load(
                            plds.s_conv_save.ptr
                            + (pw * fx.Int32(CONV_SAVE_STRIDE) + t256)
                        ),
                        fx.BFloat16,
                        unit_elems=1,
                    )
            if t256 < fx.Int32(VCH):
                cs_wv = (fx.Int32(2 * PROJ) + h_off + v0 + t256) * i32_stride_cs_dim
                for pw_idx in range(fx.Int32(0), n_cs, fx.Int32(1)):
                    pw = fx.Int32(pw_idx)
                    buf_copy_store(
                        cs_buf_c,
                        cs_wv + pw * i32_stride_cs_pos,
                        fx.ptr_load(
                            plds.s_conv_save.ptr
                            + (pw * fx.Int32(CONV_SAVE_STRIDE) + fx.Int32(256) + t256)
                        ),
                        fx.BFloat16,
                        unit_elems=1,
                    )

    @traced
    def _phase_b_compute(tag_u):
        """Phase B (AFTER bar1_wait + global_inv scope:SCOPE_SE): ALL proj reads L0/L1-cached (cpol=0)!
        Step 1: tensor_wait(1) for w_fb ONLY -> 8/16-wave parallel f_b || Q/K/V conv1d
        Step 2: Q/K L2-norm while rstate TDM finishes!
        Step 3: tensor_wait(0) (~0 cyc!) -> ReplaySSM -> pre-issue g -> recurrence -> o_norm -> core_out!"""
        valid_i = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(0)))
        i_n = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(1)))
        i_h = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(2)))
        ch = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(3)))
        v0 = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(4)))
        h_off = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(5)))
        bos = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(6)))
        n_tok = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(7)))
        seed = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(8)))

        if valid_i == 0:
            if const_expr(NWARPS == 16):
                # Drain unconditionally-issued w_fb TDM from 16w Phase A RT1 so TDM FIFO stays clean!
                tdm_ops.tensor_wait(0)
            for t in range_constexpr(T_LIMIT):
                if (fx.Int32(t) < n_tok) & (tid < fx.Int32(VCH)):
                    buf_copy_store(
                        core_bf16_1,
                        (bos + fx.Int32(t)) * fx.Int32(PROJ) + h_off + v0 + tid,
                        fx.Float32(0.0).to(fx.BFloat16),
                        fx.BFloat16,
                        unit_elems=1,
                        cache_modifier=CPOL_DEV,
                    )
            if const_expr(NVCH > 1):
                if tid < fx.Int32(T_LIMIT):
                    onrm_idx = (
                        (i_n * fx.Int32(HV) + i_h) * fx.Int32(MAXT) + tid
                    ) * fx.Int32(NVCH) + ch
                    buf_copy_store(
                        onrm_buf,
                        onrm_idx,
                        fx.Vector.from_elements([fx.Int32(0), tag_u], fx.Int32),
                        fx.Int32,
                        unit_elems=2,
                        cache_modifier=CPOL_DEV,
                    )
        else:
            # Wait ONLY for w_fb TDM (FIFO#0); keep rstate TDM (FIFO#1) in flight!
            tdm_ops.tensor_wait(1)
            lds_barrier()

            # Wave 14 has no V channels for S=1 or S=2. Overlap the
            # sigmoid with the f_b WMMA instead of delaying its first wave.
            if const_expr(short_spec):
                if (wave == fx.Int32(14)) & (lane < n_tok):
                    bv = fx.Float32(
                        buf_copy_load(
                            proj_bf16_1,
                            (bos + lane) * fx.Int32(N_IN)
                            + fx.Int32(4 * PROJ + HD)
                            + i_h,
                            fx.BFloat16,
                            unit_elems=1,
                            cache_modifier=0,
                        )
                    )
                    fx.ptr_store(hw_sigmoid(bv), klds.s_beta.ptr + lane)

            # 1) 8-wave parallel prologue (ALL proj reads L0/L1-cached cpol=0!):
            #    w0..3: f_b WMMA (w_fb LDS + L1-cached F_a + s_dtb + s_alog + L1-cached beta)
            #    w4..7: Q/K/V conv1d + SiLU (L1-cached proj + s_conv_w + s_conv_h LDS)
            if wave < fx.Int32(4):
                alog_val = fx.ptr_load(klds.s_alog.ptr + fx.Int32(0))
                col_base = wave * fx.Int32(32)
                dtb0 = fx.ptr_load(klds.s_dtb.ptr + (col_base + lane_r))
                dtb1 = fx.ptr_load(klds.s_dtb.ptr + (col_base + fx.Int32(16) + lane_r))
                tok_cl = fx.min(lane_r, n_tok - fx.Int32(1))
                fa_base8 = (
                    (bos + tok_cl) * fx.Int32(N_IN)
                    + fx.Int32(4 * PROJ)
                    + lane_h * fx.Int32(8)
                ) // 8
                w0_row_off = (col_base + lane_r) * fx.Int32(
                    WFB_STRIDE
                ) + lane_h * fx.Int32(8)
                w1_row_off = (col_base + fx.Int32(16) + lane_r) * fx.Int32(
                    WFB_STRIDE
                ) + lane_h * fx.Int32(8)
                fa_lo = [
                    buf_copy_load(
                        proj_bf16_8,
                        fa_base8 + fx.Int32(j * 4),
                        fx.BFloat16,
                        unit_elems=8,
                        cache_modifier=0,
                    )
                    for j in range_constexpr(4)
                ]
                fa_hi = [
                    buf_copy_load(
                        proj_bf16_8,
                        fa_base8 + fx.Int32(j * 4 + 2),
                        fx.BFloat16,
                        unit_elems=8,
                        cache_modifier=0,
                    )
                    for j in range_constexpr(4)
                ]
                if const_expr(not short_spec):
                    if (wave == 0) & (lane < n_tok):
                        bv = fx.Float32(
                            buf_copy_load(
                                proj_bf16_1,
                                (bos + lane) * fx.Int32(N_IN)
                                + fx.Int32(4 * PROJ + HD)
                                + i_h,
                                fx.BFloat16,
                                unit_elems=1,
                                cache_modifier=0,
                            )
                        )
                        fx.ptr_store(hw_sigmoid(bv), klds.s_beta.ptr + lane)

                acc0_t = _rmem_vec(fx.full(8, 0.0, fx.Float32), 8, fx.Float32)
                acc1_t = _rmem_vec(fx.full(8, 0.0, fx.Float32), 8, fx.Float32)
                for j in range_constexpr(4):
                    jo = fx.Int32(j * 32)
                    w00 = fx.ptr_load(
                        fx.add_offset(klds.s_wfb.ptr, fx.Uint64(w0_row_off + jo)),
                        result_type=vec8_bf16,
                    )
                    w01 = fx.ptr_load(
                        fx.add_offset(
                            klds.s_wfb.ptr, fx.Uint64(w0_row_off + jo + fx.Int32(16))
                        ),
                        result_type=vec8_bf16,
                    )
                    w10 = fx.ptr_load(
                        fx.add_offset(klds.s_wfb.ptr, fx.Uint64(w1_row_off + jo)),
                        result_type=vec8_bf16,
                    )
                    w11 = fx.ptr_load(
                        fx.add_offset(
                            klds.s_wfb.ptr, fx.Uint64(w1_row_off + jo + fx.Int32(16))
                        ),
                        result_type=vec8_bf16,
                    )
                    fa_t = _rmem_vec(
                        fa_lo[j].shuffle(fa_hi[j], list(range(16))), 16, fx.BFloat16
                    )
                    wb0_t = _rmem_vec(
                        w00.shuffle(w01, list(range(16))), 16, fx.BFloat16
                    )
                    wb1_t = _rmem_vec(
                        w10.shuffle(w11, list(range(16))), 16, fx.BFloat16
                    )
                    fx.gemm(wmma_atom, acc0_t, fa_t, wb0_t, acc0_t)
                    fx.gemm(wmma_atom, acc1_t, fa_t, wb1_t, acc1_t)

                acc0_v = fx.Vector(acc0_t.load())
                acc1_v = fx.Vector(acc1_t.load())
                if lane_h == 0:
                    exp_a = hw_exp2(alog_val * fx.Float32(LOG2E))
                    neg_ea_l2 = exp_a * fx.Float32(-LOG2E)
                    lb_l2 = f32_lower_bound * fx.Float32(LOG2E)
                    # These clamped f_b and conv computations write to
                    # private LDS only. All output writes retain n_tok masks.
                    for t in range_constexpr(T_LIMIT):
                        if const_expr(SINGLE_TOK or short_spec) or (
                            fx.Int32(t) < n_tok
                        ):
                            g0 = bf16_round(acc0_v[t]) + dtb0
                            g1 = bf16_round(acc1_v[t]) + dtb1
                            sig0 = hw_rcp(fx.Float32(1.0) + hw_exp2(g0 * neg_ea_l2))
                            sig1 = hw_rcp(fx.Float32(1.0) + hw_exp2(g1 * neg_ea_l2))
                            fx.ptr_store(
                                hw_exp2(lb_l2 * sig0),
                                plds.s_a.ptr + (fx.Int32(t * HD) + col_base + lane_r),
                            )
                            fx.ptr_store(
                                hw_exp2(lb_l2 * sig1),
                                plds.s_a.ptr
                                + (fx.Int32(t * HD) + col_base + fx.Int32(16) + lane_r),
                            )
            else:
                if const_expr(NWARPS == 16):
                    # 16-wave 4-way parallel prologue:
                    # w0..3: f_b WMMA | w4..7: Q conv1d | w8..11: K conv1d | w12..15: V conv1d!
                    t_cl = [
                        fx.min(fx.Int32(t), n_tok - fx.Int32(1))
                        for t in range_constexpr(T_LIMIT)
                    ]
                    save_qk = (
                        fx.Int32(1)
                        if const_expr(NVCH == 1)
                        else (ch == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                    )
                    if wave < fx.Int32(8):
                        c_id = tid - fx.Int32(128)  # 0..127 (Q)
                        ch_q = h_off + c_id
                        xq = [
                            fx.Float32(
                                buf_copy_load(
                                    proj_bf16_1,
                                    (bos + t_cl[t]) * fx.Int32(N_IN) + ch_q,
                                    fx.BFloat16,
                                    unit_elems=1,
                                    cache_modifier=0,
                                )
                            )
                            for t in range_constexpr(T_LIMIT)
                        ]
                        wq = [
                            fx.ptr_load(klds.s_conv_w.ptr + (fx.Int32(q * HD) + c_id))
                            for q in range_constexpr(CONV_W)
                        ]
                        hq = [
                            fx.Float32(
                                fx.ptr_load(
                                    klds.s_conv_h.ptr + (fx.Int32(q * HD) + c_id)
                                )
                            )
                            for q in range_constexpr(3)
                        ]
                        if save_qk != 0:
                            fx.ptr_store(
                                hq[1].to(fx.BFloat16), plds.s_conv_save.ptr + c_id
                            )
                            fx.ptr_store(
                                hq[2].to(fx.BFloat16),
                                plds.s_conv_save.ptr
                                + (fx.Int32(CONV_SAVE_STRIDE) + c_id),
                            )
                        hq0, hq1, hq2 = hq[0], hq[1], hq[2]
                        for t in range_constexpr(T_LIMIT):
                            if const_expr(SINGLE_TOK or short_spec) or (
                                fx.Int32(t) < n_tok
                            ):
                                aq = hw_fma(
                                    xq[t],
                                    wq[3],
                                    hw_fma(hq2, wq[2], hw_fma(hq1, wq[1], hq0 * wq[0])),
                                )
                                fx.ptr_store(
                                    aq * hw_sigmoid(aq),
                                    klds.s_q.ptr + (fx.Int32(t * HD) + c_id),
                                )
                                if save_qk != 0:
                                    fx.ptr_store(
                                        xq[t].to(fx.BFloat16),
                                        plds.s_conv_save.ptr
                                        + (fx.Int32((2 + t) * CONV_SAVE_STRIDE) + c_id),
                                    )
                                hq0, hq1, hq2 = hq1, hq2, xq[t]
                    elif wave < fx.Int32(12):
                        c_id = tid - fx.Int32(256)  # 0..127 (K)
                        ch_k = fx.Int32(PROJ) + h_off + c_id
                        xk = [
                            fx.Float32(
                                buf_copy_load(
                                    proj_bf16_1,
                                    (bos + t_cl[t]) * fx.Int32(N_IN) + ch_k,
                                    fx.BFloat16,
                                    unit_elems=1,
                                    cache_modifier=0,
                                )
                            )
                            for t in range_constexpr(T_LIMIT)
                        ]
                        wk = [
                            fx.ptr_load(
                                klds.s_conv_w.ptr + (fx.Int32((CONV_W + q) * HD) + c_id)
                            )
                            for q in range_constexpr(CONV_W)
                        ]
                        hk = [
                            fx.Float32(
                                fx.ptr_load(
                                    klds.s_conv_h.ptr + (fx.Int32((3 + q) * HD) + c_id)
                                )
                            )
                            for q in range_constexpr(3)
                        ]
                        if save_qk != 0:
                            fx.ptr_store(
                                hk[1].to(fx.BFloat16),
                                plds.s_conv_save.ptr + (fx.Int32(128) + c_id),
                            )
                            fx.ptr_store(
                                hk[2].to(fx.BFloat16),
                                plds.s_conv_save.ptr
                                + (fx.Int32(CONV_SAVE_STRIDE + 128) + c_id),
                            )
                        hk0, hk1, hk2 = hk[0], hk[1], hk[2]
                        for t in range_constexpr(T_LIMIT):
                            if const_expr(SINGLE_TOK or short_spec) or (
                                fx.Int32(t) < n_tok
                            ):
                                ak = hw_fma(
                                    xk[t],
                                    wk[3],
                                    hw_fma(hk2, wk[2], hw_fma(hk1, wk[1], hk0 * wk[0])),
                                )
                                fx.ptr_store(
                                    ak * hw_sigmoid(ak),
                                    plds.s_k.ptr + (fx.Int32(t * HD) + c_id),
                                )
                                if save_qk != 0:
                                    fx.ptr_store(
                                        xk[t].to(fx.BFloat16),
                                        plds.s_conv_save.ptr
                                        + (
                                            fx.Int32((2 + t) * CONV_SAVE_STRIDE + 128)
                                            + c_id
                                        ),
                                    )
                                hk0, hk1, hk2 = hk1, hk2, xk[t]
                    else:
                        c_id = tid - fx.Int32(384)  # 0..127 (V)
                        if c_id < fx.Int32(VCH):
                            ch_v = fx.Int32(2 * PROJ) + h_off + v0 + c_id
                            xv = [
                                fx.Float32(
                                    buf_copy_load(
                                        proj_bf16_1,
                                        (bos + t_cl[t]) * fx.Int32(N_IN) + ch_v,
                                        fx.BFloat16,
                                        unit_elems=1,
                                        cache_modifier=0,
                                    )
                                )
                                for t in range_constexpr(T_LIMIT)
                            ]
                            wv = [
                                fx.ptr_load(
                                    klds.s_conv_w.ptr
                                    + (fx.Int32((2 * CONV_W + q) * HD) + c_id)
                                )
                                for q in range_constexpr(CONV_W)
                            ]
                            hv = [
                                fx.Float32(
                                    fx.ptr_load(
                                        klds.s_conv_h.ptr
                                        + (fx.Int32((6 + q) * HD) + c_id)
                                    )
                                )
                                for q in range_constexpr(3)
                            ]
                            fx.ptr_store(
                                hv[1].to(fx.BFloat16),
                                plds.s_conv_save.ptr + (fx.Int32(256) + c_id),
                            )
                            fx.ptr_store(
                                hv[2].to(fx.BFloat16),
                                plds.s_conv_save.ptr
                                + (fx.Int32(CONV_SAVE_STRIDE + 256) + c_id),
                            )
                            hv0, hv1, hv2 = hv[0], hv[1], hv[2]
                            for t in range_constexpr(T_LIMIT):
                                if const_expr(SINGLE_TOK or short_spec) or (
                                    fx.Int32(t) < n_tok
                                ):
                                    av = hw_fma(
                                        xv[t],
                                        wv[3],
                                        hw_fma(
                                            hv2, wv[2], hw_fma(hv1, wv[1], hv0 * wv[0])
                                        ),
                                    )
                                    fx.ptr_store(
                                        av * hw_sigmoid(av),
                                        klds.s_v.ptr + (fx.Int32(t * VCH) + c_id),
                                    )
                                    fx.ptr_store(
                                        xv[t].to(fx.BFloat16),
                                        plds.s_conv_save.ptr
                                        + (
                                            fx.Int32((2 + t) * CONV_SAVE_STRIDE + 256)
                                            + c_id
                                        ),
                                    )
                                    hv0, hv1, hv2 = hv1, hv2, xv[t]
                else:
                    # Waves 4..7 (t4 = 0..127): Q, K, V conv1d + SiLU (L1-cached proj cpol=0!)
                    c_id = tid - fx.Int32(128)  # 0..127
                    c_vl = fx.min(c_id, fx.Int32(VCH - 1))
                    ch_q = h_off + c_id
                    ch_k = fx.Int32(PROJ) + ch_q
                    ch_v = fx.Int32(2 * PROJ) + h_off + v0 + c_vl
                    t_cl = [
                        fx.min(fx.Int32(t), n_tok - fx.Int32(1))
                        for t in range_constexpr(T_LIMIT)
                    ]
                    xq = [
                        fx.Float32(
                            buf_copy_load(
                                proj_bf16_1,
                                (bos + t_cl[t]) * fx.Int32(N_IN) + ch_q,
                                fx.BFloat16,
                                unit_elems=1,
                                cache_modifier=0,
                            )
                        )
                        for t in range_constexpr(T_LIMIT)
                    ]
                    xk = [
                        fx.Float32(
                            buf_copy_load(
                                proj_bf16_1,
                                (bos + t_cl[t]) * fx.Int32(N_IN) + ch_k,
                                fx.BFloat16,
                                unit_elems=1,
                                cache_modifier=0,
                            )
                        )
                        for t in range_constexpr(T_LIMIT)
                    ]
                    xv = [
                        fx.Float32(
                            buf_copy_load(
                                proj_bf16_1,
                                (bos + t_cl[t]) * fx.Int32(N_IN) + ch_v,
                                fx.BFloat16,
                                unit_elems=1,
                                cache_modifier=0,
                            )
                        )
                        for t in range_constexpr(T_LIMIT)
                    ]
                    wq = [
                        fx.ptr_load(klds.s_conv_w.ptr + (fx.Int32(q * HD) + c_id))
                        for q in range_constexpr(CONV_W)
                    ]
                    wk = [
                        fx.ptr_load(
                            klds.s_conv_w.ptr + (fx.Int32((CONV_W + q) * HD) + c_id)
                        )
                        for q in range_constexpr(CONV_W)
                    ]
                    wv = [
                        fx.ptr_load(
                            klds.s_conv_w.ptr + (fx.Int32((2 * CONV_W + q) * HD) + c_id)
                        )
                        for q in range_constexpr(CONV_W)
                    ]
                    hq = [
                        fx.Float32(
                            fx.ptr_load(klds.s_conv_h.ptr + (fx.Int32(q * HD) + c_id))
                        )
                        for q in range_constexpr(3)
                    ]
                    hk = [
                        fx.Float32(
                            fx.ptr_load(
                                klds.s_conv_h.ptr + (fx.Int32((3 + q) * HD) + c_id)
                            )
                        )
                        for q in range_constexpr(3)
                    ]
                    hv = [
                        fx.Float32(
                            fx.ptr_load(
                                klds.s_conv_h.ptr + (fx.Int32((6 + q) * HD) + c_id)
                            )
                        )
                        for q in range_constexpr(3)
                    ]

                    save_qk = (
                        fx.Int32(1)
                        if const_expr(NVCH == 1)
                        else (ch == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                    )
                    if save_qk != 0:
                        fx.ptr_store(hq[1].to(fx.BFloat16), plds.s_conv_save.ptr + c_id)
                        fx.ptr_store(
                            hq[2].to(fx.BFloat16),
                            plds.s_conv_save.ptr + (fx.Int32(CONV_SAVE_STRIDE) + c_id),
                        )
                        fx.ptr_store(
                            hk[1].to(fx.BFloat16),
                            plds.s_conv_save.ptr + (fx.Int32(128) + c_id),
                        )
                        fx.ptr_store(
                            hk[2].to(fx.BFloat16),
                            plds.s_conv_save.ptr
                            + (fx.Int32(CONV_SAVE_STRIDE + 128) + c_id),
                        )
                    if c_id < fx.Int32(VCH):
                        fx.ptr_store(
                            hv[1].to(fx.BFloat16),
                            plds.s_conv_save.ptr + (fx.Int32(256) + c_id),
                        )
                        fx.ptr_store(
                            hv[2].to(fx.BFloat16),
                            plds.s_conv_save.ptr
                            + (fx.Int32(CONV_SAVE_STRIDE + 256) + c_id),
                        )

                    hq0, hq1, hq2 = hq[0], hq[1], hq[2]
                    hk0, hk1, hk2 = hk[0], hk[1], hk[2]
                    hv0, hv1, hv2 = hv[0], hv[1], hv[2]
                    for t in range_constexpr(T_LIMIT):
                        if const_expr(SINGLE_TOK or short_spec) or (
                            fx.Int32(t) < n_tok
                        ):
                            aq = hw_fma(
                                xq[t],
                                wq[3],
                                hw_fma(hq2, wq[2], hw_fma(hq1, wq[1], hq0 * wq[0])),
                            )
                            ak = hw_fma(
                                xk[t],
                                wk[3],
                                hw_fma(hk2, wk[2], hw_fma(hk1, wk[1], hk0 * wk[0])),
                            )
                            av = hw_fma(
                                xv[t],
                                wv[3],
                                hw_fma(hv2, wv[2], hw_fma(hv1, wv[1], hv0 * wv[0])),
                            )
                            fx.ptr_store(
                                aq * hw_sigmoid(aq),
                                klds.s_q.ptr + (fx.Int32(t * HD) + c_id),
                            )
                            fx.ptr_store(
                                ak * hw_sigmoid(ak),
                                plds.s_k.ptr + (fx.Int32(t * HD) + c_id),
                            )
                            if c_id < fx.Int32(VCH):
                                fx.ptr_store(
                                    av * hw_sigmoid(av),
                                    klds.s_v.ptr + (fx.Int32(t * VCH) + c_id),
                                )
                                fx.ptr_store(
                                    xv[t].to(fx.BFloat16),
                                    plds.s_conv_save.ptr
                                    + (
                                        fx.Int32((2 + t) * CONV_SAVE_STRIDE + 256)
                                        + c_id
                                    ),
                                )
                            if save_qk != 0:
                                fx.ptr_store(
                                    xq[t].to(fx.BFloat16),
                                    plds.s_conv_save.ptr
                                    + (fx.Int32((2 + t) * CONV_SAVE_STRIDE) + c_id),
                                )
                                fx.ptr_store(
                                    xk[t].to(fx.BFloat16),
                                    plds.s_conv_save.ptr
                                    + (
                                        fx.Int32((2 + t) * CONV_SAVE_STRIDE + 128)
                                        + c_id
                                    ),
                                )
                            hq0, hq1, hq2 = hq1, hq2, xq[t]
                            hk0, hk1, hk2 = hk1, hk2, xk[t]
                            hv0, hv1, hv2 = hv1, hv2, xv[t]

            lds_barrier()

            # 2) Q/K L2-norm while rstate TDM finishes! (16w: w0..7=Q, w8..15=K; 8w: w0..7=Q+K)
            if const_expr(NWARPS == 16):
                if wave < fx.Int32(8):
                    if wave < n_tok:
                        t_base = wave * fx.Int32(HD) + k0
                        qv = fx.ptr_load(klds.s_q.ptr + t_base, result_type=vec4_f32)
                        qss_p = hw_fma(qv[2], qv[2], qv[0] * qv[0]) + hw_fma(
                            qv[3], qv[3], qv[1] * qv[1]
                        )
                        qss = wave_sum_f32(qss_p)
                        qsc = hw_rsq(qss + fx.Float32(1e-6)) * fx.Float32(Q_SCALE)
                        for e in range_constexpr(4):
                            fx.ptr_store(
                                qv[e] * qsc, klds.s_q.ptr + (t_base + fx.Int32(e))
                            )
                else:
                    t_k = wave - fx.Int32(8)
                    if t_k < n_tok:
                        t_base = t_k * fx.Int32(HD) + k0
                        kv = fx.ptr_load(plds.s_k.ptr + t_base, result_type=vec4_f32)
                        kss_p = hw_fma(kv[2], kv[2], kv[0] * kv[0]) + hw_fma(
                            kv[3], kv[3], kv[1] * kv[1]
                        )
                        kss = wave_sum_f32(kss_p)
                        ksc = hw_rsq(kss + fx.Float32(1e-6))
                        for e in range_constexpr(4):
                            fx.ptr_store(
                                kv[e] * ksc, plds.s_k.ptr + (t_base + fx.Int32(e))
                            )
            else:
                if wave < n_tok:
                    t_base = wave * fx.Int32(HD) + k0
                    qv = fx.ptr_load(klds.s_q.ptr + t_base, result_type=vec4_f32)
                    kv = fx.ptr_load(plds.s_k.ptr + t_base, result_type=vec4_f32)
                    qss_p = hw_fma(qv[2], qv[2], qv[0] * qv[0]) + hw_fma(
                        qv[3], qv[3], qv[1] * qv[1]
                    )
                    kss_p = hw_fma(kv[2], kv[2], kv[0] * kv[0]) + hw_fma(
                        kv[3], kv[3], kv[1] * kv[1]
                    )
                    qss, kss = dpp16_sum_batch_f32([qss_p, kss_p])
                    qsc = hw_rsq(qss + fx.Float32(1e-6)) * fx.Float32(Q_SCALE)
                    ksc = hw_rsq(kss + fx.Float32(1e-6))
                    for e in range_constexpr(4):
                        fx.ptr_store(qv[e] * qsc, klds.s_q.ptr + (t_base + fx.Int32(e)))
                        fx.ptr_store(kv[e] * ksc, plds.s_k.ptr + (t_base + fx.Int32(e)))

            # NOW drain rstate TDM (has been streaming through bar1 + w_fb + f_b + conv1d + Q/K norm!)
            tdm_ops.tensor_wait(0)
            lds_barrier()

            S = [
                fx.ptr_load(
                    klds.s_rstate.ptr
                    + ((v_wave_local + fx.Int32(r)) * fx.Int32(HD) + k0),
                    result_type=vec4_f32,
                )
                for r in range_constexpr(ROWS)
            ]

            # 4) ReplaySSM state replay
            if const_expr(CACHE_UPD):
                if seed > 0:
                    s_init_rep = (
                        [S[0][0], S[0][1], S[0][2], S[0][3]]
                        if const_expr(ROWS == 1)
                        else list(S)
                    )
                    s_res = s_init_rep
                    for j_idx, s_in in range(
                        fx.Int32(0), seed, fx.Int32(1), init=s_init_rep
                    ):
                        s_cur = (
                            [fx.Vector.from_elements(list(s_in), fx.Float32)]
                            if const_expr(ROWS == 1)
                            else s_in
                        )
                        j = uniform(fx.Int32(j_idx))
                        ra = fx.ptr_load(
                            klds.s_ra.ptr + (j * fx.Int32(HD) + k0),
                            result_type=vec4_f32,
                        )
                        rk = fx.ptr_load(
                            klds.s_rk.ptr + (j * fx.Int32(HD) + k0),
                            result_type=vec4_f32,
                        )
                        new_S_rep = []
                        for r in range_constexpr(ROWS):
                            er = fx.ptr_load(
                                klds.s_re.ptr
                                + (j * fx.Int32(VCH) + v_wave_local + fx.Int32(r))
                            )
                            sr = s_cur[r]
                            upd = fx.Vector.from_elements(
                                [
                                    hw_fma(er, rk[e], sr[e] * ra[e])
                                    for e in range_constexpr(4)
                                ],
                                fx.Float32,
                            )
                            new_S_rep.append(upd)
                        s_res = yield (
                            [
                                new_S_rep[0][0],
                                new_S_rep[0][1],
                                new_S_rep[0][2],
                                new_S_rep[0][3],
                            ]
                            if const_expr(ROWS == 1)
                            else new_S_rep
                        )
                    S = (
                        [fx.Vector.from_elements(list(s_res), fx.Float32)]
                        if const_expr(ROWS == 1)
                        else list(s_res)
                    )

            # 5) Pre-issue g_v4 BEFORE recurrence loop for NVCH==1 ONLY (no poll_onrm_sum to hide GL2 stall;
            #    only 2 VGPRs -> hides 100% of 814-cyc stall! For NVCH>1 keep g_v8 after recurrence to save VGPRs!)
            if const_expr(NVCH == 1):
                proj_bf16_4 = ptr_buf_tensor(arg_proj, fx.BFloat16, unit_elems=4)
                core_bf16_4 = ptr_buf_tensor(arg_core_out, fx.BFloat16, unit_elems=4)
                t_g = fx.min(wave, n_tok - fx.Int32(1))
                g_v4 = buf_copy_load(
                    proj_bf16_4,
                    ((bos + t_g) * fx.Int32(N_IN) + fx.Int32(3 * PROJ) + h_off + k0)
                    // 4,
                    fx.BFloat16,
                    unit_elems=4,
                    cache_modifier=0,
                )

            # 5b) FP32 Delta-Rule Recurrence: software-pipelined at/kt + overlapped qt/vt/bt loads!
            st_head_base = (i_h * fx.Int32(HD) + v0 + v_wave_local) * fx.Int32(HD)
            at_0 = fx.ptr_load(plds.s_a.ptr + k0, result_type=vec4_f32)
            kt_0 = fx.ptr_load(plds.s_k.ptr + k0, result_type=vec4_f32)
            s_init_rec = (
                [S[0][0], S[0][1], S[0][2], S[0][3], at_0, kt_0]
                if const_expr(ROWS == 1)
                else list(S) + [at_0, kt_0]
            )
            rec_res = s_init_rec
            for t_idx, s_in in range(fx.Int32(0), n_tok, fx.Int32(1), init=s_init_rec):
                s_cur = (
                    [fx.Vector.from_elements(list(s_in[:4]), fx.Float32)]
                    if const_expr(ROWS == 1)
                    else list(s_in[:ROWS])
                )
                at = s_in[-2]
                kt = s_in[-1]
                t_cur = uniform(fx.Int32(t_idx))

                dec_S = []
                kd_part = []
                for r in range_constexpr(ROWS):
                    sr = s_cur[r]
                    d0 = sr[0] * at[0]
                    d1 = sr[1] * at[1]
                    d2 = sr[2] * at[2]
                    d3 = sr[3] * at[3]
                    dec_S.append((d0, d1, d2, d3))
                    kd_part.append(
                        hw_fma(d2, kt[2], d0 * kt[0]) + hw_fma(d3, kt[3], d1 * kt[1])
                    )

                # Issue qt/bt/vt/out_slot BEFORE kd reduction so LDS loads overlap with DPP/bpermute!
                qt = fx.ptr_load(
                    klds.s_q.ptr + (t_cur * fx.Int32(HD) + k0), result_type=vec4_f32
                )
                bt = fx.ptr_load(klds.s_beta.ptr + t_cur)
                # b128 vt loads: measured win only for ROWS=16 (8w, NVCH=1) with external ReplaySSM records
                # (full M=36..48 -0.2..-0.35 us); neutral/negative elsewhere -> scalar loads as before.
                if const_expr(ROWS >= 16 and EXT_REC):
                    vt_list = []
                    for g in range_constexpr(ROWS // 4):
                        v4 = fx.ptr_load(
                            klds.s_v.ptr
                            + (t_cur * fx.Int32(VCH) + v_wave_local + fx.Int32(g * 4)),
                            result_type=vec4_f32,
                        )
                        for e in range_constexpr(4):
                            vt_list.append(v4[e])
                else:
                    vt_list = [
                        fx.ptr_load(
                            klds.s_v.ptr
                            + (t_cur * fx.Int32(VCH) + v_wave_local + fx.Int32(r))
                        )
                        for r in range_constexpr(ROWS)
                    ]
                out_slot_v = fx.ptr_load(plds.s_slots.ptr + t_cur)

                kd_all = reduce_kd_batch_f32(kd_part, lane, WIDE_XOR)

                new_S = []
                err_list = []
                qd_part = []
                for r in range_constexpr(ROWS):
                    d0, d1, d2, d3 = dec_S[r]
                    err = (vt_list[r] - kd_all[r]) * bt
                    err_list.append(err)
                    u0 = hw_fma(err, kt[0], d0)
                    u1 = hw_fma(err, kt[1], d1)
                    u2 = hw_fma(err, kt[2], d2)
                    u3 = hw_fma(err, kt[3], d3)
                    qd_part.append(
                        hw_fma(u2, qt[2], u0 * qt[0]) + hw_fma(u3, qt[3], u1 * qt[1])
                    )
                    new_S.append(fx.Vector.from_elements([u0, u1, u2, u3], fx.Float32))

                # Prefetch next token's at/kt BEFORE qd reduction + rstate/re_out stores!
                t_nxt = fx.min(t_cur + fx.Int32(1), n_tok - fx.Int32(1))
                at_nxt = fx.ptr_load(
                    plds.s_a.ptr + (t_nxt * fx.Int32(HD) + k0), result_type=vec4_f32
                )
                kt_nxt = fx.ptr_load(
                    plds.s_k.ptr + (t_nxt * fx.Int32(HD) + k0), result_type=vec4_f32
                )

                o_base = t_cur * fx.Int32(VCH) + v_wave_local
                reduce_store_qd_f32(qd_part, lane, klds.s_o.ptr, o_base, WIDE_XOR)

                if const_expr(SINGLE_TOK or (not CACHE_UPD)):
                    out_slot = uniform(out_slot_v)
                    if out_slot > 0:
                        st_out_buf = _rstate_slot_buf4(out_slot)
                        _store_rstate_rows(st_out_buf, st_head_base, new_S)
                else:
                    if t_cur == fx.Int32(0):
                        out_slot0 = uniform(out_slot_v)
                        if out_slot0 > 0:
                            st_out_buf0 = _rstate_slot_buf4(out_slot0)
                            _store_rstate_rows(st_out_buf0, st_head_base, new_S)
                    else:
                        if lane == 0:
                            re_base = (t_cur - fx.Int32(1)) * fx.Int32(
                                VCH
                            ) + v_wave_local
                            for r in range_constexpr(ROWS):
                                fx.ptr_store(
                                    err_list[r],
                                    plds.s_re_out.ptr + (re_base + fx.Int32(r)),
                                )
                rec_res = yield (
                    [new_S[0][0], new_S[0][1], new_S[0][2], new_S[0][3], at_nxt, kt_nxt]
                    if const_expr(ROWS == 1)
                    else list(new_S) + [at_nxt, kt_nxt]
                )

            # 6+7) Gated RMSNorm + vec4/vec8 core_out (g_v4/g_v8 already in registers from Step 5!)
            if const_expr(NVCH == 1):
                lds_barrier()
                if wave < n_tok:
                    ov4 = fx.ptr_load(
                        klds.s_o.ptr + (wave * fx.Int32(HD) + k0), result_type=vec4_f32
                    )
                    nw4 = fx.ptr_load(klds.s_nw.ptr + k0, result_type=vec4_f32)
                    ss_p = hw_fma(ov4[2], ov4[2], ov4[0] * ov4[0]) + hw_fma(
                        ov4[3], ov4[3], ov4[1] * ov4[1]
                    )
                    ss_tot = wave_sum_f32(ss_p)
                    rstd = hw_rsq(ss_tot * fx.Float32(1.0 / HD) + f32_norm_eps)
                    y4 = fx.Vector.from_elements(
                        [
                            (
                                ov4[e] * rstd * nw4[e] * hw_sigmoid(fx.Float32(g_v4[e]))
                            ).to(fx.BFloat16)
                            for e in range_constexpr(4)
                        ],
                        fx.BFloat16,
                    )
                    buf_copy_store(
                        core_bf16_4,
                        ((bos + wave) * fx.Int32(PROJ) + h_off + k0) // 4,
                        y4,
                        fx.BFloat16,
                        unit_elems=4,
                        cache_modifier=CPOL_DEV_HT,
                    )
            else:
                _gated_norm_out(tag_u, i_n, i_h, ch, v0, h_off, bos, n_tok)

    def _row_vals(ptr):
        return [fx.ptr_load(ptr + fx.Int32(r)) for r in range(REC_ROWS)]

    def _after_loads(v):
        """Keep the preceding loads ahead of every user of v."""
        return fx.Float32(
            llvm.inline_asm(
                T.f32, [as_ir_value(fx.Float32(v))], "", "=v,0", has_side_effects=True
            )
        )

    @traced
    def _short_f_b(fa_at):
        """Waves 0..3: decay projection of f_a."""
        fa = [
            buf_copy_load(
                proj_bf16_8,
                fa_at + fx.Int32(j * 2),
                fx.BFloat16,
                unit_elems=8,
                cache_modifier=0,
            )
            for j in range_constexpr(8)
        ]
        alog_val = fx.ptr_load(klds.s_alog.ptr + fx.Int32(0))
        col_base = wave * fx.Int32(32)
        accs, dtb, wb = [], [], []
        for h in range_constexpr(2):
            r = col_base + fx.Int32(h * 16) + lane_r
            dtb.append(fx.ptr_load(klds.s_dtb.ptr + r))
            off = r * fx.Int32(WFB_STRIDE) + lane_h * fx.Int32(8)
            wb.append(
                [
                    fx.ptr_load(
                        fx.add_offset(
                            klds.s_wfb.ptr, fx.Uint64(off + fx.Int32(j * 16))
                        ),
                        result_type=vec8_bf16,
                    )
                    for j in range_constexpr(8)
                ]
            )
        zero = _after_loads(fx.Float32(0.0))
        for h in range_constexpr(2):
            accs.append(
                _rmem_vec(
                    fx.Vector.from_elements([zero] * 8, fx.Float32), 8, fx.Float32
                )
            )
        for j in range_constexpr(4):
            fa_t = _rmem_vec(
                fa[2 * j].shuffle(fa[2 * j + 1], list(range(16))), 16, fx.BFloat16
            )
            for h in range_constexpr(2):
                wb_t = _rmem_vec(
                    wb[h][2 * j].shuffle(wb[h][2 * j + 1], list(range(16))),
                    16,
                    fx.BFloat16,
                )
                fx.gemm(wmma_atom, accs[h], fa_t, wb_t, accs[h])
        acc_v = [fx.Vector(a.load()) for a in accs]
        if lane_h == 0:
            exp_a = hw_exp2(alog_val * fx.Float32(LOG2E))
            neg_ea_l2 = exp_a * fx.Float32(-LOG2E)
            lb_l2 = f32_lower_bound * fx.Float32(LOG2E)
            for t in range_constexpr(T_LIMIT):
                for h in range_constexpr(2):
                    g = bf16_round(acc_v[h][t]) + dtb[h]
                    sig = hw_rcp(fx.Float32(1.0) + hw_exp2(g * neg_ea_l2))
                    fx.ptr_store(
                        hw_exp2(lb_l2 * sig),
                        plds.s_a.ptr + (fx.Int32(t * HD + h * 16) + col_base + lane_r),
                    )

    @traced
    def _short_conv(x_at, c_col, w_row, h_row, dst, width, save_col, save):
        """Causal conv and SiLU for all tokens in one block."""
        x_raw = [
            buf_copy_load(
                proj_bf16_1, x_at[t], fx.BFloat16, unit_elems=1, cache_modifier=0
            )
            for t in range_constexpr(T_LIMIT)
        ]
        w = [
            fx.ptr_load(klds.s_conv_w.ptr + (fx.Int32((w_row + q) * HD) + c_col))
            for q in range_constexpr(CONV_W)
        ]
        raw = [
            fx.ptr_load(klds.s_conv_h.ptr + (fx.Int32((h_row + q) * HD) + c_col))
            for q in range_constexpr(3)
        ] + x_raw
        hist = [fx.Float32(v) for v in raw]
        acc = [hist[t] * w[0] for t in range_constexpr(T_LIMIT)]
        for q in range_constexpr(1, CONV_W):
            acc = [hw_fma(hist[t + q], w[q], acc[t]) for t in range_constexpr(T_LIMIT)]
        sig = [hw_sigmoid(a) for a in acc]
        for t in range_constexpr(T_LIMIT):
            fx.ptr_store(acc[t] * sig[t], dst + (fx.Int32(t * width) + c_col))
        if save != 0:
            for r in range_constexpr(T_LIMIT + 2):
                fx.ptr_store(
                    raw[r + 1],
                    plds.s_conv_save.ptr
                    + (fx.Int32(r * CONV_SAVE_STRIDE + save_col) + c_col),
                )

    @traced
    def _short_norm(base, scale):
        """L2-normalize one token row, one row per wave."""
        x = fx.ptr_load(base, result_type=vec4_f32)
        ss = wave_sum_f32(
            hw_fma(x[2], x[2], x[0] * x[0]) + hw_fma(x[3], x[3], x[1] * x[1])
        )
        sc = hw_rsq(ss + fx.Float32(1e-6))
        if const_expr(scale is not None):
            sc = sc * fx.Float32(scale)
        for e in range_constexpr(4):
            fx.ptr_store(x[e] * sc, base + fx.Int32(e))

    @traced
    def _short_replay(S, recs, j, seed):
        """Replay accepted records, leaving at the first unused one."""
        if fx.Int32(j) < seed:
            ra, rk, re = recs[j]
            S = [
                fx.Vector.from_elements(
                    [hw_fma(re[r], rk[e], S[r][e] * ra[e]) for e in range_constexpr(4)],
                    fx.Float32,
                )
                for r in range_constexpr(REC_ROWS)
            ]
            if const_expr(j + 1 < T_LIMIT - 1):
                S = _short_replay(S, recs, j + 1, seed)
        return S

    @traced
    def _short_recurrence(S):
        """All tokens from registers. Tokens past n_tok produce values that nothing reads."""
        row0 = wave * fx.Int32(REC_ROWS)
        toks = []
        for t in range_constexpr(T_LIMIT):
            at = fx.ptr_load(
                plds.s_a.ptr + (fx.Int32(t * HD) + k0), result_type=vec4_f32
            )
            kt = fx.ptr_load(
                plds.s_k.ptr + (fx.Int32(t * HD) + k0), result_type=vec4_f32
            )
            qt = fx.ptr_load(
                klds.s_q.ptr + (fx.Int32(t * HD) + k0), result_type=vec4_f32
            )
            vt = _row_vals(klds.s_v.ptr + (fx.Int32(t * VCH) + row0))
            bt = fx.ptr_load(klds.s_beta.ptr + fx.Int32(t))
            toks.append((at, kt, qt, vt, bt))
        qd, errs, first = [], [], None
        for t in range_constexpr(T_LIMIT):
            at, kt, qt, vt, bt = toks[t]
            dec = [
                [S[r][e] * at[e] for e in range_constexpr(4)]
                for r in range_constexpr(REC_ROWS)
            ]
            kd = dpp16_sum_batch_f32(
                [
                    hw_fma(d[2], kt[2], d[0] * kt[0])
                    + hw_fma(d[3], kt[3], d[1] * kt[1])
                    for d in dec
                ]
            )
            nxt = []
            for r in range_constexpr(REC_ROWS):
                err = (vt[r] - kd[r]) * bt
                errs.append(err)
                u = [hw_fma(err, kt[e], dec[r][e]) for e in range_constexpr(4)]
                qd.append(
                    hw_fma(u[2], qt[2], u[0] * qt[0])
                    + hw_fma(u[3], qt[3], u[1] * qt[1])
                )
                nxt.append(fx.Vector.from_elements(u, fx.Float32))
            S = nxt
            if const_expr(t == 0):
                first = nxt
        o_all = dpp16_sum_batch_f32(qd)
        if lane == 0:
            for t in range_constexpr(T_LIMIT):
                for r in range_constexpr(REC_ROWS):
                    at_r = fx.Int32(t * VCH + r) + row0
                    fx.ptr_store(
                        bf16_round(o_all[t * REC_ROWS + r]), klds.s_o.ptr + at_r
                    )
                    if const_expr(t > 0):
                        fx.ptr_store(
                            errs[t * REC_ROWS + r],
                            plds.s_re_out.ptr + (at_r - fx.Int32(VCH)),
                        )
        return first

    @traced
    def _short_store_state(first, i_h, v0):
        """Write the state after the first token back to its slot."""
        out_slot0 = uniform(fx.ptr_load(plds.s_slots.ptr + fx.Int32(0)))
        if out_slot0 > 0:
            st_buf = _rstate_slot_buf4(out_slot0)
            row0 = wave * fx.Int32(REC_ROWS)
            base4 = ((i_h * fx.Int32(HD) + v0 + row0) * fx.Int32(HD) + k0) // 4
            for r in range_constexpr(REC_ROWS):
                buf_copy_store(
                    st_buf,
                    base4 + fx.Int32(r * (HD // 4)),
                    first[r],
                    fx.Float32,
                    unit_elems=4,
                    cache_modifier=CPOL_NT,
                )

    @traced
    def _phase_b_short(meta):
        """Compute phase for one or two draft sequences."""
        valid_i, i_n, i_h, ch, v0, h_off, bos, n_tok, seed = meta
        grp = uniform(wave >> fx.Int32(2))  # f_b, Q, K, V
        c_col = lane + (wave & fx.Int32(3)) * fx.Int32(WAVE_SIZE)
        last = n_tok - fx.Int32(1)
        col = (
            fx.max(grp - fx.Int32(1), fx.Int32(0)) * fx.Int32(PROJ)
            + h_off
            + (grp == fx.Int32(3)).select(v0, fx.Int32(0))
        )
        x_at = [
            uniform((bos + fx.min(fx.Int32(t), last)) * fx.Int32(N_IN) + col) + c_col
            for t in range_constexpr(T_LIMIT)
        ]
        fa_at = (
            (bos + fx.min(lane_r, last)) * fx.Int32(N_IN)
            + fx.Int32(4 * PROJ)
            + lane_h * fx.Int32(8)
        ) // 8
        save_qk = (ch == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
        # The barrier inside the head wait also publishes w_fb.
        tdm_ops.tensor_wait(1)
        tag_u = uniform(per_head_wait_fn(i_h))
        if valid_i == 0:
            tdm_ops.tensor_wait(0)
            for t in range_constexpr(T_LIMIT):
                if (fx.Int32(t) < n_tok) & (tid < fx.Int32(VCH)):
                    buf_copy_store(
                        core_bf16_1,
                        (bos + fx.Int32(t)) * fx.Int32(PROJ) + h_off + v0 + tid,
                        fx.Float32(0.0).to(fx.BFloat16),
                        fx.BFloat16,
                        unit_elems=1,
                        cache_modifier=CPOL_DEV,
                    )
            if tid < fx.Int32(T_LIMIT):
                buf_copy_store(
                    onrm_buf,
                    ((i_n * fx.Int32(HV) + i_h) * fx.Int32(MAXT) + tid) * fx.Int32(NVCH)
                    + ch,
                    fx.Vector.from_elements([fx.Int32(0), tag_u], fx.Int32),
                    fx.Int32,
                    unit_elems=2,
                    cache_modifier=CPOL_DEV,
                )
        else:
            if grp == fx.Int32(0):
                _short_f_b(fa_at)
            elif grp == fx.Int32(1):
                _short_conv(x_at, c_col, 0, 0, klds.s_q.ptr, HD, 0, save_qk)
            elif grp == fx.Int32(2):
                _short_conv(x_at, c_col, CONV_W, 3, plds.s_k.ptr, HD, 128, save_qk)
            else:
                if c_col < fx.Int32(VCH):
                    _short_conv(
                        x_at, c_col, 2 * CONV_W, 6, klds.s_v.ptr, VCH, 256, fx.Int32(1)
                    )
                if (wave == fx.Int32(14)) & (lane < n_tok):
                    bv = fx.Float32(
                        buf_copy_load(
                            proj_bf16_1,
                            (bos + lane) * fx.Int32(N_IN)
                            + fx.Int32(4 * PROJ + HD)
                            + i_h,
                            fx.BFloat16,
                            unit_elems=1,
                            cache_modifier=0,
                        )
                    )
                    fx.ptr_store(hw_sigmoid(bv), klds.s_beta.ptr + lane)
            tdm_ops.tensor_wait(0)
            lds_barrier()

            S = [
                fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)
                for _ in range_constexpr(REC_ROWS)
            ]
            q_row = klds.s_q.ptr + (wave * fx.Int32(HD) + k0)
            if wave < fx.Int32(_REC_WAVES):
                row0 = wave * fx.Int32(REC_ROWS)
                S = [
                    fx.ptr_load(
                        klds.s_rstate.ptr + ((row0 + fx.Int32(r)) * fx.Int32(HD) + k0),
                        result_type=vec4_f32,
                    )
                    for r in range_constexpr(REC_ROWS)
                ]
                recs = [
                    (
                        fx.ptr_load(
                            klds.s_ra.ptr + (fx.Int32(j * HD) + k0),
                            result_type=vec4_f32,
                        ),
                        fx.ptr_load(
                            klds.s_rk.ptr + (fx.Int32(j * HD) + k0),
                            result_type=vec4_f32,
                        ),
                        _row_vals(klds.s_re.ptr + (fx.Int32(j * VCH) + row0)),
                    )
                    for j in range_constexpr(T_LIMIT - 1)
                ]
                _short_norm(q_row, Q_SCALE)
                S = _short_replay(S, recs, 0, seed)
            elif wave < fx.Int32(8):
                _short_norm(q_row, Q_SCALE)
            else:
                _short_norm(
                    plds.s_k.ptr + ((wave - fx.Int32(8)) * fx.Int32(HD) + k0), None
                )
            lds_barrier()

            if wave < fx.Int32(_REC_WAVES):
                S = _short_recurrence(S)
            _gated_norm_out(tag_u, i_n, i_h, ch, v0, h_off, bos, n_tok)
            if wave < fx.Int32(_REC_WAVES):
                _short_store_state(S, i_h, v0)

    @traced
    def _phase_c_writeback():
        """Phase C (overlapped with o_proj W_o TDM preload!):
        w0..6 replay_rec (b128) || w8..15 conv_state (b32 pairs) SIMULTANEOUSLY!"""
        valid_i = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(0)))
        if valid_i != 0:
            i_h = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(2)))
            ch = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(3)))
            v0 = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(4)))
            h_off = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(5)))
            n_tok = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(7)))
            slot0 = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(9)))
            rec_row_u = uniform(fx.ptr_load(plds.s_meta.ptr + fx.Int32(11)))

            # 1) ReplaySSM record writeback (waves 0..6, b128 coalesced!)
            if const_expr(CACHE_UPD and (not SINGLE_TOK)):
                if (wave < fx.Int32(MAXT - 1)) & ((wave + fx.Int32(1)) < n_tok):
                    t_rec = uniform(wave)
                    out_slot_c = uniform(
                        fx.ptr_load(plds.s_slots.ptr + (t_rec + fx.Int32(1)))
                    )
                    if out_slot_c > 0:
                        if const_expr(EXT_REC):
                            if t_rec < i32_rec_toks:
                                rdst_addr = (
                                    rec_base
                                    + (
                                        fx.Int64(rec_row_u)
                                        * fx.Int64(i32_stride_rec_row)
                                        + fx.Int64(i_h) * fx.Int64(i32_stride_rec_head)
                                        + fx.Int64(t_rec) * fx.Int64(i32_stride_rec_tok)
                                    )
                                    * 4
                                )
                                rd_buf4 = ptr_buf_tensor(
                                    rdst_addr, fx.Float32, unit_elems=4
                                )
                                if const_expr(NVCH == 1) or (ch == 0):
                                    ra_s = fx.ptr_load(
                                        plds.s_a.ptr
                                        + ((t_rec + fx.Int32(1)) * fx.Int32(HD) + k0),
                                        result_type=vec4_f32,
                                    )
                                    rk_s = fx.ptr_load(
                                        plds.s_k.ptr
                                        + ((t_rec + fx.Int32(1)) * fx.Int32(HD) + k0),
                                        result_type=vec4_f32,
                                    )
                                    k4_off = k0 // 4
                                    buf_copy_store(
                                        rd_buf4,
                                        k4_off,
                                        ra_s,
                                        fx.Float32,
                                        unit_elems=4,
                                        cache_modifier=CPOL_NT,
                                    )
                                    buf_copy_store(
                                        rd_buf4,
                                        k4_off + fx.Int32(HD // 4),
                                        rk_s,
                                        fx.Float32,
                                        unit_elems=4,
                                        cache_modifier=CPOL_NT,
                                    )
                                if lane < fx.Int32(VCH // 4):
                                    re_s = fx.ptr_load(
                                        plds.s_re_out.ptr
                                        + (t_rec * fx.Int32(VCH) + lane * fx.Int32(4)),
                                        result_type=vec4_f32,
                                    )
                                    buf_copy_store(
                                        rd_buf4,
                                        (fx.Int32(2 * HD) + v0) // 4 + lane,
                                        re_s,
                                        fx.Float32,
                                        unit_elems=4,
                                        cache_modifier=CPOL_NT,
                                    )
                        else:
                            isr_dst4 = _rstate_slot_buf4(out_slot_c)
                            rh_off4 = (i_h * fx.Int32(HD * HD)) // 4
                            if const_expr(NVCH == 1) or (ch == 0):
                                ra_s = fx.ptr_load(
                                    plds.s_a.ptr
                                    + ((t_rec + fx.Int32(1)) * fx.Int32(HD) + k0),
                                    result_type=vec4_f32,
                                )
                                rk_s = fx.ptr_load(
                                    plds.s_k.ptr
                                    + ((t_rec + fx.Int32(1)) * fx.Int32(HD) + k0),
                                    result_type=vec4_f32,
                                )
                                k4_off = rh_off4 + k0 // 4
                                buf_copy_store(
                                    isr_dst4,
                                    k4_off,
                                    ra_s,
                                    fx.Float32,
                                    unit_elems=4,
                                )
                                buf_copy_store(
                                    isr_dst4,
                                    k4_off + fx.Int32(HD // 4),
                                    rk_s,
                                    fx.Float32,
                                    unit_elems=4,
                                )
                            if lane < fx.Int32(VCH // 4):
                                re_s = fx.ptr_load(
                                    plds.s_re_out.ptr
                                    + (t_rec * fx.Int32(VCH) + lane * fx.Int32(4)),
                                    result_type=vec4_f32,
                                )
                                buf_copy_store(
                                    isr_dst4,
                                    rh_off4 + (fx.Int32(2 * HD) + v0) // 4 + lane,
                                    re_s,
                                    fx.Float32,
                                    unit_elems=4,
                                )

            # 2) Vectorized b32 conv_state writeback:
            #    16w: w8..15 (tid=256..511 -> t256=0..255) run IN PARALLEL with w0..6 replay_rec!
            #    8w:  w0..7 (tid=0..255 -> t256=0..255) with ZERO branch wrapper.
            if const_expr(NWARPS == 16):
                if tid >= fx.Int32(256):
                    _conv_state_wb(tid - fx.Int32(256))
            else:
                _conv_state_wb(tid)

    @traced
    def _deferred_wb():
        if const_expr(SINGLE_TOK or (NVCH == 1)):
            if (tasks_per_xcc <= fx.Int32(32)) & (slot < tasks_per_xcc):
                _phase_c_writeback()
        else:
            if slot < tasks_per_xcc:
                _phase_c_writeback()

    @traced
    def _run_all():
        if const_expr(per_head_wait_fn is not None):
            # k1_pre per-head overlap: non-kda_core CTAs exit immediately after in_proj arrive!
            if slot < tasks_per_xcc:
                task0 = uniform(xcc * tasks_per_xcc + slot)
                meta = _phase_a_preload(task0)
                if const_expr(short_spec):
                    _phase_b_short(meta)
                else:
                    i_h0 = uniform((task0 % fx.Int32(HV * NVCH)) // fx.Int32(NVCH))
                    tag_cur = uniform(per_head_wait_fn(i_h0))
                    _phase_b_compute(tag_cur)
                _phase_c_writeback()
                if const_expr(SINGLE_TOK or (NVCH == 1)):
                    if tasks_per_xcc > fx.Int32(32):
                        lds_barrier()
                        for k_off in range(
                            slot + fx.Int32(32), tasks_per_xcc, fx.Int32(32)
                        ):
                            task_k = uniform(xcc * tasks_per_xcc + fx.Int32(k_off))
                            _phase_a_preload(task_k)
                            i_hk = uniform(
                                (task_k % fx.Int32(HV * NVCH)) // fx.Int32(NVCH)
                            )
                            tag_k = uniform(per_head_wait_fn(i_hk))
                            _phase_b_compute(tag_k)
                            _phase_c_writeback()
                            lds_barrier()
        else:
            if slot < tasks_per_xcc:
                _phase_a_preload(xcc * tasks_per_xcc + slot)

            if const_expr(bar1_wait_fn is not None):
                tag_cur = uniform(bar1_wait_fn())
            else:
                lds_barrier()
                tag_cur = tag_i32

            if slot < tasks_per_xcc:
                _phase_b_compute(tag_cur)

            if const_expr(SINGLE_TOK or (NVCH == 1)):
                if tasks_per_xcc > fx.Int32(32):
                    if slot < tasks_per_xcc:
                        _phase_c_writeback()
                        lds_barrier()
                    for k_off in range(
                        slot + fx.Int32(32), tasks_per_xcc, fx.Int32(32)
                    ):
                        _phase_a_preload(xcc * tasks_per_xcc + fx.Int32(k_off))
                        lds_barrier()
                        _phase_b_compute(tag_cur)
                        _phase_c_writeback()
                        lds_barrier()
                    if const_expr(bar2_arrive_fn is not None):
                        bar2_arrive_fn()
                else:
                    if const_expr(bar2_arrive_fn is not None):
                        bar2_arrive_fn()
                    if const_expr(not defer_phase_c):
                        if slot < tasks_per_xcc:
                            _phase_c_writeback()
            else:
                if const_expr(bar2_arrive_fn is not None):
                    bar2_arrive_fn()
                if const_expr(not defer_phase_c):
                    if slot < tasks_per_xcc:
                        _phase_c_writeback()

    _run_all()
    return _deferred_wb


# ---------------------------------------------------------------------------
# Compiled kernel factory (with mandatory compile_only ELF/occupancy/spill gate)
# ---------------------------------------------------------------------------


def _inspect_elf(compiled, kname: str, block_threads: int) -> dict:
    occ = active_workgroups_per_cu(compiled, kname, block_threads)
    elf = code_object(compiled._keepalive._ir_text)
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as f:
        f.write(elf)
        path = f.name
    try:
        out = subprocess.check_output(
            ["/opt/rocm/llvm/bin/llvm-readelf", "--notes", path],
            text=True,
            stderr=subprocess.STDOUT,
        )
    finally:
        os.unlink(path)
    vgpr = re.search(r"\.vgpr_count:\s*(\d+)", out)
    sgpr = re.search(r"\.sgpr_count:\s*(\d+)", out)
    priv = re.search(r"\.private_segment_fixed_size:\s*(\d+)", out)
    lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", out)
    return {
        "occ": occ,
        "vgpr": int(vgpr.group(1)) if vgpr else -1,
        "sgpr": int(sgpr.group(1)) if sgpr else -1,
        "spills": int(priv.group(1)) if priv else -1,
        "lds": int(lds.group(1)) if lds else -1,
    }


def _build_kernel(key: KdaPersistKey):
    nwarps = key.num_warps
    block_threads = nwarps * WAVE_SIZE
    use_per_head_bar = key.per_head_bar and (key.stage_mode == "k1_pre")
    short_spec = (
        use_per_head_bar
        and key.num_warps == 16
        and key.m_bucket == 16
        and key.nvch in (4, 8)
        and key.cache_updates
        and not key.single_tok
    )
    defer_generation = short_spec and key.nvch == 8 and key.external_records
    cfg_in = _gemm_cfg_in(key.m_bucket, nwarps)
    cfg_out = _gemm_cfg_out(key.m_bucket, nwarps)
    VCH = HD // key.nvch

    def _ab_sizes(cfg):
        a_elems = cfg["tile_m"] * (cfg["tile_k"] + LDS_PAD) + LDS_PAD
        b_elems = cfg["tile_n"] * (cfg["tile_k"] + LDS_PAD) + LDS_PAD
        wmma_m_rep = (cfg["tile_m"] // cfg["m_warp"]) // WMMA_M
        wmma_n_rep = (cfg["tile_n"] // cfg["n_warp"]) // WMMA_N
        red = nwarps * wmma_m_rep * wmma_n_rep * WAVE_SIZE * 8
        return cfg["nb"] * a_elems, cfg["nb"] * b_elems, red

    in_a_n, in_b_n, in_red_n = _ab_sizes(cfg_in)
    out_a_n, out_b_n, out_red_n = _ab_sizes(cfg_out)

    @fx.struct
    class InAbLds:
        a: fx.Array[fx.BFloat16, in_a_n, 16]
        b: fx.Array[fx.BFloat16, in_b_n, 16]

    @fx.struct
    class OutAbLds:
        a: fx.Array[fx.BFloat16, out_a_n, 16]
        b: fx.Array[fx.BFloat16, out_b_n, 16]

    red_n_use = (
        in_red_n
        if key.stage_mode == "k1_pre"
        else (out_red_n if key.stage_mode == "k2a_oproj" else max(in_red_n, out_red_n))
    )

    @fx.struct
    class RedLds:
        red: fx.Array[fx.Float32, red_n_use, 16]

    WFB_STRIDE = HD + LDS_PAD
    CONV_SAVE_STRIDE = 256 + VCH

    @fx.struct
    class PersistLds:
        """Small (~14..19.5 KB) KDA writeback state kept OUTSIDE StageLds so o_proj
        W_o TDM preload overlaps directly with deferred replay_rec + conv_state stores!"""

        s_a: fx.Array[fx.Float32, MAXT * HD, 16]
        s_k: fx.Array[fx.Float32, MAXT * HD, 16]
        s_re_out: fx.Array[fx.Float32, (MAXT - 1) * VCH, 16]
        s_slots: fx.Array[fx.Int32, 16, 16]
        s_meta: fx.Array[fx.Int32, 16, 16]
        s_conv_save: fx.Array[fx.BFloat16, (2 + MAXT) * CONV_SAVE_STRIDE, 16]

    @fx.struct
    class KdaLds:
        s_wfb: fx.Array[fx.BFloat16, HD * WFB_STRIDE, 16]
        s_rstate: fx.Array[fx.Float32, VCH * HD, 16]
        s_q: fx.Array[fx.Float32, MAXT * HD, 16]
        s_v: fx.Array[fx.Float32, MAXT * VCH, 16]
        s_o: fx.Array[fx.Float32, MAXT * VCH, 16]
        s_beta: fx.Array[fx.Float32, 16, 16]
        s_nw: fx.Array[fx.Float32, VCH, 16]
        s_dtb: fx.Array[fx.Float32, HD, 16]
        s_alog: fx.Array[fx.Float32, 4, 16]
        s_conv_w: fx.Array[fx.Float32, 3 * CONV_W * HD, 16]
        s_conv_h: fx.Array[fx.BFloat16, 9 * HD, 16]
        s_ra: fx.Array[fx.Float32, (MAXT - 1) * HD, 16]
        s_rk: fx.Array[fx.Float32, (MAXT - 1) * HD, 16]
        s_re: fx.Array[fx.Float32, (MAXT - 1) * VCH, 16]
        s_onrm: fx.Array[fx.Float32, 16, 16]

    if key.stage_mode == "k1_pre":

        @fx.union
        class StageLds:
            in_ab: InAbLds
            red: RedLds
            kda: KdaLds
    elif key.stage_mode == "k2a_oproj":

        @fx.union
        class StageLds:
            out_ab: OutAbLds
            red: RedLds
    else:

        @fx.union
        class StageLds:
            in_ab: InAbLds
            out_ab: OutAbLds
            red: RedLds
            kda: KdaLds

    @fx.struct
    class GenTmp:
        gen_tmp: fx.Array[fx.Int32, 4, 16]

    kname = (
        f"kda_persist_{key.stage_mode}_m{key.m_bucket}_v{key.nvch}"
        f"_w{nwarps}_ph{int(use_per_head_bar)}"
        f"_st{int(key.single_tok)}_cu{int(key.cache_updates)}_ext{int(key.external_records)}"
    )

    @flyc.kernel(name=kname, known_block_size=[block_threads, 1, 1])
    def kernel(
        arg_x: fx.Pointer,
        arg_w_in: fx.Pointer,
        arg_w_fb: fx.Pointer,
        arg_a_log: fx.Pointer,
        arg_dt_bias: fx.Pointer,
        arg_conv_w: fx.Pointer,
        arg_conv_state: fx.Pointer,
        arg_rstate: fx.Pointer,
        arg_state_idx: fx.Pointer,
        arg_cu_seqlens: fx.Pointer,
        arg_num_acc: fx.Pointer,
        arg_norm_w: fx.Pointer,
        arg_w_o: fx.Pointer,
        arg_out: fx.Pointer,
        arg_replay_rec: fx.Pointer,
        arg_rec_rows: fx.Pointer,
        arg_proj_buf: fx.Pointer,
        arg_core_buf: fx.Pointer,
        arg_onrm_buf: fx.Pointer,
        arg_bar_ctr: fx.Pointer,
        arg_health: fx.Pointer,
        i32_m: fx.Int32,
        i32_num_seqs: fx.Int32,
        i32_num_slots: fx.Int32,
        i32_num_state_slots: fx.Int32,
        i32_num_rec_rows: fx.Int32,
        i32_rec_toks: fx.Int32,
        i32_stride_idx_seq: fx.Int32,
        i32_stride_state_slot: fx.Int32,
        i32_stride_cs_slot: fx.Int32,
        i32_stride_cs_dim: fx.Int32,
        i32_stride_cs_pos: fx.Int32,
        i32_stride_rec_row: fx.Int32,
        i32_stride_rec_head: fx.Int32,
        i32_stride_rec_tok: fx.Int32,
        f32_lower_bound: fx.Float32,
        f32_norm_eps: fx.Float32,
    ):
        rocdl.disable_xdl_arb_stall()
        prefetch_kernel_code(nwarps)
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        tile_in = xcc_tile_in(bid, short_spec)
        tile_out = xcc_tile_out(bid)
        wave = fx.Int32(rocdl.wave_id())
        lane = tid % WAVE_SIZE

        alloc = fx.SharedAllocator(static=True)
        gen_ptr = alloc.allocate(GenTmp).peek().gen_tmp.ptr
        plds = (
            alloc.allocate(PersistLds).peek()
            if const_expr(key.stage_mode in ("full", "k1_pre"))
            else None
        )
        stage = alloc.allocate(StageLds)
        xcc_u = uniform(bid & fx.Int32(7))
        bar_base_i64 = fx.Int64(fx.ptrtoint(arg_bar_ctr))
        # 4KB-strided barrier counters:
        #   [0..17]: global 2-level XCC bar1/bar2
        #   [18..41]: per-head k1_pre bar_head[0..23]
        #   [42]: per-head k1_pre bar_fa
        #   [43..50]: per-head k1_pre bar_fa_xcc[0..7]
        #   [51..58]: per-CTA zero-atomic monotonic cta_gen[0..255] (128B-strided)
        bar1_xcc_i64 = bar_base_i64 + fx.Int64(xcc_u) * fx.Int64(4096)
        bar1_glb_i64 = bar_base_i64 + fx.Int64(8 * 4096)
        bar2_xcc_i64 = (
            bar_base_i64 + fx.Int64(9 * 4096) + fx.Int64(xcc_u) * fx.Int64(4096)
        )
        bar2_glb_i64 = bar_base_i64 + fx.Int64(17 * 4096)
        bar_head0_i64 = bar_base_i64 + fx.Int64(18 * 4096)
        bar_fa_i64 = bar_base_i64 + fx.Int64(42 * 4096)
        bar_fa_xcc0_i64 = bar_base_i64 + fx.Int64(43 * 4096)
        cta_gen_i64 = (
            bar_base_i64 + fx.Int64(51 * 4096) + fx.Int64(uniform(bid)) * fx.Int64(128)
        )
        health_i64 = fx.Int64(fx.ptrtoint(arg_health))

        @traced
        def publish_generation():
            if tid == 0:
                gbuf = ptr_buf_tensor(cta_gen_i64, fx.Int32)
                my_gen = fx.Int32(
                    buf_copy_load(gbuf, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV)
                )
                tag_k1 = my_gen + fx.Int32(1)
                buf_copy_store(
                    gbuf, fx.Int32(0), tag_k1, fx.Int32, cache_modifier=CPOL_DEV
                )
                fx.ptr_store(tag_k1, gen_ptr)

        if const_expr(use_per_head_bar and not defer_generation):
            publish_generation()

        deferred_wb = None
        if const_expr(key.stage_mode in ("full", "k1_pre")):
            in_ab = stage.in_ab.peek()
            red_p = stage.red.peek().red.ptr
            _emit_tdm_gemm_stage(
                tile_id=tile_in,
                tid=tid,
                wave=wave,
                lane=lane,
                arg_y=arg_proj_buf,
                arg_x=arg_x,
                arg_w=arg_w_in,
                i32_m=i32_m,
                N=N_IN,
                K=HIDDEN,
                cfg=cfg_in,
                big_a_mem=in_ab.a.ptr,
                big_b_mem=in_ab.b.ptr,
                red_ptr=red_p,
                store_cpol=CPOL_DEV_HT,
                publish_gen=publish_generation if defer_generation else None,
            )

            metadata = None
            if const_expr(short_spec):
                # Each XCC has 24 tasks. NVCH=8 gives one sequence, NVCH=4
                # gives two with four XCCs apiece. Read slots by lane before
                # the arrival barrier, including for inactive CTAs. The clamp
                # keeps every read within the active sequence table.
                seq = uniform(fx.min(xcc_u >> fx.Int32(2), i32_num_seqs - fx.Int32(1)))
                idx0 = seq * i32_stride_idx_seq
                cu_src = ptr_buf_tensor(arg_cu_seqlens, fx.Int32)
                acc_src = ptr_buf_tensor(arg_num_acc, fx.Int32)
                idx_src = ptr_buf_tensor(arg_state_idx, fx.Int32)
                first = buf_copy_load(cu_src, seq, fx.Int32)
                stop = buf_copy_load(cu_src, seq + fx.Int32(1), fx.Int32)
                accepted = buf_copy_load(acc_src, seq, fx.Int32)
                slot_rd = fx.Int32(
                    buf_copy_load(
                        idx_src,
                        idx0 + (lane < i32_num_slots).select(lane, fx.Int32(0)),
                        fx.Int32,
                    )
                )
                metadata = (first, stop, accepted, slot_rd)

            if const_expr(use_per_head_bar):
                bar_head_arrive_k1(
                    tile_in,
                    bar_head0_i64,
                    bar_fa_i64,
                    bar_fa_xcc0_i64,
                    tid,
                    gen_ptr,
                    arg_onrm_buf,
                )
            else:
                # 4KB-strided 2-level XCC monotonic bar1 (32 local atomics/XCC -> 8 global!)
                grid_barrier_arrive_xcc(
                    bar1_xcc_i64, bar1_glb_i64, tid, gen_ptr, arg_onrm_buf, xcc_u
                )

            klds = stage.kda.peek()
            core_dst = arg_core_buf if const_expr(key.stage_mode == "full") else arg_out
            bar2_arr = (
                (
                    lambda: grid_barrier_arrive_xcc(
                        bar2_xcc_i64, bar2_glb_i64, tid, gen_ptr
                    )
                )
                if const_expr(key.stage_mode == "full")
                else None
            )
            bar1_wait = (
                None
                if use_per_head_bar
                else (
                    lambda: uniform(
                        grid_barrier_wait_xcc(
                            bar1_glb_i64, health_i64, tid, gen_ptr, do_inv_l1=True
                        )
                        + fx.Int32(1)
                    )
                )
            )
            ph_wait = (
                (
                    lambda i_h_arg: bar_head_wait_k1(
                        i_h_arg,
                        xcc_u,
                        bar_head0_i64,
                        bar_fa_xcc0_i64,
                        health_i64,
                        tid,
                        gen_ptr,
                    )
                )
                if use_per_head_bar
                else None
            )
            deferred_wb = _emit_kda_core_stage(
                bid=bid,
                tid=tid,
                wave=wave,
                lane=lane,
                key=key,
                klds=klds,
                plds=plds,
                arg_proj=arg_proj_buf,
                arg_w_fb=arg_w_fb,
                arg_a_log=arg_a_log,
                arg_dt_bias=arg_dt_bias,
                arg_conv_w=arg_conv_w,
                arg_conv_state=arg_conv_state,
                arg_rstate=arg_rstate,
                arg_state_idx=arg_state_idx,
                arg_cu_seqlens=arg_cu_seqlens,
                arg_num_acc=arg_num_acc,
                arg_norm_w=arg_norm_w,
                arg_core_out=core_dst,
                arg_replay_rec=arg_replay_rec,
                arg_rec_rows=arg_rec_rows,
                arg_onrm=arg_onrm_buf,
                arg_health=arg_health,
                i32_num_seqs=i32_num_seqs,
                i32_num_slots=i32_num_slots,
                i32_num_state_slots=i32_num_state_slots,
                i32_num_tokens=i32_m,
                i32_num_rec_rows=i32_num_rec_rows,
                i32_rec_toks=i32_rec_toks,
                i32_stride_idx_seq=i32_stride_idx_seq,
                i32_stride_state_slot=i32_stride_state_slot,
                i32_stride_cs_slot=i32_stride_cs_slot,
                i32_stride_cs_dim=i32_stride_cs_dim,
                i32_stride_cs_pos=i32_stride_cs_pos,
                i32_stride_rec_row=i32_stride_rec_row,
                i32_stride_rec_head=i32_stride_rec_head,
                i32_stride_rec_tok=i32_stride_rec_tok,
                f32_lower_bound=f32_lower_bound,
                f32_norm_eps=f32_norm_eps,
                tag_i32=fx.Int32(1),
                metadata=metadata,
                bar1_wait_fn=bar1_wait,
                per_head_wait_fn=ph_wait,
                bar2_arrive_fn=bar2_arr,
                defer_phase_c=(key.stage_mode == "full"),
            )

        if const_expr(key.stage_mode == "full"):
            # bar2_arrive already ran; issue B[0..1] W_o TDM -> hide deferred_wb() inside bar2 wait -> rolled o_proj!
            out_ab = stage.out_ab.peek()
            red_p = stage.red.peek().red.ptr

            def _wb_and_wait_bar2():
                deferred_wb()
                grid_barrier_wait_xcc(
                    bar2_glb_i64, health_i64, tid, gen_ptr, do_inv_l1=False
                )

            _emit_tdm_gemm_stage(
                tile_id=tile_out,
                tid=tid,
                wave=wave,
                lane=lane,
                arg_y=arg_out,
                arg_x=arg_core_buf,
                arg_w=arg_w_o,
                i32_m=i32_m,
                N=N_OUT,
                K=PROJ,
                cfg=cfg_out,
                big_a_mem=out_ab.a.ptr,
                big_b_mem=out_ab.b.ptr,
                red_ptr=red_p,
                store_cpol=CPOL_HT,
                bar_wait_fn=_wb_and_wait_bar2,
            )
        elif const_expr(key.stage_mode == "k2a_oproj"):
            out_ab = stage.out_ab.peek()
            red_p = stage.red.peek().red.ptr
            _emit_tdm_gemm_stage(
                tile_id=tile_out,
                tid=tid,
                wave=wave,
                lane=lane,
                arg_y=arg_out,
                arg_x=arg_x,
                arg_w=arg_w_o,
                i32_m=i32_m,
                N=N_OUT,
                K=PROJ,
                cfg=cfg_out,
                big_a_mem=out_ab.a.ptr,
                big_b_mem=out_ab.b.ptr,
                red_ptr=red_p,
                store_cpol=CPOL_HT,
            )

    @flyc.jit
    def launch(
        arg_x: fx.Pointer,
        arg_w_in: fx.Pointer,
        arg_w_fb: fx.Pointer,
        arg_a_log: fx.Pointer,
        arg_dt_bias: fx.Pointer,
        arg_conv_w: fx.Pointer,
        arg_conv_state: fx.Pointer,
        arg_rstate: fx.Pointer,
        arg_state_idx: fx.Pointer,
        arg_cu_seqlens: fx.Pointer,
        arg_num_acc: fx.Pointer,
        arg_norm_w: fx.Pointer,
        arg_w_o: fx.Pointer,
        arg_out: fx.Pointer,
        arg_replay_rec: fx.Pointer,
        arg_rec_rows: fx.Pointer,
        arg_proj_buf: fx.Pointer,
        arg_core_buf: fx.Pointer,
        arg_onrm_buf: fx.Pointer,
        arg_bar_ctr: fx.Pointer,
        arg_health: fx.Pointer,
        i32_m: fx.Int32,
        i32_num_seqs: fx.Int32,
        i32_num_slots: fx.Int32,
        i32_num_state_slots: fx.Int32,
        i32_num_rec_rows: fx.Int32,
        i32_rec_toks: fx.Int32,
        i32_stride_idx_seq: fx.Int32,
        i32_stride_state_slot: fx.Int32,
        i32_stride_cs_slot: fx.Int32,
        i32_stride_cs_dim: fx.Int32,
        i32_stride_cs_pos: fx.Int32,
        i32_stride_rec_row: fx.Int32,
        i32_stride_rec_head: fx.Int32,
        i32_stride_rec_tok: fx.Int32,
        f32_lower_bound: fx.Float32,
        f32_norm_eps: fx.Float32,
        stream: fx.Stream,
    ):
        kernel(
            arg_x,
            arg_w_in,
            arg_w_fb,
            arg_a_log,
            arg_dt_bias,
            arg_conv_w,
            arg_conv_state,
            arg_rstate,
            arg_state_idx,
            arg_cu_seqlens,
            arg_num_acc,
            arg_norm_w,
            arg_w_o,
            arg_out,
            arg_replay_rec,
            arg_rec_rows,
            arg_proj_buf,
            arg_core_buf,
            arg_onrm_buf,
            arg_bar_ctr,
            arg_health,
            i32_m,
            i32_num_seqs,
            i32_num_slots,
            i32_num_state_slots,
            i32_num_rec_rows,
            i32_rec_toks,
            i32_stride_idx_seq,
            i32_stride_state_slot,
            i32_stride_cs_slot,
            i32_stride_cs_dim,
            i32_stride_cs_pos,
            i32_stride_rec_row,
            i32_stride_rec_head,
            i32_stride_rec_tok,
            f32_lower_bound,
            f32_norm_eps,
            value_attrs={
                "rocdl.flat_work_group_size": f"{block_threads},{block_threads}"
            },
        ).launch(grid=(BLOCKS, 1, 1), block=(block_threads, 1, 1), stream=stream)

    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "unroll-threshold": 0,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 32,
    }
    return launch, kname


_COMPILED_CACHE: dict[tuple[KdaPersistKey, int], tuple[object, dict]] = {}
_SCRATCH_CACHE: dict[int, dict[str, torch.Tensor]] = {}


def get_scratch(device: torch.device) -> dict[str, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SCRATCH_CACHE:
        _SCRATCH_CACHE[idx] = {
            "proj": torch.empty(
                MAX_DECODE_TOKENS + MAXT, N_IN, dtype=torch.bfloat16, device=device
            ),
            "core": torch.empty(
                MAX_DECODE_TOKENS, PROJ, dtype=torch.bfloat16, device=device
            ),
            "onrm": torch.zeros(
                MAX_DECODE_TOKENS * HV * MAXT * 8 * 2, dtype=torch.int32, device=device
            ),
            "onrm_k1": torch.zeros(
                MAX_DECODE_TOKENS * HV * MAXT * 8 * 2, dtype=torch.int32, device=device
            ),
            "bar": torch.zeros(64 * 1024, dtype=torch.int32, device=device),
            "health": torch.zeros(16, dtype=torch.int32, device=device),
            "dummy_f32": torch.zeros(4, dtype=torch.float32, device=device),
            "dummy_i32": torch.zeros(4, dtype=torch.int32, device=device),
            "dummy_bf16": torch.zeros(16, dtype=torch.bfloat16, device=device),
        }
    return _SCRATCH_CACHE[idx]


def compile_kda_persist(
    key: KdaPersistKey, device: torch.device
) -> tuple[object, dict]:
    """Compile offline (`compile_only=True`) and enforce occupancy >= 1 and 0 spills."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ckey = (key, dev_idx)
    if ckey in _COMPILED_CACHE:
        return _COMPILED_CACHE[ckey]
    launch, kname = _build_kernel(key)
    sc = get_scratch(device)
    p_bf16 = ptr_arg(sc["dummy_bf16"], fx.BFloat16)
    p_f32 = ptr_arg(sc["dummy_f32"], fx.Float32)
    p_i32 = ptr_arg(sc["dummy_i32"], fx.Int32)
    compiled = flyc.compile(
        launch,
        p_bf16,
        p_bf16,
        p_bf16,
        p_f32,
        p_f32,
        p_f32,
        p_bf16,
        p_f32,
        p_i32,
        p_i32,
        p_i32,
        p_bf16,
        p_bf16,
        p_bf16,
        p_f32,
        p_i32,
        p_bf16,
        p_bf16,
        p_i32,
        p_i32,
        p_i32,
        8,
        1,
        8,
        16,
        1,
        7,
        8,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        -5.0,
        1e-5,
        fx.Stream(None),
        compile_only=True,
    )
    stats = _inspect_elf(compiled, kname, key.num_warps * WAVE_SIZE)
    if stats["occ"] < 1:
        raise RuntimeError(
            f"kda_persist {kname}: active_workgroups_per_cu={stats['occ']} < 1 ({stats})"
        )
    if stats["spills"] != 0:
        raise RuntimeError(
            f"kda_persist {kname}: VGPR spills detected ({stats['spills']} bytes, {stats})"
        )
    _COMPILED_CACHE[ckey] = (compiled, stats)
    return compiled, stats


def _validate_cuda(
    t: torch.Tensor, name: str, dtype: torch.dtype, align: int = 2
) -> None:
    if not (t.is_cuda and t.dtype == dtype and t.numel() > 0):
        raise ValueError(
            f"kda_persist: invalid {name}: cuda={t.is_cuda} dtype={t.dtype} numel={t.numel()}"
        )
    if (t.data_ptr() & (align - 1)) != 0:
        raise ValueError(
            f"kda_persist: misaligned {name}: ptr={hex(t.data_ptr())} align={align}"
        )


def run_kda_persist(
    *,
    x: torch.Tensor,
    w_in: torch.Tensor,
    w_fb: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_w: torch.Tensor,
    conv_state: torch.Tensor,
    rstate: torch.Tensor,
    state_idx: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    num_acc: torch.Tensor | None,
    norm_w: torch.Tensor,
    w_o: torch.Tensor,
    out: torch.Tensor,
    num_seqs: int,
    num_slots: int,
    lower_bound: float,
    norm_eps: float,
    cache_updates: bool,
    replay_records: torch.Tensor | None = None,
    replay_record_rows: torch.Tensor | None = None,
    stage_mode: str = "full",
) -> torch.Tensor:
    """Launch the persistent single-launch FlyDSL KDA monokernel (or K1 / K2a stage)."""
    device = x.device
    M = x.shape[0]
    if not (1 <= M <= MAX_DECODE_TOKENS):
        raise ValueError(f"kda_persist: M={M} not in [1, {MAX_DECODE_TOKENS}]")
    if stage_mode not in ("full", "k1_pre", "k2a_oproj"):
        raise ValueError(f"kda_persist: bad stage_mode={stage_mode!r}")

    sc = get_scratch(device)
    _validate_cuda(x, "x", torch.bfloat16, 16)
    _validate_cuda(out, "out", torch.bfloat16, 16)
    if stage_mode in ("full", "k1_pre"):
        assert x.is_contiguous() and x.shape == (M, HIDDEN)
        _validate_cuda(w_in, "w_in", torch.bfloat16, 16)
        assert w_in.is_contiguous() and w_in.shape == (N_IN, HIDDEN)
        _validate_cuda(w_fb, "w_fb", torch.bfloat16, 16)
        assert w_fb.is_contiguous() and w_fb.shape == (PROJ, HD)
        _validate_cuda(a_log, "a_log", torch.float32, 4)
        assert a_log.is_contiguous() and a_log.numel() == HV
        _validate_cuda(dt_bias, "dt_bias", torch.float32, 4)
        assert dt_bias.is_contiguous() and dt_bias.numel() == PROJ
        _validate_cuda(conv_w, "conv_w", torch.float32, 4)
        assert conv_w.is_contiguous() and conv_w.shape == (3, CONV_W, PROJ)
        _validate_cuda(conv_state, "conv_state", torch.bfloat16, 2)
        assert (
            conv_state.dim() == 3
            and conv_state.shape[1] == 3 * PROJ
            and conv_state.shape[2] >= 2 + num_slots
        )
        _validate_cuda(rstate, "rstate", torch.float32, 16)
        assert rstate.dim() == 4 and rstate.shape[1:] == (HV, HD, HD)
        assert (
            rstate.stride(1) == HD * HD
            and rstate.stride(2) == HD
            and rstate.stride(3) == 1
        )
        assert (rstate.stride(0) & 3) == 0
        _validate_cuda(state_idx, "state_idx", torch.int32, 4)
        # A 1-D view can be one strided column of the block table. Draft
        # slots, including repeated external-record columns, must be 2-D.
        if (
            state_idx.dim() not in (1, 2)
            or state_idx.shape[0] < num_seqs
            or not 1 <= num_slots <= MAXT
            or (state_idx.dim() == 1 and num_slots != 1)
            or (
                state_idx.dim() == 2
                and (state_idx.shape[1] < num_slots or state_idx.stride(1) != 1)
            )
        ):
            raise ValueError(
                f"kda_persist: invalid state_idx shape={tuple(state_idx.shape)} "
                f"stride={state_idx.stride()} for {num_seqs} requests, {num_slots} slots"
            )
        _validate_cuda(norm_w, "norm_w", torch.bfloat16, 2)
        assert norm_w.is_contiguous() and norm_w.numel() == HD
    if stage_mode == "full":
        assert out.is_contiguous() and out.shape == (M, N_OUT)
        _validate_cuda(w_o, "w_o", torch.bfloat16, 16)
        assert w_o.is_contiguous() and w_o.shape == (N_OUT, PROJ)
    elif stage_mode == "k1_pre":
        assert out.is_contiguous() and out.shape == (M, PROJ)
    else:
        assert x.is_contiguous() and x.shape == (M, PROJ)
        assert out.is_contiguous() and out.shape == (M, N_OUT)
        _validate_cuda(w_o, "w_o", torch.bfloat16, 16)
        assert w_o.is_contiguous() and w_o.shape == (N_OUT, PROJ)

    has_cu = cu_seqlens is not None and cu_seqlens.numel() > 0
    has_acc = num_acc is not None and num_acc.numel() > 0
    single_tok = (
        (not has_cu) and (num_slots == 1) and (not has_acc) and (not cache_updates)
    )
    has_ext = (
        (not single_tok)
        and cache_updates
        and replay_records is not None
        and replay_records.numel() > 0
    )
    if has_cu:
        _validate_cuda(cu_seqlens, "cu_seqlens", torch.int32, 4)
        assert cu_seqlens.is_contiguous() and cu_seqlens.numel() >= num_seqs + 1
    if has_acc:
        _validate_cuda(num_acc, "num_acc", torch.int32, 4)
        assert num_acc.is_contiguous() and num_acc.numel() >= num_seqs
    if has_ext:
        assert replay_record_rows is not None
        _validate_cuda(replay_records, "replay_records", torch.float32, 16)
        _validate_cuda(replay_record_rows, "replay_record_rows", torch.int32, 4)
        assert replay_records.dim() == 4 and replay_records.stride(3) == 1
        assert replay_records.shape[1] == HV and replay_records.shape[3] == 3 * HD
        assert (
            (replay_records.stride(0) & 3) == 0
            and (replay_records.stride(1) & 3) == 0
            and (replay_records.stride(2) & 3) == 0
        )
        assert (
            replay_record_rows.is_contiguous()
            and replay_record_rows.numel() >= num_seqs
        )

    m_bucket = select_m_bucket(M)
    nvch = select_nvch(num_seqs, single_tok) if stage_mode != "k2a_oproj" else 1
    assert nvch == 1 or num_seqs * HV * nvch <= BLOCKS, (
        f"kda_persist: NVCH={nvch} requires co-resident tasks <= {BLOCKS}, got {num_seqs * HV * nvch}"
    )
    nwarps = select_num_warps(m_bucket, nvch, stage_mode, single_tok)
    per_head_bar = (
        (stage_mode == "k1_pre")
        and (not single_tok)
        and (m_bucket <= _K1_PER_HEAD_MAX_M)
        and _ENABLE_K1_PER_HEAD_BAR
        # S=2 with external records: global bar1 is 0.1 us faster at M=12 (measured) -> per-head only
        # for S=1 (NVCH=8) or in-slot ReplaySSM.
        and (nvch == 8 or not has_ext)
    )
    key = KdaPersistKey(
        m_bucket=m_bucket,
        nvch=nvch,
        single_tok=single_tok,
        external_records=has_ext,
        cache_updates=(not single_tok) and cache_updates,
        stage_mode=stage_mode,
        num_warps=nwarps,
        per_head_bar=per_head_bar,
    )
    compiled, _ = compile_kda_persist(key, device)

    cu_t = cu_seqlens if has_cu else sc["dummy_i32"]
    acc_t = num_acc if has_acc else sc["dummy_i32"]
    rec_t = replay_records if has_ext else sc["dummy_f32"]
    rr_t = replay_record_rows if has_ext else sc["dummy_i32"]
    win_t = w_in if stage_mode != "k2a_oproj" else sc["dummy_bf16"]
    wo_t = w_o if stage_mode != "k1_pre" else sc["dummy_bf16"]

    num_state_slots = (
        min(rstate.shape[0], conv_state.shape[0]) if stage_mode != "k2a_oproj" else 1
    )
    stream = torch.cuda.current_stream(device)
    compiled(
        ptr_arg(x, fx.BFloat16),
        ptr_arg(win_t, fx.BFloat16),
        ptr_arg(w_fb if stage_mode != "k2a_oproj" else sc["dummy_bf16"], fx.BFloat16),
        ptr_arg(a_log if stage_mode != "k2a_oproj" else sc["dummy_f32"], fx.Float32),
        ptr_arg(dt_bias if stage_mode != "k2a_oproj" else sc["dummy_f32"], fx.Float32),
        ptr_arg(conv_w if stage_mode != "k2a_oproj" else sc["dummy_f32"], fx.Float32),
        ptr_arg(
            conv_state if stage_mode != "k2a_oproj" else sc["dummy_bf16"], fx.BFloat16
        ),
        ptr_arg(rstate if stage_mode != "k2a_oproj" else sc["dummy_f32"], fx.Float32),
        ptr_arg(state_idx if stage_mode != "k2a_oproj" else sc["dummy_i32"], fx.Int32),
        ptr_arg(cu_t, fx.Int32),
        ptr_arg(acc_t, fx.Int32),
        ptr_arg(norm_w if stage_mode != "k2a_oproj" else sc["dummy_bf16"], fx.BFloat16),
        ptr_arg(wo_t, fx.BFloat16),
        ptr_arg(out, fx.BFloat16),
        ptr_arg(rec_t, fx.Float32),
        ptr_arg(rr_t, fx.Int32),
        ptr_arg(sc["proj"], fx.BFloat16),
        ptr_arg(sc["core"], fx.BFloat16),
        ptr_arg(sc["onrm_k1"] if per_head_bar else sc["onrm"], fx.Int32),
        ptr_arg(sc["bar"], fx.Int32),
        ptr_arg(sc["health"], fx.Int32),
        M,
        num_seqs,
        num_slots,
        num_state_slots,
        replay_records.shape[0] if has_ext else 1,
        replay_records.shape[2] if has_ext else 0,
        state_idx.stride(0) if stage_mode != "k2a_oproj" else 1,
        rstate.stride(0) if stage_mode != "k2a_oproj" else 0,
        conv_state.stride(0) if stage_mode != "k2a_oproj" else 0,
        conv_state.stride(1) if stage_mode != "k2a_oproj" else 0,
        conv_state.stride(2) if stage_mode != "k2a_oproj" else 0,
        replay_records.stride(0) if has_ext else 0,
        replay_records.stride(1) if has_ext else 0,
        replay_records.stride(2) if has_ext else 0,
        float(lower_bound),
        float(norm_eps),
        fx.Stream(stream.cuda_stream),
    )
    return out
