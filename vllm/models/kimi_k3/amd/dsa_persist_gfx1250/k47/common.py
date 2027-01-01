# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared gfx1250 FlyDSL 0.5.4 primitives for persistent DSA DCP1 monokernels.

Hardware target: MI455X (gfx1250), 256 CUs, Wave32, 320 KB LDS/CU.
Anti-hang guarantees:
  - active_workgroups_per_cu >= 1 verified before launch
  - private_segment_size == 0 (0 VGPR spills) verified from ELF metadata
  - bounded llvm.readsteadycounter watchdog + health abort word in every grid barrier
"""

from __future__ import annotations

import math
import re
import subprocess
import tempfile

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import tdm_ops_gfx1250 as tdm_ops
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import prefetch_kernel_code
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from vllm.models.minimax_m3.amd.specialized_decode.mono.residency import (
    active_workgroups_per_cu,
    code_object,
)

# Persistent execution geometry on MI455X gfx1250
BLOCKS = 256
WAVE = 32
WAVES = 8
THREADS = WAVES * WAVE  # 256 threads = 8 Wave32 waves/CTA
LDS_CAP_BYTES = 320 * 1024

# gfx1250 cache policy bits: SC1 = 16 (device scope, coherent across XCDs)
CPOL_DEV = 16
CUT = 255  # pieces of L1b, see mk_cut.py
CPOL_NT = 1  # th:TH_LOAD_NT (nontemporal streaming for weights read once on gfx1250)
CPOL_HT = 2  # th:TH_LOAD_HT (high-temporal pin for small reused activations on gfx1250)

# Watchdog timeout: 2.0 seconds at 100 MHz steady counter
WAIT_TICKS = 200_000_000

# A realtime clock read is a message to the sequencer. When every waiting workgroup sends one at the
# start of its wait, other workgroups can be delayed. 1 = first read only after 256 polls. No gain on DSA.
LAZY_CLOCK = 0

# Prefetch the kernel's code at entry. The three launches together exceed the 64 KB instruction cache,
# but the executed paths mostly stay resident: bit 1 alone evicts L2 (+3.6 us). Bit 0 = L1a, 1 = L1b, 2 = L2.
INST_PREFETCH = 7

# Control buffer layout (int32 words, allocated zeroed once):
#   [0]      = epoch (incremented by CTA 0 after barrier 0)
#   [1..28]  = grid barrier arrival counters (slots 0..27)
#   [30]     = health abort word (0 = ok, 1 = watchdog timeout)
#   [31]     = refine_flag (non-zero if any row needs multi-CTA radix pass)
#   [32..159]= split-K arrival counters (up to 128 tiles, monotonic)
CTRL_EPOCH = 0
CTRL_BAR0 = 1
CTRL_REF_EPOCH = 29
CTRL_HEALTH = 30
CTRL_REFINE = 31
CTRL_SK0 = 32
CTRL_SK_F512 = 256  # 167 N-tiles (256..422) for stage_w_front BN=32 SK=3 at grid=512
CTRL_SK_O512 = 448  # 224 N-tiles (448..671) for stage_o_proj BN=32 SK=2 at grid=512
CTRL_ROW_TAG = 704  # L1b only, 16 rows x {threshold, launch tag}: one 128-byte line
CTRL_L2_TAG = 768  # L2 only: launch tags of the MLA splits, 16 rows x 64 splits
CTRL_ROW_COPY = 1280  # L1b only: 8 copies of the row thresholds, one 128-byte line per chip column (workgroup & 7)
CTRL_WORDS = 1792

# K3.1 TP4 DCP1 model constants
HIDDEN = 7168
N_HEADS = 24
LQ = 1536
KV_LORA = 512
QK_NOPE = 128
QK_ROPE = 64
V_DIM = 128
Q_DIM = QK_NOPE + QK_ROPE  # 192
IDX_H = 32
IDX_D = 128
IDX_PAGE = 64
TOPK = 2048
FRONT_N = LQ + KV_LORA + QK_ROPE + N_HEADS * V_DIM + IDX_D + IDX_H  # 5344
MID_N = N_HEADS * Q_DIM + IDX_H * IDX_D  # 8704
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453

_XOR16_SEL_LO = 0x76543210
_XOR16_SEL_HI = 0xFEDCBA98 - (1 << 32)


def traced(fn):
    """Apply FlyDSL AST rewriting to a helper containing dynamic control flow."""
    return ASTRewriter.transform(fn)


def i32(v):
    return fx.Int32(v)


def u32(v):
    return fx.Uint32(v)


def i64(v):
    return fx.Int64(v)


def f32(v):
    return fx.Float32(v)


def uni(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v).ir_value()))


def uni64(v):
    v = fx.Int64(v)
    lo = uni(fx.Int32(v & fx.Int64(0xFFFFFFFF)))
    hi = uni(fx.Int32(v >> 32))
    return (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def rsrc(addr, nbytes=None):
    if nbytes is None:
        return bo.create_buffer_resource_from_addr(uni64(addr))
    return bo.create_buffer_resource_from_addr(uni64(addr), num_records_bytes=nbytes)


def gptr_i32(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), fx.Int64(addr)
    )


def gptr_i64(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i64, fx.AddressSpace.Global, 8), fx.Int64(addr)
    )


def lds_ptr(base_i32, byte_off, elem_ty=None, align=4):
    if elem_ty is None:
        elem_ty = T.i32
    return fx.inttoptr(
        fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align),
        fx.Int32(base_i32) + fx.Int32(byte_off),
    )


def lds_ld_i32(base_i32, byte_off):
    return fx.Int32(fx.ptr_load(lds_ptr(base_i32, byte_off, T.i32, 4)))


def lds_st_i32(base_i32, byte_off, val):
    fx.ptr_store(fx.Int32(val), lds_ptr(base_i32, byte_off, T.i32, 4))


def lds_ld_f32(base_i32, byte_off):
    return fx.Float32(fx.ptr_load(lds_ptr(base_i32, byte_off, T.f32, 4)))


def lds_st_f32(base_i32, byte_off, val):
    fx.ptr_store(fx.Float32(val), lds_ptr(base_i32, byte_off, T.f32, 4))


def lds_ld_v4i32(base_i32, byte_off):
    return Vec(
        fx.ptr_load(lds_ptr(base_i32, byte_off, T.i32, 16), result_type=T.vec(4, T.i32))
    )


def lds_st_v4i32(base_i32, byte_off, val):
    fx.ptr_store(val, lds_ptr(base_i32, byte_off, T.i32, 16))


def lds_ld_v2i32(base_i32, byte_off):
    return Vec(
        fx.ptr_load(lds_ptr(base_i32, byte_off, T.i32, 8), result_type=T.vec(2, T.i32))
    )


def lds_st_v2i32(base_i32, byte_off, val):
    fx.ptr_store(val, lds_ptr(base_i32, byte_off, T.i32, 8))


def lds_atomic_add_i32(base_i32, byte_off, val):
    return fx.Int32(
        fx.atomic_add(
            lds_ptr(base_i32, byte_off, T.i32, 4),
            fx.Int32(val),
            syncscope="workgroup",
            ordering=fx.AtomicOrdering.Monotonic,
        )
    )


def now64():
    """gfx1250 100 MHz constant-rate device clock (s_sendmsg_rtn_b64 REALTIME)."""
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.readsteadycounter", [], [], []))


# Stage-timing probes for profiling builds. PROBE_ADDR == 0 compiles them out completely.
PROBE_ADDR = 0
PROBE_MASK = -1  # bit k: slot k is compiled in
PROBE_REAL0 = 0  # also store realtime at kernel entry (clock calibration), 2 = store the hardware ID instead
_PROBE_CTX = {}


@traced
def _probe_store(idx, lane, with_real: bool):
    if lane == fx.Int32(0):
        c = fx.Int64(llvm.call_intrinsic(T.i64, "llvm.readcyclecounter", [], [], []))
        r = fx.Int64(0)
        if const_expr(with_real):
            if const_expr(with_real is True or PROBE_REAL0 != 2):
                r = now64()
            else:
                # WAVE_HW_ID1: wave, SIMD, WGP, SA and SE of this wave.
                r = fx.Int64(
                    fx.Int32(
                        llvm.call_intrinsic(
                            T.i32,
                            "llvm.amdgcn.s.getreg",
                            [fx.Int32(23 | (31 << 11)).ir_value()],
                            [],
                            [],
                        )
                    )
                )
        mask = fx.Int64(0xFFFFFFFF)
        v = Vec.from_elements(
            [
                fx.Int32(c & mask),
                fx.Int32(c >> 32),
                fx.Int32(r & mask),
                fx.Int32(r >> 32),
            ],
            fx.Int32,
        )
        bo.buffer_store(
            v, rsrc(fx.Int64(PROBE_ADDR)), idx * fx.Int32(4), cache_modifier=CPOL_DEV
        )


def probe(slot: int, with_real: bool = False):
    """Record this wave's shader cycle counter for stage `slot` (slot 31 also stores realtime)."""
    if PROBE_ADDR == 0:
        return
    c = _PROBE_CTX
    slot = c.get("remap", {}).get(slot, slot) if slot < 100 else slot - 100
    if not (PROBE_MASK >> slot) & 1 and slot not in (0, 31):
        return
    idx = (
        (fx.Int32(c["kid"] * 32 + slot) * fx.Int32(512) + c["bid"]) * fx.Int32(8)
    ) + c["wave"]
    _probe_store(idx, c["lane"], with_real)


def probe_begin(kid: int, bid, wave, lane):
    if PROBE_ADDR == 0:
        return
    _PROBE_CTX.update(kid=kid, bid=bid, wave=wave, lane=lane)
    probe(0, with_real=int(PROBE_REAL0))


def probe_remap(slots=None):
    """Stamp slot k as slots[k] from here on (a stage that has moved into another launch)."""
    _PROBE_CTX["remap"] = slots or {}


# Kernel arguments arrive in SGPRs instead of being loaded at entry (0.3 to 0.5 us per launch).
# Same bits as INST_PREFETCH.
KERNARG_PRELOAD = 7


def compile_launch(kid: int, launch, *args):
    hints = {}
    if (KERNARG_PRELOAD >> kid) & 1:
        hints["llvm_options"] = {
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 32,
        }
    with CompilationContext.compile_hints(hints):
        return flyc.compile(launch, *args, compile_only=True)


def prefetch_code(kid: int):
    if (INST_PREFETCH >> kid) & 1:
        prefetch_kernel_code(WAVES)


def code_label(name: str):
    """Mark a position in the emitted code (see `prefetch_code_range`). Each name is used once."""
    llvm.inline_asm(None, [], f".Lk3_{name}:", "", has_side_effects=True)


def prefetch_code_range(name: str, wave, again: str = ""):
    if (
        CUT & {"kvrec": 16, "pairs": 8, "l2att": 64, "l2late": 64, "l2red": 128}[name]
    ):  # the code of a piece that is cut out has no labels
        _prefetch_code_range(name, wave, again)


@traced
def _prefetch_code_range(name: str, wave, again: str = ""):
    """Prefetch the code between labels `name`_beg and `name`_end into the instruction cache, 4 KiB per
    wave (at most 32 KiB). For code that runs once per launch, where every line would miss in turn."""
    asm = lambda ty, text: (
        llvm.InlineAsmOp(
            res=ty,
            operands_=[],
            asm_string=text,
            constraints="=s",
            has_side_effects=True,
            is_align_stack=False,
        ).res
    )
    # s_prefetch_inst is a no-op unless MODE.SCALAR_PREFETCH_EN (bit 24) is set.
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [fx.Int32(1 | (24 << 6)).ir_value(), fx.Int32(1).ir_value()],
        [],
        [],
    )
    pc = fx.Int64(asm(T.i64, f".Lk3_{name}_pf{again}:\ns_getpc_b64 $0")) - fx.Int64(4)
    beg = fx.Int32(asm(T.i32, f"s_mov_b32 $0, .Lk3_{name}_beg-.Lk3_{name}_pf{again}"))
    size = fx.Int32(asm(T.i32, f"s_mov_b32 $0, .Lk3_{name}_end-.Lk3_{name}_beg"))
    off = wave << fx.Int32(12)
    if off < size:
        lines = (size - off + fx.Int32(127)) >> fx.Int32(7)
        lines = (lines < fx.Int32(32)).select(lines, fx.Int32(32)) - fx.Int32(1)
        ptr = llvm.IntToPtrOp(
            llvm.PointerType.get(address_space=1),
            (pc + fx.Int64(beg) + fx.Int64(off)).ir_value(),
        ).result
        llvm.call_intrinsic(
            None, "llvm.amdgcn.s.prefetch.inst.p1", [ptr, lines.ir_value()], [], []
        )


def back_to_back_wmma():
    """Issue matrix products back to back (HW_REG_WAVE_SCHED_MODE bit 2), as aiter's gfx1250 GEMMs and hipBLASLt do."""
    llvm.inline_asm(
        None,
        [],
        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1",
        "",
        has_side_effects=True,
    )


def raw_barrier():
    """Workgroup LDS-only barrier (drains dscnt only, not global loads/stores)."""
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def _gload_agent(addr):
    return fx.Int32(
        fx.generic_load(
            gptr_i32(addr),
            dtype=fx.Int32,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope="agent",
            volatile=True,
        )
    )


def _gstore_agent(addr, val):
    fx.generic_store(
        gptr_i32(addr),
        fx.Int32(val),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="agent",
    )


@traced
def wait_grid_counter(ctrl_ptr, slot: int, target, tid, *, A_OWNER_ONLY: bool = False):
    """Wait for the producers' device-scope counter with the grid watchdog."""
    if const_expr(A_OWNER_ONLY):
        # Protect scratch reuse before the W_MID weight prefetch. Only
        # wave 0 reads Q. All waves rendezvous before consuming tiles.
        raw_barrier()
    if tid == fx.Int32(0):
        bar_addr = ctrl_ptr + fx.Int64((CTRL_BAR0 + slot) * 4)
        health_addr = ctrl_ptr + fx.Int64(CTRL_HEALTH * 4)
        cur = _gload_agent(bar_addr)
        if (cur - target) < fx.Int32(0):
            t0 = fx.Int64(0)
            if const_expr(not LAZY_CLOCK):
                t0 = now64()
            why = fx.Int32(0)
            poll = fx.Int32(0)
            while ((cur - target) < fx.Int32(0)) & (why == fx.Int32(0)):
                rocdl.s_sleep(1)
                cur = _gload_agent(bar_addr)
                poll = poll + fx.Int32(1)
                if (poll & fx.Int32(255)) == fx.Int32(0):
                    now = now64()
                    if const_expr(LAZY_CLOCK):
                        t0 = (poll == fx.Int32(256)).select(now, t0)
                    late = (now - t0) > fx.Int64(WAIT_TICKS)
                    bad = _gload_agent(health_addr) != fx.Int32(0)
                    why = bad.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
            if why == fx.Int32(1):
                _gstore_agent(health_addr, fx.Int32(1))
    if const_expr(not A_OWNER_ONLY):
        raw_barrier()


@traced
def grid_barrier(ctrl_ptr, slot: int, target, tid, bid, bump_epoch_gen=None):
    """Device-wide barrier across all co-resident CTAs with bounded watchdog.

    Drains all global stores before signaling arrival so every device-scope store
    (CPOL_DEV) made before this barrier is visible to every CTA after it.
    If `bump_epoch_gen` is given (typically on barrier 0 after all CTAs have read
    `gen`), CTA 0 thread 0 advances `ctrl[CTRL_EPOCH] = gen + 1` for the next replay.
    """
    rocdl.s_wait_storecnt(0)
    gpu.barrier()
    if tid == fx.Int32(0):
        bar_addr = ctrl_ptr + fx.Int64((CTRL_BAR0 + slot) * 4)
        _ = fx.atomic_add(gptr_i32(bar_addr), fx.Int32(1), syncscope="agent")
    wait_grid_counter(ctrl_ptr, slot, target, tid)
    if const_expr(bump_epoch_gen is not None):
        if (bid == fx.Int32(0)) & (tid == fx.Int32(0)):
            bo.buffer_store(
                bump_epoch_gen + fx.Int32(1),
                rsrc(ctrl_ptr),
                fx.Int32(CTRL_EPOCH),
                cache_modifier=CPOL_DEV,
            )


def xor16_f32(val):
    sel_lo = fx.Int32(_XOR16_SEL_LO).ir_value()
    sel_hi = fx.Int32(_XOR16_SEL_HI).ir_value()
    src = fx.Float32(val).ir_value()
    return fx.Float32(rocdl.permlanex16(T.f32, src, src, sel_lo, sel_hi, False, False))


def xor16_i32(val):
    sel_lo = fx.Int32(_XOR16_SEL_LO).ir_value()
    sel_hi = fx.Int32(_XOR16_SEL_HI).ir_value()
    src = fx.Int32(val).ir_value()
    return fx.Int32(rocdl.permlanex16(T.i32, src, src, sel_lo, sel_hi, False, False))


def wave_sum_f32(v):
    v = fx.Float32(v)
    for off in (16, 8, 4, 2, 1):
        v = v + v.shuffle_xor(off, WAVE)
    return v


def wave_max_f32(v):
    v = fx.Float32(v)
    for off in (16, 8, 4, 2, 1):
        v = v.maximumf(v.shuffle_xor(off, WAVE))
    return v


def wave_sum_i32(v):
    v = fx.Int32(v)
    for off in (16, 8, 4, 2, 1):
        v = v + v.shuffle_xor(off, WAVE)
    return v


def wave_ballot_scan(pred_bool):
    """Wave32 exclusive prefix sum of boolean predicate + total count (4 insts)."""
    mask = fx.Uint32(rocdl.ballot(T.i32, fx.Boolean(pred_bool).ir_value()))
    rank = fx.Int32(rocdl.mbcnt_lo(T.i32, mask.ir_value(), fx.Int32(0).ir_value()))
    cnt = fx.Int32(fx.ctpop(mask))
    return rank, cnt


def hw_exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, fx.Float32(x).ir_value()))


def hw_rcp(x):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.rcp.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def hw_rsq(x):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.rsq.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def hw_log2(x):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.log.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def bf16_pair_i32(a, b):
    """Pack two f32 values into one i32 holding (bf16(a), bf16(b))."""
    return (
        Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )


def bf_lo(w):
    return (fx.Int32(w) << fx.Int32(16)).bitcast(fx.Float32)


def bf_hi(w):
    return (fx.Int32(w) & fx.Int32(-65536)).bitcast(fx.Float32)


def fp32_to_sort_key(x):
    """Exact bijective uint32 order key matching aiter topk_decode._key:
    -0.0 < +0.0, every NaN maps to 0xFFFFFFFF."""
    b = fx.Float32(x).bitcast(fx.Uint32)
    sgn = fx.Uint32(b.bitcast(fx.Int32) >> fx.Int32(31)) | fx.Uint32(0x80000000)
    k = b ^ sgn
    is_nan = (b & fx.Uint32(0x7FFFFFFF)) > fx.Uint32(0x7F800000)
    return is_nan.select(fx.Uint32(0xFFFFFFFF), k)


def sort_key_to_fp32(k):
    """Inverse of fp32_to_sort_key for non-NaN keys."""
    ku = fx.Uint32(k)
    pos = ku >= fx.Uint32(0x80000000)
    bits = pos.select(ku ^ fx.Uint32(0x80000000), ku ^ fx.Uint32(0xFFFFFFFF))
    return bits.bitcast(fx.Float32)


def wave_min_u32(v):
    v = fx.Uint32(v)
    for off in (16, 8, 4, 2, 1):
        o = v.bitcast(fx.Int32).shuffle_xor(off, WAVE).bitcast(fx.Uint32)
        v = (o < v).select(o, v)
    return v


def wave_max_u32(v):
    v = fx.Uint32(v)
    for off in (16, 8, 4, 2, 1):
        o = v.bitcast(fx.Int32).shuffle_xor(off, WAVE).bitcast(fx.Uint32)
        v = (o > v).select(o, v)
    return v


def quant_mxfp4_pair_e2m1(v0, v1, inv_scale):
    """Quantize two f32 values to a byte (low nibble = v0, high nibble = v1),
    exact match to fp4_indexer._quantize (round ties to even)."""

    def _code(x):
        a = fx.Float32(fmath.absf(x))
        c = (a > fx.Float32(0.25)).select(fx.Int32(1), fx.Int32(0))
        c = c + (a >= fx.Float32(0.75)).select(fx.Int32(1), fx.Int32(0))
        c = c + (a > fx.Float32(1.25)).select(fx.Int32(1), fx.Int32(0))
        c = c + (a >= fx.Float32(1.75)).select(fx.Int32(1), fx.Int32(0))
        c = c + (a > fx.Float32(2.5)).select(fx.Int32(1), fx.Int32(0))
        c = c + (a >= fx.Float32(3.5)).select(fx.Int32(1), fx.Int32(0))
        c = c + (a > fx.Float32(5.0)).select(fx.Int32(1), fx.Int32(0))
        neg = (x < fx.Float32(0.0)) & (c != fx.Int32(0))
        return c | neg.select(fx.Int32(8), fx.Int32(0))

    c0 = _code(fx.Float32(v0) * inv_scale)
    c1 = _code(fx.Float32(v1) * inv_scale)
    return c0 | (c1 << fx.Int32(4))


def mxfp4_scale_from_amax(amax_f32):
    """Exact match to fp4_indexer._quantize UE8M0 exponent & inverse scale."""
    sc = fx.Float32(amax_f32) * fx.Float32(1.0 / 6.0)
    sc = sc.maximumf(fx.Float32(1.0e-4))
    bits = sc.bitcast(fx.Int32)
    bump = ((bits & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
    exp = ((bits >> fx.Int32(23)) & fx.Int32(255)) + bump
    exp = (exp < fx.Int32(254)).select(exp, fx.Int32(254))
    inv_sc = ((fx.Int32(254) - exp) << fx.Int32(23)).bitcast(fx.Float32)
    return exp, inv_sc


def mxfp8_scale_from_amax(amax_f32):
    """Exact match to _mxfp8_quant_op / pa_decode_sparse_fp8._q_pack UE8M0 scale."""
    bits = fx.Float32(amax_f32).bitcast(fx.Int32)
    # Round up at mantissa bit 21 -> power-of-two exponent, subtract 8 (256/512 range)
    p2_bits = (bits + fx.Int32(0x200000)) & fx.Int32(0x7F800000)
    e_raw = (p2_bits >> fx.Int32(23)) - fx.Int32(127) - fx.Int32(8)
    # Handle zero amax -> e = -127 (exp byte = 0)
    e_clamped = (e_raw < fx.Int32(-127)).select(
        fx.Int32(-127), (e_raw > fx.Int32(127)).select(fx.Int32(127), e_raw)
    )
    e_byte = (amax_f32 == fx.Float32(0.0)).select(
        fx.Int32(0), e_clamped + fx.Int32(127)
    )
    # inv_scale = 2^(-e) = exp_byte (254 - e_byte) for e_byte in [1..254]
    inv_e = (e_byte == fx.Int32(0)).select(fx.Int32(127), fx.Int32(254) - e_byte)
    inv_sc = (inv_e << fx.Int32(23)).bitcast(fx.Float32)
    return e_byte, inv_sc


def divmod_2560(pos_i32):
    """Exact (pos // 2560, pos % 2560) for non-negative int32 pos < 2^31 in 4 VALU insts.
    2560 = 5 * 512; mul_hi(q512, 0xCCCCCCCD) >> 2 == q512 // 5."""
    q512 = fx.Uint32(pos_i32) >> fx.Uint32(9)
    # 64-bit multiply high via Int64 (compiles to v_mul_hi_u32 on gfx1250!)
    prod = fx.Uint64(q512) * fx.Uint64(0xCCCCCCCD)
    blk = fx.Int32(fx.Uint32(prod >> fx.Uint64(34)))
    off = fx.Int32(pos_i32) - blk * fx.Int32(2560)
    return blk, off


def divmod_2304(pos_i32):
    """Exact (pos // 2304, pos % 2304) for non-negative int32 pos < 2^31.
    2304 = 9 * 256; ceil(2^35 / 9) = 0xE38E38E4 -> (mulhi(q256, 0xE38E38E4) >> 3) == q256 // 9."""
    q256 = fx.Uint32(pos_i32) >> fx.Uint32(8)
    prod = fx.Uint64(q256) * fx.Uint64(0xE38E38E4)
    blk = fx.Int32(fx.Uint32(prod >> fx.Uint64(35)))
    off = fx.Int32(pos_i32) - blk * fx.Int32(2304)
    return blk, off


def divmod_block_size(pos_i32, bs: int):
    """Compile-time specialized exact (pos // bs, pos % bs) for 2560, 2304, pow2, or arbitrary bs."""
    if bs == 2560:
        return divmod_2560(pos_i32)
    if bs == 2304:
        return divmod_2304(pos_i32)
    if bs & (bs - 1) == 0:
        sh = bs.bit_length() - 1
        blk = fx.Int32(fx.Uint32(pos_i32) >> fx.Uint32(sh))
        off = fx.Int32(pos_i32) & fx.Int32(bs - 1)
        return blk, off
    blk = fx.Int32(fx.Uint32(pos_i32) // fx.Uint32(bs))
    off = fx.Int32(pos_i32) - blk * fx.Int32(bs)
    return blk, off


@traced
def bf16_gemm_tdm_loop(
    lds_base_i32,
    a_ptr,
    b_ptr,
    m_rows,
    n_cols,
    k_total,
    a_stride,
    b_stride,
    m_start,
    n_start,
    k_start,
    k_len,
    wave,
    lane,
    *,
    BM: int,
    BN: int,
    BK: int,
    NUM_STAGES: int,
    N_WAVES: int,
    K_WAVES: int,
    BULK_MID: bool = False,
    FILL_A=None,
):
    """Reusable hardware-TDM multi-buffered BF16 WMMA (16x16x32) GEMM inner loop.

    Computes C[BM, BN] = A[BM, k_len] @ B[BN, k_len]^T (both K-contiguous bf16).
    Uses transposed WMMA `fx.gemm(mma, acc, b_frag, a_frag, acc)` so each lane holds
    row = lane % 16, cols = (lane // 16) * 8 + [0..7] (contiguous 8-element slices!).

    8 waves = N_WAVES x K_WAVES:
      wave_n = wave % N_WAVES, wave_k = wave // N_WAVES
    Returns list of `m_tiles * n_tiles_per_wave` Vec(8, f32) accumulators (before K_WAVES reduction).
    """
    assert N_WAVES * K_WAVES == WAVES
    assert BM % 16 == 0 and BN % (N_WAVES * 16) == 0 and BK % (K_WAVES * 32) == 0
    assert NUM_STAGES >= 1
    m_tiles = BM // 16
    n_tiles_w = BN // (N_WAVES * 16)
    k_steps_w = BK // (K_WAVES * 32)
    lds_pad = 8  # 16 bytes pad per row to avoid LDS bank conflicts
    a_pitch = BK + lds_pad  # in bf16 elements
    b_pitch = BK + lds_pad
    a_stage_bytes = BM * a_pitch * 2
    b_stage_bytes = BN * b_pitch * 2
    stage_bytes = ((a_stage_bytes + b_stage_bytes + 255) // 256) * 256
    assert NUM_STAGES * stage_bytes <= LDS_CAP_BYTES

    lane16 = lane % fx.Int32(16)
    half = lane // fx.Int32(16)
    wave_n = wave % fx.Int32(N_WAVES)
    wave_k = wave // fx.Int32(N_WAVES)

    bf16_ptr_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    lds_bf16_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16)

    def _stage_a_addr(s):
        return fx.Int32(lds_base_i32) + fx.Int32(s) * fx.Int32(stage_bytes)

    def _stage_b_addr(s):
        return _stage_a_addr(s) + fx.Int32(a_stage_bytes)

    def issue_stage(s, k_off_elems):
        if wave == fx.Int32(0):
            a_gaddr = fx.Int64(a_ptr) + (
                fx.Int64(m_start) * fx.Int64(a_stride) + fx.Int64(k_off_elems)
            ) * fx.Int64(2)
            g_view = fx.Tensor(
                fx.make_view(
                    fx.inttoptr(bf16_ptr_ty, a_gaddr),
                    fx.make_layout((BM, BK), (a_stride, 1)),
                )
            )
            l_view = fx.Tensor(
                fx.make_view(
                    fx.inttoptr(lds_bf16_ty, _stage_a_addr(s)),
                    fx.make_layout((BM, BK), (a_pitch, 1)),
                )
            )
            desc = tdm_ops.make_tensor_descriptor_2d(
                global_ptr=g_view,
                lds_memref=l_view,
                global_offset=(0, 0),
                tensor_shape=(BM, BK),
                strides=(a_stride, 1),
                tile_shape=(BM, BK),
                elem_bytes=2,
                pad_interval=BK,
                pad_amount=lds_pad,
                num_warps=1,
                oob_outer_bound=fx.max(
                    fx.Int32(0), fx.Int32(m_rows) - fx.Int32(m_start)
                ),
                oob_inner_bound=fx.max(
                    fx.Int32(0), fx.Int32(k_total) - fx.Int32(k_off_elems)
                ),
            )
            tdm_load_2d_vnop(desc, cache_policy=CPOL_HT)
        b_owner = (
            ((wave > fx.Int32(0)) & (wave < fx.Int32(7)))
            if BULK_MID
            else wave == fx.Int32(1)
        )
        if b_owner:
            b_gaddr = fx.Int64(b_ptr) + (
                fx.Int64(n_start) * fx.Int64(b_stride) + fx.Int64(k_off_elems)
            ) * fx.Int64(2)
            g_view = fx.Tensor(
                fx.make_view(
                    fx.inttoptr(bf16_ptr_ty, b_gaddr),
                    fx.make_layout((BN, BK), (b_stride, 1)),
                )
            )
            l_view = fx.Tensor(
                fx.make_view(
                    fx.inttoptr(lds_bf16_ty, _stage_b_addr(s)),
                    fx.make_layout((BN, BK), (b_pitch, 1)),
                )
            )
            desc = tdm_ops.make_tensor_descriptor_2d(
                global_ptr=g_view,
                lds_memref=l_view,
                global_offset=(0, 0),
                tensor_shape=(BN, BK),
                strides=(b_stride, 1),
                tile_shape=(BN, BK),
                elem_bytes=2,
                pad_interval=BK,
                pad_amount=lds_pad,
                num_warps=1,
                oob_outer_bound=fx.max(
                    fx.Int32(0), fx.Int32(n_cols) - fx.Int32(n_start)
                ),
                oob_inner_bound=fx.max(
                    fx.Int32(0), fx.Int32(k_total) - fx.Int32(k_off_elems)
                ),
            )
            tdm_load_2d_vnop(desc, cache_policy=CPOL_NT)

    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    accs = [
        fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(m_tiles * n_tiles_w)
    ]
    for cf in accs:
        cf.store(Vec.filled(8, 0.0, fx.Float32))

    k_wave_base_bytes = wave_k * fx.Int32(k_steps_w * 32 * 2) + half * fx.Int32(16)
    a_lane_off = lane16 * fx.Int32(a_pitch * 2) + k_wave_base_bytes
    b_lane_off = (wave_n * fx.Int32(n_tiles_w * 16) + lane16) * fx.Int32(
        b_pitch * 2
    ) + k_wave_base_bytes

    def load_frag(base_bytes, lane_off, tile_idx, row_pitch_bytes, ks):
        off = fx.Int32(tile_idx * 16 * row_pitch_bytes) + fx.Int32(ks * 64)
        lo = lds_ld_v4i32(base_bytes + lane_off, off)
        hi = lds_ld_v4i32(base_bytes + lane_off, off + fx.Int32(32))
        v8_i32 = lo.shuffle(hi, list(range(8)))
        frag = fx.make_rmem_tensor(16, fx.BFloat16)
        frag.store(v8_i32.bitcast(fx.BFloat16))
        return frag

    def compute_stage(s):
        sa = _stage_a_addr(s)
        sb = _stage_b_addr(s)
        for ks in range_constexpr(k_steps_w):
            a_frags = [
                load_frag(sa, a_lane_off, mi, a_pitch * 2, ks)
                for mi in range_constexpr(m_tiles)
            ]
            for ni in range_constexpr(n_tiles_w):
                b_frag = load_frag(sb, b_lane_off, ni, b_pitch * 2, ks)
                for mi in range_constexpr(m_tiles):
                    cf = accs[mi * n_tiles_w + ni]
                    fx.gemm(mma, cf, b_frag, a_frags[mi], cf)

    n_ktiles = fx.Int32(k_len) // fx.Int32(BK)
    if const_expr(BULK_MID):
        # All six W_MID tiles fit. Waves 1..6 prefetch one weight
        # tile each while wave 0 waits for Q, then stages all six A
        # tiles. This is the first consumer barrier after the Q wait.
        assert BM == 16 and BK == 256 and NUM_STAGES == LQ // BK == 6
        if const_expr(FILL_A is not None):
            # The caller waits for Q and writes all six A tiles into LDS.
            if (wave > fx.Int32(0)) & (wave < fx.Int32(7)):
                issue_stage(wave - fx.Int32(1), (wave - fx.Int32(1)) * fx.Int32(BK))
            FILL_A(_stage_a_addr, a_pitch)
        elif wave == fx.Int32(0):
            ta = fx.Int32(0)
            while ta < fx.Int32(6):
                issue_stage(ta, ta * fx.Int32(BK))
                ta = ta + fx.Int32(1)
        else:
            issue_stage(wave - fx.Int32(1), (wave - fx.Int32(1)) * fx.Int32(BK))
        tdm_ops.tensor_wait(0)
        raw_barrier()
        t = fx.Int32(0)
        while t < fx.Int32(6):
            compute_stage(t)
            t = t + fx.Int32(1)
    elif const_expr(NUM_STAGES == 1):
        kt = fx.Int32(0)
        while kt < n_ktiles:
            issue_stage(fx.Int32(0), fx.Int32(k_start) + kt * fx.Int32(BK))
            if (wave == fx.Int32(0)) | (wave == fx.Int32(1)):
                tdm_ops.tensor_wait(0)
            raw_barrier()
            compute_stage(fx.Int32(0))
            raw_barrier()
            kt = kt + fx.Int32(1)
    elif const_expr(NUM_STAGES >= 3):
        # Compact 1-barrier ring pipeline (dynamic prologue & tail -> 4x smaller I-cache footprint!)
        pre = NUM_STAGES - 1
        p = fx.Int32(0)
        while p < fx.Int32(pre):
            issue_stage(p, fx.Int32(k_start) + p * fx.Int32(BK))
            p = p + fx.Int32(1)
        main_end = n_ktiles - fx.Int32(pre)
        kt = fx.Int32(0)
        while kt < main_end:
            if (wave == fx.Int32(0)) | (wave == fx.Int32(1)):
                tdm_ops.tensor_wait(pre - 1)
            raw_barrier()
            issue_stage(
                (kt + fx.Int32(pre)) % fx.Int32(NUM_STAGES),
                fx.Int32(k_start) + (kt + fx.Int32(pre)) * fx.Int32(BK),
            )
            compute_stage(kt % fx.Int32(NUM_STAGES))
            kt = kt + fx.Int32(1)
        # Compact dynamic tail: single tensor_wait(0) + 1 copy of compute_stage (saves ~40 KB I-cache!)
        if (wave == fx.Int32(0)) | (wave == fx.Int32(1)):
            tdm_ops.tensor_wait(0)
        raw_barrier()
        tail = fx.Int32(0)
        while tail < fx.Int32(pre):
            compute_stage((main_end + tail) % fx.Int32(NUM_STAGES))
            tail = tail + fx.Int32(1)
    else:
        # NUM_STAGES == 2 double-buffer (needs 2 barriers/tile to avoid overwriting in-use slot)
        issue_stage(fx.Int32(0), fx.Int32(k_start))
        main_end = n_ktiles - fx.Int32(1)
        kt = fx.Int32(0)
        while kt < main_end:
            issue_stage(
                (kt + fx.Int32(1)) % fx.Int32(2),
                fx.Int32(k_start) + (kt + fx.Int32(1)) * fx.Int32(BK),
            )
            if (wave == fx.Int32(0)) | (wave == fx.Int32(1)):
                tdm_ops.tensor_wait(1)
            raw_barrier()
            compute_stage(kt % fx.Int32(2))
            raw_barrier()
            kt = kt + fx.Int32(1)
        if (wave == fx.Int32(0)) | (wave == fx.Int32(1)):
            tdm_ops.tensor_wait(0)
        raw_barrier()
        compute_stage(main_end % fx.Int32(2))

    # Ensure all waves finish reading LDS before caller reuses lds_base for K-reduction
    raw_barrier()
    return [Vec(cf.load()) for cf in accs]


def inspect_elf(compiled, kernel_name: str, threads: int) -> dict:
    """Inspect compiled FlyDSL ELF: occupancy, VGPRs, SGPRs, spills, LDS."""
    occ = active_workgroups_per_cu(compiled, kernel_name, threads)
    elf = code_object(compiled._keepalive._ir_text)
    with tempfile.NamedTemporaryFile(suffix=".co", delete=True) as f:
        f.write(elf)
        f.flush()
        notes = subprocess.check_output(
            ["llvm-readobj", "--notes", f.name], stderr=subprocess.DEVNULL, text=True
        )
    vgpr = re.search(r"\.vgpr_count:\s*(\d+)", notes)
    sgpr = re.search(r"\.sgpr_count:\s*(\d+)", notes)
    spill = re.search(r"\.private_segment_fixed_size:\s*(\d+)", notes)
    lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", notes)
    return {
        "occ": occ,
        "vgpr": int(vgpr.group(1)) if vgpr else -1,
        "sgpr": int(sgpr.group(1)) if sgpr else -1,
        "spill": int(spill.group(1)) if spill else -1,
        "lds": int(lds.group(1)) if lds else -1,
    }


def check_residency_and_spills(compiled, kernel_name: str, threads: int) -> dict:
    """Mandatory anti-hang check BEFORE launching any persistent kernel."""
    info = inspect_elf(compiled, kernel_name, threads)
    if info["occ"] < 1:
        raise RuntimeError(
            f"REFUSED persistent launch of {kernel_name}: "
            f"active_workgroups_per_cu={info['occ']} < 1 ({info})"
        )
    if info["spill"] != 0:
        raise RuntimeError(
            f"REFUSED persistent launch of {kernel_name}: "
            f"private_segment_fixed_size={info['spill']} != 0 ({info})"
        )
    return info


_TDM_POLICY = {0: "", 1: " th:TH_LOAD_NT", 2: " th:TH_LOAD_HT", 16: " scope:SCOPE_DEV"}


def _tdm_guarded(groups, cache_policy: int = 0):
    """tensor_load_to_lds that survives a queue stop: a context save can drop a load that was already issued (gfx12.1 erratum).
    The wave sees the stop as a gap of 2^18 cycles or more in the 64-bit clock around the load and loads again, at most 4 times."""
    n = len(groups)
    rocdl.sched_barrier(0)
    llvm.InlineAsmOp(
        res=ir.Type.parse("!llvm.struct<(i64, i32)>"),
        operands_=[_ir_of(g) for g in groups],
        asm_string="""s_wait_tensorcnt 10
s_mov_b32 $1, 4
s_get_shader_cycles_u64 $0
.Ltdm_again${:uid}:
tensor_load_to_lds """
        + ", ".join(f"${k + 2}" for k in range(n))
        + _TDM_POLICY[int(cache_policy)]
        + """
v_nop
s_get_shader_cycles_u64 vcc
s_sub_nc_u64 $0, vcc, $0
s_lshr_b64 $0, $0, 18
s_cbranch_scc0 .Ltdm_done${:uid}
s_wait_tensorcnt 0
s_mov_b64 $0, vcc
s_sub_co_i32 $1, $1, 1
s_cmp_lg_u32 $1, 0
s_cbranch_scc1 .Ltdm_again${:uid}
.Ltdm_done${:uid}:""",
        constraints="=&s,=&s," + "s," * n + "~{vcc},~{scc},~{memory}",
        has_side_effects=True,
    )
    rocdl.sched_barrier(0)


def _ir_of(v):
    while not isinstance(v, ir.Value):
        v = (
            v.ir_value()
            if hasattr(v, "ir_value")
            else v._value
            if hasattr(v, "_value")
            else v.value
        )
    return v


def tdm_load_2d_vnop(desc, cache_policy: int = 0):
    """2D tensor load with the guard."""
    _tdm_guarded([desc.dgroup0, desc.dgroup1], cache_policy)


def tdm_gather_vnop(desc, dgroup4):
    """Gather tensor load with the guard."""
    _tdm_guarded([desc.dgroup0, desc.dgroup1, desc.dgroup2, desc.dgroup3])
