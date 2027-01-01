# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent single-launch Kimi K3 MoE for gfx1250.

The 256 resident workgroups each have 16 wave32 waves. With TP4 and the
K2 entry point a launch includes the attention output projection, its
rank-ordered BF16 reduction and AttnRes. The final reduction can also
prepare the next layer's normalized input.

The router selects 16 of 896 experts per row. Through 48 A8W4 rows it
compacts candidates in LDS using a lower bound on the cutoff. Overflows
use strict winners and expert-ID ordered ties, descending through at most
16 different keys if the strict set still exceeds the buffer. Through 32
rows the router can send expert IDs before normalizing their weights.
Wider batches use row-level publication.

For routed experts, W13 and W2 use direct vector loads. The first W13
loads overlap permutation of the token indices. Every W13 task publishes
a completion tag after all its stores have drained. Each DOWN workgroup
waits for only its own tile, and each combine wave waits for just the
DOWN workgroups that supplied its picks. DOWN work advances by 256
so the terminal task index recovers the original ticket modulo 256.

Keep the scalar accumulation order, the BF16 communication format and the
bounded synchronization checks when changing task assignment.
"""

import hashlib
import importlib.util
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import prefetch_kernel_code
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.tdm_prims import (
    tdm_group0,
    tdm_wait,
)
from aiter.ops.flydsl.kernels.quant_utils import (
    emit_cvt_scalef32_pk8_fp4_f32,
    emit_cvt_scalef32_pk8_fp8_f32,
    emit_mx_e8m0_scale,
)
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.typing import Int32, Int64, T, as_ir_value
from flydsl.expr.typing import Vector as Vec

from vllm.models.minimax_m3.amd.specialized_decode.mono.residency import (
    active_workgroups_per_cu,
    code_object,
)

# ---------------------------------------------------------------------------
# Model & Hardware constants (MI455X gfx1250, Kimi-K3.1-Pro TP4)
# ---------------------------------------------------------------------------
BLOCKS = 256
WAVES = 16
WAVE_SIZE = 32
THREADS = WAVES * WAVE_SIZE  # 512 threads/CTA = 16 Wave32 waves/CU = 4 waves/SIMD!
LDS_CAP_BYTES = 320 * 1024
# Pause before the front weight prefetch, in units of 64 clocks (60 = 1.6 us). The
# prefetch fills the memory queues and slows the polls for the attention packets.
FRONT_PREFETCH_DELAY = 0

H = 7168
LAT = 3584
NE = 896
TOPK = 16
SH_I = 1536
ROU_I = 768
UP_N = 1792
CORE_K = 3072  # 24 local heads x 128 head_dim (KDA & DSA TP4 o_proj input!)
TP4 = 4

LOG2E = 1.0 / math.log(2.0)
SITU_BETA = 4.0
SITU_LBETA = 25.0

# Verified gfx1250 CPol modifiers
CPOL_DEFAULT = 0
CPOL_NT = 1  # th:TH_LOAD_NT
CPOL_DEV = 16  # scope:SCOPE_DEV (L2 coherent across all 256 CUs)
CPOL_SYS = 24  # scope:SCOPE_SYS (XGMI coherent across TP4 GPUs)

# Bounded watchdog (~5 s at 100 MHz REALTIME clock)
WAIT_TICKS = 500_000_000
HEALTH_RECORD_WORDS = 8
HEALTH_WORDS = (BLOCKS + 1) * HEALTH_RECORD_WORDS

BF16_LDS_PAD = 8  # +16 B per row -> zero LDS bank conflicts on ds_load_b128
FRONT_HOLD = 2  # M<=8 front tiles that hold all of B before x arrives: 1 router, 2 latent, 4 shared
FRONT_AVEC = 1  # 1: with FRONT_HOLD, stream x with vector loads instead of TDM
FRONT_BURST = (
    3  # B tiles in flight while waiting for x with FRONT_HOLD, 0: all LDS slots
)
FRONT_ROWWAIT = 0  # 1: with FRONT_AVEC, each wave waits only for the x row it loads
FRONT_LAG = (
    0  # s_sleep units before the shared gate-up tiles read x, so the route goes first
)
UG_PRE = 4  # M<=8: W13 K-steps in flight per wave
ROUTE_FAST = 0  # M<=8 router tiles: 1 no store wait after the tagged partials, 2 load b_gate before x
FRONT_SLEEP = (
    0  # M<=8: s_sleep units between the attention packets and the front weight stream
)
DN_PRE = 4  # M<=8: W2 K-steps (of 6) in flight per wave
UG_ROLE = 0  # HALF & 2: lanes of the W13 and W2 tasks, 1 = in the order in which the front roles get the expert table, 2 = the same inside each chip column, columns in turn
UG_LATE = (
    1  # 1: M<=8 CTAs with a second front tile take the W13 lanes with the least work
)
W2_CODE_SKIP = 1  # M<=8: first 4 KiB code page the prefetch at the W2 entry fetches
W2_CODE_PAGES = 12  # M<=8: code pages it fetches, 0: none
TAIL_UP = (
    0  # M<=8: s_sleep units (64 clocks) before the up-proj CTAs stream their weights
)
TAIL_SD = 0  # M<=8: same for the shared-down CTAs that send no combine packets
DN_EARLY = 0  # 1: M<=8 W13's last K-steps issue the first W2 K-steps into the registers they free
DN_NULL = 0  # 1: M<=8 no empty prefetch after a workgroup's last W2 job
DN_CHAIN = 0  # 1: M<=8 a W2 job's last K-steps issue the next job's first K-steps
DN_LAG = 100  # M<=8: s_sleep units before workgroups without W13 work stream their W2 weights
PF_END = 6  # M<=8: 4 KiB code pages the final AttnRes CTAs fetch before their AR poll
PF_ROUTE = 6  # M<=8: code pages every CTA fetches before the x wait, from PF_ROUTE_SKIP pages after the route stage
PF_ROUTE_SKIP = -1
PF_TAIL = (
    0  # M<=8: code pages every CTA fetches after COMBINE, before the waits of the tail
)
RT_DELAY = 0  # test only: s_sleep units before the top-16 lanes start to select
RW_LAG = 0  # M<=8, test: s_sleep units before router tiles of workgroups with an o_proj tile start their weight stream
LAT_LAG = 0  # M<=8: s_sleep units before the latent tiles start their weight stream
SH_LAG = (
    40  # M<=8: s_sleep units before the shared gate/up tiles start their weight stream
)
SH_LAG0 = 120  # M<=8: same for the shared tiles of workgroups without phase 0 work
XS = 1  # M<=8: tiles that read x from a copy without zero pairs (zero = missing, no flag): 1 router, 2 latents, 4 shared, 8 no normal copy
SH_BURST = 0  # like FRONT_BURST, for shared tiles that hold all weights before x (FRONT_HOLD & 4), 0 = same
SH_LATE = 0  # M<=8: 1 = shared tiles raise their flag after the ids are in
XT = 0  # needs XS & 1: 1 = readers of the direct x copy first wait for a small row tag, 8 copies (one per chip column), written behind the data without a store wait
XT_STRIDE = 4352  # bytes between two copies of the row tags
EFS = 3  # M<=8, HALF & 2: weight tiles router and latent workgroups request right after the last o_proj product
AR1_FIRST = 1  # M<=8: 1 = AttnRes 1 starts in front of the wait for the generation and the peer table
AR1_PEEK = 1  # M<=8: first look at the packets, 0 = behind the block sums, 1 = behind the sums of four blocks, 2 = with the inputs
PREMIX = 1  # AttnRes with 1 to 8 blocks: 1 = add up the blocks before the packets are in, one sum over the waves behind them
XC2 = 1  # M<=8, A4W4: 1 = latent tiles read x without a flag from a second copy without zero pairs, so that they do not poll the lines of the router tiles
UP_LOAD_FIRST = 1  # merged launches: 1 = the up workgroups ask for the first KDA weights in LDS in front of their packets
UP_SEND_FIRST = 1  # merged launches: 1 = up projection packets go out before the KDA weights in VGPRs move to LDS
FLIP_REARM_LATE = 1  # merged launches: 1 = the final AttnRes empties the packet slots after the x flag of the KDA, not in front of the AttnRes
OP_SEND_WAVE = 14  # M<=8: first of the two waves that send the o_proj packets. Not 0 or 1: they load the front weights, and loads behind stores to a peer wait for the acknowledgement
TAIL_SEND = 3  # M<=8, bit mask, loads behind stores to a peer wait for the acknowledgement: 1 = shared-down packets leave from wave 15, 2 = combine workgroups request their shared-down weights before they collect, 4 = wave 14 loads the W_in rows of wave 15, the sender
PK_PART = (
    1  # M<=8: 1 = AttnRes 1 re-reads only the packets of ranks that are still missing
)
PK_PASSES = 400  # passes before the bounded full poll takes over
PF_SPLIT = 2  # M<=8: code pages an o_proj workgroup requests at the start (0: all 14), the next ones follow behind its first weight requests
PF_SPLIT_N = 5  # code pages from the packet stores on that follow behind the first weight requests
PF_LATE = 0  # M<=8: s_sleep units before the code prefetch at the start, only on waves that issue no weight requests
LS = 0  # M<=8: consumers read the latents directly, zero = not there yet (no store wait, no flag, no copy): 1 behind the first expert weights, 2 with the ids
OP_WIN = 0  # M<=8: o_proj weight tiles (32 KB) in flight per workgroup, 0: 4
FR_WIN = (
    3  # M<=8: same for router and shared tiles while they wait for x, 0: all LDS slots
)
TL_POLL = 0  # timeline builds: stamp every poll of the packets, of x, of the partials and of the ids
TL_LDS = 0  # timeline builds: 1 = stamps stay in LDS until the last stage is done
W13_2R = 0  # M<=8 with WS_TDM=1: 1 = 43..71 experts run all W13 as split tasks in two rounds, W2 chunks follow the early experts
W2_PLAN = 0  # 2 = left-over chunks of 72..85 experts to serial lanes on the early chiplets. M<=8 with WS_TDM=1: 1 = from 72 experts W2 chunks are dealt in contiguous ranges by each lane's W13 load
LANE_MAP = 0  # M<=8 with HALF & 2: 1 = expert lanes alternate between the chiplets, 2 = groups of six or three per chiplet
CB_INC = 0  # M<=8: 1 = the combine reads a result row as soon as its ticket is in (DN_INV 0 or 1)
CLR_LATE = 0  # with DN_INV: 1 = result rows are cleared after the combine workgroup's shared-down tile
LAT_INV = 0  # M<=8 with the final AttnRes: 1 = summed latents announce themselves to the up projection (complemented, zero = missing)
SHP_PRE = (
    1  # M<=8: 1 = the up projection loads the local shared shard before its products
)
DN_AHEAD = 4  # DN_DYN=2: K step after which the activations loaded ahead go to LDS
DN_TAG = 0  # M<=8, with DN_INV=2: 1 = W2 waves also store a tag per row, the combine polls the tags before it reads the rows
DN_DYN = 0  # 2 = also load the next job's activations ahead # M<=8, with WS_TDM=1 and DN_INV=2: 1 = W2 chunks come from a work queue
LAT_CP = 1  # M<=8: copies of the summed latents, one per group of chiplets (1, 2, 4)
NO_TW = 0  # test only, wrong results: 1 = no tail weight loads
B2B = 0  # 1 = issue matrix products back to back (HW_REG_WAVE_SCHED_MODE bit 2), set once at wave start
PF_TW = 0  # M<=8: cache policy of the L2 prefetch of the own tail tile, 0 = none
PF_TWS = 3  # which: 1 = up projection, 2 = first shared-down tile
TLT = 0  # timeline builds: 1 = tail steps in the slots of the front detail stamps
TOPK_FAST = 1  # M<=8: 1 = shorter top-16 selection, 2 = bound on 8 waves, rank only the candidates that exist
IDS1 = 0  # M<=8, WS_TDM: n = 1..3: expert table and the first n weight slots wait for the ids only, one wave copies the latents once their flags are in
LAT_WAVE = (
    4  # the wave that does it (must not be one of the waves 0-3 that poll the ids)
)
HALF = 2  # M<=8: bit mask, 1 = tail partners, 2 = front partners share one half of the chip
HALF_DSA = 3  # the same for the launch in front of a DSA layer: its first DSA launch runs on the workgroups that HALF = 2 keeps busy
WARM = 0  # M<=8: bit mask of hand-offs whose destination pages are touched ahead of the stores
TL_CYC = 0  # timeline builds: 1 = stamps from the cycle counter of the compute unit, calibrated per workgroup
TL_ACK = 0  # timeline builds: o_proj waits for its packet stores and stamps their acknowledgement
AR_FAST = 3  # M<=8, bit mask for the AttnRes workgroups: 1 = request all inputs before the first wait, 2 = empty the packet slots after the result is out, 4 = same in the final AttnRes
WD_HOLD = 7  # 9 to 48 rows: front tiles that hold all of B before x arrives: 1 router, 2 latent, 4 shared
WD_AR = 1  # 9 to 48 rows: 1 = AR_FAST and PK_PART as for 8 rows
WD_ARPF = 9  # 33 to 48 rows: L2 prefetch policy for the AttnRes inputs of rows 32..47, 0 = none
WD_TOPK = 1  # 9 to 32 rows: 1 = TOPK_FAST as for 8 rows
WD_EVEN = 1  # 32 rows, 140 to 512 tiles: 1 = one contiguous range of W2 chunks per workgroup, sized by its W13 work
WD_EV16 = 0  # 1 = the same at 16 rows when the W13 tasks are split
UP_ARR = 0  # 9 to 48 rows, bit mask: the up projection takes the rows in groups as they arrive, 1 = at 32 and 48 rows, 2 = at 16 rows
UP_GRP = 12  # rows per group, two groups are in LDS
WD_BETA = 3  # W2 chunks that take as long as one serial W13 task
WD_BETA2 = 2  # W2 chunks that take as long as one split W13 task
WD_PF = 7  # 9 to 48 rows, bit mask: code prefetch for 1 = the final AttnRes, 2 = the route stage, 4 = AttnRes 1 of rows 32..47
AR2_N = 2  # M<=8: workgroups per row that combine the W2 results and send them
DN_INV = 0  # 1: M<=8 W2 results are stored complemented, zero = missing: no store wait before the ready flag
WS_TDM = 1  # 1: M<=8 W13 and W2 weights stream through a per-wave LDS ring by TDM
UG_SER = 0  # n > 0: M<=8 from n to 71 experts every W13 task runs on one lane
DN_LAGT = 0  # n > 0: M<=8 W2-only lanes start their stream n * experts / 16 - DN_LAG0 steps of 0.27 us late
DN_LAG0 = 5
DN_TDM = 0  # 1: M<=8 one-chunk W2 jobs stream their weights into LDS with the TDM, during W13
DN_TDM_AT = 4  # K-step (0..13) of the split W13 task after which that stream starts
DN_TDM_MAX = 42  # largest expert count that uses DN_TDM (never above 73)
DN_SOLO = 0  # 1: M<=8 one-chunk W2 jobs load all of their K-steps before the tile wait
UG_TAG = 1  # 1: M<=8 W13 results travel as [payload, generation] pairs, without store wait or ready flag
LAT_TAG = 0  # 1: M<=8 latents travel as [payload, generation] pairs, without store wait or ready flag

# Routed MoE constants (16 waves/CU -> 96 KB/CU in flight on BOTH UG & DOWN!)
UG_BN = 256  # 16 stripes = 128 inter ch = 4 MX blks (8 N-waves x 2 K-waves = 16 waves!)
UG_N_BLOCKS = (
    2 * ROU_I
) // UG_BN  # 6 N-blocks per pick-tile (240 tasks at U=40 = 1 wave!)
W13_K128 = LAT // 128  # 28 (14 per K-wave)
W2_K128 = ROU_I // 128  # 6
DOWN_CTAS = (
    224  # CTAs 0..223 start Stage 4 immediately; CTAs 224..255 join right after SD1!
)
DOWN_N_CHUNK = 512  # 32 stripes = 16 scale super-rows = 16 waves x 2 stripes/wave!
DOWN_CHUNKS = (
    LAT // DOWN_N_CHUNK
)  # 7 chunks per pick-tile (280 tasks at U=40 -> 1.09 waves!)
MASK_WORDS = 2  # supports M <= 64


_POLICY = {
    0: "",
    1: " th:TH_LOAD_NT",
    2: " th:TH_LOAD_HT",
    16: " scope:SCOPE_DEV",
    18: " th:TH_LOAD_HT scope:SCOPE_DEV",
}


def tdm_load(group0, group1, cache_policy=0):
    """Tensor load (global to LDS) that survives a queue stop.

    A context save can drop a tensor load that was already issued (gfx12.1 erratum): the load never runs, no counter shows it, and the slot
    keeps its old packet. The wave sees the stop as a gap in the 64-bit shader clock around the load (2^18 cycles, about 0.1 ms; a load is
    issued in far less, a context save and restore takes far longer) and issues the same load again, at most 4 times. The source never
    changes and nobody reads the slot before the wait behind the load, so a repeat is harmless. The v_nop is part of the workaround. The rest
    of a cut load executes as compares that write VCC. The wait for 10 is the depth limit that the compiler puts in front of its own loads."""
    rocdl.sched_barrier(0)
    llvm.InlineAsmOp(
        res=_ir.Type.parse("!llvm.struct<(i64, i32)>"),
        operands_=[as_ir_value(group0), as_ir_value(group1)],
        asm_string="""s_wait_tensorcnt 10
s_mov_b32 $1, 4
s_get_shader_cycles_u64 $0
.Ltdm_again${:uid}:
tensor_load_to_lds $2, $3"""
        + _POLICY[int(cache_policy)]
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
        constraints="=&s,=&s,s,s,~{vcc},~{scc},~{memory}",
        has_side_effects=True,
    )
    rocdl.sched_barrier(0)


def traced(fn):
    return ASTRewriter.transform(fn)


_KDA_FILE = Path(__file__).resolve().parent / "kda_core_a4w4_gfx1250.py"


def _load_kda():
    name = "_kda_core_a4w4_gfx1250"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, str(_KDA_FILE))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


_KDA = _load_kda()
# The DSA files by path: this module is loaded from its own folder in tests, where `vllm.models` is only a stub.
_DSA_DIR = Path(__file__).resolve().parents[1] / "dsa_persist_gfx1250" / "k47"


def _load_dsa():
    name = "_dsa_k47_flipd"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(_DSA_DIR)]
        sys.modules[name] = pkg
    return tuple(
        importlib.import_module(f"{name}.{n}")
        for n in ("front_async", "pairs", "front_direct", "common", "front_idx")
    )


_FA, _FP, _FD, _FC, _FI = _load_dsa()
if Path(_FA.__file__).resolve().parent != _DSA_DIR.resolve():
    raise RuntimeError("DSA front was imported from a different kernel tree")


def _source_digest() -> str:
    dsa = b"".join(
        p.read_bytes() for p in sorted(Path(_FA.__file__).parent.glob("*.py"))
    )
    return hashlib.sha256(
        Path(__file__).read_bytes() + _KDA_FILE.read_bytes() + dsa
    ).hexdigest()[:16]


# ---------------------------------------------------------------------------
# gfx1250 low-level device primitives
# ---------------------------------------------------------------------------
def rsrc(addr):
    return bo.create_buffer_resource_from_addr(addr)


def rsrc_bounded(addr, num_records_bytes):
    """Build gfx1250 buffer resource with OOB_SELECT=3 (HW bounds-check drops OOB stores)."""
    from flydsl._mlir import ir as _ir

    addr_val = fx.Int64(addr).ir_value()
    ptr_type = fx.PointerType.get(T.i8, fx.AddressSpace.Generic, 1)
    base_ptr = fx.to_llvm_ptr(fx.inttoptr(ptr_type, addr_val))
    flags = _i32((7 << 12) | (4 << 15) | (1 << 24) | (3 << 28)).ir_value()
    stride = fx.Int16(0).ir_value()
    num_records = fx.Int64(num_records_bytes).ir_value()
    return fx.rocdl.make_buffer_rsrc(
        _ir.Type.parse("!llvm.ptr<8>"), base_ptr, stride, num_records, flags
    )


def prefetch_rsrc(addr, live):
    # Keep the prefetch ring full across tasks. A zero-length resource
    # suppresses traffic when there is no next task.
    return rsrc_bounded(addr, live.select(fx.Int32(1 << 30), fx.Int32(0)))


def uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v).ir_value()))


def opaque_vgpr(v, mask: int):
    """Prevent LLVM LICM/GVN from hoisting buffer_load immediate offsets into VGPRs."""
    op = llvm.inline_asm(
        T.i32, [fx.Int32(v).ir_value()], "", "=v,0", has_side_effects=True
    )
    return fx.Int32(op) & fx.Int32(mask)


def pin_v8(v):
    # Inside a loop LLVM sinks products behind the next branch (all their inputs stay live). An empty asm with a side effect keeps them in their block.
    return Vec(
        llvm.inline_asm(
            T.vec(8, T.f32), [v.ir_value()], "", "=v,0", has_side_effects=True
        )
    )


def now_ticks():
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.readsteadycounter", [], [], []))


def lds_barrier():
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def full_barrier():
    rocdl.s_wait_storecnt(0)
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def _i32(v: int):
    v &= 0xFFFFFFFF
    if v >= 1 << 31:
        v -= 1 << 32
    return fx.Int32(v)


def tdm_group1_padded(
    dim0: int,
    tile_dim1: int,
    elem_bytes: int,
    stride: int,
    pad_interval: int = 0,
    pad_amount: int = 0,
    oob_outer=None,
):
    """Build gfx1250 TDM GROUP1 with optional LDS padding and runtime outer OOB bound."""
    ds = int(math.log2(elem_bytes))
    if pad_interval > 0 and pad_amount > 0:
        pad_en = 1
        enc_int, enc_amt = tdm_ops.compute_padding_encoding(
            pad_interval, pad_amount, elem_bytes * 8
        )
    else:
        pad_en, enc_int, enc_amt = 0, 0, 0
    s0 = _i32((ds << 16) | (pad_en << 20) | (enc_int << 22) | (enc_amt << 25))
    s1 = _i32((dim0 & 0xFFFF) << 16)
    if oob_outer is None:
        s2 = _i32(((dim0 >> 16) & 0xFFFF) | ((tile_dim1 & 0xFFFF) << 16))
        s3 = _i32(((tile_dim1 >> 16) & 0xFFFF) | ((dim0 & 0xFFFF) << 16))
    else:
        td1 = uniform(fx.max(fx.Int32(oob_outer), fx.Int32(0)))
        s2 = _i32((dim0 >> 16) & 0xFFFF) | ((td1 & 0xFFFF) << 16)
        s3 = (fx.Int32(fx.Uint32(td1) >> 16) & 0xFFFF) | _i32((dim0 & 0xFFFF) << 16)
    s4 = _i32(tile_dim1 & 0xFFFF)
    s5 = _i32(stride & 0xFFFFFFFF)
    s6 = _i32(((stride >> 32) & 0xFFFF) | ((tile_dim1 & 0xFFFF) << 16))
    s7 = _i32(0)
    return Vec.from_elements([s0, s1, s2, s3, s4, s5, s6, s7], fx.Int32).ir_value()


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


def hw_exp2(x):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.exp2.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def bf16_round(x):
    return fx.Float32(fx.Float32(x).to(fx.BFloat16))


def bf16_pair_i32(a, b):
    return (
        Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )


def bf_lo(w):
    return (fx.Int32(w) << 16).bitcast(fx.Float32)


def bf_hi(w):
    return (fx.Int32(w) & _i32(0xFFFF0000)).bitcast(fx.Float32)


def ballot32(pred):
    return fx.Uint32(rocdl.ballot(T.i32, as_ir_value(fx.Boolean(pred))))


def popcnt32(x):
    return fx.Int32(fx.ctpop(fx.Int32(x)))


def lanes_below32(bal, lane):
    mask = (fx.Uint32(1) << fx.Uint32(lane)) - fx.Uint32(1)
    return popcnt32(fx.Uint32(bal) & mask)


def _arg_base():
    base = llvm.call_intrinsic(
        llvm.PointerType.get(address_space=4),
        "llvm.amdgcn.kernarg.segment.ptr",
        [],
        [],
        [],
    )
    return llvm.inline_asm(base.type, [base], "", "=s,0", has_side_effects=True)


def _early_arg(base, byte: int, words: int):
    """64-bit words of the kernel arguments, requested where this is called. A plain argument is read by the compiler close to its first use."""
    at = llvm.GEPOp(base.type, base, [], [byte], T.i8, 0).result
    return llvm.load(
        T.i32 if words == 0 else T.i64 if words == 1 else T.vec(words, T.i64),
        at,
        alignment=4 if words == 0 else 8,
        volatile_=True,
    )


def _prefetch_stage(wave, site: int, skip: int, pages: int):
    """Fetch up to one 4 KiB instruction window per wave on gfx1250.

    AITER gemm_common_gfx1250 uses a program-counter label to bound the
    request by the end of the kernel. Use separate labels for each stage
    of the monokernel since it exceeds the instruction cache capacity.
    """
    label = f".Lmoe_dataflow_warm{site}"
    pc = llvm.InlineAsmOp(
        res=T.i64,
        operands_=[],
        asm_string=f"{label}:\ns_getpc_b64 $0",
        constraints="=s",
        has_side_effects=True,
        is_align_stack=False,
    ).res
    size = llvm.InlineAsmOp(
        res=T.i32,
        operands_=[],
        asm_string=f"s_mov_b32 $0, .Lfunc_end0-{label}",
        constraints="=s",
        has_side_effects=True,
        is_align_stack=False,
    ).res
    span = fx.Int32(size)
    last = ((span - 1) >> 7) << 7
    off = ((wave % pages) + skip) << 12
    off = (off < last).select(off, last)
    lines = (span - off + 127) >> 7
    # The count encodes one less than the number of 128-byte lines.
    lines = (lines < 32).select(lines, fx.Int32(32)) - 1
    addr = (fx.Int64(pc) - 4 + fx.Int64(off)).ir_value()
    ptr = llvm.IntToPtrOp(llvm.PointerType.get(address_space=1), addr).result
    llvm.call_intrinsic(
        None, "llvm.amdgcn.s.prefetch.inst.p1", [ptr, lines.ir_value()], [], []
    )


def _code_mark(name: str):
    """Name the current code address for _prefetch_mark."""
    llvm.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string=f".Lmoe_code_{name}:",
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
    )


def _prefetch_mark(wave, name: str, skip: int, pages: int, site: str = ""):
    """Fetch one 4 KiB window per wave, counted from a mark elsewhere in the kernel."""
    label = f".Lmoe_far_{name}{site}"
    pc = llvm.InlineAsmOp(
        res=T.i64,
        operands_=[],
        asm_string=f"{label}:\ns_getpc_b64 $0",
        constraints="=s",
        has_side_effects=True,
        is_align_stack=False,
    ).res
    dist = llvm.InlineAsmOp(
        res=T.i32,
        operands_=[],
        asm_string=f"s_mov_b32 $0, .Lmoe_code_{name}-{label}",
        constraints="=s",
        has_side_effects=True,
        is_align_stack=False,
    ).res
    size = llvm.InlineAsmOp(
        res=T.i32,
        operands_=[],
        asm_string=f"s_mov_b32 $0, .Lfunc_end0-.Lmoe_code_{name}",
        constraints="=s",
        has_side_effects=True,
        is_align_stack=False,
    ).res
    span = fx.Int32(size)
    last = ((span - 1) >> 7) << 7
    off = ((wave % pages) + skip) << 12
    off = (off < last).select(off, last)
    lines = (span - off + 127) >> 7
    lines = (lines < 32).select(lines, fx.Int32(32)) - 1
    addr = (fx.Int64(pc) - 4 + fx.Int64(fx.Int32(dist)) + fx.Int64(off)).ir_value()
    ptr = llvm.IntToPtrOp(llvm.PointerType.get(address_space=1), addr).result
    llvm.call_intrinsic(
        None, "llvm.amdgcn.s.prefetch.inst.p1", [ptr, lines.ir_value()], [], []
    )


def wave32_sum_f32(v):
    x = fx.Float32(v)
    for off in (16, 8, 4, 2, 1):
        x = x + x.shuffle_xor(off, WAVE_SIZE)
    return x


def wave32_max_f32(v):
    x = fx.Float32(v)
    for off in (16, 8, 4, 2, 1):
        x = fx.maxnumf(x, x.shuffle_xor(off, WAVE_SIZE))
    return x


def wave32_incl_scan_i32(v, lane):
    x = fx.Int32(v)
    blk = x
    for off in (1, 2, 4, 8, 16):
        o = blk.shuffle_xor(off, WAVE_SIZE)
        x = x + ((lane & off) != 0).select(o, fx.Int32(0))
        blk = blk + o
    return x


@traced
def block_excl_scan_i32(v, lane, wave, scan_lds):
    incl = wave32_incl_scan_i32(v, lane)
    lds_barrier()
    if lane == 31:
        fx.ptr_store(incl, scan_lds + wave)
    lds_barrier()
    off = fx.Int32(0)
    tot = fx.Int32(0)
    for w in range_constexpr(WAVES):
        cnt = fx.ptr_load(scan_lds + w)
        off = off + (w < wave).select(cnt, fx.Int32(0))
        tot = tot + cnt
    return incl - v + off, tot


@traced
def block_excl_scan_wave_i32(v, lane, wave, scan_lds):
    incl = wave32_incl_scan_i32(v, lane)
    if lane == 31:
        fx.ptr_store(incl, scan_lds + wave)
    lds_barrier()
    # Both halves of the wave read the same 16 counts. A butterfly
    # scan supplies every per-wave offset and the block total.
    cnt = fx.ptr_load(scan_lds + (lane & 15))
    x = cnt
    blk = cnt
    for li in range_constexpr(4):
        stride = 1 << li
        other = blk.shuffle_xor(stride, WAVE_SIZE)
        x = x + ((lane & stride) != 0).select(other, fx.Int32(0))
        blk = blk + other
    off = fx.Int32(rocdl.readlane(T.i32, (x - cnt).ir_value(), wave.ir_value()))
    tot = uniform(blk)
    return incl - v + off, tot


def tanh_fast(x):
    e = hw_exp2(abs(x) * fx.Float32(-2.0 * LOG2E))
    t = (fx.Float32(1.0) - e) * hw_rcp(fx.Float32(1.0) + e)
    return (x > fx.Float32(0.0)).select(t, -t)


def situ_f32(g, u):
    sg = hw_rcp(fx.Float32(1.0) + hw_exp2(g * fx.Float32(-LOG2E)))
    a = (fx.Float32(SITU_BETA) * tanh_fast(g * fx.Float32(1.0 / SITU_BETA))) * sg
    return (a * fx.Float32(SITU_LBETA)) * tanh_fast(u * fx.Float32(1.0 / SITU_LBETA))


def _atomic_add_dev_i32(addr_i64, val):
    ptr_ty = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4)
    p = fx.inttoptr(ptr_ty, fx.Int64(addr_i64))
    return fx.Int32(
        fx.atomic_add(p, fx.Int32(val), syncscope=fx.rocdl.SyncScope.AgentOneAs)
    )


def _store_u8_dev(addr_i64, val_u8):
    ptr_ty = fx.PointerType.get(fx.Uint8.ir_type, fx.AddressSpace.Global, 1)
    p = fx.inttoptr(ptr_ty, fx.Int64(addr_i64))
    fx.generic_store(
        p,
        fx.Uint8(val_u8),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


# ---------------------------------------------------------------------------
# Fast-Path Bounded Watchdog Mailbox (ZERO s_sendmsg_rtn_b64 when ready!)
# ---------------------------------------------------------------------------
@traced
def _spin_bounded(load_all, pending, health, region_id, index, tag):
    v = load_all()
    if pending(v):
        t0 = now_ticks()
        why = fx.Int32(0)
        iters = fx.Int32(0)
        r_h = rsrc(health)
        while pending(v) & (why == 0):
            rocdl.s_sleep(1)
            v = load_all()
            iters = iters + 1
            if (iters & 63) == 0:
                failed = (
                    fx.Int32(
                        bo.buffer_load(
                            r_h, 0, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                        )
                    )
                    != 0
                )
                late = (now_ticks() - t0) > fx.Int64(WAIT_TICKS)
                why = failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
        if why == 1:
            bid = fx.block_idx.x
            rec = (bid + 1) * HEALTH_RECORD_WORDS
            if (
                fx.Int32(
                    bo.buffer_load(
                        r_h, rec, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )
                == 0
            ):
                at = fx.Int32(now_ticks() & fx.Int64(0x7FFFFFFF))
                vals = [
                    fx.Int32(1),
                    fx.Int32(region_id),
                    fx.Int32(index),
                    fx.Int32(tag),
                    v[1],
                    bid,
                    at,
                    fx.Int32(0),
                ]
                for h in range_constexpr(2):
                    bo.buffer_store(
                        Vec.from_elements(vals[4 * h : 4 * h + 4], fx.Int32),
                        r_h,
                        rec + 4 * h,
                        cache_modifier=CPOL_DEV,
                    )
            rocdl.s_wait_storecnt(0)
            bo.buffer_store(fx.Int32(1), r_h, 0, cache_modifier=CPOL_DEV)
            rocdl.s_wait_storecnt(0)
    return v


@traced
def _spin_refill(load_more, zero, pending, health, region_id, index, tag):
    # Like _spin_bounded, but every pass only adds what the passes before did not get.
    v = load_more(zero)
    if pending(v):
        t0 = now_ticks()
        why = fx.Int32(0)
        iters = fx.Int32(0)
        r_h = rsrc(health)
        while pending(v) & (why == 0):
            v = load_more(v)
            iters = iters + 1
            if (iters & 63) == 0:
                failed = (
                    fx.Int32(
                        bo.buffer_load(
                            r_h, 0, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                        )
                    )
                    != 0
                )
                late = (now_ticks() - t0) > fx.Int64(WAIT_TICKS)
                why = failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
        if why == 1:
            bid = fx.block_idx.x
            rec = (bid + 1) * HEALTH_RECORD_WORDS
            if (
                fx.Int32(
                    bo.buffer_load(
                        r_h, rec, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )
                == 0
            ):
                at = fx.Int32(now_ticks() & fx.Int64(0x7FFFFFFF))
                vals = [
                    fx.Int32(1),
                    fx.Int32(region_id),
                    fx.Int32(index),
                    fx.Int32(tag),
                    v[1],
                    bid,
                    at,
                    fx.Int32(0),
                ]
                for h in range_constexpr(2):
                    bo.buffer_store(
                        Vec.from_elements(vals[4 * h : 4 * h + 4], fx.Int32),
                        r_h,
                        rec + 4 * h,
                        cache_modifier=CPOL_DEV,
                    )
            rocdl.s_wait_storecnt(0)
            bo.buffer_store(fx.Int32(1), r_h, 0, cache_modifier=CPOL_DEV)
            rocdl.s_wait_storecnt(0)
    return v


@traced
def _spin_rows(
    load_row, n_rows: int, open_rows, health, region_id, index, tag, on_row=None
):
    # Wave-level wait for rows of 16 bytes per lane, zero = missing. Every pass reads all open rows. Returns the dwords of all rows.
    w = [fx.Int32(0) for _ in range_constexpr(4 * n_rows)]
    miss = uniform(open_rows)
    want = uniform(miss)
    t0 = now_ticks()
    why = fx.Int32(0)
    iters = fx.Int32(0)
    r_h = rsrc(health)
    while (miss != 0) & (why == 0):
        for r in range_constexpr(n_rows):
            if (want & (1 << r)) != 0:
                v = load_row(r)
                for j in range_constexpr(4):
                    w[4 * r + j] = fx.Int32(v[j])
        rocdl.sched_barrier(0)
        rocdl.s_wait_loadcnt(
            0
        )  # nothing pending at the loop head, or every load of the next pass waits for the one before it
        for r in range_constexpr(n_rows):
            if (want & (1 << r)) != 0:
                lo = fx.min(
                    fx.min(fx.Uint32(w[4 * r]), fx.Uint32(w[4 * r + 1])),
                    fx.min(fx.Uint32(w[4 * r + 2]), fx.Uint32(w[4 * r + 3])),
                )
                hole = uniform(fx.Int32(ballot32(lo == fx.Uint32(0))))
                if hole == 0:
                    miss = uniform(miss & (-1 - (1 << r)))
                    if const_expr(on_row is not None):
                        on_row(r, [w[4 * r + j] for j in range(4)])
        want = uniform(miss)
        iters = uniform(iters + 1)
        if (iters & 63) == 0:
            failed = (
                fx.Int32(
                    bo.buffer_load(
                        r_h, 0, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )
                != 0
            )
            late = (now_ticks() - t0) > fx.Int64(WAIT_TICKS)
            why = uniform(
                failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
            )
    if why == 1:
        bid = fx.block_idx.x
        rec = (bid + 1) * HEALTH_RECORD_WORDS
        if (
            fx.Int32(
                bo.buffer_load(
                    r_h, rec, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                )
            )
            == 0
        ):
            at = fx.Int32(now_ticks() & fx.Int64(0x7FFFFFFF))
            vals = [
                fx.Int32(1),
                fx.Int32(region_id),
                fx.Int32(index),
                fx.Int32(tag),
                fx.Int32(miss),
                bid,
                at,
                fx.Int32(0),
            ]
            for h in range_constexpr(2):
                bo.buffer_store(
                    Vec.from_elements(vals[4 * h : 4 * h + 4], fx.Int32),
                    r_h,
                    rec + 4 * h,
                    cache_modifier=CPOL_DEV,
                )
        rocdl.s_wait_storecnt(0)
        bo.buffer_store(fx.Int32(1), r_h, 0, cache_modifier=CPOL_DEV)
        rocdl.s_wait_storecnt(0)
    return w


@traced
def _collect_rows(
    load_row,
    gate_load,
    gate_mask,
    n_rows: int,
    check: int,
    open_rows,
    health,
    region_id,
    index,
    tag,
    on_row=None,
    on_pass=None,
    on_end=None,
):
    # Wave-level wait for rows of 16 bytes per lane. gate_mask(gate_load()) = rows that have been announced. A row is read when its bit
    # appears, in the same pass as the next poll. check: zero dwords are missing data, read the row again. Returns the dwords of all rows.
    w = [fx.Int32(0) for _ in range_constexpr(4 * n_rows)]
    todo = uniform(open_rows)
    want = fx.Int32(0)
    seen = fx.Int32(0)
    t0 = now_ticks()
    why = fx.Int32(0)
    iters = fx.Int32(0)
    r_h = rsrc(health)
    g = gate_load()
    while ((todo | want) != 0) & (why == 0):
        rocdl.s_wait_loadcnt(
            0
        )  # poll and rows of the pass before are in, nothing is pending when the next loads go out
        rocdl.sched_barrier(0)
        for r in range_constexpr(n_rows):
            if (want & (1 << r)) != 0:
                hole = fx.Int32(0)
                if const_expr(check):
                    lo = fx.min(
                        fx.min(fx.Uint32(w[4 * r]), fx.Uint32(w[4 * r + 1])),
                        fx.min(fx.Uint32(w[4 * r + 2]), fx.Uint32(w[4 * r + 3])),
                    )
                    hole = uniform(fx.Int32(ballot32(lo == fx.Uint32(0))))
                if hole != 0:
                    todo = uniform(todo | (1 << r))
                else:
                    if const_expr(on_row is not None):
                        on_row(r, [w[4 * r + j] for j in range(4)])
        seen = uniform(seen | fx.Int32(gate_mask(g)))
        want = uniform(todo & seen)
        todo = uniform(todo & (want ^ fx.Int32(-1)))
        if const_expr(on_pass is not None):
            on_pass()
        for r in range_constexpr(n_rows):
            if (want & (1 << r)) != 0:
                v = load_row(r)
                for j in range_constexpr(4):
                    w[4 * r + j] = fx.Int32(v[j])
        if todo != 0:
            g = gate_load()
        rocdl.sched_barrier(0)
        iters = uniform(iters + 1)
        if (iters & 63) == 0:
            failed = (
                fx.Int32(
                    bo.buffer_load(
                        r_h, 0, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )
                != 0
            )
            late = (now_ticks() - t0) > fx.Int64(WAIT_TICKS)
            why = uniform(
                failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
            )
    if why == 1:
        bid = fx.block_idx.x
        rec = (bid + 1) * HEALTH_RECORD_WORDS
        if (
            fx.Int32(
                bo.buffer_load(
                    r_h, rec, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                )
            )
            == 0
        ):
            at = fx.Int32(now_ticks() & fx.Int64(0x7FFFFFFF))
            vals = [
                fx.Int32(1),
                fx.Int32(region_id),
                fx.Int32(index),
                fx.Int32(tag),
                fx.Int32(todo | want),
                bid,
                at,
                fx.Int32(0),
            ]
            for h in range_constexpr(2):
                bo.buffer_store(
                    Vec.from_elements(vals[4 * h : 4 * h + 4], fx.Int32),
                    r_h,
                    rec + 4 * h,
                    cache_modifier=CPOL_DEV,
                )
        rocdl.s_wait_storecnt(0)
        bo.buffer_store(fx.Int32(1), r_h, 0, cache_modifier=CPOL_DEV)
        rocdl.s_wait_storecnt(0)
    if const_expr(on_end is not None):
        on_end(iters)
    return w


def cyc64():
    return fx.Int64(
        llvm.InlineAsmOp(
            res=T.i64,
            operands_=[],
            asm_string="s_get_shader_cycles_u64 $0",
            constraints="=s",
            has_side_effects=True,
            is_align_stack=False,
        ).res
    )


def _tl_pair():
    # (cycles, ticks) at one moment: the counter is read when the message is back.
    rocdl.sched_barrier(0)
    t = now_ticks()
    rocdl.sched_barrier(0)
    llvm.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="s_wait_kmcnt 0",
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
    )
    rocdl.sched_barrier(0)
    c = cyc64()
    rocdl.sched_barrier(0)
    return c, t


def _tree_max(v):
    v = list(v)
    while len(v) > 1:
        v = [
            fx.max(v[i], v[i + 1]) if i + 1 < len(v) else v[i]
            for i in range(0, len(v), 2)
        ]
    return v[0]


def half_index(bid):
    # (on half 0?, number of the workgroup inside its half)
    c, i = bid & 7, bid >> 3
    on0 = (c == 0) | (c >= 5)
    return on0, on0.select(i * 4 + (c == 0).select(fx.Int32(0), c - 4), i * 4 + c - 1)


def half_tail_bid(bid):
    # H0: up projection 0-111, latent receivers 224-231, final AttnRes 248-255. H1: 112-223 and 232-247.
    on0, j = half_index(bid)
    v0 = (j < 112).select(j, (j < 120).select(j + 112, j + 128))
    v1 = (j < 112).select(j + 112, j + 120)
    return on0.select(v0, v1)


def half_phase0_bid(bid):
    # Among the 32 workgroups without an o_proj tile the first eight of H0 take the rows of AttnRes 1.
    on0, j = half_index(bid)
    return (bid < 224).select(bid, on0.select(j + 112, j + 128))


def half_front_bid(bid):
    # Balanced Front CRIT (o+r+l 1.03x): swap 24 latents H0(j=88..111) <-> 24 shared H1(j=48..71); keep router+top-16 on H0 and fb 40..47 fixed.
    on0, j = half_index(bid)
    v0 = (j < 88).select(
        j + 8, (j < 112).select(j + 80, (j < 120).select(j + 112, j - 120))
    )
    v1 = (j < 48).select(
        j + 120, (j < 72).select(j + 48, (j < 104).select(j + 120, j + 128))
    )
    return on0.select(v0, v1)


def role_lane(fb):
    """One lane per front role number, earliest workgroups first. One to one on 0..255."""
    late = (fb < 168).select(
        fb - 16, (fb < 224).select(fb + 8, (fb < 232).select(fb - 56, fb))
    )
    return (fb < 40).select(fb, (fb < 56).select(fb + 112, late))


def column_lane(bid):
    """One lane per workgroup: lane % 8 is the chip column, lane // 8 the place in the order in which the front roles of that column get the expert table."""
    c, i = bid & 7, bid >> 3
    # H0 columns: router tiles, top-16, latents, router + shared, AttnRes. H1 columns: latents, shared, already in order.
    late = (i < 12).select(i + 18, (i < 28).select(i - 2, i + 2))
    r0 = (i < 8).select(i, (i >= 30).select(i - 22, late))
    return ((c == 0) | (c >= 5)).select(r0, i) * 8 + c


def half_late_lane(q):
    # W13 lane that workgroup number q of front tiles 40-47 would have had
    r = q & 3
    return ((q >> 2) * 8 + (r == 0).select(fx.Int32(0), r + 4)) * 16 + 4


def balanced_lane(bid, n_tiles, group: int):
    # Expert lane of a workgroup, evenly spread over the chiplets (bid & 7). On chiplets 0, 5, 6, 7 the workgroups 8..11 and 30, 31 see the
    # expert table last (front tiles 40-55 and the second half of the latents), they come at the end.
    c = bid & 7
    i = bid >> 3
    on0 = (c == 0) | (c >= 5)
    q = on0.select(
        (i < 8).select(i, (i < 10).select(i + 22, (i < 12).select(i + 18, i - 4))), i
    )
    tail = (q - 30) * 4 + on0.select(8 + (c == 0).select(fx.Int32(0), c - 4), c - 1)
    x = q * 8 + c
    if group:
        g = (n_tiles <= 42).select(fx.Int32(6), fx.Int32(3))
        k = q % g
        x = (q - k) * 8 + c * g + k
    return (q >= 30).select(240 + tail, x)


def tr_plan(n_tiles):
    # Two-round plan: lanes with one W13 task, chunks they share, contiguous chunks per lane (log2)
    nb = uniform(fx.Int32(512) - n_tiles * 6)
    return (
        nb,
        uniform(n_tiles + 256),
        uniform((n_tiles >= 61).select(fx.Int32(1), fx.Int32(0))),
    )


def tr_first(slot, n_tiles):
    nb, qb, ys = tr_plan(n_tiles)
    return (slot < nb).select(slot << ys, qb + slot - nb)


def tr_run(q, n_tiles):
    # chunks of this lane that follow each other from q on
    nb, qb, ys = tr_plan(n_tiles)
    return ((ys != 0) & (q < nb * 2)).select(2 - (q & 1), fx.Int32(1))


def tr_next(q, q1, slot, n_tiles):
    # q1 = first chunk after the job at q
    nb, qb, ys = tr_plan(n_tiles)
    base = q < (nb << ys)
    cand = base.select((nb << ys) + slot, q + nb)
    cand = (cand < qb).select(cand, n_tiles * 7)
    return ((ys != 0) & base & ((q1 & 1) != 0)).select(q1, cand)


def tr_slot(q, n_tiles):
    nb, qb, ys = tr_plan(n_tiles)
    r = q - (nb << ys)
    r = (r >= nb).select(r - nb, r)
    return (q >= qb).select(nb + q - qb, (q < (nb << ys)).select(q >> ys, r))


def w2_plan_regions(n_tiles):
    # Lanes in ticket order: nx lanes with less W13 work, then the others. Returns (lanes, chunks per lane) of three regions and the last one's chunks.
    hi = n_tiles >= 86
    nx = hi.select(768 - 6 * n_tiles, 256 - 3 * n_tiles)
    beta = hi.select(fx.Int32(2), fx.Int32(1))
    rest = n_tiles * 7 - beta * nx
    y = rest >> 8
    rem = rest & 255
    nxh = fx.min(rem, nx)
    if const_expr(W2_PLAN == 2):
        nxh = hi.select(nxh, fx.max(fx.Int32(0), rem - (256 - nx)))
    return [
        (uniform(nxh), uniform(y + beta + 1)),
        (uniform(nx - nxh), uniform(y + beta)),
        (uniform(rem - nxh), uniform(y + 1)),
    ], uniform(y)


def w2_plan_range(slot, n_tiles):
    # first chunk and end of a lane
    regs, y = w2_plan_regions(n_tiles)
    q, l = fx.Int32(0), fx.Int32(0)
    a, k = fx.Int32(0), fx.Int32(0)
    for n, c in regs:
        in_r = (slot >= l) & (slot < l + n)
        a = in_r.select(q + (slot - l) * c, a)
        k = in_r.select(c, k)
        q = q + n * c
        l = l + n
    in_r = slot >= l
    a = in_r.select(q + (slot - l) * y, a)
    k = in_r.select(y, k)
    return uniform(a), uniform(a + k)


def w2_plan_slot(q, n_tiles):
    # lane (ticket) that owns chunk q, per vector lane
    regs, y = w2_plan_regions(n_tiles)

    def recip(k):
        r = fx.Int32(65536)
        for d in range(2, 8):
            r = (k == d).select(fx.Int32((65536 + d - 1) // d), r)
        return uniform(r)

    q0, l0 = fx.Int32(0), fx.Int32(0)
    out = fx.Int32(0)
    done = q < fx.Int32(0)
    for n, c in regs:
        q1 = uniform(q0 + n * c)
        hit = (q < q1) & (q >= q0)
        out = hit.select(l0 + (((q - q0) * recip(c)) >> 16), out)
        q0 = q1
        l0 = uniform(l0 + n)
    return (q >= q0).select(l0 + (((q - q0) * recip(y)) >> 16), out)


def range_of(slot, regs, y):
    # regs: (lanes, chunks per lane) of the first lanes, all others get y. Returns first chunk and end of this lane.
    q, l, a, k = fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)
    for n, c in regs + [(fx.Int32(BLOCKS), y)]:
        in_r = (slot >= l) & (slot < l + n)
        a = in_r.select(q + (slot - l) * c, a)
        k = in_r.select(c, k)
        q, l = q + n * c, l + n
    return uniform(a), uniform(a + k)


def slot_of(q, regs, y):
    # the lane that owns chunk q, per vector lane. Checked for every tile count up to 768 (tools/even_check.py).
    q0, l0, out = fx.Int32(0), fx.Int32(0), fx.Int32(0)
    for n, c in regs + [(fx.Int32(BLOCKS), y)]:
        r = fx.Int32(65536)
        for d in range(2, 28):
            r = (c == d).select(fx.Int32((65536 + d - 1) // d), r)
        out = (q >= q0).select(l0 + (((q - q0) * uniform(r)) >> 16), out)
        q0, l0 = uniform(q0 + n * c), uniform(l0 + n)
    return out


def warm_line(addr):
    # Non-speculative prefetch, one address per lane. It is here for the address translation, not for the data.
    p = llvm.IntToPtrOp(
        llvm.PointerType.get(address_space=1), fx.Int64(addr).ir_value()
    ).result
    llvm.call_intrinsic(
        None, "llvm.amdgcn.global.prefetch", [p, fx.Int32(9).ir_value()], [], []
    )


def l2_line(addr, cpol: int):
    p = llvm.IntToPtrOp(
        llvm.PointerType.get(address_space=1), fx.Int64(addr).ir_value()
    ).result
    llvm.call_intrinsic(
        None, "llvm.amdgcn.global.prefetch", [p, fx.Int32(cpol).ir_value()], [], []
    )


def by_lane4(lane, bases):
    # bases[lane % len(bases)] as a per-lane 64-bit value
    v = bases[0]
    for i in range(1, len(bases)):
        v = (lane % len(bases) == i).select(bases[i], v)
    return v


def mb_put_i32(base, idx, val, tag, cpol=CPOL_DEV):
    bits = val.bitcast(fx.Int32) if isinstance(val, fx.Float32) else fx.Int32(val)
    bo.buffer_store(
        Vec.from_elements([bits, fx.Int32(tag)], fx.Int32),
        rsrc(base),
        fx.Int32(idx) * 2,
        cache_modifier=cpol,
    )


def poll_router_pairs(ptr, idx, gen, health):
    rb = rsrc(ptr)
    off = idx * 2

    def load_all():
        a = Vec(
            bo.buffer_load(rb, off, vec_width=2, dtype=T.i32, cache_modifier=CPOL_DEV)
        )
        b = Vec(
            bo.buffer_load(
                rb, off + 896, vec_width=2, dtype=T.i32, cache_modifier=CPOL_DEV
            )
        )
        c = Vec(
            bo.buffer_load(
                rb, off + 48 * NE * 2, vec_width=2, dtype=T.i32, cache_modifier=CPOL_DEV
            )
        )
        d = Vec(
            bo.buffer_load(
                rb,
                off + 48 * NE * 2 + 896,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        return a.shuffle(b, list(range(4))).shuffle(
            c.shuffle(d, list(range(4))), list(range(8))
        )

    def pending(v):
        return (v[1] != gen) | (v[3] != gen) | (v[5] != gen) | (v[7] != gen)

    v = _spin_bounded(load_all, pending, health, 1, idx, gen)
    return [fx.Int32(v[i]).bitcast(fx.Float32) for i in (0, 2, 4, 6)]


def mb_poll_one(base, idx, tag, health, rid, cpol=CPOL_DEV):
    rb = rsrc(base)
    ii = fx.Int32(idx) * 2

    def load_all():
        return Vec(
            bo.buffer_load(rb, ii, vec_width=2, dtype=T.i32, cache_modifier=cpol)
        )

    def pending(v):
        return v[1] != fx.Int32(tag)

    v = _spin_bounded(load_all, pending, health, rid, idx, tag)
    return v[0]


def load_ptr64_uniform(table_ptr, idx: int):
    """Load an Int64 peer base pointer from a device int64 table into SGPRs."""
    v2 = Vec(bo.buffer_load(rsrc(table_ptr), idx * 2, vec_width=2, dtype=T.i32))
    lo = uniform(v2[0])
    hi = uniform(v2[1])
    return (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))


def sent_mask_bf16_i32(w):
    """Bit 15 of each 16-bit half-word that equals the 0xFFFF sentinel."""
    wi = fx.Int32(w)
    carry = (wi & fx.Int32(0x7FFF7FFF)) + fx.Int32(0x10001)
    return (carry & wi) & _i32(0x80008000)


def sent_canon_bf16_i32(w):
    """Rewrite any 0xFFFF half-word to 0x7FFF (NaN -> NaN); finite BF16 untouched."""
    wi = fx.Int32(w)
    return wi ^ sent_mask_bf16_i32(wi)


def umin_all(vals):
    """Smallest of a list of runtime values, as a tree (built at trace time)."""
    vals = [fx.Uint32(v) for v in vals]
    while len(vals) > 1:
        vals = [
            fx.min(vals[i], vals[i + 1]) if i + 1 < len(vals) else vals[i]
            for i in range(0, len(vals), 2)
        ]
    return vals[0]


def pair_nonzero_i32(w):
    """BF16 pair with +0 written as -0, so that no half is zero. A sum that starts at +0 cannot tell them apart."""
    wi = fx.Int32(w)
    d = fx.Int32(
        llvm.inline_asm(
            T.i32,
            [wi.ir_value(), fx.Int32(0x10001).ir_value()],
            "v_pk_sub_u16 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )
    return wi | (d & (wi ^ fx.Int32(-1)) & _i32(0x80008000))


def sent_canon_bf16_v4(v4):
    return Vec.from_elements(
        [sent_canon_bf16_i32(v4[i]) for i in range_constexpr(4)], fx.Int32
    )


def sent_canon_f32_i32(f):
    """Rewrite 0xFFFFFFFF (-NaN) to canonical qNaN 0xFFC00000; finite FP32 untouched."""
    wi = fx.Float32(f).bitcast(fx.Int32)
    return (wi == fx.Int32(-1)).select(_i32(0xFFC00000), wi)


@traced
def _spin_bounded_sys(
    load_all,
    pending,
    health,
    err_bases,
    own_err,
    region_id,
    index,
    tag,
    on_try=lambda: None,
):
    """Bounded XGMI CPOL_SYS watchdog: 0 clock reads on fast path; cross-rank fail-stop."""
    on_try()
    v = load_all()
    if pending(v):
        t0 = now_ticks()
        why = fx.Int32(0)
        iters = fx.Int32(0)
        r_h = rsrc(health)
        r_oe = rsrc(own_err)
        while pending(v) & (why == 0):
            rocdl.s_sleep(1)
            on_try()
            v = load_all()
            iters = iters + 1
            if (iters & 63) == 0:
                failed = (
                    fx.Int32(
                        bo.buffer_load(
                            r_h, 0, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                        )
                    )
                    != 0
                ) | (
                    fx.Int32(
                        bo.buffer_load(
                            r_oe, 0, vec_width=1, dtype=T.i32, cache_modifier=CPOL_SYS
                        )
                    )
                    != 0
                )
                late = (now_ticks() - t0) > fx.Int64(WAIT_TICKS)
                why = failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
        if why == 1:
            bid = fx.block_idx.x
            rec = (bid + 1) * HEALTH_RECORD_WORDS
            if (
                fx.Int32(
                    bo.buffer_load(
                        r_h, rec, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )
                == 0
            ):
                at = fx.Int32(now_ticks() & fx.Int64(0x7FFFFFFF))
                vals = [
                    fx.Int32(1),
                    fx.Int32(region_id),
                    fx.Int32(index),
                    fx.Int32(tag),
                    fx.Int32(v[0]),
                    bid,
                    at,
                    fx.Int32(0),
                ]
                for h in range_constexpr(2):
                    bo.buffer_store(
                        Vec.from_elements(vals[4 * h : 4 * h + 4], fx.Int32),
                        r_h,
                        rec + 4 * h,
                        cache_modifier=CPOL_DEV,
                    )
            for p_err in err_bases:
                bo.buffer_store(fx.Int32(1), rsrc(p_err), 0, cache_modifier=CPOL_SYS)
            rocdl.s_wait_storecnt(0)
            bo.buffer_store(fx.Int32(1), r_h, 0, cache_modifier=CPOL_DEV)
            rocdl.s_wait_storecnt(0)
    return v


def _sent_pk_max_u16(a, b):
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.Int32(a).ir_value(), fx.Int32(b).ir_value()],
            "v_pk_max_u16 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _sent_pending_packed(v, n_dwords: int):
    # Only 0xffff can produce the unsigned half-word maximum 65535.
    vals = [v[i] for i in range(n_dwords)]
    while len(vals) > 1:
        nxt = [
            _sent_pk_max_u16(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)
        ]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return sent_mask_bf16_i32(vals[0]) != fx.Int32(0)


@traced
def _rearm(own_base, rank_dword_stride: int, local_dword_off, tp_ranks: int, n_v4: int):
    r_own = rsrc(own_base)
    for src in range_constexpr(tp_ranks):
        for h in range_constexpr(n_v4):
            bo.buffer_store(
                Vec.filled(4, -1, fx.Int32),
                r_own,
                fx.Int32(src * rank_dword_stride + 4 * h) + local_dword_off,
                cache_modifier=CPOL_SYS,
            )


@traced
def poll_sent_bf16_v4_sum(
    own_base,
    rank_dword_stride: int,
    local_dword_off,
    tp_ranks: int,
    health,
    err_bases,
    own_err,
    rid: int,
    arm: bool = True,
):
    """Poll `tp_ranks` coalesced 16-byte BF16 sentinel slots, re-arm, sum in rank order 0..tp-1."""
    r_own = rsrc(own_base)
    offs = [
        fx.Int32(src * rank_dword_stride) + local_dword_off
        for src in range_constexpr(tp_ranks)
    ]

    def load_all():
        ws = []
        for off in offs:
            w4 = Vec(
                bo.buffer_load(
                    r_own, off, vec_width=4, dtype=T.i32, cache_modifier=CPOL_SYS
                )
            )
            for e in range_constexpr(4):
                ws.append(fx.Int32(w4[e]))
        return Vec.from_elements(ws, fx.Int32)

    def pending(v):
        return _sent_pending_packed(v, 4 * tp_ranks)

    v = _spin_bounded_sys(
        load_all, pending, health, err_bases, own_err, rid, local_dword_off, -1
    )
    if const_expr(arm):
        # Consume-then-rearm own inbox slots immediately!
        arm_v4 = Vec.filled(4, -1, fx.Int32)
        for off in offs:
            bo.buffer_store(arm_v4, r_own, off, cache_modifier=CPOL_SYS)

    s0 = bf_lo(v[0])
    s1 = bf_hi(v[0])
    s2 = bf_lo(v[1])
    s3 = bf_hi(v[1])
    s4 = bf_lo(v[2])
    s5 = bf_hi(v[2])
    s6 = bf_lo(v[3])
    s7 = bf_hi(v[3])
    for src in range_constexpr(1, tp_ranks):
        b = 4 * src
        s0 = s0 + bf_lo(v[b])
        s1 = s1 + bf_hi(v[b])
        s2 = s2 + bf_lo(v[b + 1])
        s3 = s3 + bf_hi(v[b + 1])
        s4 = s4 + bf_lo(v[b + 2])
        s5 = s5 + bf_hi(v[b + 2])
        s6 = s6 + bf_lo(v[b + 3])
        s7 = s7 + bf_hi(v[b + 3])
    return s0, s1, s2, s3, s4, s5, s6, s7


@traced
def poll_sent_latent_remote_sum(
    local_v4,
    rank,
    own_base,
    rank_dword_stride: int,
    local_dword_off,
    tp_ranks: int,
    health,
    err_bases,
    own_err,
    rid: int,
):
    """Poll `tp_ranks-1` remote 16-byte BF16 sentinel slots, re-arm, sum in rank order 0..tp-1."""
    r_own = rsrc(own_base)
    offs = [
        (rank <= s).select(fx.Int32(s + 1), fx.Int32(s)) * rank_dword_stride
        + local_dword_off
        for s in range_constexpr(tp_ranks - 1)
    ]

    def load_all():
        ws = []
        for off in offs:
            w4 = Vec(
                bo.buffer_load(
                    r_own, off, vec_width=4, dtype=T.i32, cache_modifier=CPOL_SYS
                )
            )
            for e in range_constexpr(4):
                ws.append(fx.Int32(w4[e]))
        return Vec.from_elements(ws, fx.Int32)

    def pending(v):
        return _sent_pending_packed(v, 4 * (tp_ranks - 1))

    recv = _spin_bounded_sys(
        load_all, pending, health, err_bases, own_err, rid, local_dword_off, -1
    )
    # Consume-then-rearm own inbox slots immediately!
    arm_v4 = Vec.filled(4, -1, fx.Int32)
    for off in offs:
        bo.buffer_store(arm_v4, r_own, off, cache_modifier=CPOL_SYS)

    # Reinsert canonical local BF16 values at their original rank.
    slots = []
    for i in range_constexpr(tp_ranks):
        for k in range_constexpr(4):
            if const_expr(i == 0):
                x = recv[k]
            elif const_expr(i == tp_ranks - 1):
                x = recv[(i - 1) * 4 + k]
            else:
                x = (rank < i).select(
                    fx.Int32(recv[(i - 1) * 4 + k]), fx.Int32(recv[i * 4 + k])
                )
            slots.append((rank == i).select(fx.Int32(local_v4[k]), fx.Int32(x)))
    v = Vec.from_elements(slots, fx.Int32)
    s0 = bf_lo(v[0])
    s1 = bf_hi(v[0])
    s2 = bf_lo(v[1])
    s3 = bf_hi(v[1])
    s4 = bf_lo(v[2])
    s5 = bf_hi(v[2])
    s6 = bf_lo(v[3])
    s7 = bf_hi(v[3])
    for src in range_constexpr(1, tp_ranks):
        b = 4 * src
        s0 = s0 + bf_lo(v[b])
        s1 = s1 + bf_hi(v[b])
        s2 = s2 + bf_lo(v[b + 1])
        s3 = s3 + bf_hi(v[b + 1])
        s4 = s4 + bf_lo(v[b + 2])
        s5 = s5 + bf_hi(v[b + 2])
        s6 = s6 + bf_lo(v[b + 3])
        s7 = s7 + bf_hi(v[b + 3])
    return s0, s1, s2, s3, s4, s5, s6, s7


@traced
def poll_sent_bf16_v8_sum(
    own_base,
    rank_dword_stride: int,
    local_dword_off,
    tp_ranks: int,
    health,
    err_bases,
    own_err,
    rid: int,
    on_try=lambda: None,
    arm: bool = True,
):
    """Fused 32-byte (2 x Vec<i32, 4>) sentinel poll + re-arm + rank-ordered sum in 1 burst!"""
    r_own = rsrc(own_base)
    offs = []
    for src in range_constexpr(tp_ranks):
        base_off = fx.Int32(src * rank_dword_stride) + local_dword_off
        offs.append(base_off)
        offs.append(base_off + 4)

    def load_all():
        ws = []
        for off in offs:
            w4 = Vec(
                bo.buffer_load(
                    r_own, off, vec_width=4, dtype=T.i32, cache_modifier=CPOL_SYS
                )
            )
            for e in range_constexpr(4):
                ws.append(fx.Int32(w4[e]))
        return Vec.from_elements(ws, fx.Int32)

    def pending(v):
        return _sent_pending_packed(v, 8 * tp_ranks)

    v = _spin_bounded_sys(
        load_all, pending, health, err_bases, own_err, rid, local_dword_off, -1, on_try
    )
    if const_expr(arm):
        arm_v4 = Vec.filled(4, -1, fx.Int32)
        for off in offs:
            bo.buffer_store(arm_v4, r_own, off, cache_modifier=CPOL_SYS)

    sums = [fx.Float32(0.0) for _ in range_constexpr(16)]
    for i in range_constexpr(8):
        sums[2 * i] = bf_lo(v[i])
        sums[2 * i + 1] = bf_hi(v[i])
    for src in range_constexpr(1, tp_ranks):
        b = 8 * src
        for i in range_constexpr(8):
            sums[2 * i] = sums[2 * i] + bf_lo(v[b + i])
            sums[2 * i + 1] = sums[2 * i + 1] + bf_hi(v[b + i])
    return sums


def _first_look(seen, load, n: int, on_try):
    if seen is not None:
        return list(seen)
    on_try()
    return [load(i) for i in range(n)]


@traced
def poll_sent_bf16_v8_sum_part(
    own_base,
    rank_dword_stride: int,
    local_dword_off,
    tp_ranks: int,
    health,
    err_bases,
    own_err,
    rid: int,
    on_try=lambda: None,
    arm: bool = True,
    seen=None,
):
    """poll_sent_bf16_v8_sum whose passes only read the ranks that are still missing. Bounded: after PK_PASSES the full poll with its watchdog takes over."""
    r_own = rsrc(own_base)
    offs = []
    for src in range_constexpr(tp_ranks):
        base_off = fx.Int32(src * rank_dword_stride) + local_dword_off
        offs.append(base_off)
        offs.append(base_off + 4)

    def load(i):
        return Vec(
            bo.buffer_load(
                r_own, offs[i], vec_width=4, dtype=T.i32, cache_modifier=CPOL_SYS
            )
        )

    def missing(ws, src):
        return _sent_pending_packed(
            [fx.Int32(ws[2 * src + h][e]) for h in range(2) for e in range(4)], 8
        )

    ws = _first_look(seen, load, 2 * tp_ranks, on_try)
    late = [missing(ws, src) for src in range(tp_ranks)]
    some = late[0]
    for src in range_constexpr(1, tp_ranks):
        some = some | late[src]
    left = fx.Int32(PK_PASSES)
    while some & (left > 0):
        rocdl.s_sleep(1)
        on_try()
        left = left - 1
        for src in range_constexpr(tp_ranks):
            if late[src]:
                ws[2 * src] = load(2 * src)
                ws[2 * src + 1] = load(2 * src + 1)
        late = [missing(ws, src) for src in range(tp_ranks)]
        some = late[0]
        for src in range_constexpr(1, tp_ranks):
            some = some | late[src]
    sums = [fx.Float32(0.0) for _ in range(16)]
    if some:
        sums = poll_sent_bf16_v8_sum(
            own_base,
            rank_dword_stride,
            local_dword_off,
            tp_ranks,
            health,
            err_bases,
            own_err,
            rid,
            arm=arm,
        )
    else:
        if const_expr(arm):
            arm_v4 = Vec.filled(4, -1, fx.Int32)
            for off in offs:
                bo.buffer_store(arm_v4, r_own, off, cache_modifier=CPOL_SYS)
        v = [fx.Int32(w[e]) for w in ws for e in range(4)]
        for i in range_constexpr(8):
            sums[2 * i] = _mix_add(v[8 + i], 0, v[i], 0)
            sums[2 * i + 1] = _mix_add(v[8 + i], 1, v[i], 1)
        for src in range_constexpr(2, tp_ranks):
            for i in range_constexpr(8):
                sums[2 * i] = _mix_add(v[8 * src + i], 0, sums[2 * i])
                sums[2 * i + 1] = _mix_add(v[8 * src + i], 1, sums[2 * i + 1])
    return sums


@traced
def poll_sent_f32_v4(own_base, dword_off, health, err_bases, own_err, rid: int):
    """Poll 4 FP32 words from sentinel inbox, re-arm to -1, return 4 Float32 values."""
    r_own = rsrc(own_base)

    def load_all():
        return Vec(
            bo.buffer_load(
                r_own, dword_off, vec_width=4, dtype=T.i32, cache_modifier=CPOL_SYS
            )
        )

    def pending(v):
        return (
            (v[0] == fx.Int32(-1))
            | (v[1] == fx.Int32(-1))
            | (v[2] == fx.Int32(-1))
            | (v[3] == fx.Int32(-1))
        )

    v = _spin_bounded_sys(
        load_all, pending, health, err_bases, own_err, rid, dword_off, -1
    )
    bo.buffer_store(
        Vec.filled(4, -1, fx.Int32), r_own, dword_off, cache_modifier=CPOL_SYS
    )
    return [fx.Int32(v[e]).bitcast(fx.Float32) for e in range_constexpr(4)]


@traced
def poll_sent_flag_i32(own_base, idx, health, err_bases, own_err, rid: int):
    """Poll a single sentinel i32 flag until != -1 (caller re-arms after consuming payload)."""
    r_own = rsrc(own_base)

    def load_all():
        x = fx.Int32(
            bo.buffer_load(
                r_own, idx, vec_width=1, dtype=T.i32, cache_modifier=CPOL_SYS
            )
        )
        return Vec.from_elements([x], fx.Int32)

    def pending(v):
        return v[0] == fx.Int32(-1)

    return _spin_bounded_sys(
        load_all, pending, health, err_bases, own_err, rid, idx, -1
    )[0]


# ---------------------------------------------------------------------------
# Stage B Peer Buffer Layout (double-buffered by gen parity + err_flag tail)
# ---------------------------------------------------------------------------
def peer_layout(tp_ranks: int = TP4) -> dict[str, tuple[int, int]]:
    """Symmetric UncachedIpcHeap layout per parity (256-byte aligned, ~9.2 MiB/parity)."""
    m_max = 64
    regions = [
        (
            "ars",
            tp_ranks * m_max * H * 2,
        ),  # K2 o_proj Attention Sentinel AR [tp, 64, 7168] bf16
        (
            "rlog_ag",
            tp_ranks * m_max * (NE // TP4) * 4,
        ),  # shard_front Router FP32 AG [tp, 64, 224]
        (
            "lat_ag_q",
            m_max * LAT,
        ),  # shard_front Quantized Latent AG payload [64, 3584] u8
        (
            "lat_ag_s",
            m_max * (LAT // 32) * 4,
        ),  # shard_front Quantized Latent E8M0 scales [64, 112] i32
        (
            "lat_ag_flag",
            tp_ranks * (LAT // 32 // TP4) * 4,
        ),  # shard_front Latent flags [tp, 28] i32
        (
            "latrs",
            tp_ranks * m_max * LAT * 2,
        ),  # Latent MoE Sentinel AR [tp, 64, 3584] bf16
        (
            "finals",
            tp_ranks * m_max * H * 2,
        ),  # Final MoE Sentinel AR [tp, 64, 7168] bf16
    ]
    out: dict[str, tuple[int, int]] = {}
    off = 0
    for name, nbytes in regions:
        off = (off + 255) // 256 * 256
        out[name] = (off, nbytes)
        off += nbytes
    half = (off + 4095) // 4096 * 4096
    out["_half"] = (half, 0)
    out["_err"] = (2 * half, 256)
    out["_total"] = (2 * half + 256, 0)
    return out


class StageBPeerContext:
    """Symmetric UncachedIpcHeap peer context for Stage B 4-GPU (or 1-GPU loopback) Sentinel AR."""

    def __init__(
        self,
        device: torch.device,
        group=None,
        rank: int = 0,
        tp_ranks: int = 1,
    ) -> None:
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import PeerBuffer

        self.device = device
        self.rank = int(rank)
        self.tp_ranks = int(tp_ranks)
        play = peer_layout(self.tp_ranks)
        self.play = play
        total_bytes = play["_total"][0]
        err_off = play["_err"][0]
        self.peer_buf = PeerBuffer(total_bytes, group, self.rank, self.tp_ranks, device)
        # Arm both sentinel parities [0 .. 2*half) to 0xFF, zero err_flag [err_off .. total)
        self.peer_buf.bytes[:err_off].fill_(0xFF)
        self.peer_buf.bytes[err_off:total_bytes].zero_()
        torch.cuda.synchronize(device)
        if self.tp_ranks > 1 and group is not None:
            import torch.distributed as dist

            dist.barrier(group=group)
        self.peers_addr = self.peer_buf.addresses.contiguous()

    def reset_err(self) -> None:
        err_off, err_n = self.play["_err"]
        self.peer_buf.bytes[err_off : err_off + err_n].zero_()

    def close(self) -> None:
        if self.peer_buf is not None:
            self.peer_buf.close()
            self.peer_buf = None


_PEER_CTX_CACHE: dict[tuple[int, int, int], StageBPeerContext] = {}


def get_stageb_peer_context(
    device: torch.device,
    group=None,
    rank: int = 0,
    tp_ranks: int = 1,
) -> StageBPeerContext:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    k = (dev_idx, int(rank), int(tp_ranks))
    ctx = _PEER_CTX_CACHE.get(k)
    if ctx is None:
        ctx = StageBPeerContext(
            device=device, group=group, rank=rank, tp_ranks=tp_ranks
        )
        _PEER_CTX_CACHE[k] = ctx
    return ctx


# ---------------------------------------------------------------------------
# Single-CTA Fused Sentinel AR + AttnRes + Optional Output RMSNorm Helper
# ---------------------------------------------------------------------------
@traced
def _ping_sum(v0, v1, wave, lane, tmp_lds):
    """Reduce two Float32 values across all 16 waves in 1 lds_barrier."""
    w0 = wave32_sum_f32(v0)
    w1 = wave32_sum_f32(v1)
    if lane == 0:
        fx.ptr_store(w0, tmp_lds + wave)
        fx.ptr_store(w1, tmp_lds + (WAVES + wave))
    lds_barrier()
    t0 = fx.Float32(0.0)
    t1 = fx.Float32(0.0)
    for w_i in range_constexpr(WAVES):
        t0 = t0 + fx.ptr_load(tmp_lds + w_i)
        t1 = t1 + fx.ptr_load(tmp_lds + (WAVES + w_i))
    return t0, t1


@traced
def _sum4(a, b, c, d, wave, lane, tmp_lds):
    """Four Float32 values added over the workgroup behind one lds_barrier, each in the order of wave32_sum_f32 and _ping_sum."""
    first = lane < 16
    v = first.select(a + a.shuffle_xor(16, WAVE_SIZE), b + b.shuffle_xor(16, WAVE_SIZE))
    w = first.select(c + c.shuffle_xor(16, WAVE_SIZE), d + d.shuffle_xor(16, WAVE_SIZE))
    v = ((lane & fx.Int32(8)) == 0).select(
        v + v.shuffle_xor(8, WAVE_SIZE), w + w.shuffle_xor(8, WAVE_SIZE)
    )
    for off in (4, 2, 1):
        v = v + v.shuffle_xor(off, WAVE_SIZE)
    # a on lane 0, b on 16, c on 8, d on 24. In tmp: [0, 32) and [64, 96), as the two sums of the other path.
    if (lane & fx.Int32(7)) == 0:
        fx.ptr_store(
            v, tmp_lds + (((lane >> 4) + ((lane >> 3) & fx.Int32(1)) * 4) * 16 + wave)
        )
    lds_barrier()
    q = lane & fx.Int32(3)
    at = ((q & fx.Int32(1)) + (q >> 1) * 4) * 16
    t = fx.Float32(0.0)
    for w_i in range_constexpr(WAVES):
        t = t + fx.ptr_load(tmp_lds + (at + w_i))
    return [
        fx.Int32(
            rocdl.readlane(
                T.i32, t.bitcast(fx.Int32).ir_value(), fx.Int32(k).ir_value()
            )
        ).bitcast(fx.Float32)
        for k in range(4)
    ]


@traced
def _norm_sum(v, wave, lane, tmp_lds):
    part = wave32_sum_f32(v)
    if lane == 0:
        fx.ptr_store(part, tmp_lds + wave)
    lds_barrier()
    t = fx.Float32(0.0)
    for w_i in range_constexpr(WAVES):
        t = t + fx.ptr_load(tmp_lds + w_i)
    return t


@traced
def _cta_sum2_f32(v0, v1, wave, lane, tmp_lds):
    """Reduce two Float32 values across all 16 waves in 1 lds_barrier."""
    w0 = wave32_sum_f32(v0)
    w1 = wave32_sum_f32(v1)
    if lane == 0:
        fx.ptr_store(w0, tmp_lds + wave)
        fx.ptr_store(w1, tmp_lds + (WAVES + wave))
    lds_barrier()
    t0 = fx.Float32(0.0)
    t1 = fx.Float32(0.0)
    for w_i in range_constexpr(WAVES):
        t0 = t0 + fx.ptr_load(tmp_lds + w_i)
        t1 = t1 + fx.ptr_load(tmp_lds + (WAVES + w_i))
    lds_barrier()
    return t0, t1


def _fma32(a, b, c):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.fma.f32",
            [
                fx.Float32(a).ir_value(),
                fx.Float32(b).ir_value(),
                fx.Float32(c).ir_value(),
            ],
            [],
            [],
        )
    )


def _mix_add(a, ha, b, hb=None):
    # BF16 half ha of dword a, plus a BF16 half (hb) or an FP32 value, rounded once: the bits of the FP32 addition, without a separate unpack.
    i_b = b.ir_value() if hb is not None else fx.Float32(b).bitcast(fx.Int32).ir_value()
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.Int32(a).ir_value(), i_b],
            f"v_fma_mix_f32_bf16 $0, $1, 1.0, $2 op_sel:[{ha},0,{hb or 0}] op_sel_hi:[1,0,{0 if hb is None else 1}]",
            "=v,v,v",
            has_side_effects=False,
        )
    ).bitcast(fx.Float32)


def _one_f32():
    # 1.0 that LLVM cannot fold. a * 1.0 + c in one step has the bits of a + c and takes a BF16 half without a separate unpack.
    return fx.Float32(
        llvm.inline_asm(T.f32, [], "s_mov_b32 $0, 1.0", "=s", has_side_effects=False)
    )


def _pair32(a, b):
    return Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)


def _pin_pair(v):
    # Keep the unpacked pair where it is made (in front of the packet wait).
    return Vec(
        llvm.inline_asm(
            T.vec(2, T.f32), [v.ir_value()], "", "=v,0", has_side_effects=True
        )
    )


@traced
def _run_attn_res_cta(
    t_idx,
    own_sent_base,
    tp_ranks: int,
    prefix_ptr,
    blocks_ptr,
    blk_sm,
    blk_sr,
    ares_nw_ptr,
    ares_qk_ptr,
    out_nw_ptr,
    dst_ptr,
    num_blocks,
    block_write_idx,
    reset_prefix,
    apply_out_norm,
    ares_eps,
    out_eps,
    dst_cpol: int,
    tid,
    wave,
    lane,
    tmp_lds,
    blk_lds,
    health,
    err_bases,
    own_err,
    rid: int,
    stamp=lambda k, w=0: None,
    warm_dst: int = 0,
    on_all_in=None,
    stamp_w=lambda k: None,
    nz_ptr=None,
    nz2_ptr=None,
    dst_copy: bool = True,
    pk_part: int = 0,
    ahead: bool = False,
    arm_mode: int = 0,  # empty the packet slots: 0 = in the poll, 1 = after on_out, 2 = right after the poll
    on_out=lambda: None,
    bases=None,  # with ahead: gives own_sent_base, err_bases and own_err once the inputs are asked for
    peek: int = 0,
):
    """Single-CTA (512-thread, 448 active) Sentinel AR + AttnRes + optional output RMSNorm.

    Cache up to eight residual blocks in registers across the sentinel wait.
    Higher block counts use the original two-pass cache in LDS. The per-block
    dot products, ordered sums and BF16 communication are unchanged.
    """
    live = (
        wave < (H // 16 // WAVE_SIZE) if ahead else tid < (H // 16)
    )  # 448 threads x 16 bf16 = 7168
    c_dw0 = fx.Int32(tid) * 8  # dword offset within token row (0 .. 3576 step 8)
    tok_dw = fx.Int32(t_idx) * (H // 2)
    rank_stride_dw = 64 * (H // 2)

    # 1. Pre-load prefix_sum (if reset_prefix == 0) + ares_nw/qk + Pass 1 blocks[0..num_blocks-1]
    #    BEFORE polling sentinel inbox!
    r_pre = rsrc(prefix_ptr)
    p0 = Vec.filled(4, 0, fx.Int32)
    p1 = Vec.filled(4, 0, fx.Int32)
    pre = [Vec.filled(4, 0, fx.Int32) for _ in range_constexpr(24)]
    if const_expr(ahead):
        # Request everything before the first wait. Inputs that this call does not use read the token's prefix row or block 0.
        has = num_blocks > 0
        row = prefix_ptr + fx.Int64(tok_dw) * fx.Int64(4)
        srcs = [(rsrc(row), c_dw0)]
        srcs += [
            (rsrc(on.select(p_s, row)), c_dw0)
            for p_s, on in (
                (ares_nw_ptr, has),
                (ares_qk_ptr, has),
                (out_nw_ptr, apply_out_norm != 0),
            )
        ]
        r_b0 = rsrc(
            has.select(
                blocks_ptr + fx.Int64(t_idx) * fx.Int64(blk_sm) * fx.Int64(2), row
            )
        )
        srcs += [
            (
                r_b0,
                uniform((num_blocks > j).select(fx.Int32(j), fx.Int32(0)) * blk_sr // 2)
                + c_dw0,
            )
            for j in range(8)
        ]
        if live:
            for q in range_constexpr(12):
                for h in range_constexpr(2):
                    pre[2 * q + h] = Vec(
                        bo.buffer_load(
                            srcs[q][0], srcs[q][1] + 4 * h, vec_width=4, dtype=T.i32
                        )
                    )
        if const_expr(bases is not None):
            own_sent_base, err_bases, own_err = bases()
        p0, p1 = pre[0], pre[1]
    elif live:
        if reset_prefix == 0:
            p0 = Vec(bo.buffer_load(r_pre, tok_dw + c_dw0, vec_width=4, dtype=T.i32))
            p1 = Vec(
                bo.buffer_load(r_pre, tok_dw + c_dw0 + 4, vec_width=4, dtype=T.i32)
            )

    # The only inactive reads in the last group point to block 0.
    # A zero block count skips both loading and mixing the array.
    # The packets of all ranks as an early look saw them. -1 is an empty slot, so words that were not read count as missing.
    seen = [
        Vec.filled(4, -1, fx.Int32)
        for _ in range_constexpr(2 * tp_ranks if peek else 0)
    ]

    def look():
        r_own = rsrc(own_sent_base)
        return [
            Vec(
                bo.buffer_load(
                    r_own,
                    fx.Int32((i // 2) * rank_stride_dw + 4 * (i % 2))
                    + (tok_dw + c_dw0),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CPOL_SYS,
                )
            )
            for i in range(2 * tp_ranks)
        ]

    if const_expr(peek == 2):
        if live:
            now = look()
            for i in range_constexpr(2 * tp_ranks):
                seen[i] = now[i]
    resident = [fx.Int32(0) for j in range_constexpr(8 * 8)]
    qknw = [fx.Float32(0.0) for _ in range_constexpr(16)]
    # PREMIX: sum of exp(logit - pm_max) * block, the sum of these factors, and this lane's part of the squares
    pm_b = [fx.Float32(0.0) for _ in range_constexpr(16)]
    pm_bb = fx.Float32(0.0)
    pm_max = fx.Float32(0.0)
    pm_sum = fx.Float32(0.0)
    tok_blk_base = blocks_ptr + fx.Int64(t_idx) * fx.Int64(blk_sm) * fx.Int64(2)
    if num_blocks != 0:
        if live:
            stamp(56)
            r_nw = rsrc(ares_nw_ptr)
            r_qk = rsrc(ares_qk_ptr)
            nw0 = (
                pre[2]
                if ahead
                else Vec(bo.buffer_load(r_nw, c_dw0, vec_width=4, dtype=T.i32))
            )
            nw1 = (
                pre[3]
                if ahead
                else Vec(bo.buffer_load(r_nw, c_dw0 + 4, vec_width=4, dtype=T.i32))
            )
            qk0 = (
                pre[4]
                if ahead
                else Vec(bo.buffer_load(r_qk, c_dw0, vec_width=4, dtype=T.i32))
            )
            qk1 = (
                pre[5]
                if ahead
                else Vec(bo.buffer_load(r_qk, c_dw0 + 4, vec_width=4, dtype=T.i32))
            )
            for i in range_constexpr(4):
                qknw[2 * i] = bf_lo(nw0[i]) * bf_lo(qk0[i])
                qknw[2 * i + 1] = bf_hi(nw0[i]) * bf_hi(qk0[i])
                qknw[8 + 2 * i] = bf_lo(nw1[i]) * bf_lo(qk1[i])
                qknw[8 + 2 * i + 1] = bf_hi(nw1[i]) * bf_hi(qk1[i])

        if num_blocks <= 8:
            for blob in range_constexpr(8 // 4):
                if num_blocks > blob * 4:
                    if live:
                        for pos in range_constexpr(4):
                            j = blob * 4 + pos
                            idx = (num_blocks > j).select(fx.Int32(j), fx.Int32(0))
                            r_bl = rsrc(
                                tok_blk_base
                                + fx.Int64(idx) * fx.Int64(blk_sr) * fx.Int64(2)
                            )
                            bv0 = (
                                pre[8 + 2 * j]
                                if ahead
                                else Vec(
                                    bo.buffer_load(
                                        r_bl, c_dw0, vec_width=4, dtype=T.i32
                                    )
                                )
                            )
                            bv1 = (
                                pre[9 + 2 * j]
                                if ahead
                                else Vec(
                                    bo.buffer_load(
                                        r_bl, c_dw0 + 4, vec_width=4, dtype=T.i32
                                    )
                                )
                            )
                            for i in range_constexpr(4):
                                resident[j * 8 + i] = bv0[i]
                                resident[j * 8 + 4 + i] = bv1[i]
                    for pos in range_constexpr(4):
                        j = blob * 4 + pos
                        if num_blocks > j:
                            ss_b = fx.Float32(0.0)
                            dt_b = fx.Float32(0.0)
                            if live:
                                for i in range_constexpr(4):
                                    x0 = bf_lo(resident[j * 8 + i])
                                    x1 = bf_hi(resident[j * 8 + i])
                                    y0 = bf_lo(resident[j * 8 + 4 + i])
                                    y1 = bf_hi(resident[j * 8 + 4 + i])
                                    for e_x, e_k in (
                                        (x0, 2 * i),
                                        (x1, 2 * i + 1),
                                        (y0, 8 + 2 * i),
                                        (y1, 9 + 2 * i),
                                    ):
                                        ss_b = _fma32(e_x, e_x, ss_b)
                                        dt_b = _fma32(e_x, qknw[e_k], dt_b)
                            part_ss = wave32_sum_f32(ss_b)
                            part_dt = wave32_sum_f32(dt_b)
                            if lane == 0:
                                dst = wave * 16 + j
                                fx.ptr_store(part_ss.bitcast(fx.Int32), blk_lds + dst)
                                fx.ptr_store(
                                    part_dt.bitcast(fx.Int32), blk_lds + (dst + 8)
                                )
                if const_expr(peek == 1 and blob == 0):
                    if live:
                        now = look()
                        for i in range_constexpr(2 * tp_ranks):
                            seen[i] = now[i]
            lds_barrier()
            stamp(57)
            if const_expr(PREMIX):
                j_l = lane & fx.Int32(7)
                has_j = j_l < num_blocks
                j_r = has_j.select(j_l, fx.Int32(0))
                t_ss = fx.Float32(0.0)
                t_dt = fx.Float32(0.0)
                for wi in range_constexpr(WAVES):
                    t_ss = t_ss + fx.Int32(
                        fx.ptr_load(blk_lds + (wi * 16 + j_r))
                    ).bitcast(fx.Float32)
                    t_dt = t_dt + fx.Int32(
                        fx.ptr_load(blk_lds + (wi * 16 + 8 + j_r))
                    ).bitcast(fx.Float32)
                lg_j = has_j.select(
                    t_dt * hw_rsq(t_ss * fx.Float32(1.0 / H) + ares_eps),
                    fx.Float32(float("-inf")),
                )
                mx_b = lg_j
                for off in (4, 2, 1):
                    mx_b = fx.maxnumf(mx_b, mx_b.shuffle_xor(off, WAVE_SIZE))
                e_l = (
                    hw_exp2((lg_j - mx_b) * fx.Float32(LOG2E))
                    .bitcast(fx.Int32)
                    .ir_value()
                )
                e_j = [
                    fx.Int32(
                        rocdl.readlane(T.i32, e_l, fx.Int32(j).ir_value())
                    ).bitcast(fx.Float32)
                    for j in range_constexpr(8)
                ]
                pm_max = mx_b
                pm_sum = e_j[0]
                for j in range_constexpr(1, 8):
                    pm_sum = pm_sum + e_j[j]
                if live:
                    for j in range_constexpr(8):
                        if num_blocks > j:
                            for i in range_constexpr(8):
                                w0 = resident[j * 8 + i]
                                pm_b[2 * i] = _fma32(e_j[j], bf_lo(w0), pm_b[2 * i])
                                pm_b[2 * i + 1] = _fma32(
                                    e_j[j], bf_hi(w0), pm_b[2 * i + 1]
                                )
                    for i in range_constexpr(16):
                        pm_bb = _fma32(pm_b[i], pm_b[i], pm_bb)
            elif tid < num_blocks:
                tot_ss_b = fx.Float32(0.0)
                tot_dt_b = fx.Float32(0.0)
                for wi in range_constexpr(WAVES):
                    loc = wi * 16 + tid
                    tot_ss_b = tot_ss_b + fx.Int32(fx.ptr_load(blk_lds + loc)).bitcast(
                        fx.Float32
                    )
                    tot_dt_b = tot_dt_b + fx.Int32(
                        fx.ptr_load(blk_lds + (loc + 8))
                    ).bitcast(fx.Float32)
                lg_b = tot_dt_b * hw_rsq(tot_ss_b * fx.Float32(1.0 / H) + ares_eps)
                fx.ptr_store(lg_b, tmp_lds + (32 + tid))
        else:
            b_i = fx.Int32(0)
            while b_i < num_blocks:
                buf_a = [Vec.filled(4, 0, fx.Int32) for j in range_constexpr(2)]
                buf_b = [Vec.filled(4, 0, fx.Int32) for j in range_constexpr(2)]
                for j in range_constexpr(2):
                    if live:
                        idx = (b_i + j < num_blocks).select(b_i + j, b_i)
                        r_bl = rsrc(
                            tok_blk_base
                            + fx.Int64(idx) * fx.Int64(blk_sr) * fx.Int64(2)
                        )
                        buf_a[j] = Vec(
                            bo.buffer_load(r_bl, c_dw0, vec_width=4, dtype=T.i32)
                        )
                        buf_b[j] = Vec(
                            bo.buffer_load(r_bl, c_dw0 + 4, vec_width=4, dtype=T.i32)
                        )
                for j in range_constexpr(2):
                    idx = b_i + j
                    if idx < num_blocks:
                        ss_b = fx.Float32(0.0)
                        dt_b = fx.Float32(0.0)
                        if live:
                            bv0 = buf_a[j]
                            bv1 = buf_b[j]
                            if idx < 8:
                                lds_b = idx * (8 * (H // 16)) + tid
                                for i in range_constexpr(4):
                                    fx.ptr_store(
                                        bv0[i], blk_lds + (lds_b + i * (H // 16))
                                    )
                                    fx.ptr_store(
                                        bv1[i], blk_lds + (lds_b + (4 + i) * (H // 16))
                                    )
                            for i in range_constexpr(4):
                                x0 = bf_lo(bv0[i])
                                x1 = bf_hi(bv0[i])
                                y0 = bf_lo(bv1[i])
                                y1 = bf_hi(bv1[i])
                                ss_b = ss_b + x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1
                                dt_b = (
                                    dt_b
                                    + x0 * qknw[2 * i]
                                    + x1 * qknw[2 * i + 1]
                                    + y0 * qknw[8 + 2 * i]
                                    + y1 * qknw[8 + 2 * i + 1]
                                )
                        tot_ss_b, tot_dt_b = _ping_sum(
                            ss_b, dt_b, wave, lane, tmp_lds + (idx & 1) * 96
                        )
                        if tid == 0:
                            lg_b = tot_dt_b * hw_rsq(
                                tot_ss_b * fx.Float32(1.0 / H) + ares_eps
                            )
                            fx.ptr_store(lg_b, tmp_lds + (32 + idx))
                b_i = b_i + 2

    on0 = Vec.filled(4, 0, fx.Int32)
    on1 = Vec.filled(4, 0, fx.Int32)
    if apply_out_norm != 0:
        if live:
            r_onw = rsrc(out_nw_ptr)
            on0 = (
                pre[6]
                if ahead
                else Vec(bo.buffer_load(r_onw, c_dw0, vec_width=4, dtype=T.i32))
            )
            on1 = (
                pre[7]
                if ahead
                else Vec(bo.buffer_load(r_onw, c_dw0 + 4, vec_width=4, dtype=T.i32))
            )
    if const_expr(warm_dst):
        if wave == 15:
            warm_line(dst_ptr + fx.Int64((tok_dw + lane * 32) * 4))
            if reset_prefix != 0:
                warm_line(prefix_ptr + fx.Int64((tok_dw + lane * 32) * 4))
    on_f = [_pair32(fx.Float32(1.0), fx.Float32(1.0)) for _ in range_constexpr(8)]
    if apply_out_norm != 0:
        if live:
            for i in range_constexpr(4):
                on_f[i] = _pin_pair(_pair32(bf_lo(on0[i]), bf_hi(on0[i])))
                on_f[4 + i] = _pin_pair(_pair32(bf_lo(on1[i]), bf_hi(on1[i])))
    # 2. Fused single-burst 32-byte Sentinel AR poll + re-arm!
    stamp(0)
    u_p = [fx.Int32(0) for _ in range_constexpr(8)]
    if live:
        s16 = (poll_sent_bf16_v8_sum_part if pk_part else poll_sent_bf16_v8_sum)(
            own_sent_base,
            rank_stride_dw,
            tok_dw + c_dw0,
            tp_ranks,
            health,
            err_bases,
            own_err,
            rid,
            on_try=lambda: stamp_w(96),
            arm=arm_mode == 0,
            **({"seen": seen} if peek else {}),
        )
        if const_expr(arm_mode == 2):
            _rearm(own_sent_base, rank_stride_dw, tok_dw + c_dw0, tp_ranks, 2)
        d_w = [bf16_pair_i32(s16[2 * i], s16[2 * i + 1]) for i in range_constexpr(8)]
        stamp(1)
        stamp(5, 13)
        stamp_w(80)
        if reset_prefix == 0:
            for i in range_constexpr(4):
                u_p[i] = bf16_pair_i32(
                    _mix_add(d_w[i], 0, fx.Int32(p0[i]), 0),
                    _mix_add(d_w[i], 1, fx.Int32(p0[i]), 1),
                )
                u_p[4 + i] = bf16_pair_i32(
                    _mix_add(d_w[4 + i], 0, fx.Int32(p1[i]), 0),
                    _mix_add(d_w[4 + i], 1, fx.Int32(p1[i]), 1),
                )
        else:
            for i in range_constexpr(4):
                u_p[i] = d_w[i]
                u_p[4 + i] = d_w[4 + i]

        uv0 = Vec.from_elements(u_p[:4], fx.Int32)
        uv1 = Vec.from_elements(u_p[4:], fx.Int32)
        bo.buffer_store(uv0, r_pre, tok_dw + c_dw0, cache_modifier=CPOL_DEV)
        bo.buffer_store(uv1, r_pre, tok_dw + c_dw0 + 4, cache_modifier=CPOL_DEV)
        if block_write_idx >= 0:
            bw_base = (
                blocks_ptr
                + fx.Int64(t_idx) * fx.Int64(blk_sm) * fx.Int64(2)
                + fx.Int64(block_write_idx) * fx.Int64(blk_sr) * fx.Int64(2)
            )
            r_bw = rsrc(bw_base)
            bo.buffer_store(uv0, r_bw, c_dw0, cache_modifier=CPOL_DEV)
            bo.buffer_store(uv1, r_bw, c_dw0 + 4, cache_modifier=CPOL_DEV)

    @traced
    def mix_behind():
        # 3. Mix the updated prefix with residual blocks. The prefix reduction
        # also publishes block logits at tmp[32:40]. For up to eight blocks
        # each lane normalizes the ordered logits locally, leaving tmp[64:96]
        # unused by the softmax and safe for the final normalization.
        mix = [fx.Float32(0.0) for _ in range_constexpr(16)]
        if num_blocks == 0:
            if const_expr(on_all_in is not None):
                lds_barrier()
                on_all_in()
            if live:
                for i in range_constexpr(8):
                    mix[2 * i] = bf_lo(u_p[i])
                    mix[2 * i + 1] = bf_hi(u_p[i])
        else:
            ss_p = fx.Float32(0.0)
            dt_p = fx.Float32(0.0)
            if live:
                for i in range_constexpr(8):
                    a0 = bf_lo(u_p[i])
                    a1 = bf_hi(u_p[i])
                    ss_p = _fma32(a0, a0, ss_p)
                    dt_p = _fma32(a0, qknw[2 * i], dt_p)
                    ss_p = _fma32(a1, a1, ss_p)
                    dt_p = _fma32(a1, qknw[2 * i + 1], dt_p)
            tot_ss_p, tot_dt_p = _ping_sum(
                ss_p, dt_p, wave, lane, tmp_lds + (num_blocks & 1) * 96
            )
            if const_expr(on_all_in is not None):
                on_all_in()  # every wave's packets are in, or this sum would not exist
            stamp(2)
            if num_blocks <= 8:
                lg_p = tot_dt_p * hw_rsq(tot_ss_p * fx.Float32(1.0 / H) + ares_eps)
                # Read independent block logits together. Keep the same summation order.
                j_l = lane & fx.Int32(7)
                has_j = j_l < num_blocks
                lg_j = has_j.select(
                    fx.ptr_load(tmp_lds + (32 + has_j.select(j_l, fx.Int32(0)))),
                    fx.Float32(float("-inf")),
                )
                mx = lg_j
                for off in (4, 2, 1):
                    mx = fx.maxnumf(mx, mx.shuffle_xor(off, WAVE_SIZE))
                mx = fx.maxnumf(mx, lg_p)
                val_l = (
                    hw_exp2((lg_j - mx) * fx.Float32(LOG2E))
                    .bitcast(fx.Int32)
                    .ir_value()
                )
                vals = [
                    fx.Int32(
                        rocdl.readlane(T.i32, val_l, fx.Int32(j).ir_value())
                    ).bitcast(fx.Float32)
                    for j in range_constexpr(8)
                ]
                den = fx.Float32(0.0)
                for j in range_constexpr(8):
                    den = den + vals[j]
                ep = hw_exp2((lg_p - mx) * fx.Float32(LOG2E))
                inv = fx.Float32(1.0) / (den + ep)
                wp = ep * inv
                inv_s = uniform(inv.bitcast(fx.Int32)).bitcast(fx.Float32)
                weights = [vals[j] * inv_s for j in range_constexpr(8)]
                if live:
                    for i in range_constexpr(8):
                        mix[2 * i] = wp * bf_lo(u_p[i])
                        mix[2 * i + 1] = wp * bf_hi(u_p[i])
                    for j in range_constexpr(8):
                        if num_blocks > j:
                            wb = weights[j]
                            for i in range_constexpr(4):
                                w0 = resident[j * 8 + i]
                                w1 = resident[j * 8 + 4 + i]
                                mix[2 * i] = mix[2 * i] + wb * bf_lo(w0)
                                mix[2 * i + 1] = mix[2 * i + 1] + wb * bf_hi(w0)
                                mix[8 + 2 * i] = mix[8 + 2 * i] + wb * bf_lo(w1)
                                mix[8 + 2 * i + 1] = mix[8 + 2 * i + 1] + wb * bf_hi(w1)
            else:
                if tid == 0:
                    lg_p = tot_dt_p * hw_rsq(tot_ss_p * fx.Float32(1.0 / H) + ares_eps)
                    fx.ptr_store(lg_p, tmp_lds + (32 + num_blocks))
                    n_src = num_blocks + 1
                    mx = fx.ptr_load(tmp_lds + 32)
                    s_i = fx.Int32(1)
                    while s_i < n_src:
                        mx = fx.maxnumf(mx, fx.ptr_load(tmp_lds + (32 + s_i)))
                        s_i = s_i + 1
                    den = fx.Float32(0.0)
                    s_i = fx.Int32(0)
                    while s_i < n_src:
                        ew = hw_exp2(
                            (fx.ptr_load(tmp_lds + (32 + s_i)) - mx) * fx.Float32(LOG2E)
                        )
                        fx.ptr_store(ew, tmp_lds + (64 + s_i))
                        den = den + ew
                        s_i = s_i + 1
                    inv_den = fx.Float32(1.0) / den
                    s_i = fx.Int32(0)
                    while s_i < n_src:
                        fx.ptr_store(
                            fx.ptr_load(tmp_lds + (64 + s_i)) * inv_den,
                            tmp_lds + (64 + s_i),
                        )
                        s_i = s_i + 1
                lds_barrier()

                if live:
                    wp = fx.ptr_load(tmp_lds + (64 + num_blocks))
                    for i in range_constexpr(8):
                        mix[2 * i] = wp * bf_lo(u_p[i])
                        mix[2 * i + 1] = wp * bf_hi(u_p[i])
                    b_i = fx.Int32(0)
                    while b_i < num_blocks:
                        wb = fx.ptr_load(tmp_lds + (64 + b_i))
                        if b_i < 8:
                            lds_b = b_i * (8 * (H // 16)) + tid
                            for i in range_constexpr(4):
                                w0 = fx.ptr_load(blk_lds + (lds_b + i * (H // 16)))
                                w1 = fx.ptr_load(
                                    blk_lds + (lds_b + (4 + i) * (H // 16))
                                )
                                mix[2 * i] = mix[2 * i] + wb * bf_lo(w0)
                                mix[2 * i + 1] = mix[2 * i + 1] + wb * bf_hi(w0)
                                mix[8 + 2 * i] = mix[8 + 2 * i] + wb * bf_lo(w1)
                                mix[8 + 2 * i + 1] = mix[8 + 2 * i + 1] + wb * bf_hi(w1)
                        else:
                            r_bl = rsrc(
                                tok_blk_base
                                + fx.Int64(b_i) * fx.Int64(blk_sr) * fx.Int64(2)
                            )
                            bv0 = Vec(
                                bo.buffer_load(r_bl, c_dw0, vec_width=4, dtype=T.i32)
                            )
                            bv1 = Vec(
                                bo.buffer_load(
                                    r_bl, c_dw0 + 4, vec_width=4, dtype=T.i32
                                )
                            )
                            for i in range_constexpr(4):
                                mix[2 * i] = mix[2 * i] + wb * bf_lo(bv0[i])
                                mix[2 * i + 1] = mix[2 * i + 1] + wb * bf_hi(bv0[i])
                                mix[8 + 2 * i] = mix[8 + 2 * i] + wb * bf_lo(bv1[i])
                                mix[8 + 2 * i + 1] = mix[8 + 2 * i + 1] + wb * bf_hi(
                                    bv1[i]
                                )
                        b_i = b_i + 1

        if apply_out_norm != 0:
            ss_o = fx.Float32(0.0)
            if live:
                sq = [_pair32(mix[2 * i], mix[2 * i + 1]) for i in range_constexpr(8)]
                sq = [q * q for q in sq]
                for i in range_constexpr(8):
                    ss_o = ss_o + sq[i][0]
                    ss_o = ss_o + sq[i][1]
            # The short path can still be reading either prefix bank,
            # [0, 32) or [96, 128). The long path already published
            # weights in [64, 96) at a barrier, freeing [0, 32).
            tot_ss_o = _norm_sum(
                ss_o,
                wave,
                lane,
                tmp_lds + (num_blocks <= 8).select(fx.Int32(64), fx.Int32(0)),
            )
            rstd_o = hw_rsq(tot_ss_o * fx.Float32(1.0 / H) + out_eps)
            stamp(3)
            if live:
                rstd_2 = _pair32(rstd_o, rstd_o)
                for i in range_constexpr(8):
                    m2 = _pair32(mix[2 * i], mix[2 * i + 1]) * rstd_2 * on_f[i]
                    mix[2 * i] = m2[0]
                    mix[2 * i + 1] = m2[1]
        return mix

    @traced
    def mix_before():
        # u: the new prefix, B: the blocks added with their softmax ratios. The softmax over blocks and prefix only adds one common
        # factor to B, so x = norm * (p * u + q * B), and u.u, u.k, u.B and B.B give p, q and the length of the mix behind one barrier.
        uu = fx.Float32(0.0)
        uk = fx.Float32(0.0)
        ub = fx.Float32(0.0)
        if live:
            for i in range_constexpr(8):
                a0 = bf_lo(u_p[i])
                a1 = bf_hi(u_p[i])
                uu = _fma32(a0, a0, uu)
                uk = _fma32(a0, qknw[2 * i], uk)
                ub = _fma32(a0, pm_b[2 * i], ub)
                uu = _fma32(a1, a1, uu)
                uk = _fma32(a1, qknw[2 * i + 1], uk)
                ub = _fma32(a1, pm_b[2 * i + 1], ub)
        s_uu, s_uk, s_ub, s_bb = _sum4(uu, uk, ub, pm_bb, wave, lane, tmp_lds)
        if const_expr(on_all_in is not None):
            on_all_in()  # every wave's packets are in, or this sum would not exist
        stamp(2)
        lg_p = s_uk * hw_rsq(s_uu * fx.Float32(1.0 / H) + ares_eps)
        top = fx.maxnumf(pm_max, lg_p)
        ep = hw_exp2((lg_p - top) * fx.Float32(LOG2E))
        eb = hw_exp2((pm_max - top) * fx.Float32(LOG2E))
        inv = fx.Float32(1.0) / (eb * pm_sum + ep)
        p = ep * inv
        q = eb * inv
        both = p * p * s_uu + q * q * s_bb
        sq = both + fx.Float32(2.0) * p * q * s_ub
        # Prefix and blocks nearly cancel: the three products no longer give the length, so add up the squares of the mix itself.
        # All waves have the same four sums, so all of them take the same way.
        if (
            uniform((sq * fx.Float32(64.0) < both).select(fx.Int32(1), fx.Int32(0)))
            != 0
        ):
            near = fx.Float32(0.0)
            if live:
                for i in range_constexpr(8):
                    e0 = _fma32(p, bf_lo(u_p[i]), pm_b[2 * i] * q)
                    e1 = _fma32(p, bf_hi(u_p[i]), pm_b[2 * i + 1] * q)
                    near = _fma32(e0, e0, near)
                    near = _fma32(e1, e1, near)
            sq = _norm_sum(near, wave, lane, tmp_lds + 96)
        r = (apply_out_norm != 0).select(
            hw_rsq(sq * fx.Float32(1.0 / H) + out_eps), fx.Float32(1.0)
        )
        stamp(3)
        mix = [fx.Float32(0.0) for _ in range_constexpr(16)]
        if live:
            p2 = p * r
            q2 = _pair32(q * r, q * r)
            for i in range_constexpr(8):
                bq = _pair32(pm_b[2 * i], pm_b[2 * i + 1]) * q2
                m2 = (
                    _pair32(
                        _fma32(p2, bf_lo(u_p[i]), bq[0]),
                        _fma32(p2, bf_hi(u_p[i]), bq[1]),
                    )
                    * on_f[i]
                )
                mix[2 * i] = m2[0]
                mix[2 * i + 1] = m2[1]
        return mix

    mix = [fx.Float32(0.0) for _ in range_constexpr(16)]
    if const_expr(PREMIX):
        if (num_blocks > 0) & (num_blocks <= 8):
            mix = mix_before()
        else:
            mix = mix_behind()
    else:
        mix = mix_behind()

    if live:
        r_dst = rsrc(dst_ptr)
        o0 = Vec.from_elements(
            [bf16_pair_i32(mix[2 * i], mix[2 * i + 1]) for i in range_constexpr(4)],
            fx.Int32,
        )
        o1 = Vec.from_elements(
            [
                bf16_pair_i32(mix[8 + 2 * i], mix[8 + 2 * i + 1])
                for i in range_constexpr(4)
            ],
            fx.Int32,
        )
        if const_expr(nz_ptr is not None):
            r_nz = rsrc(nz_ptr)
            bo.buffer_store(
                Vec.from_elements(
                    [pair_nonzero_i32(o0[i]) for i in range(4)], fx.Int32
                ),
                r_nz,
                tok_dw + c_dw0,
                cache_modifier=dst_cpol,
            )
            bo.buffer_store(
                Vec.from_elements(
                    [pair_nonzero_i32(o1[i]) for i in range(4)], fx.Int32
                ),
                r_nz,
                tok_dw + c_dw0 + 4,
                cache_modifier=dst_cpol,
            )
        if const_expr(nz2_ptr is not None):
            r_nz2 = rsrc(nz2_ptr)
            bo.buffer_store(
                Vec.from_elements(
                    [pair_nonzero_i32(o0[i]) for i in range(4)], fx.Int32
                ),
                r_nz2,
                tok_dw + c_dw0,
                cache_modifier=dst_cpol,
            )
            bo.buffer_store(
                Vec.from_elements(
                    [pair_nonzero_i32(o1[i]) for i in range(4)], fx.Int32
                ),
                r_nz2,
                tok_dw + c_dw0 + 4,
                cache_modifier=dst_cpol,
            )
        if const_expr(dst_copy):
            bo.buffer_store(o0, r_dst, tok_dw + c_dw0, cache_modifier=dst_cpol)
            bo.buffer_store(o1, r_dst, tok_dw + c_dw0 + 4, cache_modifier=dst_cpol)
    stamp(4)
    on_out()
    if const_expr(arm_mode == 1):
        if live:
            _rearm(own_sent_base, rank_stride_dw, tok_dw + c_dw0, tp_ranks, 2)


# ---------------------------------------------------------------------------
# Fixed M=64 Scratch Layout (~11.7 MB total -> 100% resident in 256 MB L2!)
# ---------------------------------------------------------------------------
def scratch_layout(act_mode: str) -> dict[str, tuple[int, int]]:
    assert act_mode in ("a8w4", "a4w4")
    m_max = 64
    lat_q_row = LAT if act_mode == "a8w4" else LAT // 2
    inter_q_row = ROU_I if act_mode == "a8w4" else ROU_I // 2
    regions = [
        ("x_k2", m_max * H * 2),  # K2 MLP AttnRes + post_attn_ln output [64, 7168] bf16
        ("x_rdy", m_max * 8),  # 64 tagged flags for K2 x_k2 rows
        ("rlogp", 2 * m_max * NE * 4),  # plain f32 [2, 64, 896] (2-way split-K router!)
        ("rlogp_pair", 2 * 48 * NE * 8),
        ("rlogp_rdy", 56 * 8),  # 56 tagged flags (28 x 2 halves)
        (
            "latp",
            m_max * (LAT // TP4) * 4,
        ),  # plain f32 [64, 896] (shard_front 2-way split-K latent!)
        (
            "latp_rdy",
            (LAT // 32 // TP4) * 8,
        ),  # 28 tagged flags for shard_front latent half 1
        (
            "sgup",
            8 * m_max * 32 * 4,
        ),  # plain f32 [8, 64, 32] (q=1 partial for sgu 88..95)
        ("sgup_rdy", 8 * 8),  # 8 tagged flags for sgu 88..95 q=1
        ("route_id", m_max * TOPK * 4),  # plain i32 [64, 16]
        ("route_wt", m_max * TOPK * 4),  # plain f32 [64, 16]
        ("route_rdy", 2 * 32 * TOPK * 8),  # 512 ID + 512 weight tags, or 64 row flags
        ("lat_q", m_max * lat_q_row),  # plain u8 [64, 3584 or 1792]
        ("lat_s", m_max * (LAT // 32)),  # plain u8 [64, 112]
        ("lat_rdy", (LAT // 32) * 8),  # 112 tagged flags
        ("sh_act", m_max * SH_I * 2),  # plain bf16 [64, 1536]
        ("sh_rdy", (SH_I // 16) * 8),  # 96 tagged flags
        ("inter_q", m_max * TOPK * inter_q_row),  # plain u8 [1024, 768 or 384]
        ("inter_s", m_max * TOPK * (ROU_I // 32)),  # plain u8 [1024, 24]
        ("ug_task_ready", 1024 * UG_N_BLOCKS * 8),  # One generation tag per UG task
        (
            "y2",
            m_max * TOPK * LAT * 2,
        ),  # plain bf16 [1024, 3584] = 7.34 MB (L2-resident, zero atomics!)
        ("down_rdy", BLOCKS * 8),  # 256 tagged flags
        ("lat_out", m_max * LAT * 2),  # plain bf16 [64, 3584]
        ("pss", 128 * 8),  # up to 128 tagged f32 partial sum-of-squares
        ("shp", m_max * UP_N * 2),  # plain bf16 [64, 1792]
        ("shp_rdy", (UP_N // 32) * 8),  # 56 tagged flags
        (
            "lat_pair",
            (LAT // 32) * 72 * 8,
        ),  # M<=8: per 32 columns, 8 rows of 8 FP8 dwords, 8 scales
        (
            "inter_pair",
            8 * TOPK * 216 * 8,
        ),  # M<=8: per pick, 192 FP8 dwords and 24 scales
        (
            "lat_inv",
            8 * LAT * 2,
        ),  # M<=8: complemented BF16 pairs [8, 3584], all zero between launches
        (
            "y2_tag",
            8 * TOPK * 112 * 4,
        ),  # M<=8: launch generation per pick and 32 columns
        ("dn_ctr", 256),  # M<=8: next free W2 job, 0 between launches
        (
            "y2_inv",
            8 * TOPK * LAT * 2,
        ),  # M<=8: complemented BF16 pairs [128, 3584], all zero between launches
        (
            "latq_inv",
            8 * LAT,
        ),  # M<=8: complemented FP8 latents [8, 3584], all zero between launches
        (
            "lats_inv",
            8 * (LAT // 32),
        ),  # M<=8: complemented scales [8, 112], all zero between launches
        (
            "x_tag",
            8 * XT_STRIDE,
        ),  # M<=8: tagged row flags for x_inv, one copy per chip column
        (
            "x_inv",
            8 * H * 2,
        ),  # M<=8: x without zero pairs [8, 7168], all zero between launches
        ("x_inv2", 8 * H * 2),  # M<=8: the same for the latent tiles
    ]
    out: dict[str, tuple[int, int]] = {}
    off = 0
    for name, nbytes in regions:
        off = (off + 255) // 256 * 256
        out[name] = (off, nbytes)
        off += nbytes
    out["_total"] = (off, 0)
    return out


def _inspect_elf(compiled, kname: str, block_threads: int) -> dict[str, int]:
    """Audit compiled ELF for occ >= 1, 0 VGPR spills, VGPR/SGPR counts, and LDS size."""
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


# ---------------------------------------------------------------------------
# High-In-Flight 16-Wave BF16 TDM GEMM Helpers (zero-extra-LDS red overlay!)
# ---------------------------------------------------------------------------
def _red_addr(row, width, col, part, mode):
    # Keep each 4-float vector contiguous. Spread the 16 WMMA writer
    # lanes over the 16 LDS bank groups, then undo the same XOR on
    # packet reads. Each row keeps all of its original columns.
    if mode == 0:
        return row * width + col + part
    if width == 16:
        xor_off = row & 12
    else:
        xor_off = ((row & 14) << 1) ^ ((row & 2) << 3)
    return row * width + ((col + (part // 4) * 4) ^ xor_off) + (part % 4)


def _nap(units: int):
    for n in [120] * (units // 120) + [units % 120] * (units % 120 > 0):
        rocdl.s_sleep(n)


def _hold_plan(k_tiles: int, nb: int, hold: int, burst: int):
    """Order of B issues and moves to VGPRs: (op, tile, transfers to leave in flight or -1).

    Tile t lives in slot t % nb, free once tile t - nb has moved out.
    """
    assert hold + nb >= k_tiles
    plan, issued = [], 0
    for _ in range(min(burst, nb, k_tiles)):
        plan.append(("issue", issued, -1))
        issued += 1
    for t in range(hold):
        plan.append(("hold", t, issued - 1 - t))
        while issued < min(k_tiles, nb + t + 1) and issued - t - 1 < burst:
            plan.append(("issue", issued, -1))
            issued += 1
    while issued < k_tiles:
        plan.append(("issue", issued, burst - 1))
        issued += 1
    return plan


@traced
def _bf16_tdm_gemm_deep(
    a_ptr,
    b_ptr,
    m_rt,
    k_start: int,
    k_tiles: int,
    bk: int,
    k_stride_a: int,
    k_stride_b: int,
    m_max: int,
    bn: int,
    nb: int,
    pro: int,
    a_smem_ptr,
    b_smem_ptr,
    red_ptr,
    wave,
    lane,
    cpol_a=CPOL_DEFAULT,
    cpol_b=CPOL_NT,
    wait_a_fn=None,
    half_a=False,
    red_mode: int = 0,
    hold: int = -1,
    stamp=lambda k, w=0: None,
    wait_row_fn=None,
    on_issued=None,
    win: int = 0,
    st0: int = 0,
    direct_a_fn=None,
    burst: int = 0,
    pre: int = 0,
    on_done=None,
    red_free: bool = False,
):
    """Deep-pipelined 16-wave BF16 TDM GEMM (nb >= pro + 2 -> 1 barrier/tile, 64+ KB/CU!).

    With hold >= 0 all of B streams in before A: the first `hold` tiles move to VGPRs
    and free their LDS slots for the last ones.
    """
    mt = m_max // 16
    row_stride = bk + BF16_LDS_PAD
    n_waves = bn // 16
    k_waves = WAVES // n_waves
    k_steps_per_wave = (bk // 32) // k_waves
    wn = wave % n_waves
    wk = wave // n_waves
    lane16 = lane % 16
    kh = lane // 16

    stored_rows = 8 if half_a else m_max
    a_stage_elems = stored_rows * row_stride
    b_stage_elems = bn * row_stride
    a_stage_bytes = a_stage_elems * 2
    b_stage_bytes = b_stage_elems * 2
    a_lds_base = fx.Int32(fx.ptrtoint(a_smem_ptr))
    b_lds_base = fx.Int32(fx.ptrtoint(b_smem_ptr))

    g1_a = tdm_group1_padded(
        bk,
        stored_rows,
        2,
        stride=k_stride_a,
        pad_interval=bk,
        pad_amount=BF16_LDS_PAD,
        oob_outer=m_rt,
    )
    g1_b16 = tdm_group1_padded(
        bk, 16, 2, stride=k_stride_b, pad_interval=bk, pad_amount=BF16_LDS_PAD
    )

    def issue_b(slot, kt):
        k_off_b = fx.Int64((k_start + kt * bk) * 2)
        if wave == 0:
            tdm_load(
                tdm_group0(b_lds_base + slot * b_stage_bytes, b_ptr + k_off_b),
                g1_b16,
                cache_policy=cpol_b,
            )
        if const_expr(bn == 32):
            if wave == 1:
                tdm_load(
                    tdm_group0(
                        b_lds_base + slot * b_stage_bytes + 16 * row_stride * 2,
                        b_ptr + fx.Int64(16 * k_stride_b * 2) + k_off_b,
                    ),
                    g1_b16,
                    cache_policy=cpol_b,
                )

    def issue_a(slot, kt):
        a_owner = 2 if bn == 32 else 1
        if wave == a_owner:
            k_off_a = fx.Int64((k_start + kt * bk) * 2)
            tdm_load(
                tdm_group0(a_lds_base + slot * a_stage_bytes, a_ptr + k_off_a),
                g1_a,
                cache_policy=cpol_a,
            )

    pro_c = min(pro, k_tiles)

    def load_b(slot, ks):
        b_off = (
            slot * b_stage_elems
            + (wn * 16 + lane16) * row_stride
            + wk * 32
            + kh * 8
            + ks * k_waves * 32
        )
        b0 = Vec(
            fx.ptr_load(b_smem_ptr + b_off, result_type=T.vec(8, fx.BFloat16.ir_type))
        )
        b1 = Vec(
            fx.ptr_load(
                b_smem_ptr + (b_off + 16), result_type=T.vec(8, fx.BFloat16.ir_type)
            )
        )
        return b0.shuffle(b1, list(range(16)))

    held = []
    va = []
    a_vec = hold >= 0 and ((half_a and bool(FRONT_AVEC)) or direct_a_fn is not None)
    pro_a = min(nb - 1, k_tiles)
    # Vector loads of A: a wave streams 512-byte runs of one row.
    a_row = wave * stored_rows // WAVES
    a_col0 = (wave % (WAVES // stored_rows)) * 256
    a_runs = bk * stored_rows // (WAVES * 256)

    def load_a(kt):
        r_a = rsrc(a_ptr)
        vs = []
        for run in range_constexpr(a_runs):
            col = k_start + kt * bk + a_col0 + run * 256
            vs.append(
                Vec(
                    bo.buffer_load(
                        r_a,
                        (a_row * k_stride_a + col) // 2 + lane * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=cpol_a,
                    )
                )
            )
        va.append(vs)

    def put_a(kt):
        for run in range_constexpr(a_runs):
            v = va[kt][run]
            v = Vec.from_elements(
                [(a_row < m_rt).select(v[i], fx.Int32(0)) for i in range(4)], fx.Int32
            )
            dst = (
                (kt % nb) * a_stage_elems
                + a_row * row_stride
                + a_col0
                + run * 256
                + lane * 8
            )
            fx.ptr_store(v.bitcast(fx.BFloat16), a_smem_ptr + dst)

    if const_expr(hold >= 0):
        assert wait_a_fn is not None
        plan = _hold_plan(k_tiles, nb, hold, burst or FRONT_BURST or nb)
        for i in range_constexpr(len(plan)):
            op, t, left = plan[i]
            if const_expr(left >= 0):
                tdm_wait(left)
            if const_expr(op == "issue"):
                if const_expr(t >= pre):
                    issue_b(t % nb, t)
            else:
                lds_barrier()
                held.append([load_b(t % nb, ks) for ks in range(k_steps_per_wave)])
                lds_barrier()
        stamp(32)
        if const_expr(direct_a_fn is not None):
            va.extend(direct_a_fn(k_start, k_tiles))
        elif const_expr(a_vec and wait_row_fn is not None):
            wait_row_fn(a_row)
        else:
            wait_a_fn()
        if const_expr(direct_a_fn is not None):
            pass
        elif const_expr(a_vec):
            for kt in range_constexpr(k_tiles):
                load_a(kt)
        else:
            for s in range_constexpr(pro_a):
                issue_a(s, s)
    elif const_expr(wait_a_fn is not None or direct_a_fn is not None):
        # Pre-stream ALL pro_c B-tiles from HBM while waiting for A (K2 AttnRes overlap!)
        for s in range_constexpr(pro_c):
            if const_expr(win and s >= win):
                tdm_wait(win - 1)
            if const_expr(s >= pre):
                issue_b(s, s)
        if const_expr(direct_a_fn is not None):
            va.extend(direct_a_fn(k_start, k_tiles))
        else:
            wait_a_fn()
            for s in range_constexpr(pro_c):
                issue_a(s, s)
    else:
        if const_expr(st0):
            stamp(st0 + 4)
        for s in range_constexpr(pro_c):
            issue_b(s, s)
            if const_expr(st0 and s == 0):
                stamp(st0 + 5)
            issue_a(s, s)
        if const_expr(on_issued is not None):
            on_issued()
        if const_expr(st0):
            stamp(st0 + 3)

    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(mt)]
    for acc in accs:
        acc.store(Vec.filled(8, 0.0, fx.Float32))
    fb = fx.make_rmem_tensor(16, fx.BFloat16)
    fa = fx.make_rmem_tensor(16, fx.BFloat16)

    def compute_slot(slot, b_held=None):
        a_base0 = (
            slot * a_stage_elems
            + (lane16 % 8 if half_a else lane16) * row_stride
            + wk * 32
            + kh * 8
        )
        for ks in range_constexpr(k_steps_per_wave):
            # Each K wave visits the same columns in the same order as BK=256.
            # A BK=512 tile contains two consecutive 256-column groups.
            koff = ks * k_waves * 32
            fb.store(load_b(slot, ks) if b_held is None else b_held[ks])
            for mi in range_constexpr(mt):
                a_off = a_base0 + mi * 16 * row_stride + koff
                a0 = Vec(
                    fx.ptr_load(
                        a_smem_ptr + a_off, result_type=T.vec(8, fx.BFloat16.ir_type)
                    )
                )
                a1 = Vec(
                    fx.ptr_load(
                        a_smem_ptr + a_off + 16,
                        result_type=T.vec(8, fx.BFloat16.ir_type),
                    )
                )
                fa.store(a0.shuffle(a1, list(range(16))))
                fx.gemm(mma, accs[mi], fb, fa, accs[mi])

    if const_expr(a_vec):
        # Each batch needs no barrier: its A tiles and B tiles are all resident.
        for kb in range_constexpr(0, k_tiles, nb):
            end = min(kb + nb, k_tiles)
            for kt in range_constexpr(kb, end):
                put_a(kt)
            if const_expr(end > hold):
                tdm_wait(k_tiles - end)
            lds_barrier()
            stamp(33 if kb == 0 else 35)
            for kt in range_constexpr(kb, end):
                compute_slot(kt % nb, held[kt] if kt < hold else None)
            if const_expr(end < k_tiles):
                lds_barrier()
                stamp(34)
    elif const_expr(hold >= 0):
        for kt in range_constexpr(k_tiles):
            if wave == (2 if bn == 32 else 1):
                tdm_wait(min(kt + pro_a, k_tiles) - 1 - kt)
                if const_expr(kt in (0, 6, 13)):
                    stamp({0: 33, 6: 34, 13: 35}[kt], 2)
            else:
                tdm_wait(k_tiles - 1 - kt)
                if const_expr(kt in (6, 7, 13)):
                    stamp({6: 36, 7: 37, 13: 38}[kt])
            lds_barrier()
            if const_expr(kt + pro_a < k_tiles):
                issue_a((kt + pro_a) % nb, kt + pro_a)
            compute_slot(kt % nb, held[kt] if kt < hold else None)

    one_bar = nb >= pro_c + (1 if half_a else 2)
    steady = k_tiles - pro_c if hold < 0 else 0
    for kt in range_constexpr(steady):
        tdm_wait(pro_c - 1)
        if const_expr(st0):
            if const_expr(kt == 0):
                stamp(st0)
        elif const_expr(kt in (0, 6, 7)):
            stamp({0: 33, 6: 34, 7: 37}[kt])
        if const_expr(direct_a_fn is not None):
            put_a(kt)  # tile kt - nb left this slot before the last barrier
        lds_barrier()
        nxt_kt = kt + pro_c
        issue_b(nxt_kt % nb, nxt_kt)
        if const_expr(direct_a_fn is None):
            issue_a(nxt_kt % nb, nxt_kt)
        compute_slot(kt % nb)
        if const_expr(not one_bar):
            lds_barrier()

    for q in range_constexpr(pro_c if hold < 0 else 0):
        tdm_wait(pro_c - 1 - q)
        if const_expr(st0 and q == pro_c - 1):
            stamp(st0 + 1)
        if const_expr(direct_a_fn is not None and hold < 0):
            put_a(steady + q)
        lds_barrier()
        compute_slot((steady + q) % nb)
        if const_expr((not one_bar) and (q + 1 < pro_c)):
            lds_barrier()

    # Safe to overwrite overlaid red_ptr after lds_barrier()!
    if const_expr(
        not red_free
    ):  # red_free: red_ptr is a part of LDS that no A or B slot uses
        lds_barrier()
    stamp(st0 + 2 if st0 else 39)
    if const_expr(on_done is not None):
        on_done()  # no wave reads the A and B slots any more; red_ptr lies in the A slots
    for mi in range_constexpr(mt):
        v = accs[mi].load()
        m_row = mi * 16 + lane16
        red_row = wk * m_max + m_row
        red_col = wn * 16 + kh * 8
        for i in range_constexpr(8):
            off = _red_addr(red_row, bn, red_col, i, red_mode)
            fx.ptr_store(v[i], red_ptr + off)
    lds_barrier()


@traced
def _bf16_tdm_gemm_allb(
    a_ptr,
    b_ptr,
    m_rt,
    k_tiles: int,
    bk: int,
    k_stride_a: int,
    k_stride_b: int,
    m_max: int,
    bn: int,
    a_nb: int,
    a_smem_ptr,
    b_smem_ptr,
    red_ptr,
    wave,
    lane,
    cpol_a=CPOL_DEV,
    cpol_b=CPOL_NT,
    on_before_a=None,
    red_mode: int = 0,
    on_a=None,
    on_done=None,
    a_poll=None,
    up8: bool = False,
    b_there=None,
):
    """ALL-B-UPFRONT 16-wave TDM GEMM for Tail (up_proj 7x512=115KB, sdown 6x256=98KB)!"""
    mt = m_max // 16
    row_stride = bk + BF16_LDS_PAD
    n_waves = bn // 16
    k_waves = WAVES // n_waves
    k_steps_per_wave = (bk // 32) // k_waves
    wn = wave % n_waves
    wk = wave // n_waves
    lane16 = lane % 16
    kh = lane // 16

    a_stage_elems = m_max * row_stride
    b_stage_elems = bn * row_stride
    a_stage_bytes = a_stage_elems * 2
    b_stage_bytes = b_stage_elems * 2
    a_lds_base = fx.Int32(fx.ptrtoint(a_smem_ptr))
    b_lds_base = fx.Int32(fx.ptrtoint(b_smem_ptr))

    g1_a = tdm_group1_padded(
        bk,
        (8 if up8 else m_max),
        2,
        stride=k_stride_a,
        pad_interval=bk,
        pad_amount=BF16_LDS_PAD,
        oob_outer=m_rt,
    )
    g1_b16 = tdm_group1_padded(
        bk, 16, 2, stride=k_stride_b, pad_interval=bk, pad_amount=BF16_LDS_PAD
    )

    for kt in range_constexpr(0 if NO_TW else k_tiles):
        if (wave == kt) if b_there is None else (wave == kt) & (b_there == 0):
            k_off_b = fx.Int64(kt * bk * 2)
            tdm_load(
                tdm_group0(b_lds_base + kt * b_stage_bytes, b_ptr + k_off_b),
                g1_b16,
                cache_policy=cpol_b,
            )
            if const_expr(bn == 32):
                tdm_load(
                    tdm_group0(
                        b_lds_base + kt * b_stage_bytes + 16 * row_stride * 2,
                        b_ptr + fx.Int64(16 * k_stride_b * 2) + k_off_b,
                    ),
                    g1_b16,
                    cache_policy=cpol_b,
                )

    if const_expr(on_before_a is not None):
        on_before_a()

    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    accs = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(mt)]
    for acc in accs:
        acc.store(Vec.filled(8, 0.0, fx.Float32))
    fb = fx.make_rmem_tensor(16, fx.BFloat16)
    fa = fx.make_rmem_tensor(16, fx.BFloat16)

    def compute_tile(a_slot, b_slot):
        b_base = (
            b_slot * b_stage_elems
            + (wn * 16 + lane16) * row_stride
            + wk * (k_steps_per_wave * 32)
            + kh * 8
        )
        a_base0 = (
            a_slot * a_stage_elems
            + ((lane16 & 7) if up8 else lane16) * row_stride
            + wk * (k_steps_per_wave * 32)
            + kh * 8
        )
        for ks in range_constexpr(k_steps_per_wave):
            koff = ks * 32
            b0 = Vec(
                fx.ptr_load(
                    b_smem_ptr + (b_base + koff),
                    result_type=T.vec(8, fx.BFloat16.ir_type),
                )
            )
            b1 = Vec(
                fx.ptr_load(
                    b_smem_ptr + (b_base + koff + 16),
                    result_type=T.vec(8, fx.BFloat16.ir_type),
                )
            )
            fb.store(b0.shuffle(b1, list(range(16))))
            for mi in range_constexpr(mt):
                a_off = a_base0 + mi * 16 * row_stride + koff
                a0 = Vec(
                    fx.ptr_load(
                        a_smem_ptr + a_off, result_type=T.vec(8, fx.BFloat16.ir_type)
                    )
                )
                a1 = Vec(
                    fx.ptr_load(
                        a_smem_ptr + a_off + 16,
                        result_type=T.vec(8, fx.BFloat16.ir_type),
                    )
                )
                fa.store(a0.shuffle(a1, list(range(16))))
                fx.gemm(mma, accs[mi], fb, fa, accs[mi])

    if const_expr(a_poll is not None):
        a_poll()
        if wave < k_tiles:
            tdm_wait(0)
        lds_barrier()
        if const_expr(on_a is not None):
            on_a()
        for kt in range_constexpr(k_tiles):
            compute_tile(kt, kt)
    elif const_expr(a_nb >= k_tiles):
        # Waves 8..8+k_tiles-1 issue ALL A tiles in parallel (disjoint from B waves 0..k_tiles-1)!
        for kt in range_constexpr(k_tiles):
            if wave == (8 + kt):
                tdm_load(
                    tdm_group0(
                        a_lds_base + kt * a_stage_bytes, a_ptr + fx.Int64(kt * bk * 2)
                    ),
                    g1_a,
                    cache_policy=cpol_a,
                )
        if (wave < k_tiles) | ((wave >= 8) & (wave < 8 + k_tiles)):
            tdm_wait(0)
        lds_barrier()
        if const_expr(on_a is not None):
            on_a()
        for kt in range_constexpr(k_tiles):
            compute_tile(kt, kt)
    else:

        def issue_a(slot, kt):
            if wave == 7:
                tdm_load(
                    tdm_group0(
                        a_lds_base + slot * a_stage_bytes, a_ptr + fx.Int64(kt * bk * 2)
                    ),
                    g1_a,
                    cache_policy=cpol_a,
                )

        pro_a = min(a_nb - 1, k_tiles)
        for s in range_constexpr(pro_a):
            issue_a(s, s)

        for kt in range_constexpr(k_tiles):
            if wave == kt:
                tdm_wait(0)
            if wave == 7:
                rem_a = min(pro_a - 1, k_tiles - 1 - kt)
                tdm_wait(rem_a)
            lds_barrier()
            if const_expr(kt + pro_a < k_tiles):
                issue_a((kt + pro_a) % a_nb, kt + pro_a)
            compute_tile(kt % a_nb, kt)

    lds_barrier()
    for mi in range_constexpr(mt):
        v = accs[mi].load()
        m_row = mi * 16 + lane16
        red_row = wk * m_max + m_row
        red_col = wn * 16 + kh * 8
        for i in range_constexpr(8):
            off = _red_addr(red_row, bn, red_col, i, red_mode)
            fx.ptr_store(v[i], red_ptr + off)
    lds_barrier()
    if const_expr(on_done is not None):
        on_done()


# ---------------------------------------------------------------------------
# KDA of the next layer behind the tail of this MoE, in the same launch (kda_flip)
# ---------------------------------------------------------------------------
FLIP_NB = 7  # tiles of W_in (64 rows x 256 columns, 32 KB) in LDS
# Early workgroups: the shared-down half, free 10 to 14 us before x. Late ones: up projection, free 5 to 6 us before x.
FLIP_S_PRE = 2  # tiles they ask for in front of their last packets: loads behind packets wait for the acknowledgement
FLIP_S_WIN = 3  # tiles in flight per workgroup as long as the MoE tail may still run
FLIP_S_H1 = 12  # tiles in VGPRs before they ask for x
FLIP_S_H2 = 0  # further ones that move to VGPRs while x travels to LDS
FLIP_U_PRE = 7
FLIP_U_VG = 4  # initial UP-owned KDA tiles loaded into registers
FLIP_U_WIN = 7
FLIP_U_H1 = 8
FLIP_U_H2 = 3
FLIP_UP = H // 4 // 16  # tail workgroups of the up projection
FLIP_EARLY = 128  # tail workgroups 112..223 and 232..247
FLIP_FLAG = 64  # first of the x flags in the free part of the pss mailbox
FLIP_KT = H // 256
FLIP_ROW = 256 + BF16_LDS_PAD
FLIP_B = 64 * FLIP_ROW + BF16_LDS_PAD  # values of one W_in tile in LDS
FLIP_A = 8 * FLIP_ROW + BF16_LDS_PAD  # values of one tile of x in LDS


def _flip_tile_of(tbid):
    """Tile of the input projection for a tail workgroup: the shared-down half first, the rest on the up projection.

    None (a number behind the last tile) for the latent receivers 224..231 and the final AttnRes 248..255. The tiles that
    release every head are the last three, they go to the workgroups that are free first.
    """
    n = _KDA.xcc_tile_count()
    early = ((tbid >= FLIP_UP) & (tbid < 224)) | ((tbid >= 232) & (tbid < 248))
    pos = (tbid < 224).select(tbid - FLIP_UP, tbid - (FLIP_UP + 8))
    rpos = fx.Int32(127) - pos
    late = tbid < n - FLIP_EARLY
    return uniform(
        early.select(
            n - 1 - rpos, late.select(n - 1 - FLIP_EARLY - tbid, fx.Int32(_KDA.N_IN))
        )
    )


def _flip_b_of(tile, wave, w_ptr, b_ptr):
    # W_in: every wave loads four of the 64 rows. The last tile ends behind the matrix, its idle waves repeat valid rows.
    row = uniform(fx.min(tile * 64 + wave * 4, fx.Int32(_KDA.N_IN - 4)))
    src = w_ptr + fx.Int64(row) * fx.Int64(H * 2)
    dst = uniform(fx.Int32(fx.ptrtoint(b_ptr)) + wave * (4 * FLIP_ROW * 2))
    return (
        src,
        dst,
        tdm_group1_padded(
            256, 4, 2, stride=H, pad_interval=256, pad_amount=BF16_LDS_PAD
        ),
    )


def _flip_b_load(t, b_of):
    src, dst, g1 = b_of
    tdm_load(
        tdm_group0(dst + (t % FLIP_NB) * (FLIP_B * 2), src + fx.Int64(t * 512)),
        g1,
        cache_policy=CPOL_NT,
    )


def _flip_first(tile, wave, w_ptr, b_ptr, n):
    """The first n tiles of W_in. Every wave has no other tensor load in flight here."""
    b_of = _flip_b_of(tile, wave, w_ptr, b_ptr)
    for t in range(n):
        _flip_b_load(t, b_of)


def _flip_vread(tile, wave, lane, w_ptr):
    # Late tiles are 0..66 and fully inside W_in. The other UP groups
    # select an aligned out-of-bounds row, never the large idle tile ID.
    src = rsrc_bounded(w_ptr, _KDA.N_IN * H * 2)
    row0 = uniform(
        (tile < _KDA.xcc_tile_count()).select(tile * 64, fx.Int32(_KDA.N_IN))
    )
    col = lane * 4
    held = []
    for t in range(FLIP_U_VG):
        for r in range(4):
            i = (row0 + wave * 4 + r) * (H // 2) + t * 128 + col
            held.append(
                Vec(
                    bo.buffer_load(
                        src, i, vec_width=4, dtype=T.i32, cache_modifier=CPOL_NT
                    )
                )
            )
    rocdl.sched_barrier(0)
    return held


@traced
def _sdown_ahead(w_ptr, b_ptr, wave, k_tiles: int, bk: int):
    """All weights of one shared-down tile, as _bf16_tdm_gemm_allb asks for them."""
    stage = 32 * (bk + BF16_LDS_PAD) * 2
    g1 = tdm_group1_padded(
        bk, 16, 2, stride=SH_I, pad_interval=bk, pad_amount=BF16_LDS_PAD
    )
    if wave < k_tiles:
        dst = uniform(fx.Int32(fx.ptrtoint(b_ptr)) + wave * stage)
        src = w_ptr + fx.Int64(uniform(wave * (bk * 2)))
        for h in range_constexpr(2):
            tdm_load(
                tdm_group0(dst + h * (stage // 2), src + fx.Int64(h * 16 * SH_I * 2)),
                g1,
                cache_policy=CPOL_NT,
            )


@traced
def _flip_uahead(tile, wave, w_ptr, b_ptr):
    # Behind the UP partial barrier like _flip_vcommit, but in front of the packets of the last wave: its loads do not wait for acknowledgements.
    if tile < _KDA.xcc_tile_count():
        b_of = _flip_b_of(tile, wave, w_ptr, b_ptr)
        for t in range_constexpr(FLIP_U_VG, FLIP_U_PRE):
            _flip_b_load(t, b_of)


@traced
def _flip_vcommit(tile, wave, lane, w_ptr, b_ptr, held):
    # This hook runs behind the UP partial barrier. Only partials and
    # route state below byte 23,168 remain live. The first LDS barrier
    # in _flip_next_kda drains every vector store before consumption.
    if tile < _KDA.xcc_tile_count():
        if const_expr(not (UP_SEND_FIRST and UP_LOAD_FIRST)):
            b_of = _flip_b_of(tile, wave, w_ptr, b_ptr)
            for t in range_constexpr(FLIP_U_VG, FLIP_U_PRE):
                _flip_b_load(t, b_of)
        for t in range_constexpr(FLIP_U_VG):
            for r in range_constexpr(4):
                off = t * FLIP_B + (wave * 4 + r) * FLIP_ROW + lane * 8
                fx.ptr_store(held[t * 4 + r].bitcast(fx.BFloat16), b_ptr + off)


@traced
def _flip_epilogue(tile, wave, lane, m_rt, red_ptr, y_buf):
    # As in the KDA module: add the four K parts in order, one BF16 store of 16 bytes per lane.
    wn, wk = wave // 4, wave % 4
    if wk == 0:
        parts = []
        for kw in range_constexpr(4):
            off = ((wn * 4 + kw) * WAVE_SIZE + lane) * 8
            parts.append(
                [
                    Vec(fx.ptr_load(red_ptr + off, result_type=T.vec(4, T.f32))),
                    Vec(fx.ptr_load(red_ptr + (off + 4), result_type=T.vec(4, T.f32))),
                ]
            )
        sums = [parts[0][e // 4][e % 4] for e in range(8)]
        for kw in range_constexpr(1, 4):
            sums = [sums[e] + parts[kw][e // 4][e % 4] for e in range(8)]
        row = lane % 16
        col = tile * 64 + wn * 16 + (lane // 16) * 8
        if (row < m_rt) & (col < _KDA.N_IN):
            _KDA.buf_copy_store(
                y_buf,
                fx.Int32(row * _KDA.N_IN + col) // 8,
                fx.Vector.from_elements(sums, fx.Float32).to(fx.BFloat16),
                fx.BFloat16,
                unit_elems=8,
                cache_modifier=_KDA.CPOL_DEV_HT,
            )


def _flip_in_proj(
    tile,
    wave,
    lane,
    m_rt,
    x_ptr,
    w_ptr,
    y_buf,
    a_ptr,
    b_ptr,
    red_ptr,
    on_issued,
    wait_x,
    pre,
    win,
    h1,
    h2,
):
    """64 output columns of the input projection. W_in streams in before x exists.

    The first `pre` tiles are already on the way (_flip_first). The first tiles go to VGPRs and free their LDS slots, so
    h1 + NB of the 28 tiles are resident when x comes. From then on every product frees one register set, which takes the
    next tile out of LDS. Products and sums keep the order of _emit_tdm_gemm_stage in the KDA module, so the bits stay
    the same.
    """
    kt_all, nb, held = FLIP_KT, FLIP_NB, h1 + h2
    assert (
        h1 + nb <= kt_all and nb + 2 <= 10 and pre <= win <= nb and held + 1 <= kt_all
    )
    wn, wk = wave // 4, wave % 4
    lane16, kh = lane % 16, lane // 16
    v8 = T.vec(8, fx.BFloat16.ir_type)
    k_bytes = H * 2

    b_of = _flip_b_of(tile, wave, w_ptr, b_ptr)
    # x: eight tiles per round, a wave loads four rows of one tile. Rows behind the last one are never stored.
    row_a = uniform((wave % 2) * 4)
    from_a = uniform((row_a < m_rt).select(row_a, fx.Int32(0)))
    src_a = x_ptr + fx.Int64(from_a) * fx.Int64(k_bytes)
    dst_a = uniform(
        fx.Int32(fx.ptrtoint(a_ptr))
        + (wave // 2) * (FLIP_A * 2)
        + row_a * (FLIP_ROW * 2)
    )

    # In the UP path the VGPR prefix represents already completed entries
    # at KDA entry. Every suffix count behind a real request stays identical.
    fifo = [
        ("b", t) for t in range(pre)
    ]  # tensor loads of a wave in issue order. They retire in this order.
    st = dict(landed=0, issued=pre, free=0)
    regs = {}

    def need(what):
        at = fifo.index(what)
        if at < st["landed"]:
            return False
        tdm_wait(len(fifo) - 1 - at)
        st["landed"] = at + 1
        return True

    def issue_b(limit):
        while st["issued"] < min(limit, kt_all, st["free"] + nb):
            t = st["issued"]
            _flip_b_load(t, b_of)
            fifo.append(("b", t))
            st["issued"] = t + 1
            assert len(fifo) - st["landed"] <= 10

    def issue_a(rnd, g1_a):
        kt = uniform(fx.min(fx.Int32(wave // 2) + rnd * 8, fx.Int32(kt_all - 1)))
        tdm_load(
            tdm_group0(
                dst_a + (rnd % 2) * (8 * FLIP_A * 2),
                src_a + fx.Int64(kt) * fx.Int64(512),
            ),
            g1_a,
            cache_policy=_KDA.CPOL_DEV_HT,
        )
        fifo.append(("a", rnd))
        assert len(fifo) - st["landed"] <= 10

    def read(ptr, base):
        out = []
        for ks in range(2):
            lo = Vec(fx.ptr_load(ptr + (base + ks * 32), result_type=v8))
            hi = Vec(fx.ptr_load(ptr + (base + ks * 32 + 16), result_type=v8))
            out.append(lo.shuffle(hi, list(range(16))))
        return out

    def read_b(t):
        return read(
            b_ptr, (t % nb) * FLIP_B + (wn * 16 + lane16) * FLIP_ROW + wk * 64 + kh * 8
        )

    def read_a(t):
        return read(
            a_ptr, (t % 16) * FLIP_A + (lane16 % 8) * FLIP_ROW + wk * 64 + kh * 8
        )

    def move(t, limit):
        need(("b", t))
        lds_barrier()  # tile t is there for all waves, and all of them have read the tiles before it
        st["free"] = t
        issue_b(limit)
        regs[t] = read_b(t)

    issue_b(win)
    on_issued()
    for t in range(h1):
        move(t, t + 1 + win)
    lds_barrier()
    st["free"] = h1
    issue_b(kt_all)

    wait_x()
    g1_a = tdm_group1_padded(
        256,
        4,
        2,
        stride=H,
        pad_interval=256,
        pad_amount=BF16_LDS_PAD,
        oob_outer=m_rt - from_a,
    )
    issue_a(0, g1_a)
    issue_a(1, g1_a)
    for t in range(h1, held):
        move(t, kt_all)

    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    acc = fx.make_rmem_tensor(8, fx.Float32)
    acc.store(Vec.filled(8, 0.0, fx.Float32))
    fb = fx.make_rmem_tensor(16, fx.BFloat16)
    fa = fx.make_rmem_tensor(16, fx.BFloat16)
    for kt in range(kt_all):
        nxt = kt + held
        rnd = kt // 8
        new_a = kt % 8 == 0 and kt >= 8 and rnd + 1 <= (kt_all - 1) // 8
        landed = [need(("a", rnd))] if kt % 8 == 0 else []
        if nxt < kt_all:
            landed.append(need(("b", nxt)))
        if (
            any(landed)
            or new_a
            or st["free"] < min(nxt, kt_all)
            and st["issued"] < kt_all
        ):
            lds_barrier()
            st["free"] = min(nxt, kt_all)
        issue_b(kt_all)
        if new_a:
            issue_a(rnd + 1, g1_a)  # into the slots of round rnd - 1
        if nxt < kt_all:
            regs[nxt] = read_b(nxt)
        va, vb = read_a(kt), regs.pop(kt)
        for ks in range(2):
            fb.store(vb[ks])
            fa.store(va[ks])
            fx.gemm(mma, acc, fb, fa, acc)
    assert st["issued"] == kt_all and not regs and st["landed"] == len(fifo)

    lds_barrier()
    v = acc.load()
    for e in range(8):
        fx.ptr_store(v[e], red_ptr + ((wave * WAVE_SIZE + lane) * 8 + e))
    lds_barrier()
    _flip_epilogue(tile, wave, lane, m_rt, red_ptr, y_buf)


@traced
def _flip_next_kda(
    desc_ptr,
    w_in_ptr,
    in_a,
    in_b,
    in_red,
    klds,
    plds,
    gen_lds,
    kda_key,
    bid,
    tile,
    late,
    tid,
    wave,
    lane,
    m_rt,
    gen,
    p_flag,
    moe_health,
):
    """Whole KDA stage k1_pre of the next layer. x comes from the final AttnRes of this launch."""
    lds_barrier()  # the stage LDS of the MoE is dead in this workgroup
    rocdl.disable_xdl_arb_stall()
    _code_mark("kda_in")
    if wave < 3:
        _prefetch_mark(wave, "kda_in", 0, 3)
    r_desc = rsrc(desc_ptr)

    def raw(idx):
        return Vec(bo.buffer_load(r_desc, 2 * idx, vec_width=2, dtype=T.i32))

    def i64(v):
        return (fx.Int64(uniform(v[1])) << 32) | fx.Int64(fx.Uint32(uniform(v[0])))

    def ptr(idx, elem):
        pt = fx.PointerType.get(
            elem.ir_type, address_space=fx.AddressSpace.Global, alignment=16
        )
        return fx.inttoptr(pt, i64(raw(idx)))

    def scalar(idx):
        return uniform(
            fx.Int32(bo.buffer_load(r_desc, 38 + idx, vec_width=1, dtype=T.i32))
        )

    # Scalars at once: ten vector registers less over the whole projection.
    first = {k: i64(v) for k, v in {k: raw(k) for k in (0, 14, 16, 17, 18)}.items()}
    xcc = uniform(bid & fx.Int32(7))

    def new_tag():
        # One counter per workgroup, only this workgroup writes it.
        if tid == 0:
            g = _KDA.ptr_buf_tensor(
                first[17]
                + fx.Int64(51 * 4096)
                + fx.Int64(uniform(bid)) * fx.Int64(128),
                fx.Int32,
            )
            tag = fx.Int32(
                _KDA.buf_copy_load(
                    g, fx.Int32(0), fx.Int32, cache_modifier=_KDA.CPOL_DEV
                )
            ) + fx.Int32(1)
            _KDA.buf_copy_store(
                g, fx.Int32(0), tag, fx.Int32, cache_modifier=_KDA.CPOL_DEV
            )
            fx.ptr_store(tag, gen_lds)

    def wait_x(site):
        if (wave >= 3) & (wave < 9):
            _prefetch_mark(wave - 3, "kda_core", 0, 6, site=site)
        if tid < m_rt:
            mb_poll_one(p_flag, FLIP_FLAG + tid, gen, moe_health, 26)
        lds_barrier()

    y_ptr = fx.inttoptr(
        fx.PointerType.get(
            fx.BFloat16.ir_type, address_space=fx.AddressSpace.Global, alignment=16
        ),
        first[14],
    )
    if tile < _KDA.xcc_tile_count():
        if late:
            _flip_in_proj(
                tile,
                wave,
                lane,
                m_rt,
                first[0],
                w_in_ptr,
                _KDA.ptr_buf_tensor(y_ptr, fx.BFloat16, unit_elems=8),
                in_a,
                in_b,
                in_red,
                new_tag,
                lambda: wait_x("_u"),
                FLIP_U_PRE,
                FLIP_U_WIN,
                FLIP_U_H1,
                FLIP_U_H2,
            )
        else:
            _flip_in_proj(
                tile,
                wave,
                lane,
                m_rt,
                first[0],
                w_in_ptr,
                _KDA.ptr_buf_tensor(y_ptr, fx.BFloat16, unit_elems=8),
                in_a,
                in_b,
                in_red,
                new_tag,
                lambda: wait_x("_s"),
                FLIP_S_PRE,
                FLIP_S_WIN,
                FLIP_S_H1,
                FLIP_S_H2,
            )
    else:
        if (wave >= 3) & (wave < 9):
            _prefetch_mark(wave - 3, "kda_core", 0, 6, site="_b")
        new_tag()

    bar_i64 = first[17]
    head0, fa_all, fa_xcc0 = (bar_i64 + fx.Int64(p * 4096) for p in (18, 42, 43))
    health_i64 = first[18]
    onrm = fx.inttoptr(
        fx.PointerType.get(
            fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=16
        ),
        first[16],
    )
    _KDA.bar_head_arrive_k1(tile, head0, fa_all, fa_xcc0, tid, gen_lds, onrm)
    _code_mark("kda_core")

    num_seqs, num_slots, num_state_slots, num_rec_rows, rec_toks = (
        scalar(k) for k in range(1, 6)
    )
    idx_seq, rs_slot, cs_slot, cs_dim, cs_pos, rec_row, rec_head, rec_tok = (
        scalar(k) for k in range(6, 14)
    )
    lower_bound, norm_eps = (
        scalar(14).bitcast(fx.Float32),
        scalar(15).bitcast(fx.Float32),
    )
    state_idx, cu_seqlens, num_acc = (
        ptr(8, fx.Int32),
        ptr(9, fx.Int32),
        ptr(10, fx.Int32),
    )
    seq = uniform(fx.min(xcc >> fx.Int32(2), num_seqs - fx.Int32(1)))
    cu = _KDA.ptr_buf_tensor(cu_seqlens, fx.Int32)
    meta = (
        _KDA.buf_copy_load(cu, seq, fx.Int32),
        _KDA.buf_copy_load(cu, seq + fx.Int32(1), fx.Int32),
        _KDA.buf_copy_load(_KDA.ptr_buf_tensor(num_acc, fx.Int32), seq, fx.Int32),
        fx.Int32(
            _KDA.buf_copy_load(
                _KDA.ptr_buf_tensor(state_idx, fx.Int32),
                seq * idx_seq + (lane < num_slots).select(lane, fx.Int32(0)),
                fx.Int32,
            )
        ),
    )
    _KDA._emit_kda_core_stage(
        bid=bid,
        tid=tid,
        wave=wave,
        lane=lane,
        key=kda_key,
        klds=klds,
        plds=plds,
        arg_proj=y_ptr,
        arg_w_fb=ptr(2, fx.BFloat16),
        arg_a_log=ptr(3, fx.Float32),
        arg_dt_bias=ptr(4, fx.Float32),
        arg_conv_w=ptr(5, fx.Float32),
        arg_conv_state=ptr(6, fx.BFloat16),
        arg_rstate=ptr(7, fx.Float32),
        arg_state_idx=state_idx,
        arg_cu_seqlens=cu_seqlens,
        arg_num_acc=num_acc,
        arg_norm_w=ptr(11, fx.BFloat16),
        arg_core_out=ptr(15, fx.BFloat16),
        arg_replay_rec=ptr(12, fx.Float32),
        arg_rec_rows=ptr(13, fx.Int32),
        arg_onrm=onrm,
        arg_health=fx.inttoptr(
            fx.PointerType.get(
                fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=16
            ),
            health_i64,
        ),
        i32_num_seqs=num_seqs,
        i32_num_slots=num_slots,
        i32_num_state_slots=num_state_slots,
        i32_num_tokens=m_rt,
        i32_num_rec_rows=num_rec_rows,
        i32_rec_toks=rec_toks,
        i32_stride_idx_seq=idx_seq,
        i32_stride_state_slot=rs_slot,
        i32_stride_cs_slot=cs_slot,
        i32_stride_cs_dim=cs_dim,
        i32_stride_cs_pos=cs_pos,
        i32_stride_rec_row=rec_row,
        i32_stride_rec_head=rec_head,
        i32_stride_rec_tok=rec_tok,
        f32_lower_bound=lower_bound,
        f32_norm_eps=norm_eps,
        tag_i32=fx.Int32(1),
        metadata=meta,
        per_head_wait_fn=lambda i_h: _KDA.bar_head_wait_k1(
            i_h, xcc, head0, fa_xcc0, health_i64, tid, gen_lds
        ),
        defer_phase_c=False,
    )


# ---------------------------------------------------------------------------
# First launch of the DSA attention (L1a) of the next layer behind the tail of this MoE, in the same launch (dsa_flip)
# ---------------------------------------------------------------------------
# Tile numbers of `front_async` are the tail numbers of this MoE: 0..111 (up projection, free 5 to 6 us before x) and 112..211
# (free 10 to 14 us before x) have a front tile, the latent receivers and the final AttnRes (224..231, 248..255) only W_MID.
DFLIP_S_PRE = 1  # of the 4 W_FRONT loads of a wave: in front of the last packets, shared-down half
DFLIP_U_PRE = 1  # the same, up projection
DFLIP_PLAN = (
    247  # tail workgroup that writes the split of L1b: early, without a front tile
)
DFLIP_DESC = 128  # dwords: 25 pointers, 4 integers, 5 floats, then at 60: 2 pointers and 3 integers of the sample keys
# LDS: the 28 K segments of x lie in [0, DFLIP_W), those of W_FRONT behind them. So no weight touches what the tail still uses.
DFLIP_W = 14 * 16 * _FA.SEG
assert (
    DFLIP_W % 256 == 0
    and 2 * DFLIP_W == _FA.F_REGION
    and _FA.LDS_BYTES <= LDS_CAP_BYTES
)
assert (
    _FI.SMP_LOADS == 16 and _FC.CPOL_NT == CPOL_NT
)  # the DSA folder with the sample keys (smpg)
assert _FA.BG_IN_L1B and not (_FA.NO_X or _FA.NO_W or _FA.MID_AFTER)


def _dflip_tdm(gaddr, dst, cols: int, bound, policy: int):
    # As front_async._tdm for eight rows, with a cache policy.
    ops = _FA.tdm_ops
    g_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
    l_ty = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Shared, 16)
    g = fx.Tensor(
        fx.make_view(fx.inttoptr(g_ty, gaddr), fx.make_layout((8, cols), (H, 1)))
    )
    l = fx.Tensor(
        fx.make_view(fx.inttoptr(l_ty, dst), fx.make_layout((8, cols), (cols + 8, 1)))
    )
    d = ops.make_tensor_descriptor_2d(
        global_ptr=g,
        lds_memref=l,
        global_offset=(0, 0),
        tensor_shape=(8, cols),
        strides=(H, 1),
        tile_shape=(8, cols),
        elem_bytes=2,
        pad_interval=128,
        pad_amount=8,
        num_warps=1,
        oob_outer_bound=bound,
    )
    tdm_load(_FC._ir_of(d.dgroup0), _FC._ir_of(d.dgroup1), cache_policy=policy)


def _dflip_split(s):
    """(first K, LDS offset inside its half) of a K split of a front tile."""
    k0, at = _FA._split(s)
    return k0, at >> fx.Int32(1)


@traced
def _dflip_loads(lds, gaddr, s, first: int, last: int, bound, policy: int):
    """Loads first..last-1 of one wave for x or for W_FRONT. Load 0 is the extra segment of split 0, 1..3 are three segments each."""
    k0, at = _dflip_split(s)
    lead = s == fx.Int32(0)
    dst = uniform(lds + at)
    if const_expr(first == 0):
        if lead:
            _dflip_tdm(gaddr, dst, 256, bound, policy)
    k1 = uniform(k0 + lead.select(fx.Int32(256), fx.Int32(0)))
    dst = uniform(dst + lead.select(fx.Int32(8 * _FA.SEG), fx.Int32(0)))
    for u in range_constexpr(max(first, 1) - 1, last - 1):
        _dflip_tdm(
            gaddr + fx.Int64(k1 + 768 * u) * fx.Int64(2),
            dst + u * (24 * _FA.SEG),
            768,
            bound,
            policy,
        )


def _dflip_w_addr(w_front_ptr, v):
    return fx.Int64(w_front_ptr) + fx.Int64(uniform(_FA.front_col(v))) * fx.Int64(H * 2)


@traced
def _dflip_front_first(lds, w_front_ptr, v, wave, n: int):
    """The first n W_FRONT loads of waves 0..2. They have no other tensor load in flight here."""
    if (v < _FA.N_FRONT) & (wave < 3):
        _dflip_loads(
            lds + DFLIP_W,
            _dflip_w_addr(w_front_ptr, v),
            uniform(wave),
            0,
            n,
            None,
            CPOL_NT,
        )


@traced
def _dflip_front_tile(lds, xq_ptr, ctrl_ptr, m_rows, f, s, lane):
    """front_async.front_tile for weights that landed before x: only the four (three) loads of x are waited for one by one."""
    i = fx.Int32
    SEG = _FA.SEG
    r8, up = _FA._pack_off(lane)
    _, at = _dflip_split(s)
    base = lds + at
    mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    acc = fx.make_rmem_tensor(8, fx.Float32)
    acc.store(Vec.filled(8, 0.0, fx.Float32))

    def load(b, segs: int, j: int):
        a = b + r8 * i(segs * SEG) + up
        w = a + i(DFLIP_W)
        return [
            (_FA._frag(w, j * SEG + q * 64), _FA._frag(a, j * SEG + q * 64))
            for q in range_constexpr(4)
        ]

    def mul(fr):
        for q in range_constexpr(4):
            fx.gemm(mma, acc, fr[q][0], fr[q][1], acc)

    if s == i(0):
        _FA.tdm_ops.tensor_wait(3)
        mul(load(base, 1, 0))
    b = base + (s == i(0)).select(i(8 * SEG), i(0))
    for u in range_constexpr(3):
        _FA.tdm_ops.tensor_wait(2 - u)
        bu = b + i(u * 24 * SEG)
        f0 = load(bu, 3, 0)
        f1 = load(bu, 3, 1)
        rocdl.sched_barrier(0)
        mul(f0)
        rocdl.sched_barrier(0)
        f2 = load(bu, 3, 2)
        rocdl.sched_barrier(0)
        mul(f1)
        mul(f2)
    pb = lds + i(_FA.L_PQ)
    _FA._put_partials(pb, s, lane, Vec(acc.load()))
    if _FA.lds_add(lds, _FA.C_F, lane) == i(2):
        tag = _FA.lds_wait(lds, _FA.C_TAG, i(1), ctrl_ptr, lane)
        rs = rsrc(xq_ptr)
        if lane < i(8):
            v = _FA._sum_partials(pb, lane, i(-1))
            if lane < m_rows:
                col = f * i(4) + (f >= i(_FA.N_Q8)).select(
                    i(_FA.XQ_IDX - _FA.N_Q8 * 4), i(0)
                )
                bo.buffer_store(
                    v,
                    rs,
                    (tag & i(1)) * i(_FA.XQ_COPY) + lane * i(_FA.XQ_ROW) + col,
                    cache_modifier=CPOL_DEV,
                )
            bo.buffer_store(
                tag, rs, i(_FA.XQ_TAG) + lane * i(256) + f, cache_modifier=CPOL_DEV
            )


@traced
def _flip_next_dsa(
    desc_ptr,
    w_front_ptr,
    lds,
    v,
    bid,
    tid,
    wave,
    lane,
    m_rt,
    gen,
    p_flag,
    moe_health,
    *,
    SLOT_WORDS: int,
):
    """Whole launch L1a (`build_persist_dsa_l1a_async`) of the next layer. x comes from the final AttnRes of this launch.

    Waves 0..7 have the work of the stand-alone launch, waves 8..15 fetch its code and take part in the barriers."""
    i = fx.Int32
    lds_barrier()  # the stage LDS of the MoE is dead in this workgroup
    rocdl.disable_xdl_arb_stall()
    _code_mark("dsa_in")
    if wave >= 8:
        _prefetch_mark(wave - 8, "dsa_in", 0, 8)
    front = v < i(_FA.N_FRONT)
    mid = _FA.has_mid(v)
    if front & (wave < i(3)):
        w_at = _dflip_w_addr(w_front_ptr, v)
        if v < i(FLIP_UP):
            _dflip_loads(
                lds + DFLIP_W, w_at, uniform(wave), DFLIP_U_PRE, 4, None, CPOL_NT
            )
        else:
            _dflip_loads(
                lds + DFLIP_W, w_at, uniform(wave), DFLIP_S_PRE, 4, None, CPOL_NT
            )

    # The descriptor in one load per wave: every lane holds four dwords.
    d4 = Vec(bo.buffer_load(rsrc(desc_ptr), lane * i(4), vec_width=4, dtype=T.i32))

    def word(k):
        return i(rocdl.readlane(T.i32, i(d4[k % 4]).ir_value(), i(k // 4).ir_value()))

    def ptr(k):
        return (fx.Int64(word(2 * k + 1)) << fx.Int64(32)) | fx.Int64(
            fx.Uint32(word(2 * k))
        )

    f32 = lambda k: word(k).bitcast(fx.Float32)
    (
        hidden_ptr,
        _,
        q_nw_ptr,
        _,
        w_mid_ptr,
        k_norm_w_ptr,
        k_norm_b_ptr,
        idx_cache_ptr,
        idx_slots_ptr,
        seq_lens_ptr,
        _,
        _,
        xq_ptr,
        _,
        _,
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
    ) = (ptr(k) if k not in (1, 3, 10, 11, 13, 14) else None for k in range(25))
    stride_idx_blk, batch_size, next_n = word(50), word(52), word(53)
    eps_q, eps_idx, weight_scale, idx_softmax_scale = f32(54), f32(56), f32(57), f32(58)

    idx_bt_ptr, smp_ptr = ptr(30), ptr(31)
    stride_idx_bt, max_idx_blocks, num_idx_blocks = word(64), word(65), word(66)

    if wave < i(8):
        _FP.clear_mail(pair_ptr, mail_ptr, plan_ctrl_ptr, m_rt, v, tid)
    if wave == i(7):
        _FA.clear_flags(lds, v, lane)
    _FC.raw_barrier()

    def x_there():
        if lane < m_rt:
            mb_poll_one(p_flag, FLIP_FLAG + lane, gen, moe_health, 26)
        rocdl.sched_barrier(0)

    if wave == i(7):
        _FA.helper_wave(lds, ctrl_ptr, xq_ptr, q_nw_ptr, v, lane)
        if v == i(DFLIP_PLAN):
            _FD.plan_split(
                plan_ctrl_ptr,
                seq_lens_ptr,
                batch_size,
                next_n,
                lane,
                GRID_BLOCKS=_FA.L1B_FIRST,
            )
    spare = (
        v - i(_FA.B_REC + _FA.ROWS)
    )  # as in the stand-alone launch: tiles without W_MID and records write the sample keys for L1b
    if (spare >= i(0)) & (v < i(_FA.B_QB)) & (wave >= i(3)) & (wave < i(7)):
        part = uniform(spare + (wave - i(3)) * i(_FA.B_QB - _FA.B_REC - _FA.ROWS))
        _FI.store_sample_keys(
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
        # As front_async.mid_weights, but without its delay: x is far away.
        u = uniform(wave - i(3))
        qb = v >= i(_FA.B_QB)
        if (u == i(2)) | (qb & (u == i(1))):
            _FA.lds_wait(lds, _FA.C_F, i(3), ctrl_ptr, lane)
        _FA.mid_load(lds, w_mid_ptr, v, u, _FA._mid_base(qb, u))
    if mid & (wave == i(6)):
        tag = _FA.lds_wait(lds, _FA.C_TAG, i(1), ctrl_ptr, lane)
        x_there()  # no look at the Q tags before there is an x
        # wait_q takes the tag array from the low bits and the tile from the number: only index tiles need the tile.
        is_idx = (v >= i(_FA.N_Q8)) & (v < i(_FA.N_FRONT))
        _FA.wait_q(
            lds, xq_ptr, ctrl_ptr, uniform(is_idx.select(v, bid & i(7))), tag, lane
        )
    if front & (wave < i(3)):
        x_there()
        _FA.tdm_ops.tensor_wait(
            0
        )  # W_FRONT is in LDS. Then only loads of x are counted below
        _dflip_loads(lds, hidden_ptr, uniform(wave), 0, 4, m_rt, _KDA.CPOL_DEV_HT)
        _dflip_front_tile(lds, xq_ptr, ctrl_ptr, m_rt, v, uniform(wave), lane)
    if mid:
        if wave < i(8):
            _FA.mid_stage(
                lds,
                xq_ptr,
                q_nope_ptr,
                q_pe_ptr,
                q_payload_ptr,
                q_scales_ptr,
                ctrl_ptr,
                eps_q,
                m_rt,
                v,
                wave,
                lane,
            )
        else:
            _FC.raw_barrier()  # the two barriers of mid_stage
            _FC.raw_barrier()
    row = v - i(_FA.B_REC)
    if (row >= i(0)) & (row < m_rt) & (wave >= i(3)) & (wave < i(6)):
        tag = _FA.lds_wait(lds, _FA.C_TAG, i(1), ctrl_ptr, lane)
        copy = (tag & i(1)) * i(_FA.XQ_COPY)
        if wave == i(3):
            _FA.clear_row(idx_tab_ptr, row, lane)
        else:
            x_there()
        if wave == i(4):
            _FA.idx_k_record(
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
                IDX_SLOT_WORDS=SLOT_WORDS,
            )
        if wave == i(5):
            _FA.idx_v_record(
                xq_ptr,
                copy,
                ctrl_ptr,
                weights_ptr,
                weight_scale,
                idx_softmax_scale,
                row,
                lane,
            )


# ---------------------------------------------------------------------------
# Persistent FlyDSL Kernel Builder (V7 - 16 Waves/CU, 96 KB/CU, PTILE=32!)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PersistBuildKey:
    m_max: int
    act_mode: str = "a8w4"
    tp_ranks: int = 1
    shard_front: bool = False
    k2_entry: bool = False
    final_attn_res: bool = False
    timeline: bool = False
    short_decode: bool = False
    short_fp4: bool = False
    kda_flip: bool = False
    dsa_flip: int = 0  # dwords per index slot (1 or 2) of the DSA whose first launch runs behind this MoE


_COMPILED_CACHE: dict[tuple, tuple] = {}


def _build_persistent_kernel(
    key: PersistBuildKey, device_id: int = 0, check_residency: bool = True
):
    cache_k = (key, device_id, _source_digest())
    if cache_k in _COMPILED_CACHE:
        return _COMPILED_CACHE[cache_k]

    assert key.tp_ranks in (1, TP4), f"Unsupported tp_ranks={key.tp_ranks}"
    assert not key.shard_front or key.tp_ranks == TP4, "shard_front requires tp_ranks=4"

    m_max = key.m_max
    act_mode = key.act_mode
    short_decode = key.short_decode
    if short_decode and (m_max != 16 or act_mode != "a8w4"):
        raise ValueError("short_decode requires the M16 A8W4 bucket")
    is_fp4 = act_mode == "a4w4"
    short_fp4 = key.short_fp4
    if short_fp4:
        assert is_fp4 and not key.short_decode and m_max == 16 and key.tp_ranks == TP4
        assert key.k2_entry and not key.shard_front and not key.timeline
        assert (
            UG_TAG
            and WS_TDM
            and not (
                LAT_TAG
                or LS
                or LAT_INV
                or DN_INV
                or W2_PLAN
                or UG_SER
                or W13_2R
                or DN_DYN
                or SH_LATE
                or IDS1
            )
        )
        short_decode = True
    fast_route = not is_fp4 or short_fp4
    use_dn_ticket = m_max <= 48 and fast_route
    tl_on = key.timeline
    tp_ranks = key.tp_ranks
    use_peer = (tp_ranks > 1) or key.k2_entry or key.final_attn_res
    use_peer_final = (tp_ranks > 1) or key.final_attn_res
    lay = scratch_layout(act_mode)
    # Each scratch mailbox contains [payload, generation] dwords.
    tagged_regions = (
        "x_rdy",
        "rlogp_pair",
        "rlogp_rdy",
        "latp_rdy",
        "sgup_rdy",
        "route_rdy",
        "lat_rdy",
        "sh_rdy",
        "ug_task_ready",
        "down_rdy",
        "pss",
        "shp_rdy",
        "lat_pair",
        "inter_pair",
    )
    tag_first = tuple(lay[name][0] // 4 + 1 for name in tagged_regions)
    tag_count = tuple(lay[name][1] // 8 for name in tagged_regions)
    assert all(lay[name][0] % 8 == lay[name][1] % 8 == 0 for name in tagged_regions)
    play = peer_layout(tp_ranks) if use_peer else None
    p_half = play["_half"][0] if play is not None else 0

    # Narrow tiles allow a deeper W2 prefetch pipeline for A8W4.
    wide = m_max in (32, 48) and not is_fp4 and use_dn_ticket
    rotate_bulk = wide and m_max == 48
    narrow_tile = wide
    # For M48, store each group of 128 BF16 columns together across
    # all picks. Gate the layout on the same static flag for DOWN and
    # COMBINE. Other widths have one group spanning the entire row.
    y_span = 128 if rotate_bulk else LAT
    y_slots = m_max * TOPK if rotate_bulk else 1
    y_rows = y_span // 32
    y_vectors = y_span // 8
    ptile = 16 if narrow_tile or m_max <= 16 else 32
    m_subs = ptile // 16  # 1 or 2
    cpol_w = CPOL_NT
    mixed_ug = (m_max == 16 or wide) and fast_route
    ug_pre = UG_PRE if short_decode else 4
    # Two activation tiles require a shallower register pipeline.
    dn_pre = DN_PRE if short_decode else 4 if m_max <= 16 or wide else 3

    # Stage 1 Front (V17):
    #   m_max<=16: BK=512, nb=6, pro=4 -> 128 KB/CU in flight, HALF barriers (14 vs 28), 2 WMMA/wave (-1.8 us!)
    #   m_max==32: BK=512, nb=4, pro=3 -> 14 K-steps, 272 KB LDS
    #   m_max==48: BK=512, nb=3, pro=2 -> 14 K-steps, 278 KB LDS
    #   m_max==64: BK=256, nb=4, pro=2
    front_bk = 512 if m_max <= 48 else 256
    front_nb = 6 if m_max <= 16 else (4 if m_max == 32 else (3 if m_max == 48 else 4))
    front_pro = 4 if m_max <= 16 else (3 if m_max == 32 else (2 if m_max == 48 else 2))
    front_row = front_bk + BF16_LDS_PAD
    if short_decode:
        front_nb = 7
        front_pro = 6
    front_a_elems = front_nb * (8 if short_decode else m_max) * front_row
    front_b_elems = front_nb * 32 * front_row
    red_layout = 2 if m_max in (16, 32, 48) and fast_route else 0
    front_red_elems = (WAVES // 2) * m_max * 32  # 8 * m_max * 32

    lat_q_i32_per_tok = (LAT // 8) if is_fp4 else (LAT // 4)
    # Zero-bank-conflict TDM hardware padding: pad every 128 i32 (a8w4) or 64 i32 (a4w4) by +4 i32!
    # Row stride = 7 * 132 = 924 (a8w4) or 7 * 68 = 476 (a4w4); both == 28 (mod 32) -> 0 bank conflicts!
    lat_q_pad_int = 64 if is_fp4 else 128
    lat_q_pad_amt = 4
    lat_q_chunk_stride = lat_q_pad_int + lat_q_pad_amt  # 68 or 132
    lat_q_lds_stride = (
        lat_q_i32_per_tok // lat_q_pad_int
    ) * lat_q_chunk_stride  # 476 or 924
    lat_s_i32_per_tok = LAT // 128
    route_words = 1 if m_max <= 32 and fast_route else MASK_WORDS
    max_picks = m_max * TOPK
    max_tiles = min(max_picks, min(NE, max_picks) + max_picks // ptile)

    inter_q_i32_per_pick = (ROU_I // 8) if is_fp4 else (ROU_I // 4)  # 96 or 192 i32
    # +4 i32 padding on tile_iq -> 100 or 196 i32 == 4 (mod 32) -> ZERO 16-way LDS bank conflicts!
    inter_vecs = 108
    code_vecs = 96
    inter_magic = 607
    iq_lds_stride = inter_q_i32_per_pick + 4
    inter_s_i32_per_pick = ROU_I // 128  # 6 i32

    # Stage 5 Tail All-B-Upfront TDM (red overlays a+b -> 0 extra LDS!):
    up_allb = m_max <= 48
    up_bk = 512
    up_row = up_bk + BF16_LDS_PAD
    up_b_elems = (7 * 16 * up_row) if up_allb else (3 * 16 * up_row)
    up_a_nb = 7 if m_max <= 16 else (3 if up_allb else 3)
    up_a_elems = up_a_nb * m_max * up_row

    sd_bk = 256
    sd_row = sd_bk + BF16_LDS_PAD
    sd_b_elems = 6 * 32 * sd_row
    sd_a_nb = 6 if m_max <= 16 else 3
    sd_a_elems = sd_a_nb * m_max * sd_row

    up_arr = (
        tp_ranks == TP4
        and key.k2_entry
        and not short_decode
        and not is_fp4
        and m_max <= 48
        and bool(UP_ARR & (2 if m_max <= 16 else 1))
    )
    # UP_ARR: two groups of rows with all 7 K tiles, then the 16 KB of partial sums
    tail_a_elems = max(
        up_a_elems,
        sd_a_elems,
        (2 * UP_GRP * 7 * up_row + 2 * WAVES * 16 * 16) if up_arr else 0,
    )
    tail_b_elems = max(up_b_elems, sd_b_elems)
    tail_red_elems = (
        WAVES * m_max * 16
    )  # 16 * m_max * 16 (covers both up bn=16 and sd bn=32!)

    # TP4 uses one reduction per token with two senders on A8W4. Keep TP1
    # reduction groups so all builds match the V16 accumulation order.
    comb_splits = (
        1 if tp_ranks > 1 else (7 if m_max <= 16 else (4 if m_max <= 32 else 2))
    )
    comb_v4_per_cta = (LAT // 8) // comb_splits
    split_ar2 = tp_ranks == TP4 and m_max <= 48 and fast_route
    ar2_send = (AR2_N if short_decode and key.k2_entry else 2) if split_ar2 else 1
    if short_decode and split_ar2:
        assert ar2_send > 0 and comb_v4_per_cta % ar2_send == 0
        assert (comb_v4_per_cta // ar2_send) % TOPK == 0
        assert UP_N // 16 + 8 * ar2_send <= 200
    ar2_recv = 256 - max(32, m_max)
    # On M32 and M48, have the waiting UP CTAs combine picks and
    # send AR2 packets. This keeps the shared DOWN CTAs independent.
    early_combine = split_ar2 and m_max >= 32
    combine_base = 0 if early_combine else (UP_N // 16)

    dn_dyn = DN_DYN if short_decode and key.k2_entry else 0
    assert not dn_dyn or (WS_TDM and DN_INV == 2), "DN_DYN needs WS_TDM=1 and DN_INV=2"

    @fx.struct
    class RouteLds:
        route_id: fx.Array[fx.Int32, max_picks, 16]
        route_wt: fx.Array[fx.Float32, max_picks, 16]
        tile_expert: fx.Array[fx.Int32, max_tiles, 16]
        tile_first: fx.Array[fx.Int32, max_tiles, 16]
        tile_cnt: fx.Array[fx.Int32, max_tiles, 16]
        order: fx.Array[fx.Int32, max_picks, 16]
        scan: fx.Array[fx.Int32, WAVES, 16]
        rstd: fx.Array[fx.Float32, m_max, 16]
        pss_tmp: fx.Array[fx.Float32, 128, 16]
        if tl_on and TL_LDS:
            tl: fx.Array[fx.Int32, 320, 16]
        if dn_dyn:
            dncl: fx.Array[fx.Int32, 4, 16]
        if LAT_INV == 2 and short_decode:
            upm: fx.Array[fx.Int32, 4, 16]

    @fx.struct
    class FrontLds:
        a: fx.Array[fx.BFloat16, front_a_elems, 16]
        b: fx.Array[fx.BFloat16, front_b_elems, 16]

    route_slots = (
        m_max + 39
    ) // 40  # 1 for m_max<=32, 2 for m_max in {48, 64} (2-wave parallel!)

    @fx.struct
    class RouteScratchLds:
        keys: fx.Array[fx.Int32, route_slots * NE, 16]
        sigs: fx.Array[fx.Float32, route_slots * NE, 16]
        cand_k: fx.Array[fx.Int32, route_slots * 64, 16]
        cand_e: fx.Array[fx.Int32, route_slots * 64, 16]
        cand_s: fx.Array[fx.Float32, route_slots * 64, 16]
        top_s: fx.Array[fx.Float32, route_slots * TOPK, 16]
        mask: fx.Array[fx.Int32, NE * route_words, 16]
        eslot: fx.Array[fx.Int32, NE, 16]
        efirst: fx.Array[fx.Int32, min(NE, max_picks) + 1, 16]

    @fx.struct
    class UgLds:
        # The TDM copy runs while the route table is built. Keep the LDS
        # destinations outside the concurrently used route scratch region.
        rscr_pad: fx.Array[fx.Int32, RouteScratchLds.__dsl_size_of__() // 4, 16]
        lat_q: fx.Array[fx.Int32, m_max * lat_q_lds_stride, 16]
        lat_s: fx.Array[fx.Int32, m_max * lat_s_i32_per_tok, 16]
        # K-wave reduction buffer for 8 N-waves x 32 lanes x 16 f32 (16 KB) + branchless 2x 16-wave x 32-lane amax (4 KB)
        kred: fx.Array[fx.Float32, 8 * WAVE_SIZE * 16, 16]
        amax: fx.Array[fx.Float32, 2 * WAVES * WAVE_SIZE, 16]

    @fx.struct
    class DownLds:
        tile_iq: fx.Array[fx.Int32, 2 * ptile * iq_lds_stride, 16]
        tile_is: fx.Array[fx.Int32, 2 * ptile * inter_s_i32_per_pick, 16]

    ws_on = bool(WS_TDM and short_decode and key.k2_entry)
    dn_tdm_on = bool((DN_TDM or WS_TDM) and short_decode and key.k2_entry)
    ug_head = bool(
        ws_on
        and mixed_ug
        and tp_ranks == TP4
        and not key.shard_front
        and not tl_on
        and not (
            IDS1 or LS or LAT_TAG or W13_2R or UG_SER or DN_DYN or DN_EARLY or W2_PLAN
        )
    )

    @fx.struct
    class DownWLds:
        # W2 weights arrive while W13 still reads the latents, so they sit past the W13 buffers.
        ug_pad: fx.Array[fx.Int32, UgLds.__dsl_size_of__() // 4, 16]
        w: fx.Array[fx.Int32, WAVES * 3072, 16]

    @fx.struct
    class TailLds:
        a: fx.Array[fx.BFloat16, tail_a_elems, 16]
        b: fx.Array[fx.BFloat16, tail_b_elems, 16]

    @fx.union
    class StageLds:
        front: FrontLds
        front_red: fx.Array[fx.Float32, front_red_elems, 16]
        rscr: RouteScratchLds
        ug: UgLds
        down: DownLds
        tail: TailLds
        tail_red: fx.Array[fx.Float32, tail_red_elems, 16]
        ares_blk: fx.Array[fx.Int32, 8 * (H // 2), 16]

    @fx.union
    class StageWLds:
        front: FrontLds
        front_red: fx.Array[fx.Float32, front_red_elems, 16]
        rscr: RouteScratchLds
        ug: UgLds
        down: DownLds
        dnw: DownWLds
        tail: TailLds
        tail_red: fx.Array[fx.Float32, tail_red_elems, 16]
        ares_blk: fx.Array[fx.Int32, 8 * (H // 2), 16]

    @fx.struct
    class MainPlainLds:
        route: RouteLds
        stage: StageLds

    @fx.struct
    class MainWLds:
        route: RouteLds
        stage: StageWLds

    MainLds = MainWLds if dn_tdm_on else MainPlainLds

    if ws_on:
        assert (
            DownLds.__dsl_size_of__() <= UgLds.__dsl_size_of__()
            and m_subs == 1
            and y_slots == 1
        )
    kda_flip = key.kda_flip
    if kda_flip:
        assert 0 < FLIP_U_VG <= FLIP_U_PRE <= FLIP_NB
        assert _KDA.xcc_tile_count() - FLIP_EARLY <= _KDA.N_IN // 64
        assert (
            short_decode
            and key.k2_entry
            and key.final_attn_res
            and tp_ranks == TP4
            and fast_route
        )
        assert (
            not key.shard_front and not tl_on and lay["pss"][1] // 8 >= FLIP_FLAG + 16
        )
        kda_key = _KDA.KdaPersistKey(
            m_bucket=16,
            nvch=8,
            single_tok=False,
            external_records=True,
            cache_updates=True,
            stage_mode="k1_pre",
            num_warps=16,
            per_head_bar=True,
        )
        kda_vch = _KDA.HD // 8  # 16
        kda_red_elems = 16 * WAVE_SIZE * 8
        kda_wfb_stride = _KDA.HD + _KDA.LDS_PAD
        kda_conv_save_stride = 256 + kda_vch

        @fx.struct
        class KdaInAbLds:
            a: fx.Array[fx.BFloat16, 16 * FLIP_A, 16]
            b: fx.Array[fx.BFloat16, FLIP_NB * FLIP_B, 16]

        @fx.struct
        class KdaRedLds:
            red: fx.Array[fx.Float32, kda_red_elems, 16]

        @fx.struct
        class KdaPersistLds:
            s_a: fx.Array[fx.Float32, _KDA.MAXT * _KDA.HD, 16]
            s_k: fx.Array[fx.Float32, _KDA.MAXT * _KDA.HD, 16]
            s_re_out: fx.Array[fx.Float32, (_KDA.MAXT - 1) * kda_vch, 16]
            s_slots: fx.Array[fx.Int32, 16, 16]
            s_meta: fx.Array[fx.Int32, 16, 16]
            s_conv_save: fx.Array[
                fx.BFloat16, (2 + _KDA.MAXT) * kda_conv_save_stride, 16
            ]

        @fx.struct
        class KdaCoreLds:
            s_wfb: fx.Array[fx.BFloat16, _KDA.HD * kda_wfb_stride, 16]
            s_rstate: fx.Array[fx.Float32, kda_vch * _KDA.HD, 16]
            s_q: fx.Array[fx.Float32, _KDA.MAXT * _KDA.HD, 16]
            s_v: fx.Array[fx.Float32, _KDA.MAXT * kda_vch, 16]
            s_o: fx.Array[fx.Float32, _KDA.MAXT * kda_vch, 16]
            s_beta: fx.Array[fx.Float32, 16, 16]
            s_nw: fx.Array[fx.Float32, kda_vch, 16]
            s_dtb: fx.Array[fx.Float32, _KDA.HD, 16]
            s_alog: fx.Array[fx.Float32, 4, 16]
            s_conv_w: fx.Array[fx.Float32, 3 * _KDA.CONV_W * _KDA.HD, 16]
            s_conv_h: fx.Array[fx.BFloat16, 9 * _KDA.HD, 16]
            s_ra: fx.Array[fx.Float32, (_KDA.MAXT - 1) * _KDA.HD, 16]
            s_rk: fx.Array[fx.Float32, (_KDA.MAXT - 1) * _KDA.HD, 16]
            s_re: fx.Array[fx.Float32, (_KDA.MAXT - 1) * kda_vch, 16]
            s_onrm: fx.Array[fx.Float32, 16, 16]

        @fx.struct
        class KdaGenTmp:
            gen_tmp: fx.Array[fx.Int32, 4, 16]

        @fx.union
        class MergedBodyLds:
            main: MainLds
            kda_in: KdaInAbLds
            kda_red: KdaRedLds
            kda_core: KdaCoreLds

        @fx.struct
        class MergedLds:
            body: MergedBodyLds
            persist: KdaPersistLds
            gen_tmp: KdaGenTmp

        total_lds = MergedLds.__dsl_size_of__()
    elif key.dsa_flip:
        assert (
            short_decode
            and key.k2_entry
            and key.final_attn_res
            and tp_ranks == TP4
            and (act_mode == "a8w4" or short_fp4)
            and key.dsa_flip in (1, 2)
        )
        assert (
            not key.shard_front and not tl_on and lay["pss"][1] // 8 >= FLIP_FLAG + 16
        )

        @fx.struct
        class DsaLds:
            buf: fx.Array[fx.Int8, _FA.LDS_BYTES, 16]

        @fx.union
        class MergedLds:
            main: MainLds
            dsa: DsaLds

        total_lds = MergedLds.__dsl_size_of__()
        # W_FRONT lands from DFLIP_W on while the partial sums of the last tail products are still read.
        assert RouteLds.__dsl_size_of__() + 4 * tail_red_elems <= DFLIP_W
    else:
        total_lds = MainLds.__dsl_size_of__()
    dsa_flip = key.dsa_flip
    any_flip = bool(kda_flip or dsa_flip)
    assert not (kda_flip and dsa_flip)
    assert total_lds <= LDS_CAP_BYTES, f"LDS overflow: {total_lds} > {LDS_CAP_BYTES}"

    kname = (
        f"k31_persist_moe_v36_m{m_max}_{act_mode}_tp{tp_ranks}"
        + ("_m8" if short_decode else "")
        + ("_sf" if key.shard_front else "")
        + ("_k2" if key.k2_entry else "")
        + ("_far" if key.final_attn_res else "")
        + ("_tl" if tl_on else "")
        + ("_flip" if kda_flip else f"_flipdsa{dsa_flip}" if dsa_flip else "")
    )
    digest_tag = _source_digest()
    phase_up_weights = bool(
        short_decode
        and m_max == 16
        and key.k2_entry
        and tp_ranks == TP4
        and not key.shard_front
        and not tl_on
        and split_ar2
        and up_allb
        and not LAT_INV
        and not up_arr
        and not NO_TW
        and SHP_PRE
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def persist_moe_kernel(
        x_ptr: Int64,
        w_front_ptr: Int64,
        b_gate_ptr: Int64,
        w_sdown_ptr: Int64,
        w13_ptr: Int64,
        w13s_ptr: Int64,
        w2_ptr: Int64,
        w2s_ptr: Int64,
        w_up_eff_ptr: Int64,
        out_ptr: Int64,
        scratch_ptr: Int64,
        gen_state_ptr: Int64,
        health_ptr: Int64,
        tl_ptr: Int64,
        m_rt: Int32,
        shard_start: Int32,
        norm_eps_bits: Int32,
        routed_scale_bits: Int32,
        # Stage B peer + K2 + Final AttnRes arguments (0 when unused)
        peers_ptr: Int64,
        rank: Int32,
        core_ptr: Int64,
        w_o_ptr: Int64,
        prefix_ptr: Int64,
        blocks_ptr: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        mlp_ares_nw_ptr: Int64,
        mlp_ares_qk_ptr: Int64,
        post_ln_w_ptr: Int64,
        mlp_num_blocks: Int32,
        mlp_reset: Int32,
        mlp_ares_eps_bits: Int32,
        post_ln_eps_bits: Int32,
        next_ares_nw_ptr: Int64,
        next_ares_qk_ptr: Int64,
        next_out_nw_ptr: Int64,
        next_num_blocks: Int32,
        next_blk_write: Int32,
        apply_next_out_norm: Int32,
        next_ares_eps_bits: Int32,
        next_out_eps_bits: Int32,
    ):
        _ = (
            digest_tag,
            m_max,
            act_mode,
            tp_ranks,
            key.shard_front,
            key.k2_entry,
            key.final_attn_res,
            short_decode,
            tl_on,
            kda_flip,
            dsa_flip,
        )
        args_on = (
            short_decode and key.k2_entry and use_peer and m_max == 16 and not tl_on
        )
        if const_expr(args_on):
            e_base = _arg_base()
            e_all = [_early_arg(e_base, b, 0) for b in (0, 64, 128, 192, 256)] + [
                e_base
            ]
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // WAVE_SIZE))
        lane = tid % WAVE_SIZE
        lane16 = lane % 16
        kh = lane // 16

        norm_eps = norm_eps_bits.bitcast(fx.Float32)
        routed_scale = routed_scale_bits.bitcast(fx.Float32)
        mlp_ares_eps = mlp_ares_eps_bits.bitcast(fx.Float32)
        post_ln_eps = post_ln_eps_bits.bitcast(fx.Float32)
        next_ares_eps = next_ares_eps_bits.bitcast(fx.Float32)
        next_out_eps = next_out_eps_bits.bitcast(fx.Float32)

        def tsv(pt: int, v):
            if const_expr(tl_on and TLT and TL_LDS):
                if tid == 0:
                    fx.ptr_store(
                        Vec.from_elements([fx.Int32(v), fx.Int32(0)], fx.Int32),
                        tl_lds[0] + 2 * pt,
                    )

        def tst(pt: int, w: int = 0):
            if const_expr(tl_on and TLT):
                if tid == w * WAVE_SIZE:
                    t_v = now_ticks()
                    if const_expr(TL_LDS):
                        fx.ptr_store(
                            Vec.from_elements(
                                [fx.Int32(t_v), fx.Int32(fx.Uint64(t_v) >> 32)],
                                fx.Int32,
                            ),
                            tl_lds[0] + 2 * (pt + 100),
                        )
                    else:
                        bo.buffer_store(
                            Vec.from_elements(
                                [fx.Int32(t_v), fx.Int32(fx.Uint64(t_v) >> 32)],
                                fx.Int32,
                            ),
                            rsrc(tl_ptr),
                            (bid * 160 + pt + 100) * 2,
                            cache_modifier=CPOL_DEV,
                        )

        def stamp(pt: int, w: int = 0):
            if const_expr(tl_on and TL_LDS):
                if tid == w * WAVE_SIZE:
                    t_v = now_ticks()
                    fx.ptr_store(
                        Vec.from_elements(
                            [fx.Int32(t_v), fx.Int32(fx.Uint64(t_v) >> 32)], fx.Int32
                        ),
                        tl_lds[0] + 2 * pt,
                    )
            elif const_expr(tl_on):
                if tid == w * WAVE_SIZE:
                    r_tl = rsrc(tl_ptr)
                    if const_expr(TL_CYC):
                        rocdl.sched_barrier(0)
                    t_v = cyc64() if TL_CYC else now_ticks()
                    if const_expr(TL_CYC):
                        rocdl.sched_barrier(0)
                    bo.buffer_store(
                        Vec.from_elements(
                            [fx.Int32(t_v), fx.Int32(fx.Uint64(t_v) >> 32)], fx.Int32
                        ),
                        r_tl,
                        (bid * 160 + pt) * 2,
                        cache_modifier=CPOL_DEV,
                    )

        def stamp_w(pt: int, on=True):
            # one slot per wave
            if const_expr(tl_on and TL_POLL):
                if lane == 0:
                    t_v = now_ticks()
                    if const_expr(TL_LDS):
                        fx.ptr_store(
                            Vec.from_elements(
                                [fx.Int32(t_v), fx.Int32(fx.Uint64(t_v) >> 32)],
                                fx.Int32,
                            ),
                            tl_lds[0] + 2 * (pt + wave),
                        )
                    else:
                        bo.buffer_store(
                            Vec.from_elements(
                                [fx.Int32(t_v), fx.Int32(fx.Uint64(t_v) >> 32)],
                                fx.Int32,
                            ),
                            rsrc(tl_ptr),
                            (bid * 160 + pt + wave) * 2,
                            cache_modifier=CPOL_DEV,
                        )

        def tl_pair_at(pt: int):
            if tid == 0:
                c_v, t_v = _tl_pair()
                bo.buffer_store(
                    Vec.from_elements(
                        [
                            fx.Int32(c_v),
                            fx.Int32(fx.Uint64(c_v) >> 32),
                            fx.Int32(t_v),
                            fx.Int32(fx.Uint64(t_v) >> 32),
                        ],
                        fx.Int32,
                    ),
                    rsrc(tl_ptr),
                    (bid * 160 + pt) * 2,
                    cache_modifier=CPOL_DEV,
                )

        if const_expr(tl_on and TL_CYC):
            # Calibrate, then line up. The counter sits in the last slot of workgroup 0 and starts at zero.
            tl_pair_at(64)
            if tid == 0:
                rocdl.s_wait_storecnt(0)
                _atomic_add_dev_i32(tl_ptr + fx.Int64(71 * 8), 1)

                def tl_count():
                    count = fx.Int32(
                        bo.buffer_load(
                            rsrc(tl_ptr),
                            142,
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    return Vec.from_elements([fx.Int32(0), count], fx.Int32)

                _spin_bounded(
                    tl_count,
                    lambda v: fx.Int32(v[1]) < BLOCKS,
                    health_ptr,
                    25,
                    142,
                    BLOCKS,
                )
            lds_barrier()
        if const_expr(not use_dn_ticket):
            prefetch_kernel_code(WAVES)
        if const_expr(B2B):
            llvm.inline_asm(
                None,
                [],
                "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1",
                "",
                has_side_effects=True,
            )
        tl_lds = []
        if const_expr(tl_on and TL_LDS):
            tl_t0 = now_ticks()
        else:
            stamp(0)
        if const_expr(use_dn_ticket):
            # MODE.SCALAR_PREFETCH_EN must be enabled on every issuing wave.
            mode = fx.Int32(1 | (24 << 6)).ir_value()
            llvm.call_intrinsic(
                None, "llvm.amdgcn.s.setreg", [mode, fx.Int32(1).ir_value()], [], []
            )
            if const_expr(PF_LATE and short_decode and key.k2_entry):
                if wave >= 3:
                    rocdl.s_sleep(PF_LATE)
                    _prefetch_stage(wave - 3, 0, 1, 13)
            elif const_expr(PF_SPLIT and short_decode and key.k2_entry):
                if bid < 224:
                    if wave < PF_SPLIT:
                        if const_expr(AR1_FIRST):
                            _prefetch_mark(wave, "op_start", 0, PF_SPLIT)
                        else:
                            _prefetch_stage(wave, 0, 0, PF_SPLIT)
                else:
                    _prefetch_stage(wave, 6, 0, 14)
            else:
                _prefetch_stage(wave, 0, 0, 14)

        # The output projection needs neither the generation nor the peer table, so
        # start it before waiting for them.
        gen_raw = fx.Int32(
            bo.buffer_load(
                rsrc(gen_state_ptr),
                0,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        )
        peer_raw = [
            Vec(bo.buffer_load(rsrc(peers_ptr), 2 * p, vec_width=2, dtype=T.i32))
            for p in ([*range(tp_ranks), fx.Int32(rank)] if use_peer else [])
        ]
        if const_expr(args_on):
            for v in e_all:
                llvm.call_intrinsic(
                    None, "llvm.fake.use", [v], [], []
                )  # keeps its registers, else the next load has to wait for this one

        alloc = (
            fx.SharedAllocator(static=True)
            if const_expr(any_flip)
            else fx.SharedAllocator()
        )
        if const_expr(kda_flip):
            ml = alloc.allocate(MergedLds)
            main = ml.body.main
        elif const_expr(bool(dsa_flip)):
            ml = alloc.allocate(MergedLds)
            main = ml.main
        else:
            main = alloc.allocate(MainLds)
        rl = main.route.peek()
        if const_expr(tl_on and TL_LDS):
            tl_lds.append(rl.tl.ptr)
            if tid < 320:
                fx.ptr_store(fx.Int32(0), rl.tl.ptr + tid)
            lds_barrier()
            if tid == 0:
                fx.ptr_store(
                    Vec.from_elements(
                        [fx.Int32(tl_t0), fx.Int32(fx.Uint64(tl_t0) >> 32)], fx.Int32
                    ),
                    rl.tl.ptr,
                )
        fl_ab = main.stage.front.peek()
        fl_red = main.stage.front_red.peek()
        rsl = main.stage.rscr.peek()
        ul = main.stage.ug.peek()
        dl = main.stage.down.peek()
        dnw_ptr = main.stage.dnw.peek().w.ptr if dn_tdm_on else None
        tl_ab = main.stage.tail.peek()
        tl_red = main.stage.tail_red.peek()
        ares_blk = main.stage.ares_blk.peek()

        warm_on = WARM if short_decode and key.k2_entry and use_peer else 0
        xs_on = (
            XS
            if short_decode and key.k2_entry and use_peer and not key.shard_front
            else 0
        )
        xc2 = bool(XC2 and is_fp4 and xs_on & 7 == 1)
        xs_on |= 2 if xc2 else 0
        assert not xs_on & 8 or xs_on & 7 == 7, (
            "XS: tiles that wait for the flag need the normal copy"
        )
        xt_on = XT if xs_on else 0
        wd = (
            not short_decode
            and m_max <= 48
            and not is_fp4
            and key.k2_entry
            and use_peer
        )
        ar_on = (short_decode or (wd and WD_AR)) and key.k2_entry and use_peer
        ar_fast = AR_FAST if ar_on else 0
        half_on = (
            (HALF_DSA if key.dsa_flip else HALF)
            if short_decode and key.k2_entry and use_peer and not key.shard_front
            else 0
        )
        pbid = uniform(half_phase0_bid(bid)) if half_on & 2 else bid
        efs = (
            EFS
            if half_on & 2 and key.tp_ranks == 4 and fast_route and not key.timeline
            else 0
        )
        assert efs <= min(FRONT_BURST or front_nb, FR_WIN or front_pro) or not efs, (
            "EFS: more tiles than the front tile keeps in flight"
        )

        @traced
        def _front_first_tiles():
            # The first weight tiles of this workgroup's front tile, into the slots where the front tile expects them.
            fb_e = uniform(half_front_bid(bid))
            if fb_e < 168:
                row0 = (fb_e < 56).select(
                    2 * SH_I + (fb_e % 28) * 32, 2 * SH_I + NE + (fb_e - 56) * 32
                )
                col0 = (fb_e < 56).select((fb_e // 28) * (H // 2), fx.Int32(0))
                src = (
                    w_front_ptr
                    + fx.Int64(uniform(row0)) * fx.Int64(H * 2)
                    + fx.Int64(uniform(col0) * 2)
                )
                stage = 32 * front_row * 2
                if wave < 2:
                    dst = fx.Int32(fx.ptrtoint(fl_ab.b.ptr)) + wave * (stage // 2)
                    src = src + fx.Int64(wave * (16 * H * 2))
                    g1_e = tdm_group1_padded(
                        front_bk,
                        16,
                        2,
                        stride=H,
                        pad_interval=front_bk,
                        pad_amount=BF16_LDS_PAD,
                    )
                    for e_t in range_constexpr(efs):
                        tdm_load(
                            tdm_group0(
                                uniform(dst) + e_t * stage,
                                src + fx.Int64(e_t * front_bk * 2),
                            ),
                            g1_e,
                            cache_policy=CPOL_NT,
                        )

        # AttnRes 1 of rows 0..7 reads its inputs with kernel arguments only. AR1_FIRST: it asks for them, then waits for the generation and the peer table.
        ar1_can = bool(short_decode and ar_fast & 1 and PK_PART)
        ar1_first = bool(AR1_FIRST and ar1_can and efs)
        p_x_k2 = scratch_ptr + fx.Int64(lay["x_k2"][0])
        p_xrdy = scratch_ptr + fx.Int64(lay["x_rdy"][0])
        p_x_inv = scratch_ptr + fx.Int64(lay["x_inv"][0])
        p_x_inv2 = scratch_ptr + fx.Int64(lay["x_inv2"][0])
        p_x_tag = scratch_ptr + fx.Int64(lay["x_tag"][0])

        def ar1_bases():
            own, *others = [
                (fx.Int64(uniform(v[1])) << 32) | fx.Int64(fx.Uint32(uniform(v[0])))
                for v in [peer_raw[-1], *peer_raw[:-1]]
            ]
            at = fx.Int64(uniform(gen_raw) & fx.Int32(1)) * fx.Int64(p_half) + fx.Int64(
                play["ars"][0]
            )
            return (
                own + at,
                [b + fx.Int64(play["_err"][0]) for b in others],
                own + fx.Int64(play["_err"][0]),
            )

        @traced
        def ar1(bases, own_p, err_p, own_e):
            t_k2 = pbid - 224

            def _x_out():
                # Readers check the data itself with XS & 8. The prefix stores are waited for before this workgroup's front tile raises its flag.
                if const_expr(not xs_on & 8):
                    full_barrier()
                stamp(21)
                if const_expr(not xs_on & 8):
                    if tid == 0:
                        mb_put_i32(p_xrdy, t_k2, fx.Int32(1), uniform(gen_raw))

            if t_k2 < m_rt:
                _run_attn_res_cta(
                    t_k2,
                    own_p,
                    tp_ranks,
                    prefix_ptr,
                    blocks_ptr,
                    blk_sm,
                    blk_sr,
                    mlp_ares_nw_ptr,
                    mlp_ares_qk_ptr,
                    post_ln_w_ptr,
                    p_x_k2,
                    mlp_num_blocks,
                    fx.Int32(-1),
                    mlp_reset,
                    fx.Int32(1),
                    mlp_ares_eps,
                    post_ln_eps,
                    CPOL_DEV,
                    tid,
                    wave,
                    lane,
                    rl.pss_tmp.ptr,
                    ares_blk.ptr,
                    health_ptr,
                    err_p,
                    own_e,
                    20,
                    stamp=lambda k, w=0: None if k == 5 else stamp(16 + k, w),
                    warm_dst=warm_on & 32,
                    stamp_w=stamp_w,
                    nz_ptr=p_x_inv if xs_on else None,
                    nz2_ptr=p_x_inv2 if xc2 else None,
                    dst_copy=not xs_on & 8,
                    pk_part=PK_PART if ar_on else 0,
                    ahead=bool(ar_fast & 1),
                    bases=bases,
                    peek=AR1_PEEK if ar1_can else 0,
                    arm_mode=1 if ar_fast & 2 else 2 if ar_fast & 1 else 0,
                    on_out=_x_out if not xt_on else lambda: None,
                )
                if const_expr(xt_on):
                    lds_barrier()  # every wave has issued its part of x
                    if tid < 8:
                        mb_put_i32(
                            p_x_tag,
                            tid * (XT_STRIDE // 8) + t_k2,
                            fx.Int32(1),
                            uniform(gen_raw),
                        )
                    _x_out()
                lds_barrier()

        if const_expr(key.k2_entry):
            if bid < 224:
                if const_expr(AR1_FIRST and PF_SPLIT and short_decode):
                    _code_mark("op_start")
                o_tile = uniform(
                    (bid & fx.Int32(7)) * fx.Int32(28) + (bid >> fx.Int32(3))
                )
                w_o_tile = w_o_ptr + fx.Int64(o_tile * 32 * CORE_K * 2)

                def warm_ars():
                    if wave == 4:
                        w_par = fx.Int64(uniform(gen_raw) & fx.Int32(1)) * fx.Int64(
                            p_half
                        ) + fx.Int64(play["ars"][0])
                        w_b = [
                            (fx.Int64(uniform(v[1])) << 32)
                            | fx.Int64(fx.Uint32(uniform(v[0])))
                            for v in peer_raw[:tp_ranks]
                        ]
                        warm_line(
                            by_lane4(lane, w_b)
                            + w_par
                            + fx.Int64(
                                ((rank * 64 + lane // 4) * (H // 2) + o_tile * 16) * 4
                            )
                        )

                o_free = (
                    CORE_K // front_bk < front_nb
                )  # the last weight slot stays empty: the partial sums go there
                o_red = fl_red.ptr
                if const_expr(o_free):
                    o_red = fl_red.ptr + (
                        (front_a_elems + (front_nb - 1) * 32 * front_row) * 2 // 4
                    )
                    assert (
                        front_red_elems * 4 <= 32 * front_row * 2
                        and (front_a_elems + (front_nb - 1) * 32 * front_row) * 2 % 128
                        == 0
                    )
                o_dst, o_rs = [], []

                def op_issued():
                    # Everything the packet stores need, while the first weight tile is on its way.
                    s_par = fx.Int64(uniform(gen_raw) & fx.Int32(1)) * fx.Int64(
                        p_half
                    ) + fx.Int64(play["ars"][0])
                    o_rs.extend(
                        rsrc(
                            (
                                (fx.Int64(uniform(v[1])) << 32)
                                | fx.Int64(fx.Uint32(uniform(v[0])))
                            )
                            + s_par
                        )
                        for v in peer_raw[:tp_ranks]
                    )
                    o_dst.append(uniform(rank * (64 * (H // 2)) + o_tile * 16))
                    if const_expr(warm_on & 1):
                        warm_ars()
                    if const_expr(PF_SPLIT and short_decode):
                        if (wave >= 3) & (wave < 3 + PF_SPLIT_N):
                            _prefetch_mark(wave - 3, "op_end", 0, PF_SPLIT_N)

                def ar_inputs():
                    if const_expr(WD_PF & 4):
                        if (
                            (bid >= 192)
                            & (bid - 192 + 32 < m_rt)
                            & (wave >= 3)
                            & (wave < 8)
                        ):
                            _prefetch_mark(wave - 3, "ar_hi", 0, 5)
                    # rows 32..47: eight blocks and the prefix, 56 lines of 256 bytes each
                    row_hi = bid - 192 + 32
                    j = tid // 56
                    if (
                        (bid >= 192)
                        & (row_hi < m_rt)
                        & ((j < fx.min(mlp_num_blocks, fx.Int32(8))) | (j == 8))
                    ):
                        src = blocks_ptr + (
                            fx.Int64(row_hi) * fx.Int64(blk_sm)
                            + fx.Int64(j) * fx.Int64(blk_sr)
                        ) * fx.Int64(2)
                        l2_line(
                            (j == 8).select(
                                prefix_ptr + fx.Int64(row_hi) * fx.Int64(H * 2), src
                            )
                            + fx.Int64((tid % 56) * 256),
                            WD_ARPF,
                        )

                _bf16_tdm_gemm_deep(
                    core_ptr,
                    w_o_tile,
                    m_rt,
                    0,
                    CORE_K // front_bk,
                    front_bk,
                    CORE_K,
                    CORE_K,
                    m_max,
                    32,
                    front_nb,
                    (OP_WIN or 4) if short_decode else front_pro,
                    fl_ab.a.ptr,
                    fl_ab.b.ptr,
                    o_red,
                    wave,
                    lane,
                    half_a=short_decode,
                    cpol_a=CPOL_DEFAULT,
                    red_mode=red_layout,
                    cpol_b=CPOL_NT,
                    on_issued=(lambda: (op_issued(), ar_inputs()))
                    if wd and WD_ARPF and m_max > 32
                    else op_issued,
                    stamp=stamp,
                    st0=74,
                    red_free=o_free,
                )
                n_v4 = m_max * 4
                send_at = (
                    OP_SEND_WAVE * WAVE_SIZE
                    if short_decode and efs and m_max == 16
                    else 0
                )
                for it in range_constexpr((n_v4 + THREADS - 1) // THREADS):
                    idx = tid + it * THREADS - send_at
                    if (idx >= 0) & (idx < n_v4):
                        t_idx = idx // 4
                        v4_i = idx % 4
                        if t_idx < m_rt:
                            c0 = v4_i * 8
                            sums = [fx.Float32(0.0) for _ in range_constexpr(8)]
                            for wk_i in range_constexpr(WAVES // 2):
                                for j in range_constexpr(8):
                                    sums[j] = sums[j] + fx.ptr_load(
                                        o_red
                                        + _red_addr(
                                            wk_i * m_max + t_idx, 32, c0, j, red_layout
                                        )
                                    )
                            pw4 = sent_canon_bf16_v4(
                                Vec.from_elements(
                                    [
                                        bf16_pair_i32(sums[2 * j], sums[2 * j + 1])
                                        for j in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                            )
                            dst_dw = o_dst[0] + t_idx * (H // 2) + c0 // 2
                            for p_i in range_constexpr(tp_ranks):
                                bo.buffer_store(
                                    pw4, o_rs[p_i], dst_dw, cache_modifier=CPOL_SYS
                                )
                stamp(68)
                if const_expr(efs):
                    _front_first_tiles()  # every read of the A and B slots was over before the last barrier
            elif const_expr(efs):
                if pbid >= 232:
                    _front_first_tiles()
                elif const_expr(ar1_first):
                    ar1(ar1_bases, None, None, None)

        gen = uniform(gen_raw)

        # Stage B symmetric UncachedIpcHeap peer pointers (double-buffered by gen parity!)
        if const_expr(use_peer):
            par = uniform(gen & fx.Int32(1))
            par_off = fx.Int64(par) * fx.Int64(p_half)
            *peer_bases, own_base = [
                (fx.Int64(uniform(v[1])) << 32) | fx.Int64(fx.Uint32(uniform(v[0])))
                for v in peer_raw
            ]
            err_off = fx.Int64(play["_err"][0])
            err_bases = [b + err_off for b in peer_bases]
            own_err = own_base + err_off

            ars_peers = [b + par_off + fx.Int64(play["ars"][0]) for b in peer_bases]
            ars_own = own_base + par_off + fx.Int64(play["ars"][0])
            rlog_ag_peers = [
                b + par_off + fx.Int64(play["rlog_ag"][0]) for b in peer_bases
            ]
            rlog_ag_own = own_base + par_off + fx.Int64(play["rlog_ag"][0])
            lat_ag_q_peers = [
                b + par_off + fx.Int64(play["lat_ag_q"][0]) for b in peer_bases
            ]
            lat_ag_q_own = own_base + par_off + fx.Int64(play["lat_ag_q"][0])
            lat_ag_s_peers = [
                b + par_off + fx.Int64(play["lat_ag_s"][0]) for b in peer_bases
            ]
            lat_ag_s_own = own_base + par_off + fx.Int64(play["lat_ag_s"][0])
            lat_ag_flag_peers = [
                b + par_off + fx.Int64(play["lat_ag_flag"][0]) for b in peer_bases
            ]
            lat_ag_flag_own = own_base + par_off + fx.Int64(play["lat_ag_flag"][0])
            latrs_peers = [b + par_off + fx.Int64(play["latrs"][0]) for b in peer_bases]
            latrs_own = own_base + par_off + fx.Int64(play["latrs"][0])
            finals_peers = [
                b + par_off + fx.Int64(play["finals"][0]) for b in peer_bases
            ]
            finals_own = own_base + par_off + fx.Int64(play["finals"][0])

        # Scratch region base pointers (fixed M=64 offsets!)
        p_rlogp = scratch_ptr + fx.Int64(lay["rlogp"][0])
        p_rlogp_pair = scratch_ptr + fx.Int64(lay["rlogp_pair"][0])
        p_rlogp_rdy = scratch_ptr + fx.Int64(lay["rlogp_rdy"][0])
        p_latp = scratch_ptr + fx.Int64(lay["latp"][0])
        p_latp_rdy = scratch_ptr + fx.Int64(lay["latp_rdy"][0])
        p_sgup = scratch_ptr + fx.Int64(lay["sgup"][0])
        p_sgup_rdy = scratch_ptr + fx.Int64(lay["sgup_rdy"][0])
        p_route_id = scratch_ptr + fx.Int64(lay["route_id"][0])
        p_route_wt = scratch_ptr + fx.Int64(lay["route_wt"][0])
        p_route_rdy = scratch_ptr + fx.Int64(lay["route_rdy"][0])
        p_lat_q = scratch_ptr + fx.Int64(lay["lat_q"][0])
        p_lat_s = scratch_ptr + fx.Int64(lay["lat_s"][0])
        p_lat_rdy = scratch_ptr + fx.Int64(lay["lat_rdy"][0])
        p_lat_pair = scratch_ptr + fx.Int64(lay["lat_pair"][0])
        p_inter_pair = scratch_ptr + fx.Int64(lay["inter_pair"][0])
        p_sh_act = scratch_ptr + fx.Int64(lay["sh_act"][0])
        p_sh_rdy = scratch_ptr + fx.Int64(lay["sh_rdy"][0])
        p_inter_q = scratch_ptr + fx.Int64(lay["inter_q"][0])
        p_inter_s = scratch_ptr + fx.Int64(lay["inter_s"][0])
        p_ug_task_ready = scratch_ptr + fx.Int64(lay["ug_task_ready"][0])
        p_y2 = scratch_ptr + fx.Int64(lay["y2"][0])
        p_y2_inv = scratch_ptr + fx.Int64(lay["y2_inv"][0])
        p_down_rdy = scratch_ptr + fx.Int64(lay["down_rdy"][0])
        p_lat_out = scratch_ptr + fx.Int64(lay["lat_out"][0])
        p_pss = scratch_ptr + fx.Int64(lay["pss"][0])
        p_shp = scratch_ptr + fx.Int64(lay["shp"][0])
        p_shp_rdy = scratch_ptr + fx.Int64(lay["shp_rdy"][0])
        p_down_cur = gen_state_ptr + fx.Int64(12)
        p_dn_ctr = scratch_ptr + fx.Int64(lay["dn_ctr"][0])
        p_y2_tag = scratch_ptr + fx.Int64(lay["y2_tag"][0])
        p_lat_inv = scratch_ptr + fx.Int64(lay["lat_inv"][0])

        # =====================================================================
        # PHASE 0 (K2 `layer_post` ONLY):
        #   CTAs   0..223 (224): o_proj [7168, 3072] -> push CPOL_SYS to ars[par],
        #                        then CTAs 0..167 (ALL Router + Latent Down!) IMMEDIATELY
        #                        pre-stream Stage 1 MoE Front B-tiles from HBM!
        #   CTAs 224..255 (32):  Attention Sentinel AR + MLP AttnRes + post_attn_ln for
        #                        tokens 0..31 (pre-loading blocks into LDS during o_proj!)
        #   CTAs 192..223 (m>32):after o_proj, handle tokens 32..63 in parallel -> 0 2-round stall!
        # =====================================================================
        if const_expr(key.k2_entry):
            if bid < 224:
                if const_expr(PF_SPLIT and short_decode):
                    _code_mark("op_end")
                if const_expr(TL_ACK and tl_on):
                    stamp(69)
                    if wave == 0:
                        rocdl.s_wait_storecnt(0)
                    stamp(70)
                lds_barrier()
                if const_expr(short_decode and FRONT_PREFETCH_DELAY > 0):
                    rocdl.s_sleep(FRONT_PREFETCH_DELAY)
                if const_expr(FRONT_SLEEP and short_decode):
                    rocdl.s_sleep(FRONT_SLEEP)
                if const_expr(m_max > 32):
                    if bid >= 192:
                        t_k2_hi = 32 + (bid - 192)

                        def _x_out_hi():
                            full_barrier()
                            if tid == 0:
                                mb_put_i32(p_xrdy, t_k2_hi, fx.Int32(1), gen)

                        if const_expr(wd and WD_ARPF and WD_PF & 4):
                            _code_mark("ar_hi")
                        if t_k2_hi < m_rt:
                            _run_attn_res_cta(
                                t_k2_hi,
                                ars_own,
                                tp_ranks,
                                prefix_ptr,
                                blocks_ptr,
                                blk_sm,
                                blk_sr,
                                mlp_ares_nw_ptr,
                                mlp_ares_qk_ptr,
                                post_ln_w_ptr,
                                p_x_k2,
                                mlp_num_blocks,
                                fx.Int32(-1),
                                mlp_reset,
                                fx.Int32(1),
                                mlp_ares_eps,
                                post_ln_eps,
                                CPOL_DEV,
                                tid,
                                wave,
                                lane,
                                rl.pss_tmp.ptr,
                                ares_blk.ptr,
                                health_ptr,
                                err_bases,
                                own_err,
                                20,
                                pk_part=PK_PART if ar_on else 0,
                                ahead=bool(ar_fast & 1),
                                arm_mode=1 if ar_fast & 2 else 2 if ar_fast & 1 else 0,
                                on_out=_x_out_hi,
                                stamp=lambda k, w=0: (
                                    None if k == 5 else stamp(16 + k, w)
                                ),
                            )
                            lds_barrier()
            elif const_expr(not ar1_first):
                ar1(None, ars_own, err_bases, own_err)

        stamp(7)
        if const_expr(PF_ROUTE and (short_decode or (wd and WD_PF & 2))):
            _prefetch_mark(wave, "route", PF_ROUTE_SKIP, PF_ROUTE)
        if const_expr(short_decode):
            # Every wave has read the generation before its workgroup arrives, and nothing
            # reads it again in this launch, so the last one can publish the next value.
            # Workgroups without phase 0 work have met no barrier before this one.
            lds_barrier()
            if (tid == 480) & (gen < fx.Int32(0x70000000)):
                if _atomic_add_dev_i32(gen_state_ptr + fx.Int64(4), 1) == fx.Int32(
                    BLOCKS - 1
                ):
                    bo.buffer_store(
                        Vec.from_elements([gen + 1, fx.Int32(0)], fx.Int32),
                        rsrc(gen_state_ptr),
                        0,
                        cache_modifier=CPOL_DEV,
                    )

        x_eff_ptr = p_x_k2 if key.k2_entry else x_ptr
        cpol_a_front = CPOL_DEV if key.k2_entry else CPOL_DEFAULT

        def _wait_k2_x():
            if const_expr(warm_on & 64):
                if wave == 14:
                    wf = [p_rlogp_pair, p_route_id, p_sh_act, p_lat_pair]
                    warm_line(by_lane4(lane, wf) + fx.Int64((lane // 4) * 4096))
            if tid < m_rt:
                mb_poll_one(p_xrdy, tid, gen, health_ptr, 11)
            lds_barrier()
            stamp(8)

        def _wait_k2_x_lagged():
            _wait_k2_x()
            rocdl.s_sleep(FRONT_LAG)

        def _wait_k2_row(row):
            if (lane == 0) & (row < m_rt):
                mb_poll_one(p_xrdy, row, gen, health_ptr, 11)
            stamp(8)

        def _wait_k2_x_late():
            if tid < m_rt:
                mb_poll_one(p_xrdy, tid, gen, health_ptr, 11)
            lds_barrier()

        def _x_direct(k0: int, n_kt: int):
            return _x_read(k0, n_kt, True, False)

        def _x_direct_opt(k0: int, n_kt: int):
            return _x_read(
                k0, n_kt, True, bool(xs_on & 16), p_x_inv2 if xc2 else p_x_inv
            )

        def _x_direct_late(k0: int, n_kt: int):
            return _x_read(k0, n_kt, False, bool(xs_on & 16))

        @traced
        def _x_read(k0: int, n_kt: int, mark: bool, opt: bool, src=None):
            # Two waves per row, 256 columns of every K tile each. First look at the first run only, then load all of them.
            row = wave // 2
            r_xi = rsrc(p_x_inv if src is None else src)
            at = (row * H + k0 + (wave % 2) * 256) // 2 + lane * 4
            live_r = row < m_rt

            def first():
                return Vec(
                    bo.buffer_load(
                        r_xi, at, vec_width=4, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )

            def none_yet(v):
                return live_r & (ballot32(v[0] != 0) == fx.Uint32(0))

            if const_expr(xt_on):
                # The tag can overtake the data, so the data is still checked below.
                if (lane == 0) & live_r:
                    mb_poll_one(
                        p_x_tag, (bid & 7) * (XT_STRIDE // 8) + row, gen, health_ptr, 11
                    )
                if const_expr(mark):
                    stamp(8)
            elif const_expr(not opt):
                _spin_bounded(first, none_yet, health_ptr, 11, row, 0)
                if const_expr(mark):
                    stamp(8)

            def more(v):
                ws = [
                    Vec(
                        bo.buffer_load(
                            r_xi,
                            at + kt * (front_bk // 2),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    for kt in range(n_kt)
                ]
                return Vec.from_elements(
                    [v[4 * kt + i] | ws[kt][i] for kt in range(n_kt) for i in range(4)],
                    fx.Int32,
                )

            def missing(v):
                return live_r & (
                    umin_all([v[i] for i in range(4 * n_kt)]) == fx.Uint32(0)
                )

            if const_expr(opt and not xt_on):
                v = more(Vec.filled(4 * n_kt, 0, fx.Int32))
                if missing(v):
                    _spin_bounded(first, none_yet, health_ptr, 11, row, 0)
                    v = _spin_refill(more, v, missing, health_ptr, 11, row, 1)
                if const_expr(mark):
                    stamp(8)
            else:
                v = _spin_refill(
                    more,
                    Vec.filled(4 * n_kt, 0, fx.Int32),
                    missing,
                    health_ptr,
                    11,
                    row,
                    1,
                )
            return [
                [Vec.from_elements([v[4 * kt + i] for i in range(4)], fx.Int32)]
                for kt in range(n_kt)
            ]

        wait_a_front = _wait_k2_x if key.k2_entry else None
        wait_row_front = _wait_k2_row if FRONT_ROWWAIT else None
        hold_b = (
            (
                FRONT_HOLD
                if short_decode
                else WD_HOLD
                if m_max <= 48 and not is_fp4
                else 0
            )
            if key.k2_entry and not key.shard_front
            else 0
        )
        front_hold = max(0, H // front_bk - front_nb) if hold_b & 2 else -1
        front_hold_s = max(0, H // front_bk - front_nb) if hold_b & 4 else -1
        front_hold_r = max(0, H // 2 // front_bk - front_nb) if hold_b & 1 else -1
        route_fast = (
            ROUTE_FAST if short_decode and key.k2_entry and not key.shard_front else 0
        )
        lat_tag = (
            LAT_TAG if short_decode and key.k2_entry and not key.shard_front else 0
        )
        ls_on = (
            LS
            if short_decode
            and key.k2_entry
            and not key.shard_front
            and use_peer_final
            and key.final_attn_res
            and not is_fp4
            else 0
        )
        assert not (ls_on and lat_tag), "LS and LAT_TAG exclude each other"
        ids1 = (
            IDS1
            if WS_TDM
            and short_decode
            and key.k2_entry
            and m_max <= 32
            and not is_fp4
            and not lat_tag
            and not ls_on
            else 0
        )
        assert 0 <= ids1 <= 3 and 4 <= LAT_WAVE < WAVES
        sh_late = (
            SH_LATE
            if short_decode
            and key.k2_entry
            and not key.shard_front
            and m_max <= 32
            and not is_fp4
            else 0
        )
        ug_tag = UG_TAG if short_decode and key.k2_entry else 0
        lat_cp = LAT_CP if short_decode and split_ar2 and up_allb else 1
        assert lat_cp in (1, 2, 4)
        dn_inv = (
            DN_INV
            if short_decode
            and key.k2_entry
            and split_ar2
            and comb_splits == 1
            and not rotate_bulk
            else 0
        )

        lat_inv = (
            LAT_INV
            if short_decode
            and key.k2_entry
            and key.final_attn_res
            and split_ar2
            and up_allb
            and use_peer_final
            else 0
        )
        cb_inc = (
            CB_INC
            if short_decode
            and key.k2_entry
            and split_ar2
            and comb_splits == 1
            and not rotate_bulk
            and (comb_v4_per_cta // ar2_send) % 32 == 0
            else 0
        )
        assert dn_inv < 2 or not cb_inc, "CB_INC works with DN_INV 0 or 1"
        clr_late = CLR_LATE if dn_inv else 0
        shp_pre = (
            SHP_PRE if short_decode and split_ar2 and up_allb and use_peer_final else 0
        )
        assert shp_pre or not lat_inv, "LAT_INV needs SHP_PRE=1"
        dn_tag = DN_TAG if dn_inv == 2 else 0
        assert dn_tag or not (DN_TAG and short_decode and key.k2_entry), (
            "DN_TAG needs DN_INV=2"
        )

        @traced
        def _refine_topk(route_slot, rs_ne, rs_c, fast: bool = False):
            # A slot with more than 64 candidates needs exact refinement.
            # Process expert IDs in increasing order to break cutoff ties.
            per = NE // WAVE_SIZE
            lkeys = [
                fx.Uint32(fx.ptr_load(rsl.keys.ptr + (rs_ne + lane + WAVE_SIZE * i)))
                for i in range_constexpr(per)
            ]
            # Gather all strict winners and fill any missing slots with
            # floor ties. If that set is too large, walk actual keys.
            th = fx.Uint32(fx.ptr_load(rl.scan.ptr + route_slots + route_slot))
            strict = fx.Int32(0)
            for i in range_constexpr(per):
                strict = strict + popcnt32(ballot32(lkeys[i] > th))
            # Each new threshold includes at least one more expert.
            # A whole tie group counts as a single iteration.
            ceiling = fx.Uint32(fx.Int32(-1))
            left = (strict > fx.Int32(64)).select(fx.Int32(TOPK), fx.Int32(0))
            while left > 0:
                th = fx.Uint32(0)
                for i in range_constexpr(per):
                    valid = (lkeys[i] < ceiling).select(lkeys[i], fx.Uint32(0))
                    th = (valid > th).select(valid, th)
                for off in (16, 8, 4, 2, 1):
                    other = fx.Uint32(th.bitcast(fx.Int32).shuffle_xor(off, WAVE_SIZE))
                    th = (th > other).select(th, other)
                ceiling = th
                n_ge = fx.Int32(0)
                for i in range_constexpr(per):
                    n_ge = n_ge + popcnt32(ballot32(lkeys[i] >= th))
                left = (n_ge < fx.Int32(TOPK)).select(left - 1, fx.Int32(0))
            n_gt = fx.Int32(0)
            for i in range_constexpr(per):
                n_gt = n_gt + popcnt32(ballot32(lkeys[i] > th))
            need = fx.Int32(TOPK) - n_gt
            eq_bef = fx.Int32(0)
            sel_bef = fx.Int32(0)
            for i in range_constexpr(per):
                eqb = ballot32(lkeys[i] == th)
                eq_rk = eq_bef + lanes_below32(eqb, lane)
                sel = (lkeys[i] > th) | ((lkeys[i] == th) & (eq_rk < need))
                selb = ballot32(sel)
                pos = sel_bef + lanes_below32(selb, lane)
                if sel:
                    fx.ptr_store(fx.Int32(lkeys[i]), rsl.cand_k.ptr + (rs_c + pos))
                    fx.ptr_store(
                        fx.Int32(lane + WAVE_SIZE * i), rsl.cand_e.ptr + (rs_c + pos)
                    )
                    if const_expr(fast):
                        sig = fx.ptr_load(rsl.sigs.ptr + (rs_ne + lane + WAVE_SIZE * i))
                        fx.ptr_store(sig, rsl.cand_s.ptr + (rs_c + pos))
                eq_bef = eq_bef + popcnt32(eqb)
                sel_bef = sel_bef + popcnt32(selb)
            if lane == 0:
                # The fast path branches on scan[0] in every wave. Leave it immutable.
                if const_expr(fast):
                    fx.ptr_store(sel_bef, rl.scan.ptr + 2)
                else:
                    fx.ptr_store(sel_bef, rl.scan.ptr + route_slot)

        @traced
        def _topk_fast(row):
            per = NE // WAVE_SIZE  # 28
            if row < m_rt:
                # Preserve the optional tie-counting path's eight-way stride.
                # In the ordered path each wave evaluates two lane maxima.
                active_n = 8 if TOPK_FAST == 2 else (16 if m_max <= 32 else 4)
                if wave < active_n:
                    # Lane l owns keys 28l .. 28l+27. The 16th largest lane maximum bounds the 16th largest key from below.
                    kq = [
                        Vec(
                            fx.ptr_load(
                                rsl.keys.ptr + (lane * per + 4 * i),
                                result_type=T.vec(4, T.i32),
                            )
                        )
                        for i in range_constexpr(per // 4)
                    ]
                    lm = _tree_max(
                        [
                            fx.Uint32(kq[i][j])
                            for i in range_constexpr(per // 4)
                            for j in range_constexpr(4)
                        ]
                    )
                    hit = fx.Int32(0)
                    if const_expr(TOPK_FAST == 2):
                        # Equal maxima all count as a hit and carry the same value.
                        cuts = [
                            fx.Uint32(
                                rocdl.readlane(
                                    T.i32,
                                    lm.bitcast(fx.Int32).ir_value(),
                                    (wave + 8 * j).ir_value(),
                                )
                            )
                            for j in range_constexpr(4)
                        ]
                        above = [ballot32(lm > cuts[j]) for j in range_constexpr(4)]
                        least = [ballot32(lm >= cuts[j]) for j in range_constexpr(4)]
                        for j in range_constexpr(4):
                            is_16th = (popcnt32(above[j]) < TOPK) & (
                                popcnt32(least[j]) >= TOPK
                            )
                            hit = hit | is_16th.select(fx.Int32(cuts[j]), fx.Int32(0))
                    else:
                        for j in range_constexpr(32 // active_n):
                            cut_idx = wave + active_n * j
                            cut = fx.Uint32(
                                rocdl.readlane(
                                    T.i32,
                                    lm.bitcast(fx.Int32).ir_value(),
                                    cut_idx.ir_value(),
                                )
                            )
                            bef = (lm > cut) | ((lm == cut) & (lane < cut_idx))
                            hit = hit | (popcnt32(ballot32(bef)) == TOPK - 1).select(
                                fx.Int32(cut), fx.Int32(0)
                            )
                    # Exactly one of the 32 maxima has rank 15, and no key is zero.
                    if (lane == 0) & (hit != 0):
                        fx.ptr_store(hit, rl.scan.ptr + 1)
                    if tid == 0:
                        fx.ptr_store(fx.Int32(0), rl.scan.ptr)
            lds_barrier()
            stamp(23)
            if (row < m_rt) & (tid < NE // 2):
                bound = fx.Uint32(fx.ptr_load(rl.scan.ptr + 1))
                e0 = tid
                e1 = tid + NE // 2
                k0 = fx.Uint32(fx.ptr_load(rsl.keys.ptr + e0))
                k1 = fx.Uint32(fx.ptr_load(rsl.keys.ptr + e1))
                s0 = fx.ptr_load(rsl.sigs.ptr + e0)
                s1 = fx.ptr_load(rsl.sigs.ptr + e1)
                mask0 = ballot32(k0 >= bound)
                mask1 = ballot32(k1 >= bound)
                count0 = popcnt32(mask0)
                wave_hits = count0 + popcnt32(mask1)
                raw_offset = fx.Int32(0)
                if (lane == 0) & (wave_hits > 0):
                    raw_offset = fx.Int32(
                        fx.atomic_add(rl.scan.ptr, wave_hits, syncscope="workgroup")
                    )
                base = uniform(raw_offset)
                pos0 = base + lanes_below32(mask0, lane)
                pos1 = base + count0 + lanes_below32(mask1, lane)
                if (k0 >= bound) & (pos0 < 64):
                    fx.ptr_store(fx.Int32(k0), rsl.cand_k.ptr + pos0)
                    fx.ptr_store(e0, rsl.cand_e.ptr + pos0)
                    fx.ptr_store(s0, rsl.cand_s.ptr + pos0)
                if (k1 >= bound) & (pos1 < 64):
                    fx.ptr_store(fx.Int32(k1), rsl.cand_k.ptr + pos1)
                    fx.ptr_store(e1, rsl.cand_e.ptr + pos1)
                    fx.ptr_store(s1, rsl.cand_s.ptr + pos1)
            lds_barrier()
            stamp(29)
            if row < m_rt:
                n_c = uniform(fx.ptr_load(rl.scan.ptr))
                if n_c > 64:
                    if wave == 0:
                        _refine_topk(fx.Int32(0), fx.Int32(0), fx.Int32(0), fast=True)
                    lds_barrier()
                    n_c = uniform(fx.ptr_load(rl.scan.ptr + 2))
                # All candidate arrays now belong to the same pass.
                ck = [
                    fx.Int32(fx.ptr_load(rsl.cand_k.ptr + (lane + 32 * h)))
                    for h in range_constexpr(2)
                ]
                ce = [
                    fx.Int32(fx.ptr_load(rsl.cand_e.ptr + (lane + 32 * h)))
                    for h in range_constexpr(2)
                ]
                cs = [
                    fx.Float32(fx.ptr_load(rsl.cand_s.ptr + (lane + 32 * h)))
                    for h in range_constexpr(2)
                ]
                # Places past the count never sort before a real key: zero is below every key.
                kk = [
                    fx.Uint32((lane + 32 * h < n_c).select(ck[h], fx.Int32(0)))
                    for h in range_constexpr(2)
                ]
                rk_v = fx.Int32(TOPK)
                me_v = fx.Int32(0)
                ms_v = fx.Float32(0.0)
                n_blk = 4
                if const_expr(TOPK_FAST == 2):
                    n_blk = 0
                    at2 = [wave + 16 * j for j in range(2)]
                    mk2 = [
                        fx.Uint32(
                            rocdl.readlane(
                                T.i32, fx.Int32(kk[0]).ir_value(), at2[j].ir_value()
                            )
                        )
                        for j in range_constexpr(2)
                    ]
                    me2 = [
                        fx.Int32(
                            rocdl.readlane(T.i32, ce[0].ir_value(), at2[j].ir_value())
                        )
                        for j in range_constexpr(2)
                    ]
                    ms2 = [
                        fx.Int32(
                            rocdl.readlane(
                                T.i32,
                                cs[0].bitcast(fx.Int32).ir_value(),
                                at2[j].ir_value(),
                            )
                        )
                        for j in range_constexpr(2)
                    ]
                    lo2 = [
                        ballot32(
                            (kk[0] > mk2[j]) | ((kk[0] == mk2[j]) & (ce[0] < me2[j]))
                        )
                        for j in range_constexpr(2)
                    ]
                    rk2 = [popcnt32(lo2[j]) for j in range_constexpr(2)]
                    if n_c > 32:
                        hi2 = [
                            ballot32(
                                (kk[1] > mk2[j])
                                | ((kk[1] == mk2[j]) & (ce[1] < me2[j]))
                            )
                            for j in range_constexpr(2)
                        ]
                        rk2 = [rk2[j] + popcnt32(hi2[j]) for j in range_constexpr(2)]
                        mk3 = [
                            fx.Uint32(
                                rocdl.readlane(
                                    T.i32, fx.Int32(kk[1]).ir_value(), at2[j].ir_value()
                                )
                            )
                            for j in range_constexpr(2)
                        ]
                        me3 = [
                            fx.Int32(
                                rocdl.readlane(
                                    T.i32, ce[1].ir_value(), at2[j].ir_value()
                                )
                            )
                            for j in range_constexpr(2)
                        ]
                        ms3 = [
                            fx.Int32(
                                rocdl.readlane(
                                    T.i32,
                                    cs[1].bitcast(fx.Int32).ir_value(),
                                    at2[j].ir_value(),
                                )
                            )
                            for j in range_constexpr(2)
                        ]
                        for j in range_constexpr(2):
                            b0 = (kk[0] > mk3[j]) | (
                                (kk[0] == mk3[j]) & (ce[0] < me3[j])
                            )
                            b1 = (kk[1] > mk3[j]) | (
                                (kk[1] == mk3[j]) & (ce[1] < me3[j])
                            )
                            rk = popcnt32(ballot32(b0)) + popcnt32(ballot32(b1))
                            rk = (mk3[j] != fx.Uint32(0)).select(rk, fx.Int32(TOPK))
                            rk_v = (lane == 2 + j).select(rk, rk_v)
                            me_v = (lane == 2 + j).select(me3[j], me_v)
                            ms_v = (lane == 2 + j).select(
                                ms3[j].bitcast(fx.Float32), ms_v
                            )
                    for j in range_constexpr(2):
                        rk = (mk2[j] != fx.Uint32(0)).select(rk2[j], fx.Int32(TOPK))
                        rk_v = (lane == j).select(rk, rk_v)
                        me_v = (lane == j).select(me2[j], me_v)
                        ms_v = (lane == j).select(ms2[j].bitcast(fx.Float32), ms_v)
                for j in range_constexpr(n_blk):
                    at = (wave + 16 * (j % 2)).ir_value()
                    mk = fx.Uint32(
                        rocdl.readlane(T.i32, fx.Int32(kk[j // 2]).ir_value(), at)
                    )
                    me = fx.Int32(rocdl.readlane(T.i32, ce[j // 2].ir_value(), at))
                    ms = fx.Int32(
                        rocdl.readlane(
                            T.i32, cs[j // 2].bitcast(fx.Int32).ir_value(), at
                        )
                    )
                    b0 = (kk[0] > mk) | ((kk[0] == mk) & (ce[0] < me))
                    b1 = (kk[1] > mk) | ((kk[1] == mk) & (ce[1] < me))
                    rk = popcnt32(ballot32(b0)) + popcnt32(ballot32(b1))
                    # an empty place has key zero and no rank
                    rk = (mk != fx.Uint32(0)).select(rk, fx.Int32(TOPK))
                    rk_v = (lane == j).select(rk, rk_v)
                    me_v = (lane == j).select(me, me_v)
                    ms_v = (lane == j).select(ms.bitcast(fx.Float32), ms_v)
                if rk_v < TOPK:
                    mb_put_i32(p_route_rdy, row * TOPK + rk_v, me_v, gen)
                    fx.ptr_store(ms_v, rsl.top_s.ptr + rk_v)
                    fx.ptr_store(me_v, rsl.keys.ptr + rk_v)
            lds_barrier()
            stamp(22)
            if (wave == 0) & (row < m_rt):
                tot_s = fx.Float32(0.0)
                for j in range_constexpr(TOPK):
                    tot_s = tot_s + fx.ptr_load(rsl.top_s.ptr + j)
                inv_s = routed_scale / tot_s
                if lane < TOPK:
                    wt_v = fx.ptr_load(rsl.top_s.ptr + lane) * inv_s
                    id_v = fx.ptr_load(rsl.keys.ptr + lane)
                    bo.buffer_store(
                        id_v,
                        rsrc(p_route_id),
                        row * TOPK + lane,
                        cache_modifier=CPOL_DEV,
                    )
                    bo.buffer_store(
                        wt_v,
                        rsrc(p_route_wt),
                        row * TOPK + lane,
                        cache_modifier=CPOL_DEV,
                    )
                    mb_put_i32(p_route_rdy, (m_max + row) * TOPK + lane, wt_v, gen)

        @traced
        def _wave_topk_route(rt_tok_base):
            r_rid_g = rsrc(p_route_id)
            r_rwt_g = rsrc(p_route_wt)
            if const_expr(m_max <= 48 and fast_route):
                # The 16th lane maximum bounds the 16th expert score from
                # below. Keep every key at or above it, including ties.
                if const_expr(route_slots == 1):
                    route_slot = fx.Int32(0)
                    if rt_tok_base < m_rt:
                        per = NE // WAVE_SIZE  # 28
                        lkeys = [
                            fx.Uint32(
                                fx.ptr_load(rsl.keys.ptr + (lane + WAVE_SIZE * i))
                            )
                            for i in range_constexpr(per)
                        ]
                        lm = lkeys[0]
                        for i in range_constexpr(1, per):
                            lm = (lkeys[i] > lm).select(lkeys[i], lm)
                        if tid == 0:
                            fx.ptr_store(fx.Int32(0), rl.scan.ptr)
                        for j in range_constexpr(2):
                            cut_idx = wave + WAVES * j
                            key_u = rocdl.readlane(
                                T.i32,
                                lm.bitcast(fx.Int32).ir_value(),
                                cut_idx.ir_value(),
                            )
                            cut_key = fx.Uint32(key_u)
                            bef = (lm > cut_key) | ((lm == cut_key) & (lane < cut_idx))
                            rank_lm = popcnt32(ballot32(bef))
                            if (lane == 0) & (rank_lm == TOPK - 1):
                                fx.ptr_store(fx.Int32(cut_key), rl.scan.ptr + 1)
                        lds_barrier()
                        stamp(23)
                        if tid < NE // 2:
                            bound = fx.Uint32(fx.ptr_load(rl.scan.ptr + 1))
                            e0 = tid
                            e1 = tid + NE // 2
                            k0 = fx.Uint32(fx.ptr_load(rsl.keys.ptr + e0))
                            k1 = fx.Uint32(fx.ptr_load(rsl.keys.ptr + e1))
                            mask0 = ballot32(k0 >= bound)
                            mask1 = ballot32(k1 >= bound)
                            count0 = popcnt32(mask0)
                            wave_hits = count0 + popcnt32(mask1)
                            raw_offset = fx.Int32(0)
                            if (lane == 0) & (wave_hits > 0):
                                raw_offset = fx.Int32(
                                    fx.atomic_add(
                                        rl.scan.ptr, wave_hits, syncscope="workgroup"
                                    )
                                )
                            base = uniform(raw_offset)
                            pos0 = base + lanes_below32(mask0, lane)
                            pos1 = base + count0 + lanes_below32(mask1, lane)
                            if (k0 >= bound) & (pos0 < 64):
                                fx.ptr_store(fx.Int32(k0), rsl.cand_k.ptr + pos0)
                                fx.ptr_store(e0, rsl.cand_e.ptr + pos0)
                            if (k1 >= bound) & (pos1 < 64):
                                fx.ptr_store(fx.Int32(k1), rsl.cand_k.ptr + pos1)
                                fx.ptr_store(e1, rsl.cand_e.ptr + pos1)
                        lds_barrier()
                        stamp(29)
                        if wave == 0:
                            if uniform(fx.ptr_load(rl.scan.ptr)) > 64:
                                rs_ne = wave * NE
                                rs_c = wave * 64
                                _refine_topk(route_slot, rs_ne, rs_c)
                else:
                    # Half a workgroup per routing slot. All 16 waves participate
                    # in every barrier, even when the second token is inactive.
                    route_slot = wave & 1
                    own_wave = wave >> 1
                    own_tid = own_wave * WAVE_SIZE + lane
                    rt_tok = rt_tok_base + route_slot * 40
                    rs_ne = route_slot * NE
                    rs_c = route_slot * 64
                    per = NE // WAVE_SIZE
                    if rt_tok < m_rt:
                        lm = fx.Uint32(fx.ptr_load(rsl.keys.ptr + rs_ne + lane))
                        for j in range_constexpr(1, per):
                            key_j = fx.Uint32(
                                fx.ptr_load(rsl.keys.ptr + rs_ne + lane + WAVE_SIZE * j)
                            )
                            lm = (key_j > lm).select(key_j, lm)
                        if own_tid == 0:
                            fx.ptr_store(fx.Int32(0), rl.scan.ptr + route_slot)
                        for j in range_constexpr(4):
                            cut_idx = own_wave + 8 * j
                            key_u = rocdl.readlane(
                                T.i32,
                                lm.bitcast(fx.Int32).ir_value(),
                                cut_idx.ir_value(),
                            )
                            cut_key = fx.Uint32(key_u)
                            bef = (lm > cut_key) | ((lm == cut_key) & (lane < cut_idx))
                            rank_lm = popcnt32(ballot32(bef))
                            if (lane == 0) & (rank_lm == TOPK - 1):
                                fx.ptr_store(
                                    fx.Int32(cut_key), rl.scan.ptr + 2 + route_slot
                                )
                    lds_barrier()

                    if (rt_tok < m_rt) & (own_tid < NE // 4):
                        bound = fx.Uint32(fx.ptr_load(rl.scan.ptr + 2 + route_slot))
                        ckeys = [
                            fx.Uint32(
                                fx.ptr_load(
                                    rsl.keys.ptr + rs_ne + own_tid + j * (NE // 4)
                                )
                            )
                            for j in range_constexpr(4)
                        ]
                        cmasks = [
                            ballot32(ckeys[j] >= bound) for j in range_constexpr(4)
                        ]
                        chits = [popcnt32(cmasks[j]) for j in range_constexpr(4)]
                        wave_hits = chits[0] + chits[1] + chits[2] + chits[3]
                        raw_offset = fx.Int32(0)
                        if (lane == 0) & (wave_hits > 0):
                            raw_offset = fx.Int32(
                                fx.atomic_add(
                                    rl.scan.ptr + route_slot,
                                    wave_hits,
                                    syncscope="workgroup",
                                )
                            )
                        base = uniform(raw_offset)
                        for j in range_constexpr(4):
                            pos = base + lanes_below32(cmasks[j], lane)
                            e = own_tid + j * (NE // 4)
                            if (ckeys[j] >= bound) & (pos < 64):
                                fx.ptr_store(
                                    fx.Int32(ckeys[j]), rsl.cand_k.ptr + rs_c + pos
                                )
                                fx.ptr_store(e, rsl.cand_e.ptr + rs_c + pos)
                            base = base + chits[j]
                    lds_barrier()

                    if (rt_tok < m_rt) & (own_wave == 0):
                        if uniform(fx.ptr_load(rl.scan.ptr + route_slot)) > 64:
                            _refine_topk(route_slot, rs_ne, rs_c)
                lds_barrier()
                stamp(30)

                # Atomic compaction order varies. Rank by score and original
                # expert ID, clamping unused lanes to a populated address.
                slot_r = wave % route_slots if route_slots > 1 else fx.Int32(0)
                if rt_tok_base + slot_r * 40 < m_rt:
                    n_rank = uniform(fx.ptr_load(rl.scan.ptr + slot_r))
                    lo = fx.Uint32(
                        fx.ptr_load(
                            rsl.cand_k.ptr + slot_r * 64 + fx.min(lane, n_rank - 1)
                        )
                    )
                    hi = fx.Uint32(
                        fx.ptr_load(
                            rsl.cand_k.ptr + slot_r * 64 + fx.min(lane + 32, n_rank - 1)
                        )
                    )
                    lo_e = fx.ptr_load(
                        rsl.cand_e.ptr + slot_r * 64 + fx.min(lane, n_rank - 1)
                    )
                    hi_e = fx.ptr_load(
                        rsl.cand_e.ptr + slot_r * 64 + fx.min(lane + 32, n_rank - 1)
                    )
                    for j in range_constexpr(4 * route_slots):
                        idx_r = wave // route_slots + j * (WAVES // route_slots)
                        if idx_r < n_rank:
                            mk = fx.Uint32(
                                fx.ptr_load(rsl.cand_k.ptr + slot_r * 64 + idx_r)
                            )
                            me = fx.ptr_load(rsl.cand_e.ptr + slot_r * 64 + idx_r)
                            ms = fx.ptr_load(rsl.sigs.ptr + slot_r * NE + me)
                            before0 = ((lo > mk) & (lane < n_rank)) | (
                                (lo == mk) & (lane < n_rank) & (lo_e < me)
                            )
                            before1 = ((hi > mk) & ((lane + 32) < n_rank)) | (
                                (hi == mk) & ((lane + 32) < n_rank) & (hi_e < me)
                            )
                            rk = popcnt32(ballot32(before0)) + popcnt32(
                                ballot32(before1)
                            )
                            if (rk < TOPK) & (lane == 0):
                                fx.ptr_store(ms, rsl.top_s.ptr + slot_r * TOPK + rk)
                                fx.ptr_store(me, rsl.keys.ptr + slot_r * NE + rk)
                                if const_expr(m_max <= 32):
                                    mb_put_i32(
                                        p_route_rdy, rt_tok_base * TOPK + rk, me, gen
                                    )
                lds_barrier()
                stamp(22)
                if const_expr(route_slots > 1):
                    route_slot = wave
                route_tok = rt_tok_base + route_slot * 40
                if (wave < route_slots) & (route_tok < m_rt):
                    tot_s = fx.Float32(0.0)
                    for j in range_constexpr(TOPK):
                        tot_s = tot_s + fx.ptr_load(
                            rsl.top_s.ptr + route_slot * TOPK + j
                        )
                    inv_s = routed_scale / tot_s
                    if lane < TOPK:
                        wt_v = (
                            fx.ptr_load(rsl.top_s.ptr + route_slot * TOPK + lane)
                            * inv_s
                        )
                        id_v = fx.ptr_load(rsl.keys.ptr + route_slot * NE + lane)
                        bo.buffer_store(
                            id_v,
                            r_rid_g,
                            route_tok * TOPK + lane,
                            cache_modifier=CPOL_DEV,
                        )
                        bo.buffer_store(
                            wt_v,
                            r_rwt_g,
                            route_tok * TOPK + lane,
                            cache_modifier=CPOL_DEV,
                        )
                        if const_expr(m_max <= 32):
                            mb_put_i32(
                                p_route_rdy,
                                (m_max + route_tok) * TOPK + lane,
                                wt_v,
                                gen,
                            )
                    if const_expr(m_max > 32):
                        rocdl.s_wait_storecnt(0)
                        if lane == 0:
                            mb_put_i32(p_route_rdy, route_tok, fx.Int32(1), gen)
            else:
                if wave < route_slots:
                    rt_tok = rt_tok_base + wave * 40
                    if rt_tok < m_rt:
                        rs_ne = wave * NE
                        rs_c = wave * 64
                        rs_t = wave * TOPK
                        per = NE // WAVE_SIZE  # 28
                        lkeys = [
                            fx.Uint32(
                                fx.ptr_load(
                                    rsl.keys.ptr + (rs_ne + lane + WAVE_SIZE * i)
                                )
                            )
                            for i in range_constexpr(per)
                        ]
                        lsigs = [
                            fx.ptr_load(rsl.sigs.ptr + (rs_ne + lane + WAVE_SIZE * i))
                            for i in range_constexpr(per)
                        ]
                        lm = lkeys[0]
                        for i in range_constexpr(1, per):
                            lm = (lkeys[i] > lm).select(lkeys[i], lm)
                        t0 = fx.Uint32(0)
                        for bit in range_constexpr(31, -1, -1):
                            cand = t0 | fx.Uint32(1 << bit)
                            t0 = (popcnt32(ballot32(lm >= cand)) >= TOPK).select(
                                cand, t0
                            )
                        n_c = fx.Int32(0)
                        for i in range_constexpr(per):
                            n_c = n_c + popcnt32(ballot32(lkeys[i] >= t0))
                        if n_c <= 64:
                            cbefore = fx.Int32(0)
                            for i in range_constexpr(per):
                                cb = ballot32(lkeys[i] >= t0)
                                pos = cbefore + lanes_below32(cb, lane)
                                if lkeys[i] >= t0:
                                    fx.ptr_store(
                                        fx.Int32(lkeys[i]),
                                        rsl.cand_k.ptr + (rs_c + pos),
                                    )
                                    fx.ptr_store(
                                        fx.Int32(lane + WAVE_SIZE * i),
                                        rsl.cand_e.ptr + (rs_c + pos),
                                    )
                                    fx.ptr_store(
                                        lsigs[i], rsl.cand_s.ptr + (rs_c + pos)
                                    )
                                cbefore = cbefore + popcnt32(cb)
                            rocdl.s_wait_dscnt(0)
                            for half_c in range_constexpr(2):
                                idx_c = half_c * 32 + lane
                                if idx_c < n_c:
                                    mk = fx.Uint32(
                                        fx.ptr_load(rsl.cand_k.ptr + (rs_c + idx_c))
                                    )
                                    me = fx.ptr_load(rsl.cand_e.ptr + (rs_c + idx_c))
                                    ms = fx.ptr_load(rsl.cand_s.ptr + (rs_c + idx_c))
                                    rk = fx.Int32(0)
                                    j_c = fx.Int32(0)
                                    while j_c < n_c:
                                        ok = fx.Uint32(
                                            fx.ptr_load(rsl.cand_k.ptr + (rs_c + j_c))
                                        )
                                        oe = fx.ptr_load(rsl.cand_e.ptr + (rs_c + j_c))
                                        bef = (ok > mk) | ((ok == mk) & (oe < me))
                                        rk = rk + bef.select(fx.Int32(1), fx.Int32(0))
                                        j_c = j_c + 1
                                    if rk < TOPK:
                                        fx.ptr_store(ms, rsl.top_s.ptr + (rs_t + rk))
                                        bo.buffer_store(
                                            me,
                                            r_rid_g,
                                            rt_tok * TOPK + rk,
                                            cache_modifier=CPOL_DEV,
                                        )
                            rocdl.s_wait_dscnt(0)
                            tot_s = fx.Float32(0.0)
                            for j in range_constexpr(TOPK):
                                tot_s = tot_s + fx.ptr_load(rsl.top_s.ptr + (rs_t + j))
                            inv_s = routed_scale / tot_s
                            if lane < TOPK:
                                wt_v = (
                                    fx.ptr_load(rsl.top_s.ptr + (rs_t + lane)) * inv_s
                                )
                                bo.buffer_store(
                                    wt_v,
                                    r_rwt_g,
                                    rt_tok * TOPK + lane,
                                    cache_modifier=CPOL_DEV,
                                )
                        else:
                            th = fx.Uint32(0)
                            for bit in range_constexpr(31, -1, -1):
                                cand = th | fx.Uint32(1 << bit)
                                cnt_ge = fx.Int32(0)
                                for i in range_constexpr(per):
                                    cnt_ge = cnt_ge + popcnt32(
                                        ballot32(lkeys[i] >= cand)
                                    )
                                th = (cnt_ge >= TOPK).select(cand, th)
                            n_gt = fx.Int32(0)
                            for i in range_constexpr(per):
                                n_gt = n_gt + popcnt32(ballot32(lkeys[i] > th))
                            need = fx.Int32(TOPK) - n_gt
                            eq_bef = fx.Int32(0)
                            sel_bef = fx.Int32(0)
                            for i in range_constexpr(per):
                                eqb = ballot32(lkeys[i] == th)
                                eq_rk = eq_bef + lanes_below32(eqb, lane)
                                sel = (lkeys[i] > th) | (
                                    (lkeys[i] == th) & (eq_rk < need)
                                )
                                selb = ballot32(sel)
                                pos = sel_bef + lanes_below32(selb, lane)
                                if sel:
                                    fx.ptr_store(
                                        fx.Int32(lkeys[i]),
                                        rsl.cand_k.ptr + (rs_c + pos),
                                    )
                                    fx.ptr_store(
                                        fx.Int32(lane + WAVE_SIZE * i),
                                        rsl.cand_e.ptr + (rs_c + pos),
                                    )
                                    fx.ptr_store(
                                        lsigs[i], rsl.cand_s.ptr + (rs_c + pos)
                                    )
                                eq_bef = eq_bef + popcnt32(eqb)
                                sel_bef = sel_bef + popcnt32(selb)
                            rocdl.s_wait_dscnt(0)
                            if lane < TOPK:
                                mk = fx.Uint32(
                                    fx.ptr_load(rsl.cand_k.ptr + (rs_c + lane))
                                )
                                me = fx.ptr_load(rsl.cand_e.ptr + (rs_c + lane))
                                ms = fx.ptr_load(rsl.cand_s.ptr + (rs_c + lane))
                                rk = fx.Int32(0)
                                for j in range_constexpr(TOPK):
                                    ok = fx.Uint32(
                                        fx.ptr_load(rsl.cand_k.ptr + (rs_c + j))
                                    )
                                    oe = fx.ptr_load(rsl.cand_e.ptr + (rs_c + j))
                                    bef = (ok > mk) | ((ok == mk) & (oe < me))
                                    rk = rk + bef.select(fx.Int32(1), fx.Int32(0))
                                fx.ptr_store(ms, rsl.top_s.ptr + (rs_t + rk))
                                bo.buffer_store(
                                    me,
                                    r_rid_g,
                                    rt_tok * TOPK + rk,
                                    cache_modifier=CPOL_DEV,
                                )
                            rocdl.s_wait_dscnt(0)
                            tot_s = fx.Float32(0.0)
                            for j in range_constexpr(TOPK):
                                tot_s = tot_s + fx.ptr_load(rsl.top_s.ptr + (rs_t + j))
                            inv_s = routed_scale / tot_s
                            if lane < TOPK:
                                wt_v = (
                                    fx.ptr_load(rsl.top_s.ptr + (rs_t + lane)) * inv_s
                                )
                                bo.buffer_store(
                                    wt_v,
                                    r_rwt_g,
                                    rt_tok * TOPK + lane,
                                    cache_modifier=CPOL_DEV,
                                )
                        rocdl.s_wait_storecnt(0)
                        if lane == 0:
                            mb_put_i32(p_route_rdy, rt_tok, fx.Int32(1), gen)
            lds_barrier()

        # =====================================================================
        # STAGE 1: BALANCED 256-CTA FRONT (SHARDED TP4 = 60.1 MB/GPU OR FULL = 108.3 MB!)
        # =====================================================================
        if const_expr(key.shard_front):
            # TP4 N-Sharded Front (60.1 MB/GPU HBM read -> 1.80x less front traffic!):
            #   CTAs   0..13  (14): 2-way split-K Router (rank's 224 experts) -> push rlog_ag[par]
            #   CTAs  14..69  (56): 2-way split-K Latent Down (rank's 896 cols) -> MX quant + push lat_ag[par]
            #   CTAs  70..165 (96): 1-way Shared GateUp (all 96 local tiles) -> SiTU -> p_sh_act
            #   CTAs 166..205 (40): Dedicated Routing (poll rlog_ag[par] from 4 ranks -> top-16)
            #   CTAs 206..247 (42): Remote Quantized Latent Gather (84 remote blocks -> p_lat_q/s)
            if bid < 14:
                q_half = bid // 7
                r_tile = bid % 7
                w_r_ptr = w_front_ptr + fx.Int64(
                    (fx.Int32(2 * SH_I) + rank * (NE // TP4) + r_tile * 32)
                ) * fx.Int64(H * 2)
                _bf16_tdm_gemm_deep(
                    x_eff_ptr,
                    w_r_ptr,
                    m_rt,
                    q_half * (H // 2),
                    (H // 2) // front_bk,
                    front_bk,
                    H,
                    H,
                    m_max,
                    32,
                    front_nb,
                    front_pro,
                    fl_ab.a.ptr,
                    fl_ab.b.ptr,
                    fl_red.ptr,
                    wave,
                    lane,
                    half_a=short_decode,
                    cpol_a=cpol_a_front,
                    red_mode=red_layout,
                    cpol_b=CPOL_NT,
                    wait_a_fn=wait_a_front,
                )
                r_rlp = rsrc(p_rlogp)
                if q_half == 1:
                    n_out = m_max * 32
                    for it in range_constexpr((n_out + THREADS - 1) // THREADS):
                        idx = tid + it * THREADS
                        if idx < n_out:
                            t_idx = idx // 32
                            c_idx = idx % 32
                            if t_idx < m_rt:
                                sv = fx.Float32(0.0)
                                for wk_i in range_constexpr(WAVES // 2):
                                    sv = sv + fx.ptr_load(
                                        fl_red.ptr
                                        + _red_addr(
                                            wk_i * m_max + t_idx,
                                            32,
                                            c_idx,
                                            0,
                                            red_layout,
                                        )
                                    )
                                bo.buffer_store(
                                    sv,
                                    r_rlp,
                                    t_idx * (NE // TP4) + r_tile * 32 + c_idx,
                                    cache_modifier=CPOL_DEV,
                                )
                    full_barrier()
                    if tid == 0:
                        mb_put_i32(p_rlogp_rdy, r_tile, fx.Int32(1), gen)
                else:
                    if tid == 0:
                        mb_poll_one(p_rlogp_rdy, r_tile, gen, health_ptr, 12)
                    lds_barrier()
                    n_v4 = m_max * 8  # 32 fp32 = 8 Vec<i32, 4> per token
                    for it in range_constexpr((n_v4 + THREADS - 1) // THREADS):
                        idx = tid + it * THREADS
                        if idx < n_v4:
                            t_idx = idx // 8
                            v4_i = idx % 8
                            if t_idx < m_rt:
                                c0 = v4_i * 4
                                h1_4 = Vec(
                                    bo.buffer_load(
                                        r_rlp,
                                        t_idx * (NE // TP4) + r_tile * 32 + c0,
                                        vec_width=4,
                                        dtype=T.f32,
                                        cache_modifier=CPOL_DEV,
                                    )
                                )
                                ws = []
                                for j in range_constexpr(4):
                                    sv = h1_4[j]
                                    for wk_i in range_constexpr(WAVES // 2):
                                        sv = sv + fx.ptr_load(
                                            fl_red.ptr
                                            + _red_addr(
                                                wk_i * m_max + t_idx,
                                                32,
                                                c0,
                                                j,
                                                red_layout,
                                            )
                                        )
                                    ws.append(sent_canon_f32_i32(sv))
                                out_v4 = Vec.from_elements(ws, fx.Int32)
                                dst_dw = (
                                    (rank * 64 + t_idx) * (NE // TP4) + r_tile * 32 + c0
                                )
                                for p_i in range_constexpr(TP4):
                                    bo.buffer_store(
                                        out_v4,
                                        rsrc(rlog_ag_peers[p_i]),
                                        dst_dw,
                                        cache_modifier=CPOL_SYS,
                                    )
            elif bid < 70:
                loc = bid - 14
                q_half = loc // 28
                l_tile = loc % 28
                g_blk = rank * 28 + l_tile
                w_l_ptr = w_front_ptr + fx.Int64(
                    fx.Int32(2 * SH_I + NE) + g_blk * 32
                ) * fx.Int64(H * 2)
                _bf16_tdm_gemm_deep(
                    x_eff_ptr,
                    w_l_ptr,
                    m_rt,
                    q_half * (H // 2),
                    (H // 2) // front_bk,
                    front_bk,
                    H,
                    H,
                    m_max,
                    32,
                    front_nb,
                    front_pro,
                    fl_ab.a.ptr,
                    fl_ab.b.ptr,
                    fl_red.ptr,
                    wave,
                    lane,
                    half_a=short_decode,
                    cpol_a=cpol_a_front,
                    red_mode=red_layout,
                    cpol_b=CPOL_NT,
                    wait_a_fn=wait_a_front,
                )
                r_lp = rsrc(p_latp)
                if q_half == 1:
                    n_out = m_max * 32
                    for it in range_constexpr((n_out + THREADS - 1) // THREADS):
                        idx = tid + it * THREADS
                        if idx < n_out:
                            t_idx = idx // 32
                            c_idx = idx % 32
                            if t_idx < m_rt:
                                sv = fx.Float32(0.0)
                                for wk_i in range_constexpr(WAVES // 2):
                                    sv = sv + fx.ptr_load(
                                        fl_red.ptr
                                        + _red_addr(
                                            wk_i * m_max + t_idx,
                                            32,
                                            c_idx,
                                            0,
                                            red_layout,
                                        )
                                    )
                                bo.buffer_store(
                                    sv,
                                    r_lp,
                                    t_idx * (LAT // TP4) + l_tile * 32 + c_idx,
                                    cache_modifier=CPOL_DEV,
                                )
                    full_barrier()
                    if tid == 0:
                        mb_put_i32(p_latp_rdy, l_tile, fx.Int32(1), gen)
                else:
                    if tid == 0:
                        mb_poll_one(p_latp_rdy, l_tile, gen, health_ptr, 13)
                    lds_barrier()
                    r_lq = rsrc(p_lat_q)
                    for it in range_constexpr((m_max + WAVES - 1) // WAVES):
                        t_idx = wave + it * WAVES
                        if t_idx < m_rt:
                            v_sum = fx.Float32(
                                bo.buffer_load(
                                    r_lp,
                                    t_idx * (LAT // TP4) + l_tile * 32 + lane,
                                    vec_width=1,
                                    dtype=T.f32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )
                            for wk_i in range_constexpr(WAVES // 2):
                                v_sum = v_sum + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, lane, 0, red_layout
                                    )
                                )
                            hf = bf16_round(v_sum)
                            amax = wave32_max_f32(abs(hf))
                            if const_expr(is_fp4):
                                e8 = fx.Int32(
                                    emit_mx_e8m0_scale(
                                        amax,
                                        mode=MxScaleRoundModeInt.RoundUp,
                                        dtype=MxDtypeInt.FP4_E2M1,
                                    )
                                )
                                e8 = fx.min(e8, fx.Int32(254))
                                scale_f32 = (e8 << 23).bitcast(fx.Float32)
                            else:
                                ai = (
                                    amax.bitcast(fx.Int32) + fx.Int32(0x200000)
                                ) & _i32(0xFF800000)
                                exp_b = (
                                    fx.Int32(fx.Uint32(ai) >> 23) & 0xFF
                                ) - fx.Int32(8)
                                e8 = fx.min(fx.max(exp_b, fx.Int32(0)), fx.Int32(254))
                                scale_f32 = (e8 << 23).bitcast(fx.Float32)
                            fx.ptr_store(hf, fl_red.ptr + (t_idx * 32 + lane))
                            rocdl.s_wait_dscnt(0)
                            if lane < 4:
                                vals8 = Vec.from_elements(
                                    [
                                        fx.ptr_load(
                                            fl_red.ptr + (t_idx * 32 + lane * 8 + j)
                                        )
                                        for j in range(8)
                                    ],
                                    fx.Float32,
                                )
                                if const_expr(is_fp4):
                                    pk = fx.Int32(
                                        emit_cvt_scalef32_pk8_fp4_f32(
                                            vals8.ir_value(),
                                            scale_f32.ir_value(),
                                            i32_ty=T.i32,
                                            rocdl=rocdl,
                                        )
                                    )
                                    lq_dw = t_idx * (LAT // 8) + g_blk * 4 + lane
                                    bo.buffer_store(
                                        pk, r_lq, lq_dw, cache_modifier=CPOL_DEV
                                    )
                                    for p_i in range_constexpr(TP4):
                                        if fx.Int32(p_i) != rank:
                                            bo.buffer_store(
                                                pk,
                                                rsrc(lat_ag_q_peers[p_i]),
                                                lq_dw,
                                                cache_modifier=CPOL_SYS,
                                            )
                                else:
                                    pk2 = Vec(
                                        emit_cvt_scalef32_pk8_fp8_f32(
                                            vals8.ir_value(),
                                            scale_f32.ir_value(),
                                            v2i32_ty=T.vec(2, T.i32),
                                            rocdl=rocdl,
                                        )
                                    )
                                    lq_dw = t_idx * (LAT // 4) + g_blk * 8 + lane * 2
                                    bo.buffer_store(
                                        pk2, r_lq, lq_dw, cache_modifier=CPOL_DEV
                                    )
                                    for p_i in range_constexpr(TP4):
                                        if fx.Int32(p_i) != rank:
                                            bo.buffer_store(
                                                pk2,
                                                rsrc(lat_ag_q_peers[p_i]),
                                                lq_dw,
                                                cache_modifier=CPOL_SYS,
                                            )
                            if lane == 0:
                                _store_u8_dev(
                                    p_lat_s + fx.Int64(t_idx * (LAT // 32) + g_blk), e8
                                )
                                ls_dw = t_idx * (LAT // 32) + g_blk
                                for p_i in range_constexpr(TP4):
                                    if fx.Int32(p_i) != rank:
                                        bo.buffer_store(
                                            e8,
                                            rsrc(lat_ag_s_peers[p_i]),
                                            ls_dw,
                                            cache_modifier=CPOL_SYS,
                                        )
                    full_barrier()
                    if tid == 0:
                        for p_i in range_constexpr(TP4):
                            if fx.Int32(p_i) != rank:
                                bo.buffer_store(
                                    fx.Int32(1),
                                    rsrc(lat_ag_flag_peers[p_i]),
                                    rank * 28 + l_tile,
                                    cache_modifier=CPOL_SYS,
                                )
                        mb_put_i32(p_lat_rdy, g_blk, fx.Int32(1), gen)
            elif bid < 166:
                sgu_tile = bid - 70
                w_sgu_ptr = w_front_ptr + fx.Int64(sgu_tile * 32 * H * 2)
                _bf16_tdm_gemm_deep(
                    x_eff_ptr,
                    w_sgu_ptr,
                    m_rt,
                    0,
                    H // front_bk,
                    front_bk,
                    H,
                    H,
                    m_max,
                    32,
                    front_nb,
                    front_pro,
                    fl_ab.a.ptr,
                    fl_ab.b.ptr,
                    fl_red.ptr,
                    wave,
                    lane,
                    half_a=short_decode,
                    cpol_a=cpol_a_front,
                    red_mode=red_layout,
                    cpol_b=CPOL_NT,
                    wait_a_fn=wait_a_front,
                )
                r_sh = rsrc(p_sh_act)
                n_pairs = m_max * 8
                for it in range_constexpr((n_pairs + THREADS - 1) // THREADS):
                    idx = tid + it * THREADS
                    if idx < n_pairs:
                        t_idx = idx // 8
                        rp = idx % 8
                        if t_idx < m_rt:
                            c0 = 2 * rp
                            c1 = 2 * rp + 1
                            g0 = fx.Float32(0.0)
                            u0 = fx.Float32(0.0)
                            g1 = fx.Float32(0.0)
                            u1 = fx.Float32(0.0)
                            for wk_i in range_constexpr(WAVES // 2):
                                g0 = g0 + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, c0, 0, red_layout
                                    )
                                )
                                u0 = u0 + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, 16 + c0, 0, red_layout
                                    )
                                )
                                g1 = g1 + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, c0, 1, red_layout
                                    )
                                )
                                u1 = u1 + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, 16 + c0, 1, red_layout
                                    )
                                )
                            y0 = situ_f32(bf16_round(g0), bf16_round(u0))
                            y1 = situ_f32(bf16_round(g1), bf16_round(u1))
                            bo.buffer_store(
                                bf16_pair_i32(y0, y1),
                                r_sh,
                                (t_idx * SH_I + sgu_tile * 16 + c0) // 2,
                                cache_modifier=CPOL_DEV,
                            )
                full_barrier()
                if tid == 0:
                    mb_put_i32(p_sh_rdy, sgu_tile, fx.Int32(1), gen)
            elif bid < 206:
                r_cta = bid - 166
                r_bias = rsrc(b_gate_ptr)
                if const_expr(route_slots == 1):
                    t_tok = r_cta
                    if t_tok < m_rt:
                        if tid < (NE // 4):
                            src_r = tid // 56
                            loc_v4 = tid % 56
                            e4 = tid * 4
                            lg4 = poll_sent_f32_v4(
                                rlog_ag_own,
                                (src_r * 64 + t_tok) * (NE // TP4) + loc_v4 * 4,
                                health_ptr,
                                err_bases,
                                own_err,
                                21,
                            )
                            bs_4 = Vec(
                                bo.buffer_load(r_bias, e4, vec_width=4, dtype=T.f32)
                            )
                            k_list = []
                            s_list = []
                            for qi in range_constexpr(4):
                                sg = hw_rcp(
                                    fx.Float32(1.0)
                                    + hw_exp2(lg4[qi] * fx.Float32(-LOG2E))
                                )
                                sc = sg + bs_4[qi]
                                sc_clean = (sc == sc).select(sc, fx.Float32(-3.0e38))
                                sg_clean = (sg == sg).select(sg, fx.Float32(0.0))
                                kb = sc_clean.bitcast(fx.Int32)
                                okey = (kb < fx.Int32(0)).select(
                                    ~kb, kb ^ _i32(0x80000000)
                                )
                                k_list.append(okey)
                                s_list.append(sg_clean)
                            fx.ptr_store(
                                Vec.from_elements(k_list, fx.Int32), rsl.keys.ptr + e4
                            )
                            fx.ptr_store(
                                Vec.from_elements(s_list, fx.Float32), rsl.sigs.ptr + e4
                            )
                else:
                    r_slot_ld = tid // 256
                    t_ld = r_cta + r_slot_ld * 40
                    loc_t = tid % 256
                    if (t_ld < m_rt) & (loc_t < (NE // 4)):
                        src_r = loc_t // 56
                        loc_v4 = loc_t % 56
                        e4 = loc_t * 4
                        lg4 = poll_sent_f32_v4(
                            rlog_ag_own,
                            (src_r * 64 + t_ld) * (NE // TP4) + loc_v4 * 4,
                            health_ptr,
                            err_bases,
                            own_err,
                            21,
                        )
                        bs_4 = Vec(bo.buffer_load(r_bias, e4, vec_width=4, dtype=T.f32))
                        k_list = []
                        s_list = []
                        for qi in range_constexpr(4):
                            sg = hw_rcp(
                                fx.Float32(1.0) + hw_exp2(lg4[qi] * fx.Float32(-LOG2E))
                            )
                            sc = sg + bs_4[qi]
                            sc_clean = (sc == sc).select(sc, fx.Float32(-3.0e38))
                            sg_clean = (sg == sg).select(sg, fx.Float32(0.0))
                            kb = sc_clean.bitcast(fx.Int32)
                            okey = (kb < fx.Int32(0)).select(~kb, kb ^ _i32(0x80000000))
                            k_list.append(okey)
                            s_list.append(sg_clean)
                        fx.ptr_store(
                            Vec.from_elements(k_list, fx.Int32),
                            rsl.keys.ptr + (r_slot_ld * NE + e4),
                        )
                        fx.ptr_store(
                            Vec.from_elements(s_list, fx.Float32),
                            rsl.sigs.ptr + (r_slot_ld * NE + e4),
                        )
                lds_barrier()
                _wave_topk_route(r_cta)
            elif bid < 248:
                g_cta = bid - 206
                r_lq_dst = rsrc(p_lat_q)
                r_lq_src = rsrc(lat_ag_q_own)
                r_ls_src = rsrc(lat_ag_s_own)
                r_lf_own = rsrc(lat_ag_flag_own)
                v4_per_blk = (
                    1 if is_fp4 else 2
                )  # 4 i32 (16B) for fp4, 8 i32 (32B) for fp8
                for pair_i in range_constexpr(2):
                    idx_rem = g_cta * 2 + pair_i
                    rr = idx_rem // 28
                    l_blk = idx_rem % 28
                    src_r = (rank + 1 + rr) % TP4
                    g_blk = src_r * 28 + l_blk
                    f_idx = src_r * 28 + l_blk
                    if tid == 0:
                        poll_sent_flag_i32(
                            lat_ag_flag_own, f_idx, health_ptr, err_bases, own_err, 22
                        )
                    lds_barrier()
                    n_cp = m_max * v4_per_blk
                    if tid < n_cp:
                        t_idx = tid // v4_per_blk
                        sub_v4 = tid % v4_per_blk
                        if t_idx < m_rt:
                            if const_expr(is_fp4):
                                off_dw = t_idx * (LAT // 8) + g_blk * 4
                            else:
                                off_dw = t_idx * (LAT // 4) + g_blk * 8 + sub_v4 * 4
                            v4_q = Vec(
                                bo.buffer_load(
                                    r_lq_src,
                                    off_dw,
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_SYS,
                                )
                            )
                            bo.buffer_store(
                                v4_q, r_lq_dst, off_dw, cache_modifier=CPOL_DEV
                            )
                    if (tid >= 256) & (tid < 256 + m_rt):
                        t_s = tid - 256
                        sc_v = fx.Int32(
                            bo.buffer_load(
                                r_ls_src,
                                t_s * (LAT // 32) + g_blk,
                                vec_width=1,
                                dtype=T.i32,
                                cache_modifier=CPOL_SYS,
                            )
                        )
                        _store_u8_dev(
                            p_lat_s + fx.Int64(t_s * (LAT // 32) + g_blk), sc_v
                        )
                    full_barrier()
                    if tid == 0:
                        # Consume-then-rearm flag AFTER payload copy completed!
                        bo.buffer_store(
                            fx.Int32(-1), r_lf_own, f_idx, cache_modifier=CPOL_SYS
                        )
                        mb_put_i32(p_lat_rdy, g_blk, fx.Int32(1), gen)
                    lds_barrier()
        else:
            front_bid = bid
            if const_expr(short_decode and key.k2_entry):
                # Reassign short-batch front tiles to CTAs with no PHASE 0 work.
                if const_expr(half_on & 2):
                    front_bid = uniform(half_front_bid(bid))
                else:
                    front_bid = uniform(
                        (bid >= 232).select(
                            bid - 224, ((bid >= 8) & (bid < 32)).select(bid + 224, bid)
                        )
                    )
            if front_bid < 56:
                q_half = front_bid // 28
                r_tile = front_bid % 28
                w_r_ptr = w_front_ptr + fx.Int64((2 * SH_I + r_tile * 32) * H * 2)
                r_rlp = rsrc(p_rlogp)
                n_out = m_max * 32
                if const_expr(RW_LAG and short_decode and key.k2_entry):
                    if pbid < 232:
                        _nap(RW_LAG)
                if const_expr(route_fast & 2):
                    bias_pre = [
                        fx.Float32(
                            bo.buffer_load(
                                rsrc(b_gate_ptr),
                                fx.min(tid, fx.Int32(NE // 2 - 1)) + qi * 448,
                                vec_width=1,
                                dtype=T.f32,
                            )
                        )
                        for qi in range_constexpr(2)
                    ]
                _bf16_tdm_gemm_deep(
                    x_eff_ptr,
                    w_r_ptr,
                    m_rt,
                    q_half * (H // 2),
                    (H // 2) // front_bk,
                    front_bk,
                    H,
                    H,
                    m_max,
                    32,
                    front_nb,
                    front_pro,
                    fl_ab.a.ptr,
                    fl_ab.b.ptr,
                    fl_red.ptr,
                    wave,
                    lane,
                    half_a=short_decode,
                    cpol_a=cpol_a_front,
                    red_mode=red_layout,
                    cpol_b=CPOL_NT,
                    wait_a_fn=wait_a_front,
                    win=FR_WIN if short_decode else 0,
                    hold=0 if xs_on & 1 else front_hold_r,
                    direct_a_fn=_x_direct if xs_on & 1 else None,
                    pre=efs,
                    stamp=stamp,
                    wait_row_fn=wait_row_front,
                )
                for it in range_constexpr((n_out + THREADS - 1) // THREADS):
                    idx = tid + it * THREADS
                    if idx < n_out:
                        t_idx = idx // 32
                        c_idx = idx % 32
                        if t_idx < m_rt:
                            s_val = fx.Float32(0.0)
                            for wk_i in range_constexpr(WAVES // 2):
                                s_val = s_val + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, c_idx, 0, red_layout
                                    )
                                )
                            if const_expr(m_max <= 48 and fast_route):
                                off_pair = (
                                    (q_half * 48 + t_idx) * NE + r_tile * 32 + c_idx
                                )
                                mb_put_i32(
                                    p_rlogp_pair, off_pair, s_val.bitcast(fx.Int32), gen
                                )
                            else:
                                bo.buffer_store(
                                    s_val,
                                    r_rlp,
                                    (q_half * 64 + t_idx) * NE + r_tile * 32 + c_idx,
                                    cache_modifier=CPOL_DEV,
                                )
                stamp(38)
                if const_expr(route_fast & 1):
                    # Every partial carries its own tag, so no store is waited for.
                    lds_barrier()
                else:
                    full_barrier()
                stamp(47)
                if const_expr(m_max > 48 or not fast_route):
                    if tid == 0:
                        mb_put_i32(p_rlogp_rdy, front_bid, fx.Int32(1), gen)

                if front_bid >= 40:
                    loc = front_bid - 40
                    sq_half = loc // 8
                    s_off = loc % 8
                    sgu_tile = 88 + s_off
                    w_sgu_ptr = w_front_ptr + fx.Int64(sgu_tile * 32 * H * 2)
                    _bf16_tdm_gemm_deep(
                        x_eff_ptr,
                        w_sgu_ptr,
                        m_rt,
                        sq_half * (H // 2),
                        (H // 2) // front_bk,
                        front_bk,
                        H,
                        H,
                        m_max,
                        32,
                        front_nb,
                        front_pro,
                        fl_ab.a.ptr,
                        fl_ab.b.ptr,
                        fl_red.ptr,
                        wave,
                        lane,
                        half_a=short_decode,
                        cpol_a=cpol_a_front,
                        red_mode=red_layout,
                        cpol_b=CPOL_NT,
                        wait_a_fn=_wait_k2_x_late if xs_on & 5 == 1 else None,
                        direct_a_fn=_x_direct_late if xs_on & 4 else None,
                    )
                    r_sgup = rsrc(p_sgup)
                    if sq_half == 1:
                        n_out = m_max * 32
                        for it in range_constexpr((n_out + THREADS - 1) // THREADS):
                            idx = tid + it * THREADS
                            if idx < n_out:
                                t_idx = idx // 32
                                c_idx = idx % 32
                                if t_idx < m_rt:
                                    sv = fx.Float32(0.0)
                                    for wk_i in range_constexpr(WAVES // 2):
                                        sv = sv + fx.ptr_load(
                                            fl_red.ptr
                                            + _red_addr(
                                                wk_i * m_max + t_idx,
                                                32,
                                                c_idx,
                                                0,
                                                red_layout,
                                            )
                                        )
                                    bo.buffer_store(
                                        sv,
                                        r_sgup,
                                        (s_off * 64 + t_idx) * 32 + c_idx,
                                        cache_modifier=CPOL_DEV,
                                    )
                        full_barrier()
                        if tid == 0:
                            mb_put_i32(p_sgup_rdy, s_off, fx.Int32(1), gen)
                    else:
                        if tid == 0:
                            mb_poll_one(p_sgup_rdy, s_off, gen, health_ptr, 10)
                        lds_barrier()
                        r_sh = rsrc(p_sh_act)
                        n_pairs = m_max * 8
                        for it in range_constexpr((n_pairs + THREADS - 1) // THREADS):
                            idx = tid + it * THREADS
                            if idx < n_pairs:
                                t_idx = idx // 8
                                rp = idx % 8
                                if t_idx < m_rt:
                                    c0 = 2 * rp
                                    c1 = 2 * rp + 1
                                    p_base = (s_off * 64 + t_idx) * 32
                                    g01 = Vec(
                                        bo.buffer_load(
                                            r_sgup,
                                            p_base + c0,
                                            vec_width=2,
                                            dtype=T.f32,
                                            cache_modifier=CPOL_DEV,
                                        )
                                    )
                                    u01 = Vec(
                                        bo.buffer_load(
                                            r_sgup,
                                            p_base + 16 + c0,
                                            vec_width=2,
                                            dtype=T.f32,
                                            cache_modifier=CPOL_DEV,
                                        )
                                    )
                                    g0 = g01[0]
                                    g1 = g01[1]
                                    u0 = u01[0]
                                    u1 = u01[1]
                                    for wk_i in range_constexpr(WAVES // 2):
                                        g0 = g0 + fx.ptr_load(
                                            fl_red.ptr
                                            + _red_addr(
                                                wk_i * m_max + t_idx,
                                                32,
                                                c0,
                                                0,
                                                red_layout,
                                            )
                                        )
                                        u0 = u0 + fx.ptr_load(
                                            fl_red.ptr
                                            + _red_addr(
                                                wk_i * m_max + t_idx,
                                                32,
                                                16 + c0,
                                                0,
                                                red_layout,
                                            )
                                        )
                                        g1 = g1 + fx.ptr_load(
                                            fl_red.ptr
                                            + _red_addr(
                                                wk_i * m_max + t_idx,
                                                32,
                                                c0,
                                                1,
                                                red_layout,
                                            )
                                        )
                                        u1 = u1 + fx.ptr_load(
                                            fl_red.ptr
                                            + _red_addr(
                                                wk_i * m_max + t_idx,
                                                32,
                                                16 + c0,
                                                1,
                                                red_layout,
                                            )
                                        )
                                    y0 = situ_f32(bf16_round(g0), bf16_round(u0))
                                    y1 = situ_f32(bf16_round(g1), bf16_round(u1))
                                    bo.buffer_store(
                                        bf16_pair_i32(y0, y1),
                                        r_sh,
                                        (t_idx * SH_I + sgu_tile * 16 + c0) // 2,
                                        cache_modifier=CPOL_DEV,
                                    )
                        if const_expr(not sh_late):
                            full_barrier()
                            if tid == 0:
                                mb_put_i32(p_sh_rdy, sgu_tile, fx.Int32(1), gen)
                else:
                    if const_expr(m_max <= 32 and fast_route):
                        if front_bid < m_rt:
                            if tid < NE // 2:
                                e2 = tid
                                bs_4 = (
                                    bias_pre
                                    if route_fast & 2
                                    else [
                                        fx.Float32(
                                            bo.buffer_load(
                                                rsrc(b_gate_ptr),
                                                e2 + qi * 448,
                                                vec_width=1,
                                                dtype=T.f32,
                                            )
                                        )
                                        for qi in range_constexpr(2)
                                    ]
                                )
                                partials = poll_router_pairs(
                                    p_rlogp_pair, front_bid * NE + e2, gen, health_ptr
                                )
                                k_list = []
                                s_list = []
                                for qi in range_constexpr(2):
                                    lg = partials[qi] + partials[qi + 2]
                                    sg = hw_rcp(
                                        fx.Float32(1.0)
                                        + hw_exp2(lg * fx.Float32(-LOG2E))
                                    )
                                    sc = sg + bs_4[qi]
                                    sc_clean = (sc == sc).select(
                                        sc, fx.Float32(-3.0e38)
                                    )
                                    sg_clean = (sg == sg).select(sg, fx.Float32(0.0))
                                    kb = sc_clean.bitcast(fx.Int32)
                                    okey = (kb < fx.Int32(0)).select(
                                        ~kb, kb ^ _i32(0x80000000)
                                    )
                                    k_list.append(okey)
                                    s_list.append(sg_clean)
                                for qi in range_constexpr(2):
                                    fx.ptr_store(
                                        k_list[qi], rsl.keys.ptr + (e2 + qi * 448)
                                    )
                                    fx.ptr_store(
                                        s_list[qi], rsl.sigs.ptr + (e2 + qi * 448)
                                    )
                    elif const_expr(m_max == 48 and not is_fp4):
                        for slot_lg in range_constexpr(route_slots):
                            tok_lg = front_bid + slot_lg * 40
                            if tok_lg < m_rt:
                                if tid < NE // 2:
                                    e2 = tid
                                    bs_4 = [
                                        fx.Float32(
                                            bo.buffer_load(
                                                rsrc(b_gate_ptr),
                                                e2 + qi * 448,
                                                vec_width=1,
                                                dtype=T.f32,
                                            )
                                        )
                                        for qi in range_constexpr(2)
                                    ]
                                    partials = poll_router_pairs(
                                        p_rlogp_pair, tok_lg * NE + e2, gen, health_ptr
                                    )
                                    k_list = []
                                    s_list = []
                                    for qi in range_constexpr(2):
                                        lg = partials[qi] + partials[qi + 2]
                                        sg = hw_rcp(
                                            fx.Float32(1.0)
                                            + hw_exp2(lg * fx.Float32(-LOG2E))
                                        )
                                        sc = sg + bs_4[qi]
                                        sc_clean = (sc == sc).select(
                                            sc, fx.Float32(-3.0e38)
                                        )
                                        sg_clean = (sg == sg).select(
                                            sg, fx.Float32(0.0)
                                        )
                                        kb = sc_clean.bitcast(fx.Int32)
                                        okey = (kb < fx.Int32(0)).select(
                                            ~kb, kb ^ _i32(0x80000000)
                                        )
                                        k_list.append(okey)
                                        s_list.append(sg_clean)
                                    for qi in range_constexpr(2):
                                        fx.ptr_store(
                                            k_list[qi],
                                            rsl.keys.ptr
                                            + (slot_lg * NE + e2 + qi * 448),
                                        )
                                        fx.ptr_store(
                                            s_list[qi],
                                            rsl.sigs.ptr
                                            + (slot_lg * NE + e2 + qi * 448),
                                        )
                    else:
                        if tid < 56:
                            mb_poll_one(p_rlogp_rdy, tid, gen, health_ptr, 1)
                        lds_barrier()
                        r_bias = rsrc(b_gate_ptr)
                        if const_expr(route_slots == 1):
                            t_tok = front_bid
                            if t_tok < m_rt:
                                if tid < (NE // 4):
                                    e4 = tid * 4
                                    p0_4 = Vec(
                                        bo.buffer_load(
                                            r_rlp,
                                            t_tok * NE + e4,
                                            vec_width=4,
                                            dtype=T.f32,
                                            cache_modifier=CPOL_DEV,
                                        )
                                    )
                                    p1_4 = Vec(
                                        bo.buffer_load(
                                            r_rlp,
                                            (64 + t_tok) * NE + e4,
                                            vec_width=4,
                                            dtype=T.f32,
                                            cache_modifier=CPOL_DEV,
                                        )
                                    )
                                    bs_4 = Vec(
                                        bo.buffer_load(
                                            r_bias, e4, vec_width=4, dtype=T.f32
                                        )
                                    )
                                    k_list = []
                                    s_list = []
                                    for qi in range_constexpr(4):
                                        lg = p0_4[qi] + p1_4[qi]
                                        sg = hw_rcp(
                                            fx.Float32(1.0)
                                            + hw_exp2(lg * fx.Float32(-LOG2E))
                                        )
                                        sc = sg + bs_4[qi]
                                        sc_clean = (sc == sc).select(
                                            sc, fx.Float32(-3.0e38)
                                        )
                                        sg_clean = (sg == sg).select(
                                            sg, fx.Float32(0.0)
                                        )
                                        kb = sc_clean.bitcast(fx.Int32)
                                        okey = (kb < fx.Int32(0)).select(
                                            ~kb, kb ^ _i32(0x80000000)
                                        )
                                        k_list.append(okey)
                                        s_list.append(sg_clean)
                                    fx.ptr_store(
                                        Vec.from_elements(k_list, fx.Int32),
                                        rsl.keys.ptr + e4,
                                    )
                                    fx.ptr_store(
                                        Vec.from_elements(s_list, fx.Float32),
                                        rsl.sigs.ptr + e4,
                                    )
                        else:
                            r_slot_ld = tid // 256  # 0 or 1
                            t_ld = front_bid + r_slot_ld * 40
                            loc_t = tid % 256
                            if (t_ld < m_rt) & (loc_t < (NE // 4)):
                                e4 = loc_t * 4
                                p0_4 = Vec(
                                    bo.buffer_load(
                                        r_rlp,
                                        t_ld * NE + e4,
                                        vec_width=4,
                                        dtype=T.f32,
                                        cache_modifier=CPOL_DEV,
                                    )
                                )
                                p1_4 = Vec(
                                    bo.buffer_load(
                                        r_rlp,
                                        (64 + t_ld) * NE + e4,
                                        vec_width=4,
                                        dtype=T.f32,
                                        cache_modifier=CPOL_DEV,
                                    )
                                )
                                bs_4 = Vec(
                                    bo.buffer_load(r_bias, e4, vec_width=4, dtype=T.f32)
                                )
                                k_list = []
                                s_list = []
                                for qi in range_constexpr(4):
                                    lg = p0_4[qi] + p1_4[qi]
                                    sg = hw_rcp(
                                        fx.Float32(1.0)
                                        + hw_exp2(lg * fx.Float32(-LOG2E))
                                    )
                                    sc = sg + bs_4[qi]
                                    sc_clean = (sc == sc).select(
                                        sc, fx.Float32(-3.0e38)
                                    )
                                    sg_clean = (sg == sg).select(sg, fx.Float32(0.0))
                                    kb = sc_clean.bitcast(fx.Int32)
                                    okey = (kb < fx.Int32(0)).select(
                                        ~kb, kb ^ _i32(0x80000000)
                                    )
                                    k_list.append(okey)
                                    s_list.append(sg_clean)
                                fx.ptr_store(
                                    Vec.from_elements(k_list, fx.Int32),
                                    rsl.keys.ptr + (r_slot_ld * NE + e4),
                                )
                                fx.ptr_store(
                                    Vec.from_elements(s_list, fx.Float32),
                                    rsl.sigs.ptr + (r_slot_ld * NE + e4),
                                )
                    lds_barrier()
                    stamp(9)
                    if const_expr(RT_DELAY and short_decode):
                        _nap(RT_DELAY)
                    if const_expr(
                        TOPK_FAST
                        and (short_decode or (wd and WD_TOPK))
                        and key.k2_entry
                        and route_slots == 1
                        and m_max <= 32
                        and fast_route
                    ):
                        _topk_fast(front_bid)
                    else:
                        _wave_topk_route(front_bid)
                    if const_expr(xs_on & 7 == 1 or xc2):
                        # This row's partials came from all router tiles, so all of them are done with x.
                        if (front_bid < m_rt) & (tid < H // 16):
                            r_xc = rsrc(p_x_inv)
                            for h in range_constexpr(2):
                                bo.buffer_store(
                                    Vec.filled(4, 0, fx.Int32),
                                    r_xc,
                                    front_bid * (H // 2) + tid * 8 + 4 * h,
                                    cache_modifier=CPOL_DEV,
                                )
            elif front_bid < 168:
                blk = front_bid - 56
                if const_expr(LAT_LAG and short_decode and key.k2_entry):
                    _nap(LAT_LAG)
                w_l_ptr = w_front_ptr + fx.Int64((2 * SH_I + NE + blk * 32) * H * 2)
                _bf16_tdm_gemm_deep(
                    x_eff_ptr,
                    w_l_ptr,
                    m_rt,
                    0,
                    H // front_bk,
                    front_bk,
                    H,
                    H,
                    m_max,
                    32,
                    front_nb,
                    front_pro,
                    fl_ab.a.ptr,
                    fl_ab.b.ptr,
                    fl_red.ptr,
                    wave,
                    lane,
                    half_a=short_decode,
                    cpol_a=cpol_a_front,
                    red_mode=red_layout,
                    cpol_b=CPOL_NT,
                    wait_a_fn=wait_a_front,
                    hold=front_hold,
                    direct_a_fn=_x_direct_opt if xs_on & 2 else None,
                    pre=efs,
                    stamp=stamp,
                    wait_row_fn=wait_row_front,
                )
                r_lq = rsrc(p_lat_q)
                for it in range_constexpr((m_max + WAVES - 1) // WAVES):
                    t_idx = wave + it * WAVES
                    if t_idx < m_rt:
                        v_sum = fx.Float32(0.0)
                        for wk_i in range_constexpr(WAVES // 2):
                            v_sum = v_sum + fx.ptr_load(
                                fl_red.ptr
                                + _red_addr(
                                    wk_i * m_max + t_idx, 32, lane, 0, red_layout
                                )
                            )
                        stamp(40)
                        hf = bf16_round(v_sum)
                        amax = wave32_max_f32(abs(hf))
                        if const_expr(is_fp4):
                            e8 = fx.Int32(
                                emit_mx_e8m0_scale(
                                    amax,
                                    mode=MxScaleRoundModeInt.RoundUp,
                                    dtype=MxDtypeInt.FP4_E2M1,
                                )
                            )
                            e8 = fx.min(e8, fx.Int32(254))
                            scale_f32 = (e8 << 23).bitcast(fx.Float32)
                        else:
                            ai = (amax.bitcast(fx.Int32) + fx.Int32(0x200000)) & _i32(
                                0xFF800000
                            )
                            exp_b = (fx.Int32(fx.Uint32(ai) >> 23) & 0xFF) - fx.Int32(8)
                            e8 = fx.min(fx.max(exp_b, fx.Int32(0)), fx.Int32(254))
                            scale_f32 = (e8 << 23).bitcast(fx.Float32)
                        fx.ptr_store(hf, fl_red.ptr + (t_idx * 32 + lane))
                        rocdl.s_wait_dscnt(0)
                        if lane < 4:
                            vals8 = Vec.from_elements(
                                [
                                    fx.ptr_load(
                                        fl_red.ptr + (t_idx * 32 + lane * 8 + j)
                                    )
                                    for j in range(8)
                                ],
                                fx.Float32,
                            )
                            if const_expr(is_fp4):
                                pk = fx.Int32(
                                    emit_cvt_scalef32_pk8_fp4_f32(
                                        vals8.ir_value(),
                                        scale_f32.ir_value(),
                                        i32_ty=T.i32,
                                        rocdl=rocdl,
                                    )
                                )
                                bo.buffer_store(
                                    pk,
                                    r_lq,
                                    t_idx * (LAT // 8) + blk * 4 + lane,
                                    cache_modifier=CPOL_DEV,
                                )
                            else:
                                pk2 = Vec(
                                    emit_cvt_scalef32_pk8_fp8_f32(
                                        vals8.ir_value(),
                                        scale_f32.ir_value(),
                                        v2i32_ty=T.vec(2, T.i32),
                                        rocdl=rocdl,
                                    )
                                )
                                if const_expr(lat_tag):
                                    bo.buffer_store(
                                        Vec.from_elements(
                                            [pk2[0], gen, pk2[1], gen], fx.Int32
                                        ),
                                        rsrc(p_lat_pair),
                                        (blk * 72 + t_idx * 8 + lane * 2) * 2,
                                        cache_modifier=CPOL_DEV,
                                    )
                                elif const_expr(ls_on):
                                    inv2 = [
                                        fx.Int32(pk2[j]) ^ fx.Int32(-1)
                                        for j in range(2)
                                    ]
                                    bo.buffer_store(
                                        Vec.from_elements(
                                            [
                                                (w == 0).select(_i32(0x80808080), w)
                                                for w in inv2
                                            ],
                                            fx.Int32,
                                        ),
                                        rsrc(
                                            scratch_ptr + fx.Int64(lay["latq_inv"][0])
                                        ),
                                        t_idx * (LAT // 4) + blk * 8 + lane * 2,
                                        cache_modifier=CPOL_DEV,
                                    )
                                else:
                                    bo.buffer_store(
                                        pk2,
                                        r_lq,
                                        t_idx * (LAT // 4) + blk * 8 + lane * 2,
                                        cache_modifier=CPOL_DEV,
                                    )
                        if lane == 0:
                            if const_expr(lat_tag):
                                mb_put_i32(p_lat_pair, blk * 72 + 64 + t_idx, e8, gen)
                            elif const_expr(ls_on):
                                # an exponent is at most 254, so its complement is never zero
                                _store_u8_dev(
                                    scratch_ptr
                                    + fx.Int64(lay["lats_inv"][0])
                                    + fx.Int64(t_idx * (LAT // 32) + blk),
                                    e8 ^ fx.Int32(0xFF),
                                )
                            else:
                                _store_u8_dev(
                                    p_lat_s + fx.Int64(t_idx * (LAT // 32) + blk), e8
                                )
                stamp(41)
                if const_expr(not lat_tag and not ls_on):
                    full_barrier()
                    stamp(42)
                    if tid == 0:
                        mb_put_i32(p_lat_rdy, blk, fx.Int32(1), gen)
            else:
                sgu_tile = front_bid - 168
                w_sgu_ptr = w_front_ptr + fx.Int64(sgu_tile * 32 * H * 2)
                if const_expr((SH_LAG or SH_LAG0) and short_decode and key.k2_entry):
                    if bid < 224:
                        _nap(SH_LAG)
                    elif pbid >= 232:
                        _nap(SH_LAG0)
                _bf16_tdm_gemm_deep(
                    x_eff_ptr,
                    w_sgu_ptr,
                    m_rt,
                    0,
                    H // front_bk,
                    front_bk,
                    H,
                    H,
                    m_max,
                    32,
                    front_nb,
                    front_pro,
                    fl_ab.a.ptr,
                    fl_ab.b.ptr,
                    fl_red.ptr,
                    wave,
                    lane,
                    half_a=short_decode,
                    cpol_a=cpol_a_front,
                    red_mode=red_layout,
                    cpol_b=CPOL_NT,
                    wait_a_fn=_wait_k2_x_lagged
                    if FRONT_LAG and short_decode and key.k2_entry
                    else wait_a_front,
                    win=FR_WIN if short_decode else 0,
                    hold=front_hold_s,
                    burst=SH_BURST,
                    direct_a_fn=_x_direct_opt if xs_on & 4 else None,
                    stamp=stamp,
                    wait_row_fn=wait_row_front,
                )
                r_sh = rsrc(p_sh_act)
                n_pairs = m_max * 8
                for it in range_constexpr((n_pairs + THREADS - 1) // THREADS):
                    idx = tid + it * THREADS
                    if idx < n_pairs:
                        t_idx = idx // 8
                        rp = idx % 8
                        if t_idx < m_rt:
                            c0 = 2 * rp
                            c1 = 2 * rp + 1
                            g0 = fx.Float32(0.0)
                            u0 = fx.Float32(0.0)
                            g1 = fx.Float32(0.0)
                            u1 = fx.Float32(0.0)
                            for wk_i in range_constexpr(WAVES // 2):
                                g0 = g0 + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, c0, 0, red_layout
                                    )
                                )
                                u0 = u0 + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, 16 + c0, 0, red_layout
                                    )
                                )
                                g1 = g1 + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, c0, 1, red_layout
                                    )
                                )
                                u1 = u1 + fx.ptr_load(
                                    fl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 32, 16 + c0, 1, red_layout
                                    )
                                )
                            y0 = situ_f32(bf16_round(g0), bf16_round(u0))
                            y1 = situ_f32(bf16_round(g1), bf16_round(u1))
                            bo.buffer_store(
                                bf16_pair_i32(y0, y1),
                                r_sh,
                                (t_idx * SH_I + sgu_tile * 16 + c0) // 2,
                                cache_modifier=CPOL_DEV,
                            )
                if const_expr(not sh_late):
                    full_barrier()
                    if tid == 0:
                        mb_put_i32(p_sh_rdy, sgu_tile, fx.Int32(1), gen)

        lds_barrier()
        stamp(1)
        if const_expr(PF_TW and short_decode and key.k2_entry):
            tb_p = uniform(half_tail_bid(bid)) if half_on & 1 else bid
            is_up_p = tb_p < UP_N // 16
            col_p = uniform(
                (tb_p >= 200).select(
                    shard_start + (tb_p - 200) * 32,
                    ((tb_p - UP_N // 16) * 32 >= shard_start).select(
                        (tb_p - UP_N // 16) * 32 + UP_N, (tb_p - UP_N // 16) * 32
                    ),
                )
            )
            base_p = is_up_p.select(
                w_up_eff_ptr + fx.Int64(tb_p) * fx.Int64(16 * LAT * 2),
                w_sdown_ptr + fx.Int64(col_p) * fx.Int64(SH_I * 2),
            )
            n_p = uniform(
                is_up_p.select(
                    fx.Int32(16 * LAT * 2 // 128 if PF_TWS & 1 else 0),
                    fx.Int32(32 * SH_I * 2 // 128 if PF_TWS & 2 else 0),
                )
            )
            for q_p in range_constexpr(2):
                if tid + q_p * THREADS < n_p:
                    l2_line(base_p + fx.Int64((tid + q_p * THREADS) * 128), PF_TW)
        if const_expr(PF_ROUTE and (short_decode or (wd and WD_PF & 2))):
            _code_mark("route")
        if const_expr(use_dn_ticket):
            _prefetch_stage(wave, 1, 0, 14)

        # =====================================================================
        # STAGE 2b: 512-Thread Route Table Build (PTILE=32 for M>=32!) + TDM lat_q
        # =====================================================================
        @traced
        def _poll_latents():
            # Four lanes per producer: two FP8 dwords of every row, two scales.
            r_lp = rsrc(p_lat_pair)
            blk = tid // 4
            q = tid % 4

            def load_all():
                vs = [
                    Vec(
                        bo.buffer_load(
                            r_lp,
                            (blk * 72 + 8 * i + 2 * q) * 2,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    for i in range(9)
                ]
                return Vec.from_elements([v[j] for v in vs for j in range(4)], fx.Int32)

            def pending(v):
                late = fx.Int32(0) != fx.Int32(0)
                for i in range_constexpr(9):
                    for j in range_constexpr(2):
                        row = fx.Int32(i) if i < 8 else 2 * q + j
                        late = late | ((v[4 * i + 2 * j + 1] != gen) & (row < m_rt))
                return late

            v = _spin_bounded(load_all, pending, health_ptr, 3, blk, gen)
            col = blk * 8 + 2 * q
            col = col + (col // lat_q_pad_int) * lat_q_pad_amt
            for i in range_constexpr(8):
                fx.ptr_store(
                    Vec.from_elements([v[4 * i], v[4 * i + 2]], fx.Int32),
                    ul.lat_q.ptr + (i * lat_q_lds_stride + col),
                )
            s_base = fx.Int32(fx.ptrtoint(ul.lat_s.ptr)) + 2 * q * (LAT // 32) + blk
            for j in range_constexpr(2):
                fx.ptr_store(
                    fx.Uint8(v[32 + 2 * j]),
                    fx.inttoptr(
                        fx.PointerType.get(fx.Uint8.ir_type, fx.AddressSpace.Shared, 1),
                        s_base + j * (LAT // 32),
                    ),
                )

        @traced
        def _read_latents(with_ids: bool):
            # Lanes 0-447: four pieces of 16 bytes, one from every second row. Lanes 448-503: 16 scales.
            r_s = rsrc(scratch_ptr)
            is_q = tid < 448
            part = tid % 224
            odd = (tid >= 224).select(fx.Int32(1), fx.Int32(0))
            k_s = fx.min(fx.max(tid - 448, fx.Int32(0)), fx.Int32(55))
            at_s = lay["lats_inv"][0] // 4 + k_s * 4
            offs = [
                is_q.select(
                    lay["latq_inv"][0] // 4 + (2 * i + odd) * (LAT // 4) + part * 4,
                    at_s,
                )
                for i in range(4)
            ]
            need = [
                is_q.select(2 * i + odd, k_s // 7 if i == 0 else fx.Int32(m_max)) < m_rt
                for i in range(4)
            ]
            need_s = need[0] & (tid < 504)

            wants_id = tid < m_rt * TOPK

            def load_more(v):
                ws = [
                    Vec(
                        bo.buffer_load(
                            r_s,
                            offs[i],
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    for i in range(4)
                ]
                out = [v[4 * i + e] | ws[i][e] for i in range(4) for e in range(4)]
                if const_expr(with_ids):
                    w = Vec(
                        bo.buffer_load(
                            rsrc(p_route_rdy),
                            fx.min(tid, fx.Int32(8 * TOPK - 1)) * 2,
                            vec_width=2,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    out += [w[0], w[1]]
                return Vec.from_elements(out, fx.Int32)

            def pending(v):
                late_q = umin_all(
                    [
                        need[i].select(v[4 * i + e], fx.Int32(-1))
                        for i in range(4)
                        for e in range(4)
                    ]
                ) == fx.Uint32(0)
                zb = [
                    (v[e] - fx.Int32(0x01010101))
                    & (v[e] ^ fx.Int32(-1))
                    & _i32(0x80808080)
                    for e in range(4)
                ]
                late_s = need_s & ((zb[0] | zb[1] | zb[2] | zb[3]) != 0)
                late = (is_q & late_q) | (~is_q & late_s)
                if const_expr(with_ids):
                    late = late | (wants_id & (v[17] != gen))
                return late

            v = _spin_refill(
                load_more,
                Vec.filled(18 if with_ids else 16, 0, fx.Int32),
                pending,
                health_ptr,
                3,
                tid,
                gen,
            )
            if is_q:
                col = part * 4 + (part * 4 // lat_q_pad_int) * lat_q_pad_amt
                for i in range_constexpr(4):
                    fx.ptr_store(
                        Vec.from_elements(
                            [
                                need[i].select(v[4 * i + e] ^ fx.Int32(-1), fx.Int32(0))
                                for e in range(4)
                            ],
                            fx.Int32,
                        ),
                        ul.lat_q.ptr + ((2 * i + odd) * lat_q_lds_stride + col),
                    )
            elif tid < 504:
                fx.ptr_store(
                    Vec.from_elements(
                        [
                            need_s.select(v[e] ^ fx.Int32(-1), fx.Int32(0))
                            for e in range(4)
                        ],
                        fx.Int32,
                    ),
                    ul.lat_s.ptr + k_s * 4,
                )
            return v[16] if with_ids else fx.Int32(0)

        @traced
        def _latent_flags(with_ids: bool):
            # Lanes 0-27 of one wave: four flags each. with_ids: leave when 32 ids from all rows are in and tell whether every latent tile was done by then.
            r_f = rsrc(p_lat_rdy)
            q = fx.min(lane, fx.Int32(LAT // 128 - 1)) * 8
            pick = (fx.min(lane % 8, m_rt - 1) * TOPK + (lane // 8) * 5) * 2

            def load_all():
                a = Vec(
                    bo.buffer_load(
                        r_f, q, vec_width=4, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )
                b = Vec(
                    bo.buffer_load(
                        r_f, q + 4, vec_width=4, dtype=T.i32, cache_modifier=CPOL_DEV
                    )
                )
                out = [a[j] for j in range(4)] + [b[j] for j in range(4)]
                if const_expr(with_ids):
                    w = Vec(
                        bo.buffer_load(
                            rsrc(p_route_rdy),
                            pick,
                            vec_width=2,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    out += [w[0], w[1]]
                return Vec.from_elements(out, fx.Int32)

            def late(v):
                return (v[1] != gen) | (v[3] != gen) | (v[5] != gen) | (v[7] != gen)

            def pending(v):
                # with_ids: the whole wave goes on until its last id is in, so the flags of all lanes are from the last pass
                return (ballot32(v[9] != gen) != fx.Uint32(0)) if with_ids else late(v)

            v = _spin_bounded(load_all, pending, health_ptr, 3, q // 2, gen)
            return uniform(
                (ballot32(late(v)) == fx.Uint32(0)).select(fx.Int32(1), fx.Int32(0))
            )

        @traced
        def _copy_latents():
            tdm_load(
                tdm_group0(fx.Int32(fx.ptrtoint(ul.lat_q.ptr)), p_lat_q),
                tdm_group1_padded(
                    lat_q_i32_per_tok,
                    m_max,
                    4,
                    stride=lat_q_i32_per_tok,
                    pad_interval=lat_q_pad_int,
                    pad_amount=lat_q_pad_amt,
                    oob_outer=m_rt,
                ),
                cache_policy=CPOL_DEV,
            )
            if lane < LAT // 128:
                # the scales have the same dense layout in memory and in LDS
                for j in range_constexpr(m_max // 4):
                    at = (lane * (m_max // 4) + j) * 4
                    fx.ptr_store(
                        Vec(
                            bo.buffer_load(
                                rsrc(p_lat_s),
                                at,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=CPOL_DEV,
                            )
                        ),
                        ul.lat_s.ptr + at,
                    )

        lat_early = fx.Int32(
            0
        )  # LAT_WAVE: 1 = the latents were there together with the ids
        picked = fx.Int32(0)
        if const_expr(ls_on == 2):
            picked = _read_latents(True)
            stamp(43)
            stamp(44, 3)
            stamp(45, 8)
            stamp(46, 15)
        elif const_expr(m_max <= 32 and fast_route):
            if tid < m_rt * TOPK:
                picked = mb_poll_one(p_route_rdy, tid, gen, health_ptr, 2)
            stamp(43)
            stamp(44, 3)
            if const_expr(lat_tag):
                if tid < 4 * (LAT // 32):
                    _poll_latents()
            elif const_expr(ids1):
                if wave == LAT_WAVE:
                    lat_early = _latent_flags(True)
            elif const_expr(not ls_on):
                if (tid >= 256) & (tid < 256 + LAT // 32):
                    mb_poll_one(p_lat_rdy, tid - 256, gen, health_ptr, 3)
            stamp(45, 8)
            stamp(46, 10)
        else:
            if tid < m_rt:
                mb_poll_one(p_route_rdy, tid, gen, health_ptr, 2)
            if (tid >= 64) & (tid < 64 + LAT // 32):
                mb_poll_one(p_lat_rdy, tid - 64, gen, health_ptr, 3)
        if const_expr(route_words == 1):
            if tid >= 192:
                for it in range_constexpr(3):
                    zero_idx = tid - 192 + it * (THREADS - 192)
                    if zero_idx < NE:
                        fx.ptr_store(fx.Int32(0), rsl.mask.ptr + zero_idx)
        if const_expr(sh_late):
            rocdl.s_wait_storecnt(0)  # the shared results went out before the polls
        lds_barrier()
        stamp(10)
        if const_expr(sh_late):
            fb_sh = uniform(half_front_bid(bid)) if half_on & 2 else front_bid
            if (tid == THREADS - 1) & ((fb_sh >= 168) | ((fb_sh >= 40) & (fb_sh < 48))):
                mb_put_i32(
                    p_sh_rdy,
                    (fb_sh >= 168).select(fb_sh - 168, fb_sh + 48),
                    fx.Int32(1),
                    gen,
                )

        # Overlap the latent broadcast with route sorting and prefix sums.
        m_lq_chunk = m_max // 4
        if const_expr(ids1):
            if (wave == LAT_WAVE) & (lat_early != 0):
                _copy_latents()
        if wave < (0 if lat_tag or ls_on or ids1 else 4):
            lq_row0 = uniform(wave * m_lq_chunk)
            if lq_row0 < m_rt:
                lq_oob = uniform(fx.min(m_rt - lq_row0, fx.Int32(m_lq_chunk)))
                lq_g1 = tdm_group1_padded(
                    lat_q_i32_per_tok,
                    m_lq_chunk,
                    4,
                    stride=lat_q_i32_per_tok,
                    pad_interval=lat_q_pad_int,
                    pad_amount=lat_q_pad_amt,
                    oob_outer=lq_oob,
                )
                tdm_load(
                    tdm_group0(
                        fx.Int32(fx.ptrtoint(ul.lat_q.ptr))
                        + lq_row0 * (lat_q_lds_stride * 4),
                        p_lat_q + fx.Int64(lq_row0) * fx.Int64(lat_q_i32_per_tok * 4),
                    ),
                    lq_g1,
                    cache_policy=CPOL_DEV,
                )
        if wave == (WAVES if lat_tag or ls_on or ids1 else 4):
            ls_g1 = tdm_group1_padded(
                lat_s_i32_per_tok, m_max, 4, stride=lat_s_i32_per_tok, oob_outer=m_rt
            )
            tdm_load(
                tdm_group0(fx.Int32(fx.ptrtoint(ul.lat_s.ptr)), p_lat_s),
                ls_g1,
                cache_policy=CPOL_DEV,
            )

        npk_rt = m_rt * TOPK
        r_rid_g = rsrc(p_route_id)
        r_rwt_g = rsrc(p_route_wt)
        reg_e = fx.Int32(0)
        if const_expr(route_words == 1):
            if tid < npk_rt:
                if const_expr(m_max <= 32):
                    raw_pick = picked
                else:
                    raw_pick = fx.Int32(
                        bo.buffer_load(
                            r_rid_g,
                            tid,
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                if const_expr(m_max > 32):
                    wt = fx.Float32(
                        bo.buffer_load(
                            r_rwt_g,
                            tid,
                            vec_width=1,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    fx.ptr_store(wt, rl.route_wt.ptr + tid)
                reg_e = fx.min(fx.max(raw_pick, fx.Int32(0)), fx.Int32(NE - 1))
                fx.llvm.atomic_or(
                    rsl.mask.ptr + reg_e,
                    fx.Int32(1) << (tid // TOPK),
                    syncscope="workgroup",
                )
        else:
            for it in range_constexpr((max_picks // 4 + THREADS - 1) // THREADS):
                v_idx = tid + it * THREADS
                if v_idx * 4 < npk_rt:
                    ids4 = Vec(
                        bo.buffer_load(
                            r_rid_g,
                            v_idx * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    wts4 = Vec(
                        bo.buffer_load(
                            r_rwt_g,
                            v_idx * 4,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    fx.ptr_store(ids4, rl.route_id.ptr + v_idx * 4)
                    fx.ptr_store(wts4, rl.route_wt.ptr + v_idx * 4)
            for it in range_constexpr((NE * route_words + THREADS - 1) // THREADS):
                idx = tid + it * THREADS
                if idx < NE * route_words:
                    fx.ptr_store(fx.Int32(0), rsl.mask.ptr + idx)
            lds_barrier()

            for it in range_constexpr((max_picks + THREADS - 1) // THREADS):
                idx = tid + it * THREADS
                if idx < npk_rt:
                    t_tok = idx // TOPK
                    e_id = fx.min(
                        fx.max(fx.ptr_load(rl.route_id.ptr + idx), fx.Int32(0)),
                        fx.Int32(NE - 1),
                    )
                    fx.llvm.atomic_or(
                        rsl.mask.ptr + (e_id * route_words + t_tok // 32),
                        fx.Int32(1) << (t_tok % 32),
                        syncscope="workgroup",
                    )
        lds_barrier()

        # 512 threads -> only 2 experts/thread!
        cnts = []
        packs = []
        for j in range_constexpr(2):
            e_idx = 2 * tid + j
            e_clamped = fx.min(fx.Int32(e_idx), fx.Int32(NE - 1))
            m0 = fx.ptr_load(rsl.mask.ptr + (e_clamped * route_words))
            m1 = (
                fx.ptr_load(rsl.mask.ptr + (e_clamped * route_words + 1))
                if route_words == 2
                else fx.Int32(0)
            )
            n_e = (fx.Int32(e_idx) < fx.Int32(NE)).select(
                popcnt32(m0) + popcnt32(m1), fx.Int32(0)
            )
            cnts.append(n_e)
            # Wider buckets store the packed prefix in eslot. Its low
            # ten bits can count original 32-row tiles for split-K selection.
            is_act = (
                (n_e + 31) // 32
                if narrow_tile
                else (n_e > 0).select(fx.Int32(1), fx.Int32(0))
            )
            if const_expr(short_decode):
                packs.append(is_act + (n_e << 10))
            else:
                n_tl = (n_e + (ptile - 1)) // ptile
                packs.append(is_act + (n_e << 10) + (n_tl << 21))

        sum2 = packs[0] + packs[1]
        if const_expr(use_dn_ticket):
            off_pk, tot_pk = block_excl_scan_wave_i32(sum2, lane, wave, rl.scan.ptr)
        else:
            off_pk, tot_pk = block_excl_scan_i32(sum2, lane, wave, rl.scan.ptr)
        cur_pk = off_pk
        for j in range_constexpr(2):
            e_idx = 2 * tid + j
            n_e = cnts[j]
            slot = cur_pk & 1023
            first_p = (cur_pk >> 10) & 2047
            tile0 = slot if short_decode else ((cur_pk >> 21) & 1023)
            if n_e > 0:
                if const_expr(use_dn_ticket):
                    fx.ptr_store(cur_pk, rsl.eslot.ptr + e_idx)
                else:
                    fx.ptr_store(slot, rsl.eslot.ptr + e_idx)
                    fx.ptr_store(first_p, rsl.efirst.ptr + slot)
                for q in range_constexpr((m_max + ptile - 1) // ptile):
                    rem = n_e - q * ptile
                    if rem > 0:
                        fx.ptr_store(fx.Int32(e_idx), rl.tile_expert.ptr + (tile0 + q))
                        fx.ptr_store(
                            first_p + q * ptile, rl.tile_first.ptr + (tile0 + q)
                        )
                        fx.ptr_store(
                            fx.min(rem, fx.Int32(ptile)), rl.tile_cnt.ptr + (tile0 + q)
                        )
            cur_pk = cur_pk + packs[j]
        if const_expr(dn_dyn):
            if tid == 0:
                fx.ptr_store(Vec.filled(2, 0, fx.Int32), rl.dncl.ptr)
        lds_barrier()

        n_tiles = (
            uniform(tot_pk & 1023) if short_decode else uniform((tot_pk >> 21) & 1023)
        )

        @traced
        def _finish_route():
            for it in range_constexpr((max_picks + THREADS - 1) // THREADS):
                idx = tid + it * THREADS
                if idx < npk_rt:
                    t_tok = idx // TOPK
                    e_id = (
                        fx.min(
                            fx.max(fx.ptr_load(rl.route_id.ptr + idx), fx.Int32(0)),
                            fx.Int32(NE - 1),
                        )
                        if route_words == 2
                        else reg_e
                    )
                    slot = fx.ptr_load(rsl.eslot.ptr + e_id)
                    if const_expr(use_dn_ticket):
                        first_p = (slot >> 10) & 2047
                    else:
                        first_p = fx.ptr_load(rsl.efirst.ptr + slot)
                    rk = fx.Int32(0)
                    for w_i in range_constexpr(route_words):
                        w_bits = fx.ptr_load(rsl.mask.ptr + (e_id * route_words + w_i))
                        if const_expr(rotate_bulk):
                            # Each pass covers exactly 512 picks or 32 rows.
                            keep = (
                                fx.Int32(-1)
                                if w_i < it
                                else (
                                    (fx.Int32(1) << (tid >> 4)) - 1
                                    if w_i == it
                                    else fx.Int32(0)
                                )
                            )
                        elif const_expr(short_decode):
                            keep = (fx.Int32(1) << t_tok) - 1
                        else:
                            lo = t_tok - 32 * w_i
                            keep = (lo >= 32).select(
                                fx.Int32(-1),
                                (lo > 0).select(
                                    (
                                        fx.Int32(1)
                                        << fx.min(fx.max(lo, fx.Int32(0)), fx.Int32(31))
                                    )
                                    - 1,
                                    fx.Int32(0),
                                ),
                            )
                        rk = rk + popcnt32(w_bits & keep)
                    fx.ptr_store(fx.Int32(idx), rl.order.ptr + (first_p + rk))
                    if const_expr(use_dn_ticket):
                        # The packed prefix identifies each expert's first routing tile.
                        # A pick's rank within that expert selects the tile containing it.
                        if const_expr(m_max > 16):
                            fx.ptr_store(
                                ((slot >> 21) & 1023) + rk // ptile,
                                rl.route_id.ptr + idx,
                            )
                        else:
                            fx.ptr_store(slot & 1023, rl.route_id.ptr + idx)
            if const_expr(ls_on == 1):
                _read_latents(False)
            tdm_wait(0)
            lds_barrier()
            stamp(2)

        @traced
        def _finish_route_ws(rest):
            for it in range_constexpr((max_picks + THREADS - 1) // THREADS):
                idx = tid + it * THREADS
                if idx < npk_rt:
                    t_tok = idx // TOPK
                    e_id = (
                        fx.min(
                            fx.max(fx.ptr_load(rl.route_id.ptr + idx), fx.Int32(0)),
                            fx.Int32(NE - 1),
                        )
                        if route_words == 2
                        else reg_e
                    )
                    slot = fx.ptr_load(rsl.eslot.ptr + e_id)
                    if const_expr(use_dn_ticket):
                        first_p = (slot >> 10) & 2047
                    else:
                        first_p = fx.ptr_load(rsl.efirst.ptr + slot)
                    rk = fx.Int32(0)
                    for w_i in range_constexpr(route_words):
                        w_bits = fx.ptr_load(rsl.mask.ptr + (e_id * route_words + w_i))
                        if const_expr(rotate_bulk):
                            # Each pass covers exactly 512 picks or 32 rows.
                            keep = (
                                fx.Int32(-1)
                                if w_i < it
                                else (
                                    (fx.Int32(1) << (tid >> 4)) - 1
                                    if w_i == it
                                    else fx.Int32(0)
                                )
                            )
                        elif const_expr(short_decode):
                            keep = (fx.Int32(1) << t_tok) - 1
                        else:
                            lo = t_tok - 32 * w_i
                            keep = (lo >= 32).select(
                                fx.Int32(-1),
                                (lo > 0).select(
                                    (
                                        fx.Int32(1)
                                        << fx.min(fx.max(lo, fx.Int32(0)), fx.Int32(31))
                                    )
                                    - 1,
                                    fx.Int32(0),
                                ),
                            )
                        rk = rk + popcnt32(w_bits & keep)
                    fx.ptr_store(fx.Int32(idx), rl.order.ptr + (first_p + rk))
                    if const_expr(use_dn_ticket):
                        # The packed prefix identifies each expert's first routing tile.
                        # A pick's rank within that expert selects the tile containing it.
                        if const_expr(m_max > 16):
                            fx.ptr_store(
                                ((slot >> 21) & 1023) + rk // ptile,
                                rl.route_id.ptr + idx,
                            )
                        else:
                            fx.ptr_store(slot & 1023, rl.route_id.ptr + idx)
            if const_expr(ls_on == 1):
                _read_latents(False)
            if const_expr(ids1):
                if (wave == LAT_WAVE) & (lat_early == 0):
                    _latent_flags(False)
                    _copy_latents()
                lds_barrier()  # the other waves keep the memory pipeline of this compute unit free until the latents are on their way
                rest()
                tdm_wait(3 - ids1)  # the latents and the first slots
            else:
                tdm_wait(
                    3
                )  # the latents; three ring loads of this wave may still be in flight
            lds_barrier()
            stamp(2)

        # Choose the UG split using the reference tile count. Tune DOWN groups
        # separately since each group writes disjoint output channels.
        # Keep the reference order of FP32 accumulation, even for hot
        # experts that spill over to multiple 16-row activation tiles.
        ref_tiles = uniform(tot_pk & 1023) if narrow_tile else n_tiles
        ug_w3 = uniform(((ref_tiles * 3 + BLOCKS - 1) // BLOCKS) * 2)
        ug_w6 = uniform((ref_tiles * 6 + BLOCKS - 1) // BLOCKS)
        ug_nosplit = uniform(
            ((ref_tiles >= 72) & (ug_w3 <= ug_w6)).select(fx.Int32(1), fx.Int32(0))
        )
        ug_chunks_needed = uniform(
            (ug_nosplit != 0).select(fx.Int32(3), fx.Int32(UG_N_BLOCKS))
        )
        # A task normally handles K=14 on 8 N groups, with two waves
        # reducing their partials in LDS. Instead process a pair of tasks as
        # two independent K=14 sums per wave, without changing addition order.
        full_tasks = uniform(n_tiles * 3)
        if const_expr(mixed_ug):
            # For 43..71 tiles, assign the first 2*(3T-P) split tasks
            # to one group of CTAs, then P paired tasks to the others.
            small = (n_tiles >= (UG_SER if UG_SER and short_decode else 43)) & (
                n_tiles <= 71
            )
            # M<=8 implies at most 128 expert tiles. At T>=86, assign
            # 256 paired tasks and 2*(3*T-256)<=256 split tasks. Each
            # CTA owns at most one of each, preserving both K14 sums.
            large = (n_tiles >= 86) & (n_tiles <= (128 if short_decode else 102))
            if const_expr(W13_2R and short_decode and key.k2_entry):
                small = n_tiles < 0
            paired = fx.min(
                full_tasks, fx.max(fx.Int32(0), full_tasks * 2 - BLOCKS + 0)
            )
            if const_expr(UG_SER and short_decode):
                paired = full_tasks
            paired = small.select(paired, large.select(fx.Int32(BLOCKS), fx.Int32(0)))
            if const_expr(wide):
                # Use paired K14+K14 on complete grids. Assign split
                # tasks to the remainder. Keep the reference K28 choice
                # for every tile, including hot experts spanning tiles.
                paired = (full_tasks >= BLOCKS).select(
                    full_tasks & fx.Int32(-BLOCKS), paired
                )
            serial_tasks = uniform((ug_nosplit != 0).select(full_tasks, paired))
            short_mix = uniform(
                (small & (serial_tasks < full_tasks)).select(fx.Int32(1), fx.Int32(0))
            )
            serial_begin = uniform(
                (short_mix != 0).select(full_tasks - serial_tasks, fx.Int32(0))
            )
        else:
            serial_tasks = uniform((ug_nosplit != 0).select(full_tasks, fx.Int32(0)))
            serial_begin = fx.Int32(0)
            short_mix = fx.Int32(0)
        serial_end = uniform(serial_begin + serial_tasks)

        is_cliff_86 = uniform(
            ((n_tiles >= 86) & (n_tiles <= 102)).select(fx.Int32(1), fx.Int32(0))
        )
        dw1 = uniform(((n_tiles + BLOCKS - 1) // BLOCKS) * 56)
        dw2 = uniform(((n_tiles * 2 + BLOCKS - 1) // BLOCKS) * 29)
        dw3 = uniform(((n_tiles * 3 + BLOCKS - 1) // BLOCKS) * 21)
        dw7 = uniform(((n_tiles * 7 + BLOCKS - 1) // BLOCKS) * 10)
        best_c = dw1
        dn_tier = fx.Int32(3)  # 3 -> g=1 (7 chunks)
        dn_tier = (dw2 < best_c).select(fx.Int32(2), dn_tier)
        best_c = fx.min(best_c, dw2)
        dn_tier = (dw3 < best_c).select(fx.Int32(1), dn_tier)
        best_c = fx.min(best_c, dw3)
        dn_tier = (dw7 < best_c).select(fx.Int32(0), dn_tier)
        dn_tier = uniform(
            ((n_tiles >= 140) & (n_tiles <= BLOCKS) & (dn_tier == 3)).select(
                fx.Int32(2), dn_tier
            )
        )
        g_per_tile = uniform(
            (dn_tier == 3).select(
                fx.Int32(1),
                (dn_tier == 2).select(
                    fx.Int32(2),
                    (dn_tier == 1).select(fx.Int32(3), fx.Int32(DOWN_CHUNKS)),
                ),
            )
        )

        # =====================================================================
        # STAGE 3: ADAPTIVE 16-WAVE/CU CROSS-TASK PREFETCHED ROUTED UG (96 KB/CU!)
        #   V17: hoisted opaque_vgpr + branchless amax + rsrc_bounded store_mx_inter!
        # =====================================================================

        def load_ug_ks_for(r_w, r_ws, v_lw, v_lsc, ks_rel: int):
            k_i32 = ks_rel * 256
            w0_lo = Vec(
                bo.buffer_load(
                    r_w, v_lw + k_i32, vec_width=4, dtype=T.i32, cache_modifier=cpol_w
                )
            )
            w0_hi = Vec(
                bo.buffer_load(
                    r_w,
                    v_lw + (k_i32 + 128),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cpol_w,
                )
            )
            w1_lo = Vec(
                bo.buffer_load(
                    r_w,
                    v_lw + (7168 + k_i32),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cpol_w,
                )
            )
            w1_hi = Vec(
                bo.buffer_load(
                    r_w,
                    v_lw + (7168 + k_i32 + 128),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cpol_w,
                )
            )
            sc_v = fx.Int32(
                bo.buffer_load(
                    r_ws,
                    v_lsc + ks_rel * 32,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=cpol_w,
                )
            )
            return w0_lo, w0_hi, w1_lo, w1_hi, sc_v

        def ug_wmma_step(
            ks_g,
            w0_lo,
            w0_hi,
            w1_lo,
            w1_hi,
            sc_v,
            t_lane0,
            t_lane1,
            has_m1,
            acc,
            acc_m1,
            acc0,
            acc1,
            acc0_m1,
            acc1_m1,
        ):
            sa_v0 = fx.ptr_load(ul.lat_s.ptr + (t_lane0 * lat_s_i32_per_tok + ks_g))
            w0_v = w0_lo.shuffle(w0_hi, list(range(8)))
            w1_v = w1_lo.shuffle(w1_hi, list(range(8)))
            if const_expr(is_fp4):
                ks_off_q = (ks_g // 4) * lat_q_chunk_stride + (ks_g % 4) * 16 + kh * 4
                a_b0 = t_lane0 * lat_q_lds_stride + ks_off_q
                a0 = Vec(fx.ptr_load(ul.lat_q.ptr + a_b0, result_type=T.vec(4, T.i32)))
                a1 = Vec(
                    fx.ptr_load(ul.lat_q.ptr + (a_b0 + 8), result_type=T.vec(4, T.i32))
                )
                act_v0 = a0.shuffle(a1, list(range(8)))
                w01 = w0_v.shuffle(w1_v, list(range(16)))
                acc = Vec(
                    rocdl.wmma_scale_f32_32x16x128_f4(
                        T.vec(16, T.f32),
                        w01.ir_value(),
                        act_v0.ir_value(),
                        acc.ir_value(),
                        sc_v.ir_value(),
                        sa_v0.ir_value(),
                        scaleAType=0,
                        scaleBType=0,
                        reuseA=False,
                        reuseB=False,
                    )
                )
                if const_expr(m_subs == 2):
                    if has_m1 != 0:
                        sa_v1 = fx.ptr_load(
                            ul.lat_s.ptr + (t_lane1 * lat_s_i32_per_tok + ks_g)
                        )
                        a_b1 = t_lane1 * lat_q_lds_stride + ks_off_q
                        b0 = Vec(
                            fx.ptr_load(
                                ul.lat_q.ptr + a_b1, result_type=T.vec(4, T.i32)
                            )
                        )
                        b1 = Vec(
                            fx.ptr_load(
                                ul.lat_q.ptr + (a_b1 + 8), result_type=T.vec(4, T.i32)
                            )
                        )
                        act_v1 = b0.shuffle(b1, list(range(8)))
                        acc_m1 = Vec(
                            rocdl.wmma_scale_f32_32x16x128_f4(
                                T.vec(16, T.f32),
                                w01.ir_value(),
                                act_v1.ir_value(),
                                acc_m1.ir_value(),
                                sc_v.ir_value(),
                                sa_v1.ir_value(),
                                scaleAType=0,
                                scaleBType=0,
                                reuseA=False,
                                reuseB=False,
                            )
                        )
            else:
                ks_off_q = (ks_g // 4) * lat_q_chunk_stride + (ks_g % 4) * 32 + kh * 4
                a_b0 = t_lane0 * lat_q_lds_stride + ks_off_q
                ap0 = [
                    Vec(
                        fx.ptr_load(
                            ul.lat_q.ptr + (a_b0 + 8 * j), result_type=T.vec(4, T.i32)
                        )
                    )
                    for j in range_constexpr(4)
                ]
                act_v0 = (
                    ap0[0]
                    .shuffle(ap0[1], list(range(8)))
                    .shuffle(ap0[2].shuffle(ap0[3], list(range(8))), list(range(16)))
                )
                acc0 = Vec(
                    rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                        T.vec(8, T.f32),
                        w0_v.ir_value(),
                        act_v0.ir_value(),
                        acc0.ir_value(),
                        sc_v.ir_value(),
                        sa_v0.ir_value(),
                        fmtA=4,
                        fmtB=0,
                        scaleAType=0,
                        scaleBType=0,
                        reuseA=False,
                        reuseB=False,
                    )
                )
                acc1 = Vec(
                    rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                        T.vec(8, T.f32),
                        w1_v.ir_value(),
                        act_v0.ir_value(),
                        acc1.ir_value(),
                        sc_v.ir_value(),
                        sa_v0.ir_value(),
                        fmtA=4,
                        fmtB=0,
                        scaleAType=1,
                        scaleBType=0,
                        reuseA=False,
                        reuseB=False,
                    )
                )
                if const_expr(m_subs == 2):
                    if has_m1 != 0:
                        sa_v1 = fx.ptr_load(
                            ul.lat_s.ptr + (t_lane1 * lat_s_i32_per_tok + ks_g)
                        )
                        a_b1 = t_lane1 * lat_q_lds_stride + ks_off_q
                        ap1 = [
                            Vec(
                                fx.ptr_load(
                                    ul.lat_q.ptr + (a_b1 + 8 * j),
                                    result_type=T.vec(4, T.i32),
                                )
                            )
                            for j in range_constexpr(4)
                        ]
                        act_v1 = (
                            ap1[0]
                            .shuffle(ap1[1], list(range(8)))
                            .shuffle(
                                ap1[2].shuffle(ap1[3], list(range(8))), list(range(16))
                            )
                        )
                        acc0_m1 = Vec(
                            rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                                T.vec(8, T.f32),
                                w0_v.ir_value(),
                                act_v1.ir_value(),
                                acc0_m1.ir_value(),
                                sc_v.ir_value(),
                                sa_v1.ir_value(),
                                fmtA=4,
                                fmtB=0,
                                scaleAType=0,
                                scaleBType=0,
                                reuseA=False,
                                reuseB=False,
                            )
                        )
                        acc1_m1 = Vec(
                            rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                                T.vec(8, T.f32),
                                w1_v.ir_value(),
                                act_v1.ir_value(),
                                acc1_m1.ir_value(),
                                sc_v.ir_value(),
                                sa_v1.ir_value(),
                                fmtA=4,
                                fmtB=0,
                                scaleAType=1,
                                scaleBType=0,
                                reuseA=False,
                                reuseB=False,
                            )
                        )
            return acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1

        def store_mx_inter(s_vec, am0, am1, g_blk, mx_half_v, pk_i, is_live):
            amax = fx.maxnumf(am0, am1)
            if const_expr(is_fp4):
                e8 = fx.Int32(
                    emit_mx_e8m0_scale(
                        amax,
                        mode=MxScaleRoundModeInt.RoundUp,
                        dtype=MxDtypeInt.FP4_E2M1,
                    )
                )
                e8 = fx.min(e8, fx.Int32(254))
            else:
                ai = (amax.bitcast(fx.Int32) + fx.Int32(0x200000)) & _i32(0xFF800000)
                exp_b = (fx.Int32(fx.Uint32(ai) >> 23) & 0xFF) - fx.Int32(8)
                e8 = fx.min(fx.max(exp_b, fx.Int32(0)), fx.Int32(254))
            sc_f32 = (e8 << 23).bitcast(fx.Float32)
            if const_expr(short_fp4):
                grp = s_vec
            else:
                sw = [
                    (kh == 0).select(s_vec[4 + i], s_vec[i]).shuffle_xor(16, WAVE_SIZE)
                    for i in range_constexpr(4)
                ]
                grp = Vec.from_elements(
                    [(kh == 0).select(s_vec[i], sw[i]) for i in range_constexpr(4)]
                    + [
                        (kh == 0).select(sw[i], s_vec[4 + i])
                        for i in range_constexpr(4)
                    ],
                    fx.Float32,
                )
            r_iq_b = rsrc_bounded(p_inter_q, 64 * TOPK * inter_q_i32_per_pick * 4)
            r_is_b = rsrc_bounded(p_inter_s, 64 * TOPK * (ROU_I // 32))
            if const_expr(is_fp4):
                pk = fx.Int32(
                    emit_cvt_scalef32_pk8_fp4_f32(
                        grp.ir_value(), sc_f32.ir_value(), i32_ty=T.i32, rocdl=rocdl
                    )
                )
                if const_expr(short_fp4):
                    # Low lane gets its own low 16 bits then the peer's low 16.
                    # High lane gets the peer's high 16 then its own high 16.
                    # am0 and am1 are broadcast to both lanes via lane16.
                    peer_pk = pk.shuffle_xor(16, WAVE_SIZE)
                    sel_pk = (kh == 0).select(
                        fx.Int32(0x05040100), fx.Int32(0x03020706)
                    )
                    pk = fx.Int32(rocdl.perm_b32(peer_pk, pk, sel_pk))
                iq_off = is_live.select(
                    pk_i * inter_q_i32_per_pick + g_blk * 4 + mx_half_v * 2 + kh,
                    fx.Int32(0x10000000),
                )
                if const_expr(short_fp4):
                    ip_off = pk_i * 216 + g_blk * 8 + mx_half_v * 4 + kh * 2
                    bo.buffer_store(
                        Vec.from_elements([pk, gen, pk, gen], fx.Int32),
                        rsrc_bounded(p_inter_pair, lay["inter_pair"][1]),
                        is_live.select(ip_off * 2, fx.Int32(0x10000000)),
                        cache_modifier=CPOL_DEV,
                    )
                else:
                    bo.buffer_store(pk, r_iq_b, iq_off, cache_modifier=CPOL_DEV)
            else:
                pk2 = Vec(
                    emit_cvt_scalef32_pk8_fp8_f32(
                        grp.ir_value(),
                        sc_f32.ir_value(),
                        v2i32_ty=T.vec(2, T.i32),
                        rocdl=rocdl,
                    )
                )
                if const_expr(ug_tag):
                    r_ip_b = rsrc_bounded(p_inter_pair, lay["inter_pair"][1])
                    ip_off = pk_i * 216 + g_blk * 8 + mx_half_v * 4 + kh * 2
                    bo.buffer_store(
                        Vec.from_elements([pk2[0], gen, pk2[1], gen], fx.Int32),
                        r_ip_b,
                        is_live.select(ip_off * 2, fx.Int32(0x10000000)),
                        cache_modifier=CPOL_DEV,
                    )
                else:
                    iq_off = is_live.select(
                        pk_i * inter_q_i32_per_pick
                        + g_blk * 8
                        + mx_half_v * 4
                        + kh * 2,
                        fx.Int32(0x10000000),
                    )
                    bo.buffer_store(pk2, r_iq_b, iq_off, cache_modifier=CPOL_DEV)
            if mx_half_v == 0:
                if const_expr(ug_tag):
                    bo.buffer_store(
                        Vec.from_elements([e8, gen], fx.Int32),
                        rsrc_bounded(p_inter_pair, lay["inter_pair"][1]),
                        (is_live & (kh == 0)).select(
                            (pk_i * 216 + 192 + g_blk) * 2, fx.Int32(0x10000000)
                        ),
                        cache_modifier=CPOL_DEV,
                    )
                else:
                    is_off = (is_live & (kh == 0)).select(
                        pk_i * (ROU_I // 32) + g_blk, fx.Int32(0x10000000)
                    )
                    bo.buffer_store(
                        fx.Uint8(e8),
                        r_is_b,
                        is_off,
                        cache_modifier=CPOL_DEV,
                        offset_is_bytes=True,
                    )

        # XCD-contiguous CTA swizzle (8 XCDs x 32 CUs): keeps all chunks of an expert on the SAME XCD!
        xcd_bid = uniform((bid & 7) * 32 + (bid >> 3))

        if const_expr(mixed_ug):
            xcd_bid = uniform((bid & 15) * 16 + (bid >> 4))
            if const_expr(UG_ROLE == 1 and half_on & 2):
                xcd_bid = uniform(role_lane(uniform(half_front_bid(bid))))
            elif const_expr(UG_ROLE == 2 and half_on & 2):
                xcd_bid = uniform(column_lane(bid))
            elif const_expr(UG_LATE and short_decode and key.k2_entry):
                # CTAs 40..47 finish the front last. Swap them with the CTAs on
                # lanes 248..255, which get no W13 task or the smallest.
                ug_last = xcd_bid - 248
                if const_expr(half_on & 2):
                    xcd_bid = uniform(
                        ((front_bid >= 40) & (front_bid < 48)).select(
                            front_bid + 208,
                            (ug_last >= 0).select(half_late_lane(ug_last), xcd_bid),
                        )
                    )
                else:
                    xcd_bid = uniform(
                        ((bid >= 40) & (bid < 48)).select(
                            bid + 208,
                            (ug_last >= 0).select(ug_last * 16 + 130, xcd_bid),
                        )
                    )
                if const_expr(UG_LATE >= 2):
                    # CTAs 48..55 are next. They own lanes 3, 19, .., 115.
                    ug_l2 = xcd_bid - 240
                    xcd_bid = uniform(
                        ((bid >= 48) & (bid < 56)).select(
                            bid + 192,
                            ((ug_l2 >= 0) & (ug_l2 < 8)).select(
                                ug_l2 * 16 + 3, xcd_bid
                            ),
                        )
                    )
                if const_expr(UG_LATE >= 3):
                    # CTAs 0..7 publish the route. They own lanes 0, 16, .., 112.
                    ug_l3 = xcd_bid - 232
                    xcd_bid = uniform(
                        (bid < 8).select(
                            bid + 232,
                            ((ug_l3 >= 0) & (ug_l3 < 8)).select(ug_l3 * 16, xcd_bid),
                        )
                    )

        if const_expr(
            LANE_MAP and short_decode and key.k2_entry and mixed_ug and (half_on & 2)
        ):
            xcd_bid = uniform(balanced_lane(bid, n_tiles, LANE_MAP - 1))

        def ws_issue(pos, src, stride_dw):
            # Two K-steps (2 KiB) of two weight rows into slot pos of this wave.
            g1 = Vec.from_elements(
                [
                    _i32(2 << 16),
                    _i32(512 << 16),
                    _i32(2 << 16),
                    _i32(512 << 16),
                    _i32(2),
                    uniform(stride_dw),
                    _i32(2 << 16),
                    _i32(0),
                ],
                fx.Int32,
            ).ir_value()
            tdm_load(
                tdm_group0(
                    fx.Int32(fx.ptrtoint(dnw_ptr)) + (wave * 3 + pos) * 4096, src
                ),
                g1,
                cache_policy=cpol_w,
            )

        # Prime this wave's three slots before W2 ticket arithmetic.
        if const_expr(ug_head):
            if xcd_bid < serial_tasks:
                head_task = uniform(serial_begin + xcd_bid)
                head_e = uniform(fx.ptr_load(rl.tile_expert.ptr + head_task // 3))
                head_sr = uniform(head_task % 3 * WAVES + wave)
                head_src = (
                    w13_ptr
                    + fx.Int64(head_e) * fx.Int64(96 * 7168 * 4)
                    + fx.Int64(2 * head_sr) * fx.Int64(7168 * 4)
                )
                for m in range_constexpr(3):
                    ws_issue(fx.Int32(m), head_src + fx.Int64(m * 2048), 7168)

        # =====================================================================
        if const_expr(short_decode):
            # At most 128 tiles. For <=73 tiles, give each output
            # chunk a ticket. Up to 511 tickets fit in two CTA rounds.
            # At 86..102 tiles, assign two groups to early tiles and
            # seven to later ones. Else assign two and three.
            mid = (n_tiles >= 86) & (n_tiles <= 102)
            g_bulk = fx.Int32(2)
            fill = mid.select((n_tiles * 7 - BLOCKS + 4) // 5, n_tiles * 3 - BLOCKS)
            n_bulk = uniform(fx.max(fill, fx.Int32(0)))
            g_tail = uniform(((n_tiles <= 73) | mid).select(fx.Int32(7), fx.Int32(3)))
            # As the third round fills, schedule longer jobs first.
            # COMBINE inverts the same permutation before polling.
            high_bulk_tiles = fx.max(fx.Int32(0), fx.min(n_tiles, n_tiles * 9 - 1024))
            n_bulk = uniform((n_tiles >= 103).select(high_bulk_tiles, n_bulk))
            # Q16 reciprocal multiplication is exact for 2, 3 and 7
            # throughout the <=511 candidate task indices in this bucket.
            g_recip = uniform(
                (g_tail == 2).select(
                    fx.Int32(32768),
                    (g_tail == 3).select(fx.Int32(21846), fx.Int32(9363)),
                )
            )
        elif const_expr(use_dn_ticket):
            # Encode only 2, 3 and 7 groups on the ticketed path. The
            # 7-group tier uses at most 384 * 7 tickets. At this bound
            # the Q16 reciprocal rounds down to the exact task quotient.
            cliff = (n_tiles >= 86) & (n_tiles <= 102)
            g_bulk = fx.Int32(2)
            n_bulk = cliff.select(fx.Int32(85), fx.Int32(0))
            if const_expr(not wide):
                n_bulk = (n_tiles >= 140).select(n_tiles - 48, n_bulk)
            n_bulk = uniform(n_bulk)
            seven = (n_tiles <= 73) | cliff | ((n_tiles > 128) & (n_tiles < 140))
            two = (n_tiles > 102) & (n_tiles <= 128)
            g_tail = uniform(
                seven.select(fx.Int32(7), two.select(fx.Int32(2), fx.Int32(3)))
            )
            if const_expr(wide):
                extra = (n_tiles >= 140) & (n_tiles <= 384)
                g_tail = uniform(extra.select(fx.Int32(7), g_tail))
                if const_expr(rotate_bulk):
                    # Split the initial tiles in two and use individual
                    # chunks in the tail. The split follows the number
                    # of CTAs that finish W13 early. The four-visit
                    # schedule below overrides this for 385..512 tiles.
                    high = n_tiles >= 385
                    early = (serial_tasks - full_tasks * 2) & (BLOCKS - 1)
                    n_bulk = uniform(
                        high.select(fx.min(n_tiles - 8, (early >> 1) + 384), n_bulk)
                    )
                    g_tail = uniform(high.select(fx.Int32(7), g_tail))
            g_recip = uniform(
                (g_tail == 2).select(
                    fx.Int32(32768),
                    (g_tail == 3).select(fx.Int32(21846), fx.Int32(9363)),
                )
            )
        else:
            # Stage 4 uses one dynamic assignment per CTA. The first CTAs
            # out of UG start on ready tiles, then continue at grid stride.
            # Size the final tiles separately to give them enough parallelism.
            is_hi_g1_tail = uniform(
                ((n_tiles > BLOCKS) & (n_tiles <= 448) & (dn_tier == 3)).select(
                    fx.Int32(1), fx.Int32(0)
                )
            )
            is_mid_140 = uniform(
                ((n_tiles >= 140) & (n_tiles <= BLOCKS)).select(
                    fx.Int32(1), fx.Int32(0)
                )
            )
            n_bulk = uniform(
                (is_cliff_86 != 0).select(
                    fx.Int32(85),
                    (is_hi_g1_tail != 0).select(
                        fx.max(n_tiles - fx.Int32(64), fx.Int32(0)),
                        (is_mid_140 != 0).select(
                            fx.max(n_tiles - fx.Int32(48), fx.Int32(0)), fx.Int32(0)
                        ),
                    ),
                )
            )
            g_bulk = uniform((is_hi_g1_tail != 0).select(fx.Int32(1), fx.Int32(2)))
            g_tail = uniform(
                (is_cliff_86 != 0).select(
                    fx.Int32(DOWN_CHUNKS),
                    (is_hi_g1_tail != 0).select(
                        fx.Int32(2),
                        (is_mid_140 != 0).select(fx.Int32(3), g_per_tile),
                    ),
                )
            )
        bulk_tasks = uniform(n_bulk * g_bulk)
        total_g_tasks = uniform(bulk_tasks + (n_tiles - n_bulk) * g_tail)

        # Explicit local defaults keep the static M48 captures defined
        # during lowering of the dynamic COMBINE region at other widths.
        quad_active = fx.Int32(0) != 0
        quad_bulk = fx.Int32(0)
        qe = fx.Int32(0)
        ql = fx.Int32(0)
        qshift = fx.Int32(0)
        qlo = fx.Int32(0)
        qend = fx.Int32(0)
        qhid = fx.Int32(0)
        qvis = fx.Int32(0)
        qbase = fx.Int32(0)
        qmore = fx.Int32(0)
        qv = 4  # W2 visits per CTA
        if const_expr(rotate_bulk):
            # A full grid of W13 work leaves the first `early` tickets
            # ahead by either one serial or one split task. Divide W2
            # into V (at first four) visits per CTA and give that group larger
            # jobs. 3*T - 256*V tiles use jobs of lengths 4+3. Each other
            # tile uses 3+2+2. All jobs still cover seven chunks.
            quad_active = (n_tiles >= 385) & (n_tiles <= 512)
            if const_expr(
                key.k2_entry
                and key.tp_ranks == 4
                and not key.shard_front
                and key.act_mode == "a8w4"
                and m_max == 48
                and not short_decode
                and not key.timeline
            ):
                # Two visits for 181..256 tiles, three for 257..384, four for 385..512. Keep V37 below 181.
                quad_active = (n_tiles >= 181) & (n_tiles <= 512)
                qv = uniform((n_tiles + 127) >> 7)
            quad_bulk = uniform(3 * n_tiles - qv * 256)
            qe = uniform(early)
            ql = uniform(BLOCKS - qe)
            qdelta = (serial_tasks == full_tasks).select(fx.Int32(5), fx.Int32(3))
            # Target excess over 3*V chunks per early CTA, rounded
            # collectively. The highest-cost tasks lead the packed list.
            qx = ((7 * n_tiles - qv * 768 + qdelta * ql) * qe + 128) >> 8
            qy = n_tiles - qv * qe
            qadj = (qy >= 0).select(
                (qx < 0).select(qy, fx.Int32(0)),
                fx.min(fx.Int32(0), fx.max(qy, (qy + qx) >> 1)),
            )
            qshift = uniform(
                fx.min(qv * ql, fx.max(fx.Int32(0), quad_bulk - qx + qadj))
            )
            total_g_tasks = uniform(
                quad_active.select(fx.Int32(qv * 256), total_g_tasks)
            )
            if const_expr(
                key.k2_entry
                and key.tp_ranks == 4
                and not key.shard_front
                and key.act_mode == "a8w4"
                and m_max == 48
                and not short_decode
                and not key.timeline
            ):
                # A serial W13 task gets its ready flag at the end of the CTA's
                # next serial task. With serial tasks only, the qhid tiles from
                # qlo on (last full round of the CTAs with one more task) are
                # ready one task later than the qvis tiles behind them. The job
                # list takes those qvis tiles first. Its first early job is
                # on tile 0.
                qser = (
                    quad_active
                    & (serial_tasks == full_tasks)
                    & (qe > 0)
                    & (n_tiles <= 341)
                )
                qlo = uniform(
                    qser.select(
                        (n_tiles < 256).select(fx.Int32(85), fx.Int32(170)), n_tiles
                    )
                )
                qend = uniform(
                    qser.select(
                        (n_tiles < 256).select(fx.Int32(170), fx.Int32(256)), n_tiles
                    )
                )
                qhid = uniform(qser.select(n_tiles - 85 - qlo, fx.Int32(0)))
                qvis = uniform(qend - qlo - qhid)
                # With two visits for all, some late CTAs get 3+3 chunks at 220..232
                # tiles. Give the early CTAs a third visit there: 256 + 256 + qe
                # jobs. The late CTAs then own the inner interval of the list,
                # the last ql jobs of three chunks and the first ql of two.
                qmore = uniform(
                    (qser & (n_tiles >= 220) & (n_tiles <= 232)).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                )
                quad_bulk = uniform(quad_bulk - qmore * qe)
                qshift = uniform((qmore != 0).select(quad_bulk + n_tiles - ql, qshift))
                total_g_tasks = uniform(total_g_tasks + qmore * qe)
                qbase = uniform(
                    (qser & (qshift < quad_bulk)).select(qshift, fx.Int32(0))
                )

        r_iq = rsrc(p_inter_q)
        r_is = rsrc(p_inter_s)
        v4_per_pick = inter_q_i32_per_pick // 4  # 48 (a8w4) or 24 (a4w4)
        n_iq_it = (ptile * v4_per_pick + THREADS - 1) // THREADS

        w2_plan = bool(
            W2_PLAN
            and short_decode
            and key.k2_entry
            and use_dn_ticket
            and ws_on
            and not rotate_bulk
            and not DN_DYN
        )
        assert w2_plan or not (W2_PLAN and short_decode and key.k2_entry), (
            "W2_PLAN needs WS_TDM=1 and no DN_DYN"
        )
        two_r = bool(W13_2R and short_decode and key.k2_entry)
        assert w2_plan or not two_r, "W13_2R needs W2_PLAN"
        pl_on = n_tiles >= 72
        tr_on = (n_tiles >= 43) & (n_tiles <= 71)

        w2_even = (
            WD_EVEN
            if wd and use_dn_ticket and (m_max == 32 or (m_max == 16 and WD_EV16))
            else 0
        )
        ev_on = (n_tiles >= 140) & (
            n_tiles <= 512
        )  # slot_of covers all plans up to 512 tiles
        if const_expr(m_max == 16):
            ev_on = ev_on & (ug_nosplit == 0)
        ev_slot = fx.Int32(0)
        ev_regs, ev_y = [], fx.Int32(0)
        if const_expr(w2_even):
            # Lanes in the order in which they end W13. The first ev_nx have one W13 task less.
            ev_ser = full_tasks == serial_tasks
            ev_nx = uniform(
                (0 - ev_ser.select(full_tasks, (full_tasks - serial_tasks) * 2))
                & (BLOCKS - 1)
            )
            ev_beta = uniform(ev_ser.select(fx.Int32(WD_BETA), fx.Int32(WD_BETA2)))
            ev_rest = n_tiles * 7 - ev_beta * ev_nx
            ev_y = uniform(ev_rest >> 8)
            ev_rem = ev_rest & (BLOCKS - 1)
            ev_nh = fx.min(ev_rem, ev_nx)
            ev_regs = [
                (uniform(ev_nh), uniform(ev_y + ev_beta + 1)),
                (uniform(ev_nx - ev_nh), uniform(ev_y + ev_beta)),
                (uniform(ev_rem - ev_nh), uniform(ev_y + 1)),
            ]

        def decode_dn_task(gt):
            if const_expr(w2_even):
                # gt counts chunks and total_g_tasks is the end of this lane's range. A job is at most four chunks of one tile.
                o_tl, o_cs, o_ce = decode_dn_task0(gt)
                p_tl = (gt * 9363) >> 16
                p_cs = gt - p_tl * 7
                p_ce = fx.min(
                    fx.min(fx.Int32(7), p_cs + 4), p_cs + (total_g_tasks - gt)
                )
                return (
                    uniform(ev_on.select(p_tl, o_tl)),
                    uniform(ev_on.select(p_cs, o_cs)),
                    uniform(ev_on.select(p_ce, o_ce)),
                )
            if const_expr(w2_plan):
                o_tl, o_cs, o_ce = decode_dn_task0(gt)
                p_tl = (gt * 9363) >> 16
                p_cs = gt - p_tl * 7
                p_ce = fx.min(fx.Int32(7), p_cs + (total_g_tasks - gt))
                if const_expr(two_r):
                    p_ce = pl_on.select(
                        p_ce, fx.min(fx.Int32(7), p_cs + tr_run(gt, n_tiles))
                    )
                    p_on = pl_on | tr_on
                    return (
                        uniform(p_on.select(p_tl, o_tl)),
                        uniform(p_on.select(p_cs, o_cs)),
                        uniform(p_on.select(p_ce, o_ce)),
                    )
                return (
                    uniform(pl_on.select(p_tl, o_tl)),
                    uniform(pl_on.select(p_cs, o_cs)),
                    uniform(pl_on.select(p_ce, o_ce)),
                )
            return decode_dn_task0(gt)

        def decode_dn_task0(gt):
            is_blk = gt < bulk_tasks
            if const_expr(use_dn_ticket):
                blk_tl = gt >> 1
                if const_expr(rotate_bulk):
                    # Alternate the four- and three-chunk jobs every 256 tasks.
                    blk_cs = ((gt ^ (gt >> 8)) & 1) * 4
                else:
                    blk_cs = (gt & 1) * 4
                blk_ce = fx.min(blk_cs + 4, fx.Int32(7))
                if const_expr(short_decode):
                    ord_hi = n_tiles >= 103
                    ord_second = gt >= n_bulk
                    blk_tl = ord_hi.select(ord_second.select(gt - n_bulk, gt), blk_tl)
                    blk_cs = ord_hi.select(
                        ord_second.select(fx.Int32(4), fx.Int32(0)), blk_cs
                    )
                    blk_ce = ord_hi.select(
                        ord_second.select(fx.Int32(7), fx.Int32(4)), blk_ce
                    )
                rem_t = fx.max(gt - bulk_tasks, fx.Int32(0))
                dquot = (rem_t * g_recip) >> 16
                t_tl = n_bulk + dquot
                t_sub = rem_t - dquot * g_tail
            else:
                blk_tl = (g_bulk == 1).select(gt, gt >> 1)
                blk_sub = gt & 1
                blk_cs = (g_bulk == 1).select(fx.Int32(0), blk_sub * 4)
                blk_ce = (g_bulk == 1).select(
                    fx.Int32(DOWN_CHUNKS),
                    fx.min(blk_sub * 4 + 4, fx.Int32(DOWN_CHUNKS)),
                )
                rem_t = fx.max(gt - bulk_tasks, fx.Int32(0))
                t_tl = n_bulk + rem_t // g_tail
                t_sub = rem_t % g_tail
            c3_s = (t_sub == 0).select(
                fx.Int32(0), (t_sub == 1).select(fx.Int32(3), fx.Int32(5))
            )
            c3_e = (t_sub == 0).select(
                fx.Int32(3), (t_sub == 1).select(fx.Int32(5), fx.Int32(7))
            )
            t_cs = (g_tail == 1).select(
                fx.Int32(0),
                (g_tail == 2).select(t_sub * 4, (g_tail == 3).select(c3_s, t_sub)),
            )
            t_ce = (g_tail == 1).select(
                fx.Int32(DOWN_CHUNKS),
                (g_tail == 2).select(
                    fx.min(t_sub * 4 + 4, fx.Int32(DOWN_CHUNKS)),
                    (g_tail == 3).select(c3_e, t_sub + 1),
                ),
            )
            out_tl = is_blk.select(blk_tl, t_tl)
            out_cs = is_blk.select(blk_cs, t_cs)
            out_ce = is_blk.select(blk_ce, t_ce)
            if const_expr(rotate_bulk):
                qrow = gt >> 8
                qid = gt & 255
                qfront = qid < qe
                qwidth = qfront.select(qe, ql)
                qcol = qfront.select(qid, qid - qe)
                qcol = (qrow == qv - 1).select(qwidth - 1 - qcol, qcol)
                qr = qrow * qwidth + qcol
                # The early group uses a contiguous interval of the
                # width-sorted task list. Other CTAs fill both ends.
                qinner = qfront
                qwid = qe
                if const_expr(
                    key.k2_entry
                    and key.tp_ranks == 4
                    and not key.shard_front
                    and key.act_mode == "a8w4"
                    and m_max == 48
                    and not short_decode
                    and not key.timeline
                ):
                    qinner = (qfront.select(fx.Int32(1), fx.Int32(0)) ^ qmore) != 0
                    qwid = (qmore != 0).select(ql, qe)
                seq = qinner.select(
                    qr + qshift, (qr >= qshift).select(qr + qwid * qv, qr)
                )
                is4 = seq < quad_bulk
                is3 = seq < quad_bulk + n_tiles
                pair = seq - quad_bulk - n_tiles
                qtl = is4.select(
                    seq, is3.select(seq - quad_bulk, quad_bulk + (pair >> 1))
                )
                qcs = is4.select(
                    fx.Int32(0),
                    is3.select(
                        (seq < 2 * quad_bulk).select(fx.Int32(4), fx.Int32(0)),
                        3 + 2 * (pair & 1),
                    ),
                )
                qce = qcs + is4.select(
                    fx.Int32(4), is3.select(fx.Int32(3), fx.Int32(2))
                )
                if const_expr(
                    key.k2_entry
                    and key.tp_ranks == 4
                    and not key.shard_front
                    and key.act_mode == "a8w4"
                    and m_max == 48
                    and not short_decode
                    and not key.timeline
                ):
                    qtl = qtl - qbase
                    qtl = (qtl < 0).select(qtl + n_tiles, qtl)
                    qtl = ((qtl >= qlo) & (qtl < qend)).select(
                        (qtl < qlo + qvis).select(qtl + qhid, qtl - qvis), qtl
                    )
                out_tl = quad_active.select(qtl, out_tl)
                out_cs = quad_active.select(qcs, out_cs)
                out_ce = quad_active.select(qce, out_ce)
            return uniform(out_tl), uniform(out_cs), uniform(out_ce)

        def load_dn_piece(r_w, r_ws, v_lw, v_lsc, ks_i: int, part: int):
            # Two adjacent 128-byte halves each for first and second stripe,
            # plus one packed scale word per lane.
            if const_expr(part == 4):
                return fx.Int32(
                    bo.buffer_load(
                        r_ws,
                        v_lsc + ks_i * 32,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=cpol_w,
                    )
                )
            else:
                k_part = ks_i * 256 + (part // 2) * 1536 + (part % 2) * 128
                return Vec(
                    bo.buffer_load(
                        r_w,
                        v_lw + k_part,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=cpol_w,
                    )
                )

        def load_w2_ks(r_w, r_ws, v_lw, v_lsc, ks_i: int):
            k_i32 = ks_i * 256
            w0_lo = Vec(
                bo.buffer_load(
                    r_w, v_lw + k_i32, vec_width=4, dtype=T.i32, cache_modifier=cpol_w
                )
            )
            w0_hi = Vec(
                bo.buffer_load(
                    r_w,
                    v_lw + (k_i32 + 128),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cpol_w,
                )
            )
            w1_lo = Vec(
                bo.buffer_load(
                    r_w,
                    v_lw + (1536 + k_i32),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cpol_w,
                )
            )
            w1_hi = Vec(
                bo.buffer_load(
                    r_w,
                    v_lw + (1536 + k_i32 + 128),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cpol_w,
                )
            )
            sc_v = fx.Int32(
                bo.buffer_load(
                    r_ws,
                    v_lsc + ks_i * 32,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=cpol_w,
                )
            )
            return w0_lo, w0_hi, w1_lo, w1_hi, sc_v

        dn_early = DN_EARLY if short_decode and key.k2_entry else 0
        dn_chain = DN_CHAIN if short_decode else 0
        dn_null = (DN_NULL or DN_CHAIN) if short_decode else 0
        dn_first = fx.Int32(0)
        dn_has_ug = fx.Int32(0)
        dn_rs = fx.Int32(0)
        dn_rp = fx.Int32(0)
        dn_e = fx.Int32(0)
        dn_cs = fx.Int32(0)
        dn_live = fx.Int32(0)
        dn_ser = fx.Int32(0)
        d_buf = []

        def dn_rsrcs(e_v, cs_v, live):
            sr_f = uniform(cs_v * WAVES + wave)
            w2_f = (
                w2_ptr
                + fx.Int64(e_v) * fx.Int64(224 * 6144)
                + fx.Int64(2 * sr_f) * fx.Int64(1536 * 4)
            )
            w2s_f = (
                w2s_ptr
                + fx.Int64(e_v) * fx.Int64(112 * W2_K128 * 128)
                + fx.Int64(sr_f) * fx.Int64(W2_K128 * 128)
            )
            return prefetch_rsrc(w2_f, live), prefetch_rsrc(w2s_f, live)

        def load_route_w():
            # One pair per lane of waves 8..15, no wait. Lanes past the picks read out of range.
            in_r = (tid >= 256) & (tid < 256 + m_rt * TOPK)
            v = Vec(
                bo.buffer_load(
                    rsrc_bounded(p_route_rdy, lay["route_rdy"][1]),
                    in_r.select(tid * 2, fx.Int32(0x10000000)),
                    vec_width=2,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            return v[0], v[1]

        ws = ws_on
        dn_tdm = dn_tdm_on and not ws
        dn_sc = [fx.Int32(0) for _ in range_constexpr(W2_K128)]
        dn_lds_on = fx.Int32(0)
        dn_go = fx.Int32(0)
        dn_go_ser = fx.Int32(0)

        def dn_tdm_issue(e_v, cs_v):
            # Rows 2*sr and 2*sr+1 of one expert: all six K-steps of this wave. The scales stay in registers.
            sr_f = uniform(cs_v * WAVES + wave)
            tdm_load(
                tdm_group0(
                    fx.Int32(fx.ptrtoint(dnw_ptr)) + wave * (3072 * 4),
                    w2_ptr
                    + fx.Int64(e_v) * fx.Int64(224 * 6144)
                    + fx.Int64(2 * sr_f) * fx.Int64(1536 * 4),
                ),
                tdm_group1_padded(1536, 2, 4, stride=1536),
                cache_policy=cpol_w,
            )

        def dn_scales(e_v, cs_v, live):
            sr_f = uniform(cs_v * WAVES + wave)
            rs_x = prefetch_rsrc(
                w2s_ptr
                + fx.Int64(e_v) * fx.Int64(112 * W2_K128 * 128)
                + fx.Int64(sr_f) * fx.Int64(W2_K128 * 128),
                live,
            )
            v_lsc_x = opaque_vgpr(lane, 31)
            return [
                fx.Int32(
                    bo.buffer_load(
                        rs_x,
                        v_lsc_x + ks_i * 32,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=cpol_w,
                    )
                )
                for ks_i in range_constexpr(W2_K128)
            ]

        def dn_lds_piece(ks_i: int, part: int):
            off = (
                wave * 3072
                + (part // 2) * 1536
                + ks_i * 256
                + (part % 2) * 128
                + kh * 64
                + lane16 * 4
            )
            return Vec(fx.ptr_load(dnw_ptr + off, result_type=T.vec(4, T.i32)))

        ws_ring = [fx.Int32(0), fx.Int32(1), fx.Int32(2)]  # slot order from here on
        ws_sc = [
            fx.Int32(0) for _ in range_constexpr(14)
        ]  # weight scales of a split W13 task
        ws_started = fx.Int32(
            0
        )  # 1: that task's first three slots are in flight already
        ws_dn_src = fx.Int64(0)
        ws_sp_src = fx.Int64(0)
        ws_sp_scs = fx.Int64(0)
        nx_live = fx.Int32(
            0
        )  # what follows a serial W13 task on this lane: split task or first W2 chunk
        nx_stride = fx.Int32(1536)
        nx_src = fx.Int64(0)

        def ws_piece(pos, kk: int, part: int):
            off = (
                (wave * 3 + pos) * 1024
                + (part // 2) * 512
                + kk * 256
                + (part % 2) * 128
                + kh * 64
                + lane16 * 4
            )
            return Vec(fx.ptr_load(dnw_ptr + off, result_type=T.vec(4, T.i32)))

        def ws_wait(j: int, n: int, live):
            # Slot j of n is needed. Younger slots in flight: the rest of this stage, then the next one's if live.
            if const_expr(j <= n - 3):
                tdm_wait(2)
            else:
                if live != 0:
                    tdm_wait(2)
                else:
                    tdm_wait(n - 1 - j)

        def ws_scales(addr, live, count: int):
            rs_x = prefetch_rsrc(addr, live)
            v_x = opaque_vgpr(lane, 31)
            return [
                fx.Int32(
                    bo.buffer_load(
                        rs_x,
                        v_x + i * 32,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=cpol_w,
                    )
                )
                for i in range_constexpr(count)
            ]

        def ws_w2_src(e_v, cs_v):
            return (
                w2_ptr
                + fx.Int64(e_v) * fx.Int64(224 * 6144)
                + fx.Int64(2 * uniform(cs_v * WAVES + wave)) * fx.Int64(1536 * 4)
            )

        dn_total = uniform(n_tiles * 7) if dn_dyn else fx.Int32(0)
        dn_q = fx.Int32(0)
        dn_r = fx.Int32(0)
        dn_tl = fx.Int32(0)

        def dn_claim():
            r = fx.Int32(0)
            if tid == 0:
                r = _atomic_add_dev_i32(p_dn_ctr, 1)
            return r

        def dn_claim_put(r, seq):
            # The claim's answer goes to the other waves with its number, so an old one is never taken.
            if tid == 0:
                if r == dn_total + (BLOCKS - 1):
                    bo.buffer_store(
                        fx.Int32(0), rsrc(p_dn_ctr), 0, cache_modifier=CPOL_DEV
                    )
                fx.ptr_store(
                    (fx.Int32(seq) << 16) | fx.min(r, dn_total),
                    rl.dncl.ptr + (fx.Int32(seq) & 1),
                )

        def dn_get(seq):
            def _ld():
                v = fx.Int32(
                    fx.generic_load(
                        rl.dncl.ptr + (fx.Int32(seq) & 1),
                        dtype=fx.Int32,
                        volatile=True,
                        memory_order=fx.AtomicOrdering.Monotonic,
                        syncscope=fx.rocdl.SyncScope.WorkgroupOneAs,
                    )
                )
                return Vec.from_elements([v, v], fx.Int32)

            def _pend(v):
                return (v[0] >> 16) != fx.Int32(seq)

            v = _spin_bounded(_ld, _pend, health_ptr, 6, fx.Int32(seq), gen)
            return uniform(v[0] & fx.Int32(0xFFFF))

        def dn_bind(q):
            # job -> live, expert tile, chunk, expert
            live = uniform((q < dn_total).select(fx.Int32(1), fx.Int32(0)))
            qc = fx.min(q, dn_total - 1)
            tl = uniform((qc * 9363) >> 16)
            return (
                live,
                tl,
                uniform(qc - tl * 7),
                uniform(fx.ptr_load(rl.tile_expert.ptr + tl)),
            )

        pl_slot = fx.Int32(0)
        if const_expr(dn_early or dn_tdm or ws):
            # The first W2 job follows from the lane alone, so its weights can load during W13.
            if const_expr(not dn_dyn):
                dn_first = uniform(
                    (
                        xcd_bid
                        - (short_mix != 0).select(
                            serial_tasks, full_tasks * 2 - serial_tasks
                        )
                    )
                    & (BLOCKS - 1)
                )
                if const_expr(ug_head):
                    # 74..80: all E=256-3T idle groups own a three-chunk
                    # job, then serial lanes 96..95+T-E take the rest.
                    step_s = (xcd_bid < 96).select(xcd_bid + 160, dn_first - 96)
                    step_q = (xcd_bid < serial_tasks).select(step_s, dn_first)
                    step_j = step_q - n_tiles
                    step_p = 3 * (step_j >> 1) + 1 + (step_j & 1)
                    step_g = (step_q < n_tiles).select(
                        3 * step_q, (step_q < 3 * n_tiles).select(step_p, step_q)
                    )
                    dn_first = uniform(
                        ((n_tiles >= 74) & (n_tiles <= 80)).select(step_g, dn_first)
                    )
                    # 65..71: move slower serial lanes 0..31 to the last
                    # 32 slots. The split cohort retains every original job.
                    step_slot = (xcd_bid < 32).select(xcd_bid + 224, dn_first - 32)
                    step_run = (
                        (n_tiles >= 65) & (n_tiles <= 71) & (xcd_bid < serial_tasks)
                    )
                    dn_first = uniform(step_run.select(step_slot, dn_first))
                if const_expr(w2_plan):
                    # This lane's own range takes the place of the common job list.
                    pl_slot = uniform(dn_first)
                    if const_expr(W2_PLAN == 2):
                        # 72..85 experts: serial lanes in the order 80, 81, .., 3T-1, 0, .., 79 behind the lanes without W13
                        pl_x = (xcd_bid >= 80).select(
                            xcd_bid - 80, xcd_bid - 80 + full_tasks
                        )
                        pl_mv = (
                            (n_tiles >= 72) & (n_tiles <= 85) & (xcd_bid < full_tasks)
                        )
                        pl_slot = uniform(
                            pl_mv.select(256 - full_tasks + pl_x, pl_slot)
                        )
                        dn_first = uniform(pl_slot)
                    pl_a, pl_b = w2_plan_range(dn_first, n_tiles)
                    if const_expr(two_r):
                        dn_first = uniform(
                            tr_on.select(tr_first(pl_slot, n_tiles), dn_first)
                        )
                    dn_first = uniform(pl_on.select(pl_a, dn_first))
                    total_g_tasks = uniform(pl_on.select(pl_b, total_g_tasks))
                dn_tl, dn_cs, _ = decode_dn_task(
                    uniform(fx.min(dn_first, total_g_tasks - 1))
                )
                dn_e = uniform(fx.ptr_load(rl.tile_expert.ptr + dn_tl))
                dn_live = uniform(
                    (dn_first < total_g_tasks).select(fx.Int32(1), fx.Int32(0))
                )
            dn_sl = (short_mix != 0).select(
                (xcd_bid - serial_tasks) & (BLOCKS - 1), xcd_bid
            )
            dn_split = uniform(
                (dn_sl < (full_tasks - serial_tasks) * 2).select(
                    fx.Int32(1), fx.Int32(0)
                )
            )
            dn_has_ug = uniform((xcd_bid < serial_tasks).select(fx.Int32(1), dn_split))
            # A lane with both W13 task kinds loads W2 at the end of the second one.
            dn_ser = uniform(dn_live & (fx.Int32(1) - dn_split))
            if const_expr(dn_early):
                d_buf = [
                    [Vec.filled(4, 0, fx.Int32) for _ in range_constexpr(4)]
                    + [fx.Int32(0)]
                    for _ in range_constexpr(dn_pre)
                ]
            if const_expr(ws):
                ws_dn_src = ws_w2_src(dn_e, dn_cs)
                if const_expr(warm_on & 2):
                    if wave == 3:
                        # 32 lines, 28 KiB apart, all inside the 8 x 16 x 7,168 B that 8 rows use
                        warm_line(
                            (p_y2_inv if dn_inv else p_y2)
                            + fx.Int64(lane * 28672 + (bid % 64) * 128)
                        )
                # The split W13 task of this lane, if any.
                sp_task = uniform(
                    (serial_begin == 0).select(serial_tasks * 2, fx.Int32(0)) + dn_sl
                )
                sp_task = uniform(fx.min(sp_task, full_tasks * 2 - 1))
                sp_e = uniform(fx.ptr_load(rl.tile_expert.ptr + sp_task // UG_N_BLOCKS))
                sp_sr = uniform((sp_task % UG_N_BLOCKS) * 8 + wave % 8)
                ws_sp_src = (
                    w13_ptr
                    + fx.Int64(sp_e) * fx.Int64(96 * 7168 * 4)
                    + fx.Int64(2 * sp_sr) * fx.Int64(7168 * 4)
                    + fx.Int64(uniform(wave // 8)) * fx.Int64(14 * 1024)
                )
                ws_sp_scs = (
                    w13s_ptr
                    + fx.Int64(sp_e) * fx.Int64(48 * W13_K128 * 128)
                    + fx.Int64(sp_sr) * fx.Int64(W13_K128 * 128)
                    + fx.Int64(uniform(wave // 8)) * fx.Int64(14 * 128)
                )
            if const_expr(dn_tdm):
                # Up to 73 experts every W2 job covers one chunk.
                dn_lds_on = uniform(
                    (n_tiles <= DN_TDM_MAX).select(fx.Int32(1), fx.Int32(0))
                )
                dn_go = uniform(dn_live & dn_lds_on)
                dn_go_ser = uniform(dn_ser & dn_lds_on)

        if serial_tasks > 0:
            # 16 N-waves x 1 K-wave (UG_BN=512, 3 chunks/tile, 28 continuous K-steps, 0 K-red!)
            UG_NS_BLOCKS = 3
            total_ug_ns = serial_end
            ns_mx_loc = uniform(wave // 2)  # 0..7
            ns_mx_half = uniform(wave % 2)  # 0 or 1
            ug_lane = (
                xcd_bid
                if mixed_ug
                else uniform((total_ug_ns >= BLOCKS).select(xcd_bid, bid))
            )
            ug_task = uniform(serial_begin + ug_lane)
            if ug_task < total_ug_ns:
                tl0 = uniform(ug_task // UG_NS_BLOCKS)
                nb0 = uniform(ug_task % UG_NS_BLOCKS)
                e0 = uniform(fx.ptr_load(rl.tile_expert.ptr + tl0))
                sr0 = uniform(nb0 * WAVES + wave)
                rw0 = rsrc(
                    w13_ptr
                    + fx.Int64(e0) * fx.Int64(96 * 7168 * 4)
                    + fx.Int64(2 * sr0) * fx.Int64(7168 * 4)
                )
                rws0 = rsrc(
                    w13s_ptr
                    + fx.Int64(e0) * fx.Int64(48 * W13_K128 * 128)
                    + fx.Int64(sr0) * fx.Int64(W13_K128 * 128)
                )
                v_lw_ns0 = opaque_vgpr(kh * 64 + lane16 * 4, 255)
                v_lsc_ns0 = opaque_vgpr(lane, 31)
                ws_src = (
                    w13_ptr
                    + fx.Int64(e0) * fx.Int64(96 * 7168 * 4)
                    + fx.Int64(2 * sr0) * fx.Int64(7168 * 4)
                )
                ws_sc28 = []
                u_buf = []
                if const_expr(ws):
                    if const_expr(not ug_head):
                        for m in range_constexpr(ids1 if ids1 else 3):
                            ws_issue(ws_ring[m], ws_src + fx.Int64(m * 2048), 7168)
                    if const_expr(ids1):
                        # A wave that still has to watch the latent flags loads its scales afterwards, or its polls would queue behind them.
                        ws_sc28 = [fx.Int32(0) for _ in range_constexpr(W13_K128)]
                        if (wave != LAT_WAVE) | (lat_early != 0):
                            ws_sc28 = [
                                fx.Int32(
                                    bo.buffer_load(
                                        rws0,
                                        v_lsc_ns0 + i * 32,
                                        vec_width=1,
                                        dtype=T.i32,
                                        cache_modifier=cpol_w,
                                    )
                                )
                                for i in range_constexpr(W13_K128)
                            ]
                    else:
                        ws_sc28 = [
                            fx.Int32(
                                bo.buffer_load(
                                    rws0,
                                    v_lsc_ns0 + i * 32,
                                    vec_width=1,
                                    dtype=T.i32,
                                    cache_modifier=cpol_w,
                                )
                            )
                            for i in range_constexpr(W13_K128)
                        ]
                else:
                    u_buf = [
                        list(load_ug_ks_for(rw0, rws0, v_lw_ns0, v_lsc_ns0, s))
                        for s in range_constexpr(ug_pre)
                    ]
                rocdl.sched_barrier(0)
                if const_expr(ws):
                    _finish_route_ws(
                        lambda: [
                            ws_issue(ws_ring[m], ws_src + fx.Int64(m * 2048), 7168)
                            for m in range(ids1, 3)
                        ]
                    )
                    if const_expr(ids1):
                        if (wave == LAT_WAVE) & (lat_early == 0):
                            ws_sc28 = [
                                fx.Int32(
                                    bo.buffer_load(
                                        rws0,
                                        v_lsc_ns0 + i * 32,
                                        vec_width=1,
                                        dtype=T.i32,
                                        cache_modifier=cpol_w,
                                    )
                                )
                                for i in range_constexpr(W13_K128)
                            ]
                else:
                    _finish_route()
                if const_expr(ws):
                    nx_live = uniform(dn_split | dn_live)
                    nx_stride = uniform(
                        (dn_split != 0).select(fx.Int32(7168), fx.Int32(1536))
                    )
                    nx_src = (dn_split != 0).select(ws_sp_src, ws_dn_src)
                ug_par = fx.Int32(0)
                first_ug = ug_task
                has_prev_tl = fx.Int32(0)

                while ug_task < total_ug_ns:
                    nxt_ug = uniform(ug_task + BLOCKS)
                    f_ug = (nxt_ug < total_ug_ns).select(nxt_ug, ug_task)

                    tl_idx = uniform(ug_task // UG_NS_BLOCKS)
                    nb_idx = uniform(ug_task % UG_NS_BLOCKS)
                    e_id = uniform(fx.ptr_load(rl.tile_expert.ptr + tl_idx))
                    p0 = uniform(fx.ptr_load(rl.tile_first.ptr + tl_idx))
                    cnt = uniform(fx.ptr_load(rl.tile_cnt.ptr + tl_idx))
                    has_m1 = uniform((cnt > 16).select(fx.Int32(1), fx.Int32(0)))

                    p_cl0 = p0 + fx.min(lane16, cnt - 1)
                    pick_idx0 = fx.ptr_load(rl.order.ptr + p_cl0)
                    t_lane0 = pick_idx0 // TOPK
                    live0 = lane16 < cnt
                    if const_expr(m_subs == 2):
                        p_cl1 = p0 + fx.min(lane16 + 16, cnt - 1)
                        pick_idx1 = fx.ptr_load(rl.order.ptr + p_cl1)
                        t_lane1 = pick_idx1 // TOPK
                        live1 = (lane16 + 16) < cnt
                    else:
                        pick_idx1 = pick_idx0
                        t_lane1 = t_lane0
                        live1 = live0

                    sr = uniform(nb_idx * WAVES + wave)
                    r_w13_e = rsrc(
                        w13_ptr
                        + fx.Int64(e_id) * fx.Int64(96 * 7168 * 4)
                        + fx.Int64(2 * sr) * fx.Int64(7168 * 4)
                    )
                    r_w13s_e = rsrc(
                        w13s_ptr
                        + fx.Int64(e_id) * fx.Int64(48 * W13_K128 * 128)
                        + fx.Int64(sr) * fx.Int64(W13_K128 * 128)
                    )

                    ntl_idx = uniform(f_ug // UG_NS_BLOCKS)
                    nnb_idx = uniform(f_ug % UG_NS_BLOCKS)
                    ne_id = uniform(fx.ptr_load(rl.tile_expert.ptr + ntl_idx))
                    nsr = uniform(nnb_idx * WAVES + wave)
                    next_live = nxt_ug < total_ug_ns
                    nr_w13 = prefetch_rsrc(
                        w13_ptr
                        + fx.Int64(ne_id) * fx.Int64(96 * 7168 * 4)
                        + fx.Int64(2 * nsr) * fx.Int64(7168 * 4),
                        next_live,
                    )
                    nr_w13s = prefetch_rsrc(
                        w13s_ptr
                        + fx.Int64(ne_id) * fx.Int64(48 * W13_K128 * 128)
                        + fx.Int64(nsr) * fx.Int64(W13_K128 * 128),
                        next_live,
                    )

                    acc = Vec.filled(16, 0.0, fx.Float32)
                    acc_m1 = Vec.filled(16, 0.0, fx.Float32)
                    acc0 = Vec.filled(8, 0.0, fx.Float32)
                    acc1 = Vec.filled(8, 0.0, fx.Float32)
                    acc0_m1 = Vec.filled(8, 0.0, fx.Float32)
                    acc1_m1 = Vec.filled(8, 0.0, fx.Float32)

                    v_lw_ns = opaque_vgpr(kh * 64 + lane16 * 4, 255)
                    v_lsc_ns = opaque_vgpr(lane, 31)
                    acc_lo = acc
                    acc0_lo = acc0
                    acc1_lo = acc1
                    serial_pair = []
                    for kl in range_constexpr(W13_K128):
                        if const_expr(mixed_ug and kl == 14):
                            acc_lo = acc
                            acc0_lo = acc0
                            acc1_lo = acc1
                            if ug_nosplit == 0:
                                acc = Vec.filled(16, 0.0, fx.Float32)
                                acc0 = Vec.filled(8, 0.0, fx.Float32)
                                acc1 = Vec.filled(8, 0.0, fx.Float32)
                        if const_expr(ws):
                            if const_expr(kl % 2 == 0):
                                rocdl.sched_barrier(0)
                                ws_wait(kl // 2, 14, nx_live)
                            if const_expr(ug_head and kl < 22):
                                if const_expr(kl % 2 == 0):
                                    # Both K steps leave LDS before the slot's next TDM.
                                    serial_pair = [
                                        ws_piece(ws_ring[(kl // 2) % 3], j // 4, j % 4)
                                        for j in range_constexpr(8)
                                    ]
                                    rocdl.sched_barrier(0)
                                    rocdl.s_wait_dscnt(0)
                                    ws_issue(
                                        ws_ring[(kl // 2) % 3],
                                        ws_src + fx.Int64((kl // 2 + 3) * 2048),
                                        7168,
                                    )
                                serial_w = [
                                    serial_pair[(kl % 2) * 4 + j]
                                    for j in range_constexpr(4)
                                ]
                            else:
                                serial_w = [
                                    ws_piece(ws_ring[(kl // 2) % 3], kl % 2, j)
                                    for j in range_constexpr(4)
                                ]
                            acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1 = ug_wmma_step(
                                kl,
                                serial_w[0],
                                serial_w[1],
                                serial_w[2],
                                serial_w[3],
                                ws_sc28[kl],
                                t_lane0,
                                t_lane1,
                                has_m1,
                                acc,
                                acc_m1,
                                acc0,
                                acc1,
                                acc0_m1,
                                acc1_m1,
                            )
                            if const_expr(dn_dyn and kl == 17):
                                if dn_split == 0:
                                    dn_r = dn_claim()
                            if const_expr(dn_dyn and kl == 20):
                                if dn_split == 0:
                                    dn_claim_put(dn_r, fx.Int32(1))
                            if const_expr(kl == 21):
                                # The next stage's scales and the route weights, without waiting for them.
                                rocdl.sched_barrier(0)
                                if const_expr(dn_dyn):
                                    if dn_split == 0:
                                        dn_q = dn_get(fx.Int32(1))
                                        dn_live, dn_tl, dn_cs, dn_e = dn_bind(dn_q)
                                        nx_live = uniform(dn_live)
                                        nx_src = ws_w2_src(dn_e, dn_cs)
                                        dn_ser = uniform(dn_live)
                                dn_rs, dn_rp = load_route_w()
                                ws_sc = ws_scales(ws_sp_scs, dn_split != 0, 14)
                                dn_sc = dn_scales(dn_e, dn_cs, dn_ser != 0)
                                ws_started = uniform(dn_split)
                            if const_expr(kl % 2 == 1 and (not ug_head or kl >= 22)):
                                rocdl.sched_barrier(0)
                                rocdl.s_wait_dscnt(0)
                                if const_expr(kl // 2 + 3 < 14):
                                    ws_issue(
                                        ws_ring[(kl // 2) % 3],
                                        ws_src + fx.Int64((kl // 2 + 3) * 2048),
                                        7168,
                                    )
                                else:
                                    if nx_live != 0:
                                        ws_issue(
                                            ws_ring[(kl // 2) % 3],
                                            nx_src + fx.Int64((kl // 2 - 11) * 2048),
                                            nx_stride,
                                        )
                        elif const_expr(use_dn_ticket):
                            slot = kl % ug_pre
                            w0_lo, w0_hi, w1_lo, w1_hi, sc_v = u_buf[slot]

                            if const_expr(kl + ug_pre < W13_K128):
                                u_buf[slot] = list(
                                    load_ug_ks_for(
                                        r_w13_e,
                                        r_w13s_e,
                                        v_lw_ns,
                                        v_lsc_ns,
                                        kl + ug_pre,
                                    )
                                )
                            elif const_expr(not short_decode):
                                u_buf[slot] = list(
                                    load_ug_ks_for(
                                        nr_w13,
                                        nr_w13s,
                                        v_lw_ns,
                                        v_lsc_ns,
                                        kl - (W13_K128 - ug_pre),
                                    )
                                )
                            elif const_expr(
                                dn_early and kl + ug_pre - W13_K128 < dn_pre
                            ):
                                if const_expr(kl + ug_pre == W13_K128):
                                    dn_rs, dn_rp = load_route_w()
                                    r_fs, rs_fs = dn_rsrcs(dn_e, dn_cs, dn_ser != 0)
                                d_buf[kl + ug_pre - W13_K128] = list(
                                    load_w2_ks(
                                        r_fs,
                                        rs_fs,
                                        v_lw_ns,
                                        v_lsc_ns,
                                        kl + ug_pre - W13_K128,
                                    )
                                )
                            acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1 = ug_wmma_step(
                                kl,
                                w0_lo,
                                w0_hi,
                                w1_lo,
                                w1_hi,
                                sc_v,
                                t_lane0,
                                t_lane1,
                                has_m1,
                                acc,
                                acc_m1,
                                acc0,
                                acc1,
                                acc0_m1,
                                acc1_m1,
                            )
                            if const_expr(dn_tdm and kl == DN_TDM_AT + 14):
                                rocdl.sched_barrier(0)
                                dn_rs, dn_rp = load_route_w()
                                dn_sc = dn_scales(dn_e, dn_cs, dn_go_ser != 0)
                                if dn_go_ser != 0:
                                    dn_tdm_issue(dn_e, dn_cs)
                            if const_expr(kl % ug_pre == ug_pre - 1):
                                rocdl.sched_barrier(0)

                        else:
                            slot = kl % ug_pre
                            w0_lo, w0_hi, w1_lo, w1_hi, sc_v = u_buf[slot]

                            acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1 = ug_wmma_step(
                                kl,
                                w0_lo,
                                w0_hi,
                                w1_lo,
                                w1_hi,
                                sc_v,
                                t_lane0,
                                t_lane1,
                                has_m1,
                                acc,
                                acc_m1,
                                acc0,
                                acc1,
                                acc0_m1,
                                acc1_m1,
                            )
                            if const_expr(kl + ug_pre < W13_K128):
                                u_buf[slot] = list(
                                    load_ug_ks_for(
                                        r_w13_e,
                                        r_w13s_e,
                                        v_lw_ns,
                                        v_lsc_ns,
                                        kl + ug_pre,
                                    )
                                )
                            elif const_expr(not short_decode):
                                u_buf[slot] = list(
                                    load_ug_ks_for(
                                        nr_w13,
                                        nr_w13s,
                                        v_lw_ns,
                                        v_lsc_ns,
                                        kl - (W13_K128 - ug_pre),
                                    )
                                )
                            if const_expr(kl % ug_pre == ug_pre - 1):
                                rocdl.sched_barrier(0)

                    if const_expr(mixed_ug):
                        if ug_nosplit == 0:
                            if const_expr(short_fp4):
                                acc = Vec.from_elements(
                                    [acc_lo[i] + acc[i] for i in range_constexpr(16)],
                                    fx.Float32,
                                )
                            acc0 = Vec.from_elements(
                                [acc0_lo[i] + acc0[i] for i in range_constexpr(8)],
                                fx.Float32,
                            )
                            acc1 = Vec.from_elements(
                                [acc1_lo[i] + acc1[i] for i in range_constexpr(8)],
                                fx.Float32,
                            )

                    # Rotate ring buffer so nxt 0..ug_pre-1 sit in u_buf[0..ug_pre-1]!
                    if const_expr(ws):
                        ws_ring = [ws_ring[2], ws_ring[0], ws_ring[1]]
                    else:
                        u_buf = [
                            u_buf[(W13_K128 - ug_pre + s) % ug_pre]
                            for s in range_constexpr(ug_pre)
                        ]
                    d_buf = [list(x) for x in d_buf]

                    def emit_ug_ns(
                        a_fp4, a_0, a_1, pk_i, is_live, par_i, do_sig_prev: bool
                    ):
                        am_base = par_i * (WAVES * WAVE_SIZE)
                        s_vals = []
                        if const_expr(is_fp4):
                            for i in range_constexpr(8):
                                s_vals.append(situ_f32(a_fp4[2 * i], a_fp4[2 * i + 1]))
                        else:
                            for i in range_constexpr(4):
                                s_vals.append(situ_f32(a_0[2 * i], a_0[2 * i + 1]))
                            for i in range_constexpr(4):
                                s_vals.append(situ_f32(a_1[2 * i], a_1[2 * i + 1]))
                        am_h = abs(s_vals[0])
                        for i in range_constexpr(1, 8):
                            am_h = fx.maxnumf(am_h, abs(s_vals[i]))
                        am_h = fx.maxnumf(am_h, am_h.shuffle_xor(16, WAVE_SIZE))
                        # Branchless store (0 exec_lo divergence -> 0 s_wait_xcnt before barrier!)
                        fx.ptr_store(
                            am_h, ul.amax.ptr + (am_base + wave * WAVE_SIZE + lane)
                        )
                        s_vec = Vec.from_elements(s_vals, fx.Float32)
                        if const_expr(do_sig_prev and not short_decode):
                            rocdl.s_wait_storecnt(0)
                        lds_barrier()
                        if const_expr(do_sig_prev and not short_decode):
                            if (has_prev_tl != 0) & (tid == 0):
                                mb_put_i32(
                                    p_ug_task_ready,
                                    (ug_task - BLOCKS) * (2 if mixed_ug else 1),
                                    fx.Int32(1),
                                    gen,
                                )
                        am0 = fx.ptr_load(
                            ul.amax.ptr
                            + (am_base + (ns_mx_loc * 2) * WAVE_SIZE + lane16)
                        )
                        am1 = fx.ptr_load(
                            ul.amax.ptr
                            + (am_base + (ns_mx_loc * 2 + 1) * WAVE_SIZE + lane16)
                        )
                        store_mx_inter(
                            s_vec,
                            am0,
                            am1,
                            nb_idx * 8 + ns_mx_loc,
                            ns_mx_half,
                            pk_i,
                            is_live,
                        )

                    if const_expr(is_fp4):
                        emit_ug_ns(
                            acc,
                            None,
                            None,
                            p_cl0 if use_dn_ticket else pick_idx0,
                            live0,
                            ug_par,
                            True,
                        )
                        if const_expr(m_subs == 2):
                            if has_m1 != 0:
                                emit_ug_ns(
                                    acc_m1,
                                    None,
                                    None,
                                    pick_idx1,
                                    live1,
                                    fx.Int32(1) - ug_par,
                                    False,
                                )
                    else:
                        emit_ug_ns(
                            None,
                            acc0,
                            acc1,
                            p_cl0 if use_dn_ticket else pick_idx0,
                            live0,
                            ug_par,
                            True,
                        )
                        if const_expr(m_subs == 2):
                            if has_m1 != 0:
                                emit_ug_ns(
                                    None,
                                    acc0_m1,
                                    acc1_m1,
                                    pick_idx1,
                                    live1,
                                    fx.Int32(1) - ug_par,
                                    False,
                                )

                    has_prev_tl = fx.Int32(1)
                    ug_task = total_ug_ns if short_decode else nxt_ug
                    ug_par = fx.Int32(1) - ug_par

                if const_expr(ug_tag):
                    lds_barrier()
                elif has_prev_tl != 0:
                    full_barrier()
                    if tid == 0:
                        last_ug = first_ug if short_decode else ug_task - BLOCKS
                        mb_put_i32(
                            p_ug_task_ready,
                            last_ug * (2 if mixed_ug else 1),
                            fx.Int32(1),
                            gen,
                        )
            elif const_expr(ids1):
                if dn_split != 0:
                    for m in range_constexpr(ids1):
                        ws_issue(ws_ring[m], ws_sp_src + fx.Int64(m * 2048), 7168)
                    if (wave != LAT_WAVE) | (lat_early != 0):
                        ws_sc = ws_scales(ws_sp_scs, fx.Int32(1) != 0, 14)
                    rocdl.sched_barrier(0)
                    _finish_route_ws(
                        lambda: [
                            ws_issue(ws_ring[m], ws_sp_src + fx.Int64(m * 2048), 7168)
                            for m in range(ids1, 3)
                        ]
                    )
                    if (wave == LAT_WAVE) & (lat_early == 0):
                        ws_sc = ws_scales(ws_sp_scs, fx.Int32(1) != 0, 14)
                    ws_started = fx.Int32(1)
                else:
                    _finish_route()
            else:
                _finish_route()
        if serial_tasks < full_tasks:
            # 8 N-waves x 2 K-waves (UG_BN=256, 6 chunks/tile, 14 K-steps -> saturates CUs at small U!)
            split_begin = uniform(
                (serial_begin == 0).select(serial_tasks * 2, fx.Int32(0))
            )
            split_count = uniform((full_tasks - serial_tasks) * 2)
            total_ug_tasks = uniform(split_begin + split_count)
            ug_wn = uniform(wave % 8)  # 0..7 -> 2 stripes = 1 scale super-row
            ug_wk = uniform(wave // 8)  # 0..1 -> K-half (0..13 or 14..27)
            ug_kbase = uniform(ug_wk * 14)
            mx_loc = uniform(ug_wn // 2)  # 0..3
            mx_half = uniform(ug_wn % 2)  # 0 or 1

            ug_lane = (
                xcd_bid
                if mixed_ug
                else uniform((split_count >= BLOCKS).select(xcd_bid, bid))
            )
            if const_expr(mixed_ug):
                ug_lane = uniform(
                    (short_mix != 0).select(
                        (ug_lane - serial_tasks) & (BLOCKS - 1), ug_lane
                    )
                )
            ug_task = uniform(split_begin + ug_lane)
            if ug_task < total_ug_tasks:
                tl0 = uniform(ug_task // UG_N_BLOCKS)
                nb0 = uniform(ug_task % UG_N_BLOCKS)
                e0 = uniform(fx.ptr_load(rl.tile_expert.ptr + tl0))
                sr0 = uniform(nb0 * 8 + ug_wn)
                rw0 = rsrc(
                    w13_ptr
                    + fx.Int64(e0) * fx.Int64(96 * 7168 * 4)
                    + fx.Int64(2 * sr0) * fx.Int64(7168 * 4)
                    + fx.Int64(ug_kbase) * fx.Int64(1024)
                )
                rws0 = rsrc(
                    w13s_ptr
                    + fx.Int64(e0) * fx.Int64(48 * W13_K128 * 128)
                    + fx.Int64(sr0) * fx.Int64(W13_K128 * 128)
                    + fx.Int64(ug_kbase) * fx.Int64(128)
                )
                v_lw_s0 = opaque_vgpr(kh * 64 + lane16 * 4, 255)
                v_lsc_s0 = opaque_vgpr(lane, 31)
                us_buf = []
                if const_expr(ws):
                    if ws_started == 0:
                        # IDS1: only without serial tasks, every other lane has started this task above
                        if const_expr(ug_head):
                            # Mixed 62..71 experts. These split jobs feed only other
                            # split W2 consumers. Give the longer serial jobs a head start.
                            if (
                                (short_mix != 0)
                                & (n_tiles >= 62)
                                & ((xcd_bid >> 5) == 6)
                            ):
                                _nap(1)
                        for m in range_constexpr(ids1 if ids1 else 3):
                            ws_issue(ws_ring[m], ws_sp_src + fx.Int64(m * 2048), 7168)
                        if const_expr(ids1):
                            if (wave != LAT_WAVE) | (lat_early != 0):
                                ws_sc = ws_scales(ws_sp_scs, fx.Int32(1) != 0, 14)
                        else:
                            ws_sc = ws_scales(ws_sp_scs, fx.Int32(1) != 0, 14)
                else:
                    us_buf = [
                        list(load_ug_ks_for(rw0, rws0, v_lw_s0, v_lsc_s0, s))
                        for s in range_constexpr(ug_pre)
                    ]
                rocdl.sched_barrier(0)
                if serial_tasks == 0:
                    if const_expr(ws):
                        _finish_route_ws(
                            lambda: [
                                ws_issue(
                                    ws_ring[m], ws_sp_src + fx.Int64(m * 2048), 7168
                                )
                                for m in range(ids1, 3)
                            ]
                        )
                        if const_expr(ids1):
                            if (wave == LAT_WAVE) & (lat_early == 0):
                                ws_sc = ws_scales(ws_sp_scs, fx.Int32(1) != 0, 14)
                    else:
                        _finish_route()
                ug_par = fx.Int32(0)
                first_ug = ug_task
                has_prev_tl = fx.Int32(0)

                while ug_task < total_ug_tasks:
                    nxt_ug = uniform(ug_task + BLOCKS)
                    f_ug = (nxt_ug < total_ug_tasks).select(nxt_ug, ug_task)

                    tl_idx = uniform(ug_task // UG_N_BLOCKS)
                    nb_idx = uniform(ug_task % UG_N_BLOCKS)
                    e_id = uniform(fx.ptr_load(rl.tile_expert.ptr + tl_idx))
                    p0 = uniform(fx.ptr_load(rl.tile_first.ptr + tl_idx))
                    cnt = uniform(fx.ptr_load(rl.tile_cnt.ptr + tl_idx))
                    has_m1 = uniform((cnt > 16).select(fx.Int32(1), fx.Int32(0)))

                    p_cl0 = p0 + fx.min(lane16, cnt - 1)
                    pick_idx0 = fx.ptr_load(rl.order.ptr + p_cl0)
                    t_lane0 = pick_idx0 // TOPK
                    live0 = lane16 < cnt
                    if const_expr(m_subs == 2):
                        p_cl1 = p0 + fx.min(lane16 + 16, cnt - 1)
                        pick_idx1 = fx.ptr_load(rl.order.ptr + p_cl1)
                        t_lane1 = pick_idx1 // TOPK
                        live1 = (lane16 + 16) < cnt
                    else:
                        pick_idx1 = pick_idx0
                        t_lane1 = t_lane0
                        live1 = live0

                    sr = uniform(nb_idx * 8 + ug_wn)
                    r_w13_e = rsrc(
                        w13_ptr
                        + fx.Int64(e_id) * fx.Int64(96 * 7168 * 4)
                        + fx.Int64(2 * sr) * fx.Int64(7168 * 4)
                        + fx.Int64(ug_kbase) * fx.Int64(1024)
                    )
                    r_w13s_e = rsrc(
                        w13s_ptr
                        + fx.Int64(e_id) * fx.Int64(48 * W13_K128 * 128)
                        + fx.Int64(sr) * fx.Int64(W13_K128 * 128)
                        + fx.Int64(ug_kbase) * fx.Int64(128)
                    )

                    ntl_idx = uniform(f_ug // UG_N_BLOCKS)
                    nnb_idx = uniform(f_ug % UG_N_BLOCKS)
                    ne_id = uniform(fx.ptr_load(rl.tile_expert.ptr + ntl_idx))
                    nsr = uniform(nnb_idx * 8 + ug_wn)
                    next_live = nxt_ug < total_ug_tasks
                    nr_w13 = prefetch_rsrc(
                        w13_ptr
                        + fx.Int64(ne_id) * fx.Int64(96 * 7168 * 4)
                        + fx.Int64(2 * nsr) * fx.Int64(7168 * 4)
                        + fx.Int64(ug_kbase) * fx.Int64(1024),
                        next_live,
                    )
                    nr_w13s = prefetch_rsrc(
                        w13s_ptr
                        + fx.Int64(ne_id) * fx.Int64(48 * W13_K128 * 128)
                        + fx.Int64(nsr) * fx.Int64(W13_K128 * 128)
                        + fx.Int64(ug_kbase) * fx.Int64(128),
                        next_live,
                    )

                    acc = Vec.filled(16, 0.0, fx.Float32)
                    acc_m1 = Vec.filled(16, 0.0, fx.Float32)
                    acc0 = Vec.filled(8, 0.0, fx.Float32)
                    acc1 = Vec.filled(8, 0.0, fx.Float32)
                    acc0_m1 = Vec.filled(8, 0.0, fx.Float32)
                    acc1_m1 = Vec.filled(8, 0.0, fx.Float32)

                    v_lw_s = opaque_vgpr(kh * 64 + lane16 * 4, 255)
                    v_lsc_s = opaque_vgpr(lane, 31)
                    tr_live = fx.Int32(0)
                    tr_stride = fx.Int32(1536)
                    tr_nx = fx.Int64(0)
                    tr_src = fx.Int64(0)
                    tr_sc = [fx.Int32(0) for _ in range_constexpr(14)]
                    split_pair = []
                    for kl in range_constexpr(14):
                        slot = kl % ug_pre
                        ks_g = ug_kbase + kl
                        if const_expr(ws):
                            if const_expr(kl % 2 == 0):
                                rocdl.sched_barrier(0)
                                ws_wait(kl // 2, 7, tr_live if two_r else dn_live)
                            if const_expr(ug_head and kl < 8):
                                if const_expr(kl % 2 == 0):
                                    split_pair = [
                                        ws_piece(ws_ring[(kl // 2) % 3], j // 4, j % 4)
                                        for j in range_constexpr(8)
                                    ]
                                    rocdl.sched_barrier(0)
                                    rocdl.s_wait_dscnt(0)
                                    ws_issue(
                                        ws_ring[(kl // 2) % 3],
                                        ws_sp_src + fx.Int64((kl // 2 + 3) * 2048),
                                        7168,
                                    )
                                w0_lo, w0_hi, w1_lo, w1_hi = [
                                    split_pair[(kl % 2) * 4 + j]
                                    for j in range_constexpr(4)
                                ]
                            else:
                                w0_lo, w0_hi, w1_lo, w1_hi = [
                                    ws_piece(ws_ring[(kl // 2) % 3], kl % 2, p)
                                    for p in range_constexpr(4)
                                ]
                            sc_v = ws_sc[kl]
                        else:
                            w0_lo, w0_hi, w1_lo, w1_hi, sc_v = us_buf[slot]

                        acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1 = ug_wmma_step(
                            ks_g,
                            w0_lo,
                            w0_hi,
                            w1_lo,
                            w1_hi,
                            sc_v,
                            t_lane0,
                            t_lane1,
                            has_m1,
                            acc,
                            acc_m1,
                            acc0,
                            acc1,
                            acc0_m1,
                            acc1_m1,
                        )
                        if const_expr(two_r and kl % 2 == 1):
                            acc0, acc1 = pin_v8(acc0), pin_v8(acc1)
                        if const_expr(ws):
                            if const_expr(dn_dyn and kl == 3):
                                dn_r = dn_claim()
                            if const_expr(dn_dyn and kl == 6):
                                dn_claim_put(dn_r, fx.Int32(1))
                            if const_expr(kl == 7):
                                rocdl.sched_barrier(0)
                                if const_expr(dn_dyn):
                                    dn_q = dn_get(fx.Int32(1))
                                    dn_live, dn_tl, dn_cs, dn_e = dn_bind(dn_q)
                                    ws_dn_src = ws_w2_src(dn_e, dn_cs)
                                dn_rs, dn_rp = load_route_w()
                                if const_expr(two_r):
                                    tr_more = nxt_ug < total_ug_tasks
                                    tr_task = uniform(
                                        fx.min(nxt_ug, total_ug_tasks - 1)
                                    )
                                    tr_e = uniform(
                                        fx.ptr_load(
                                            rl.tile_expert.ptr + tr_task // UG_N_BLOCKS
                                        )
                                    )
                                    tr_sr = uniform((tr_task % UG_N_BLOCKS) * 8 + ug_wn)
                                    tr_src = (
                                        w13_ptr
                                        + fx.Int64(tr_e) * fx.Int64(96 * 7168 * 4)
                                        + fx.Int64(2 * tr_sr) * fx.Int64(7168 * 4)
                                        + fx.Int64(ug_kbase) * fx.Int64(1024)
                                    )
                                    tr_nx = tr_more.select(tr_src, ws_dn_src)
                                    tr_stride = uniform(
                                        tr_more.select(fx.Int32(7168), fx.Int32(1536))
                                    )
                                    tr_live = uniform(
                                        (tr_more | (dn_live != 0)).select(
                                            fx.Int32(1), fx.Int32(0)
                                        )
                                    )
                                    tr_sc = ws_scales(
                                        w13s_ptr
                                        + fx.Int64(tr_e) * fx.Int64(48 * W13_K128 * 128)
                                        + fx.Int64(tr_sr) * fx.Int64(W13_K128 * 128)
                                        + fx.Int64(ug_kbase) * fx.Int64(128),
                                        tr_more,
                                        14,
                                    )
                                    dn_sc = dn_scales(
                                        dn_e,
                                        dn_cs,
                                        (dn_live != 0) & (nxt_ug >= total_ug_tasks),
                                    )
                                else:
                                    dn_sc = dn_scales(dn_e, dn_cs, dn_live != 0)
                            if const_expr(kl % 2 == 1 and two_r and kl // 2 + 3 >= 7):
                                rocdl.sched_barrier(0)
                                rocdl.s_wait_dscnt(0)
                                if tr_live != 0:
                                    ws_issue(
                                        ws_ring[(kl // 2) % 3],
                                        tr_nx + fx.Int64((kl // 2 - 4) * 2048),
                                        tr_stride,
                                    )
                            elif const_expr(kl % 2 == 1 and (not ug_head or kl >= 8)):
                                rocdl.sched_barrier(0)
                                rocdl.s_wait_dscnt(0)
                                if const_expr(kl // 2 + 3 < 7):
                                    ws_issue(
                                        ws_ring[(kl // 2) % 3],
                                        ws_sp_src + fx.Int64((kl // 2 + 3) * 2048),
                                        7168,
                                    )
                                else:
                                    if dn_live != 0:
                                        ws_issue(
                                            ws_ring[(kl // 2) % 3],
                                            ws_dn_src + fx.Int64((kl // 2 - 4) * 2048),
                                            1536,
                                        )
                        elif const_expr(kl + ug_pre < 14):
                            us_buf[slot] = list(
                                load_ug_ks_for(
                                    r_w13_e, r_w13s_e, v_lw_s, v_lsc_s, kl + ug_pre
                                )
                            )
                        elif const_expr(not short_decode):
                            us_buf[slot] = list(
                                load_ug_ks_for(
                                    nr_w13, nr_w13s, v_lw_s, v_lsc_s, kl - (14 - ug_pre)
                                )
                            )
                        elif const_expr(dn_early and kl + ug_pre - 14 < dn_pre):
                            if const_expr(kl + ug_pre == 14):
                                dn_rs, dn_rp = load_route_w()
                                r_ft, rs_ft = dn_rsrcs(dn_e, dn_cs, dn_live != 0)
                            d_buf[kl + ug_pre - 14] = list(
                                load_w2_ks(
                                    r_ft, rs_ft, v_lw_s, v_lsc_s, kl + ug_pre - 14
                                )
                            )
                        if const_expr(dn_tdm and kl == DN_TDM_AT):
                            rocdl.sched_barrier(0)
                            dn_rs, dn_rp = load_route_w()
                            dn_sc = dn_scales(dn_e, dn_cs, dn_go != 0)
                            if dn_go != 0:
                                dn_tdm_issue(dn_e, dn_cs)
                        if const_expr(kl % ug_pre == ug_pre - 1):
                            rocdl.sched_barrier(0)

                    # Rotate ring so the next task's K-steps 0..ug_pre-1 sit in us_buf[0..ug_pre-1]
                    if const_expr(ws):
                        ws_ring = [ws_ring[1], ws_ring[2], ws_ring[0]]
                        if const_expr(two_r):
                            ws_sc = [fx.Int32(x) for x in tr_sc]
                            ws_sp_src = fx.Int64(tr_src)
                    else:
                        us_buf = [
                            us_buf[(14 - ug_pre + s) % ug_pre]
                            for s in range_constexpr(ug_pre)
                        ]
                    d_buf = [list(x) for x in d_buf]

                    def emit_ug_sub(
                        a_fp4, a_0, a_1, pk_i, is_live, par_i, do_sig_prev: bool
                    ):
                        if ug_wk == 1:
                            rb = (ug_wn * WAVE_SIZE + lane) * 16
                            if const_expr(is_fp4):
                                for i in range_constexpr(16):
                                    fx.ptr_store(a_fp4[i], ul.kred.ptr + (rb + i))
                            else:
                                for i in range_constexpr(8):
                                    fx.ptr_store(a_0[i], ul.kred.ptr + (rb + i))
                                    fx.ptr_store(a_1[i], ul.kred.ptr + (rb + 8 + i))
                        if const_expr(do_sig_prev and not short_decode):
                            rocdl.s_wait_storecnt(0)
                        lds_barrier()
                        if const_expr(do_sig_prev and not short_decode):
                            if (has_prev_tl != 0) & (tid == 0):
                                mb_put_i32(
                                    p_ug_task_ready, ug_task - BLOCKS, fx.Int32(1), gen
                                )
                        s_vec = Vec.filled(8, 0.0, fx.Float32)
                        am_base = par_i * (8 * WAVE_SIZE)
                        if ug_wk == 0:
                            rb = (ug_wn * WAVE_SIZE + lane) * 16
                            s_vals = []
                            if const_expr(is_fp4):
                                for i in range_constexpr(8):
                                    gv = a_fp4[2 * i] + fx.ptr_load(
                                        ul.kred.ptr + (rb + 2 * i)
                                    )
                                    uv = a_fp4[2 * i + 1] + fx.ptr_load(
                                        ul.kred.ptr + (rb + 2 * i + 1)
                                    )
                                    s_vals.append(situ_f32(gv, uv))
                            else:
                                for i in range_constexpr(4):
                                    gv = a_0[2 * i] + fx.ptr_load(
                                        ul.kred.ptr + (rb + 2 * i)
                                    )
                                    uv = a_0[2 * i + 1] + fx.ptr_load(
                                        ul.kred.ptr + (rb + 2 * i + 1)
                                    )
                                    s_vals.append(situ_f32(gv, uv))
                                for i in range_constexpr(4):
                                    gv = a_1[2 * i] + fx.ptr_load(
                                        ul.kred.ptr + (rb + 8 + 2 * i)
                                    )
                                    uv = a_1[2 * i + 1] + fx.ptr_load(
                                        ul.kred.ptr + (rb + 8 + 2 * i + 1)
                                    )
                                    s_vals.append(situ_f32(gv, uv))
                            am_h = abs(s_vals[0])
                            for i in range_constexpr(1, 8):
                                am_h = fx.maxnumf(am_h, abs(s_vals[i]))
                            am_h = fx.maxnumf(am_h, am_h.shuffle_xor(16, WAVE_SIZE))
                            fx.ptr_store(
                                am_h, ul.amax.ptr + (am_base + ug_wn * WAVE_SIZE + lane)
                            )
                            s_vec = Vec.from_elements(s_vals, fx.Float32)
                        lds_barrier()
                        if ug_wk == 0:
                            am0 = fx.ptr_load(
                                ul.amax.ptr
                                + (am_base + (mx_loc * 2) * WAVE_SIZE + lane16)
                            )
                            am1 = fx.ptr_load(
                                ul.amax.ptr
                                + (am_base + (mx_loc * 2 + 1) * WAVE_SIZE + lane16)
                            )
                            store_mx_inter(
                                s_vec,
                                am0,
                                am1,
                                nb_idx * 4 + mx_loc,
                                mx_half,
                                pk_i,
                                is_live,
                            )

                    if const_expr(is_fp4):
                        emit_ug_sub(
                            acc,
                            None,
                            None,
                            p_cl0 if use_dn_ticket else pick_idx0,
                            live0,
                            ug_par,
                            True,
                        )
                        if const_expr(m_subs == 2):
                            if has_m1 != 0:
                                emit_ug_sub(
                                    acc_m1,
                                    None,
                                    None,
                                    pick_idx1,
                                    live1,
                                    fx.Int32(1) - ug_par,
                                    False,
                                )
                    else:
                        emit_ug_sub(
                            None,
                            acc0,
                            acc1,
                            p_cl0 if use_dn_ticket else pick_idx0,
                            live0,
                            ug_par,
                            True,
                        )
                        if const_expr(m_subs == 2):
                            if has_m1 != 0:
                                emit_ug_sub(
                                    None,
                                    acc0_m1,
                                    acc1_m1,
                                    pick_idx1,
                                    live1,
                                    fx.Int32(1) - ug_par,
                                    False,
                                )

                    has_prev_tl = fx.Int32(1)
                    ug_task = total_ug_tasks if short_decode and not two_r else nxt_ug
                    ug_par = fx.Int32(1) - ug_par

                if const_expr(ug_tag):
                    lds_barrier()
                elif has_prev_tl != 0:
                    full_barrier()
                    if tid == 0:
                        last_ug = first_ug if short_decode else ug_task - BLOCKS
                        mb_put_i32(p_ug_task_ready, last_ug, fx.Int32(1), gen)
            else:
                if serial_tasks == 0:
                    _finish_route()

        stamp(3)
        if const_expr(use_dn_ticket):
            if const_expr(not short_decode):
                _prefetch_stage(wave, 3, 1, 12)
            elif const_expr(W2_CODE_PAGES):
                _prefetch_stage(wave, 3, W2_CODE_SKIP, W2_CODE_PAGES)
        stamp(50)

        # =====================================================================
        # HELPER: Run one 32-col Shared Down tile (16-wave All-B-Upfront TDM!)
        # =====================================================================
        def run_sdown_tile(
            col_out,
            is_shard: bool,
            shard_tile_idx=None,
            wait_sh=False,
            last=None,
            b_there=None,
        ):
            def _wait_sh_fn():
                if const_expr(wait_sh):
                    if tid < (SH_I // 16):
                        mb_poll_one(p_sh_rdy, tid, gen, health_ptr, 4)
                    lds_barrier()

            w_sd_ptr = w_sdown_ptr + fx.Int64(col_out) * fx.Int64(SH_I * 2)
            _bf16_tdm_gemm_allb(
                p_sh_act,
                w_sd_ptr,
                m_rt,
                SH_I // sd_bk,
                sd_bk,
                SH_I,
                SH_I,
                m_max,
                32,
                sd_a_nb,
                tl_ab.a.ptr,
                tl_ab.b.ptr,
                tl_red.ptr,
                wave,
                lane,
                cpol_a=CPOL_DEV,
                red_mode=red_layout,
                cpol_b=CPOL_NT,
                on_before_a=_wait_sh_fn if wait_sh else None,
                on_done=(lambda: _flip_ahead(FLIP_S_PRE, last))
                if last is not None
                else None,
                b_there=b_there,
            )
            if const_expr((not is_shard) and use_peer_final):
                n_v4 = m_max * 4  # 32 bf16 = 4 Vec<i32, 4> per token
                # M <= 8 has 32 packets per peer: wave 15 alone
                send_at = (
                    THREADS - WAVE_SIZE
                    if short_decode and m_max == 16 and TAIL_SEND & 1
                    else 0
                )
                for it in range_constexpr((n_v4 + THREADS - 1) // THREADS):
                    idx = tid + it * THREADS - send_at
                    if (idx >= 0) & (idx < n_v4):
                        t_idx = idx // 4
                        v4_i = idx % 4
                        if t_idx < m_rt:
                            c0 = v4_i * 8
                            sums = [fx.Float32(0.0) for _ in range_constexpr(8)]
                            for wk_i in range_constexpr(WAVES // 2):
                                for j in range_constexpr(8):
                                    sums[j] = sums[j] + fx.ptr_load(
                                        tl_red.ptr
                                        + _red_addr(
                                            wk_i * m_max + t_idx, 32, c0, j, red_layout
                                        )
                                    )
                            pw4 = sent_canon_bf16_v4(
                                Vec.from_elements(
                                    [
                                        bf16_pair_i32(sums[2 * j], sums[2 * j + 1])
                                        for j in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                            )
                            dst_dw = (rank * 64 + t_idx) * (H // 2) + (
                                col_out + c0
                            ) // 2
                            for p_i in range_constexpr(tp_ranks):
                                bo.buffer_store(
                                    pw4,
                                    rsrc(finals_peers[p_i]),
                                    dst_dw,
                                    cache_modifier=CPOL_SYS,
                                )
            else:
                r_dst = rsrc(p_shp if is_shard else out_ptr)
                n_pairs = m_max * 16
                for it in range_constexpr((n_pairs + THREADS - 1) // THREADS):
                    idx = tid + it * THREADS
                    if idx < n_pairs:
                        t_idx = idx // 16
                        rp = idx % 16
                        if t_idx < m_rt:
                            v0 = fx.Float32(0.0)
                            v1 = fx.Float32(0.0)
                            for wk_i in range_constexpr(WAVES // 2):
                                base_r = _red_addr(
                                    wk_i * m_max + t_idx, 32, 2 * rp, 0, red_layout
                                )
                                v0 = v0 + fx.ptr_load(tl_red.ptr + base_r)
                                v1 = v1 + fx.ptr_load(tl_red.ptr + (base_r + 1))
                            pair_w = bf16_pair_i32(v0, v1)
                            if const_expr(is_shard):
                                bo.buffer_store(
                                    pair_w,
                                    r_dst,
                                    (t_idx * UP_N + shard_tile_idx * 32 + 2 * rp) // 2,
                                    cache_modifier=CPOL_DEV,
                                )
                            else:
                                bo.buffer_store(
                                    pair_w,
                                    r_dst,
                                    (t_idx * H + col_out + 2 * rp) // 2,
                                    cache_modifier=CPOL_DEFAULT,
                                )
            if const_expr(is_shard):
                full_barrier()
                if tid == 0:
                    mb_put_i32(p_shp_rdy, shard_tile_idx, fx.Int32(1), gen)

        def load_down_inter_guarded(buf_i, tl_q, p0_q=None, cnt_q=None):
            """Guarded inter_q/s load into padded bank-conflict-free dl.tile_iq (0 wasted L2 loads!)."""
            if const_expr(not short_decode):
                p0_q = uniform(fx.ptr_load(rl.tile_first.ptr + tl_q))
                cnt_q = uniform(fx.ptr_load(rl.tile_cnt.ptr + tl_q))
            tot_v4 = cnt_q * v4_per_pick
            tot_sc = cnt_q * inter_s_i32_per_pick
            iq_off = buf_i * ptile * iq_lds_stride
            is_off = buf_i * ptile * inter_s_i32_per_pick
            for it in range_constexpr(n_iq_it):
                idx = tid + it * THREADS
                if idx < tot_v4:
                    pk_l = idx // v4_per_pick
                    v4_l = idx % v4_per_pick
                    g_pk = (
                        (p0_q + pk_l)
                        if use_dn_ticket
                        else fx.ptr_load(rl.order.ptr + (p0_q + pk_l))
                    )
                    v4 = Vec(
                        bo.buffer_load(
                            r_iq,
                            (p0_q * inter_q_i32_per_pick + idx * 4)
                            if use_dn_ticket
                            else (g_pk * inter_q_i32_per_pick + v4_l * 4),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    fx.ptr_store(
                        v4, dl.tile_iq.ptr + (iq_off + pk_l * iq_lds_stride + v4_l * 4)
                    )
            sc_tid = (tid + (32 if use_dn_ticket else 96)) & (THREADS - 1)
            if sc_tid < tot_sc:
                pk_s = sc_tid // inter_s_i32_per_pick
                sc_l = sc_tid % inter_s_i32_per_pick
                g_pk_s = (
                    (p0_q + pk_s)
                    if use_dn_ticket
                    else fx.ptr_load(rl.order.ptr + (p0_q + pk_s))
                )
                vs = fx.Int32(
                    bo.buffer_load(
                        r_is,
                        (p0_q * inter_s_i32_per_pick + sc_tid)
                        if use_dn_ticket
                        else (g_pk_s * inter_s_i32_per_pick + sc_l),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                fx.ptr_store(
                    vs, dl.tile_is.ptr + (is_off + pk_s * inter_s_i32_per_pick + sc_l)
                )

        @traced
        def _poll_inter(buf_i, tl_q, p0_q, cnt_q):
            # Both modes use the same 96 data vectors and 12 scales. Each FP4 vector duplicates its dword.
            tot = cnt_q * inter_vecs
            r_ip = rsrc_bounded(p_inter_pair, lay["inter_pair"][1])
            iq_off = buf_i * ptile * iq_lds_stride
            is_byte = (
                fx.Int32(fx.ptrtoint(dl.tile_is.ptr))
                + buf_i * ptile * inter_s_i32_per_pick * 4
            )
            if tid < tot:
                more = (tid + THREADS) < tot

                def load_all():
                    a = Vec(
                        bo.buffer_load(
                            r_ip,
                            (p0_q * inter_vecs + tid) * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    b = Vec(
                        bo.buffer_load(
                            r_ip,
                            more.select(
                                (p0_q * inter_vecs + tid + THREADS) * 4,
                                fx.Int32(0x10000000),
                            ),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    return a.shuffle(b, list(range(8)))

                def pending(v):
                    return (
                        (v[1] != gen)
                        | (v[3] != gen)
                        | (more & ((v[5] != gen) | (v[7] != gen)))
                    )

                v = _spin_bounded(load_all, pending, health_ptr, 5, tl_q, gen)
                for it in range_constexpr(2):
                    q = tid + it * THREADS
                    if q < tot:
                        pk_l = q // inter_vecs
                        v_l = q % inter_vecs
                        if v_l < code_vecs:
                            if const_expr(short_fp4):
                                fx.ptr_store(
                                    v[4 * it + 0],
                                    dl.tile_iq.ptr
                                    + (iq_off + pk_l * iq_lds_stride + v_l),
                                )
                            else:
                                fx.ptr_store(
                                    Vec.from_elements(
                                        [v[4 * it], v[4 * it + 2]], fx.Int32
                                    ),
                                    dl.tile_iq.ptr
                                    + (iq_off + pk_l * iq_lds_stride + v_l * 2),
                                )
                        else:
                            for j in range_constexpr(2):
                                fx.ptr_store(
                                    fx.Uint8(v[4 * it + 2 * j]),
                                    fx.inttoptr(
                                        fx.PointerType.get(
                                            fx.Uint8.ir_type, fx.AddressSpace.Shared, 1
                                        ),
                                        is_byte
                                        + pk_l * inter_s_i32_per_pick * 4
                                        + (v_l - code_vecs) * 2
                                        + j,
                                    ),
                                )

        def _inter_ahead(p0_q, cnt_q, on):
            # This lane's two vectors of a job's activations, no wait. What it does not own reads out of range.
            tot = uniform(cnt_q * inter_vecs)
            r_ip = rsrc_bounded(p_inter_pair, lay["inter_pair"][1])
            va = Vec(
                bo.buffer_load(
                    r_ip,
                    ((tid < tot) & on).select(
                        (p0_q * inter_vecs + tid) * 4, fx.Int32(0x10000000)
                    ),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            vb = Vec(
                bo.buffer_load(
                    r_ip,
                    ((tid + THREADS < tot) & on).select(
                        (p0_q * inter_vecs + tid + THREADS) * 4, fx.Int32(0x10000000)
                    ),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CPOL_DEV,
                )
            )
            return va.shuffle(vb, list(range(8)))

        def _inter_have(v, cnt_q):
            tot = uniform(cnt_q * inter_vecs)
            bad = ((tid < tot) & ((v[1] != gen) | (v[3] != gen))) | (
                (tid + THREADS < tot) & ((v[5] != gen) | (v[7] != gen))
            )
            return bad.select(fx.Int32(0), fx.Int32(1))

        def _inter_put(buf_i, v, cnt_q):
            tot = uniform(cnt_q * inter_vecs)
            iq_off = buf_i * ptile * iq_lds_stride
            is_byte = (
                fx.Int32(fx.ptrtoint(dl.tile_is.ptr))
                + buf_i * ptile * inter_s_i32_per_pick * 4
            )
            for it in range_constexpr(2):
                q = tid + it * THREADS
                if q < tot:
                    pk_l = (q * inter_magic) >> 16  # q // inter_vecs for q < 1024
                    v_l = q - pk_l * inter_vecs
                    if v_l < code_vecs:
                        if const_expr(short_fp4):
                            fx.ptr_store(
                                v[4 * it + 0],
                                dl.tile_iq.ptr + (iq_off + pk_l * iq_lds_stride + v_l),
                            )
                        else:
                            fx.ptr_store(
                                Vec.from_elements([v[4 * it], v[4 * it + 2]], fx.Int32),
                                dl.tile_iq.ptr
                                + (iq_off + pk_l * iq_lds_stride + v_l * 2),
                            )
                    else:
                        for j in range_constexpr(2):
                            fx.ptr_store(
                                fx.Uint8(v[4 * it + 2 * j]),
                                fx.inttoptr(
                                    fx.PointerType.get(
                                        fx.Uint8.ir_type, fx.AddressSpace.Shared, 1
                                    ),
                                    is_byte
                                    + pk_l * inter_s_i32_per_pick * 4
                                    + (v_l - code_vecs) * 2
                                    + j,
                                ),
                            )

        # UG uses only expert IDs. Consume weights at the first DOWN ticket.
        if const_expr(dn_early or dn_tdm or ws):
            if dn_has_ug == 0:
                dn_rs, dn_rp = load_route_w()
            if (tid >= 256) & (tid < 256 + m_rt * TOPK):
                route_v = dn_rs
                if dn_rp != gen:
                    route_v = mb_poll_one(p_route_rdy, tid, gen, health_ptr, 2)
                fx.ptr_store(route_v.bitcast(fx.Float32), rl.route_wt.ptr + (tid - 256))
        elif const_expr(m_max == 16 and fast_route):
            if (tid >= 256) & (tid < 256 + m_rt * TOPK):
                route_w = mb_poll_one(p_route_rdy, tid, gen, health_ptr, 2).bitcast(
                    fx.Float32
                )
                fx.ptr_store(route_w, rl.route_wt.ptr + (tid - 256))
        elif const_expr(m_max == 32 and not is_fp4):
            p_wt_i = (tid + 480) & 511
            if p_wt_i < m_rt * TOPK:
                route_w = mb_poll_one(
                    p_route_rdy, p_wt_i + 512, gen, health_ptr, 2
                ).bitcast(fx.Float32)
                fx.ptr_store(route_w, rl.route_wt.ptr + p_wt_i)
        g_task = fx.Int32(0)
        if const_expr(short_decode):
            # Give the earliest DOWN tickets to CTAs with less UG work.
            # The per-tile readiness barrier also publishes route weights.
            skew = uniform(
                (short_mix != 0).select(serial_tasks, full_tasks * 2 - serial_tasks)
            )
            g_task = uniform((xcd_bid - skew) & (BLOCKS - 1))
            if const_expr(w2_plan or ug_head):
                g_task = uniform(dn_first)
        elif const_expr(rotate_bulk and w2_even != 2):
            skew = uniform(
                (short_mix != 0).select(serial_tasks, full_tasks * 2 - serial_tasks)
            )
            g_task = uniform((xcd_bid - skew) & (BLOCKS - 1))
        else:
            if tid == 0:
                fx.ptr_store(_atomic_add_dev_i32(p_down_cur, 1), rl.scan.ptr)
            lds_barrier()
            g_task = uniform(fx.ptr_load(rl.scan.ptr))
            if const_expr(w2_even):
                # The last workgroup of every launch resets the counter. If it did not start at 0, report it and stay inside the plan.
                if (tid == 0) & (fx.Uint32(g_task) >= fx.Uint32(BLOCKS)):
                    bo.buffer_store(
                        fx.Int32(1), rsrc(health_ptr), 0, cache_modifier=CPOL_DEV
                    )
                g_task = uniform(g_task & (BLOCKS - 1))
        if const_expr(w2_even):
            ev_slot = uniform(g_task)
            ev_a, ev_b = range_of(ev_slot, ev_regs, ev_y)
            g_task = uniform(ev_on.select(ev_a, g_task))
            total_g_tasks = uniform(ev_on.select(ev_b, total_g_tasks))
        dn_par = fx.Int32(0)

        def dn_prefetch(task):
            # The W2 addresses are independent of the UG result. Issue the
            # first chunk before the tile wait and while loading activations.
            safe_task = uniform(fx.min(task, total_g_tasks - 1))
            tile, cs_v, _ = decode_dn_task(safe_task)
            e_v = uniform(fx.ptr_load(rl.tile_expert.ptr + tile))
            sr_f = uniform(cs_v * WAVES + wave)
            w2_f = (
                w2_ptr
                + fx.Int64(e_v) * fx.Int64(224 * 6144)
                + fx.Int64(2 * sr_f) * fx.Int64(1536 * 4)
            )
            w2s_f = (
                w2s_ptr
                + fx.Int64(e_v) * fx.Int64(112 * W2_K128 * 128)
                + fx.Int64(sr_f) * fx.Int64(W2_K128 * 128)
            )
            live = task < total_g_tasks
            r_f = prefetch_rsrc(w2_f, live)
            rs_f = prefetch_rsrc(w2s_f, live)
            v_lw_f = opaque_vgpr(kh * 64 + lane16 * 4, 255)
            v_lsc_f = opaque_vgpr(lane, 31)
            bufs = [
                list(load_w2_ks(r_f, rs_f, v_lw_f, v_lsc_f, s))
                for s in range_constexpr(dn_pre)
            ]
            rocdl.sched_barrier(0)
            return bufs

        def wait_ug(tl_idx):
            # Poll one generation-tagged producer per participating lane.
            if const_expr(mixed_ug):
                # Every full task signals its even slot only. The boundary
                # tile can contain both full tasks and split-task pairs.
                slot_ug = tl_idx * 6 + tid
                pair_ug = slot_ug >> 1
                if (tid < 6) & (
                    ((tid & 1) == 0)
                    | (pair_ug < serial_begin)
                    | (pair_ug >= serial_end)
                ):
                    mb_poll_one(p_ug_task_ready, slot_ug, gen, health_ptr, 5)
            else:
                if tid < ug_chunks_needed:
                    mb_poll_one(
                        p_ug_task_ready,
                        tl_idx * ug_chunks_needed + tid,
                        gen,
                        health_ptr,
                        5,
                    )
            lds_barrier()

        def run_down_task(g_task, dn_par, d_buf, scs=None, nxt_task=None, have=None):
            if const_expr(dn_dyn):
                _, tl_idx, c_start, _ = dn_bind(g_task)
                c_end = uniform(c_start + 1)
            else:
                tl_idx, c_start, c_end = decode_dn_task(g_task)

            if const_expr(not short_decode):
                wait_ug(tl_idx)
                load_down_inter_guarded(dn_par, tl_idx)
                lds_barrier()

            # Short decode can read routing metadata before polling, but
            # still needs the wait barrier before consuming route weights.
            e_id = uniform(fx.ptr_load(rl.tile_expert.ptr + tl_idx))
            p0 = uniform(fx.ptr_load(rl.tile_first.ptr + tl_idx))
            cnt = uniform(fx.ptr_load(rl.tile_cnt.ptr + tl_idx))
            has_m1 = uniform((cnt > 16).select(fx.Int32(1), fx.Int32(0)))
            pk_cl0 = fx.min(lane16, cnt - 1)
            live0 = lane16 < cnt
            g_pick0 = fx.ptr_load(rl.order.ptr + (p0 + pk_cl0))
            if const_expr(m_subs == 2):
                pk_cl1 = fx.min(lane16 + 16, cnt - 1)
                live1 = (lane16 + 16) < cnt
                g_pick1 = fx.ptr_load(rl.order.ptr + (p0 + pk_cl1))
            else:
                pk_cl1 = pk_cl0
                live1 = live0
                g_pick1 = g_pick0

            w2_e_base = w2_ptr + fx.Int64(e_id) * fx.Int64(224 * 6144)
            w2s_e_base = w2s_ptr + fx.Int64(e_id) * fx.Int64(112 * W2_K128 * 128)
            y2_voff0 = live0.select(
                (g_pick0 * y_span + kh * 8) // 2, fx.Int32(0x10000000)
            )
            y2_voff1 = live1.select(
                (g_pick1 * y_span + kh * 8) // 2, fx.Int32(0x10000000)
            )

            solo = []
            if const_expr(DN_SOLO and short_decode):
                is_solo = c_end - c_start == 1
                sr_x = uniform(c_start * WAVES + wave)
                r_x = prefetch_rsrc(
                    w2_e_base + fx.Int64(2 * sr_x) * fx.Int64(1536 * 4), is_solo
                )
                rs_x = prefetch_rsrc(
                    w2s_e_base + fx.Int64(sr_x) * fx.Int64(W2_K128 * 128), is_solo
                )
                v_lw_x = opaque_vgpr(kh * 64 + lane16 * 4, 255)
                v_lsc_x = opaque_vgpr(lane, 31)
                solo = [
                    list(load_w2_ks(r_x, rs_x, v_lw_x, v_lsc_x, s))
                    for s in range_constexpr(dn_pre, W2_K128)
                ]
            if const_expr(short_decode):
                rocdl.sched_barrier(0)
                if const_expr(ug_tag):
                    stamp(60)
                    stamp(61, 8)
                    stamp(62, 15)
                    if const_expr(dn_dyn != 2):
                        lds_barrier()
                    stamp(11)
                else:
                    wait_ug(tl_idx)
                    stamp(11)
            wt0 = fx.ptr_load(rl.route_wt.ptr + g_pick0)
            wt1 = fx.ptr_load(rl.route_wt.ptr + g_pick1) if m_subs == 2 else wt0
            if const_expr(short_decode):
                if const_expr(ug_tag and dn_dyn == 2):
                    if have == 0:
                        _poll_inter(dn_par, tl_idx, p0, cnt)
                    stamp(53)
                elif const_expr(ug_tag):
                    _poll_inter(dn_par, tl_idx, p0, cnt)
                    stamp(53)
                else:
                    load_down_inter_guarded(dn_par, tl_idx, p0, cnt)
                lds_barrier()
                stamp(49)

            # 2) Straight-line unrolled PRE=3 chunk runner (hoisted opaque_vgpr -> ZERO chunk-boundary s_wait_xcnt!)
            iq_par_off = dn_par * (ptile * iq_lds_stride)
            is_par_off = dn_par * (ptile * inter_s_i32_per_pick)
            iq_b0 = iq_par_off + pk_cl0 * iq_lds_stride
            is_b0 = is_par_off + pk_cl0 * inter_s_i32_per_pick
            iq_b1 = iq_par_off + pk_cl1 * iq_lds_stride
            is_b1 = is_par_off + pk_cl1 * inter_s_i32_per_pick

            def dn_wmma_step(
                ks_i,
                w0_lo,
                w0_hi,
                w1_lo,
                w1_hi,
                sc_v,
                acc,
                acc_m1,
                acc0,
                acc1,
                acc0_m1,
                acc1_m1,
            ):
                sa_v0 = fx.ptr_load(dl.tile_is.ptr + (is_b0 + ks_i))
                w0_v = w0_lo.shuffle(w0_hi, list(range(8)))
                w1_v = w1_lo.shuffle(w1_hi, list(range(8)))
                if const_expr(is_fp4):
                    a_b0 = iq_b0 + ks_i * 16 + kh * 4
                    a0 = Vec(
                        fx.ptr_load(dl.tile_iq.ptr + a_b0, result_type=T.vec(4, T.i32))
                    )
                    a1 = Vec(
                        fx.ptr_load(
                            dl.tile_iq.ptr + (a_b0 + 8), result_type=T.vec(4, T.i32)
                        )
                    )
                    act_v0 = a0.shuffle(a1, list(range(8)))
                    w01 = w0_v.shuffle(w1_v, list(range(16)))
                    acc = Vec(
                        rocdl.wmma_scale_f32_32x16x128_f4(
                            T.vec(16, T.f32),
                            w01.ir_value(),
                            act_v0.ir_value(),
                            acc.ir_value(),
                            sc_v.ir_value(),
                            sa_v0.ir_value(),
                            scaleAType=0,
                            scaleBType=0,
                            reuseA=False,
                            reuseB=False,
                        )
                    )
                    if const_expr(m_subs == 2):
                        if has_m1 != 0:
                            sa_v1 = fx.ptr_load(dl.tile_is.ptr + (is_b1 + ks_i))
                            a_b1 = iq_b1 + ks_i * 16 + kh * 4
                            b0 = Vec(
                                fx.ptr_load(
                                    dl.tile_iq.ptr + a_b1, result_type=T.vec(4, T.i32)
                                )
                            )
                            b1 = Vec(
                                fx.ptr_load(
                                    dl.tile_iq.ptr + (a_b1 + 8),
                                    result_type=T.vec(4, T.i32),
                                )
                            )
                            act_v1 = b0.shuffle(b1, list(range(8)))
                            acc_m1 = Vec(
                                rocdl.wmma_scale_f32_32x16x128_f4(
                                    T.vec(16, T.f32),
                                    w01.ir_value(),
                                    act_v1.ir_value(),
                                    acc_m1.ir_value(),
                                    sc_v.ir_value(),
                                    sa_v1.ir_value(),
                                    scaleAType=0,
                                    scaleBType=0,
                                    reuseA=False,
                                    reuseB=False,
                                )
                            )
                else:
                    a_b0 = iq_b0 + ks_i * 32 + kh * 4
                    ap0 = [
                        Vec(
                            fx.ptr_load(
                                dl.tile_iq.ptr + (a_b0 + 8 * j),
                                result_type=T.vec(4, T.i32),
                            )
                        )
                        for j in range_constexpr(4)
                    ]
                    act_v0 = (
                        ap0[0]
                        .shuffle(ap0[1], list(range(8)))
                        .shuffle(
                            ap0[2].shuffle(ap0[3], list(range(8))), list(range(16))
                        )
                    )
                    acc0 = Vec(
                        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                            T.vec(8, T.f32),
                            w0_v.ir_value(),
                            act_v0.ir_value(),
                            acc0.ir_value(),
                            sc_v.ir_value(),
                            sa_v0.ir_value(),
                            fmtA=4,
                            fmtB=0,
                            scaleAType=0,
                            scaleBType=0,
                            reuseA=False,
                            reuseB=False,
                        )
                    )
                    acc1 = Vec(
                        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                            T.vec(8, T.f32),
                            w1_v.ir_value(),
                            act_v0.ir_value(),
                            acc1.ir_value(),
                            sc_v.ir_value(),
                            sa_v0.ir_value(),
                            fmtA=4,
                            fmtB=0,
                            scaleAType=1,
                            scaleBType=0,
                            reuseA=False,
                            reuseB=False,
                        )
                    )
                    if const_expr(m_subs == 2):
                        if has_m1 != 0:
                            sa_v1 = fx.ptr_load(dl.tile_is.ptr + (is_b1 + ks_i))
                            a_b1 = iq_b1 + ks_i * 32 + kh * 4
                            ap1 = [
                                Vec(
                                    fx.ptr_load(
                                        dl.tile_iq.ptr + (a_b1 + 8 * j),
                                        result_type=T.vec(4, T.i32),
                                    )
                                )
                                for j in range_constexpr(4)
                            ]
                            act_v1 = (
                                ap1[0]
                                .shuffle(ap1[1], list(range(8)))
                                .shuffle(
                                    ap1[2].shuffle(ap1[3], list(range(8))),
                                    list(range(16)),
                                )
                            )
                            acc0_m1 = Vec(
                                rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                                    T.vec(8, T.f32),
                                    w0_v.ir_value(),
                                    act_v1.ir_value(),
                                    acc0_m1.ir_value(),
                                    sc_v.ir_value(),
                                    sa_v1.ir_value(),
                                    fmtA=4,
                                    fmtB=0,
                                    scaleAType=0,
                                    scaleBType=0,
                                    reuseA=False,
                                    reuseB=False,
                                )
                            )
                            acc1_m1 = Vec(
                                rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                                    T.vec(8, T.f32),
                                    w1_v.ir_value(),
                                    act_v1.ir_value(),
                                    acc1_m1.ir_value(),
                                    sc_v.ir_value(),
                                    sa_v1.ir_value(),
                                    fmtA=4,
                                    fmtB=0,
                                    scaleAType=1,
                                    scaleBType=0,
                                    reuseA=False,
                                    reuseB=False,
                                )
                            )
                return acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1

            def emit_store_y2(r_y2_ci, acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1):
                def _st_one(a_fp4, a_0, a_1, y2_voff, wt_v):
                    if const_expr(is_fp4):
                        v4_lo = Vec.from_elements(
                            [
                                bf16_pair_i32(
                                    a_fp4[2 * j] * wt_v, a_fp4[2 * j + 1] * wt_v
                                )
                                for j in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                        v4_hi = Vec.from_elements(
                            [
                                bf16_pair_i32(
                                    a_fp4[8 + 2 * j] * wt_v, a_fp4[8 + 2 * j + 1] * wt_v
                                )
                                for j in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                    else:
                        v4_lo = Vec.from_elements(
                            [
                                bf16_pair_i32(a_0[2 * j] * wt_v, a_0[2 * j + 1] * wt_v)
                                for j in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                        v4_hi = Vec.from_elements(
                            [
                                bf16_pair_i32(a_1[2 * j] * wt_v, a_1[2 * j + 1] * wt_v)
                                for j in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                    if const_expr(dn_inv):
                        v4_lo = Vec.from_elements(
                            [
                                sent_canon_bf16_i32(v4_lo[j]) ^ fx.Int32(-1)
                                for j in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                        v4_hi = Vec.from_elements(
                            [
                                sent_canon_bf16_i32(v4_hi[j]) ^ fx.Int32(-1)
                                for j in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                    bo.buffer_store(v4_lo, r_y2_ci, y2_voff, cache_modifier=CPOL_DEV)
                    bo.buffer_store(
                        v4_hi, r_y2_ci, y2_voff + 8, cache_modifier=CPOL_DEV
                    )

                if const_expr(is_fp4):
                    _st_one(acc, None, None, y2_voff0, wt0)
                    if const_expr(m_subs == 2):
                        if has_m1 != 0:
                            _st_one(acc_m1, None, None, y2_voff1, wt1)
                else:
                    _st_one(None, acc0, acc1, y2_voff0, wt0)
                    if const_expr(m_subs == 2):
                        if has_m1 != 0:
                            _st_one(None, acc0_m1, acc1_m1, y2_voff1, wt1)

            def emit_tag(sr_v):
                if const_expr(dn_tag):
                    bo.buffer_store(
                        gen,
                        rsrc_bounded(p_y2_tag, lay["y2_tag"][1]),
                        (live0 & (kh == 0)).select(
                            g_pick0 * 112 + sr_v, fx.Int32(0x10000000)
                        ),
                        cache_modifier=CPOL_DEV,
                    )

            def run_dn_chunks(c_base_v, n_ch: int, prefetched, nxt=None):
                sr0 = uniform(c_base_v * WAVES + wave)
                w2_c_base = w2_e_base + fx.Int64(2 * sr0) * fx.Int64(1536 * 4)
                w2s_c_base = w2s_e_base + fx.Int64(sr0) * fx.Int64(W2_K128 * 128)
                if const_expr(rotate_bulk):
                    y_ord = uniform((sr0 // y_rows) * y_rows * y_slots + (sr0 % y_rows))
                    y2_c_base = p_y2 + fx.Int64(y_ord) * fx.Int64(64)
                else:
                    y2_c_base = (p_y2_inv if dn_inv else p_y2) + fx.Int64(
                        sr0
                    ) * fx.Int64(64)
                d_buf = [list(x) for x in prefetched]
                pre = len(d_buf)

                for ci in range_constexpr(n_ch):
                    v_lw_d = opaque_vgpr(kh * 64 + lane16 * 4, 255)
                    v_lsc_d = opaque_vgpr(lane, 31)
                    r_w2_ci = rsrc(w2_c_base + fx.Int64(ci * WAVES * 2 * 1536 * 4))
                    r_w2s_ci = rsrc(w2s_c_base + fx.Int64(ci * WAVES * W2_K128 * 128))
                    r_y2_ci = rsrc_bounded(
                        y2_c_base + fx.Int64(ci * WAVES * 64 * y_slots),
                        (8 if dn_inv else 64) * TOPK * LAT * 2
                        - ((112 - y_rows) * y_slots + (y_rows - 1)) * 64,
                    )
                    if const_expr(ci + 1 < n_ch):
                        r_w2_nxt = rsrc(
                            w2_c_base + fx.Int64((ci + 1) * WAVES * 2 * 1536 * 4)
                        )
                        r_w2s_nxt = rsrc(
                            w2s_c_base + fx.Int64((ci + 1) * WAVES * W2_K128 * 128)
                        )

                    acc = Vec.filled(16, 0.0, fx.Float32)
                    acc_m1 = Vec.filled(16, 0.0, fx.Float32)
                    acc0 = Vec.filled(8, 0.0, fx.Float32)
                    acc1 = Vec.filled(8, 0.0, fx.Float32)
                    acc0_m1 = Vec.filled(8, 0.0, fx.Float32)
                    acc1_m1 = Vec.filled(8, 0.0, fx.Float32)

                    for ks in range_constexpr(W2_K128):
                        slot = ks % pre
                        w0_lo, w0_hi, w1_lo, w1_hi, sc_v = d_buf[slot]

                        if const_expr(use_dn_ticket):
                            if const_expr(ks + pre < W2_K128):
                                d_buf[slot][0] = load_dn_piece(
                                    r_w2_ci, r_w2s_ci, v_lw_d, v_lsc_d, ks + pre, 0
                                )
                            elif const_expr(ci + 1 < n_ch and ks < W2_K128 - 1):
                                d_buf[slot][0] = load_dn_piece(
                                    r_w2_nxt,
                                    r_w2s_nxt,
                                    v_lw_d,
                                    v_lsc_d,
                                    ks + pre - W2_K128,
                                    0,
                                )
                            elif const_expr(nxt is not None and ks < W2_K128 - 1):
                                d_buf[slot][0] = load_dn_piece(
                                    nxt[0],
                                    nxt[1],
                                    v_lw_d,
                                    v_lsc_d,
                                    ks + pre - W2_K128,
                                    0,
                                )
                            rocdl.sched_barrier(0)
                            acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1 = dn_wmma_step(
                                ks,
                                w0_lo,
                                w0_hi,
                                w1_lo,
                                w1_hi,
                                sc_v,
                                acc,
                                acc_m1,
                                acc0,
                                acc1,
                                acc0_m1,
                                acc1_m1,
                            )
                            if const_expr(ks + pre < W2_K128):
                                for part in range_constexpr(1, 5):
                                    d_buf[slot][part] = load_dn_piece(
                                        r_w2_ci,
                                        r_w2s_ci,
                                        v_lw_d,
                                        v_lsc_d,
                                        ks + pre,
                                        part,
                                    )
                            elif const_expr(ci + 1 < n_ch and ks < W2_K128 - 1):
                                for part in range_constexpr(1, 5):
                                    d_buf[slot][part] = load_dn_piece(
                                        r_w2_nxt,
                                        r_w2s_nxt,
                                        v_lw_d,
                                        v_lsc_d,
                                        ks + pre - W2_K128,
                                        part,
                                    )
                            elif const_expr(nxt is not None and ks < W2_K128 - 1):
                                for part in range_constexpr(1, 5):
                                    d_buf[slot][part] = load_dn_piece(
                                        nxt[0],
                                        nxt[1],
                                        v_lw_d,
                                        v_lsc_d,
                                        ks + pre - W2_K128,
                                        part,
                                    )
                        else:
                            acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1 = dn_wmma_step(
                                ks,
                                w0_lo,
                                w0_hi,
                                w1_lo,
                                w1_hi,
                                sc_v,
                                acc,
                                acc_m1,
                                acc0,
                                acc1,
                                acc0_m1,
                                acc1_m1,
                            )
                            if const_expr(ks + pre < W2_K128):
                                d_buf[slot] = list(
                                    load_w2_ks(
                                        r_w2_ci, r_w2s_ci, v_lw_d, v_lsc_d, ks + pre
                                    )
                                )
                            elif const_expr(ci + 1 < n_ch and ks < W2_K128 - 1):
                                d_buf[slot] = list(
                                    load_w2_ks(
                                        r_w2_nxt,
                                        r_w2s_nxt,
                                        v_lw_d,
                                        v_lsc_d,
                                        ks + pre - W2_K128,
                                    )
                                )
                        if const_expr(ks % pre == pre - 1):
                            rocdl.sched_barrier(0)

                    emit_store_y2(r_y2_ci, acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1)
                    if const_expr(ci + 1 < n_ch):
                        d_buf[(W2_K128 - 1) % pre] = list(
                            load_w2_ks(r_w2_nxt, r_w2s_nxt, v_lw_d, v_lsc_d, pre - 1)
                        )
                        rocdl.sched_barrier(0)
                        d_buf = [
                            d_buf[(W2_K128 - pre + s) % pre]
                            for s in range_constexpr(pre)
                        ]
                if const_expr(nxt is not None):
                    d_buf[(W2_K128 - 1) % pre] = list(
                        load_w2_ks(nxt[0], nxt[1], v_lw_d, v_lsc_d, pre - 1)
                    )
                    rocdl.sched_barrier(0)
                    d_buf = [
                        d_buf[(W2_K128 - pre + s) % pre] for s in range_constexpr(pre)
                    ]
                return d_buf

            if const_expr(nxt_task is not None and dn_dyn):
                # Ring stream of one chunk. The next job is claimed now, its weights follow into each slot this chunk frees.
                r_c = dn_claim()
                sq_n = uniform(nxt_task + 1)
                sc_c = [fx.Int32(x) for x in scs]
                sc_n = [fx.Int32(0) for _ in range_constexpr(W2_K128)]
                live_n = fx.Int32(0)
                q_n = fx.Int32(0)
                src_n = fx.Int64(0)
                have_n = fx.Int32(0)
                cnt_n = fx.Int32(0)
                act_n = Vec.filled(8, 0, fx.Int32)
                r_y2_1 = rsrc_bounded(
                    p_y2_inv + fx.Int64(uniform(c_start * WAVES + wave)) * fx.Int64(64),
                    8 * TOPK * LAT * 2 - ((112 - y_rows) * y_slots + (y_rows - 1)) * 64,
                )
                acc = Vec.filled(16, 0.0, fx.Float32)
                acc_m1 = Vec.filled(16, 0.0, fx.Float32)
                acc0 = Vec.filled(8, 0.0, fx.Float32)
                acc1 = Vec.filled(8, 0.0, fx.Float32)
                acc0_m1 = Vec.filled(8, 0.0, fx.Float32)
                acc1_m1 = Vec.filled(8, 0.0, fx.Float32)
                for ks in range_constexpr(W2_K128):
                    if const_expr(ks % 2 == 0):
                        rocdl.sched_barrier(0)
                        ws_wait(ks // 2, 3, live_n)
                    acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1 = dn_wmma_step(
                        ks,
                        ws_piece(ws_ring[ks // 2], ks % 2, 0),
                        ws_piece(ws_ring[ks // 2], ks % 2, 1),
                        ws_piece(ws_ring[ks // 2], ks % 2, 2),
                        ws_piece(ws_ring[ks // 2], ks % 2, 3),
                        sc_c[ks],
                        acc,
                        acc_m1,
                        acc0,
                        acc1,
                        acc0_m1,
                        acc1_m1,
                    )
                    if const_expr(ks == 1):
                        rocdl.sched_barrier(0)
                        dn_claim_put(r_c, sq_n)
                        q_n = dn_get(sq_n)
                        live_n, tl_n, cs_n, e_n = dn_bind(q_n)
                        src_n = ws_w2_src(e_n, cs_n)
                        sc_n = dn_scales(e_n, cs_n, live_n != 0)
                        if const_expr(dn_dyn == 2):
                            cnt_n = uniform(fx.ptr_load(rl.tile_cnt.ptr + tl_n))
                            act_n = _inter_ahead(
                                uniform(fx.ptr_load(rl.tile_first.ptr + tl_n)),
                                cnt_n,
                                live_n != 0,
                            )
                    if const_expr(ks == DN_AHEAD and dn_dyn == 2):
                        have_n = _inter_have(act_n, cnt_n)
                        if (have_n != 0) & (live_n != 0):
                            _inter_put(fx.Int32(1) - dn_par, act_n, cnt_n)
                    if const_expr(ks % 2 == 1):
                        rocdl.sched_barrier(0)
                        rocdl.s_wait_dscnt(0)
                        if live_n != 0:
                            ws_issue(
                                ws_ring[ks // 2],
                                src_n + fx.Int64((ks // 2) * 2048),
                                1536,
                            )
                emit_store_y2(r_y2_1, acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1)
                emit_tag(uniform(c_start * WAVES + wave))
                return sc_n + [q_n, have_n]

            if const_expr(nxt_task is not None):
                # Ring stream: this chunk's three slots are in flight. Refill each with the next chunk's.
                nj_live = nxt_task < total_g_tasks
                nj_tl, nj_cs, _ = decode_dn_task(
                    uniform(fx.min(nxt_task, total_g_tasks - 1))
                )
                nj_e = uniform(fx.ptr_load(rl.tile_expert.ptr + nj_tl))
                c_i = uniform(c_start)
                sc_c = [fx.Int32(x) for x in scs]
                while c_i < c_end:
                    inner = c_i + 1 < c_end
                    e_n = uniform(inner.select(e_id, nj_e))
                    cs_n = uniform(inner.select(c_i + 1, nj_cs))
                    live_n = uniform((inner | nj_live).select(fx.Int32(1), fx.Int32(0)))
                    src_n = ws_w2_src(e_n, cs_n)
                    sc_n = dn_scales(e_n, cs_n, live_n != 0)
                    sr_c = uniform(c_i * WAVES + wave)
                    r_y2_1 = rsrc_bounded(
                        (p_y2_inv if dn_inv else p_y2) + fx.Int64(sr_c) * fx.Int64(64),
                        (8 if dn_inv else 64) * TOPK * LAT * 2
                        - ((112 - y_rows) * y_slots + (y_rows - 1)) * 64,
                    )
                    acc = Vec.filled(16, 0.0, fx.Float32)
                    acc_m1 = Vec.filled(16, 0.0, fx.Float32)
                    acc0 = Vec.filled(8, 0.0, fx.Float32)
                    acc1 = Vec.filled(8, 0.0, fx.Float32)
                    acc0_m1 = Vec.filled(8, 0.0, fx.Float32)
                    acc1_m1 = Vec.filled(8, 0.0, fx.Float32)
                    for ks in range_constexpr(W2_K128):
                        if const_expr(ks % 2 == 0):
                            rocdl.sched_barrier(0)
                            ws_wait(ks // 2, 3, live_n)
                        acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1 = dn_wmma_step(
                            ks,
                            ws_piece(ws_ring[ks // 2], ks % 2, 0),
                            ws_piece(ws_ring[ks // 2], ks % 2, 1),
                            ws_piece(ws_ring[ks // 2], ks % 2, 2),
                            ws_piece(ws_ring[ks // 2], ks % 2, 3),
                            sc_c[ks],
                            acc,
                            acc_m1,
                            acc0,
                            acc1,
                            acc0_m1,
                            acc1_m1,
                        )
                        if const_expr(ks % 2 == 1):
                            rocdl.sched_barrier(0)
                            rocdl.s_wait_dscnt(0)
                            if live_n != 0:
                                ws_issue(
                                    ws_ring[ks // 2],
                                    src_n + fx.Int64((ks // 2) * 2048),
                                    1536,
                                )
                    emit_store_y2(r_y2_1, acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1)
                    emit_tag(sr_c)
                    sc_c = [fx.Int32(x) for x in sc_n]
                    c_i = uniform(c_i + 1)
                return sc_c

            if const_expr(scs is not None):
                # One chunk, weights already in LDS or registers.
                sr1 = uniform(c_start * WAVES + wave)
                r_y2_1 = rsrc_bounded(
                    p_y2 + fx.Int64(sr1) * fx.Int64(64),
                    64 * TOPK * LAT * 2
                    - ((112 - y_rows) * y_slots + (y_rows - 1)) * 64,
                )
                acc = Vec.filled(16, 0.0, fx.Float32)
                acc_m1 = Vec.filled(16, 0.0, fx.Float32)
                acc0 = Vec.filled(8, 0.0, fx.Float32)
                acc1 = Vec.filled(8, 0.0, fx.Float32)
                acc0_m1 = Vec.filled(8, 0.0, fx.Float32)
                acc1_m1 = Vec.filled(8, 0.0, fx.Float32)
                w_ks = [list(x) for x in d_buf]
                for ks in range_constexpr(W2_K128):
                    w_c = w_ks[ks]
                    if const_expr(ks + len(d_buf) < W2_K128):
                        w_ks.append(
                            [
                                dn_lds_piece(ks + len(d_buf), p)
                                for p in range_constexpr(4)
                            ]
                        )
                    acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1 = dn_wmma_step(
                        ks,
                        w_c[0],
                        w_c[1],
                        w_c[2],
                        w_c[3],
                        scs[ks],
                        acc,
                        acc_m1,
                        acc0,
                        acc1,
                        acc0_m1,
                        acc1_m1,
                    )
                emit_store_y2(r_y2_1, acc, acc_m1, acc0, acc1, acc0_m1, acc1_m1)
                return d_buf

            n_ch_rt = uniform(c_end - c_start)
            if const_expr(dn_chain):
                nxt_t = uniform(g_task + BLOCKS)
                d_out = [list(x) for x in d_buf]
                if nxt_t < total_g_tasks:
                    tl_n, cs_n, _ = decode_dn_task(nxt_t)
                    e_n = uniform(fx.ptr_load(rl.tile_expert.ptr + tl_n))
                    nx = dn_rsrcs(e_n, cs_n, nxt_t < total_g_tasks)
                    if n_ch_rt == 4:
                        d_out = run_dn_chunks(c_start, 4, d_buf, nx)
                    elif n_ch_rt == 3:
                        d_out = run_dn_chunks(c_start, 3, d_buf, nx)
                    elif n_ch_rt == 2:
                        d_out = run_dn_chunks(c_start, 2, d_buf, nx)
                    else:
                        d_out = run_dn_chunks(c_start, 1, d_buf, nx)
                else:
                    if n_ch_rt == 4:
                        run_dn_chunks(c_start, 4, d_buf)
                    elif n_ch_rt == 3:
                        run_dn_chunks(c_start, 3, d_buf)
                    elif n_ch_rt == 2:
                        run_dn_chunks(c_start, 2, d_buf)
                    else:
                        run_dn_chunks(c_start, 1, d_buf)
                return d_out
            elif const_expr(use_dn_ticket):
                if n_ch_rt == 4:
                    run_dn_chunks(c_start, 4, d_buf)
                elif n_ch_rt == 3:
                    run_dn_chunks(c_start, 3, d_buf)
                elif n_ch_rt == 2:
                    run_dn_chunks(c_start, 2, d_buf)
                else:
                    run_dn_chunks(c_start, 1, d_buf + solo)

            else:
                if n_ch_rt == 7:
                    run_dn_chunks(c_start, 7, d_buf)
                elif n_ch_rt == 4:
                    run_dn_chunks(c_start, 4, d_buf)
                elif n_ch_rt == 3:
                    run_dn_chunks(c_start, 3, d_buf)
                elif n_ch_rt == 2:
                    run_dn_chunks(c_start, 2, d_buf)
                else:
                    run_dn_chunks(c_start, 1, d_buf)

        stamp(51)
        stamp(54, 8)
        stamp(55, 11)
        if const_expr(ws):
            if dn_has_ug == 0:
                if const_expr(dn_dyn):
                    dn_r = dn_claim()
                    dn_claim_put(dn_r, fx.Int32(1))
                    dn_q = dn_get(fx.Int32(1))
                    dn_live, dn_tl, dn_cs, dn_e = dn_bind(dn_q)
                    ws_dn_src = ws_w2_src(dn_e, dn_cs)
                if const_expr(DN_LAG > 0):
                    for _lag in range_constexpr((DN_LAG + 126) // 127):
                        rocdl.s_sleep(min(127, DN_LAG - 127 * _lag))
                if const_expr(DN_LAGT > 0):
                    lag_n = uniform((n_tiles * DN_LAGT >> 4) - DN_LAG0)
                    while lag_n > 0:
                        rocdl.s_sleep(10)
                        lag_n = uniform(lag_n - 1)
                if dn_live != 0:
                    for m in range_constexpr(3):
                        ws_issue(ws_ring[m], ws_dn_src + fx.Int64(m * 2048), 1536)
                dn_sc = dn_scales(dn_e, dn_cs, dn_live != 0)
            stamp(52)
            if const_expr(dn_dyn):
                dn_seq = fx.Int32(1)
                dn_have = fx.Int32(0)
                if const_expr(dn_dyn == 2):
                    lds_barrier()
                while dn_q < dn_total:
                    dn_ret = run_down_task(dn_q, dn_par, [], dn_sc, dn_seq, dn_have)
                    dn_have = fx.Int32(dn_ret[W2_K128 + 1])
                    dn_sc = [dn_ret[i] for i in range_constexpr(W2_K128)]
                    dn_q = uniform(dn_ret[W2_K128])
                    dn_seq = uniform(dn_seq + 1)
                    dn_par = fx.Int32(1) - dn_par
            else:
                while g_task < total_g_tasks:
                    nxt_g_task = uniform(g_task + BLOCKS)
                    if const_expr(w2_plan):
                        _, pl_cs, pl_ce = decode_dn_task(g_task)
                        nxt_g_task = uniform(
                            pl_on.select(g_task + (pl_ce - pl_cs), nxt_g_task)
                        )
                        if const_expr(two_r):
                            nxt_g_task = uniform(
                                tr_on.select(
                                    tr_next(
                                        g_task,
                                        g_task + (pl_ce - pl_cs),
                                        pl_slot,
                                        n_tiles,
                                    ),
                                    nxt_g_task,
                                )
                            )
                    dn_sc = run_down_task(g_task, dn_par, [], dn_sc, nxt_g_task)
                    g_task = nxt_g_task
                    dn_par = fx.Int32(1) - dn_par
        elif const_expr(dn_tdm):
            if dn_lds_on != 0:
                if dn_has_ug == 0:
                    if const_expr(DN_LAG > 0):
                        for _lag in range_constexpr((DN_LAG + 126) // 127):
                            rocdl.s_sleep(min(127, DN_LAG - 127 * _lag))
                    dn_sc = dn_scales(dn_e, dn_cs, dn_go != 0)
                    if dn_go != 0:
                        dn_tdm_issue(dn_e, dn_cs)
                while g_task < total_g_tasks:
                    nxt_g_task = uniform(g_task + BLOCKS)
                    tdm_wait(0)
                    w_buf = [
                        [dn_lds_piece(ks, p) for p in range_constexpr(4)]
                        for ks in range_constexpr(dn_pre)
                    ]
                    stamp(52)
                    run_down_task(g_task, dn_par, w_buf, dn_sc)
                    if nxt_g_task < total_g_tasks:
                        # This wave has consumed its slice, so the next job can stream into it.
                        rocdl.sched_barrier(0)
                        rocdl.s_wait_dscnt(0)
                        tl_n, cs_n, _ = decode_dn_task(nxt_g_task)
                        e_n = uniform(fx.ptr_load(rl.tile_expert.ptr + tl_n))
                        dn_tdm_issue(e_n, cs_n)
                        dn_sc = dn_scales(e_n, cs_n, nxt_g_task < total_g_tasks)
                    g_task = nxt_g_task
                    dn_par = fx.Int32(1) - dn_par
            else:
                dv_buf = dn_prefetch(g_task)
                stamp(52)
                while g_task < total_g_tasks:
                    nxt_g_task = uniform(g_task + BLOCKS)
                    run_down_task(g_task, dn_par, dv_buf)
                    dv_buf = dn_prefetch(nxt_g_task)
                    g_task = nxt_g_task
                    dn_par = fx.Int32(1) - dn_par
        else:
            if const_expr(dn_early):
                if dn_has_ug == 0:
                    if const_expr(DN_LAG > 0):
                        for _lag in range_constexpr((DN_LAG + 126) // 127):
                            rocdl.s_sleep(min(127, DN_LAG - 127 * _lag))
                    d_buf = dn_prefetch(g_task)
            else:
                if const_expr(DN_LAG > 0 and short_decode):
                    lag_sl = (short_mix != 0).select(
                        (xcd_bid - serial_tasks) & (BLOCKS - 1), xcd_bid
                    )
                    if (xcd_bid >= serial_tasks) & (
                        lag_sl >= (full_tasks - serial_tasks) * 2
                    ):
                        for _lag in range_constexpr((DN_LAG + 126) // 127):
                            rocdl.s_sleep(min(127, DN_LAG - 127 * _lag))
                d_buf = dn_prefetch(g_task)
            stamp(52)
            stamp(56, 5)
            stamp(57, 8)
            stamp(58, 11)
            stamp(59, 15)
            while g_task < total_g_tasks:
                nxt_g_task = uniform(g_task + BLOCKS)
                if const_expr(w2_even):
                    _, ev_cs, ev_ce = decode_dn_task(g_task)
                    nxt_g_task = uniform(
                        ev_on.select(g_task + (ev_ce - ev_cs), nxt_g_task)
                    )
                if const_expr(dn_chain):
                    d_buf = run_down_task(g_task, dn_par, d_buf)
                else:
                    run_down_task(g_task, dn_par, d_buf)
                    if const_expr(dn_null):
                        if nxt_g_task < total_g_tasks:
                            d_buf = dn_prefetch(nxt_g_task)
                    else:
                        d_buf = dn_prefetch(nxt_g_task)
                g_task = nxt_g_task
                dn_par = fx.Int32(1) - dn_par

        tst(32)
        if const_expr(tl_on and TLT):
            lds_barrier()
            tst(31)
        if const_expr(dn_inv):
            lds_barrier()
        else:
            full_barrier()
        if const_expr(lat_inv == 2):
            if tid == 0:
                fx.ptr_store(fx.Int32(0), rl.upm.ptr)
        if (tid == 0) & (dn_inv < 2):
            # Every iteration adds BLOCKS, preserving the initial claim.
            ready_slot = (g_task & (BLOCKS - 1)) if use_dn_ticket else bid
            if const_expr(w2_even):
                ready_slot = ev_on.select(ev_slot, ready_slot)
            if const_expr(w2_plan):
                ready_slot = pl_on.select(pl_slot, ready_slot)
                if const_expr(two_r):
                    ready_slot = tr_on.select(pl_slot, ready_slot)
            mb_put_i32(p_down_rdy, ready_slot, fx.Int32(1), gen)

        lds_barrier()
        stamp(4)

        # =====================================================================
        # STAGE 5: COMBINE + RMSNORM (starting at combine_base)
        #          || ALL 112 UP-PROJ CTAs (0..111) STREAMING w_up_eff AT t=0!
        #          || ALL-B UPFRONT TDM SHARED DOWN PART 2 (CTAs 112..255)
        # =====================================================================
        tbid = uniform(half_tail_bid(bid)) if half_on & 1 else bid
        n_comb_ctas = uniform(m_rt * comb_splits * ar2_send)
        sd_ahead = bool(
            TAIL_SEND & 2
            and short_decode
            and split_ar2
            and combine_base == UP_N // 16
            and not NO_TW
            and use_peer_final
        )
        flip_one = None
        if const_expr(kda_flip):
            assert (
                split_ar2 and up_allb and not up_arr and not lat_inv and ar2_recv == 224
            )
            flip_tile = _flip_tile_of(tbid)
            flip_b = ml.body.kda_in.peek().b.ptr
            # shared-down workgroups with one tile. The others have a second one (sd_base below).
            flip_sd2 = uniform(fx.min(n_comb_ctas + 112, fx.Int32(ar2_recv - 80)))
            flip_one = (tbid < flip_sd2) | (tbid >= flip_sd2 + 80)
        elif const_expr(bool(dsa_flip)):
            assert (
                split_ar2 and up_allb and not up_arr and not lat_inv and ar2_recv == 224
            )
            flip_sd2 = uniform(fx.min(n_comb_ctas + 112, fx.Int32(ar2_recv - 80)))
            flip_one = (tbid < flip_sd2) | (tbid >= flip_sd2 + 80)
            dsa_lds = fx.Int32(fx.ptrtoint(ml.dsa.peek().buf.ptr))

        def _flip_ahead(n, on):
            # All products of this workgroup are done. Of the stage LDS only the partial sums behind them are still in use.
            if const_expr(bool(dsa_flip)):
                if on:
                    _dflip_front_first(
                        dsa_lds,
                        x_ptr,
                        tbid,
                        wave,
                        DFLIP_U_PRE if n == FLIP_U_PRE else DFLIP_S_PRE,
                    )
            elif on & (flip_tile < _KDA.xcc_tile_count()):
                _flip_first(flip_tile, wave, x_ptr, flip_b, n)

        if (tbid >= combine_base) & (tbid < combine_base + n_comb_ctas):
            c_idx = tbid - combine_base
            t_comb = c_idx // (comb_splits * ar2_send)
            c_part = c_idx % (comb_splits * ar2_send)
            arm_width = fx.Int32(comb_v4_per_cta // ar2_send)
            arm_base = c_part * arm_width
            comb_ok = fx.Int32(1)
            cb_tk = fx.Int32(0x04000000)  # far outside the ticket array: reads zero
            if const_expr(sd_ahead):
                # The tile this workgroup runs behind its packets (ns_idx below). The stage LDS is free, all waves are done with W2.
                sd_col = c_idx * 32
                sd_col = uniform((sd_col >= shard_start).select(sd_col + UP_N, sd_col))
                _sdown_ahead(
                    w_sdown_ptr + fx.Int64(sd_col) * fx.Int64(SH_I * 2),
                    tl_ab.b.ptr,
                    wave,
                    SH_I // sd_bk,
                    sd_bk,
                )
            tst(33)
            if const_expr(warm_on & 4):
                if wave == 12:
                    warm_line(
                        by_lane4(lane, latrs_peers)
                        + fx.Int64(
                            (
                                (rank * 64 + t_comb) * (LAT // 2)
                                + arm_base * 4
                                + (lane // 4) * 32
                            )
                            * 4
                        )
                    )
            if const_expr(warm_on & 8):
                if wave == 13:
                    warm_line(
                        (p_y2_inv if dn_inv else p_y2)
                        + fx.Int64(
                            (t_comb * TOPK + lane16) * (y_span * 2) + arm_base * 16
                        )
                    )
            if const_expr(use_dn_ticket):
                # A 112-thread TP1 partition can span two DOWN chunks per
                # wave. Each active 16-lane half then polls its own 16 tickets.
                poll_width = 32 if (comb_v4_per_cta // ar2_send) % 32 else TOPK
                if (tid < arm_width) & (lane < poll_width):
                    pick_lane = lane if poll_width == TOPK else lane % TOPK
                    route_tile = fx.ptr_load(
                        rl.route_id.ptr + (t_comb * TOPK + pick_lane)
                    )
                    is_early = route_tile < n_bulk
                    task0 = is_early.select(
                        route_tile * g_bulk,
                        bulk_tasks + (route_tile - n_bulk) * g_tail,
                    )
                    groups = is_early.select(g_bulk, g_tail)
                    chunk = (arm_base + tid) // 64
                    task_off = (groups == 1).select(
                        fx.Int32(0),
                        (groups == 2).select(
                            chunk >> 2,
                            (groups == 3).select(
                                fx.max(chunk - 1, fx.Int32(0)) >> 1, chunk
                            ),
                        ),
                    )
                    if const_expr(rotate_bulk):
                        # Invert the producer swap. Every bulk pair starts at an
                        # even ticket, so both tasks have the same bit 8.
                        task_off = task_off ^ is_early.select(
                            (task0 >> 8) & 1, fx.Int32(0)
                        )
                    if const_expr(short_decode):
                        high_bulk = is_early & (n_tiles >= 103)
                        task0 = high_bulk.select(route_tile, task0)
                        task_off = high_bulk.select(task_off * n_bulk, task_off)
                    ticket = (task0 + task_off) & (BLOCKS - 1)
                    if const_expr(w2_plan):
                        ticket = pl_on.select(
                            w2_plan_slot(route_tile * 7 + chunk, n_tiles), ticket
                        )
                        if const_expr(two_r):
                            ticket = tr_on.select(
                                tr_slot(route_tile * 7 + chunk, n_tiles), ticket
                            )
                    if const_expr(rotate_bulk):
                        # Map a consumed chunk back to the actual ticket.
                        # Each group has at most four rows, so two subtractions
                        # compute the index modulo its width exactly.
                        qtile = route_tile
                        if const_expr(
                            key.k2_entry
                            and key.tp_ranks == 4
                            and not key.shard_front
                            and key.act_mode == "a8w4"
                            and m_max == 48
                            and not short_decode
                            and not key.timeline
                        ):
                            # tile -> place in the job list
                            qtile = ((qtile >= qlo) & (qtile < qend)).select(
                                (qtile < qlo + qhid).select(qtile + qvis, qtile - qhid),
                                qtile,
                            )
                            qtile = qtile + qbase
                            qtile = (qtile >= n_tiles).select(qtile - n_tiles, qtile)
                        qseq = (qtile < quad_bulk).select(
                            qtile + (chunk >= 4).select(quad_bulk, fx.Int32(0)),
                            (chunk < 3).select(
                                quad_bulk + qtile,
                                n_tiles
                                + qtile * 2
                                - quad_bulk
                                + (chunk >= 5).select(fx.Int32(1), fx.Int32(0)),
                            ),
                        )
                        qwid = qe
                        if const_expr(
                            key.k2_entry
                            and key.tp_ranks == 4
                            and not key.shard_front
                            and key.act_mode == "a8w4"
                            and m_max == 48
                            and not short_decode
                            and not key.timeline
                        ):
                            qwid = (qmore != 0).select(ql, qe)
                        qfirst = (qseq >= qshift) & (qseq < qshift + qwid * qv)
                        qpos = qfirst.select(
                            qseq - qshift,
                            (qseq >= qshift + qwid * qv).select(qseq - qwid * qv, qseq),
                        )
                        if const_expr(
                            key.k2_entry
                            and key.tp_ranks == 4
                            and not key.shard_front
                            and key.act_mode == "a8w4"
                            and m_max == 48
                            and not short_decode
                            and not key.timeline
                        ):
                            # inner interval -> early CTA
                            qfirst = (
                                qfirst.select(fx.Int32(1), fx.Int32(0)) ^ qmore
                            ) != 0
                        qspan = qfirst.select(qe, ql)
                        qidx = (qpos >= 2 * qspan).select(qpos - 2 * qspan, qpos)
                        qidx = (qidx >= qspan).select(qidx - qspan, qidx)
                        qlast = qpos >= (qv - 1) * qspan
                        if const_expr(
                            key.k2_entry
                            and key.tp_ranks == 4
                            and not key.shard_front
                            and key.act_mode == "a8w4"
                            and m_max == 48
                            and not short_decode
                            and not key.timeline
                        ):
                            qlast = qlast & (
                                qpos < qv * qspan
                            )  # an extra row is not reversed
                        qidx = qlast.select(qspan - 1 - qidx, qidx)
                        qowner = qfirst.select(qidx, qidx + qe)
                        ticket = quad_active.select(qowner, ticket)
                    if const_expr(w2_even):
                        ticket = ev_on.select(
                            slot_of(route_tile * 7 + chunk, ev_regs, ev_y), ticket
                        )
                    if const_expr(cb_inc):
                        cb_tk = fx.Int32(ticket)
                    else:
                        comb_ok = (
                            fx.Int32(1)
                            if dn_inv >= 2
                            else mb_poll_one(p_down_rdy, ticket, gen, health_ptr, 6)
                        )
                rocdl.sched_barrier(0)
                tst(34)
                tst(37, 6)
            else:
                if tid < BLOCKS:
                    mb_poll_one(p_down_rdy, tid, gen, health_ptr, 6)
                lds_barrier()
            r_y2_c = rsrc(
                (p_y2_inv if dn_inv else p_y2)
                + fx.Int64(t_comb) * fx.Int64(TOPK * y_span * 2)
            )
            r_lo = rsrc(p_lat_out)
            ss = fx.Float32(0.0)
            v4_base = arm_base
            if (tid < arm_width) & (comb_ok == 1):
                v_idx = v4_base + tid
                if const_expr(rotate_bulk):
                    v_comb_off = (
                        (v_idx // y_vectors) * (y_vectors * y_slots)
                        + (v_idx % y_vectors)
                    ) * 4
                else:
                    v_comb_off = v_idx * 4
                s0 = fx.Float32(0.0)
                s1 = fx.Float32(0.0)
                s2 = fx.Float32(0.0)
                s3 = fx.Float32(0.0)
                s4 = fx.Float32(0.0)
                s5 = fx.Float32(0.0)
                s6 = fx.Float32(0.0)
                s7 = fx.Float32(0.0)
                if const_expr(cb_inc):

                    def cb_row(qk):
                        return Vec(
                            bo.buffer_load(
                                r_y2_c,
                                v_comb_off + qk * (y_span // 2),
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=CPOL_DEV,
                            )
                        )

                    def cb_gate():
                        return Vec(
                            bo.buffer_load(
                                rsrc_bounded(p_down_rdy, lay["down_rdy"][1]),
                                cb_tk * 2,
                                vec_width=2,
                                dtype=T.i32,
                                cache_modifier=CPOL_DEV,
                            )
                        )

                    y2v = _collect_rows(
                        cb_row,
                        cb_gate,
                        lambda g: ballot32(g[1] == gen),
                        TOPK,
                        1 if dn_inv else 0,
                        fx.Int32((1 << TOPK) - 1),
                        health_ptr,
                        6,
                        v_idx,
                        gen,
                        None,
                        (lambda: tst(64)) if tl_on and TLT else None,
                        (lambda n: tsv(65, n)) if tl_on and TLT else None,
                    )
                    rocdl.sched_barrier(0)
                    tst(35)
                    for qk in range_constexpr(TOPK):
                        v4 = [
                            (y2v[4 * qk + j] ^ fx.Int32(-1))
                            if dn_inv
                            else y2v[4 * qk + j]
                            for j in range(4)
                        ]
                        s0 = s0 + bf_lo(v4[0])
                        s1 = s1 + bf_hi(v4[0])
                        s2 = s2 + bf_lo(v4[1])
                        s3 = s3 + bf_hi(v4[1])
                        s4 = s4 + bf_lo(v4[2])
                        s5 = s5 + bf_hi(v4[2])
                        s6 = s6 + bf_lo(v4[3])
                        s7 = s7 + bf_hi(v4[3])
                elif const_expr(dn_inv):

                    def y2_all():
                        vs = [
                            Vec(
                                bo.buffer_load(
                                    r_y2_c,
                                    v_comb_off + qk * (y_span // 2),
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )
                            for qk in range(TOPK)
                        ]
                        return Vec.from_elements(
                            [v[j] for v in vs for j in range(4)], fx.Int32
                        )

                    def y2_missing(v):
                        lo = fx.Uint32(v[0])
                        for j in range_constexpr(1, 4 * TOPK):
                            lo = fx.min(lo, fx.Uint32(v[j]))
                        return lo == fx.Uint32(0)

                    r_y2_b = rsrc_bounded(
                        p_y2_inv + fx.Int64(t_comb) * fx.Int64(TOPK * y_span * 2),
                        TOPK * y_span * 2,
                    )

                    def y2_more(v):
                        vs = []
                        for qk in range_constexpr(TOPK):
                            q = [fx.Uint32(v[4 * qk + j]) for j in range(4)]
                            miss = fx.min(
                                fx.min(q[0], q[1]), fx.min(q[2], q[3])
                            ) == fx.Uint32(0)
                            vs.append(
                                Vec(
                                    bo.buffer_load(
                                        r_y2_b,
                                        miss.select(
                                            v_comb_off + qk * (y_span // 2),
                                            fx.Int32(0x10000000),
                                        ),
                                        vec_width=4,
                                        dtype=T.i32,
                                        cache_modifier=CPOL_DEV,
                                    )
                                )
                            )
                        return Vec.from_elements(
                            [
                                v[4 * qk + j] | vs[qk][j]
                                for qk in range(TOPK)
                                for j in range(4)
                            ],
                            fx.Int32,
                        )

                    if const_expr(dn_tag):
                        tg_off = (
                            (t_comb * TOPK + lane % 16) * 112
                            + arm_base // 4
                            + wave * 8
                            + (lane // 16) * 4
                        )

                        def _tg_load():
                            return Vec(
                                bo.buffer_load(
                                    rsrc(p_y2_tag),
                                    tg_off,
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )

                        def _tg_open(v):
                            return (
                                (v[0] != gen)
                                | (v[1] != gen)
                                | (v[2] != gen)
                                | (v[3] != gen)
                            )

                        _spin_bounded(_tg_load, _tg_open, health_ptr, 6, tg_off, gen)
                        rocdl.sched_barrier(0)
                        tst(34)
                        tst(37, 6)
                    if const_expr(dn_inv == 3):

                        def y2_row(qk):
                            return Vec(
                                bo.buffer_load(
                                    r_y2_c,
                                    v_comb_off + qk * (y_span // 2),
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )

                        y2v = _spin_rows(
                            y2_row,
                            TOPK,
                            fx.Int32((1 << TOPK) - 1),
                            health_ptr,
                            6,
                            v_idx,
                            gen,
                        )
                    elif const_expr(dn_inv == 2):
                        y2v = _spin_refill(
                            y2_more,
                            Vec.filled(4 * TOPK, 0, fx.Int32),
                            y2_missing,
                            health_ptr,
                            6,
                            v_idx,
                            gen,
                        )
                    else:
                        y2v = _spin_bounded(
                            y2_all, y2_missing, health_ptr, 6, v_idx, gen
                        )
                    rocdl.sched_barrier(0)
                    tst(35)
                    for qk in range_constexpr(TOPK):
                        v4 = [
                            y2v[4 * qk + j] ^ fx.Int32(-1) for j in range_constexpr(4)
                        ]
                        s0 = s0 + bf_lo(v4[0])
                        s1 = s1 + bf_hi(v4[0])
                        s2 = s2 + bf_lo(v4[1])
                        s3 = s3 + bf_hi(v4[1])
                        s4 = s4 + bf_lo(v4[2])
                        s5 = s5 + bf_hi(v4[2])
                        s6 = s6 + bf_lo(v4[3])
                        s7 = s7 + bf_hi(v4[3])
                elif const_expr(m_max <= 48 and fast_route and comb_splits == 1):
                    loads = [
                        Vec(
                            bo.buffer_load(
                                r_y2_c,
                                v_comb_off + qk * (y_span // 2),
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=CPOL_DEV,
                            )
                        )
                        for qk in range_constexpr(TOPK)
                    ]
                    rocdl.sched_barrier(0)
                    if const_expr(tl_on and TLT):
                        rocdl.s_wait_loadcnt(0)
                        tst(35)
                    for qk in range_constexpr(TOPK):
                        v4 = loads[qk]
                        s0 = s0 + bf_lo(v4[0])
                        s1 = s1 + bf_hi(v4[0])
                        s2 = s2 + bf_lo(v4[1])
                        s3 = s3 + bf_hi(v4[1])
                        s4 = s4 + bf_lo(v4[2])
                        s5 = s5 + bf_hi(v4[2])
                        s6 = s6 + bf_lo(v4[3])
                        s7 = s7 + bf_hi(v4[3])
                else:
                    for kb in range_constexpr(TOPK // 4):
                        loads = [
                            Vec(
                                bo.buffer_load(
                                    r_y2_c,
                                    v_comb_off + (kb * 4 + qk) * (y_span // 2),
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )
                            for qk in range_constexpr(4)
                        ]
                        for qk in range_constexpr(4):
                            v4 = loads[qk]
                            s0 = s0 + bf_lo(v4[0])
                            s1 = s1 + bf_hi(v4[0])
                            s2 = s2 + bf_lo(v4[1])
                            s3 = s3 + bf_hi(v4[1])
                            s4 = s4 + bf_lo(v4[2])
                            s5 = s5 + bf_hi(v4[2])
                            s6 = s6 + bf_lo(v4[3])
                            s7 = s7 + bf_hi(v4[3])
                b0 = bf16_round(s0)
                b1 = bf16_round(s1)
                b2 = bf16_round(s2)
                b3 = bf16_round(s3)
                b4 = bf16_round(s4)
                b5 = bf16_round(s5)
                b6 = bf16_round(s6)
                b7 = bf16_round(s7)
                out_v4 = Vec.from_elements(
                    [
                        bf16_pair_i32(b0, b1),
                        bf16_pair_i32(b2, b3),
                        bf16_pair_i32(b4, b5),
                        bf16_pair_i32(b6, b7),
                    ],
                    fx.Int32,
                )
                if const_expr(tp_ranks > 1):
                    # In-kernel TP4 Latent Sentinel All-Reduce (overlapped with up_proj B-tiles!)
                    clean_v4 = sent_canon_bf16_v4(out_v4)
                    dst_dw = (rank * 64 + t_comb) * (LAT // 2) + v_idx * 4
                    if const_expr(split_ar2):
                        # Sender CTAs can enter shared-down immediately after XGMI issue.
                        for p_i in range_constexpr(tp_ranks):
                            bo.buffer_store(
                                clean_v4,
                                rsrc(latrs_peers[p_i]),
                                dst_dw,
                                cache_modifier=CPOL_SYS,
                            )
                        tst(36)
                        tst(38, 6)
                        if const_expr(dn_inv and not clr_late):
                            # Empty again for the next launch.
                            for qk in range_constexpr(TOPK):
                                bo.buffer_store(
                                    Vec.filled(4, 0, fx.Int32),
                                    r_y2_c,
                                    v_comb_off + qk * (y_span // 2),
                                    cache_modifier=CPOL_DEV,
                                )
                    else:
                        for p_i in range_constexpr(tp_ranks - 1):
                            remote = (rank <= p_i).select(
                                latrs_peers[p_i + 1], latrs_peers[p_i]
                            )
                            bo.buffer_store(
                                clean_v4, rsrc(remote), dst_dw, cache_modifier=CPOL_SYS
                            )
                        r0, r1, r2, r3, r4, r5, r6, r7 = poll_sent_latent_remote_sum(
                            clean_v4,
                            rank,
                            latrs_own,
                            64 * (LAT // 2),
                            t_comb * (LAT // 2) + v_idx * 4,
                            tp_ranks,
                            health_ptr,
                            err_bases,
                            own_err,
                            23,
                        )
                        b0 = bf16_round(r0)
                        b1 = bf16_round(r1)
                        b2 = bf16_round(r2)
                        b3 = bf16_round(r3)
                        b4 = bf16_round(r4)
                        b5 = bf16_round(r5)
                        b6 = bf16_round(r6)
                        b7 = bf16_round(r7)
                        out_v4 = Vec.from_elements(
                            [
                                bf16_pair_i32(b0, b1),
                                bf16_pair_i32(b2, b3),
                                bf16_pair_i32(b4, b5),
                                bf16_pair_i32(b6, b7),
                            ],
                            fx.Int32,
                        )
                if const_expr(not split_ar2):
                    bo.buffer_store(
                        out_v4,
                        r_lo,
                        t_comb * (LAT // 2) + v_idx * 4,
                        cache_modifier=CPOL_DEV,
                    )
                    ss = (
                        b0 * b0
                        + b1 * b1
                        + b2 * b2
                        + b3 * b3
                        + b4 * b4
                        + b5 * b5
                        + b6 * b6
                        + b7 * b7
                    )
            if const_expr(not split_ar2):
                w_ss = wave32_sum_f32(ss)
                if lane == 0:
                    fx.ptr_store(w_ss, rl.pss_tmp.ptr + wave)
                full_barrier()
                if tid == 0:
                    tot_ss = fx.Float32(0.0)
                    for w_i in range_constexpr(WAVES):
                        tot_ss = tot_ss + fx.ptr_load(rl.pss_tmp.ptr + w_i)
                    mb_put_i32(p_pss, c_idx, tot_ss, gen)
                lds_barrier()

            else:
                if const_expr(early_combine):
                    # Drain the latent packets before some of these CTAs
                    # can enter their UP wait for the receiver's norm.
                    rocdl.s_wait_storecnt(0)
                lds_barrier()

        stamp(12)
        if const_expr(PF_TAIL and short_decode):
            _prefetch_stage(wave, 5, 0, PF_TAIL)
        if const_expr(short_decode and TAIL_UP > 0):
            if tbid < UP_N // 16:
                _nap(TAIL_UP)
        if const_expr(short_decode and TAIL_SD > 0):
            if tbid >= combine_base + n_comb_ctas:
                _nap(TAIL_SD)
        if tbid < (
            UP_N // 16
        ):  # CTAs 0..111: up_proj (ALL 7 B-tiles = 114.7 KB upfront!)
            up_tile = tbid

            # Stage 5 shared-down writes its shard and publishes a separate
            # release ticket while AR2 is in flight. Overlap the two waits.
            hoist_shp = split_ar2 and up_allb and use_peer_final and m_max <= 16
            up_keep = {}

            def _shp_ahead():
                # Last wave, four lanes per row: the shard's two dwords and the row's norm, before the products and without waiting.
                ix = tid - 480
                on_ix = (ix >= 0) & (ix < m_rt * 4)
                up_keep["shp"] = Vec(
                    bo.buffer_load(
                        rsrc_bounded(p_shp, lay["shp"][1]),
                        on_ix.select(
                            ((ix // 4) * UP_N + up_tile * 16 + (ix % 4) * 4) // 2,
                            fx.Int32(0x10000000),
                        ),
                        vec_width=2,
                        dtype=T.i32,
                        cache_modifier=CPOL_DEV,
                    )
                )
                if const_expr(lat_inv == 1):
                    up_keep["pss"] = Vec(
                        bo.buffer_load(
                            rsrc_bounded(p_pss, lay["pss"][1]),
                            on_ix.select((ix // 4) * 2, fx.Int32(0x10000000)),
                            vec_width=2,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )

            def _up_latents():
                # Rows go to LDS as they arrive: 448 lanes x 16 B per row, in the layout the TDM would write.
                if tid < LAT // 8:
                    a_byte = (
                        fx.Int32(fx.ptrtoint(tl_ab.a.ptr))
                        + ((tid // 64) * (m_max * up_row) + (tid % 64) * 8) * 2
                    )

                    def _row(r):
                        return Vec(
                            bo.buffer_load(
                                rsrc(p_lat_inv),
                                r * (LAT // 2) + tid * 4,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=CPOL_DEV,
                            )
                        )

                    def _put(r, w4):
                        fx.ptr_store(
                            Vec.from_elements(
                                [w4[j] ^ fx.Int32(-1) for j in range(4)], fx.Int32
                            ),
                            fx.inttoptr(
                                fx.PointerType.get(
                                    fx.Int32.ir_type, fx.AddressSpace.Shared, 16
                                ),
                                a_byte + r * (up_row * 2),
                            ),
                        )

                    if const_expr(lat_inv == 2):
                        _collect_rows(
                            _row,
                            lambda: fx.Int32(
                                fx.generic_load(
                                    rl.upm.ptr,
                                    dtype=fx.Int32,
                                    volatile=True,
                                    memory_order=fx.AtomicOrdering.Monotonic,
                                    syncscope=fx.rocdl.SyncScope.WorkgroupOneAs,
                                )
                            ),
                            lambda g: uniform(g),
                            8,
                            1,
                            (fx.Int32(1) << m_rt) - 1,
                            health_ptr,
                            8,
                            tid,
                            gen,
                            _put,
                            (lambda: tst(66)) if tl_on and TLT else None,
                            (lambda n: tsv(67, n)) if tl_on and TLT else None,
                        )
                    else:
                        _spin_rows(
                            _row,
                            8,
                            (fx.Int32(1) << m_rt) - 1,
                            health_ptr,
                            8,
                            tid,
                            gen,
                            _put,
                        )
                if const_expr(lat_inv == 2):
                    # Wave 14 alone polls the norm flags, one lane per row, and hands the rows on through LDS.
                    if wave == 14:
                        up_all = uniform((fx.Int32(1) << m_rt) - 1)
                        up_got = fx.Int32(0)
                        up_t0 = now_ticks()
                        up_why = fx.Int32(0)
                        up_it = fx.Int32(0)
                        while (up_got != up_all) & (up_why == 0):
                            pv2 = Vec(
                                bo.buffer_load(
                                    rsrc_bounded(p_pss, lay["pss"][1]),
                                    (lane < m_rt).select(
                                        lane * 2, fx.Int32(0x10000000)
                                    ),
                                    vec_width=2,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )
                            up_new = uniform(fx.Int32(ballot32(pv2[1] == gen)))
                            if up_new != up_got:
                                if pv2[1] == gen:
                                    fx.ptr_store(
                                        hw_rsq(
                                            fx.Int32(pv2[0]).bitcast(fx.Float32)
                                            * fx.Float32(1.0 / LAT)
                                            + norm_eps
                                        ),
                                        rl.rstd.ptr + lane,
                                    )
                                if lane == 0:
                                    fx.ptr_store(up_new, rl.upm.ptr)
                                up_got = uniform(up_new)
                            up_it = uniform(up_it + 1)
                            if (up_it & 63) == 0:
                                up_bad = (
                                    fx.Int32(
                                        bo.buffer_load(
                                            rsrc(health_ptr),
                                            0,
                                            vec_width=1,
                                            dtype=T.i32,
                                            cache_modifier=CPOL_DEV,
                                        )
                                    )
                                    != 0
                                )
                                up_late = (now_ticks() - up_t0) > fx.Int64(WAIT_TICKS)
                                up_why = uniform(
                                    up_bad.select(
                                        fx.Int32(2),
                                        up_late.select(fx.Int32(1), fx.Int32(0)),
                                    )
                                )
                        if up_why == 1:
                            if lane == 0:
                                bo.buffer_store(
                                    fx.Int32(1),
                                    rsrc(health_ptr),
                                    0,
                                    cache_modifier=CPOL_DEV,
                                )
                            rocdl.s_wait_storecnt(0)
                stamp(13)

            def _wait_up_inputs():
                if const_expr(kda_flip):
                    up_keep["w_in"] = _flip_vread(flip_tile, wave, lane, x_ptr)
                tst(43)
                if const_expr(lat_inv):
                    if tid == 480:
                        mb_poll_one(p_shp_rdy, up_tile // 2, gen, health_ptr, 9)
                    _shp_ahead()
                    return
                if const_expr(warm_on & 16):
                    if wave == 7:
                        warm_line(
                            by_lane4(lane, finals_peers)
                            + fx.Int64(
                                (
                                    (rank * 64 + lane // 4) * (H // 2)
                                    + (shard_start + up_tile * 16) // 2
                                )
                                * 4
                            )
                        )
                if const_expr(hoist_shp):
                    if tid == 480:
                        mb_poll_one(p_shp_rdy, up_tile // 2, gen, health_ptr, 9)
                if const_expr(comb_splits == 1):
                    if tid < m_rt:
                        pv = mb_poll_one(p_pss, tid, gen, health_ptr, 8).bitcast(
                            fx.Float32
                        )
                        rv = hw_rsq(pv * fx.Float32(1.0 / LAT) + norm_eps)
                        fx.ptr_store(rv, rl.rstd.ptr + tid)
                    if const_expr(shp_pre):
                        _shp_ahead()
                    lds_barrier()
                else:
                    if tid < n_comb_ctas:
                        pv = mb_poll_one(p_pss, tid, gen, health_ptr, 8).bitcast(
                            fx.Float32
                        )
                        fx.ptr_store(pv, rl.pss_tmp.ptr + tid)
                    lds_barrier()
                    if tid < m_rt:
                        tot_t = fx.Float32(0.0)
                        for sp in range_constexpr(comb_splits):
                            tot_t = tot_t + fx.ptr_load(
                                rl.pss_tmp.ptr + (tid * comb_splits + sp)
                            )
                        rv = hw_rsq(tot_t * fx.Float32(1.0 / LAT) + norm_eps)
                        fx.ptr_store(rv, rl.rstd.ptr + tid)
                    lds_barrier()
                stamp(13)

            w_up_ptr = w_up_eff_ptr + fx.Int64(up_tile * 16 * LAT * 2)
            if const_expr(up_arr and use_peer_final):
                # The last row to arrive then waits for one short load, not for the load of all rows.
                row_n = 7 * up_row
                for kt in range_constexpr(7):
                    if wave == kt:
                        tdm_load(
                            tdm_group0(
                                fx.Int32(fx.ptrtoint(tl_ab.b.ptr))
                                + kt * 16 * up_row * 2,
                                w_up_ptr + fx.Int64(kt * up_bk * 2),
                            ),
                            tdm_group1_padded(
                                up_bk,
                                16,
                                2,
                                stride=LAT,
                                pad_interval=up_bk,
                                pad_amount=BF16_LDS_PAD,
                            ),
                            cache_policy=CPOL_NT,
                        )
                ua_g1 = tdm_group1_padded(
                    up_bk,
                    7,
                    2,
                    stride=up_bk,
                    pad_interval=up_bk,
                    pad_amount=BF16_LDS_PAD,
                )
                ua_lds = fx.Int32(fx.ptrtoint(tl_ab.a.ptr))
                ua_red = tl_red.ptr + 2 * UP_GRP * row_n // 2
                ua_mma = fx.make_mma_atom(
                    rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32)
                )
                ua_acc = fx.make_rmem_tensor(8, fx.Float32)
                ua_b = fx.make_rmem_tensor(16, fx.BFloat16)
                ua_a = fx.make_rmem_tensor(16, fx.BFloat16)

                def _ua_flags():
                    # One lane reads two rows: value and generation of rows 2 * lane and 2 * lane + 1.
                    return Vec(
                        bo.buffer_load(
                            rsrc_bounded(p_pss, lay["pss"][1]),
                            (lane * 2 < m_rt).select(lane * 4, fx.Int32(0x10000000)),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )

                def _ua_new(v, w, taken):
                    return fx.Int32(
                        ballot32((v[2 * w + 1] == gen) & (lane * 2 + w < m_rt))
                    ) & (taken ^ fx.Int32(-1))

                def _ua_low(x):
                    return popcnt32((x & (fx.Int32(0) - x)) - 1)

                ua_t0 = fx.Int32(0)  # rows already taken, bit i = row 2 * i
                ua_t1 = fx.Int32(0)  # bit i = row 2 * i + 1
                ua_left = uniform(m_rt)
                ua_buf = fx.Int32(0)
                ua_on = fx.Int32(
                    0
                )  # 1 = a group is in flight or loaded in buffer ua_buf
                ua_row = fx.Int32(-1)  # the row of this wave in that group
                ua_first = fx.Int32(1)
                lds_barrier()  # nobody reads scan any more
                while (ua_left > 0) | (ua_on != 0):
                    # The shard's values for the current row, on the way while the row itself still loads.
                    ua_mine = (ua_row >= 0) & (lane < 4)
                    ua_shp = Vec(
                        bo.buffer_load(
                            rsrc_bounded(p_shp, lay["shp"][1]),
                            ua_mine.select(
                                (ua_row * UP_N + up_tile * 16 + lane * 4) // 2,
                                fx.Int32(0x10000000),
                            ),
                            vec_width=2,
                            dtype=T.i32,
                            cache_modifier=CPOL_DEV,
                        )
                    )
                    if wave == 0:
                        n0 = fx.Int32(0)
                        n1 = fx.Int32(0)
                        if ua_left > 0:
                            need = uniform(fx.min(ua_left, fx.Int32(UP_GRP)))
                            fv = _ua_flags()
                            if ua_on == 0:
                                # Nothing to compute meanwhile: wait for a full group.
                                fv = _spin_bounded(
                                    _ua_flags,
                                    lambda v: (
                                        popcnt32(_ua_new(v, 0, ua_t0))
                                        + popcnt32(_ua_new(v, 1, ua_t1))
                                        < need
                                    ),
                                    health_ptr,
                                    8,
                                    lane,
                                    gen,
                                )
                            n0 = _ua_new(fv, 0, ua_t0)
                            n1 = _ua_new(fv, 1, ua_t1)
                            few = popcnt32(n0) + popcnt32(n1) < need
                            # Too few after the wait: it timed out and the error word is set. Go on with all rows so that the loop ends.
                            all0 = (ua_on == 0).select(
                                fx.Int32(ballot32(lane * 2 < m_rt))
                                & (ua_t0 ^ fx.Int32(-1)),
                                fx.Int32(0),
                            )
                            all1 = (ua_on == 0).select(
                                fx.Int32(ballot32(lane * 2 + 1 < m_rt))
                                & (ua_t1 ^ fx.Int32(-1)),
                                fx.Int32(0),
                            )
                            n0 = few.select(all0, n0)
                            n1 = few.select(all1, n1)
                            for w in range_constexpr(2):
                                if (((n0, n1)[w] >> lane) & 1) != 0:
                                    fx.ptr_store(
                                        hw_rsq(
                                            fx.Int32(fv[2 * w]).bitcast(fx.Float32)
                                            * fx.Float32(1.0 / LAT)
                                            + norm_eps
                                        ),
                                        rl.rstd.ptr + (lane * 2 + w),
                                    )
                        if lane == 0:
                            fx.ptr_store(n0, rl.scan.ptr)
                            fx.ptr_store(n1, rl.scan.ptr + 1)
                    tdm_wait(0)
                    lds_barrier()
                    stamp(13)
                    n0a = uniform(fx.ptr_load(rl.scan.ptr))
                    n1a = uniform(fx.ptr_load(rl.scan.ptr + 1))
                    in0 = ((n0a >> lane) & 1) != 0
                    in1 = ((n1a >> lane) & 1) != 0
                    rk0 = lanes_below32(n0a, lane)
                    rk1 = popcnt32(n0a) + lanes_below32(n1a, lane)
                    # Wave w takes the w-th new row.
                    me0 = fx.Int32(ballot32(in0 & (rk0 == wave) & (rk0 < UP_GRP)))
                    me1 = fx.Int32(ballot32(in1 & (rk1 == wave) & (rk1 < UP_GRP)))
                    nx_row = uniform(
                        (me0 != 0).select(
                            _ua_low(me0) * 2,
                            (me1 != 0).select(_ua_low(me1) * 2 + 1, fx.Int32(-1)),
                        )
                    )
                    go0 = fx.Int32(ballot32(in0 & (rk0 < UP_GRP)))
                    go1 = fx.Int32(ballot32(in1 & (rk1 < UP_GRP)))
                    ua_t0 = uniform(ua_t0 | go0)
                    ua_t1 = uniform(ua_t1 | go1)
                    ua_left = uniform(ua_left - popcnt32(go0) - popcnt32(go1))
                    if nx_row >= 0:
                        tdm_load(
                            tdm_group0(
                                ua_lds + ((ua_buf ^ 1) * UP_GRP + wave) * (row_n * 2),
                                p_lat_out + fx.Int64(nx_row) * fx.Int64(LAT * 2),
                            ),
                            ua_g1,
                            cache_policy=CPOL_DEV,
                        )
                    if ua_on != 0:
                        ua_acc.store(Vec.filled(8, 0.0, fx.Float32))
                        a_row = (
                            ua_buf * UP_GRP + fx.min(lane % 16, fx.Int32(UP_GRP - 1))
                        ) * row_n
                        for kt in range_constexpr(7):
                            k_at = wave * 32 + (lane // 16) * 8
                            b_at = (kt * 16 + lane % 16) * up_row + k_at
                            a_at = a_row + kt * up_row + k_at
                            b0 = Vec(
                                fx.ptr_load(
                                    tl_ab.b.ptr + b_at,
                                    result_type=T.vec(8, fx.BFloat16.ir_type),
                                )
                            )
                            b1 = Vec(
                                fx.ptr_load(
                                    tl_ab.b.ptr + (b_at + 16),
                                    result_type=T.vec(8, fx.BFloat16.ir_type),
                                )
                            )
                            a0 = Vec(
                                fx.ptr_load(
                                    tl_ab.a.ptr + a_at,
                                    result_type=T.vec(8, fx.BFloat16.ir_type),
                                )
                            )
                            a1 = Vec(
                                fx.ptr_load(
                                    tl_ab.a.ptr + (a_at + 16),
                                    result_type=T.vec(8, fx.BFloat16.ir_type),
                                )
                            )
                            ua_b.store(b0.shuffle(b1, list(range(16))))
                            ua_a.store(a0.shuffle(a1, list(range(16))))
                            fx.gemm(ua_mma, ua_acc, ua_b, ua_a, ua_acc)
                        ua_v = ua_acc.load()
                        for i in range_constexpr(8):
                            fx.ptr_store(
                                ua_v[i],
                                ua_red
                                + _red_addr(
                                    wave * 16 + lane % 16,
                                    16,
                                    (lane // 16) * 8,
                                    i,
                                    red_layout,
                                ),
                            )
                    # The shared-down shard is needed from the second round on. The first group of rows loads meanwhile.
                    if (ua_first != 0) & (tid == 480):
                        mb_poll_one(p_shp_rdy, up_tile // 2, gen, health_ptr, 9)
                    ua_first = fx.Int32(0)
                    # In every round, also without a group: the next round overwrites scan, so all waves must have read it.
                    lds_barrier()
                    if ua_on != 0:
                        if ua_mine:
                            rv = fx.ptr_load(rl.rstd.ptr + ua_row)
                            sums = [fx.Float32(0.0) for _ in range_constexpr(4)]
                            for wk_i in range_constexpr(WAVES):
                                for j in range_constexpr(4):
                                    sums[j] = sums[j] + fx.ptr_load(
                                        ua_red
                                        + _red_addr(
                                            wk_i * 16 + wave,
                                            16,
                                            lane * 4,
                                            j,
                                            red_layout,
                                        )
                                    )
                            parts = [
                                fx.Int32(
                                    bf16_pair_i32(
                                        sums[2 * j] * rv + bf_lo(ua_shp[j]),
                                        sums[2 * j + 1] * rv + bf_hi(ua_shp[j]),
                                    )
                                )
                                for j in range_constexpr(2)
                            ]
                            pws = [
                                parts[0],
                                parts[1],
                                parts[0].shuffle_xor(1, WAVE_SIZE),
                                parts[1].shuffle_xor(1, WAVE_SIZE),
                            ]
                            if (lane & 1) == 0:
                                pw4 = sent_canon_bf16_v4(
                                    Vec.from_elements(pws, fx.Int32)
                                )
                                dst_dw = (rank * 64 + ua_row) * (H // 2) + (
                                    shard_start + up_tile * 16 + lane * 4
                                ) // 2
                                for p_i in range_constexpr(tp_ranks):
                                    bo.buffer_store(
                                        pw4,
                                        rsrc(finals_peers[p_i]),
                                        dst_dw,
                                        cache_modifier=CPOL_SYS,
                                    )
                    ua_on = uniform(((n0a | n1a) != 0).select(fx.Int32(1), fx.Int32(0)))
                    ua_row = uniform(nx_row)
                    ua_buf = uniform(ua_buf ^ 1)
            elif const_expr(up_allb):
                if const_expr(phase_up_weights):
                    # Only B-only waves. Wave 0 polls p_pss. Wave 15 waits for the shard.
                    if (wave >= 1) & (wave <= 6):
                        _nap(112)
                        if ((tbid & 7) == 5) | ((tbid & 7) == 6):
                            _nap(64)
                _bf16_tdm_gemm_allb(
                    p_lat_out + fx.Int64((bid & (lat_cp - 1)) * (m_max * LAT * 2))
                    if lat_cp > 1
                    else p_lat_out,
                    w_up_ptr,
                    m_rt,
                    LAT // up_bk,
                    up_bk,
                    LAT,
                    LAT,
                    m_max,
                    16,
                    up_a_nb,
                    tl_ab.a.ptr,
                    tl_ab.b.ptr,
                    tl_red.ptr,
                    wave,
                    lane,
                    cpol_a=CPOL_DEV,
                    red_mode=red_layout,
                    cpol_b=CPOL_NT,
                    on_before_a=_wait_up_inputs,
                    on_a=(lambda: tst(44)) if TLT else None,
                    on_done=(
                        lambda: _flip_vcommit(
                            flip_tile, wave, lane, x_ptr, flip_b, up_keep["w_in"]
                        )
                    )
                    if kda_flip and not UP_SEND_FIRST
                    else (lambda: _flip_uahead(flip_tile, wave, x_ptr, flip_b))
                    if kda_flip and UP_LOAD_FIRST
                    else (lambda: _flip_ahead(FLIP_U_PRE, tbid >= 0))
                    if dsa_flip
                    else (lambda: tst(45))
                    if TLT
                    else None,
                    a_poll=_up_latents if lat_inv else None,
                    up8=phase_up_weights,
                )
            else:
                _wait_up_inputs()
                _bf16_tdm_gemm_deep(
                    p_lat_out,
                    w_up_ptr,
                    m_rt,
                    0,
                    LAT // up_bk,
                    up_bk,
                    LAT,
                    LAT,
                    m_max,
                    16,
                    3,
                    1,
                    tl_ab.a.ptr,
                    tl_ab.b.ptr,
                    tl_red.ptr,
                    wave,
                    lane,
                    cpol_a=CPOL_DEV,
                    red_mode=red_layout,
                    cpol_b=CPOL_NT,
                )
            if const_expr(not hoist_shp and not (up_arr and use_peer_final)):
                if tid == 0:
                    mb_poll_one(p_shp_rdy, up_tile // 2, gen, health_ptr, 9)
                lds_barrier()
            r_shp = rsrc(p_shp)
            if const_expr(up_arr and use_peer_final):
                pass
            elif const_expr(use_peer_final):
                if const_expr(short_decode):
                    # Keep the original serial K-wave order. Neighboring lanes
                    # supply the remaining words of each aligned v4 packet.
                    idx = tid - 480 if hoist_shp else tid
                    if (idx >= 0) & (idx < m_rt * 4):
                        t_idx = idx // 4
                        c0 = (idx % 4) * 4
                        if const_expr(lat_inv == 1):
                            pv_n = fx.Int32(up_keep["pss"][0])
                            if up_keep["pss"][1] != gen:
                                pv_n = mb_poll_one(p_pss, t_idx, gen, health_ptr, 8)
                            rv = hw_rsq(
                                pv_n.bitcast(fx.Float32) * fx.Float32(1.0 / LAT)
                                + norm_eps
                            )
                        else:
                            rv = fx.ptr_load(rl.rstd.ptr + t_idx)
                        if const_expr(shp_pre):
                            shp = up_keep["shp"]
                        else:
                            shoff = (t_idx * UP_N + up_tile * 16 + c0) // 2
                            shp = Vec(
                                bo.buffer_load(
                                    r_shp,
                                    shoff,
                                    vec_width=2,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )
                        sums = [fx.Float32(0.0) for _ in range_constexpr(4)]
                        for wk_i in range_constexpr(WAVES):
                            for j in range_constexpr(4):
                                sums[j] = sums[j] + fx.ptr_load(
                                    tl_red.ptr
                                    + _red_addr(
                                        wk_i * m_max + t_idx, 16, c0, j, red_layout
                                    )
                                )
                        parts = [
                            fx.Int32(
                                bf16_pair_i32(
                                    sums[2 * j] * rv + bf_lo(shp[j]),
                                    sums[2 * j + 1] * rv + bf_hi(shp[j]),
                                )
                            )
                            for j in range_constexpr(2)
                        ]
                        pws = [
                            parts[0],
                            parts[1],
                            parts[0].shuffle_xor(1, WAVE_SIZE),
                            parts[1].shuffle_xor(1, WAVE_SIZE),
                        ]
                        tst(46, 15 if hoist_shp else 0)
                        if (lane & 1) == 0:
                            pw4 = sent_canon_bf16_v4(Vec.from_elements(pws, fx.Int32))
                            dst_dw = (rank * 64 + t_idx) * (H // 2) + (
                                shard_start + up_tile * 16 + c0
                            ) // 2
                            for p_i in range_constexpr(tp_ranks):
                                bo.buffer_store(
                                    pw4,
                                    rsrc(finals_peers[p_i]),
                                    dst_dw,
                                    cache_modifier=CPOL_SYS,
                                )
                            tst(47, 15 if hoist_shp else 0)
                    if const_expr(kda_flip and UP_SEND_FIRST):
                        lds_barrier()  # the last wave has read the partial sums, so 128 KB of LDS stores do not slow it down
                        _flip_vcommit(
                            flip_tile, wave, lane, x_ptr, flip_b, up_keep["w_in"]
                        )
                else:
                    n_v4 = m_max * 2  # 16 bf16 = 2 Vec<i32, 4> per token
                    for it in range_constexpr((n_v4 + THREADS - 1) // THREADS):
                        idx = tid + it * THREADS
                        if const_expr(hoist_shp):
                            idx = tid - 480
                        if (idx >= 0) & (idx < n_v4):
                            t_idx = idx // 2
                            v4_i = idx % 2
                            if t_idx < m_rt:
                                rv = fx.ptr_load(rl.rstd.ptr + t_idx)
                                c0 = v4_i * 8
                                sums = [fx.Float32(0.0) for _ in range_constexpr(8)]
                                for wk_i in range_constexpr(WAVES):
                                    for j in range_constexpr(8):
                                        sums[j] = sums[j] + fx.ptr_load(
                                            tl_red.ptr
                                            + _red_addr(
                                                wk_i * m_max + t_idx,
                                                16,
                                                c0,
                                                j,
                                                red_layout,
                                            )
                                        )
                                shp4 = Vec(
                                    bo.buffer_load(
                                        r_shp,
                                        (t_idx * UP_N + up_tile * 16 + c0) // 2,
                                        vec_width=4,
                                        dtype=T.i32,
                                        cache_modifier=CPOL_DEV,
                                    )
                                )
                                pws = [
                                    bf16_pair_i32(
                                        sums[2 * j] * rv + bf_lo(shp4[j]),
                                        sums[2 * j + 1] * rv + bf_hi(shp4[j]),
                                    )
                                    for j in range_constexpr(4)
                                ]
                                pw4 = sent_canon_bf16_v4(
                                    Vec.from_elements(pws, fx.Int32)
                                )
                                dst_dw = (rank * 64 + t_idx) * (H // 2) + (
                                    shard_start + up_tile * 16 + c0
                                ) // 2
                                for p_i in range_constexpr(tp_ranks):
                                    bo.buffer_store(
                                        pw4,
                                        rsrc(finals_peers[p_i]),
                                        dst_dw,
                                        cache_modifier=CPOL_SYS,
                                    )
            else:
                r_out = rsrc(out_ptr)
                n_v4 = (
                    m_max * 2
                )  # 16 bf16 = 2 Vec<i32, 4> per token (128-bit load+store!)
                for it in range_constexpr((n_v4 + THREADS - 1) // THREADS):
                    idx = tid + it * THREADS
                    if idx < n_v4:
                        t_idx = idx // 2
                        v4_i = idx % 2
                        if t_idx < m_rt:
                            rv = fx.ptr_load(rl.rstd.ptr + t_idx)
                            c0 = v4_i * 8
                            sums = [fx.Float32(0.0) for _ in range_constexpr(8)]
                            for wk_i in range_constexpr(WAVES):
                                for j in range_constexpr(8):
                                    sums[j] = sums[j] + fx.ptr_load(
                                        tl_red.ptr
                                        + _red_addr(
                                            wk_i * m_max + t_idx, 16, c0, j, red_layout
                                        )
                                    )
                            shp4 = Vec(
                                bo.buffer_load(
                                    r_shp,
                                    (t_idx * UP_N + up_tile * 16 + c0) // 2,
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=CPOL_DEV,
                                )
                            )
                            pws = [
                                bf16_pair_i32(
                                    sums[2 * j] * rv + bf_lo(shp4[j]),
                                    sums[2 * j + 1] * rv + bf_hi(shp4[j]),
                                )
                                for j in range_constexpr(4)
                            ]
                            bo.buffer_store(
                                Vec.from_elements(pws, fx.Int32),
                                r_out,
                                (t_idx * H + shard_start + up_tile * 16 + c0) // 2,
                                cache_modifier=CPOL_DEFAULT,
                            )
        else:
            # Publish the 56 local shard tiles first so the 112 UP tiles
            # can start before the non-shard projections have all completed.
            if tbid >= 200:
                sd_id = tbid - 200
                run_sdown_tile(
                    shard_start + sd_id * 32,
                    True,
                    shard_tile_idx=sd_id,
                    wait_sh=True,
                    last=flip_one,
                )
            else:
                ns_idx = tbid - (UP_N // 16)
                raw_col = ns_idx * 32
                col_ns = (raw_col >= shard_start).select(raw_col + UP_N, raw_col)
                sd_there = (
                    (
                        (tbid >= combine_base) & (tbid < combine_base + n_comb_ctas)
                    ).select(fx.Int32(1), fx.Int32(0))
                    if sd_ahead
                    else None
                )
                run_sdown_tile(
                    col_ns, False, wait_sh=True, last=flip_one, b_there=sd_there
                )
                if const_expr(clr_late):
                    # The combine workgroups are done with their results: empty again for the next launch.
                    if (
                        (tbid >= combine_base)
                        & (tbid < combine_base + n_comb_ctas)
                        & (tid < comb_v4_per_cta // ar2_send)
                    ):
                        cl_i = tbid - combine_base
                        r_cl = rsrc(
                            p_y2_inv
                            + fx.Int64(cl_i // ar2_send) * fx.Int64(TOPK * y_span * 2)
                        )
                        cl_off = (
                            (cl_i % ar2_send) * (comb_v4_per_cta // ar2_send) + tid
                        ) * 4
                        for qk in range_constexpr(TOPK):
                            bo.buffer_store(
                                Vec.filled(4, 0, fx.Int32),
                                r_cl,
                                cl_off + qk * (y_span // 2),
                                cache_modifier=CPOL_DEV,
                            )
            stamp(14)
            if const_expr(xs_on & 6):
                # All 96 shared flags are in, and before them all ids and all latent flags: no tile reads x any more.
                if (tbid >= 248) & (tid < H // 16):
                    r_xc = rsrc(p_x_inv2 if xc2 else p_x_inv)
                    for h in range_constexpr(2):
                        bo.buffer_store(
                            Vec.filled(4, 0, fx.Int32),
                            r_xc,
                            (tbid - 248) * (H // 2) + tid * 8 + 4 * h,
                            cache_modifier=CPOL_DEV,
                        )
            if const_expr(split_ar2):
                # Receive after each early local shared-down shard, with no remote
                # sends to drain before publishing the latent norm to up-proj.
                if (tbid >= ar2_recv) & (tbid < ar2_recv + m_rt):
                    t_comb = tbid - ar2_recv
                    r_lo = rsrc(p_lat_out)
                    ss = fx.Float32(0.0)
                    tst(39)
                    rx = (
                        wave < (LAT // 8 // WAVE_SIZE)
                        if ar_fast & 1
                        else tid < LAT // 8
                    )
                    if rx:
                        v_idx = tid
                        r0, r1, r2, r3, r4, r5, r6, r7 = poll_sent_bf16_v4_sum(
                            latrs_own,
                            64 * (LAT // 2),
                            t_comb * (LAT // 2) + v_idx * 4,
                            tp_ranks,
                            health_ptr,
                            err_bases,
                            own_err,
                            23,
                            arm=not ar_fast & 2,
                        )
                        tst(40)
                        tst(41, 13)
                        b0 = bf16_round(r0)
                        b1 = bf16_round(r1)
                        b2 = bf16_round(r2)
                        b3 = bf16_round(r3)
                        b4 = bf16_round(r4)
                        b5 = bf16_round(r5)
                        b6 = bf16_round(r6)
                        b7 = bf16_round(r7)
                        out_v4 = Vec.from_elements(
                            [
                                bf16_pair_i32(b0, b1),
                                bf16_pair_i32(b2, b3),
                                bf16_pair_i32(b4, b5),
                                bf16_pair_i32(b6, b7),
                            ],
                            fx.Int32,
                        )
                        if const_expr(lat_inv):
                            bo.buffer_store(
                                Vec.from_elements(
                                    [
                                        sent_canon_bf16_i32(out_v4[j]) ^ fx.Int32(-1)
                                        for j in range(4)
                                    ],
                                    fx.Int32,
                                ),
                                rsrc(p_lat_inv),
                                t_comb * (LAT // 2) + v_idx * 4,
                                cache_modifier=CPOL_DEV,
                            )
                        for cp in range_constexpr(0 if lat_inv else lat_cp):
                            bo.buffer_store(
                                out_v4,
                                r_lo,
                                (t_comb + cp * m_max) * (LAT // 2) + v_idx * 4,
                                cache_modifier=CPOL_DEV,
                            )
                        ss = (
                            b0 * b0
                            + b1 * b1
                            + b2 * b2
                            + b3 * b3
                            + b4 * b4
                            + b5 * b5
                            + b6 * b6
                            + b7 * b7
                        )
                    w_ss = wave32_sum_f32(ss)
                    if lane == 0:
                        fx.ptr_store(w_ss, rl.pss_tmp.ptr + wave)
                    if const_expr(lat_inv):
                        lds_barrier()
                    else:
                        full_barrier()
                    tst(42)
                    if tid == 0:
                        tot_ss = fx.Float32(0.0)
                        for w_i in range_constexpr(WAVES):
                            tot_ss = tot_ss + fx.ptr_load(rl.pss_tmp.ptr + w_i)
                        mb_put_i32(p_pss, t_comb, tot_ss, gen)
                    lds_barrier()
                    stamp(15)
                    if const_expr(ar_fast & 2):
                        if rx:
                            _rearm(
                                latrs_own,
                                64 * (LAT // 2),
                                t_comb * (LAT // 2) + tid * 4,
                                tp_ranks,
                                1,
                            )

            if const_expr(split_ar2):
                # Shift the second shared projection away from the receive and
                # final AttnRes CTAs before trying to avoid sender contention.
                sd_base = uniform(fx.min(n_comb_ctas + 112, fx.Int32(ar2_recv - 80)))
                if (tbid >= sd_base) & (tbid < sd_base + 80):
                    lds_barrier()
                    ns_idx2 = 88 + (tbid - sd_base)
                    raw_col2 = ns_idx2 * 32
                    col_ns2 = (raw_col2 >= shard_start).select(
                        raw_col2 + UP_N, raw_col2
                    )
                    run_sdown_tile(
                        col_ns2,
                        False,
                        wait_sh=False,
                        last=(tbid >= 0) if any_flip else None,
                    )
            elif const_expr(key.final_attn_res):
                sd_base = fx.Int32(120)
                if (tbid >= sd_base) & (tbid < sd_base + 80):
                    lds_barrier()
                    ns_idx2 = 88 + (tbid - sd_base)
                    raw_col2 = ns_idx2 * 32
                    col_ns2 = (raw_col2 >= shard_start).select(
                        raw_col2 + UP_N, raw_col2
                    )
                    run_sdown_tile(col_ns2, False, wait_sh=False)
            else:
                if tbid >= 176:
                    lds_barrier()
                    ns_idx2 = 88 + (tbid - 176)
                    raw_col2 = ns_idx2 * 32
                    col_ns2 = (raw_col2 >= shard_start).select(
                        raw_col2 + UP_N, raw_col2
                    )
                    run_sdown_tile(col_ns2, False, wait_sh=False)

        stamp(5)

        # =====================================================================
        # STAGE 6 (Stage B): IN-KERNEL FINAL SENTINEL AR (+ OPTIONAL NEXT ATTNRES!)
        # =====================================================================
        if const_expr(use_peer_final):
            if const_expr(any_flip):
                if tbid >= (BLOCKS - m_rt):
                    rocdl.s_wait_storecnt(0)
                    lds_barrier()
            else:
                rocdl.s_wait_storecnt(0)
                lds_barrier()
            if const_expr(key.final_attn_res):
                # The final workgroups prefetch residual blocks before polling
                # for the remaining UP and shared-down projection results.
                if tbid >= (BLOCKS - m_rt):
                    t_f6 = tbid - (BLOCKS - m_rt)
                    if const_expr(PF_END and (short_decode or (wd and WD_PF & 1))):
                        _prefetch_stage(wave, 4, 0, PF_END)
                    if const_expr(kda_flip):
                        if (wave >= 8) & (wave < 14):
                            _prefetch_mark(wave - 8, "kda_core", 0, 6, site="_f")
                    if const_expr(bool(dsa_flip)):
                        if wave >= 8:
                            _prefetch_mark(wave - 8, "dsa_in", 0, 8, site="_f")

                    def _flip_x_out():
                        # x of the next KDA: all stores of this row are done, then its flag
                        full_barrier()
                        if tid == 0:
                            mb_put_i32(p_pss, FLIP_FLAG + t_f6, fx.Int32(1), gen)

                    def _clear_lat():
                        if tid < LAT // 8:
                            bo.buffer_store(
                                Vec.filled(4, 0, fx.Int32),
                                rsrc(p_lat_inv),
                                t_f6 * (LAT // 2) + tid * 4,
                                cache_modifier=CPOL_DEV,
                            )

                    _run_attn_res_cta(
                        t_f6,
                        finals_own,
                        tp_ranks,
                        prefix_ptr,
                        blocks_ptr,
                        blk_sm,
                        blk_sr,
                        next_ares_nw_ptr,
                        next_ares_qk_ptr,
                        next_out_nw_ptr,
                        out_ptr,
                        next_num_blocks,
                        next_blk_write,
                        fx.Int32(0),
                        apply_next_out_norm,
                        next_ares_eps,
                        next_out_eps,
                        CPOL_DEV if any_flip else CPOL_DEFAULT,
                        tid,
                        wave,
                        lane,
                        rl.pss_tmp.ptr,
                        ares_blk.ptr,
                        health_ptr,
                        err_bases,
                        own_err,
                        24,
                        stamp=lambda k, w=0: tst(29, w) if k == 5 else stamp(24 + k, w),
                        warm_dst=warm_on & 32,
                        on_all_in=_clear_lat if lat_inv else None,
                        ahead=bool(ar_fast & 1),
                        arm_mode=1
                        if ar_fast & 4 or (any_flip and FLIP_REARM_LATE)
                        else 2
                        if ar_fast & 1
                        else 0,
                        **(
                            {"on_out": _flip_x_out}
                            if any_flip and FLIP_REARM_LATE
                            else {}
                        ),
                    )
                    if const_expr(ls_on):
                        lds_barrier()  # all lanes have their packets: every tail tile of this rank is done, and with it every read of the latents
                        if tid < 231:
                            at_c = (tid < 224).select(
                                lay["latq_inv"][0] // 4 + t_f6 * (LAT // 4) + tid * 4,
                                lay["lats_inv"][0] // 4
                                + t_f6 * (LAT // 128)
                                + (tid - 224) * 4,
                            )
                            bo.buffer_store(
                                Vec.filled(4, 0, fx.Int32),
                                rsrc(scratch_ptr),
                                at_c,
                                cache_modifier=CPOL_DEV,
                            )
                    if const_expr(any_flip and not FLIP_REARM_LATE):
                        # x of the next KDA: all stores of this row are done, then its flag
                        full_barrier()
                        if tid == 0:
                            mb_put_i32(p_pss, FLIP_FLAG + t_f6, fx.Int32(1), gen)
            else:
                if tbid < (H // 32):
                    r_out_f = rsrc(out_ptr)
                    n_v4_f = (
                        m_rt * 4
                    )  # 32 bf16 = 4 Vec<i32, 4> per token (<= 256 <= 512!)
                    if tid < n_v4_f:
                        t_f = tid // 4
                        v4_i = tid % 4
                        col_dw = (tbid * 32 + v4_i * 8) // 2
                        tok_dw = t_f * (H // 2)
                        f0, f1, f2, f3, f4, f5, f6, f7 = poll_sent_bf16_v4_sum(
                            finals_own,
                            64 * (H // 2),
                            tok_dw + col_dw,
                            tp_ranks,
                            health_ptr,
                            err_bases,
                            own_err,
                            25,
                        )
                        out_f4 = Vec.from_elements(
                            [
                                bf16_pair_i32(f0, f1),
                                bf16_pair_i32(f2, f3),
                                bf16_pair_i32(f4, f5),
                                bf16_pair_i32(f6, f7),
                            ],
                            fx.Int32,
                        )
                        bo.buffer_store(
                            out_f4,
                            r_out_f,
                            tok_dw + col_dw,
                            cache_modifier=CPOL_DEFAULT,
                        )
            stamp(6)

        if const_expr(kda_flip):
            # x_ptr and tl_ptr have no other use in this build: weight and descriptor of the KDA
            _flip_next_kda(
                tl_ptr,
                x_ptr,
                ml.body.kda_in.peek().a.ptr,
                ml.body.kda_in.peek().b.ptr,
                ml.body.kda_red.peek().red.ptr,
                ml.body.kda_core.peek(),
                ml.persist.peek(),
                ml.gen_tmp.peek().gen_tmp.ptr,
                kda_key,
                bid,
                flip_tile,
                tbid < FLIP_UP,
                tid,
                wave,
                lane,
                m_rt,
                gen,
                p_pss,
                health_ptr,
            )
        elif const_expr(bool(dsa_flip)):
            # x_ptr: W_FRONT, tl_ptr: descriptor
            _flip_next_dsa(
                tl_ptr,
                x_ptr,
                dsa_lds,
                tbid,
                bid,
                tid,
                wave,
                lane,
                m_rt,
                gen,
                p_pss,
                health_ptr,
                SLOT_WORDS=dsa_flip,
            )

        # =====================================================================
        # ZERO-STALL EXIT GENERATION BUMP (HIP-Graph Replay Safe!)
        # Drains all CPOL_SYS re-arm stores before exiting!
        # =====================================================================
        full_barrier()
        if const_expr(tl_on and TL_LDS):
            stamp(63)
            lds_barrier()
            if tid < 160:
                tv2 = Vec(fx.ptr_load(rl.tl.ptr + 2 * tid, result_type=T.vec(2, T.i32)))
                bo.buffer_store(
                    tv2, rsrc(tl_ptr), (bid * 160 + tid) * 2, cache_modifier=CPOL_DEV
                )
        elif const_expr(tl_on and TL_CYC):
            stamp(63)
            tl_pair_at(66)
        # Short decode only comes here for the generation wrap.
        if (tid == 0) & (gen >= fx.Int32(0x70000000 if short_decode else 0)):
            old = _atomic_add_dev_i32(gen_state_ptr + fx.Int64(4), 1)
            if old == fx.Int32(BLOCKS - 1):
                r_gs = rsrc(gen_state_ptr)
                bo.buffer_store(fx.Int32(0), r_gs, 1, cache_modifier=CPOL_DEV)
                bo.buffer_store(fx.Int32(0), r_gs, 2, cache_modifier=CPOL_DEV)
                bo.buffer_store(fx.Int32(0), r_gs, 3, cache_modifier=CPOL_DEV)
                if gen >= fx.Int32(0x70000000):
                    # Last arrival after the CTA exit barriers. Dormant slots
                    # may still contain generation 1 from an earlier epoch.
                    # Clear only their tags and drain before publishing 1.
                    r_scratch = rsrc(scratch_ptr)
                    for region in range_constexpr(len(tagged_regions)):
                        tag = fx.Int32(tag_first[region])
                        end_tag = fx.Int32(tag_first[region] + 2 * tag_count[region])
                        while tag < end_tag:
                            bo.buffer_store(
                                fx.Int32(0), r_scratch, tag, cache_modifier=CPOL_DEV
                            )
                            tag = tag + 2
                    rocdl.s_wait_storecnt(0)
                nxt_gen = (gen >= fx.Int32(0x70000000)).select(fx.Int32(1), gen + 1)
                bo.buffer_store(nxt_gen, r_gs, 0, cache_modifier=CPOL_DEV)
                rocdl.s_wait_storecnt(0)

    @flyc.jit
    def launcher(
        x_ptr: Int64,
        w_front_ptr: Int64,
        b_gate_ptr: Int64,
        w_sdown_ptr: Int64,
        w13_ptr: Int64,
        w13s_ptr: Int64,
        w2_ptr: Int64,
        w2s_ptr: Int64,
        w_up_eff_ptr: Int64,
        out_ptr: Int64,
        scratch_ptr: Int64,
        gen_state_ptr: Int64,
        health_ptr: Int64,
        tl_ptr: Int64,
        m_rt: Int32,
        shard_start: Int32,
        norm_eps_bits: Int32,
        routed_scale_bits: Int32,
        peers_ptr: Int64,
        rank: Int32,
        core_ptr: Int64,
        w_o_ptr: Int64,
        prefix_ptr: Int64,
        blocks_ptr: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        mlp_ares_nw_ptr: Int64,
        mlp_ares_qk_ptr: Int64,
        post_ln_w_ptr: Int64,
        mlp_num_blocks: Int32,
        mlp_reset: Int32,
        mlp_ares_eps_bits: Int32,
        post_ln_eps_bits: Int32,
        next_ares_nw_ptr: Int64,
        next_ares_qk_ptr: Int64,
        next_out_nw_ptr: Int64,
        next_num_blocks: Int32,
        next_blk_write: Int32,
        apply_next_out_norm: Int32,
        next_ares_eps_bits: Int32,
        next_out_eps_bits: Int32,
        stream: fx.Stream,
    ):
        persist_moe_kernel(
            x_ptr,
            w_front_ptr,
            b_gate_ptr,
            w_sdown_ptr,
            w13_ptr,
            w13s_ptr,
            w2_ptr,
            w2s_ptr,
            w_up_eff_ptr,
            out_ptr,
            scratch_ptr,
            gen_state_ptr,
            health_ptr,
            tl_ptr,
            m_rt,
            shard_start,
            norm_eps_bits,
            routed_scale_bits,
            peers_ptr,
            rank,
            core_ptr,
            w_o_ptr,
            prefix_ptr,
            blocks_ptr,
            blk_sm,
            blk_sr,
            mlp_ares_nw_ptr,
            mlp_ares_qk_ptr,
            post_ln_w_ptr,
            mlp_num_blocks,
            mlp_reset,
            mlp_ares_eps_bits,
            post_ln_eps_bits,
            next_ares_nw_ptr,
            next_ares_qk_ptr,
            next_out_nw_ptr,
            next_num_blocks,
            next_blk_write,
            apply_next_out_norm,
            next_ares_eps_bits,
            next_out_eps_bits,
        ).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    compiled = flyc.compile(
        launcher,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        m_max,
        0,
        0x3727C5AC,
        0x3F800000,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0x3727C5AC,
        0x3727C5AC,
        0,
        0,
        0,
        0,
        -1,
        0,
        0x3727C5AC,
        0x3727C5AC,
        fx.Stream(None),
        compile_only=True,
    )
    if check_residency:
        stats = _inspect_elf(compiled, kname, THREADS)
        occ = stats["occ"]
        if occ < 1:
            raise RuntimeError(
                f"Persistent kernel {kname} has occupancy {occ} < 1 WG/CU ({stats}); "
                "refusing to launch to prevent deadlock."
            )
        if stats["spills"] != 0:
            raise RuntimeError(
                f"Persistent kernel {kname} has VGPR spills ({stats['spills']} B, {stats}); "
                "refusing to launch."
            )
        if stats["lds"] > LDS_CAP_BYTES:
            raise RuntimeError(
                f"Persistent kernel {kname} exceeds LDS cap ({stats['lds']} > {LDS_CAP_BYTES})."
            )
    else:
        occ = -1
    res = (compiled, kname, occ, total_lds)
    if check_residency:
        _COMPILED_CACHE[cache_k] = res
    return res


# ---------------------------------------------------------------------------
# Per-device reusable scratch & state buffers
# ---------------------------------------------------------------------------
_DEVICE_BUFFERS: dict[tuple[int, str], dict[str, torch.Tensor]] = {}


def _get_device_buffers(device: torch.device, act_mode: str) -> dict[str, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    k = (dev_idx, act_mode)
    bufs = _DEVICE_BUFFERS.get(k)
    if bufs is None:
        total_bytes = scratch_layout(act_mode)["_total"][0]
        scratch = torch.zeros((total_bytes,), dtype=torch.uint8, device=device)
        gen_state = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=device)
        health = torch.zeros((HEALTH_WORDS,), dtype=torch.int32, device=device)
        bufs = {"scratch": scratch, "gen_state": gen_state, "health": health}
        _DEVICE_BUFFERS[k] = bufs
    return bufs


def _m_bucket(m: int) -> int:
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    if m <= 48:
        return 48
    if m <= 64:
        return 64
    raise ValueError(f"Persistent Latent-MoE supports M <= 64, got {m}")


def _f32_to_i32(val: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(val)))[0]


def prewarm_persist_moe_kernels(
    device: torch.device | None = None,
    act_mode: str = "a8w4",
    buckets: tuple[int, ...] = (16, 32, 48),
    tp_ranks: int = 1,
    shard_front: bool = False,
    k2_entry: bool = False,
    final_attn_res: bool = False,
) -> None:
    """Pre-compile all M-bucket kernels upfront (0 mid-run compile stalls for AgentX)."""
    dev_idx = (
        device.index
        if (device is not None and device.index is not None)
        else torch.cuda.current_device()
    )
    for m_max in buckets:
        variants = (False, True) if m_max == 16 and act_mode == "a8w4" else (False,)
        for short_decode in variants:
            _build_persistent_kernel(
                PersistBuildKey(
                    m_max=m_max,
                    short_decode=short_decode,
                    act_mode=act_mode,
                    tp_ranks=tp_ranks,
                    shard_front=shard_front,
                    k2_entry=k2_entry,
                    final_attn_res=final_attn_res,
                ),
                device_id=dev_idx,
                check_residency=True,
            )


def _check_cuda_contig(t: torch.Tensor, name: str) -> None:
    assert t.is_cuda and t.is_contiguous() and t.data_ptr() != 0, (
        f"{name} must be contiguous CUDA tensor with non-null ptr"
    )


def _maybe_check_health(
    bufs: dict[str, torch.Tensor], peer_ctx: StageBPeerContext | None
) -> None:
    torch.cuda.synchronize()
    failed = int(bufs["health"][0].item())
    if failed != 0:
        recs = bufs["health"].view(-1, HEALTH_RECORD_WORDS).cpu()
        bad = recs[1:][recs[1:, 0] != 0]
        if peer_ctx is not None:
            peer_ctx.reset_err()
        raise RuntimeError(
            f"Persistent MoE watchdog triggered! records={bad[:4].tolist()}"
        )


def run_latent_moe_persist(
    hidden_states: torch.Tensor,
    w_front_ilv: torch.Tensor,
    b_gate: torch.Tensor,
    w_sdown: torch.Tensor,
    w13_sh: torch.Tensor,
    w13_scale_sh: torch.Tensor,
    w2_sh: torch.Tensor,
    w2_scale_sh: torch.Tensor,
    w_up_eff: torch.Tensor,
    *,
    shard_start: int = 0,
    norm_eps: float = 1e-5,
    routed_scaling_factor: float = 1.0,
    act_mode: str = "a8w4",
    shard_front: bool = False,
    peer_ctx: StageBPeerContext | None = None,
    # Optional Stage 6 fused Final AR + Next-Layer Attention AttnRes:
    prefix_sum: torch.Tensor | None = None,
    block_residual: torch.Tensor | None = None,
    next_ares_norm_w: torch.Tensor | None = None,
    next_ares_qk_w: torch.Tensor | None = None,
    next_out_norm_w: torch.Tensor | None = None,
    next_num_blocks: int = 0,
    next_block_write_idx: int = -1,
    next_ares_eps: float = 1e-5,
    next_out_eps: float = 1e-5,
    out: torch.Tensor | None = None,
    check_health: bool = False,
    tl_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch the single-launch persistent FlyDSL gfx1250 Latent-MoE decode monokernel.

    Supports both single-GPU (`peer_ctx=None`) and Stage B TP4 in-kernel Sentinel AR
    (`peer_ctx` with `tp_ranks=4`, optional `shard_front=True`, optional fused Stage 6 AttnRes).
    """
    for name, t in (
        ("hidden_states", hidden_states),
        ("w_front_ilv", w_front_ilv),
        ("b_gate", b_gate),
        ("w_sdown", w_sdown),
        ("w13_sh", w13_sh),
        ("w13_scale_sh", w13_scale_sh),
        ("w2_sh", w2_sh),
        ("w2_scale_sh", w2_scale_sh),
        ("w_up_eff", w_up_eff),
    ):
        _check_cuda_contig(t, name)
    if tl_buf is not None:
        _check_cuda_contig(tl_buf, "tl_buf")
    m_rows, k_dim = hidden_states.shape
    assert k_dim == H and 1 <= m_rows <= 64

    final_attn_res = prefix_sum is not None
    tp_ranks = peer_ctx.tp_ranks if peer_ctx is not None else 1
    rank = peer_ctx.rank if peer_ctx is not None else 0
    if shard_front:
        assert tp_ranks == TP4 and peer_ctx is not None, (
            "shard_front requires TP4 peer_ctx"
        )
    if final_attn_res:
        assert peer_ctx is not None, (
            "final_attn_res requires peer_ctx (1-GPU loopback or TP4)"
        )
        assert (
            block_residual is not None
            and next_ares_norm_w is not None
            and next_ares_qk_w is not None
        )
        _check_cuda_contig(prefix_sum, "prefix_sum")
        assert block_residual.is_cuda and block_residual.stride(-1) == 1
        _check_cuda_contig(next_ares_norm_w, "next_ares_norm_w")
        _check_cuda_contig(next_ares_qk_w, "next_ares_qk_w")
        if next_out_norm_w is not None:
            _check_cuda_contig(next_out_norm_w, "next_out_norm_w")

    if out is None:
        out = torch.empty(
            (m_rows, H), dtype=torch.bfloat16, device=hidden_states.device
        )
    else:
        _check_cuda_contig(out, "out")
        assert out.shape == (m_rows, H)

    m_max = _m_bucket(m_rows)
    dev_idx = (
        hidden_states.device.index
        if hidden_states.device.index is not None
        else torch.cuda.current_device()
    )
    compiled, _kname, _occ, _lds = _build_persistent_kernel(
        PersistBuildKey(
            m_max=m_max,
            act_mode=act_mode,
            tp_ranks=tp_ranks,
            shard_front=shard_front,
            k2_entry=False,
            final_attn_res=final_attn_res,
            timeline=tl_buf is not None,
            short_decode=act_mode == "a8w4" and 1 <= m_rows <= 8,
        ),
        device_id=dev_idx,
    )
    bufs = _get_device_buffers(hidden_states.device, act_mode)
    tl_ptr = tl_buf.data_ptr() if tl_buf is not None else bufs["health"].data_ptr()
    peers_ptr = peer_ctx.peers_addr.data_ptr() if peer_ctx is not None else 0

    stream = fx.Stream(torch.cuda.current_stream(hidden_states.device).cuda_stream)
    compiled(
        hidden_states.data_ptr(),
        w_front_ilv.data_ptr(),
        b_gate.data_ptr(),
        w_sdown.data_ptr(),
        w13_sh.data_ptr(),
        w13_scale_sh.data_ptr(),
        w2_sh.data_ptr(),
        w2_scale_sh.data_ptr(),
        w_up_eff.data_ptr(),
        out.data_ptr(),
        bufs["scratch"].data_ptr(),
        bufs["gen_state"].data_ptr(),
        bufs["health"].data_ptr(),
        tl_ptr,
        m_rows,
        shard_start,
        _f32_to_i32(norm_eps),
        _f32_to_i32(routed_scaling_factor),
        peers_ptr,
        rank,
        0,  # core_ptr
        0,  # w_o_ptr
        prefix_sum.data_ptr() if final_attn_res else 0,
        block_residual.data_ptr() if final_attn_res else 0,
        block_residual.stride(0) if final_attn_res else 0,
        block_residual.stride(1) if final_attn_res else 0,
        0,  # mlp_ares_nw
        0,  # mlp_ares_qk
        0,  # post_ln_w
        0,  # mlp_num_blocks
        0,  # mlp_reset
        _f32_to_i32(1e-5),
        _f32_to_i32(1e-5),
        next_ares_norm_w.data_ptr() if final_attn_res else 0,
        next_ares_qk_w.data_ptr() if final_attn_res else 0,
        next_out_norm_w.data_ptr()
        if (final_attn_res and next_out_norm_w is not None)
        else 0,
        int(next_num_blocks) if final_attn_res else 0,
        int(next_block_write_idx) if final_attn_res else -1,
        1 if (final_attn_res and next_out_norm_w is not None) else 0,
        _f32_to_i32(next_ares_eps),
        _f32_to_i32(next_out_eps),
        stream,
    )
    if check_health:
        _maybe_check_health(bufs, peer_ctx)
    return out


def run_latent_moe_persist_k2(
    core: torch.Tensor,
    w_o: torch.Tensor,
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    mlp_ares_norm_w: torch.Tensor,
    mlp_ares_qk_w: torch.Tensor,
    post_attn_ln_w: torch.Tensor,
    w_front_ilv: torch.Tensor,
    b_gate: torch.Tensor,
    w_sdown: torch.Tensor,
    w13_sh: torch.Tensor,
    w13_scale_sh: torch.Tensor,
    w2_sh: torch.Tensor,
    w2_scale_sh: torch.Tensor,
    w_up_eff: torch.Tensor,
    *,
    peer_ctx: StageBPeerContext,
    mlp_num_blocks: int,
    mlp_reset: bool = False,
    mlp_ares_eps: float = 1e-5,
    post_attn_ln_eps: float = 1e-5,
    shard_start: int = 0,
    norm_eps: float = 1e-5,
    routed_scaling_factor: float = 1.0,
    act_mode: str = "a8w4",
    shard_front: bool = False,
    # Optional Stage 6 fused Final AR + Next-Layer Attention AttnRes:
    next_ares_norm_w: torch.Tensor | None = None,
    next_ares_qk_w: torch.Tensor | None = None,
    next_out_norm_w: torch.Tensor | None = None,
    next_num_blocks: int = 0,
    next_block_write_idx: int = -1,
    next_ares_eps: float = 1e-5,
    next_out_eps: float = 1e-5,
    out: torch.Tensor | None = None,
    check_health: bool = False,
    tl_buf: torch.Tensor | None = None,
    kda_desc: torch.Tensor
    | None = None,  # pack_kda_desc(...) of the KDA that follows this MoE: run it in the same launch
    kda_w_in: torch.Tensor | None = None,
    dsa_desc: torch.Tensor
    | None = None,  # pack_dsa_desc(...) of the DSA that follows this MoE: run its first launch in the same launch
) -> torch.Tensor:
    """Launch K2 `layer_post`: o_proj -> Attn Sentinel AR -> MLP AttnRes || pre-streamed
    sharded MoE Front -> Route -> UG/Down -> Latent Sentinel AR -> Up/SDown ->
    Final Sentinel AR (+ optional Next-Layer Attention AttnRes), in ONE single launch!
    """
    for name, t in (
        ("core", core),
        ("w_o", w_o),
        ("prefix_sum", prefix_sum),
        ("mlp_ares_norm_w", mlp_ares_norm_w),
        ("mlp_ares_qk_w", mlp_ares_qk_w),
        ("post_attn_ln_w", post_attn_ln_w),
        ("w_front_ilv", w_front_ilv),
        ("b_gate", b_gate),
        ("w_sdown", w_sdown),
        ("w13_sh", w13_sh),
        ("w13_scale_sh", w13_scale_sh),
        ("w2_sh", w2_sh),
        ("w2_scale_sh", w2_scale_sh),
        ("w_up_eff", w_up_eff),
    ):
        _check_cuda_contig(t, name)
    assert (
        block_residual.is_cuda
        and block_residual.stride(-1) == 1
        and block_residual.data_ptr() != 0
    )
    if (
        AR_FAST & 1
        and (act_mode == "a8w4" or (act_mode == "a4w4" and core.shape[0] <= 8))
        and core.shape[0] <= 48
    ):
        # The early requests address the blocks in dwords, with a signed 32-bit offset.
        assert (
            block_residual.stride(1) % 2 == 0 and 7 * block_residual.stride(1) < 2**31
        ), "AR_FAST needs an even block stride that fits"
    if tl_buf is not None:
        _check_cuda_contig(tl_buf, "tl_buf")
    m_rows, c_dim = core.shape
    assert c_dim == CORE_K and 1 <= m_rows <= 64
    assert w_o.shape == (H, CORE_K) and prefix_sum.shape == (m_rows, H)

    tp_ranks = peer_ctx.tp_ranks
    rank = peer_ctx.rank
    use_sf = bool(shard_front and tp_ranks == TP4)
    final_attn_res = next_ares_norm_w is not None and next_ares_qk_w is not None
    if final_attn_res:
        _check_cuda_contig(next_ares_norm_w, "next_ares_norm_w")
        _check_cuda_contig(next_ares_qk_w, "next_ares_qk_w")
        if next_out_norm_w is not None:
            _check_cuda_contig(next_out_norm_w, "next_out_norm_w")

    if kda_desc is not None and act_mode == "a4w4":
        if not (
            1 <= m_rows <= 8
            and tp_ranks == TP4
            and not use_sf
            and tl_buf is None
            and final_attn_res
        ):
            raise ValueError("FP4 fusion is private TP4 short K2 FAR only")
    assert kda_desc is None or out is not None, (
        "kda_desc needs out: the KDA reads x from there"
    )
    if out is None:
        out = torch.empty((m_rows, H), dtype=torch.bfloat16, device=core.device)
    else:
        _check_cuda_contig(out, "out")
        assert out.shape == (m_rows, H)

    m_max = _m_bucket(m_rows)
    dev_idx = (
        core.device.index
        if core.device.index is not None
        else torch.cuda.current_device()
    )
    dsa_slot_words, dsa_w_front = 0, 0
    if dsa_desc is not None:
        assert (
            kda_desc is None
            and tl_buf is None
            and out is not None
            and final_attn_res
            and tp_ranks == TP4
            and not use_sf
            and 1 <= m_rows <= 8
        )
        bound = dsa_desc_binds.get(dsa_desc.data_ptr())
        assert bound is not None and bound[:3] == (dev_idx, m_rows, out.data_ptr()), (
            "dsa_desc belongs to other buffers"
        )
        dsa_w_front, dsa_slot_words = bound[3:]
    compiled, _kname, _occ, _lds = _build_persistent_kernel(
        PersistBuildKey(
            m_max=m_max,
            act_mode=act_mode,
            tp_ranks=tp_ranks,
            shard_front=use_sf,
            k2_entry=True,
            final_attn_res=final_attn_res,
            timeline=tl_buf is not None,
            short_fp4=act_mode == "a4w4"
            and 1 <= m_rows <= 8
            and tp_ranks == TP4
            and not use_sf
            and tl_buf is None,
            short_decode=act_mode == "a8w4" and 1 <= m_rows <= 8,
            kda_flip=kda_desc is not None,
            dsa_flip=dsa_slot_words,
        ),
        device_id=dev_idx,
    )
    bufs = _get_device_buffers(core.device, act_mode)
    tl_ptr = tl_buf.data_ptr() if tl_buf is not None else bufs["health"].data_ptr()
    if kda_desc is not None:
        # The KDA reads x and W_in from addresses that are fixed in the descriptor. They must be the ones of this call.
        assert tl_buf is None and kda_w_in is not None
        bound = kda_desc_binds.get(kda_desc.data_ptr())
        assert bound == (dev_idx, m_rows, out.data_ptr(), kda_w_in.data_ptr()), (
            "kda_desc belongs to other buffers"
        )
        tl_ptr = kda_desc.data_ptr()
    if dsa_desc is not None:
        tl_ptr = dsa_desc.data_ptr()

    stream = fx.Stream(torch.cuda.current_stream(core.device).cuda_stream)
    compiled(
        kda_w_in.data_ptr()
        if kda_desc is not None
        else dsa_w_front,  # x_ptr: K2 makes its own x
        w_front_ilv.data_ptr(),
        b_gate.data_ptr(),
        w_sdown.data_ptr(),
        w13_sh.data_ptr(),
        w13_scale_sh.data_ptr(),
        w2_sh.data_ptr(),
        w2_scale_sh.data_ptr(),
        w_up_eff.data_ptr(),
        out.data_ptr(),
        bufs["scratch"].data_ptr(),
        bufs["gen_state"].data_ptr(),
        bufs["health"].data_ptr(),
        tl_ptr,
        m_rows,
        shard_start,
        _f32_to_i32(norm_eps),
        _f32_to_i32(routed_scaling_factor),
        peer_ctx.peers_addr.data_ptr(),
        rank,
        core.data_ptr(),
        w_o.data_ptr(),
        prefix_sum.data_ptr(),
        block_residual.data_ptr(),
        block_residual.stride(0),
        block_residual.stride(1),
        mlp_ares_norm_w.data_ptr(),
        mlp_ares_qk_w.data_ptr(),
        post_attn_ln_w.data_ptr(),
        int(mlp_num_blocks),
        1 if mlp_reset else 0,
        _f32_to_i32(mlp_ares_eps),
        _f32_to_i32(post_attn_ln_eps),
        next_ares_norm_w.data_ptr() if final_attn_res else 0,
        next_ares_qk_w.data_ptr() if final_attn_res else 0,
        next_out_norm_w.data_ptr()
        if (final_attn_res and next_out_norm_w is not None)
        else 0,
        int(next_num_blocks) if final_attn_res else 0,
        int(next_block_write_idx) if final_attn_res else -1,
        1 if (final_attn_res and next_out_norm_w is not None) else 0,
        _f32_to_i32(next_ares_eps),
        _f32_to_i32(next_out_eps),
        stream,
    )
    if check_health:
        _maybe_check_health(bufs, peer_ctx)
    return out


# ===========================================================================
# Host side of the launch MoE i + KDA i + 1. pack_kda_desc fixes all KDA arguments, before a graph capture.
# ===========================================================================
_K3_KDA_SCRATCH_CACHE: dict[int, dict[str, torch.Tensor]] = {}
_K3_DESC_CACHE: dict[tuple, torch.Tensor] = {}
kda_desc_binds: dict[int, tuple] = {}  # descriptor -> (device, rows, x, W_in)


def get_k3_kda_scratch(device: torch.device) -> dict[str, torch.Tensor]:
    """Isolated KDA scratch for K3 merged launches so bar[9..17] (core_rdy 24/XCC) NEVER
    aliases Layer 0 standalone kda_persist(stage_mode='full') bar2 counters!"""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _K3_KDA_SCRATCH_CACHE:
        _K3_KDA_SCRATCH_CACHE[idx] = {
            "proj": torch.empty(
                _KDA.MAX_DECODE_TOKENS + _KDA.MAXT,
                _KDA.N_IN,
                dtype=torch.bfloat16,
                device=device,
            ),
            "core": torch.empty(
                _KDA.MAX_DECODE_TOKENS, _KDA.PROJ, dtype=torch.bfloat16, device=device
            ),
            "onrm_k1": torch.zeros(
                _KDA.MAX_DECODE_TOKENS * _KDA.HV * _KDA.MAXT * 8 * 2,
                dtype=torch.int32,
                device=device,
            ),
            "bar": torch.zeros(64 * 1024, dtype=torch.int32, device=device),
            "health": torch.zeros(16, dtype=torch.int32, device=device),
            "dummy_f32": torch.zeros(4, dtype=torch.float32, device=device),
            "dummy_i32": torch.zeros(4, dtype=torch.int32, device=device),
        }
    return _K3_KDA_SCRATCH_CACHE[idx]


def pack_kda_desc(
    device: torch.device,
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
    cu_seqlens: torch.Tensor,
    num_acc: torch.Tensor,
    norm_w: torch.Tensor,
    replay_records: torch.Tensor | None,
    replay_record_rows: torch.Tensor | None,
    core_buf: torch.Tensor,
    num_seqs: int,
    num_slots: int,
    lower_bound: float,
    norm_eps: float,
) -> torch.Tensor:
    """Pack 19 pointers + 16 scalars into a 256-byte device descriptor.
    Cached by exact (ptrs, strides, scalars) so CUDA graph capture & replay do 0 allocs and 0 H2D copies!"""
    M, k = x.shape[0], _KDA
    for t, name, dtype, align in (
        (x, "x", torch.bfloat16, 16),
        (w_in, "w_in", torch.bfloat16, 16),
        (w_fb, "w_fb", torch.bfloat16, 16),
        (core_buf, "core_buf", torch.bfloat16, 16),
        (a_log, "a_log", torch.float32, 4),
        (dt_bias, "dt_bias", torch.float32, 4),
        (conv_w, "conv_w", torch.float32, 4),
        (conv_state, "conv_state", torch.bfloat16, 2),
        (rstate, "rstate", torch.float32, 16),
        (norm_w, "norm_w", torch.bfloat16, 2),
        (state_idx, "state_idx", torch.int32, 4),
        (cu_seqlens, "cu_seqlens", torch.int32, 4),
        (num_acc, "num_acc", torch.int32, 4),
        (replay_records, "replay_records", torch.float32, 16),
        (replay_record_rows, "replay_record_rows", torch.int32, 4),
    ):
        k._validate_cuda(t, name, dtype, align)
    # The shapes that run_kda_persist asks for in stage k1_pre.
    for t, name, shape in (
        (x, "x", (M, k.HIDDEN)),
        (w_in, "w_in", (k.N_IN, k.HIDDEN)),
        (w_fb, "w_fb", (k.PROJ, k.HD)),
        (core_buf, "core_buf", (M, k.PROJ)),
        (conv_w, "conv_w", (3, k.CONV_W, k.PROJ)),
    ):
        assert t.is_contiguous() and tuple(t.shape) == shape, name
    for t, name, n in (
        (a_log, "a_log", k.HV),
        (dt_bias, "dt_bias", k.PROJ),
        (norm_w, "norm_w", k.HD),
    ):
        assert t.is_contiguous() and t.numel() == n, name
    for t, name, n in (
        (cu_seqlens, "cu_seqlens", num_seqs + 1),
        (num_acc, "num_acc", num_seqs),
        (replay_record_rows, "replay_record_rows", num_seqs),
    ):
        assert t.is_contiguous() and t.numel() >= n, name
    assert (
        conv_state.dim() == 3
        and conv_state.shape[1] == 3 * k.PROJ
        and conv_state.shape[2] >= 2 + num_slots
    )
    assert (
        rstate.dim() == 4
        and rstate.shape[1:] == (k.HV, k.HD, k.HD)
        and rstate.stride()[1:] == (k.HD * k.HD, k.HD, 1)
        and rstate.stride(0) % 4 == 0
    )
    assert 1 <= num_slots <= k.MAXT and state_idx.shape[0] >= num_seqs
    assert (state_idx.dim() == 1 and num_slots == 1) or (
        state_idx.dim() == 2
        and state_idx.shape[1] >= num_slots
        and state_idx.stride(1) == 1
    )
    assert (
        replay_records.dim() == 4
        and replay_records.shape[1] == k.HV
        and replay_records.shape[3] == 3 * k.HD
        and replay_records.stride(3) == 1
    )
    assert all(v % 4 == 0 for v in replay_records.stride()[:3])
    sc = get_k3_kda_scratch(device)
    has_ext = replay_records is not None and replay_records.numel() > 0
    rec_t = replay_records if has_ext else sc["dummy_f32"]
    rr_t = replay_record_rows if has_ext else sc["dummy_i32"]
    num_state_slots = min(rstate.shape[0], conv_state.shape[0])
    lb_bits = _f32_to_i32(lower_bound)
    eps_bits = _f32_to_i32(norm_eps)

    ptrs = (
        x.data_ptr(),
        w_in.data_ptr(),
        w_fb.data_ptr(),
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        conv_w.data_ptr(),
        conv_state.data_ptr(),
        rstate.data_ptr(),
        state_idx.data_ptr(),
        cu_seqlens.data_ptr(),
        num_acc.data_ptr(),
        norm_w.data_ptr(),
        rec_t.data_ptr(),
        rr_t.data_ptr(),
        sc["proj"].data_ptr(),
        core_buf.data_ptr(),
        sc["onrm_k1"].data_ptr(),
        sc["bar"].data_ptr(),
        sc["health"].data_ptr(),
    )
    scalars = (
        int(x.shape[0]),
        int(num_seqs),
        int(num_slots),
        int(num_state_slots),
        int(replay_records.shape[0]) if has_ext else 1,
        int(replay_records.shape[2]) if has_ext else 0,
        int(state_idx.stride(0)),
        int(rstate.stride(0)),
        int(conv_state.stride(0)),
        int(conv_state.stride(1)),
        int(conv_state.stride(2)),
        int(replay_records.stride(0)) if has_ext else 0,
        int(replay_records.stride(1)) if has_ext else 0,
        int(replay_records.stride(2)) if has_ext else 0,
        lb_bits,
        eps_bits,
    )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ckey = (dev_idx, ptrs, scalars)
    buf = _K3_DESC_CACHE.get(ckey)
    if buf is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "pack_kda_desc cache miss during CUDA graph capture; run 1 eager warmup before capture."
            )
        words = []
        for p in ptrs:
            words.append(p & 0xFFFFFFFF)
            words.append((p >> 32) & 0xFFFFFFFF)
        for s in scalars:
            words.append(s & 0xFFFFFFFF)
        while len(words) < 64:
            words.append(0)
        buf = torch.tensor(
            [w - (1 << 32) if w >= (1 << 31) else w for w in words],
            dtype=torch.int32,
            device=device,
        )
        _K3_DESC_CACHE[ckey] = buf
        kda_desc_binds[buf.data_ptr()] = (
            dev_idx,
            int(x.shape[0]),
            x.data_ptr(),
            w_in.data_ptr(),
        )
    return buf


def can_run_kda_moe_merged(
    *,
    x: torch.Tensor,
    num_seqs: int,
    num_slots: int,
    cache_updates: bool,
    cu_seqlens: torch.Tensor | None,
    num_acc: torch.Tensor | None,
    replay_records: torch.Tensor | None,
    replay_record_rows: torch.Tensor | None,
    peer_ctx: StageBPeerContext | None,
    act_mode: str,
    shard_front: bool,
    stage_mode: str = "k1_pre",
) -> bool:
    """Exact dispatch guard for K3 c1 8-row merged KDA+MoE launch; returns False -> clean 2-launch fallback."""
    M = int(x.shape[0])
    if stage_mode != "k1_pre":
        return False
    if not (1 <= M <= 8 and num_seqs == 1 and 1 <= num_slots <= _KDA.MAXT):
        return False
    if not cache_updates or cu_seqlens is None or num_acc is None:
        return False
    if act_mode not in ("a8w4", "a4w4") or shard_front:
        return False
    if peer_ctx is None or peer_ctx.tp_ranks != TP4:
        return False
    if (
        replay_records is None
        or replay_records.numel() == 0
        or replay_record_rows is None
    ):
        return False
    return replay_records.shape[2] >= min(num_slots - 1, _KDA.MAXT - 1)


def check_k3_health(
    device: torch.device,
    peer_ctx: StageBPeerContext | None = None,
    act_mode: str = "a8w4",
) -> None:
    """Verify neither KDA nor MoE watchdogs nor remote peer errors fired."""
    ksc = get_k3_kda_scratch(device)
    if ksc["health"].any().item():
        raise RuntimeError(
            f"K3 merged KDA watchdog triggered! health={ksc['health'].tolist()}"
        )
    bufs = _get_device_buffers(device, act_mode)
    _maybe_check_health(bufs, peer_ctx)


# ===========================================================================
# Host side of the launch MoE i + first DSA launch of layer i + 1
# ===========================================================================
_K3_DSA_DESC_CACHE: dict[tuple, torch.Tensor] = {}
dsa_desc_binds: dict[
    int, tuple
] = {}  # descriptor -> (device, rows, x, W_FRONT, dwords per index slot)


def pack_dsa_desc(device, l1a_args, slot_words: int) -> torch.Tensor:
    """Fix all arguments of the stand-alone L1a launcher (without the stream) in device memory, before a graph capture.

    `l1a_args`: 25 pointers, 5 integers (stride_idx_blk, stride_mla_blk, m_rows, batch_size, next_n), 5 floats,
    then idx_bt, sample keys, stride_idx_bt, max_idx_blocks, num_idx_blocks."""
    args = tuple(l1a_args)
    assert len(args) == 40 and slot_words in (1, 2)
    m_rows = int(args[27])
    assert 1 <= m_rows <= _FA.ROWS and all(int(p) for p in args[:25])
    assert all(int(args[k]) % 16 == 0 for k in (0, 1, 4)), (
        "x, W_FRONT and W_MID need 16-byte alignment"
    )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, slot_words, *args)
    if key not in _K3_DSA_DESC_CACHE:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "pack_dsa_desc needs an eager warmup with these addresses before capture"
            )
        s32 = lambda v: v - (1 << 32) if v >= 1 << 31 else v
        words = [s32((int(p) >> sh) & 0xFFFFFFFF) for p in args[:25] for sh in (0, 32)]
        nums = [
            int(args[25]),
            int(args[27]),
            int(args[28]),
            int(args[29]),
            *(_f32_to_i32(float(v)) for v in args[30:35]),
        ]
        assert all(-(1 << 31) <= v < 1 << 31 for v in nums)
        words += [*nums, 0]
        assert len(words) == 60 and all(int(p) for p in args[35:37])
        words += [
            s32((int(p) >> sh) & 0xFFFFFFFF) for p in args[35:37] for sh in (0, 32)
        ] + [int(v) for v in args[37:]]
        words += [0] * (DFLIP_DESC - len(words))
        buf = torch.tensor(words, dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)
        _K3_DSA_DESC_CACHE[key] = buf
        dsa_desc_binds[buf.data_ptr()] = (
            dev_idx,
            m_rows,
            int(args[0]),
            int(args[1]),
            slot_words,
        )
    return _K3_DSA_DESC_CACHE[key]
