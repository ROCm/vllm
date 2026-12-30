# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA decode layer in one launch, with the recurrence running while in_proj streams in (gfx1250).

192 workgroups only load in_proj and multiply. Every one of them walks the columns in the order K, Q, V, gate, so
that the recurrence workgroups can work on a round while the next one is loaded:
    K     -> convolution, norm, kd = S0 * k for all tokens
    Q     -> convolution, norm, qd = S0 * q for all tokens
    V     -> convolution, errors and outputs of all tokens by a small triangular solve, norm of the output
    gate  -> output rows
A few workgroups load the f_a and beta columns, the rest run the recurrence, one head per workgroup.

All values between workgroups travel as 8-byte (value, tag) pairs. The tag is the launch number. Every pair is
written once per launch by one aligned store and read together with its tag, so there are no flags and no barriers
between workgroups. The workgroups that write and read the values of a head run on the same XCC (workgroup b runs on
XCC b % 8), so a reader finds them in its L2. That is only speed: every fourth read of a wait goes past the L2.
"""

import os
from dataclasses import dataclass, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import prefetch_kernel_code
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_arg,
    ptr_buf_tensor,
)
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.typing import T, as_ir_value

from vllm.models.kimi_k3.amd.kda_mono import kda_persist_gfx1250 as kp
from vllm.models.kimi_k3.amd.kda_mono.kda_persist_gfx1250 import (
    BLOCKS,
    CONV_W,
    CPOL_DEV,
    CPOL_DEV_HT,
    CPOL_NT,
    HD,
    HIDDEN,
    HV,
    LDS_PAD,
    LOG2E,
    MAXT,
    N_IN,
    PROJ,
    Q_SCALE,
    WAIT_TICKS,
    WAVE_SIZE,
    bf16_round,
    hw_exp2,
    hw_fma,
    hw_rcp,
    hw_rsq,
    hw_sigmoid,
    lds_barrier,
    memrealtime,
    traced,
    uniform,
)

CPOL_SE = 0x0A  # th:TH_LOAD_HT scope:SCOPE_SE, sees what workgroups of the same XCC have stored

WAVES = 16
THREADS = WAVES * WAVE_SIZE
STREAM = 192  # workgroups that load Q, K, V and gate
TILES = 7  # tiles of 32 KB per round
ROUND_K, ROUND_Q, ROUND_V, ROUND_GATE, ROUND_TAIL = range(5)
ROUNDS = 5
TAIL_UNITS = (N_IN - 4 * PROJ) // 16  # f_a, beta and padding in blocks of 16 columns
UNITS = PROJ // 16
GEN_STRIDE = 32  # Int32 between the launch counters of two workgroups
XCCS = 8
TEAM = 8  # stream workgroups that share a head
MAX_LOOKS = 1 << 27  # limit of a wait inside of a workgroup, longer than WAIT_TICKS
# Flags of the recurrence, one per wave: products for the state (k, q), their results (kd, qd per request), first token,
# f_a, sums for the lengths of k, q and the output, couplings with k and q.
P_K, P_Q, KD, QD, FIRST, FA, SUM_K, SUM_Q, SUM_O, G_K, G_Q = (
    0,
    1,
    2,
    4,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
)


# Requests with at most 6 slots (up to 5 draft tokens) use a build that computes 6 tokens instead of 8 and asks
# for f_a together with K. Same results, no other flag or wait. VLLM_ROCM_KDA_FLOW_SHORT=1 switches it on.
SHORT_TOKENS = 6
SHORT_REQUESTS = os.environ.get("VLLM_ROCM_KDA_FLOW_SHORT", "0") == "1"


@dataclass(frozen=True)
class FlowShape:
    """Row bucket. A tile holds `units` blocks of 16 columns x `el` elements of K. A wave multiplies wu blocks of
    columns x we elements of K x wb blocks of 16 rows of it. The `parts` workgroups of a group share their columns,
    each holds its own part of K for all rows of x."""

    rows: int
    units: int
    el: int
    wu: int
    we: int
    wb: int
    slots: int = 6  # tiles in the LDS ring
    toks: int = MAXT  # tokens per request that are computed; the layout of all buffers stays that for MAXT

    @property
    def parts(self):
        return HIDDEN // (TILES * self.el)

    @property
    def xk(self):
        return TILES * self.el

    @property
    def x_stride(self):
        return self.xk + LDS_PAD

    @property
    def seg(self):
        return min(self.el, 256)

    @property
    def stride(self):
        return self.seg + LDS_PAD

    @property
    def slot(self):
        return self.el // self.seg * self.units * 16 * self.stride

    @property
    def np(self):
        return self.el // self.we

    @property
    def nug(self):
        return self.units // self.wu

    @property
    def accs(self):
        return self.wu * self.wb

    @property
    def seqs(self):
        return self.rows // MAXT

    @property
    def joint(self):
        """Too many heads for separate recurrence workgroups: all workgroups load in_proj, then 192 of them run the
        recurrence of one request and head."""
        return self.rows > 32

    @property
    def tail(self):
        """Workgroups for the f_a and beta columns alone."""
        return 0 if self.joint else -(-TAIL_UNITS // self.units) * self.parts

    @property
    def cores(self):
        return self.seqs * HV if self.joint else BLOCKS - STREAM - self.tail

    @property
    def x_len(self):
        """Elements of one TDM load of x, inside of one row."""
        return min(1792, self.xk)

    @property
    def x_loads(self):
        return self.rows * self.xk // (self.x_len * WAVES)

    @property
    def tasks(self):
        """Requests that one recurrence workgroup handles, all with the same head."""
        return -(-self.seqs * HV // self.cores)

    # The addresses below take Python integers (address check) or kernel values.
    def part(self, g):
        return g // XCCS % self.parts

    def place(self, g, rnd):
        """Kind of columns (K, Q, V, gate, tail) and first block of 16 columns of a round. The TEAM workgroups of a head
        are g, g + 8, ... , the head number is g % 8 plus a multiple of 8."""
        i = g // XCCS
        if not self.joint:
            return rnd, (
                g % XCCS + i // TEAM * XCCS
            ) * 8 + i % TEAM // self.parts * self.units
        b = rnd * (BLOCKS // self.parts) + g % XCCS + i // self.parts * XCCS
        return b // HV, b % HV * 8

    def tail_place(self, g):
        """Part and first block of 16 columns of a workgroup for the f_a and beta columns."""
        return g % self.parts, g // self.parts * self.units

    def task(self, c, bid):
        """Head and first request of recurrence workgroup c, on the XCC of the stream workgroups of the head."""
        i = c // XCCS
        return bid % XCCS + i % (HV // XCCS) * XCCS, i // (HV // XCCS) * self.tasks

    def x_load(self, part, wave, j):
        """Row, element of the row and LDS place of load j of a wave (x_len elements)."""
        n = wave * self.x_loads + j
        r, k = n % self.rows, (n // self.rows) * self.x_len
        return r, part * self.xk + k, r * self.x_stride + k

    def w_load(self, part, wave, col0, t):
        """Column and element of K in in_proj and place in the slot of the wave's part of tile t, for a round that
        starts at column col0. A slot holds all columns of the first `seg` elements of K, then those of the next."""
        nk = self.el // self.seg
        c, k = (wave // nk) * (1024 // self.seg), (wave % nk) * self.seg
        return (
            col0 + c,
            part * self.xk + t * self.el + k,
            ((wave % nk) * self.units * 16 + c) * self.stride,
        )

    def x_at(self, p, bg, b, t, s, l16, h):
        row = (l16 % 8) if self.rows == 8 else ((bg * self.wb + b) * 16 + l16)
        return row * self.x_stride + t * self.el + p * self.we + s * 32 + h * 8

    def w_at(self, p, ug, u, s, l16, h):
        k = p * self.we
        col = (ug * self.wu + u) * 16 + l16
        return (
            ((k // self.seg) * self.units * 16 + col) * self.stride
            + k % self.seg
            + s * 32
            + h * 8
        )

    def pair(self, rnd, part, unit, row, c):
        """Place of the pair of a row of x and column c in a block of 16 columns, in 8 B. The columns are neighbours,
        so that one store of a wave fills whole cache lines."""
        return (((rnd * self.parts + part) * UNITS + unit) * self.rows + row) * 16 + c


SHAPES = {
    8: FlowShape(8, 1, 1024, 1, 64, 1),
    16: FlowShape(16, 2, 512, 1, 64, 1),
    32: FlowShape(32, 4, 256, 1, 64, 2),
    64: FlowShape(64, 8, 128, 2, 64, 2),
}


def fence():
    """The compiler must not move or merge LDS loads across waits for TDM data."""
    fx.memory_fence(ordering=fx.AtomicOrdering.AcqRel, syncscope="singlethread")


def group_barrier(tdm=None):
    """All waves of the workgroup, each with at most `tdm` open TDM loads."""
    if tdm is not None:
        tdm_ops.tensor_wait(tdm)
    fence()
    lds_barrier()
    fence()


def tdm_load(ptr, shape, strides, lds_ptr, lds_strides, cpol):
    """One TDM load of this wave: `shape` elements from ptr, laid out in LDS with lds_strides."""
    first = (fx.Int32(0),) * (len(shape) - 1) + (None,)
    src = fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, strides)))
    atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(cache_modifier=cpol),
        src,
        fx.make_layout(shape, lds_strides),
        shape,
        num_warps=1,
    )
    block = fx.zipped_divide(coord, shape)[None, first]
    dst = fx.Tensor(
        fx.make_view(
            lds_ptr, fx.make_layout((shape, 1), (lds_strides, shape[0] * shape[1]))
        )
    )
    to, frm = fx.rocdl.cdna5.tdm_partition(
        atom, fx.Int32(0), fx.make_layout(1, 1), dst, block
    )
    fx.copy(atom, frm[None, fx.Int32(0)], to[None, 0])


def rmem(v, n, ty):
    t = fx.make_rmem_tensor(n, ty)
    t.store(v)
    return t


def _build(sh: FlowShape, stamps: bool = False):
    R, NT, seqs, TOK = sh.rows, sh.tasks, sh.seqs, sh.toks
    WFB_STRIDE = HD + LDS_PAD

    @fx.struct
    class StreamLds:
        x: fx.Array[fx.BFloat16, R * sh.x_stride, 16]
        w: fx.Array[fx.BFloat16, sh.slots * sh.slot, 16]

    @fx.struct
    class CoreLds:
        wfb: fx.Array[fx.BFloat16, HD * WFB_STRIDE, 16]
        rec: fx.Array[fx.Float32, NT * (MAXT - 1) * 3 * HD, 16]
        fa: fx.Array[fx.BFloat16, NT * MAXT * WFB_STRIDE, 16]
        p: fx.Array[fx.Float32, NT * 2 * MAXT * HD, 16]
        r: fx.Array[fx.Float32, NT * MAXT * HD, 16]
        sp: fx.Array[fx.Float32, NT * 2 * MAXT * HD, 16]
        g: fx.Array[fx.Float32, NT * 2 * MAXT * MAXT, 16]
        beta: fx.Array[fx.Float32, NT * MAXT, 16]
        ss: fx.Array[fx.Float32, NT * 3 * 4 * MAXT, 16]
        first: fx.Array[fx.Float32, NT * 3 * HD, 16]
        flags: fx.Array[fx.Int32, 16 * WAVES, 16]

    # In the joint form the block of the recurrence lies over slots 3 to 5, which are free first in the last round.
    @fx.struct
    class LateLds:
        gap: fx.Array[fx.BFloat16, R * sh.x_stride + 3 * sh.slot, 16]
        core: CoreLds

    @fx.union
    class StageLds:
        stream: StreamLds
        core: LateLds if sh.joint else CoreLds

    @fx.struct
    class TagLds:
        tag: fx.Array[fx.Int32, 4, 16]

    name = (
        f"kda_flow_r{R}"
        + ("" if TOK == MAXT else f"_t{TOK}")
        + ("_stamps" if stamps else "")
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        arg_x: fx.Pointer,
        arg_w: fx.Pointer,
        i32_m: fx.Int32,
        i32_num_seqs: fx.Int32,
        arg_gen: fx.Pointer,
        arg_pairs: fx.Pointer,
        arg_health: fx.Pointer,
        arg_out: fx.Pointer,
        arg_cu: fx.Pointer,
        arg_w_fb: fx.Pointer,
        arg_a_log: fx.Pointer,
        arg_dt_bias: fx.Pointer,
        arg_conv_w: fx.Pointer,
        arg_conv_state: fx.Pointer,
        arg_rstate: fx.Pointer,
        arg_state_idx: fx.Pointer,
        arg_num_acc: fx.Pointer,
        arg_norm_w: fx.Pointer,
        arg_rec: fx.Pointer,
        arg_rec_rows: fx.Pointer,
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
        prefetch_kernel_code(WAVES)
        tid = fx.thread_idx.x
        wave = fx.Int32(rocdl.wave_id())
        lane = tid % WAVE_SIZE
        l16, h = lane % 16, lane // 16
        bid = uniform(fx.block_idx.x)
        alloc = fx.SharedAllocator(static=True)
        tag_ptr = alloc.allocate(TagLds).peek().tag.ptr
        stage = alloc.allocate(StageLds)
        lds, core = (
            stage.stream.peek(),
            (stage.core.core if sh.joint else stage.core).peek(),
        )
        vec8, vec4, int4 = (
            T.vec(8, fx.BFloat16.ir_type),
            T.vec(4, fx.Float32.ir_type),
            T.vec(4, fx.Int32.ir_type),
        )
        wmma = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        pairs = ptr_buf_tensor(arg_pairs, fx.Int32, unit_elems=2)
        out = ptr_buf_tensor(arg_out, fx.BFloat16)
        cu_buf = ptr_buf_tensor(arg_cu, fx.Int32)
        health = ptr_buf_tensor(arg_health, fx.Int32)

        @traced
        def stamp(i, w=0):
            if const_expr(stamps):
                if tid == w * WAVE_SIZE:
                    buf_copy_store(
                        health,
                        fx.Int32(16 + i) + bid * 32,
                        fx.Int32(memrealtime()),
                        fx.Int32,
                        cache_modifier=CPOL_DEV,
                    )

        @traced
        def next_launch():
            """The number of this launch, for all waves behind the next barrier. The counter belongs to this workgroup
            alone, one lane reads it once and nobody else ever does."""
            if tid == 0:
                gen = ptr_buf_tensor(arg_gen, fx.Int32)
                n = (
                    fx.Int32(
                        buf_copy_load(
                            gen, bid * GEN_STRIDE, fx.Int32, cache_modifier=CPOL_DEV
                        )
                    )
                    + 1
                )
                buf_copy_store(
                    gen, bid * GEN_STRIDE, n, fx.Int32, cache_modifier=CPOL_DEV
                )
                fx.ptr_store(n, tag_ptr)

        def put_pair(buf, at, value, tag):
            """Value and tag in one aligned 8-byte store."""
            pair = fx.Vector.from_elements([value.bitcast(fx.Int32), tag], fx.Int32)
            buf_copy_store(
                buf, at, pair, fx.Int32, unit_elems=2, cache_modifier=CPOL_DEV_HT
            )

        words = bo.create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(arg_pairs)))
        part_bytes = sh.pair(0, 1, 0, 0, 0) * 8

        def read_pairs(spots, cpol, parts=sh.parts):
            """The pairs of all parts, the places are those of part 0."""
            return [
                fx.Vector(
                    bo.buffer_load(
                        words,
                        at * 2,
                        2,
                        fx.Int32,
                        cache_modifier=cpol,
                        soffset_bytes=i * part_bytes,
                    )
                )
                for at in spots
                for i in range(parts)
            ]

        def fresh(got, tag):
            """Values of pairs that were read, and whether one of them is not from this launch."""
            bad = got[0][1] != tag
            for v in got[1:]:
                bad = bad | (v[1] != tag)
            return [v[0] for v in got], bad

        @traced
        def give_up(stale, spin, t0):
            """Every 64 looks: the clock and the health word. Not 0 ends the wait: 1 this wave is too late, 2 another was.
            The clock is shared by all waves of the GPU, so only waves that wait for long read it."""
            timed_out = fx.Int32(0)
            if stale & ((spin & fx.Int32(63)) == fx.Int32(0)):
                now = memrealtime()
                if spin == fx.Int32(64):
                    t0 = now
                bad = fx.Int32(
                    buf_copy_load(
                        health, fx.Int32(0), fx.Int32, cache_modifier=CPOL_DEV
                    )
                )
                late = (now - t0) > WAIT_TICKS
                timed_out = (bad != 0).select(
                    fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0))
                )
            return timed_out, t0

        @traced
        def report(timed_out):
            if timed_out == 1:
                buf_copy_store(
                    health, fx.Int32(0), fx.Int32(3), fx.Int32, cache_modifier=CPOL_DEV
                )
                comm_ops.waitcnt_stores()

        @traced
        def poll(spots, tag, got, parts=sh.parts):
            """Values of the pairs at `spots`, stored on this XCC, as soon as every tag is the number of this launch.
            `got`: a first read of them. One look in 64 goes to memory, in case a writer runs somewhere else."""
            vals, stale = fresh(got, tag)
            timed_out, t0, spin = fx.Int32(0), fx.Int64(0), fx.Int32(0)
            while stale & (timed_out == 0):
                spin = spin + fx.Int32(1)
                rocdl.s_sleep(1)
                if (spin & fx.Int32(63)) != fx.Int32(0):
                    vals, stale = fresh(read_pairs(spots, CPOL_SE, parts), tag)
                else:
                    vals, stale = fresh(read_pairs(spots, CPOL_DEV, parts), tag)
                timed_out, t0 = give_up(stale, spin, t0)
            report(timed_out)
            return [v.bitcast(fx.Float32) for v in vals]

        @traced
        def poll_far(spots, tag, got=None):
            """The same for pairs from all XCCs. A look goes to memory and takes about 2 us beside the weight stream, so two
            of them are on their way in turns. `got`: a first read that was issued some time ago."""
            a = read_pairs(spots, CPOL_DEV) if got is None else got
            if const_expr(got is None):
                rocdl.s_sleep(16)
            b = read_pairs(spots, CPOL_DEV)
            vals, stale = fresh(a, tag)
            timed_out, t0, spin = fx.Int32(0), fx.Int64(0), fx.Int32(0)
            while stale & (timed_out == 0):
                spin = spin + fx.Int32(1)
                rocdl.s_sleep(1)
                a = read_pairs(spots, CPOL_DEV)
                vals, stale = fresh(b, tag)
                if stale:
                    b = read_pairs(spots, CPOL_DEV)
                    vals, stale = fresh(a, tag)
                timed_out, t0 = give_up(stale, spin, t0)
            report(timed_out)
            return [v.bitcast(fx.Float32) for v in vals]

        # ---------------------------------------------------------------- stream workgroups
        def bf16x16(ptr, off):
            lo = fx.ptr_load(fx.add_offset(ptr, fx.Uint64(off)), result_type=vec8)
            hi = fx.ptr_load(fx.add_offset(ptr, fx.Uint64(off + 16)), result_type=vec8)
            return lo.shuffle(hi, list(range(16)))

        def in_proj_group(g, rounds, last):
            """The rounds 0 .. rounds - 2, then round `last`, 7 tiles each."""
            tail = rounds == 1
            part = uniform(tail.select(sh.tail_place(g)[0], sh.part(g)))

            def place(rnd):
                kind, unit0 = sh.place(g, rnd)
                return tail.select(rnd, kind), tail.select(sh.tail_place(g)[1], unit0)

            nb = sh.slots
            red = fx.recast_iter(fx.Float32, lds.w.ptr)
            p, ug, bg = (
                uniform(wave % sh.np),
                uniform((wave // sh.np) % sh.nug),
                uniform(wave // (sh.np * sh.nug)),
            )
            zeros = [fx.full(8, 0.0, fx.Float32)] * sh.accs

            def slot_of(rnd, t):
                return uniform(((rnd * TILES + t) % nb) * sh.slot)

            def load_x():
                half = sh.x_len // 2
                for j in range_constexpr(sh.x_loads):
                    r, k, dst = sh.x_load(part, wave, j)
                    src = fx.min(r, i32_m - 1) * HIDDEN + k
                    tdm_load(
                        fx.add_offset(arg_x, fx.Uint64(uniform(src))),
                        (2, half),
                        (half, 1),
                        fx.add_offset(lds.x.ptr, fx.Uint64(uniform(dst))),
                        (half, 1),
                        2,
                    )

            def load_w(rnd, t):
                """Tile t of a round. The ring place follows from the round, in in_proj Q stands before K."""
                kind, unit0 = place(rnd)
                block = (kind < 2).select(1 - kind, kind)
                col, k, dst = sh.w_load(part, wave, block * PROJ + unit0 * 16, t)
                src = fx.min(col, fx.Int32(N_IN - 1024 // sh.seg)) * HIDDEN + k
                tdm_load(
                    fx.add_offset(arg_w, fx.Uint64(uniform(src))),
                    (1024 // sh.seg, sh.seg),
                    (HIDDEN, 1),
                    fx.add_offset(lds.w.ptr, fx.Uint64(uniform(slot_of(rnd, t) + dst))),
                    (sh.stride, 1),
                    1,
                )

            def issue(rnd, t):
                """Tile t of a round, from 7 on tile t - 7 of the next one."""
                if t < TILES:
                    load_w(rnd, fx.Int32(t))
                else:
                    load_w(rnd + 1, fx.Int32(t - TILES))

            def operands(rnd, t):
                """This wave's rows of x and columns of in_proj for tile t of a round."""
                at = slot_of(rnd, t)
                steps = range(sh.we // 32)
                xs = [
                    bf16x16(lds.x.ptr, sh.x_at(p, bg, b, t, s, l16, h))
                    for s in steps
                    for b in range(sh.wb)
                ]
                ws = [
                    bf16x16(lds.w.ptr, at + sh.w_at(p, ug, u, s, l16, h))
                    for s in steps
                    for u in range(sh.wu)
                ]
                return xs + ws

            def multiply(acc, ops):
                steps = sh.we // 32
                ts = [rmem(v, 8, fx.Float32) for v in acc]
                xs = [rmem(v, 16, fx.BFloat16) for v in ops[: steps * sh.wb]]
                ws = [rmem(v, 16, fx.BFloat16) for v in ops[steps * sh.wb :]]
                for s in range_constexpr(steps):
                    for u in range_constexpr(sh.wu):
                        for b in range_constexpr(sh.wb):
                            c = ts[u * sh.wb + b]
                            fx.gemm(wmma, c, xs[s * sh.wb + b], ws[s * sh.wu + u], c)
                return [c.load() for c in ts]

            @traced
            def finish(acc, rnd, tag, free):
                """Partial sums of the np waves of a block into the slot of tile `free`, which every wave has read before
                the last barrier. Then their sum as pairs for the recurrence."""
                at = slot_of(rnd, free) // 2
                kind, unit0 = place(rnd)
                wave0 = (bg * sh.nug + ug) * sh.np
                for a in range_constexpr(sh.accs):
                    v = fx.Vector(acc[a])
                    for e in range_constexpr(2):
                        q = fx.Vector.from_elements(
                            [v[4 * e + i] for i in range(4)], fx.Float32
                        )
                        off = at + ((wave0 + p) * sh.accs + a) * 256 + lane * 8 + 4 * e
                        fx.ptr_store(as_ir_value(q), fx.add_offset(red, fx.Uint64(off)))
                group_barrier()
                for q in range_constexpr(2 * sh.accs):
                    a, e = q // 2, q % 2
                    if p == fx.Int32(q % sh.np):
                        s4 = None
                        for i in range_constexpr(sh.np):
                            off = (
                                at
                                + ((wave0 + i) * sh.accs + a) * 256
                                + lane * 8
                                + 4 * e
                            )
                            r4 = fx.ptr_load(
                                fx.add_offset(red, fx.Uint64(off)), result_type=vec4
                            )
                            s4 = r4 if s4 is None else s4 + r4
                        u, b = a // sh.wb, a % sh.wb
                        row = (bg * sh.wb + b) * 16 + h * 8 + 4 * e
                        dst = sh.pair(kind, part, unit0 + ug * sh.wu + u, row, l16)
                        if row < R:
                            for i in range_constexpr(4):
                                put_pair(pairs, dst + i * 16, s4[i], tag)

            @traced
            def run():
                load_x()
                for t in range_constexpr(nb):
                    load_w((rounds == 1).select(last, fx.Int32(0)), fx.Int32(t))
                next_launch()
                group_barrier(nb - 1)
                stamp(1)
                tag = uniform(fx.ptr_load(tag_ptr))
                first = operands((rounds == 1).select(last, fx.Int32(0)), fx.Int32(0))
                ops = list(first)
                for r_i, st in range(
                    fx.Int32(0), rounds - 1, fx.Int32(1), init=list(first)
                ):
                    rnd = uniform(fx.Int32(r_i))
                    acc, cur = list(zeros), list(st)
                    for t in range_constexpr(TILES):
                        group_barrier(nb - 2)
                        if const_expr(t < TILES - 1):
                            issue(rnd, t + nb)
                        nxt = (
                            operands(rnd, fx.Int32(t + 1))
                            if t < TILES - 1
                            else operands(rnd + 1, fx.Int32(0))
                        )
                        acc = multiply(acc, cur)
                        cur = nxt
                    finish(acc, rnd, tag, TILES - 1)
                    group_barrier()
                    issue(rnd, TILES - 1 + nb)
                    if const_expr(stamps):
                        if rnd == 0:
                            stamp(2)
                        if rnd == 1:
                            stamp(3)
                        if rnd == 2:
                            stamp(4)
                    ops = yield list(cur)
                acc, cur = list(zeros), list(ops)
                for t in range_constexpr(TILES):
                    nxt = cur
                    if const_expr(t < TILES - 1):
                        group_barrier(min(TILES - 1, t + nb - 1) - (t + 1))
                        if const_expr(t + nb < TILES):
                            issue(last, t + nb)
                        nxt = operands(last, fx.Int32(t + 1))
                    acc = multiply(acc, cur)
                    cur = nxt
                # There was no barrier behind the loads of tile 6, so the sums go where tile 5 was.
                finish(acc, last, tag, TILES - 2)
                stamp(5)

            run()

        # ---------------------------------------------------------------- recurrence workgroups
        # Waves 0..7 hold the state, 16 rows each and 4 of the 128 columns per lane, and do the products with it. Waves
        # 8..15 wait for in_proj, 4 waves per request with one channel per lane. They meet through flags in LDS, so a
        # wave that waits for memory stops nobody else. The products with the state fill the CU, so waves 8..15, whose
        # steps depend on each other, go first (s_setprio); they sleep in every wait. Stores to memory come behind all
        # flags of the stage: a register of a store can not be used again before its address has been translated.
        ROWS = 2 * MAXT
        NOWHERE = 0x1FFFFFFF  # index behind the end of every buffer view, the hardware drops such a store

        def lds_v4(ptr, off):
            return fx.ptr_load(ptr + off, result_type=vec4)

        def lds_put4(ptr, off, v):
            fx.ptr_store(as_ir_value(v), ptr + off)

        def dot4(u, v):
            """Sum of the products of 4 values, in V37's order of operations."""
            x = u.shuffle(u, [0, 1]) * v.shuffle(v, [0, 1])
            x = fx.Vector(fx.fma(u.shuffle(u, [2, 3]), v.shuffle(v, [2, 3]), x))
            return x[0] + x[1]

        def fma4(x, v, add):
            """x * v + add for a number x and 4 values."""
            return fx.Vector(
                fx.fma(fx.Vector.from_elements([x] * 4, fx.Float32), v, add)
            )

        k0 = lane * 4
        chan = (wave % 4) * WAVE_SIZE + lane  # channel of a lane in groups of 4 waves
        row0 = wave * ROWS  # state rows of a wave

        @traced
        def set_flag(stage):
            """What this wave has stored in LDS for `stage` is complete."""
            fence()
            rocdl.s_wait_dscnt(0)
            if lane == 0:
                fx.ptr_store(fx.Int32(1), core.flags.ptr + (stage * WAVES + wave))

        @traced
        def await_flags(stage, first, count):
            """Until the waves first .. first + count - 1 have set their flag. Every wave sets its flags in any case,
            because all waits for other workgroups end after WAIT_TICKS. The limit is for the case of an error."""

            def missing():
                fence()  # the loads stay in the loop
                ok = fx.Int32(1)
                for i in range_constexpr(count // 4):
                    v = fx.Vector(
                        fx.ptr_load(
                            core.flags.ptr + (stage * WAVES + first + 4 * i),
                            result_type=int4,
                        )
                    )
                    ok = ok & v[0] & v[1] & v[2] & v[3]
                return uniform(ok) == 0

            late, looks = missing(), fx.Int32(0)
            while late & (looks < fx.Int32(MAX_LOOKS)):
                rocdl.s_sleep(1)
                looks = looks + fx.Int32(1)
                late = missing()
            if late:
                buf_copy_store(
                    health, fx.Int32(0), fx.Int32(4), fx.Int32, cache_modifier=CPOL_DEV
                )
                comm_ops.waitcnt_stores()
            fence()

        def partner(v, d):
            """v of lane ^ d."""
            x = fx.Float32(v).bitcast(fx.Int32)
            other_half = [fx.Int32(s).ir_value() for s in (0x76543210, -0x01234568)]
            y = (
                rocdl.permlanex16(
                    T.i32, x.ir_value(), x.ir_value(), *other_half, True, False
                )
                if d == 16
                else kp.update_dpp_i32(x, x, 0x160 + d, 0xF, 0xF, False)  # row_xmask
            )
            return fx.Int32(y).bitcast(fx.Float32)

        upper = {d: (lane & fx.Int32(d)) != 0 for d in (16, 8, 4, 2, 1)}

        def lane_sums(vals):
            """Sums over the 32 lanes of 2^n values, lane i returns number i >> (5 - n). A list of such groups is done
            together."""
            for d in (16, 8, 4, 2, 1):
                if len(vals[0]) > 1:
                    half = len(vals[0]) // 2
                    vals = [
                        [
                            upper[d].select(g[i + half], g[i])
                            + partner(upper[d].select(g[i], g[i + half]), d)
                            for i in range(half)
                        ]
                        for g in vals
                    ]
                else:
                    vals = [[g[0] + partner(g[0], d)] for g in vals]
            return [g[0] for g in vals]

        @traced
        def recurrence(head, req):
            tdm_load(
                fx.add_offset(
                    arg_w_fb, fx.Uint64(uniform(head * (HD * HD) + wave * (8 * HD)))
                ),
                (8, HD),
                (HD, 1),
                fx.add_offset(core.wfb.ptr, fx.Uint64(uniform(wave * 8 * WFB_STRIDE))),
                (WFB_STRIDE, 1),
                2,
            )
            if lane < fx.Int32(16):
                fx.ptr_store(fx.Int32(0), core.flags.ptr + (lane * WAVES + wave))
            raw = [
                _numbers(uniform(fx.min(req + j, i32_num_seqs - 1))) for j in range(NT)
            ]
            next_launch()
            meta = [_request(raw[j], req + j) for j in range(NT)]
            if wave < fx.Int32(8):
                state_waves(meta, head)
            else:
                j = uniform((wave - 8) // 4)
                if const_expr(NT == 1):
                    if j == 0:
                        value_waves(meta[0], head, 0)
                    else:
                        group_barrier(0)
                else:
                    value_waves(
                        [(j == 0).select(a, b) for a, b in zip(meta[0], meta[-1])],
                        head,
                        j,
                    )

        def _numbers(seq):
            """Rows, accepted tokens, record row and slots (one per lane) of a request."""
            slot_at = seq * i32_stride_idx_seq + (lane < i32_num_slots).select(
                lane, fx.Int32(0)
            )
            return (
                buf_copy_load(cu_buf, seq, fx.Int32),
                buf_copy_load(cu_buf, seq + 1, fx.Int32),
                buf_copy_load(ptr_buf_tensor(arg_num_acc, fx.Int32), seq, fx.Int32),
                buf_copy_load(ptr_buf_tensor(arg_rec_rows, fx.Int32), seq, fx.Int32),
                fx.Int32(
                    buf_copy_load(
                        ptr_buf_tensor(arg_state_idx, fx.Int32), slot_at, fx.Int32
                    )
                ),
            )

        def _request(raw, req):
            """valid, first row, tokens (0: no such request), records to replay, state slot, record row, slots by lane."""
            cu0, cu1, acc, rec_row, slot_lane = raw
            limit = i32_num_state_slots

            def slot_at(i):
                v = fx.Int32(
                    rocdl.readlane(T.i32, as_ir_value(slot_lane), as_ir_value(i))
                )
                return ((v > 0) & (v < limit)).select(v, fx.Int32(0))

            bos = uniform(cu0)
            n = fx.min(fx.min(uniform(cu1) - bos, i32_num_slots), i32_m - bos)
            here = (bos >= 0) & (bos < i32_m) & (req < i32_num_seqs)
            n = here.select(fx.max(n, fx.Int32(0)), fx.Int32(0))
            seed = fx.min(fx.max(uniform(acc) - 1, fx.Int32(0)), i32_num_slots - 1)
            slot0, slot_seed = slot_at(fx.Int32(0)), slot_at(seed)
            valid = (slot0 > 0) & (slot_seed > 0) & (n > 0)
            row = fx.min(fx.max(uniform(rec_row), fx.Int32(0)), i32_num_rec_rows - 1)
            keep = ((slot_lane > 0) & (slot_lane < limit)).select(
                slot_lane, fx.Int32(0)
            )
            return (
                uniform(valid.select(fx.Int32(1), fx.Int32(0))),
                uniform(bos),
                uniform(n),
                uniform(seed),
                uniform(slot0),
                uniform(row),
                keep,
            )

        def _state_buf(slot):
            base = (
                fx.Int64(fx.ptrtoint(arg_rstate))
                + fx.Int64(slot) * fx.Int64(i32_stride_state_slot) * 4
            )
            return ptr_buf_tensor(base, fx.Float32, unit_elems=4)

        def _rec_buf(row, head, t, elems):
            """Decay, k and error (128 values each) of token t + 1 in a record row."""
            at = (
                fx.Int64(row) * fx.Int64(i32_stride_rec_row)
                + fx.Int64(head) * fx.Int64(i32_stride_rec_head)
                + fx.Int64(t) * fx.Int64(i32_stride_rec_tok)
            )
            base = fx.Int64(fx.ptrtoint(arg_rec)) + at * 4
            return ptr_buf_tensor(
                base, fx.Float32, unit_elems=elems, num_records_bytes=3 * HD * 4
            )

        def _history(slot):
            """View of the convolution inputs of a slot."""
            base = (
                fx.Int64(fx.ptrtoint(arg_conv_state))
                + fx.Int64(slot) * fx.Int64(i32_stride_cs_slot) * 2
            )
            return bo.create_buffer_resource_from_addr(
                base, num_records_bytes=i32_stride_cs_slot * 2
            )

        # ------------------------------------------------ waves 0..7
        @traced
        def state_waves(meta, head):
            at = ((head * HD + row0) * HD + k0) // 4
            state = [
                [
                    buf_copy_load(
                        _state_buf(meta[j][4]),
                        at + r * (HD // 4),
                        fx.Float32,
                        unit_elems=4,
                        cache_modifier=CPOL_NT,
                    )
                    for r in range(ROWS)
                ]
                for j in range(NT)
            ]
            for j in range_constexpr(NT):
                _load_record(meta[j], head, j)
            group_barrier(0)
            # The states take turns in the first place, so that the code exists only once.
            for j in range(NT):
                valid, seed = _pick(meta, j, 0), _pick(meta, j, 3)
                S = state[0]
                if valid != 0:
                    S = _replay(S, j, seed)
                state = state[1:] + [S]
            stamp(1)
            for kind in range(2):
                for j in range(NT):
                    if _pick(meta, j, 0) != 0:
                        await_flags(P_K + kind, 8 + 4 * j, 4)
                        _project(state[0], j, kind)
                        set_flag(KD + 2 * kind + j)
                    state = state[1:] + [state[0]]
            stamp(5)
            for j in range(NT):
                if _pick(meta, j, 0) != 0:
                    await_flags(FIRST, 8 + 4 * j, 4)
                    _write_state(state[0], _pick(meta, j, 4), head, j)
                state = state[1:] + [state[0]]
            stamp(7)

        def _pick(meta, j, i):
            """Number i of request j."""
            return (
                meta[0][i]
                if NT == 1
                else (fx.Int32(j) == 0).select(meta[0][i], meta[-1][i])
            )

        @traced
        def _load_record(meta, head, j):
            if (meta[0] != 0) & (wave < meta[3]):
                buf = _rec_buf(meta[5], head, wave, 4)
                got = [
                    buf_copy_load(buf, (i * HD + k0) // 4, fx.Float32, unit_elems=4)
                    for i in range(3)
                ]
                for i in range_constexpr(3):
                    lds_put4(
                        core.rec.ptr,
                        ((j * (MAXT - 1) + wave) * 3 + i) * HD + k0,
                        got[i],
                    )

        @traced
        def _replay(S, j, seed):
            """Adds the records of the accepted tokens to the state, in V37's order of operations."""
            for i in range(seed):
                at = (j * (MAXT - 1) + i) * 3 * HD
                ra, rk = (
                    lds_v4(core.rec.ptr, at + k0),
                    lds_v4(core.rec.ptr, at + HD + k0),
                )
                re = [
                    fx.ptr_load(core.rec.ptr + (at + 2 * HD + row0 + r))
                    for r in range(ROWS)
                ]
                S = [fma4(re[r], rk, S[r] * ra) for r in range(ROWS)]
            return S

        @traced
        def _project(S, j, kind):
            """State rows x decayed k or q of all tokens. A lane stores one of the 32 sums of two tokens."""
            step = (
                4 if NT == 1 and TOK == MAXT else 2
            )  # tokens at a time, as many as the registers next to the states can hold
            for first in range(0, TOK, step):
                p = [
                    lds_v4(core.p.ptr, ((j * 2 + kind) * MAXT + first + t) * HD + k0)
                    for t in range(step)
                ]
                vals = [
                    [dot4(S[r], v) for v in p[2 * i : 2 * i + 2] for r in range(ROWS)]
                    for i in range(step // 2)
                ]
                sums = lane_sums(vals)
                for i in range_constexpr(step // 2):
                    t = first + 2 * i + lane // ROWS
                    fx.ptr_store(
                        sums[i],
                        core.sp.ptr
                        + (((j * 2 + kind) * MAXT + t) * HD + row0 + lane % ROWS),
                    )

        def _write_state(S, slot, head, j):
            """State after the first token."""
            err = [
                fx.ptr_load(core.first.ptr + (j * 3 * HD + row0 + r))
                for r in range(ROWS)
            ]
            k, a = (
                lds_v4(core.first.ptr, (j * 3 + 1) * HD + k0),
                lds_v4(core.first.ptr, (j * 3 + 2) * HD + k0),
            )
            buf, at = _state_buf(slot), ((head * HD + row0) * HD + k0) // 4
            new = [fma4(err[r], k, S[r] * a) for r in range(ROWS)]
            for r in range_constexpr(ROWS):
                buf_copy_store(
                    buf,
                    at + r * (HD // 4),
                    new[r],
                    fx.Float32,
                    unit_elems=4,
                    cache_modifier=CPOL_NT,
                )

        # ------------------------------------------------ waves 8..15
        def _spots(meta, rnd, unit, col, token=None):
            """Pairs of a column for the tokens of a request (or the lane's token), part 0."""
            bos, n = meta[1], meta[2]
            rows = (
                [bos + fx.min(fx.Int32(t), n - 1) for t in range(TOK)]
                if token is None
                else [bos + token]
            )
            return [sh.pair(rnd, 0, unit, r, col) for r in rows]

        def _first_look(meta, rnd, unit, col):
            """One pair for four lanes. The groups of a wave take all parts and tokens in turns."""
            i = lane // 4 + wave % 4 * 8
            token = fx.min(i // sh.parts % MAXT, meta[2] - 1)
            return [sh.pair(rnd, i % sh.parts, unit, meta[1] + token, col // 4 * 4)]

        def _sums(vals):
            """in_proj values from the sums of the parts, as BF16 values in FP32."""
            sums = []
            for t in range_constexpr(len(vals) // sh.parts):
                s = vals[t * sh.parts]
                for i in range_constexpr(1, sh.parts):
                    s = s + vals[t * sh.parts + i]
                sums.append(bf16_round(s))
            return sums

        def _conv(x, old, w):
            """Causal convolution over the tokens and SiLU for the lane's channel."""
            hist = [fx.Float32(v) for v in old] + x
            acc = [hist[t] * w[0] for t in range(TOK)]
            for i in range_constexpr(1, CONV_W):
                acc = [hw_fma(hist[t + i], w[i], acc[t]) for t in range(TOK)]
            return [a * hw_sigmoid(a) for a in acc]

        def _store_history(old, x, meta, head):
            """The last inputs of the three convolutions, positions 0 .. tokens + 1. All kinds share their addresses."""
            buf, at = _history(meta[4]), (head * HD + chan) * i32_stride_cs_dim
            place = [
                (fx.Int32(i) < meta[2] + 2).select(
                    at + i * i32_stride_cs_pos, fx.Int32(NOWHERE)
                )
                for i in range(TOK + 2)
            ]
            vals = [
                [
                    v.to(fx.BFloat16)
                    for v in (*[fx.Float32(u) for u in old[k][1:]], *x[k])
                ]
                for k in range(3)
            ]
            for k in range_constexpr(3):
                for i in range_constexpr(TOK + 2):
                    bo.buffer_store(
                        vals[k][i],
                        buf,
                        place[i],
                        soffset_bytes=k * PROJ * i32_stride_cs_dim * 2,
                    )

        def _put_lengths(y, j, stage):
            """Sums of squares over the channels of this wave, for every token."""
            s = lane_sums([[v * v for v in y] + [fx.Float32(0.0)] * (MAXT - TOK)])[0]
            fx.ptr_store(
                s,
                core.ss.ptr
                + (((j * 3 + stage - SUM_K) * 4 + wave % 4) * MAXT + lane // 4),
            )
            set_flag(stage)

        def _lengths(j, stage):
            """Sums over the 4 waves."""
            await_flags(stage, 8 + 4 * j, 4)
            place = (j * 3 + stage - SUM_K) * 4
            got = [
                [lds_v4(core.ss.ptr, (place + w) * MAXT + 4 * i) for w in range(4)]
                for i in range(2)
            ]
            return [
                (got[t // 4][0][t % 4] + got[t // 4][1][t % 4])
                + (got[t // 4][2][t % 4] + got[t // 4][3][t % 4])
                for t in range(TOK)
            ]

        def _couple(j, kind, stage):
            """g[t][i] = sum over the channels of k_i * a_(i+1) * .. * a_t * y_t for i <= t: what the update of token i
            adds to the product of the state with y after token t. Each wave takes two tokens."""
            await_flags(P_K + kind, 8 + 4 * j, 4)
            r = [lds_v4(core.r.ptr, (j * MAXT + i) * HD + k0) for i in range(TOK)]
            y = [
                lds_v4(core.p.ptr, ((j * 2 + kind) * MAXT + wave % 4 + 4 * s) * HD + k0)
                for s in range(2)
            ]
            s = lane_sums(
                [
                    [
                        v
                        for u in y
                        for v in [dot4(v, u) for v in r]
                        + [fx.Float32(0.0)] * (MAXT - TOK)
                    ]
                ]
            )[0]
            at = (
                (j * 2 + kind) * MAXT + wave % 4 + (lane // 16) * 4
            ) * MAXT + lane // 2 % MAXT
            fx.ptr_store(s, core.g.ptr + at)
            set_flag(stage)

        def _decays(j, dtb, alog):
            """Decays of all tokens for the lane's channel from f_a, two blocks of 16 channels per wave."""
            fa = [
                bf16x16(core.fa.ptr, (j * MAXT + l16 % 8) * WFB_STRIDE + h * 8 + i * 32)
                for i in range(4)
            ]
            rows = [((wave % 4) * 2 + b) * 16 + l16 for b in range(2)]
            w = [
                [bf16x16(core.wfb.ptr, r * WFB_STRIDE + h * 8 + i * 32) for r in rows]
                for i in range(4)
            ]
            accs = [rmem(fx.full(8, 0.0, fx.Float32), 8, fx.Float32) for _b in range(2)]
            for i in range_constexpr(4):
                f = rmem(fa[i], 16, fx.BFloat16)
                for b in range_constexpr(2):
                    fx.gemm(wmma, accs[b], f, rmem(w[i][b], 16, fx.BFloat16), accs[b])
            low, high = fx.Vector(accs[0].load()), fx.Vector(accs[1].load())
            slope = hw_exp2(alog * fx.Float32(LOG2E)) * fx.Float32(-LOG2E)
            bound = f32_lower_bound * fx.Float32(LOG2E)
            # Both halves of the lanes hold the 8 tokens, the upper half takes the second block.
            x = [bf16_round((h == 0).select(low[t], high[t])) + dtb for t in range(TOK)]
            return [
                hw_exp2(bound * hw_rcp(fx.Float32(1.0) + hw_exp2(v * slope))) for v in x
            ]

        @traced
        def value_waves(meta, head, j):
            seed, slot0 = meta[3], meta[4]
            conv = ptr_buf_tensor(arg_conv_w, fx.Float32)
            w = [
                [
                    fx.Float32(
                        buf_copy_load(
                            conv, (i * CONV_W + k) * PROJ + head * HD + chan, fx.Float32
                        )
                    )
                    for k in range(CONV_W)
                ]
                for i in range(3)
            ]
            hist = _history(slot0)
            old = [
                [
                    fx.BFloat16(
                        bo.buffer_load(
                            hist,
                            (
                                (i * PROJ + head * HD + chan) * i32_stride_cs_dim
                                + (seed + k) * i32_stride_cs_pos
                            ),
                            1,
                            fx.BFloat16,
                        )
                    )
                    for k in range(3)
                ]
                for i in range(3)
            ]
            dtb = fx.Float32(
                buf_copy_load(
                    ptr_buf_tensor(arg_dt_bias, fx.Float32),
                    head * HD + chan,
                    fx.Float32,
                )
            )
            alog = fx.Float32(
                buf_copy_load(ptr_buf_tensor(arg_a_log, fx.Float32), head, fx.Float32)
            )
            nw = fx.Float32(
                buf_copy_load(
                    ptr_buf_tensor(arg_norm_w, fx.BFloat16), chan, fx.BFloat16
                )
            )
            group_barrier(0)
            if meta[0] != 0:
                _tokens(meta, head, j, w, old, dtb, alog, nw)
            else:
                _store_rows([fx.Float32(0.0).to(fx.BFloat16)] * TOK, meta, head)

        @traced
        def _tokens(meta, head, j, w, old, dtb, alog, nw):
            """All tokens of a request. The first read of a round is issued long before its values are there, so that a
            later look finds the lines in the L2. The lengths of k and q are applied to the products with them."""
            tag, unit, col = (
                uniform(fx.ptr_load(tag_ptr)),
                head * 8 + chan // 16,
                chan % 16,
            )
            k_at, q_at, v_at, g_at = (
                _spots(meta, fx.Int32(rnd), unit, col) for rnd in range(4)
            )
            token = fx.min(lane % MAXT, meta[2] - 1)
            a_at = _spots(meta, fx.Int32(ROUND_TAIL), chan // 16, col)
            a_at += _spots(
                meta, fx.Int32(ROUND_TAIL), HD // 16 + head // 16, head % 16, token
            )
            rocdl.s_setprio(1)
            looks = [_first_look(meta, fx.Int32(rnd), unit, col) for rnd in range(4)]
            early = read_pairs(looks[0], CPOL_SE, 1)
            poll(looks[0], tag, early, 1)
            near = read_pairs(k_at, CPOL_SE)
            far = (
                read_pairs(a_at, CPOL_DEV) if TOK < MAXT else None
            )  # behind K: loads are counted in order
            k_in = _sums(poll(k_at, tag, near))
            stamp(9, 8)
            k = _conv(k_in, old[1], w[1])

            # f_a and beta, decays and their running products
            y = _sums(poll_far(a_at, tag, far))
            fa = [v.to(fx.BFloat16) for v in y[:TOK]]
            for t in range_constexpr(TOK):
                fx.ptr_store(fa[t], core.fa.ptr + ((j * MAXT + t) * WFB_STRIDE + chan))
            fx.ptr_store(hw_sigmoid(y[TOK]), core.beta.ptr + (j * MAXT + lane % MAXT))
            set_flag(FA)
            await_flags(FA, 8 + 4 * j, 4)
            stamp(8, 8)
            a = _decays(j, dtb, alog)
            acum = [a[0]]
            for t in range_constexpr(1, TOK):
                acum.append(acum[-1] * a[t])

            # Decayed k for the products with the state, k_i / (a_0 .. a_i) for the couplings
            p, r = (
                [k[t] * acum[t] for t in range(TOK)],
                [k[t] * hw_rcp(acum[t]) for t in range(TOK)],
            )
            for t in range_constexpr(TOK):
                fx.ptr_store(p[t], core.p.ptr + ((j * 2 * MAXT + t) * HD + chan))
                fx.ptr_store(r[t], core.r.ptr + ((j * MAXT + t) * HD + chan))
            set_flag(P_K)
            _put_lengths(k, j, SUM_K)
            early = read_pairs(looks[1], CPOL_SE, 1)
            _couple(j, 0, G_K)
            stamp(10, 8)

            poll(looks[1], tag, early, 1)
            q_in = _sums(poll(q_at, tag, read_pairs(q_at, CPOL_SE)))
            stamp(11, 8)
            q = _conv(q_in, old[0], w[0])
            p = [q[t] * acum[t] for t in range(TOK)]
            for t in range_constexpr(TOK):
                fx.ptr_store(p[t], core.p.ptr + (((j * 2 + 1) * MAXT + t) * HD + chan))
            set_flag(P_Q)
            _put_lengths(q, j, SUM_Q)
            early = read_pairs(looks[2], CPOL_SE, 1)
            _couple(j, 1, G_Q)
            stamp(12, 8)

            # Errors and outputs of all tokens for one state row per lane
            poll(looks[2], tag, early, 1)
            v_in = _sums(poll(v_at, tag, read_pairs(v_at, CPOL_SE)))
            stamp(13, 8)
            v = _conv(v_in, old[2], w[2])
            for stage in range_constexpr(2):
                await_flags(KD + 2 * stage + j, 0, 8)
                await_flags(G_K + stage, 8 + 4 * j, 4)
            size_k, size_q = _lengths(j, SUM_K), _lengths(j, SUM_Q)
            scale_k = [hw_rsq(s + fx.Float32(1e-6)) for s in size_k]
            scale_q = [
                hw_rsq(s + fx.Float32(1e-6)) * fx.Float32(Q_SCALE) for s in size_q
            ]
            errs, outs = _solve(j, v, scale_k, scale_q)
            first = (errs[0], k[0] * scale_k[0], a[0])
            for i in range_constexpr(3):
                fx.ptr_store(first[i], core.first.ptr + ((j * 3 + i) * HD + chan))
            set_flag(FIRST)
            _put_lengths(outs, j, SUM_O)
            early = read_pairs(looks[3], CPOL_SE, 1)
            size = _lengths(j, SUM_O)
            outs = [
                outs[t] * hw_rsq(size[t] * fx.Float32(1.0 / HD) + f32_norm_eps) * nw
                for t in range(TOK)
            ]
            _store_records(a, [k[t] * scale_k[t] for t in range(TOK)], errs, meta, head)
            _store_history(old, (q_in, k_in, v_in), meta, head)
            stamp(14, 8)

            poll(looks[3], tag, early, 1)
            gate = _sums(poll(g_at, tag, read_pairs(g_at, CPOL_SE)))
            stamp(15, 8)
            _store_rows(
                [(outs[t] * hw_sigmoid(gate[t])).to(fx.BFloat16) for t in range(TOK)],
                meta,
                head,
            )
            stamp(16, 8)
            rocdl.s_setprio(0)

        def _solve(j, v, scale_k, scale_q):
            """error_t = (v_t - k_t . state before t) * beta_t, output_t = q_t . state after t. kd and qd are the
            products with the state before the first token, g and gq what the updates of the tokens add."""
            g, gq = (
                [
                    [
                        lds_v4(core.g.ptr, ((j * 2 + kind) * MAXT + t) * MAXT + 4 * i)
                        for i in range(t // 4 + 1)
                    ]
                    for t in range(TOK)
                ]
                for kind in range(2)
            )
            x, y = (
                [
                    fx.ptr_load(core.sp.ptr + (((j * 2 + kind) * MAXT + t) * HD + chan))
                    for t in range(TOK)
                ]
                for kind in range(2)
            )
            beta = [lds_v4(core.beta.ptr, j * MAXT + 4 * i) for i in range(2)]
            errs = []
            for i in range_constexpr(TOK):
                errs.append((v[i] - x[i] * scale_k[i]) * beta[i // 4][i % 4])
                e = errs[i] * scale_k[i]
                x = [
                    hw_fma(e, g[t][i // 4][i % 4], x[t]) if t > i else x[t]
                    for t in range(TOK)
                ]
                y = [
                    hw_fma(e, gq[t][i // 4][i % 4], y[t]) if t >= i else y[t]
                    for t in range(TOK)
                ]
            return errs, [bf16_round(y[t] * scale_q[t]) for t in range(TOK)]

        def _store_rows(rows, meta, head):
            """Output rows of the tokens that the request has."""
            buf = ptr_buf_tensor(
                arg_out, fx.BFloat16, num_records_bytes=i32_m * (PROJ * 2)
            )
            place = [
                (fx.Int32(t) < meta[2]).select(
                    (meta[1] + t) * PROJ + head * HD + chan, fx.Int32(NOWHERE)
                )
                for t in range(TOK)
            ]
            for t in range_constexpr(TOK):
                buf_copy_store(buf, place[t], rows[t], fx.BFloat16)

        def _store_records(a, k, errs, meta, head):
            """Decay, k and error of every token but the first, for the replay when it is accepted."""
            base = fx.Int64(meta[5]) * fx.Int64(i32_stride_rec_row) + fx.Int64(
                head
            ) * fx.Int64(i32_stride_rec_head)
            size = ((i32_rec_toks - 1) * i32_stride_rec_tok + 3 * HD) * 4
            buf = bo.create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(arg_rec)) + base * 4, num_records_bytes=size
            )
            place = []
            for t in range_constexpr(1, TOK):
                slot = uniform(
                    rocdl.readlane(
                        T.i32, as_ir_value(meta[6]), as_ir_value(fx.Int32(t))
                    )
                )
                keep = (
                    (fx.Int32(t) < meta[2]) & (fx.Int32(t) <= i32_rec_toks) & (slot > 0)
                )
                place.append(
                    keep.select((t - 1) * i32_stride_rec_tok + chan, fx.Int32(NOWHERE))
                )
            for t in range_constexpr(1, TOK):
                for i, v in enumerate((a[t], k[t], errs[t])):
                    bo.buffer_store(
                        v,
                        buf,
                        place[t - 1],
                        cache_modifier=CPOL_NT,
                        soffset_bytes=i * HD * 4,
                    )

        @traced
        def run_all():
            stamp(0)
            if bid >= fx.Int32(STREAM + sh.tail):
                head, req = sh.task(bid - (STREAM + sh.tail), bid)
                if req < fx.Int32(seqs):
                    recurrence(uniform(head), uniform(req))
                else:
                    next_launch()
            else:
                tail = bid >= fx.Int32(STREAM)
                g = uniform(tail.select(bid - STREAM, bid))
                rounds = uniform(tail.select(fx.Int32(1), fx.Int32(4)))
                last = uniform(tail.select(fx.Int32(ROUND_TAIL), fx.Int32(ROUND_GATE)))
                in_proj_group(g, rounds, last)

        run_all()

    @flyc.jit
    def launch(
        arg_x: fx.Pointer,
        arg_w: fx.Pointer,
        i32_m: fx.Int32,
        i32_num_seqs: fx.Int32,
        arg_gen: fx.Pointer,
        arg_pairs: fx.Pointer,
        arg_health: fx.Pointer,
        arg_out: fx.Pointer,
        arg_cu: fx.Pointer,
        arg_w_fb: fx.Pointer,
        arg_a_log: fx.Pointer,
        arg_dt_bias: fx.Pointer,
        arg_conv_w: fx.Pointer,
        arg_conv_state: fx.Pointer,
        arg_rstate: fx.Pointer,
        arg_state_idx: fx.Pointer,
        arg_num_acc: fx.Pointer,
        arg_norm_w: fx.Pointer,
        arg_rec: fx.Pointer,
        arg_rec_rows: fx.Pointer,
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
            arg_w,
            i32_m,
            i32_num_seqs,
            arg_gen,
            arg_pairs,
            arg_health,
            arg_out,
            arg_cu,
            arg_w_fb,
            arg_a_log,
            arg_dt_bias,
            arg_conv_w,
            arg_conv_state,
            arg_rstate,
            arg_state_idx,
            arg_num_acc,
            arg_norm_w,
            arg_rec,
            arg_rec_rows,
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
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        ).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.compile_hints["llvm_options"] = {
        "unroll-threshold": 0,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 32,
    }
    return launch, name


_COMPILED: dict[tuple, tuple[object, dict]] = {}
_SCRATCH: dict[tuple, dict[str, torch.Tensor]] = {}


def scratch(device: torch.device, rows: int) -> dict[str, torch.Tensor]:
    """Exchange buffers and launch counters of one row bucket. Zeros carry the tag 0, the first launch is number 1.
    Every launch of the bucket writes every pair, so an old pair is always from the launch before."""
    key = (
        device.index if device.index is not None else torch.cuda.current_device(),
        rows,
    )
    if key not in _SCRATCH:
        sh = SHAPES[rows]
        i4 = dict(dtype=torch.int32, device=device)
        _SCRATCH[key] = dict(
            pairs=torch.zeros(ROUNDS * sh.parts * UNITS * rows * 16 * 2, **i4),
            gen=torch.zeros(BLOCKS * GEN_STRIDE, **i4),
            health=torch.zeros(16 + BLOCKS * 32, **i4),
        )
    return _SCRATCH[key]


def compiled(rows: int, stamps: bool = False, toks: int = MAXT):
    if (rows, stamps, toks) not in _COMPILED:
        launch, name = _build(replace(SHAPES[rows], toks=toks), stamps)
        bf, f4, i4 = (
            ptr_arg(torch.zeros(16, dtype=d), e)
            for d, e in (
                (torch.bfloat16, fx.BFloat16),
                (torch.float32, fx.Float32),
                (torch.int32, fx.Int32),
            )
        )
        c = flyc.compile(
            launch,
            bf,
            bf,
            8,
            1,
            i4,
            i4,
            i4,
            bf,
            i4,
            bf,
            f4,
            f4,
            f4,
            bf,
            f4,
            i4,
            i4,
            bf,
            f4,
            i4,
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
        st = kp._inspect_elf(c, name, THREADS)
        if st["occ"] < 1 or st["spills"] != 0:
            raise RuntimeError(f"{name}: {st}")
        _COMPILED[rows, stamps, toks] = c, st
    return _COMPILED[rows, stamps, toks]


def run_flow(
    *,
    x,
    w_in,
    w_fb,
    a_log,
    dt_bias,
    conv_w,
    conv_state,
    rstate,
    state_idx,
    cu_seqlens,
    num_acc,
    norm_w,
    out,
    num_seqs,
    num_slots,
    lower_bound,
    norm_eps,
    replay_records,
    replay_record_rows,
    rows,
    stamps=False,
    **_unused,
):
    sc = scratch(x.device, rows)
    # A request never has more tokens than slots (see _request).
    short = SHORT_REQUESTS and num_slots <= SHORT_TOKENS and not SHAPES[rows].joint
    c, _st = compiled(rows, stamps, SHORT_TOKENS if short else MAXT)
    bf, f4, i4 = fx.BFloat16, fx.Float32, fx.Int32
    c(
        ptr_arg(x, bf),
        ptr_arg(w_in, bf),
        x.shape[0],
        num_seqs,
        ptr_arg(sc["gen"], i4),
        ptr_arg(sc["pairs"], i4),
        ptr_arg(sc["health"], i4),
        ptr_arg(out, bf),
        ptr_arg(cu_seqlens, i4),
        ptr_arg(w_fb, bf),
        ptr_arg(a_log, f4),
        ptr_arg(dt_bias, f4),
        ptr_arg(conv_w, f4),
        ptr_arg(conv_state, bf),
        ptr_arg(rstate, f4),
        ptr_arg(state_idx, i4),
        ptr_arg(num_acc, i4),
        ptr_arg(norm_w, bf),
        ptr_arg(replay_records, f4),
        ptr_arg(replay_record_rows, i4),
        num_slots,
        min(rstate.shape[0], conv_state.shape[0]),
        replay_records.shape[0],
        replay_records.shape[2],
        state_idx.stride(0),
        rstate.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        replay_records.stride(0),
        replay_records.stride(1),
        replay_records.stride(2),
        float(lower_bound),
        float(norm_eps),
        fx.Stream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    return out
