# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent FlyDSL launch for a DSpark draft layer on gfx1250 (TP4 rank, BF16).

One launch keeps 256 workgroups resident, one per compute unit. 224 of them hold a
tile of the QKV weights and a tile of the o_proj weights, both requested in the
first cycles. The other 32 do the residual add and RMSNorm, then the attention.

No stage ends in a barrier over the grid. Each stage stores its result once into a
slot that holds the pattern "missing" (all ones), and the readers poll the data
itself. Slots exist twice and alternate with a generation counter in device memory.
A launch writes and reads one half and puts the pattern back into the other half,
which only the launch before it has used.
"""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import prefetch_kernel_code
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.tdm_prims import (
    tdm_group0,
    tdm_wait,
)
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T
from flydsl.expr.typing import Vector as Vec

from vllm.models.kimi_k3.amd.kda_mono.kda_persist_gfx1250 import (
    dpp_xshfl_f32,
    wave_sum_f32,
)
from vllm.models.kimi_k3.amd.ops.latent_moe_persist_gfx1250 import (
    CPOL_DEV,
    CPOL_NT,
    HEALTH_RECORD_WORDS,
    _f32_to_i32,
    _inspect_elf,
    _sent_pk_max_u16,
    bf16_pair_i32,
    bf16_round,
    bf_hi,
    bf_lo,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    lds_barrier,
    now_ticks,
    rsrc,
    sent_canon_bf16_i32,
    sent_canon_f32_i32,
    sent_mask_bf16_i32,
    tdm_group1_padded,
    traced,
    uniform,
    umin_all,
)

BLOCKS = 256
WAVES = 8
LANES = 32
THREADS = WAVES * LANES
LDS_CAP = 320 * 1024
WORK_SLOTS = (
    28  # workgroups per chiplet with weight tiles, the other 4 do norm and attention
)

HIDDEN = 7168
QKV_COLS = 2048  # 24 query heads, 4 key heads, 4 value heads of 64
QKV_PARTS = 7  # the QKV product is split along K into parts of 1,024
Q_SIZE = 1536
WINDOW = 2048
MAX_QUERY = 8
LOG2E = 1.0 / math.log(2.0)
WAIT_TICKS = 5 * 100_000_000  # 5 s at 100 MHz
GEN_STRIDE = 128  # bytes between the generation words of two workgroups

# Requests up to: query head groups per key head, key segments of the window.
ATTENTION_PLAN = {1: (2, 4), 2: (1, 4), 4: (1, 2), 8: (1, 1)}


_LOAD_POLICY = {0: "", CPOL_NT: " th:TH_LOAD_NT"}


def tdm_load(group0, group1, cache_policy=0):
    """Tensor load (global to LDS) that survives a queue stop.

    A context save can drop a tensor load that was already issued: no counter shows it,
    and the LDS slot keeps its old bytes. The wave sees the stop as a gap in the 64-bit
    shader clock around the load (2^18 cycles, about 0.1 ms) and issues the same load
    again, at most 4 times. Nobody reads the slot before the wait behind the load, so a
    repeat is harmless. The rest of a cut load runs as compares that write VCC, the v_nop
    behind the load takes them.
    """
    rocdl.sched_barrier(0)
    llvm.InlineAsmOp(
        res=_ir.Type.parse("!llvm.struct<(i64, i32)>"),
        operands_=[group0, group1],
        asm_string="""s_wait_tensorcnt 10
s_mov_b32 $1, 4
s_get_shader_cycles_u64 $0
.Ltdm_again${:uid}:
tensor_load_to_lds $2, $3"""
        + _LOAD_POLICY[int(cache_policy)]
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


@dataclass(frozen=True)
class DraftKey:
    max_reqs: int
    first_layer: bool
    timeline: bool = False


def scratch_layout(max_reqs: int) -> dict[str, tuple[int, int]]:
    """Byte offset and size of one half of every slot array. The second half follows the first."""
    rows = max_reqs * MAX_QUERY
    groups, segs = ATTENTION_PLAN[max_reqs]
    vectors = MAX_QUERY * 6 // groups
    parts = 4 * max_reqs * groups * segs
    sizes = {
        "xn": rows * HIDDEN * 2,
        "qkv": QKV_PARTS * rows * QKV_COLS * 4,
        "seg": parts * vectors * 64 * 4,
        "segml": parts * vectors * 2 * 4,
        "att": rows * Q_SIZE * 2,
    }
    out, off = {}, 0
    for name, size in sizes.items():
        size = (size + 4095) // 4096 * 4096
        out[name] = (off, size)
        off += 2 * size
    out["total"] = (off, 0)
    return out


def _any_missing(vectors, halves: bool):
    """True where a word (or a half word) still holds the pattern of an empty slot."""
    words = [
        v[i]
        for v in vectors
        for i in range(v.shape[0] if hasattr(v, "shape") else len(v))
    ]
    if halves:
        while len(words) > 1:
            words = [
                _sent_pk_max_u16(words[i], words[i + 1])
                if i + 1 < len(words)
                else words[i]
                for i in range(0, len(words), 2)
            ]
        return sent_mask_bf16_i32(words[0]) != fx.Int32(0)
    inverted = [fx.Int32(w) ^ fx.Int32(-1) for w in words]
    return fx.Int32(umin_all(inverted)) == fx.Int32(0)


@traced
def _settle(load, first: int, got, halves: bool, health, region: int):
    """Reload vectors `first`, `first + 1`, .. until none holds an empty word. Ends after 5 s, or when another workgroup has given up."""
    got = list(got)
    bad = _any_missing(got, halves)
    if bad:
        start = now_ticks()
        why = fx.Int32(0)
        turn = fx.Int32(0)
        r_h = rsrc(health)
        while bad & (why == 0):
            rocdl.s_sleep(1)
            got = [load(first + i) for i in range_constexpr(len(got))]
            bad = _any_missing(got, halves)
            turn = turn + 1
            if (turn & 63) == 0:
                failed = (
                    fx.Int32(
                        bo.buffer_load(
                            r_h, 0, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
                        )
                    )
                    != 0
                )
                late = (now_ticks() - start) > fx.Int64(WAIT_TICKS)
                why = failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
        if why == 1:
            record = Vec.from_elements(
                [fx.Int32(1), fx.Int32(region), fx.thread_idx.x, turn], fx.Int32
            )
            bo.buffer_store(
                record,
                r_h,
                (fx.block_idx.x + 1) * HEALTH_RECORD_WORDS,
                cache_modifier=CPOL_DEV,
            )
            rocdl.s_wait_storecnt(0)
            bo.buffer_store(fx.Int32(1), r_h, 0, cache_modifier=CPOL_DEV)
            rocdl.s_wait_storecnt(0)
    return got


def _receive(load, count: int, halves: bool, health, region: int, use):
    """Request `count` vectors at once and hand them to `use` in batches of 16 as soon as they are complete."""
    got = [load(i) for i in range(count)]
    for b in range(0, count, 16):
        part = _settle(load, b, got[b : b + 16], halves, health, region)
        for i in range(len(part)):
            use(b + i, part[i])


def _load_v4(r, dword, cpol=0):
    return Vec(bo.buffer_load(r, dword, vec_width=4, dtype=T.i32, cache_modifier=cpol))


def _load_v2(r, dword, cpol=0):
    return Vec(bo.buffer_load(r, dword, vec_width=2, dtype=T.i32, cache_modifier=cpol))


def _load_1(r, dword, cpol=0):
    return fx.Int32(
        bo.buffer_load(r, dword, vec_width=1, dtype=T.i32, cache_modifier=cpol)
    )


def _unpack(v, words: int):
    return [f(v[i]) for i in range(words) for f in (bf_lo, bf_hi)]


def _pack(vals):
    """BF16 pairs as words, never the pattern of an empty slot."""
    return Vec.from_elements(
        [
            sent_canon_bf16_i32(bf16_pair_i32(vals[i], vals[i + 1]))
            for i in range(0, len(vals), 2)
        ],
        fx.Int32,
    )


def _lds_v8(ptr, off):
    return Vec(fx.ptr_load(ptr + off, result_type=T.vec(8, fx.BFloat16.ir_type)))


def _lds_f4(ptr, off):
    return Vec(fx.ptr_load(ptr + off, result_type=T.vec(4, fx.Float32.ir_type)))


def _lds_v16(ptr, off):
    """One WMMA operand row: columns 0..7 and 16..23 counted from `off`."""
    return _lds_v8(ptr, off).shuffle(_lds_v8(ptr, off + 16), list(range(16)))


def _build(key: DraftKey):
    rows = key.max_reqs * MAX_QUERY
    m_tiles = max(1, rows // 16)
    groups, segs = ATTENTION_PLAN[key.max_reqs]
    heads = 6 // groups  # query heads per attention workgroup
    vectors = MAX_QUERY * heads
    q_tiles = (vectors + 15) // 16
    keys_wave = WINDOW // (segs * WAVES)
    key_tiles = keys_wave // 16
    v_row = WINDOW // segs + 8
    early_k = key_tiles <= 8  # keys and values fit into registers together
    chunk = 4 if early_k else 2
    lay = scratch_layout(key.max_reqs)
    with_h = not key.first_layer

    # Weight slots, one of each kind per wave: 16 output columns by a run along K.
    qkv_run, o_run = 512, 384
    qkv_row, o_row = qkv_run + 8, o_run + 3 * 8
    qkv_slot, o_slot = 16 * qkv_row, 16 * o_row
    early_o = rows <= 32  # both weight slots and x fit into LDS
    x_row = 512 + 8
    a_row = 384 + 8

    @fx.struct
    class WeightLds:
        qkv: fx.Array[fx.BFloat16, WAVES * qkv_slot, 16]
        o: fx.Array[fx.BFloat16, WAVES * o_slot if early_o else 8, 16]
        x: fx.Array[fx.BFloat16, 2 * rows * x_row, 16]

    @fx.struct
    class SumLds:
        pad: fx.Array[
            fx.BFloat16,
            WAVES * (qkv_slot + (o_slot if early_o else 0)) + (0 if early_o else 8),
            16,
        ]
        sums: fx.Array[fx.Float32, 2 * rows * 68, 16]

    @fx.struct
    class OutLds:
        a: fx.Array[fx.BFloat16, 4 * rows * a_row, 16]

    @fx.struct
    class OutSumLds:
        sums: fx.Array[fx.Float32, 4 * rows * 36, 16]

    @fx.struct
    class AttentionLds:
        ss: fx.Array[fx.Float32, 2 * WAVES, 16]
        q: fx.Array[fx.BFloat16, (vectors + 2 * MAX_QUERY) * 72, 16]
        v: fx.Array[fx.BFloat16, 64 * v_row + 256, 16]

    @fx.struct
    class MergeLds:
        part: fx.Array[fx.Float32, WAVES * q_tiles * 16 * 68, 16]
        ml: fx.Array[fx.Float32, WAVES * q_tiles * 16 * 2, 16]

    @fx.union
    class StageLds:
        w: WeightLds
        s: SumLds
        o: OutLds
        os: OutSumLds
        att: AttentionLds
        merge: MergeLds

    lds_bytes = StageLds.__dsl_size_of__()
    assert lds_bytes <= LDS_CAP, f"LDS {lds_bytes}"
    name = (
        f"k31_draft_attn_r{key.max_reqs}"
        + ("_first" if key.first_layer else "")
        + ("_tl" if key.timeline else "")
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        res_ptr: Int64,
        h_ptr: Int64,
        res_out_ptr: Int64,
        in_norm_ptr: Int64,
        w_qkv_ptr: Int64,
        q_norm_ptr: Int64,
        k_norm_ptr: Int64,
        cos_sin_ptr: Int64,
        pos_ptr: Int64,
        slot_ptr: Int64,
        kc_ptr: Int64,
        vc_ptr: Int64,
        table_ptr: Int64,
        seq_ptr: Int64,
        qsl_ptr: Int64,
        w_o_ptr: Int64,
        out_ptr: Int64,
        scratch_ptr: Int64,
        gen_ptr: Int64,
        health_ptr: Int64,
        tl_ptr: Int64,
        m_rt: Int32,
        num_seqs: Int32,
        table_stride: Int32,
        block_size: Int32,
        s_blk: Int32,
        s_slot: Int32,
        s_head: Int32,
        eps_bits: Int32,
    ):
        rocdl.disable_xdl_arb_stall()
        prefetch_kernel_code(WAVES)
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        wave = uniform(tid // LANES)
        lane = tid % LANES
        lane16 = lane % 16
        kh = lane // 16
        xcc = uniform(bid % 8)
        slot = uniform(bid // 8)
        eps = eps_bits.bitcast(fx.Float32)
        lds = fx.SharedAllocator(static=True).allocate(StageLds)
        mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        fa = fx.make_rmem_tensor(16, fx.BFloat16)
        fb = fx.make_rmem_tensor(16, fx.BFloat16)

        def stamp(point: int):
            if const_expr(key.timeline):
                if tid == 0:
                    t = now_ticks()
                    words = Vec.from_elements(
                        [fx.Int32(t), fx.Int32(fx.Uint64(t) >> 32)], fx.Int32
                    )
                    bo.buffer_store(
                        words,
                        rsrc(tl_ptr),
                        (bid * 32 + point) * 2,
                        cache_modifier=CPOL_DEV,
                    )

        def generation():
            r_gen = rsrc(gen_ptr + fx.Int64(uniform(bid)) * GEN_STRIDE)
            gen = _load_1(r_gen, 0, CPOL_DEV)
            rocdl.s_wait_loadcnt(0)
            lds_barrier()  # every wave has the word before it changes
            gen = uniform(gen)
            if tid == 0:
                bo.buffer_store(gen + 1, r_gen, 0, cache_modifier=CPOL_DEV)
            return uniform(gen & 1)

        def half(region: str, parity):
            off, size = lay[region]
            return rsrc(scratch_ptr + fx.Int64(off) + fx.Int64(parity) * size)

        empty4 = Vec.filled(4, -1, fx.Int32)

        # ---------------------------------------------------------------- workers
        def worker():
            w = lds.w.peek()
            tile = uniform(xcc * WORK_SLOTS + slot)
            head = uniform(tile % 32)
            part = uniform(tile // 32)
            wn, wk = uniform(wave % 4), uniform(wave // 4)
            on, ok = uniform(wave % 2), uniform(wave // 2)
            qkv_lds = uniform(fx.Int32(fx.ptrtoint(w.qkv.ptr)) + wave * (qkv_slot * 2))
            o_lds = (
                uniform(fx.Int32(fx.ptrtoint(w.o.ptr)) + wave * (o_slot * 2))
                if early_o
                else qkv_lds
            )

            def request_o():
                src = (
                    w_o_ptr
                    + (fx.Int64(tile * 32 + on * 16) * Q_SIZE + fx.Int64(ok * o_run))
                    * 2
                )
                tdm_load(
                    tdm_group0(o_lds, src),
                    tdm_group1_padded(
                        o_run, 16, 2, stride=Q_SIZE, pad_interval=128, pad_amount=8
                    ),
                    cache_policy=CPOL_NT,
                )

            src = (
                w_qkv_ptr
                + (
                    fx.Int64(head * 64 + wn * 16) * HIDDEN
                    + fx.Int64(part * 1024 + wk * qkv_run)
                )
                * 2
            )
            tdm_load(
                tdm_group0(qkv_lds, src),
                tdm_group1_padded(
                    qkv_run, 16, 2, stride=HIDDEN, pad_interval=qkv_run, pad_amount=8
                ),
                cache_policy=CPOL_NT,
            )
            if const_expr(early_o):
                request_o()
            stamp(0)
            parity = generation()
            r_live = rsrc(qsl_ptr)
            live = uniform(fx.min(_load_1(r_live, num_seqs), m_rt))

            # Partial QKV sums of this tile: 64 columns of every row.
            r_old, r_new = half("qkv", parity ^ 1), half("qkv", parity)
            for i in range_constexpr(max(1, rows // 16)):
                n = tid + i * THREADS
                if n < rows * 16:
                    at = (part * rows + n // 16) * QKV_COLS + head * 64 + (n % 16) * 4
                    bo.buffer_store(empty4, r_old, at, cache_modifier=CPOL_DEV)

            tdm_wait(1 if early_o else 0)
            stamp(1)
            b_qkv = [
                _lds_v16(
                    w.qkv.ptr, wave * qkv_slot + lane16 * qkv_row + ks * 32 + kh * 8
                )
                for ks in range_constexpr(qkv_run // 32)
            ]
            if const_expr(not early_o):
                rocdl.s_wait_dscnt(0)  # the QKV tile has left the slot
                request_o()

            r_xn = half("xn", parity)
            x_first = tid // 128

            def load_x(i):
                row = x_first + 2 * i
                row = (row < m_rt).select(row, fx.Int32(0))
                return _load_v4(
                    r_xn, row * (HIDDEN // 2) + part * 512 + (tid % 128) * 4, CPOL_DEV
                )

            def keep_x(i, v):
                row = x_first + 2 * i
                live_row = row < m_rt
                v = Vec.from_elements(
                    [live_row.select(v[e], fx.Int32(0)) for e in range(4)], fx.Int32
                )
                c8 = tid % 128
                fx.ptr_store(
                    v.bitcast(fx.BFloat16),
                    w.x.ptr + ((c8 // 64) * rows + row) * x_row + (c8 % 64) * 8,
                )

            _receive(load_x, rows // 2, True, health_ptr, 71, keep_x)
            stamp(2)
            lds_barrier()

            accs = [
                fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(m_tiles)
            ]
            for acc in accs:
                acc.store(Vec.filled(8, 0.0, fx.Float32))
            row16 = lane16 % rows if rows < 16 else lane16
            for ks in range_constexpr(qkv_run // 32):
                fb.store(b_qkv[ks])
                for mi in range_constexpr(m_tiles):
                    fa.store(
                        _lds_v16(
                            w.x.ptr,
                            (wk * rows + mi * 16 + row16) * x_row + ks * 32 + kh * 8,
                        )
                    )
                    fx.gemm(mma, accs[mi], fb, fa, accs[mi])
            lds_barrier()
            sums = lds.s.peek().sums.ptr
            for mi in range_constexpr(m_tiles):
                v = accs[mi].load()
                row = mi * 16 + lane16
                if row < rows:
                    at = (wk * rows + row) * 68 + wn * 16 + kh * 8
                    fx.ptr_store(
                        Vec.from_elements([v[e] for e in range(4)], fx.Float32),
                        sums + at,
                    )
                    fx.ptr_store(
                        Vec.from_elements([v[e + 4] for e in range(4)], fx.Float32),
                        sums + (at + 4),
                    )
            lds_barrier()
            for i in range_constexpr(max(1, rows // 16)):
                n = tid + i * THREADS
                row = n // 16
                if row < fx.min(m_rt, fx.Int32(rows)):
                    c4 = (n % 16) * 4
                    s0, s1 = (
                        _lds_f4(sums, row * 68 + c4),
                        _lds_f4(sums, (rows + row) * 68 + c4),
                    )
                    v = Vec.from_elements(
                        [sent_canon_f32_i32(s0[e] + s1[e]) for e in range(4)], fx.Int32
                    )
                    bo.buffer_store(
                        v,
                        r_new,
                        (part * rows + row) * QKV_COLS + head * 64 + c4,
                        cache_modifier=CPOL_DEV,
                    )
            stamp(3)

            # o_proj: 32 output columns by all 1,536 inputs.
            tdm_wait(0)
            o_src = w.o.ptr if early_o else w.qkv.ptr
            b_o = [
                _lds_v16(
                    o_src,
                    wave * o_slot + lane16 * o_row + ks * 32 + (ks // 4) * 8 + kh * 8,
                )
                if early_o
                else _lds_v16(
                    o_src,
                    wave * qkv_slot + lane16 * o_row + ks * 32 + (ks // 4) * 8 + kh * 8,
                )
                for ks in range_constexpr(o_run // 32)
            ]
            lds_barrier()  # the weight slots are free
            a_ptr = lds.o.peek().a.ptr
            r_att = half("att", parity)
            stamp(4)

            def place_a(i):
                n = tid + i * THREADS
                return n // 192, n % 192

            def load_a(i):
                row, c8 = place_a(i)
                live_row = row < live
                v = _load_v4(
                    r_att,
                    live_row.select(row, fx.Int32(0)) * (Q_SIZE // 2) + c8 * 4,
                    CPOL_DEV,
                )
                # A padded row counts as complete: without any query row nobody writes row 0.
                return Vec.from_elements(
                    [live_row.select(v[e], fx.Int32(0)) for e in range(4)], fx.Int32
                )

            def keep_a(i, v):
                row, c8 = place_a(i)
                fx.ptr_store(
                    v.bitcast(fx.BFloat16),
                    a_ptr + ((c8 // 48) * rows + row) * a_row + (c8 % 48) * 8,
                )

            _receive(load_a, rows * 192 // THREADS, True, health_ptr, 74, keep_a)
            stamp(5)
            lds_barrier()
            for acc in accs:
                acc.store(Vec.filled(8, 0.0, fx.Float32))
            for ks in range_constexpr(o_run // 32):
                fb.store(b_o[ks])
                for mi in range_constexpr(m_tiles):
                    fa.store(
                        _lds_v16(
                            a_ptr,
                            (ok * rows + mi * 16 + row16) * a_row + ks * 32 + kh * 8,
                        )
                    )
                    fx.gemm(mma, accs[mi], fb, fa, accs[mi])
            lds_barrier()
            sums = lds.os.peek().sums.ptr
            for mi in range_constexpr(m_tiles):
                v = accs[mi].load()
                row = mi * 16 + lane16
                if row < rows:
                    at = (ok * rows + row) * 36 + on * 16 + kh * 8
                    fx.ptr_store(
                        Vec.from_elements([v[e] for e in range(4)], fx.Float32),
                        sums + at,
                    )
                    fx.ptr_store(
                        Vec.from_elements([v[e + 4] for e in range(4)], fx.Float32),
                        sums + (at + 4),
                    )
            lds_barrier()
            row = tid // 4
            if row < fx.min(m_rt, fx.Int32(rows)):
                c8 = (tid % 4) * 8
                s = [fx.Float32(0.0)] * 8
                for q in range_constexpr(4):
                    lo, hi = (
                        _lds_f4(sums, (q * rows + row) * 36 + c8),
                        _lds_f4(sums, (q * rows + row) * 36 + c8 + 4),
                    )
                    s = [s[e] + (lo[e] if e < 4 else hi[e - 4]) for e in range(8)]
                words = Vec.from_elements(
                    [bf16_pair_i32(s[2 * e], s[2 * e + 1]) for e in range(4)], fx.Int32
                )
                bo.buffer_store(
                    words, rsrc(out_ptr), row * (HIDDEN // 2) + tile * 16 + c8 // 2
                )
            stamp(6)

        # ------------------------------------------------------ norm and attention
        def attention():
            a = lds.att.peek()
            sid = uniform((slot - WORK_SLOTS) * 8 + xcc)
            seg = uniform((slot - WORK_SLOTS) % segs)
            group = uniform(xcc + 8 * ((slot - WORK_SLOTS) // segs))
            kv = uniform(group % 4)
            req = uniform(group // 4 // groups)
            qgroup = uniform(group // 4 % groups)
            my_rows = [sid + 32 * i for i in range(2 if rows == 64 else 1)]
            li = lane % 8

            # Request metadata first: the addresses of the keys depend on it.
            alive = req < num_seqs
            req_c = alive.select(req, fx.Int32(0))
            loc = _load_v2(rsrc(qsl_ptr), req_c)
            seq_len = _load_1(rsrc(seq_ptr), req_c)
            last = tid < 128
            cols = [tid * 4 + j * 1024 for j in range(3)] + [
                last.select(tid * 4 + 3072, tid * 4)
            ]
            on_row = [r < m_rt for r in my_rows]
            r_res, r_h, r_nw = rsrc(res_ptr), rsrc(h_ptr), rsrc(in_norm_ptr)
            src = [
                on_row[i].select(my_rows[i], fx.Int32(0)) for i in range(len(my_rows))
            ]
            res_v = [
                [_load_v4(r_res, r * (HIDDEN // 2) + c) for c in cols] for r in src
            ]
            h_v = (
                [[_load_v4(r_h, r * (HIDDEN // 2) + c) for c in cols] for r in src]
                if with_h
                else None
            )
            nw_v = [_load_v4(r_nw, c) for c in cols]
            r_qn, r_kn = rsrc(q_norm_ptr), rsrc(k_norm_ptr)
            wq = _unpack(_load_v2(r_qn, li * 2), 2) + _unpack(
                _load_v2(r_qn, li * 2 + 16), 2
            )
            wk = _unpack(_load_v2(r_kn, li * 2), 2) + _unpack(
                _load_v2(r_kn, li * 2 + 16), 2
            )
            stamp(0)
            parity = generation()

            row0 = uniform(loc[0])
            q_len = uniform(alive.select(loc[1] - loc[0], fx.Int32(0)))
            busy = q_len > 0
            context = uniform(busy.select(seq_len - q_len, fx.Int32(0)))

            # The window ends in front of the query rows. Slot j of it is position context - 2048 + j.
            first_key = context - WINDOW
            ws = uniform(seg * WAVES + wave)
            r_tab = rsrc(table_ptr + fx.Int64(req_c) * fx.Int64(table_stride) * 4)
            place = []
            for t in range_constexpr(key_tiles):
                j = ws * keys_wave + t * 16 + lane16
                pos = fx.max(first_key + j, fx.Int32(0))
                blk = fx.Int32(fx.Uint32(pos) // fx.Uint32(block_size))
                place.append(
                    (
                        _load_1(r_tab, blk),
                        pos - blk * block_size,
                        (first_key + j >= 0) & (j > 0),
                    )
                )
            bf_ptr = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
            v8 = T.vec(8, fx.BFloat16.ir_type)

            def window_tile(cache, t):
                """Dimensions c + kh * 8 + 0..7 of key lane16 of a tile, for c = 0, 16, 32, 48."""
                blk = busy.select(
                    fx.max(place[t][0], fx.Int32(0)), fx.Int32(0)
                )  # slot 0 may name a freed block
                at = fx.Int64(blk) * fx.Int64(s_blk) + fx.Int64(
                    place[t][1] * s_slot + kv * s_head + kh * 8
                )
                p = fx.inttoptr(bf_ptr, cache + at * 2)
                return [
                    Vec(fx.ptr_load(p + c, result_type=v8)) for c in (0, 16, 32, 48)
                ]

            v_raw = [window_tile(vc_ptr, t) for t in range(min(8, key_tiles))]
            k_raw = (
                [window_tile(kc_ptr, t) for t in range(key_tiles)] if early_k else []
            )

            # Residual add and RMSNorm.
            xf, total = [], []
            for i in range_constexpr(len(my_rows)):
                vals, ss = [], fx.Float32(0.0)
                for j in range_constexpr(4):
                    v = _unpack(res_v[i][j], 4)
                    if const_expr(with_h):
                        hv = _unpack(h_v[i][j], 4)
                        v = [hv[e] + v[e] for e in range(8)]
                    for e in range_constexpr(8):
                        sq = v[e] * v[e]
                        ss = ss + (last.select(sq, fx.Float32(0.0)) if j == 3 else sq)
                    vals.append(v)
                xf.append(vals)
                total.append(wave_sum_f32(ss))
                if lane == 0:
                    fx.ptr_store(total[i], a.ss.ptr + (i * WAVES + wave))
            lds_barrier()
            r_xn, r_xn_old = half("xn", parity), half("xn", parity ^ 1)
            for i in range_constexpr(len(my_rows)):
                ss = fx.ptr_load(a.ss.ptr + (i * WAVES + li))
                for d in (4, 2, 1):
                    ss = ss + dpp_xshfl_f32(ss, d)
                rstd = hw_rsq(ss * fx.Float32(1.0 / HIDDEN) + eps)
                for j in range_constexpr(4):
                    nw = _unpack(nw_v[j], 4)
                    v = xf[i][j]
                    if const_expr(with_h):
                        y = [(v[e] * nw[e]) * rstd for e in range(8)]
                    else:
                        y = [(v[e] * rstd) * nw[e] for e in range(8)]
                    if on_row[i] & (last if j == 3 else tid >= 0):
                        at = my_rows[i] * (HIDDEN // 2) + cols[j]
                        bo.buffer_store(_pack(y), r_xn, at, cache_modifier=CPOL_DEV)
                        if const_expr(with_h):
                            words = [
                                bf16_pair_i32(v[2 * e], v[2 * e + 1]) for e in range(4)
                            ]
                            bo.buffer_store(
                                Vec.from_elements(words, fx.Int32),
                                rsrc(res_out_ptr),
                                at,
                            )
            stamp(1)

            # Values are needed as [dimension][key], they turn on the way into LDS.
            if const_expr(not early_k):
                v_raw += [window_tile(vc_ptr, t) for t in range(8, key_tiles)]
            for t in range_constexpr(key_tiles):
                k_at = wave * keys_wave + t * 16 + lane16
                for c in range_constexpr(4):
                    words = v_raw[t][c].bitcast(fx.Int32)
                    words = Vec.from_elements(
                        [place[t][2].select(words[e], fx.Int32(0)) for e in range(4)],
                        fx.Int32,
                    )
                    el = words.bitcast(fx.BFloat16)
                    for e in range_constexpr(8):
                        fx.ptr_store(
                            el[e], a.v.ptr + value_at(c * 16 + kh * 8 + e, k_at)
                        )
                if const_expr(not early_k and t < key_tiles - 4):
                    k_raw.append(
                        window_tile(kc_ptr, t)
                    )  # into the registers the values have left
            stamp(2)

            # Empty the slots of the last launch: a row of xn, a share of the attention output, the own segment sums.
            for i in range_constexpr(len(my_rows)):
                for j in range_constexpr(4):
                    if (my_rows[i] < rows) & (last if j == 3 else tid >= 0):
                        bo.buffer_store(
                            empty4,
                            r_xn_old,
                            my_rows[i] * (HIDDEN // 2) + cols[j],
                            cache_modifier=CPOL_DEV,
                        )
            share = rows * 192 // 32
            for i in range_constexpr((share + THREADS - 1) // THREADS):
                n = tid + i * THREADS
                if n < share:
                    bo.buffer_store(
                        empty4,
                        half("att", parity ^ 1),
                        (sid * share + n) * 4,
                        cache_modifier=CPOL_DEV,
                    )
            seg_at, ml_at = (
                uniform((group * segs + seg) * vectors * 64),
                uniform((group * segs + seg) * vectors * 2),
            )
            if const_expr(segs > 1):
                for i in range_constexpr((vectors * 16 + THREADS - 1) // THREADS):
                    n = tid + i * THREADS
                    if n < vectors * 16:
                        bo.buffer_store(
                            empty4,
                            half("seg", parity ^ 1),
                            seg_at + n * 4,
                            cache_modifier=CPOL_DEV,
                        )
                if tid < vectors // 2:
                    bo.buffer_store(
                        empty4,
                        half("segml", parity ^ 1),
                        ml_at + tid * 4,
                        cache_modifier=CPOL_DEV,
                    )

            if busy:
                queries(a, parity, seg, kv, qgroup, row0, q_len, wq, wk)
                scores_and_values(
                    a, ws, first_key, k_raw, lambda t: window_tile(kc_ptr, t)
                )
                combine(parity, seg, kv, qgroup, group, row0, q_len, seg_at, ml_at)
            stamp(7)

        def value_at(dim, key_at):
            return dim * v_row + (dim // 8) * 32 + key_at

        def queries(a, parity, seg, kv, qgroup, row0, q_len, wq, wk):
            """Sum the partial QKV products, normalize and rotate Q and K, keep them in LDS, write K and V into the cache."""
            li = lane % 8
            row8 = (wave % 2) * 4 + lane // 8
            need = row8 < q_len
            row_g = row0 + need.select(row8, fx.Int32(0))
            position = _load_1(rsrc(pos_ptr), row_g * 2)
            new_slot = _load_1(rsrc(slot_ptr), row_g * 2)
            r_cs = rsrc(cos_sin_ptr)
            cos_v = _unpack(_load_v2(r_cs, position * 32 + li * 2), 2)
            sin_v = _unpack(_load_v2(r_cs, position * 32 + 16 + li * 2), 2)
            r_part = half("qkv", parity)
            batches = 2 * (
                heads + 2
            )  # 4 rows of one 64 column block each: query heads, then K, then V

            def column_block(batch):
                c = uniform(batch // 2)
                base = (c < heads).select(
                    kv * 6 + qgroup * heads + c, (c == heads).select(24 + kv, 28 + kv)
                )
                return c, uniform(base * 64)

            @traced
            def load_part(i):
                b, k = i // (2 * QKV_PARTS), i % (2 * QKV_PARTS)
                batch = wave + 8 * b
                part4 = Vec.filled(4, 0, fx.Int32)
                if batch < batches:
                    _, col = column_block(batch)
                    at = (
                        ((k // 2) * rows + row_g) * QKV_COLS
                        + col
                        + (k % 2) * 32
                        + li * 4
                    )
                    part4 = _load_v4(r_part, at, CPOL_DEV)
                return part4

            blocks = (batches + 7) // 8
            parts = [load_part(i) for i in range(2 * QKV_PARTS * blocks)]
            writes_cache = (qgroup == 0) & (seg == 0)
            for b in range_constexpr(blocks):
                first = 2 * QKV_PARTS * b
                got = _settle(
                    load_part,
                    first,
                    parts[first : first + 2 * QKV_PARTS],
                    False,
                    health_ptr,
                    72,
                )
                if const_expr(b == 0):
                    stamp(3)
                batch = uniform(wave + 8 * b)
                if batch < batches:
                    c, _ = column_block(batch)
                    v = [fx.Float32(0.0)] * 8
                    for p in range_constexpr(QKV_PARTS):
                        for h2 in range_constexpr(2):
                            g = got[2 * p + h2]
                            for e in range_constexpr(4):
                                v[h2 * 4 + e] = v[h2 * 4 + e] + fx.Int32(g[e]).bitcast(
                                    fx.Float32
                                )
                    v = [bf16_round(x) for x in v]
                    is_v = c == heads + 1
                    is_q = c < heads
                    ss = fx.Float32(0.0)
                    for e in range_constexpr(8):
                        ss = ss + v[e] * v[e]
                    for d in (4, 2, 1):
                        ss = ss + dpp_xshfl_f32(ss, d)
                    rs = hw_rsq(ss * fx.Float32(1.0 / 64.0) + eps)
                    n = [
                        bf16_round((v[e] * rs) * is_q.select(wq[e], wk[e]))
                        for e in range(8)
                    ]
                    lo = [n[e] * cos_v[e] - n[e + 4] * sin_v[e] for e in range(4)]
                    hi = [n[e + 4] * cos_v[e] + n[e] * sin_v[e] for e in range(4)]
                    y = [is_v.select(v[e], (lo + hi)[e]) for e in range(8)]
                    w_lo = Vec.from_elements(
                        [bf16_pair_i32(y[0], y[1]), bf16_pair_i32(y[2], y[3])], fx.Int32
                    )
                    w_hi = Vec.from_elements(
                        [bf16_pair_i32(y[4], y[5]), bf16_pair_i32(y[6], y[7])], fx.Int32
                    )
                    at = (c * 8 + row8) * 72 + li * 4
                    fx.ptr_store(w_lo.bitcast(fx.BFloat16), a.q.ptr + at)
                    fx.ptr_store(w_hi.bitcast(fx.BFloat16), a.q.ptr + (at + 32))
                    if writes_cache & (~is_q) & need & (new_slot >= 0):
                        blk = fx.Int32(fx.Uint32(new_slot) // fx.Uint32(block_size))
                        off = new_slot - blk * block_size
                        dst = fx.Int64(blk) * fx.Int64(s_blk) + fx.Int64(
                            off * s_slot + kv * s_head + li * 4
                        )
                        p8 = fx.PointerType.get(
                            fx.BFloat16.ir_type, fx.AddressSpace.Global, 8
                        )
                        ptr = fx.inttoptr(p8, is_v.select(vc_ptr, kc_ptr) + dst * 2)
                        fx.ptr_store(w_lo.bitcast(fx.BFloat16), ptr)
                        fx.ptr_store(w_hi.bitcast(fx.BFloat16), ptr + 32)
            lds_barrier()

        def scores_and_values(a, ws, first_key, k_raw, load_keys):
            """Every wave attends to its own keys, a few tiles of 16 at a time with a running maximum."""
            own_new = (
                ws == segs * WAVES - 1
            )  # this wave also takes the keys of the query rows themselves
            q_pos = lane16 % 8
            first_visible = fx.max(q_pos + 1, 0 - first_key)
            minus_inf, zero = fx.Float32(float("-inf")), fx.Float32(0.0)
            acc = fx.make_rmem_tensor(8, fx.Float32)
            vacc = [
                [fx.make_rmem_tensor(8, fx.Float32) for _ in range(4)]
                for _ in range(q_tiles)
            ]
            zero8 = Vec.filled(8, 0.0, fx.Float32)
            for per_tile in vacc:
                for t_acc in per_tile:
                    t_acc.store(zero8)
            best = [minus_inf] * q_tiles
            mass = [zero] * q_tiles
            chunks = key_tiles // chunk
            for ch in range_constexpr(chunks):
                tiles = list(range(ch * chunk, ch * chunk + chunk)) + (
                    [key_tiles] if ch == chunks - 1 else []
                )
                keys = {
                    t: [
                        k_raw[t][2 * ks].shuffle(k_raw[t][2 * ks + 1], list(range(16)))
                        for ks in range(2)
                    ]
                    for t in tiles[:chunk]
                }
                if const_expr(ch == chunks - 1):
                    keys[key_tiles] = [
                        _lds_v16(a.q.ptr, (vectors + lane16) * 72 + ks * 32 + kh * 8)
                        for ks in range(2)
                    ]
                weights = []
                for qt in range_constexpr(q_tiles):
                    qa = [
                        _lds_v16(a.q.ptr, (qt * 16 + lane16) * 72 + ks * 32 + kh * 8)
                        for ks in range(2)
                    ]
                    s_all, top = [], minus_inf
                    for t in tiles:
                        acc.store(zero8)
                        for ks in range_constexpr(2):
                            fa.store(qa[ks])
                            fb.store(keys[t][ks])
                            fx.gemm(mma, acc, fb, fa, acc)
                        s = acc.load()
                        for e in range_constexpr(8):
                            if const_expr(t == key_tiles):
                                seen = own_new & (kh * 8 + e <= q_pos)
                            else:
                                seen = (
                                    ws * keys_wave + t * 16 + kh * 8 + e
                                    >= first_visible
                                )
                            s_all.append(
                                seen.select(s[e] * fx.Float32(0.125), minus_inf)
                            )
                            top = fx.maxnumf(top, s_all[-1])
                    top = fx.maxnumf(
                        best[qt], fx.maxnumf(top, top.shuffle_xor(16, LANES))
                    )
                    shift = (top > minus_inf).select(top, zero)
                    if const_expr(ch > 0):
                        f = hw_exp2((best[qt] - shift) * fx.Float32(LOG2E))
                        mass[qt] = mass[qt] * f
                        for t_acc in vacc[qt]:
                            old = t_acc.load()
                            t_acc.store(
                                Vec.from_elements(
                                    [old[e] * f for e in range(8)], fx.Float32
                                )
                            )
                    best[qt] = top
                    p = [hw_exp2((s - shift) * fx.Float32(LOG2E)) for s in s_all]
                    for x in p:
                        mass[qt] = mass[qt] + x
                    p = p + [zero] * (len(p) % 16)
                    weights.append(
                        [
                            Vec.from_elements(p[i : i + 16], fx.Float32).to(fx.BFloat16)
                            for i in range(0, len(p), 16)
                        ]
                    )
                for t2 in range_constexpr(len(weights[0])):
                    for dt in range_constexpr(4):
                        if const_expr(t2 < chunk // 2):
                            at = value_at(
                                dt * 16 + lane16,
                                wave * keys_wave
                                + (ch * (chunk // 2) + t2) * 32
                                + kh * 8,
                            )
                            fb.store(_lds_v16(a.v.ptr, at))
                        else:
                            el = [
                                fx.ptr_load(
                                    a.q.ptr
                                    + ((vectors + 8 + i) * 72 + dt * 16 + lane16)
                                )
                                for i in range(8)
                            ]
                            words = Vec.from_elements(el, fx.BFloat16).bitcast(fx.Int32)
                            words = [
                                (kh == 0).select(words[e], fx.Int32(0))
                                for e in range(4)
                            ] + [fx.Int32(0)] * 4
                            fb.store(
                                Vec.from_elements(words, fx.Int32).bitcast(fx.BFloat16)
                            )
                        for qt in range_constexpr(q_tiles):
                            fa.store(weights[qt][t2])
                            fx.gemm(mma, vacc[qt][dt], fb, fa, vacc[qt][dt])
                if const_expr(len(k_raw) < key_tiles):
                    k_raw = k_raw + [load_keys(len(k_raw) + i) for i in range(chunk)]
            lds_barrier()  # keys, values and queries are read, the partial results go over them
            m = lds.merge.peek()
            for qt in range_constexpr(q_tiles):
                at = wave * (q_tiles * 16) + qt * 16 + lane16
                for dt in range_constexpr(4):
                    v = vacc[qt][dt].load()
                    c = at * 68 + dt * 16 + kh * 8
                    fx.ptr_store(
                        Vec.from_elements([v[e] for e in range(4)], fx.Float32),
                        m.part.ptr + c,
                    )
                    fx.ptr_store(
                        Vec.from_elements([v[e + 4] for e in range(4)], fx.Float32),
                        m.part.ptr + (c + 4),
                    )
                whole = mass[qt] + mass[qt].shuffle_xor(16, LANES)
                if kh == 0:
                    fx.ptr_store(
                        Vec.from_elements([best[qt], whole], fx.Float32),
                        m.ml.ptr + at * 2,
                    )
            lds_barrier()
            stamp(4)

        def combine(parity, seg, kv, qgroup, group, row0, q_len, seg_at, ml_at):
            """Join the partial results of the waves, then of the segments, divide by the mass and publish."""
            m = lds.merge.peek()
            r_att = half("att", parity)

            def merge(tops, masses, sums):
                best = tops[0]
                for x in tops[1:]:
                    best = fx.maxnumf(best, x)
                shift = (best > fx.Float32(float("-inf"))).select(best, fx.Float32(0.0))
                mass, out = fx.Float32(0.0), [fx.Float32(0.0)] * 4
                for i in range_constexpr(len(tops)):
                    f = hw_exp2((tops[i] - shift) * fx.Float32(LOG2E))
                    mass = mass + masses[i] * f
                    out = [out[e] + sums[i][e] * f for e in range(4)]
                return best, mass, out

            def publish(rq, d4, mass, sums):
                row = rq % 8
                if row < q_len:
                    inv = hw_rcp(mass)
                    y = [(mass > 0.0).select(x * inv, fx.Float32(0.0)) for x in sums]
                    head = kv * 6 + qgroup * heads + rq // 8
                    at = (row0 + row) * (Q_SIZE // 2) + head * 32 + d4 * 2
                    bo.buffer_store(_pack(y), r_att, at, cache_modifier=CPOL_DEV)

            for i in range_constexpr((vectors * 16 + THREADS - 1) // THREADS):
                n = tid + i * THREADS
                if n < vectors * 16:
                    rq, d4 = n // 16, n % 16
                    tops, masses, sums = [], [], []
                    for wv in range_constexpr(WAVES):
                        at = wv * (q_tiles * 16) + rq
                        ml = Vec(
                            fx.ptr_load(
                                m.ml.ptr + at * 2,
                                result_type=T.vec(2, fx.Float32.ir_type),
                            )
                        )
                        tops.append(ml[0])
                        masses.append(ml[1])
                        sums.append(_lds_f4(m.part.ptr, at * 68 + d4 * 4))
                    best, mass, out = merge(tops, masses, sums)
                    if const_expr(segs == 1):
                        publish(rq, d4, mass, out)
                    else:
                        v = Vec.from_elements(
                            [sent_canon_f32_i32(x) for x in out], fx.Int32
                        )
                        bo.buffer_store(
                            v,
                            half("seg", parity),
                            seg_at + n * 4,
                            cache_modifier=CPOL_DEV,
                        )
                        if d4 == 0:
                            top_mass = Vec.from_elements(
                                [sent_canon_f32_i32(best), sent_canon_f32_i32(mass)],
                                fx.Int32,
                            )
                            bo.buffer_store(
                                top_mass,
                                half("segml", parity),
                                ml_at + rq * 2,
                                cache_modifier=CPOL_DEV,
                            )
            stamp(5)
            if const_expr(segs > 1):
                # Every segment finishes its share of the rows from the sums of all segments.
                mine = vectors // segs
                r_seg, r_ml = half("seg", parity), half("segml", parity)

                def finish(rq, d4):
                    def load_sum(k):
                        if const_expr(k < segs):
                            return _load_v4(
                                r_seg,
                                ((group * segs + k) * vectors + rq) * 64 + d4 * 4,
                                CPOL_DEV,
                            )
                        return _load_v2(
                            r_ml,
                            ((group * segs + k - segs) * vectors + rq) * 2,
                            CPOL_DEV,
                        )

                    words = _settle(
                        load_sum,
                        0,
                        [load_sum(k) for k in range(2 * segs)],
                        False,
                        health_ptr,
                        73,
                    )
                    f = [
                        [fx.Int32(w[e]).bitcast(fx.Float32) for e in range(w.shape[0])]
                        for w in words
                    ]
                    _, whole, summed = merge(
                        [f[segs + k][0] for k in range(segs)],
                        [f[segs + k][1] for k in range(segs)],
                        f[:segs],
                    )
                    publish(rq, d4, whole, summed)

                for i in range_constexpr((mine * 16 + THREADS - 1) // THREADS):
                    n = tid + i * THREADS
                    if n < mine * 16:
                        finish(seg * mine + n // 16, n % 16)
            stamp(6)

        if slot < WORK_SLOTS:
            worker()
        else:
            attention()

    @flyc.jit
    def launch(
        res_ptr: Int64,
        h_ptr: Int64,
        res_out_ptr: Int64,
        in_norm_ptr: Int64,
        w_qkv_ptr: Int64,
        q_norm_ptr: Int64,
        k_norm_ptr: Int64,
        cos_sin_ptr: Int64,
        pos_ptr: Int64,
        slot_ptr: Int64,
        kc_ptr: Int64,
        vc_ptr: Int64,
        table_ptr: Int64,
        seq_ptr: Int64,
        qsl_ptr: Int64,
        w_o_ptr: Int64,
        out_ptr: Int64,
        scratch_ptr: Int64,
        gen_ptr: Int64,
        health_ptr: Int64,
        tl_ptr: Int64,
        m_rt: Int32,
        num_seqs: Int32,
        table_stride: Int32,
        block_size: Int32,
        s_blk: Int32,
        s_slot: Int32,
        s_head: Int32,
        eps_bits: Int32,
        stream: fx.Stream,
    ):
        kernel(
            res_ptr,
            h_ptr,
            res_out_ptr,
            in_norm_ptr,
            w_qkv_ptr,
            q_norm_ptr,
            k_norm_ptr,
            cos_sin_ptr,
            pos_ptr,
            slot_ptr,
            kc_ptr,
            vc_ptr,
            table_ptr,
            seq_ptr,
            qsl_ptr,
            w_o_ptr,
            out_ptr,
            scratch_ptr,
            gen_ptr,
            health_ptr,
            tl_ptr,
            m_rt,
            num_seqs,
            table_stride,
            block_size,
            s_blk,
            s_slot,
            s_head,
            eps_bits,
        ).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2  # up to 1,024 vector registers per wave
    compiled = flyc.compile(
        launch,
        *([0] * 21),
        rows,
        1,
        1,
        16,
        1,
        1,
        1,
        0,
        fx.Stream(None),
        compile_only=True,
    )
    stats = _inspect_elf(compiled, name, THREADS)
    if stats["occ"] < 1 or stats["spills"] != 0 or stats["lds"] > LDS_CAP:
        raise RuntimeError(
            f"{name}: a workgroup per compute unit needs no spills and at most {LDS_CAP} B of LDS, got {stats}"
        )
    return compiled, stats


class DraftPersist:
    """Slots, generation words and compiled kernels of one GPU."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.kernels: dict[DraftKey, tuple] = {}
        self.scratch: dict[int, torch.Tensor] = {}
        self.gen: dict[int, torch.Tensor] = {}
        self.health = torch.zeros(
            (BLOCKS + 1) * HEALTH_RECORD_WORDS, dtype=torch.int32, device=device
        )
        self.timeline: torch.Tensor | None = None

    def prewarm(self) -> None:
        """Compile every bucket and fill its slots. A graph capture must find them ready."""
        for max_reqs in ATTENTION_PLAN:
            for first_layer in (False, True):
                self.prepare(DraftKey(max_reqs, first_layer))

    def prepare(self, key: DraftKey):
        if key in self.kernels and key.max_reqs in self.scratch:
            return self.kernels[key]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the draft kernel must be prewarmed before a graph capture"
            )
        self.kernels[key] = _build(key)
        if key.max_reqs not in self.scratch:
            size = scratch_layout(key.max_reqs)["total"][0]
            self.scratch[key.max_reqs] = torch.full(
                (size,), 0xFF, dtype=torch.uint8, device=self.device
            )
            self.gen[key.max_reqs] = torch.zeros(
                BLOCKS * GEN_STRIDE // 4, dtype=torch.int32, device=self.device
            )
        return self.kernels[key]

    @staticmethod
    def bucket(num_seqs: int, rows: int, max_query_len: int) -> int | None:
        """Smallest request bucket for a batch, None if the kernel does not serve it."""
        if max_query_len > MAX_QUERY:
            return None
        return next(
            (r for r in ATTENTION_PLAN if r >= num_seqs and r * MAX_QUERY >= rows), None
        )

    def check(self) -> None:
        torch.cuda.synchronize(self.device)
        if int(self.health[0]):
            rec = self.health.view(-1, HEALTH_RECORD_WORDS)[1:].cpu()
            raise RuntimeError(
                f"draft kernel: a wait ran out of time, (stage, lane, turns) {rec[rec[:, 0] != 0][:4].tolist()}"
            )

    def attention_half(
        self,
        w: dict[str, torch.Tensor],
        cos_sin: torch.Tensor,
        res: torch.Tensor,
        h: torch.Tensor | None,
        res_out: torch.Tensor | None,
        positions: torch.Tensor,
        slots: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start: torch.Tensor,
        num_seqs: int,
        max_query_len: int,
        out: torch.Tensor,
        eps: float,
        timeline: bool = False,
    ) -> torch.Tensor:
        """Residual add, input norm, QKV, attention over the last 2,048 keys and o_proj of one layer."""
        rows = res.shape[0]
        max_reqs = self.bucket(num_seqs, rows, max_query_len)
        if max_reqs is None:
            raise ValueError(
                f"the draft kernel serves 8 requests of 8 rows, got {num_seqs} of up to {max_query_len}"
            )
        key = DraftKey(max_reqs, h is None, timeline)
        compiled, _ = self.prepare(key)
        if timeline and self.timeline is None:
            self.timeline = torch.zeros(
                BLOCKS * 32, dtype=torch.int64, device=self.device
            )
        address = lambda t: 0 if t is None else t.data_ptr()
        compiled(
            res.data_ptr(),
            address(h),
            address(res_out),
            w["input_norm"].data_ptr(),
            w["qkv"].data_ptr(),
            w["q_norm"].data_ptr(),
            w["k_norm"].data_ptr(),
            cos_sin.data_ptr(),
            positions.data_ptr(),
            slots.data_ptr(),
            key_cache.data_ptr(),
            value_cache.data_ptr(),
            table.data_ptr(),
            seq_lens.data_ptr(),
            query_start.data_ptr(),
            w["o_proj"].data_ptr(),
            out.data_ptr(),
            self.scratch[max_reqs].data_ptr(),
            self.gen[max_reqs].data_ptr(),
            self.health.data_ptr(),
            address(self.timeline if timeline else None),
            rows,
            num_seqs,
            table.stride(0),
            key_cache.shape[1],
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            _f32_to_i32(eps),
            fx.Stream(torch.cuda.current_stream(self.device).cuda_stream),
        )
        return out
