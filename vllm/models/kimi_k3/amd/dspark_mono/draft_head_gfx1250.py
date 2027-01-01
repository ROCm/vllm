# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LM head and Markov sampling of the DSpark draft in one persistent FlyDSL launch on gfx1250 (TP4, BF16).

From the normed output rows of the draft to the draft tokens and the draft logits of all
four GPUs. The four GPUs share the vocabulary, and nothing is gathered:

- 256 workgroups stay resident, one per compute unit. Each owns 160 of the 40,960
  vocabulary columns of its GPU: first the LM head tile streams through LDS, behind it
  comes the tile of the Markov matrix w2, which stays in registers for all steps.
- In every step a workgroup adds the Markov bias of the last token to its base logits
  and sends its best key per request to all four GPUs. Every workgroup takes the maximum
  of the 1,024 keys itself, so all of them know the token after one hop.
- The sampler reads the logits of requests with a temperature. They go to all four GPUs
  as packets. While a workgroup waits for keys, it copies the packets of the step before
  into the draft logits cache.

There is no barrier over the grid. A packet slot holds the pattern "missing" (all ones)
until its data arrive, and the readers poll the data itself.
"""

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
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T
from flydsl.expr.typing import Vector as Vec

from vllm.models.kimi_k3.amd.dspark_mono.draft_persist_gfx1250 import (
    BLOCKS,
    HIDDEN,
    LANES,
    LDS_CAP,
    THREADS,
    WAVES,
    _any_missing,
    _lds_v8,
    _lds_v16,
    _load_1,
    _load_v2,
    _load_v4,
    _pack,
    _unpack,
    tdm_load,
)
from vllm.models.kimi_k3.amd.kda_mono.kda_persist_gfx1250 import dpp_xshfl_f32
from vllm.models.kimi_k3.amd.ops.latent_moe_persist_gfx1250 import (
    CPOL_DEV,
    CPOL_NT,
    CPOL_SYS,
    HEALTH_RECORD_WORDS,
    _inspect_elf,
    bf16_round,
    lds_barrier,
    now_ticks,
    rsrc,
    tdm_group1_padded,
    traced,
    uniform,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import PeerBuffer

VOCAB = 163840
RANKS = 4
OWN = VOCAB // RANKS  # vocabulary columns of one GPU
COLS = OWN // BLOCKS  # and of one workgroup
RANK = 512  # of the Markov matrices
MAX_REQS = 8
MAX_STEPS = 7
MIN_STEPS = 4  # the keys of step 0 are emptied in step 2, before the last keys leave

RUN = 128  # columns along K of one stream tile
PITCH = RUN + 8  # LDS distance of its rows
RING = 4  # stream tiles in LDS, also the number of tiles of w2
GEMM_WAVES = COLS // 32
TILE_ROWS = 32  # rows of a tensor load: 32 vocabulary columns or 32 input rows
HEAD_TILES = HIDDEN // RUN

# Packets of one source GPU: best keys [step][request][workgroup] of 8 bytes, then
# logits [step][request][own columns] in BF16.
KEY_ROW = BLOCKS * 2  # dwords
LOGIT_ROW = OWN // 2
LOGITS_AT = MAX_STEPS * MAX_REQS * KEY_ROW
SOURCE_DWORDS = LOGITS_AT + MAX_STEPS * MAX_REQS * LOGIT_ROW
WAIT_CYCLES = 5 * 2_250_000_000  # 5 s at 2.25 GHz
PAUSE = 1  # between two looks at missing words, x 64 cycles
TOP_ID = 0x7FFFFFFF  # low key word = TOP_ID - token: the lowest id wins a tie, all ones never occur


@dataclass(frozen=True)
class HeadKey:
    row_tiles: int  # input rows / 16: 1, 2 or 4
    timeline: bool = False


def _wave_max(x):
    """Unsigned maximum over the 32 lanes."""
    for d in (1, 2, 4, 8):
        x = fx.max(
            x, fx.Uint32(dpp_xshfl_f32(x.bitcast(fx.Float32), d).bitcast(fx.Int32))
        )
    other = fx.Uint32(fx.Int32(x).shuffle_xor(16, LANES))
    return fx.Uint32(uniform(fx.Int32(fx.max(x, other))))


def _larger(a, b):
    """The larger of two keys (high word, low word)."""
    better = (b[0] > a[0]) | ((b[0] == a[0]) & (b[1] > a[1]))
    return better.select(b[0], a[0]), better.select(b[1], a[1])


def _rotl(x, n: int):
    return (x << n) | (x >> (32 - n))


def _mix(h, key):
    """One round of murmur3."""
    key = _rotl(key * fx.Uint32(0xCC9E2D51), 15) * fx.Uint32(0x1B873593)
    return _rotl(h ^ key, 13) * fx.Uint32(5) + fx.Uint32(0xE6546B64)


def _gumbel(seed_lo, seed_hi, pos, token):
    """The FP32 Gumbel noise of vllm.v1.worker.gpu.sample.gumbel, operation by operation."""
    h = fx.Uint32(0)
    for key in (seed_lo, seed_hi, pos, token):
        h = _mix(h, key)
    h = h ^ fx.Uint32(16)
    h = (h ^ (h >> 16)) * fx.Uint32(0x85EBCA6B)
    h = (h ^ (h >> 13)) * fx.Uint32(0xC2B2AE35)
    h = h ^ (h >> 16)
    high, low = (
        fx.Int32(h >> 16).to(fx.Float32),
        fx.Int32(h & fx.Uint32(0xFFFF)).to(fx.Float32),
    )
    u = high * fx.Float32(2.0**-16) + (low + fx.Float32(0.5)) * fx.Float32(2.0**-32)
    p = fx.Float32(1.0 / 8.0)
    for n in (7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0):
        p = fx.Float32(1.0 / n) + u * p
    direct = fx.Float32(
        fmath.log(fx.maxnumf(fx.Float32(1.0) - u, fx.Float32(2.0**-24)))
    )
    log1p = (u < fx.Float32(0.25)).select((fx.Float32(0.0) - u) * p, direct)
    return fx.Float32(0.0) - fx.Float32(fmath.log(fx.Float32(0.0) - log1p))


def _cycles():
    """Clock of the own compute unit. The shared clock serves few reads at a time, and thousands of waves start to wait together."""
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.readcyclecounter", [], [], []))


@traced
def _settle(load, got, halves: bool, health, region: int):
    """Reload the incomplete vectors until none holds an empty word. Ends after 5 s, or when another workgroup has given up."""
    got = list(got)
    bad = _any_missing(got, halves)
    if bad:
        start = _cycles()
        why = fx.Int32(0)
        turn = fx.Int32(0)
        r_h = rsrc(health)
        while bad & (why == 0):
            rocdl.s_sleep(PAUSE)
            for i in range_constexpr(len(got)):
                v = got[i]
                if _any_missing([v], halves):
                    v = load(i)
                got[i] = v
            bad = _any_missing(got, halves)
            turn = turn + 1
            if (turn & 63) == 0:
                failed = _load_1(r_h, 0, CPOL_DEV) != 0
                late = (_cycles() - start) > fx.Int64(WAIT_CYCLES)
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


def _build(key: HeadKey):
    tiles = key.row_tiles
    in_rows = max(TILE_ROWS, 16 * tiles)

    @fx.struct
    class HeadLds:
        weights: fx.Array[fx.BFloat16, GEMM_WAVES * RING * TILE_ROWS * PITCH, 16]
        inputs: fx.Array[fx.BFloat16, RING * in_rows * PITCH, 16]
        base: fx.Array[fx.BFloat16, 16 * tiles * COLS, 16]
        emb: fx.Array[fx.BFloat16, MAX_REQS * (RANK + 8), 16]
        best: fx.Array[fx.Int32, GEMM_WAVES * MAX_REQS * 2, 16]

    lds_bytes = HeadLds.__dsl_size_of__()
    assert lds_bytes <= LDS_CAP, f"LDS {lds_bytes}"
    name = f"k31_draft_head_m{16 * tiles}" + ("_tl" if key.timeline else "")

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        hidden_ptr: Int64,
        head_ptr: Int64,
        w1_ptr: Int64,
        w2_ptr: Int64,
        ids_ptr: Int64,
        anchor_ptr: Int64,
        tokens_ptr: Int64,
        idx_ptr: Int64,
        pos_ptr: Int64,
        temp_ptr: Int64,
        seed_ptr: Int64,
        cache_ptr: Int64,
        table_ptr: Int64,
        recv_ptr: Int64,
        health_ptr: Int64,
        tl_ptr: Int64,
        num_reqs: Int32,
        n_spec: Int32,
        first_own: Int32,
        ids_words: Int32,
        s_tokens: Int32,
        s_req: Int32,
        s_step: Int32,
    ):
        rocdl.disable_xdl_arb_stall()
        prefetch_kernel_code(WAVES)
        tid = fx.thread_idx.x
        bid = uniform(fx.block_idx.x)
        wave = uniform(tid // LANES)
        lane = tid % LANES
        lane16 = lane % 16
        kh = lane // 16
        h = fx.SharedAllocator(static=True).allocate(HeadLds).peek()
        mma = fx.make_mma_atom(rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        fa = fx.make_rmem_tensor(16, fx.BFloat16)
        fb = fx.make_rmem_tensor(16, fx.BFloat16)
        zero8 = Vec.filled(8, 0.0, fx.Float32)
        empty4 = Vec.filled(4, -1, fx.Int32)
        empty2 = Vec.filled(2, -1, fx.Int32)
        r_recv = rsrc(recv_ptr)

        def stamp(point):
            if const_expr(key.timeline):
                if tid == 0:
                    t = now_ticks()
                    words = Vec.from_elements(
                        [fx.Int32(t), fx.Int32(fx.Uint64(t) >> 32)], fx.Int32
                    )
                    bo.buffer_store(
                        words,
                        rsrc(tl_ptr),
                        (bid * 64 + point) * 2,
                        cache_modifier=CPOL_DEV,
                    )

        stamp(fx.Int32(0))
        table = _load_v4(rsrc(table_ptr), lane * 4)

        def target(p: int):
            """This GPU's area in the packet buffer of GPU p."""
            at = fx.Int32(p // 2).ir_value()
            lo = fx.Int32(rocdl.readlane(T.i32, table[p % 2 * 2].ir_value(), at))
            hi = fx.Int32(rocdl.readlane(T.i32, table[p % 2 * 2 + 1].ir_value(), at))
            return rsrc((fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo)))

        # Lane of a GEMM wave: request `rq` and 8 vocabulary columns from `wg_col` on.
        is_gemm = wave < GEMM_WAVES
        gemm_wave = uniform(fx.min(wave, fx.Int32(GEMM_WAVES - 1)))
        rq = lane16 % MAX_REQS
        side = lane16 // MAX_REQS
        rq_live = rq < num_reqs
        rq_row = rq_live.select(rq, fx.Int32(0)) * n_spec
        wg_col = gemm_wave * 32 + side * 16 + kh * 8
        first_id = first_own + bid * COLS + wg_col
        has_req = wave < num_reqs  # every live request belongs to one wave

        def temperature(row, live):
            """Request state and temperature of a sampling row, -1 and 0 for a row without a request."""
            req = live.select(_load_1(rsrc(idx_ptr), row * 2), fx.Int32(-1))
            temp = _load_1(rsrc(temp_ptr), fx.max(req, fx.Int32(0))).bitcast(fx.Float32)
            return req, (req >= 0).select(temp, fx.Float32(0.0))

        # The keys of all steps but the first still lie there from the launch before.
        if tid < (MAX_STEPS - 1) * 32:
            at = (
                (tid % 32 // 8) * SOURCE_DWORDS
                + ((1 + tid // 32) * MAX_REQS + tid % 8) * KEY_ROW
                + bid * 2
            )
            bo.buffer_store(empty2, r_recv, at, cache_modifier=CPOL_SYS)

        def noise(step):
            """Temperature and Gumbel noise of the 8 columns of a lane."""
            row = rq_row + step
            req, temp = temperature(row, rq_live)
            seed = _load_v2(rsrc(seed_ptr), fx.max(req, fx.Int32(0)) * 2)
            pos = _load_1(rsrc(pos_ptr), row * 2)
            out = [fx.Float32(0.0)] * 8
            if temp != fx.Float32(0.0):
                words = [
                    fx.Uint32(x) for x in (seed[0], seed[1] ^ step, pos - 1 + (1 << 30))
                ]
                out = [_gumbel(*words, fx.Uint32(first_id + e)) for e in range(8)]
            return temp, out

        temp, extra = noise(fx.Int32(0))
        anchor = _load_1(rsrc(anchor_ptr), has_req.select(wave, fx.Int32(0)) * 2)
        token = _load_1(rsrc(ids_ptr), anchor * ids_words)

        # ---------------------------------------------------- LM head and w2 stream
        # A wave has one tensor load per tile: 32 vocabulary columns, or 32 input rows. The other waves have none.
        rows = num_reqs * n_spec
        helper = wave - GEMM_WAVES
        feeds = (helper >= 0) & (helper * TILE_ROWS < 16 * tiles)
        loads = is_gemm | feeds
        first_row = uniform(
            is_gemm.select(
                bid * COLS + wave * TILE_ROWS,
                feeds.select(helper * TILE_ROWS, fx.Int32(0)),
            )
        )
        source = is_gemm.select(head_ptr, hidden_ptr) + fx.Int64(first_row) * fx.Int64(
            HIDDEN * 2
        )
        source2 = w2_ptr + fx.Int64(
            is_gemm.select(first_own + first_row, fx.Int32(0))
        ) * fx.Int64(RANK * 2)
        input_rows = fx.min(rows - helper * TILE_ROWS, fx.Int32(TILE_ROWS))
        height = is_gemm.select(fx.Int32(TILE_ROWS), input_rows)
        height2 = is_gemm.select(fx.Int32(TILE_ROWS), fx.Int32(1))
        tile_bytes = TILE_ROWS * PITCH * 2
        at_weights = fx.Int32(fx.ptrtoint(h.weights.ptr)) + wave * (RING * tile_bytes)
        at_inputs = fx.Int32(fx.ptrtoint(h.inputs.ptr)) + helper * tile_bytes
        lds_at = uniform(is_gemm.select(at_weights, at_inputs))
        lds_step = uniform(
            is_gemm.select(fx.Int32(tile_bytes), fx.Int32(in_rows * PITCH * 2))
        )

        def request(first, j: int):
            """Tile first + j of the LM head and of the input rows, into slot j % RING."""
            if loads:
                tdm_load(
                    tdm_group0(
                        lds_at + (j % RING) * lds_step,
                        source + fx.Int64((first + j) * (RUN * 2)),
                    ),
                    tdm_group1_padded(
                        RUN,
                        TILE_ROWS,
                        2,
                        HIDDEN,
                        pad_interval=RUN,
                        pad_amount=PITCH - RUN,
                        oob_outer=height,
                    ),
                    cache_policy=CPOL_NT,
                )

        def request_w2(j: int):
            """Tile j of w2. An input wave loads one unused row, so that its waits count like before."""
            if loads:
                tdm_load(
                    tdm_group0(lds_at + j * lds_step, source2 + fx.Int64(j * RUN * 2)),
                    tdm_group1_padded(
                        RUN,
                        TILE_ROWS,
                        2,
                        RANK,
                        pad_interval=RUN,
                        pad_amount=PITCH - RUN,
                        oob_outer=height2,
                    ),
                    cache_policy=CPOL_NT,
                )

        def tile_operand(j: int, c: int, ks: int):
            """16 of the 32 columns of this wave from slot j."""
            at = (
                (gemm_wave * RING + j) * (TILE_ROWS * PITCH)
                + (c * 16 + lane16) * PITCH
                + ks * 32
                + kh * 8
            )
            return _lds_v16(h.weights.ptr, at)

        acc = [
            [fx.make_rmem_tensor(8, fx.Float32) for _ in range(2)] for _ in range(tiles)
        ]
        for row_acc in acc:
            for x in row_acc:
                x.store(zero8)

        def product(j: int):
            for ks in range_constexpr(RUN // 32):
                b = [tile_operand(j, c, ks) for c in range(2)]
                for r in range_constexpr(tiles):
                    fa.store(
                        _lds_v16(
                            h.inputs.ptr,
                            (j * in_rows + r * 16 + lane16) * PITCH + ks * 32 + kh * 8,
                        )
                    )
                    for c in range_constexpr(2):
                        fb.store(b[c])
                        fx.gemm(mma, acc[r][c], fb, fa, acc[r][c])

        def tile_in():
            """The oldest tile has come for every wave, and nobody reads the slot of the tile before it any more."""
            tdm_wait(RING - 2)
            lds_barrier()

        for j in range_constexpr(RING - 1):
            request(fx.Int32(0), j)
        first = fx.Int32(0)
        while first < HEAD_TILES - RING:
            for j in range_constexpr(RING):
                tile_in()
                request(first, j + RING - 1)
                if is_gemm:
                    product(j)
            first = first + RING
        for j in range_constexpr(RING):
            tile_in()
            if const_expr(j == 0):
                request(fx.Int32(HEAD_TILES - RING), RING - 1)
            else:
                request_w2(j - 1)
            if is_gemm:
                product(j)
        lds_barrier()
        request_w2(RING - 1)
        stamp(fx.Int32(1))

        if is_gemm:
            for r in range_constexpr(tiles):
                for c in range_constexpr(2):
                    v = acc[r][c].load()
                    out = Vec.from_elements([v[e] for e in range(8)], fx.Float32).to(
                        fx.BFloat16
                    )
                    fx.ptr_store(
                        out,
                        h.base.ptr
                        + ((r * 16 + lane16) * COLS + gemm_wave * 32 + c * 16 + kh * 8),
                    )
        rocdl.s_wait_storecnt(
            0
        )  # the emptied keys: nobody may find an old one once the keys of step 0 are out
        tdm_wait(0)
        lds_barrier()
        w2 = [
            [tile_operand(ks // 4, c, ks % 4) for ks in range(RANK // 32)]
            for c in range(2)
        ]
        stamp(fx.Int32(2))

        # ------------------------------------------------------------ Markov steps
        def markov_row(token):
            """Embedding of the last token of the request of this wave, to LDS."""
            row = fx.min(fx.max(token, fx.Int32(0)), fx.Int32(VOCAB - 1))
            parts = [
                _load_v4(rsrc(w1_ptr), row * (RANK // 2) + lane * 8 + 4 * i)
                for i in range(2)
            ]
            for i in range_constexpr(2):
                at = wave * (RANK + 8) + lane * 16 + i * 8
                fx.ptr_store(parts[i].bitcast(fx.BFloat16), h.emb.ptr + at)

        def add_bias(step):
            """Logits of the 8 columns of a lane, as BF16 pairs."""
            bias = acc[0]
            for x in bias:
                x.store(zero8)
            for ks in range_constexpr(RANK // 32):
                fa.store(_lds_v16(h.emb.ptr, rq * (RANK + 8) + ks * 32 + kh * 8))
                for c in range_constexpr(2):
                    fb.store(w2[c][ks])
                    fx.gemm(mma, bias[c], fb, fa, bias[c])
            left, right = bias[0].load(), bias[1].load()
            base = _unpack(
                _lds_v8(h.base.ptr, (rq_row + step) * COLS + wg_col).bitcast(fx.Int32),
                4,
            )
            return _pack(
                [
                    base[e] + bf16_round((side == 0).select(left[e], right[e]))
                    for e in range(8)
                ]
            )

        def keep_best(words, temp, extra):
            """Best key of this wave per request, to LDS."""
            x = _unpack(words, 4)
            if temp != fx.Float32(0.0):
                x = [x[e] / temp + extra[e] for e in range(8)]
            best = (fx.Uint32(0), fx.Uint32(0))
            for e in range_constexpr(8):
                s = (x[e] == x[e]).select(x[e], fx.Float32(float("-inf"))) + fx.Float32(
                    0.0
                )
                bits = s.bitcast(fx.Int32)
                order = fx.Uint32(
                    (bits < 0).select(bits ^ fx.Int32(-1), bits | fx.Int32(-(1 << 31)))
                )
                best = _larger(best, (order, fx.Uint32(TOP_ID - (first_id + e))))
            for d in (8, 16):
                best = _larger(
                    best, [fx.Uint32(fx.Int32(v).shuffle_xor(d, LANES)) for v in best]
                )
            if lane < MAX_REQS:
                pair = Vec.from_elements(
                    [fx.Int32(best[1]), fx.Int32(best[0])], fx.Int32
                )
                fx.ptr_store(pair, h.best.ptr + (wave * MAX_REQS + lane) * 2)

        def send_keys(step):
            """The best key of this workgroup for the request `lane`, to all four GPUs."""
            best = (fx.Uint32(0), fx.Uint32(0))
            for w in range_constexpr(GEMM_WAVES):
                pair = Vec(
                    fx.ptr_load(
                        h.best.ptr + (w * MAX_REQS + lane) * 2,
                        result_type=T.vec(2, T.i32),
                    )
                )
                best = _larger(best, (fx.Uint32(pair[1]), fx.Uint32(pair[0])))
            words = Vec.from_elements([fx.Int32(best[1]), fx.Int32(best[0])], fx.Int32)
            for p in range_constexpr(RANKS):
                bo.buffer_store(
                    words,
                    target(p),
                    (step * MAX_REQS + lane) * KEY_ROW + bid * 2,
                    cache_modifier=CPOL_SYS,
                )

        def send_logits(step, words):
            at = (
                LOGITS_AT
                + (step * MAX_REQS + rq) * LOGIT_ROW
                + (bid * COLS + wg_col) // 2
            )
            for p in range_constexpr(RANKS):
                bo.buffer_store(words, target(p), at, cache_modifier=CPOL_SYS)

        # A workgroup copies its 160 columns of four GPUs and 8 requests: 640 vectors of 8 columns.
        copies = []
        for i in range_constexpr(3):
            n = tid + i * THREADS
            copies.append((n // 160, n // 20 % MAX_REQS, n % 20))

        def wanted(step):
            """Request states whose logits a lane has to copy in this step, -1 for none."""
            out = []
            for src, r, _ in copies:
                live = (src < RANKS) & (r < num_reqs)
                req, temp = temperature(
                    live.select(r, fx.Int32(0)) * n_spec + step, live
                )
                out.append((temp != fx.Float32(0.0)).select(req, fx.Int32(-1)))
            return out

        def take_logits(step, reqs):
            """Copy the logits of all four GPUs for the columns of this workgroup into the cache."""

            def packet_at(i):
                src, r, c = copies[i]
                return (
                    src * SOURCE_DWORDS
                    + LOGITS_AT
                    + (step * MAX_REQS + r) * LOGIT_ROW
                    + bid * (COLS // 2)
                    + c * 4
                )

            def load_packet(i):
                v = Vec.filled(4, 0, fx.Int32)
                if reqs[i] >= 0:
                    v = _load_v4(r_recv, packet_at(i), CPOL_SYS)
                return v

            got = _settle(
                load_packet, [load_packet(i) for i in range(3)], True, health_ptr, 92
            )
            p16 = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
            for i in range_constexpr(3):
                if reqs[i] >= 0:
                    src, _, c = copies[i]
                    column = src * OWN + bid * COLS + c * 8
                    at = fx.Int64(reqs[i]) * fx.Int64(s_req) + fx.Int64(
                        step * s_step + column
                    )
                    fx.ptr_store(
                        got[i].bitcast(fx.BFloat16),
                        fx.inttoptr(p16, cache_ptr + at * 2),
                    )
                    bo.buffer_store(
                        empty4, r_recv, packet_at(i), cache_modifier=CPOL_SYS
                    )

        def take_keys(step):
            """The token of the request of this wave: the largest of the keys of all workgroups of the four GPUs."""

            def load_key(i):
                n = lane + i * LANES
                at = (
                    (n // 128) * SOURCE_DWORDS
                    + (step * MAX_REQS + wave) * KEY_ROW
                    + (n % 128) * 4
                )
                return _load_v4(r_recv, at, CPOL_SYS)

            got = _settle(
                load_key, [load_key(i) for i in range(16)], False, health_ptr, 91
            )
            keys = [
                (fx.Uint32(v[2 * e + 1]), fx.Uint32(v[2 * e]))
                for v in got
                for e in range(2)
            ]
            high = keys[0][0]
            for x, _ in keys[1:]:
                high = fx.max(high, x)
            high = _wave_max(high)
            low = fx.Uint32(0)
            for x, y in keys:
                low = fx.max(low, (x == high).select(y, fx.Uint32(0)))
            return TOP_ID - fx.Int32(_wave_max(low))

        def put_token(step, token, failed):
            """Hand out the token of a step. Not after a timeout, and never an id outside of the vocabulary."""
            if (bid == 0) & (lane == 0) & (failed == 0):
                if fx.Uint32(token) < fx.Uint32(VOCAB):
                    pair = Vec.from_elements([token, fx.Int32(0)], fx.Int32)
                    bo.buffer_store(
                        pair, rsrc(tokens_ptr), (wave * s_tokens + step) * 2
                    )

        failed = fx.Int32(0)
        words = Vec.filled(4, 0, fx.Int32)
        sampled = temp != fx.Float32(0.0)
        reqs = [fx.Int32(-1)] * 3
        step = fx.Int32(0)
        while step < n_spec:
            if has_req:
                markov_row(token)
                if step > 0:
                    put_token(step - 1, token, failed)
            if (wave == WAVES - 1) & (step == n_spec - 1):
                rocdl.s_wait_storecnt(
                    0
                )  # the first keys are emptied before the last keys leave
            lds_barrier()
            stamp(3 + step * 4)
            if (wave == WAVES - 1) & (step == 2):
                # Every workgroup has sent keys of step 1, so all of them have read those of step 0.
                at = (lane // 8) * SOURCE_DWORDS + (lane % 8) * KEY_ROW + bid * 2
                bo.buffer_store(empty2, r_recv, at, cache_modifier=CPOL_SYS)
            if is_gemm:
                if (step == 1) & sampled:
                    send_logits(fx.Int32(0), words)
                words = add_bias(step)
                keep_best(words, temp, extra)
                sampled = temp != fx.Float32(0.0)
            lds_barrier()
            if (wave == 0) & (lane < num_reqs):
                send_keys(step)
            stamp(4 + step * 4)
            if is_gemm:
                # The keys of the last step have shown that the launch before has ended on every GPU.
                if (step > 0) & sampled:
                    send_logits(step, words)
                if step + 1 < n_spec:
                    temp, extra = noise(step + 1)
            if step > 0:
                take_logits(step - 1, reqs)
            reqs = wanted(step)
            stamp(5 + step * 4)
            if has_req:
                token = take_keys(step)
                # Behind the keys: a workgroup that gave up has set the flag before it sent any key.
                if bid == 0:
                    failed = _load_1(rsrc(health_ptr), 0, CPOL_DEV)
            stamp(6 + step * 4)
            step = step + 1
        if has_req:
            put_token(n_spec - 1, token, failed)
        take_logits(n_spec - 1, reqs)
        stamp(fx.Int32(40))

    @flyc.jit
    def launch(
        hidden_ptr: Int64,
        head_ptr: Int64,
        w1_ptr: Int64,
        w2_ptr: Int64,
        ids_ptr: Int64,
        anchor_ptr: Int64,
        tokens_ptr: Int64,
        idx_ptr: Int64,
        pos_ptr: Int64,
        temp_ptr: Int64,
        seed_ptr: Int64,
        cache_ptr: Int64,
        table_ptr: Int64,
        recv_ptr: Int64,
        health_ptr: Int64,
        tl_ptr: Int64,
        num_reqs: Int32,
        n_spec: Int32,
        first_own: Int32,
        ids_words: Int32,
        s_tokens: Int32,
        s_req: Int32,
        s_step: Int32,
        stream: fx.Stream,
    ):
        kernel(
            hidden_ptr, head_ptr, w1_ptr, w2_ptr, ids_ptr, anchor_ptr, tokens_ptr, idx_ptr, pos_ptr, temp_ptr,
            seed_ptr, cache_ptr, table_ptr, recv_ptr, health_ptr, tl_ptr,
            num_reqs, n_spec, first_own, ids_words, s_tokens, s_req, s_step,
        ).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)  # fmt: skip

    launch.compile_hints["waves_per_eu"] = 2  # 512 vector registers per wave
    compiled = flyc.compile(
        launch,
        *([0] * 16),
        1,
        MIN_STEPS,
        0,
        1,
        1,
        1,
        1,
        fx.Stream(None),
        compile_only=True,
    )
    stats = _inspect_elf(compiled, name, THREADS)
    if stats["occ"] < 1 or stats["spills"] != 0 or stats["lds"] > LDS_CAP:
        raise RuntimeError(
            f"{name}: needs 0 spills and at most {LDS_CAP} B of LDS, got {stats}"
        )
    return compiled, stats


class DraftHead:
    """Packet buffer and compiled kernels of one GPU.

    The constructor is collective over `group`, the CPU process group of the four GPUs.
    Without a group one GPU plays all four: each source area gets its own keys and logits.
    """

    def __init__(self, device: torch.device, group=None, rank: int = 0) -> None:
        self.device, self.rank = device, rank
        self.kernels: dict[HeadKey, tuple] = {}
        self.health = torch.zeros(
            (BLOCKS + 1) * HEALTH_RECORD_WORDS, dtype=torch.int32, device=device
        )
        self.timeline: torch.Tensor | None = None
        size = SOURCE_DWORDS * 4
        self.packets = PeerBuffer(
            RANKS * size, group, rank, 1 if group is None else RANKS, device
        )
        self.packets.bytes.fill_(0xFF)
        torch.cuda.synchronize(device)
        if group is None:
            targets = [self.packets.local + p * size for p in range(RANKS)]
        else:
            torch.distributed.barrier(group=group)
            targets = [a + rank * size for a in self.packets.addresses.tolist()]
        self.table = torch.tensor(
            targets + [0] * (2 * LANES - RANKS), dtype=torch.int64, device=device
        )

    def prewarm(self) -> None:
        """Compile every bucket. A graph capture must find them ready."""
        for row_tiles in (1, 2, 4):
            self.prepare(HeadKey(row_tiles))

    def prepare(self, key: HeadKey):
        if key not in self.kernels:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "the draft head must be prewarmed before a graph capture"
                )
            self.kernels[key] = _build(key)
        return self.kernels[key]

    @staticmethod
    def bucket(num_reqs: int, n_spec: int) -> int | None:
        """Input rows / 16 of the build for a batch, None if the kernel does not serve it."""
        if not (1 <= num_reqs <= MAX_REQS and MIN_STEPS <= n_spec <= MAX_STEPS):
            return None
        return next(t for t in (1, 2, 4) if 16 * t >= num_reqs * n_spec)

    def check(self) -> None:
        torch.cuda.synchronize(self.device)
        if int(self.health[0]):
            rec = self.health.view(-1, HEALTH_RECORD_WORDS)[1:].cpu()
            late = rec[rec[:, 0] != 0][:4].tolist()
            raise RuntimeError(
                f"draft head: a wait ran out of time, (stage, lane, turns) {late}"
            )

    def forward(
        self,
        hidden: torch.Tensor,
        lm_head: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_idx: torch.Tensor,
        draft_tokens: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        cache: torch.Tensor,
        num_reqs: int,
        n_spec: int,
        timeline: bool = False,
    ) -> None:
        """Draft tokens and draft logits of `num_reqs` x `n_spec` hidden rows [request][step]."""
        row_tiles = self.bucket(num_reqs, n_spec)
        if row_tiles is None:
            raise ValueError(f"no draft head for {num_reqs} requests, {n_spec} steps")
        compiled, _ = self.prepare(HeadKey(row_tiles, timeline))
        if timeline and self.timeline is None:
            self.timeline = torch.zeros(
                BLOCKS * 64, dtype=torch.int64, device=self.device
            )
        compiled(
            hidden.data_ptr(), lm_head.data_ptr(), w1.data_ptr(), w2.data_ptr(), input_ids.data_ptr(),
            anchor_idx.data_ptr(), draft_tokens.data_ptr(), idx_map.data_ptr(), sample_pos.data_ptr(),
            temperature.data_ptr(), seeds.data_ptr(), cache.data_ptr(), self.table.data_ptr(), self.packets.local,
            self.health.data_ptr(), self.timeline.data_ptr() if timeline else 0, num_reqs, n_spec, self.rank * OWN,
            input_ids.element_size() // 4, draft_tokens.stride(0), cache.stride(0), cache.stride(1),
            fx.Stream(torch.cuda.current_stream(self.device).cuda_stream),
        )  # fmt: skip
