# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Markov loop of the DSpark draft as ONE launch on gfx1250: first embedding, then per step
bias = emb @ W2^T, x = base + bias, store x, Gumbel noise, best token, next embedding.

Same products in the same order as `markov_tdm`, same noise, same rule for equal scores (lowest
token), so tokens and stored logits are the same bits. One workgroup per compute unit owns nv / wg
columns of W2 for all steps. The first tiles of a wave stay in vector registers, the last four in
LDS, so W2 is read once. 1 to 8 requests. Nothing here waits for another GPU.

Between workgroups: MAIL[step & 1][row][workgroup] = two words, high = score order bits 31..7 | tag,
low = score order bits 6..0 | 0x3FFFF - token | tag. Both words carry the 7 bit tag (T0 + step) mod
128, so a reader never mixes an old half with a new one. T0 is a word behind the mail: every
workgroup reads it at the start, workgroup 0 adds 8 at the end, when it has seen the last words of
all. A word of step s + 2 overwrites one of step s: its writer has seen all words of step s + 1, so
everybody has left step s. Rows without a request are written too. Before the first launch the mail
is zero and T0 is 8. All waits end after 5 s with the health word set.
"""

from dataclasses import dataclass

import torch
from flydsl._mlir.dialects import rocdl as raw_rocdl

from vllm.models.kimi_k3.amd.ops.kda_moe_a4w4_gfx1250 import (
    CPOL_DEV,
    CPOL_NT,
    HEALTH_WORDS,
    Int64,
    T,
    Vec,
    _i32,
    _spin_bounded,
    bo,
    const_expr,
    flyc,
    full_barrier,
    fx,
    llvm,
    now_ticks,
    opaque_vgpr,
    range_constexpr,
    rocdl,
    rsrc,
    rsrc_bounded,
    tdm_group0,
    tdm_group1_padded,
    tdm_load,
    tdm_wait,
    traced,
    uniform,
)

# P: words from row to row in LDS (1,024 + 32 bytes), SL: LDS slots of a wave, KS: products over K
OUT, P, MM, W, SL, KS = 0x10000000, 264, 8, 4, 4, 16
MAIL_BYTES = 2 * MM * 256 * 8 + 128  # mail, then T0
VOCAB, RANK = 163840, 512


@dataclass(frozen=True)
class Cfg:
    nv: int = VOCAB  # vocabulary
    wg: int = 256  # workgroups
    ns: int = 7  # steps
    sv: int = VOCAB  # vocabulary columns per row of the base logits
    ahead: int = 2
    stamps: int = 0

    def name(self) -> str:
        t = "_t" if self.stamps else ""
        return (
            f"markov_loop_n{self.nv}_wg{self.wg}_s{self.ns}_g{self.sv}_a{self.ahead}{t}"
        )


def v8f():
    return T.vec(8, T.f32)


def v16b():
    return T.vec(16, T.bf16)


def v4i():
    return T.vec(4, T.i32)


def order():
    rocdl.sched_barrier(0)


def pin(v):
    llvm.inline_asm(None, [v], "", "v", has_side_effects=True)


def frag(ptr, at):
    """The 16 BF16 of a lane for one product: 8 + 8 values, 32 bytes apart."""
    a, b = (Vec(fx.ptr_load(ptr + (at + h * 8), result_type=v4i())) for h in range(2))
    return llvm.bitcast(v16b(), a.shuffle(b, list(range(8))).ir_value())


def wmma(a, b, acc):
    return raw_rocdl.wmma_f32_16x16x32_bf16_(
        v8f(), a, b, acc
    )  # lane % 16 = column of the tile, value i of the lower lanes = row i


def products(a_at, tiles_at, held_tiles, emb, w, ahead):
    """tiles_at: LDS word addresses of the tiles in the LDS, held_tiles: [tile][k] in VGPRs. Returns one <8 x f32> per tile, held tiles first."""
    zero = fx.full(8, 0.0, fx.Float32).ir_value()
    al, av = [zero] * len(tiles_at), [zero] * len(held_tiles)
    ready, used = {}, []

    def ld(k):
        return [frag(emb, a_at + k * 16)] + [frag(w, t + k * 16) for t in tiles_at]

    for k in range(min(ahead, KS)):
        ready[k] = ld(k)
    for k in range(KS):
        order()
        v = ready.pop(k)
        for t in range(len(al)):
            al[t] = wmma(v[0], v[1 + t], al[t])
        used.append(v)
        if len(used) > 1:
            for u in used.pop(0):
                pin(u)
        if k + ahead < KS:
            ready[k + ahead] = ld(k + ahead)
    for v in used:
        for u in v:
            pin(u)
    if held_tiles:
        order()
        a = {k: frag(emb, a_at + k * 16) for k in range(4)}
        for k in range(KS):
            order()
            x = a.pop(k)
            for t in range(len(av)):
                av[t] = wmma(x, held_tiles[t][k], av[t])
            if k + 4 < KS:
                a[k + 4] = frag(emb, a_at + (k + 4) * 16)
    order()
    return av + al


def rotl(v, n):
    return (v << n) | fx.Int32(fx.Uint32(v) >> (32 - n))


def mix(h, key):
    key = rotl(key * _i32(0xCC9E2D51), 15) * _i32(0x1B873593)
    return rotl(h ^ key, 13) * 5 + _i32(0xE6546B64)


def ln(x):
    return fx.Float32(
        llvm.call_intrinsic(T.f32, "llvm.log.f32", [fx.Float32(x).ir_value()], [], [])
    )


def shr(v, n):
    return fx.Int32(fx.Uint32(v) >> n)


def gumbel(h3, token):
    """_gl_gumbel_noise32 with the three hash rounds over seed and position done before (h3)"""
    h = mix(h3, token) ^ 16
    h = (h ^ shr(h, 16)) * _i32(0x85EBCA6B)
    h = (h ^ shr(h, 13)) * _i32(0xC2B2AE35)
    h = h ^ shr(h, 16)
    f = fx.Float32
    u = f(shr(h, 16)) * f(1.52587890625e-05) + (f(h & 0xFFFF) + f(0.5)) * f(
        2.3283064365386963e-10
    )
    p = f(1.0 / 8.0)
    for d in (7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0):
        p = f(1.0 / d) + u * p
    l1p = (u < f(0.25)).select(
        -u * p, ln(fx.maxnumf(f(1.0) - u, f(5.960464477539063e-08)))
    )
    return -ln(-l1p)


def u64(lo, hi):
    return (fx.Uint64(fx.Uint32(hi)) << fx.Uint64(32)) | fx.Uint64(fx.Uint32(lo))


def umax(a, b):
    return (a > b).select(a, b)


def build(c: Cfg):
    CW = c.nv // c.wg
    TL = CW // (W * 16)
    CWW = TL * 16
    VT = max(0, TL - SL)
    HT = (TL + 1) // 2
    NS = c.ns
    TH = W * 32
    NL = c.wg * 2 // 128
    assert (
        CW * c.wg == c.nv
        and TL * W * 16 == CW
        and c.sv % CW == 0
        and c.nv % c.sv == 0
        and 2 <= NS <= 8
        and c.wg in (128, 256)
        and VT <= 6
        and c.nv <= 1 << 18
    )

    @fx.struct
    class L:
        w: fx.Array[fx.Int32, W * SL * 16 * P, 16]
        emb: fx.Array[fx.Int32, MM * P, 16]
        base: fx.Array[fx.Int32, 2 * W * MM * (CWW // 2), 16]
        meta: fx.Array[fx.Int32, 8 * MM * 4, 16]
        kloc: fx.Array[fx.Int32, 8 * MM * 2, 16]
        kpol: fx.Array[fx.Int32, 8 * MM * 2, 16]

    @flyc.kernel(name=c.name(), known_block_size=[TH, 1, 1])
    def kernel(
        w1: Int64,
        w2: Int64,
        p_base: Int64,
        p_ids: Int64,
        p_anchor: Int64,
        p_toks: Int64,
        p_imap: Int64,
        p_spos: Int64,
        p_temp: Int64,
        p_seeds: Int64,
        p_cache: Int64,
        p_mail: Int64,
        health: Int64,
        p_st: Int64,
        m_rt: fx.Int32,
        tok_stride: fx.Int32,
        req_stride: Int64,
        vocab: fx.Int32,
        v0: fx.Int32,
        ids_words: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lane = tid & 31
        wave = uniform(tid >> 5)
        l16 = lane & 15
        half = lane >> 4
        l = fx.SharedAllocator(static=True).allocate(L).peek()

        def stamp(i):
            if const_expr(bool(c.stamps)):
                if tid == 0:
                    t = now_ticks()
                    bo.buffer_store(
                        Vec.from_elements(
                            [fx.Int32(t), fx.Int32(fx.Uint64(t) >> 32)], fx.Int32
                        ),
                        rsrc(p_st),
                        (bid * 32 + i) * 2,
                    )

        stamp(fx.Int32(0))
        col0 = bid * CW + wave * CWW  # first column of the wave in this range
        shard = uniform(bid * CW // c.sv)
        r_ctl = rsrc(p_mail + fx.Int64(2 * MM * 256 * 8))
        t0v = bo.buffer_load(
            r_ctl, fx.Int32(0), vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV
        )

        # ---- all loads of the start
        base_ld = fx.Int32(fx.ptrtoint(l.base.ptr)) + wave * (MM * CWW * 2)
        base_g = p_base + (
            fx.Int64(shard) * fx.Int64(c.sv) * fx.Int64(NS) * fx.Int64(m_rt)
            + fx.Int64(col0 - shard * c.sv)
        ) * fx.Int64(2)

        def load_base(s, slot):
            tdm_load(
                tdm_group0(
                    base_ld + slot * (W * MM * CWW * 2),
                    base_g + fx.Int64(s) * fx.Int64(c.sv * 2),
                ),
                tdm_group1_padded(CWW, MM, 2, stride=NS * c.sv, oob_outer=m_rt),
                cache_policy=0,
            )

        w_ld = fx.Int32(fx.ptrtoint(l.w.ptr)) + wave * (SL * 16 * P * 4)
        w_g = w2 + fx.Int64(col0) * fx.Int64(1024)

        def load_tile(t):
            tdm_load(
                tdm_group0(
                    w_ld + (t % SL) * (16 * P * 4), w_g + fx.Int64(t * 16 * 1024)
                ),
                tdm_group1_padded(
                    512, 16, 2, stride=512, pad_interval=512, pad_amount=16
                ),
                cache_policy=CPOL_NT,
            )

        load_base(0, 0)
        load_base(1, 1)
        for t in range_constexpr(min(SL, TL)):
            load_tile(t)

        @traced
        def embed(r, tok):
            """Row `tok` of W1 as embedding of row r"""
            rw = rsrc(w1 + fx.Int64(uniform(tok)) * fx.Int64(1024))
            v = [
                Vec(bo.buffer_load(rw, lane * 4 + i * 128, vec_width=4, dtype=T.i32))
                for i in range(2)
            ]
            for i in range_constexpr(2):
                fx.ptr_store(v[i], l.emb.ptr + (r * P + lane * 4 + i * 128))

        def clamp(t):
            return fx.min(fx.max(t, fx.Int32(0)), vocab - 1)

        if wave == 1:
            fx.ptr_store(
                Vec.from_elements([fx.Int32(0)] * 4, fx.Int32), l.kloc.ptr + lane * 4
            )  # the maxima of all steps
            fx.ptr_store(
                Vec.from_elements([fx.Int32(0)] * 4, fx.Int32), l.kpol.ptr + lane * 4
            )
        if (
            wave == 2
        ):  # request, temperature and hash of (seed, position) for every step and row
            for it in range_constexpr(2):
                e = lane + it * 32
                s = e >> 3
                r = e & 7
                ok = (r < m_rt) & (s < NS)
                q = ok.select(r * NS + s, fx.Int32(0))
                rq = Vec(bo.buffer_load(rsrc(p_imap), q * 2, vec_width=2, dtype=T.i32))
                ps = fx.Int32(
                    bo.buffer_load(rsrc(p_spos), q * 2, vec_width=1, dtype=T.i32)
                )
                ok = ok & (rq[1] >= 0)
                req = ok.select(rq[0], fx.Int32(-1))
                at = ok.select(rq[0], fx.Int32(0))
                tp = fx.Int32(
                    bo.buffer_load(rsrc(p_temp), at, vec_width=1, dtype=T.i32)
                )
                sd = Vec(
                    bo.buffer_load(rsrc(p_seeds), at * 2, vec_width=2, dtype=T.i32)
                )
                z = fx.Int32(0)
                h = mix(
                    mix(mix(z, ok.select(sd[0], z)), ok.select(sd[1], z) ^ s),
                    ps - 1 + (1 << 30),
                )
                fx.ptr_store(
                    Vec.from_elements([req, ok.select(tp, z), h, z], fx.Int32),
                    l.meta.ptr + e * 4,
                )
        for i in range_constexpr(2):  # first embedding: W1[input_ids[anchor[r]]]
            r = wave + 4 * i
            if r < m_rt:
                a = fx.Int32(
                    bo.buffer_load(rsrc(p_anchor), r * 2, vec_width=1, dtype=T.i32)
                )
                embed(
                    r,
                    clamp(
                        fx.Int32(
                            bo.buffer_load(
                                rsrc(p_ids), a * ids_words, vec_width=1, dtype=T.i32
                            )
                        )
                    ),
                )

        # ---- W2: the first tiles go through the LDS into VGPRs, the last ones stay
        w_at = wave * (SL * 16 * P) + l16 * P + half * 4
        held = []
        for t in range_constexpr(VT):
            order()
            tdm_wait(min(SL, TL - t) - 1)
            order()
            held.append(
                [frag(l.w.ptr, w_at + (t % SL) * (16 * P) + k * 16) for k in range(KS)]
            )
            order()
            rocdl.s_wait_dscnt(0)
            order()
            if const_expr(t + SL < TL):
                load_tile(t + SL)
        order()
        tdm_wait(0)
        order()
        t0 = uniform(t0v)
        full_barrier()
        stamp(fx.Int32(1))

        a_at = (lane & 7) * P + half * 4
        tiles_at = [w_at + (t % SL) * (16 * P) for t in range(VT, TL)]
        r_cache = rsrc_bounded(p_cache, 0xFFFFFFFF)
        u16p = fx.PointerType.get(fx.Uint16.ir_type, fx.AddressSpace.Shared, 2)
        u64p = fx.PointerType.get(fx.Uint64.ir_type, fx.AddressSpace.Shared, 8)
        s = fx.Int32(0)
        while s < NS:
            tag = uniform((t0 + s) & 127)
            acc = products(a_at, tiles_at, held, l.emb.ptr, l.w.ptr, c.ahead)
            order()
            tdm_wait(0)
            order()  # base of this step
            a = [
                fx.Float32(llvm.extractelement(acc[t], fx.Int32(i).ir_value()))
                for t in range(TL)
                for i in range(MM)
            ]
            r = fx.Int32(0)
            while r < m_rt:
                me = Vec(fx.ptr_load(l.meta.ptr + (s * 8 + r) * 4, result_type=v4i()))
                req = uniform(me[0])
                temp = me[1].bitcast(fx.Float32)
                hot = uniform(me[1] & 0x7FFFFFFF)
                best = fx.Uint64(0)
                xs = []
                for i in range_constexpr(HT):
                    lo = a[i * MM]
                    ok = fx.Boolean(True)
                    if const_expr(i + HT < TL):
                        hi = a[(i + HT) * MM].shuffle_xor(16, 32)
                    else:
                        hi = lo
                        ok = half == 0
                    col = (half * HT + i) * 16 + l16
                    b = fx.Int32(
                        fx.ptr_load(
                            fx.inttoptr(
                                u16p,
                                fx.Int32(base_ld)
                                + (s & 1) * (W * MM * CWW * 2)
                                + r * (CWW * 2)
                                + ok.select(col, fx.Int32(0)) * 2,
                            )
                        )
                    )
                    x = (
                        (b << 16).bitcast(fx.Float32)
                        + fx.Float32((half == 0).select(lo, hi).to(fx.BFloat16))
                    ).to(fx.BFloat16)
                    xs.append((x, col, ok))
                if req >= 0:
                    r_c = rsrc_bounded(
                        p_cache
                        + (
                            fx.Int64(req) * req_stride
                            + fx.Int64(s) * fx.Int64(vocab)
                            + fx.Int64(col0)
                        )
                        * fx.Int64(2),
                        CWW * 2,
                    )
                    for i in range_constexpr(HT):
                        bo.buffer_store(
                            xs[i][0], r_c, xs[i][2].select(xs[i][1], fx.Int32(OUT))
                        )
                fs = [fx.Float32(xs[i][0]) for i in range(HT)]
                if hot != 0:
                    for i in range_constexpr(HT):
                        fs[i] = fs[i] / temp + gumbel(me[2], v0 + col0 + xs[i][1])
                for i in range_constexpr(HT):
                    f = ((fs[i] == fs[i]) & xs[i][2]).select(
                        fs[i], fx.Float32(float("-inf"))
                    ) + fx.Float32(0.0)
                    bits = f.bitcast(fx.Int32)
                    od = (bits < 0).select(~bits, bits | _i32(0x80000000))
                    key = u64((fx.Int32(0x3FFFF) - (v0 + col0 + xs[i][1])) << 14, od)
                    best = umax(best, xs[i][2].select(key, fx.Uint64(0)))
                fx.atomic_max(
                    fx.inttoptr(
                        u64p,
                        fx.Int32(fx.ptrtoint(l.kloc.ptr))
                        + opaque_vgpr(s * 8 + r, 63) * 8,
                    ),
                    best,
                    syncscope=fx.rocdl.SyncScope.WorkgroupOneAs,
                )
                for t in range_constexpr(TL):
                    for i in range_constexpr(MM - 1):
                        a[t * MM + i] = a[t * MM + i + 1]
                r = uniform(r + 1)
            order()
            rocdl.s_wait_dscnt(0)
            order()
            if s + 2 < NS:
                load_base(s + 2, s & 1)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            order()
            stamp(2 + s * 3)

            # ---- one word per row to everybody
            if wave == 0:
                if lane < MM:
                    k = Vec(
                        fx.ptr_load(
                            l.kloc.ptr + (s * 8 + lane) * 2, result_type=T.vec(2, T.i32)
                        )
                    )
                    bo.buffer_store(
                        Vec.from_elements(
                            [
                                ((k[1] & 127) << 25) | shr(k[0], 7) | tag,
                                (k[1] & ~127) | tag,
                            ],
                            fx.Int32,
                        ),
                        rsrc(p_mail),
                        (((s & 1) * MM + lane) * 256 + bid) * 2,
                        cache_modifier=CPOL_DEV,
                    )
            if (s < NS - 1) | (bid == 0):
                for i in range_constexpr(2):
                    r = wave + 4 * i
                    if r < m_rt:
                        r_m = rsrc(p_mail + fx.Int64(((s & 1) * MM + r) * 2048))

                        def load_all():
                            v = [
                                Vec(
                                    bo.buffer_load(
                                        r_m,
                                        lane * 4 + j * 128,
                                        vec_width=4,
                                        dtype=T.i32,
                                        cache_modifier=CPOL_DEV,
                                    )
                                )
                                for j in range(NL)
                            ]
                            return Vec.from_elements(
                                [x[e] for x in v for e in range(4)], fx.Int32
                            )

                        def pending(v):
                            p = (v[0] & 127) != tag
                            for j in range(1, 4 * NL):
                                p = p | ((v[j] & 127) != tag)
                            return p

                        v = _spin_bounded(load_all, pending, health, 9, r, tag)
                        top = u64(v[0], v[1])
                        for j in range_constexpr(1, 2 * NL):
                            top = umax(top, u64(v[2 * j], v[2 * j + 1]))
                        at = opaque_vgpr(s * 8 + r, 63)
                        fx.atomic_max(
                            fx.inttoptr(
                                u64p, fx.Int32(fx.ptrtoint(l.kpol.ptr)) + at * 8
                            ),
                            top,
                            syncscope=fx.rocdl.SyncScope.WorkgroupOneAs,
                        )
                        order()
                        rocdl.s_wait_dscnt(0)
                        order()
                        low = fx.Int32(fx.ptr_load(l.kpol.ptr + at * 2))
                        tok = uniform(
                            clamp(fx.Int32(0x3FFFF) - (shr(low, 7) & 0x3FFFF))
                        )
                        if (bid == 0) & (lane == 0):
                            bo.buffer_store(
                                Vec.from_elements([tok, fx.Int32(0)], fx.Int32),
                                rsrc(p_toks),
                                (r * tok_stride + s) * 2,
                            )
                        if s < NS - 1:
                            embed(r, tok)
            stamp(3 + s * 3)
            order()
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            order()
            stamp(4 + s * 3)
            s = uniform(s + 1)
        if (bid == 0) & (tid == 0):
            bo.buffer_store((t0 + 8) & 127, r_ctl, fx.Int32(0), cache_modifier=CPOL_DEV)

    @flyc.jit
    def launch(
        w1: Int64,
        w2: Int64,
        p_base: Int64,
        p_ids: Int64,
        p_anchor: Int64,
        p_toks: Int64,
        p_imap: Int64,
        p_spos: Int64,
        p_temp: Int64,
        p_seeds: Int64,
        p_cache: Int64,
        p_mail: Int64,
        health: Int64,
        p_st: Int64,
        m_rt: fx.Int32,
        tok_stride: fx.Int32,
        req_stride: Int64,
        vocab: fx.Int32,
        v0: fx.Int32,
        ids_words: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            w1,
            w2,
            p_base,
            p_ids,
            p_anchor,
            p_toks,
            p_imap,
            p_spos,
            p_temp,
            p_seeds,
            p_cache,
            p_mail,
            health,
            p_st,
            m_rt,
            tok_stride,
            req_stride,
            vocab,
            v0,
            ids_words,
        ).launch(grid=(c.wg, 1, 1), block=(TH, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = (1, 1)
    launch.compile_hints["llvm_options"] = {"vectorize-slp": False}
    return launch


def compile_(c: Cfg):
    fn = build(c)
    return fn, flyc.compile(
        fn, *[0] * 14, 1, 7, 1, VOCAB, 0, 1, fx.Stream(None), compile_only=True
    )


class MarkovLoop:
    """Compiled kernels, mail and health word of one GPU."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.kernels: dict[Cfg, tuple] = {}
        self.mail: dict[Cfg, torch.Tensor] = {}
        self.health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device=device)

    def prewarm(self, n_spec: int) -> None:
        """Compile both layouts of the base logits. A graph capture must find them ready."""
        for sv in (VOCAB, VOCAB // 4):
            self.prepare(Cfg(ns=n_spec, sv=sv))

    def prepare(self, key: Cfg) -> tuple:
        if key not in self.kernels:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "the Markov loop must be prewarmed before a graph capture"
                )
            mail = torch.zeros(MAIL_BYTES // 4, dtype=torch.int32, device=self.device)
            mail[2 * MM * 256 * 2] = 8
            torch.cuda.synchronize(self.device)
            self.mail[key] = mail
            # Launcher and compiled object stay alive as long as a graph may replay them.
            self.kernels[key] = compile_(key)
        return self.kernels[key]

    def has(self, n_spec: int, base_tp: int) -> bool:
        return Cfg(ns=n_spec, sv=VOCAB // base_tp) in self.kernels

    def serves(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        input_ids: torch.Tensor,
        int64s: tuple[torch.Tensor, ...],
        base_tp: int,
        temperature: torch.Tensor | None,
        cache: torch.Tensor | None,
        num_reqs: int,
        n_spec: int,
    ) -> bool:
        return (
            1 <= num_reqs <= MM
            and self.has(n_spec, base_tp)
            and w2.shape == (VOCAB, RANK)
            and w1.stride(0) == w2.stride(0) == RANK
            and temperature is not None
            and temperature.dtype == torch.float32
            and cache is not None
            and cache.dtype == torch.bfloat16
            and cache.stride(1) == VOCAB
            and cache.stride(2) == 1
            and input_ids.dtype in (torch.int32, torch.int64)
            and all(t.dtype == torch.int64 for t in int64s)
            and int64s[1].stride(-1) == 1
        )

    def check(self) -> None:
        torch.cuda.synchronize(self.device)
        if int(self.health[0]):
            rec = self.health.view(-1, 8)[1:].cpu()
            raise RuntimeError(
                "Markov loop: a wait ran out of time, (stage, row, tag) "
                f"{rec[rec[:, 0] != 0][:4, 1:4].tolist()}"
            )

    def forward(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        base_logits: torch.Tensor,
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
        base_tp: int = 1,
    ) -> None:
        key = Cfg(ns=n_spec, sv=VOCAB // base_tp)
        _, compiled = self.prepare(key)
        compiled(
            w1.data_ptr(), w2.data_ptr(), base_logits.data_ptr(), input_ids.data_ptr(), anchor_idx.data_ptr(),
            draft_tokens.data_ptr(), idx_map.data_ptr(), sample_pos.data_ptr(), temperature.data_ptr(), seeds.data_ptr(),
            cache.data_ptr(), self.mail[key].data_ptr(), self.health.data_ptr(), 0,
            num_reqs, draft_tokens.stride(0), cache.stride(0), VOCAB, 0, input_ids.element_size() // 4,
            fx.Stream(torch.cuda.current_stream(self.device).cuda_stream),
        )  # fmt: skip
