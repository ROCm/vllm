# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spin-free FlyDSL gfx1250 wave32 latent MoE decode kernels for Kimi-K3.1 TP4."""

import ctypes
from typing import Any

import torch

from vllm.utils.torch_utils import direct_register_custom_op

CTAS = 256
THREADS = 256
WAVES = 8
WAVE = 32
H = 7168
LAT = 3584
NE = 896
TOPK = 16
SH_I = 1536
RT_I = 768
UP_N = 1792
MAXTOK = 16
NUG = RT_I // 32
UGU_K = LAT // 128
NDN = LAT // 16
DNU = RT_I // 128
NTAIL = UP_N // 16
W13_TS = 16 * LAT // 2
W13_KC = (LAT // 128) * 128
W13_E = 2 * RT_I * LAT // 2
S13_E = 2 * RT_I * LAT // 32
W2_TS = 16 * RT_I // 2
W2_KC = (RT_I // 128) * 128
W2_E = LAT * RT_I // 2
S2_E = LAT * RT_I // 32
MROW = RT_I
CROW = 32
LDS_MAX = 320 * 1024
# Largest dynamic LDS per CTA run on 256 CTAs so far; Full l3 fits it up to M = 32.
LDS_LAUNCH_MAX = 139264
FULL_MAX_M = 32

MAX_M_CAP = 128
MAX_NP_CAP = MAX_M_CAP * TOPK
MAX_TILES_CAP = 1024

# Tickets, zero between launches: per up_proj N-tile pair, per 16-column latent group.
OFF_TICK_UP = 0
OFF_TICK_DN = 1024
OFF_RLOG = 4096
OFF_SHACT = OFF_RLOG + MAX_M_CAP * NE * 4
OFF_X8 = OFF_SHACT + MAX_M_CAP * SH_I * 2
OFF_XS = OFF_X8 + MAX_M_CAP * LAT
OFF_LATBF = OFF_XS + ((MAX_M_CAP * (LAT // 32) + 255) // 256) * 256
OFF_IDS = OFF_LATBF + MAX_M_CAP * LAT * 2
OFF_WTS = OFF_IDS + MAX_NP_CAP * 4
OFF_MID8 = OFF_WTS + MAX_NP_CAP * 4
OFF_MIDC = OFF_MID8 + MAX_TILES_CAP * MAXTOK * MROW
OFF_MOUT = OFF_MIDC + MAX_TILES_CAP * MAXTOK * CROW
OFF_UPPART = OFF_MOUT + MAX_NP_CAP * LAT * 2
OFF_SDPART = OFF_UPPART + 2 * NTAIL * MAX_M_CAP * 16 * 4
OFF_SSPART = OFF_SDPART + NTAIL * MAX_M_CAP * 16 * 4
SCRATCH_BYTES = OFF_SSPART + 2 * NTAIL * MAX_M_CAP * 4

_COMPILED: dict[tuple[int, int], dict[str, Any]] = {}
_FAST: dict[tuple[int, str, int], Any] = {}
# tune 1: deep front load ring, one front pass, early up_proj loads; 2: also no NT hint;
# 3: tail pre-pass loads issued together; 4: 3 + TDM weight tiles via wave-local LDS.
TDM_WAVE_BYTES = 2 * 16 * (SH_I // WAVES) * 2
FRONT_KB_TUNED = {16: 14, 32: 7, 64: 7, 128: 4}
_WORKSPACES: dict[int, torch.Tensor] = {}
_HIP: list[Any] = []


def _bucket_m(m: int) -> int:
    if m < 1:
        raise ValueError(f"MonoMoE needs M >= 1, got M={m}")
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    if m <= 64:
        return 64
    if m <= 128:
        return 128
    raise ValueError(f"MonoMoE supports M <= 128, got M={m}")


def mono_lds_layout(max_m: int) -> dict[str, dict[str, tuple[int, int]]]:
    """Per-kernel LDS regions as (byte offset, byte size); '_total' is the smem size."""
    nw = (max_m + 31) // 32
    max_np = max_m * TOPK
    max_tiles = min(max_np, NE + max_np // 16)
    mslot = 2 if max_m <= 16 else (3 if max_m <= 32 else 5)
    red = WAVES * 16 * 36 * 4
    union = [
        ("mask", NE * nw * 4),
        ("cnt", NE * 4),
        ("tbase", NE * 4),
        ("pid", max_np * 4),
        ("wts", max_np * 4),
        ("tinfo", max_tiles * 4),
        ("tpk", max_tiles * MAXTOK * 4),
        ("ntiles", 16),
    ]
    specs = {
        "front": [("red", red)],
        "l2": union + [("rcand", WAVES * 64 * 16), ("red", red)],
        "l3": union + [("mq", mslot * MAXTOK * MROW), ("mqs", mslot * MAXTOK * 6 * 4)],
        "tail": [
            ("red", red),
            ("ss", WAVES * 16 * 4),
            ("up", max_m * 16 * 4),
            ("sd", max_m * 16 * 4),
            ("ssr", max_m * 4),
            ("role", 16),
        ],
    }
    specs["tail_tdm"] = specs["tail"] + [("tw", WAVES * TDM_WAVE_BYTES)]
    out = {}
    for name, spec in specs.items():
        off = 0
        regs = {}
        for label, size in spec:
            regs[label] = (off, size)
            off += (size + 15) // 16 * 16
        if off > LDS_MAX:
            raise ValueError(f"{name} LDS {off} B exceeds {LDS_MAX} B at M={max_m}")
        regs["_total"] = (0, off)
        out[name] = regs
    return out


def get_mono_workspace(device: torch.device) -> torch.Tensor:
    idx = device.index
    if idx is None:
        idx = torch.accelerator.current_device_index()
    ws = _WORKSPACES.get(idx)
    if ws is None:
        ws = torch.zeros(SCRATCH_BYTES, dtype=torch.uint8, device=device)
        _WORKSPACES[idx] = ws
    return ws


def _flydsl_helpers():
    import re

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl.compiler.ast_rewriter import ASTRewriter
    from flydsl.expr import gpu, range_constexpr, rocdl
    from flydsl.expr.typing import T, as_ir_value

    F32, I32, I64, BF16, I8 = (
        fx.Float32,
        fx.Int32,
        fx.Int64,
        fx.BFloat16,
        fx.Int8,
    )
    eb_map = {
        "i8": 1,
        "i16": 2,
        "i32": 4,
        "i64": 8,
        "f16": 2,
        "bf16": 2,
        "f32": 4,
        "f64": 8,
    }

    def i32_ty():
        return ir.IntegerType.get_signless(32)

    def i64_ty():
        return ir.IntegerType.get_signless(64)

    def gptr_ty():
        return ir.Type.parse("!llvm.ptr<1>")

    def lptr_ty():
        return ir.Type.parse("!llvm.ptr<3>")

    def _v(x):
        return x if isinstance(x, ir.Value) else as_ir_value(x)

    def vty(n, elem):
        return ir.VectorType.get([n], elem)

    def tbytes(t):
        s = str(t)
        m = re.fullmatch(r"vector<(\d+)x(\w+)>", s)
        return int(m[1]) * eb_map[m[2]] if m else eb_map[s]

    def gptr(addr):
        return llvm.IntToPtrOp(gptr_ty(), _v(I64(addr))).result

    def lptr(off):
        return llvm.IntToPtrOp(lptr_ty(), _v(I32(off))).result

    def lds_base():
        return I32(I64(fx.ptrtoint(fx.get_dyn_shared())))

    def intrin(res_ty, name, args):
        return llvm.call_intrinsic(res_ty, name, [_v(a) for a in args], [], [])

    def gload(addr, kind=I32, n=1, nt=False, scope=None, align=None):
        ty = kind.ir_type if n == 1 else vty(n, kind.ir_type)
        kw = {"alignment": align or (kind.width // 8) * n}
        if nt:
            kw["nontemporal"] = True
        if scope:
            kw["ordering"] = llvm.AtomicOrdering.monotonic
            kw["syncscope"] = scope
        res = llvm.LoadOp(ty, gptr(addr), **kw).result
        return kind(res) if n == 1 else fx.Vector(res, (n,), kind)

    def gstore(addr, val, nt=False, scope=None, align=None):
        v = _v(val)
        kw = {"alignment": align or tbytes(v.type)}
        if nt:
            kw["nontemporal"] = True
        if scope:
            kw["ordering"] = llvm.AtomicOrdering.monotonic
            kw["syncscope"] = scope
        llvm.StoreOp(v, gptr(addr), **kw)

    def stx_dev(addr, val):
        nb = tbytes(_v(val).type)
        if nb == 16:
            v = val.bitcast(I64)
            gstore(addr, v[0], scope="agent", align=8)
            gstore(addr + I64(8), v[1], scope="agent", align=8)
        elif nb == 8 and isinstance(val, fx.Vector):
            gstore(addr, val.bitcast(I64)[0], scope="agent", align=8)
        elif nb == 4 and isinstance(val, fx.Vector):
            gstore(addr, val.bitcast(I32)[0], scope="agent", align=4)
        elif nb == 2 and isinstance(val, fx.Vector):
            gstore(addr, val.bitcast(fx.Int16)[0], scope="agent", align=2)
        elif nb == 2 and not isinstance(val, fx.Vector):
            gstore(addr, val.bitcast(fx.Int16), scope="agent", align=2)
        else:
            gstore(addr, val, scope="agent", align=nb)

    def lload(off, kind=I32, n=1, align=None):
        ty = kind.ir_type if n == 1 else vty(n, kind.ir_type)
        res = llvm.LoadOp(
            ty, lptr(off), alignment=align or (kind.width // 8) * n
        ).result
        return kind(res) if n == 1 else fx.Vector(res, (n,), kind)

    def lstore(off, val, align=None):
        v = _v(val)
        llvm.StoreOp(v, lptr(off), alignment=align or tbytes(v.type))

    def atomic_add32(addr, val):
        return I32(
            llvm.AtomicRMWOp(
                llvm.AtomicBinOp.add,
                gptr(addr),
                _v(I32(val)),
                llvm.AtomicOrdering.monotonic,
                syncscope="agent",
                alignment=4,
            ).result
        )

    def gload_dev(addr, kind):
        halves = [gload(addr + I64(8 * h), I64, scope="agent") for h in range(2)]
        return fx.Vector.from_elements(halves, I64).bitcast(kind)

    def fence_release():
        llvm.fence(llvm.AtomicOrdering.release, syncscope="agent")

    def fence_acquire():
        llvm.fence(llvm.AtomicOrdering.acquire, syncscope="agent")

    def tdm_load(addr, lds_addr, rows, cols, row_stride):
        # One wave-level TDM load of a rows x cols bf16 tile (row_stride in elements).
        from flydsl.expr.rocdl import tdm_ops

        a = I64(addr)
        hi = (I32(a >> I64(32)) & I32(0x01FFFFFF)) | I32(-(1 << 31))
        g0 = [I32(1), I32(lds_addr), I32(a), hi]
        g1 = [1 << 16, cols << 16, rows << 16, cols << 16, rows, row_stride, 0, 0]
        desc = tdm_ops.TDMDescriptor2D(
            dgroup0=_v(fx.Vector.from_elements(g0, I32)),
            dgroup1=_v(fx.Vector.from_elements([I32(x) for x in g1], I32)),
        )
        tdm_ops.tensor_load_2d(desc)

    def tdm_wait():
        rocdl.s_wait_tensorcnt(0)

    def latomic_or(off, val):
        return I32(
            llvm.AtomicRMWOp(
                llvm.AtomicBinOp._or,
                lptr(off),
                _v(I32(val)),
                llvm.AtomicOrdering.monotonic,
                syncscope="workgroup",
                alignment=4,
            ).result
        )

    def wait_storecnt0():
        llvm.inline_asm(None, [], "s_wait_storecnt 0x0", "", has_side_effects=True)

    def wave_lds_fence():
        llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "", has_side_effects=True)
        intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])

    def sched_barrier():
        intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])

    def opaque_v(x):
        return I32(
            llvm.inline_asm(i32_ty(), [_v(I32(x))], "", "=v,0", has_side_effects=True)
        )

    def opaque_s(x):
        return I32(
            llvm.inline_asm(i32_ty(), [_v(I32(x))], "", "=s,0", has_side_effects=True)
        )

    def ufl(x):
        return I32(intrin(i32_ty(), "llvm.amdgcn.readfirstlane.i32", [I32(x)]))

    def ballot(p):
        return I32(intrin(i32_ty(), "llvm.amdgcn.ballot.i32", [p]))

    def mbcnt(m):
        return I32(intrin(i32_ty(), "llvm.amdgcn.mbcnt.lo", [m, I32(0)]))

    def popc(m):
        return I32(intrin(i32_ty(), "llvm.ctpop.i32", [m]))

    def lane_gather(v, src_lane):
        return I32(rocdl.ds_bpermute(T.i32, _v(I32(src_lane) * 4), _v(I32(v))))

    def shfl_up(v, delta, lane):
        src = fx.max(lane - I32(delta), I32(0))
        got = lane_gather(v, src)
        return (lane >= I32(delta)).select(got, I32(0))

    def wmma_bf16(a, b, c):
        r = rocdl.wmma_f32_16x16x32_bf16_(vty(8, T.f32), _v(a), _v(b), _v(c))
        return fx.Vector(r, (8,), F32)

    def wmma_fp4(a, sa, b, sb, c):
        r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(
            vty(8, T.f32),
            _v(a),
            _v(b),
            _v(c),
            _v(I32(sa)),
            _v(I32(sb)),
            fmtA=4,
            fmtB=0,
        )
        return fx.Vector(r, (8,), F32)

    def cvt_pk_fp8_w(old, a, b, hi):
        return I32(
            rocdl.cvt_pk_fp8_f32(i32_ty(), _v(F32(a)), _v(F32(b)), _v(I32(old)), hi)
        )

    def exp2f(x):
        return F32(intrin(F32.ir_type, "llvm.amdgcn.exp2.f32", [x]))

    def expf_ieee(x):
        return F32(intrin(F32.ir_type, "llvm.exp.f32", [x]))

    def rcpf(x):
        return F32(intrin(F32.ir_type, "llvm.amdgcn.rcp.f32", [x]))

    def rsqf(x):
        return F32(intrin(F32.ir_type, "llvm.amdgcn.rsq.f32", [x]))

    def situ_f32(g, u):
        eg = exp2f(abs(g) * F32(-0.7213475204444817))
        tg = (F32(1.0) - eg) * rcpf(F32(1.0) + eg)
        tg = (g < F32(0.0)).select(-tg, tg)
        sg = rcpf(F32(1.0) + exp2f(g * F32(-1.4426950408889634)))
        eu = exp2f(abs(u) * F32(-0.11541560327111707))
        tu = (F32(1.0) - eu) * rcpf(F32(1.0) + eu)
        tu = (u < F32(0.0)).select(-tu, tu)
        return F32(100.0) * tg * sg * tu

    def mxfp8_scale(amax):
        ai = (amax.bitcast(I32) + I32(0x200000)) & I32(0xFF800000)
        er = (ai >> 23) & I32(0xFF)
        code = fx.max(fx.min(er - I32(8), I32(254)), I32(0))
        inv = (
            (code == I32(254))
            .select(I32(0x00400000), (I32(254) - code) << 23)
            .bitcast(F32)
        )
        return code, inv

    def q8words(vals, inv):
        n = len(vals)
        cl = [fx.min(fx.max(vals[e] * inv, F32(-448.0)), F32(448.0)) for e in range(n)]
        out = []
        for k in range(n // 4):
            lo = cvt_pk_fp8_w(0, cl[4 * k], cl[4 * k + 1], False)
            out.append(cvt_pk_fp8_w(lo, cl[4 * k + 2], cl[4 * k + 3], True))
        return out

    return (
        flyc,
        fx,
        ASTRewriter,
        gpu,
        range_constexpr,
        F32,
        I32,
        I64,
        BF16,
        I8,
        gload,
        gload_dev,
        gstore,
        stx_dev,
        lload,
        lstore,
        lds_base,
        atomic_add32,
        fence_release,
        fence_acquire,
        tdm_load,
        tdm_wait,
        latomic_or,
        wait_storecnt0,
        wave_lds_fence,
        sched_barrier,
        opaque_v,
        opaque_s,
        ufl,
        ballot,
        mbcnt,
        popc,
        lane_gather,
        shfl_up,
        wmma_bf16,
        wmma_fp4,
        cvt_pk_fp8_w,
        expf_ieee,
        rcpf,
        rsqf,
        situ_f32,
        mxfp8_scale,
        q8words,
    )


def _make_stages(max_m: int, tune: int):
    (
        flyc,
        fx,
        ASTRewriter,
        gpu,
        range_constexpr,
        F32,
        I32,
        I64,
        BF16,
        I8,
        gload,
        gload_dev,
        gstore,
        stx_dev,
        lload,
        lstore,
        lds_base,
        atomic_add32,
        fence_release,
        fence_acquire,
        tdm_load,
        tdm_wait,
        latomic_or,
        wait_storecnt0,
        wave_lds_fence,
        sched_barrier,
        opaque_v,
        opaque_s,
        ufl,
        ballot,
        mbcnt,
        popc,
        lane_gather,
        shfl_up,
        wmma_bf16,
        wmma_fp4,
        cvt_pk_fp8_w,
        expf_ieee,
        rcpf,
        rsqf,
        situ_f32,
        mxfp8_scale,
        q8words,
    ) = _flydsl_helpers()

    MT_MAX = (max_m + 15) // 16
    NT_P = MT_MAX if tune else min(MT_MAX, 4)
    FRONT_KB = FRONT_KB_TUNED[max_m] if tune else 4
    W_NT = tune != 2
    MAX_NP = max_m * TOPK
    NW = (max_m + 31) // 32
    MSLOT = 2 if max_m <= 16 else (3 if max_m <= 32 else 5)

    lds = mono_lds_layout(max_m)
    O_RED = lds["front"]["red"][0]
    O_MASK, O_CNT, O_TBASE, O_PID, O_WTS, O_TINFO, O_TPK, O_NTILES = (
        lds["l3"][r][0]
        for r in ("mask", "cnt", "tbase", "pid", "wts", "tinfo", "tpk", "ntiles")
    )
    O_RCAND = lds["l2"]["rcand"][0]
    O_MQ, O_MQS = lds["l3"]["mq"][0], lds["l3"]["mqs"][0]
    O_TRED, O_TSS, O_TUP, O_TSD, O_TSSR, O_TROLE = (
        lds["tail"][r][0] for r in ("red", "ss", "up", "sd", "ssr", "role")
    )
    O_TW = lds["tail_tdm"]["tw"][0]

    def i64(x):
        return I64(x)

    def bf(x):
        return F32(x).to(BF16)

    def shx_f32(v, d):
        return v.shuffle_xor(d, 32)

    def lane_offs_fp4(ln, gugu):
        r = ln % 16
        rp = ((r < 8).select(2 * r, 2 * r - 15)) if gugu else r
        return i64(((ln // 16) * 16 + rp) * 16), i64(rp * 4)

    def lda_fp4(w, s, lo):
        return (
            gload(w + lo[0], I32, 4, nt=True),
            gload(w + i64(512) + lo[0], I32, 4, nt=True),
            gload(s + lo[1], I32, nt=True),
        )

    def avec_fp4(o):
        z = I32(0)
        return fx.Vector.from_elements(
            [o[0][e] for e in range(4)] + [o[1][e] for e in range(4)] + [z] * 8,
            I32,
        )

    def ug_unit(wb, sb, ks, tile):
        return (
            wb + i64(tile * W13_TS) + i64(ks) * 1024,
            sb + i64((tile // 2) * W13_KC + (tile % 2) * 64) + i64(ks) * 128,
        )

    def ldb_g(row, srow, ks, ln):
        p = row + i64(ks * 128) + i64((ln // 16) * 16)
        parts = [gload(p + i64(c * 32), I32, 4) for c in range(4)]
        return (
            fx.Vector.from_elements(
                [parts[c][e] for c in range(4) for e in range(4)], I32
            ),
            gload(srow + i64(ks * 4), I32, align=4),
        )

    def ldb_l(row_off, ks, ln):
        p = row_off + ks * 128 + (ln // 16) * 16
        parts = [lload(p + c * 32, I32, 4, align=16) for c in range(4)]
        return fx.Vector.from_elements(
            [parts[c][e] for c in range(4) for e in range(4)], I32
        )

    @ASTRewriter.transform
    def front_pass(
        x_ptr,
        w_sgu,
        w_gate,
        w_down,
        sh_act,
        rlog,
        x8,
        xs,
        lat_bf,
        emit_lat_bf,
        m_base,
        m_rows,
        b,
        t,
        w,
        ln,
        sm,
    ):
        if b < 236:
            is_sgu = b < 96
            is_gate = (b >= 96) & (b < 124)
            u_sgu = b
            u_gate = b - 96
            u_down = b - 124
            wb = is_sgu.select(w_sgu, is_gate.select(w_gate, w_down))
            r0_base = is_sgu.select(
                u_sgu * 16,
                is_gate.select(u_gate * 32, u_down * 32),
            )
            r1_base = is_sgu.select(
                SH_I + u_sgu * 16,
                is_gate.select(u_gate * 32 + 16, u_down * 32 + 16),
            )
            lane16 = ln % 16
            kgrp = ln // 16
            k_wave0 = w * 896
            zv16 = fx.Vector.filled(16, 0.0, BF16)

            def ld_w(ks):
                k_col = k_wave0 + ks * 32 + kgrp * 16
                p0 = wb + i64((r0_base + lane16) * H + k_col) * 2
                p1 = wb + i64((r1_base + lane16) * H + k_col) * 2
                return (
                    gload(p0, BF16, 16, nt=W_NT, align=16),
                    gload(p1, BF16, 16, nt=W_NT, align=16),
                )

            def ld_x(ks, mt):
                tok = mt * 16 + lane16
                tok_c = fx.min(tok, m_rows - 1)
                k_col = k_wave0 + ks * 32 + kgrp * 16
                xv = gload(x_ptr + i64(tok_c * H + k_col) * 2, BF16, 16, align=16)
                ok = tok < m_rows
                return fx.Vector.from_elements(
                    [ok.select(xv[j], zv16[j]) for j in range(16)], BF16
                )

            acc = [
                [fx.Vector.filled(8, 0.0, F32) for _ in range(2)] for _ in range(NT_P)
            ]
            KB = FRONT_KB
            rw = [ld_w(kk) for kk in range(KB)]
            rx = [[ld_x(kk, m_base + mt) for mt in range(NT_P)] for kk in range(KB)]
            sched_barrier()
            for j in range(28 // KB - 1):
                for kk in range_constexpr(KB):
                    ks = j * KB + kk
                    w0, w1 = rw[kk]
                    for mt in range_constexpr(NT_P):
                        acc[mt][0] = wmma_bf16(w0, rx[kk][mt], acc[mt][0])
                        acc[mt][1] = wmma_bf16(w1, rx[kk][mt], acc[mt][1])
                    rw[kk] = ld_w(ks + KB)
                    rx[kk] = [ld_x(ks + KB, m_base + mt) for mt in range(NT_P)]
                    sched_barrier()
            for kk in range_constexpr(KB):
                w0, w1 = rw[kk]
                for mt in range_constexpr(NT_P):
                    acc[mt][0] = wmma_bf16(w0, rx[kk][mt], acc[mt][0])
                    acc[mt][1] = wmma_bf16(w1, rx[kk][mt], acc[mt][1])

            for mt in range_constexpr(NT_P):
                if (m_base + mt) * 16 < m_rows:
                    base_w = sm + O_RED + ((w * 16 + lane16) * 36) * 4
                    lstore(
                        base_w + (kgrp * 8) * 4,
                        fx.Vector.from_elements([acc[mt][0][i] for i in range(4)], F32),
                        align=16,
                    )
                    lstore(
                        base_w + (kgrp * 8 + 4) * 4,
                        fx.Vector.from_elements(
                            [acc[mt][0][i] for i in range(4, 8)], F32
                        ),
                        align=16,
                    )
                    lstore(
                        base_w + (16 + kgrp * 8) * 4,
                        fx.Vector.from_elements([acc[mt][1][i] for i in range(4)], F32),
                        align=16,
                    )
                    lstore(
                        base_w + (16 + kgrp * 8 + 4) * 4,
                        fx.Vector.from_elements(
                            [acc[mt][1][i] for i in range(4, 8)], F32
                        ),
                        align=16,
                    )
                    gpu.barrier()
                    tok_e = 2 * w + kgrp
                    row_e = (m_base + mt) * 16 + tok_e
                    c_e = lane16
                    if is_sgu:
                        ga = F32(0.0)
                        ua = F32(0.0)
                        for ww in range_constexpr(8):
                            p_l = sm + O_RED + ((ww * 16 + tok_e) * 36) * 4
                            ga = ga + lload(p_l + c_e * 4, F32)
                            ua = ua + lload(p_l + (16 + c_e) * 4, F32)
                        if row_e < m_rows:
                            sv = bf(situ_f32(bf(ga).to(F32), bf(ua).to(F32)))
                            stx_dev(
                                sh_act + i64(row_e * SH_I + u_sgu * 16 + c_e) * 2,
                                sv,
                            )
                    else:
                        va = F32(0.0)
                        vb = F32(0.0)
                        for ww in range_constexpr(8):
                            p_l = sm + O_RED + ((ww * 16 + tok_e) * 36 + 2 * c_e) * 4
                            pr = lload(p_l, F32, 2, align=8)
                            va = va + pr[0]
                            vb = vb + pr[1]
                        if is_gate:
                            if row_e < m_rows:
                                stx_dev(
                                    rlog + i64(row_e * NE + u_gate * 32 + 2 * c_e) * 4,
                                    fx.Vector.from_elements([va, vb], F32),
                                )
                        else:
                            bfa = bf(va)
                            bfb = bf(vb)
                            fa = bfa.to(F32)
                            fb = bfb.to(F32)
                            am = fx.max(abs(fa), abs(fb))
                            for sh in (8, 4, 2, 1):
                                am = fx.max(am, shx_f32(am, sh))
                            code, inv = mxfp8_scale(am)
                            ca = fx.min(fx.max(fa * inv, F32(-448.0)), F32(448.0))
                            cb = fx.min(fx.max(fb * inv, F32(-448.0)), F32(448.0))
                            cn0 = shx_f32(ca, 1)
                            cn1 = shx_f32(cb, 1)
                            lo_w = cvt_pk_fp8_w(0, ca, cb, False)
                            pk_w = cvt_pk_fp8_w(lo_w, cn0, cn1, True)
                            if row_e < m_rows:
                                if fx.const_expr(emit_lat_bf):
                                    stx_dev(
                                        lat_bf
                                        + i64(row_e * LAT + u_down * 32 + 2 * c_e) * 2,
                                        fx.Vector.from_elements([bfa, bfb], BF16),
                                    )
                                if (c_e & 1) == 0:
                                    stx_dev(
                                        x8 + i64(row_e * LAT + u_down * 32 + 2 * c_e),
                                        pk_w,
                                    )
                                if c_e == 0:
                                    stx_dev(
                                        xs + i64(row_e * (LAT // 32) + u_down),
                                        code.to(I8),
                                    )
                    gpu.barrier()

    @ASTRewriter.transform
    def stage_front(
        x_ptr,
        w_sgu,
        w_gate,
        w_down,
        sh_act,
        rlog,
        x8,
        xs,
        lat_bf,
        emit_lat_bf,
        m_rows,
        b,
        t,
        w,
        ln,
        sm,
    ):
        # Passes of up to 4 M-tiles keep the front at 0 spills for every bucket.
        front_pass(
            x_ptr,
            w_sgu,
            w_gate,
            w_down,
            sh_act,
            rlog,
            x8,
            xs,
            lat_bf,
            emit_lat_bf,
            0,
            m_rows,
            b,
            t,
            w,
            ln,
            sm,
        )
        for pass_m in range_constexpr(1, (MT_MAX + NT_P - 1) // NT_P):
            if pass_m * NT_P * 16 < m_rows:
                front_pass(
                    x_ptr,
                    w_sgu,
                    w_gate,
                    w_down,
                    sh_act,
                    rlog,
                    x8,
                    xs,
                    lat_bf,
                    emit_lat_bf,
                    pass_m * NT_P,
                    m_rows,
                    b,
                    t,
                    w,
                    ln,
                    sm,
                )

    @ASTRewriter.transform
    def stage_route(rlog, b_gate, topk_ids, topk_wts, m_rows, b, w, ln, sm):
        # Every CTA routes all rows into LDS (wave w: rows rp * 8 + w); CTA 0 publishes.
        for rp in range((m_rows + 7) // 8):
            row = rp * 8 + w
            if row < m_rows:
                per = NE // 32
                keys = []
                sigs = []
                for i in range_constexpr(per):
                    e = i * 32 + ln
                    lg = gload(rlog + i64(row * NE + e) * 4, F32)
                    bi = gload(b_gate + i64(e) * 4, F32)
                    sg = F32(1.0) / (F32(1.0) + expf_ieee(-lg))
                    sc = sg + bi
                    ok_f = sc == sc
                    sc_clean = ok_f.select(sc, F32(-3.0e38))
                    sg_clean = (sg == sg).select(sg, F32(0.0))
                    bits = fx.Uint32(sc_clean.bitcast(I32))
                    k32 = ((sc_clean.bitcast(I32) >> 31) != 0).select(
                        ~bits, bits ^ fx.Uint32(0x80000000)
                    )
                    keys.append(k32)
                    sigs.append(sg_clean)

                lm = keys[0]
                for i in range_constexpr(1, per):
                    lm = (keys[i] > lm).select(keys[i], lm)
                t0 = fx.Uint32(0)
                for bit in range_constexpr(31, -1, -1):
                    cand = t0 | fx.Uint32(1 << bit)
                    t0 = (popc(ballot(lm >= cand)) >= TOPK).select(cand, t0)

                n_c = I32(0)
                for i in range_constexpr(per):
                    n_c = n_c + popc(ballot(keys[i] >= t0))

                wbase = sm + O_RCAND + w * (64 * 16)
                if n_c <= 64:
                    cbefore = I32(0)
                    for i in range_constexpr(per):
                        hit = keys[i] >= t0
                        cb = ballot(hit)
                        pos = cbefore + mbcnt(cb)
                        if hit:
                            lstore(wbase + pos * 4, keys[i].bitcast(I32))
                            lstore(wbase + 256 + pos * 4, I32(i * 32 + ln))
                            lstore(wbase + 512 + pos * 4, sigs[i])
                        cbefore = cbefore + popc(cb)
                    wave_lds_fence()
                    for pass2 in range_constexpr(2):
                        idx = ln + 32 * pass2
                        valid = idx < n_c
                        idx_c = fx.min(idx, fx.max(n_c - 1, I32(0)))
                        mk = fx.Uint32(lload(wbase + idx_c * 4, I32))
                        me = lload(wbase + 256 + idx_c * 4, I32)
                        ms = lload(wbase + 512 + idx_c * 4, F32)
                        rk = I32(0)
                        for j in range(n_c):
                            ok_j = fx.Uint32(lload(wbase + j * 4, I32))
                            oe_j = lload(wbase + 256 + j * 4, I32)
                            before = (ok_j > mk) | ((ok_j == mk) & (oe_j < me))
                            rk = rk + before.select(I32(1), I32(0))
                        if valid & (rk < TOPK):
                            lstore(sm + O_PID + (row * TOPK + rk) * 4, me)
                            if b == 0:
                                stx_dev(topk_ids + i64(row * TOPK + rk) * 4, me)
                            lstore(wbase + 768 + rk * 4, ms)
                else:
                    th = fx.Uint32(0)
                    for bit in range_constexpr(31, -1, -1):
                        cand = th | fx.Uint32(1 << bit)
                        cnt_ge = I32(0)
                        for i in range_constexpr(per):
                            cnt_ge = cnt_ge + popc(ballot(keys[i] >= cand))
                        th = (cnt_ge >= TOPK).select(cand, th)
                    n_gt = I32(0)
                    for i in range_constexpr(per):
                        n_gt = n_gt + popc(ballot(keys[i] > th))
                    need = I32(TOPK) - n_gt
                    eq_before = I32(0)
                    sel_before = I32(0)
                    for i in range_constexpr(per):
                        eqb = ballot(keys[i] == th)
                        eq_rk = eq_before + mbcnt(eqb)
                        sel = (keys[i] > th) | ((keys[i] == th) & (eq_rk < need))
                        selb = ballot(sel)
                        pos = sel_before + mbcnt(selb)
                        if sel:
                            lstore(wbase + pos * 4, keys[i].bitcast(I32))
                            lstore(wbase + 256 + pos * 4, I32(i * 32 + ln))
                            lstore(wbase + 512 + pos * 4, sigs[i])
                        eq_before = eq_before + popc(eqb)
                        sel_before = sel_before + popc(selb)
                    wave_lds_fence()
                    q = fx.min(ln, I32(TOPK - 1))
                    mk = fx.Uint32(lload(wbase + q * 4, I32))
                    me = lload(wbase + 256 + q * 4, I32)
                    ms = lload(wbase + 512 + q * 4, F32)
                    rk = I32(0)
                    for j in range_constexpr(TOPK):
                        ok_j = fx.Uint32(lload(wbase + j * 4, I32))
                        oe_j = lload(wbase + 256 + j * 4, I32)
                        before = (ok_j > mk) | ((ok_j == mk) & (oe_j < me))
                        rk = rk + before.select(I32(1), I32(0))
                    if ln < TOPK:
                        lstore(sm + O_PID + (row * TOPK + rk) * 4, me)
                        if b == 0:
                            stx_dev(topk_ids + i64(row * TOPK + rk) * 4, me)
                        lstore(wbase + 768 + rk * 4, ms)

                wave_lds_fence()
                my_s = (ln < TOPK).select(
                    lload(wbase + 768 + fx.min(ln, I32(TOPK - 1)) * 4, F32),
                    F32(0.0),
                )
                wsum = my_s
                for sh in (8, 4, 2, 1):
                    wsum = wsum + shx_f32(wsum, sh)
                if ln < TOPK:
                    wn = my_s / (wsum + F32(1.0e-20))
                    lstore(sm + O_WTS + (row * TOPK + ln) * 4, wn)
                    if b == 0:
                        stx_dev(topk_wts + i64(row * TOPK + ln) * 4, wn)
        gpu.barrier()

    @ASTRewriter.transform
    def stage_sd(
        sh_act,
        w_sdown,
        out_ptr,
        sd_part,
        ga,
        gb,
        stash_a,
        can_stash,
        red,
        w_pre,
        m_rows,
        b,
        w,
        ln,
        sm,
    ):
        # shared_down for 16-column groups ga, gb: 6 WMMA_BF16 K-steps x 8 waves.
        lane16 = ln % 16
        kgrp = ln // 16
        k_wave0 = w * 192
        zv16 = fx.Vector.filled(16, 0.0, BF16)
        w_tiles = w_pre
        if fx.const_expr(w_pre is None):
            w_tiles = [
                (
                    gload(
                        w_sdown
                        + i64((ga * 16 + lane16) * SH_I + k_wave0 + ks * 32 + kgrp * 16)
                        * 2,
                        BF16,
                        16,
                        nt=W_NT,
                        align=16,
                    ),
                    gload(
                        w_sdown
                        + i64((gb * 16 + lane16) * SH_I + k_wave0 + ks * 32 + kgrp * 16)
                        * 2,
                        BF16,
                        16,
                        nt=W_NT,
                        align=16,
                    ),
                )
                for ks in range(6)
            ]
        sched_barrier()
        for mt in range((m_rows + 15) // 16):
            acc0 = fx.Vector.filled(8, 0.0, F32)
            acc1 = fx.Vector.filled(8, 0.0, F32)
            tok = mt * 16 + lane16
            tok_c = fx.min(tok, m_rows - 1)
            ok = tok < m_rows
            for ks in range_constexpr(6):
                xv = gload(
                    sh_act + i64(tok_c * SH_I + k_wave0 + ks * 32 + kgrp * 16) * 2,
                    BF16,
                    16,
                    align=16,
                )
                xb = fx.Vector.from_elements(
                    [ok.select(xv[j], zv16[j]) for j in range(16)], BF16
                )
                acc0 = wmma_bf16(w_tiles[ks][0], xb, acc0)
                acc1 = wmma_bf16(w_tiles[ks][1], xb, acc1)
            base_w = sm + red + ((w * 16 + lane16) * 36) * 4
            lstore(
                base_w + (kgrp * 8) * 4,
                fx.Vector.from_elements([acc0[i] for i in range(4)], F32),
                align=16,
            )
            lstore(
                base_w + (kgrp * 8 + 4) * 4,
                fx.Vector.from_elements([acc0[i] for i in range(4, 8)], F32),
                align=16,
            )
            lstore(
                base_w + (16 + kgrp * 8) * 4,
                fx.Vector.from_elements([acc1[i] for i in range(4)], F32),
                align=16,
            )
            lstore(
                base_w + (16 + kgrp * 8 + 4) * 4,
                fx.Vector.from_elements([acc1[i] for i in range(4, 8)], F32),
                align=16,
            )
            gpu.barrier()
            tok_e = 2 * w + kgrp
            row_e = mt * 16 + tok_e
            c_e = lane16
            va = F32(0.0)
            vb = F32(0.0)
            for ww in range_constexpr(8):
                p_l = sm + red + ((ww * 16 + tok_e) * 36) * 4
                va = va + lload(p_l + c_e * 4, F32)
                vb = vb + lload(p_l + (16 + c_e) * 4, F32)
            if row_e < m_rows:
                stx_dev(out_ptr + i64(row_e * H + gb * 16 + c_e) * 2, bf(vb))
                if fx.const_expr(can_stash):
                    if stash_a:
                        sda = bf(va).to(F32)
                        lstore(sm + O_TSD + (row_e * 16 + c_e) * 4, sda)
                        stx_dev(
                            sd_part
                            + i64(((b // 2) * MAX_M_CAP + row_e) * 16 + c_e) * 4,
                            sda,
                        )
                    else:
                        stx_dev(out_ptr + i64(row_e * H + ga * 16 + c_e) * 2, bf(va))
                else:
                    stx_dev(out_ptr + i64(row_e * H + ga * 16 + c_e) * 2, bf(va))
            gpu.barrier()

    @ASTRewriter.transform
    def moe_union(topk_ids, topk_wts, in_lds, m_rows, t, w, ln, sm):
        # in_lds: stage_route already left ids / weights in O_PID / O_WTS of this CTA.
        np_cur = m_rows * TOPK
        for k in range_constexpr((NE * NW + 255) // 256):
            idx = t + 256 * k
            if idx < NE * NW:
                lstore(sm + O_MASK + idx * 4, I32(0))
        if fx.const_expr(not in_lds):
            for k in range_constexpr((MAX_NP + 255) // 256):
                p = t + 256 * k
                if p < np_cur:
                    lstore(sm + O_PID + p * 4, gload(topk_ids + i64(p) * 4, I32))
                    lstore(sm + O_WTS + p * 4, gload(topk_wts + i64(p) * 4, F32))
        gpu.barrier()
        for k in range_constexpr((MAX_NP + 255) // 256):
            p = t + 256 * k
            if p < np_cur:
                e = lload(sm + O_PID + p * 4, I32)
                m = p // TOPK
                latomic_or(
                    sm + O_MASK + (e * NW + (m // 32)) * 4,
                    I32(1) << (m % 32),
                )
        gpu.barrier()
        for k in range_constexpr(4):
            e = t + 256 * k
            if e < NE:
                ce = I32(0)
                for ww in range_constexpr(NW):
                    ce = ce + popc(lload(sm + O_MASK + (e * NW + ww) * 4, I32))
                lstore(sm + O_CNT + e * 4, ce)
                lstore(sm + O_TBASE + e * 4, (ce + 15) // 16)
        gpu.barrier()
        if w == 0:
            running = I32(0)
            nts = [lload(sm + O_TBASE + (cc * 32 + ln) * 4, I32) for cc in range(28)]
            for cc in range_constexpr(28):
                e = cc * 32 + ln
                v = nts[cc]
                if fx.const_expr(max_m <= 16):
                    has = v > 0
                    m_b = ballot(has)
                    lstore(sm + O_TBASE + e * 4, running + mbcnt(m_b))
                    running = running + popc(m_b)
                else:
                    inc = v
                    for dl in (1, 2, 4, 8, 16):
                        inc = inc + shfl_up(inc, dl, ln)
                    lstore(sm + O_TBASE + e * 4, running + inc - v)
                    running = running + lane_gather(inc, I32(31))
            if ln == 0:
                lstore(sm + O_NTILES, running)
        gpu.barrier()
        for k in range_constexpr(4):
            e = t + 256 * k
            if e < NE:
                ce = lload(sm + O_CNT + e * 4, I32)
                tb = lload(sm + O_TBASE + e * 4, I32)
                nt = (ce + 15) // 16
                for j in range(nt):
                    cnt_j = fx.min(ce - 16 * j, I32(16))
                    lstore(sm + O_TINFO + (tb + j) * 4, (cnt_j << 16) | e)
        gpu.barrier()
        for k in range_constexpr((MAX_NP + 255) // 256):
            p = t + 256 * k
            if p < np_cur:
                e = lload(sm + O_PID + p * 4, I32)
                tb = lload(sm + O_TBASE + e * 4, I32)
                m = p // TOPK
                rk = I32(0)
                for ww in range_constexpr(NW):
                    mw = lload(sm + O_MASK + (e * NW + ww) * 4, I32)
                    full = m >= (ww + 1) * 32
                    part = (m >= ww * 32) & (~full)
                    low_m = (
                        I32(1) << fx.max(fx.min(m - ww * 32, I32(31)), I32(0))
                    ) - I32(1)
                    sel_m = full.select(mw, part.select(mw & low_m, I32(0)))
                    rk = rk + popc(sel_m)
                dst = (tb + (rk // 16)) * 16 + (rk % 16)
                lstore(sm + O_TPK + dst * 4, p)
        gpu.barrier()

    def ug_ring_init(wb, sb, lo, xrow, srow, ln, KB):
        ra = [None] * (4 * KB)
        rb = []
        for k0 in range(0, KB, 2):
            for tile in range(4):
                for kk in (k0, k0 + 1):
                    ra[kk * 4 + tile] = lda_fp4(*ug_unit(wb, sb, kk, tile), lo)
            rb = rb + [ldb_g(xrow, srow, k0, ln), ldb_g(xrow, srow, k0 + 1, ln)]
            sched_barrier()
        return ra, rb

    def ug_refill2(ra, wb, sb, lo, k1, kk, KB):
        na = {}
        for tile in range(4):
            for d in (1, 0):
                na[(kk - d) * 4 + tile] = lda_fp4(*ug_unit(wb, sb, k1 - d, tile), lo)
        return [na.get(idx, ra[idx]) for idx in range(4 * KB)]

    @ASTRewriter.transform
    def moe_ug(w13, s13, x8, xs, mid8, midc, b, w, ln, sm):
        tl = ln % 16
        lo = lane_offs_fp4(ln, True)
        ntiles = ufl(lload(sm + O_NTILES, I32))
        U = ntiles * NUG
        STRIPE = max_m > 32
        wu = I32(0)
        nit = I32(0)
        if fx.const_expr(STRIPE):
            nit = (U - (w * CTAS + b) + 8 * CTAS - 1) // (8 * CTAS)
        else:
            u0 = ufl((b * U) // CTAS)
            u1 = ufl(((b + 1) * U) // CTAS)
            wu = u0 + w
            nit = (u1 - wu + 7) // 8

        for it in range(fx.max(nit, I32(0))):
            wv = (it * 8 + w) * CTAS + b if STRIPE else wu + it * 8
            ui = wv // NUG
            g = wv % NUG
            tinfo = lload(sm + O_TINFO + ui * 4, I32)
            e = tinfo & 0xFFFF
            n = (tinfo >> 16) & 0xFF
            pk = lload(
                sm + O_TPK + (ui * MAXTOK + (tl < n).select(tl, I32(0))) * 4,
                I32,
            )
            row = pk // TOPK
            xrow = x8 + i64(row) * LAT
            srow = xs + i64(row) * (LAT // 32)
            ex = i64(e)
            wb = w13 + ex * W13_E + i64(g) * (4 * W13_TS)
            sb = s13 + ex * S13_E + i64(g) * (2 * W13_KC)

            KB = 4
            ra, rb = ug_ring_init(wb, sb, lo, xrow, srow, ln, KB)

            acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
            for j in range(UGU_K // KB - 1):
                for kk in range_constexpr(KB):
                    ks = j * KB + kk
                    bq = rb[kk]
                    acc = [
                        wmma_fp4(
                            avec_fp4(ra[kk * 4 + tile]),
                            ra[kk * 4 + tile][2],
                            bq[0],
                            bq[1],
                            acc[tile],
                        )
                        for tile in range(4)
                    ]
                    if kk % 2 == 1:
                        k1 = ks + KB
                        ra = ug_refill2(ra, wb, sb, lo, k1, kk, KB)
                        rb = (
                            rb[: kk - 1]
                            + [
                                ldb_g(xrow, srow, k1 - 1, ln),
                                ldb_g(xrow, srow, k1, ln),
                            ]
                            + rb[kk + 1 :]
                        )
                    sched_barrier()
            for kk in range_constexpr(KB):
                bq = rb[kk]
                acc = [
                    wmma_fp4(
                        avec_fp4(ra[kk * 4 + tile]),
                        ra[kk * 4 + tile][2],
                        bq[0],
                        bq[1],
                        acc[tile],
                    )
                    for tile in range(4)
                ]

            vals = []
            am = F32(0.0)
            for tile in range_constexpr(4):
                for i in range_constexpr(8):
                    gv = acc[tile][i]
                    uv = shx_f32(gv, 16)
                    xv = situ_f32(gv, uv)
                    vals.append(xv)
                    am = fx.max(am, abs(xv))
            if ln < n:
                code, inv = mxfp8_scale(am)
                words = q8words(vals, inv)
                mrow = mid8 + (i64(ui) * MAXTOK + i64(ln)) * MROW
                stx_dev(
                    mrow + i64(g * 32),
                    fx.Vector.from_elements(words[:4], I32),
                )
                stx_dev(
                    mrow + i64(g * 32 + 16),
                    fx.Vector.from_elements(words[4:], I32),
                )
                crow = midc + (i64(ui) * MAXTOK + i64(ln)) * CROW
                stx_dev(crow + i64(g), code.to(I8))

    @ASTRewriter.transform
    def moe_dn_stage(mid8, midc, b, t, sm):
        ntiles = ufl(lload(sm + O_NTILES, I32))
        Ud = ntiles * NDN
        d0 = ufl((b * Ud) // CTAS)
        x0 = d0 // NDN
        nch = MAXTOK * MROW // 16
        pend = []
        for sl in range_constexpr(MSLOT):
            ui = fx.min(x0 + sl, fx.max(ntiles - 1, I32(0)))
            tinfo = lload(sm + O_TINFO + ui * 4, I32)
            n = (tinfo >> 16) & 0xFF
            for k in range_constexpr((nch + 255) // 256):
                i = fx.min(t + 256 * k, I32(nch - 1))
                tok = i // (MROW // 16)
                cc = i % (MROW // 16)
                v = gload(
                    mid8 + (i64(ui) * MAXTOK + i64(tok)) * MROW + i64(cc * 16),
                    I32,
                    4,
                )
                m = (tok < n).select(I32(-1), I32(0))
                pend.append((sm + O_MQ + (sl * MAXTOK + tok) * MROW + cc * 16, v, m))
            tok_c = fx.min(t, I32(MAXTOK * 6 - 1)) // 6
            cc_c = fx.min(t, I32(MAXTOK * 6 - 1)) % 6
            cv = gload(
                midc + (i64(ui) * MAXTOK + i64(tok_c)) * CROW + i64(cc_c * 4),
                I32,
                align=4,
            )
            pend.append(
                (
                    sm + O_MQS + ((sl * MAXTOK + tok_c) * 6 + cc_c) * 4,
                    cv,
                    tok_c < n,
                )
            )
        for dst, v, m in pend:
            if fx.const_expr(isinstance(v, fx.Vector)):
                lstore(
                    dst,
                    fx.Vector.from_elements([v[j] & m for j in range(4)], I32),
                    align=16,
                )
            else:
                lstore(dst, m.select(v, I32(0x7F7F7F7F)))
        gpu.barrier()

    @ASTRewriter.transform
    def moe_dn(w2, s2, mout, b, w, ln, sm):
        tl = ln % 16
        lo = lane_offs_fp4(ln, False)
        ntiles = ufl(lload(sm + O_NTILES, I32))
        Ud = ntiles * NDN
        d0 = ufl((b * Ud) // CTAS)
        d1 = ufl(((b + 1) * Ud) // CTAS)
        x0 = d0 // NDN
        wt0 = d0 + (w * (d1 - d0)) // 8
        wt1 = d0 + ((w + 1) * (d1 - d0)) // 8
        last = fx.max(wt1 - 1, wt0)
        d1_m1 = fx.max(d1 - 1, I32(0))
        uiA = fx.min(wt0, d1_m1) // NDN
        uiB = fx.min(last, d1_m1) // NDN

        def bset(ui):
            sl = fx.max(fx.min(ui - x0, I32(MSLOT - 1)), I32(0))
            mrow = sm + O_MQ + (sl * MAXTOK + tl) * MROW
            return [
                (
                    ldb_l(mrow, ks, ln),
                    lload(sm + O_MQS + ((sl * MAXTOK + tl) * 6 + ks) * 4, I32),
                )
                for ks in range(DNU)
            ]

        def stinfo(tile, ts_v, te_v):
            tc = fx.min(fx.min(tile, fx.max(te_v - 1, ts_v)), d1_m1)
            ui = tc // NDN
            tt = tc % NDN
            tinfo = lload(sm + O_TINFO + ui * 4, I32)
            return tile, ui, tt, tinfo & 0xFFFF, (tinfo >> 16) & 0xFF

        def ld_dn(inf):
            _, _, tt, e, _ = inf
            ex = i64(e)
            wb = w2 + ex * W2_E + i64(tt) * W2_TS
            sb = s2 + ex * S2_E + i64(tt // 2) * W2_KC + i64(tt % 2) * 64
            return [
                lda_fp4(wb + i64(ks * 1024), sb + i64(ks * 128), lo)
                for ks in range(DNU)
            ]

        bnd = (uiA + 1) * NDN
        nseg = (uiB != uiA).select(I32(2), I32(1))
        for s in range(nseg):
            ts = (s == 0).select(wt0, fx.max(bnd, wt0))
            te = (s == 0).select(fx.min(wt1, bnd), wt1)
            if te > ts:
                B = bset((s == 0).select(uiA, uiB))
                cur_i = stinfo(ts, ts, te)
                cur_a = ld_dn(cur_i)
                sched_barrier()
                for j in range(te - ts):
                    nxt_i = stinfo(ts + j + 1, ts, te)
                    nxt_a = ld_dn(nxt_i)
                    sched_barrier()
                    tile, ui, tt, _, n = cur_i
                    acc = fx.Vector.filled(8, 0.0, F32)
                    for ks in range_constexpr(DNU):
                        bv, sb_v = B[ks]
                        aq = cur_a[ks]
                        acc = wmma_fp4(avec_fp4(aq), aq[2], bv, sb_v, acc)
                    cur_i = nxt_i
                    cur_a = nxt_a
                    if (tile < te) & (tl < n):
                        pk = lload(sm + O_TPK + (ui * MAXTOK + tl) * 4, I32)
                        wt = lload(sm + O_WTS + pk * 4, F32)
                        op = mout + (i64(pk) * LAT + i64(tt * 16 + (ln // 16) * 8)) * 2
                        ov = [bf(acc[jj] * wt) for jj in range(8)]
                        stx_dev(op, fx.Vector.from_elements(ov, BF16))

    @ASTRewriter.transform
    def dn_combine(mout, lat_bf, tick_dn, m_rows, b, t, sm):
        # Thread t adds this CTA's tile count for group t; the last add sums the picks.
        wait_storecnt0()
        gpu.barrier()
        fence_release()
        ntiles = ufl(lload(sm + O_NTILES, I32))
        Ud = ntiles * NDN
        d0 = ufl((b * Ud) // CTAS)
        d1 = ufl(((b + 1) * Ud) // CTAS)
        g = fx.min(t, I32(NDN - 1))
        n_g = (d1 - g + (NDN - 1)) // NDN - (d0 - g + (NDN - 1)) // NDN
        if (t < NDN) & (n_g > 0):
            old = atomic_add32(tick_dn + i64(g * 4), n_g)
            if old + n_g == ntiles:
                fence_acquire()
                for row in range(m_rows):
                    pb = mout + i64(row * TOPK * LAT + g * 16) * 2
                    pv = [gload_dev(pb + i64(h * 16), BF16) for h in range(2)]
                    acc = [pv[j // 8][j % 8].to(F32) for j in range(16)]
                    for k in range_constexpr(1, TOPK):
                        pk_a = pb + i64(k * LAT * 2)
                        pv = [gload_dev(pk_a + i64(h * 16), BF16) for h in range(2)]
                        acc = [acc[j] + pv[j // 8][j % 8].to(F32) for j in range(16)]
                    lp = lat_bf + i64(row * LAT + g * 16) * 2
                    for h in range_constexpr(2):
                        stx_dev(
                            lp + i64(h * 16),
                            fx.Vector.from_elements(
                                [bf(acc[h * 8 + j]) for j in range(8)], BF16
                            ),
                        )
                atomic_add32(tick_dn + i64(g * 4), I32(0) - ntiles)

    @ASTRewriter.transform
    def stage_tail(
        lat_bf,
        sh_act,
        w_sdown,
        w_lnorm,
        w_up,
        out_ptr,
        up_part,
        sd_part,
        ss_part,
        tick_up,
        fold_sd,
        split_norm,
        norm_eps,
        shard_start,
        m_rows,
        b,
        t,
        w,
        ln,
        sm,
    ):
        # 112 N-tiles of 16 cols x 2 K-halves of 1792; a ticket joins the two halves.
        if b < 2 * NTAIL:
            nt = b // 2
            kh = b % 2
            lane16 = ln % 16
            kgrp = ln // 16
            tok_e = 2 * w + kgrp
            c_e = lane16
            k_wave0 = kh * (LAT // 2) + w * 224
            zv16 = fx.Vector.filled(16, 0.0, BF16)

            def ld_lat(tok_c, ks):
                return gload(
                    lat_bf + i64(tok_c * LAT + k_wave0 + ks * 32 + kgrp * 16) * 2,
                    BF16,
                    16,
                    align=16,
                )

            def ld_up():
                w_t = [
                    gload(
                        w_up
                        + i64((nt * 16 + lane16) * LAT + k_wave0 + ks * 32 + kgrp * 16)
                        * 2,
                        BF16,
                        16,
                        nt=W_NT,
                        align=16,
                    )
                    for ks in range(7)
                ]
                nw_t = [
                    gload(
                        w_lnorm + i64(k_wave0 + ks * 32 + kgrp * 16) * 2,
                        BF16,
                        16,
                        align=16,
                    )
                    for ks in range(7)
                ]
                return w_t, nw_t

            tw = sm + O_TW + ufl(w) * TDM_WAVE_BYTES
            wk = ufl(w)
            up_w = []
            if fx.const_expr(0 < tune < 4):
                up_w = ld_up()
            if fx.const_expr(tune == 4 and not fold_sd):
                tdm_load(
                    w_up + i64(nt * 16 * LAT + kh * (LAT // 2) + wk * 224) * 2,
                    tw,
                    16,
                    224,
                    LAT,
                )
            if fx.const_expr(fold_sd):
                # K-half 0 holds its shard group; the 336 others go 1 / 2 per K-half.
                g_sh = shard_start // 16
                ja = NTAIL + nt
                jb = (kh == 0).select(nt, 2 * NTAIL + nt)
                ga = (kh == 0).select(g_sh + nt, (ja < g_sh).select(ja, ja + NTAIL))
                gb = (jb < g_sh).select(jb, jb + NTAIL)
                sd_pre = None
                if fx.const_expr(tune == 4):
                    # Wave w stages its K slice of both sd tiles in LDS, reused for up.
                    for h, g in enumerate((ga, gb)):
                        tdm_load(
                            w_sdown + i64(g * 16 * SH_I + wk * 192) * 2,
                            tw + h * (TDM_WAVE_BYTES // 2),
                            16,
                            192,
                            SH_I,
                        )
                    tdm_wait()
                    sd_pre = [
                        tuple(
                            lload(
                                tw
                                + h * (TDM_WAVE_BYTES // 2)
                                + lane16 * 384
                                + (ks * 32 + kgrp * 16) * 2,
                                BF16,
                                16,
                                align=16,
                            )
                            for h in range(2)
                        )
                        for ks in range(6)
                    ]
                    wave_lds_fence()
                    tdm_load(
                        w_up + i64(nt * 16 * LAT + kh * (LAT // 2) + wk * 224) * 2,
                        tw,
                        16,
                        224,
                        LAT,
                    )
                stage_sd(
                    sh_act,
                    w_sdown,
                    out_ptr,
                    sd_part,
                    ga,
                    gb,
                    kh == 0,
                    True,
                    O_TRED,
                    sd_pre,
                    m_rows,
                    b,
                    w,
                    ln,
                    sm,
                )

            if fx.const_expr(not split_norm):
                # Production norm: each CTA first sums lat^2 over whole rows.
                for pmt in range((m_rows + 15) // 16):
                    ptok = fx.min(pmt * 16 + lane16, m_rows - 1)
                    pss = F32(0.0)
                    if fx.const_expr(tune >= 3):
                        plvs = [
                            gload(
                                lat_bf + i64(ptok * LAT + tok_e * 224 + ks * 16) * 2,
                                BF16,
                                16,
                                align=16,
                            )
                            for ks in range(14)
                        ]
                        sched_barrier()
                        for ks in range_constexpr(14):
                            for j in range_constexpr(16):
                                pf = plvs[ks][j].to(F32)
                                pss = pss + pf * pf
                    else:
                        for ks in range_constexpr(14):
                            plv = gload(
                                lat_bf + i64(ptok * LAT + tok_e * 224 + ks * 16) * 2,
                                BF16,
                                16,
                                align=16,
                            )
                            for j in range_constexpr(16):
                                pss = pss + plv[j].to(F32) * plv[j].to(F32)
                    pss = pss + shx_f32(pss, 16)
                    if ln < 16:
                        lstore(sm + O_TSS + (w * 16 + lane16) * 4, pss)
                    gpu.barrier()
                    psum = F32(0.0)
                    for ww in range_constexpr(8):
                        psum = psum + lload(sm + O_TSS + (ww * 16 + tok_e) * 4, F32)
                    if c_e == 0:
                        lstore(
                            sm + O_TSSR + (pmt * 16 + tok_e) * 4,
                            rsqf(psum * F32(1.0 / LAT) + F32(norm_eps)),
                        )
                    gpu.barrier()

            if fx.const_expr(tune == 0):
                up_w = ld_up()
            if fx.const_expr(tune == 4):
                tdm_wait()
                up_w = (
                    [
                        lload(
                            tw + lane16 * 448 + (ks * 32 + kgrp * 16) * 2,
                            BF16,
                            16,
                            align=16,
                        )
                        for ks in range(7)
                    ],
                    [
                        gload(
                            w_lnorm + i64(k_wave0 + ks * 32 + kgrp * 16) * 2,
                            BF16,
                            16,
                            align=16,
                        )
                        for ks in range(7)
                    ],
                )
            w_tiles, nw_tiles = up_w
            sched_barrier()
            for mt in range((m_rows + 15) // 16):
                acc = fx.Vector.filled(8, 0.0, F32)
                ssl = F32(0.0)
                tok = mt * 16 + lane16
                tok_c = fx.min(tok, m_rows - 1)
                ok = tok < m_rows
                rstd_t = F32(1.0)
                if fx.const_expr(not split_norm):
                    rstd_t = lload(sm + O_TSSR + tok_c * 4, F32)
                lvs = []
                if fx.const_expr(tune >= 3):
                    lvs = [ld_lat(tok_c, ks) for ks in range(7)]
                    sched_barrier()
                for ks in range_constexpr(7):
                    lv = ld_lat(tok_c, ks)
                    if fx.const_expr(tune >= 3):
                        lv = lvs[ks]
                    nw_v = nw_tiles[ks]
                    lf = [lv[j].to(F32) for j in range(16)]
                    for j in range_constexpr(16):
                        ssl = ssl + lf[j] * lf[j]
                    xb = fx.Vector.from_elements(
                        [
                            ok.select(bf(lf[j] * rstd_t * nw_v[j].to(F32)), zv16[j])
                            for j in range(16)
                        ],
                        BF16,
                    )
                    acc = wmma_bf16(w_tiles[ks], xb, acc)
                ssl = ok.select(ssl, F32(0.0))
                ssl = ssl + shx_f32(ssl, 16)
                base_w = sm + O_TRED + ((w * 16 + lane16) * 20) * 4
                lstore(
                    base_w + (kgrp * 8) * 4,
                    fx.Vector.from_elements([acc[i] for i in range(4)], F32),
                    align=16,
                )
                lstore(
                    base_w + (kgrp * 8 + 4) * 4,
                    fx.Vector.from_elements([acc[i] for i in range(4, 8)], F32),
                    align=16,
                )
                if fx.const_expr(split_norm):  # noqa: SIM102
                    if ln < 16:
                        lstore(sm + O_TSS + (w * 16 + lane16) * 4, ssl)
                gpu.barrier()
                row_e = mt * 16 + tok_e
                va = F32(0.0)
                sst = F32(0.0)
                for ww in range_constexpr(8):
                    va = va + lload(
                        sm + O_TRED + ((ww * 16 + tok_e) * 20 + c_e) * 4, F32
                    )
                    if fx.const_expr(split_norm):
                        sst = sst + lload(sm + O_TSS + (ww * 16 + tok_e) * 4, F32)
                if row_e < m_rows:
                    lstore(sm + O_TUP + (row_e * 16 + c_e) * 4, va)
                    stx_dev(up_part + i64((b * MAX_M_CAP + row_e) * 16 + c_e) * 4, va)
                    if fx.const_expr(split_norm):  # noqa: SIM102
                        if c_e == 0:
                            lstore(sm + O_TSSR + row_e * 4, sst)
                            stx_dev(ss_part + i64(b * MAX_M_CAP + row_e) * 4, sst)
                gpu.barrier()

            # First K-half of a pair leaves its partials; the second folds both.
            wait_storecnt0()
            gpu.barrier()
            if t == 0:
                fence_release()
                lstore(sm + O_TROLE, atomic_add32(tick_up + i64(nt * 4), 1))
            gpu.barrier()
            if lload(sm + O_TROLE, I32) == 1:
                fence_acquire()
                bo = b + 1 - 2 * kh
                for r_it in range((m_rows - tok_e + 15) // 16):
                    row_e = tok_e + r_it * 16
                    own = lload(sm + O_TUP + (row_e * 16 + c_e) * 4, F32)
                    oth = gload(
                        up_part + i64((bo * MAX_M_CAP + row_e) * 16 + c_e) * 4,
                        F32,
                        scope="agent",
                    )
                    rstd = F32(1.0)
                    if fx.const_expr(split_norm):
                        # Split norm: rstd from both halves, after the GEMM.
                        ss = lload(sm + O_TSSR + row_e * 4, F32) + gload(
                            ss_part + i64(bo * MAX_M_CAP + row_e) * 4,
                            F32,
                            scope="agent",
                        )
                        rstd = rsqf(ss * F32(1.0 / LAT) + F32(norm_eps))
                    up_v = (own + oth) * rstd
                    o_addr = out_ptr + i64(row_e * H + shard_start + nt * 16 + c_e) * 2
                    sd_v = F32(0.0)
                    if fx.const_expr(fold_sd):
                        sd_v = (kh == 0).select(
                            lload(sm + O_TSD + (row_e * 16 + c_e) * 4, F32),
                            gload(
                                sd_part + i64((nt * MAX_M_CAP + row_e) * 16 + c_e) * 4,
                                F32,
                                scope="agent",
                            ),
                        )
                    else:
                        sd_v = gload(o_addr, BF16).to(F32)
                    stx_dev(o_addr, bf(sd_v + up_v))
                if t == 0:
                    atomic_add32(tick_up + i64(nt * 4), -2)

    return (
        flyc,
        fx,
        F32,
        I32,
        I64,
        lds,
        lds_base,
        opaque_v,
        opaque_s,
        stage_front,
        stage_route,
        stage_sd,
        moe_union,
        moe_ug,
        moe_dn_stage,
        moe_dn,
        dn_combine,
        stage_tail,
    )


def build_mono_moe_kernels(max_m: int, tune: int = 0) -> dict[str, Any]:
    b_m = _bucket_m(max_m)
    tn = f"_t{tune}" if tune else ""
    cached = _COMPILED.get((b_m, tune))
    if cached is not None:
        return cached
    (
        flyc,
        fx,
        F32,
        I32,
        I64,
        lds,
        lds_base,
        opaque_v,
        opaque_s,
        stage_front,
        stage_route,
        stage_sd,
        moe_union,
        moe_ug,
        moe_dn_stage,
        moe_dn,
        dn_combine,
        stage_tail,
    ) = _make_stages(b_m, tune)
    O_SDRED = lds["l2"]["red"][0]

    @flyc.kernel(
        name=f"kimi_k31_latent_moe_front{tn}_m{b_m}",
        known_block_size=[THREADS, 1, 1],
    )
    def front_body(
        x_in: I64,
        w_sgu: I64,
        w_gate: I64,
        w_down: I64,
        scratch: I64,
        m_rows: I32,
    ):
        t = opaque_v(fx.thread_idx.x)
        b = opaque_s(fx.block_idx.x)
        w = t // 32
        ln = t % 32
        sm = lds_base()
        stage_front(
            x_in,
            w_sgu,
            w_gate,
            w_down,
            scratch + I64(OFF_SHACT),
            scratch + I64(OFF_RLOG),
            scratch + I64(OFF_X8),
            scratch + I64(OFF_XS),
            scratch + I64(OFF_LATBF),
            False,
            m_rows,
            b,
            t,
            w,
            ln,
            sm,
        )

    @flyc.jit
    def launch_front(
        x_in: I64,
        w_sgu: I64,
        w_gate: I64,
        w_down: I64,
        scratch: I64,
        m_rows: I32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        front_body(x_in, w_sgu, w_gate, w_down, scratch, m_rows).launch(
            grid=(CTAS,),
            block=(THREADS,),
            smem=lds["front"]["_total"][1],
            stream=stream,
        )

    @flyc.kernel(
        name=f"kimi_k31_latent_moe_l2_m{b_m}",
        known_block_size=[THREADS, 1, 1],
    )
    def l2_body(
        b_gate: I64,
        w13: I64,
        s13: I64,
        w_sdown: I64,
        out_ptr: I64,
        scratch: I64,
        m_rows: I32,
    ):
        t = opaque_v(fx.thread_idx.x)
        b = opaque_s(fx.block_idx.x)
        w = t // 32
        ln = t % 32
        sm = lds_base()
        ids = scratch + I64(OFF_IDS)
        wts = scratch + I64(OFF_WTS)
        stage_route(scratch + I64(OFF_RLOG), b_gate, ids, wts, m_rows, b, w, ln, sm)
        moe_union(ids, wts, True, m_rows, t, w, ln, sm)
        moe_ug(
            w13,
            s13,
            scratch + I64(OFF_X8),
            scratch + I64(OFF_XS),
            scratch + I64(OFF_MID8),
            scratch + I64(OFF_MIDC),
            b,
            w,
            ln,
            sm,
        )
        # CTAs 0..223 then run shared_down for output columns [32 b, 32 b + 32).
        if b < H // 32:
            stage_sd(
                scratch + I64(OFF_SHACT),
                w_sdown,
                out_ptr,
                scratch,
                2 * b,
                2 * b + 1,
                False,
                False,
                O_SDRED,
                None,
                m_rows,
                b,
                w,
                ln,
                sm,
            )

    @flyc.jit
    def launch_l2(
        b_gate: I64,
        w13: I64,
        s13: I64,
        w_sdown: I64,
        out_ptr: I64,
        scratch: I64,
        m_rows: I32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        l2_body(b_gate, w13, s13, w_sdown, out_ptr, scratch, m_rows).launch(
            grid=(CTAS,),
            block=(THREADS,),
            smem=lds["l2"]["_total"][1],
            stream=stream,
        )

    @flyc.kernel(
        name=f"kimi_k31_latent_moe_l3_m{b_m}",
        known_block_size=[THREADS, 1, 1],
    )
    def l3_body(w2: I64, s2: I64, scratch: I64, m_rows: I32):
        t = opaque_v(fx.thread_idx.x)
        b = opaque_s(fx.block_idx.x)
        w = t // 32
        ln = t % 32
        sm = lds_base()
        mid8 = scratch + I64(OFF_MID8)
        mout = scratch + I64(OFF_MOUT)
        moe_union(
            scratch + I64(OFF_IDS),
            scratch + I64(OFF_WTS),
            False,
            m_rows,
            t,
            w,
            ln,
            sm,
        )
        moe_dn_stage(mid8, scratch + I64(OFF_MIDC), b, t, sm)
        moe_dn(w2, s2, mout, b, w, ln, sm)
        dn_combine(
            mout,
            scratch + I64(OFF_LATBF),
            scratch + I64(OFF_TICK_DN),
            m_rows,
            b,
            t,
            sm,
        )

    @flyc.jit
    def launch_l3(
        w2: I64,
        s2: I64,
        scratch: I64,
        m_rows: I32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        l3_body(w2, s2, scratch, m_rows).launch(
            grid=(CTAS,),
            block=(THREADS,),
            smem=lds["l3"]["_total"][1],
            stream=stream,
        )

    def make_tail(fold_sd: bool, split_norm: bool):
        @flyc.kernel(
            name=f"kimi_k31_latent_moe_tail{'_sd' if fold_sd else ''}"
            f"{'_sn' if split_norm else ''}{tn}_m{b_m}",
            known_block_size=[THREADS, 1, 1],
        )
        def tail_body(
            lat_in: I64,
            sh_act: I64,
            out_ptr: I64,
            w_sdown: I64,
            w_lnorm: I64,
            w_up: I64,
            scratch: I64,
            m_rows: I32,
            shard_start: I32,
            norm_eps: F32,
        ):
            t = opaque_v(fx.thread_idx.x)
            b = opaque_s(fx.block_idx.x)
            w = t // 32
            ln = t % 32
            sm = lds_base()
            stage_tail(
                lat_in,
                sh_act,
                w_sdown,
                w_lnorm,
                w_up,
                out_ptr,
                scratch + I64(OFF_UPPART),
                scratch + I64(OFF_SDPART),
                scratch + I64(OFF_SSPART),
                scratch + I64(OFF_TICK_UP),
                fold_sd,
                split_norm,
                norm_eps,
                shard_start,
                m_rows,
                b,
                t,
                w,
                ln,
                sm,
            )

        @flyc.jit
        def launch_tail(
            lat_in: I64,
            sh_act: I64,
            out_ptr: I64,
            w_sdown: I64,
            w_lnorm: I64,
            w_up: I64,
            scratch: I64,
            m_rows: I32,
            shard_start: I32,
            norm_eps: F32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            tail_body(
                lat_in,
                sh_act,
                out_ptr,
                w_sdown,
                w_lnorm,
                w_up,
                scratch,
                m_rows,
                shard_start,
                norm_eps,
            ).launch(
                grid=(CTAS,),
                block=(THREADS,),
                smem=lds["tail_tdm" if tune == 4 else "tail"]["_total"][1],
                stream=stream,
            )

        return launch_tail

    kernels = {
        "front": launch_front,
        "l2": launch_l2,
        "l3": launch_l3,
        "tail": make_tail(False, False),
        "tail_sd": make_tail(True, False),
        "tail_sn": make_tail(False, True),
        "tail_sd_sn": make_tail(True, True),
    }
    _COMPILED[(b_m, tune)] = kernels
    return kernels


def _launch(name: str, ptrs: tuple, scalars: tuple, stream, tune: int = 0) -> None:
    # Refuse null device pointers on the host, then surface any HIP launch error.
    if not all(ptrs):
        raise ValueError(f"MonoMoE {name}: null device pointer in {ptrs}")
    key = (_bucket_m(scalars[0]), name, tune)
    lds_key = "tail_tdm" if tune == 4 else "tail"
    smem = mono_lds_layout(key[0])[name if name in ("front", "l2", "l3") else lds_key]
    if smem["_total"][1] > LDS_LAUNCH_MAX:
        raise ValueError(f"MonoMoE {name}: LDS {smem['_total'][1]} B above launch cap")
    fn = _FAST.get(key)
    if fn is None:
        import flydsl.compiler as flyc

        jit_fn = build_mono_moe_kernels(scalars[0], tune)[name]
        fn = flyc.compile(jit_fn, *ptrs, *scalars, stream, compile_only=True)
        _FAST[key] = fn
    if not _HIP:
        from vllm.utils.system_utils import find_loaded_library

        # Bind the HIP runtime torch already mapped, never a second copy of it.
        _HIP.append(ctypes.CDLL(find_loaded_library("libamdhip64")))
    _HIP[0].hipGetLastError()
    fn(*ptrs, *scalars, stream)
    err = _HIP[0].hipGetLastError()
    if err != 0:
        raise RuntimeError(f"MonoMoE {name}: HIP error {err} at launch")


def run_latent_moe_mono_full(
    hidden_states: torch.Tensor,
    w_sgu: torch.Tensor,
    w_gate: torch.Tensor,
    b_gate: torch.Tensor,
    w_down: torch.Tensor,
    w_sdown: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    w_lnorm: torch.Tensor,
    w_up: torch.Tensor,
    shard_start: int = 0,
    norm_eps: float = 1e-5,
    out: torch.Tensor | None = None,
    tp_all_reduce_fn=None,
    split_norm: bool = False,
    tune: int = 0,
) -> torch.Tensor:
    m_rows = hidden_states.shape[0]
    if out is None:
        out = torch.empty(
            (m_rows, H), dtype=torch.bfloat16, device=hidden_states.device
        )
    scratch = get_mono_workspace(hidden_states.device)
    stream = torch.cuda.current_stream(hidden_states.device)
    sp = scratch.data_ptr()
    _launch(
        "front",
        (
            hidden_states.data_ptr(),
            w_sgu.data_ptr(),
            w_gate.data_ptr(),
            w_down.data_ptr(),
            sp,
        ),
        (m_rows,),
        stream,
        tune,
    )
    _launch(
        "l2",
        (
            b_gate.data_ptr(),
            w13.data_ptr(),
            s13.data_ptr(),
            w_sdown.data_ptr(),
            out.data_ptr(),
            sp,
        ),
        (m_rows,),
        stream,
    )
    _launch("l3", (w2.data_ptr(), s2.data_ptr(), sp), (m_rows,), stream)
    latent = (
        scratch[OFF_LATBF : OFF_LATBF + m_rows * LAT * 2]
        .view(torch.bfloat16)
        .view(m_rows, LAT)
    )
    if tp_all_reduce_fn is not None:
        latent = tp_all_reduce_fn(latent)
    _launch(
        "tail_sn" if split_norm else "tail",
        (
            latent.data_ptr(),
            sp + OFF_SHACT,
            out.data_ptr(),
            w_sdown.data_ptr(),
            w_lnorm.data_ptr(),
            w_up.data_ptr(),
            sp,
        ),
        (m_rows, shard_start, float(norm_eps)),
        stream,
        tune,
    )
    return out


def run_latent_moe_mono_hybrid(
    hidden_states: torch.Tensor,
    w_sgu: torch.Tensor,
    w_gate: torch.Tensor,
    b_gate: torch.Tensor,
    w_down: torch.Tensor,
    w_sdown: torch.Tensor,
    gluon_weights: dict[str, torch.Tensor],
    w_lnorm: torch.Tensor,
    w_up: torch.Tensor,
    shard_start: int = 0,
    norm_eps: float = 1e-5,
    out: torch.Tensor | None = None,
    tp_all_reduce_fn=None,
    split_norm: bool = False,
    tune: int = 0,
    front: str = "mono",
    tail: str = "mono",
    merged_front: torch.Tensor | None = None,
) -> torch.Tensor:
    import triton
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_a8w4_forward, moe_gemm_a8w4
    from aiter.ops.triton.moe.moe_routing.routing_gluon import routing_sigmoid

    m_rows = hidden_states.shape[0]
    if out is None:
        out = torch.empty(
            (m_rows, H), dtype=torch.bfloat16, device=hidden_states.device
        )
    scratch = get_mono_workspace(hidden_states.device)
    stream = torch.cuda.current_stream(hidden_states.device)
    sp = scratch.data_ptr()

    if front == "mono":
        rlog = (
            scratch[OFF_RLOG : OFF_RLOG + m_rows * NE * 4]
            .view(torch.float32)
            .view(m_rows, NE)
        )
        x8 = (
            scratch[OFF_X8 : OFF_X8 + m_rows * LAT]
            .view(torch.float8_e4m3fn)
            .view(m_rows, LAT)
        )
        xs = (
            scratch[OFF_XS : OFF_XS + m_rows * (LAT // 32)]
            .view(torch.uint8)
            .view(m_rows, LAT // 32)
        )

        _launch(
            "front",
            (
                hidden_states.data_ptr(),
                w_sgu.data_ptr(),
                w_gate.data_ptr(),
                w_down.data_ptr(),
                sp,
            ),
            (m_rows,),
            stream,
            tune,
        )

        rows_per_expt = m_rows * TOPK // NE
        block_m = (
            16
            if rows_per_expt < 4
            else max(32, min(triton.next_power_of_2(rows_per_expt), 128))
        )
        rd, gather_indx, scatter_indx = routing_sigmoid(
            rlog,
            TOPK,
            bias=b_gate,
            renorm=True,
            routed_scaling_factor=1.0,
            block_m=block_m,
            low_id_ties=True,
            hidden=None,
        )
        y1, y1s = moe_gemm_a8w4(
            x8,
            gluon_weights["w13"],
            xs,
            gluon_weights["w13_scale"],
            routing_data=rd,
            gather_indx=gather_indx,
            swizzle_mx_scale="GFX1250_SCALE",
            preshuffled=True,
            apply_situ=True,
            situ_beta=4.0,
            situ_linear_beta=25.0,
            out_mx_quant=True,
            x_scale_tdm=True,
            prefill_variant="omar",
            omar_auto=True,
        )
        routed_out = moe_gemm_a8w4(
            y1,
            gluon_weights["w2"],
            y1s,
            gluon_weights["w2_scale"],
            routing_data=rd,
            scatter_indx=scatter_indx,
            gammas=rd.gate_scal,
            swizzle_mx_scale="GFX1250_SCALE",
            preshuffled=True,
            prefill_variant="omar",
            omar_auto=True,
        )
        sh_act = (
            scratch[OFF_SHACT : OFF_SHACT + m_rows * SH_I * 2]
            .view(torch.bfloat16)
            .view(m_rows, SH_I)
        )
    else:
        # Production front: merged GEMM + SiTU epilogue up to 16 rows, else 3 GEMMs.
        if merged_front is not None and m_rows <= 16:
            from aiter.ops.triton.moe.moe_situ_epilogue import moe_situ_epilogue

            merged = gemm_a16w16(hidden_states, merged_front, dtype=torch.float32)
            sh_act, rlog, lat_in = moe_situ_epilogue(
                merged,
                shared_intermediate_size=SH_I,
                num_experts=NE,
                routed_latent_size=LAT,
                situ_beta=4.0,
                situ_linear_beta=25.0,
            )
        else:
            rlog = gemm_a16w16(hidden_states, w_gate, dtype=torch.float32)
            lat_in = gemm_a16w16(hidden_states, w_down)
            sgu = gemm_a16w16(hidden_states, w_sgu)
            sh_act = torch.empty_like(sgu[:, :SH_I])
            torch.ops._C.situ_and_mul(sh_act, sgu, 4.0, 25.0)
        routed_out = moe_a8w4_forward(
            lat_in,
            rlog,
            gluon_weights,
            top_k=TOPK,
            e_score_correction_bias=b_gate,
            routed_scaling_factor=1.0,
            situ_beta=4.0,
            situ_linear_beta=25.0,
        )
    if tp_all_reduce_fn is not None:
        routed_out = tp_all_reduce_fn(routed_out)

    if tail == "mono":
        _launch(
            "tail_sd_sn" if split_norm else "tail_sd",
            (
                routed_out.data_ptr(),
                sh_act.data_ptr(),
                out.data_ptr(),
                w_sdown.data_ptr(),
                w_lnorm.data_ptr(),
                w_up.data_ptr(),
                sp,
            ),
            (m_rows, shard_start, float(norm_eps)),
            stream,
            tune,
        )
    else:
        from aiter.ops.rmsnorm import rms_norm

        # Production tail: shared_down GEMM, RMSNorm, up_proj GEMM + residual add.
        gemm_a16w16(sh_act, w_sdown, y=out)
        lat_n = rms_norm(routed_out, w_lnorm, float(norm_eps))
        hidden_shard = out.narrow(-1, shard_start, UP_N)
        gemm_a16w16(lat_n, w_up, y=hidden_shard, add_residual=True)
    return out


def _kimi_k3_latent_moe_mono_op(
    hidden_states: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
        _resolve_layer_name,
        get_layer_from_name,
    )

    runner = get_layer_from_name(_resolve_layer_name(layer_name))
    state = runner._mono_state
    m_rows = hidden_states.shape[0]
    tp_size = get_tensor_model_parallel_world_size()
    shard_start = (
        get_tensor_model_parallel_rank() * runner._up_proj_shard_size
        if tp_size > 1
        else 0
    )
    ar_fn = tensor_model_parallel_all_reduce if tp_size > 1 else None
    use_full = m_rows <= FULL_MAX_M and (
        state["mode"] == "full"
        or (state["mode"] == "auto" and m_rows <= state["full_max_m"])
    )
    if use_full:
        out = run_latent_moe_mono_full(
            hidden_states,
            state["w_sgu"],
            state["w_gate"],
            state["b_gate"],
            state["w_down"],
            state["w_sdown"],
            state["w13"],
            state["s13"],
            state["w2"],
            state["s2"],
            state["w_lnorm"],
            state["w_up"],
            shard_start=shard_start,
            norm_eps=state["norm_eps"],
            tp_all_reduce_fn=ar_fn,
            split_norm=state["split_norm"],
        )
    else:
        out = run_latent_moe_mono_hybrid(
            hidden_states,
            state["w_sgu"],
            state["w_gate"],
            state["b_gate"],
            state["w_down"],
            state["w_sdown"],
            state["gluon_weights"],
            state["w_lnorm"],
            state["w_up"],
            shard_start=shard_start,
            norm_eps=state["norm_eps"],
            tp_all_reduce_fn=ar_fn,
            split_norm=state["split_norm"],
        )
    return runner._maybe_reduce_final_output(out, None, output_is_reduced=False)


def _kimi_k3_latent_moe_mono_fake(
    hidden_states: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="kimi_k3_latent_moe_mono",
    op_func=_kimi_k3_latent_moe_mono_op,
    fake_impl=_kimi_k3_latent_moe_mono_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)
