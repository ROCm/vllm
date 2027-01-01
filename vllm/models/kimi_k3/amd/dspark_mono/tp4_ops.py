# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from .tp4_emit import _emit_tdm_gemm_stage
import torch
from vllm.models.kimi_k3.amd.kda_mono import kda_persist_gfx1250 as kd
from vllm.models.kimi_k3.amd.kda_mono.kda_persist_gfx1250 import (
    fx,
    flyc,
    const_expr,
    range_constexpr,
    rocdl,
    T,
    ptr_arg,
    _inspect_elf,
    uniform,
    comm_ops,
    as_ir_value,
    lds_barrier,
    LDS_PAD,
)
from vllm.models.kimi_k3.amd.ops.latent_moe_persist_gfx1250 import (
    bo,
    Vec,
    CPOL_SYS,
    bf16_pair_i32,
    sent_canon_bf16_v4,
    rsrc,
    load_ptr64_uniform,
    _sent_pending_packed,
    _spin_bounded_sys,
    CPOL_DEV,
    traced,
    HEALTH_RECORD_WORDS,
    bf_lo,
    bf_hi,
    hw_rsq,
    bf16_round,
)

H = 7168
VOCAB = 163840
SHARD = VOCAB // 4
CAP = 48
AR_STRIDE = CAP * H // 2
LM_STRIDE = CAP * SHARD // 2
AR_BYTES = 2 * 4 * AR_STRIDE * 4
LM_BITS = 2 * 4 * LM_STRIDE * 4
LM_BYTES = LM_BITS + 640 * 4
ERR_OFF = AR_BYTES + 2 * LM_BYTES
SIZE = ERR_OFF + 256


class Mailboxes:
    """Separate double-buffered regions for the target head, draft head and draft AR."""

    def __init__(self, peer):
        self.peer = peer
        b = peer.addresses
        if (
            peer.bytes.numel() != SIZE
            or b.dtype != torch.int64
            or b.shape != (4,)
            or not b.is_contiguous()
            or b.device != peer.bytes.device
        ):
            raise ValueError("invalid TP4 peer buffer")
        self.health = torch.zeros(
            641 * HEALTH_RECORD_WORDS, dtype=torch.int32, device=b.device
        )
        self.status = peer.bytes[ERR_OFF : ERR_OFF + 4].view(torch.int32)
        self.routes = tuple(
            torch.cat((b + off, b + ERR_OFF))
            for off in (0, AR_BYTES, AR_BYTES + LM_BYTES)
        )
        peer.bytes.fill_(255)
        for i in range(2):
            off = AR_BYTES + i * LM_BYTES + LM_BITS
            peer.bytes[off : off + 640 * 4].zero_()
        peer.bytes[ERR_OFF:].zero_()


def check_vectors(ts, device):
    if any(
        t.device != device
        or t.dtype != torch.bfloat16
        or not t.is_contiguous()
        or t.data_ptr() == 0
        or t.data_ptr() % 16
        for t in ts
    ):
        raise ValueError("expected aligned contiguous BF16 tensors on the TP device")


def hold(pins, name, launch, compiled):
    assert name not in pins and compiled._keepalive is not None
    pins[name] = (launch, compiled, compiled._keepalive)


def audit(compiled, name):
    stats = _inspect_elf(compiled, name, 256)
    if stats["occ"] < 1 or stats["spills"] or stats["lds"] >= 320 * 1024:
        raise RuntimeError(f"unsafe resources for {name} {stats}")
    return stats


def load4(r, off):
    return Vec(
        bo.buffer_load(r, off, vec_width=4, dtype=T.i32, cache_modifier=CPOL_DEV)
    )


def pack8(v):
    return Vec.from_elements(
        [bf16_pair_i32(v[2 * i], v[2 * i + 1]) for i in range_constexpr(4)], fx.Int32
    )


def unpack8(v):
    return [bf_hi(v[i // 2]) if i % 2 else bf_lo(v[i // 2]) for i in range(8)]


def a64(p):
    return fx.Int64(fx.ptrtoint(p))


def scalar_reduce(v):
    a = [x * x for x in v]
    for _ in range(4):
        a = [
            a[4 * j + k] + a[4 * j + 2 + k]
            for j in range(len(a) // 4)
            for k in range(2)
        ]
    x = a[0] + a[1]
    for op in [8, 4, 2, 1]:
        x = kd.dpp_add_shr_f32(x, op)
    i = x.bitcast(fx.Int32)
    p0 = fx.Int32(
        rocdl.readlane(T.i32, as_ir_value(i), as_ir_value(fx.Int32(15)))
    ).bitcast(fx.Float32)
    p1 = fx.Int32(
        rocdl.readlane(T.i32, as_ir_value(i), as_ir_value(fx.Int32(31)))
    ).bitcast(fx.Float32)
    return p0 + p1


@traced
def consume(addr, off, health, errors, rank: int):
    r_own = rsrc(addr)
    srcs = [s + int(s >= rank) for s in range_constexpr(3)]

    def load_all():
        vals = []
        for j in range_constexpr(4):
            for s in range_constexpr(3):
                q = Vec(
                    bo.buffer_load(
                        r_own,
                        off[j] + fx.Int32(srcs[s] * AR_STRIDE),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CPOL_SYS,
                    )
                )
                for it in range_constexpr(4):
                    vals.append(fx.Int32(q[it]))
        return Vec.from_elements(vals, fx.Int32)

    def pending(v):
        return _sent_pending_packed(v, 48)

    return _spin_bounded_sys(
        load_all, pending, health, errors, errors[rank], 56, off[0], -1
    )


@traced
def receiver(
    addr,
    rank: int,
    health,
    errors,
    x,
    res,
    rw,
    dst,
    resout,
    slot,
    row,
    lane,
    wave,
    tid,
    eps,
):
    local = [tid * 4 + j * 1024 for j in range_constexpr(3)] + [
        (tid < 128).select(tid * 4 + 3072, tid * 4)
    ]
    off = [row * (H // 2) + local[j] for j in range_constexpr(4)]
    inp = rsrc(x)
    r_res = rsrc(res)
    r_w = rsrc(rw)
    lo = [sent_canon_bf16_v4(load4(inp, off[j])) for j in range_constexpr(4)]
    rv = [load4(r_res, off[j]) for j in range_constexpr(4)]
    wt = [load4(r_w, local[j]) for j in range_constexpr(4)]
    rec = consume(addr, off, health, errors, rank)
    arm = Vec.filled(4, -1, fx.Int32)
    r_own = rsrc(addr)
    r_dst = rsrc(dst)
    r_add = rsrc(resout)
    out = []
    sq = []
    for j in range_constexpr(4):
        valid = (j * 256 + tid) < 896
        if valid:
            for s in range_constexpr(4):
                if const_expr(s != rank):
                    bo.buffer_store(
                        arm,
                        r_own,
                        off[j] + fx.Int32(s * AR_STRIDE),
                        cache_modifier=CPOL_SYS,
                    )
        val = [fx.Float32(0) for _ in range_constexpr(8)]
        for s in range_constexpr(4):
            if const_expr(s == rank):
                add = unpack8(lo[j])
            else:
                start = (3 * j + (s - 1 if s > rank else s)) * 4
                add = unpack8([rec[start + i] for i in range_constexpr(4)])
            for i in range_constexpr(8):
                val[i] = val[i] + add[i]
        resid = unpack8(rv[j])
        w = unpack8(wt[j])
        summed = [bf16_round(val[i]) + resid[i] for i in range_constexpr(8)]
        if valid:
            bo.buffer_store(pack8(summed), r_add, off[j], cache_modifier=CPOL_DEV)
        for i in range_constexpr(8):
            sq.append(valid.select(summed[i], fx.Float32(0)))
            out.append(summed[i] * w[i])
    total = scalar_reduce(sq)
    if lane == 0:
        fx.ptr_store(total, slot + wave)
    lds_barrier()
    row_ss = fx.ptr_load(slot + (lane % 8))
    for k in range_constexpr(3):
        row_ss = row_ss + kd.dpp_xshfl_f32(row_ss, 4 >> k)
    rstd = hw_rsq(row_ss * fx.Float32(1 / H) + eps)
    for j in range_constexpr(4):
        if j * 256 + tid < 896:
            result = pack8([out[j * 8 + i] * rstd for i in range_constexpr(8)])
            bo.buffer_store(result, r_dst, off[j], cache_modifier=CPOL_DEV)


def build_ar(rank, box, *, pins, wide=False):
    send = 2 if wide else 4
    maximum = CAP if wide else 32
    total = (send + 1) * maximum
    assert total <= 160
    send_iterations = 2 if wide else 1
    send_width = 256
    peers, health = box.routes[0], box.health
    name = f"k3_draft_ar_norm_{rank}_{send}"

    @fx.struct
    class Shared:
        slot: fx.Array[fx.Float32, 8, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        x: fx.Pointer,
        res: fx.Pointer,
        w: fx.Pointer,
        y: fx.Pointer,
        z: fx.Pointer,
        parity: fx.Int32,
        m: fx.Int32,
        eps: fx.Float32,
        peer_ptr: fx.Pointer,
        health_ptr: fx.Pointer,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid % 32
        wave = fx.Int32(rocdl.wave_id())
        row = uniform(bid % m)
        sub = uniform(bid // m)
        alloc = fx.SharedAllocator(static=True)
        tmp = alloc.allocate(Shared).peek()
        bases = [load_ptr64_uniform(a64(peer_ptr), p) for p in range_constexpr(4)]
        errors = [load_ptr64_uniform(a64(peer_ptr), p + 4) for p in range_constexpr(4)]
        inboxes = [p + fx.Int64(parity) * fx.Int64(4 * AR_STRIDE * 4) for p in bases]
        if sub < send:
            for issue in range_constexpr(send_iterations):
                pkt = (sub + issue * send) * send_width + tid
                if (pkt < 896) & (tid < send_width):
                    off = row * (H // 2) + pkt * 4
                    for p in range_constexpr(4):
                        if const_expr(p != rank):
                            v = load4(rsrc(a64(x)), off)
                            bo.buffer_store(
                                sent_canon_bf16_v4(v),
                                rsrc(inboxes[p]),
                                off + fx.Int32(rank * AR_STRIDE),
                                cache_modifier=CPOL_SYS,
                            )
        else:
            receiver(
                inboxes[rank],
                rank,
                a64(health_ptr),
                errors,
                a64(x),
                a64(res),
                a64(w),
                a64(y),
                a64(z),
                tmp.slot.ptr,
                row,
                lane,
                wave,
                tid,
                eps,
            )
        comm_ops.waitcnt_stores()

    @flyc.jit
    def launch(
        x: fx.Pointer,
        res: fx.Pointer,
        w: fx.Pointer,
        y: fx.Pointer,
        z: fx.Pointer,
        parity: fx.Int32,
        m: fx.Int32,
        eps: fx.Float32,
        peer_ptr: fx.Pointer,
        health_ptr: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel(
            x,
            res,
            w,
            y,
            z,
            parity,
            m,
            eps,
            peer_ptr,
            health_ptr,
            value_attrs={"rocdl.flat_work_group_size": "256,256"},
        ).launch(grid=((send + 1) * m, 1, 1), block=(256, 1, 1), stream=stream)

    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "unroll-threshold": 0,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 32,
    }
    dummy = ptr_arg(torch.empty(16, device="cuda", dtype=torch.bfloat16), fx.BFloat16)
    compiled = flyc.compile(
        launch,
        *([dummy] * 5),
        0,
        8,
        1e-6,
        ptr_arg(peers, fx.Int64),
        ptr_arg(health, fx.Int32),
        fx.Stream(None),
        compile_only=True,
    )
    hold(pins, name, launch, compiled)
    stats = audit(compiled, name)

    def run(x, res, w, y, z, parity, eps):
        m = x.shape[0]
        if not (
            parity in (0, 1)
            and eps > 0
            and 1 <= m <= maximum
            and x.shape == res.shape == y.shape == z.shape == (m, H)
            and w.shape == (H,)
        ):
            raise ValueError("unsupported draft AR + norm arguments")
        ts = (x, res, w, y, z)
        check_vectors(ts, health.device)
        compiled(
            *[ptr_arg(t, fx.BFloat16) for t in ts],
            parity,
            m,
            float(eps),
            ptr_arg(peers, fx.Int64),
            ptr_arg(health, fx.Int32),
            fx.Stream(torch.cuda.current_stream().cuda_stream),
        )

    run.stats = stats
    return run


def build_lm(rank, box, upper, *, pins):
    # The local shard is exactly 160 tiles. FP32 WMMA order matches AITER.
    if upper not in (8, 16, 24, 32, 40, 48):
        raise ValueError("unsupported LM row bucket")
    tm = ((upper + 15) // 16) * 16
    k, n, bk, waves = H, 256, 128, 8
    nb = 3 if tm == 48 else 4
    cfg = dict(tile_m=tm, tile_n=n, tile_k=bk, m_warp=1, n_warp=waves, k_warp=1, nb=nb)
    ac = nb * (tm * (bk + LDS_PAD) + LDS_PAD)
    bc = nb * (n * (bk + LDS_PAD) + LDS_PAD)
    assert 2 * (ac + bc) < 320 * 1024
    blocks = SHARD // n
    peers, health = box.routes[1], box.health
    name = f"k3_logits_gather_{tm}_{rank}"

    @fx.struct
    class Tiles:
        a: fx.Array[fx.BFloat16, ac, 16]
        b: fx.Array[fx.BFloat16, bc, 16]

    @fx.struct
    class Out:
        cells: fx.Array[fx.Int32, tm * (n // 2 + 4), 16]

    @fx.union
    class Stage:
        ab: Tiles
        out: Out

    assert (tm * n) % (waves * 32 * 8) == 0

    @flyc.kernel(name=name, known_block_size=[waves * 32, 1, 1])
    def kernel(
        x: fx.Pointer,
        w: fx.Pointer,
        y: fx.Pointer,
        m: fx.Int32,
        peer_ptr: fx.Pointer,
        health_ptr: fx.Pointer,
    ):
        rocdl.disable_xdl_arb_stall()
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        tile = uniform(
            (bid % fx.Int32(8)) * fx.Int32(blocks // 8) + (bid // fx.Int32(8))
        )
        alloc = fx.SharedAllocator(static=True)
        stage = alloc.allocate(Stage)
        tiles = stage.ab.peek()
        out = stage.out.peek().cells.ptr
        bases = [load_ptr64_uniform(a64(peer_ptr), p) for p in range_constexpr(4)]
        parity = uniform(
            bo.buffer_load(
                rsrc(bases[rank] + fx.Int64(LM_BITS)),
                bid,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CPOL_DEV,
            )
        ) & fx.Int32(1)
        inboxes = [p + fx.Int64(parity) * fx.Int64(4 * LM_STRIDE * 4) for p in bases]

        def stage_result(row, col, acc):
            packed = Vec.from_elements(
                [bf16_pair_i32(acc[2 * j], acc[2 * j + 1]) for j in range_constexpr(4)],
                fx.Int32,
            )
            fx.ptr_store(
                sent_canon_bf16_v4(packed), out + row * (n // 2 + 4) + (col % n) // 2
            )

        _emit_tdm_gemm_stage(
            tile_id=tile,
            tid=tid,
            wave=fx.Int32(rocdl.wave_id()),
            lane=tid % 32,
            arg_y=y,
            arg_x=x,
            arg_w=w,
            i32_m=m,
            N=SHARD,
            K=k,
            cfg=cfg,
            big_a_mem=tiles.a.ptr,
            big_b_mem=tiles.b.ptr,
            red_ptr=out,
            send_logits=stage_result,
        )
        lds_barrier()
        for i in range_constexpr(tm * n // (waves * 32 * 8)):
            idx = (tid + i * waves * 32) * 8
            row = idx // n
            col = idx % n
            if row < m:
                words = Vec(
                    fx.ptr_load(
                        out + row * (n // 2 + 4) + col // 2, result_type=T.vec(4, T.i32)
                    )
                )
                off = (row * fx.Int32(SHARD) + tile * n + col) // 2
                for p in range_constexpr(4):
                    bo.buffer_store(
                        words,
                        rsrc(inboxes[p]),
                        fx.Int32(rank * LM_STRIDE) + off,
                        cache_modifier=CPOL_SYS,
                    )
        comm_ops.waitcnt_stores()

    @flyc.jit
    def launch(
        x: fx.Pointer,
        w: fx.Pointer,
        y: fx.Pointer,
        m: fx.Int32,
        peer_ptr: fx.Pointer,
        health_ptr: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel(
            x,
            w,
            y,
            m,
            peer_ptr,
            health_ptr,
            value_attrs={"rocdl.flat_work_group_size": f"{waves * 32},{waves * 32}"},
        ).launch(grid=(blocks, 1, 1), block=(waves * 32, 1, 1), stream=stream)

    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "unroll-threshold": 0,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 32,
    }
    dummy = ptr_arg(torch.empty(16, device="cuda", dtype=torch.bfloat16), fx.BFloat16)
    compiled = flyc.compile(
        launch,
        dummy,
        dummy,
        dummy,
        8,
        ptr_arg(peers, fx.Int64),
        ptr_arg(health, fx.Int32),
        fx.Stream(None),
        compile_only=True,
    )
    hold(pins, name, launch, compiled)
    stats = audit(compiled, name)
    recv = build_recv(rank, peers, health, upper // 8, pins=pins)

    def run(x, w, draft):
        m = x.shape[0]
        if not (1 <= m <= upper and x.shape == (m, H) and w.shape == (SHARD, H)):
            raise ValueError("unsupported LM matrix")
        check_vectors((x, w), health.device)
        y = torch.empty((m, VOCAB), device=x.device, dtype=x.dtype)
        addresses = box.routes[2 if draft else 1]
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        ptr = ptr_arg(addresses, fx.Int64)
        hp = ptr_arg(health, fx.Int32)
        yp = ptr_arg(y, fx.BFloat16)
        compiled(
            ptr_arg(x, fx.BFloat16), ptr_arg(w, fx.BFloat16), yp, m, ptr, hp, stream
        )
        recv(yp, m, ptr, hp, stream)
        return y

    run.stats = stats
    return run


@traced
def gather_wait(base, off, health, errors, own_err, row, m, count: int, output, dst):
    r_own = rsrc(base)
    active = [(row + 8 * j) < m for j in range_constexpr(count)]
    offsets = [
        active[j].select(off + fx.Int32(j * 4 * SHARD), off)
        for j in range_constexpr(count)
    ]

    def load_all():
        vs = []
        for j in range_constexpr(count):
            q = Vec(
                bo.buffer_load(
                    r_own, offsets[j], vec_width=4, dtype=T.i32, cache_modifier=CPOL_SYS
                )
            )
            for e in range_constexpr(4):
                vs.append(fx.Int32(q[e]))
        return Vec.from_elements(vs, fx.Int32)

    def pending(v):
        return _sent_pending_packed(v, count * 4)

    v = _spin_bounded_sys(load_all, pending, health, errors, own_err, 55, off, -1)
    arm = Vec.filled(4, -1, fx.Int32)
    for j in range_constexpr(count):
        if active[j]:
            q = Vec.from_elements([v[j * 4 + l] for l in range_constexpr(4)], fx.Int32)
            bo.buffer_store(arm, r_own, offsets[j], cache_modifier=CPOL_SYS)
            bo.buffer_store(
                q, rsrc(output), dst + fx.Int32(j * 16 * SHARD), cache_modifier=CPOL_DEV
            )


def build_recv(rank, peers, health, count, *, pins):
    name = f"k3_logits_recv_{rank}_v4x{count}"

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        y: fx.Pointer, m: fx.Int32, peer_ptr: fx.Pointer, health_ptr: fx.Pointer
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        bases = [
            load_ptr64_uniform(fx.Int64(fx.ptrtoint(peer_ptr)), p) for p in range(4)
        ]
        errors = [load_ptr64_uniform(a64(peer_ptr), p + 4) for p in range_constexpr(4)]
        bits = rsrc(bases[rank] + fx.Int64(LM_BITS))
        parity = uniform(
            bo.buffer_load(bits, bid, vec_width=1, dtype=T.i32, cache_modifier=CPOL_DEV)
        ) & fx.Int32(1)
        own = bases[rank] + fx.Int64(parity) * fx.Int64(4 * LM_STRIDE * 4)
        row = bid // 80
        src = (bid // 20) % 4
        off = src * LM_STRIDE + (row * 20 + bid % 20) * 1024 + tid * 4
        if row < m:
            gather_wait(
                own,
                off,
                fx.Int64(fx.ptrtoint(health_ptr)),
                errors,
                errors[rank],
                row,
                m,
                count,
                fx.Int64(fx.ptrtoint(y)),
                bid * 1024 + tid * 4,
            )
        comm_ops.waitcnt_stores()
        kd.lds_barrier()
        if tid == 0:
            bo.buffer_store(parity ^ fx.Int32(1), bits, bid, cache_modifier=CPOL_DEV)
        comm_ops.waitcnt_stores()

    @flyc.jit
    def launch(
        y: fx.Pointer, m: fx.Int32, p: fx.Pointer, h: fx.Pointer, stream: fx.Stream
    ):
        kernel(
            y, m, p, h, value_attrs={"rocdl.flat_work_group_size": "256,256"}
        ).launch(grid=(640, 1, 1), block=(256, 1, 1), stream=stream)

    dummy = ptr_arg(torch.empty(16, device="cuda", dtype=torch.bfloat16), fx.BFloat16)
    compiled = flyc.compile(
        launch,
        dummy,
        8,
        ptr_arg(peers, fx.Int64),
        ptr_arg(health, fx.Int32),
        fx.Stream(None),
        compile_only=True,
    )
    hold(pins, name, launch, compiled)
    audit(compiled, name)
    return compiled
