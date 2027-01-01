# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused value projection with DCP4/8 exchange.

Each rank projects all gathered heads of its KV shard. It sends remote heads
and LSEs to their owners and merges the local heads in this same launch.
Local products stay FP32, peer messages are BF16 as in the original kernel.
Managers agree at setup. Launches must be serialized in the same order on all
ranks. Missing data poisons output and sets the persistent host error flag.
The HIP kernel is in vupx.hip. flydsl.py has AITER's kernel (see flydsl_kernel).
"""

import ctypes
import functools
import hashlib
import logging
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

logger = logging.getLogger("vllm.k31_hip_kernels")

NAME = "HIP"
LATENT, DIM = 512, 128
LAYOUTS = {(4, 24), (4, 12), (8, 12)}
MAX_SEQS = 8192  # requests whose empty shards the kernel masks itself
SMALL, LARGE = 8, 256  # blocks of 32 rows per head: per-sender capacity
VARIANT, LAG = 1, 128  # existing general policy
# What has to be the same on every rank of a group
SOURCES = [Path(__file__).with_name(name) for name in ("vupx.py", "libvupx.so")]
_VP = ctypes.c_void_p


def fits(ranks, heads):
    return (ranks, heads) in LAYOUTS


@functools.cache
def load():
    """The library. It stays loaded: a captured graph may replay its kernels."""
    lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "libvupx.so"))
    pp, i64 = ctypes.POINTER(_VP), ctypes.c_int64
    i = ctypes.c_int
    for name, args in {
        "vx_bytes_ex": [i, i, i],
        "vx_reset_ex": [_VP, _VP, i, i, i],
        "vx_run_ex": [_VP, _VP, _VP, i, i, i],
        "vx_alloc": [pp, i64, ctypes.c_int],
        "vx_host_word": [pp, pp],
        "vx_open": [pp, _VP],
        "vx_free": [_VP],
        "vx_close": [_VP],
        "vx_host_free": [_VP],
        "vx_handle": [_VP, _VP],
        "vx_reset": [_VP, _VP, ctypes.c_int],
        "vx_run": [_VP, _VP, _VP, ctypes.c_int],
    }.items():
        getattr(lib, name).argtypes = args
    lib.vx_bytes.restype = lib.vx_bytes_ex.restype = i64
    lib.vx_late.restype = i64
    return lib


def _ok(error, what):
    if error:
        raise RuntimeError(f"DCP exchange: {what} failed with HIP error {error}")


def _device(device):
    d = torch.device(device)
    return torch.device(d.type, torch.cuda.current_device()) if d.index is None else d


class Exchange:
    """The inboxes of one DCP group. All ranks create and close it together."""

    ALIGN = 16  # bytes, of the result

    def __init__(self, group, device, heads):
        self.ranks, self.heads = group.world_size, heads
        self.group, self.device = group, _device(device)
        self.ticks = 0  # time limit in ticks of the 100 MHz clock
        self.own, self.state, self.peers, self.opened = {}, {}, {}, []
        self.host, self.flag = _VP(), _VP()
        error = handles = None
        try:
            with torch.cuda.device(self.device):
                handles = self._create()
        except Exception as e:  # the other ranks must hear of it
            error = e
        every = self._gather(handles)
        if error is None and all(every):
            try:
                with torch.cuda.device(self.device):
                    self._connect(every)
            except Exception as e:
                error = e
        if not all(self._gather(error is None and all(every))):
            self._release()
            raise RuntimeError(f"DCP exchange: no inboxes ({error or 'other rank'})")

    def _gather(self, x):
        return _gather(self.group.cpu_group, self.ranks, x)

    def _create(self):
        from vllm.platforms.rocm import on_gfx1250

        if not on_gfx1250():
            raise RuntimeError("this is not a gfx1250")
        limit = os.environ.get("VLLM_K31_EXCHANGE_LIMIT_S", "120")
        self.ticks = int(float(limit) * 1e8)
        if not 0 < self.ticks < 1 << 63:
            raise ValueError(f"VLLM_K31_EXCHANGE_LIMIT_S={limit}")
        lib, handles = load(), {}
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("DCP device changed during startup")
        _ok(lib.vx_host_word(self.host, self.flag), "host word")
        for size in (SMALL, LARGE):
            box, state = _VP(), _VP()
            n = lib.vx_bytes_ex(size, self.ranks, self.heads)
            if n != 2 * (self.ranks - 1) * self.heads * size * (8192 + 128):
                raise RuntimeError("DCP inbox size mismatch")
            _ok(lib.vx_alloc(box, n, 1), "inbox allocation")
            self.own[size] = box
            _ok(lib.vx_alloc(state, 4096, 0), "state allocation")
            self.state[size] = state
            _ok(lib.vx_reset_ex(box, state, size, self.ranks, self.heads), "reset")
            handle = ctypes.create_string_buffer(64)
            _ok(lib.vx_handle(box, handle), "IPC handle")
            handles[size] = handle.raw
        return handles

    def _connect(self, every):
        for size in (SMALL, LARGE):
            self.peers[size] = [self.own[size].value] * self.ranks
            for rank, handles in enumerate(every):
                if rank != self.group.rank_in_group:
                    p = _VP()
                    handle = ctypes.create_string_buffer(handles[size], 64)
                    _ok(load().vx_open(p, handle), f"inbox of rank {rank}")
                    self.opened.append(p)
                    self.peers[size][rank] = p.value

    def _release(self):
        for p in self.opened:
            load().vx_close(p)
        self.opened = []
        self._gather(None)  # nobody frees an inbox that a peer still maps
        for p in (*self.own.values(), *self.state.values()):
            load().vx_free(p)
        if self.host.value:
            load().vx_host_free(self.host)
        self.own, self.state, self.host = {}, {}, _VP()

    def close(self):
        torch.cuda.synchronize(self.device)
        self._gather(None)
        self._release()

    def check(self):
        """Raise if an earlier call has given up."""
        if ctypes.c_uint32.from_address(self.host.value).value:
            raise RuntimeError(
                "DCP exchange: a message from another rank did not arrive within "
                f"{self.ticks / 1e8:.0f} s"
            )

    def run(self, o, lse, w_uv, out, seq_lens, query_start_loc):
        self.check()
        # Nothing below may leave this call out: the other ranks count on it.
        if (
            any(t.device != o.device for t in (lse, w_uv, out))
            or o.device != self.device
        ):
            raise RuntimeError("DCP device mismatch. Abort the group")
        if seq_lens is None:
            query_start_loc = None
        elif (
            query_start_loc is None
            or seq_lens.device != o.device
            or query_start_loc.device != o.device
        ):
            raise RuntimeError("Incomplete DCP request metadata")
        if seq_lens is not None and not (
            0 <= seq_lens.numel() <= MAX_SEQS
            and query_start_loc.numel() == seq_lens.numel() + 1
            and all(
                t.dtype == torch.int32 and t.is_contiguous()
                for t in (seq_lens, query_start_loc)
            )
        ):
            from vllm.v1.attention.ops.dcp import mask_dcp_empty_shards_

            mask_dcp_empty_shards_(lse, seq_lens, query_start_loc)
            seq_lens = query_start_loc = None
        lse, w_uv = lse.float(), w_uv.contiguous()
        if w_uv.data_ptr() % 16:
            w_uv = w_uv.clone()
        if min(lse.stride()) < 1:
            lse = lse.clone(memory_format=torch.contiguous_format)
        if o.stride(2) != 1 or (o.stride(0) | o.stride(1)) % 8 or o.data_ptr() % 16:
            o = o.clone(memory_format=torch.contiguous_format)
        if min(o.stride()) < 1 or o.stride(0) > (1 << 29):
            o = o.clone(memory_format=torch.contiguous_format)
        dst = out
        # The kernel writes heads while others are still read: never into an input.
        used = {
            t.untyped_storage().data_ptr()
            for t in (o, lse, w_uv, seq_lens, query_start_loc)
            if t is not None
        }
        if (
            not out.is_contiguous()
            or out.data_ptr() % self.ALIGN
            or out.untyped_storage().data_ptr() in used
        ):
            dst = torch.empty_like(out, memory_format=torch.contiguous_format)
        self.launch(o, w_uv, lse, dst, seq_lens, query_start_loc)
        if dst is not out:
            out.copy_(dst)

    def launch(self, o, w_uv, lse, dst, seq_lens, query_start_loc):
        size = SMALL if o.shape[0] <= SMALL * 32 else LARGE
        ptr = [None if t is None else t.data_ptr() for t in (seq_lens, query_start_loc)]
        ptr = [*(t.data_ptr() for t in (o, w_uv, lse, dst)), *ptr]
        ptr = (_VP * (8 + self.ranks))(
            *ptr, self.state[size], self.flag, *self.peers[size]
        )
        val = (ctypes.c_int64 * 11)(
            *o.stride()[:2],
            *lse.stride(),
            o.shape[0],
            self.group.rank_in_group,
            0 if seq_lens is None else seq_lens.numel(),
            LAG,
            0,
            size,
            self.ticks,
        )
        stream = torch.cuda.current_stream(o.device).cuda_stream
        _ok(
            load().vx_run_ex(stream, ptr, val, VARIANT, self.ranks, self.heads),
            "launch",
        )


def merge(manager, o, lse, w_uv, out, seq_lens=None, query_start_loc=None):
    """Merge and project local heads, retaining the normal route above capacity."""
    box = manager.group._k31_vupx
    rows, bf16 = o.shape[0], torch.bfloat16
    total = box.heads * box.ranks
    if rows == 0:
        return
    if rows <= LARGE * 32:
        if (
            o.shape[1:] != (total, LATENT)
            or lse.shape != (rows, total)
            or w_uv.shape != (total, LATENT, DIM)
            or out.shape != (rows, box.heads * DIM)
            or (o.dtype, w_uv.dtype, out.dtype) != (bf16, bf16, bf16)
        ):
            raise RuntimeError("DCP projection ABI changed. Abort the group")
        return box.run(o, lse, w_uv, out, seq_lens, query_start_loc)
    latent = manager.combine(o, lse, seq_lens=seq_lens, query_start_loc=query_start_loc)
    n = latent.shape[1]
    torch.bmm(
        latent.transpose(0, 1),
        w_uv[manager.group.rank_in_group * n :][:n],
        out=out.view(rows, n, -1).transpose(0, 1),
    )


def _gather(cpu, n, data):
    out = [None] * n
    with torch.inference_mode(False):
        dist.all_gather_object(out, data, group=cpu)
    return out


def _engine():
    """The module with the Exchange to use: this one or flydsl."""
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

    if flydsl_kernel("vup_exchange"):
        from vllm.models.kimi_k3.amd.hip_kernels.vup_exchange import flydsl

        return flydsl
    return sys.modules[__name__]


@functools.cache
def _identity(engine):
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if not boot:
        raise RuntimeError("Missing host boot ID")
    key = hashlib.sha256(boot.encode())
    for f in engine.SOURCES:
        key.update(Path(f).read_bytes())
    return key.digest()


def attach(manager, heads, latent, dtype, base_e):
    """All DCP managers enter this function in the same order at startup. The switch
    must be the same on all ranks: without it no rank votes and nothing changes."""
    from vllm.models.kimi_k3.amd.hip_kernels import picked

    if "vup_exchange" not in picked():
        return None
    group = manager.group
    cpu = group.cpu_group
    ranks = dist.get_world_size(cpu)
    if ranks not in (4, 8):
        return None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Attach the DCP projection before capture")
    existing = getattr(group, "_k31_vupx", None)
    state = (
        "new"
        if not hasattr(group, "_k31_vupx")
        else "ready"
        if existing is not None
        else "failed"
    )
    vote = engine = None
    try:
        engine = _engine()
        if (
            ranks == group.world_size
            and dist.get_rank(cpu) == group.rank_in_group
            and engine.fits(ranks, heads)
            and latent == LATENT
            and dtype == torch.bfloat16
            and base_e
            and state != "failed"
            and (
                existing is None
                or (
                    existing.heads == heads
                    and existing.device == _device(manager.device)
                )
            )
        ):
            vote = (state, ranks, heads, _identity(engine))
    except Exception as error:
        logger.warning("DCP projection veto: %s", error)
    votes = _gather(cpu, ranks, vote)
    if not votes[0] or any(v != votes[0] for v in votes):
        return None
    if state == "new":
        group._k31_vupx = None
        try:
            group._k31_vupx = engine.Exchange(group, manager.device, heads)
            logger.info("%s kernel vup_exchange is on", engine.NAME)
        except Exception as error:
            logger.warning("%s kernel vup_exchange is not used: %s", engine.NAME, error)
    return None if group._k31_vupx is None else functools.partial(merge, manager)
