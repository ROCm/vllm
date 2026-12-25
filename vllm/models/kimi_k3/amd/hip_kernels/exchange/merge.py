# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP exchange: the merge of the partial outputs of 2, 4 or 8 ranks in one launch, 1 to 512 rows."""

import ctypes as C
import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

MAX_ROWS = 512
PACKS = 64


@functools.cache
def load():
    lib = C.CDLL(str(Path(__file__).with_name("fast.so")))
    p, i = C.c_void_p, C.c_int
    lib.run_merge.argtypes = [p, C.POINTER(C.c_int64), p, p, p, i, i, p, p, i, i, i]
    lib.run_merge.restype = i
    lib.timeouts.argtypes = []
    lib.timeouts.restype = C.c_int64
    lib.k31_make_inbox.argtypes = [p, i, i, C.POINTER(p), p, p]
    lib.k31_map_inbox.argtypes = [C.POINTER(p), p]
    lib.k31_unmap_inbox.argtypes = [p]
    lib.k31_free_inbox.argtypes = [p]
    return lib


def threads(rows, heads):
    """Largest power-of-two wave count up to eight keeping 256 groups if possible."""
    jobs = rows * heads
    return 32 << min(3, max(0, (jobs // 256).bit_length() - 1))


def compatible(group, o, lse, seq, qsl, rank, base_e, requests):
    world = group.world_size
    if not base_e or world not in (2, 4, 8) or group.rank_in_group != rank:
        return False
    if o.dim() != 3 or o.size(2) != 512 or o.size(1) % world:
        return False
    if not 1 <= o.size(1) // world <= 48 or o.size(1) > 192:
        return False
    if seq is None or qsl is None or seq.dim() != 1 or seq.numel() < requests:
        return False
    if qsl.shape != (requests + 1,) or lse.shape != o.shape[:2]:
        return False
    if (
        not o.is_cuda
        or o.device.index != torch.cuda.current_device()
        or o.data_ptr() % 16
    ):
        return False
    inputs = (
        (o, torch.bfloat16),
        (lse, torch.float32),
        (seq, torch.int32),
        (qsl, torch.int32),
    )
    return all(
        x.device == o.device
        and x.dtype == dt
        and x.is_contiguous()
        and not x.is_neg()
        and not x.is_conj()
        for x, dt in inputs
    )


class _Pool:
    """Only local allocation and handle export here. No peer waits or Store."""

    def __init__(self, device, world, slot):
        self.lib = load()
        self.own = C.c_void_p()
        self.mapped = []
        handle, bus = C.create_string_buffer(64), C.create_string_buffer(32)
        rc = self.lib.k31_make_inbox(
            torch.cuda.current_stream(device).cuda_stream,
            world,
            slot,
            C.byref(self.own),
            handle,
            bus,
        )
        if rc:
            raise RuntimeError(f"DCP allocation/export failed ({rc})")
        self.handle = handle.raw
        self.bus = bus.raw

    def map(self, handle):
        p = C.c_void_p()
        rc = self.lib.k31_map_inbox(C.byref(p), C.create_string_buffer(handle, 64))
        if rc:
            raise RuntimeError(f"DCP peer mapping failed ({rc})")
        self.mapped.append(p)
        return p.value

    def close_peer_buffers(self):
        while self.mapped:
            rc = self.lib.k31_unmap_inbox(self.mapped[-1])
            if rc:
                raise RuntimeError(f"DCP peer close failed ({rc})")
            self.mapped.pop()

    def close(self):
        if self.own.value:
            rc = self.lib.k31_free_inbox(self.own)
            if rc:
                raise RuntimeError(f"DCP inbox free failed ({rc})")
            self.own = C.c_void_p()


class Inbox:
    def __init__(self, device, world, rank, slot):
        self.world, self.rank, self.slot = world, rank, slot
        self.rounds = torch.zeros(2 * (slot // 32), device=device, dtype=torch.int32)
        self.pool = _Pool(device, world, slot)
        self.args = None

    def connect(self, handles):
        ptrs = [
            self.pool.own.value if i == self.rank else self.pool.map(h)
            for i, h in enumerate(handles)
        ]
        if len(ptrs) != self.world or not all(p and p % 16 == 0 for p in ptrs):
            raise RuntimeError("Invalid DCP IPC pointers")
        self.args = (C.c_int64 * (4 + self.world))(
            self.rounds.data_ptr(), self.slot, self.rank, self.world, *ptrs
        )

    def close(self):
        self.pool.close_peer_buffers()
        self.pool.close()


def submit(group, o, lse, seq, qsl, rank, base_e, requests):
    inbox = group._k31_merge_inbox
    if (
        not compatible(group, o, lse, seq, qsl, rank, base_e, requests)
        or inbox.world != group.world_size
        or inbox.rank != rank
        or inbox.rounds.device != o.device
        or inbox.args is None
    ):
        raise RuntimeError("DCP ABI changed after agreement. Abort the entire group")
    rows = o.size(0)
    heads = o.size(1) // inbox.world
    out = torch.empty((heads, rows, 512), device=o.device, dtype=o.dtype)
    rc = load().run_merge(
        torch.cuda.current_stream(o.device).cuda_stream,
        inbox.args,
        o.data_ptr(),
        lse.data_ptr(),
        out.data_ptr(),
        rows,
        heads,
        seq.data_ptr(),
        qsl.data_ptr(),
        requests,
        threads(rows, heads),
        2,
    )
    if rc:
        raise RuntimeError(f"DCP launch failed ({rc}). Abort the entire group")
    return out


@functools.cache
def _entry():
    if __package__:
        from . import try_exchange

        return try_exchange
    # The isolated test harness imports this file directly.
    spec = importlib.util.spec_from_file_location(
        "_exchange_vote", Path(__file__).with_name("__init__.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.try_exchange


def merge(
    group,
    o,
    lse,
    seq,
    qsl,
    rank,
    base_e,
    num_decodes=None,
    page_size=None,
    slot_packs=None,
):
    """The same for tests that load this file alone."""
    return _entry()(
        group,
        o,
        lse,
        seq,
        qsl,
        rank,
        base_e,
        num_decodes,
        page_size,
        slot_packs,
        provider=lambda: SimpleNamespace(
            __file__=__file__, Inbox=Inbox, compatible=compatible, submit=submit
        ),
    )
