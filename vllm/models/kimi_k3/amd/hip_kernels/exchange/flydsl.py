# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP exchange with AITER's FlyDSL kernel, behind the interface of merge.py."""

from pathlib import Path

import torch
from aiter.ops.flydsl.dcp_mailbox import combine_gfx1250
from aiter.ops.flydsl.kernels.dcp_mailbox import combine_gfx1250 as kernels

from .merge import MAX_ROWS, PACKS, compatible

__all__ = ["SOURCES", "Inbox", "compatible", "submit"]

SOURCES = [
    *(
        Path(__file__).with_name(name)
        for name in ("flydsl.py", "merge.py", "__init__.py")
    ),
    combine_gfx1250.__file__,
    kernels.__file__,
]


class _Pool:
    """Nothing to export: AITER's op allocates and maps after the vote."""

    handle = bytes(64)
    op = None

    def __init__(self, device):
        gpu = torch.cuda.get_device_properties(device)
        bus = f"{gpu.pci_domain_id:04x}:{gpu.pci_bus_id:02x}:{gpu.pci_device_id:02x}"
        self.bus = bus.encode().ljust(32, b"\0")

    def close_peer_buffers(self):
        """Part of close."""

    def close(self):
        """Collective."""
        if self.op is not None:
            self.op.close()
            self.op = None


class Inbox:
    def __init__(self, device, world, rank, slot):
        self.device, self.world, self.rank, self.slot = device, world, rank, slot
        self.pool = _Pool(device)

    def connect(self, handles, group, heads):
        max_rows = min(self.slot // (PACKS * heads), MAX_ROWS)
        self.pool.op = combine_gfx1250.DcpLseCombine(
            group, self.device, heads, 512, max_rows
        )
        self.pool.op.preload()
        self.pool.op.exit_on_failure()  # a replayed graph runs no check

    def close(self):
        self.pool.close_peer_buffers()
        self.pool.close()


def submit(group, o, lse, seq, qsl, rank, base_e, requests):
    inbox = group._k31_merge_inbox
    if (
        not compatible(group, o, lse, seq, qsl, rank, base_e, requests)
        or inbox.world != group.world_size
        or inbox.rank != rank
        or inbox.device != o.device
    ):
        raise RuntimeError("DCP ABI changed after agreement. Abort the entire group")
    if seq.numel() > requests:
        seq = seq[:requests]
    return inbox.pool.op(o, lse, seq, qsl, heads_first=True, checked=True)
