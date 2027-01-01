# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Agree on one DCP route at the first eager call of a group. Until then, and in graphs captured before it, the
stock collectives run. All ranks must have the same VLLM_K31_HIP_KERNELS."""

import functools
import hashlib
import logging
from pathlib import Path

import torch
import torch.distributed as dist

logger = logging.getLogger("vllm.k31.exchange")
_FAILED = object()


@functools.cache
def on():
    """Whether the environment asks for this kernel. Without it no rank votes and nothing changes."""
    from .. import picked

    return "exchange" in picked()


def _reports(cpu, world, data):
    with torch.inference_mode(False):
        x = torch.tensor(data, dtype=torch.int64, device="cpu")
        peers = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(peers, x, group=cpu)
    return [v.tolist() for v in peers]


def _provider():
    from .. import flydsl_kernel, hip_kernel

    kernel = hip_kernel("exchange")
    return kernel.load() if kernel is not None and flydsl_kernel("exchange") else kernel


def _elect(cpu, group, o, lse, seq, qsl, rank, base_e, n, page, capacity, provider):
    world = dist.get_world_size(cpu)
    if world not in (2, 4, 8):
        return None
    if str(dist.get_backend(cpu)) != "gloo":
        raise RuntimeError("DCP exchange requires a Gloo CPU group")
    # Local export is noncollective. Disabled or incompatible workers send a
    # fixed-size veto, even when the kernel or its library failed to import.
    box = kernel = None
    tag, bus, handle = bytes(32), bytes(32), bytes(64)
    rows, gathered = o.shape[:2] if o.dim() >= 2 else (-1, -1)
    slot = (
        capacity
        if capacity is not None
        else 512 * 64 * max(96 // world, gathered // world)
    )
    try:
        kernel = provider()
        if (
            kernel is not None
            and group.world_size == world
            and rank == dist.get_rank(cpu)
            and 0 < slot <= 512 * 64 * 48
            and slot % 64 == 0
            and kernel.compatible(group, o, lse, seq, qsl, rank, base_e, n)
        ):
            host = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            if not host:
                raise RuntimeError("Missing host boot ID")
            key = hashlib.sha256(
                f"exchange-2:{Path(kernel.__file__).name}:{host}".encode()
            )
            for path in kernel.SOURCES:
                key.update(Path(path).read_bytes())
            box = kernel.Inbox(o.device, world, rank, slot)
            bus, handle = box.pool.bus, box.pool.handle
            tag = key.digest()
    except Exception as exc:
        logger.warning("Local DCP exchange veto: %s", exc)
    sched = [rows, gathered, n, page]
    votes = _reports(
        cpu,
        world,
        [*sched, slot, int(box is not None and any(tag)), *tag, *bus, *handle],
    )
    if any(v[:4] != sched for v in votes):
        if box is not None:
            box.pool.close()
        raise RuntimeError("DCP ranks disagree on warmup shape. Abort the group")
    # All workers must agree on capacity, implementation and host, with
    # distinct PCI devices. Nobody maps a peer until this check succeeds.
    if (
        not votes[0][5]
        or any(v[:38] != votes[0][:38] for v in votes)
        or len({tuple(v[38:70]) for v in votes}) != world
    ):
        if box is not None:
            box.pool.close()
        return None
    ok = True
    try:
        box.connect([bytes(v[70:]) for v in votes], group, gathered // world)
    except Exception as exc:
        logger.warning("Local DCP mapping veto: %s", exc)
        ok = False
    if not all(v[0] for v in _reports(cpu, world, [int(ok)])):
        box.pool.close_peer_buffers()
        dist.barrier(group=cpu)
        box.pool.close()
        return None
    box.heads = gathered // world
    group._k31_merge_inbox = box
    return kernel


def try_exchange(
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
    provider=_provider,
):
    """The merged output, or None: the caller runs the stock collectives. All ranks of the group make the same calls,
    so the row count, the capture state and the vote give the same answer on each of them."""
    cpu = group.cpu_group
    n = (
        num_decodes
        if num_decodes is not None
        else (0 if qsl is None else qsl.numel() - 1)
    )
    # This step sees partial outputs only. KV page size affects the producer,
    # never the mapping of a (head,row) to a Lamport inbox location.
    page = 0 if page_size is None else page_size
    route = getattr(group, "_k31_exchange_route", None)
    if route is None:
        if (
            torch.cuda.is_current_stream_capturing()
        ):  # the vote needs the CPU: leave it to the first eager call
            return None
        group._k31_exchange_route = _FAILED
        kernel = _elect(
            cpu, group, o, lse, seq, qsl, rank, base_e, n, page, slot_packs, provider
        )
        route = group._k31_exchange_route = (cpu, kernel)
    if route is _FAILED or route[0] is not cpu:
        raise RuntimeError("DCP exchange failed or communicator replaced")
    kernel = route[1]
    if kernel is None:
        return None
    try:
        box = group._k31_merge_inbox
        # Only shared scheduler dimensions select a different collective.
        # Device state, flags and local pointers may never trigger fallback.
        rows = o.size(0)
        if not 1 <= rows <= 512 or not 1 <= n <= 512:
            return None
        if rows * box.heads * 64 > box.slot:
            return None
        if o.size(1) != box.heads * box.world:
            raise RuntimeError("DCP head count changed. Abort the entire group")
        return kernel.submit(group, o, lse, seq, qsl, rank, base_e, n)
    except Exception:
        group._k31_exchange_route = _FAILED
        raise
