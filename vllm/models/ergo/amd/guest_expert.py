# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One expert of the GPU with the most routes is computed on the GPU with the fewest, in prefill
steps. Off by default."""

import ctypes
import os

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import rocm_moe_guest_gfx1250 as guest
from vllm.model_executor.layers.fused_moe import rocm_near_memory_gfx1250 as near_memory
from vllm.model_executor.layers.fused_moe.rocm_moe_down_gfx1250 import DownRows
from vllm.model_executor.layers.fused_moe.rocm_moe_sort_gfx1250 import RouteSort
from vllm.model_executor.utils import replace_parameter

from . import moves
from .ops.boundary_gfx1250 import _check, _hip, _IpcHandle

logger = init_logger(__name__)

RANKS, PLACES = 4, 64


SWITCH = "VLLM_ERGO_GUEST_EXPERT"


def wanted() -> bool:
    return os.environ.get(SWITCH, "0") != "0"


def unfit(vllm_config) -> str | None:
    if vllm_config.model_config.enable_sleep_mode:
        return "a server that can sleep"
    if vllm_config.kernel_config.monokernel:
        return "--monokernel, which takes 64 norm scales of each GPU"
    return None


def _weights(moe) -> list[torch.Tensor]:
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import _kernel_weights

    routed = moe.experts.routed_experts
    config = _experts(moe).quant_config
    up = _kernel_weights(routed.w13_weight_triton, config.w1_precision)[:2]
    down = _kernel_weights(routed.w2_weight_triton, config.w2_precision)[:2]
    return [*up, *down, routed.expert_output_norm_scale.data]


def _experts(moe):
    return moe.experts.routed_experts.quant_method.moe_kernel.fused_experts


def _blocker(moe) -> str | None:
    routed, slots = moe.experts.routed_experts, moe._expert_slot_map
    ids = torch.arange(RANKS * PLACES) - get_tp_group().rank_in_group * PLACES
    own = torch.where((ids >= 0) & (ids < PLACES), ids, -1)
    if moe.shared_fp8 is None or _experts(moe).route_sort is None:
        return "a layer whose routes are not sorted in one launch"
    if slots is None or not torch.equal(slots.cpu().long(), own):
        return "experts in another order"
    if not isinstance(routed.w2_weight_triton, DownRows):
        return "down weights that do not lie by input row"
    if not routed.w2_weight_triton.near:
        return "weights that do not lie by die"
    sizes = [guest.VALUES, guest.SCALES, guest.VALUES, guest.SCALES, guest.NORM]
    for weight, size in zip(_weights(moe), sizes):
        if weight.numel() * weight.itemsize != PLACES * size:
            return f"weights of {tuple(weight.shape)}"
    return None


def share(own: list[int], cpu_group, rank: int) -> list[list[int]]:
    """Collective: each address in `own` on all four GPUs, as this process sees them."""
    pointer, size_t, hip = ctypes.c_void_p, ctypes.c_size_t, _hip()
    look = hip.hipMemGetAddressRange
    look.argtypes = [ctypes.POINTER(pointer), ctypes.POINTER(size_t), pointer]
    handles: dict[int, bytes] = {}
    mine = []
    for address in own:
        base, size = pointer(), size_t()
        _check(look(ctypes.byref(base), ctypes.byref(size), address), "address range")
        if base.value not in handles:
            handle = _IpcHandle()
            _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), base), "IPC handle")
            handles[base.value] = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
        mine.append((base.value, address - base.value))
    every: list = [None] * RANKS
    dist.all_gather_object(every, (handles, mine), group=cpu_group)
    out = [[0] * RANKS for _ in own]
    for r, (theirs, places) in enumerate(every):
        opened = {}
        for raw_base, raw in theirs.items() if r != rank else ():
            there = pointer()
            handle = _IpcHandle.from_buffer_copy(raw)
            _check(hip.hipIpcOpenMemHandle(ctypes.byref(there), handle, 1), "IPC open")
            opened[raw_base] = there.value
        for i, (base, offset) in enumerate(places):
            out[i][r] = own[i] if r == rank else opened[base] + offset
    return out


class GuestSort:

    MIN_TOKENS = 4000

    def __init__(self, plain: RouteSort, picks_guest: RouteSort) -> None:
        self.plain, self.picks_guest = plain, picks_guest
        self.serves = plain.serves

    def __call__(self, ids: torch.Tensor):
        return (self.picks_guest if ids.shape[0] >= self.MIN_TOKENS else self.plain)(ids)


def _sum(x: torch.Tensor) -> int:
    words = x.contiguous().view(torch.uint8).view(torch.int64)
    return int((words * (torch.arange(len(words), device=x.device) * 2 + 1)).sum())


def _content(weights: list[torch.Tensor], place: int, near: bool) -> list[int]:
    unpack = near_memory.unpack_up, near_memory.unpack_down
    out = []
    for i, x in enumerate(weights):
        x = x.view(torch.uint8)
        out.append(_sum(unpack[i // 2](x, place) if near and i in (0, 2) else x))
    return out


@torch.no_grad()
def _check_loads(loaders: list, weights: list, rank: int, cpu_group) -> str | None:
    room = loaders[0].room
    sizes = [guest.VALUES, guest.SCALES, guest.VALUES, guest.SCALES, guest.NORM]
    starts = [guest.UP, guest.UP_SCALES, guest.DOWN, guest.DOWN_SCALES]
    found, have = [], []
    for i, (loader, own) in enumerate(zip(loaders, weights)):
        e = i * 7 % PLACES
        pieces = [near_memory.storage_bytes(w)[e * n : (e + 1) * n] for w, n in zip(own, sizes)]
        have.append(_content(pieces, e, loader.near))
        found.append({})
        for owner in range(RANKS):
            if owner == rank:
                continue
            words = [e | owner << 8 | rank << 16, 1, 0, 0]
            words = torch.tensor(words, dtype=torch.int32, device=room.device)
            for down in (False, True):
                loader(words, down, barrier=True)
            pieces = [room[a : a + n] for a, n in zip(starts, sizes)]
            pieces.append(near_memory.storage_bytes(own[4])[PLACES * guest.NORM :])
            found[-1][owner] = _content(pieces, PLACES, loader.near)
    every: list = [None] * RANKS
    dist.all_gather_object(every, have, group=cpu_group)
    bad = [(i, r) for i, x in enumerate(found) for r, y in x.items() if y != every[r][i]]
    return f"other bytes than their owner's, by layer and owner: {bad}" if bad else None


@torch.no_grad()
def fill(moes: list, unfit: str | None = None) -> torch.Tensor | None:
    group = get_tp_group()
    if group.world_size != RANKS or not moes:
        return None
    rank, why = group.rank_in_group, None
    if not wanted():
        why = "not asked for"
    elif unfit is not None:
        why = unfit
    elif moves.enabled():
        why = "experts that move"
    elif near_memory.copies_wanted():
        why = "expert copies"
    else:
        why = next(filter(None, map(_blocker, moes)), None)
    near = [bool(moe.experts.routed_experts.w2_weight_triton.near) for moe in moes] if why is None else []
    answers: list = [None] * RANKS
    dist.all_gather_object(answers, (why, near), group=group.cpu_group)
    if any(a != answers[0] or a[0] for a in answers):
        if any(a[0] != "not asked for" for a in answers):
            logger.warning("Ergo guest expert: off: %s", [a[0] or "other layers by die" for a in answers])
        return None
    device = moes[0]._expert_slot_map.device
    for moe in moes:
        routed = moe.experts.routed_experts
        norm = near_memory.with_room(routed.expert_output_norm_scale.data, 1)
        replace_parameter(routed, "expert_output_norm_scale", norm)
    weights = [_weights(moe) for moe in moes]
    pointers = [w.data_ptr() for layer in weights for w in layer]
    torch.cuda.synchronize(device)
    addresses = torch.tensor(share(pointers, group.cpu_group, rank)).view(-1, 5, RANKS)
    table = torch.cat((addresses[:, :2], torch.zeros_like(addresses[:, :1]), addresses[:, 2:]), 1)
    table = table.view(-1, 2, 3, RANKS).to(device)
    room = torch.empty(guest.ROOM, dtype=torch.uint8, device=device)
    tally = torch.zeros(4, dtype=torch.int32, device=device)
    loaders = [guest.Loader(rank, a, room, n) for a, n in zip(table, near)]
    whys: list = [None] * RANKS
    why = _check_loads(loaders, weights, rank, group.cpu_group)
    dist.all_gather_object(whys, why, group=group.cpu_group)
    if any(whys):
        raise RuntimeError(f"Ergo guest expert: {whys}")
    picks = RouteSort(device.index, PLACES + 1, rank, tally=tally, room=room.data_ptr())
    for moe, loader in zip(moes, loaders):
        experts = _experts(moe)
        experts.route_sort = GuestSort(experts.route_sort, picks)
        experts.guest_loader = loader
    logger.info_once(
        "Ergo guest expert: from %d rows on the emptiest GPU computes one expert of the busiest.",
        GuestSort.MIN_TOKENS,
    )
    return tally
