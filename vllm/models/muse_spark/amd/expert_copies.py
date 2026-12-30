# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copies of some routed experts on the next of the four GPUs. The routes of a step are dealt out
over both places, the same way on all ranks. VLLM_MUSE_EXPERT_COPIES: experts a GPU."""

import ctypes
import os
import time
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, _IpcHandle

from . import more_weights
from .ops import expert_moves_gfx1250 as kernels
from .ops import expert_ring_gfx1250 as ring
from .ops.expert_layer_bf16_gfx1250 import packed_order
from .ops.near_weights_gfx1250 import DOWN, UP, block_order, place_

if TYPE_CHECKING:
    from .model import MuseSparkModel

logger = init_logger(__name__)

RANKS, PLACES, BLOCK = 4, 64, kernels.BLOCK
_WEIGHTS = "w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"
_KINDS = UP, DOWN, None, None
_PACKED = "packed", "packed"
_WORDS = BLOCK // 8
CHECK_EVERY = 16


def wanted() -> int:
    """How many experts a GPU has copied; 0: none."""
    copies = int(more_weights.setting("VLLM_MUSE_EXPERT_COPIES", "32"))
    if copies not in (0, 32):
        raise ValueError(f"VLLM_MUSE_EXPERT_COPIES={copies}: 0 or 32")
    if copies and os.environ.get("VLLM_MUSE_MOVES", "0") != "0":
        logger.warning_once("Muse expert copies: off, experts move (VLLM_MUSE_MOVES)")
        return 0
    return copies


def _bytes(weight: torch.Tensor) -> torch.Tensor:
    assert weight.shape[0] == PLACES and weight.stride(0) * PLACES == weight.numel()
    storage = weight.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=weight.device).set_(storage)


@torch.no_grad()
def place_with_room(layer: torch.nn.Module, copies: int) -> bool:
    whole = []
    for name in _WEIGHTS:
        weight = getattr(layer, name)
        old = weight.data
        size = old.numel() * old.element_size()
        start = old.storage_offset() * old.element_size()
        torch.cuda.empty_cache()
        new = torch.empty(size // PLACES * (PLACES + copies), dtype=torch.uint8, device=old.device)
        new[:size] = _bytes(old)[start : start + size]
        view = torch.empty(0, dtype=old.dtype, device=old.device)
        weight.data = view.set_(new.untyped_storage(), 0, old.shape, old.stride())
        whole.append(new)
    return place_(*whole[:2])


def _export(pointer: int) -> tuple[bytes, int]:
    hip, p, z = _hip(), ctypes.c_void_p, ctypes.c_size_t
    start, size, handle = p(), z(), _IpcHandle()
    hip.hipMemGetAddressRange.argtypes = [ctypes.POINTER(p), ctypes.POINTER(z), p]
    _check(hip.hipMemGetAddressRange(ctypes.byref(start), ctypes.byref(size), pointer), "address range")
    _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), start), "IPC handle")
    return ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle)), pointer - start.value


def _open(raw: bytes) -> int:
    there = ctypes.c_void_p()
    _check(_hip().hipIpcOpenMemHandle(ctypes.byref(there), _IpcHandle.from_buffer_copy(raw), 1), "IPC open")
    return there.value


def _blocks(sizes: list[int], copies: int, device: torch.device, kinds=_KINDS) -> tuple[torch.Tensor, ...]:
    out: list[list[torch.Tensor]] = [[] for _ in range(5)]
    first = 0
    for i, (size, kind) in enumerate(zip(sizes, kinds)):
        n = size // BLOCK
        assert n * BLOCK == size
        if kind is None:
            order = torch.arange((PLACES + copies) * n, device=device)
        elif kind == "packed":
            order = packed_order(n, range(PLACES + copies), device)
        else:
            order = block_order(kind, device, PLACES + copies)
        order = order.view(PLACES + copies, n)
        expert = torch.arange(copies, device=device)[:, None].expand(copies, n)
        number = first + torch.arange(n, device=device)[None].expand(copies, n)
        columns = torch.full_like(expert, i), order[:copies], order[PLACES:], expert, number
        for to, x in zip(out, columns):
            to.append(x.reshape(-1))
        first += n
    return tuple(torch.cat(x) for x in out)


def _bring(layers: list[list[torch.Tensor]], kinds: tuple, copies: int, model: str = "Muse") -> None:
    start, group = time.monotonic(), get_tp_group()
    rank, device = group.rank_in_group, layers[0][0].device
    tensors = [t for layer in layers for t in layer]
    torch.cuda.synchronize(device)
    exported: list = [None] * RANKS
    dist.all_gather_object(exported, [_export(t.data_ptr()) for t in tensors], group=group.cpu_group)
    opened = [(_open(raw), at) for raw, at in exported[rank - 1]]
    from_ = torch.tensor([base + at for base, at in opened], device=device).view(-1, len(kinds))
    here = torch.tensor([t.data_ptr() for t in tensors], device=device).view_as(from_)
    sizes = [t.numel() // (PLACES + copies) for t in layers[0]]
    which, owners, ours, expert, number = _blocks(sizes, copies, device, kinds)
    sums = torch.zeros(2, len(layers), copies, dtype=torch.int64, device=device)
    for i in range(len(layers)):
        there, own = from_[i][which] + owners * BLOCK, here[i][which]
        kernels.copy_blocks(torch.stack((there, own + ours * BLOCK), 1))
        for k, place in enumerate((owners, ours)):
            kernels.sum_blocks(torch.stack((own + place * BLOCK, number * _WORDS, expert), 1), sums[k, i])
    given, got = sums.cpu()
    torch.cuda.synchronize(device)
    for base, _ in opened:
        _check(_hip().hipIpcCloseMemHandle(ctypes.c_void_p(base)), "IPC close")
    every: list = [None] * RANKS
    dist.all_gather_object(every, (given, got), group=group.cpu_group)
    if not all(torch.equal(every[r][1], every[r - 1][0]) for r in range(RANKS)):
        raise RuntimeError(f"{model} expert copies: the copies differ from the originals")
    logger.info(
        "%s expert copies: %d experts of each GPU in %d layers lie on the next one too, %.1f GiB a GPU, in %.2f s",
        model,
        copies,
        len(layers),
        sum(sizes) * copies * len(layers) / 2**30,
        time.monotonic() - start,
    )


@torch.no_grad()
def fill(model: "MuseSparkModel") -> int:
    """Collective, after loading: brings the copies over."""
    group = get_tp_group()
    copies, routed, bf16, why = wanted(), [], [], None
    if copies and group.world_size != RANKS:
        why = "not four GPUs"
    for layer in model.layers if copies and why is None else ():
        x = layer.feed_forward.experts.routed_experts
        if hasattr(x, "copied_places"):
            routed.append(x)
            if not x.near_weights or x.copied_places != copies:
                why = f"{x.layer_name}: memory for the copies does not lie by die"
        elif hasattr(x, "packed_experts"):
            bf16.append(x)
        else:
            continue
        ids = torch.arange(RANKS * PLACES) - group.rank_in_group * PLACES
        there = torch.where((ids >= 0) & (ids < PLACES), ids, -1)
        if not torch.equal(x._expert_map.cpu().long(), there):
            why = f"{x.layer_name}: experts in another order"
    if copies and why is None and not routed:
        why = "no layer with 4-bit experts"
    packed = len(bf16) if all(x.packed_experts is not None for x in bf16) else 0
    answers: list = [None] * group.world_size
    dist.all_gather_object(answers, (copies, len(routed), why, packed), group=group.cpu_group)
    if any(a[:3] != (copies, len(routed), None) for a in answers) or not copies:
        if any(a[0] for a in answers):
            logger.warning("Muse expert copies: off, their memory stays unused: %s", answers)
        return 0
    kernels.prepare(routed[0].w13_weight.device)
    _bring([[_bytes(getattr(x, name).data) for name in _WEIGHTS] for x in routed], _KINDS, copies)
    for x in routed:
        x.quant_method.moe_kernel.fused_experts.copies = copies
    if bf16 and all(a[3] == len(bf16) for a in answers):
        _bring([list(x.packed_experts) for x in bf16], _PACKED, copies)
        for x in bf16:
            x.packed_copies = copies
    elif bf16:
        logger.info("Muse expert copies: none in the %d layers with BF16 experts, which are not packed", len(bf16))
    return copies


class DealingCheck:

    def __init__(self, tally: torch.Tensor, model: str = "Muse", switch: str | None = None) -> None:
        self.switch = switch or f"VLLM_{model.upper()}_EXPERT_COPIES"
        group, self.tally, self.model = get_tp_group(), tally, model
        self.rank, self.steps, self.turn = group.rank_in_group, 0, 0
        box = ctypes.c_void_p()
        _check(_hip().hipExtMallocWithFlags(ctypes.byref(box), ctypes.c_size_t(ring.BOX), 0), "memory")
        _check(_hip().hipMemsetD32(box, 0, ring.BOX // 4), "memory")
        torch.cuda.synchronize(tally.device)
        every: list = [None] * RANKS
        dist.all_gather_object(every, _export(box.value), group=group.cpu_group)
        addresses = [box.value if r == self.rank else _open(raw) + at for r, (raw, at) in enumerate(every)]
        self.boxes = torch.tensor(addresses, dtype=torch.int64, device=tally.device)
        self.said = torch.zeros(2, dtype=torch.int32, pin_memory=True)
        self.seen = self.said.numpy()
        ring.prepare_check(tally.device)

    def wrong(self) -> bool:
        return bool(self.seen[1])

    def before(self) -> None:
        if self.wrong():
            logger.error(
                "%s expert copies: rank %d ends the server. The GPUs assigned experts differently "
                "in one of the last %d steps; results of these steps can be wrong. Start with %s=0.",
                self.model,
                self.rank,
                3 * CHECK_EVERY,
                self.switch,
            )
            for handler in (*logger.handlers, *(logger.parent.handlers if logger.parent else ())):
                handler.flush()
            os._exit(1)
        self.steps += 1
        if self.steps % CHECK_EVERY == 0:
            self.turn += 1
            if self.turn - int(self.seen[0]) > 100:
                logger.warning_once(f"{self.model} expert copies: the GPUs' assignments of experts have not been compared for %d steps", 100 * CHECK_EVERY)
            ring.check(self.tally, self.boxes, self.said, self.rank, self.turn)


def _say_what_it_costs(vllm_config: Any, model: "MuseSparkModel") -> None:
    kernels_, sessions = getattr(model.stages, "kernels", {}), vllm_config.scheduler_config.max_num_seqs
    experts = kernels_.get("experts")
    used = [
        *(["up to 39 rows"] if experts is not None and experts.copies and experts.layer is not None and experts.front is not None else ()),
        *(["40 rows and more"] if experts is not None and experts.copies and "owned_rows" in kernels_ else ()),
    ]
    if len(used) < 2:
        logger.warning("Muse expert copies: used by decode steps of %s; the memory for them is taken in any case", " and ".join(used) or "no size")
    if sessions > more_weights.FEW_REQUESTS:
        logger.info(
            "Muse expert copies: for up to %d requests at a time (--max-num-seqs is %d). For more of them, "
            "VLLM_MUSE_MORE_WEIGHTS=0 leaves the memory to the KV cache.",
            more_weights.FEW_REQUESTS,
            sessions,
        )


def model_state_cls(base: type) -> type:
    """`base`, comparing the GPUs' dealing in front of some steps."""

    class MuseCopiesModelState(base):
        def __init__(self, vllm_config, model, encoder_cache, device) -> None:
            super().__init__(vllm_config, model, encoder_cache, device)
            self.dealing = None
            if wanted():
                _say_what_it_costs(vllm_config, model.model)
                experts = getattr(model.model.stages, "kernels", {}).get("experts")
                if experts is not None and experts.copies:
                    self.dealing = DealingCheck(experts.tally)

        def preprocess_state(self, input_batch, *args) -> None:
            super().preprocess_state(input_batch, *args)
            if self.dealing is not None:
                self.dealing.before()

    return MuseCopiesModelState
