# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layout of the MXFP4 expert weights by memory die: blocks of 16 KB, each on the die of the
chiplets that read it. Converts at load."""

import os
import time
from typing import NamedTuple

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.rocm_moe_down_gfx1250 import launch_kernel
from vllm.model_executor.layers.fused_moe.rocm_near_memory_gfx1250 import (
    BLOCK,
    MIN_BYTES,
    _probe,
    die_of,
)

logger = init_logger(__name__)

_LOOKS = 96
_OTHER_DIE = 1.15

UP, DOWN = 9, 8
_STRIP = 15

NEAR_WEIGHTS = r"""
#ifndef NEAR
#define NEAR 0
#endif
__device__ __attribute__((always_inline)) inline size_t near_block(size_t expert, unsigned strip, unsigned later, int log) {
  if (NEAR == 0 || NEAR == 3) return (expert << log | strip) << 15 | later << 14;
  const size_t u = (expert << log | later << (log - 1) | (strip & ((1u << (log - 1)) - 1))) << 15;
  const unsigned die = strip >> (log - 1) ^ (unsigned)(u >> 17 ^ u >> 20 ^ u >> 23 ^ u >> 26) ^ (NEAR == 2);
  return u | (size_t)(die & 1) << 14;
}
__device__ __attribute__((always_inline)) inline int near_side(int group) { return by_chiplet(group) >> 2 & 1; }
"""


def block_order(kind: int, device: torch.device, experts: int = 64) -> torch.Tensor:
    old = torch.arange(experts << kind + 1, device=device)
    later, strip, expert = old & 1, (old >> 1) & ((1 << kind) - 1), old >> kind + 1
    half = kind - 1
    pair = expert << kind | later << half | strip & ((1 << half) - 1)
    return pair << 1 | (die_of(pair << _STRIP) ^ strip >> half)


def wanted() -> bool:
    return os.environ.get("VLLM_MUSE_NEAR_WEIGHTS") != "0"


def _blocks(weight: torch.Tensor) -> torch.Tensor:
    n, start = weight.numel() * weight.element_size(), weight.storage_offset()
    flat = torch.empty(0, dtype=torch.uint8, device=weight.device)
    flat.set_(weight.untyped_storage(), start * weight.element_size(), (n,))
    return flat.view(-1, BLOCK)


class _Look(NamedTuple):

    counted: int
    agree: int
    near: float
    far: float

    @property
    def follows_rule(self) -> bool:
        return self.counted >= _LOOKS // 3 and self.agree > 0.9 * self.counted


def _look(weight: torch.Tensor) -> _Look:
    n = weight.numel() * weight.element_size()
    if n < MIN_BYTES or weight.storage_offset():
        return _Look(0, 0, 0.0, 0.0)
    blocks = torch.arange(_LOOKS) * (n // BLOCK // _LOOKS | 1) % (n // BLOCK)
    there = blocks.to(weight.device)
    out = torch.zeros(_LOOKS, 8, 3, dtype=torch.int32, device=weight.device)
    args = weight.data_ptr(), there.data_ptr(), _LOOKS, out.data_ptr()
    launch_kernel(_probe(weight.device.index), "<2Qi4xQ", args, 8, 32)
    clocks = out.cpu().float()
    lower, upper = (clocks[:, k : k + 4].flatten(1).median(1).values for k in (0, 4))
    near, far = torch.minimum(lower, upper), torch.maximum(lower, upper)
    kept = far > _OTHER_DIE * near
    agree = ((lower > upper).long() == die_of(blocks * BLOCK))[kept]
    if not len(agree):
        return _Look(0, 0, near.median().item(), far.median().item())
    middle = near[kept].median().item(), far[kept].median().item()
    return _Look(len(agree), int(agree.sum()), *middle)


@torch.no_grad()
def place_(up: torch.Tensor, down: torch.Tensor) -> bool:
    """Lays both matrices of a layer out by die, in their own memory, or neither."""
    pairs = (_blocks(up), UP), (_blocks(down), DOWN)
    looks = _look(up), _look(down)
    if not all(look.follows_rule for look in looks):
        _layers[False] += 1
        logger.warning(
            "Muse expert weights of a layer keep AITER's order (%d so far, %d by die): "
            "results are the same",
            _layers[False],
            _layers[True],
        )
        return False
    for blocks, kind in pairs:
        if (key := (blocks.device, kind)) not in _orders:
            _orders[key] = block_order(kind, blocks.device)
        order = block_order(kind, blocks.device, 1)
        per = len(order)
        assert len(blocks) % per == 0
        for e in range(len(blocks) // per):
            place = blocks[e * per : (e + 1) * per]
            before = place.clone()
            there = order ^ die_of(torch.tensor(e * per * BLOCK, device=place.device))
            place[there] = before
            if e == _layers[True] % 64 and not torch.equal(place[there], before):
                raise RuntimeError("Muse expert weights: the copy by die differs")
    _layers[True] += 1
    logger.info_once(
        "Muse expert weights lie by die: every chiplet reads near memory",
        scope="process",
    )
    return True


def note_put_back(name: str, rows: int, path: str, *weights: torch.Tensor) -> None:
    now, last = time.monotonic(), _put_back.get((path, rows))
    _put_back[path, rows] = now
    if last is not None and now - last < 60:
        return
    logger.warning(
        "Muse experts: AITER's kernels serve a step of %d rows (%s); from %s on the weights "
        "are first copied back to its order, %.1f GiB a layer that stays in use. Such steps are slower.",
        rows,
        path,
        name or "a layer",
        sum(w.numel() * w.element_size() for w in weights) / 2**30,
    )


def in_aiter_order(weight: torch.Tensor, kind: int) -> torch.Tensor:
    blocks, key = _blocks(weight), (weight.device, kind)
    if key not in _copies:
        _copies[key] = torch.empty_like(blocks)
    torch.index_select(blocks, 0, _orders[key], out=_copies[key])
    view = torch.empty(0, dtype=weight.dtype, device=weight.device)
    return view.set_(_copies[key].untyped_storage(), 0, weight.shape, weight.stride())


_layers = {False: 0, True: 0}
_copies: dict[tuple[torch.device, int], torch.Tensor] = {}
_orders: dict[tuple[torch.device, int], torch.Tensor] = {}
_put_back: dict[tuple[str, int], float] = {}
