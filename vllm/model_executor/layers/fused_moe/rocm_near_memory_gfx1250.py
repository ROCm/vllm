# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layout of the MXFP4 expert weights by memory die: blocks of 16 KB, each on the die of the
chiplets that read it. Converts at load and checks the readers."""

import ctypes
import functools
import os
from typing import NamedTuple

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

BLOCK = 16384
PER_EXPERT = 16 << 20
_BLOCKS = PER_EXPERT // BLOCK
MIN_BYTES = 128 << 20

NEAR_DIE = r"""
__device__ inline int near_up_die(int e, int column, int step) {
  return (column >> 11 ^ step ^ step >> 3 ^ (column >> 10 & 1) ^ e >> 2) & 1;
}
__device__ inline int near_down_die(int e, int slice, int row) {
  return (slice >> 3 ^ row >> 8 ^ row >> 11 ^ (slice >> 2 & 1) ^ e >> 2) & 1;
}
"""


def _parity(x: torch.Tensor, bits: tuple[int, ...]) -> torch.Tensor:
    return functools.reduce(torch.bitwise_xor, (x >> b & 1 for b in bits))


def die_of(offset: torch.Tensor) -> torch.Tensor:
    return _parity(offset, (14, 17, 20, 23, 26))


def _places(plain: torch.Tensor, half: torch.Tensor, expert: int) -> torch.Tensor:
    offset = expert * PER_EXPERT + plain * 2 * BLOCK
    return plain * 2 + (die_of(offset) ^ half)


@functools.cache
def _up_order(place_bit: int, device: torch.device) -> torch.Tensor:
    tile, step, four = torch.meshgrid(
        *(torch.arange(n, device=device) for n in (16, 16, 4)), indexing="ij"
    )
    return _places((tile & 7) << 6 | step << 2 | four, tile >> 3, place_bit * 4)


@functools.cache
def _down_order(place_bit: int, device: torch.device) -> torch.Tensor:
    part, block = torch.meshgrid(
        *(torch.arange(n, device=device) for n in (16, 64)), indexing="ij"
    )
    return _places((part & 7) << 6 | block, part >> 3, place_bit * 4)


def up_order(expert: int, device: torch.device) -> torch.Tensor:
    return _up_order(expert >> 2 & 1, device)


def down_order(expert: int, device: torch.device) -> torch.Tensor:
    """[slice of 512 outputs, 64 input rows]: as `up_order`."""
    return _down_order(expert >> 2 & 1, device)


def storage_bytes(weight: torch.Tensor) -> torch.Tensor:
    """The storage as it lies, whatever the view on it."""
    n = weight.numel() * weight.element_size()
    start = weight.storage_offset() * weight.element_size()
    flat = torch.empty(0, dtype=torch.uint8, device=weight.device)
    return flat.set_(weight.untyped_storage(), start, (n,))


def pack_up_(expert_bytes: torch.Tensor, expert: int) -> None:
    """[4096 columns][4096 bytes] of one expert, in place."""
    plain = expert_bytes.view(16, 4, 32, 2, 16, 2, 128).permute(0, 4, 1, 5, 2, 3, 6)
    order = up_order(expert, expert_bytes.device).flatten()
    expert_bytes.view(_BLOCKS, BLOCK)[order] = plain.reshape(_BLOCKS, BLOCK)


def pack_down_(expert_bytes: torch.Tensor, expert: int) -> None:
    """[16 slices][4096 rows][256 bytes] of one expert, in place."""
    order = down_order(expert, expert_bytes.device).flatten()
    expert_bytes.view(_BLOCKS, BLOCK)[order] = expert_bytes.clone().view(_BLOCKS, BLOCK)


def unpack_up(expert_bytes: torch.Tensor, expert: int) -> torch.Tensor:
    order = up_order(expert, expert_bytes.device).flatten()
    blocks = expert_bytes.view(_BLOCKS, BLOCK)[order]
    return blocks.view(16, 16, 4, 2, 32, 2, 128).permute(0, 2, 4, 5, 1, 3, 6).flatten()


def unpack_down(expert_bytes: torch.Tensor, expert: int) -> torch.Tensor:
    order = down_order(expert, expert_bytes.device).flatten()
    return expert_bytes.view(_BLOCKS, BLOCK)[order].flatten()


@torch.no_grad()
def place_(up: torch.Tensor, down: torch.Tensor, looked_at: int = 0) -> bool:
    """Lays both matrices of a layer out in their own memory, or neither."""
    pair = [storage_bytes(w) for w in (up, down)]
    if not all(follows_rule(w) for w in pair):
        return False
    kinds = ((pack_up_, unpack_up), (pack_down_, unpack_down))
    for weight, (pack, unpack) in zip(pair, kinds, strict=True):
        for e in range(weight.numel() // PER_EXPERT):
            place = weight[e * PER_EXPERT : (e + 1) * PER_EXPERT]
            before = place.clone() if e == looked_at else None
            pack(place, e)
            if before is not None and not torch.equal(unpack(place, e), before):
                raise RuntimeError(f"Expert weights by die: {pack.__name__}: the copy differs")
    return True


def copies_wanted() -> int:
    if (value := os.environ.get("VLLM_ERGO_EXPERT_COPIES")) is None:
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
        few = (
            config is not None
            and config.scheduler_config.max_num_seqs <= 32
            and config.parallel_config.tensor_parallel_size == 4
            and os.environ.get("VLLM_ERGO_MOVES", "0") == "0"
        )
        value = "16" if few else "0"
    copies = int(value)
    if copies not in range(0, 33, 8):
        raise ValueError(f"VLLM_ERGO_EXPERT_COPIES={copies}: 0, 8, 16, 24 or 32")
    return copies


@torch.no_grad()
def with_room(weight: torch.Tensor, copies: int) -> torch.Tensor:
    places, step = weight.shape[0], weight.stride(0)
    assert step * places == weight.numel()
    old = storage_bytes(weight)
    torch.cuda.empty_cache()
    new = old.new_zeros(len(old) // places * (places + copies))
    new[: len(old)] = old
    view = torch.empty(0, dtype=weight.dtype, device=weight.device)
    shape = (places + copies, *weight.shape[1:])
    return view.set_(new.untyped_storage(), 0, shape, weight.stride())


def note(placed: bool) -> None:
    _layers[placed] += 1
    if placed:
        logger.info_once("Expert weights lie by die: every workgroup reads near memory.")
    elif _refused():
        logger.info_once("Expert weights keep the checkpoint's order as asked for.")
    else:
        logger.warning(
            "Expert weights of a layer keep the checkpoint's order (%d so far, %d by "
            "die). Results are the same.",
            _layers[False],
            _layers[True],
        )


_layers = {False: 0, True: 0}

_PROBE = r"""
#include <hip/hip_runtime.h>
extern "C" __global__ __launch_bounds__(32) void probe(const char *base, const long *blocks, int n, int *out) {
  if (threadIdx.x) return;
  unsigned engine, sum = 0;
  asm volatile("s_sendmsg_rtn_b32 %0, 0x87\n\ts_wait_kmcnt 0x0" : "=s"(engine));
  const int chiplet = engine >> 16 & 7;
  for (int i = 0; i < n; i++) {
    const int k = (i + chiplet) % n;
    const char *at = base + blocks[k] * 16384 + chiplet * 6 * 256;
    for (int j = 0; j < 4; j++) {
      unsigned long long from, to;
      unsigned x;
      asm volatile("s_wait_loadcnt 0x0\n\ts_get_shader_cycles_u64 %1\n\tglobal_load_b32 %0, %3, off\n\ts_wait_loadcnt 0x0\n\ts_get_shader_cycles_u64 %2"
                   : "=&v"(x), "=&s"(from), "=&s"(to) : "v"(at + j * 256) : "memory");
      sum += x;
      if (j) out[(k * 8 + chiplet) * 3 + j - 1] = (int)min(to - from, 100000ull);
    }
  }
  if (sum == 0x9e3779b9u) out[0] = 0;
}
"""
_SAMPLE = 96


@functools.cache
def _probe(device: int) -> ctypes.c_void_p:
    from .rocm_moe_down_gfx1250 import load_kernel

    return load_kernel(_PROBE, "probe")


def _refused() -> bool:
    wish = os.environ.get("VLLM_ERGO_NEAR_WEIGHTS")
    return wish in ("0", f"not{torch.cuda.current_device()}")


def follows_rule(weight: torch.Tensor) -> bool:
    if weight.numel() < MIN_BYTES or weight.storage_offset() != 0:
        return False
    if _refused():
        return False
    from .rocm_moe_down_gfx1250 import launch_kernel

    device, n = weight.device, weight.numel() // BLOCK
    blocks = torch.arange(_SAMPLE, device=device) * (n // _SAMPLE | 1) % n
    out = torch.zeros(_SAMPLE, 8, 3, dtype=torch.int32, device=device)
    pointers = (weight.data_ptr(), blocks.data_ptr())
    launch_kernel(_probe(device.index), "<2Qi4xQ", (*pointers, _SAMPLE, out.data_ptr()), 8, 32)
    clocks = out.cpu().float()
    if not bool((clocks > 0).all()):
        raise RuntimeError("Expert weights: their dies could not be read")
    near = clocks[:, :4].flatten(1).median(1).values, clocks[:, 4:].flatten(1).median(1).values
    seen = (near[0] > near[1]).long()
    agree = int((seen == die_of(blocks.cpu() * BLOCK)).sum())
    return agree >= _SAMPLE * 7 // 8


class Sample(NamedTuple):
    """One expert's output for one input row, from the weights as the checkpoint has them."""

    expert: int
    x: torch.Tensor
    y: torch.Tensor


def _row_product(weight, scale, x: torch.Tensor) -> torch.Tensor:
    nibbles = torch.stack((weight & 15, weight >> 4), -1).flatten(1).long()
    value = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    value = torch.cat((value, -value))[nibbles].view(weight.shape[0], -1, 32)
    blocks = (value * x.view(-1, 32)).sum(-1)
    return (blocks * torch.exp2(scale.float() - 127)).sum(-1)


@torch.no_grad()
def take_sample(up, down, up_scale, down_scale) -> Sample:
    e = sum(_layers.values()) * 7 % up.shape[0]
    gen = torch.Generator(up.device).manual_seed(e)
    x = torch.randn(up.shape[2] * 2, device=up.device, generator=gen).bfloat16()
    parts = [t[e].view(torch.uint8) for t in (up, up_scale, down, down_scale)]
    act = _row_product(*parts[:2], x.float()).relu().square()
    return Sample(e, x, _row_product(*parts[2:], act))


def check_sample(sample: Sample, reader: str, rows: torch.Tensor) -> None:
    """`rows`: what a reader's launches made of `sample.x`, one or more times."""
    size = sample.y.norm().clamp(min=1e-30)
    error = float(((rows.float() - sample.y).norm(dim=1) / size).amax())
    if not (rows.shape[0] and error < 0.09):
        raise RuntimeError(
            f"Expert weights by die: {reader} gives rows off by {error:.0%} from the "
            f"checkpoint's (expert {sample.expert} of the rank, {rows.shape[0]} rows); "
            "start with VLLM_ERGO_NEAR_WEIGHTS=0"
        )
    _seen[reader] = max(error, _seen.get(reader, 0.0))


def report() -> None:
    if _seen:
        logger.info(
            "Expert weights by die: %d layers near, %d not; kernels checked on one "
            "expert a layer, largest difference from the checkpoint's FP32 result: %s",
            _layers[True],
            _layers[False],
            ", ".join(f"{name} {error:.1%}" for name, error in _seen.items()),
        )


_seen: dict[str, float] = {}
