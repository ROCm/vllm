# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The down projection of Muse Spark's MXFP4 experts on gfx1250 against the formula."""

import ctypes
import struct

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1250

if not on_gfx1250():
    pytest.skip("gfx1250 only", allow_module_level=True)

from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.utils.shuffle import moe_weight_decode_view

from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
    _aiter_raw,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import _swizzle_mxfp4
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.muse_spark.amd.ops.expert_down_gfx1250 import expert_down, prepare
from vllm.models.muse_spark.amd.ops.front_gfx1250 import MarkedRows, _launch
from vllm.models.muse_spark.amd.ops.near_weights_gfx1250 import DOWN, block_order

EXPERTS, SIZE = 64, 4096
DEVICE = torch.device("cuda", 0)


def _random_mxfp4(*shape: int) -> tuple[torch.Tensor, torch.Tensor]:
    codes = torch.randint(0, 256, (*shape, SIZE // 2), dtype=torch.uint8, device=DEVICE)
    scales = torch.randint(
        112, 125, (*shape, SIZE // 32), dtype=torch.uint8, device=DEVICE
    )
    return codes, scales


def _values(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=DEVICE, dtype=torch.float64)
    table = torch.cat((table, -table))
    pairs = torch.stack((codes & 15, codes >> 4), -1).long()
    blocks = table[pairs].flatten(-2).view(*codes.shape[:-1], -1, 32)
    return (blocks * torch.exp2(scales.double() - 127)[..., None]).flatten(-2)


@pytest.fixture(scope="module")
def weights():
    torch.manual_seed(0)
    codes, scales = _random_mxfp4(EXPERTS, SIZE)
    packed = moe_weight_decode_view(shuffle_weight(codes, layout=(16, 16)))
    blocks = packed.transpose(1, 2).reshape(-1, 16384)
    by_die = torch.empty_like(blocks)
    by_die[block_order(DOWN, DEVICE)] = blocks
    by_die = by_die.view(packed.transpose(1, 2).shape).transpose(1, 2)
    packed_scales = _aiter_raw(_swizzle_mxfp4(codes, scales, 4)[2]).clone()
    return codes, scales, {False: packed, True: by_die}, packed_scales


@pytest.mark.parametrize("near", [False, True])
@pytest.mark.parametrize("height", [16, 32, 64])
@pytest.mark.parametrize(
    "rows",
    [
        {},
        {63: 1},
        {0: 16, 1: 17, 40: 1},
        {e: 1 + e % 5 for e in range(64)},
        {e: 200 if e == 7 else 3 for e in range(0, 64, 2)},
        {e: 31 + e % 3 for e in range(64)},
        {e: 63 + e % 3 for e in range(0, 64, 3)},
        {e: 36 for e in range(64)},
        {e * 9 % 64: 288 for e in range(8)},
        {e * 9 % 64: 512 for e in range(8)},
        {e: 97 if e < 31 else 33 - (e == 63) for e in range(64)},
        {e: 65 if e < 62 else 33 for e in range(64)},
    ],
)
def test_rows_equal_the_product(weights, rows, height, near):
    codes, scales, packed, packed_scale = weights
    hist = torch.zeros(EXPERTS, dtype=torch.int32, device=DEVICE)
    for expert, count in rows.items():
        hist[expert] = count
    n = sum(rows.values())
    x, x_scale = _random_mxfp4(n + 8)
    halves = x_scale.view(n + 8, 2, 64).transpose(0, 1).contiguous() if near else x_scale
    args = x, halves, hist, packed[near], packed_scale, height
    if 64 + (n + 8 - 64) // height > (128 if near else 256):
        with pytest.raises(AssertionError):
            expert_down(*args, near=near)
        return
    out = expert_down(*args, near=near)
    at = 0
    for expert, count in sorted(rows.items()):
        inputs = _values(x[at : at + count], x_scale[at : at + count])
        want = inputs @ _values(codes[expert], scales[expert]).T
        got = out[at : at + count].double()
        assert (got - want).norm() < 3e-3 * want.norm()
        assert ((got - want).norm(dim=1) < 1e-2 * want.norm(dim=1)).all()
        at += count


_LATE = r"""#include <hip/hip_runtime.h>
struct Part { const int *from; int *to; long words; };
extern "C" __global__ __launch_bounds__(256) void late(Part a, Part b, Part c) {
  for (const Part &p : {a, b, c}) {
    const long long begun = wall_clock64();
    while (wall_clock64() - begun < 3000) __builtin_amdgcn_s_sleep(1);
    for (long i = threadIdx.x; i < p.words; i += 256) p.to[i] = p.from[i];
    __syncthreads();
  }
}
"""


@pytest.mark.parametrize("height", [16, 32, 64])
@pytest.mark.parametrize("last", ["codes", "scales", "hist"])
def test_waits_for_rows_on_their_way(weights, height, last):
    _, _, packed, packed_scale = weights
    routes = [(20 if e % 3 else 64) if height == 64 else e % 4 for e in range(EXPERTS)]
    hist = torch.tensor(routes, dtype=torch.int32, device=DEVICE)
    total = int(hist.sum())
    n = total + 7 & ~7
    x, x_scale = _random_mxfp4(n)
    words = x.view(torch.int32)
    words[words == 0x88888888 - 2**32] = 0
    halves = x_scale.view(n, 2, 64).transpose(0, 1).contiguous().view(n, 128)
    given = {"codes": x, "scales": halves, "hist": hist}
    rest = packed[True], packed_scale, height
    want = expert_down(*given.values(), *rest, near=True)
    marks = MarkedRows(DEVICE).take()
    to = {name: getattr(marks, name)[: len(v)] for name, v in given.items()}
    prepare(DEVICE)
    module, writer = ctypes.c_void_p(), ctypes.c_void_p()
    _check(_hip().hipModuleLoadData(ctypes.byref(module), compile_hip(_LATE)), "load")
    _check(_hip().hipModuleGetFunction(ctypes.byref(writer), module, b"late"), "late")
    args = b"".join(
        struct.pack("<2Qq", given[k].data_ptr(), to[k].data_ptr(), given[k].nbytes // 4)
        for k in sorted(given, key=lambda k: k == last)
    )
    _launch(writer, 1, 256, args, False, DEVICE)
    got = expert_down(*to.values(), *rest, near=True, beside=True)
    torch.cuda.synchronize()
    assert torch.equal(got[:total], want[:total])
