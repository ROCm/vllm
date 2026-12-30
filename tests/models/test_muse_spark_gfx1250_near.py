# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's expert weights by die on gfx1250: writer and readers mean the same place."""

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

from vllm.model_executor.layers.fused_moe.rocm_near_memory_gfx1250 import die_of
from vllm.model_executor.layers.rocm_placement_gfx1250 import PLACEMENT
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.muse_spark.amd.ops import near_weights_gfx1250 as near_weights
from vllm.models.muse_spark.amd.ops.front_gfx1250 import _launch
from vllm.models.muse_spark.amd.ops.near_weights_gfx1250 import (
    DOWN,
    NEAR_WEIGHTS,
    UP,
    block_order,
    in_aiter_order,
    place_,
)

DEVICE = torch.device("cuda", 0)
_PLACES = (
    "#include <hip/hip_runtime.h>\n"
    + PLACEMENT
    + NEAR_WEIGHTS
    + r"""
extern "C" __global__ __launch_bounds__(256) void places(long long *out, int log) {
  const unsigned i = blockIdx.x * 256 + threadIdx.x, strip = i >> 1 & ((1u << log) - 1);
  out[i] = near_block(i >> (log + 1), strip, i & 1, log);
}
"""
)


@pytest.mark.parametrize("kind", [UP, DOWN])
@pytest.mark.parametrize("near", [0, 1])
def test_places(kind, near):
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_PLACES, flags=(f"-DNEAR={near}",))
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "load")
    _check(_hip().hipModuleGetFunction(ctypes.byref(fn), module, b"places"), "")
    n = 64 << kind + 1
    out = torch.zeros(n, dtype=torch.int64, device=DEVICE)
    _launch(fn, n // 256, 256, struct.pack("<Qi", out.data_ptr(), kind), False, DEVICE)
    torch.cuda.synchronize()
    old = torch.arange(n, device=DEVICE)
    if not near:
        assert torch.equal(out, old << 14)
        return
    assert torch.equal(out, block_order(kind, DEVICE) << 14)
    assert torch.equal(out.sort().values, old << 14)
    assert torch.equal(out >> kind + 15, old >> kind + 1)
    assert torch.equal(die_of(out), old >> kind & 1)


def test_place(monkeypatch):
    gen = torch.Generator(DEVICE).manual_seed(3)

    def matrix(rows, experts):
        shape = (experts, rows, 32768)
        kw = {"dtype": torch.uint8, "device": DEVICE, "generator": gen}
        return torch.randint(0, 256, shape, **kw).transpose(1, 2)

    look, right = near_weights._look, near_weights._Look(96, 96, 1.0, 2.0)
    monkeypatch.setattr(near_weights, "_look", lambda weight: right)
    up, down = matrix(512, 64), matrix(256, 64)
    before = up.clone(), down.clone()
    assert place_(up, down)
    assert not torch.equal(up, before[0]) and not torch.equal(down, before[1])
    assert torch.equal(in_aiter_order(up, UP), before[0])
    assert torch.equal(in_aiter_order(down, DOWN), before[1])
    monkeypatch.setattr(near_weights, "_look", look)
    small = matrix(512, 4)
    again = up.clone(), small.clone()
    assert not place_(up, small)
    assert torch.equal(up, again[0]) and torch.equal(small, again[1])
