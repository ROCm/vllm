# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft's BF16 matrices for 65 to 128 rows against the fp64 product."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.muse_spark.amd.ops.draft_wide_gfx1250 import FORMS, WideProducts
from vllm.models.muse_spark.amd.stages import clear_tags

COLUMNS = {"coefs": 2048, "qkv": 2560, "gated": 14336, "down": 8192}
SIZES = [65, 72, 73, 80, 88, 96, 104, 112, 120, 127, 128]


@pytest.fixture(scope="module")
def products():
    return WideProducts(torch.device("cuda", torch.cuda.current_device()))


def random(shape, seed, scale=1.0):
    gen = torch.Generator("cuda").manual_seed(seed)
    return torch.randn(shape, device="cuda", generator=gen).mul_(scale).bfloat16()


def check(form, y, x, w):
    want = x.double() @ w.double().T
    if FORMS[form][-1]:
        gate, value = want.bfloat16().double().chunk(2, dim=1)
        want = torch.nn.functional.silu(gate).bfloat16().double() * value
    error = (y.double() - want).norm(dim=1) / want.norm(dim=1)
    assert error.max().item() < 3e-3


@pytest.mark.parametrize("form", FORMS)
def test_one_use_in_a_recorded_step(products, form):
    inputs = FORMS[form][1]
    w = random((COLUMNS[form], inputs), 1, 0.02)
    for rows in SIZES:
        x = torch.zeros(rows, inputs, dtype=torch.bfloat16, device="cuda")
        products(form, x, w)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            clear_tags()
            y = products(form, x, w)
        for i in range(4):
            x.copy_(random((rows, inputs), 100 * rows + i))
            graph.replay()
            torch.cuda.synchronize()
            check(form, y, x, w)
        del graph
