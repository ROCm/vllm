# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The coefficients of a DFlash2 half and its convolution in front, above 128 rows, against fp64."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.muse_spark.amd.ops.draft_attention_chain_gfx1250 import (
    DraftAttentionChain,
)
from vllm.models.muse_spark.amd.stages import clear_tags

H, GROUPS, BLOCK = 8192, 512, 8


class Arrived:

    def __init__(self, rows: int) -> None:
        self.tags = torch.full((rows, 32), 7, dtype=torch.int32, device="cuda")

    def gate(self, x):
        return self.tags.data_ptr(), 7

    def keep(self, *tensors) -> None:
        pass


def random(shape, seed, scale=1.0):
    gen = torch.Generator("cuda").manual_seed(seed)
    return torch.randn(shape, device="cuda", generator=gen).mul_(scale).bfloat16()


def error(got, want):
    return ((got.double() - want).norm(dim=1) / want.norm(dim=1)).max().item()


@pytest.fixture(scope="module")
def chain():
    device = torch.device("cuda", torch.cuda.current_device())
    return DraftAttentionChain(Arrived(384), device)


@pytest.mark.parametrize("rows", [136, 184, 256, 264, 328, 384])
def test_against_fp64(chain, rows):
    project = random((4 * GROUPS, H), 1, H**-0.5)
    table = random((2, H), 2).float()
    x = [torch.zeros(rows, H, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    first = torch.empty(rows, H, dtype=torch.bfloat16, device="cuda")

    def step():
        clear_tags()
        y, coefs = chain.enter_wide(x[0], project, table, barrier=True)
        first.copy_(y)
        first.mul_(1)
        return (first, coefs), chain.enter_wide(x[1], project, table, barrier=False)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        halves = step()
    for i in range(3):
        for k in range(2):
            x[k].copy_(random((rows, H), 10 * i + k))
        graph.replay()
        torch.cuda.synchronize()
        for rows_in, (y, coefs) in zip(x, halves, strict=True):
            c = rows_in.double() @ project.double().T
            assert error(coefs[:, 2 * GROUPS :], c[:, 2 * GROUPS :]) < 3e-3
            now, back = c.bfloat16().double()[:, : 2 * GROUPS].chunk(2, dim=1)
            now, back = (t.repeat_interleave(H // GROUPS, dim=1) for t in (now, back))
            before = rows_in.double().roll(1, dims=0)
            before[::BLOCK] = 0
            want = (table[0] + now) * rows_in.double() + (table[1] + back) * before
            assert error(y, want) < 5e-3
