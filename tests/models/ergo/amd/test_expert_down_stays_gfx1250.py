# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The experts' down for prompts in workgroups that stay on their unit: the same bits as AITER's
own kernel in every row of a route, nothing written behind them."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
from aiter.ops.triton.moe.moe_routing.routing import (
    ExptData,
    RoutingData,
    compute_expt_data_torch,
)

from vllm.model_executor.layers.fused_moe import rocm_moe_down_stays_gfx1250 as stays
from vllm.model_executor.layers.fused_moe import rocm_near_memory_gfx1250 as near
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    get_aiter_mx_scale_swizzle,
)

from .test_expert_down_gfx1250 import rand

LAYOUT = {"w_by_input": True, "near": True}
PLACES = 80
ROWS = 4096 * 8


@pytest.fixture(scope="module")
def operands():
    gen = torch.Generator("cuda").manual_seed(2)
    x = torch.randn(ROWS, 4096, device="cuda", generator=gen).to(torch.float8_e4m3fn)
    scale = rand(gen, 118, 124, ROWS, 128)
    w = rand(gen, 0, 256, PLACES * near.PER_EXPERT).view(PLACES, 16, 4096, 256)
    return x, scale, w, rand(gen, 118, 122, PLACES, 16, 16, 4096)


def routes(case: str, tile: int, places: int) -> torch.Tensor:
    h = torch.zeros(places, dtype=torch.int32)
    if case == "borders":
        edges = [1, tile // 2 - 1, tile // 2, tile // 2 + 1, tile - 1, tile, tile + 1]
        h[: len(edges)] = torch.tensor(edges)
        h[-1] = 3 * tile - 1
    elif case == "one row":
        h[-1] = 1
    elif case == "many":
        gen = torch.Generator().manual_seed(places)
        h = torch.randint(0, 6 * tile, (places,), generator=gen).int()
        h[torch.rand(places, generator=gen) < 0.2] = 0
        h[h.cumsum(0) > ROWS] = 0
    return h.cuda()


@pytest.mark.parametrize("places", [64, PLACES])
@pytest.mark.parametrize("tile", [64, 128])
@pytest.mark.parametrize("case", ["none", "one row", "borders", "many"])
def test_same_bits(operands, case, tile, places):
    x, scale, w, w_scale = operands
    w, w_scale = w[:places], w_scale[:places]
    hist = routes(case, tile, places)
    e = compute_expt_data_torch(hist, places, ROWS, tile)
    tables = tuple(
        t.cuda() for t in (hist, e.token_offs_raw, e.token_offs_pad, e.block_pid_map)
    )
    live = int(hist.sum())
    want = moe_gemm_a8w4(
        *(x, w, scale, w_scale),
        routing_data=RoutingData(tile, None, hist, places, 8, ExptData(*tables)),
        swizzle_mx_scale=get_aiter_mx_scale_swizzle(),
        **LAYOUT,
    ).view(ROWS, 8192)
    assert stays.serves(x, w, hist, tile, LAYOUT, False)
    size = "test", tile, places
    for _ in range(3):
        for t in [torch.empty_like(want) for _ in range(3)]:
            t.view(torch.uint8).fill_(0x7F)
        del t
        got = stays.down(
            *(x, scale, w, w_scale, tables, tile, size), written=lambda y: (y[:live],)
        )
        assert torch.equal(got[:live].view(torch.int16), want[:live].view(torch.int16))
        assert bool((got[live:].view(torch.uint8) == 0x7F).all())
        assert not stays.counters(x.device).any()


def test_what_it_leaves_to_the_other_kernel(operands):
    x, _, w, _ = operands
    hist = torch.zeros(PLACES + 1, dtype=torch.int32, device="cuda")
    own = hist[:PLACES]
    assert stays.serves(x, w, own, 128, LAYOUT, False)
    assert not stays.serves(x, w, own, 128, LAYOUT, True)
    assert not stays.serves(x, w, hist, 128, LAYOUT, False)
    assert not stays.serves(x, w, own, 32, LAYOUT, False)
    assert not stays.serves(x, w, own, 128, {"w_by_input": True}, False)
    assert not stays.serves(x, w, own, 128, {**LAYOUT, "split_scales": True}, False)
