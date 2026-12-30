# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The row-skipping expert down projection against the fp64 product of its operands."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.model_executor.layers.fused_moe.rocm_moe_down_gfx1250 import down, relayout_

EXPERTS, HIDDEN, INTERMEDIATE = 64, 8192, 4096
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

DELAY = (
    "-DDELAY={ unsigned z_ = RFL((unsigned)__builtin_readcyclecounter() * 2654435761u "
    "+ w * 104729u); z_ ^= z_ >> 15; if ((z_ & 7) == 0) for (unsigned i_ = 0; "
    "i_ < (z_ >> 8 & 63); i_++) __builtin_amdgcn_s_sleep(1); }"
)


def rand(gen, lo, hi, *shape):
    return torch.randint(lo, hi, shape, dtype=torch.uint8, device="cuda", generator=gen)


@pytest.fixture(scope="module")
def weights():
    gen = torch.Generator("cuda").manual_seed(0)
    values = rand(gen, 0, 256, EXPERTS, HIDDEN, INTERMEDIATE // 2)
    scales = rand(gen, 118, 122, EXPERTS, HIDDEN, INTERMEDIATE // 32)
    table = torch.tensor(FP4 + [-v for v in FP4], dtype=torch.float64, device="cuda")
    exact = {}
    for e in range(0, EXPERTS, 9):
        nibbles = torch.stack((values[e] & 15, values[e] >> 4), -1).flatten(1)
        scale = torch.exp2(scales[e].double() - 127).repeat_interleave(32, 1)
        exact[e] = table[nibbles.long()] * scale
    return relayout_(values, scales), exact


def make(gen, experts, tiles, rows, live):
    sizes = torch.randint(1, rows + 1, (tiles,), generator=gen, device="cuda")
    sizes = sizes.sort(descending=True).values.tolist()
    n, first, words = sum(sizes), 0, []
    act = torch.zeros(n, INTERMEDIATE, dtype=torch.uint8, device="cuda")
    for i, size in enumerate(sizes):
        on = torch.rand(INTERMEDIATE, device="cuda", generator=gen) < live
        some = torch.rand(size, INTERMEDIATE, device="cuda", generator=gen) < 0.7
        values = rand(gen, 1, 0x60, size, INTERMEDIATE)
        act[first : first + size] = values * (on & some)
        words.append(experts[i % len(experts)] | (size - 1) << 8 | first << 12)
        first += size
    table = torch.full((tiles + 9,), -1, dtype=torch.int32, device="cuda")
    table[:tiles] = torch.tensor(words, dtype=torch.int32)
    return act.view(torch.float8_e4m3fn), rand(gen, 118, 132, n, 128), table


def check(weights, seed, tiles, rows, live, defines=()):
    layout, exact = weights
    gen = torch.Generator("cuda").manual_seed(seed)
    act, scale, table = make(gen, list(exact), tiles, rows, live)
    y, squares = down(act, scale, layout, table, defines=defines)
    x = act.double() * torch.exp2(scale.double() - 127).repeat_interleave(32, 1)
    want = torch.empty(len(act), HIDDEN, dtype=torch.float64, device="cuda")
    for word in table[:tiles].tolist():
        first = word >> 12
        part = slice(first, first + (word >> 8 & 15) + 1)
        want[part] = x[part] @ exact[word & 255].T
    error = (y.double() - want).norm(dim=1)
    assert (error <= 2.5e-3 * want.norm(dim=1)).all()
    blocks = want.square().view(len(act), 128, 64).sum(-1)
    assert torch.allclose(squares.double(), blocks, rtol=1e-3, atol=0)


CASES = [(1, 1, 0.1), (3, 16, 0.5), (12, 3, 0.2), (17, 4, 0.2), (17, 16, 1.0)]
CASES += [(33, 5, 0.3), (40, 9, 0.45), (48, 1, 0.05), (64, 16, 0.6), (100, 2, 0.15), (280, 16, 0.4)]


@pytest.mark.parametrize("tiles,rows,live", CASES)
def test_against_fp64(tiles, rows, live, weights):
    for seed in range(3):
        check(weights, seed, tiles, rows, live)


def test_inputs_of_zeros(weights):
    layout, exact = weights
    act, scale, table = make(
        torch.Generator("cuda").manual_seed(1), list(exact), 5, 7, 0.0
    )
    y, squares = down(act, scale, layout, table)
    assert not y.any() and not squares.any()


@pytest.mark.parametrize("tiles,rows,live", CASES)
def test_random_delays(tiles, rows, live, weights):
    for seed in range(20):
        check(weights, 100 + seed, tiles, rows, live, defines=(DELAY,))
