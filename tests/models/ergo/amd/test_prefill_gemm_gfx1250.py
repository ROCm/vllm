# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The matrices of prompt steps: every tile against fp64, with ragged last rows."""

import pytest
import torch

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.ergo.amd.ops.prefill_gemm_gfx1250 import (
    DRAFT_CONTEXT,
    OUTPUT,
    QKV,
    TABLES,
    PromptMatrix,
    tile_of,
)


def rows_of(shape):
    first, tiles = TABLES[shape]
    last = tiles[-1][0]
    rows = {first, first + 7, 4037, 7603, *(m + d for m, _ in tiles for d in (-1, 0, 1))}
    return sorted(m for m in rows if first <= m <= last and tile_of(m, shape))


def weight_of(shape):
    gen = torch.Generator("cuda").manual_seed(0)
    w = torch.randn(*shape, device="cuda", generator=gen) * 0.02
    return w.to(torch.bfloat16)


@pytest.mark.parametrize("shape", TABLES)
def test_against_fp64(shape):
    weight = weight_of(shape)
    kernel, why = PromptMatrix.of(weight)
    assert why is None
    want_w = weight.double().t()
    for rows in rows_of(shape):
        gen = torch.Generator("cuda").manual_seed(rows)
        x = torch.randn(rows + 64, shape[1], device="cuda", generator=gen)
        power = torch.randint(-6, 7, (rows + 64, 1), device="cuda", generator=gen)
        x *= torch.exp2(power)
        x[rows:] = float("nan")
        x = x.to(torch.bfloat16)[:rows]
        assert kernel.serves(x)
        out = kernel(x, weight)
        assert out.shape == (rows, shape[0]) and out.dtype == torch.bfloat16
        want = x.double() @ want_w
        off = (out.double() - want).norm(dim=1) / want.norm(dim=1)
        assert off.max().item() < 2.2e-3, rows


@pytest.mark.parametrize("shape", [QKV, OUTPUT, DRAFT_CONTEXT])
def test_later_layers_use_their_own_tensors(shape):
    weight = weight_of(shape)
    gen = torch.Generator("cuda").manual_seed(1)
    kernel, layers = PromptMatrix(shape), []
    for rows in (2337, 5003, 2337, 2337, 5003):
        x = torch.randn(rows, shape[1], device="cuda", generator=gen).to(torch.bfloat16)
        w = weight[torch.randperm(shape[0], device="cuda", generator=gen)]
        layers.append((x, w, kernel(x, w)))
    for x, w, out in layers:
        assert torch.equal(out, PromptMatrix(shape)(x, w))


def test_other_sizes_and_weights_are_left_to_the_caller():
    weight = weight_of(QKV)
    kernel = PromptMatrix(QKV)
    first, tiles = TABLES[QKV]
    x = weight.new_zeros(tiles[-1][0] + 1, QKV[1])
    assert not kernel.serves(x)
    assert not kernel.serves(x[: first - 1])
    assert PromptMatrix.of(weight[:, : QKV[1] // 2])[0] is None
