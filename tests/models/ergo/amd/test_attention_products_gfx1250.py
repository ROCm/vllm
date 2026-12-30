# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The QKV product behind which attention starts early, against a plain product."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.ergo.amd.ops.attention_products_gfx1250 import AttentionProducts

HIDDEN, INNER, COLUMNS = 8192, 2048, 2560


@pytest.fixture(scope="module")
def products():
    device = torch.device("cuda", torch.accelerator.current_device_index())
    made = AttentionProducts(COLUMNS, INNER, device)
    gen = torch.Generator(device).manual_seed(0)
    weight = torch.empty(COLUMNS, HIDDEN, dtype=torch.bfloat16, device=device)
    return made, weight.normal_(0, 0.01, generator=gen), gen


@pytest.mark.parametrize("rows", [256, 1, 448, 36, 300, 37, 129, 7, 33, 64, 224, 42, 16, 65, 32, 73, 35, 56, 49, 17, 63])
def test_sums_match_a_plain_product(products, rows):
    made, weight, gen = products
    for first in (True, False):
        x = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=weight.device)
        x.normal_(generator=gen)
        real = torch.tensor([rows - rows // 4], dtype=torch.int32, device=x.device)
        parts = made.qkv(x, weight, None, first, real)
        torch.accelerator.synchronize()
        got = parts.view(torch.float32)[:, :rows].sum(0, dtype=torch.float64)
        want = x.double() @ weight.double().T
        torch.testing.assert_close(got, want, rtol=0, atol=1e-5 * want.abs().max())
        other = made.sums[1 - made.turn]
        assert ((other if made.turn else other[:, :rows]) == -1).all()
        output, _ = made.attention_output()
        assert (output[real.item() : rows] == 0).all()
        output.fill_(-1)
    made.qkv(x, weight, None, True, real)
    made.attention_output()[0][:rows] = 0
    made.close()
    torch.accelerator.synchronize()
    assert (made.sums[0] == -1).all() and (made.outputs[0] == -1).all()
