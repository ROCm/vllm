# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Norms and cache insert of a prompt's whole-context layer in one launch, bit for bit against the
two launches that it replaces."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm import _custom_ops as ops
from vllm.models.ergo.amd.ops import prefill_store_gfx1250 as joint
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
)

KV_HEADS, HEADS, DIM, EPS = 2, 16, 128, 1e-6


def _two_launches(qkv, cache, slots, weights, scales, heads):
    if heads:
        kinds = (heads, KV_HEADS, KV_HEADS, DIM, EPS, *weights)
    else:
        kinds = (1, 1, KV_HEADS, DIM, EPS, weights[1], weights[1])
    ops.fused_qk_norm_rope(qkv, *kinds, None, False, None)
    k, v = qkv.unflatten(1, (-1, DIM))[:, heads:].split(KV_HEADS, dim=1)
    to = cache.transpose(1, 2).view(torch.float8_e4m3fn).split(DIM, dim=-1)
    triton_reshape_and_cache_flash(k, v, *to, slots, "fp8_e4m3", *scales)


@pytest.mark.parametrize(
    "rows, page",
    [(n, 128) for n in (1, 3, 33, 257, 2047, 2049, 5000, 8192, 8193, 16384)]
    + [(257, 32), (5000, 64)],
)
@pytest.mark.parametrize("heads", [HEADS, 0])
@pytest.mark.parametrize("scales", [(1.0, 1.0), (1.25, 0.75)])
def test_same_bits_as_two_launches(rows, page, heads, scales):
    gen = torch.Generator("cuda").manual_seed(rows)
    device = gen.device
    size = torch.exp2(torch.randint(-12, 13, (rows + 2, 1), device=device, generator=gen))
    columns = (heads + 2 * KV_HEADS) * DIM
    raw = torch.randn(rows + 2, columns, device=device, generator=gen) * size
    raw[0] = raw[-1] = torch.nan
    raw[1, :DIM] = 0
    raw = raw.bfloat16()
    weights = [torch.randn(DIM, device=device, generator=gen) * 4 for _ in range(2)]
    scales = [torch.tensor(x, device=device) for x in scales]
    slots = torch.randperm(rows + 3 * page, device=device, generator=gen)[:rows]
    if rows > 1:
        slots[rows // 2] = -1
    blocks = rows // page + 4
    cache = torch.randint(0, 127, (blocks, page, KV_HEADS, 2 * DIM), dtype=torch.uint8, device=device)
    cache = cache.transpose(1, 2)
    ours, theirs = (cache.clone(memory_format=torch.preserve_format) for _ in "12")
    one, two = raw.clone(), raw.clone()
    queries = joint.prefill_store(one[1:-1], ours, slots, *weights, EPS, *scales)
    _two_launches(two[1:-1], theirs, slots, weights, scales, heads)
    assert not torch.equal(theirs, cache)
    assert torch.equal(ours, theirs)
    normed = two[1:-1, : heads * DIM].reshape(queries.shape)
    assert torch.equal(queries.view(torch.int16), normed.view(torch.int16))
    real = torch.ones(rows + 2, dtype=torch.bool, device=device)
    real[1 + rows // 2] = rows == 1
    assert torch.equal(one[real].view(torch.int16), raw[real].view(torch.int16))
