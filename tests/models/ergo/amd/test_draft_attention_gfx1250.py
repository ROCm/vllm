# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft block's attention from the raw QKV projection, against FP64."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.ergo.amd.ops.draft_attention_gfx1250 import (
    draft_attention,
    score_bound,
)

KV_HEADS, HEADS, DIM, WINDOW = 2, 16, 128, 4096
EPS, SCALE = 1e-6, DIM**-0.5


def turned(x, weight, cos_sin):
    x = x.double()
    x = x / (x.square().mean(-1, keepdim=True) + EPS).sqrt() * weight.double()
    (a, b), (c, s) = x.chunk(2, -1), cos_sin.double().chunk(2, -1)
    return torch.cat([a * c - b * s, b * c + a * s], -1).float().bfloat16()


FEW = [5000, None, 0, 703]
MANY = FEW + [97 * i for i in range(32)]
LONG = FEW + [1500 + 57 * i for i in range(60)]


@pytest.mark.parametrize("contexts", [FEW, MANY, LONG], ids=["few", "many", "long"])
@pytest.mark.parametrize("rows,page", [(1, 64), (6, 64), (6, 128), (8, 128)])
@pytest.mark.parametrize("strong", [False, True])
def test_matches_fp64(contexts, rows, page, strong):
    requests = len(contexts)
    device = torch.device("cuda", torch.accelerator.current_device_index())
    gen = torch.Generator(device).manual_seed(0)
    first = torch.tensor([c or 0 for c in contexts], device=device)
    blocks = (int(first.max()) + rows) // page + 1
    table = torch.arange(requests * blocks, dtype=torch.int32, device=device)
    table = table.flip(0).view(requests, blocks)
    cache = torch.full(
        (requests * blocks, KV_HEADS, page, 2 * DIM), torch.nan, device=device
    ).bfloat16()
    positions = (first[:, None] + torch.arange(rows, device=device)).flatten()
    slots = table[:, 0].new_full((requests, rows), -1, dtype=torch.int64)
    angles = torch.arange(int(first.max()) + rows, device=device)[:, None] / 1e6 ** (
        torch.arange(0, DIM, 2, device=device) / DIM
    )
    cos_sin = torch.cat([angles.cos(), angles.sin()], -1).bfloat16()
    weights = [torch.rand(DIM, device=device, generator=gen) + 0.5 for _ in range(2)]
    qkv = torch.randn(
        requests * rows, (HEADS + 2 * KV_HEADS) * DIM, device=device, generator=gen
    ).bfloat16()
    q, k, v = qkv.view(requests, rows, -1, DIM).split([HEADS, KV_HEADS, KV_HEADS], 2)
    turn = cos_sin[positions].view(requests, rows, 1, DIM)
    q, k = turned(q, weights[0], turn), turned(k, weights[1], turn)

    want = torch.zeros(requests, rows, HEADS, DIM, dtype=torch.float64, device=device)
    for i, context in enumerate(contexts):
        if context is None:
            continue
        old = torch.randn(
            context, KV_HEADS, 2 * DIM, device=device, generator=gen
        ).bfloat16()
        if strong and context:
            old[context // 2, 0, :DIM] = 0.5 * q[i, 0, 0]
        at = torch.arange(context, device=device)
        cache[table[i, at // page].long(), :, at % page] = old
        new = positions.view(requests, rows)[i]
        slots[i] = table[i, new // page].long() * page + new % page
        keys = torch.cat([old, torch.cat([k[i], v[i]], -1)]).double()
        at = torch.arange(context + rows, device=device)
        hidden = (at > new[:, None]) | (at <= new[:, None] - WINDOW)
        scores = torch.einsum(
            "rhqd,khd->rhqk",
            q[i].view(rows, KV_HEADS, -1, DIM).double() * SCALE,
            keys[..., :DIM],
        ).masked_fill(hidden[:, None, None], -torch.inf)
        out = torch.einsum("rhqk,khd->rhqd", scores.softmax(-1), keys[..., DIM:])
        want[i] = out.flatten(1, 2)

    live = torch.tensor([c is not None for c in contexts], device=device)
    lengths = torch.where(live, first + rows, 0).int()
    starts = torch.arange(requests + 1, dtype=torch.int32, device=device) * rows
    batch = (cache, table, lengths, starts, rows, slots.flatten())
    rotation = (positions, cos_sin, WINDOW, True)
    got = draft_attention(qkv, *batch, *weights, EPS, SCALE, *rotation)

    error = (got.view_as(want) - want)[live].norm(dim=-1) / want[live].norm(dim=-1)
    assert error.max() < 2**-8
    written = cache.transpose(1, 2).flatten(0, 1)[slots[live].flatten()]
    inserted = torch.cat([k, v], -1)[live].flatten(0, 1)
    torch.testing.assert_close(written, inserted, rtol=2**-7, atol=1e-3)

    bad = torch.zeros_like(live)
    bad[2::3] = True
    qkv.view(requests, rows, -1)[bad] = torch.nan
    got = draft_attention(qkv, *batch, *weights, EPS, SCALE, *rotation)
    good = live & ~bad
    error = (got.view_as(want) - want)[good].norm(dim=-1) / want[good].norm(dim=-1)
    assert got.view_as(want)[bad & live].isnan().all() and error.max() < 2**-8


def test_score_bound_is_reached_by_equal_vectors():
    weight = torch.full((DIM,), 2.0)
    x = torch.full((DIM,), 3.0, dtype=torch.float64)
    none = torch.cat([torch.ones(DIM // 2), torch.zeros(DIM // 2)])
    key = turned(x, weight, none).double()
    bound = score_bound(weight, weight, SCALE)
    assert (key @ key * SCALE / torch.log(torch.tensor(2.0))).item() == pytest.approx(
        bound, rel=1e-3
    )
