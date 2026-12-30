# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention of window layers with both of its projections in one launch, against fp64."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.ergo.amd.ops import attention_half_gfx1250 as half
from vllm.models.ergo.amd.ops import attention_wide_gfx1250 as wide
from vllm.models.ergo.amd.ops.attention_products_gfx1250 import AttentionProducts

HIDDEN, HEADS, KV_HEADS, D, BLOCK, WINDOW = 8192, 16, 2, 128, 64, 512
EPS, SCALE = 1e-6, D**-0.5


def _normal(gen, *shape, scale=1.0):
    x = torch.empty(*shape, dtype=torch.bfloat16, device=gen.device)
    return x.normal_(0, scale, generator=gen)


class Step:

    def __init__(self, gen, rows, old, padding=0):
        device = gen.device
        self.rows, self.old, total = rows, old, sum(rows)
        blocks = [(o + n - 1) // BLOCK + 1 for n, o in zip(rows, old)]
        places = torch.randperm(sum(blocks), generator=gen, device=device).tolist()
        self.table = torch.zeros(len(rows) + padding, max(blocks), dtype=torch.int32)
        slots, positions, at = [], [], 0
        for r, (n, o, b) in enumerate(zip(rows, old, blocks)):
            self.table[r, :b] = torch.tensor(places[at : at + b])
            at += b
            positions += range(o, o + n)
            slots += [int(self.table[r, p // BLOCK]) * BLOCK + p % BLOCK for p in range(o, o + n)]
        self.cache = _normal(gen, sum(blocks), KV_HEADS, BLOCK, 2 * D)
        starts = [sum(rows[:i]) for i in range(len(rows) + 1)] + [total] * padding
        lengths = [n + o for n, o in zip(rows, old)] + [0] * padding
        as_int = dict(dtype=torch.int32, device=device)
        self.meta = (
            self.table.to(device),
            torch.tensor(lengths, **as_int),
            torch.tensor(starts, **as_int),
            torch.tensor(slots + [-1] * padding, device=device),
            torch.tensor(positions + [0] * padding, device=device),
        )
        self.x = _normal(gen, total + padding, HIDDEN)


def _reference(step, qkv_weight, out_weight, cos_sin, q_weight, k_weight):
    x, bf16 = step.x[: sum(step.rows)].double(), torch.bfloat16
    q, k, v = (x @ qkv_weight.double().T).to(bf16).double().split([2048, 256, 256], -1)
    positions = step.meta[4][: x.shape[0]]
    cos, sin = cos_sin[positions].double().chunk(2, -1)

    def turned(t, weight):
        t = t.unflatten(-1, (-1, D))
        t = t * (t.square().mean(-1, keepdim=True) + EPS).rsqrt() * weight.double()
        a, b = t[..., ::2], t[..., 1::2]
        pairs = (a * cos[:, None] - b * sin[:, None], a * sin[:, None] + b * cos[:, None])
        return torch.stack(pairs, -1).flatten(-2).to(bf16).double()

    q, k, v = turned(q, q_weight), turned(k, k_weight), v.unflatten(-1, (-1, D))
    outputs, first = [], 0
    for r, (n, old) in enumerate(zip(step.rows, step.old)):
        cached = step.cache[step.table[r].long().to(x.device)].double()
        cached = cached.transpose(1, 2).flatten(0, 1)[:old]
        keys = torch.cat([cached[..., :D], k[first : first + n]])
        values = torch.cat([cached[..., D:], v[first : first + n]])
        for i in range(n):
            seen = slice(max(0, old + i + 1 - WINDOW), old + i + 1)
            heads = [h * KV_HEADS // HEADS for h in range(HEADS)]
            scores = torch.einsum("hd,khd->hk", q[first + i], keys[seen][:, heads]) * SCALE
            outputs.append(torch.einsum("hk,khd->hd", scores.softmax(-1), values[seen][:, heads]))
        first += n
    rows = torch.stack(outputs).flatten(1).to(bf16).double() @ out_weight.double().T
    return rows, torch.cat([k, v], -1)


@pytest.fixture(scope="module")
def layer():
    device = torch.device("cuda", torch.accelerator.current_device_index())
    gen = torch.Generator(device).manual_seed(0)
    qkv = _normal(gen, 2560, HIDDEN, scale=0.011)
    out = _normal(gen, HIDDEN, 2048, scale=0.02)
    turns = torch.arange(2048, device=device, dtype=torch.float64)[:, None]
    turns = turns / 1e6 ** (torch.arange(0, D, 2, device=device, dtype=torch.float64) / D)
    cos_sin = torch.cat([turns.cos(), turns.sin()], -1).float()
    norms = (torch.rand(D, device=device, generator=gen) + 0.5 for _ in range(2))
    return gen, (qkv, out), (cos_sin, *norms), half.HandOver(device)


@pytest.mark.parametrize(
    "rows, old, padding",
    [
        ([7], [600], 0),
        ([8, 8], [1000, 40], 0),
        ([1], [0], 0),
        ([5, 8, 2], [505, 3, 511], 1),
        ([7, 7], [0, 512], 2),
        ([3], [130], 0),
        ([4, 4, 4, 4], [64, 63, 1, 700], 0),
    ],
)
def test_matches_fp64(layer, rows, old, padding):
    gen, weights, (cos_sin, q_weight, k_weight), hand_over = layer
    for _ in range(2):
        step = Step(gen, rows, old, padding)
        want, cells = _reference(step, *weights, cos_sin, q_weight, k_weight)
        table, lengths, starts, slots, positions = step.meta
        got = half.attention_half(
            step.x,
            *weights,
            step.cache,
            table,
            lengths,
            starts,
            slots,
            positions,
            cos_sin,
            q_weight,
            k_weight,
            EPS,
            SCALE,
            hand_over,
            hand_over.next(False),
            beside=False,
        )
        real = sum(rows)
        error = (got[:real].double() - want).norm(dim=1) / want.norm(dim=1)
        assert error.max() < 5e-3
        assert (got[real:] == 0).all()
        slots = slots[:real]
        written = step.cache[slots // BLOCK, :, slots % BLOCK].double()
        torch.testing.assert_close(written, cells, rtol=1e-2, atol=1e-2)
    torch.accelerator.synchronize()
    assert int(hand_over.left) == 0


@pytest.fixture(scope="module")
def between(layer):
    device = layer[0].device
    return AttentionProducts(2560, 2048, device), wide.Notes(device)


@pytest.mark.parametrize(
    "rows, old, padding",
    [
        ([7] * 8, [600, 0, 1, 511, 512, 513, 64, 1500], 0),
        ([8, 1, 7, 7, 8, 2], [5, 700, 505, 63, 128, 0], 3),
        ([7] * 24, [37 * i for i in range(24)], 0),
        ([8] * 12, [90 * i for i in range(12)], 0),
        ([7] * 13, [400 + i for i in range(13)], 2),
        ([8] * 10, [640] * 10, 1),
        ([7] * 25, [40 * i for i in range(25)], 1),
        ([7] * 32, [0, 1, 511, 512, 513, 64, 1500, 505] * 4, 0),
        ([8] * 32, [60 * i for i in range(32)], 0),
        ([5, 8, 1, 7] * 12, [3 + 31 * i for i in range(48)], 3),
    ],
)
def test_wide_matches_fp64(layer, between, rows, old, padding):
    gen, weights, (cos_sin, q_weight, k_weight), _ = layer
    products, notes = between
    for first in (True, False):
        step = Step(gen, rows, old, padding)
        want, cells = _reference(step, *weights, cos_sin, q_weight, k_weight)
        table, lengths, starts, slots, positions = step.meta
        qkv = products.qkv_args(step.x, weights[0], None, first, starts[lengths.shape[0] :])
        got = wide.attention_wide(
            qkv,
            (products.outputs[products.turn], products.outputs[1 - products.turn]),
            weights[1],
            step.cache,
            table,
            lengths,
            starts,
            slots,
            positions,
            cos_sin,
            q_weight,
            k_weight,
            EPS,
            SCALE,
            step.x.shape[0],
            beside=False,
            notes=notes.next(first),
        )
        real = sum(rows)
        error = (got[:real].double() - want).norm(dim=1) / want.norm(dim=1)
        assert error.max() < 5e-3
        assert (got[real:] == 0).all()
        slots = slots[:real]
        written = step.cache[slots // BLOCK, :, slots % BLOCK].double()
        torch.testing.assert_close(written, cells, rtol=1e-2, atol=1e-2)
    torch.accelerator.synchronize()
    assert int(notes.left) == 0
