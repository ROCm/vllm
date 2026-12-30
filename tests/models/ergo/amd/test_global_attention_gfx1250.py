# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whole-context decode attention: a request's rows do not depend on how many others share the
launch, nor on their lengths."""

import time

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.ergo.amd.ops.global_attention_gfx1250 import (
    fp16_blocker,
    global_attention,
)

KV_HEADS, HEAD_DIM, PAGE, ROWS = 2, 128, 128, 7
COLUMNS = 10 * KV_HEADS * HEAD_DIM


def test_norm_weights_beyond_fp16_are_refused():
    weight = torch.full((HEAD_DIM,), 3.0)
    assert fp16_blocker(weight, weight, HEAD_DIM**-0.5) is None
    assert "scores" in fp16_blocker(10 * weight, weight, HEAD_DIM**-0.5)
    weight[5] = 91.0
    assert "queries" in fp16_blocker(weight, weight, HEAD_DIM**-0.5)


def step(olds, rows):
    device = torch.device("cuda", torch.accelerator.current_device_index())
    gen = torch.Generator(device).manual_seed(len(olds))
    blocks = [-(-(old + n) // PAGE) for old, n in zip(olds, rows)]
    table = torch.zeros(len(olds), max(blocks), dtype=torch.int32, device=device)
    order = torch.randperm(sum(blocks), device=device, generator=gen).to(torch.int32)
    for i, mine in enumerate(order.split(blocks)):
        table[i, : blocks[i]] = mine
    slots = [
        int(table[i, k // PAGE]) * PAGE + k % PAGE
        for i in range(len(olds))
        for k in range(olds[i], olds[i] + rows[i])
    ]
    slots = torch.tensor(slots, dtype=torch.int64, device=device)
    starts = torch.tensor([0, *rows], device=device).cumsum(0).to(torch.int32)
    lens = torch.tensor([a + b for a, b in zip(olds, rows)], device=device).to(torch.int32)
    shape = (sum(blocks), KV_HEADS, PAGE, 2 * HEAD_DIM)
    cache = torch.randn(shape, device=device, generator=gen)
    cache = cache.to(torch.float8_e4m3fn).view(torch.uint8)
    qkv = torch.randn(sum(rows), COLUMNS, device=device, generator=gen).bfloat16()
    ones, one = torch.ones(HEAD_DIM, device=device), torch.ones(1, device=device)
    norms = (ones, ones, 1e-6, HEAD_DIM**-0.5, one, one)
    return qkv, cache, table, lens, starts, slots, norms


@pytest.mark.parametrize("length", [900, 40_000])
@pytest.mark.parametrize("requests", [7, 16, 17, 32, 33, 45, 64, 70])
def test_many_requests_match_one_at_a_time(requests, length):
    olds = [1 + 7919 * i % length for i in range(requests)]
    olds[requests // 2], olds[-2], olds[-1] = 20_000, 700, 10
    rows = [1 + (3 * i + 1) % ROWS for i in range(requests)]
    qkv, cache, table, lens, starts, slots, norms = step(olds, rows)
    device = qkv.device
    got = global_attention(qkv, cache, table, lens, starts, ROWS, slots, *norms)
    alone = []
    for i in range(requests):
        a, b = int(starts[i]), int(starts[i + 1])
        batch = (table[i : i + 1], lens[i : i + 1], starts[i : i + 2] - a, ROWS)
        alone.append(global_attention(qkv[a:b], cache, *batch, slots[a:b], *norms))
    want = torch.cat(alone).double()
    off = (got.double() - want).norm(dim=1) / want.norm(dim=1)
    assert off.max().item() < 4e-3

    bad = torch.zeros(sum(rows), dtype=torch.bool, device=device)
    for i in range(1, requests, 3):
        bad[int(starts[i]) : int(starts[i + 1])] = True
    qkv[bad] = float("nan")
    with_bad = global_attention(qkv, cache, table, lens, starts, ROWS, slots, *norms)
    off = (with_bad.double() - want).norm(dim=1) / want.norm(dim=1)
    assert with_bad[bad].isnan().all() and off[~bad].max().item() < 4e-3


@pytest.mark.parametrize("short", [0, 19])
def test_waits_for_the_projection_of_both_requests(short):
    olds = [20_000] * 20
    olds[short] = 500
    qkv, cache, table, lens, starts, slots, norms = step(olds, [1] * 20)
    batch = (cache, table, lens, starts, 1, slots, *norms)
    want = global_attention(qkv, *batch).double()
    blocks = COLUMNS // 256
    tags = torch.zeros(2 * blocks * 32, dtype=torch.int32, device=qkv.device)
    done = torch.zeros(32 * 32, dtype=torch.int32, device=qkv.device)
    late = torch.randn_like(qkv.float()).bfloat16()
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        got = global_attention(late, *batch, gate=tags, done=(done, None))
    time.sleep(0.01)
    with torch.cuda.stream(torch.cuda.Stream()):
        late.copy_(qkv)
        tags.fill_(16)
    torch.cuda.synchronize()
    off = (got.double() - want).norm(dim=1) / want.norm(dim=1)
    assert off.max().item() < 4e-3


@pytest.mark.parametrize("olds", [[600_000], [200_000, 400_000], [30_016] * 20])
def test_every_chunk_counts_once(olds):
    olds = [old // 64 * 64 for old in olds]
    qkv, cache, table, lens, starts, slots, norms = step(olds, [ROWS] * len(olds))
    gen = torch.Generator(qkv.device).manual_seed(0)
    values = torch.zeros(cache.shape[0] * PAGE, KV_HEADS, HEAD_DIM, device=qkv.device)
    for i, old in enumerate(olds):
        order = torch.rand(old // 32, HEAD_DIM, device=qkv.device, generator=gen).argsort(0)
        signs = (order % 2 * 2.0 - 1).repeat_interleave(32, 0)
        at = torch.arange(old, device=qkv.device)
        values[table[i, at // PAGE].long() * PAGE + at % PAGE] = signs[:, None]
    values = values.view(-1, PAGE, KV_HEADS, HEAD_DIM).transpose(1, 2)
    cache[..., HEAD_DIM:] = values.to(torch.float8_e4m3fn).view(torch.uint8)
    qkv[:] = 0
    for _ in range(3):
        out = global_attention(qkv, cache, table, lens, starts, ROWS, slots, *norms)
        assert not out.any()
