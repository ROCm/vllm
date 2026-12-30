# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whole-context prefill attention on an FP8 cache, both kernels against FP64."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.ergo.amd.ops import (
    prefill_attention_gfx1250,
    prefill_attention_long_gfx1250,
)

KV_HEADS, HEADS, DIM, PAGE = 2, 16, 128, 128
K_SCALE, V_SCALE = 1.25, 0.75


def _fp8(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float8_e4m3fn).view(torch.uint8)


def _batch(requests, scores, gen):
    device = gen.device
    seqs, rows = [a + n for a, n in requests], [n for _, n in requests]
    blocks = [-(-s // PAGE) for s in seqs]
    order = torch.randperm(sum(blocks) + 3, device=device, generator=gen)
    table = torch.zeros(len(requests), max(blocks), dtype=torch.int32, device=device)
    for i, mine in enumerate(order[: sum(blocks)].split(blocks)):
        table[i, : blocks[i]] = mine
    shape = (len(order), PAGE, KV_HEADS, 2 * DIM)
    cache = _fp8(torch.randn(shape, device=device, generator=gen)).transpose(1, 2)
    q = torch.randn(sum(rows), HEADS, DIM, device=device, generator=gen)
    if scores != "flat":
        way = torch.randn(DIM, device=device, generator=gen).sign()
        q = way * 3 * (1 + 0.1 * q)
        for i, seq in enumerate(seqs):
            at = torch.arange(seq, device=device)
            level = at / max(seq - 1, 1) * 6 - 3
            if scores == "one key":
                level = torch.where(at == seq // 3, 3.0, 0.2)
            noise = torch.randn(seq, DIM, device=device, generator=gen)
            keys = _fp8(way * level[:, None] * (1 + 0.1 * noise))
            for head in range(KV_HEADS):
                cache[table[i, at // PAGE].long(), head, at % PAGE, :DIM] = keys
    starts = torch.tensor([0, *rows], device=device).cumsum(0).to(torch.int32)
    lens = torch.tensor(seqs, dtype=torch.int32, device=device)
    return q.bfloat16(), cache, table, lens, starts


def _reference(q, cache, table, lens, starts):
    out = torch.empty(q.shape, dtype=torch.float64, device=q.device)
    for i, seq in enumerate(lens.tolist()):
        a, b = starts[i].item(), starts[i + 1].item()
        at = torch.arange(seq, device=q.device)
        kv = cache[table[i, at // PAGE].long(), :, at % PAGE].contiguous()
        kv = kv.view(torch.float8_e4m3fn).float().double()
        keys, values = kv.transpose(0, 1).split(DIM, -1)
        for first in range(a, b, 256):
            part = q[first : min(first + 256, b)].double().unflatten(1, (KV_HEADS, -1))
            score = torch.einsum("rhqd,hkd->rhqk", part, keys) * K_SCALE * DIM**-0.5
            sees = seq - b + torch.arange(first, first + len(part), device=q.device)
            score.masked_fill_(at > sees[:, None, None, None], -torch.inf)
            mixed = torch.einsum("rhqk,hkd->rhqd", score.softmax(-1), values)
            out[first : first + len(part)] = mixed.flatten(1, 2) * V_SCALE
    return out


def _run(kernel, q, cache, table, lens, starts):
    scales = [torch.tensor([x], device=q.device) for x in (K_SCALE, V_SCALE)]
    out = torch.empty_like(q)
    batch = (q, cache, table, lens, starts)
    assert kernel.blocker(q, cache, table, *scales) is None
    kernel.prefill_attention(*batch, DIM**-0.5, *scales, out)
    return out.double()


@pytest.fixture
def gen():
    device = torch.device("cuda", torch.accelerator.current_device_index())
    return torch.Generator(device).manual_seed(0)


KERNELS = (prefill_attention_gfx1250, prefill_attention_long_gfx1250)


@pytest.mark.parametrize("kernel", KERNELS, ids=("general", "long"))
@pytest.mark.parametrize("scores", ["flat", "rising", "one key"])
@pytest.mark.parametrize(
    "requests",
    [
        [(0, 1)],
        [(0, 100)],
        [(31, 1), (32, 48), (96, 33), (0, 49)],
        [(127, 129), (5, 3), (4000, 31), (33, 700)],
        [(37 * i % 1500, 1 + 13 * i % 90) for i in range(64)],
        [(20_000, 1000)],
        [(75_000, 300), (9, 200)],
    ],
    ids=lambda r: f"{len(r)}x{r[0][0]}+{r[0][1]}",
)
def test_matches_fp64(kernel, requests, scores, gen):
    batch = _batch(requests, scores, gen)
    want = _reference(*batch)
    off = (_run(kernel, *batch) - want).norm(dim=-1)
    assert (off <= 3e-3 * want.norm(dim=-1) + 1e-30).all()


@pytest.mark.parametrize("kernel", KERNELS, ids=("general", "long"))
def test_broken_request_stays_alone(kernel, gen):
    requests = [(100, 60), (2000, 30), (0, 90)]
    q, *batch = _batch(requests, "flat", gen)
    want = _reference(q, *batch)
    q[60:90] = float("nan")
    got = _run(kernel, q, *batch)
    good = torch.ones(180, dtype=torch.bool, device=q.device)
    good[60:90] = False
    assert got[~good].isnan().all()
    off = (got - want)[good].norm(dim=-1)
    assert (off <= 3e-3 * want[good].norm(dim=-1)).all()
