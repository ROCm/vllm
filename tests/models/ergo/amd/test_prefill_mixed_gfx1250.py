# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whole-context attention of prompts beside decoding requests, from the raw projection with the
step's keys and values not yet in the cache."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm import _custom_ops as ops
from vllm.models.ergo.amd.ops import prefill_attention_gfx1250 as general
from vllm.models.ergo.amd.ops import prefill_attention_long_gfx1250 as long
from vllm.models.ergo.amd.ops import prefill_mixed_gfx1250 as mixed
from vllm.models.ergo.amd.ops.prefill_store_gfx1250 import prefill_store

KV_HEADS, HEADS, DIM, PAGE, EPS = 2, 16, 128, 128, 1e-6
K_SCALE, V_SCALE = 1.25, 0.75


def _fp8(x):
    return x.to(torch.float8_e4m3fn).view(torch.uint8)


def _step(requests, gen):
    device = gen.device
    seqs, rows = [a + n for a, n in requests], [n for _, n in requests]
    blocks = [-(-s // PAGE) for s in seqs]
    order = torch.randperm(sum(blocks) + 3, device=device, generator=gen)
    table = torch.zeros(len(requests), max(blocks), dtype=torch.int32, device=device)
    for i, mine in enumerate(order[: sum(blocks)].split(blocks)):
        table[i, : blocks[i]] = mine
    shape = (len(order), PAGE, KV_HEADS, 2 * DIM)
    cache = _fp8(torch.randn(shape, device=device, generator=gen)).transpose(1, 2)
    raw = torch.randn(sum(rows), (HEADS + 2 * KV_HEADS) * DIM, device=device, generator=gen)
    slots = []
    for i, (old, n) in enumerate(requests):
        at = torch.arange(old, old + n, device=device)
        slots.append(table[i, at // PAGE].long() * PAGE + at % PAGE)
    starts = torch.tensor([0, *rows]).cumsum(0).to(torch.int32)
    lens = torch.tensor(seqs, dtype=torch.int32)
    meta = SimpleNamespace(
        query_start_loc_cpu=starts,
        seq_lens_cpu=lens,
        query_start_loc=starts.to(device),
        seq_lens=lens.to(device),
        block_table=table,
    )
    weights = [torch.rand(DIM, device=device, generator=gen) + 0.5 for _ in range(2)]
    of = torch.arange(HEADS, device=device) // (HEADS // KV_HEADS)
    x = raw.unflatten(1, (-1, DIM))
    for i, (old, n) in enumerate(requests):
        a = starts[i].item()
        at = torch.randint(old, (n, HEADS), device=device, generator=gen)
        block = table[i][at // PAGE].long()
        key = cache[block, of.expand_as(at), at % PAGE, :DIM].contiguous()
        key = key.view(torch.float8_e4m3fn).float()
        noise = torch.randn(key.shape, device=device, generator=gen)
        x[a : a + n, :HEADS] = key / weights[0] * (1 + 0.1 * noise)
    own = x[:, HEADS : HEADS + KV_HEADS].float()
    own = own * own.square().mean(-1, keepdim=True).rsqrt() * weights[1]
    x[:, :: HEADS // KV_HEADS][:, :KV_HEADS] = own / weights[0]
    return raw.bfloat16(), weights, cache, torch.cat(slots), meta


def _insert(cache, k, v, slots):
    kv = torch.cat([k.float() / K_SCALE, v.float() / V_SCALE], dim=-1)
    cache[slots // PAGE, :, slots % PAGE] = _fp8(kv)


def _reference(raw, weights, cache, slots, meta):
    x = raw.double().unflatten(1, (-1, DIM))
    unit = x * (x.square().mean(-1, keepdim=True) + EPS).rsqrt()
    q, k, _ = unit.split([HEADS, KV_HEADS, KV_HEADS], dim=1)
    q, k = q * weights[0], k * weights[1]
    _insert(cache, k.bfloat16(), raw.unflatten(1, (-1, DIM))[:, -KV_HEADS:], slots)
    out = torch.empty(q.shape, dtype=torch.float64, device=raw.device)
    starts = meta.query_start_loc_cpu.tolist()
    for i, seq in enumerate(meta.seq_lens_cpu.tolist()):
        a, b = starts[i], starts[i + 1]
        at = torch.arange(seq, device=raw.device)
        kv = cache[meta.block_table[i, at // PAGE].long(), :, at % PAGE].contiguous()
        kv = kv.view(torch.float8_e4m3fn).float().double()
        keys, values = kv.transpose(0, 1).split(DIM, -1)
        for first in range(a, b, 256):
            part = q[first : min(first + 256, b)].unflatten(1, (KV_HEADS, -1))
            score = torch.einsum("rhqd,hkd->rhqk", part, keys) * K_SCALE * DIM**-0.5
            sees = seq - b + torch.arange(first, first + len(part), device=raw.device)
            score.masked_fill_(at > sees[:, None, None, None], -torch.inf)
            mix = torch.einsum("rhqk,hkd->rhqd", score.softmax(-1), values)
            out[first : first + len(part)] = mix.flatten(1, 2) * V_SCALE
    return out


@pytest.mark.parametrize(
    "requests",
    [
        [(90_000, 7), (100_000, 300)],
        [(70_001, 7), (65_000, 3), (127, 8), (64_000, 49)],
        [(5000 * i + 3, 7) for i in range(1, 9)] + [(20_000, 30), (64, 1000)],
        [(8000 + 129 * i, 7) for i in range(24)] + [(50_000, 97)],
        [(4000 + 129 * i % 1500, 7) for i in range(60)] + [(3000, 300)],
        [(30_000 + 77 * i, 1 + i % 2) for i in range(8)] + [(9000, 130)],
        [(30_000 + 77 * i, 1 + i % 4) for i in range(8)] + [(9000, 130)],
    ],
    ids=lambda r: f"{len(r)}x{r[0][0]}+{r[-1][1]}",
)
def test_no_worse_than_one_kernel(requests):
    gen = torch.Generator("cuda").manual_seed(0)
    raw, weights, cache, slots, meta = _step(requests, gen)
    ours, theirs, exact = (cache.clone(memory_format=torch.preserve_format) for _ in "123")
    want = _reference(raw, weights, exact, slots, meta)
    part = mixed.split(meta)
    assert part is not None and part.requests == sum(n <= 8 for _, n in requests)
    scales = [torch.tensor([x], device="cuda") for x in (K_SCALE, V_SCALE)]

    normed = raw.clone()
    kinds = (HEADS, KV_HEADS, KV_HEADS, DIM, EPS, *weights)
    ops.fused_qk_norm_rope(normed, *kinds, None, False, None)
    kinds = [HEADS, KV_HEADS, KV_HEADS]
    q, k, v = normed.unflatten(1, (-1, DIM)).split(kinds, dim=1)
    _insert(theirs, k, v, slots)
    host = meta.query_start_loc_cpu, meta.seq_lens_cpu
    kernel = long if long._faster(*host) else general
    one = torch.empty(want.shape, dtype=torch.bfloat16, device="cuda")
    batch = (meta.block_table, meta.seq_lens, meta.query_start_loc)
    kernel.prefill_attention(q, theirs, *batch, DIM**-0.5, *scales, one)

    two = mixed.mixed_attention(
        part,
        raw,
        ours,
        slots,
        *(*weights, EPS, DIM**-0.5, *scales),
        store=lambda rows, to: prefill_store(rows, ours, to, *weights, EPS, *scales),
    ).view(want.shape)
    assert torch.equal(ours, exact)
    size = want.norm(dim=-1)
    error = [(out.double() - want).norm(dim=-1) / size for out in (two, one)]
    assert (error[0] - error[1]).max().item() < 5e-4
    assert error[0].mean().item() < 1.01 * error[1].mean().item()


def test_steps_left_to_one_kernel():
    gen = torch.Generator("cuda").manual_seed(0)
    for requests in (
        [(90_000, 7), (100_000, 7)],
        [(200_000, 9)],
        [(500, 7), (100_000, 300)],
        [(150_000, 7), (150_000, 0)],
    ):
        assert mixed.split(_step(requests, gen)[-1]) is None
