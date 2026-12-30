# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A request gets the same tokens from the check and from the draft's Markov chain whether a step
is one launch or several, whatever its neighbours' settings are."""

import datetime
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250
from vllm.utils.network_utils import get_open_port

RANKS = 4
if torch.cuda.device_count() < RANKS or not on_gfx1250():
    pytest.skip("four gfx1250 only", allow_module_level=True)

STEPS, SHARD = 6, 65536
VOCAB = RANKS * SHARD
SLOTS, END = 64, 1007


def in_parts(n: int, size: int):
    return [slice(a, min(a + size, n)) for a in range(0, n, size)]


def check(
    group, device, n: int, sharp: bool = False, rates=None, block: bool = False
) -> None:
    from vllm.models.ergo.amd.ops import verify_gfx1250 as ops

    rank = dist.get_rank(group)
    rng = np.random.default_rng(n)
    mine = torch.Generator(device).manual_seed(rank)
    rows = rng.integers(1, STEPS + 2, n)
    starts = np.cumsum(rows) - rows
    total = int(rows.sum())
    logits = torch.randn(total, SHARD, generator=mine, device=device) * 3
    if sharp:
        logits = logits / 6
        logits[:, ::1000] += 12
    cache = torch.randn(SLOTS, STEPS, SHARD, generator=mine, device=device) * 3
    slot = rng.permutation(SLOTS)[:n]
    length = rng.integers(100, 200, SLOTS)
    ids = rng.integers(0, VOCAB, total)
    ids[rng.random(total) < 0.05] = END
    pos = np.concatenate([length[s] - 1 + np.arange(r) for s, r in zip(slot, rows)])
    temp = rng.choice([0.0, 0.7, 1.0], n)
    table = ops.describe(
        slot=slot,
        rows=rows,
        start=starts,
        len=rows,
        prompt=length[slot] - rng.integers(0, 2, n) * 50,
        prefill=length[slot] + (rng.random(n) < 0.2) * 500,
        temp=temp,
        draft_temp=temp,
        top_p=rng.choice([0.5, 0.95, 1.0], n),
        seed=rng.integers(-(2**62), 2**62, n),
    )

    def run(form):
        def host(x, dtype):
            return torch.as_tensor(x, dtype=dtype, device=device)

        i32, i64 = torch.int32, torch.int64
        state = dict(
            ids=host(ids, i32),
            pos=host(pos, i64),
            scanned=host(length, i32),
            closed=host(np.arange(SLOTS) % 2, torch.bool),
            total=host(length, i32),
            computed=host(length - 1, i32),
            all_ids=torch.zeros(SLOTS, 256, dtype=i32, device=device),
            bins=torch.zeros(SLOTS, VOCAB, dtype=i32, device=device),
            last=torch.zeros(SLOTS, dtype=i64, device=device),
            drafts=torch.full((SLOTS, STEPS), 7, dtype=i64, device=device),
            rates=rates,
        )
        out = torch.zeros(n, STEPS + 1, dtype=i64, device=device)
        counts = [torch.zeros(n, dtype=t, device=device) for t in (i32, i32, i64, i64)]
        kernel = ops.ShardVerify(
            group, device, range(1000, 1200), END, form, block
        )
        cuts = []
        for part in in_parts(n, form.reqs):
            reqs = table[part].copy()
            first, count = int(reqs["row"][0]), int(reqs["rows"].sum())
            reqs["row"] -= first
            x = logits[first : first + count]
            kernel(x, cache, reqs, state, out[part], tuple(c[part] for c in counts))
            words = (kernel.result[: count * 4] >> 32).int().view(-1, 4)
            cuts.append(words)
        torch.cuda.synchronize()
        return torch.cat(cuts), [out, *counts, *(x for x in state.values() if x is not None)]

    (words, exact), (many_words, many_exact) = run(ops.HALF), run(ops.MANY)
    for few, many in zip(exact, many_exact, strict=True):
        assert torch.equal(few, many)
    kept, mass, drafts = words[:, 1:].contiguous().view(torch.float32).unbind(1)
    kept2, mass2, drafts2 = many_words[:, 1:].contiguous().view(torch.float32).unbind(1)
    torch.testing.assert_close((mass2, drafts2), (mass, drafts), rtol=1e-6, atol=0)
    same = words[:, 0] == many_words[:, 0]
    torch.testing.assert_close(kept2[same], kept[same], rtol=1e-6, atol=0)
    top_p = torch.from_numpy(np.repeat(table["top_p"], rows)).to(device)
    limit = (top_p * mass)[~same]
    torch.testing.assert_close(
        torch.minimum(kept, kept2)[~same], limit, rtol=1e-6, atol=0
    )


def block_reference(group, device, n: int = 16) -> None:
    from vllm.models.ergo.amd.ops import verify_gfx1250 as ops
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    same = torch.Generator(device).manual_seed(n)
    rows, i32, i64 = STEPS + 1, torch.int32, torch.int64
    logits = torch.randn(n * rows, VOCAB, generator=same, device=device) * 3
    drafts = logits.view(n, rows, VOCAB)[:, :STEPS].clone()
    drafts += torch.randn(drafts.shape, generator=same, device=device) / 2
    drawn = torch.multinomial(drafts.softmax(-1).flatten(0, 1), 1, generator=same)
    ids = torch.zeros(n, rows, dtype=i32, device=device)
    ids[:, 1:] = drawn.view(n, STEPS)
    slots, step = torch.arange(n, device=device), torch.arange(rows, device=device)
    pos = (100 + step).repeat(n)
    seeds = torch.arange(n, device=device) * 10**15 + 7
    temp = torch.ones(n, device=device)
    temp[::5] = 0
    want, count = rejection_sample(
        logits,
        SimpleNamespace(values=drafts, row_mapping=None),
        ids.flatten(),
        torch.arange(n + 1, dtype=i32, device=device) * rows,
        pos,
        slots,
        slots.repeat_interleave(rows),
        step.repeat(n).to(i32),
        temp,
        seeds,
        STEPS,
        use_block_verification=True,
        draft_temperature=torch.ones_like(temp),
    )
    shard = slice(dist.get_rank(group) * SHARD, (dist.get_rank(group) + 1) * SHARD)
    table = ops.describe(
        slot=np.arange(n),
        rows=np.full(n, rows),
        start=np.arange(n) * rows,
        len=np.full(n, rows),
        prompt=np.full(n, 50),
        prefill=np.full(n, 50),
        temp=temp.cpu().numpy(),
        draft_temp=np.ones(n),
        top_p=np.ones(n),
        seed=seeds.cpu().numpy(),
    )

    def zeros(*shape, dtype=i32):
        return torch.zeros(shape, dtype=dtype, device=device)

    state = dict(
        ids=ids.flatten(),
        pos=pos,
        scanned=None,
        closed=None,
        total=zeros(n),
        computed=zeros(n) + 99,
        all_ids=zeros(n, 256),
        bins=zeros(n, VOCAB),
        last=zeros(n, dtype=i64),
        drafts=zeros(n, STEPS, dtype=i64),
        rates=None,
    )
    out = zeros(n, rows, dtype=i64)
    counts = [zeros(n, dtype=t) for t in (i32, i32, i64, i64)]
    kernel = ops.ShardVerify(group, device, (), -1, ops.MANY, True)
    kernel(
        logits[:, shard].contiguous(),
        drafts[..., shard].contiguous(),
        table,
        state,
        out,
        counts,
    )
    assert torch.equal(counts[0], count)
    assert count.unique().numel() > 3
    made = step < count[:, None]
    assert torch.equal(out[made], want[made])


def chain(group, device, n: int) -> None:
    from vllm.models.ergo.amd.ops import markov_gfx1250 as ops

    same = torch.Generator(device).manual_seed(n)
    mine = torch.Generator(device).manual_seed(dist.get_rank(group))
    w1 = torch.randn(VOCAB, ops.RANK, generator=same, device=device).bfloat16()
    w2 = torch.randn(VOCAB, ops.RANK, generator=same, device=device).bfloat16() / 16
    base = torch.randn(n * STEPS, SHARD, generator=mine, device=device)
    slot = torch.randperm(SLOTS, generator=same, device=device)[:n]
    temperature = torch.tensor([0.0, 0.7, 1.0, 1.0], device=device).repeat(SLOTS // 4)
    ids = torch.arange(n * STEPS, dtype=torch.int32, device=device)
    pos = torch.arange(n * STEPS, device=device) + 9
    seeds = torch.arange(SLOTS, device=device) * 10**15
    slots = slot.repeat_interleave(STEPS)

    def run(many: bool):
        kernel = ops.MarkovChain(w1, w2, STEPS, group, device, many=many)
        cache = torch.zeros(SLOTS, STEPS, SHARD, device=device)
        out = torch.zeros(n, STEPS, dtype=torch.int64, device=device)
        for part in in_parts(n, kernel.max_reqs):
            r = slice(part.start * STEPS, part.stop * STEPS)
            kernel(
                base[r],
                ids[r],
                STEPS,
                slots[r],
                pos[r],
                temperature,
                seeds,
                cache,
                out[part],
            )
        torch.cuda.synchronize()
        return out, cache

    for one, many in zip(run(False), run(True)):
        assert torch.equal(one, many)


def worker(rank: int, port: int) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=RANKS,
        timeout=datetime.timedelta(seconds=120),
    )
    group, device = dist.new_group(list(range(RANKS))), torch.device("cuda", rank)
    rates = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], device=device)
    for n in (9, 37, 64):
        check(group, device, n)
        check(group, device, n, sharp=True)
        chain(group, device, n)
    check(group, device, 37, rates=rates)
    check(group, device, 37, block=True)
    check(group, device, 37, sharp=True, block=True)
    block_reference(group, device)
    dist.destroy_process_group()


def test_tokens_do_not_depend_on_the_launches():
    torch.multiprocessing.spawn(worker, (get_open_port(),), nprocs=RANKS)
