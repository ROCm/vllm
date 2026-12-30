# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared expert's rows sent in front of the prefill exchange behind the experts, against the
exchange that sends them itself."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250() and torch.cuda.device_count() >= 4):
    pytest.skip("four gfx1250 only", allow_module_level=True)

H, WORLD, EXPERTS = 8192, 4, 256


def _routes(tokens: int, rank: int, device) -> tuple:
    gen = torch.Generator().manual_seed(tokens)
    popular = torch.exp(torch.randn(EXPERTS, generator=gen))
    ids = torch.multinomial(popular.expand(tokens, EXPERTS), 8, generator=gen)
    weight = torch.rand(tokens, 8, generator=gen)
    share = EXPERTS // WORLD
    mine = ids // share == rank
    order = torch.argsort(torch.where(mine, ids, EXPERTS).reshape(-1), stable=True)
    count = int(mine.sum())
    row = torch.full((tokens * 8,), -1, dtype=torch.int32)
    row[order[:count]] = torch.arange(count, dtype=torch.int32)
    slot = torch.full((EXPERTS,), -1, dtype=torch.int32)
    slot[rank * share : (rank + 1) * share] = torch.arange(share, dtype=torch.int32)
    rows = torch.randn(count, H, device=device).to(torch.bfloat16)
    scale = torch.rand(share, H, device=device) + 0.5
    index = (ids.int(), row.view(tokens, 8), slot)
    return rows, scale, weight.to(device), *(x.to(device) for x in index)


def _rank(rank: int, port: int) -> None:
    from vllm.models.ergo.amd.ops import exchange_gfx1250 as ex
    from vllm.triton_utils.launch_memo import LaunchMemo

    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    address = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("gloo", init_method=address, rank=rank, world_size=WORLD)
    exchange = ex.PrefillExchange(rank, dist.group.WORLD, device, 8192)
    torch.manual_seed(1)
    norms = [torch.rand(H, device=device) + 0.5 for _ in range(5)]
    torch.manual_seed(2 + rank)
    weight = torch.randn(2048, H, device=device).to(torch.bfloat16)
    memo = LaunchMemo()

    def product(shared, beside):
        return memo("product", lambda x, w: gemm_a16w16(x, w), shared, weight, beside=beside)

    low, few = ex.LANDED_MIN_TOKENS, ex.FEW_MIN_TOKENS
    assert few - 1 > low + 1
    for tokens in (8192, 5003, few, few - 1, low + 1, low):
        routes = _routes(tokens, rank, device)
        share = -(-tokens // WORLD)
        own = min(share, tokens - rank * share)
        product(torch.zeros(tokens, H, dtype=torch.bfloat16, device=device), None)
        for step in range(3):
            shared = torch.randn(tokens, H, device=device).to(torch.bfloat16)
            residual = torch.randn(share, H, device=device)
            args = (None, residual, *norms[:4], 1e-6, tokens, 2 * step + 1)
            more = dict(shared=shared, shared_scale=norms[4], routes=routes)
            exchange.begin(tokens)
            beside = product(shared, exchange.send_shared(shared))
            got = [x.clone() for x in exchange(*args, **more)] + [beside]
            exchange.begin(tokens)
            want = [*exchange(*args, **more), product(shared, None)]
            assert torch.equal(got[2], want[2]), (rank, tokens, step)
            for a, b, rows in zip(got, want, (own, tokens)):
                a, b = a[:rows].float(), b[:rows].float()
                error = (a - b).norm(dim=1) / b.norm(dim=1)
                assert error.max() < 5e-3, (rank, tokens, step, error.max().item())

    assert not exchange.sends_shared(1) and not exchange.sends_shared(low - 1)
    exchange.begin(tokens)
    exchange.send_shared(shared.clone())
    with pytest.raises(RuntimeError, match="does not follow"):
        exchange(*args, **more)
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


def test_shared_rows_sent_in_front_of_the_exchange():
    mp.spawn(_rank, (29500 + os.getpid() % 1000,), nprocs=WORLD)
