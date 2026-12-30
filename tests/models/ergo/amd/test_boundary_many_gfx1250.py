# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The exchange behind the experts, at row counts that take its different forms in turn, against
the sums and norms in PyTorch."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250() and torch.cuda.device_count() >= 4):
    pytest.skip("four gfx1250 only", allow_module_level=True)

H, WORLD, EPS = 8192, 4, 1e-6
BF16 = torch.bfloat16


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(1, keepdim=True) + EPS)


def _sum(x: torch.Tensor) -> torch.Tensor:
    parts = [torch.empty(x.shape) for _ in range(WORLD)]
    dist.all_gather(parts, x.float().cpu())
    return sum(parts[1:], parts[0]).to(BF16).float().to(x.device)


def _rank(rank: int, port: int) -> None:
    from vllm.models.ergo.amd.ops.boundary_gfx1250 import MAX_ROWS, OneHopBoundary
    from vllm.models.ergo.amd.ops.boundary_many_gfx1250 import MIN_ROWS, UNITS

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    address = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("gloo", init_method=address, rank=rank, world_size=WORLD)
    comm = OneHopBoundary(rank, dist.group.WORLD, device)
    assert comm.many.fits
    same = torch.Generator(device).manual_seed(1)
    own = torch.Generator(device).manual_seed(2 + rank)
    post, branch, keep, following, shared_scale = torch.rand(5, H, device=device, generator=same) + 0.5
    scale = torch.rand(64, H, device=device, generator=own) + 0.5
    sizes = (MIN_ROWS, MAX_ROWS, MIN_ROWS - 1, UNITS + 1, 100, MAX_ROWS - 1, UNITS, 224, UNITS + 2)
    for call, m in enumerate(sizes * 3):
        ids = torch.rand(m, 256, device=device, generator=same).topk(8).indices
        weight = torch.rand(m, 8, device=device, generator=same)
        residual = torch.randn(m, H, device=device, generator=same)
        shared = torch.randn(m, H, device=device, generator=own).to(BF16)
        shared.view(torch.int32)[5, 7] = -1
        here = ids // 64 == rank
        count = int(here.sum())
        rows = torch.randn(count, H, device=device, generator=own).to(BF16)
        row = torch.full((m, 8), -1, dtype=torch.int32, device=device)
        row[here] = torch.randperm(count, device=device, generator=own).int()
        slot = (ids % 64).int()

        squares = rows.float().square().view(count, 128, 64).sum(2)
        routes = (rows, scale, weight, row, slot, EPS, squares)
        out, x = comm(
            shared, residual, post, branch, keep, following, EPS,
            shared=shared, shared_scale=shared_scale, routes=routes, edge=call % 2,
        )  # fmt: skip
        torch.cuda.synchronize()

        token, k = here.nonzero(as_tuple=True)
        routed = _rms_norm(rows[row[token, k].long()].float()) * scale[slot[token, k].long()]
        routed = routed.to(BF16).float() * weight[token, k][:, None]
        partial = torch.zeros(m, H, device=device).index_add_(0, token, routed).to(BF16)
        shared_part = (_rms_norm(_sum(shared)) * shared_scale).to(BF16).float()
        total = (_sum(partial) + shared_part).to(BF16).float()
        want_out = _rms_norm(total) * post * branch + keep * residual
        want_x = _rms_norm(want_out) * following
        finite = torch.arange(m, device=device) != 5
        for got, want in ((out, want_out), (x.float(), want_x)):
            assert got[5].isnan().all()
            error = ((got - want).norm(dim=1) / want.norm(dim=1))[finite]
            assert (error < 5e-3).all(), f"{m} rows, call {call}: {error.max()}"
        for t in (out, x):
            bits = t[finite].view(torch.uint8).cpu()
            copies = [torch.empty_like(bits) for _ in range(WORLD)]
            dist.all_gather(copies, bits)
            assert torch.equal(copies[0], bits), f"{m} rows, call {call}: ranks differ"
        tags, number, _ = comm.gate_of(x)
        assert (tags.view(-1, 32)[:m, 0] == number).all()


def test_exchange_of_many_rows():
    from vllm.utils.network_utils import get_open_port

    mp.spawn(_rank, args=(get_open_port(),), nprocs=WORLD)
