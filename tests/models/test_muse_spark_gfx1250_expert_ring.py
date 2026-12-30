# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experts with a second place on the next GPU: what four GPUs do together, one after the other on
one, against what they do without."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1250

if not on_gfx1250():
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.muse_spark.amd import stages
from vllm.models.muse_spark.amd.expert_copies import _PACKED, _blocks
from vllm.models.muse_spark.amd.ops import experts_prompt_gfx1250 as experts_prompt
from vllm.models.muse_spark.amd.ops.expert_down_gfx1250 import expert_down
from vllm.models.muse_spark.amd.ops.expert_layer_bf16_gfx1250 import PackedExpertLayer, pack_experts
from vllm.models.muse_spark.amd.ops.expert_layer_gfx1250 import ExpertLayer
from vllm.models.muse_spark.amd.ops.front_gfx1250 import (
    Front,
    MarkedRows,
    RoutedRows,
    SharedRows,
)
from vllm.models.muse_spark.amd.ops.near_weights_gfx1250 import BLOCK, DOWN, UP, block_order

DEVICE, EPS = torch.device("cuda", 0), 1e-5
RANKS, LOCAL, SIZE, TOP_K, COPIES = 4, 64, 4096, 8, 32
TENSORS = [
    (SIZE * SIZE, UP, (LOCAL, SIZE * 8, 512)),
    (SIZE * SIZE // 16, None, (LOCAL, SIZE, 256)),
    (SIZE * SIZE // 2, DOWN, (LOCAL, SIZE * 8, 256)),
    (SIZE * SIZE // 32, None, (LOCAL, SIZE, 128)),
]


@pytest.fixture(scope="module")
def weights():
    gen = torch.Generator(DEVICE).manual_seed(1)
    out = [[] for _ in range(RANKS)]
    for i, (size, kind, shape) in enumerate(TENSORS):
        low, high = (0, 256) if kind is not None else (117, 121)
        own = []
        for _ in range(RANKS):
            whole = torch.randint(low, high, ((LOCAL + COPIES) * size,), dtype=torch.uint8, device=DEVICE, generator=gen)
            own.append(whole)
        n = size // BLOCK
        order = torch.arange((LOCAL + COPIES) * n, device=DEVICE)
        if kind is not None:
            order = block_order(kind, DEVICE, LOCAL + COPIES)
        order = order.view(-1, n)
        for rank, whole in enumerate(own):
            front = own[rank - 1].view(-1, BLOCK)
            whole.view(-1, BLOCK)[order[LOCAL:].flatten()] = front[order[:COPIES].flatten()]
            view = torch.empty(0, dtype=torch.uint8, device=DEVICE)
            out[rank].append(view.set_(whole.untyped_storage(), 0, shape, (size, 1, shape[1])))
    return out


def test_blocks_of_the_copies():
    sizes = [size for size, *_ in (TENSORS[0], TENSORS[2], TENSORS[1], TENSORS[3])]
    which, owners, ours, expert, number = _blocks(sizes, COPIES, DEVICE)
    for i, kind in enumerate((UP, DOWN, None, None)):
        n = sizes[i] // BLOCK
        order = torch.arange((LOCAL + COPIES) * n, device=DEVICE)
        if kind is not None:
            order = block_order(kind, DEVICE, LOCAL + COPIES)
        mine = which == i
        at = expert[mine] * n + number[mine] - sum(sizes[:i]) // BLOCK
        assert at.unique().numel() == COPIES * n
        assert torch.equal(owners[mine], order[at])
        assert torch.equal(ours[mine], order[at + LOCAL * n])


def _picks(rows: int, load: str, gen: torch.Generator) -> torch.Tensor:
    score = torch.rand(rows, RANKS * LOCAL, device=DEVICE, generator=gen)
    score += 1.5 * torch.rand(RANKS * LOCAL, device=DEVICE, generator=gen) ** 4
    if load == "one":
        score[:, LOCAL : 2 * LOCAL] += 10
    elif load == "far":
        score[:, torch.arange(RANKS * LOCAL, device=DEVICE) % LOCAL < COPIES] -= 10
    return score.topk(TOP_K, -1).indices.int()


def _least(picks: torch.Tensor, height: int) -> int:
    tiles = -(-torch.bincount(picks.flatten(), minlength=RANKS * LOCAL).cpu() // height)
    n, ones = tiles.view(RANKS, LOCAL).sum(1).tolist(), (tiles.view(RANKS, LOCAL)[:, :COPIES] == 1).sum(1).tolist()
    for most in range(-(-sum(n) // RANKS), max(n) + 1):
        x = [0] * RANKS
        for g in (*range(RANKS), *range(RANKS)):
            x[g] = max(0, n[g] + x[g - 1] - most)
        if all(x[g] <= ones[g] and n[g] - x[g] + x[g - 1] <= most for g in range(RANKS)):
            return most
    return max(n)


def _tally(tallies: list[torch.Tensor], routes: int, most: int) -> None:
    t = torch.stack(tallies).cpu().long() & 0xFFFFFFFF
    assert (t[:, 1] == (t[:, 0].sum() & 0xFFFFFFFF)).all()
    assert t[:, 2].sum() == routes and t[:, 3].max() == most


@pytest.mark.parametrize("load", ["skewed", "one", "far"])
@pytest.mark.parametrize("rows, nobody", [(1, 0), (7, 0), (8, 3), (16, 0), (17, 1), (23, 2), (39, 0)])
def test_few_rows(weights, rows, nobody, load):
    gen, live = torch.Generator(DEVICE).manual_seed(rows), rows - nobody
    picks, coef = _picks(rows, load, gen), torch.rand(rows, TOP_K, device=DEVICE, generator=gen)
    codes = torch.randint(0, 256, (rows, SIZE // 2), dtype=torch.uint8, device=DEVICE, generator=gen)
    scales = torch.randint(121, 126, (rows, SIZE // 32), dtype=torch.uint8, device=DEVICE, generator=gen)
    norm = 1 + 0.1 * torch.randn(SIZE, device=DEVICE, generator=gen)
    layer, sums, tallies = ExpertLayer(DEVICE), [], []
    for copies in (0, COPIES):
        total = 0
        for rank in range(RANKS):
            if copies:
                layer.ring(copies, rank)
            here = picks if copies else torch.where(picks // LOCAL == rank, picks % LOCAL, 255)
            info = torch.full((rows, 16), 7, dtype=torch.int32, device=DEVICE)
            info[:, :2] = here.to(torch.uint8).contiguous().view(torch.int32)
            info[live:, :2] = -1
            r = RoutedRows(codes, scales, picks, coef, info, 7, copies)
            tally = torch.zeros(4, dtype=torch.int32, device=DEVICE)
            layer.new_step()
            y, _ = layer(r, *weights[rank], norm, EPS, near=True, tally=tally)
            torch.cuda.synchronize()
            total = total + y.x[:live].double()
            tallies += [tally] if copies else []
        sums.append(total)
    assert ((sums[0] - sums[1]).norm(dim=1) <= 5e-3 * sums[0].norm(dim=1)).all()
    _tally(tallies, live * TOP_K, _least(picks[:live], 16))


@pytest.fixture(scope="module")
def packed():
    gen, out = torch.Generator(DEVICE).manual_seed(3), []
    for _ in range(RANKS):
        kw = {"dtype": torch.bfloat16, "device": DEVICE, "generator": gen}
        plain = (torch.randn(LOCAL, SIZE, n * SIZE, **kw) * 0.012 for n in (2, 1))
        out.append([pack_experts(x, COPIES) for x in plain])
    sizes = [x.numel() // (LOCAL + COPIES) for x in out[0]]
    which, owners, ours, *_ = _blocks(sizes, COPIES, DEVICE, _PACKED)
    for rank in range(RANKS):
        for i, x in enumerate(out[rank]):
            mine = which == i
            x.view(-1, BLOCK)[ours[mine]] = out[rank - 1][i].view(-1, BLOCK)[owners[mine]]
    return out


@pytest.mark.parametrize("load", ["skewed", "one", "far"])
@pytest.mark.parametrize("rows, nobody", [(1, 0), (5, 1), (8, 0), (16, 0), (33, 2), (64, 0), (128, 0)])
def test_bf16_rows(packed, rows, nobody, load):
    gen, live = torch.Generator(DEVICE).manual_seed(rows), rows - nobody
    picks, coef = _picks(rows, load, gen), torch.rand(rows, TOP_K, device=DEVICE, generator=gen)
    x = torch.randn(rows, SIZE, dtype=torch.bfloat16, device=DEVICE, generator=gen)
    norm = 1 + 0.1 * torch.randn(SIZE, device=DEVICE, generator=gen)
    odd = 2 * torch.randint(2**40, (SIZE,), device=DEVICE, generator=gen) + 1
    layer, sums, routes, tallies = PackedExpertLayer(DEVICE), [], [], []
    for copies in (0, COPIES):
        total, made = 0, []
        for rank in range(RANKS):
            if copies:
                layer.ring(copies, rank)
            mine = picks // LOCAL == rank
            here = picks if copies else torch.where(mine, picks % LOCAL, 255)
            info = torch.full((rows, 16), 7, dtype=torch.int32, device=DEVICE)
            info[:, :2] = here.to(torch.uint8).contiguous().view(torch.int32)
            info[live:, :2] = -1
            r = RoutedRows(x, None, picks, coef, info, 7, copies)
            tally = torch.zeros(4, dtype=torch.int32, device=DEVICE)
            stages.clear_tags()
            layer.new_step()
            y, (_, by_route, _) = layer(r, *packed[rank], norm, EPS, tally=tally)
            torch.cuda.synchronize()
            total = total + y.x[:live].double()
            n = int(tally[2]) if copies else int(mine[:live].sum())
            made.append(
                (by_route[:n].contiguous().view(torch.int32).long() * odd).sum(1)
            )
            tallies += [tally] if copies else []
        sums.append(total)
        routes.append(torch.cat(made).sort().values)
    assert torch.equal(*routes)
    assert ((sums[0] - sums[1]).norm(dim=1) <= 5e-3 * sums[0].norm(dim=1)).all()
    _tally(tallies, live * TOP_K, _least(picks[:live], 16))


def _shared(rank: int, codes, lines) -> SharedRows:
    shared = object.__new__(SharedRows)
    shared.memory = torch.zeros(2 * SharedRows.SET, dtype=torch.uint8, device=DEVICE)
    n = len(codes)
    shared.memory[: n * SIZE // 2] = codes.flatten()
    shared.memory[SharedRows.CODES :][: n * 256] = lines.flatten()
    shared.rank, shared.own = rank, shared.memory.data_ptr()
    shared.addresses = torch.full((RANKS,), shared.own, dtype=torch.int64, device=DEVICE)
    shared.state = torch.zeros(4 * 64, dtype=torch.int32, device=DEVICE)
    return shared


@pytest.mark.parametrize("load", ["skewed", "one", "far"])
@pytest.mark.parametrize("rows, nobody", [(41, 0), (64, 9), (103, 0), (105, 1), (200, 0), (201, 8), (256, 0)])
def test_more_rows(weights, rows, nobody, load):
    gen, live = torch.Generator(DEVICE).manual_seed(rows), rows - nobody
    height = 16 if rows <= 104 else 32 if rows <= 200 else 64
    picks = _picks(rows, load, gen)
    codes = torch.randint(0, 256, (rows, SIZE // 2), dtype=torch.uint8, device=DEVICE, generator=gen)
    lines = torch.zeros(rows, 64, dtype=torch.int32, device=DEVICE)
    lines[:, :32] = torch.randint(121, 126, (rows, SIZE // 32), dtype=torch.uint8, device=DEVICE, generator=gen).view(torch.int32)
    lines[:, 48:56] = picks
    lines[live:, 48:56] = -2
    done, tallies = [], []
    for copies in (0, COPIES):
        found = torch.zeros(rows, TOP_K, SIZE, dtype=torch.bfloat16, device=DEVICE)
        times = torch.zeros(rows, TOP_K, dtype=torch.int32, device=DEVICE)
        for rank in range(RANKS):
            here = torch.where(picks // LOCAL == rank, picks % LOCAL, 254).to(torch.uint8)
            lines[:, 32:34] = here.contiguous().view(torch.int32)
            lines[live:, 32:34] = 254 * 0x01010101 - 2**32
            front = Front(DEVICE)
            front.share(_shared(rank, codes, lines.view(torch.uint8)))
            routed = RoutedRows(None, None, torch.empty_like(picks), torch.empty(rows, TOP_K, device=DEVICE), front.shared.own, 1)
            tally = torch.zeros(4, dtype=torch.int32, device=DEVICE)
            up, up_scale, down, down_scale = weights[rank]
            marks = MarkedRows(DEVICE).take()
            act = front(routed, up, up_scale, near=True, marks=marks, copies=copies, tally=tally)
            out = expert_down(act.codes, act.scales, act.hist, down, down_scale, height, near=True, beside=True, copies=copies, rank=rank)
            torch.cuda.synchronize()
            at = act.row_of_route
            assert int(act.start[-1]) == (at >= 0).sum()
            assert at[at >= 0].unique().numel() == (at >= 0).sum()
            times += at >= 0
            found[at >= 0] = out[at[at >= 0].long()]
            tallies += [tally] if copies else []
        assert (times[:live] == 1).all() and not times[live:].any()
        done.append(found)
    assert torch.equal(*done)
    _tally(tallies, live * TOP_K, _least(picks[:live], height))


def _sorted(routes: torch.Tensor, places: int) -> tuple[torch.Tensor, ...]:
    order = routes.sort(stable=True).indices[int((routes < 0).sum()) :]
    count = torch.bincount(routes[order], minlength=places).int()
    first = torch.cat((torch.zeros(1, dtype=torch.int32, device=DEVICE), count.cumsum(0).int()))
    gather = torch.zeros_like(routes)
    gather[: len(order)] = order.int()
    return order, count, first, gather.int()


@pytest.mark.parametrize("rows, load", [(520, "skewed"), (1001, "skewed"), (3000, "skewed"), (700, "one")])
def test_prompt_matrices(weights, rows, load):
    gen = torch.Generator(DEVICE).manual_seed(rows)
    picks = _picks(rows, load, gen).flatten()
    codes = torch.randint(0, 256, (rows, SIZE // 2), dtype=torch.uint8, device=DEVICE, generator=gen)
    scales = torch.randint(121, 126, (rows, SIZE // 32), dtype=torch.uint8, device=DEVICE, generator=gen)
    owner, local = picks // LOCAL, picks % LOCAL
    goes = (local < COPIES) & (local % 2 == 0)
    done = []
    for copies in (0, COPIES):
        found = torch.zeros(rows * TOP_K, SIZE, dtype=torch.bfloat16, device=DEVICE)
        times = 0
        for rank in range(RANKS):
            here = torch.where(owner == rank, local, -1)
            if copies:
                here = torch.where((owner == rank) & ~goes, local, -1)
                here = torch.where((owner == (rank - 1) % RANKS) & goes, LOCAL + local, here)
            order, *tables, gather = _sorted(here, LOCAL + copies)
            up, up_scale, down, down_scale = weights[rank]
            mid = experts_prompt.up(codes, scales, up, up_scale, *tables, gather, True, copies)
            out = experts_prompt.down(*mid, down, down_scale, *tables, True, copies)
            torch.cuda.synchronize()
            found[order] = out[: len(order)]
            times += len(order)
        assert times == rows * TOP_K
        done.append(found)
    assert done[0].any(1).all() and torch.equal(*done)
