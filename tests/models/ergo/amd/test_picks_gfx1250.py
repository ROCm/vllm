# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-8 and tables in one launch: the same as the two launches it replaces, and records that tell
a later step nothing about an earlier one."""

import pytest
import torch

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not on_gfx1250():
    pytest.skip("gfx1250 kernels", allow_module_level=True)

from vllm.model_executor.layers.fused_moe import rocm_moe_decode_glue as glue
from vllm.model_executor.layers.fused_moe import rocm_moe_picks_gfx1250 as picks
from vllm.model_executor.layers.fused_moe import rocm_moe_tables_gfx1250 as alone
from vllm.model_executor.layers.fused_moe.router import (
    rocm_sigmoid_bias_flat_topk as flat_topk,
)
from vllm.triton_utils import tl, triton


RANK, K = 1, 8


@triton.jit
def _add_kernel(x_ptr, y_ptr, add, scale, N, BLOCK: tl.constexpr):
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + at, mask=at < N, other=0.0)
    tl.store(y_ptr + at, x * scale + add, mask=at < N)


@pytest.mark.parametrize("recorded", [False, True])
def test_a_triton_kernel_beside_the_launch_in_front(recorded: bool) -> None:
    x = torch.arange(1000, dtype=torch.float32, device="cuda")
    y = torch.zeros_like(x)

    def launch() -> None:
        with picks._beside():
            _add_kernel[(16,)](x, y, 3, 0.5, x.numel(), BLOCK=64)

    launch()
    torch.cuda.synchronize()
    if recorded:
        y.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        torch.cuda.synchronize()
        assert not y.any()
        graph.replay()
    assert torch.equal(y, x * 0.5 + 3)


def scores_of(kind: str, rows: int, gen: torch.Generator) -> torch.Tensor:
    x = torch.randn(rows, 256, generator=gen) * 2 - 6
    if kind == "hot":
        x[:, [70, 71, 200]] += 9
    elif kind == "ties":
        x = x.round()
    elif kind == "none here":
        x[:, 64:128] -= 40
    elif kind == "nan":
        x[::3, ::5] = float("nan")
    return x


@pytest.fixture
def front():
    return picks.Front(torch.device("cuda", 0), 64, RANK)


def one(front, x, bias, padding, exchange=None):
    rows = x.shape[0]
    weights = torch.empty(rows, K, device="cuda")
    ids = torch.empty(rows, K, dtype=torch.int32, device="cuda")
    with front.arm(rows, exchange) as armed:
        assert armed is front
        flat_topk.sigmoid_bias_flat_topk(x, bias, weights, ids, True, 2.5, padding=padding)
        assert front.made is not None
        made = front.made
    return weights, ids, made


def same(front, x, bias, padding, tally=None) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    weights, ids, made = one(front, x, bias, padding)
    gather, row, slot, hist, first, first_tile, records, packed, places = made
    w, i = torch.empty_like(weights), torch.empty_like(ids)
    flat_topk.sigmoid_bias_flat_topk(x, bias, w, i, True, 2.5, padding=padding)
    assert torch.equal(ids, i)
    assert torch.allclose(weights, w, rtol=1e-6, atol=1e-9)
    want = [torch.empty_like(t) for t in (gather, row, slot, hist, first, first_tile)]
    want += [torch.empty(records.numel(), dtype=torch.int32, device="cuda"), torch.empty_like(packed)]
    dealt = None if tally is None else (front.places - 64, torch.empty_like(places), tally)
    alone.tables(i, tuple(want), glue.up_tile(rows), rows >= glue.KEEP_ROWS, front.rank, dealt)
    if dealt is not None:
        assert torch.equal(places, dealt[1])
    g, r, s, h, f, ft, tiles, p = want
    for a, b in ((row, r), (slot, s), (hist, h), (first, f), (first_tile, ft), (packed, p)):
        assert torch.equal(a, b)
    live = int(h.sum())
    assert torch.equal(gather[:live], g[:live])
    record = front.records.view(-1, picks.RECORD_WORDS)[:, :3]
    n = records.numel()
    word = record[:n, 0]
    assert torch.equal(word.sort().values, tiles.sort().values)
    e = (word[word >= 0] & 0xFFFF).long()
    assert torch.equal(record[:n][word >= 0][:, 1:], torch.stack((h[e], f[e]), 1))
    height, tile = glue.up_tile(rows), word[word >= 0] >> 16
    at = tile[:, None] * height + torch.arange(height, device="cuda")
    at = f[e][:, None] + torch.minimum(at, h[e][:, None] - 1)
    whole = front.records.view(-1, picks.RECORD_WORDS)
    held = whole[:n][word >= 0][:, 4:20].contiguous().view(torch.int16)[:, :height]
    assert torch.equal(held.int(), gather[at.long()] // K)
    assert bool((whole[n:, : 4 * picks.RECORD_PIECES] == -2).all())
    return ids, slot


@pytest.mark.parametrize("kind", ["random", "hot", "ties", "none here", "nan"])
def test_same_as_two_launches_whatever_came_before(front, kind: str) -> None:
    gen = torch.Generator().manual_seed(3)
    bias = (torch.randn(256, generator=gen) * 0.01).cuda()
    for rows in (448, 33, 201, 40, 420, 35, 200, 112, 448, 56):
        padding = None
        if rows % 7 == 0:
            padding = (torch.arange(rows) >= rows - rows // 7).to(torch.uint8).cuda()
        same(front, scores_of(kind, rows, gen).cuda(), bias, padding)
        front.done()


def recorded_ring(fronts, xs, bias, exchange=None):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph.made = [one(front, x, bias, None, exchange) for front, x in zip(fronts, xs)]
    return graph


def test_the_next_layer_lays_again_what_a_layer_has_used() -> None:
    device, gen = torch.device("cuda", 0), torch.Generator().manual_seed(7)
    fronts = [picks.Front(device, 64, RANK) for _ in range(6)]
    assert picks.link(fronts)
    bias, sizes = torch.zeros(256, device=device), (224, 33, 57, 300, 168, 448, 56, 224, 225, 40)
    xs = {n: [scores_of("hot", n, gen).cuda() for _ in fronts] for n in set(sizes)}
    steps = {n: recorded_ring(fronts, xs[n], bias) for n in xs}
    marks = [front.marks for front in fronts[:3]]
    for rows in sizes:
        last, (used, routes) = marks[2], marks[2].head[:2].tolist()
        last.act[:routes], last.scales[: routes * 64] = 0, 0
        last.scales[used * 512 : used * 512 + routes * 64] = 0
        last.tags.view(-1, 64)[:used, 0] = 1
        steps[rows].replay()
        torch.cuda.synchronize()
        for front in fronts[:-1]:
            assert bool((front.records == -2).all())
        beside = rows <= picks.BESIDE_ROWS
        hist = steps[rows].made[-1][2][3]
        assert last.head[:2].tolist() == ([rows, int(hist.sum())] if beside else [0, 0])
        for m in marks:
            assert bool((m.act.view(torch.uint8) == 0x80).all()) and bool((m.scales == 255).all())
            assert bool((m.tags == -1).all())
            assert bool((m.tiles == -2).all()) == (m is not last or not beside)


def test_an_exchange_beside_down_finds_only_what_its_own_layer_has_left() -> None:
    device, gen = torch.device("cuda", 0), torch.Generator().manual_seed(7)
    fronts = [picks.Front(device, 64, RANK) for _ in range(6)]
    assert picks.link(fronts)
    bias, sizes = torch.zeros(256, device=device), (84, 33, 128, 224, 126, 41, 129, 57)
    xs = {n: [scores_of("hot", n, gen).cuda() for _ in fronts] for n in set(sizes)}
    steps = {n: recorded_ring(fronts, xs[n], bias, exchange=object()) for n in xs}
    routes = [front.routes for front in fronts[:3]]
    for rows in sizes:
        steps[rows].replay()
        torch.cuda.synchronize()
        weights, *_ = steps[rows].made[-1]
        want, ids = torch.empty_like(weights), torch.empty(rows, K, dtype=torch.int32, device=device)
        flat_topk.sigmoid_bias_flat_topk(xs[rows][-1], bias, want, ids, True, 2.5)
        torch.testing.assert_close(weights, want, rtol=1e-6, atol=1e-9)
        beside = rows <= picks.ROUTE_ROWS
        for r in routes:
            tags, used = r.tags.view(-1, 64)[:, 0], beside and r is routes[2]
            first = rows * K if used else 0
            assert tags.tolist() == [-1] * 128 + [1 if used else -1]
            assert bool((r.weights.reshape(-1)[first:].view(torch.int32) == -2).all())


def test_a_layer_outside_a_ring_is_not_recorded(front) -> None:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), front.arm(56) as armed:
        assert armed is None
    assert not picks.link([front]) and not picks.link([])


def test_small_tiles_at_every_size_take_the_separate_launches(front, monkeypatch) -> None:
    monkeypatch.setattr(glue, "TALL_ROWS", 1 << 30)
    bias, gen = torch.zeros(256, device="cuda"), torch.Generator().manual_seed(5)
    for rows, own in ((393, True), (394, False), (448, False)):
        x = scores_of("random", rows, gen).cuda()
        weights = torch.empty(rows, K, device="cuda")
        ids = torch.full((rows, K), -7, dtype=torch.int32, device="cuda")
        with front.arm(rows):
            flat_topk.sigmoid_bias_flat_topk(x, bias, weights, ids, True, 2.5)
            assert (front.made is not None) == own
        assert bool((ids >= 0).all())
        if own:
            front.done()


def test_kernels_of_another_form_are_refused(monkeypatch) -> None:
    import aiter.ops.triton.moe.moe_op_gemm_a8w4 as up

    assert picks.up_waits()
    monkeypatch.setattr(up, "TILE_RECORD_PIECES", 1)
    with pytest.raises(AssertionError):
        picks.Front(torch.device("cuda", 0), 64, RANK)


def test_declines_what_it_does_not_serve(front) -> None:
    for rows in (32, 449):
        with front.arm(rows) as armed:
            assert armed is None and flat_topk.instead is None


@pytest.mark.parametrize("kind", ["random", "hot", "none here", "ties"])
def test_copies_are_dealt_as_by_the_tables_alone(kind: str) -> None:
    copies, device = 16, torch.device("cuda", 0)
    tallies = [torch.zeros(4, dtype=torch.int32, device=device) for _ in range(8)]
    fronts = [picks.Front(device, 64 + copies, r, tallies[r]) for r in range(4)]
    gen, moved = torch.Generator().manual_seed(6), 0
    bias = (torch.randn(256, generator=gen) * 0.01).cuda()
    for rows in (448, 33, 201, 56, 224, 112, 200, 420, 40):
        padding = None
        if rows % 7 == 0:
            padding = (torch.arange(rows) >= rows - rows // 7).to(torch.uint8).cuda()
        x, everywhere = scores_of(kind, rows, gen).cuda(), 0
        for rank, front in enumerate(fronts):
            ids, slot = same(front, x, bias, padding, tallies[4 + rank])
            everywhere = everywhere + (slot >= 0).int()
            moved += int((slot >= 64).sum())
            front.done()
        assert torch.equal(everywhere, (ids.view(-1) >= 0).int())
    assert moved or kind == "hot"
    for mine, theirs in zip(tallies[:4], tallies[4:]):
        assert torch.equal(mine, theirs)
    done = sum(int(t[0]) for t in tallies[:4]) & 0xFFFFFFFF
    assert done == int(tallies[0][1]) & 0xFFFFFFFF
