# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`decode_dispatch` against the same tables made on the CPU."""

import pytest
import torch

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.model_executor.layers.fused_moe.rocm_moe_decode_glue import (
    KEEP_ROWS,
    decode_dispatch,
    up_tile,
)

HIDDEN, EXPERTS, LOCAL, TOP_K, TILE = 8192, 256, 64, 8, 16


def make_ids(kind: str, rows: int, gen: torch.Generator) -> torch.Tensor:
    scores = torch.rand(rows, EXPERTS, generator=gen)
    if kind == "hot":
        scores[:, 70:78] += 1
    elif kind == "none local":
        scores[:, 64:128] = -1
    elif kind == "all local":
        scores[:, 64:128] += 1
    return scores.topk(TOP_K, dim=1).indices.to(torch.int32)


def places_by_row(slots: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
    here = slots[:, :, None] == torch.arange(len(hist))
    in_front = here.any(1).cumsum(0) - here.any(1).long()
    places = in_front + hist.cumsum(0) - hist
    return torch.where(slots >= 0, places.gather(1, slots.clamp(min=0).long()), -1)


@pytest.mark.parametrize("alone", [False, True], ids=["triton", "alone"])
@pytest.mark.parametrize("kind", ["random", "hot", "none local", "all local"])
@pytest.mark.parametrize(
    "rows", [1, 32, 33, 64, 65, 104, 105, 127, 128, 129, 200, 201, 255, 256, 257, 300, 448]
)
def test_tables(rows: int, kind: str, alone: bool) -> None:
    gen = torch.Generator().manual_seed(rows)
    ids = make_ids(kind, rows, gen)
    expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32)
    order = torch.arange(LOCAL) if alone else torch.randperm(LOCAL, generator=gen)
    expert_map[64:128] = order.to(torch.int32)
    ids[-1] = -1 if rows > 40 and alone else ids[-1]
    slots = torch.where(ids >= 0, expert_map[ids.long()], -1)
    hist = torch.bincount(slots[slots >= 0], minlength=LOCAL)
    x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")

    for _ in range(3):
        given = dict(quantized=(x, x), rank=1) if alone else {}
        d = decode_dispatch(x, ids.cuda(), expert_map.cuda(), LOCAL, **given)
        assert torch.equal(d.slot_of_route.cpu().view(rows, TOP_K), slots)
        row = d.row_of_route.cpu().view(rows, TOP_K)
        assert torch.equal(row.long(), places_by_row(slots, hist))
        live = int(hist.sum())
        gather = d.gather_idx[:live].cpu().long()
        assert torch.equal(row.flatten()[gather], torch.arange(live))

        first = hist.cumsum(0) - hist
        want = {
            (e, min(int(hist[e]) - at, TILE), int(first[e]) + at)
            for e in range(LOCAL)
            for at in range(0, int(hist[e]), TILE)
        }
        packed = d.packed_tiles.cpu()
        used = packed[: len(want)]
        assert (packed[len(want) :] == -1).all()
        got = [(int(t) & 127, (int(t) >> 8 & 15) + 1, int(t) >> 12) for t in used]
        assert len(got) == len(want) and set(got) == want
        assert [n for _, n, _ in got] == sorted((n for _, n, _ in got), reverse=True)
        for word, (e, _, _) in zip(used.tolist(), got):
            assert bool(word >> 7 & 1) == (rows >= KEEP_ROWS and int(hist[e]) > TILE)

        tall = d.routing_data.block_m
        assert tall == up_tile(rows)
        up = d.routing_data.expt_data.block_pid_map.cpu()
        tiles = {(e, b) for e in range(LOCAL) for b in range(-(-int(hist[e]) // tall))}
        assert (up[len(tiles) :] == -1).all()
        up = [(int(t) & 0xFFFF, int(t) >> 16) for t in up[: len(tiles)]]
        assert set(up) == tiles


def places_by_rule(h: torch.Tensor, me: int, copies: int, up: int) -> torch.Tensor:
    h = h.tolist()
    tiles = [-(-r // up) - (-r // 16) for r in h]
    one = [0 < r <= 16 and e % 64 < copies for e, r in enumerate(h)]
    n = [sum(tiles[64 * g : 64 * g + 64]) for g in range(4)]
    ones = [sum(one[64 * g : 64 * g + 64]) for g in range(4)]
    most = -(-sum(n) // 4)
    while True:
        x = [0] * 4
        for _ in range(3):
            for g in range(4):
                x[g] = -(-max(0, n[g] + 2 * x[g - 1] - most) // 2)
        after = [n[g] - 2 * x[g] + 2 * x[g - 1] for g in range(4)]
        if max(after) <= most and all(a <= b for a, b in zip(x, ones)):
            break
        most += 1
    place = torch.full((EXPERTS,), -1)
    for g in range(4):
        given = [e for e in range(64 * g, 64 * g + 64) if one[e]][: x[g]]
        for e in range(64 * g, 64 * g + 64):
            if e in given:
                place[e] = 64 + e % 64 if (g + 1) % 4 == me else -1
            elif g == me:
                place[e] = e % 64
    return place


@pytest.mark.parametrize("copies", [8, 16, 32])
@pytest.mark.parametrize("rows", [33, 56, 112, 200, 201, 224, 300, 448])
def test_tables_of_dealt_experts(rows: int, copies: int) -> None:
    gen = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    places = 64 + copies
    for uneven in (0.0, 0.5, 2.0):
        likes = torch.randn(EXPERTS, generator=gen) * uneven
        noise = -(-torch.rand(rows, EXPERTS, generator=gen).log()).log()
        ids = (likes + noise).topk(TOP_K, dim=1).indices.to(torch.int32)
        if uneven == 0.5:
            ids[-3:] = -1
        real = ids[ids >= 0].long()
        routes = torch.bincount(real, minlength=EXPERTS)
        done = torch.zeros(rows, TOP_K, dtype=torch.int32)
        tallies = torch.zeros(4, 4, dtype=torch.int32, device="cuda")
        unused = torch.full((EXPERTS,), -1, dtype=torch.int32, device="cuda")
        for rank in range(4):
            want = places_by_rule(routes, rank, copies, up_tile(rows))
            slots = torch.where(ids >= 0, want[ids.clamp(min=0).long()], -1)
            hist = torch.bincount(slots[slots >= 0], minlength=places)
            for _ in range(2):
                ring = dict(rank=rank, ring=(copies, tallies[rank]))
                d = decode_dispatch(x, ids.cuda(), unused, places, **ring)
                assert torch.equal(d.slot_of_route.cpu().long(), slots)
                assert torch.equal(d.places.cpu().long(), want)
                assert torch.equal(d.routing_data.expt_hist.cpu().long(), hist)
                row, live = d.row_of_route.cpu(), int(hist.sum())
                assert torch.equal(row.long(), places_by_row(slots, hist))
                gather = d.gather_idx[:live].cpu().long()
                assert torch.equal(row.flatten()[gather], torch.arange(live))
                by_row = slots.flatten()[gather]
                packed = d.packed_tiles.cpu()
                packed = packed[packed >= 0]
                seen = torch.zeros(live, dtype=torch.int64)
                for t in packed.tolist():
                    first, many = t >> 12, (t >> 8 & 15) + 1
                    assert (by_row[first : first + many] == (t & 127)).all()
                    seen[first : first + many] += 1
                assert (seen == 1).all()
            done += slots >= 0
        assert torch.equal(done, (ids >= 0).int())
        own, asked = tallies.T[:2]
        assert (asked == own.sum().int()).all() and int(asked[0]) != 0


@pytest.mark.parametrize("rows", [33, 57, 112, 200, 201, 230, 300, 448])
def test_both_kernels_list_the_tiles_alike(rows: int) -> None:
    gen = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    codes = torch.zeros(rows, HIDDEN, dtype=torch.float8_e4m3fn, device="cuda")
    codes = codes, torch.zeros(rows, HIDDEN // 32, dtype=torch.uint8, device="cuda")
    for kind in ("random", "hot", "all local"):
        ids = make_ids(kind, rows, gen).cuda()
        ids[rows // 2] = -1
        expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32, device="cuda")
        expert_map[64:128] = torch.arange(LOCAL)
        old = decode_dispatch(x, ids, expert_map, LOCAL, codes)
        new = decode_dispatch(x, ids, expert_map, LOCAL, codes, rank=1)
        assert torch.equal(old.packed_tiles, new.packed_tiles)
        assert torch.equal(old.slot_of_route, new.slot_of_route)
        assert torch.equal(old.row_of_route, new.row_of_route)
        a, b = old.routing_data.expt_data, new.routing_data.expt_data
        assert torch.equal(a.hist, b.hist)
        assert torch.equal(a.block_pid_map, b.block_pid_map)
        for old_sums, new_sums in (
            (a.token_offs_raw, b.token_offs_raw),
            (a.token_offs_pad, b.token_offs_pad),
        ):
            assert torch.equal(old_sums[: LOCAL + 1], new_sums[: LOCAL + 1])
