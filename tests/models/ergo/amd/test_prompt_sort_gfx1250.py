# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The one launch that sorts a prompt step's routes by expert: every rank's tables against tables
made from the same picks with torch, and against AITER's two launches."""

import pytest
import torch

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import _aiter_ep_sort
from vllm.model_executor.layers.fused_moe.rocm_moe_sort_gfx1250 import RouteSort

from .test_expert_copies_gfx1250 import EXPERTS, LOCAL, RANKS, TOP_K, given_on

SHORT = "-DDEADLINE=200000000ll"
STOPS = (
    "-DDELAY(k)={ unsigned z = (me * 7919u + w * 104729u + (k) * 611953u) ^ (unsigned)wall_clock64(); "
    "z ^= z >> 7; z *= 2654435761u; z >>= 23; "
    "const long long e = wall_clock64() + (me % 16 == (z >> 4) % 16 ? 2000 : z & 1 ? z : 0); "
    "while (wall_clock64() < e) __builtin_amdgcn_s_sleep(1); }"
)


def make_picks(tokens: int, gen, uneven: float, nobody: float = 0.1) -> torch.Tensor:
    likes = torch.randn(EXPERTS, device="cuda", generator=gen) * uneven
    noise = torch.rand(tokens, EXPERTS, device="cuda", generator=gen)
    ids = (likes - (-noise.log()).log()).topk(TOP_K).indices.int()
    ids[torch.rand(tokens, device="cuda", generator=gen) < nobody] = -1
    return ids


def check(got, ids: torch.Tensor, rank: int, held: int, copies: int) -> None:
    tokens, tile = ids.shape[0], got.tile
    routes = torch.bincount(ids[ids >= 0].long(), minlength=EXPERTS).cpu()
    on = torch.zeros(EXPERTS, dtype=torch.bool)
    if copies and tokens >= RouteSort.DEAL_TOKENS:
        on = given_on((routes + tile - 1) // tile, copies)
    number = torch.arange(EXPERTS)
    mine = (number // LOCAL == rank) & ~on
    theirs = (number // LOCAL == (rank - 1) % RANKS) & on
    place = torch.where(mine, number % LOCAL, torch.where(theirs, number % LOCAL + LOCAL, -1))
    if copies and tokens >= RouteSort.DEAL_TOKENS:
        assert torch.equal(got.places.cpu().long(), place)
    else:
        assert got.places is None
    hist = torch.zeros(held, dtype=torch.long)
    hist[place[place >= 0]] = routes[place >= 0]
    tiles = (hist + tile - 1) // tile
    first, first_tile = (torch.cat((x.new_zeros(1), x.cumsum(0))) for x in (hist, tiles))
    listed = [n << 16 | p for p in range(held) for n in range(int(tiles[p]))]
    for x, want in zip(got.tables, (hist, first, first_tile)):
        assert torch.equal(x.cpu().long(), want)
    assert got.tables[3].tolist() == listed + [-1] * (got.tables[3].numel() - len(listed))
    at = torch.where(ids >= 0, place.cuda()[ids.clamp(min=0).long()], -1)
    here, row = at >= 0, got.row_of_route
    assert (row[~here] == -1).all()
    row, at = row[here].long(), at[here]
    assert torch.equal(row.sort().values, torch.arange(int(hist.sum()), device="cuda"))
    assert ((row >= first.cuda()[at]) & (row < first.cuda()[at + 1])).all()
    route = torch.arange(tokens * TOP_K, device="cuda").view(tokens, TOP_K)[here]
    assert torch.equal(got.route_of_row[row].long(), route)


@pytest.mark.parametrize("held,copies", [(64, 0), (80, 0), (80, 16), (96, 32)])
@pytest.mark.parametrize("stops", [False, True])
def test_tables(held, copies, stops):
    more = (SHORT, STOPS) if stops else (SHORT,)
    tallies = torch.zeros(RANKS, 4, dtype=torch.int32, device="cuda")
    sorts = [
        RouteSort(0, held, r, copies, tallies[r] if copies else None, more)
        for r in range(RANKS)
    ]
    gen = torch.Generator("cuda").manual_seed(held + copies)
    for tokens in (449, 1000, 1023, 1024, 3007, 8191, 8192, 16384):
        picks = [make_picks(tokens, gen, uneven) for uneven in (0.0, 1.0, 3.0)]
        got = [[sort(ids) for sort in sorts] for ids in picks]
        for ids, of_ranks in zip(picks, got):
            for rank, x in enumerate(of_ranks):
                check(x, ids, rank, held, copies)
    own, asked = tallies.T[:2]
    assert (asked == own.sum().int()).all()


@pytest.mark.parametrize("tokens", [449, 1001, 2560, 8192])
def test_tables_are_aiters(tokens):
    gen = torch.Generator("cuda").manual_seed(tokens)
    ids = make_picks(tokens, gen, 1.0, nobody=0.0)
    slots = torch.arange(EXPERTS, dtype=torch.int32, device="cuda") - LOCAL
    slots[(slots < 0) | (slots >= LOCAL)] = -1
    weights = torch.rand(ids.shape, device="cuda")
    want, _, rows, _ = _aiter_ep_sort(weights, ids, slots, LOCAL, EXPERTS, None)
    got = RouteSort(0, LOCAL, 1, more=(SHORT,))(ids)
    e = want.expt_data
    assert got.tile == want.block_m
    for x, y in zip(got.tables, (e.hist, e.token_offs_raw, e.token_offs_pad, e.block_pid_map)):
        assert torch.equal(x, y.int())
    own = slots[ids.long()] >= 0
    assert torch.equal(got.row_of_route[own].sort().values, rows.view_as(ids)[own].int().sort().values)
