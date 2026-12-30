# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experts with a second place on the next GPU: the four ranks' launches, one after the other on
one GPU, against each expert's owner without copies."""

import pytest
import torch

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    prepare_triton_mxfp4_weight,
)
from vllm.model_executor.layers.fused_moe.rocm_near_memory_gfx1250 import pack_up_
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import weight_mx_scale
from vllm.models.ergo.amd.ops.expert_up_gfx1250 import expert_up, route_table

from vllm.models.ergo.amd.ops.expert_ring_gfx1250 import Places

from .test_expert_up_gfx1250 import (
    DELAY,
    EXPERTS,
    HIDDEN,
    INTERMEDIATE,
    KINDS,
    LOCAL,
    TOP_K,
    make_logits,
    make_shared,
)

RANKS = 4


@pytest.fixture(scope="module")
def experts():
    gen = torch.Generator("cuda").manual_seed(0)

    def rand(lo, hi, *shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device="cuda", generator=gen)

    layer = torch.nn.Module()
    w = rand(0, 256, EXPERTS, INTERMEDIATE, HIDDEN // 2)
    s = rand(118, 122, EXPERTS, INTERMEDIATE, HIDDEN // 32)
    layer.w = torch.nn.Parameter(w, requires_grad=False)
    layer.w_scale = torch.nn.Parameter(s, requires_grad=False)
    weight, precision = prepare_triton_mxfp4_weight(layer, "w", layer.w, layer.w_scale)
    scale = weight_mx_scale(precision).storage.data
    values = weight.storage.data
    assert values.stride(0) * EXPERTS == values.numel() == scale.stride(0) * 16 * EXPERTS
    return values.data, scale.data


def flat(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(0, dtype=torch.uint8, device=x.device)
    start = x.storage_offset() * x.element_size()
    return out.set_(x.untyped_storage(), start, (x.numel(),)).view(x.shape[0], -1)


def places(experts, rank: int, copies: int, near: bool):
    ids = torch.arange(LOCAL, device="cuda") + rank * LOCAL
    before = torch.arange(copies, device="cuda") + (rank - 1) % RANKS * LOCAL
    weight, scale = (flat(x)[torch.cat((ids, before))] for x in experts)
    if near:
        for place, w in enumerate(weight):
            pack_up_(w, place)
    return weight.flatten(), scale.flatten()


def scales_of(got, rows: int, near: bool) -> torch.Tensor:
    s = got.act_scale
    return torch.cat(tuple(s.reshape(2, rows * TOP_K, 64)), 1) if near else s


def least(tiles: torch.Tensor, copies: int) -> int:
    n = tiles.view(RANKS, LOCAL).sum(1).tolist()
    ones = (tiles.view(RANKS, LOCAL)[:, :copies] == 1).sum(1).tolist()
    best = max(n)
    for most in range(max(n), -1, -1):
        x = [0] * RANKS
        for _ in range(3):
            for g in range(RANKS):
                x[g] = max(0, n[g] + x[g - 1] - most)
        if any(a > b for a, b in zip(x, ones)):
            break
        if max(n[g] - x[g] + x[g - 1] for g in range(RANKS)) > most:
            break
        best = most
    return best


def check(rows, kind, experts, seed, copies=16, near=True, shared=False, defines=(), padding=0):
    gen = torch.Generator("cuda").manual_seed(seed)
    logits = make_logits(kind, rows, gen)
    x = (torch.randn(rows, HIDDEN, device="cuda", generator=gen) * 0.05).bfloat16()
    bias = torch.randn(EXPERTS, device="cuda", generator=gen) * 0.02
    mask = None
    if padding:
        mask = torch.zeros(rows, dtype=torch.uint8, device="cuda")
        mask[rows - padding :] = 1
    of = make_shared(rows, gen) if shared else None

    tallies = torch.zeros(RANKS, 4, dtype=torch.int32, device="cuda")

    def run(rank, copies):
        ids = torch.arange(EXPERTS, device="cuda", dtype=torch.int32) - rank * LOCAL
        table = route_table(bias, torch.where((ids >= 0) & (ids < LOCAL), ids, -1))
        product = None if of is None else (*of, torch.empty_like(x))
        got = expert_up(
            *(x, logits, table, *places(experts, rank, copies, near)),
            **dict(near=near, shared=product, padding=mask, copies=copies, rank=rank),
            tally=tallies[rank],
            defines=defines,
        )
        torch.cuda.synchronize()
        return got, product

    whole = [run(r, 0) for r in range(RANKS)]
    dealt = [run(r, copies) for r in range(RANKS)]
    ids = whole[0][0].ids
    real = rows - padding
    hist = torch.bincount(ids[:real].flatten().long(), minlength=EXPERTS)
    done, busiest = torch.zeros(rows, TOP_K, dtype=torch.int32, device="cuda"), 0
    for rank, (got, product) in enumerate(dealt):
        assert torch.equal(got.ids, ids) and torch.equal(got.weights, whole[0][0].weights)
        here = got.row_of_route >= 0
        assert torch.equal(here, got.slot_of_route >= 0)
        done += here
        slot = got.slot_of_route[here].long()
        first = torch.where(slot < LOCAL, rank, (rank - 1) % RANKS) * LOCAL
        assert torch.equal(first + slot % LOCAL, ids[here].long())
        for owner, (want, _) in enumerate(whole):
            of_owner = here & (ids // LOCAL == owner)
            a, b = got.row_of_route[of_owner].long(), want.row_of_route[of_owner].long()
            mine, theirs = got.act.view(torch.uint8), want.act.view(torch.uint8)
            assert torch.equal(mine[a], theirs[b])
            assert torch.equal(scales_of(got, rows, near)[a], scales_of(want, rows, near)[b])
        rows_at = torch.bincount(slot, minlength=LOCAL + copies)
        tiles = got.packed_tiles.tolist()
        used = [t for t in tiles if t >= 0]
        assert tiles[len(used) :] == [-1] * (len(tiles) - len(used))
        cover = torch.full((rows * TOP_K,), -1, device="cuda")
        cover[got.row_of_route[here].long()] = slot
        seen = []
        for t in used:
            place, many, at = t & 255, (t >> 8 & 15) + 1, t >> 12
            assert (cover[at : at + many] == place).all()
            seen += range(at, at + many)
        assert sorted(seen) == list(range(int(here.sum())))
        some = rows_at[rows_at > 0]
        firsts = [(t >> 8 & 15) + 1 for t in used[: len(some)]]
        assert firsts == some.clamp(max=16).sort(descending=True).values.tolist()
        busiest = max(busiest, int(((rows_at + 7) // 8).sum()))
        if product is not None:
            assert torch.equal(product[2], whole[rank][1][2])
    assert (done[:real] == 1).all() and (done[real:] == 0).all()
    assert busiest == least((hist + 7) // 8, copies)
    done_by, asked, its_rows, its_tiles = tallies.T
    assert (asked == done_by.sum().int()).all() and int(its_rows.sum()) == real * TOP_K
    assert int(its_tiles.max()) == busiest


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "padding"])
@pytest.mark.parametrize("rows", [1, 2, 3, 7, 8, 14, 21, 28, 31, 32])
def test_every_route_once_as_its_owner_does_it(rows, kind, experts):
    check(rows, kind, experts, seed=rows, shared=rows <= 16)


@pytest.mark.parametrize("copies", [8, 24, 32])
def test_other_numbers_of_copies(copies, experts):
    for rows in (7, 28):
        check(rows, "random", experts, seed=rows, copies=copies)


@pytest.mark.parametrize("rows,padding", [(8, 1), (16, 9), (32, 4), (32, 25)])
def test_padding_rows_get_no_routes(rows, padding, experts):
    check(rows, "hot", experts, seed=rows, padding=padding, near=False)


@pytest.mark.parametrize("rows", [7, 14, 32])
def test_random_delays(rows, experts):
    for seed in range(6):
        kind = ("random", "hot", "ties")[seed % 3]
        check(rows, kind, experts, 100 + seed, defines=(DELAY,), shared=rows <= 16)


def given_on(tiles: torch.Tensor, copies: int) -> torch.Tensor:
    t = tiles.view(RANKS, LOCAL)
    n, room = t.sum(1).tolist(), t[:, :copies].sum(1).tolist()
    mean, x = (sum(n) + 3) >> 2, [0] * RANKS
    for _ in range(2):
        for g in range(RANKS):
            x[g] = min(room[g], max(0, n[g] + x[g - 1] - mean))
    on = torch.zeros(RANKS, LOCAL, dtype=torch.bool)
    for g, rest in enumerate(x):
        while fits := [(int(t[g, i]), -i) for i in range(copies) if 0 < t[g, i] <= rest and not on[g, i]]:
            most, i = max(fits)
            on[g, -i], rest = True, rest - most
    return on.flatten()


@pytest.mark.parametrize("tokens,tile", [(3, 16), (449, 16), (1000, 32), (2049, 128), (8192, 128), (16384, 128)])
@pytest.mark.parametrize("copies", [8, 16, 32])
def test_places_of_a_prompt_step(tokens, tile, copies):
    gen = torch.Generator("cuda").manual_seed(tokens)
    for uneven in (0.0, 1.0, 3.0):
        likes = torch.randn(EXPERTS, device="cuda", generator=gen) * uneven
        noise = torch.rand(tokens, EXPERTS, device="cuda", generator=gen)
        ids = (likes - (-noise.log()).log()).topk(TOP_K).indices.int()
        ids[torch.rand(tokens, device="cuda", generator=gen) < 0.1] = -1
        hist = torch.bincount(ids[ids >= 0].long(), minlength=EXPERTS).cpu()
        tiles = (hist + tile - 1) // tile
        on = given_on(tiles, copies)
        gpu = torch.arange(EXPERTS) // LOCAL
        load = torch.zeros(RANKS, dtype=torch.long)
        tallies = torch.zeros(RANKS, 4, dtype=torch.int32, device="cuda")
        for rank in range(RANKS):
            got = Places(copies, rank, tallies[rank])(ids, tile).cpu()
            want = torch.full((EXPERTS,), -1)
            mine, theirs = (gpu == rank) & ~on, (gpu == (rank - 1) % RANKS) & on
            want[mine] = torch.arange(EXPERTS)[mine] % LOCAL
            want[theirs] = torch.arange(EXPERTS)[theirs] % LOCAL + LOCAL
            assert torch.equal(got.long(), want)
            load[rank] = tiles[got >= 0].sum()
        own, asked = tallies.T[:2]
        assert (asked == own.sum().int()).all()
        assert load.max() <= tiles.view(RANKS, LOCAL).sum(1).max()


@pytest.mark.parametrize("tokens", [900, 3000, 8192])
def test_prompt_up_with_more_places(tokens, experts):
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
    from aiter.ops.triton.quant import dynamic_mxfp8_quant

    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
        _aiter_ep_sort,
    )
    from vllm.model_executor.layers.fused_moe.rocm_moe_up_gfx1250 import up

    gen = torch.Generator("cuda").manual_seed(tokens)
    held = LOCAL + 16
    values, scales = (x[:held] for x in experts)
    noise = torch.rand(tokens, EXPERTS, device="cuda", generator=gen)
    noise[:, 64:80] += 0.3
    ids = noise.topk(TOP_K).indices.int()
    place = torch.arange(EXPERTS, dtype=torch.int32, device="cuda")
    place[held:] = -1
    x = (torch.randn(tokens, HIDDEN, device="cuda", generator=gen) * 0.05).bfloat16()
    routing, route_of_row, _, _ = _aiter_ep_sort(
        *(torch.rand(ids.shape, device="cuda"), ids, place, held, EXPERTS, None)
    )
    q, q_scale = dynamic_mxfp8_quant(x, quant_dtype=torch.float8_e4m3fn)
    e = routing.expt_data
    form = dict(swizzle_mx_scale="GFX1250_SCALE", gather_indx=route_of_row)
    want = moe_gemm_a8w4(
        *(q, values, q_scale, scales),
        **dict(routing_data=routing, apply_relu2=True, out_mx_quant=True, **form),
    )
    near = values.clone()
    for i, w in enumerate(flat(near)):
        pack_up_(w, i)
    got = up(q, q_scale, near, scales, e.hist, e.token_offs_raw, route_of_row)
    live = int((ids < held).sum())
    assert live == int(e.hist.sum())

    def numbers(act, scale):
        scale = scale.view(torch.uint8)[:live].float()
        act = act.view(torch.float8_e4m3fn)[:live].float()
        return act * torch.exp2(scale - 127).repeat_interleave(32, 1)

    got, want = numbers(*got), numbers(*want)
    assert ((got - want).abs() <= want / 8 + want.amax(1, keepdim=True) / 2**14).all()
    assert (got == want).double().mean() > 0.99
