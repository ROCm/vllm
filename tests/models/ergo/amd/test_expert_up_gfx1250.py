# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`expert_up` against the launches it replaces: top-8, dispatch, AITER's GEMM1."""

import pytest
import torch

pytest.importorskip("aiter")

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
from vllm.models.ergo.amd.ops.expert_up_gfx1250 import (
    MAX_ROWS_SHARED,
    expert_up,
    route_table,
)
from vllm.models.ergo.amd.ops.gemm_gfx1250 import gemm

from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    prepare_triton_mxfp4_weight,
)
from vllm.model_executor.layers.fused_moe.rocm_moe_decode_glue import decode_dispatch
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.rocm_sigmoid_bias_flat_topk import (
    sigmoid_bias_flat_topk,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    get_aiter_mx_scale_swizzle,
    weight_mx_scale,
)

HIDDEN, INTERMEDIATE, EXPERTS, LOCAL, TOP_K = 8192, 4096, 256, 64, 8

DELAY = (
    "-DDELAY={ unsigned z = (g * 7919u + w * 104729u) ^ (unsigned)wall_clock64(); "
    "z ^= z >> 7; z *= 2654435761u; z >>= 24; "
    "if (z & 1) { const long long e = wall_clock64() + z; "
    "while (wall_clock64() < e) __builtin_amdgcn_s_sleep(1); } }"
)


@pytest.fixture(scope="module")
def weights():
    gen = torch.Generator("cuda").manual_seed(0)

    def rand(lo, hi, *shape):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, device="cuda", generator=gen
        )

    layer = torch.nn.Module()
    w = rand(0, 256, LOCAL, INTERMEDIATE, HIDDEN // 2)
    s = rand(118, 122, LOCAL, INTERMEDIATE, HIDDEN // 32)
    layer.w = torch.nn.Parameter(w, requires_grad=False)
    layer.w_scale = torch.nn.Parameter(s, requires_grad=False)
    weight, precision = prepare_triton_mxfp4_weight(layer, "w", layer.w, layer.w_scale)
    expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32, device="cuda")
    expert_map[64:128] = torch.arange(LOCAL, dtype=torch.int32, device="cuda")
    bias = torch.randn(EXPERTS, device="cuda", generator=gen) * 0.02
    return (
        weight.storage.data,
        weight_mx_scale(precision).storage.data,
        expert_map,
        bias,
    )


def make_logits(kind: str, rows: int, gen: torch.Generator) -> torch.Tensor:
    logits = torch.randn(rows, EXPERTS, device="cuda", generator=gen) - 2
    if kind == "ties":
        logits = (logits * 2).round() / 2
    elif kind == "one expert":
        logits[:, 77] = 5
    elif kind == "hot":
        logits[:, 70:80] += 4
    elif kind == "none local":
        logits[:, 64:128] = -20
    elif kind == "all local":
        logits[:, :64], logits[:, 128:] = -20, -20
    elif kind == "five full":
        logits[:, 70:75], logits[:, :3] = 5, 5
    elif kind == "padding":
        logits[rows // 2 :] = torch.nan
    return logits


def reference(x, logits, bias, expert_map, weight, scale):
    rows = x.shape[0]
    tw = torch.empty(rows, TOP_K, device="cuda")
    ids = torch.empty(rows, TOP_K, dtype=torch.int32, device="cuda")
    sigmoid_bias_flat_topk(logits, bias, tw, ids, True)
    d = decode_dispatch(x, ids, expert_map, LOCAL)
    act, act_scale = moe_gemm_a8w4(
        d.rows,
        weight,
        d.scales,
        scale,
        routing_data=d.routing_data,
        swizzle_mx_scale=get_aiter_mx_scale_swizzle(),
        gather_indx=d.gather_idx,
        apply_relu2=True,
        out_mx_quant=True,
    )
    return tw, ids, d, act, act_scale


def make_shared(rows: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    up = torch.randn(rows, 2048, device="cuda", generator=gen).clamp(min=0) ** 2
    weight = torch.randn(HIDDEN, 2048, device="cuda", generator=gen) * 0.02
    return up.to(torch.bfloat16), weight.to(torch.bfloat16)


def check_shared(up, weight, got) -> None:
    exact = up.double() @ weight.double().T
    scale = exact.abs().amax(1, keepdim=True)
    error = ((got.double() - exact) / scale).abs().amax()
    other = ((gemm(up, weight).double() - exact) / scale).abs().amax()
    assert error <= 1.05 * other + 1e-6, (error, other)


def check(
    rows: int, kind: str, weights, seed: int, defines=(), shared: bool = False
) -> None:
    weight, scale, expert_map, bias = weights
    gen = torch.Generator("cuda").manual_seed(seed)
    logits = make_logits(kind, rows, gen)
    x = torch.randn(rows, HIDDEN, device="cuda", generator=gen) * 0.05
    if kind == "padding":
        x[rows // 2 :] = 0
    x = x.to(torch.bfloat16)
    product = None
    if shared:
        up, w = make_shared(rows, gen)
        out = torch.full((rows + 1, HIDDEN), 7.0, dtype=torch.bfloat16, device="cuda")
        product = (up, w, out[:rows])
    got = expert_up(
        x,
        logits,
        route_table(bias, expert_map),
        weight,
        scale,
        shared=product,
        defines=defines,
    )
    if shared:
        check_shared(up, w, out[:rows])
        assert bool((out[rows] == 7).all())
    tw, ids, d, act, act_scale = reference(x, logits, bias, expert_map, weight, scale)

    assert torch.equal(got.ids, ids)
    torch.testing.assert_close(got.weights, tw, rtol=1e-6, atol=1e-7)
    slots = expert_map[ids.long()]
    assert torch.equal(got.slot_of_route, slots)
    token = torch.arange(rows, device="cuda")[:, None].expand(-1, TOP_K)
    local = slots >= 0
    order = (slots.long() * rows + token)[local].argsort()
    want = torch.full_like(slots, -1)
    want[local] = order.argsort().to(torch.int32)
    assert torch.equal(got.row_of_route, want)

    mine, theirs = got.row_of_route[local].long(), d.row_of_route[local].long()
    a, b = got.act.view(torch.uint8), act.view(torch.uint8)
    assert torch.equal(a[mine], b[theirs])
    assert torch.equal(got.act_scale[mine], act_scale[theirs])

    hist = torch.bincount(slots[local].long(), minlength=LOCAL).tolist()
    base = [sum(hist[:e]) for e in range(LOCAL)]
    tiles = got.packed_tiles.tolist()
    used = [t for t in tiles if t >= 0]
    assert tiles[len(used) :] == [-1] * (len(tiles) - len(used))
    expected = {
        (e, min(16, h - first), base[e] + first)
        for e, h in enumerate(hist)
        for first in range(0, h, 16)
    }
    assert len(used) == len(expected)
    assert {(t & 255, (t >> 8 & 15) + 1, t >> 12) for t in used} == expected
    firsts = [(t >> 8 & 15) + 1 for t in used[: sum(h > 0 for h in hist)]]
    assert firsts == sorted((min(h, 16) for h in hist if h), reverse=True)


KINDS = [
    "random",
    "ties",
    "one expert",
    "hot",
    "none local",
    "all local",
    "five full",
    "padding",
]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("rows", [1, 2, 3, 7, 8, 14, 21, 28, 31, 32])
def test_matches_separate_launches(rows, kind, weights):
    check(rows, kind, weights, seed=rows)


@pytest.mark.parametrize("rows", [7, 14, 32])
def test_random_delays(rows, weights):
    for seed in range(40):
        check(rows, KINDS[seed % len(KINDS)], weights, 100 + seed, defines=(DELAY,))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("rows", [1, 2, 3, 7, 8, 9, 14, 15, 16])
def test_with_shared_product(rows, kind, weights):
    check(rows, kind, weights, seed=50 + rows, shared=True)


@pytest.mark.parametrize("rows", [7, 14, 16])
def test_shared_product_random_delays(rows, weights):
    for seed in range(40):
        kind = KINDS[seed % len(KINDS)]
        check(rows, kind, weights, 200 + seed, defines=(DELAY,), shared=True)


def test_shared_product_has_a_limit(weights):
    with pytest.raises(AssertionError):
        check(MAX_ROWS_SHARED + 1, "random", weights, seed=0, shared=True)


def padded_step(rows: int, padding: int, fill: float, gen: torch.Generator):
    logits = make_logits("hot", rows + padding, gen)
    x = torch.randn(rows + padding, HIDDEN, device="cuda", generator=gen) * 0.05
    x[rows:] = fill
    if fill != fill:
        logits[rows:] = fill
    mask = torch.zeros(rows + padding, dtype=torch.uint8, device="cuda")
    mask[rows:] = 1
    return x.to(torch.bfloat16), logits, mask


@pytest.mark.parametrize("fill", [0.0, 1e30, torch.nan])
@pytest.mark.parametrize(
    "rows,padding", [(1, 31), (16, 16), (31, 1), (32, 0), (5, 9), (0, 32), (0, 7)]
)
def test_padding_rows_get_no_routes(rows, padding, fill, weights):
    weight, scale, expert_map, bias = weights
    gen = torch.Generator("cuda").manual_seed(rows)
    x, logits, mask = padded_step(rows, padding, fill, gen)
    table = route_table(bias, expert_map)
    shared = None
    if rows + padding <= MAX_ROWS_SHARED:
        up, w = make_shared(rows + padding, gen)
        shared = (up, w, torch.empty_like(x))
    got = expert_up(x, logits, table, weight, scale, shared=shared, padding=mask)
    assert (got.row_of_route[rows:] == -1).all()
    assert (got.slot_of_route[rows:] == -1).all()
    if shared is not None:
        check_shared(up, w, shared[2])
    if rows == 0:
        assert (got.packed_tiles == -1).all()
        return
    want = expert_up(x[:rows].contiguous(), logits[:rows].contiguous(), table, weight, scale)
    for name in ("ids", "weights", "row_of_route", "slot_of_route"):
        assert torch.equal(getattr(got, name)[:rows], getattr(want, name)), name
    n = int((want.slot_of_route >= 0).sum())
    assert torch.equal(got.act[:n].view(torch.uint8), want.act[:n].view(torch.uint8))
    assert torch.equal(got.act_scale[:n], want.act_scale[:n])
    tiles = got.packed_tiles[got.packed_tiles >= 0]
    assert torch.equal(tiles, want.packed_tiles[want.packed_tiles >= 0])


@pytest.fixture
def aiter_moe(monkeypatch):
    with monkeypatch.context() as m:
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        rocm_aiter_ops.refresh_env_variables()
        assert rocm_aiter_ops.is_fused_moe_enabled()
        yield
    rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize("rows,padding", [(16, 16), (40, 24), (130, 30), (250, 6), (270, 18), (430, 5), (0, 64)])
def test_recorded_top_8_leaves_padding_out(rows, padding, weights, aiter_moe):
    _, _, expert_map, bias = weights
    gen = torch.Generator("cuda").manual_seed(rows)
    x, logits, mask = padded_step(rows, padding, torch.nan, gen)
    logits = logits.nan_to_num(0.0)
    total = rows + padding
    seen = torch.ones_like(mask, dtype=torch.bool)
    graphs, ids = [torch.cuda.CUDAGraph() for _ in range(2)], []
    with set_forward_context(None, VllmConfig(), is_padding=seen):
        for graph, skip in zip(graphs, (False, True)):
            with torch.cuda.graph(graph):
                out = fused_topk_bias(
                    x, logits, "sigmoid", bias, TOP_K, True, skip_padding=skip
                )
            ids.append(out[1])
    seen.copy_(mask)
    for graph in graphs:
        graph.replay()
    want, ids = ids
    assert (want >= 0).all()
    assert torch.equal(ids[:rows], want[:rows]) and (ids[rows:] == -1).all()
    d = decode_dispatch(x, ids, expert_map, LOCAL)
    slots = expert_map[ids[:rows].long()]
    assert torch.equal(d.slot_of_route[:rows], slots)
    assert (d.slot_of_route[rows:] == -1).all() and (d.row_of_route[rows:] == -1).all()
    local = slots >= 0
    hist = torch.bincount(slots[local].long(), minlength=LOCAL)
    assert torch.equal(d.routing_data.expt_hist.long(), hist)
    at = d.row_of_route[:rows][local].long()
    assert torch.equal(at.sort().values, torch.arange(int(hist.sum()), device="cuda"))
    route = torch.arange(rows * TOP_K, device="cuda").view(rows, TOP_K)[local]
    assert torch.equal(d.gather_idx[at].long(), route)
    starts = hist.cumsum(0) - hist
    expert = torch.searchsorted(starts + hist, at, right=True)
    assert torch.equal(expert, slots[local].long())
    tiles = d.packed_tiles[d.packed_tiles >= 0]
    assert int(((tiles >> 8 & 15) + 1).sum()) == int(hist.sum())
