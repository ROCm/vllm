# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert weights laid out by die: the order, the look at an allocation, and that kernels give the
same bits from both orders."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.model_executor.layers.fused_moe import rocm_near_memory_gfx1250 as near
from vllm.model_executor.layers.fused_moe.rocm_moe_down_gfx1250 import DownRows, down

from .test_expert_down_gfx1250 import make, rand

EXPERTS, MB = 64, 1 << 20


def new(gen):
    torch.cuda.empty_cache()
    return rand(gen, 0, 256, EXPERTS * near.PER_EXPERT)


@pytest.mark.parametrize("expert", [0, 1, 3, 4, 5, 7, 8, 63])
def test_order(expert):
    gen = torch.Generator("cuda").manual_seed(expert)
    plain = rand(gen, 0, 256, near.PER_EXPERT)
    up, down_ = plain.clone(), plain.clone()
    near.pack_up_(up, expert)
    near.pack_down_(down_, expert)
    assert torch.equal(near.unpack_up(up, expert), plain)
    assert torch.equal(near.unpack_down(down_, expert), plain)
    c, b, v = torch.randint(0, 4096, (3, 5000), device="cuda", generator=gen)
    s = torch.randint(0, 16, (5000,), device="cuda", generator=gen)

    def place(rest, half):
        die = near.die_of(expert * near.PER_EXPERT + rest) ^ half
        return rest | die << 14

    at = (c >> 8 & 7) << 21 | (b >> 8) << 17 | (c >> 6 & 3) << 15
    at |= (b >> 7 & 1) << 13 | (c >> 1 & 31) << 8 | (c & 1) << 7 | b & 127
    at = place(at, c >> 11)
    assert torch.equal(up[at], plain[c * 4096 + b])
    assert torch.equal(near.die_of(expert * near.PER_EXPERT + at), c >> 11)
    at = place((s & 7) << 21 | (v >> 6) << 15 | (v & 63) << 8 | b & 255, s >> 3)
    assert torch.equal(down_[at], plain[(s << 20) + (v << 8) + (b & 255)])
    assert torch.equal(near.die_of(expert * near.PER_EXPERT + at), s >> 3)


def test_moved_expert():
    gen = torch.Generator("cuda").manual_seed(1)
    plain = rand(gen, 0, 256, near.PER_EXPERT)
    for pack in (near.pack_up_, near.pack_down_):
        a, b, c = plain.clone(), plain.clone(), plain.clone()
        pack(a, 2), pack(b, 6), pack(c, 11)
        assert torch.equal(a, c)
        pairs = a.view(-1, 2, near.BLOCK)
        assert torch.equal(pairs.flip(1).flatten(), b)


def test_look_at_an_allocation(monkeypatch):
    gen = torch.Generator("cuda").manual_seed(2)
    weight = new(gen)
    assert near.follows_rule(weight)
    real = near.die_of
    monkeypatch.setattr(near, "die_of", lambda x: real(x + near.BLOCK))
    assert not near.follows_rule(weight)
    monkeypatch.undo()
    assert not near.follows_rule(weight[near.BLOCK :])
    assert not near.follows_rule(weight[: 64 * MB])
    monkeypatch.setenv("VLLM_ERGO_NEAR_WEIGHTS", "0")
    assert not near.follows_rule(weight)


@pytest.mark.parametrize("tiles,rows,live", [(20, 8, 0.2), (90, 16, 0.3), (300, 16, 1.0)])
def test_down(tiles, rows, live):
    gen = torch.Generator("cuda").manual_seed(3)
    values = new(gen)
    scales = rand(gen, 118, 122, EXPERTS, 16, 16, 512, 8)
    act, scale, table = make(gen, list(range(0, EXPERTS, 3)), tiles, rows, live)
    shape = (EXPERTS, 16, 4096, 256)
    y, squares = down(act, scale, DownRows(values.view(shape), scales), table)
    for e in range(EXPERTS):
        near.pack_down_(values[e * near.PER_EXPERT :][: near.PER_EXPERT], e)
    halves = torch.cat((scale[:, :64], scale[:, 64:])).view_as(scale)
    weight = DownRows(values.view(shape), scales, near=True)
    y2, squares2 = down(act, halves, weight, table)
    assert torch.equal(y, y2) and torch.equal(squares, squares2)


@pytest.mark.parametrize("all_local", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 7, 8, 16, 17, 28, 32])
def test_front(rows, all_local):
    from vllm.models.ergo.amd.ops.expert_up_gfx1250 import expert_up, route_table

    gen = torch.Generator("cuda").manual_seed(rows)
    up = new(gen)
    up_scale = rand(gen, 118, 122, EXPERTS, 128, 64, 32, 4)
    values, scales = new(gen).view(EXPERTS, 16, 4096, 256), rand(gen, 118, 122, EXPERTS, 16, 16, 512, 8)
    expert_map = torch.full((256,), -1, dtype=torch.int32, device="cuda")
    expert_map[64:128] = torch.arange(64, dtype=torch.int32, device="cuda")
    table = route_table(torch.zeros(256, device="cuda"), expert_map)
    x = (torch.randn(rows, 8192, device="cuda", generator=gen) * 0.05).bfloat16()
    logits = torch.randn(rows, 256, device="cuda", generator=gen)
    if all_local:
        logits[:, :64] = logits[:, 128:] = -20
    else:
        logits[:, 64:80] += 2
    out = []
    for by_die in (False, True):
        if by_die:
            for e in range(EXPERTS):
                near.pack_up_(up[e * near.PER_EXPERT :][: near.PER_EXPERT], e)
                near.pack_down_(values[e].flatten(), e)
        got = expert_up(x, logits, table, up, up_scale, near=by_die)
        act, act_scale = got.act, got.act_scale
        weight = DownRows(values, scales, near=by_die)
        y, _ = down(act, act_scale, weight, got.packed_tiles)
        n = int((got.row_of_route >= 0).sum())
        if by_die:
            act_scale = torch.cat(act_scale.view(2, -1, 64).unbind(), 1)
        out.append((n, act[:n].view(torch.uint8), act_scale[:n], y[:n]))
    (n, *plain), (m, *moved) = out
    assert n == m > 0
    assert all(torch.equal(a, b) for a, b in zip(plain, moved))


@pytest.fixture(scope="module")
def layers():
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
        AiterTritonMxfp4Mxfp8Experts as Experts,
    )

    out = []
    for wish in ("0", "1"):
        gen = torch.Generator("cuda").manual_seed(4)
        torch.cuda.empty_cache()
        layer = torch.nn.Module()
        shapes = {
            "w13_weight": (EXPERTS, 4096, 4096),
            "w2_weight": (EXPERTS, 8192, 2048),
            "w13_weight_scale": (EXPERTS, 4096, 256),
            "w2_weight_scale": (EXPERTS, 8192, 128),
        }
        for name, shape in shapes.items():
            span = (118, 122) if "scale" in name else (0, 256)
            value = torch.nn.Parameter(rand(gen, *span, *shape), requires_grad=False)
            layer.register_parameter(name, value)
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("VLLM_ERGO_NEAR_WEIGHTS", wish)
            weights = [getattr(layer, name) for name in shapes]
            w1, w2, p1, p2, *_ = Experts.prepare_mxfp4_weights(
                layer, *weights, None, None, None
            )
        assert w2.near == (wish == "1")
        experts = object.__new__(Experts)
        experts.quant_config = SimpleNamespace(w1_precision=p1, w2_precision=p2)
        out.append((layer, w1, w2, experts))
    return out


@pytest.mark.parametrize("skip_rows", [True, False])
@pytest.mark.parametrize("tokens", [33, 60, 168, 252, 448, 449, 700, 1500, 3000, 8192])
def test_experts(layers, tokens, skip_rows, monkeypatch):
    from vllm.model_executor.layers.fused_moe import rocm_moe_down_gfx1250 as row_skip
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    if not skip_rows:
        monkeypatch.setattr(row_skip, "serves", lambda n: False)
    gen = torch.Generator("cuda").manual_seed(tokens)
    x = torch.randn(tokens, 8192, device="cuda", generator=gen).bfloat16()
    odds = torch.rand(256, device="cuda", generator=gen) ** 3
    odds[::17] = 0
    ids = torch.multinomial(odds.expand(tokens, -1), 8, generator=gen).int()
    ids[-1] = -1
    expert_map = torch.full((256,), -1, dtype=torch.int32, device="cuda")
    expert_map[64:128] = torch.arange(64, dtype=torch.int32, device="cuda")
    weights = torch.rand(tokens, 8, device="cuda", generator=gen)
    results = []
    for _, w1, w2, experts in layers:
        got = []
        experts.post_gemm2_hook = lambda u, out, got=got: got.append(u)
        experts.pre_dispatch_hook = experts.beside_gemm2_hook = None
        output = torch.empty_like(x)
        kind = MoEActivation.RELU2_NO_MUL
        nothing = (None,) * 6
        call = (weights, ids, kind, 256, expert_map, *nothing[:4], None, False)
        experts.apply(output, x, w1, w2, *call)
        row = got[0].expanded_idx_to_permuted_idx.view(-1).long()
        mine = (expert_map[ids.clamp(min=0).long()] >= 0) & (ids >= 0)
        results.append(got[0].gemm2_permuted[row[mine.view(-1)]].float())
    a, b = results
    assert a.shape[0] > 0 and bool(a.isfinite().all())
    if skip_rows and row_skip.serves(tokens):
        assert float((a - b).norm() / a.norm()) < 4e-3
    else:
        assert torch.equal(a, b)


def test_sample(layers):
    (*_, plain, _), (_, w1, w2, experts) = layers
    assert plain.sample is None
    sample = w2.sample
    e = sample.expert
    ids = torch.arange(64 * 8, dtype=torch.int32, device="cuda").view(64, 8) % 256
    slots = torch.full((256,), -1, dtype=torch.int32, device="cuda")
    slots[:EXPERTS] = torch.arange(EXPERTS, dtype=torch.int32, device="cuda")
    x = sample.x.expand(64, -1).contiguous()

    def rows():
        got = []
        experts.post_gemm2_hook = lambda made, out: got.append(made)
        experts.pre_dispatch_hook = experts.beside_gemm2_hook = None
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        call = (torch.ones(64, 8, device="cuda"), ids, MoEActivation.RELU2_NO_MUL, 256)
        experts.apply(torch.empty_like(x), x, w1, w2, *call, slots, *(None,) * 5, False)
        row = got[0].expanded_idx_to_permuted_idx.view(-1)[ids.view(-1) == e]
        return got[0].gemm2_permuted[row.long()]

    near.check_sample(sample, "decode", rows())
    place = w2.values[e].flatten()
    near.pack_down_(place, e)
    try:
        with pytest.raises(RuntimeError, match="by die"):
            near.check_sample(sample, "decode", rows())
    finally:
        place.copy_(near.unpack_down(place.clone(), e))
