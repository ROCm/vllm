# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's whole experts on gfx1250: the parts of four ranks add up to the model's sum over
the experts, from the formulas."""

import types

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1250

if not on_gfx1250():
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
    _aiter_raw,
    shuffle_w4a4_moe_weights,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import _swizzle_mxfp4
from vllm.models.muse_spark.amd.ops import experts_gfx1250 as ex

DEVICE, BF16 = "cuda", torch.bfloat16
RANKS, EXPERTS, TOP_K, SIZE = 4, 32, 8, 1024
EPS, POST_EPS = 1e-5, 1e-8
VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def mxfp4(x):
    b = x.float().reshape(*x.shape[:-1], -1, 32)
    top = b.abs().amax(-1, True).view(torch.int32)
    s = torch.exp2((((top + 0x200000) >> 23 & 0xFF) - 2).clamp(0, 254).float() - 127)
    a = (b / s).abs()
    q = torch.where(a < 2, torch.round(a * 2) / 2, torch.round(a))
    q = torch.where(a >= 4, torch.round(a / 2) * 2, q).clamp(max=6)
    return (torch.sign(b) * q * s).reshape(x.shape)


def bf16_experts(gen):
    w = torch.randn(EXPERTS, 3, SIZE, SIZE, device=DEVICE, generator=gen) * 0.03
    w = w.to(BF16)

    def rank(slots):
        gate_up = w[slots, :2].transpose(1, 2).reshape(len(slots), 2 * SIZE, SIZE)
        parts = gate_up, w[slots, 2]
        return ex.Experts(*(p.transpose(1, 2).contiguous() for p in parts))

    return w.float(), rank


def mxfp4_experts(gen):
    shape = EXPERTS, 3, SIZE
    kw = {"dtype": torch.uint8, "device": DEVICE, "generator": gen}
    codes = torch.randint(0, 256, (*shape, SIZE // 2), **kw)
    scale = torch.randint(117, 121, (*shape, SIZE // 32), **kw)
    table = torch.cat((VALUES, -VALUES)).to(DEVICE)
    pairs = torch.stack((table[(codes & 15).long()], table[(codes >> 4).long()]), -1)
    factor = torch.exp2(scale.float() - 127).repeat_interleave(32, -1)

    def rank(slots):
        def joined(t):
            return t[slots, :2].transpose(1, 2).reshape(len(slots), 2 * SIZE, -1)

        layer = torch.nn.Module()
        for name, t in ("w13_weight", joined(codes)), ("w2_weight", codes[slots, 2]):
            t = torch.nn.Parameter(t.transpose(1, 2), requires_grad=False)
            layer.register_parameter(name, t)
        shuffle_w4a4_moe_weights(layer)
        scales = [
            _aiter_raw(_swizzle_mxfp4(c.contiguous(), s.contiguous(), 4)[2])
            for c, s in (
                (joined(codes), joined(scale)),
                (codes[slots, 2], scale[slots, 2]),
            )
        ]
        return ex.Experts(layer.w13_weight.data, layer.w2_weight.data, *scales)

    return pairs.flatten(-2) * factor, rank


@pytest.mark.parametrize("four_bit", [False, True])
@pytest.mark.parametrize("rows, nobody", [(1, 0), (8, 0), (57, 9), (128, 0)])
def test_parts_of_all_ranks(four_bit, rows, nobody):
    gen = torch.Generator(DEVICE).manual_seed(rows)

    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, generator=gen)

    weights, rank = (mxfp4_experts if four_bit else bf16_experts)(gen)
    partials, bias = rand(4, rows, EXPERTS), 0.1 * rand(EXPERTS)
    pooled, pre, post = rand(rows, SIZE).to(BF16), 0.1 * rand(SIZE), 0.1 * rand(SIZE)
    norm = types.SimpleNamespace(
        weight=post,
        has_weight=True,
        variance_epsilon=POST_EPS,
        fused_gain_center=1.0,
        applies_weight_before_norm=True,
    )
    real = torch.tensor([rows - nobody], dtype=torch.int32, device=DEVICE)
    owners = torch.randperm(EXPERTS, device=DEVICE, generator=gen).chunk(RANKS)
    total = torch.zeros(rows, SIZE, device=DEVICE)
    for slots in owners:
        place = torch.full((EXPERTS,), -1, dtype=torch.int32, device=DEVICE)
        place[slots] = torch.arange(len(slots), dtype=torch.int32, device=DEVICE)
        experts = rank(slots)
        x, scale, picked, order = ex.route_and_quantize(
            *(partials, bias, TOP_K, 1.0, None, 1e-15, pooled, pre, EPS, 1.0, False),
            *(place, len(slots)),
            quantize=four_bit,
            real=real,
        )
        out = ex.expert_routes(x, scale, order, experts)
        n = int(order.routing_data.expt_data.hist.sum())
        out[n:] = float("nan")
        part = ex.norm_and_sum(out, order.row_of_route, picked.coef, norm)
        again = ex.sort_routes(picked, place, len(slots))
        out = ex.expert_routes(x, scale, again, experts)
        other = ex.norm_and_sum(out, again.row_of_route, picked.coef, norm)
        assert (part - other).norm() <= 0.01 * part.norm()
        total += part.float()

    score = torch.sigmoid(partials.sum(0))
    picks = (score + bias).topk(TOP_K, -1).indices
    coef = score.gather(1, picks)
    coef = coef / (coef.sum(-1, True) + 1e-15)
    x = (rms(pooled.float(), EPS) * (1 + pre)).to(BF16)
    x = mxfp4(x) if four_bit else x.float()
    want = torch.zeros_like(total)
    for k in range(TOP_K):
        gate, up, down = weights[picks[:, k]].unbind(1)
        h = torch.einsum("rnk,rk->rn", gate, x), torch.einsum("rnk,rk->rn", up, x)
        h = (F.silu(h[0]) * h[1]).to(BF16)
        h = mxfp4(h) if four_bit else h.float()
        y = torch.einsum("rnk,rk->rn", down, h)
        want += rms(y * (1 + post), POST_EPS) * coef[:, k : k + 1]
    want[rows - nobody :] = 0
    assert (picked.picks[rows - nobody :] == -1).all()
    assert (total[rows - nobody :] == 0).all()
    assert (total - want).norm() <= (0.08 if four_bit else 0.01) * want.norm()
