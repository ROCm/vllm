# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 experts on weights in 12.25 bits against the formulas in FP64."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1250

if not on_gfx1250():
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.muse_spark.amd import stages
from vllm.models.muse_spark.amd.ops.expert_layer_bf16_gfx1250 import (
    PackedExpertLayer,
    check_places,
    keep_packed,
    pack_experts,
)
from vllm.models.muse_spark.amd.ops.front_gfx1250 import RoutedRows

DEVICE, EPS = torch.device("cuda", 0), 1e-5
LOCAL, SIZE, TOP_K, NOBODY = 64, 4096, 8, 255
INPUT, HIDDEN = 1234, 3210
FROM_INPUT, FROM_HIDDEN = 7, 42


@pytest.fixture(scope="module")
def weights():
    gen = torch.Generator(DEVICE).manual_seed(1)
    kw = {"dtype": torch.bfloat16, "device": DEVICE, "generator": gen}
    up = torch.randn(LOCAL, SIZE, 2 * SIZE, **kw) * 0.012
    down = torch.randn(LOCAL, SIZE, SIZE, **kw) * 0.012
    up[FROM_INPUT, INPUT] *= 2.0**-60
    down[FROM_HIDDEN, HIDDEN] *= 2.0**-20
    hidden = up[FROM_HIDDEN, :, 2 * HIDDEN : 2 * HIDDEN + 2].clone()
    up[FROM_HIDDEN] = 0
    up[FROM_HIDDEN, :, 2 * HIDDEN : 2 * HIDDEN + 2] = hidden
    packed = pack_experts(up), pack_experts(down)
    assert None not in packed
    return up, down, *packed


def _rows(T: int, number: int, gen: torch.Generator) -> tuple[RoutedRows, torch.Tensor]:
    x = torch.randn(T, SIZE, device=DEVICE, generator=gen)
    picks = torch.rand(T, LOCAL, device=DEVICE, generator=gen).argsort(1)[:, :TOP_K].int()
    picks[:, 3:] = NOBODY
    picks[::2, 0] = 63
    picks[::2, 1:3] = torch.where(picks[::2, 1:3] == 63, NOBODY, picks[::2, 1:3])
    x[0], x[0, INPUT] = 0, 2.0**60
    picks[0, 0], picks[0, 1:] = FROM_INPUT, NOBODY
    if T > 1:
        picks[1, 0], picks[1, 1:] = FROM_HIDDEN, NOBODY
    if T > 2:
        picks[2] = NOBODY
    info = torch.zeros(T, 16, dtype=torch.int32, device=DEVICE)
    info[:, :2] = picks.to(torch.uint8).contiguous().view(torch.int32)
    info[:, 2] = number
    coef = torch.rand(T, TOP_K, device=DEVICE, generator=gen) + 0.1
    x = x.to(torch.bfloat16)
    return RoutedRows(x, None, picks.contiguous(), coef, info, number), x


def _formula(r: RoutedRows, up, down, factor) -> torch.Tensor:
    out = torch.zeros(len(r.picks), SIZE, dtype=torch.float64, device=DEVICE)
    for t, row in enumerate(r.picks.tolist()):
        for k, e in enumerate(row):
            if e == NOBODY:
                continue
            h = r.codes[t].double() @ up[e].double()
            act = (torch.nn.functional.silu(h[0::2]) * h[1::2]).to(torch.bfloat16)
            y = act.double() @ down[e].double() * factor.double()
            out[t] += r.coef[t, k].double() * y / (y.square().mean() + EPS).sqrt()
    return out


def test_steps_of_changing_size(weights):
    up, down, packed_up, packed_down = weights
    gen = torch.Generator(DEVICE).manual_seed(2)
    factor = 1 + 0.1 * torch.randn(SIZE, device=DEVICE, generator=gen)
    layer = PackedExpertLayer(DEVICE)
    number = 0
    for T in (8, 1, 3, 33, 64, 128, 5):
        stages.clear_tags()
        layer.new_step()
        for _ in range(2):
            number += 1
            routed, _x = _rows(T, number, gen)
            rows, held = layer(routed, packed_up, packed_down, factor, EPS, codes=True)
            want = _formula(routed, up, down, factor)
            assert (rows.tags.view(-1, 32)[:T, 0] == rows.number).all()
            error = (rows.x.double() - want).norm(dim=1)
            assert (error <= 1e-2 * want.norm(dim=1)).all(), (T, error / want.norm(dim=1))
            codes = rows.codes[: T * SIZE].view(torch.float8_e4m3fn).view(T, SIZE).double()
            scale = rows.codes[T * SIZE :].view(T, SIZE // 32).double()
            read = codes.view(T, -1, 32) * torch.exp2(scale - 127)[..., None]
            error = (read.view(T, SIZE) - want).norm(dim=1)
            assert (error <= 0.05 * want.norm(dim=1)).all(), (T, error / want.norm(dim=1))
            del held


def test_too_many_small_values_are_refused():
    weight = torch.ones(1, SIZE, SIZE, dtype=torch.bfloat16, device=DEVICE)
    weight[0, :17] = 0
    assert pack_experts(weight) is None


def test_experts_that_move_or_lie_elsewhere_are_refused(monkeypatch):
    layer = torch.nn.Module()
    kw = {"dtype": torch.bfloat16, "device": DEVICE}
    layer.w13_weight = torch.zeros(LOCAL, SIZE, 2 * SIZE, **kw)
    layer.w2_weight = torch.zeros(LOCAL, SIZE, SIZE, **kw)
    monkeypatch.setenv("VLLM_MUSE_PACKED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_MUSE_MOVES", "1")
    keep_packed(layer)
    assert layer.packed_experts is None
    monkeypatch.setenv("VLLM_MUSE_MOVES", "0")
    keep_packed(layer)
    assert layer.packed_experts is not None
    places = torch.full((256, 2), -1, dtype=torch.int32)
    places[:LOCAL, 1] = torch.arange(LOCAL)
    check_places(layer, places)
    places[100, 1] = LOCAL
    with pytest.raises(ValueError):
        check_places(layer, places)
