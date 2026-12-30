# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared expert with MXFP8 weights at decode and prefill sizes against the fp64 product of
the same rounded values."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.kernels.linear.mxfp8.aiter import AiterFlyDSLMxfp8LinearKernel
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quant_dequant,
    mxfp8_e4m3_quantize,
)
from vllm.models.ergo.amd.ops import expert_up_gfx1250 as front
from vllm.models.ergo.amd.ops import shared_fp8_gfx1250 as fp8

if not rocm_aiter_ops.is_mxfp8_bpreshuffle_gemm_tuned(2048, 8192):
    pytest.skip("AITER has no tuned rows for the shapes", allow_module_level=True)


def layer(gen, columns, inputs):
    w = torch.randn(columns, inputs, device="cuda", generator=gen).mul_(0.02)
    w = w.to(torch.bfloat16)
    codes, scale = mxfp8_e4m3_quantize(w)
    m = torch.nn.Module()
    m.exact = mxfp8_e4m3_quant_dequant(w).double()
    m.weight = torch.nn.Parameter(codes, requires_grad=False)
    m.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    kernel = AiterFlyDSLMxfp8LinearKernel.__new__(AiterFlyDSLMxfp8LinearKernel)
    kernel.process_weights_after_loading(m)
    m.quant_method = SimpleNamespace(kernel=kernel)
    return m


def one_layer(seed):
    gen = torch.Generator("cuda").manual_seed(seed)
    up, down = layer(gen, 2048, 8192), layer(gen, 8192, 2048)
    assert fp8.SharedMxfp8.blocker(up, down) is None
    comm = SimpleNamespace(gate_of=lambda x: None)
    s = fp8.SharedMxfp8(up, down)
    s.exact = up.exact, down.exact
    return s, fp8.SharedUp(s, comm), fp8.SharedDown(s, comm)


@pytest.fixture(scope="module")
def layers():
    return one_layer(0), one_layer(1)


@pytest.fixture(scope="module")
def shared(layers):
    return layers[0]


def error(y, exact):
    return ((y.double() - exact).norm(dim=1) / exact.norm(dim=1)).max().item()


def inputs(rows, columns):
    gen = torch.Generator("cuda").manual_seed(rows)
    x = torch.randn(rows, columns, device="cuda", generator=gen)
    size = torch.randint(-6, 6, (rows, 1), device="cuda", generator=gen)
    return (x * torch.exp2(size.float())).to(torch.bfloat16)


def product(x, exact):
    return mxfp8_e4m3_quant_dequant(x).double() @ exact.T


@pytest.mark.parametrize("rows", [1, 7, 16, 17, 21, 28, 31, 32])
def test_small_steps(shared, rows):
    s, up, _ = shared
    x = inputs(rows, 8192)
    act = up(x)
    assert error(act, product(x, s.exact[0]).clamp(min=0).square()) < 4e-3
    if rows > front.MAX_ROWS_SHARED:
        return
    w = torch.zeros(64, 4096, 4096, dtype=torch.uint8, device="cuda")
    w_scale = torch.full((64, 128, 64, 32, 4), 120, dtype=torch.uint8, device="cuda")
    slots = torch.arange(256, device="cuda")
    table = front.route_table(
        torch.zeros(256, device="cuda"), torch.where(slots < 64, slots, -1)
    )
    logits = inputs(rows, 256).float()
    y = torch.empty(rows, 8192, dtype=torch.bfloat16, device="cuda")
    down = s.down_weight
    args = (x, logits, table, w, w_scale)
    out = front.expert_up(*args, shared=(act, down.codes, down.scales, y))
    assert error(y, product(act, s.exact[1])) < 3e-3
    alone = front.expert_up(*args)
    for name in ("weights", "ids", "row_of_route", "slot_of_route", "packed_tiles"):
        assert torch.equal(getattr(out, name), getattr(alone, name)), name


@pytest.mark.parametrize("rows", [1, 33, 47, 48, 77, 128, 256, 433, 448])
def test_second_product_beside_a_launch(shared, rows):
    s, _, down = shared
    x = inputs(rows, 2048)
    guard = torch.full((rows + 1, 8192), 7.0, dtype=torch.bfloat16, device="cuda")
    down(x, y=guard[:rows])
    assert error(guard[:rows], product(x, s.exact[1])) < 3e-3
    assert (guard[rows] == 7).all()


def total(parts, rows):
    if parts.dim() == 4:
        groups, n, tiles, _ = parts.shape
        x = parts.view(groups, n, tiles, 8, 2, 2, 16, 4)
        x = x.permute(1, 2, 6, 0, 3, 5, 4, 7).reshape(n, tiles * 16, 2048)[:, :rows]
    else:
        x = parts
    while len(x) > 1:
        x = x[::2] + x[1::2]
    return x[0]


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("rows", [33, 47, 48, 77, 104, 105, 128, 168, 169, 232, 255, 256, 257, 289, 417, 433, 448])
def test_first_product_in_two_launches(shared, rows, marked):
    s, *_ = shared
    x = inputs(rows, 8192)
    tags = torch.full((rows * 32,), 5, dtype=torch.int32, device="cuda")
    up = fp8.SharedUpParts(s, SimpleNamespace(gate_of=lambda x: (tags, 5, None) if marked else None))
    assert up.serves(x)
    torch.cuda.synchronize()
    parts = up.parts(x)
    of, taken = up.take_codes()
    assert of is x and up.codes is None
    for ours, reference in zip(taken, fp8.quantize(x), strict=True):
        assert ours.shape == reference.shape
        same = ours.view(torch.uint8) == reference.view(torch.uint8)
        assert same.float().mean() > 0.9999
    exact = product(x, s.exact[0])
    raw = total(parts, rows)
    assert error(raw, exact) < 3e-3
    guard = torch.full((rows + 1, fp8.PACKED), 7, dtype=torch.uint8, device="cuda")
    act = guard[:rows]
    up.add(parts, act, beside=False)
    assert (guard[rows] == 7).all()
    raw = raw.clamp(min=0)
    raw = (raw * raw).to(torch.bfloat16)
    codes, scales = fp8.quantize(raw)
    act = act.reshape(-1)
    assert torch.equal(act[: rows * 2048], codes.view(torch.uint8).reshape(-1))
    ours = act[rows * 2048 :].view(rows, 256)[:, :64]
    assert torch.equal(ours, scales.view(torch.uint8).view(rows, 64))
    y = torch.full((rows + 1, 8192), 7.0, dtype=torch.bfloat16, device="cuda")
    fp8.SharedDown(s, None)(guard[:rows], y=y[:rows])
    assert error(y[:rows], product(raw, s.exact[1])) < 3e-3
    assert (y[rows] == 7).all()


@pytest.mark.parametrize("rows", [3, 100, 257, 449, 640, 1500, 3101, 5001, 7600, 16384])
def test_large_steps(layers, rows):
    s, other = layers[0][0], layers[1][0]
    x = inputs(rows, 8192)
    raw = s.product(*fp8.quantize(x), s.up_weight, x.new_empty(rows, 2048))
    assert error(raw, product(x, s.exact[0])) < 3e-3
    act = raw.clamp(min=0) * raw.clamp(min=0)
    (codes, scales), reference = fp8.relu2_mxfp8(raw), fp8.quantize(act)
    codes = codes.view(torch.uint8).view(-1, 16, 2, 128).transpose(1, 2).reshape(-1, 2048)
    for a, b in zip((codes[:rows], scales), reference, strict=True):
        same = a.view(torch.uint8) == b.view(torch.uint8)
        assert same.float().mean() > 0.999
    assert error(s(x), product(act, s.exact[1])) < 3e-3
    raw = other.product(*fp8.quantize(x), other.up_weight, x.new_empty(rows, 2048))
    act = raw.clamp(min=0) * raw.clamp(min=0)
    y = torch.empty(rows, 8192, dtype=torch.bfloat16, device="cuda")
    assert error(other(x, fp8.quantize(x), y), product(act, other.exact[1])) < 3e-3


def late(rows, launch, held=None):
    tags = torch.full((rows * 32,), 5, dtype=torch.int32, device="cuda")
    tags[: rows // 2 * 32] = 9
    source = inputs(rows, 8192)
    x = torch.full_like(source, float("nan"))
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    out = launch(x, SimpleNamespace(gate_of=lambda x: (tags, 7, None)))
    with torch.cuda.stream(side):
        for row in torch.randperm(rows).tolist():
            if held is not None and row % 2:
                held[row] = 0
            x[row] = source[row]
            tags[row * 32] = 7
    side.synchronize()
    return source, out


@pytest.mark.parametrize("hold", [False, True])
@pytest.mark.parametrize("rows", [7, 16, 17, 28, 32])
def test_small_first_product_waits_for_every_row(shared, rows, hold):
    if hold and rows > 16:
        pytest.skip("only a step of one tile of rows holds its weights back")
    if 16 < rows < fp8.SharedUp.WIDE_FROM:
        pytest.skip("256 groups hold every unit: the copies of the late rows would get none")
    s, *_ = shared
    part = torch.full((rows, 1 << 15), -1, dtype=torch.int32, device="cuda")
    at = part.data_ptr() if hold else 0
    x, y = late(rows, lambda x, comm: fp8.SharedUp(s, comm)(x, hold=at), part if hold else None)
    assert error(y, product(x, s.exact[0]).clamp(min=0).square()) < 4e-3


@pytest.mark.parametrize("rows", [33, 100, 256, 448])
def test_first_product_waits_for_every_row(shared, rows):
    s, *_ = shared
    x, parts = late(rows, lambda x, comm: fp8.SharedUpParts(s, comm).parts(x))
    assert error(total(parts, rows), product(x, s.exact[0])) < 3e-3


@pytest.mark.parametrize("rows", [33, 250, 448])
def test_layers_behind_one_another(layers, rows):
    x = inputs(rows, 8192)

    def step(s, down, y):
        up = fp8.SharedUpParts(s, SimpleNamespace(gate_of=lambda x: None))
        parts = up.parts(x)
        act = up.empty(parts, rows)
        up.add(parts, act, beside=False)
        down(act, y=y)

    rooms = torch.empty(2, 8, rows, 8192, dtype=torch.bfloat16, device="cuda")
    for (s, _, down), room in zip(layers, rooms, strict=True):
        step(s, down, room[0])
        torch.cuda.synchronize()
    for i in range(1, 8):
        for (s, _, down), room in zip(layers, rooms, strict=True):
            step(s, down, room[i])
    for room in rooms:
        assert all(torch.equal(room[0], y) for y in room[1:])
    assert not torch.equal(rooms[0, 0], rooms[1, 0])


def test_all_layers_in_one_block():
    gen = torch.Generator("cuda").manual_seed(5)
    pairs = [(layer(gen, 2048, 8192), layer(gen, 8192, 2048)) for _ in range(5)]
    alone = [fp8.SharedMxfp8(*pair) for pair in pairs]
    before = [(w.codes, w.scales) for s in alone for w in (s.up_weight, s.down_weight)]
    block = fp8.WeightBlock(len(pairs))
    moved = [fp8.SharedMxfp8(*pair, block) for pair in pairs]
    weights = [w for s in moved for w in (s.up_weight, s.down_weight)]
    assert block.used == block.size >= 1 << 27
    start = block.block.data_ptr()
    for (codes, scales), w in zip(before, weights, strict=True):
        assert torch.equal(codes, w.codes) and torch.equal(scales, w.scales)
        for x in (w.codes, w.scales):
            assert 0 <= x.data_ptr() - start < block.size
            assert (x.data_ptr() - start) % (1 << 15) == 0
    up, down = pairs[0]
    assert up.weight.data_ptr() == weights[0].codes.data_ptr()
    at = weights[0].codes.data_ptr(), weights[0].scales.data_ptr()
    up.weight.data.copy_(pairs[1][0].weight.data)
    up.weight_scale.data.copy_(pairs[1][0].weight_scale.data)
    moved[0].refill(up, down)
    assert at == (weights[0].codes.data_ptr(), weights[0].scales.data_ptr())
    assert torch.equal(weights[0].codes, weights[2].codes)
    assert torch.equal(weights[0].scales, weights[2].scales)
    up.weight.data = up.weight.data.clone()
    with pytest.raises(RuntimeError, match="moved"):
        moved[0].refill(up, down)


@pytest.mark.parametrize("noted, rows", [(450, 511), (601, 1200), (1200, 700), (3000, 3999), (16384, 13001)])
@pytest.mark.parametrize("pairs", [False, True])
def test_a_launch_noted_at_one_size_serves_others(layers, noted, rows, pairs):
    first, other = layers[0][0], layers[1][0]
    kept, results = fp8._Product(), []
    for product, sizes in ((kept, (noted, noted, rows)), (fp8._Product(), (rows,))):
        for i, n in enumerate(sizes):
            s = first if i < 2 and product is kept else other
            x = inputs(n, 2048 if pairs else 8192)
            w = s.down_weight if pairs else s.up_weight
            codes = fp8.relu2_mxfp8(x) if pairs else fp8.quantize(x)
            y = torch.full((n + 1, w.columns), 7.0, dtype=torch.bfloat16, device="cuda")
            product(*codes, w, y[:n], pairs=pairs)
            assert (y[n] == 7).all()
        results.append(y)
    assert len(kept._sizes) == 2
    assert torch.equal(*results)


@pytest.mark.parametrize("rows", [257, 1025, 3101, 7601])
def test_the_half_pair_behind_an_odd_row_says_nothing(shared, rows):
    s, *_ = shared
    raw = inputs(rows, 2048)
    codes, scales = fp8.relu2_mxfp8(raw)
    pairs = codes.view(torch.uint8).view(-1, 16, 2, 128)
    out = []
    for junk in (0x7F, 0):
        pairs[-1, :, 1] = junk
        y = torch.full((rows + 1, 8192), 7.0, dtype=torch.bfloat16, device="cuda")
        s.product(codes, scales, s.down_weight, y[:rows], pairs=True)
        assert (y[rows] == 7).all()
        out.append(y)
    assert torch.equal(*out)
    act = raw.clamp(min=0) * raw.clamp(min=0)
    assert error(out[0][:rows], product(act, s.exact[1])) < 3e-3
