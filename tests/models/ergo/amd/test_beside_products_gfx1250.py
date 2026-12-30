# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Router and the shared experts' matrices beside other launches: every row against fp64, with
nothing read or written behind the rows."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.ergo.amd.ops.gemm_gfx1250 import MAX_ROWS_BESIDE, decode_gemm
from vllm.models.ergo.amd.ops.row_tiles_gfx1250 import MAX_ROWS, SharedDown, SharedUp

PAD = 16
NO_TAGS = SimpleNamespace(gate_of=lambda x: None)


def matrix(columns, inner):
    gen = torch.Generator("cuda").manual_seed(0)
    w = torch.randn(columns, inner, device="cuda", generator=gen) * 0.02
    return w.to(torch.bfloat16)


def check(product, w, rows, dtype, tolerance, act=lambda v: v, **kwargs):
    gen = torch.Generator("cuda").manual_seed(rows)
    x = torch.randn(rows + PAD, w.shape[1], device="cuda", generator=gen)
    x *= torch.exp2(torch.randint(-6, 7, (rows + PAD, 1), device="cuda", generator=gen))
    x[rows:] = float("nan")
    x = x.to(torch.bfloat16)[:rows]
    room = torch.empty(rows + PAD, w.shape[0], dtype=dtype, device="cuda")
    room.fill_(float("nan"))
    assert product.serves(x)
    product(x, y=room[:rows], beside=True, **kwargs)
    want = act(x.double() @ w.double().t())
    off = (room[:rows].double() - want).norm(dim=1) / want.norm(dim=1)
    assert off.max().item() < tolerance
    assert room[rows:].isnan().all()


@pytest.mark.parametrize("rows", [33, 72, 73, 112, 129, 224, 255, 257, 336, MAX_ROWS])
def test_shared_down(rows):
    w = matrix(8192, 2048)
    check(SharedDown(w, NO_TAGS), w, rows, torch.bfloat16, 2.2e-3)


@pytest.mark.parametrize("rows", [33, 72, 73, 112, 129, 224, 255, 257, 336, MAX_ROWS_BESIDE])
def test_router(rows):
    w = matrix(256, 8192)
    router = decode_gemm(w, NO_TAGS, MAX_ROWS_BESIDE)
    check(router, w, rows, torch.float32, 1e-5, fp32=True)


@pytest.mark.parametrize("rows", [33, 48, 49, 65, 73, 112, 128, 129, 144, 145, 224, 255, 256, 257, 336, 448])
def test_shared_up(rows):
    w = matrix(2048, 8192)
    up = SharedUp(w, NO_TAGS)

    def product(x, y, beside):
        up.add(up.parts(x), y, beside=False)

    product.serves = up.serves
    check(product, w, rows, torch.bfloat16, 2.4e-3, act=lambda v: v.clamp(min=0) ** 2)


def with_late_rows(rows, launch):
    number = 7
    tags = torch.full((rows * 32,), number - 2, dtype=torch.int32, device="cuda")
    tags[: rows // 2 * 32] = number + 2
    gen = torch.Generator("cuda").manual_seed(1)
    source = torch.randn(rows, 8192, device="cuda", generator=gen).to(torch.bfloat16)
    x = torch.full_like(source, float("nan"))
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    out = launch(x, SimpleNamespace(gate_of=lambda x: (tags, number, None)))
    with torch.cuda.stream(side):
        for row in torch.randperm(rows).tolist():
            x[row] = source[row]
            tags[row * 32] = number
    side.synchronize()
    return source, out


@pytest.mark.parametrize("rows", [129, 144, 145, 256, 257, 448])
def test_router_waits_for_the_tag_of_every_row(rows):
    w = matrix(256, 8192)

    def launch(x, exchange):
        return decode_gemm(w, exchange, MAX_ROWS_BESIDE)(x, fp32=True)

    source, got = with_late_rows(rows, launch)
    assert torch.equal(got, launch(source, NO_TAGS))


@pytest.mark.parametrize("rows", [56, 128, 256, 448])
def test_shared_up_waits_for_the_tag_of_every_row(rows):
    w = matrix(2048, 8192)
    source, parts = with_late_rows(rows, lambda x, exchange: SharedUp(w, exchange).parts(x))
    y = source.new_empty(rows, 2048)
    SharedUp(w, NO_TAGS).add(parts, y, beside=False)
    want = (source.double() @ w.double().t()).clamp(min=0) ** 2
    assert ((y.double() - want).norm(dim=1) / want.norm(dim=1)).max().item() < 2.4e-3


@pytest.mark.parametrize("rows", [16, 17, 31, 32])
def test_small_shared_up_waits_for_the_tag_of_every_row(rows):
    w = matrix(2048, 8192)

    def launch(x, exchange):
        return decode_gemm(w, exchange)(x, relu2=True)

    source, got = with_late_rows(rows, launch)
    want = (source.double() @ w.double().t()).clamp(min=0) ** 2
    assert ((got.double() - want).norm(dim=1) / want.norm(dim=1)).max().item() < 2.4e-3


def test_held_weights_come_when_the_early_part_is_gone_again():
    w, rows = matrix(2048, 8192), 7
    part = torch.full((rows, 1 << 15), -1, dtype=torch.int32, device="cuda")
    tags = torch.zeros(rows * 32, dtype=torch.int32, device="cuda")
    up = decode_gemm(w, SimpleNamespace(gate_of=lambda x: tags))
    gen = torch.Generator("cuda").manual_seed(2)
    x = torch.randn(rows, 8192, device="cuda", generator=gen).to(torch.bfloat16)
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    got = up(x, relu2=True, hold=part.data_ptr())
    ended = torch.cuda.Event()
    ended.record()
    with torch.cuda.stream(side):
        part[::2] = 0
        side.synchronize()
        assert not ended.query()
        tags.fill_(1)
    ended.synchronize()
    want = (x.double() @ w.double().t()).clamp(min=0) ** 2
    assert ((got.double() - want).norm(dim=1) / want.norm(dim=1)).max().item() < 2.4e-3
