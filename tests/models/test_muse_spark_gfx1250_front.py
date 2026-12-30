# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's experts' front on gfx1250 against the formulas: picks, their weights, tables and
`silu(gate x) * (up x)` in MXFP4."""

import ctypes
import struct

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
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import _swizzle_mxfp4
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.muse_spark.amd.ops.front_gfx1250 import (
    EXPERTS,
    HIDDEN,
    LOCAL_EXPERTS,
    SIZE,
    TOP_K,
    Front,
    _launch,
    route_table,
)
from vllm.models.muse_spark.amd.ops.near_weights_gfx1250 import UP, block_order
from vllm.models.muse_spark.amd.ops.router_bf16x3 import split_fp32_to_bf16x3

DEVICE, EPS = torch.device("cuda", 0), 1e-5
VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


_LATE = r"""
#include <hip/hip_runtime.h>
extern "C" __global__ void late(const int *from, int *to, unsigned *tags, int words, unsigned number) {
  const int r = blockIdx.x, l = threadIdx.x;
  for (int i = 0; i < (r * 7 + 3) % 16; i++) __builtin_amdgcn_s_sleep(100);
  for (int i = l; i < words; i += blockDim.x) to[(size_t)r * words + i] = from[(size_t)r * words + i];
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  if (!l) tags[r * 32] = number;
}
"""


class Late:
    def __init__(self):
        module, self.fn = ctypes.c_void_p(), ctypes.c_void_p()
        code = compile_hip(_LATE)
        _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "load")
        _check(_hip().hipModuleGetFunction(ctypes.byref(self.fn), module, b"late"), "")
        self.kept, self.number = [], 0

    def __call__(self, rows, beside):
        self.number += 1
        to = torch.full((rows.numel() // 2,), -1, dtype=torch.int32, device=DEVICE)
        tags = torch.zeros(rows.shape[0] * 32, dtype=torch.int32, device=DEVICE)
        torch.cuda.synchronize()
        words = rows.shape[1] // 2
        pointers = (t.data_ptr() for t in (rows, to, tags))
        args = struct.pack("<3QiI", *pointers, words, self.number)
        _launch(self.fn, rows.shape[0], 256, args, beside, DEVICE)
        self.kept.append((rows, to, tags))
        return to.view(torch.bfloat16).view(rows.shape), (tags, self.number)


def mxfp4(x):
    b = x.float().reshape(*x.shape[:-1], -1, 32)
    top = b.abs().amax(-1, True).view(torch.int32)
    s = torch.exp2((((top + 0x200000) >> 23 & 0xFF) - 2).clamp(0, 254).float() - 127)
    a = (b / s).abs()
    q = torch.where(a < 2, torch.round(a * 2) / 2, torch.round(a))
    q = torch.where(a >= 4, torch.round(a / 2) * 2, q).clamp(max=6)
    return (torch.sign(b) * q * s).reshape(x.shape)


def values(codes, scales):
    table = torch.cat((VALUES, -VALUES)).to(DEVICE)
    pairs = torch.stack((table[(codes & 15).long()], table[(codes >> 4).long()]), -1)
    return pairs.flatten(-2) * torch.exp2(scales.float() - 127).repeat_interleave(
        32, -1
    )


@pytest.fixture(scope="module")
def experts():
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.triton.utils.shuffle import moe_weight_decode_view

    gen = torch.Generator(DEVICE).manual_seed(1)
    kw = {"dtype": torch.uint8, "device": DEVICE, "generator": gen}
    codes = torch.randint(0, 256, (LOCAL_EXPERTS, 2 * SIZE, SIZE // 2), **kw)
    scales = torch.randint(117, 121, (LOCAL_EXPERTS, 2 * SIZE, SIZE // 32), **kw)
    weight = moe_weight_decode_view(shuffle_weight(codes, layout=(16, 16)))
    return codes, scales, weight, _aiter_raw(_swizzle_mxfp4(codes, scales, 4)[2])


@pytest.mark.parametrize("given", ["logits", "parts", "tags", "marks"])
@pytest.mark.parametrize(
    "rows, nobody", [(1, 0), (8, 3), (57, 9), (128, 5), (200, 0), (512, 0)]
)
def test_front(experts, rows, nobody, given):
    gen = torch.Generator(DEVICE).manual_seed(rows)

    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, generator=gen)

    codes, scales, weight, weight_scale = experts
    logits = rand(8 if given == "parts" else 1, rows, EXPERTS)
    logits[0, :, :3] += 4
    router = given in ("tags", "marks")
    if router:
        x = rand(rows, HIDDEN)
        x[:, :EXPERTS] = logits[0]
        x, router_weight = x.to(torch.bfloat16), 1e-3 * rand(EXPERTS, HIDDEN)
        router_weight[:, :EXPERTS] = torch.eye(EXPERTS, device=DEVICE)
        logits = (x.double() @ router_weight.double().T).float()[None]
    bias, norm = 0.01 * rand(EXPERTS), 1 + 0.1 * rand(SIZE)
    pooled = rand(rows, SIZE).to(torch.bfloat16)
    slots = torch.full((EXPERTS,), -1, dtype=torch.int32, device=DEVICE)
    here = torch.randperm(EXPERTS - 2, device=DEVICE, generator=gen)[
        : LOCAL_EXPERTS - 2
    ]
    here = torch.cat((torch.arange(2, device=DEVICE), here + 2))
    slots[here] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=DEVICE)
    live = rows - nobody
    logits[:, live:] = float("nan")
    real = torch.tensor([live], dtype=torch.int32, device=DEVICE)

    table = route_table(bias, slots)
    front, late, ready = Front(DEVICE), Late(), {}
    arriving, scores = pooled, logits if given == "parts" else logits[0]
    if router:
        planes = split_fp32_to_bf16x3(router_weight)
        x, x_ready = late(x, False)
        arriving, tags = late(pooled, True)
        dense = torch.empty(HIDDEN * SIZE * 33 // 32, dtype=torch.uint8, device=DEVICE)
        ahead = dense.data_ptr(), dense.data_ptr() + HIDDEN * SIZE, SIZE
        front.scores(x, planes, real, x_ready, ahead=ahead)
        ready = {"pooled_ready": tags if given == "tags" else True, "beside": True}
        scores = None
    routed = front.rows(
        scores,
        arriving,
        table,
        norm,
        EPS,
        division_eps=1e-15,
        real=real,
        **ready,
    )
    act = front(routed, weight, weight_scale)

    score = torch.sigmoid(logits.sum(0)[:live])
    picks = (score + bias).topk(TOP_K, -1).indices
    coef = score.gather(1, picks)
    torch.cuda.synchronize()
    assert (routed.picks[:live] == picks).all() and (routed.picks[live:] == -1).all()
    want = coef / coef.sum(-1, True)
    torch.testing.assert_close(routed.coef[:live], want, atol=2e-5, rtol=2e-5)
    assert (routed.coef[live:] == 0).all()

    slot = slots[picks]
    row_of = act.row_of_route[:live]
    assert ((row_of >= 0) == (slot >= 0)).all() and (act.row_of_route[live:] < 0).all()
    hist = torch.bincount(slot[slot >= 0], minlength=LOCAL_EXPERTS)
    assert (act.hist == hist).all() and act.count.item() == ((hist + 15) // 16).sum()
    assert (act.start[1:] == hist.cumsum(0)).all()

    x = pooled[:live].float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, True) + EPS) * norm
    x = mxfp4(x.to(torch.bfloat16))
    for e in hist.topk(3).indices.tolist() + hist.nonzero()[-2:, 0].tolist():
        if not hist[e]:
            continue
        row, k = (slot == e).nonzero(as_tuple=True)
        out = x[row] @ values(codes[e], scales[e]).t()
        want = mxfp4((F.silu(out[:, 0::2]) * out[:, 1::2]).to(torch.bfloat16))
        at = row_of[row, k].long()
        assert ((at >= act.start[e]) & (at < act.start[e + 1])).all()
        got = values(act.codes[at], act.scales[at])
        assert (got != want).float().mean() < 1e-2
        assert (got - want).norm() <= 0.03 * want.norm()


@pytest.mark.parametrize("given", ["tags", "marks"])
@pytest.mark.parametrize(
    "rows, nobody, tile_rows",
    [(1, 0, 16), (8, 3, 16), (33, 0, 16), (57, 9, 32), (128, 5, 16), (481, 1, 64), (512, 0, 64)],
)
def test_plain_rows_and_tables(rows, nobody, tile_rows, given):
    gen = torch.Generator(DEVICE).manual_seed(rows)

    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, generator=gen)

    live, bias, norm = rows - nobody, 0.01 * rand(EXPERTS), 1 + 0.1 * rand(SIZE)
    x, router_weight = rand(rows, HIDDEN), 1e-3 * rand(EXPERTS, HIDDEN)
    router_weight[:, :EXPERTS] = torch.eye(EXPERTS, device=DEVICE)
    x[:, :3] += 4
    x, pooled = x.to(torch.bfloat16), rand(rows, SIZE).to(torch.bfloat16)
    logits = (x.double() @ router_weight.double().T).float()
    x[live:] = float("nan")
    slots = torch.full((EXPERTS,), -1, dtype=torch.int32, device=DEVICE)
    here = torch.cat((torch.arange(2), 2 + torch.randperm(EXPERTS - 2)[: LOCAL_EXPERTS - 2]))
    slots[here.to(DEVICE)] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=DEVICE)
    real = torch.tensor([live], dtype=torch.int32, device=DEVICE)

    planes, table = split_fp32_to_bf16x3(router_weight), route_table(bias, slots)
    front, late = Front(DEVICE), Late()
    late_x, x_ready = late(x, False)
    late_pooled, tags = late(pooled, True)
    front.scores(late_x, planes, real, x_ready)
    ready = tags if given == "tags" else True
    routed = front.rows(
        None, late_pooled, table, norm, EPS, division_eps=1e-15, real=real, pooled_ready=ready, beside=True, plain=True
    )
    got = front.tables(routed, tile_rows)
    torch.cuda.synchronize()

    score = torch.sigmoid(logits[:live])
    picks = (score + bias).topk(TOP_K, -1).indices
    assert (routed.picks[:live] == picks).all() and (routed.picks[live:] == -1).all()
    y = pooled[:live].float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, True) + EPS) * norm
    torch.testing.assert_close(routed.codes[:live].float(), y, atol=1e-6, rtol=2**-7)

    slot = torch.full((rows, TOP_K), -1, dtype=torch.int32, device=DEVICE)
    slot[:live] = slots[picks]
    mine = (slot.flatten() >= 0).nonzero()[:, 0]
    order = mine[slot.flatten()[mine].sort(stable=True).indices]
    n = len(order)
    assert (got.gather[:n] == order).all()
    want = torch.full((rows * TOP_K,), -1, dtype=torch.int32, device=DEVICE)
    want[order] = torch.arange(n, dtype=torch.int32, device=DEVICE)
    assert (got.row_of_route.flatten() == want).all()
    hist = torch.bincount(slot[slot >= 0], minlength=LOCAL_EXPERTS)
    count = -(-hist // tile_rows)
    assert (got.hist == hist).all() and got.start.tolist() == [0, *hist.cumsum(0).tolist()]
    assert got.tile_start.tolist() == [0, *count.cumsum(0).tolist()]
    tiles = [(d << 16) + e for d in range(int(count.max())) for e in (count > d).nonzero()[:, 0].tolist()]
    assert got.tiles.tolist() == tiles + [-1] * (len(got.tiles) - len(tiles))


def by_die(weight):
    old = torch.empty(0, dtype=torch.uint8, device=DEVICE)
    start = weight.storage_offset() * weight.element_size()
    old.set_(weight.untyped_storage(), start, (weight.numel() * weight.element_size(),))
    new = torch.empty_like(old)
    new.view(-1, 16384)[block_order(UP, DEVICE)] = old.view(-1, 16384)
    view = torch.empty(0, dtype=weight.dtype, device=DEVICE)
    return view.set_(new.untyped_storage(), 0, weight.shape, weight.stride())


@pytest.mark.parametrize("rows", [9, 95, 96, 104, 105, 200, 201, 256, 383, 512])
@pytest.mark.parametrize(
    "loads",
    [
        [64],
        [63, 64, 65],
        [0, 1, 33, 65],
        [449] * 7 + [1] * 57,
        [97] * 16 + [1] + [97] * 15 + [33] * 32,
    ],
)
def test_ways_to_read(experts, rows, loads):
    gen = torch.Generator(DEVICE).manual_seed(rows)
    *_, weight, weight_scale = experts
    picked = torch.zeros(rows, EXPERTS, dtype=torch.bool)
    left = rows * TOP_K
    for e in range(LOCAL_EXPERTS):
        n = min(loads[e % len(loads)], rows)
        if n <= left:
            picked[picked.sum(1).argsort()[:n], e] = True
            left -= n
    for row in picked:
        n = TOP_K - int(row.sum())
        assert n >= 0
        row[LOCAL_EXPERTS : LOCAL_EXPERTS + n] = True
    noise = torch.rand(rows, EXPERTS, device=DEVICE, generator=gen)
    logits = picked.to(DEVICE) * 8.0 + noise - 6
    slots = torch.arange(EXPERTS, dtype=torch.int32, device=DEVICE)
    slots[LOCAL_EXPERTS:] = -1
    table = route_table(torch.zeros(EXPERTS, device=DEVICE), slots)
    pooled = torch.randn(rows, SIZE, device=DEVICE, generator=gen).to(torch.bfloat16)
    norm = torch.ones(SIZE, device=DEVICE)
    front = Front(DEVICE)
    routed = front.rows(logits, pooled, table, norm, EPS, division_eps=1e-15)
    low, tall = (front(routed, weight, weight_scale, height=h) for h in (32, 64))
    near = front(routed, by_die(weight), weight_scale, near=True)
    torch.cuda.synchronize()
    assert (low.hist.cpu() == picked[:, :LOCAL_EXPERTS].sum(0)).all()
    n = int(low.hist.sum())
    assert n > 0 and low.codes[:n].any()
    scales = near.scales.view(2, rows * TOP_K, -1).transpose(0, 1).flatten(1)
    for other, of_other in ((tall, tall.scales), (near, scales)):
        assert torch.equal(low.codes[:n], other.codes[:n])
        assert torch.equal(low.scales[:n], of_other[:n])
        assert torch.equal(low.row_of_route, other.row_of_route)
