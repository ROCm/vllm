# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The experts' up projection of prefill steps against AITER's GEMM1."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
    _aiter_ep_sort,
)
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
    AiterTritonMxfp4Mxfp8Experts,
    _kernel_weights,
)
from vllm.model_executor.layers.fused_moe.rocm_moe_up_gfx1250 import (
    HIDDEN,
    INTERMEDIATE,
    LOCAL_EXPERTS,
    MAX_ROWS,
    TOP_K,
    up,
)

EXPERTS = 256

_STOP = (
    "{ for (int z_ = (int)(__builtin_readcyclecounter() >> 7 & 31) * ((w * 5 & 7) + 1); "
    "z_ > 0; z_--) __builtin_amdgcn_s_sleep(1); }"
)
DELAYS = {
    "none": (),
    "sends": (f"-DDELAY={_STOP}", "-DDELAY_READS="),
    "reads": ("-DDELAY=", f"-DDELAY_READS={_STOP}"),
}


@pytest.fixture(scope="module")
def weights():
    gen = torch.Generator("cuda").manual_seed(0)

    def rand(low, high, *shape):
        x = torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=gen
        )
        return torch.nn.Parameter(x, requires_grad=False)

    layer = torch.nn.Module()
    layer.w13_weight = rand(0, 256, LOCAL_EXPERTS, INTERMEDIATE, HIDDEN // 2)
    layer.w2_weight = rand(0, 256, LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 2)
    layer.w13_weight_scale = rand(104, 126, LOCAL_EXPERTS, INTERMEDIATE, HIDDEN // 32)
    layer.w2_weight_scale = rand(118, 122, LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 32)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_ERGO_NEAR_WEIGHTS", "0")
        w1, _, precision, *_ = AiterTritonMxfp4Mxfp8Experts.prepare_mxfp4_weights(
            *(layer, layer.w13_weight, layer.w2_weight),
            *(layer.w13_weight_scale, layer.w2_weight_scale, None, None, None),
        )
    return _kernel_weights(w1, precision)


def by_die(values):
    plain = values.transpose(1, 2).reshape(LOCAL_EXPERTS, 16, 4, 64, 16, 256)
    out = torch.empty(plain.numel(), dtype=torch.uint8, device="cuda").view(-1, 16384)
    e, tile, four, step = torch.meshgrid(
        *(torch.arange(n, device="cuda") for n in (LOCAL_EXPERTS, 16, 4, 16)),
        indexing="ij",
    )
    pair = e << 9 | (tile & 7) << 6 | step << 2 | four
    odd = sum(pair * 2 >> bit & 1 for bit in (3, 6, 9, 12)) & 1
    blocks = plain.permute(0, 1, 2, 4, 3, 5).reshape(-1, 32, 2, 2, 128)
    blocks = blocks.permute(0, 3, 1, 2, 4).reshape(-1, 16384)
    out[(pair * 2 | odd ^ tile >> 3).flatten()] = blocks
    return out.view(LOCAL_EXPERTS, INTERMEDIATE, HIDDEN // 2).transpose(1, 2)


def compare(weights, ids, x, defines=()):
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
    from aiter.ops.triton.quant import dynamic_mxfp8_quant

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        get_aiter_mx_scale_swizzle,
    )

    swizzle = get_aiter_mx_scale_swizzle()
    assert swizzle == "GFX1250_SCALE"
    values, scales, layout = weights
    place = torch.full((EXPERTS,), -1, dtype=torch.int32, device="cuda")
    place[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, device="cuda")
    routing, route_of_row, _, _ = _aiter_ep_sort(
        *(torch.rand(ids.shape, device="cuda"), ids, place),
        *(LOCAL_EXPERTS, EXPERTS, None),
    )
    q, q_scale = dynamic_mxfp8_quant(x, quant_dtype=torch.float8_e4m3fn)
    want = moe_gemm_a8w4(
        *(q, values, q_scale, scales),
        routing_data=routing,
        swizzle_mx_scale=swizzle,
        gather_indx=route_of_row,
        apply_relu2=True,
        out_mx_quant=True,
        **layout,
    )
    e = routing.expt_data
    near, tables = by_die(values), (e.hist, e.token_offs_raw, route_of_row)
    if defines:
        up(q, q_scale, by_die(values.roll(1, 0)), scales.roll(1, 0), *tables)
        torch.zeros(1 << 29, dtype=torch.uint8, device="cuda").sum()
    got = up(q, q_scale, near, scales, *tables, defines=defines)
    live = int(e.hist.sum())
    assert live == int((ids < LOCAL_EXPERTS).sum())

    def numbers(act, scale):
        scale = scale.view(torch.uint8)[:live].double()
        act = act.view(torch.float8_e4m3fn)[:live].double()
        return act * torch.exp2(scale - 127).repeat_interleave(32, 1)

    got, want = numbers(*got), numbers(*want)
    assert got.isfinite().all()
    assert ((got - want).abs() <= want / 8 + want.amax(1, keepdim=True) / 2**14).all()
    assert live == 0 or (got == want).double().mean() > 0.99
    return want


def routes(gen, tokens, experts):
    score = torch.rand(tokens, len(experts), device="cuda", generator=gen)
    often = torch.linspace(1, 0.5, len(experts), device="cuda")
    score *= often[torch.randperm(len(experts), device="cuda", generator=gen)]
    picks = score.topk(TOP_K, 1).indices
    return torch.tensor(experts, dtype=torch.int32, device="cuda")[picks]


def rows(gen, tokens):
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=gen) * 0.05
    return x.to(torch.bfloat16)


@pytest.mark.parametrize("delay", DELAYS)
@pytest.mark.parametrize("tokens", [1, 17, 333, 1024, 5000])
def test_against_aiter(weights, tokens, delay):
    gen = torch.Generator("cuda").manual_seed(tokens)
    ids = routes(gen, tokens, list(range(EXPERTS)))
    compare(weights, ids, rows(gen, tokens), DELAYS[delay])


@pytest.mark.parametrize(
    "local",
    [[], [5], [0, 31, 32, 63], list(range(8, 16))],
    ids=["none", "one", "four", "eight"],
)
@pytest.mark.parametrize("delay", ["none", "sends"])
def test_few_experts(weights, local, delay):
    gen = torch.Generator("cuda").manual_seed(1)
    ids = routes(gen, 2000, local + list(range(LOCAL_EXPERTS, LOCAL_EXPERTS + 9)))
    compare(weights, ids, rows(gen, 2000), DELAYS[delay])


def test_tiles_of_every_height(weights):
    gen = torch.Generator("cuda").manual_seed(3)
    ends = [n + d for n in range(16, 177, 16) for d in (-1, 0, 1)]
    counts = (ends + [1, 2, 319, 320, 321, 480, 481])[:LOCAL_EXPERTS]
    tokens = 2000
    ids = routes(gen, tokens, list(range(LOCAL_EXPERTS, LOCAL_EXPERTS + 9)))
    taken = [0] * TOP_K
    for e, n in enumerate(counts):
        rank = e % TOP_K
        ids[taken[rank] : taken[rank] + n, rank] = e
        taken[rank] += n
    assert max(taken) <= tokens
    compare(weights, ids, rows(gen, tokens))


def test_zero_blocks(weights):
    gen = torch.Generator("cuda").manual_seed(2)
    x = rows(gen, 1500)
    x[::3] = 0
    x[1::3, 256:] = 0
    want = compare(weights, routes(gen, 1500, list(range(EXPERTS))), x)
    assert (want.view(len(want), -1, 32).amax(2) == 0).any()


def test_refuses_more_rows_than_its_lists_hold():
    x = SimpleNamespace(shape=(MAX_ROWS + 1, HIDDEN))
    with pytest.raises(ValueError, match="at most"):
        weight = SimpleNamespace(shape=(LOCAL_EXPERTS, HIDDEN // 2, INTERMEDIATE))
        up(x, None, weight, None, None, None, SimpleNamespace(shape=(0,)))
