# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The experts' half of a decode step in one launch on gfx1250 against the launches that serve
steps of more rows, which have tests against the formulas."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1250

if not on_gfx1250():
    pytest.skip("gfx1250 only", allow_module_level=True)

from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.utils.shuffle import moe_weight_decode_view

from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
    _aiter_raw,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import _swizzle_mxfp4
from vllm.models.muse_spark.amd import stages
from vllm.models.muse_spark.amd.ops.expert_down_gfx1250 import expert_down
from vllm.models.muse_spark.amd.ops.expert_layer_gfx1250 import ExpertLayer
from vllm.models.muse_spark.amd.ops.experts_sum_gfx1250 import ExpertsSum
from vllm.models.muse_spark.amd.ops.front_gfx1250 import Front, route_table
from vllm.models.muse_spark.amd.ops.near_weights_gfx1250 import DOWN, UP, block_order

DEVICE, EPS = torch.device("cuda", 0), 1e-5
EXPERTS, LOCAL, SIZE, TOP_K = 256, 64, 4096, 8
LAYERS = 3


@pytest.fixture(scope="module")
def weights():
    gen = torch.Generator(DEVICE).manual_seed(1)
    kw = {"dtype": torch.uint8, "device": DEVICE, "generator": gen}
    out = []
    for columns, kind in ((2 * SIZE, UP), (SIZE, DOWN)):
        codes = torch.randint(0, 256, (LOCAL, columns, SIZE // 2), **kw)
        scales = torch.randint(117, 121, (LOCAL, columns, SIZE // 32), **kw)
        packed = moe_weight_decode_view(shuffle_weight(codes, layout=(16, 16)))
        blocks = packed.transpose(1, 2).reshape(-1, 16384)
        by_die = torch.empty_like(blocks)
        by_die[block_order(kind, DEVICE)] = blocks
        by_die = by_die.view(packed.transpose(1, 2).shape).transpose(1, 2)
        packed_scales = _aiter_raw(_swizzle_mxfp4(codes, scales, 4)[2]).clone()
        out.append(({False: packed, True: by_die}, packed_scales))
    return out


def _logits(rows: int, load: str, gen: torch.Generator) -> torch.Tensor:
    logits = torch.randn(rows, EXPERTS, device=DEVICE, generator=gen)
    if load == "few":
        logits[:, :3] += 4
    elif load == "all":
        logits[:, LOCAL:] -= 100
        order = torch.arange(rows * TOP_K, device=DEVICE).view(rows, TOP_K) % LOCAL
        logits.scatter_add_(1, order, torch.full_like(order, 50, dtype=torch.float))
    else:
        logits[:, :LOCAL] -= 100
        if load == "one":
            logits[:, 5] += 200
    return logits


@pytest.mark.parametrize("marks, early", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("near", [False, True])
def test_steps_of_changing_size(weights, near, marks, early, monkeypatch):
    (up, up_scale), (down, down_scale) = weights
    matrices = up[near], up_scale, down[near], down_scale
    gen = torch.Generator(DEVICE).manual_seed(2)
    front, total, layer = Front(DEVICE), ExpertsSum(DEVICE), ExpertLayer(DEVICE)
    norm = 1 + 0.1 * torch.randn(SIZE, device=DEVICE, generator=gen)
    slots = torch.full((EXPERTS,), -1, dtype=torch.int32, device=DEVICE)
    slots[:LOCAL] = torch.arange(LOCAL, dtype=torch.int32, device=DEVICE)
    table = route_table(torch.zeros(EXPERTS, device=DEVICE), slots)
    laid = torch.empty(66, 8448, dtype=torch.uint8, device=DEVICE)

    def step(inputs, one_launch):
        rows = inputs[0][0].shape[0] if early and one_launch else 0
        monkeypatch.setattr(stages, "_early_rows", rows)
        layer.new_step()
        front.new_step()
        front.few_info.zero_()
        results, kept = [], []
        for i, (logits, rows) in enumerate(inputs):
            r = front.rows(logits, rows, table, norm, EPS)
            if one_launch:
                lay = laid.data_ptr(), logits.shape[0] * laid.shape[1]
                kw = {"codes": True, "near": near, "marks": marks, "lay": lay}
                kw["barrier"] = not early or i % stages.BARRIER_EVERY == 0
                y, buffers = layer(r, *matrices, norm, EPS, **kw)
                if marks:
                    y = y._replace(codes=y.codes.clone())
            else:
                act = front(r, *matrices[:2], near=near)
                rows_down = expert_down(
                    act.codes, act.scales, act.hist, *matrices[2:], 16, near=near
                )
                y = total(rows_down, act.row_of_route, r.coef, norm, EPS, codes=True)
                buffers = act, rows_down
            results.append(y)
            kept.append((r, buffers))
        return results, kept

    sizes = (8, 32, 1, 16, 39) if early else (8, 32, 1, 16, 64)
    steps = {}
    for size in sizes:
        inputs = [
            (
                torch.zeros(size, EXPERTS, device=DEVICE),
                torch.zeros(size, SIZE, dtype=torch.bfloat16, device=DEVICE),
            )
            for _ in range(stages.SETS + LAYERS if early else LAYERS)
        ]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            results, kept = step(inputs, True)
        steps[size] = graph, inputs, results, kept
    for load in ("few", "all", "one", "none", "few"):
        for size in (*sizes, sizes[0]):
            graph, inputs, results, _ = steps[size]
            for logits, rows in inputs:
                logits.copy_(_logits(size, load, gen))
                rows.normal_(generator=gen)
            laid.zero_()
            graph.replay()
            wanted, _ = step(inputs, False)
            torch.cuda.synchronize()
            assert (laid[:size] == 255).all() and not laid[size + 1 :].any(), size
            for got, want in zip(results, wanted):
                if not marks:
                    a, b = got.x.float(), want.x.float()
                    assert (a - b).abs().max() <= 0.01 * b.abs().max(), (load, size)
                    assert (a - b).norm(dim=1).le(1e-3 * b.norm(dim=1)).all(), (load, size)
                off = (got.codes[size * SIZE :].int() - want.codes[size * SIZE :].int()).abs()
                assert off.max() <= 1, (load, size)
                differ = got.codes[: size * SIZE] != want.codes[: size * SIZE]
                assert differ.float().mean() < 1e-2, (load, size)
