# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode attention beside its QKV product, for requests shorter than their rows (graph capture
sets every length to 1): the launches behind rely on attention ending after QKV."""

import time

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.ergo.amd.ops.attention_products_gfx1250 import AttentionProducts
from vllm.models.ergo.amd.ops.global_attention_gfx1250 import global_attention
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import window_attention

KV_HEADS, HEAD_DIM, INNER = 2, 128, 2048
COLUMNS = INNER + 2 * KV_HEADS * HEAD_DIM
ROWS = 7
BLOCK = 80


def launch(kind: str, requests: int, sums: torch.Tensor, output: tuple) -> None:
    device, page = sums.device, 32
    cache = torch.zeros(4, KV_HEADS, page, 2 * HEAD_DIM, device=device)
    ones = torch.ones(HEAD_DIM, device=device)
    batch = (
        torch.zeros(requests, 4, dtype=torch.int32, device=device),
        torch.ones(requests, dtype=torch.int32, device=device),
        torch.arange(requests + 1, dtype=torch.int32, device=device) * ROWS,
        ROWS,
        torch.full((requests * ROWS,), -1, dtype=torch.int64, device=device),
    )
    scale = HEAD_DIM**-0.5
    if kind == "window":
        cache = cache.bfloat16()
        norms = (None, None, ones, ones, 1e-6, scale)
        window_attention(sums, cache, *batch, *norms, output=output)
    else:
        cache = cache.to(torch.float8_e4m3fn).view(torch.uint8)
        one = torch.ones(1, device=device)
        norms = (ones, ones, 1e-6, scale, one, one)
        global_attention(sums, cache, *batch, *norms, output=output)


@pytest.mark.parametrize("requests", [3, 8, 32, 64])
@pytest.mark.parametrize("kind", ["window", "global"])
def test_ends_behind_every_block_of_qkv(kind, requests):
    device = torch.device("cuda", torch.accelerator.current_device_index())
    products = AttentionProducts(COLUMNS, INNER, device)
    sums, rows = products.sums[0], requests * ROWS
    buffer, other = products.outputs[0], products.outputs[1]
    attention, qkv = torch.cuda.Stream(device), torch.cuda.Stream(device)
    early = []
    for part in range(sums.shape[0]):
        for column in range(0, COLUMNS, BLOCK):
            late = sums[part, :rows, column : column + BLOCK]
            sums.zero_()
            late.fill_(-1)
            buffer.fill_(-1)
            torch.accelerator.synchronize()
            with torch.cuda.stream(attention):
                launch(kind, requests, sums, (rows, buffer, other))
                ended = torch.cuda.Event()
                ended.record()
            time.sleep(0.01)
            if ended.query():
                early.append((part, column))
            with torch.cuda.stream(qkv):
                late.zero_()
            ended.synchronize()
            assert (buffer[:rows] == 0).all()
    assert not early, f"did not wait for (part, first column): {early}"
