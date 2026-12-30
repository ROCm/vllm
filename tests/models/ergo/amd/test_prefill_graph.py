# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention in a prefill graph with breaks: captured with one set of requests, replayed with
others, against the same step without a graph."""

from types import SimpleNamespace

import pytest
import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import set_forward_context
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm kernels of Ergo"
)

HEADS, KV_HEADS, DIM, BLOCK, HIDDEN = 16, 2, 128, 64, 256
ROWS = 96


def _attention(local: bool, blocks: int):
    from vllm.models.ergo.amd.attention import ErgoAttention
    from vllm.models.ergo.configs import ErgoConfig

    config = ErgoConfig(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=DIM,
        max_position_embeddings=4096,
    )
    layer = ErgoAttention(config, 0 if local else 3, CacheConfig(), None, "attn")
    assert (layer.rotary_emb is not None) == local
    layer = layer.cuda()
    gen = torch.Generator("cuda").manual_seed(1)
    for p in layer.parameters():
        p.data.normal_(generator=gen)
        if p.dim() == 1:
            p.data.abs_().add_(1)
    layer.fuse_attention()
    cache = torch.empty(
        blocks, BLOCK, KV_HEADS, 2 * DIM, dtype=torch.bfloat16, device="cuda"
    ).normal_(generator=gen)
    return layer, cache.transpose(1, 2)


def _step(vllm_config, layer, lengths, cached, rows=None, offset=0):
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

    n, total = len(lengths), sum(lengths)
    i32 = dict(dtype=torch.int32, device="cuda")
    pages = (max(lengths) + cached) // BLOCK + 1
    table = torch.arange(n * pages, **i32).view(n, pages) + offset
    pos = [torch.arange(cached, cached + m, device="cuda") for m in lengths]
    slots = [table[i][p // BLOCK].long() * BLOCK + p % BLOCK for i, p in enumerate(pos)]
    pad = (rows or total) - total
    meta = TritonAttentionMetadata(
        num_actual_tokens=total,
        max_query_len=max(lengths),
        query_start_loc=torch.tensor([0, *torch.tensor(lengths).cumsum(0)], **i32),
        max_seq_len=max(lengths) + cached,
        seq_lens=torch.tensor([m + cached for m in lengths], **i32),
        block_table=table,
        seq_threshold_3D=0,
        num_par_softmax_segments=1,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=True,
    )
    fill = lambda x, v: torch.nn.functional.pad(torch.cat(x), (0, pad), value=v)  # noqa: E731
    return SimpleNamespace(meta=meta, positions=fill(pos, 0), slots=fill(slots, -1))


def _context(vllm_config, layer, cache, step, mode):
    name = layer.attn.layer_name
    layer.attn.kv_cache = cache
    return set_forward_context(
        {name: step.meta},
        vllm_config,
        cudagraph_runtime_mode=mode,
        slot_mapping={name: step.slots},
    )


@torch.inference_mode()
@pytest.mark.parametrize("local", [True, False], ids=["window", "whole_context"])
def test_replay_with_other_requests(local, dist_init):
    with torch.cuda.stream(torch.cuda.Stream()):
        _replay_with_other_requests(local)


def _replay_with_other_requests(local: bool) -> None:
    vllm_config = VllmConfig(
        device_config=DeviceConfig("cuda"),
        attention_config=AttentionConfig(backend="TRITON_ATTN"),
    )
    with set_current_vllm_config(vllm_config):
        torch.set_default_dtype(torch.bfloat16)
        try:
            layer, cache = _attention(local, 256)
        finally:
            torch.set_default_dtype(torch.float32)
        gen = torch.Generator("cuda").manual_seed(2)
        x = torch.empty(ROWS, HIDDEN, dtype=torch.bfloat16, device="cuda")
        positions = torch.empty(ROWS, dtype=torch.int64, device="cuda")
        slots = torch.empty_like(positions)

        def load(step):
            positions.copy_(step.positions)
            slots.copy_(step.slots)
            x.normal_(generator=gen)
            return SimpleNamespace(meta=step.meta, slots=slots)

        capture = load(_step(vllm_config, layer, [6] * 16, 0, ROWS))
        with _context(
            vllm_config, layer, cache, capture, CUDAGraphMode.PIECEWISE
        ), BreakableCUDAGraphCapture() as graph:
            out = layer.core(positions, x)
        assert graph.num_eager_breaks > 0

        steps = (([90], 700), ([70, 7], 300), ([12, 7], 130), ([7, 3], 600), ([1], 200))
        for lengths, cached in steps:
            total = sum(lengths)
            step = load(_step(vllm_config, layer, lengths, cached, ROWS))
            before = cache.clone()
            x[total:] = out[total:] = float("nan")
            with _context(vllm_config, layer, cache, step, CUDAGraphMode.PIECEWISE):
                graph.replay()
            got, stored = out[:total].float().clone(), cache.clone()

            cache.copy_(before)
            plain = _step(vllm_config, layer, lengths, cached)
            with _context(vllm_config, layer, cache, plain, CUDAGraphMode.NONE):
                want = layer.core(plain.positions, x[:total])
            want = want.reshape(total, -1).float()
            error = (got.view(total, -1) - want).norm() / want.norm()
            assert error < 1e-2, (lengths, error)
            torch.testing.assert_close(stored.float(), cache.float(), atol=0.05, rtol=0.01)
