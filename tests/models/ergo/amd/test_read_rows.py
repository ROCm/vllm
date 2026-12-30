# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The last layer of a prefill step on the rows that are read, against the whole layer."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import override_forward_context
from vllm.models.ergo.amd import read_rows

from .test_prefill_graph import BLOCK, DIM, HEADS, HIDDEN, KV_HEADS, _context, _step


def _batch(new, cached, prompts, logits):
    ends = np.array(cached) + np.array(new)
    return SimpleNamespace(
        num_reqs=len(new),
        num_tokens=sum(new),
        seq_lens_cpu_upper_bound=torch.from_numpy(ends.astype(np.int32)),
        prefill_len_np=np.array(prompts),
        cu_num_logits_np=np.cumsum([0, *logits]),
        query_start_loc_np=np.cumsum([0, *new]).astype(np.int32),
    )


def test_rows_of_prompts_that_end_and_of_decoding_requests():
    batch = _batch([7, 100, 50, 1], [30, 0, 10, 20], [20, 300, 60, 9], [7, 1, 1, 1])
    read = read_rows.find(batch, torch.device("cpu"))
    assert read.rows.tolist() == [*range(7), 156, 157]
    assert read.requests.tolist() == [0, 2, 3]
    assert read.starts.tolist() == [0, 7, 8, 9]
    assert (read.count, read.longest, read.unread.tolist()) == (9, 7, [106])


def test_a_chunk_that_goes_on_has_no_row():
    read = read_rows.find(_batch([500], [0], [900], [1]), torch.device("cpu"))
    assert (read.count, read.rows, read.unread.tolist()) == (0, None, [499])


def test_steps_of_mostly_read_rows_keep_the_whole_layer():
    batch = _batch([7, 7, 9], [30, 30, 0], [9, 9, 9], [7, 7, 1])
    assert read_rows.find(batch, torch.device("cpu")) is None


@torch.inference_mode()
@pytest.mark.parametrize(
    "new, cached, prompts, logits",
    [
        ([3000], 0, [3000], [1]),
        ([700, 7, 1200, 7, 600], 4096, [4796, 90, 9000, 80, 4696], [1, 7, 1, 7, 1]),
    ],
    ids=["one_prompt", "beside_decoding_and_a_chunk"],
)
def test_matches_the_whole_layer(new, cached, prompts, logits, dist_init):
    from vllm.models.ergo.amd.attention import ErgoAttention
    from vllm.models.ergo.configs import ErgoConfig

    vllm_config = VllmConfig(
        device_config=DeviceConfig("cuda"),
        cache_config=CacheConfig(cache_dtype="fp8"),
        attention_config=AttentionConfig(backend="TRITON_ATTN"),
    )
    config = ErgoConfig(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=DIM,
        max_position_embeddings=16384,
    )
    gen = torch.Generator("cuda").manual_seed(3)
    with set_current_vllm_config(vllm_config):
        torch.set_default_dtype(torch.bfloat16)
        try:
            layer = ErgoAttention(config, 3, vllm_config.cache_config, None, "attn")
        finally:
            torch.set_default_dtype(torch.float32)
        layer = layer.cuda()
        for p in layer.parameters():
            p.data.normal_(std=0.1, generator=gen)
            if p.dim() == 1:
                p.data.abs_().add_(1)
        layer.fuse_attention()
        layer.warm_up_general = None
        step = _step(vllm_config, layer, new, cached)
        blocks = int(step.meta.block_table.max()) + 1
        shape = blocks, BLOCK, KV_HEADS, 2 * DIM
        keys = torch.empty(shape, device="cuda").normal_(generator=gen)
        cache = keys.to(torch.float8_e4m3fn).transpose(1, 2)
        before = cache.clone()
        x = torch.empty(sum(new), HIDDEN, dtype=torch.bfloat16, device="cuda")
        x.normal_(generator=gen)
        batch = _batch(new, [cached] * len(new), prompts, logits)
        read = read_rows.find(batch, x.device)
        name = layer.attn.layer_name
        with _context(vllm_config, layer, cache, step, CUDAGraphMode.NONE):
            whole = layer(step.positions, x)[read.rows].float()
            stored = cache.clone()
            cache.copy_(before)
            assert layer.serves_stored()
            layer.store_kv(x)
            with override_forward_context(read.context(name)):
                few = layer.attend_stored(x[read.rows]).float()
    bits = [c.view(torch.uint8).int() for c in (stored, cache)]
    assert not torch.equal(stored.view(torch.uint8), before.view(torch.uint8))
    assert (bits[0] - bits[1]).abs().max() <= 1
    assert ((few - whole).norm(dim=-1) / whole.norm(dim=-1)).max() < 1e-2
