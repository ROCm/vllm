# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1 MXFP4 indexer on gfx1250: the natural cache in merged pages, read in
place by the decode scorer and gathered for prefill."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform


def _on_gfx1250() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1250

    return on_gfx1250()


pytestmark = pytest.mark.skipif(not _on_gfx1250(), reason="needs gfx1250 (MI455X)")

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# a 64-key page of one layer inside a packed block row, as the KV manager lays it out
_STRIDE, _OFFSET = 46592, 41984


def _dequant(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    grid = torch.tensor(_E2M1, device=payload.device)
    grid = torch.cat([grid, -grid])
    nib = torch.stack([payload & 15, payload >> 4], -1).reshape(*payload.shape[:-1], -1)
    values = grid[nib.long()].reshape(*scales.shape, 32)
    values = values * torch.exp2(scales.float() - 127)[..., None]
    return values.reshape(nib.shape)


def _merged_cache(pages: int) -> tuple[torch.Tensor, torch.Tensor]:
    storage = torch.full((pages, _STRIDE), 173, dtype=torch.uint8, device="cuda")
    return storage, storage[:, _OFFSET : _OFFSET + 4352].view(pages, 64, 68)


def test_natural_cache_write_stays_in_its_layer():
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import store_keys

    storage, cache = _merged_cache(2)
    keys = torch.full((3, 128), 6.0, dtype=torch.bfloat16, device="cuda")
    slots = torch.tensor([-1, 0, 127], dtype=torch.int64, device="cuda")
    store_keys(keys, cache, slots, natural=True)
    expected = torch.full_like(storage, 173)
    for page, slot in ((0, 0), (1, 63)):
        start = _OFFSET + slot * 64
        expected[page, start : start + 64] = 0x77
        start = _OFFSET + 4096 + slot * 4
        expected[page, start : start + 4] = 127
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)


@pytest.mark.parametrize("next_n", [1, 8])
def test_decode_and_prefill_score_the_merged_cache(next_n, workspace_init):
    from aiter.ops.triton.attention.mqa_logits_mxfp4 import mxfp4_mqa_logits

    from vllm.models.kimi_k3.amd.ops.fp4_indexer import quantize_queries, store_keys
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        cp_gather_indexer_k_quant_cache_triton,
        rocm_mxfp4_paged_mqa_logits,
    )

    torch.manual_seed(next_n)
    reqs, ctx, width = 2, 700, 1024
    pages = reqs * width // 64
    _, cache = _merged_cache(pages + 3)
    block_table = torch.randperm(pages + 3, device="cuda")[:pages].int().view(reqs, -1)
    keys = torch.randn(reqs, ctx, 128, dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(ctx, device="cuda")
    slots = (block_table[:, pos // 64].long() * 64 + pos % 64).reshape(-1)
    store_keys(keys.reshape(-1, 128), cache, slots, natural=True)
    rows = reqs * next_n
    q4, q4s = quantize_queries(
        torch.randn(rows, 32, 128, dtype=torch.bfloat16, device="cuda"), natural=True
    )
    weights = torch.randn(rows, 32, device="cuda")
    row_ends = (ctx - next_n + 1 + torch.arange(next_n, device="cuda")).repeat(reqs)

    # the flattened decode metadata: a row (and a block-table row) per token
    decode = SimpleNamespace(
        block_table=block_table.repeat_interleave(next_n, 0),
        seq_lens=row_ends.int(),
        decode_is_uniform=True,
        write_max_decode_len=next_n,
    )
    logits = rocm_mxfp4_paged_mqa_logits(
        q4[:, None], q4s[:, None], cache.unsqueeze(-2), weights, decode, width
    )
    # a natural page: its 64 keys' payloads, then their scales
    page_bytes = cache.reshape(cache.shape[0], -1)
    payload = page_bytes[:, :4096].reshape(-1, 64)
    scales = page_bytes[:, 4096:].reshape(-1, 4)
    k_deq = _dequant(payload, scales).view(-1, 64, 128)
    ref_keys = k_deq[block_table.long()].reshape(reqs, -1, 128)[:, :ctx]
    scores = torch.einsum(
        "rhd,rkd->rhk",
        _dequant(q4, q4s),
        ref_keys.repeat_interleave(next_n, 0),
    )
    ref = (scores.relu() * weights[:, :, None]).sum(1)
    inside = pos[None, :] < row_ends[:, None]
    got = logits[:, :ctx]
    err = (got[inside] - ref[inside]).abs().max() / ref[inside].abs().max()
    assert err < 1e-5, f"decode max-abs relative error {err:.2e}"

    # prefill: the gathered keys are the cache's bytes, scored like the decode rows
    cu = torch.tensor([0, ctx, 2 * ctx], dtype=torch.int32, device="cuda")
    k_vals = torch.empty(2 * ctx, 64, dtype=current_platform.fp8_dtype(), device="cuda")
    k_scales = torch.empty(2 * ctx, 4, dtype=torch.uint8, device="cuda")
    cp_gather_indexer_k_quant_cache_triton(
        cache,
        k_vals,
        k_scales,
        block_table,
        cu,
        token_to_seq=(torch.arange(2 * ctx, device="cuda") // ctx).int(),
        cache_layout="NORMAL",
    )
    torch.testing.assert_close(k_vals.view(torch.uint8), payload[slots], rtol=0, atol=0)
    torch.testing.assert_close(k_scales, scales[slots], rtol=0, atol=0)
    starts = (torch.arange(rows, device="cuda") // next_n * ctx).int()
    prefill = mxfp4_mqa_logits(
        q4,
        q4s,
        k_vals.view(torch.uint8),
        k_scales,
        weights,
        starts,
        starts + row_ends.int(),
        clean_logits=False,
    )
    got = torch.stack([prefill[r, starts[r] : starts[r] + ctx] for r in range(rows)])
    err = (got[inside] - ref[inside]).abs().max() / ref[inside].abs().max()
    assert err < 1e-3, f"prefill max-abs relative error {err:.2e}"


@pytest.mark.parametrize("rows", [8, 1000])
def test_fused_prologue_matches_unfused(rows):
    from vllm.models.kimi_k3.amd.dsa import KimiK3DSAIndexerKNorm, _index_weights_kernel
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import (
        quantize_prologue,
        quantize_queries,
        store_keys,
    )

    torch.manual_seed(rows)
    heads, ws, ss = 32, 32**-0.5, 128**-0.5
    q = torch.randn(rows, heads, 128, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(rows, 128 + heads, dtype=torch.bfloat16, device="cuda") * 3 + 1
    keys, values = kv.split([128, heads], -1)
    norm = KimiK3DSAIndexerKNorm(128, 1e-5).cuda()
    norm.weight.data.normal_(1, 0.3)
    norm.bias.data.normal_(0, 0.1)
    pages = (rows + 63) // 64 * 2
    slots = torch.randperm(pages * 64, device="cuda")[: rows - 3]
    slots[::7] = -1
    storage, cache = _merged_cache(pages)
    store_keys(norm(keys.contiguous())[: slots.numel()], cache, slots, natural=True)
    payload, scales = quantize_queries(q, natural=True)
    weights = torch.empty(rows, heads, device="cuda")
    _index_weights_kernel[(rows,)](
        values, weights, weights, values.stride(0), ws, ss, heads, heads, False
    )
    fused_storage, fused_cache = _merged_cache(pages)
    out = (
        torch.empty_like(payload),
        torch.empty_like(scales),
        torch.empty_like(weights),
    )
    quantize_prologue(
        q,
        keys,
        values,
        norm.weight,
        norm.bias,
        norm.eps,
        fused_cache,
        slots,
        ws,
        ss,
        *out,
    )
    for got, expected in zip(
        (fused_storage, *out), (storage, payload, scales, weights)
    ):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
