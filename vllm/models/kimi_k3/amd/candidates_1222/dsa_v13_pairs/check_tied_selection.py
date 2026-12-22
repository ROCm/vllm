# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-device exact-ID audit using the external AgentX DSA fixture.

The first graph writes ordinary projections and a fresh candidate queue.
Alternating graphs exercise reuse of the queue, the tie scratch and the
refinement generations. Compare every replay to stock AITER, not just the
last iteration. The selected set must be exact even for very large ties.
"""

import argparse

import torch
from aiter.ops.triton.attention.mqa_logits_mxfp4 import mxfp4_paged_mqa_logits
from aiter.ops.triton.topk_decode import top_k_per_row_decode_gluon
from test_parity_400k import make_400k_case

from vllm.models.kimi_k3.amd.dsa_persist_gfx1250 import monokernel as mk


def _capture(device, rows, width, seed, lengths, mode):
    batch = rows // width
    d = make_400k_case(rows, batch, width, lengths, 2560, mode, device, seed=seed)
    core = torch.empty((rows, 3072), device=device, dtype=torch.bfloat16)
    ids = torch.empty((rows, 2048), device=device, dtype=torch.int32)
    ws = mk.get_workspace(device)

    def run():
        mk.run_persist_dsa_decode(
            hidden_states=d["hidden"], w_front=d["w_front"], q_norm_w=d["q_nw"],
            kv_norm_w=d["kv_nw"], w_mid=d["w_mid"], k_norm_w=d["k_norm_w"],
            k_norm_b=d["k_norm_b"], w_uk_t=d["w_uk_t"], w_uv=d["w_uv"],
            w_o=None, idx_cache=d["idx_cache"], idx_slots=d["idx_slots"],
            idx_bt=d["idx_bt"], seq_lens=d["seq_lens"], mla_cache=d["mla_cache"],
            mla_slots=d["mla_slots"], mla_bt=d["mla_bt"], batch_size=batch,
            next_n=width, eps_q=1e-6, eps_kv=1e-6, eps_idx=1e-6,
            idx_softmax_scale=128**-0.5, mla_sm_scale=192**-0.5,
            skip_o_proj=True, core_out=core, topk_out=ids,
        )

    run()
    assert not ws.any_health_fault()
    shape = (batch, width, 32)
    logits = mxfp4_paged_mqa_logits(
        ws.q_payload[:rows].view(*shape, 64), ws.q_scales[:rows].view(*shape, 4),
        d["idx_cache"], ws.weights[:rows], d["seq_lens"], d["idx_bt"],
        max_model_len=1_000_000,
    )
    stock = torch.empty_like(ids)
    top_k_per_row_decode_gluon(logits, 1, d["seq_lens"], stock, 2048)
    want = stock.sort(dim=-1).values
    assert torch.equal(want, ids.sort(dim=-1).values), (rows, width, seed, mode)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Keep captured raw-pointer inputs live until replay is complete.
    return graph, ids, want, core, d


def _check(device, rows, width, length, repeats):
    mk.clear_weight_caches()
    modes = (
        "normal", "all_zero", "recency_tail_24k", "heavy_tie_50pct",
        "clustered", "near_equal_50k", "adv_20k_cluster", "sink_plus_recency",
    )
    cases = []
    for mode in modes:
        lengths = [length, 2048, 8193, 33147][:rows // width]
        seed = 292 if mode == "heavy_tie_50pct" else 290
        if rows == 16 and width == 8 and mode == "recency_tail_24k":
            lengths = [399908, 399908]
        cases.append(_capture(device, rows, width, seed, lengths, mode))
    ref = torch.stack([case[2] for case in cases])
    out = torch.empty((32, *ref.shape), device=device, dtype=torch.int32)
    for chunk in range(0, repeats, 32):
        n = min(repeats - chunk, 32)
        for i in range(n):
            for j, (graph, ids, *_) in enumerate(cases):
                graph.replay()
                out[i, j].copy_(ids)
        assert not mk.get_workspace(device).any_health_fault()
        bad = (out[:n].sort(dim=-1).values != ref).any(dim=-1)
        if bad.any():
            i, j, row = bad.nonzero()[0].tolist()
            raise AssertionError((rows, width, length, chunk + i, modes[j], row))
    print("PASS", rows, width, length, "graphs", repeats * len(modes), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=64)
    args = parser.parse_args()
    assert args.repeats > 0
    for m, n in [(16, 4), (8, 8), (16, 8), (6, 6), (12, 6), (1, 1)]:
        for size in (32321, 399908, 999999):
            _check(torch.device("cuda:0"), m, n, size, args.repeats)
