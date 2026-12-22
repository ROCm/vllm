# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-ID check for C1 overflow on a signed, narrow candidate distribution.

Use only with unsigned refinement saturation present. Uses the same
test_parity_400k fixture path as check_tied_selection.
"""
import argparse
from unittest.mock import patch

import torch
from aiter.ops.triton.attention.mqa_logits_mxfp4 import mxfp4_paged_mqa_logits
from aiter.ops.triton.topk_decode import top_k_per_row_decode_gluon
from test_parity_400k import make_400k_case

from vllm.models.kimi_k3.amd.dsa_persist_gfx1250 import monokernel as mk


def _check(device, ctx, repeats):
    rows = width = 8
    batch = 1
    mk.clear_weight_caches()
    d = make_400k_case(rows, batch, width, [ctx], 2560, "normal", device, seed=277)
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


    # Every sampled key scores -4, every other key -2 except the last
    # page's first key at +4. The overflow sample usually contains
    # only -2, producing a shift-zero retry across the key sign bit.
    n_full = ctx // 64
    assert ctx % 64 == rows
    pages = 32 if ctx > 131072 else 16
    midpoint = [(2*i+1) * n_full // (2*pages) for i in range(pages)]
    flat = d["idx_cache"].view(-1, 4352)
    flat[:, 4096:].fill_(127)
    flat[:, :4096].zero_()
    flat[:, :4096:64].fill_(2)
    flat[d["idx_bt"][0, midpoint].long(), :4096:64] = 4
    flat[d["idx_bt"][0, n_full].long(), 0] = 10
    build = mk.build_persist_dsa_l1b

    def hook(*cfg):
        kernel, info = build(*cfg)
        assert info["spill"] == 0

        def launch(*args):
            ws.q_scales[:rows].fill_(127)
            ws.q_payload[:rows].zero_()
            ws.q_payload[:rows, 0, 0].fill_(2)
            ws.q_payload[:rows, 1, 0].fill_(10)
            ws.weights[:rows].zero_()
            ws.weights[:rows, 0].fill_(-2.)
            ws.weights[:rows, 1].fill_(4.)
            kernel(*args)
        return launch, info

    with patch.object(mk, "build_persist_dsa_l1b", hook):
        run()
        assert not ws.any_health_fault()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    logits = mxfp4_paged_mqa_logits(
        ws.q_payload[:rows].view(batch, width, 32, 64),
        ws.q_scales[:rows].view(batch, width, 32, 4),
        d["idx_cache"], ws.weights[:rows], d["seq_lens"], d["idx_bt"],
        max_model_len=1_000_000,
    )
    assert bool((logits[:, midpoint[0]*64] == -4).all())
    assert bool((logits[:, 0] == -2).all())
    assert bool((logits[:, n_full*64] == 4).all())
    stock = torch.empty_like(ids)
    top_k_per_row_decode_gluon(logits, 1, d["seq_lens"], stock, 2048)
    want = stock.sort(dim=-1).values
    assert torch.equal(want, ids.sort(dim=-1).values), (ctx, -1)
    ctrl = ws.get_ctrl_l1b(512)
    start = int(ctrl[mk.CTRL_REF_EPOCH])
    for i in range(repeats):
        graph.replay()
        assert not ws.any_health_fault()
        assert torch.equal(want, ids.sort(dim=-1).values), (ctx, i)
    refined = int(ctrl[mk.CTRL_REF_EPOCH]) - start
    assert refined >= repeats
    print("PASS", ctx, repeats * rows, "refines", refined, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=128)
    args = parser.parse_args()
    for ctx in (65544, 393224, 917512):
        _check(torch.device("cuda:0"), ctx, args.repeats)
