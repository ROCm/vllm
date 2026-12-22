# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER parity for the bounded Case A candidate histogram.

Run as a module with the AgentX test_parity_400k fixture on PYTHONPATH.
Exercises a negative interval, signed outliers, degenerate endpoints,
one-ULP separation, thousands of tied high keys, and NaNs.
"""
import argparse
from unittest.mock import patch

import torch
from aiter.ops.triton.attention.mqa_logits_mxfp4 import mxfp4_paged_mqa_logits
from aiter.ops.triton.topk_decode import top_k_per_row_decode_gluon
from test_parity_400k import make_400k_case

from . import monokernel as mk
from .front_idx import TAB_GT_TOT, TAB_SMP_HI, TAB_THRESH


def _check(device, ctx, repeats, mode):
    rows = width = 8
    batch = 1
    mk.clear_weight_caches()
    d = make_400k_case(rows, batch, width, [ctx], 2560, "normal", device, seed=277)
    d["idx_slots"] = d["idx_slots"].long()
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

    # All 32 midpoint pages initially score -4. First 80 unsampled
    # pages score -2. Remaining keys score -8. Set two sample keys
    # and the final unsampled key to challenge the upper bound.
    n_full = ctx // 64
    assert ctx % 64 == rows
    pages = 32 if ctx > 131072 else 16
    midpoint = [(2*i+1) * n_full // (2*pages) for i in range(pages)]
    flat = d["idx_cache"].view(-1, 4352)
    flat[:, 4096:].fill_(127)
    flat[:, :4096].zero_()
    flat[:, :4096:64].fill_(6)
    flat[d["idx_bt"][0, :80].long(), :4096:64] = 2
    flat[d["idx_bt"][0, midpoint].long(), :4096:64] = 4
    end = d["idx_bt"][0, n_full].long()
    p0 = d["idx_bt"][0, midpoint[0]].long()
    flat[p0, 0] = 4
    flat[p0, 1] = 2
    if mode != "same":
        flat[p0, 64] = 2 if mode != "tight" else 10
    flat[end, 0] = 4
    flat[end, 1] = 2
    if mode == "nan":
        flat[end, 2] = 6
    if mode == "huge":
        flat[end, 4096] = 239
    if mode == "nanpair":
        flat[p0, 2] = 6
        flat[p0, 66] = 6
    if mode == "many":
        flat[d["idx_bt"][0, :80].long(), 1:4096:64] = 2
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
            ws.q_payload[:rows, 2, 1].fill_(2)
            ws.weights[:rows, 2].fill_(8.)
            # Opposite infinities from two head reductions give a true NaN.
            ws.q_payload[:rows, 3, 2].fill_(2)
            ws.q_payload[:rows, 19, 2].fill_(2)
            ws.weights[:rows, 3].fill_(1e38)
            ws.weights[:rows, 19].fill_(-1e38)
            ws.weights[:rows, 1].fill_(-3.999999761581421 if mode == "tight" else 4.)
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
    threshold = int(ws.idx_tab[0, TAB_THRESH]) & 0xFFFFFFFF
    high = int(ws.idx_tab[0, TAB_SMP_HI]) & 0xFFFFFFFF
    expected = {"same": 0x3F7FFFFF, "tight": 0x3F800000, "nanpair": 0xFFFFFFFF}
    assert threshold == 0x3F7FFFFF
    assert high == expected.get(mode, 0x3FFFFFFF), (mode, hex(high))
    assert int(ws.idx_tab[0, TAB_GT_TOT]) in (5122, 5123)
    if mode == "nan":
        assert logits[:, n_full * 64].isnan().all()
    if mode == "nanpair":
        i = midpoint[0] * 64
        assert logits[:, i:i+2].isnan().all()
    if mode == "huge":
        assert (logits[:, n_full * 64] > 1e34).all()
    print("DATA", mode, hex(threshold), hex(high), flush=True)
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
    assert refined == 0
    print("PASS", ctx, repeats * rows, "refines", refined, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=128)
    args = parser.parse_args()
    assert args.repeats > 0
    for mode in ("normal", "tight", "same", "huge", "many", "nan", "nanpair"):
        _check(torch.device("cuda:0"), 393224, args.repeats, mode)
