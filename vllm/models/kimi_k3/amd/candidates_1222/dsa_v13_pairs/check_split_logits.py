# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare AITER and split-major DSA decode logits on one wrapped GPU."""

import torch
from aiter.ops.triton.attention.mqa_logits_mxfp4 import mxfp4_paged_mqa_logits

from vllm.models.kimi_k3.amd.ops.dsa_split_logits import launch_split_logits


def _check(batch, next_n, width, pad):
    rows = batch * next_n
    dev = torch.device("cuda:0")
    q = torch.randint(256, (batch, next_n, 32, 64), device=dev, dtype=torch.uint8)
    qs = torch.randint(121, 130, (batch, next_n, 32, 4), device=dev, dtype=torch.uint8)
    w = torch.randn(rows, 32, device=dev)
    # Reuse physical pages. Exercise both padded and dense page strides.
    cache = torch.randint(256, (137, 64 + pad, 1, 68), device=dev, dtype=torch.uint8)
    cache = cache[:, :64]
    cache.view(137, -1)[:, 4096:].random_(120, 130)
    nblocks = (width + 63) // 64
    table = torch.randint(
        -1, 139, (batch, nblocks + pad), dtype=torch.int32, device=dev
    )[:, :nblocks]
    lens = torch.zeros(rows, device=dev, dtype=torch.int32)
    args = q, qs, cache, w, lens, table
    sentinel = -987654.0
    want = torch.full((rows, width + pad), sentinel, device=dev)
    got = want.clone()
    out = got[:, :width]

    def reference():
        mxfp4_paged_mqa_logits(*args, max_model_len=width, out=want[:, :width])

    reference()
    ker = launch_split_logits(*args, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_split_logits(*args, out)
    sizes = (0, 1, 31, 32, 33, 63, 64, 65, 2047, 2048, 2049, 8193, 97929,
             131072, 396741, 468621, width - 1, width)
    for i in range(12):
        values = [min(width, sizes[(j + i * 5) % len(sizes)]) for j in range(rows)]
        if i >= 8:
            values = [width] * rows if i == 8 else [0] * rows
            if i in (9, 10):
                values[0 if i == 9 else -1] = width
        lens.copy_(torch.tensor(values, dtype=torch.int32, device=dev))
        want.fill_(sentinel)
        got.fill_(sentinel)
        reference()
        graph.replay()
        assert torch.equal(want.view(torch.int32), got.view(torch.int32))
        if pad:
            assert (got[:, width:] == sentinel).all()
    lens.fill_(width)
    reference()
    for _ in range(100):
        launch_split_logits(*args, out)
    for _ in range(50):
        graph.replay()
    assert torch.equal(want.view(torch.int32), got.view(torch.int32))
    assert ker.n_spills == 0 and ker.metadata.shared < 320 * 1024
    print("PASS", batch, next_n, width, pad, "LDS", ker.metadata.shared,
          "VGPR", ker.n_regs, "spills", ker.n_spills, flush=True)


if __name__ == "__main__":
    torch.manual_seed(243)
    for batch, next_n in [(b, n) for n in (6, 8) for b in range(3, 9)]:
        for width, pad in [(8193, 8), (131071, 8), (1000000, 0), (999997, 8)]:
            _check(batch, next_n, width, pad)
