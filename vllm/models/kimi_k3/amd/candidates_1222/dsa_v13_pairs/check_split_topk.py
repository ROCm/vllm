# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-device DSA split top-k replay and resource checks for gfx1250.

Run with the project's GPU safety wrapper, the same vLLM/AITER imports as
serving, and no concurrent users of the selector scratch on that device.
"""

import torch
from aiter.ops.triton.topk_decode import top_k_per_row_decode_gluon

from vllm.models.kimi_k3.amd.ops.dsa_split_topk import _scratch, run_split_topk

_LENGTHS = (
    0, 1, 2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193,
    65535, 65536, 65537, 131071, 131072, 131073, 524287, 524288, 524289, 999999, 1000000,
)
_LAYOUTS = (
    # Width, extra input columns, extra output columns, starting column.
    (8193, 0, 0, 0),
    (8193, 31, 128, 1),
    (65543, 9, 12, 2),
    (1000000, 0, 0, 0),
    (999997, 3, 3, 2),
    (1000000, 19, 3, 1),
    (1000000, 32, 4096, 16),
)


def _fill(x, case):
    if case == 0:
        x.normal_()
    elif case == 1:
        x.random_(-2, 3)
    elif case == 2:
        x.zero_()
    elif case == 3:
        x.fill_(-0.0)
        x[:, ::3] = 0.0
    elif case == 4:
        x.normal_()
        x[:, ::32] = float("inf")
        x[:, ::64] = float("nan")
    elif case == 5:
        x.fill_(-100.0)
        x[:, :4096].normal_()
    else:
        x.copy_(torch.arange(x.size(1), device=x.device, dtype=x.dtype))


def _check(rows, width, pad, out_pad, start):
    dev = torch.device("cuda:0")
    x = torch.empty((rows, width + pad), device=dev)[:, start : start + width]
    result = torch.full((rows, 2048 + out_pad), -888, device=dev, dtype=torch.int32)
    expected = result.clone()
    got = result[:, start : start + 2048]
    want = expected[:, start : start + 2048]
    lengths = torch.zeros(rows + 4, device=dev, dtype=torch.int32)[1 : rows + 1]

    # Warm both kernels and allocate the shared scratch before capture.
    top_k_per_row_decode_gluon(x, 1, lengths, want, 2048)
    kernels = run_split_topk(x, lengths, got)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_split_topk(x, lengths, got)
    for i in range(14):
        sizes = [
            min(width, _LENGTHS[(r + i * 9) % len(_LENGTHS)]) for r in range(rows)
        ]
        lengths.copy_(torch.tensor(sizes, dtype=torch.int32, device=dev))
        _fill(x, i % 7)
        top_k_per_row_decode_gluon(x, 1, lengths, want, 2048)
        graph.replay()
        assert torch.equal(result, expected), (rows, width, pad, out_pad, start, i)
    if not pad and width == 1000000:
        for _ in range(100):
            run_split_topk(x, lengths, got)
        for _ in range(50):
            graph.replay()
        assert torch.equal(result, expected)
    assert (result[:, :start] == -888).all()
    assert (result[:, start + 2048 :] == -888).all()
    for kernel in kernels:
        assert kernel.n_spills == 0 and kernel.metadata.shared < 320 * 1024


def _check_concentrated(rows):
    # At 262144 keys AITER samples the first four keys of each 256.
    # Keep all samples zero. Put exact counts of strict candidates inside
    # the final split so ranks 4096..8191 must come from overflow for G > 8.
    width = 262144
    dev = torch.device("cuda:0")
    x = torch.zeros((rows, width), device=dev)
    lengths = torch.full((rows,), width, dtype=torch.int32, device=dev)
    sizes = (2047, 2048, 4095, 4096, 4097, 5119, 5120, 5121, 8191, 8192, 8193)
    n = torch.tensor([sizes[r % len(sizes)] for r in range(rows)], device=dev)
    idx = torch.arange(width - 9000, width, device=dev)
    valid = (idx % 256) >= 4
    rank = valid.cumsum(dim=0)
    x[:, -9000:] = torch.where(valid & (rank <= n[:, None]), rank.float(), 0.0)
    got = torch.empty((rows, 2048), dtype=torch.int32, device=dev)
    want = torch.empty_like(got)
    top_k_per_row_decode_gluon(x, 1, lengths, want, 2048)
    run_split_topk(x, lengths, got)
    assert torch.equal(got, want), (rows, "concentrated")
    splits = (512 if rows >= 36 else 256) // rows
    splits = min(splits, 8) if rows > 48 else splits
    counts = _scratch(x.device)[3][:rows, :splits]
    assert torch.equal(counts[:, -1], n.to(torch.int32))
    assert not counts[:, :-1].any()


if __name__ == "__main__":
    torch.manual_seed(241)
    for rows in (18, 24, 30, 32, 36, 40, 42, 48, 56, 64):
        _check_concentrated(rows)
        for layout in _LAYOUTS:
            _check(rows, *layout)
        print(f"PASS {rows} rows across {len(_LAYOUTS)} layouts", flush=True)
