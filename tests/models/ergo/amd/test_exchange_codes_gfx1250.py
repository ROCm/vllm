# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill exchange behind attention with codes on the wire against the one that sends BF16
rows, quantized afterwards; the same behind a matrix that has sent its rows itself; and the
owners' choices of experts on every rank."""

import os
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250() and torch.cuda.device_count() >= 4):
    pytest.skip("four gfx1250 only", allow_module_level=True)

H, WORLD = 8192, 4
ROWS = (2560, 2563, 3001, 4097, 4099, 6140, 6145, 8192)
PAUSES = r"""
__device__ __attribute__((noinline)) void pause(unsigned k) {
  unsigned z = (unsigned)__builtin_readcyclecounter() * 2654435761u;
  z ^= blockIdx.x * 40503u ^ (threadIdx.x >> 5) * 7919u ^ k * 104729u;
  z = (z ^ z >> 13) * 0x5bd1e995u;
  z = __builtin_amdgcn_readfirstlane(z ^ z >> 15);
  if (z % 16) return;
  const unsigned long long start = __builtin_readcyclecounter();
  while (__builtin_readcyclecounter() - start < z / 16 % 70000) {}
}
#define DELAY(k) pause(k)
"""


def _rank(rank: int, port: int, pauses: bool) -> None:
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    from vllm.models.ergo.amd.ops import exchange_gfx1250
    from vllm.models.ergo.amd.ops.owned_matrix_gfx1250 import OwnedMatrix
    from vllm.models.ergo.amd.ops.shared_fp8_gfx1250 import quantize

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    address = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("gloo", init_method=address, rank=rank, world_size=WORLD)
    if pauses:
        exchange_gfx1250._CODES = PAUSES + exchange_gfx1250._CODES
    exchange_gfx1250.ROWS_MIN_TOKENS = min(ROWS)
    exchange = exchange_gfx1250.PrefillExchange(rank, dist.group.WORLD, device, max(ROWS))
    matrix = OwnedMatrix()
    why = matrix.prepare(torch.zeros(H, H // WORLD, dtype=torch.bfloat16, device=device))
    assert why is None, why
    torch.manual_seed(1)
    norms = [torch.rand(H, device=device) + 0.5 for _ in range(4)]
    for tokens in ROWS:
        assert exchange.sends_codes(tokens)
        rows = exchange.own_rows(tokens)
        share, own = -(-tokens // WORLD), rows.stop - rows.start
        for step in range(4):
            torch.manual_seed(100 * step + rank)
            heads = torch.randn(tokens, H // WORLD, device=device).to(torch.bfloat16)
            weight = (torch.randn(H, H // WORLD, device=device) / 45).to(torch.bfloat16)
            partial = gemm_a16w16(heads, weight)
            residual = torch.randn(share, H, device=device)
            args = (partial, residual, *norms, 1e-6, tokens, 2 * step)
            exchange.begin(tokens)
            stream, x = exchange(*args, codes=True)
            codes, scales = (t.clone() for t in exchange.codes(tokens))
            stream, x = stream[:own].clone(), x[rows].clone()
            assert exchange.takes_rows(tokens)
            torch.cuda.synchronize()
            slots = exchange._landing.view(2, WORLD - 1, -1, H)[0]
            behind = slots[:, -(-share // 256) * 256 :]
            behind.fill_(7)
            torch.cuda.synchronize()
            dist.barrier()
            time.sleep(0.002 * (step == rank))
            args2 = (matrix(heads, weight, exchange), *args[1:])
            stream2, x2 = exchange(*args2, codes=True)
            assert (behind == 7).all()
            assert torch.equal(stream2[:own], stream) and torch.equal(x2[rows], x)
            for got, first in zip(exchange.codes(tokens), (codes, scales)):
                assert torch.equal(got.view(torch.uint8), first.view(torch.uint8))
            for got, exact in zip((codes, scales), quantize(x)):
                exact = exact.view(torch.uint8).view(own, -1)
                assert torch.equal(got[rows].contiguous().view(torch.uint8), exact)

            torch.manual_seed(1000 * tokens + step)
            ids = torch.randint(0, 256, (tokens, 8), device=device, dtype=torch.int32)
            weights = torch.rand(tokens, 8, device=device)
            mine = weights[rows].contiguous(), ids[rows].contiguous()
            x.square()
            exchange.send_choices(*mine, tokens)
            got = [t.clone() for t in exchange.choices(tokens)]
            assert torch.equal(got[0], weights) and torch.equal(got[1], ids)

            want_stream, want = exchange(*args)
            for a, b in ((stream, want_stream[:own]), (x, want[rows])):
                error = (a.float() - b.float()).norm(dim=1) / b.float().norm(dim=1)
                assert error.max() < 1e-3, (rank, tokens, step, error.max().item())
            want_codes, want_scales = quantize(want.contiguous())
            other = codes.view(torch.uint8) != want_codes.view(torch.uint8)
            assert other.float().mean() < 1e-4 and other.float().mean(1).max() < 0.05
            assert (scales != want_scales.view_as(scales)).float().mean() < 1e-4
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("pauses", [False, True])
def test_codes_and_choices_reach_every_rank(pauses):
    mp.spawn(_rank, (29500 + os.getpid() % 1000, pauses), nprocs=WORLD)
