"""Benchmark wvSplitK / wvSplitKQ skinny GEMMs vs PyTorch on gfx1250."""
import math
import torch
import vllm._custom_ops as ops
from vllm.utils.platform_utils import num_compute_units

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

# Typical LLM decode shapes: (N, K, M) = (batch, hidden_in, hidden_out)
SHAPES = [
    (1, 4096, 4096),
    (4, 4096, 4096),
    (1, 8192, 8192),
    (4, 8192, 8192),
    (1, 14336, 4096),   # FFN up-proj in Llama-70B style
    (4, 14336, 4096),
    (1, 28672, 8192),
]

WARMUP = 20
ITERS  = 100


def _bench(fn, warmup=WARMUP, iters=ITERS):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


def run():
    cu = num_compute_units()
    print(f"CU count: {cu}")
    print(f"{'dtype':>5}  {'N':>3}  {'K':>6}  {'M':>6}  "
          f"{'pytorch_ms':>12}  {'wvSplitK_ms':>14}  {'speedup':>8}")
    print("-" * 60)

    for dtype_name, dtype in DTYPE_MAP.items():
        for n, k, m in SHAPES:
            A = torch.rand(n, k, dtype=dtype, device="cuda") * 0.1
            B = torch.rand(m, k, dtype=dtype, device="cuda") * 0.1

            # PyTorch baseline (rocBLAS under the hood)
            pt_ms = _bench(lambda: torch.nn.functional.linear(A, B))

            # wvSplitK
            try:
                wv_ms = _bench(
                    lambda: ops.wvSplitK(B, A.view(-1, A.size(-1)), cu)
                )
                speedup = pt_ms / wv_ms
            except Exception as e:
                wv_ms = float("nan")
                speedup = float("nan")

            print(f"{dtype_name:>5}  {n:>3}  {k:>6}  {m:>6}  "
                  f"{pt_ms:>12.4f}  {wv_ms:>14.4f}  {speedup:>8.2f}x")


if __name__ == "__main__":
    run()
