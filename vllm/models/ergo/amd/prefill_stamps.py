# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional log of prefill step times: VLLM_ERGO_PREFILL_STAMPS=<file>."""

import os
import time
from contextlib import contextmanager

import torch

FILE = os.environ.get("VLLM_ERGO_PREFILL_STAMPS")
_pending: list[tuple] = []


@contextmanager
def stamp(rows: int, active: bool = True):
    if FILE is None or torch.cuda.is_current_stream_capturing():
        yield
        return
    while _pending and _pending[0][3].query():
        n, host, start, end = _pending.pop(0)
        with open(f"{FILE}.{torch.distributed.get_rank()}", "a") as f:
            f.write(f"{n} {host * 1e3:.2f} {start.elapsed_time(end):.2f}\n")
    if not active:
        yield
        return
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    t0 = time.perf_counter()
    yield
    host = time.perf_counter() - t0
    end.record()
    _pending.append((rows, host, start, end))
