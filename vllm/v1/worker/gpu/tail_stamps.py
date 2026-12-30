# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional log of step times: VLLM_TAIL_STAMPS=<file>."""

import os
from collections import deque

import torch

_PATH = os.environ.get("VLLM_TAIL_STAMPS")
_steps: deque = deque()
_file = None


def stamp(name: str, reqs: int = 0, tokens: int = 0) -> None:
    if _PATH is None:
        return
    global _file
    if _file is None:
        from vllm.distributed.parallel_state import get_tp_group

        _file = open(f"{_PATH}.{get_tp_group().rank_in_group}", "a")
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    if name == "start":
        if _steps:
            _steps[-1][2].append(("next", event))
        _steps.append((reqs, tokens, [(name, event)]))
        while len(_steps) > 4 and _steps[0][2][-1][1].query():
            r, t, marks = _steps.popleft()
            t0 = marks[0][1]
            cells = [f"{n}={t0.elapsed_time(e) * 1e3:.0f}" for n, e in marks[1:]]
            _file.write(f"{r} {t} {' '.join(cells)}\n")
            _file.flush()
    elif _steps:
        _steps[-1][2].append((name, event))
