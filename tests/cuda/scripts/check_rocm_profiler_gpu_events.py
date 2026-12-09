# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run an offline LLM under the torch profiler in a process that initializes HIP
before or after importing vllm (the argument), and check that the EngineCore
trace recorded GPU kernels.

Initializing HIP makes EngineCore a spawned child, as it is for a script that
touches CUDA before building its LLM.
"""

import contextlib
import gzip
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

if sys.argv[1] == "before_vllm_import":
    torch.cuda.init()

from vllm import LLM, SamplingParams  # noqa: E402

if sys.argv[1] == "after_vllm_import":
    torch.cuda.init()

MODEL = "vllm/tiny-random-LlamaForCausalLM"


def count_kernel_events(trace: Path) -> int:
    opener = gzip.open if trace.suffix == ".gz" else open
    with opener(trace, "rt") as f:
        events = json.load(f)["traceEvents"]
    return sum(1 for event in events if event.get("cat") == "kernel")


def wait_for_kernel_events(trace_dir: str) -> int:
    deadline = time.monotonic() + 60
    while True:
        counts = []
        for trace in Path(trace_dir).rglob("*.json*"):
            # A trace that is still being written does not parse yet.
            with contextlib.suppress(EOFError, OSError, ValueError):
                counts.append(count_kernel_events(trace))
        if counts or time.monotonic() > deadline:
            return sum(counts)
        time.sleep(1)


def main() -> int:
    with tempfile.TemporaryDirectory() as trace_dir:
        llm = LLM(
            model=MODEL,
            enforce_eager=True,
            max_model_len=256,
            gpu_memory_utilization=0.2,
            profiler_config={"profiler": "torch", "torch_profiler_dir": trace_dir},
        )
        llm.generate(["warmup"], SamplingParams(max_tokens=2))
        llm.start_profile()
        llm.generate(["Hello world"], SamplingParams(max_tokens=4))
        llm.stop_profile()
        kernels = wait_for_kernel_events(trace_dir)
        print(f"kernel_events={kernels}")
        return 0 if kernels > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
