# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test that a spawned EngineCore keeps torch.profiler's GPU records on ROCm."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from vllm.platforms import current_platform

SCRIPT = Path(__file__).parent / "scripts" / "check_rocm_profiler_gpu_events.py"


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
@pytest.mark.parametrize("hip_init", ["before_vllm_import", "after_vllm_import"])
def test_engine_core_trace_has_gpu_kernels(hip_init):
    # Importing vllm sets this in the pytest process; the script must set it itself.
    env = dict(os.environ)
    env.pop("ROCPROFILER_REGISTER_FORCE_LOAD", None)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), hip_init],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
