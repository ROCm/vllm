# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1 KDA decode monokernel for gfx1250 (MI455X).

`kda_mono_core` runs f_b_proj, the short causal conv, the gate chain, the FP32
delta-rule recurrence (with ReplaySSM records) and the gated RMSNorm of one KDA
decode layer in a single launch, one workgroup per (sequence, head), with no
cross-workgroup waits. `kda_mono_gemm` is the TDM + WMMA skinny BF16 GEMM for
in_proj / o_proj. The HIP source is JIT-built on first use.
"""

import os

from torch.utils.cpp_extension import load

# Tokens per sequence in one verify window (1 + K) the core kernel is built for.
MAX_TOKENS_PER_SEQ = 8

_SOURCE = os.path.join(os.path.dirname(__file__), "kda_mono_gfx1250.cu")
_module = None


def load_kda_mono(build_directory: str | None = None, save_temps: bool = False):
    """Build (once) and return the extension exposing kda_mono_core / kda_mono_gemm."""
    global _module
    if _module is None:
        cflags = ["-O3", "--offload-arch=gfx1250"]
        if save_temps:
            cflags.append("-save-temps")
        _module = load(
            name="kda_mono_gfx1250",
            sources=[_SOURCE],
            extra_cuda_cflags=cflags,
            build_directory=build_directory,
            with_cuda=True,
        )
    return _module
