# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1 KDA decode monokernel for gfx1250 (MI455X).

`kda_mono_core` fuses f_b_proj, the short causal conv, the lower-bound gate, the FP32
delta-rule recurrence (both in-slot and A2 external ReplaySSM records) and the gated
RMSNorm into one HIP launch (1 WG/seq-head, 32 waves, Cycle-1 TDM state load, zero
cross-WG waits).
"""

import os

from torch.utils.cpp_extension import load

MAX_TOKENS_PER_SEQ = 8
MAX_DECODE_TOKENS = 512

_SOURCE = os.path.join(os.path.dirname(__file__), "kda_mono_gfx1250.cu")
_module = None


def load_kda_mono(build_directory: str | None = None, save_temps: bool = False):
    """Build (once) and return the extension exposing kda_mono_core."""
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
