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
MAX_PERSIST_TOKENS = 48

_SOURCE = os.path.join(os.path.dirname(__file__), "kda_mono_gfx1250.cu")
_module = None
_persist_avail: bool | None = None


def is_kda_persist_available() -> bool:
    """Return True when the persistent FlyDSL gfx1250 KDA monokernel is importable."""
    global _persist_avail
    if _persist_avail is None:
        try:
            import flydsl  # noqa: F401
            from vllm.models.kimi_k3.amd.kda_mono import (  # noqa: F401
                kda_persist_gfx1250,
            )

            _persist_avail = True
        except Exception:
            _persist_avail = False
    return _persist_avail


def load_kda_persist():
    """Return the persistent FlyDSL gfx1250 KDA monokernel module."""
    from vllm.models.kimi_k3.amd.kda_mono import kda_persist_gfx1250

    return kda_persist_gfx1250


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
        from vllm.models.kimi_k3.amd.hip_kernels import hip_kernel

        if (kernel := hip_kernel("kda_decode")) is not None:
            _module = kernel.wrap(_module)
    return _module
