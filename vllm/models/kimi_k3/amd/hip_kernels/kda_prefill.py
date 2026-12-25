# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FlashKDA public entry point is owned by AITER."""


def load():
    from aiter.ops.triton._triton_kernels.kimi_delta_attn.flash_kda_onepass import _hip

    if _hip() is None:
        raise ImportError("no one-pass FlashKDA kernels")
