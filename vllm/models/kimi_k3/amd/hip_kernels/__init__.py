# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP kernels of Kimi K3.1 for gfx1250.

Each one has the call and the results of the kernel it replaces. A shape that it
does not take goes to the installed kernel.

VLLM_K31_HIP_KERNELS picks them: unset = the default set, 0 = none, or names
separated by commas.
"""

import functools
import importlib
import logging
import os

logger = logging.getLogger("vllm.k31_hip_kernels")

# name -> (module below this package, on by default)
KERNELS = {
    "sparse_decode": ("sparse_decode", False),
    "kda_prefill": ("kda_prefill", False),
    "exchange": ("exchange.merge", False),
    "kda_decode": ("kda_decode.kda2", False),
    "dcp_merge": ("dcp_merge.dcp_merge", False),
    "mqa_prefill": ("mqa_prefill.mqa_prefill", False),
    "sparse_prefill": ("sparse_prefill.sparse_prefill", False),
    "topk_prefill": ("topk_prefill.topk_prefill", False),
    "mqa_decode": ("mqa_decode.paged_index", False),
    "topk_decode": ("topk_decode.tkd", False),
    "lse_correction": ("lse_correction.lse", False),
    "q_pack": ("q_pack.qpack", False),
    "topk_pack": ("topk_pack.topk_pack", False),
    "kda_conv": ("kda_conv.kda_conv", False),
    "own_select": ("own_select.merge", False),
    "allreduce": ("allreduce", False),
    "gather": ("gather", False),
    "gather_order": ("gather_order.gather_order", False),
    "index_step": ("index_step", False),
    "vup_exchange": ("vup_exchange.vupx", False),
}


# Kernels whose FlyDSL version in AITER replaces the library here.
# kda_prefill, lse_correction and sparse_prefill stay with their library.
# VLLM_K31_FLYDSL_KERNELS overrides the set: 0 = none, all, or names separated by commas.
FLYDSL: set[str] = {
    "dcp_merge",
    "exchange",
    "kda_conv",
    "kda_decode",
    "mqa_decode",
    "mqa_prefill",
    "own_select",
    "q_pack",
    "sparse_decode",
    "topk_decode",
    "topk_pack",
    "topk_prefill",
    "vup_exchange",
}


@functools.cache
def flydsl_kernel(name: str) -> bool:
    """True if the kernel runs from AITER, False if from the library here."""
    value = os.environ.get("VLLM_K31_FLYDSL_KERNELS", "").strip()
    if not value:
        return name in FLYDSL
    if value in ("0", "none"):
        return False
    return name in FLYDSL and (
        value == "all" or name in {n.strip() for n in value.split(",")}
    )


def picked() -> set[str]:
    """Names that the environment asks for."""
    value = os.environ.get("VLLM_K31_HIP_KERNELS", "").strip()
    if value in ("0", "none"):
        return set()
    if value in ("", "1"):
        return {name for name, (_, default) in KERNELS.items() if default}
    names = {name.strip() for name in value.split(",") if name.strip()}
    if unknown := names - KERNELS.keys():
        raise ValueError(f"VLLM_K31_HIP_KERNELS: unknown {sorted(unknown)}")
    return names


@functools.cache
def hip_kernel(name: str):
    """Module of the kernel. None: it is off or cannot be loaded."""
    if name not in picked():
        return None
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return None
    from vllm.platforms.rocm import on_gfx1250

    if not on_gfx1250():
        return None
    try:
        module = importlib.import_module(f"{__name__}.{KERNELS[name][0]}")
        module.load()
    except Exception as error:
        logger.warning("HIP kernel %s is not used: %s", name, error)
        return None
    logger.info("HIP kernel %s is on", name)
    return module


def takes_prefill_top_k(
    logits, row_starts, row_ends, indices, k, rank, world_size, interleave
):
    """True if our prefill top-k is on, does this call and is the fastest one for it.

    vLLM asks for AITER's radix top-k first at few rows. Ours is faster there too.
    """
    if world_size > 1 and (mod := hip_kernel("topk_pack")) is not None:
        if mod.takes(logits, row_starts, row_ends, k, rank, world_size, interleave):
            return True
    mod = hip_kernel("topk_prefill")
    return mod is not None and mod.takes(logits, row_starts, row_ends, indices, k)


def top_k_per_row_decode_gluon(logits, next_n, seq_lens, indices, k=2048, values=None):
    """Gluon top-k always uses stable ties. Preserve AITER's return convention."""
    mod = hip_kernel("topk_decode")
    if mod is not None and mod.try_top_k_decode(
        logits, next_n, seq_lens, indices, k, values
    ):
        return indices
    from aiter.ops.triton.topk_decode import top_k_per_row_decode_gluon as fallback

    return fallback(logits, next_n, seq_lens, indices, k, values)
