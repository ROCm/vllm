# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-reduce above 128 rows on AITER's own kernels instead of RCCL (gfx1250).

AITER picks the kernel from shape, type and group size alone, so every rank and every
captured graph takes the same path. Its limit is 32 MiB: 2,340 rows of 7,168 BF16.
Four GPUs, in a graph, RCCL against AITER: 240 rows 23.1 and 15.7 us, 585 rows 40.2
and 24.3, 1,754 rows 48.4 and 44.9, 2,340 rows 79.5 and 58.2.
"""

import functools


def load():
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    if not hasattr(CustomAllreduce, "select_lamport_ar"):
        raise ImportError("this AITER has no Lamport all-reduce")


@functools.cache
def _on():
    from vllm.models.kimi_k3.amd.hip_kernels import picked

    return "allreduce" in picked()


def packed(tensor):
    """Without gaps on every rank: AITER's rules look at the layout, and one rank on another path would hang."""
    return tensor.contiguous() if _on() else tensor


def takes(comm, tensor) -> bool:
    """Same answer on every rank: only the environment and the shape count."""
    return _on() and comm.aiter_ca.select_lamport_ar(tensor) is not None
