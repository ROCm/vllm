# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-gather of a tensor-parallel (or equal DCP) group without RCCL's slow parts (gfx1250).

Up to AITER's size cap (8 MiB per rank with four ranks, 16 MiB with two) the data go through AITER's
Lamport all-gather, and gathers over an inner dimension also in up to CHUNKS pieces of whole rows.
Above that RCCL gathers over dimension 0 and torch reorders the result element by element: as 8-byte
elements that copy is up to four times as fast. The bits are the same.
Only the environment, shape, type and group size decide, so every rank and every captured graph takes
the same path; a tensor with gaps is packed first, on every rank alike.
"""

import functools
import math

import torch

CHUNKS = 4


def load():
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    if not hasattr(CustomAllreduce, "lamport_all_gather"):
        raise ImportError("this AITER has no Lamport all-gather")


@functools.cache
def _on():
    from vllm.models.kimi_k3.amd.hip_kernels import hip_kernel

    return hip_kernel("gather") is not None


def try_all_gather(comm, tensor, dim):
    """The gathered tensor, or None: then the installed path. dim >= 0."""
    if comm is None or comm.disabled or not tensor.numel() or not _on():
        return None
    ca, tensor = comm.aiter_ca, tensor.contiguous()
    size, ranks = tensor.shape, ca.world_size
    shape = size[:dim] + (ranks * size[dim],) + size[dim + 1 :]
    if dim == 0:
        return (
            ca.lamport_all_gather(tensor, 0).view(shape)
            if ca.should_lamport_ag(tensor, 0)
            else None
        )
    flat = tensor.view(-1, math.prod(size[dim:]))
    rows = ca._lamport_max_bytes // (flat.shape[1] * flat.element_size()) // 16 * 16
    if ca.should_lamport_ag(flat, -1):
        return ca.lamport_all_gather(flat, -1).view(shape)
    if (
        not rows
        or flat.shape[0] > CHUNKS * rows
        or not ca.should_lamport_ag(flat[:rows], -1)
    ):
        return None
    out = flat.new_empty((flat.shape[0], ranks * flat.shape[1]))
    for r in range(0, flat.shape[0], rows):
        ca.lamport_all_gather(flat[r : r + rows], -1, out[r : r + rows])
    return out.view(shape)


def words(tensor, dim):
    """The tensor as 8-byte elements for a gather over dim > 0 on RCCL, or as it is. View the result back."""
    if (
        dim == 0
        or not tensor.numel()
        or tensor.shape[-1] * tensor.element_size() % 8
        or not _on()
    ):
        return tensor
    tensor = tensor.contiguous()
    if tensor.storage_offset() * tensor.element_size() % 8:
        tensor = tensor.clone()
    return tensor.view(torch.int64)
