# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP merge of the prefill for a caller that reads only its own rank's ids.

The all-gather sends the 4-byte scores of the candidates instead of 8-byte pairs of score and
id, over dimension 0, so nothing has to be reordered behind it. Each rank then marks which of
its own candidates are among the 2,048 best of all ranks. Equal scores at the cut go to the
lower rank first, so all ranks agree without the ids.
"""

import torch

from .own_select import K, load, own_select

__all__ = ["load", "merge", "takes"]


def takes(rows, k, world):
    """Shape alone decides, because the all-gather differs: every rank must agree."""
    return k == K and world in (2, 4, 8) and 0 < rows < 1 << 24


def merge(group, packed, out, rank):
    """Out [rows, K]: this rank's global ids that are among the K best of all ranks, else -1.

    packed: int64 [rows, K] of pack_dcp_candidates, or int32 [2, rows, K], scores then ~ids.
    """
    if packed.dtype == torch.int64:
        pairs = packed.contiguous().view(torch.int32).view(*packed.shape, 2)
        scores, low = pairs[..., 1].contiguous(), pairs[..., 0].contiguous()
    else:
        scores, low = packed
    own_select(group.all_gather(scores, dim=0).view(-1, *scores.shape), low, out, rank)
