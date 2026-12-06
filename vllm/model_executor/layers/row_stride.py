# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Asking the op that produces a tensor for a row layout.

A kernel that wants the rows of its [M, K] input `row_stride` elements apart
calls `with_row_stride` on it. In a graph vLLM compiles that leaves a marker,
`vllm::with_row_stride`, which the compiler resolves from what produces the
tensor:

- an attention layer whose backend sets `supports_output_row_stride` writes
  its output with that stride (vllm/compilation/row_stride.py);
- an ATen op is followed by a pad, which Inductor folds into it
  (RowStrideMarkerPass);
- anything else leaves the rows dense: laying them out would take a copy.
"""

import torch

from vllm.utils.torch_utils import direct_register_custom_op


def pad_rows(x: torch.Tensor, row_stride: int) -> torch.Tensor:
    """A copy of the [M, K] `x` with its rows `row_stride` elements apart."""
    k = x.shape[1]
    return torch.nn.functional.pad(x, (0, row_stride - k))[:, :k]


def _with_row_stride_fake(x: torch.Tensor, row_stride: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], row_stride))[:, : x.shape[1]]


# Only runs if the marker outlives compilation; the compiler replaces it.
direct_register_custom_op(
    op_name="with_row_stride",
    op_func=pad_rows,
    mutates_args=[],
    fake_impl=_with_row_stride_fake,
)


def with_row_stride(x: torch.Tensor, row_stride: int) -> torch.Tensor:
    """Ask for the rows of the [M, K] `x` to be `row_stride` elements apart.

    A request, not a guarantee: the caller must take dense rows as well.
    Uncompiled code keeps `x` as it is.
    """
    if row_stride == x.shape[1] or not torch.compiler.is_compiling():
        return x
    return torch.ops.vllm.with_row_stride(x, row_stride)
