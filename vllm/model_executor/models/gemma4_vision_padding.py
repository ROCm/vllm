# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Remove trailing CPU image padding without discarding valid patches."""

import torch


def trim_image_padding(pixel_values, position_ids, pooling_kernel_size: int):
    """Keep complete pooling cells and every non-padding patch in a batch."""
    if (
        not isinstance(pixel_values, torch.Tensor)
        or not isinstance(position_ids, torch.Tensor)
        or position_ids.device.type != "cpu"
        or pixel_values.device.type != "cpu"
        or position_ids.ndim != 3
        or pixel_values.ndim != 3
        or position_ids.shape[:2] != pixel_values.shape[:2]
        or position_ids.numel() == 0
    ):
        return pixel_values, position_ids
    valid = (position_ids != -1).any(dim=-1)
    length = int(valid.sum(dim=-1).max().item())
    cell_size = pooling_kernel_size**2
    if (
        0 < length < position_ids.shape[1]
        and length % cell_size == 0
        and not valid[:, length:].any().item()
    ):
        return (
            pixel_values[:, :length].contiguous(),
            position_ids[:, :length].contiguous(),
        )
    return pixel_values, position_ids
