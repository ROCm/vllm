# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skips launches whose output still holds what they would write.

Decode steps of the same requests share their layout, and the host knows the token
counts of the GPU except for the drafts in flight. Both together prove for many of the
small launches around a step that the step before has already written their result.
"""

import os
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.utils.torch_utils import async_tensor_h2d

ENABLED = os.environ.get("VLLM_K31_STEP_REUSE", "0") == "1"


def max_unsettled_drafts(vllm_config: VllmConfig) -> int | None:
    """How far the host's num_computed_tokens can be ahead of the GPU's.

    None if the switch is off or the host does not know the rows of the GPU.
    """
    parallel_config = vllm_config.parallel_config
    speculative_config = vllm_config.speculative_config
    if (
        not ENABLED
        or parallel_config.pipeline_parallel_size > 1
        or parallel_config.prefill_context_parallel_size > 1
        or (
            speculative_config is not None
            and speculative_config.enable_adaptive_verification
        )
    ):
        return None
    return vllm_config.max_concurrent_batches * vllm_config.num_speculative_tokens


@dataclass(slots=True)
class StepBounds:
    # Request state index and query length of every row.
    layout: bytes
    # [num_reqs] The GPU's num_computed_tokens before the step is within these.
    lower: np.ndarray
    upper: np.ndarray

    def quotient(self, offset: int, divisor: int) -> np.ndarray | None:
        """(num_computed_tokens + offset) // divisor, or None if it is not certain."""
        quotient = (self.lower + offset) // divisor
        same = np.array_equal(quotient, (self.upper + offset) // divisor)
        return quotient if same else None

    def inside_block(self, block_size: int, num_new_tokens: np.ndarray) -> bool:
        """Whether no row can have a multiple of block_size tokens before it has
        num_new_tokens more."""
        first, last = self.lower - 1, self.upper + num_new_tokens
        return np.array_equal(first // block_size, last // block_size)


class InputReuse:
    """Returns the result of the last step again if its host-side key is the same.

    Nobody may write to the returned tensors."""

    def __init__(self, device: torch.device):
        self.device = device
        self._last: dict[str, tuple[Hashable, Any]] = {}

    def reset(self) -> None:
        self._last.clear()

    def get(self, name: str, key: Hashable, make: Callable[[], Any]) -> Any:
        last = self._last.get(name)
        if last is not None and last[0] == key:
            return last[1]
        value = make()
        if ENABLED:
            self._last[name] = (key, value)
        return value

    def upload(
        self,
        name: str,
        array: np.ndarray,
        dtype: torch.dtype | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.get(
            name,
            array.tobytes(),
            lambda: async_tensor_h2d(array, device=self.device, dtype=dtype, out=out),
        )
