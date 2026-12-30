# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Finished launches of Triton kernels, kept per shape by AITER's `fast_launch`."""

import functools
from types import ModuleType
from typing import Any

import torch


@functools.cache
def _fast_launch() -> ModuleType | None:
    """The AITER module, or None if AITER is missing or has no launch plans."""
    try:
        from aiter.ops.triton.utils import fast_launch
    except ImportError:
        return None
    return fast_launch if hasattr(fast_launch, "call_key") else None


class LaunchPlans:
    """Launches of one plain `@triton.jit` kernel by a function whose launch follows
    from the shapes, strides, dtypes and devices of its tensors and its options.
    """

    def __init__(self, kernel: Any) -> None:
        self._kernel = kernel
        self._fast: Any = None
        self._plans: dict[tuple, Any] = {}

    def key(self, *args: Any) -> tuple | None:
        """Key of a call with these tensors and options. None: do not keep it."""
        module = _fast_launch()
        if module is None or torch.compiler.is_compiling():
            return None
        return module.call_key(*args)

    def repeat(self, key: tuple | None, *tensors: torch.Tensor) -> bool:
        """Launch like the first call with `key`. False: there was no such call."""
        plan = self._plans.get(key) if key is not None else None
        if plan is None:
            return False
        plan(*tensors)
        return True

    def launch(self, key: tuple | None, grid: tuple, *args: Any, **kwargs: Any) -> None:
        """Launch, and keep it for `repeat`, which gets the tensors in this order."""
        module = _fast_launch()
        if key is None or module is None:
            self._kernel[grid](*args, **kwargs)
            return
        if self._fast is None:
            self._fast = module.fast_launch(self._kernel, by_specialization=True)
        if len(self._plans) >= 256:
            self._plans.clear()
        self._plans[key] = self._fast.plan(grid, *args, **kwargs)
