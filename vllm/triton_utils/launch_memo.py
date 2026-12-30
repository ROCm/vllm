# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repeats launches of Triton kernels with new pointers: the first call notes the compiled kernels
and their arguments."""

import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.triton_utils.prepared_launch import current_raw_stream

logger = init_logger(__name__)

MIN_ROWS = int(os.environ.get("VLLM_LAUNCH_MEMO_MIN_ROWS", "1"))
CHECK = os.environ.get("VLLM_LAUNCH_MEMO_CHECK") == "1"
_lock = threading.Lock()
_ARGUMENT_FORMS = {"*": "Q", "i64": "q", "u64": "Q", "i32": "i", "u32": "I", "fp32": "f"}


class _Recorder:

    def __enter__(self) -> list[tuple]:
        from triton.runtime import driver
        from triton.runtime.jit import JITFunction

        _lock.acquire()
        self.launches: list[tuple] = []
        self.cls, self.run = JITFunction, JITFunction.run
        thread, launches, run = threading.get_ident(), self.launches, self.run

        def noting_run(fn, *args, grid, warmup, **kwargs):
            if threading.get_ident() != thread or warmup:
                return run(fn, *args, grid=grid, warmup=warmup, **kwargs)
            sizes = [grid]

            def computed(meta):
                sizes[0] = grid(meta)
                return sizes[0]

            kernel = run(
                fn, *args, grid=computed if callable(grid) else grid, warmup=warmup, **kwargs
            )
            binder = fn.device_caches[driver.active.get_current_device()][4]
            launches.append((kernel, sizes[0], list(binder(*args, **kwargs)[0].values())))
            return kernel

        JITFunction.run = noting_run
        return launches

    def __exit__(self, *exc) -> None:
        self.cls.run = self.run
        _lock.release()


class _Plan:
    __slots__ = ("allocs", "launches", "outputs", "single", "device", "forms")

    def __init__(self, inputs, result, launches, temps: bool) -> None:
        self.single = isinstance(result, torch.Tensor)
        outputs = (result,) if self.single else tuple(result)
        self.device = inputs[0].device
        spans = []
        for i, x in enumerate(inputs):
            last = sum((n - 1) * s for n, s in zip(x.shape, x.stride()))
            spans.append((x.data_ptr(), x.data_ptr() + (last + 1) * x.itemsize, i))
        starts = {s[0] for s in spans}
        if len(starts) != len(spans):
            raise ValueError("two inputs share an address")
        self.allocs: list[tuple[int, torch.dtype]] = []

        def slot(x: torch.Tensor, new: bool) -> tuple[int, int]:
            p = x.data_ptr()
            for a, _, i in spans:
                if a == p:
                    return i, 0
            for a, b, i in spans:
                if a <= p < b:
                    return i, p - a
            if not new:
                raise ValueError("a kernel uses a tensor that is no argument")
            a, n = x.untyped_storage().data_ptr(), x.untyped_storage().nbytes()
            spans.append((a, a + n, len(inputs) + len(self.allocs)))
            self.allocs.append((n // x.itemsize, x.dtype))
            return spans[-1][2], p - a

        self.outputs = []
        for x in outputs:
            i, offset = slot(x, True)
            whole = i >= len(inputs) and x.is_contiguous() and not offset
            whole = whole and x.numel() == self.allocs[i - len(inputs)][0]
            self.outputs.append(
                (i, offset // x.itemsize, tuple(x.shape), x.stride(), x.dtype, whole)
            )
        self.launches = []
        for kernel, grid, values in launches:
            if kernel is None or callable(grid):
                raise ValueError("no compiled kernel or a computed grid")
            pointers = []
            for k, v in enumerate(values):
                if isinstance(v, torch.Tensor):
                    pointers.append((k, *slot(v, temps)))
                    values[k] = None
            grid = (*grid, 1, 1)[:3]
            self.launches.append((kernel, grid, values, tuple(pointers)))
        self.forms: list = [None] * len(self.launches)

    def differences(self, other: "_Plan") -> list[str]:
        out = []
        if (self.allocs, self.outputs) != (other.allocs, other.outputs):
            out.append("returned tensors")
        if len(self.launches) != len(other.launches):
            return [*out, "number of launches"]
        for n, (a, b) in enumerate(zip(self.launches, other.launches)):
            if a[0] is not b[0]:
                out.append(f"launch {n}: compiled kernel")
            if a[1] != b[1]:
                out.append(f"launch {n}: grid {a[1]} {b[1]}")
            if a[3] != b[3]:
                out.append(f"launch {n}: pointers {a[3]} {b[3]}")
            out += [
                f"launch {n}: argument {k}: {x!r} {y!r}"
                for k, (x, y) in enumerate(zip(a[2], b[2]))
                if type(x) is not type(y) or x != y
            ]
        return out

    def _values(self, n: int, args: list) -> list[tuple[str, int | float]]:
        kernel = self.launches[n][0]
        if self.forms[n] is None:
            constants, signature = kernel.src.constants, list(kernel.src.signature.values())
            forms = []
            for k in range(len(args)):
                if (k,) in constants or signature[k] == "constexpr":
                    continue
                kind = "*" if signature[k].startswith("*") else signature[k]
                forms.append((k, _ARGUMENT_FORMS[kind]))
            self.forms[n] = forms
        return [(form, args[k]) for k, form in self.forms[n]]

    def run(self, inputs: tuple[torch.Tensor, ...], beside: Callable | None = None) -> Any:
        tensors = [
            *inputs,
            *(torch.empty(n, dtype=d, device=self.device) for n, d in self.allocs),
        ]
        base = [x.data_ptr() for x in tensors]
        stream = current_raw_stream(self.device.index)
        for n, (kernel, grid, values, pointers) in enumerate(self.launches):
            args = values.copy()
            for k, i, offset in pointers:
                args[k] = base[i] + offset
            if beside is not None and n == 0 and grid[1:] == (1, 1):
                meta, reads = kernel.metadata, self._values(n, args)
                lanes = meta.num_warps * meta.target.warp_size
                beside(kernel.function, grid[0], lanes, meta.shared, reads, self.device)
                continue
            kernel.run(
                *grid, stream, kernel.function, kernel.packed_metadata, None, None, None, *args
            )
        out = []
        for i, offset, shape, stride, dtype, whole in self.outputs:
            x = tensors[i]
            if whole:
                out.append(x.view(shape))
            else:
                out.append(x.view(dtype).as_strided(shape, stride, x.storage_offset() + offset))
        return out[0] if self.single else tuple(out)


class LaunchMemo:
    """`memo(key, fn, *inputs)` returns `fn(*inputs)`."""

    def __init__(self, max_entries: int = 128) -> None:
        self.plans: OrderedDict[Hashable, _Plan | None] = OrderedDict()
        self.max_entries = max_entries
        self.checks: dict[str, list[int]] = {}

    @staticmethod
    def serves(rows: int) -> bool:
        return rows >= MIN_ROWS and not torch.cuda.is_current_stream_capturing()

    def __call__(
        self,
        key: Hashable,
        fn: Callable,
        *inputs: torch.Tensor,
        temps: bool = False,
        written: Callable[[Any], tuple[torch.Tensor, ...]] | None = None,
        beside: Callable | None = None,
    ) -> Any:
        key = (
            key,
            *[(x.dtype, x.shape, x.stride(), x.data_ptr() & 15 == 0) for x in inputs],
        )
        plan = self.plans.get(key, False)
        if plan:
            if CHECK:
                return self._checked(key, plan, fn, inputs, temps, written)
            return plan.run(inputs, beside)
        if plan is None:
            return fn(*inputs)
        with _Recorder() as launches:
            result = fn(*inputs)
        try:
            plan = _Plan(inputs, result, launches, temps) if launches else None
        except ValueError as e:
            logger.warning_once("launch memo: %s is not repeated: %s", key[0], e)
            plan = None
        self.plans[key] = plan
        if len(self.plans) > self.max_entries:
            self.plans.popitem(last=False)
        return result

    def _checked(self, key, plan: _Plan, fn, inputs, temps: bool, written) -> Any:
        name = key[0] if isinstance(key[0], str) else key[0][0]
        flat = written or (lambda r: (r,) if isinstance(r, torch.Tensor) else tuple(r))
        with _Recorder() as launches:
            result = fn(*inputs)
        want = [x.clone() for x in flat(result)]
        bad = plan.differences(_Plan(inputs, result, launches, temps))
        got = flat(plan.run(inputs))
        n = [
            int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
            for a, b in zip(got, want)
        ]
        c = self.checks.setdefault(name, [0, 0, 0])
        c[0] += 1
        c[1] += bool(bad)
        c[2] += any(n)
        if bad:
            logger.error("launch memo check: %s: %s", name, "; ".join(bad[:4]))
        if c[2] == 1 and any(n):
            logger.error("launch memo check: %s: bytes that differ: %s", name, n)
        if c[0] % 630 == 0:
            logger.info("launch memo check: %s: calls, other arguments, other bytes: %s", name, c)
        return result


relaunch = LaunchMemo()
