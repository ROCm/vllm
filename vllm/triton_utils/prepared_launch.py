# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repeats launches of FlyDSL kernels with new pointers: the first call notes the compiled
function and its arguments."""

import ctypes
import threading
from collections.abc import Callable, Mapping, Sequence

import torch

_lock = threading.Lock()
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def current_raw_stream(device_index: int) -> int:
    """`torch.cuda.current_stream().cuda_stream` without the stream object."""
    if _raw_stream is None:
        return torch.cuda.current_stream(device_index).cuda_stream
    return _raw_stream(device_index)


class FlyDSLLaunch:

    __slots__ = ("_run", "_packed", "_storages", "_addresses", "_numbers", "_streams", "_held")

    @classmethod
    def note(
        cls, launch: Callable[[], object], addresses: Sequence[int], numbers: Mapping[int, int]
    ) -> "FlyDSLLaunch | None":
        from flydsl.compiler.jit_function import CompiledFunction
        from flydsl.expr import Stream

        call, thread, calls = CompiledFunction.__call__, threading.get_ident(), []

        def noting(function, *args):
            result = call(function, *args)
            if threading.get_ident() == thread:
                calls.append((function, args))
            return result

        with _lock:
            CompiledFunction.__call__ = noting
            try:
                launch()
            finally:
                CompiledFunction.__call__ = call
        if len(calls) != 1:
            return None
        function, args = calls[0]
        state = function._call_state
        if state._predispatch is not None or any(args[i] != n for i, n in numbers.items()):
            return None
        self = cls()
        self._held = function
        self._run = state._func_exe
        self._storages = [type(s).from_buffer_copy(s) for s in state._tls.storages]
        self._packed = (ctypes.c_void_p * len(self._storages))(
            *(ctypes.addressof(s) for s in self._storages)
        )
        self._addresses, self._numbers, self._streams = [], [], []
        position = {i: k for k, i in enumerate(numbers)}
        for storage, (i, _, fill) in zip(self._storages, state._spec, strict=True):
            arg = args[i] if fill is not None and i < len(args) else None
            if isinstance(arg, Stream):
                self._streams.append(storage)
            elif hasattr(arg, "pointer"):
                if arg.pointer.value not in addresses:
                    return None
                self._addresses.append((storage, addresses.index(arg.pointer.value)))
            elif i in position:
                self._numbers.append((storage, position[i]))
        used = {i for _, i in self._addresses}
        if len(set(addresses)) != len(used) or len(self._numbers) != len(numbers):
            return None
        return self if len(self._streams) == 1 else None

    def __call__(self, stream: int, addresses: Sequence[int], numbers: Sequence[int]) -> None:
        for storage, i in self._addresses:
            storage.value = addresses[i]
        for storage, i in self._numbers:
            storage.value = numbers[i]
        self._streams[0].value = stream
        self._run(self._packed)
