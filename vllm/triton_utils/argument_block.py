# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Argument block of a compiled Triton kernel, for launches without Triton's launcher."""

import functools
import re
import struct
from collections.abc import Sequence

_FORMS = {"*": "Q", "i64": "q", "u64": "Q", "i32": "i", "u32": "I", "fp32": "f"}
_ARGUMENT = re.compile(r"\.offset:\s+(\d+)\s+\.size:\s+(\d+)\s+\.value_kind:\s+(\S+)")


def pack(values: Sequence[tuple[str, int | float]]) -> bytes:
    """Values as (struct format, value), each at a multiple of its size."""
    out = b""
    for form, value in values:
        item = struct.pack("<" + form, value)
        out += b"\0" * (-len(out) % len(item)) + item
    return out


@functools.cache
def _reads(kernel) -> tuple[tuple[int, str], ...]:
    meta = kernel.metadata
    if meta.global_scratch_size or meta.profile_scratch_size:
        raise RuntimeError(f"{kernel.src.name} uses scratch memory: only Triton can launch it")
    constants, reads = kernel.src.constants, []
    for i, kind in enumerate(kernel.src.signature.values()):
        if (i,) not in constants and kind != "constexpr":
            reads.append((i, _FORMS["*" if kind.startswith("*") else kind]))
    end, packed = 0, []
    for form in (*(form for _, form in reads), "Q", "Q"):
        size = struct.calcsize("<" + form)
        end += -end % size
        packed.append((end, size))
        end += size
    recorded = [
        (int(offset), int(size))
        for offset, size, kind in _ARGUMENT.findall(kernel.asm["amdgcn"])
        if not kind.startswith("hidden_")
    ]
    if packed != recorded:
        raise RuntimeError(f"arguments of {kernel.src.name}: packed {packed}, read {recorded}")
    return tuple(reads)


def arguments(kernel, values: Sequence) -> list[tuple[str, int | float]]:
    return [*((form, values[i]) for i, form in _reads(kernel)), ("Q", 0), ("Q", 0)]
