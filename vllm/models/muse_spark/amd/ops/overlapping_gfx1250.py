# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compiler options and waits for HIP kernels whose memory instructions run beside their matrix
products."""

import re

FLAGS = ("-mllvm", "-amdgpu-expert-scheduling-mode")

_MEMORY = re.compile(r'asm volatile\("((?:s_wait_tensorcnt \d+\\n\\t)?(global|tensor)_.*?)(?= : )')
_ANY = re.compile(r'asm volatile\("[^;]*?(?:global|tensor)_(?:load|store|atomic)')
_SCALARS = r"s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\t"
_VECTORS = r"s_wait_alu depctr_va_vdst(0)\n\t"
_READ = r'"\n\ts_wait_alu depctr_vm_vsrc(0)"'


def guarded(source: str) -> str:
    """`source` for `FLAGS`: every inline global and data mover instruction with its waits."""

    def waits(found: re.Match) -> str:
        text, kind = found.groups()
        if kind == "tensor":
            return f'asm volatile("{_SCALARS}{text}'
        return f'asm volatile("{_VECTORS}{_SCALARS}{text} {_READ}'

    source, n = _MEMORY.subn(waits, source)
    assert n == len(_ANY.findall(source)), "an inline memory instruction without its waits"
    return source
