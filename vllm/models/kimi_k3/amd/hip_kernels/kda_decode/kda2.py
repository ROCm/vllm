# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External ReplaySSM only. The caller supplies distinct live slots and record rows."""

from . import kda2_op

load = kda2_op._load


class _Module:
    def __init__(self, original):
        self._original = original
        self.kda_mono_core = kda2_op.kda_mono_core(original.kda_mono_core)

    def __getattr__(self, name):
        return getattr(self._original, name)


def wrap(module):
    return module if isinstance(module, _Module) else _Module(module)
