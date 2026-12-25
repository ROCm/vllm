# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill index of the DSA layers with DCP: the row map of a chunk is built once per step instead of once per layer, and the
result buffer is not filled with -1 where the merge writes every place. No kernel of its own: the switch only turns the two on."""


def load():
    pass
