# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused value projection with DCP exchange with AITER's FlyDSL kernel, behind the
interface of vupx.py."""

from pathlib import Path

import torch
from aiter.ops.flydsl.dcp_mailbox import combine_gfx1250, project_combine_gfx1250
from aiter.ops.flydsl.dcp_mailbox.peer import agreed
from aiter.ops.flydsl.kernels.dcp_mailbox import combine_gfx1250 as combine_kernel
from aiter.ops.flydsl.kernels.dcp_mailbox import (
    project_combine_gfx1250 as project_kernel,
)

from . import vupx

NAME = "FlyDSL"
SOURCES = [
    *(Path(__file__).with_name(name) for name in ("flydsl.py", "vupx.py")),
    *(m.__file__ for m in (combine_gfx1250, project_combine_gfx1250)),
    *(m.__file__ for m in (combine_kernel, project_kernel)),
]


def fits(ranks, heads):
    return heads > 0


class Exchange(vupx.Exchange):
    ALIGN = combine_kernel.LINE

    def __init__(self, group, device, heads):
        self.ranks, self.heads = group.world_size, heads
        self.device = vupx._device(device)
        # The model is built with the GPU as default device, the host tensors of
        # the op belong on the CPU.
        with torch.device("cpu"):
            self.op = project_combine_gfx1250.DcpProjectCombine(
                group, self.device, heads, vupx.LARGE * 32
            )
            try:
                with agreed(group.cpu_group, "the preload"):
                    self.op.preload()
                    self.op.exit_on_failure()  # a replayed graph runs no check
            except RuntimeError:
                self.op.close()
                raise

    def check(self):
        """Part of the op."""

    def launch(self, o, w_uv, lse, dst, seq_lens, query_start_loc):
        self.op(o, w_uv, lse, seq_lens, query_start_loc, dst, checked=True)

    def close(self):
        self.op.close()
