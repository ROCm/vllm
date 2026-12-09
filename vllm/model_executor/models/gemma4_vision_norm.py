# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference RMS normalization for the eager Gemma 4 vision tower."""

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from vllm.triton_utils import tl, triton


@triton.jit
def _vision_rms_norm(
    X,
    W,
    Y,
    N: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, col < N, 0).to(tl.float32)
    variance = tl.sum(x * x, 0) / N
    y = x * tl.rsqrt(variance + EPS)
    if SCALE:
        w = tl.load(W + col, col < N, 0).to(tl.float32)
        y = y * w
    tl.store(Y + row * N + col, y, col < N)


class Gemma4FusedVisionRMSNorm(Gemma4RMSNorm):
    """Keep the HF parameters and normalization order, fusing GPU operations."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            not hidden_states.is_cuda
            or not hidden_states.is_contiguous()
            or hidden_states.ndim < 2
            or hidden_states.numel() == 0
            or torch.is_grad_enabled()
        ):
            return super().forward(hidden_states)
        width = hidden_states.shape[-1]
        if width > 8192:
            return super().forward(hidden_states)
        output = torch.empty_like(hidden_states)
        weight = self.weight if self.with_scale else hidden_states
        _vision_rms_norm[(hidden_states.numel() // width,)](
            hidden_states,
            weight,
            output,
            width,
            self.eps,
            self.with_scale,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
        return output


def fuse_vision_rms_norms(tower: torch.nn.Module) -> int:
    """Replace only the forward implementation; parameter names stay identical."""
    count = 0
    for module in tower.modules():
        if type(module) is Gemma4RMSNorm:
            module.__class__ = Gemma4FusedVisionRMSNorm
            count += 1
    return count
