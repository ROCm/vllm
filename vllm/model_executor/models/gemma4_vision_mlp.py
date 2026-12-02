# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse the pointwise portion of Gemma4's clipped vision MLP at inference."""

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionMLP

from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _clipped_gelu_mul(
    G,
    U,
    Y,
    GMIN,
    GMAX,
    UMIN,
    UMAX,
    DMIN,
    DMAX,
    SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    GSTRIDE: tl.constexpr,
    USTRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gidx = (offsets // WIDTH) * GSTRIDE + offsets % WIDTH
    uidx = (offsets // WIDTH) * USTRIDE + offsets % WIDTH
    g = tl.load(G + gidx, offsets < SIZE, 0).to(tl.float32)
    u = tl.load(U + uidx, offsets < SIZE, 0).to(tl.float32)
    g = tl.minimum(
        tl.maximum(g, tl.load(GMIN).to(tl.float32), propagate_nan=tl.PropagateNan.ALL),
        tl.load(GMAX).to(tl.float32),
        propagate_nan=tl.PropagateNan.ALL,
    )
    u = tl.minimum(
        tl.maximum(u, tl.load(UMIN).to(tl.float32), propagate_nan=tl.PropagateNan.ALL),
        tl.load(UMAX).to(tl.float32),
        propagate_nan=tl.PropagateNan.ALL,
    )
    z = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    # GELU and multiplication each store a low precision intermediate in HF.
    t = tldevice.tanh(z)
    a = (0.5 * g * (1.0 + t)).to(G.dtype.element_ty).to(tl.float32)
    y = (a * u).to(G.dtype.element_ty).to(tl.float32)
    y = tl.minimum(
        tl.maximum(y, tl.load(DMIN).to(tl.float32), propagate_nan=tl.PropagateNan.ALL),
        tl.load(DMAX).to(tl.float32),
        propagate_nan=tl.PropagateNan.ALL,
    )
    tl.store(Y + offsets, y, offsets < SIZE)


def clipped_gelu_mul(gate, up, gate_min, gate_max, up_min, up_max, down_min, down_max):
    output = torch.empty_like(gate, memory_format=torch.contiguous_format)
    _clipped_gelu_mul[(triton.cdiv(gate.numel(), 256),)](
        gate,
        up,
        output,
        gate_min,
        gate_max,
        up_min,
        up_max,
        down_min,
        down_max,
        gate.numel(),
        gate.shape[-1],
        gate.stride(-2) if gate.ndim > 1 else gate.shape[-1],
        up.stride(-2) if up.ndim > 1 else up.shape[-1],
        256,
        enable_fp_fusion=False,
    )
    return output


def _row_contiguous(tensor):
    return tensor.stride(-1) == 1 and all(
        tensor.stride(i) == tensor.shape[i + 1] * tensor.stride(i + 1)
        for i in range(tensor.ndim - 2)
    )


class Gemma4FusedVisionMLP(Gemma4VisionMLP):
    def _project_gate_up(self, x):
        gp, up = self.gate_proj, self.up_proj
        return (
            gp.linear(torch.clamp(x, gp.input_min, gp.input_max)),
            up.linear(torch.clamp(x, up.input_min, up.input_max)),
        )

    def forward(self, x):
        projections = (self.gate_proj, self.up_proj, self.down_proj)
        if (
            torch.is_grad_enabled()
            or not x.is_cuda
            or x.dtype not in (torch.float16, torch.bfloat16)
            or x.numel() == 0
            or self.config.hidden_activation != "gelu_pytorch_tanh"
            or not all(p.use_clipped_linears for p in projections)
            or not all(
                b.numel() == 1 and b.dtype == x.dtype and b.device == x.device
                for p in projections
                for b in (p.input_min, p.input_max, p.output_min, p.output_max)
            )
        ):
            return super().forward(x)
        gp, up, dp = projections
        gate, value = self._project_gate_up(x)
        if not _row_contiguous(gate) or not _row_contiguous(value):
            return super().forward(x)
        activated = clipped_gelu_mul(
            gate,
            value,
            gp.output_min,
            gp.output_max,
            up.output_min,
            up.output_max,
            dp.input_min,
            dp.input_max,
        )
        return torch.clamp(dp.linear(activated), dp.output_min, dp.output_max)


def fuse_vision_mlps(tower: torch.nn.Module) -> int:
    count = 0
    for module in tower.modules():
        if type(module) is Gemma4VisionMLP:
            module.__class__ = Gemma4FusedVisionMLP
            count += 1
    return count
