# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Gemma4 vision fusions for eager FP16 on gfx1153.

Bindings are local to the vision tower; Transformers classes remain unchanged.
Unsupported layouts and training retain the installed Transformers behavior.
"""

import os


def configure_gemma4_vision(tower, vllm_config):
    import torch

    from vllm.platforms import current_platform

    if (
        not current_platform.is_rocm()
        or not vllm_config.model_config.enforce_eager
        or vllm_config.model_config.dtype != torch.float16
    ):
        return
    from vllm.platforms.rocm import _GCN_ARCH

    if _GCN_ARCH.split(":", 1)[0] != "gfx1153":
        return
    if os.environ.get("VLLM_GEMMA4_VISION_FUSED_RMSNORM", "1") == "1":
        _install_vision_rmsnorm(tower)


def _install_vision_rmsnorm(model):
    """Use the ordinary vLLM C norm, whose multiply stays in FP32.

    Do not use GemmaRMSNorm (1 + weight) or the ordinary IR/native path
    (rounds to weight dtype before multiplication). No parameter copies,
    activation caches, global class patches, or new model state are needed.
    """
    import logging
    from types import MethodType

    import torch
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4RMSNorm,
        Gemma4VisionModel,
    )

    if torch.version.hip is None:
        return
    # vLLM has already loaded its extension when this post-load hook runs.
    # A missing operator is an unsupported installation, not a partial patch.
    if not hasattr(torch.ops._C, "rms_norm"):
        return
    fused_norm = torch.ops._C.rms_norm
    count = 0
    for tower in model.modules():
        if type(tower) is not Gemma4VisionModel:
            continue
        for norm in tower.modules():
            if type(norm) is not Gemma4RMSNorm:
                continue
            # Respect existing instance overrides, including repeated hook calls.
            if "forward" in norm.__dict__:
                continue
            norm.forward = MethodType(
                _vision_norm_forward(norm.forward, fused_norm), norm
            )
            count += 1
    logging.getLogger(__name__).info("Gemma4 vision fused RMSNorm: %d forwards", count)


def _vision_norm_forward(original, fused_norm):
    import torch

    def forward(self, hidden_states):
        x = hidden_states
        # ROCm's C operator expects contiguous 2D input. These are the two
        # widths in this vision tower (Q/K/V heads and hidden states).
        # Training, noncontiguous views and other dtypes retain HF semantics.
        if (
            self.training
            or torch.is_grad_enabled()
            or not x.is_cuda
            or x.dtype != torch.float16
            or x.ndim < 2
            or x.shape[-1] not in (64, 768)
            or x.numel() == 0
            or not x.is_contiguous()
        ):
            return original(hidden_states)
        weight = self.weight if self.with_scale else None
        if weight is not None and (
            weight.dtype != x.dtype
            or weight.device != x.device
            or weight.shape != (x.shape[-1],)
            or not weight.is_contiguous()
        ):
            return original(hidden_states)
        flat = x.view(-1, x.shape[-1])
        output = torch.empty_like(flat)
        # C kernel: float(x) * rsqrt(mean(float(x)^2) + eps) * float(w),
        # followed by one FP16 cast. None skips the scale multiply entirely.
        fused_norm(output, flat, weight, self.eps)
        return output.view(x.shape)

    return forward
