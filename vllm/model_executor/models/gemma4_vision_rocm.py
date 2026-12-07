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
    if os.environ.get("VLLM_GEMMA4_VISION_FUSED_ROPE", "1") == "1":
        _install_vision_rope(tower)
    if os.environ.get("VLLM_GEMMA4_VISION_FUSED_RMSNORM", "1") == "1":
        _install_vision_rmsnorm(tower)


def _make_vision_rope_kernel():
    """Axial FP16 rotation; no kernel imports on the disabled path.

    Rounding follows HF and the axial fusion in vLLM PR #60478. Unlike that
    general strided kernel, this uses contiguous flat tiles and parallelizes
    across heads for the measured [1, 630, 12, 64] inputs on gfx1153.
    """
    from vllm.triton_utils import tl, triton

    @triton.jit
    def kernel(
        X, C, S, Y, SIZE: tl.constexpr, HEADS: tl.constexpr, BLOCK: tl.constexpr
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < SIZE
        # Two separate 32-channel axes, each rotating its two 16-channel
        # quarters. A full-head rotate_half would incorrectly mix H and W.
        d = i % 64
        partner = i ^ 16
        table = (i // (HEADS * 64)) * 64 + d
        x = tl.load(X + i, valid, other=0).to(tl.float32)
        r = tl.load(X + partner, valid, other=0).to(tl.float32)
        c = tl.load(C + table, valid, other=0).to(tl.float32)
        s = tl.load(S + table, valid, other=0).to(tl.float32)
        r = tl.where((d % 32) < 16, -r, r)
        # Eager HF materializes BOTH products in FP16 before adding. Keep
        # these casts and disable product/add contraction with enable_fp_fusion=False.
        a = (x * c).to(tl.float16).to(tl.float32)
        b = (r * s).to(tl.float16).to(tl.float32)
        y = (a + b).to(tl.float16)
        tl.store(Y + i, y, valid)

    return kernel


def _vision_rope_dispatch(original, kernel):
    import torch

    def apply(x, cos, sin, position_ids, unsqueeze_dim=2):
        # Unsupported layouts use HF without copies or changed broadcasting.
        # There is no cross-call tensor cache, shape agreement or host readback.
        if (
            torch.is_grad_enabled()
            or not x.is_cuda
            or x.dtype != torch.float16
            or x.ndim != 4
            or x.shape[-1] != 64
            or x.numel() == 0
            or not x.is_contiguous()
            or unsqueeze_dim != 2
            or position_ids is None
            or position_ids.ndim != 3
            or position_ids.shape != (*x.shape[:2], 2)
            or cos.shape != (*x.shape[:2], 64)
            or sin.shape != cos.shape
            or cos.dtype != x.dtype
            or sin.dtype != x.dtype
            or cos.device != x.device
            or sin.device != x.device
            or not cos.is_contiguous()
            or not sin.is_contiguous()
        ):
            return original(x, cos, sin, position_ids, unsqueeze_dim=unsqueeze_dim)
        output = torch.empty_like(x)
        size = x.numel()
        kernel[((size + 255) // 256,)](
            x,
            cos,
            sin,
            output,
            SIZE=size,
            HEADS=x.shape[2],
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return output

    return apply


def _install_vision_rope(model):
    """Replace only the RoPE callee in instance-local HF vision forwards.

    A private function globals dictionary retains the installed HF forward's
    projections, clipping, norm overrides, backend dispatch, kwargs and hooks.
    The shared Transformers module/class and decoder RoPE are never modified.
    """
    import logging
    from functools import update_wrapper
    from types import CellType, FunctionType, MethodType

    import torch
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4VisionAttention,
        Gemma4VisionModel,
        apply_multidimensional_rope,
    )

    if torch.version.hip is None:
        return
    hf_forward = Gemma4VisionAttention.forward
    candidates: list[Gemma4VisionAttention] = []
    for tower in model.modules():
        if type(tower) is Gemma4VisionModel:
            candidates.extend(
                m
                for m in tower.modules()
                if type(m) is Gemma4VisionAttention
                and m.head_dim == 64
                and "forward" not in m.__dict__
            )
    if not candidates:
        return
    kernel = _make_vision_rope_kernel()
    rope = _vision_rope_dispatch(apply_multidimensional_rope, kernel)

    def clone_forward(function):
        if not isinstance(function, FunctionType):
            return None
        namespace = function.__globals__
        closure = function.__closure__
        wrapped = None
        if (
            namespace.get("apply_multidimensional_rope") is apply_multidimensional_rope
            and "apply_multidimensional_rope" in function.__code__.co_names
        ):
            namespace = dict(namespace)
            namespace["apply_multidimensional_rope"] = rope
        else:
            original = getattr(function, "__wrapped__", None)
            if original is None or not closure:
                return None
            # Keep upstream decorators (including deprecated-kwarg handling)
            # around an instance-local clone of their wrapped function.
            try:
                if not any(cell.cell_contents is original for cell in closure):
                    return None
                wrapped = clone_forward(original)
                if wrapped is None:
                    return None
                closure = tuple(
                    CellType(wrapped) if cell.cell_contents is original else cell
                    for cell in closure
                )
            except ValueError:  # An unsupported wrapper with an empty cell.
                return None
        cloned = FunctionType(
            function.__code__,
            namespace,
            function.__name__,
            function.__defaults__,
            closure,
        )
        update_wrapper(cloned, function)
        cloned.__kwdefaults__ = function.__kwdefaults__
        if wrapped is not None:
            cloned.__dict__["__wrapped__"] = wrapped
        return cloned

    fused_forward = clone_forward(hf_forward)
    if fused_forward is None:
        return

    def forward(self, *args, **kwargs):
        if self.training or torch.is_grad_enabled():
            return hf_forward(self, *args, **kwargs)
        return fused_forward(self, *args, **kwargs)

    for attention in candidates:
        attention.forward = MethodType(forward, attention)
    logging.getLogger(__name__).info(
        "Gemma4 vision fused axial RoPE: %d forwards", len(candidates)
    )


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
        epsilon = getattr(self, "variance_epsilon", getattr(self, "eps", None))
        if epsilon is None:
            return original(hidden_states)
        flat = x.view(-1, x.shape[-1])
        output = torch.empty_like(flat)
        # C kernel: float(x) * rsqrt(mean(float(x)^2) + eps) * float(w),
        # followed by one FP16 cast. None skips the scale multiply entirely.
        fused_norm(output, flat, weight, epsilon)
        return output.view(x.shape)

    return forward
