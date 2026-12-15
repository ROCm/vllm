# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in DSpark draft monokernels for Kimi-K3.1 on gfx1250
(`KernelConfig.rocm_dspark_draft_monokernel`)."""


def register() -> None:
    """Build the GQA DSpark drafter as `MonoQwen3DSparkForCausalLM` in this process."""
    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.model_executor.models.registry import ModelRegistry

    from .model import MonoQwen3DSparkForCausalLM

    ModelRegistry.register_model("Qwen3DSparkModel", MonoQwen3DSparkForCausalLM)
    cached = loader_utils._MODEL_ARCH_BY_HASH
    for key, (cls, _) in list(cached.items()):
        if cls is Qwen3DSparkForCausalLM:
            del cached[key]
