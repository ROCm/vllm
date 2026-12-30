# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which small prefill steps are captured as graphs."""

import os

from vllm.logger import init_logger

logger = init_logger(__name__)

SIZES = range(32, 385, 32)


def choose(vllm_config) -> None:
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return
    from vllm.platforms.rocm import on_gfx1250

    if not on_gfx1250():
        return
    if (why := _refusal(vllm_config)) is not None:
        logger.info_once("Ergo prefill graphs: not chosen, %s.", why)
        return
    config = vllm_config.compilation_config
    names = ("cudagraph_capture_sizes", "max_cudagraph_capture_size")
    names += ("prefill_cudagraph_capture_token_sizes",)
    names += ("max_prefill_cudagraph_capture_tokens",)
    given = [n for n in names if getattr(config, n) is not None]
    if not given:
        limit = vllm_config.scheduler_config.max_num_batched_tokens
        config.prefill_cudagraph_capture_token_sizes = [n for n in SIZES if n <= limit]
    config.use_breakable_cudagraph = True
    sizes = f"{given[0]} as given" if given else f"steps up to {SIZES[-1]} rows"
    logger.info_once("Ergo prefill graphs: %s.", sizes)


def _refusal(vllm_config) -> str | None:
    from vllm.config.utils import is_runtime_default

    config, parallel = vllm_config.compilation_config, vllm_config.parallel_config
    if "VLLM_USE_BREAKABLE_CUDAGRAPH" in os.environ:
        return "VLLM_USE_BREAKABLE_CUDAGRAPH decides"
    if vllm_config.model_config.enforce_eager:
        return "enforce_eager is set"
    mode = config.cudagraph_mode
    if not is_runtime_default(mode) and not mode.has_piecewise_cudagraphs():
        return f"cudagraph_mode is {mode.name}"
    if vllm_config.kernel_config.monokernel:
        return "the monokernel is on"
    if parallel.tensor_parallel_size != 4 or not parallel.enable_expert_parallel:
        return "it needs four tensor and expert parallel ranks"
    if parallel.pipeline_parallel_size > 1 or parallel.data_parallel_size > 1:
        return "pipeline or data parallelism is on"
    if parallel.enable_dbo or parallel.prefill_context_parallel_size > 1:
        return "micro-batches or context parallelism are on"
    return None
