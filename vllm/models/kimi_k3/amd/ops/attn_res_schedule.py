# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER's mix-ahead AttnRes schedule for eager steps on gfx1250.

Between two block writes every AttnRes call of a step reads the same blocks. From the
fifth block on, the first of these calls also computes the block mixtures of up to 23
later calls, which then read one FP32 row per token instead of all blocks.
"""

from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.models.kimi_k3.amd.linear import KimiLinearModel

logger = init_logger(__name__)

HIDDEN_SIZE = 7168
NUM_BLOCKS = 8
# Smaller steps gain less than 0.15 ms, and the number of workgroups of a launch
# depends on the step size there.
MIN_ROWS = 1025


class AttnResSchedule:
    """One plan for all step sizes and one mixture buffer for the largest one.

    The first forward allocates the buffer, also when that step does not use it, so
    that memory profiling counts it before the KV cache is sized.
    """

    def __init__(self, vllm_config: "VllmConfig") -> None:
        self.max_rows = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.kernel_config.rocm_attn_res_schedule_max_tokens,
        )
        extra = vllm_config.additional_config
        if isinstance(extra, dict) and extra.get("k3_sp_prefill") is True:
            from vllm.models.kimi_k3.amd.sequence_parallel import (
                MIN_ROWS as SP_MIN_ROWS,
            )

            self.max_rows = min(self.max_rows, SP_MIN_ROWS - 1)
        self.plan: dict[str, Any] | None = None
        self.mix: torch.Tensor | None = None
        self.stats: torch.Tensor | None = None
        self.prepared: dict[tuple, dict[str, Any]] = {}
        self.ready = False

    def start(
        self, model: "KimiLinearModel", hidden_states: torch.Tensor, step: Any
    ) -> dict[str, Any] | None:
        """The schedule of this step, or None if its calls run one by one."""
        if not self.ready:
            self.ready = True
            self._build(model, hidden_states)
        num_tokens = hidden_states.shape[0]
        if (
            self.plan is None
            or step is not None
            or not MIN_ROWS <= num_tokens <= self.max_rows
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        schedule = self._prepare(num_tokens, hidden_states.get_device())
        schedule["mix"].clear()
        schedule["last"] = -1
        return schedule

    def _build(self, model: "KimiLinearModel", hidden_states: torch.Tensor) -> None:
        from vllm.models.kimi_k3.amd.ops.attn_res import _gluon_attn_res_importable
        from vllm.platforms.rocm import on_gfx1250

        config = model.config
        block_size = config.attn_res_block_size
        if (
            not on_gfx1250()
            or not _gluon_attn_res_importable()
            or block_size is None
            or cdiv(config.num_hidden_layers, block_size) != NUM_BLOCKS
            or model.start_layer != 0
            or model.end_layer != config.num_hidden_layers
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.shape[1] != HIDDEN_SIZE
            or any(_input_is_quantized(layer) for layer in model.layers)
            or self.max_rows < MIN_ROWS
        ):
            logger.warning_once("AttnRes schedule: not for this setup, it stays off")
            return
        from aiter.ops.triton.gluon.attn_res_gluon import attn_res_schedule

        self.plan = attn_res_schedule(_calls(model))
        ahead = max(end - first for first, end, _ in self.plan["groups"])
        rows = self.max_rows * ahead
        if is_workspace_manager_initialized():
            get = current_workspace_manager().get_persistent
            self.mix = get("kimi_k3_attn_res_mix", (rows, HIDDEN_SIZE), torch.float32)
            self.stats = get("kimi_k3_attn_res_mix_stats", (rows, 2), torch.float32)
        else:
            self.mix = hidden_states.new_empty(rows, HIDDEN_SIZE, dtype=torch.float32)
            self.stats = hidden_states.new_empty(rows, 2, dtype=torch.float32)
        logger.info_once(
            "AttnRes schedule on for eager steps of %d to %d rows, %.2f GB buffer",
            MIN_ROWS,
            self.max_rows,
            (self.mix.nbytes + self.stats.nbytes) / 1e9,
        )

    def _prepare(self, num_tokens: int, device: int) -> dict[str, Any]:
        """The plan as attn_res_schedule(num_tokens=) prepares it, with its workspace
        in the shared buffer. The saved launches serve every step size that runs the
        same kernels: only the number of rows in them changes."""
        from aiter.ops.triton.gluon.attn_res_gluon import _config, _ScheduledLaunch

        from vllm.triton_utils import triton

        assert self.plan is not None and self.mix is not None and self.stats is not None
        stream = triton.runtime.driver.active.get_current_stream(device)
        tuning = [str(_config(key, num_tokens)) for key in ("h5", "consb")]
        kernels = (stream, num_tokens % 16 == 0, *tuning)
        if kernels not in self.prepared:
            roles = self.plan["role"]
            launches = [None if r == "plain" else _ScheduledLaunch() for r in roles]
            self.prepared[kernels] = self.plan | {
                "prepared": (launches, stream),
                "num_tokens": 0,
                "mix": {},
            }
        schedule = self.prepared[kernels]
        if schedule["num_tokens"] == num_tokens:
            return schedule
        schedule["num_tokens"] = num_tokens
        launches = schedule["prepared"][0]
        for first, end, _ in schedule["groups"]:
            ahead = end - first
            rows = num_tokens * ahead
            launches[first - 1].workspace = (
                self.mix[:rows].view(num_tokens, ahead, HIDDEN_SIZE),
                self.stats[:rows].view(num_tokens, ahead, 2),
            )
        for saved in launches:
            if saved is None or saved.launch is None:
                continue
            _, workgroups, _, _, names = saved.launch
            if workgroups >= MIN_ROWS:
                saved.launch = None
                continue
            at = names.index("T") - names.index("output_ptr") - 2
            saved.after = (*saved.after[:at], num_tokens, *saved.after[at + 1 :])
            saved.signature = tuple(
                spec and (torch.Size((num_tokens, *spec[0][1:])), *spec[1:])
                for spec in saved.signature
            )
        return schedule


def _input_is_quantized(layer) -> bool:
    """AttnRes also quantizes the input of the attention or the dense MLP."""
    return any(
        getattr(module, "get_input_quant_key", lambda: None)() is not None
        for module in (layer.self_attn, layer.mlp)
    )


def _calls(model: "KimiLinearModel") -> list[dict[str, Any]]:
    """The AttnRes calls of one forward, in order: attention input and MLP input of
    each layer, then the model output."""
    calls = []

    def add(norm, proj, output_norm, num_blocks, block_write_idx=-1):
        calls.append(
            {
                "n": num_blocks,
                "block_write_idx": block_write_idx,
                "quant_dtype": None,
                "eps": norm.variance_epsilon,
                "output_norm_eps": (
                    0.0 if output_norm is None else output_norm.variance_epsilon
                ),
                "store_prefix": True,
                "norm_weight": norm.weight,
                "qk_weight": proj.weight.squeeze(0),
                "output_norm_weight": (
                    None if output_norm is None else output_norm.weight
                ),
            }
        )

    for layer in model.layers:
        write = layer.is_block_write_layer
        add(
            layer.self_attention_res_norm,
            layer.self_attention_res_proj,
            layer.input_layernorm,
            layer.prev_valid_blocks,
            layer.block_write_idx if write else -1,
        )
        add(
            layer.mlp_res_norm,
            layer.mlp_res_proj,
            layer.post_attention_layernorm,
            layer.prev_valid_blocks + int(write),
        )
    add(model.output_attn_res_norm, model.output_attn_res_proj, None, NUM_BLOCKS)
    return calls
