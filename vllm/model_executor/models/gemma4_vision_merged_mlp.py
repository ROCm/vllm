# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Combine the two dense Gemma4 vision MLP input projections at inference."""

import torch

from vllm.logger import init_logger

from .gemma4_vision_mlp import Gemma4FusedVisionMLP

logger = init_logger(__name__)


def _dense_weight(linear):
    weight = getattr(linear, "weight", None)
    method = getattr(linear, "quant_method", None)
    if (
        isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.dtype in (torch.float16, torch.bfloat16)
        and getattr(linear, "bias", None) is None
        and (
            isinstance(linear, torch.nn.Linear)
            or type(method).__name__ == "UnquantizedLinearMethod"
        )
    ):
        return weight
    return None


class Gemma4MergedVisionMLP(Gemma4FusedVisionMLP):
    def _clear_merged(self):
        self._hyperloom_gate_up_weight = None
        self._hyperloom_merge_signature = None
        self._hyperloom_merge_eligible = False

    def _apply(self, fn, recurse=True):
        self._clear_merged()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._clear_merged()
        return super()._load_from_state_dict(*args, **kwargs)

    def _project_gate_up(self, x):
        gp, up = self.gate_proj, self.up_proj
        gw, uw = _dense_weight(gp.linear), _dense_weight(up.linear)
        if gw is None or uw is None or gw.shape != uw.shape:
            return super()._project_gate_up(x)
        tensors = (gw, uw, gp.input_min, gp.input_max, up.input_min, up.input_max)
        try:
            signature = tuple(
                (t.data_ptr(), t._version, t.dtype, t.device) for t in tensors
            )
        except RuntimeError:
            # Tensors without a version counter cannot safely invalidate a cache.
            return super()._project_gate_up(x)
        if signature != self._hyperloom_merge_signature:
            self._clear_merged()
            self._hyperloom_merge_signature = signature
            self._hyperloom_merge_eligible = torch.equal(
                gp.input_min, up.input_min
            ) and torch.equal(gp.input_max, up.input_max)
            if self._hyperloom_merge_eligible:
                self._hyperloom_gate_up_weight = torch.cat((gw, uw), dim=0)
                logger.debug(
                    "Cached merged vision MLP weight %s",
                    tuple(self._hyperloom_gate_up_weight.shape),
                )
        if not self._hyperloom_merge_eligible:
            return super()._project_gate_up(x)
        clipped = torch.clamp(x, gp.input_min, gp.input_max)
        packed = torch.nn.functional.linear(clipped, self._hyperloom_gate_up_weight)
        return packed.split(gw.shape[0], dim=-1)


def merge_vision_mlps(tower: torch.nn.Module) -> int:
    count = 0
    for module in tower.modules():
        if type(module) is Gemma4FusedVisionMLP:
            module.__class__ = Gemma4MergedVisionMLP
            module.register_buffer("_hyperloom_gate_up_weight", None, persistent=False)
            module._clear_merged()
            count += 1
    return count
