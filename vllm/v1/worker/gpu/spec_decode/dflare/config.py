# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class DFlareSpeculatorConfig(DFlashSpeculatorConfig):
    base_method = "dflare"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflare.speculator.DFlareSpeculator"
    )

    @classmethod
    def matches(cls, spec: "SpeculativeConfig") -> bool:
        # DFlareDraftModel checkpoints declare this config through the registry.
        return "dflare" in spec.draft_model_config.model.lower()
