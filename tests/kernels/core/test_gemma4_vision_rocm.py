# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check HF scale and fallback semantics of native Gemma4 vision RMSNorm."""

import pytest
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from vllm.model_executor.models.gemma4_vision_rocm import _vision_norm_forward
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm vision fusions"
)


@pytest.mark.parametrize("width", [64, 768])
@pytest.mark.parametrize("with_scale", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_vision_norm_preserves_hf_scale_and_layout(width, with_scale, strided):
    torch.manual_seed(31)
    norm = Gemma4RMSNorm(width, with_scale=with_scale).cuda().half().eval()
    if with_scale:
        with torch.no_grad():
            norm.weight.uniform_(-1, 2)
    x = torch.randn(12, width * (2 if strided else 1), device="cuda").half()
    if strided:
        x = x[:, ::2]
    forward = _vision_norm_forward(norm.forward, torch.ops._C.rms_norm)
    with torch.inference_mode():
        expected = norm(x)
        actual = forward(norm, x)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=2e-3)
