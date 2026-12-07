# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check HF rounding and fallback semantics of native Gemma4 vision fusions."""

import pytest
import torch
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    apply_multidimensional_rope,
)

from vllm.model_executor.models.gemma4_vision_rocm import (
    _make_vision_rope_kernel,
    _vision_norm_forward,
    _vision_rope_dispatch,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm vision fusions"
)


@pytest.mark.parametrize("width", [64, 768])
@pytest.mark.parametrize("with_scale", [False, True])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("epsilon", [1e-6, 1e-2])
def test_vision_norm_preserves_hf_scale_and_layout(width, with_scale, strided, epsilon):
    torch.manual_seed(31)
    norm = Gemma4RMSNorm(width, eps=epsilon, with_scale=with_scale).cuda().half().eval()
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


@pytest.mark.parametrize("strided", [False, True])
def test_vision_rope_preserves_two_axes_and_fp16_rounding(strided):
    torch.manual_seed(23)
    x = torch.randn(1, 630, 12, 128 if strided else 64, device="cuda").half()
    if strided:
        x = x[..., ::2]
    cos = torch.randn(1, 630, 64, device="cuda").half()
    sin = torch.randn_like(cos)
    positions = torch.zeros(1, 630, 2, device="cuda", dtype=torch.long)
    forward = _vision_rope_dispatch(
        apply_multidimensional_rope, _make_vision_rope_kernel()
    )
    with torch.inference_mode():
        expected = apply_multidimensional_rope(x, cos, sin, positions)
        actual = forward(x, cos, sin, positions)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
