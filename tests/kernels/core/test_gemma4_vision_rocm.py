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


def test_vision_rope_binding_preserves_decorator_and_uses_kernel(monkeypatch):
    """A correct standalone kernel must also run through the HF attention wrapper."""
    from transformers import Gemma4VisionConfig
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4VisionAttention,
        Gemma4VisionModel,
    )

    from vllm.model_executor.models import gemma4_vision_rocm as fusion

    config = Gemma4VisionConfig(
        num_hidden_layers=1,
        hidden_size=768,
        intermediate_size=1536,
        num_attention_heads=12,
    )
    config._attn_implementation = "eager"
    tower = Gemma4VisionModel(config).cuda().half().eval()
    attention = next(m for m in tower.modules() if type(m) is Gemma4VisionAttention)
    shared_forward = Gemma4VisionAttention.forward
    hidden = torch.randn(1, 16, 768, device="cuda", dtype=torch.float16)
    cos = torch.randn(1, 16, 64, device="cuda", dtype=torch.float16)
    sin = torch.randn_like(cos)
    kwargs = {
        "position_embeddings": (cos, sin),
        "position_ids": torch.zeros(1, 16, 2, device="cuda", dtype=torch.long),
    }
    with torch.inference_mode():
        expected = attention(hidden, **kwargs)[0]
    kernel = fusion._make_vision_rope_kernel()
    launches = []

    class CountedKernel:
        def __getitem__(self, grid):
            def launch(*args, **options):
                launches.append(grid)
                return kernel[grid](*args, **options)

            return launch

    monkeypatch.setattr(fusion, "_make_vision_rope_kernel", CountedKernel)
    fusion._install_vision_rope(tower)
    assert Gemma4VisionAttention.forward is shared_forward
    with torch.inference_mode(), pytest.warns(FutureWarning, match="past_key_values"):
        actual = attention(hidden, past_key_values=None, **kwargs)[0]
    assert len(launches) == 2  # Q and K each execute the fused GPU kernel.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with torch.enable_grad():
        fallback = attention(hidden, **kwargs)[0]
    assert len(launches) == 2
    torch.testing.assert_close(fallback, expected, rtol=0, atol=0)
