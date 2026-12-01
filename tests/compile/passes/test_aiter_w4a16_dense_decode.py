# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm
from tests.compile.backend import TestBackend
from vllm.compilation.passes.utility import aiter_w4a16_dense_decode
from vllm.compilation.passes.utility.aiter_w4a16_dense_decode import (
    AiterW4A16DenseDecodePass,
)
from vllm.config import CompilationConfig, CompilationMode, VllmConfig
from vllm.config.utils import Range
from vllm.model_executor.kernels.linear.mixed_precision.aiter_w4a16 import (
    MAX_DENSE_ACTIVATION_M,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

DEVICE_TYPE = current_platform.device_type
K, STRIDE = 64, 96


def _fake_gemm_out(x: torch.Tensor, out: torch.Tensor) -> None:
    out.copy_(x.sum(dim=1, keepdim=True))


direct_register_custom_op("test_w4a16_dense_decode_gemm_out", _fake_gemm_out, ["out"])
FAKE_GEMM = torch.ops.vllm.test_w4a16_dense_decode_gemm_out.default


class Model(torch.nn.Module):
    def forward(self, h):
        x = h * 2
        # As pad_activation_rows lays the activations out.
        buf = x.new_empty((x.shape[0], STRIDE))
        buf[:, :K] = x
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        torch.ops.vllm.test_w4a16_dense_decode_gemm_out(buf[:, :K], out)
        return out


def test_range():
    """The pad is taken out of decode graphs only."""
    pass_ = AiterW4A16DenseDecodePass(VllmConfig())
    assert pass_.is_applicable_for_range(Range(1, MAX_DENSE_ACTIVATION_M))
    assert not pass_.is_applicable_for_range(Range(MAX_DENSE_ACTIVATION_M + 1, 8192))


def test_gemm_reads_dense_rows(monkeypatch: pytest.MonkeyPatch):
    """The GEMM reads the activations themselves, not their row-padded copy."""
    torch.set_default_device(DEVICE_TYPE)
    monkeypatch.setattr(aiter_w4a16_dense_decode, "_gemm_op", lambda: FAKE_GEMM)
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        backend = TestBackend(AiterW4A16DenseDecodePass(vllm_config))
        model = Model()
        h = torch.rand(3, K)
        torch._dynamo.mark_dynamic(h, 0)
        expected = model(h)
        actual = torch.compile(model, backend=backend)(h)

    torch.testing.assert_close(actual, expected)
    assert backend.op_count(torch.ops.aten.slice_scatter.default, before=True) == 1
    assert backend.op_count(torch.ops.aten.slice_scatter.default) == 0
