# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm
from tests.compile.backend import TestBackend
from vllm.compilation.passes.utility import (
    aiter_w4a16_dense_decode,
    aiter_w4a16_output_pad,
)
from vllm.compilation.passes.utility.aiter_w4a16_dense_decode import (
    AiterW4A16DenseDecodePass,
)
from vllm.compilation.passes.utility.aiter_w4a16_output_pad import (
    AiterW4A16OutputRowPadPass,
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


def _wide_gemm_out(x: torch.Tensor, out: torch.Tensor) -> None:
    out.copy_(x + 1)


def _opaque_reader(x: torch.Tensor) -> torch.Tensor:
    return x * 3


direct_register_custom_op("test_w4a16_output_pad_gemm_out", _wide_gemm_out, ["out"])
direct_register_custom_op(
    "test_w4a16_output_pad_reader",
    _opaque_reader,
    fake_impl=lambda x: torch.empty_like(x),
)
WIDE_GEMM = torch.ops.vllm.test_w4a16_output_pad_gemm_out.default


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


class OutputModel(torch.nn.Module):
    def __init__(self, opaque_reader: bool) -> None:
        super().__init__()
        self.opaque_reader = opaque_reader

    def forward(self, h):
        # As AITER's hipb_w4a16_mm allocates the output of its GEMM.
        out = h.new_empty((h.shape[0], K))
        torch.ops.vllm.test_w4a16_output_pad_gemm_out(h * 2, out)
        if self.opaque_reader:
            return torch.ops.vllm.test_w4a16_output_pad_reader(out)
        return out * 3


def test_output_pad_range():
    """Only prefill graphs get row-padded outputs."""
    pass_ = AiterW4A16OutputRowPadPass(VllmConfig())
    assert pass_.is_applicable_for_range(Range(MAX_DENSE_ACTIVATION_M + 1, 8192))
    assert not pass_.is_applicable_for_range(Range(1, MAX_DENSE_ACTIVATION_M))


@pytest.mark.parametrize(
    ("opaque_reader", "stride_aware", "width"),
    [(False, False, STRIDE), (True, False, K), (True, True, STRIDE)],
    ids=["aten-reader", "opaque-reader", "stride-aware-reader"],
)
def test_output_rows(
    opaque_reader, stride_aware, width, monkeypatch: pytest.MonkeyPatch
):
    """The output is row-padded only when all its readers are ATen ops or
    custom ops known to take a row stride."""
    torch.set_default_device(DEVICE_TYPE)
    torch.set_default_dtype(torch.float32)
    monkeypatch.setattr(aiter_w4a16_output_pad, "_gemm_op", lambda: WIDE_GEMM)
    if stride_aware:
        monkeypatch.setitem(
            aiter_w4a16_output_pad.STRIDE_AWARE_READERS,
            "vllm::test_w4a16_output_pad_reader",
            ("x",),
        )
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        backend = TestBackend(AiterW4A16OutputRowPadPass(vllm_config))
        model = OutputModel(opaque_reader)
        h = torch.rand(7, K)
        torch._dynamo.mark_dynamic(h, 0)
        expected = model(h)
        actual = torch.compile(model, backend=backend)(h)

    torch.testing.assert_close(actual, expected)
    # K float32 columns are 256 B; the smallest odd multiple of 128 B is 384 B.
    buffers = [
        node.args[0][1]
        for node in backend.graph_post_pass.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten.empty.memory_format
    ]
    assert buffers == [width]
