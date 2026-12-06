# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`vllm::with_row_stride` asks the op that produces a tensor for a row layout.
The compiler grants it when that op can write the rows so at no cost."""

from types import SimpleNamespace

import pytest
import torch

import vllm
from tests.compile.backend import TestBackend
from vllm.compilation import row_stride
from vllm.compilation.passes.utility.row_stride_marker import RowStrideMarkerPass
from vllm.compilation.row_stride import pad_attention_outputs
from vllm.config import CompilationConfig, CompilationMode, VllmConfig
from vllm.model_executor.layers.row_stride import with_row_stride
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

DEVICE_TYPE = current_platform.device_type
K, STRIDE = 64, 96
SEEN: dict[str, tuple[int, ...]] = {}


def _reader(x: torch.Tensor) -> torch.Tensor:
    SEEN["stride"] = tuple(x.stride())
    return x.sum(dim=1, keepdim=True)


def _opaque_producer(x: torch.Tensor) -> torch.Tensor:
    return x * 2


def _attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, name: str
) -> None:
    out.copy_(q + k + v)


direct_register_custom_op(
    "test_row_stride_reader", _reader, fake_impl=lambda x: x.new_empty((x.shape[0], 1))
)
direct_register_custom_op(
    "test_row_stride_producer", _opaque_producer, fake_impl=torch.empty_like
)
direct_register_custom_op("test_row_stride_attention", _attention, ["out"])


class Model(torch.nn.Module):
    def __init__(self, opaque_producer: bool) -> None:
        super().__init__()
        self.opaque_producer = opaque_producer

    def forward(self, h):
        if self.opaque_producer:
            x = torch.ops.vllm.test_row_stride_producer(h)
        else:
            x = h * 2
        return torch.ops.vllm.test_row_stride_reader(with_row_stride(x, STRIDE))


@pytest.mark.parametrize(
    ("opaque_producer", "stride"),
    [(False, STRIDE), (True, K)],
    ids=["aten-producer", "opaque-producer"],
)
def test_marker_in_graph(opaque_producer, stride):
    """Rows are padded after an ATen op, which absorbs the pad, and stay
    dense after a custom op, where padding them would take a copy."""
    torch.set_default_device(DEVICE_TYPE)
    torch.set_default_dtype(torch.float32)
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        backend = TestBackend(RowStrideMarkerPass(vllm_config))
        model = Model(opaque_producer)
        h = torch.rand(7, K)
        torch._dynamo.mark_dynamic(h, 0)
        expected = model(h)
        SEEN.clear()
        actual = torch.compile(model, backend=backend)(h)

    torch.testing.assert_close(actual, expected)
    assert SEEN["stride"] == (stride, 1)
    assert backend.op_count(torch.ops.vllm.with_row_stride.default) == 0
    pads = backend.op_count(torch.ops.aten.constant_pad_nd.default)
    assert pads == (0 if opaque_producer else 1)


def test_uncompiled_code_keeps_dense_rows():
    x = torch.rand(7, K)
    assert with_row_stride(x, STRIDE) is x


class AttentionModel(torch.nn.Module):
    def __init__(self, second_reader: bool) -> None:
        super().__init__()
        self.second_reader = second_reader

    def forward(self, q, k, v):
        # As Attention.forward allocates, writes and returns its output.
        output = torch.empty((q.shape[0], K), dtype=q.dtype, device=q.device)
        output = output.view(-1, 4, K // 4)
        torch.ops.vllm.test_row_stride_attention(
            q.view(-1, 4, K // 4),
            k.view(-1, 4, K // 4),
            v.view(-1, 4, K // 4),
            output,
            "layer",
        )
        attn_output = output.view(-1, K)
        y = torch.ops.vllm.test_row_stride_reader(
            with_row_stride(attn_output.reshape(-1, K), STRIDE)
        )
        return y + attn_output.sum() if self.second_reader else y


@pytest.mark.parametrize(
    ("supported", "second_reader", "granted"),
    [(True, False, True), (False, False, False), (True, True, False)],
    ids=["backend-writes-strides", "backend-needs-dense", "output-has-other-reader"],
)
def test_attention_output(
    supported, second_reader, granted, monkeypatch: pytest.MonkeyPatch
):
    """An attention layer writes its output with the stride its reader asks
    for only if its backend can and nothing else reads the output."""
    torch.set_default_device(DEVICE_TYPE)
    torch.set_default_dtype(torch.float32)
    monkeypatch.setattr(row_stride, "ATTENTION_OP", "test_row_stride_attention")
    vllm_config = VllmConfig()
    layer = SimpleNamespace(impl=SimpleNamespace(supports_output_row_stride=supported))
    vllm_config.compilation_config.static_forward_context["layer"] = layer
    changed, markers_left = [], []

    def backend(gm, example_inputs):
        changed.append(pad_attention_outputs(gm, example_inputs, vllm_config))
        markers_left.append(
            sum(
                node.op == "call_function"
                and node.target is torch.ops.vllm.with_row_stride
                for node in gm.graph.nodes
            )
        )
        return gm.forward

    model = AttentionModel(second_reader)
    q, k, v = (torch.rand(7, K) for _ in range(3))
    expected = model(q, k, v)
    SEEN.clear()
    actual = torch.compile(model, backend=backend)(q, k, v)

    torch.testing.assert_close(actual, expected)
    # A marker that is left is resolved by RowStrideMarkerPass later.
    assert changed == [int(granted)]
    assert markers_left == [0 if granted else 1]
    assert SEEN["stride"] == (STRIDE, 1)
