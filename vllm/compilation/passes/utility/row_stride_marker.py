# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import operator

import torch
from torch import fx
from torch._guards import detect_fake_mode
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from vllm.logger import init_logger

from ..vllm_inductor_pass import VllmInductorPass

logger = init_logger(__name__)

RESHAPES = (torch.ops.aten.reshape.default, torch.ops.aten.view.default)


class RowStrideMarkerPass(VllmInductorPass):
    """Resolve the `vllm::with_row_stride` markers left in a graph.

    A marker asks for the rows of its [M, K] input `row_stride` elements
    apart (see vllm/model_executor/layers/row_stride.py). Markers on an
    attention output are resolved before the graph is split; for the rest:

    - if an ATen/prims op of this graph produces the tensor, the marker
      becomes a pad, which Inductor folds into that op;
    - otherwise (a custom op, a tensor that enters the graph) the marker goes
      away and the rows stay dense: laying them out would take a copy.

    Runs after vLLM IR lowering, so it sees which IR ops became ATen ops.
    """

    @staticmethod
    def _marker_op():
        packet = getattr(torch.ops.vllm, "with_row_stride", None)
        return None if packet is None else packet.default

    @staticmethod
    def _is_aten(node: fx.Node) -> bool:
        target = node.target
        return (
            node.op == "call_function"
            and isinstance(target, torch._ops.OpOverload)
            and target.namespace in ("aten", "prims")
        )

    def _is_view(self, node: fx.Node) -> bool:
        return node.op == "call_function" and (
            node.target is operator.getitem
            or node.target in RESHAPES
            or (self._is_aten(node) and node.target.is_view)
        )

    def _producer(self, node: fx.Node) -> fx.Node:
        while self._is_view(node):
            node = node.args[0]
        return node

    @staticmethod
    def _refresh_eager_input_vals(node: fx.Node) -> None:
        """Inductor lays a custom op's inputs out as tracing saw them, which
        was row-padded; record the layout they have now."""
        if "eager_input_vals" not in node.meta:
            return

        def current(arg, fake):
            if isinstance(arg, fx.Node) and isinstance(fake, torch.Tensor):
                val = arg.meta.get("val")
                return val if isinstance(val, torch.Tensor) else fake
            return fake

        fake_args, fake_kwargs = node.meta["eager_input_vals"]
        node.meta["eager_input_vals"] = (
            tuple(current(a, f) for a, f in zip(node.args, fake_args)),
            {k: current(node.kwargs.get(k), f) for k, f in fake_kwargs.items()},
        )

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        op = self._marker_op()
        if op is None:
            return
        padded = 0
        dense_readers: list[fx.Node] = []
        for marker in list(graph.find_nodes(op="call_function", target=op)):
            x, row_stride = marker.args
            val = x.meta.get("val")
            if self._is_aten(self._producer(x)) and val is not None:
                width = val.shape[1]
                with graph.inserting_before(marker):
                    wide = graph.call_function(
                        torch.ops.aten.constant_pad_nd.default,
                        (x, [0, row_stride - width], 0.0),
                    )
                    rows = graph.call_function(
                        torch.ops.aten.slice.Tensor, (wide, 1, 0, width)
                    )
                marker.replace_all_uses_with(rows)
                padded += 1
            else:
                dense_readers += list(marker.users)
                marker.replace_all_uses_with(x)
            graph.erase_node(marker)
        if padded or dense_readers:
            # Shapes and strides of the new nodes and of what reads them.
            inputs = [p.meta["val"] for p in graph.find_nodes(op="placeholder")]
            FakeTensorProp(
                graph.owning_module, mode=detect_fake_mode(inputs)
            ).propagate_dont_convert_inputs(*inputs)
            for reader in dense_readers:
                self._refresh_eager_input_vals(reader)
        logger.debug(
            "RowStrideMarkerPass: %d markers became pads, %d left dense rows",
            padded,
            len(dense_readers),
        )

    def uuid(self) -> str:
        return VllmInductorPass.hash_source(self)
