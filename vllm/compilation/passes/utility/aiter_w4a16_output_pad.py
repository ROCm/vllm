# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import operator

import torch
from torch import fx
from torch._guards import detect_fake_mode
from torch._higher_order_ops.auto_functionalize import auto_functionalized
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mixed_precision.aiter_w4a16 import (
    MAX_DENSE_ACTIVATION_M,
)

from ..fx_utils import is_func
from ..inductor_pass import get_pass_context
from ..vllm_inductor_pass import VllmInductorPass
from .aiter_w4a16_dense_decode import _gemm_op

logger = init_logger(__name__)

SLICE = torch.ops.aten.slice.Tensor
SLICE_SCATTER = torch.ops.aten.slice_scatter.default
EMPTY = torch.ops.aten.empty.memory_format
RESHAPES = (torch.ops.aten.reshape.default, torch.ops.aten.view.default)


class AiterW4A16OutputRowPadPass(VllmInductorPass):
    """Keep the row-padded output of AITER's W4A16 GEMM only where it is safe.

    `AiterW4A16LinearKernel` hands the GEMM a row-padded output in traced code:

        buf = empty([M, stride])
        out = slice(buf, 1, 0, N)
        hipb_w4a16_mm_out(x, w_q, scale, out, ...)

    A padded tensor is a view whose rows are further apart than its width,
    which a kernel that indexes row t at t * width misreads. The padding stays
    only in prefill graphs, and only when every reader of the output, through
    views, is an ATen/prims op (lowered by Inductor, or a stride-aware ATen
    kernel). Otherwise `buf` becomes [M, N] and the output is dense.

    Runs after vLLM IR lowering, so it sees which IR ops became opaque kernels.
    """

    @staticmethod
    def _is_aten(node: fx.Node) -> bool:
        target = node.target
        return isinstance(target, torch._ops.OpOverload) and target.namespace in (
            "aten",
            "prims",
        )

    def _is_view(self, node: fx.Node) -> bool:
        return (
            node.target is operator.getitem
            or node.target in RESHAPES
            or (self._is_aten(node) and node.target.is_view)
        )

    def _dense_reader(self, node: fx.Node) -> str | None:
        """A reader of `node` that may assume dense rows, or None."""
        for user in node.users:
            if user.op != "call_function":
                return "graph output"  # the reader is unknown
            # A view, or the padded buffer with part of it rewritten, is still
            # padded: look at its readers.
            if self._is_view(user) or (
                is_func(user, SLICE_SCATTER) and user.args[0] is node
            ):
                reader = self._dense_reader(user)
                if reader is not None:
                    return reader
            elif not self._is_aten(user):
                if is_func(user, auto_functionalized):
                    return str(user.args[0])
                return str(user.target)
        return None

    @staticmethod
    def _downstream(roots: list[fx.Node]) -> list[fx.Node]:
        seen = dict.fromkeys(roots)
        todo = list(roots)
        while todo:
            for user in todo.pop().users:
                if user not in seen:
                    seen[user] = None
                    todo.append(user)
        return list(seen)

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
        op = _gemm_op()
        if op is None:
            return
        prefill = get_pass_context().compile_range.start > MAX_DENSE_ACTIVATION_M
        padded = 0
        dense: list[fx.Node] = []
        dense_readers: set[str] = set()
        for node in list(graph.nodes):
            if not (is_func(node, auto_functionalized) and node.args[0] is op):
                continue
            out = node.kwargs.get("out")
            if not is_func(out, SLICE) or tuple(out.args[1:3]) != (1, 0):
                continue
            buf = out.args[0]
            if not is_func(buf, EMPTY) or buf.args[0][1] == out.args[3]:
                continue
            # The padded tensor is `buf` once the GEMM result is written back.
            reader = None if prefill else "decode graph"
            for user in buf.users:
                if reader is None and user is not out:
                    reader = (
                        self._dense_reader(user)
                        if is_func(user, SLICE_SCATTER)
                        else str(user.target)
                    )
            if reader is None:
                padded += 1
            else:
                dense_readers.add(reader)
                n_rows, _ = buf.args[0]
                buf.args = ([n_rows, out.args[3]], *buf.args[1:])
                dense.append(buf)
        if dense:
            # Re-derive shapes and strides downstream of the now dense buffers.
            inputs = [p.meta["val"] for p in graph.find_nodes(op="placeholder")]
            FakeTensorProp(
                graph.owning_module, mode=detect_fake_mode(inputs)
            ).propagate_dont_convert_inputs(*inputs)
            for node in self._downstream(dense):
                self._refresh_eager_input_vals(node)
        logger.debug(
            "AiterW4A16OutputRowPadPass: %d outputs row-padded, %d made dense (%s)",
            padded,
            len(dense),
            ", ".join(sorted(dense_readers)),
        )

    def uuid(self) -> str:
        return VllmInductorPass.hash_source(self)
