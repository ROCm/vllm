# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import operator

import torch
from torch import fx
from torch._guards import detect_fake_mode
from torch._higher_order_ops.auto_functionalize import auto_functionalized
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from vllm.config.utils import Range
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mixed_precision.aiter_w4a16 import (
    MAX_DENSE_ACTIVATION_M,
)
from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (
    padded_row_stride_bytes,
)

from ..fx_utils import is_func
from ..vllm_inductor_pass import VllmInductorPass
from .aiter_w4a16_dense_decode import _gemm_op

logger = init_logger(__name__)

SLICE = torch.ops.aten.slice.Tensor
SLICE_SCATTER = torch.ops.aten.slice_scatter.default
EMPTY = torch.ops.aten.empty.memory_format
RESHAPES = (torch.ops.aten.reshape.default, torch.ops.aten.view.default)
# Custom ops whose kernels take a row stride for these arguments.
STRIDE_AWARE_READERS = {
    "vllm_aiter::rms_norm": ("x",),
    "vllm_aiter::fused_add_rms_norm": ("x", "residual"),
}


class AiterW4A16OutputRowPadPass(VllmInductorPass):
    """Row-pad the output of AITER's W4A16 GEMM in prefill graphs.

    The GEMM wants its output rows `padded_row_stride_bytes` apart, as its
    weight and prefill activation rows are. It writes them itself, so padding
    costs no copy:

        buf = empty([M, N])                  buf = empty([M, stride])
        hipb_w4a16_mm_out(..., buf, ...) ->  hipb_w4a16_mm_out(..., buf[:, :N], ...)

    A padded tensor is a view whose rows are further apart than its width,
    which a kernel that indexes row t at t * width misreads, and the graphs
    of a model are compiled separately with the layout of the tensors they
    exchange already fixed. So an output is padded only when every reader,
    through views, is an ATen/prims op of the same graph (lowered by
    Inductor, or a stride-aware ATen kernel) or one of STRIDE_AWARE_READERS.
    Everything else (other custom ops, tensors leaving the graph, decode
    graphs, uncompiled code) keeps dense rows.

    Runs after vLLM IR lowering, so it sees which IR ops became opaque kernels.
    """

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        return compile_range.start > MAX_DENSE_ACTIVATION_M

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

    @staticmethod
    def _takes_row_stride(user: fx.Node, node: fx.Node) -> bool:
        target = user.target
        if not isinstance(target, torch._ops.OpOverload):
            return False
        params = STRIDE_AWARE_READERS.get(target._schema.name)
        if params is None:
            return False
        names = [a.name for a in target._schema.arguments]
        bound = dict(zip(names, user.args)) | dict(user.kwargs)
        return all(bound[name] is not node or name in params for name in names)

    def _dense_reader(self, node: fx.Node, custom: list[fx.Node]) -> str | None:
        """A reader of `node` that may assume dense rows, or None. The
        stride-aware custom ops that read it are added to `custom`."""
        for user in node.users:
            if user.op != "call_function":
                return "graph output"  # the reader is unknown
            if self._is_view(user):
                reader = self._dense_reader(user, custom)
                if reader is not None:
                    return reader
            elif self._takes_row_stride(user, node):
                custom.append(user)
            elif not self._is_aten(user):
                if is_func(user, auto_functionalized):
                    return str(user.args[0])
                return str(user.target)
        return None

    @staticmethod
    def _refresh_eager_input_vals(node: fx.Node) -> None:
        """Inductor lays a custom op's inputs out as tracing saw them, which
        was dense; record the layout they have now."""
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

    @staticmethod
    def _pad(graph: fx.Graph, node: fx.Node, buf: fx.Node, result: fx.Node) -> None:
        n_rows, n = buf.args[0]
        val = result.meta["val"]
        stride = padded_row_stride_bytes(n * val.element_size()) // val.element_size()
        buf.args = ([n_rows, stride], *buf.args[1:])
        with graph.inserting_before(node):
            out = graph.call_function(SLICE, (buf, 1, 0, n))
        node.kwargs = {**node.kwargs, "out": out}
        # The functional form of "the GEMM wrote `out`, a slice of `buf`".
        with graph.inserting_after(result):
            written = graph.call_function(SLICE_SCATTER, (buf, result, 1, 0, n))
        with graph.inserting_after(written):
            padded = graph.call_function(SLICE, (written, 1, 0, n))
        result.replace_all_uses_with(padded, delete_user_cb=lambda u: u is not written)
        # Inductor lays a custom op's inputs out as tracing saw them, which
        # was dense.
        if "eager_input_vals" in node.meta:
            fake_args, fake_kwargs = node.meta["eager_input_vals"]
            fake_out = fake_kwargs["out"]
            with fake_out.fake_mode:
                strided = torch.empty_strided(
                    fake_out.shape,
                    (stride, 1),
                    dtype=fake_out.dtype,
                    device=fake_out.device,
                )
            node.meta["eager_input_vals"] = (fake_args, {**fake_kwargs, "out": strided})

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        op = _gemm_op()
        if op is None:
            return
        padded = 0
        dense_readers: dict[str, int] = {}
        custom_readers: list[fx.Node] = []
        for node in list(graph.nodes):
            if not (is_func(node, auto_functionalized) and node.args[0] is op):
                continue
            buf = node.kwargs.get("out")
            results = [
                u for u in node.users if is_func(u, operator.getitem) and u.args[1] == 1
            ]
            if not is_func(buf, EMPTY) or len(buf.users) != 1 or len(results) != 1:
                continue
            val = results[0].meta.get("val")
            if val is None or val.dim() != 2 or not isinstance(buf.args[0][1], int):
                continue
            row_bytes = val.shape[1] * val.element_size()
            if padded_row_stride_bytes(row_bytes) == row_bytes:
                continue
            custom: list[fx.Node] = []
            reader = self._dense_reader(results[0], custom)
            if reader is None:
                self._pad(graph, node, buf, results[0])
                custom_readers += custom
                padded += 1
            else:
                dense_readers[reader] = dense_readers.get(reader, 0) + 1
        if padded:
            # Shapes and strides of the new nodes and of what reads them.
            inputs = [p.meta["val"] for p in graph.find_nodes(op="placeholder")]
            FakeTensorProp(
                graph.owning_module, mode=detect_fake_mode(inputs)
            ).propagate_dont_convert_inputs(*inputs)
            for reader_node in custom_readers:
                self._refresh_eager_input_vals(reader_node)
        logger.debug(
            "AiterW4A16OutputRowPadPass: %d outputs row-padded, dense for: %s",
            padded,
            dense_readers,
        )

    def uuid(self) -> str:
        return VllmInductorPass.hash_source(self, padded_row_stride_bytes)
