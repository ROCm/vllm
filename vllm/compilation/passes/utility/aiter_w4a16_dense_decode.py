# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from torch import fx
from torch._higher_order_ops.auto_functionalize import (
    auto_functionalized,
    auto_functionalized_v2,
)

from vllm.config.utils import Range
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mixed_precision.aiter_w4a16 import (
    MAX_DENSE_ACTIVATION_M,
)

from ..fx_utils import is_func
from ..vllm_inductor_pass import VllmInductorPass

logger = init_logger(__name__)

AUTO_FUNCTIONALIZED = (auto_functionalized, auto_functionalized_v2)


def _gemm_op():
    try:
        return torch.ops.aiter.hipb_w4a16_mm_out.default
    except AttributeError:  # AITER absent, or without the W4A16 GEMM
        return None


class AiterW4A16DenseDecodePass(VllmInductorPass):
    """Hand AITER's W4A16 GEMM dense activations in decode graphs.

    `AiterW4A16LinearKernel` row-pads its activations in traced code:

        buf = empty([M, stride])
        padded = slice(slice_scatter(buf, copy(slice(buf), x), 1, 0, K), 1, 0, K)
        hipb_w4a16_mm_out(padded, ...)

    Row padding is for prefill. In graphs compiled for batches up to
    MAX_DENSE_ACTIVATION_M the GEMM reads a dense `x` instead.
    """

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        return compile_range.end <= MAX_DENSE_ACTIVATION_M

    @staticmethod
    def _reads_as_activation(user: fx.Node, node: fx.Node, op) -> bool:
        if is_func(user, op):
            return user.args[0] is node
        return (
            user.op == "call_function"
            and user.target in AUTO_FUNCTIONALIZED
            and user.args[0] is op
            and user.kwargs.get("x") is node
        )

    @staticmethod
    def _padded_source(node: fx.Node) -> fx.Node | None:
        """`x` when `node` is the padded copy of `x`, else None."""
        if not is_func(node, torch.ops.aten.slice.Tensor):
            return None
        scatter, *window = node.args
        if not is_func(scatter, torch.ops.aten.slice_scatter.default):
            return None
        base, src, *scatter_window = scatter.args
        if window != scatter_window or window[:2] != [1, 0]:
            return None
        if not is_func(base, torch.ops.aten.empty.memory_format):
            return None
        if is_func(src, torch.ops.aten.copy.default):
            copied = src.args[1]
            dst_val, src_val = src.meta.get("val"), copied.meta.get("val")
            if (
                dst_val is not None
                and src_val is not None
                and dst_val.shape == src_val.shape
                and dst_val.dtype == src_val.dtype
            ):
                return copied
        return src

    @staticmethod
    def _expect_dense_activation(user: fx.Node) -> None:
        """Inductor lays a custom op's inputs out as tracing saw them, which
        was row-padded; make that record dense too."""
        if "eager_input_vals" not in user.meta:
            return
        fake_args, fake_kwargs = user.meta["eager_input_vals"]
        in_kwargs = "x" in fake_kwargs
        fake_x = fake_kwargs["x"] if in_kwargs else fake_args[0]
        with fake_x.fake_mode:
            dense = torch.empty(fake_x.shape, dtype=fake_x.dtype, device=fake_x.device)
        if in_kwargs:
            fake_kwargs = {**fake_kwargs, "x": dense}
        else:
            fake_args = (dense, *fake_args[1:])
        user.meta["eager_input_vals"] = (fake_args, fake_kwargs)

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        op = _gemm_op()
        if op is None:
            return
        count = 0
        for node in list(graph.nodes):
            src = self._padded_source(node)
            if src is None or not node.users:
                continue
            users = list(node.users)
            if all(self._reads_as_activation(u, node, op) for u in users):
                node.replace_all_uses_with(src)
                for user in users:
                    self._expect_dense_activation(user)
                count += 1
        if count:
            graph.eliminate_dead_code()
        logger.debug("AiterW4A16DenseDecodePass: %d GEMMs read dense rows", count)

    def uuid(self) -> str:
        return VllmInductorPass.hash_source(self)
