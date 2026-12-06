# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve `vllm::with_row_stride` markers against attention outputs.

See vllm/model_executor/layers/row_stride.py for the marker. An attention
layer and the op that reads its output end up in different graphs once the
model graph is split at the attention op, and the layout of a tensor that
crosses graphs is fixed by then. So this runs on the whole graph, before the
split.
"""

import operator
from collections.abc import Sequence
from typing import Any

import torch
from torch import fx
from torch._guards import detect_fake_mode

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.torch_utils import _resolve_layer_name

logger = init_logger(__name__)

VIEWS = ("view", "reshape")
ATTENTION_OP = "unified_attention_with_output"
OUTPUT_ARG = 3
LAYER_NAME_ARG = 4


def _is_op(node: fx.Node, name: str) -> bool:
    packet = getattr(torch.ops.vllm, name, None)
    if packet is None or node.op != "call_function":
        return False
    target = node.target
    return target is packet or getattr(target, "overloadpacket", None) is packet


def _is_view(node: fx.Node) -> bool:
    return node.op == "call_method" and node.target in VIEWS


def _source(node: fx.Node) -> fx.Node:
    while _is_view(node):
        node = node.args[0]
    return node


def _readers(node: fx.Node) -> list[tuple[fx.Node, fx.Node]]:
    """(reader, the view of `node` it reads) for every reader of `node`."""
    out = []
    for user in node.users:
        if _is_view(user) and user.args[0] is node:
            out += _readers(user)
        else:
            out.append((user, node))
    return out


def _example(arg: Any) -> Any:
    return fx.map_arg(arg, lambda n: n.meta["example_value"])


def _set_example_values(nodes: list[fx.Node]) -> None:
    """The graphs the model is split into are compiled for the layouts in
    `example_value`, so give the new nodes one and redo the views of them."""
    todo = list(nodes)
    while todo:
        node = todo.pop(0)
        args, kwargs = _example(node.args), _example(node.kwargs)
        if node.op == "call_method":
            value = getattr(args[0], node.target)(*args[1:], **kwargs)
        else:
            value = node.target(*args, **kwargs)
        node.meta["example_value"] = value
        todo += [u for u in node.users if _is_view(u) and u.args[0] is node]


def _attention_layer(
    node: fx.Node,
    placeholders: dict[fx.Node, Any],
    vllm_config: VllmConfig,
) -> Any:
    name = node.args[LAYER_NAME_ARG] if len(node.args) > LAYER_NAME_ARG else None
    if isinstance(name, fx.Node):
        name = placeholders.get(name)
    if name is None:
        return None
    context = vllm_config.compilation_config.static_forward_context
    return context.get(_resolve_layer_name(name))


def pad_attention_outputs(
    gm: fx.GraphModule, example_inputs: Sequence[Any], vllm_config: VllmConfig
) -> int:
    """Lay the output of an attention layer out with the row stride its only
    reader asks for, when the layer's backend can write it so.

    Returns the number of attention outputs changed. Markers that are not
    resolved here are left for RowStrideMarkerPass.
    """
    graph = gm.graph
    placeholders = dict(
        zip((n for n in graph.nodes if n.op == "placeholder"), example_inputs)
    )
    count = 0
    for marker in [n for n in graph.nodes if _is_op(n, "with_row_stride")]:
        x, row_stride = marker.args[0], marker.args[1]
        buf = _source(x)
        if not (buf.op == "call_function" and buf.target is torch.empty):
            continue
        # The buffer must be read by the attention op, which writes it, and
        # by this marker only.
        readers = _readers(buf)
        writers = [
            (r, view)
            for r, view in readers
            if _is_op(r, ATTENTION_OP)
            and len(r.args) > OUTPUT_ARG
            and r.args[OUTPUT_ARG] is view
        ]
        if len(writers) != 1 or not isinstance(row_stride, int):
            continue
        if any(r is not marker and r is not writers[0][0] for r, _ in readers):
            continue
        layer = _attention_layer(writers[0][0], placeholders, vllm_config)
        impl = getattr(layer, "impl", None)
        if impl is None or not getattr(impl, "supports_output_row_stride", False):
            continue
        size = buf.args[0]
        if isinstance(size, fx.Node) and size.target is torch.Size:
            size = size.args[0]
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            continue
        num_rows, width = size
        if not isinstance(width, int) or width >= row_stride:
            continue
        with graph.inserting_before(buf):
            padded = graph.call_function(
                torch.empty, ((num_rows, row_stride),), dict(buf.kwargs)
            )
            rows = graph.call_function(
                operator.getitem, (padded, (slice(None), slice(None, width)))
            )
        buf.replace_all_uses_with(rows)
        size_node = buf.args[0]
        graph.erase_node(buf)
        if isinstance(size_node, fx.Node) and not size_node.users:
            graph.erase_node(size_node)
        with detect_fake_mode(marker.meta["example_value"]):
            _set_example_values([padded, rows])
        marker.replace_all_uses_with(x)
        graph.erase_node(marker)
        count += 1
    if count:
        # No dead code elimination: it may drop ops that only write an argument.
        graph.lint()
        gm.recompile()
    logger.debug("Row-padded %d attention outputs", count)
    return count
