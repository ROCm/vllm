# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Where the gfx1250 kernels attach to the layers of the model: a slot for each kernel, its
buffers and tags, and the choice between it and the stock code by step size."""

import importlib
import importlib.util
import math
import os
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.utils import refill_derived
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager

from . import fp8_dense

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.attention import Attention

    from .model import MuseSparkModel

logger = init_logger(__name__)

DECODE_ROWS = 8
MAX_ROWS = 64 * DECODE_ROWS
WORLD = 4
ATTENTION, FEED_FORWARD = 1, 2
_KEPT = 4
PAUSED_ROWS = 16 if os.environ.get("VLLM_MUSE_PAUSES") != "0" else 0
FEW_ROWS = 39
BARRIER_EVERY = 4
SETS = 2 * BARRIER_EVERY

_SLOTS = {
    "start": "ops.step_start_gfx1250",
    "boundary": "ops.boundary_gfx1250",
    "product": "ops.out_product_gfx1250",
    "dense": "ops.dense_fp8_gfx1250",
    "attention": "ops.attention_gfx1250",
    "prompt_attention": "ops.prefill_attention_gfx1250",
    "experts": "ops.experts_gfx1250",
    "owned_rows": "owned_rows",
    "prompts": "prompts",
    "tail": "tail",
}


_TAG_WORDS = 2**18
_tags: list[tuple[torch.Tensor, list[int]]] = []
_recorded = False


def tag_set(device: torch.device, *shape: int) -> torch.Tensor:
    """Zeros [shape] int32 for tags that go by number, for as long as the process lives."""
    size = -(-math.prod(shape) // 64) * 64
    if not _tags or _tags[-1][0].device != device or _tags[-1][1][0] + size > _TAG_WORDS:
        if _recorded:
            raise RuntimeError("Muse: a new buffer of tags behind the first recorded step")
        words = torch.zeros(_TAG_WORDS, dtype=torch.int32, device=device)
        _tags.append((words, [0]))
    words, end = _tags[-1]
    end[0] += size
    return words[end[0] - size :][: math.prod(shape)].view(shape)


_early_rows = 0


def starts_early() -> bool:
    """Whether this step keeps the experts' barrier in some layers only (`BARRIER_EVERY`)."""
    return _early_rows > 0


def overlap_start(device: torch.device) -> None:
    if os.environ.get("VLLM_MUSE_OVERLAP_START") != "0" and torch.cuda.is_current_stream_capturing():
        from vllm.models.ergo.amd.ops.chiplets_gfx1250 import let_all_chiplets_overlap

        let_all_chiplets_overlap(device)


def rows_to_mark(x: torch.Tensor) -> torch.Tensor:
    return x[..., :_early_rows, :] if starts_early() else x


class Turns:

    def __init__(self, device, row_bytes: int, head: int = 0, value: int = -1, later: int = BARRIER_EVERY) -> None:
        self.row_bytes, self.head, self.value, self.later = row_bytes, head, value, later
        self.memory = torch.empty(SETS * self._size(FEW_ROWS), dtype=torch.uint8, device=device)
        self.uses, self.full = 0, [False] * SETS

    def _size(self, rows: int) -> int:
        return -(-(self.head + rows * self.row_bytes) // 512) * 512

    def new_step(self) -> None:
        self.uses, self.full = 0, [starts_early()] * SETS
        if starts_early():
            fill(self.memory[: SETS * self._size(_early_rows)], self.value)

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        mine, again = self.uses % SETS, (self.uses - self.later) % SETS
        if not self.full[mine]:
            raise RuntimeError("Muse: the marks of this buffer were not reset before use; restart the server")
        self.uses += 1
        self.full[mine], self.full[again] = False, True
        size = self._size(_early_rows)
        used = self.head + _early_rows * self.row_bytes
        return self.memory[mine * size :][:used], self.memory[again * size :][:used]


_fills: list[tuple[torch.Tensor, int]] | None = None


def fill(x: torch.Tensor, value: int) -> None:
    if _fills is None:
        x.view(torch.int32).fill_(value)
    else:
        _fills.append((x, value))


def cleared_tags() -> tuple[torch.Tensor, ...]:
    """The tags of all kernels, for a launch of the step's start that clears them itself."""
    global _recorded
    _recorded = _recorded or torch.cuda.is_current_stream_capturing()
    return tuple(words for words, _ in _tags)


def clear_tags() -> None:
    for words in cleared_tags():
        fill(words, 0)


class Rows(NamedTuple):

    x: torch.Tensor
    tags: torch.Tensor | None = None
    number: int = 0
    marks: bool = False
    parts: int = 1
    codes: torch.Tensor | None = None
    own_words: bool = False


class Mxfp8Linear:

    takes_codes, waits = True, False

    @staticmethod
    def of(linear) -> type["Mxfp8Linear"] | None:
        kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
        key = getattr(kernel, "input_quant_key", None)
        if key is None or key() != kMxfp8Dynamic or not kernel.supports_quantized_input(linear):
            return None
        if os.environ.get("VLLM_MUSE_LINEAR_CODES") == "0":
            return None
        return Mxfp8Linear

    @staticmethod
    def input(x: Rows) -> torch.Tensor | QuantizedActivation:
        if x.codes is None:
            return x.x
        rows = x.codes.numel() // 2112
        codes, scales = x.codes.view(-1).split([rows * 2048, rows * 64])
        return QuantizedActivation(
            data=codes.view(rows, 2048).view(torch.float8_e4m3fn),
            scale=scales.view(rows, 64),
            orig_dtype=torch.bfloat16,
            orig_shape=torch.Size((rows, 2048)),
            quant_key=kMxfp8Dynamic,
        )


class Routes(NamedTuple):
    """A row is there as in `Rows`, by tag or barrier."""

    picks: torch.Tensor
    coef: torch.Tensor
    tags: torch.Tensor | None = None
    number: int = 0


class Partial(NamedTuple):
    """This rank's part of a branch."""

    rows: int
    layer: int
    crossing: int
    x: torch.Tensor | None


class BoundaryWeights(NamedTuple):
    """`stream = alpha * stream + beta * norm(sum)`, `next = norm(stream) * following`."""

    post: torch.Tensor | None
    post_first: bool
    post_eps: float
    alpha: torch.Tensor
    beta: torch.Tensor
    following: torch.Tensor
    following_eps: float


class DecodeBatch(NamedTuple):
    kv_cache: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    starts: torch.Tensor
    longest: int
    slots: torch.Tensor


def decode_batch(attn: "Attention", rows: int) -> DecodeBatch | None:
    meta, _, kv_cache, slots = get_attention_context(attn.layer_name)
    if meta is None or slots is None or kv_cache.numel() == 0:
        return None
    if not getattr(meta, "causal", True) or meta.num_actual_tokens != rows:
        return None
    return DecodeBatch(
        kv_cache,
        meta.block_table,
        meta.seq_lens,
        meta.query_start_loc,
        meta.max_query_len,
        slots,
    )


def model_state_wrappers() -> list[Callable[[type], type]]:
    from vllm.platforms.rocm import on_gfx1250

    if not on_gfx1250():
        return []
    names = [f"{__package__}.{part}" for part in ("read_rows", "tail", "expert_moves", "expert_copies")]
    modules = [importlib.import_module(n) for n in names if importlib.util.find_spec(n)]
    return [m.model_state_cls for m in modules if hasattr(m, "model_state_cls")]


def model_state_cls(wrappers: list[Callable[[type], type]]) -> type:
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    cls: type = DefaultModelState
    for wrap in wrappers:
        cls = wrap(cls)
    return cls


def decoding_rows(attn: "Attention", rows: int) -> list[tuple[int, int]] | None:
    meta, *_ = get_attention_context(attn.layer_name)
    starts = None if meta is None else meta.query_start_loc_cpu
    if starts is None or meta.num_actual_tokens != rows:
        return None
    found: list[tuple[int, int]] = []
    ends = starts[: meta.seq_lens.shape[0] + 1].tolist()
    for first, end in zip(ends, ends[1:]):
        if not 0 < end - first <= DECODE_ROWS:
            continue
        if found and found[-1][1] == first:
            first = found.pop()[0]
        found.append((first, end))
    return found


def _wait_for_filled_blocks(model: "MuseSparkModel", vllm_config: "VllmConfig") -> None:
    for layer in model.layers:
        attn = layer.self_attn.attn
        attn.same_step_hits = False
        config = attn.get_kv_cache_config(vllm_config)
        cls, params = config.manager_cls, config.manager_config.params
        waits = cls.defers_hit is not SingleTypeKVCacheManager.defers_hit
        if getattr(params, "same_step_hits", True) or not waits:
            raise RuntimeError(
                f"{attn.layer_name}: {cls.__name__} lets a request hit blocks that are "
                "filled in the same step; Muse Spark's gfx1250 attention cannot serve it"
            )


def _full_weight(norm) -> torch.Tensor | None:
    if not norm.has_weight:
        return None
    weight = norm.weight.detach().float()
    return weight + norm.fused_gain_center if norm.fused_gain_center else weight.clone()


class Stages:
    """The kernels of one model on this rank."""

    def __init__(self, model: "MuseSparkModel") -> None:
        self.model = model
        self.kernels: dict[str, Any] = {}
        self.real: torch.Tensor | None = None
        self._kept: deque[list] = deque([[]], maxlen=_KEPT + 1)
        self._under_way = False
        self.load_weights()

    @classmethod
    def build(
        cls, model: "MuseSparkModel", vllm_config: "VllmConfig"
    ) -> "Stages | None":
        from vllm.platforms.rocm import on_gfx1250

        tp = get_tp_group()
        if not on_gfx1250() or tp.world_size != WORLD or not model.fuse_across_layers:
            return None
        if model.config.hidden_size != 8192 or not _any_module():
            return None
        stages = cls(model)
        if fp8_dense.is_mxfp8(model.layers[0].self_attn.o_proj):
            fp8_dense.whole_matrices(model)
        for slot in _SLOTS:
            kernel, why = stages._prepare(slot)
            answers: list = [None] * WORLD
            dist.all_gather_object(answers, why, group=tp.cpu_group)
            if any(answers):
                logger.info(
                    "Muse %s: stock code (%s)", slot, next(filter(None, answers))
                )
                continue
            stages.kernels[slot] = kernel
        if "attention" in stages.kernels or "prompts" in stages.kernels:
            _wait_for_filled_blocks(model, vllm_config)
        if "prompt_attention" in stages.kernels:
            for layer in model.layers:
                stages._wrap_backend(layer.self_attn)
        if "experts" in stages.kernels:
            stages.kernels["experts"].agree(tp.cpu_group)
        return stages if stages.kernels else None

    def _wrap_backend(self, attention: Any) -> None:
        stock = attention.attn.impl.forward

        def forward(layer, query, key, value, kv_cache, attn_metadata, output, **kw):
            args = (layer, query, key, value, kv_cache, attn_metadata, output)
            kernel = None
            if attn_metadata is not None and kv_cache.numel():
                rows = attn_metadata.num_actual_tokens
                kernel = self.get("prompt_attention", attention, rows, *args[1:])
            return (kernel or stock)(*args, **kw)

        attention.attn.impl.forward = forward

    def _prepare(self, slot: str) -> tuple[Any, str | None]:
        choice = os.environ.get(f"VLLM_MUSE_{slot.upper()}") or _SLOTS[slot]
        if choice == "0":
            return None, "switched off"
        if slot == "product" and "boundary" not in self.kernels:
            return None, "the exchange is off"
        name = f"{__package__}.{choice}"
        if importlib.util.find_spec(name) is None:
            if choice != _SLOTS[slot]:
                raise ValueError(f"VLLM_MUSE_{slot.upper()}={choice}: no such module")
            return None, "no kernel"
        prepare = getattr(importlib.import_module(name), "prepare", None)
        kernel = None if prepare is None else prepare(self.model, self)
        if kernel is not None:
            logger.info("Muse %s: %s", slot, choice)
        return (
            kernel,
            None if kernel is not None else "the kernel does not take this model",
        )

    def load_weights(self) -> None:
        layers = self.model.layers
        self.weights: dict[tuple[int, int], BoundaryWeights] = {}
        for i, layer in enumerate(layers):
            last = i + 1 == len(layers)
            follow = (
                self.model.norm if last else layers[i + 1].self_attn.pre_qkv_proj_norm
            )
            for crossing, post, gate, following in (
                (ATTENTION, layer.post_attn_norm, layer.add_attn, layer.pre_ffn_norm),
                (FEED_FORWARD, layer.post_ffn_norm, layer.add_ffn, follow),
            ):
                full = [_full_weight(post), _full_weight(following)]
                for name, weight in zip(("post", "following"), full):
                    refill_derived(self, f"_{name}_{i}_{crossing}", weight)
                self.weights[i, crossing] = BoundaryWeights(
                    getattr(self, f"_post_{i}_{crossing}"),
                    post.applies_weight_before_norm,
                    post.variance_epsilon,
                    gate.alpha,
                    gate.beta,
                    getattr(self, f"_following_{i}_{crossing}"),
                    following.variance_epsilon,
                )

    def get(self, slot: str, owner: Any, rows: int, *more: Any) -> Any:
        kernel = self.kernels.get(slot)
        if kernel is None:
            return None
        why = kernel.refusal(owner, rows, *more)
        if why is not None:
            logger.info_once("Muse %s: stock code for some steps (%s)", slot, why)
            return None
        logger.info_once("Muse %s serves (%s)", slot, type(kernel).__name__)
        return kernel

    def _early(self, rows: int, batch: DecodeBatch | None) -> bool:
        experts = self.kernels.get("experts")
        return 0 < rows <= FEW_ROWS and experts is not None and experts.starts_early(rows, batch)

    def keeps_barrier(self, layer: int) -> bool:
        last = len(self.model.layers) - 2
        return not starts_early() or layer <= 1 or layer % BARRIER_EVERY == last % BARRIER_EVERY

    def new_step(self, batch: DecodeBatch | None = None, rows: int = 0) -> None:
        global _early_rows
        if self._under_way:
            raise RuntimeError(
                "Muse: a step broke off on this rank, the others wait for rows of it: "
                "restart the server (the first error is further up in this rank's log)"
            )
        self._under_way = True
        _early_rows = rows if self._early(rows, batch) else 0
        requests = 0 if batch is None else batch.seq_lens.shape[0]
        self.real = None if batch is None else batch.starts[requests : requests + 1]
        self._kept = deque([[]], maxlen=(2 * BARRIER_EVERY if starts_early() else _KEPT) + 1)
        clear_tags()
        for kernel in self.kernels.values():
            if (start := getattr(kernel, "new_step", None)) is not None:
                start()

    def start(
        self, model: "MuseSparkModel", ids: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, Rows] | None:
        global _fills
        rows = ids.shape[0]
        if not torch.cuda.is_current_stream_capturing() or rows > MAX_ROWS:
            return None
        kernel = self.get("start", model, rows)
        if kernel is None:
            return None
        _fills = fills = []
        try:
            self.new_step(decode_batch(model.layers[0].self_attn.attn, rows), rows)
        finally:
            _fills = None
        started = kernel(ids, fills)
        assert started[1].tags is None and not started[1].marks
        for other in self.kernels.values():
            if (ahead := getattr(other, "plan_ahead", None)) is not None:
                ahead(model.layers, positions, rows)
        return started

    def end_step(self) -> None:
        self._under_way = False

    def keep(self, *tensors: Any) -> None:
        self._kept[-1].append(tensors)

    def crossed(self, layer: int | None = None, crossing: int = 0) -> None:
        self._kept.append([])
        if layer is None:
            return
        for kernel in self.kernels.values():
            if (beside := getattr(kernel, "crossed", None)) is not None:
                beside(layer, crossing)


def _any_module() -> bool:
    return any(
        importlib.util.find_spec(f"{__package__}.{name}") is not None
        for name in _SLOTS.values()
    )


__all__ = [
    "ATTENTION",
    "FEED_FORWARD",
    "MAX_ROWS",
    "BoundaryWeights",
    "DecodeBatch",
    "Partial",
    "Routes",
    "Rows",
    "Stages",
    "Turns",
    "clear_tags",
    "cleared_tags",
    "decode_batch",
    "decoding_rows",
    "fill",
    "overlap_start",
    "rows_to_mark",
    "model_state_cls",
    "model_state_wrappers",
    "starts_early",
    "tag_set",
]
