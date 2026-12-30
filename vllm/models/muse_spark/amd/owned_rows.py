# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Layers for decode steps of 40 to 512 rows in which row g belongs to rank g % 4: the owner holds
the row's stream and multiplies it with the dense matrices."""

import os
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger

from .ops import dense_fp8_gfx1250 as dense
from .ops import front_gfx1250 as front
from .ops.boundary_gfx1250 import STREAM_APART
from .ops.expert_down_gfx1250 import prepare_ring
from .ops.experts_gfx1250 import _tile_log2
from .ops.out_product_gfx1250 import _in_mxfp8
from .ops.out_product_owner_gfx1250 import FEW_ROWS, SendsToOwners
from .ops.owned_gfx1250 import MAX_ROWS, OWN_ROWS, SIZE, TAPS, WORLD, OwnedRows
from .stages import ATTENTION, FEED_FORWARD, Partial, Rows, Stages

if TYPE_CHECKING:
    from .model import MuseSparkModel

logger = init_logger(__name__)

BESIDE = os.environ.get("VLLM_MUSE_DOWN_BESIDE") != "0"
_FROM = int(os.environ.get("VLLM_MUSE_OWNED_FROM", "40"))
MIN_ROWS = max(_FROM, STREAM_APART + 1)
if _FROM < MIN_ROWS:
    logger.warning("VLLM_MUSE_OWNED_FROM=%d: owned rows serve from %d rows on", _FROM, MIN_ROWS)


class OwnedLayers:

    def __init__(self, model: "MuseSparkModel", stages: Stages, tables: list[torch.Tensor]) -> None:
        group, device = get_tp_group(), model.norm.weight.device
        self.model, self.stages = model, stages
        self.layers = range(1, len(model.layers) - 1)
        self.tables = dict(zip(self.layers, tables))
        self.rows = OwnedRows(group.rank_in_group, group.cpu_group, device)
        self.product = SendsToOwners.of([model.layers[i].self_attn.o_proj for i in self.layers], stages, self.rows)
        self.front = stages.kernels["experts"].front
        self.front.share(front.SharedRows(group.rank_in_group, group.cpu_group, device))
        self.pooled = dense._Turns(device, (OWN_ROWS, SIZE), torch.bfloat16)
        self.marked = front.MarkedRows(device) if BESIDE else None
        if copies := stages.kernels["experts"].copies:
            self.front.ring(copies)
            prepare_ring(device, copies, group.rank_in_group)
        self.taps = 0

    def refusal(self, model: "MuseSparkModel", rows: int) -> str | None:
        if not MIN_ROWS <= rows <= MAX_ROWS:
            return f"not {MIN_ROWS} to {MAX_ROWS} rows"
        kernels = self.stages.kernels
        for i in (*self.layers, self.layers.stop):
            layer = model.layers[i]
            attention, moe = layer.self_attn, layer.feed_forward
            asked = [
                kernels["dense"].refusal(attention.qkv_proj, rows),
                kernels["boundary"].refusal(ATTENTION, rows),
                kernels["experts"].refusal(moe, rows),
            ]
            if i in self.layers:
                asked.append(kernels["dense"].refusal(moe.pooler, rows))
            if why := next(filter(None, asked), None):
                return f"layer {i}: {why}"
        return None

    def new_step(self) -> None:
        self.taps = 0

    def begin(self) -> None:
        logger.info_once("Muse owned rows serve steps of %d to %d rows", MIN_ROWS, MAX_ROWS)
        self.rows.begin()
        self.pooled.new_step()
        if self.marked is not None:
            self.marked.begin()
        self.taps = 0

    def __call__(
        self, i: int, positions: torch.Tensor, x: Rows, stream: torch.Tensor, tapped: bool
    ) -> tuple[Rows, torch.Tensor, torch.Tensor | None]:
        stages, layer = self.stages, self.model.layers[i]
        part = layer.self_attn.forward_stages(positions, x, stages, self.product, owned=True)
        f = self._behind_attention(i, part, stream, x)
        stages.crossed(i, ATTENTION)
        last = i + 1 == self.layers.stop
        tap = None
        if tapped or last:
            tap, self.taps = self.taps, self.taps + 1
        x, stream, all_rows = self._experts(i, part.rows, *f, tap)
        stages.crossed(i, FEED_FORWARD)
        return x, all_rows if last else stream, all_rows

    def _behind_attention(self, i: int, part: Partial, stream: torch.Tensor, x: Rows) -> tuple[Rows, torch.Tensor]:
        w = self.stages.weights[i, ATTENTION]
        factors = w.post, w.beta, w.alpha, w.following
        there = x if i == self.layers.start else None
        new, f = self.rows.own_sum(part.x, stream, factors, w.following_eps, w.post_eps, part.rows, there)
        self.stages.keep(part, stream, new, f, there)
        return f, new

    def _experts(
        self, i: int, rows: int, f: Rows, stream: torch.Tensor, tap: int | None
    ) -> tuple[Rows, torch.Tensor, torch.Tensor | None]:
        from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData

        stages, moe = self.stages, self.model.layers[i].feed_forward
        kernel, router = stages.kernels["experts"], moe.moe_router
        routed = moe.experts.routed_experts
        experts = routed.quant_method.moe_kernel.fused_experts.whole_experts(routed)
        pooler = moe.pooler.weight.data, moe.pooler.packed_weight_scale
        if rows > FEW_ROWS:
            self.front.scores(f.x, moe._router_planes, None, (f.tags, f.number))
        pooled = dense.whole(*pooler, f, None, True, into=self.pooled)
        if rows <= FEW_ROWS:
            self.front.scores(f.x, moe._router_planes, None, (f.tags, f.number))
        picked = self.front.rows(
            None,
            pooled.x,
            self.tables[i],
            kernel.front_tables(moe)[1],
            moe.pre_expert_norm.variance_epsilon,
            multiplier=router.router_output_multiplier or 1.0,
            factor=router.route_scale,
            division_eps=router.router_score_division_eps or 0.0,
            real=stages.real,
            pooled_ready=True,
            beside=True,
            shared=rows,
        )
        height = 1 << _tile_log2(rows, True)
        marks = None
        if self.marked is not None and kernel.down_waits(experts, rows):
            logger.info_once("Muse experts' down starts beside the front to %d rows", front.MARKED_ROUTES // front.TOP_K)
            marks = self.marked.take()
        copies = experts.copies if marks is not None and rows <= front.RING_ROWS else 0
        if copies:
            logger.info_once("Muse experts with a second place are dealt out to %d rows", front.RING_ROWS)
        act = self.front(
            picked, experts.w13, experts.scale13, tile_rows=height, near=experts.near, marks=marks, copies=copies, tally=kernel.tally
        )
        tiles = ExptData(act.hist, act.start, act.count, act.tiles)
        data = RoutingData(height, None, act.hist, act.hist.numel(), picked.picks.shape[1], tiles)
        out = kernel.down(act, data, experts, rows)
        if router.capture_fn is not None:
            router.capture_fn(picked.picks)
        w = stages.weights[i, FEED_FORWARD]
        behind = self.rows.behind_experts(
            out,
            act.row_of_route,
            picked.coef,
            kernel.norm_factor(moe),
            moe.post_expert_norm.variance_epsilon,
            (moe.unpooler.weight.data, moe.unpooler.packed_weight_scale),
            stream,
            (w.post, w.beta, w.alpha, w.following),
            w.following_eps,
            w.post_eps,
            tap=tap,
            marks=marks and (*marks, act.start[-1:]),
            tagged=i + 1 == self.layers.stop or not stages.kernels["dense"].by_words(rows),
        )
        stages.keep(f, stream, picked, act, out, behind)
        if i + 1 == self.layers.stop:
            stages.kernels["boundary"].comm.follow(behind.x, behind.tapped)
        return behind.x, behind.stream, behind.tapped


def _unfit(model: "MuseSparkModel", stages: Stages) -> str | None:
    kernels, last = stages.kernels, len(model.layers) - 1
    for slot in ("boundary", "dense", "experts"):
        if slot not in kernels:
            return f"no {slot}"
    if not kernels["boundary"].comm.writes_codes:
        return "the exchange writes no MXFP8"
    if kernels["experts"].front is None:
        return "no front of the experts"
    owned = range(1, last)
    if sum(i in model.aux_hidden_state_layers for i in range(2, last)) + 1 > TAPS:
        return "too many states for the draft"
    for i in owned:
        moe, weights = model.layers[i].feed_forward, [stages.weights[i, c] for c in (ATTENTION, FEED_FORWARD)]
        if kernels["experts"].front_tables(moe) is None or getattr(moe, "_router_planes", None) is None:
            return f"layer {i}: experts or router of another form"
        if not _in_mxfp8(moe.unpooler) or moe.unpooler.weight.shape[1] != SIZE:
            return f"layer {i}: the unpooler is not in MXFP8"
        if not moe.post_expert_norm.applies_weight_before_norm or not moe.post_expert_norm.has_weight:
            return f"layer {i}: norm behind the experts"
        if any(w.post is not None and not w.post_first for w in weights):
            return f"layer {i}: norm of the branch"
        factors = [t for w in weights for t in (w.post, w.beta, w.alpha, w.following) if t is not None]
        if any(t.dtype != torch.float32 or t.shape != (dense.INPUTS,) or not t.is_contiguous() for t in factors):
            return f"layer {i}: weights of the crossings"
    return None


def prepare(model: "MuseSparkModel", stages: Stages) -> OwnedLayers | None:
    """Collective: every rank builds, or none."""
    group = get_tp_group()
    found: list[Any] = [None] * WORLD
    why = _unfit(model, stages)
    maps = None
    if why is None:
        owned = range(1, len(model.layers) - 1)
        maps = [model.layers[i].feed_forward.experts.routed_experts._expert_map.cpu() for i in owned]
    dist.all_gather_object(found, (why, maps), group=group.cpu_group)
    if why := next((w for w, _ in found if w is not None), None):
        logger.info("Muse owned rows: %s", why)
        return None
    device, tables = model.norm.weight.device, []
    for n, i in enumerate(range(1, len(model.layers) - 1)):
        everybody = front.owner_map([theirs[n] for _, theirs in found]).to(device)
        bias = model.layers[i].feed_forward.moe_router.expert_bias
        tables.append(front.route_table(bias, everybody))
    return OwnedLayers(model, stages, tables)
