# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copies of some routed experts on the next of the four GPUs. The routes of a step are dealt out
over both places, the same way on all ranks. VLLM_ERGO_EXPERT_COPIES: experts a GPU."""

import contextlib

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import rocm_moe_picks_gfx1250 as picks
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.rocm_near_memory_gfx1250 import (
    copies_wanted,
    storage_bytes,
    with_room,
)
from vllm.model_executor.layers.fused_moe.rocm_moe_tables_gfx1250 import prepare
from vllm.model_executor.layers.fused_moe.router import (
    rocm_sigmoid_bias_flat_topk as flat_topk,
)
from vllm.model_executor.utils import replace_parameter
from vllm.models.muse_spark.amd.expert_copies import DealingCheck, _bring
from vllm.models.muse_spark.amd.ops import expert_moves_gfx1250 as kernels

from . import moves
from .moe import prompt_sort
from .ops.expert_ring_gfx1250 import Places
from .ops.shared_fp8_gfx1250 import quantize

__all__ = ["DealingCheck", "fill"]

logger = init_logger(__name__)

RANKS, PLACES = 4, 64


def _weights(moe) -> list[torch.Tensor]:
    up, down = moe.expert_up, moe.expert_up.down
    norm = moe.experts.routed_experts.expert_output_norm_scale.data
    return [up.weight, up.weight_scale, down.values, down.scales, norm]


@torch.no_grad()
def _check_readers(moe, copies: int, rank: int) -> str | None:
    routed = moe.experts.routed_experts
    experts = routed.quant_method.moe_kernel.fused_experts
    weights = routed.w13_weight_triton, routed.w2_weight_triton
    device, hook, made = moe.expert_up.table.device, experts.post_gemm2_hook, []
    gen = torch.Generator(device).manual_seed(0)
    x = torch.randn(8192, device=device, dtype=torch.float32, generator=gen).bfloat16()
    ids = [rank * PLACES + copies - 1, (rank - 1) % RANKS * PLACES + copies - 1]
    slots = torch.full((RANKS * PLACES,), -1, dtype=torch.int32, device=device)
    slots[ids[0]], slots[ids[1]] = copies - 1, PLACES + copies - 1

    def keep(rows, _) -> None:
        picks = rows.topk_ids.view(-1)
        at = rows.expanded_idx_to_permuted_idx.view(-1)
        first = [int((picks == e).nonzero()[0]) for e in ids]
        made.append(rows.gemm2_permuted[at[first].long()].view(torch.int16).cpu())

    experts.post_gemm2_hook = keep
    sort, experts.route_sort = experts.route_sort, None
    try:
        for n in (64, 256, 600, 2048):
            picks = torch.arange(n * 8, dtype=torch.int32, device=device) % (RANKS * PLACES)
            half = {"dtype": torch.float32, "device": device}
            experts.apply(
                *(torch.empty(n, 8192, dtype=torch.bfloat16, device=device),),
                *(x.expand(n, -1).contiguous(), *weights),
                *(torch.full((n, 8), 0.125, **half), picks.view(n, 8)),
                *(MoEActivation.RELU2_NO_MUL, RANKS * PLACES, slots),
                *(None, None, None, None, None, False),
            )
    finally:
        experts.post_gemm2_hook, experts.route_sort = hook, sort
    every: list = [None] * RANKS
    dist.all_gather_object(every, made, group=get_tp_group().cpu_group)
    for own, copy in zip(every[(rank - 1) % RANKS], made):
        if not torch.equal(own[0], copy[1]):
            return f"{routed.layer_name}: a copy differs from its original"
    return None


@torch.no_grad()
def _check_front(moe) -> str | None:
    routed, front, experts = moe.experts.routed_experts, moe.expert_front, _experts(moe)
    weights = routed.w13_weight_triton, routed.w2_weight_triton
    device, slots, made = front.device, moe._expert_slot_map, []
    gen, hook = torch.Generator(device).manual_seed(0), experts.post_gemm2_hook
    fp32 = {"dtype": torch.float32, "device": device}

    def keep(rows, _) -> None:
        at = rows.expanded_idx_to_permuted_idx.view(-1)
        made.append((rows.gemm2_permuted[at[at >= 0].long()].float(), experts.dealt_map.clone()))

    experts.post_gemm2_hook = keep
    try:
        for n, first in ((64, 0), (256, 1), (64, 1)):
            x = torch.randn(n, 8192, **fp32, generator=gen).bfloat16()
            at = torch.arange(n * 8, device=device) % (2 * PLACES)
            wanted = (at // PLACES * 2 + first) * PLACES + at % PLACES
            scores = torch.full((n, RANKS * PLACES), -20.0, **fp32)
            scores.scatter_(1, wanted.view(n, 8), 20.0)
            shares = torch.empty(n, 8, **fp32)
            ids = torch.empty(n, 8, dtype=torch.int32, device=device)
            made.clear()
            for arm in (front.arm(n), contextlib.nullcontext()):
                with arm as experts.front:
                    if experts.front is not None:
                        bias = torch.zeros(RANKS * PLACES, **fp32)
                        flat_topk.sigmoid_bias_flat_topk(scores, bias, shares, ids, False)
                    experts.quantized_input = x, quantize(x)
                    experts.apply(
                        *(torch.empty_like(x), x, *weights, shares, ids),
                        *(MoEActivation.RELU2_NO_MUL, RANKS * PLACES, slots),
                        *(None, None, None, None, None, False),
                    )
            if not torch.equal(ids.sort(1).values, wanted.view(n, 8).sort(1).values.int()):
                return f"{routed.layer_name}: {n} tokens, the one launch chose other experts"
            (rows, places), (want, theirs) = made
            if not torch.equal(places, theirs):
                return f"{routed.layer_name}: {n} tokens, the one launch assigned the experts differently"
            if not bool((rows - want).norm() <= 1e-2 * want.norm()):
                return f"{routed.layer_name}: {n} tokens, the rows differ behind the one launch"
    finally:
        experts.post_gemm2_hook, experts.front, experts.dealt_map = hook, None, None
    return None


def _experts(moe):
    return moe.experts.routed_experts.quant_method.moe_kernel.fused_experts


@torch.no_grad()
def fill(moes: list) -> torch.Tensor | None:
    """Collective, after loading: brings the copies over."""
    group, copies = get_tp_group(), copies_wanted()
    if not (copies and moes):
        return None
    rank, why = group.rank_in_group, None
    if group.world_size != RANKS:
        why = f"{group.world_size} GPUs"
    elif moves.enabled():
        why = "experts that move"
    for moe in moes if why is None else ():
        ids = torch.arange(RANKS * PLACES) - rank * PLACES
        own = torch.where((ids >= 0) & (ids < PLACES), ids, -1)
        slots = moe._expert_slot_map
        if moe.expert_up is None:
            why = "experts without the launch that deals them out"
        elif slots is None or not torch.equal(slots.cpu().long(), own):
            why = "experts in another order"
        elif moe.expert_up.weight.shape[0] != PLACES + copies:
            why = "no room behind the weights"
    answers: list = [None] * group.world_size
    dist.all_gather_object(answers, (copies, why), group=group.cpu_group)
    if all(a == (copies, None) for a in answers):
        near = [moe.expert_up.near for moe in moes]
        dist.all_gather_object(answers, near, group=group.cpu_group)
        mixed = [i for i, layer in enumerate(zip(*answers)) if len(set(layer)) > 1]
        answers = [f"layers by die on some GPUs only: {mixed}"] if mixed else []
    if answers:
        logger.warning("Ergo expert copies: off, their memory stays unused: %s", answers)
        return None
    device = moes[0].expert_up.table.device
    tally = torch.zeros(4, dtype=torch.int32, device=device)
    kernels.prepare(device)
    for moe in moes:
        routed = moe.experts.routed_experts
        norm = with_room(routed.expert_output_norm_scale.data, copies)
        replace_parameter(routed, "expert_output_norm_scale", norm)
    weights = [[storage_bytes(w) for w in _weights(moe)] for moe in moes]
    _bring(weights, (None,) * len(weights[0]), copies, "Ergo")
    whys: list = [None] * RANKS
    found = [_check_readers(moe, copies, rank) for moe in moes]
    why = next(filter(None, found), None)
    dist.all_gather_object(whys, why, group=group.cpu_group)
    if any(whys):
        raise RuntimeError(f"Ergo expert copies: {whys}")
    for moe in moes:
        moe.expert_up.deal_out(copies, rank, tally)
        _experts(moe).deal_places = Places(copies, rank, tally)
    prepare(device, PLACES + copies, rank, copies)
    for moe in moes:
        if _experts(moe).route_sort is not None:
            _experts(moe).route_sort = prompt_sort(device, PLACES + copies, rank, copies, tally)
        _experts(moe).tables_rank, _experts(moe).ring = rank, (copies, tally)
        if moe.expert_up.near and picks.wanted():
            moe.expert_front = picks.Front(device, PLACES + copies, rank, tally)
    fronts = [moe for moe in moes if moe.expert_front is not None]
    dist.all_gather_object(whys, len(fronts), group=group.cpu_group)
    if len(set(whys)) > 1:
        raise RuntimeError(f"Ergo expert copies: layers with picks and tables in one launch: {whys}")
    found = [_check_front(moe) for moe in fronts]
    dist.all_gather_object(whys, next(filter(None, found), None), group=group.cpu_group)
    if any(whys):
        raise RuntimeError(f"Ergo expert copies: {whys}")
    if fronts:
        logger.info_once(
            "Ergo experts: top-8 and tables in one launch from 33 rows, up beside it, with copies."
        )
    return tally
