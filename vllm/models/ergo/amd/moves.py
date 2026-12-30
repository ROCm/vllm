# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Moves of routed experts between the four expert-parallel ranks while the server runs. Off by
default, not supported."""

import datetime
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist

from vllm.logger import init_logger

logger = init_logger(__name__)

RANKS = 4
EXPERTS = 256
PLACES = EXPERTS // RANKS

MIN_ROWS = 1024
ONE_ROW_IN = 8
ROUND_ROWS = 65536
MIN_GAIN = 0.01

SPARE = 4
VOTE_EVERY = 64
IDLE_EVERY = 256
STEP_ROWS = 128
PUSH_ROWS = 2048
TIMEOUT = datetime.timedelta(seconds=60)
PATIENCE = 60

IDLE, PUSH, SWITCH = "idle", "push", "switch"


def enabled() -> bool:
    return os.environ.get("VLLM_ERGO_MOVES", "0") != "0"


def best_swaps(load: torch.Tensor, rank_of: torch.Tensor) -> torch.Tensor:
    layers = torch.arange(load.shape[0], device=load.device)
    ranks = load.new_zeros(load.shape[0], RANKS).scatter_add_(1, rank_of, load)
    mean = ranks.mean(1, keepdim=True).clamp(min=1e-6)
    ranks, load = ranks / mean, load / mean
    now = ranks.gather(1, rank_of)
    diff = load[:, :, None] - load[:, None, :]
    after = torch.maximum(now[:, :, None] - diff, now[:, None, :] + diff)
    top = rank_of == ranks.argmax(1, keepdim=True)
    after.masked_fill_(~(top[:, :, None] & ~top[:, None, :]), torch.inf)
    best = after.flatten(1).argmin(1)
    a, b = best // load.shape[1], best % load.shape[1]
    diff = diff[layers, a, b]
    busiest = ranks.amax(1)
    ranks[layers, rank_of[layers, a]] -= diff
    ranks[layers, rank_of[layers, b]] += diff
    return torch.stack((busiest - ranks.amax(1), a, b, busiest), 1)


@dataclass(frozen=True)
class Move:
    layer: int
    expert: int
    source: int
    target: int
    spare: int


def batches(swaps, places: np.ndarray, spare: int) -> list[list[Move]]:
    out: list[list[Move]] = []
    used: list[list[int]] = []
    for layer, a, b in swaps:
        pa, pb = int(places[layer, a]), int(places[layer, b])
        ra, rb = pa // PLACES, pb // PLACES
        assert ra != rb
        for moves, n in zip(out, used):
            if n[ra] < spare and n[rb] < spare:
                break
        else:
            moves, n = [], [0] * RANKS
            out.append(moves)
            used.append(n)
        moves.append(Move(layer, a, pa, pb, n[rb]))
        moves.append(Move(layer, b, pb, pa, n[ra]))
        n[ra] += 1
        n[rb] += 1
    return out


def _words(address: int, nbytes: int, device: torch.device) -> torch.Tensor:

    class Memory:
        __cuda_array_interface__ = dict(
            shape=(nbytes // 8,), typestr="<i8", data=(address, False), version=3
        )

    words = torch.as_tensor(Memory(), device=device)
    assert words.data_ptr() == address, "a copy, not the memory itself"
    return words


def _by_place(weight: torch.Tensor) -> list[torch.Tensor]:
    one = weight[0]
    nbytes, dims = one.numel() * one.itemsize, sorted(zip(one.stride(), one.shape))
    dense = 1
    for stride, size in dims:
        assert size == 1 or stride == dense, "a place with gaps"
        dense *= size
    assert weight.shape[0] == PLACES and weight.stride(0) == dense and nbytes % 8 == 0
    first = weight.data_ptr()
    return [_words(first + i * nbytes, nbytes, weight.device) for i in range(PLACES)]


class Layer:
    """One layer on this rank."""

    keep_picks = False
    picks: torch.Tensor | None = None

    def __init__(self, weights, expert_map, table=None) -> None:
        assert expert_map.dtype == torch.int32 and expert_map.shape == (EXPERTS,)
        assert expert_map.is_contiguous()
        self.held = (weights, expert_map, table)
        self.places = list(zip(*(_by_place(w) for w in weights)))
        self.maps = [_words(expert_map.data_ptr(), 4 * EXPERTS, expert_map.device)]
        self.bias = None
        if table is not None:
            assert table.dtype == torch.int32 and table.shape == (EXPERTS, 2)
            assert table.is_contiguous()
            self.maps.append(_words(table.data_ptr(), 8 * EXPERTS, table.device))
            self.bias = table[:, 0].cpu().numpy()

    def rows(self, expert_map: np.ndarray) -> np.ndarray:
        parts = [expert_map]
        if self.bias is not None:
            parts.append(np.stack((self.bias, expert_map), 1).ravel())
        return np.concatenate(parts).astype(np.int32)


class ExpertMoves:
    """Built collectively, after loading and before any step."""

    def __init__(self, layers: list[Layer], mailboxes, rank: int, cpu_group) -> None:
        self.layers, self.rank = layers, rank
        ranks = sorted(dist.get_process_group_ranks(cpu_group))
        assert len(ranks) == RANKS
        self.group = dist.new_group(ranks, backend="gloo", timeout=TIMEOUT)
        self.first = ranks[0]
        self.device = layers[0].held[1].device
        maps: list = [None] * RANKS
        mine = torch.stack([x.held[1] for x in layers]).cpu().numpy()
        dist.all_gather_object(maps, mine, group=self.group)
        owners = np.stack(maps)
        assert ((owners >= 0).sum(0) == 1).all(), "every expert on one rank"
        self.places = owners.argmax(0) * PLACES + owners.max(0)

        sizes = [8 * w.numel() for w in layers[0].places[0]]
        assert all([8 * w.numel() for w in x.places[0]] == sizes for x in layers)
        size = sum(sizes)
        boxes = mailboxes(SPARE * size, cpu_group)
        self.spare = []
        for box in boxes:
            for start in range(box, box + SPARE * size, size):
                offsets = np.cumsum([0, *sizes[:-1]])
                parts = zip(offsets.tolist(), sizes)
                self.spare.append([_words(start + o, n, self.device) for o, n in parts])

        self.stream = torch.cuda.Stream(self.device)
        self.on, self.failed = True, False
        self.calls = self.tokens = 0
        self.since = 0
        self.phase, self.votes = IDLE, 0
        self.batches: list[list[Move]] = []
        self.moves: list[Move] = []
        self.unpushed: list[Move] = []
        self.pushed: torch.cuda.Event | None = None
        self.switched: torch.cuda.Event | None = None
        self.staged: tuple = ()
        self.rounds = self.swaps = 0

        self.rows = 0
        self.prompt = False
        self.prompts = self.counted = 0
        self.planned: torch.cuda.Event | None = None
        if rank == 0:
            for x in layers:
                x.keep_picks = True
            n = len(layers)
            self.counts = torch.zeros(n, EXPERTS + 1, device=self.device)
            first = torch.arange(n, device=self.device) * (EXPERTS + 1) + 1
            self.offsets = first.view(n, 1, 1)
            self.one = torch.ones((), device=self.device)
            self.plan = torch.empty(n, 4, pin_memory=True)
        logger.info(
            "Ergo expert moves: on, %d layers, %.0f MiB of spare places a GPU",
            len(layers),
            SPARE * size / 2**20,
        )

    def step(self, tokens: int) -> None:
        if not self.on:
            return
        self.calls += 1
        self.tokens += tokens
        if self.rank == 0:
            self._count()
            self.prompt = tokens >= MIN_ROWS
        for _ in range(min(len(self.unpushed), max(1, tokens // PUSH_ROWS))):
            self._push(self.unpushed.pop(0))
        self.since += max(1, tokens // STEP_ROWS)
        if self.since >= (IDLE_EVERY if self.phase == IDLE else VOTE_EVERY):
            self.since = 0
            self._vote()


    def _count(self) -> None:
        picks = [x.picks for x in self.layers]
        for x in self.layers:
            x.picks = None
        if not self.prompt:
            return
        self.prompts += 1
        if picks[-1] is None or picks[0] is None or picks[-1].shape != picks[0].shape:
            picks.pop()
        silent = [i for i, p in enumerate(picks) if p is None]
        self.counted += not silent
        if self.prompts & (self.prompts - 1) == 0:
            logger.info(
                "Ergo expert moves: %d of %d prompt steps counted; the last in %d of %d "
                "layers",
                self.counted,
                self.prompts,
                len(picks) - len(silent),
                len(self.layers),
            )
        if silent:
            return
        offsets = self.offsets[: len(picks)]
        ids = (torch.stack([p[::ONE_ROW_IN] for p in picks]) + offsets).view(-1)
        self.counts.view(-1).scatter_add_(0, ids, self.one.expand(ids.numel()))
        self.rows += picks[0].shape[0]
        if self.rows >= ROUND_ROWS and self.phase == IDLE and self.planned is None:
            self._plan()

    def _plan(self) -> None:
        ranks = torch.from_numpy(self.places // PLACES).pin_memory()
        ranks = ranks.to(self.device, non_blocking=True)
        self.plan.copy_(best_swaps(self.counts[:, 1:], ranks), non_blocking=True)
        self.planned = torch.cuda.Event()
        self.planned.record()
        self.counts *= 0.5
        self.rows = 0

    def next_swaps(self) -> list[tuple[int, int, int]]:
        if self.planned is None or not self.planned.query():
            return []
        self.planned = None
        plan = self.plan.numpy()
        order = np.argsort(-plan[:, 0], kind="stable")
        swaps = [
            (int(i), *plan[i, 1:3].astype(int).tolist())
            for i in order
            if plan[i, 0] > MIN_GAIN
        ]
        self.rounds += 1
        if self.rounds & (self.rounds - 1) == 0:
            logger.info(
                "Ergo expert moves: round %d, %d swaps so far; busiest rank at %.3f of "
                "the mean, %d swaps take %.3f off it",
                self.rounds,
                self.swaps,
                plan[:, 3].mean(),
                len(swaps),
                np.where(plan[:, 0] > MIN_GAIN, plan[:, 0], 0).mean(),
            )
        return swaps


    def _vote(self) -> None:
        plan = np.full((len(self.layers), 3), -1, dtype=np.int64)
        if self.phase == PUSH:
            ready = self._landed()
        elif self.phase == SWITCH:
            ready = self.switched.query()
        else:
            swaps = self.next_swaps() if self.rank == 0 else []
            plan[: len(swaps)] = np.array(swaps).reshape(-1, 3)
            ready = self.rank != 0 or bool(swaps)
        same = (self.calls, self.tokens)
        votes = torch.tensor(
            [not ready, self.failed, *same, *(-x for x in same)], dtype=torch.int64
        )
        dist.all_reduce(votes, op=dist.ReduceOp.MAX, group=self.group)
        waits, failed, *same = votes.tolist()
        self.votes += 1
        if failed or same[0] != -same[2] or same[1] != -same[3]:
            return self._stop("a push failed" if failed else "ranks count other steps")
        if waits:
            if self.phase != IDLE and self.votes > PATIENCE:
                self._stop(f"a {self.phase} has not ended after {PATIENCE} votes")
            return
        self.votes = 0
        if self.phase == PUSH:
            self._switch()
            return
        if self.phase == IDLE:
            swaps = torch.from_numpy(plan)
            dist.broadcast(swaps, src=self.first, group=self.group)
            swaps = [s for s in swaps.tolist() if s[0] >= 0]
            self.batches = batches(swaps, self.places, SPARE)
        self._next_batch()

    def _next_batch(self) -> None:
        self.staged, self.pushed, self.moves = (), None, []
        self.phase = IDLE
        if self.batches:
            self.phase, self.moves = PUSH, self.batches.pop(0)
        self.unpushed = [m for m in self.moves if m.source // PLACES == self.rank]

    def _push(self, m: Move) -> None:
        try:
            with torch.cuda.stream(self.stream):
                if self.switched is not None:
                    self.stream.wait_event(self.switched)
                spare = self.spare[m.target // PLACES * SPARE + m.spare]
                for to, of in zip(
                    spare, self.layers[m.layer].places[m.source % PLACES]
                ):
                    to.copy_(of, non_blocking=True)
                self.pushed = torch.cuda.Event()
                self.pushed.record()
        except RuntimeError as e:
            logger.error("Ergo expert moves: push of %s: %s", m, e)
            self.failed = True

    def _landed(self) -> bool:
        return not self.unpushed and (self.pushed is None or self.pushed.query())

    def _switch(self) -> None:
        to, of = [], []
        for m in self.moves:
            self.places[m.layer, m.expert] = m.target
            if m.target // PLACES == self.rank:
                to += self.layers[m.layer].places[m.target % PLACES]
                of += self.spare[self.rank * SPARE + m.spare]
        changed = sorted({m.layer for m in self.moves})
        places = self.places[changed]
        maps = np.where(places // PLACES == self.rank, places % PLACES, -1)
        rows = [self.layers[i].rows(x) for i, x in zip(changed, maps)]
        host = torch.from_numpy(np.stack(rows)).view(torch.int64).pin_memory()
        new = host.to(self.device, non_blocking=True)
        for i, row in zip(changed, new):
            to += self.layers[i].maps
            of += row.split([x.numel() for x in self.layers[i].maps])
        torch._foreach_copy_(to, of)
        self.switched = torch.cuda.Event()
        self.switched.record()
        self.staged = (host, new)
        self.swaps += len(self.moves) // 2
        self.phase = SWITCH

    def _stop(self, reason: str) -> None:
        self.on = False
        self.unpushed, self.batches = [], []
        for x in self.layers:
            x.keep_picks, x.picks = False, None
        logger.error(
            "Ergo expert moves: off from call %d on (%s), after %d swaps",
            self.calls,
            reason,
            self.swaps,
        )


def refusal(vllm_config, inner) -> str | None:
    """Why experts cannot move in this server; the same on every rank."""
    moes = [m.feed_forward for m in inner.layers if hasattr(m.feed_forward, "experts")]
    if inner.one_hop is None or inner.exchange is None:
        return "they need the prompt exchange"
    if vllm_config.model_config.enable_sleep_mode:
        return "sleep mode"
    if os.environ.get("HSA_ENABLE_SDMA") == "0":
        return "without copy engines a push takes the compute units"
    if any(m.akr_experts or m.akr_fused_ep for m in moes):
        return "amd_kernels' experts keep the first placement"
    if not all(m.joint_partials for m in moes):
        return "another expert backend"
    downs = [m.experts.routed_experts.w2_weight_triton for m in moes]
    if any(getattr(w, "near", False) for w in downs):
        return "weights by memory die: the order of their blocks depends on the place"
    maps = [m._expert_slot_map for m in moes]
    if any(x is None or x.shape != (EXPERTS,) for x in maps):
        return "another number of experts"
    return None


def prepare(vllm_config, inner, rank: int, cpu_group) -> ExpertMoves | None:
    whys: list = [None] * RANKS
    why = refusal(vllm_config, inner) if enabled() else "not asked for"
    dist.all_gather_object(whys, why, group=cpu_group)
    if any(whys):
        if enabled():
            logger.warning("Ergo expert moves: off, %s", whys)
        return None
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
        _kernel_weights,
    )

    layers = []
    for m in inner.layers:
        moe = m.feed_forward
        if not hasattr(moe, "experts"):
            continue
        routed, front = moe.experts.routed_experts, moe.expert_up
        config = routed.quant_method.moe_kernel.fused_experts.quant_config
        up = _kernel_weights(routed.w13_weight_triton, config.w1_precision)[:2]
        down = _kernel_weights(routed.w2_weight_triton, config.w2_precision)[:2]
        if front is not None:
            mine = (
                front.weight,
                front.weight_scale,
                front.down.values,
                front.down.scales,
            )
            assert [x.data_ptr() for x in mine] == [x.data_ptr() for x in (*up, *down)]
        weights = (*up, *down, routed.expert_output_norm_scale.data)
        table = None if front is None else front.table
        moe.moves = Layer(weights, moe._expert_slot_map, table)
        layers.append(moe.moves)
    return ExpertMoves(
        layers,
        lambda size, group: inner.one_hop._mailboxes(size, group).tolist(),
        rank,
        cpu_group,
    )
