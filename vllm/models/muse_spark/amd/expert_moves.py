# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Moves of routed experts between the four GPUs while the server runs. Off by default, not
supported."""

import datetime
import functools
import os
import time
import zlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.markov_gfx1250 import map_tensor

from .ops import expert_moves_gfx1250 as kernels
from .ops.near_weights_gfx1250 import DOWN, UP, block_order
from .read_rows import has_prompt

if TYPE_CHECKING:
    from .model import MuseSparkModel

logger = init_logger(__name__)

RANKS, EXPERTS = 4, 256
PLACES = EXPERTS // RANKS
BLOCK = kernels.BLOCK

MIN_ROWS = 1024
ONE_ROW_IN = 4
TURNS = 4
PLAN_ROWS = 16384
LONGEST = 8
CHANGED = 0.05
KEEP = 0.7
A_LAYER = 4
MIN_GAIN = 0.02
WORTH = 1.2 / 14 / LONGEST
A_BATCH = 24
SPARE = 16
TIMEOUT = datetime.timedelta(seconds=60)
TRIES = 2
PROMPTS_FIRST = 4


def enabled() -> bool:
    return os.environ.get("VLLM_MUSE_MOVES", "0") != "0"


def busiest(counts: np.ndarray, rank_of: np.ndarray) -> float:
    """The busiest rank's routes against the mean, over the layers that have any."""
    loads = np.stack([(counts * (rank_of == r)).sum(1) for r in range(RANKS)], 1)
    some = loads.sum(1) > 0
    return float((loads[some].max(1) / loads[some].mean(1)).mean()) if some.any() else 1.0


def best_exchanges(load: np.ndarray, rank_of: np.ndarray) -> list[tuple[float, int, int]]:
    if not load.any():
        return []
    load, rank_of = load / (load.sum() / RANKS), rank_of.copy()
    free, out = np.ones(len(load), bool), []
    for _ in range(A_LAYER):
        ranks = np.bincount(rank_of, load, RANKS)
        top = int(ranks.argmax())
        a, b = np.flatnonzero(free & (rank_of == top)), np.flatnonzero(free & (rank_of != top))
        if not len(a) or not len(b):
            break
        less = load[a][:, None] - load[b][None]
        others = np.array([max(np.delete(ranks, sorted({top, r}))) for r in range(RANKS)])
        after = np.maximum(ranks[top] - less, ranks[rank_of[b]] + less)
        after = np.maximum(after, others[rank_of[b]])
        i, j = np.unravel_index(int(after.argmin()), after.shape)
        gain = float(ranks[top] - after[i, j])
        if gain < MIN_GAIN:
            break
        x, y = int(a[i]), int(b[j])
        rank_of[x], rank_of[y] = rank_of[y], rank_of[x]
        free[[x, y]] = False
        out.append((gain, x, y))
    return out


class Planner:
    """Rank 0's: when to move, and what."""

    def __init__(self, layers: int) -> None:
        self.old = np.zeros((layers, EXPERTS))
        self.new = np.zeros((layers, EXPERTS))
        self.wait, self.calls = 1, 0
        self.left: float | None = None
        self.now = 1.0

    def add(self, counts: np.ndarray) -> None:
        self.new += counts

    def plan(self, rank_of: np.ndarray) -> list[tuple[int, int, int]]:
        if not self.new.any():
            return []
        self.calls += 1
        self.now = busiest(self.new, rank_of)
        if self.left is not None and self.now > self.left + CHANGED:
            self.wait = 1
            self.old[:] = 0
        if self.calls < self.wait:
            return []
        self.old = KEEP * self.old + self.new
        self.new[:] = 0
        found = [
            (gain, layer, a, b)
            for layer in range(len(self.old))
            for gain, a, b in best_exchanges(self.old[layer], rank_of[layer])
        ]
        self.calls, self.wait = 0, min(LONGEST, 2 * self.wait)
        self.left, gain = busiest(self.old, rank_of), sum(x[0] for x in found) / len(self.old)
        if not found or gain < WORTH * -(-len(found) // A_BATCH):
            return []
        self.left -= gain
        return [x[1:] for x in sorted(found, key=lambda x: -x[0])]

    @property
    def turns(self) -> int:
        return TURNS if self.wait == LONGEST else 1


class Layer:
    """An expert layer's weights on all ranks and its tables on this one."""

    def __init__(self, tensors, addresses, near, expert_map, tables) -> None:
        self.tensors, self.addresses, self.near = tensors, addresses, near
        self.expert_map, self.tables = expert_map, tables
        self.bytes = [t.numel() * t.element_size() // PLACES for t in tensors]
        assert all(n % BLOCK == 0 for n in self.bytes)
        self.size = sum(self.bytes)
        self.first = [table[:, 0].cpu().numpy() for table, _ in tables]

    def blocks(self, place: int) -> np.ndarray:
        rank, at = divmod(place, PLACES)
        kinds = (UP, DOWN) if self.near[rank] else ()
        return np.concatenate(
            [
                a[rank] + _offsets(n, kinds[i] if i < len(kinds) else None)[at]
                for i, (n, a) in enumerate(zip(self.bytes, self.addresses))
            ]
        )

    def rows(self, places: np.ndarray, rank: int) -> list[np.ndarray]:
        own = np.where(places // PLACES == rank, places % PLACES, -1)
        everybody = places % PLACES | places // PLACES << 8
        rows = [np.stack((b, everybody if ranks else own), 1) for b, (_, ranks) in zip(self.first, self.tables)]
        return [x.astype(np.int32) for x in (own, *rows)]


@functools.cache
def _offsets(nbytes: int, kind: int | None) -> np.ndarray:
    n = PLACES * nbytes // BLOCK
    order = np.arange(n) if kind is None else block_order(kind, torch.device("cpu"), PLACES).numpy()
    assert len(order) == n
    return order.reshape(PLACES, -1) * BLOCK


Exchange = tuple[int, int, int]


class ExpertMoves:
    """Built collectively, after loading and before any step."""

    def __init__(self, layers: list[Layer], rank: int, cpu_group: Any) -> None:
        self.layers, self.rank = layers, rank
        self.device = layers[0].expert_map.device
        ranks = sorted(dist.get_process_group_ranks(cpu_group))
        assert len(ranks) == RANKS
        self.group, self.first = dist.new_group(ranks, backend="gloo", timeout=TIMEOUT), ranks[0]
        maps: list = [None] * RANKS
        mine = torch.stack([x.expert_map for x in layers]).cpu().numpy()
        dist.all_gather_object(maps, mine, group=self.group)
        owners = np.stack(maps)
        assert ((owners >= 0).sum(0) == 1).all(), "every expert on one rank"
        self.places = owners.argmax(0) * PLACES + owners.max(0)
        kernels.prepare(self.device)
        self.unit = min(x.size for x in layers)
        self.spare = torch.empty(SPARE * self.unit, dtype=torch.uint8, device=self.device)
        self.sums = self._all_sums()
        self.on = True
        self.calls = self.rows = self.since = 0
        self.due = 0
        self.batches: list[list[Exchange]] = []
        self.lists: _Lists | None = None
        self.waited = 0
        self.moved = self.done = self.refetched = self.rewritten = 0
        self.times: list[float] = []
        self.planner = Planner(len(layers)) if rank == 0 else None
        if rank == 0:
            shape = (len(layers), EXPERTS)
            self.counts = torch.zeros(shape, dtype=torch.int32, device=self.device)
            self.seen = np.zeros(shape, np.int32)
            self.host = torch.zeros(shape, dtype=torch.int32, pin_memory=True)
            self.landed: torch.cuda.Event | None = None
            self.armed = 0
            self.kept = 0
            self.turn = 0
        self._rehearse()
        if self.on:
            logger.info(
                "Muse expert moves: on, %d layers, %.0f MiB of spare places a GPU",
                len(layers),
                self.spare.numel() / 2**20,
            )

    def _rehearse(self) -> None:
        todo = []
        for layer in range(len(self.layers)):
            for peer in range(1, RANKS):
                place = (self.rank + peer) % RANKS * PLACES + layer % PLACES
                expert = int(np.flatnonzero(self.places[layer] == place)[0])
                todo.append((layer, expert, place, self.rank * PLACES))
        good, at_once = True, SPARE * self.unit // max(x.size for x in self.layers)
        for i in range(0, len(todo), at_once):
            lists = self._lists(todo[i : i + at_once], self.places, list(range(len(self.layers))))
            self._fetch(lists)
            good &= self._arrived(lists)
        self._write(lists._replace(back=None))
        good &= self._written(lists._replace(live=None, sums=lists.sums[:0]))
        if not self._vote(good):
            self._stop("a GPU cannot read the others' weights")


    def before(self, rows: int, prompt: bool) -> None:
        self._or_end(self._before, rows, prompt)

    def behind(self) -> None:
        self._or_end(self._behind)

    def _or_end(self, call: Callable[..., None], *args: Any) -> None:
        try:
            call(*args)
        except BaseException:
            logger.exception("Muse expert moves: rank %d ends the server", self.rank)
            for handler in (*logger.handlers, *(logger.parent.handlers if logger.parent else ())):
                handler.flush()
            os._exit(1)

    def _before(self, rows: int, prompt: bool) -> None:
        self._behind()
        self.calls += 1
        if self.rank == 0:
            self.armed = 0
        if not self.on:
            return
        if self.lists is not None:
            self.waited += prompt
            if not prompt or self.waited > PROMPTS_FIRST:
                self.waited = 0
                self._batch()
        if rows >= MIN_ROWS and self.on:
            self.due = rows
            if self.rank == 0:
                self.armed, self.turn = rows, self.turn + 1

    def _behind(self) -> None:
        rows, self.due = self.due, 0
        if not rows or not self.on:
            return
        self.rows += rows
        self.since += rows
        if self.rank == 0:
            self._fetch_counts()
        if not self.batches and self.since >= PLAN_ROWS:
            self.since = 0
            self._plan_call()
        if self.batches and self.lists is None:
            self._prepare(self.batches[0])


    def picked(self, layer: int, picks: torch.Tensor) -> None:
        if not self.armed or picks.shape[0] != self.armed or (self.turn + layer) % self.planner.turns:
            return
        if picks.data_ptr() == self.kept and not torch.cuda.is_current_stream_capturing():
            kernels.count_picks(picks, self.counts[layer], ONE_ROW_IN, beside=True)

    def _fetch_counts(self) -> None:
        if self.landed is not None:
            if not self.landed.query():
                return
            now = self.host.numpy().copy()
            self.planner.add(now - self.seen)
            self.seen = now
        self.host.copy_(self.counts, non_blocking=True)
        self.landed = torch.cuda.Event()
        self.landed.record()


    def _plan_call(self) -> None:
        plan = torch.full((A_LAYER * len(self.layers), 3), -1, dtype=torch.int32)
        if self.rank == 0:
            found = self.next_plan()
            if found:
                plan[: len(found)] = torch.tensor(found, dtype=torch.int32)
        dist.broadcast(plan, src=self.first, group=self.group)
        exchanges = [tuple(x) for x in plan.tolist() if x[0] >= 0]
        self.batches = self.in_batches(exchanges)
        if self.rank == 0 and exchanges:
            self.done += 1
            if self.done & (self.done - 1) == 0:
                logger.info(
                    "Muse expert moves: plan %d, %d exchanges in %d batches; busiest rank at "
                    "%.3f of the mean, %.3f behind it; %d experts moved so far, a batch takes %.2f ms",
                    self.done,
                    len(exchanges),
                    len(self.batches),
                    self.planner.now,
                    self.planner.left or 0.0,
                    self.moved,
                    1e3 * float(np.median(self.times)) if self.times else 0.0,
                )

    def next_plan(self) -> list[Exchange]:
        return self.planner.plan(self.places // PLACES)

    def in_batches(self, exchanges: list[Exchange]) -> list[list[Exchange]]:
        out: list[tuple[list[Exchange], list[int]]] = []
        for layer, a, b in exchanges:
            need = -(-self.layers[layer].size // self.unit)
            ra, rb = (int(self.places[layer, e]) // PLACES for e in (a, b))
            assert ra != rb and need <= SPARE
            for batch, used in out:
                if max(used[ra], used[rb]) + need <= SPARE:
                    break
            else:
                batch, used = [], [0] * RANKS
                out.append((batch, used))
            batch.append((layer, a, b))
            used[ra] += need
            used[rb] += need
        return [batch for batch, _ in out]

    def _vote(self, good: bool) -> bool:
        state = zlib.crc32(repr(self.batches).encode(), zlib.crc32(self.places.tobytes()))
        same = [self.calls, self.rows, state]
        votes = torch.tensor([int(good), *same, *(-x for x in same)], dtype=torch.int64)
        dist.all_reduce(votes, op=dist.ReduceOp.MIN, group=self.group)
        good, *both = votes.tolist()
        if any(x != -y for x, y in zip(both[:3], both[3:])):
            raise RuntimeError(f"the ranks are not at the same step: {both}")
        return bool(good)

    def _prepare(self, batch: list[Exchange]) -> None:
        mine, places = [], self.places.copy()
        for layer, a, b in batch:
            pa, pb = int(places[layer, a]), int(places[layer, b])
            places[layer, a], places[layer, b] = pb, pa
            for expert, source, target in ((a, pa, pb), (b, pb, pa)):
                if target // PLACES == self.rank:
                    mine.append((layer, expert, source, target))
        changed = sorted({layer for layer, *_ in batch})
        self.lists = self._lists(mine, places, changed)

    def _batch(self) -> None:
        lists, self.lists = self.lists, None
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        self._vote(True)
        for _ in range(TRIES):
            self._fetch(lists)
            if self._vote(self._arrived(lists)):
                break
            self.refetched += 1
        else:
            self._stop("experts did not arrive as they were loaded")
            return
        self.places = lists.places
        for _ in range(TRIES):
            self._write(lists)
            if self._written(lists):
                break
            self.rewritten += 1
        else:
            raise RuntimeError(f"places of layers {lists.changed} do not hold what was written")
        self.moved += 2 * len(self.batches.pop(0))
        self.times = [*self.times[-63:], time.perf_counter() - start]

    def _lists(self, mine: list[tuple[int, int, int, int]], places: np.ndarray, changed: list[int]) -> "_Lists":
        fetch, back, spare, live, at = [], [], [], [], self.spare.data_ptr()
        for i, (layer, _, source, target) in enumerate(mine):
            x = self.layers[layer]
            source_at, target_at = x.blocks(source), x.blocks(target)
            n = len(source_at)
            box, word = at + np.arange(n) * BLOCK, np.arange(n) * (BLOCK // 8)
            at += -(-x.size // self.unit) * self.unit
            number = np.full(n, i)
            fetch.append(np.stack((source_at, box), 1))
            back.append(np.stack((box, target_at), 1))
            spare.append(np.stack((box, word, number), 1))
            live.append(np.stack((target_at, word, number), 1))
        assert at <= self.spare.data_ptr() + self.spare.numel()
        sums = np.array([self.sums[layer, expert] for layer, expert, *_ in mine], np.int64)
        held, rows = [], [np.empty(0, np.int32)]
        for i in changed:
            x = self.layers[i]
            held += [x.expert_map.view(-1), *(table.view(-1) for table, _ in x.tables)]
            rows += [row.ravel() for row in x.rows(places[i], self.rank)]
        tables = np.concatenate(rows)
        new = self._to_gpu(tables)
        return _Lists(*map(self._upload, (fetch, back, spare, live)), sums, places, changed, held, new, tables)

    def _upload(self, parts: list[np.ndarray]) -> torch.Tensor | None:
        if not parts:
            return None
        order = np.argsort(np.concatenate([np.arange(len(p)) for p in parts]), kind="stable")
        return self._to_gpu(np.concatenate(parts)[order].astype(np.int64))

    def _to_gpu(self, x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x).pin_memory().to(self.device, non_blocking=True)

    def _fetch(self, lists: "_Lists") -> None:
        if lists.fetch is not None:
            kernels.copy_blocks(lists.fetch)

    def _arrived(self, lists: "_Lists") -> bool:
        return bool((self._sums(lists.spare, lists).cpu().numpy() == lists.sums).all())

    def _write(self, lists: "_Lists") -> None:
        if lists.back is not None:
            kernels.copy_blocks(lists.back)
        if lists.held:
            torch._foreach_copy_(lists.held, list(lists.new.split([len(x) for x in lists.held])))

    def _written(self, lists: "_Lists") -> bool:
        found = torch.cat([self._sums(lists.live, lists).view(torch.int32), *lists.held]).cpu().numpy()
        return bool((found == np.concatenate((lists.sums.view(np.int32), lists.tables))).all())

    def _sums(self, blocks: torch.Tensor | None, lists: "_Lists") -> torch.Tensor:
        sums = torch.zeros(len(lists.sums), dtype=torch.int64, device=self.device)
        if blocks is not None:
            kernels.sum_blocks(blocks, sums)
        return sums

    def _all_sums(self) -> np.ndarray:
        out = torch.zeros(len(self.layers), EXPERTS, dtype=torch.int64, device=self.device)
        for i, x in enumerate(self.layers):
            own = np.flatnonzero(self.places[i] // PLACES == self.rank)
            blocks = np.stack([x.blocks(int(p)) for p in self.places[i, own]])
            word = np.broadcast_to(np.arange(blocks.shape[1]) * (BLOCK // 8), blocks.shape)
            number = np.broadcast_to(own[:, None], blocks.shape)
            table = np.stack((blocks, word, number), 2).reshape(-1, 3).astype(np.int64)
            kernels.sum_blocks(torch.from_numpy(table).to(self.device), out[i])
        torch.cuda.synchronize(self.device)
        sums: list = [None] * RANKS
        dist.all_gather_object(sums, out.cpu().numpy(), group=self.group)
        return np.sum(sums, 0)

    def wrong(self) -> int:
        torch.cuda.synchronize(self.device)
        bad = int((self._all_sums() != self.sums).sum())
        return bad + (not self._written(self._lists([], self.places, list(range(len(self.layers))))))

    def _stop(self, why: str) -> None:
        self.on, self.batches, self.lists = False, [], None
        logger.error(
            "Muse expert moves: off from call %d on (%s), after %d experts moved",
            self.calls,
            why,
            self.moved,
        )


class _Lists(NamedTuple):

    fetch: torch.Tensor | None
    back: torch.Tensor | None
    spare: torch.Tensor | None
    live: torch.Tensor | None
    sums: np.ndarray
    places: np.ndarray
    changed: list[int]
    held: list[torch.Tensor]
    new: torch.Tensor
    tables: np.ndarray


def _memory(weight: torch.Tensor) -> torch.Tensor:
    nbytes, stride = weight.numel() * weight.element_size(), weight.stride(0)
    if weight.shape[0] != PLACES or stride * PLACES != weight.numel():
        raise ValueError("experts of another form")
    flat = torch.empty(0, dtype=torch.uint8, device=weight.device)
    start = weight.storage_offset() * weight.element_size()
    return flat.set_(weight.untyped_storage(), start, (nbytes,))


def refusal(vllm_config: Any, model: "MuseSparkModel") -> str | None:
    """Why experts cannot move in this server; from the configuration, the same on every rank."""
    parallel, stages = vllm_config.parallel_config, model.stages
    if stages is None or not {"experts", "prompts"} <= stages.kernels.keys():
        return "they need this model's kernels for experts and prompts"
    if model.mono is not None:
        return "the monokernel keeps the first placement"
    if vllm_config.model_config.enable_sleep_mode:
        return "sleep mode"
    if parallel.enable_eplb or parallel.enable_elastic_ep:
        return "vLLM's own balancer or elastic expert parallelism"
    if vllm_config.aux_output_config.enable_return_routed_experts:
        return "routed experts are returned"
    if parallel.data_parallel_size > 1 or parallel.pipeline_parallel_size > 1:
        return "more than one group of four GPUs"
    if "expandable_segments:True" in os.environ.get("PYTORCH_ALLOC_CONF", "") + os.environ.get(
        "PYTORCH_CUDA_ALLOC_CONF", ""
    ) + os.environ.get("PYTORCH_HIP_ALLOC_CONF", ""):
        return "expandable segments are not supported"
    if any(x.feed_forward.moe_router.capture_fn is not None for x in model.layers):
        return "another component reads the router's choices"
    return None


def prepare(vllm_config: Any, model: "MuseSparkModel") -> ExpertMoves | None:
    """Collective: every rank builds, or none."""
    group = get_tp_group()
    why = "not asked for" if not enabled() else refusal(vllm_config, model)
    weights, near = [], []
    if why is None:
        for layer in model.layers:
            routed = layer.feed_forward.experts.routed_experts
            x = routed.quant_method.moe_kernel.fused_experts.whole_experts(routed)
            try:
                weights.append([_memory(t) for t in (x.w13, x.w2, x.scale13, x.scale2) if t is not None])
            except ValueError as e:
                why = str(e)
                break
            near.append(x.near)
    answers: list = [None] * RANKS
    dist.all_gather_object(answers, (why, near), group=group.cpu_group)
    if reasons := [w for w, _ in answers if w is not None]:
        if any(w != "not asked for" for w in reasons):
            logger.warning("Muse expert moves: off, %s", reasons)
        return None
    owned, layers = model.stages.kernels.get("owned_rows"), []
    for i, (layer, tensors) in enumerate(zip(model.layers, weights)):
        moe = layer.feed_forward
        routed = moe.experts.routed_experts
        tables = [] if getattr(moe, "_front_table", None) is None else [(moe._front_table, False)]
        if owned is not None and i in owned.tables:
            tables.append((owned.tables[i], True))
        addresses = [map_tensor(t, group.cpu_group, t.device).tolist() for t in tensors]
        layers.append(Layer(tensors, addresses, [n[i] for _, n in answers], routed._expert_map, tables))
        routed.experts_move = True
    moves = ExpertMoves(layers, group.rank_in_group, group.cpu_group)
    if group.rank_in_group == 0:
        moves.kept = model.stages.kernels["prompts"].exchange._kept.data_ptr()
        for i, layer in enumerate(model.layers):
            layer.feed_forward.moe_router.set_capture_fn(functools.partial(moves.picked, i))
    return moves


def _warm_up(req_ids: list[str]) -> bool:
    return all(x.startswith("_") and "warmup" in x for x in req_ids)


def model_state_cls(base: type) -> type:
    """`base`, moving experts in front of real steps."""

    class MuseMovesModelState(base):
        def __init__(self, vllm_config, model, encoder_cache, device) -> None:
            super().__init__(vllm_config, model, encoder_cache, device)
            self.moves = prepare(vllm_config, model.model)

        def preprocess_state(self, input_batch, *args) -> None:
            super().preprocess_state(input_batch, *args)
            if self.moves is not None and not _warm_up(input_batch.req_ids):
                self.moves.before(int(input_batch.num_tokens), has_prompt(input_batch))

        def postprocess_state(self, *args) -> None:
            super().postprocess_state(*args)
            if self.moves is not None:
                self.moves.behind()

    return MuseMovesModelState
