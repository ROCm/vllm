# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stops the engine when a decode kernel has given up a wait.

The persistent kernels (KDA, latent MoE, DSA, DSpark draft) end every wait for another
workgroup or rank after some seconds and then set a fault word. The results of that launch
are wrong, but the launch ends normally. No kernel clears its word, so it can be read later.
The DCP exchange kernels (vup_exchange, and AITER's version of exchange) do the same. Their
own reader is the next eager call, which a server that replays full decode graphs may not make
for a long time.

Once per step one small launch collects all fault words of this GPU. They are copied to the
host with the step's output, and are read after the event that the output waits for anyway.
A fault on one rank also makes the tokens of the others wrong, and only the output rank
returns tokens. So every rank writes the last step it has checked into a page of shared host
memory, and the output rank returns the tokens of a step only after all ranks have checked it.

The draft kernels run after the copy of their step. Their faults are found in the next step,
the first one that uses the draft tokens, before its tokens are returned.

Warm-up and graph capture return no tokens, so nobody checks their steps. check_warmup() does
that once at their end.
"""

import mmap
import os
import queue
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from vllm.logger import init_logger

logger = init_logger(__name__)

SWITCH = "monokernel_fault_check"
MONOKERNEL_FLAGS = (
    "rocm_kda_decode_monokernel",
    "rocm_latent_moe_monokernel",
    "rocm_dsa_decode_monokernel",
    "rocm_dspark_draft_monokernel",
)

_AMD = "vllm.models.kimi_k3.amd."
_KDA = _AMD + "kda_mono.kda_persist_gfx1250"
_KDA_FLOW = _AMD + "kda_mono.kda_flow_gfx1250"
_MOE = _AMD + "ops.latent_moe_persist_gfx1250"
_SHORT_MOE = _AMD + "ops.kda_moe_a4w4_gfx1250"
_DSA = _AMD + "dsa_persist_gfx1250."
_VUP_EXCHANGE = _AMD + "hip_kernels.vup_exchange.vupx"
_EXCHANGE = _AMD + "hip_kernels.exchange.flydsl"
_DSA_PATHS = ("monokernel_v37", "k20.monokernel", "k47.monokernel", "v13.monokernel")

# Limit for the other ranks' checks. Longer than the longest wait inside a persistent
# kernel (5 s). The limit of vup_exchange is added to it and to EXIT_SECONDS if it is on.
RANK_WAIT_SECONDS = 60.0
# AITER's exchange kernels count trips of their waits, which are minutes.
FLYDSL_EXCHANGE_SECONDS = 600.0
# The same after warm-up, which can take much longer on one rank than on another.
WARMUP_WAIT_SECONDS = 600.0
# A rank with a fault ends itself after this time if the engine has not ended it before.
EXIT_SECONDS = 30.0
_TEXT_BYTES = 1024
_BLOCK = 128  # words per workgroup

_KDA_CODES = {
    1: "a barrier of all workgroups",
    2: "a partial sum of the output norm",
    3: "a value of another workgroup",
    4: "a part of its own workgroup",
}


class FaultWord(NamedTuple):
    kernel: str
    detail: str
    address: int
    # Keeps the memory alive, and holds the records of the workgroups if there are any.
    buffer: Any
    record_words: int = 0
    is_fault: bool = True


@triton.jit(do_not_specialize=["n_words"])
def _collect_words(address_ptr, out_ptr, n_words, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_words
    words = tl.load(address_ptr + idx, mask=mask, other=0).to(tl.pointer_type(tl.int32))
    tl.store(out_ptr + idx, tl.load(words, mask=mask, other=0), mask=mask)


def _word(kernel: str, detail: str, buffer: torch.Tensor, index: int = 0, **kw):
    address = buffer.data_ptr() + index * buffer.element_size()
    return FaultWord(kernel, detail, address, buffer, **kw)


def _find_words(draft_model: Any) -> Iterator[FaultWord]:
    """The fault words of all persistent kernels that have buffers in this process."""
    if (kda := sys.modules.get(_KDA)) is not None:
        for sc in kda._SCRATCH_CACHE.values():
            yield _word("KDA", "barrier kernel", sc["health"])
    if (flow := sys.modules.get(_KDA_FLOW)) is not None:
        for (_, rows), sc in flow._SCRATCH.items():
            yield _word("KDA", f"flow kernel, up to {rows} rows", sc["health"])
    for name in (_MOE, _SHORT_MOE):
        if (moe := sys.modules.get(name)) is None:
            continue
        if name == _SHORT_MOE:
            for sc in moe._K3_KDA_SCRATCH_CACHE.values():
                yield _word("KDA", "in the A4W4 MoE launch", sc["health"])
        for (_, mode), bufs in moe._DEVICE_BUFFERS.items():
            yield _word(
                "MoE", f"{mode} launch number", bufs["gen_state"], is_fault=False
            )
        for (_, mode), bufs in moe._DEVICE_BUFFERS.items():
            yield _word(
                "MoE",
                mode,
                bufs["health"],
                record_words=moe.HEALTH_RECORD_WORDS,
            )
        for ctx in moe._PEER_CTX_CACHE.values():
            if ctx.peer_buf is not None:
                # Set by another rank that waited in vain for a value of a rank.
                offset = ctx.play["_err"][0]
                yield _word(
                    "MoE", "reported by another rank", ctx.peer_buf.bytes, offset
                )
    for path in _DSA_PATHS:
        if (dsa := sys.modules.get(_DSA + path)) is None:
            continue
        word = sys.modules[dsa.__package__ + ".common"].CTRL_HEALTH
        for ws in dsa._WORKSPACES.values():
            for name, ctrl in vars(ws).items():
                if name.startswith("ctrls"):
                    for key, buf in ctrl.items():
                        yield _word("DSA", f"{path}, {name[5:]} {key}", buf, word)
                elif name.startswith("ctrl_"):
                    yield _word("DSA", f"{path}, {name[4:]}", ctrl, word)
    if (box := _vup_exchange()) is not None:
        if (op := getattr(box, "op", None)) is not None:
            yield _word("DCP exchange", "vup_exchange", op.error_word)
        else:
            yield FaultWord("DCP exchange", "vup_exchange", box.flag.value, box)
    if (op := _exchange()) is not None:
        yield _word("DCP exchange", "exchange", op.error_word)
    if (mono := _draft_mono(draft_model)) is not None:
        parts = {"attention": mono.persist, "head": mono.head, "Markov loop": mono.loop}
        for name, part in parts.items():
            if part is not None:
                yield _word("draft", name, part.health, record_words=8)


def _draft_mono(draft_model: Any) -> Any:
    return getattr(getattr(draft_model, "model", None), "mono", None)


def _vup_exchange() -> Any:
    """The inboxes of the HIP kernel vup_exchange, or None."""
    if _VUP_EXCHANGE not in sys.modules:
        return None
    from vllm.distributed.parallel_state import get_dcp_group

    return getattr(get_dcp_group(), "_k31_vupx", None)


def _exchange() -> Any:
    """AITER's exchange kernel, or None. The HIP one has no word that can be read."""
    if _EXCHANGE not in sys.modules:
        return None
    from vllm.distributed.parallel_state import get_dcp_group

    inbox = getattr(get_dcp_group(), "_k31_merge_inbox", None)
    return None if inbox is None else getattr(inbox.pool, "op", None)


def _uses_vup_exchange(parallel_config: Any) -> bool:
    if parallel_config.decode_context_parallel_size not in (4, 8):
        return False
    from vllm.models.kimi_k3.amd.hip_kernels import picked

    return "vup_exchange" in picked()


def _uses_hip_exchange(vllm_config: Any) -> bool:
    """Whether the DSA kernel may call the HIP kernel exchange. It counts its given up waits
    in a variable of its library that has no address outside, so it cannot be checked."""
    if (
        not vllm_config.kernel_config.rocm_dsa_decode_monokernel
        or vllm_config.parallel_config.decode_context_parallel_size == 1
    ):
        return False
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel, picked

    return "exchange" in picked() and not flydsl_kernel("exchange")


def _exchange_seconds(parallel_config: Any) -> float:
    """How long an exchange kernel waits for another rank, at most."""
    from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel, picked

    if parallel_config.decode_context_parallel_size == 1:
        return 0.0
    names = picked() & {"exchange", "vup_exchange"}
    if any(map(flydsl_kernel, names)):
        return FLYDSL_EXCHANGE_SECONDS
    if _uses_vup_exchange(parallel_config):
        return float(os.environ.get("VLLM_K31_EXCHANGE_LIMIT_S", "120"))
    return 0.0


def _growing(draft_model: Any) -> Iterator[Any]:
    """The caches that get another entry whenever a persistent kernel gets a new buffer."""
    for name, attr in ((_KDA, "_SCRATCH_CACHE"), (_KDA_FLOW, "_SCRATCH")):
        if (module := sys.modules.get(name)) is not None:
            yield getattr(module, attr)
    for name in (_MOE, _SHORT_MOE):
        if (moe := sys.modules.get(name)) is None:
            continue
        if name == _SHORT_MOE:
            yield moe._K3_KDA_SCRATCH_CACHE
        yield moe._DEVICE_BUFFERS
        yield moe._PEER_CTX_CACHE
    for path in _DSA_PATHS:
        if (dsa := sys.modules.get(_DSA + path)) is not None:
            yield dsa._WORKSPACES
            for ws in dsa._WORKSPACES.values():
                yield ws.ctrls_l1_dcp
                yield ws.ctrls_l1a_dcp
                yield ws.ctrls_l1b_dcp
                yield ws.ctrls_dcp_l2a
                yield ws.ctrls_dcp_l2b
    for box in (_vup_exchange(), _exchange()):
        if box is not None:
            yield (box,)
    if (mono := _draft_mono(draft_model)) is not None:
        yield [p for p in (mono.persist, mono.head, mono.loop) if p is not None]


class RankBoard:
    """A page of host memory shared by the ranks of one host. Each rank writes its own row:
    the last step it has checked, the step of its first fault, and the text of that fault.

    With a KV connector two threads of a rank publish, each one in the order of the steps."""

    def __init__(self, memory: mmap.mmap, rank: int, world: int) -> None:
        self.rank, self.world = rank, world
        self._lock = threading.Lock()
        self._words = np.frombuffer(memory, np.int64, world * 8).reshape(world, 8)
        self._text = np.frombuffer(memory, np.uint8, offset=world * 64)
        self._text = self._text[: world * _TEXT_BYTES].reshape(world, _TEXT_BYTES)

    @staticmethod
    def connect(tp: Any) -> "RankBoard | None":
        """Collective over the TP group. None if the ranks are not on one host."""
        size = tp.world_size * (64 + _TEXT_BYTES)
        path, memory = None, None
        if tp.rank_in_group == 0:
            fd, path = tempfile.mkstemp(
                prefix="vllm_monokernel_faults_", dir="/dev/shm"
            )
            os.ftruncate(fd, size)
            memory = mmap.mmap(fd, size)
            os.close(fd)
        path = tp.broadcast_object(path, src=0)
        if memory is None and os.path.exists(path):
            fd = os.open(path, os.O_RDWR)
            memory = mmap.mmap(fd, size)
            os.close(fd)
        found = torch.tensor([int(memory is not None)], dtype=torch.int32)
        torch.distributed.all_reduce(
            found, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group
        )
        if tp.rank_in_group == 0:
            os.unlink(path)
        if not found.item():
            return None
        assert memory is not None
        return RankBoard(memory, tp.rank_in_group, tp.world_size)

    def publish(self, step: int, fault: str | None) -> None:
        with self._lock:
            checked, first = self._words[self.rank, :2].tolist()
            if fault is None:
                self._words[self.rank, 0] = max(checked, step)
                return
            # A step with a fault does not count as checked: it says nothing about the steps
            # before it that the other thread has not checked yet.
            if not first:
                text = fault.encode()[: _TEXT_BYTES - 1]
                self._text[self.rank, : len(text)] = np.frombuffer(text, np.uint8)
            if not first or step < first:
                self._words[self.rank, 1] = step

    def wait(self, step: int, limit: float = RANK_WAIT_SECONDS) -> list[str]:
        """Wait until all ranks have checked `step` or one has a fault up to it. Returns
        the faults of all ranks."""
        start = time.monotonic()
        while True:
            # A fault that is published after this read belongs to a later step.
            late = self._words[:, 0] < step
            first = self._words[:, 1].copy()
            faulty = (first > 0) & (first <= step)
            if faulty.any() or not late.any():
                break
            waited = time.monotonic() - start
            if waited > limit:
                ranks = np.flatnonzero(late).tolist()
                return [f"ranks {ranks} have not checked step {step} in time"]
            # Mostly some us: a real sleep takes about 70 us.
            time.sleep(0 if waited < 1e-3 else 20e-6)
        return [
            f"rank {r}: "
            + bytes(self._text[r]).split(b"\0")[0].decode(errors="replace")
            for r in np.flatnonzero(faulty).tolist()
        ]


class StepFaults:
    """The fault words of one step on their way to the host."""

    def __init__(self, owner: "MonoKernelFaults", step: int) -> None:
        self.owner, self.step = owner, step
        self.words, self.gpu = owner.words, owner.collect()
        self.host: np.ndarray | None = None
        self.event: torch.Event | None = None

    def copy(self, copy_stream: torch.Stream) -> None:
        """Queue the copy. Runs inside the copy stream, before the output's event."""
        if self.gpu is not None:
            self.host = self.gpu.to("cpu", non_blocking=True, copy=True).numpy()
        if not self.owner.is_output_rank:
            # The executor drops the output of this rank, so nobody would read the words.
            self.event = torch.Event(blocking=True)
            self.event.record(copy_stream)
            self.owner.queue.put(self)

    def fault(self) -> str | None:
        if self.host is None or not any(
            value and word.is_fault for word, value in zip(self.words, self.host)
        ):
            return None
        return self.owner.describe(self.words, self.host.tolist())

    def check(self, limit: float | None = None) -> None:
        """After the output's event and before its tokens are used. On the output rank, and
        with a KV connector on every rank."""
        if limit is None:
            limit = RANK_WAIT_SECONDS + self.owner.exchange_seconds
        fault = self.fault()
        if self.owner.board is None:
            faults = [] if fault is None else [f"rank {self.owner.rank}: {fault}"]
        else:
            self.owner.board.publish(self.step, fault)
            faults = self.owner.board.wait(self.step, limit)
        if faults:
            if fault is not None:
                self.owner.log_records(self.words, self.host)
            raise RuntimeError(
                f"A decode kernel gave up a wait (output {self.step}). The "
                "tokens are dropped and the engine stops. " + "; ".join(faults)
            )


class MonoKernelFaults:
    def __init__(
        self,
        device: torch.device,
        rank: int,
        board: RankBoard | None,
        get_draft_model: Callable[[], Any],
        num_layers: int,
        exchange_seconds: float = 0.0,
    ) -> None:
        self.device, self.rank, self.board = device, rank, board
        self.exchange_seconds = exchange_seconds
        # Set when all ranks have ended their warm-up without a fault.
        self.warm = threading.Event()
        self.is_output_rank = rank == 0
        self.get_draft_model, self.num_layers = get_draft_model, num_layers
        self.steps = 0
        self.words: list[FaultWord] = []
        self._size = 0
        self._addresses: torch.Tensor | None = None
        self.queue: queue.SimpleQueue[StepFaults] = queue.SimpleQueue()
        if not self.is_output_rank:
            threading.Thread(
                target=self._check_steps, daemon=True, name="MonoKernelFaults"
            ).start()

    @staticmethod
    def create(
        vllm_config: Any, device: torch.device, get_draft_model: Callable[[], Any]
    ) -> "MonoKernelFaults | None":
        """Collective over the TP group. None without additional_config
        {"monokernel_fault_check": true}, or if no kernel is on that can give up a wait."""
        kernel_config = vllm_config.kernel_config
        additional = vllm_config.additional_config
        if not (isinstance(additional, dict) and additional.get(SWITCH, False)):
            return None
        vup_exchange = _uses_vup_exchange(vllm_config.parallel_config)
        if not vup_exchange and not any(
            getattr(kernel_config, flag) for flag in MONOKERNEL_FLAGS
        ):
            return None
        if _uses_hip_exchange(vllm_config):
            raise ValueError(
                "The HIP kernel exchange can give up a wait without a word that the fault "
                "check can read. Use its FlyDSL version (VLLM_K31_FLYDSL_KERNELS), take it "
                "out of VLLM_K31_HIP_KERNELS, or switch the check "
                f'off with additional_config {{"{SWITCH}": false}}.'
            )
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        parallel = vllm_config.parallel_config
        board = RankBoard.connect(tp) if tp.world_size > 1 else None
        if (
            (tp.world_size > 1 and board is None)
            or parallel.pipeline_parallel_size > 1
            or parallel.prefill_context_parallel_size > 1
        ):
            logger.warning(
                "The fault check of the decode kernels does not cover all ranks: "
                "it needs one TP group on one host."
            )
        logger.info_once("Fault check of the decode kernels is on.")
        num_layers = vllm_config.model_config.get_total_num_hidden_layers()
        exchange_seconds = _exchange_seconds(parallel)
        faults = MonoKernelFaults(
            device,
            tp.rank_in_group,
            board,
            get_draft_model,
            num_layers,
            exchange_seconds,
        )
        faults._build_kernel()
        return faults

    def begin_step(self) -> StepFaults:
        """Once per output on every rank, on the main stream after the step's kernels."""
        draft_model = self.get_draft_model()
        size = sum(map(len, _growing(draft_model)))
        if size != self._size:
            self.words, self._size = list(_find_words(draft_model)), size
            self._addresses = torch.tensor(
                [w.address for w in self.words], dtype=torch.int64, device=self.device
            )
        self.steps += 1
        return StepFaults(self, self.steps)

    def check_warmup(self) -> None:
        """Once on every rank after warm-up and graph capture. Raises if a word is set: it
        stays set, so the first request would stop the engine."""
        step = self.begin_step()
        if step.gpu is not None:
            step.host = step.gpu.cpu().numpy()
        step.check(WARMUP_WAIT_SECONDS)
        self.warm.set()
        logger.info(
            "Fault check after warm-up, rank %d: %d words of %s, no fault up to output %d.",
            self.rank,
            sum(word.is_fault for word in self.words),
            ", ".join(sorted({word.kernel for word in self.words})) or "no kernel",
            step.step,
        )

    def collect(self) -> torch.Tensor | None:
        n = len(self.words)
        if not n:
            return None
        out = torch.empty(n, dtype=torch.int32, device=self.device)
        # The number of words may grow without another build.
        grid = (triton.cdiv(n, _BLOCK),)
        _collect_words[grid](self._addresses, out, n, BLOCK=_BLOCK)
        return out

    def _build_kernel(self) -> None:
        """Build the kernel at server start: a build during serving would let the other
        ranks wait inside a persistent kernel."""
        word = torch.zeros(1, dtype=torch.int32, device=self.device)
        address = torch.tensor([word.data_ptr()], dtype=torch.int64, device=self.device)
        _collect_words[(1,)](address, torch.empty_like(word), 1, BLOCK=_BLOCK)

    def describe(self, words: list[FaultWord], values: list[int]) -> str:
        parts = []
        for word, value in zip(words, values):
            if word.is_fault and value:
                text = f"{word.kernel} ({word.detail}) word {value}"
                if word.kernel == "KDA":
                    text += f", waited for {_KDA_CODES.get(value, 'unknown')}"
                parts.append(text)
        launches = [f"{w.detail} {v}" for w, v in zip(words, values) if not w.is_fault]
        if launches:
            parts.append("next MoE " + ", ".join(launches))
        return "; ".join(parts)

    def log_records(self, words: list[FaultWord], values: np.ndarray) -> None:
        """Log the workgroups' records of a fault. Only used while the engine stops."""
        logger.error(
            "Decode kernel fault on rank %d: %s",
            self.rank,
            self.describe(words, values.tolist()),
        )
        next_launch = {
            w.detail.split()[0]: int(v) for w, v in zip(words, values) if not w.is_fault
        }
        with torch.cuda.stream(torch.cuda.Stream(self.device)):
            for word, value in zip(words, values):
                if not (value and word.is_fault and word.record_words):
                    continue
                records = word.buffer.view(-1, word.record_words)[1:].cpu()
                records = records[records[:, 0] != 0]
                for record in records[:4].tolist():
                    logger.error(
                        "Rank %d, %s (%s), %d records: %s",
                        self.rank,
                        word.kernel,
                        word.detail,
                        len(records),
                        self._record_text(word, record, next_launch.get(word.detail)),
                    )

    def _record_text(
        self, word: FaultWord, record: list[int], next_launch: int | None
    ) -> str:
        if word.kernel == "draft":
            return f"stage {record[1]}, lane {record[2]}, {record[3]} looks"
        _, region, index, tag, seen, block, clock, _ = record
        text = (
            f"region {region}, index {index}, wanted tag {tag}, saw {seen}, "
            f"workgroup {block}, clock {clock}"
        )
        # Waits for a value of the own GPU use the launch number as their tag.
        back = 0 if next_launch is None else next_launch - tag
        if 1 <= back <= self.num_layers:
            text += (
                f", launch {back} from the end of the step: layer "
                f"{self.num_layers - back} if all last layers use this kernel"
            )
        return text

    def _check_steps(self) -> None:
        """Thread of the ranks whose output the executor drops."""
        while True:
            step = self.queue.get()
            fault = None
            try:
                assert step.event is not None
                step.event.synchronize()
                fault = step.fault()
            except Exception as err:
                logger.exception("The fault check of rank %d failed.", self.rank)
                fault = f"the fault check failed: {err}"
            if self.board is not None:
                self.board.publish(step.step, fault)
            if fault is None:
                continue
            # The output rank stops the engine, which ends all ranks together. A rank
            # that left alone would take away memory that the others still use.
            threading.Thread(target=self._exit_later, daemon=True).start()
            if step.host is not None:
                self.log_records(step.words, step.host)
            return

    def _exit_later(self) -> None:
        """End this rank if the engine does not. Not for a fault during warm-up: nobody looks
        at it before check_warmup(), which then raises on all ranks and `warm` stays unset."""
        self.warm.wait()
        if self.board is not None:
            time.sleep(EXIT_SECONDS + self.exchange_seconds)
        os._exit(1)
