# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-step attention inputs written by two launches.

A decode-only step writes the KDA graph buffers (three groups, eleven launches
each) and the DSA rows (integer arithmetic, 28 launches) with many small
kernels. With `additional_config={"fused_step_inputs": true}` the builders only
register what they need; `FusedStepInputs.flush()` then writes every buffer
with one launch for KDA and one for DSA, before the forward reads them.
Steps outside the uniform decode-only case keep the separate launches.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d

logger = init_logger(__name__)

NULL_BLOCK_ID = 0
_ROWS = 64
_FILL = 1024


@triton.jit(
    do_not_specialize=["num_real", "num_spec", "batch", "num_tokens", "stride_g",
                       "stride_r"]
)  # fmt: skip
def _kda_inputs_kernel(
    dst_table,  # [groups, 6] addresses of the graph buffers
    aligned,  # [groups, rows, slots] state blocks, slot 0 is the running block
    query_start_loc,  # [num_real + 1 ..]
    idx_mapping,  # [num_real] batch row -> request row
    accepted_by_request,
    accepted_batch,  # [batch] the shared per-batch copies
    request_indices,
    num_real,
    num_spec,
    batch,
    num_tokens,
    stride_g: tl.int64,
    stride_r: tl.int64,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
    BLOCK: tl.constexpr,
    PAD: tl.constexpr,
):
    g = tl.program_id(0)
    off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    i32 = tl.pointer_type(tl.int32)
    dst = dst_table + g * 6
    states = tl.load(dst).to(i32)
    masks = tl.load(dst + 1).to(tl.pointer_type(tl.int8))
    tokens = tl.load(dst + 2).to(i32)
    starts = tl.load(dst + 3).to(i32)
    accepted = tl.load(dst + 4).to(i32)
    records = tl.load(dst + 5).to(i32)

    row = off < batch
    spec = off < num_spec
    state = tl.load(aligned + g * stride_g + off * stride_r, mask=spec, other=PAD)
    col = tl.arange(0, WIDTH_P2)
    tl.store(
        states + off[:, None] * WIDTH + col[None, :],
        tl.broadcast_to(state[:, None], (BLOCK, WIDTH_P2)),
        mask=row[:, None] & (col[None, :] < WIDTH),
    )
    tl.store(masks + off, spec.to(tl.int8), mask=row)
    tl.store(tokens + off, off, mask=off < num_tokens)
    # Padding rows repeat the token count of the last spec row.
    q = tl.load(query_start_loc + tl.minimum(off, num_spec), mask=off <= batch)
    tl.store(starts + off, q, mask=off <= batch)

    real = off < num_real
    req = tl.load(idx_mapping + off, mask=real, other=0)
    count = tl.load(accepted_by_request + req, mask=real, other=1)
    tl.store(accepted + off, tl.where(spec, count, 1), mask=row)
    tl.store(records + off, tl.where(spec, req, 0).to(tl.int32), mask=row)
    if g == 0:
        tl.store(accepted_batch + off, count, mask=row)
        tl.store(request_indices + off, req.to(tl.int32), mask=row)


@triton.jit(
    do_not_specialize=["num_tokens", "slot_capacity", "len_capacity", "req_extent",
                       "table_stride", "kernel_table_stride", "expanded_stride",
                       "dcp_rank", "block_stride"]
)  # fmt: skip
def _dsa_inputs_kernel(
    seq_lens,  # [requests]
    slot_mapping,  # [num_tokens] manager slots, PAD marks foreign tokens
    block_table,  # [requests, COLS // SUB_BLOCKS]
    block_offsets,  # [SUB_BLOCKS]
    kernel_table,  # [requests, COLS]
    expanded_table,  # [num_tokens, COLS]
    compressed_slots,  # [slot_capacity]
    decode_seq_lens,  # [len_capacity]
    global_seq_lens,  # [num_tokens], only with HAS_GLOBAL
    decode_lens,
    per_req_lens,
    req_id_per_token,  # only with HAS_REQ_ID
    num_tokens,
    slot_capacity,
    len_capacity,
    req_extent,
    table_stride: tl.int64,
    kernel_table_stride: tl.int64,
    expanded_stride: tl.int64,
    dcp_rank,
    block_stride,
    LEN: tl.constexpr,
    COLS: tl.constexpr,
    SUB_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DCP: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    LOCALIZE: tl.constexpr,
    HAS_GLOBAL: tl.constexpr,
    HAS_REQ_ID: tl.constexpr,
    PAD_ID: tl.constexpr,
    TABLE_BLOCK: tl.constexpr,
    FILL: tl.constexpr,
):
    token = tl.program_id(0)
    if token < num_tokens:
        req = token // LEN
        local = token % LEN
        pos = tl.load(seq_lens + req) - LEN + local  # this token's position
        length = pos + 1
        if HAS_GLOBAL:
            tl.store(global_seq_lens + token, length)
        length = tl.maximum(length, 0)
        if LOCALIZE:
            base = length // INTERLEAVE // DCP * INTERLEAVE
            rest = length - base * DCP - dcp_rank * INTERLEAVE
            length = base + tl.minimum(tl.maximum(rest, 0), INTERLEAVE)
        tl.store(decode_seq_lens + token, length)
        tl.store(decode_lens + token, 1)
        if HAS_REQ_ID:
            tl.store(req_id_per_token + token, req)
        if local == 0:
            tl.store(per_req_lens + req, LEN)

        # Row of the kernel-block table, and this token's copy of it.
        src = block_table + req * table_stride
        for i in range(0, COLS, TABLE_BLOCK):
            col = i + tl.arange(0, TABLE_BLOCK)
            inside = col < COLS
            block = tl.load(src + col // SUB_BLOCKS, mask=inside, other=0)
            block = block * block_stride + tl.load(
                block_offsets + col % SUB_BLOCKS, mask=inside, other=0
            )
            tl.store(expanded_table + token * expanded_stride + col, block, mask=inside)
            if local == 0:
                tl.store(
                    kernel_table + req * kernel_table_stride + col, block, mask=inside
                )

        slot = tl.load(slot_mapping + token)
        out = tl.full((), PAD_ID, tl.int64)
        if slot != PAD_ID:
            local_pos = pos // (INTERLEAVE * DCP) * INTERLEAVE + pos % INTERLEAVE
            idx = local_pos // BLOCK_SIZE
            block = tl.load(src + idx // SUB_BLOCKS) * block_stride + tl.load(
                block_offsets + idx % SUB_BLOCKS
            )
            out = block.to(tl.int64) * BLOCK_SIZE + local_pos % BLOCK_SIZE
        tl.store(compressed_slots + token, out)
    else:
        # Everything past this step's tokens is reset, as a graph may read it.
        tail = num_tokens + (token - num_tokens) * FILL + tl.arange(0, FILL)
        tl.store(
            compressed_slots + tail,
            tl.full((FILL,), PAD_ID, tl.int64),
            mask=tail < slot_capacity,
        )
        zero = tl.full((FILL,), 0, tl.int32)
        tl.store(decode_seq_lens + tail, zero, mask=tail < len_capacity)
        if HAS_REQ_ID:
            tl.store(req_id_per_token + tail, zero, mask=tail < req_extent)


@dataclass
class _DsaRows:
    group: Any  # AttentionGroup that owns the kernel block table
    builder: Any
    block_table: torch.Tensor
    kernel_table: torch.Tensor
    query_len: int
    num_tokens: int
    build: dict[str, torch.Tensor | None] | None = None
    req_id: torch.Tensor | None = None
    req_extent: int = 0


_CURRENT: "FusedStepInputs | None" = None


def current() -> "FusedStepInputs | None":
    return _CURRENT


class FusedStepInputs:
    """Registers one step's inputs; `step()` arms it, `flush()` launches."""

    def __init__(self) -> None:
        self._tables: dict[tuple[int, ...], torch.Tensor] = {}
        self._built: set[tuple[int, ...]] = set()
        self._reset()

    def _reset(self) -> None:
        self.kda: dict[str, Any] | None = None
        self._kda_builders: list[Any] = []  # in the order of the state groups
        self._kda_pending: list[Any] = []
        self._dsa: _DsaRows | None = None

    @contextmanager
    def step(self):
        global _CURRENT
        assert _CURRENT is None
        self._reset()
        _CURRENT = self
        try:
            yield self
            self.flush()
        finally:
            _CURRENT = None
            self._reset()

    # KDA groups

    def plan_kda(
        self,
        builders: list[Any],
        draft_tokens: torch.Tensor,
        query_start_loc_cpu: torch.Tensor,
        num_reqs: int,
        num_real: int,
        **sources: torch.Tensor,
    ) -> bool:
        """Whether the step is all spec rows plus empty padding, decided on the
        host for all groups at once. `sources` stay valid until `flush()`."""
        lens = query_start_loc_cpu[: num_reqs + 1].diff()
        num_spec = int((draft_tokens >= 0).sum())
        tokens = int(query_start_loc_cpu[num_reqs])
        if (
            not builders
            or not 1 <= num_spec <= num_real
            or not bool((draft_tokens[:num_spec] >= 0).all())
            or bool((lens[num_spec:] != 0).any())
            or len({b.num_spec for b in builders}) != 1
        ):
            return False
        for b in builders:
            if (
                not b.kda_external_records
                or not b._stage_spec_decode(0, 0, num_spec, tokens)
                or num_reqs > b.decode_cudagraph_max_bs
                or b._adaptive_verification
                or b.use_replayssm
            ):
                return False
        self._kda_builders, self._kda_pending = list(builders), list(builders)
        first = int(lens[0])
        self.kda = dict(
            sources,
            num_reqs=num_reqs,
            num_real=num_real,
            num_spec=num_spec,
            tokens=tokens,
            uniform=first
            if first > 0 and bool((lens[:num_spec] == first).all())
            else None,
        )
        return True

    def add_kda(self, builder: Any) -> dict[str, Any] | None:
        """The planned step if this builder's buffers are part of the launch."""
        if self.kda is None:
            return None
        self._kda_pending.remove(builder)
        return self.kda

    # DSA rows

    def defer_block_table(
        self, group: Any, m: Any, kernel_table: torch.Tensor, builder: Any
    ) -> bool:
        """Whether `builder` takes its decode rows from this step's DSA launch,
        which then also writes the group's kernel block table."""
        check = getattr(builder, "fused_decode_query_len", None)
        if check is None or self._dsa is not None:
            return False
        query_len = check(m, kernel_table)
        if query_len is None:
            return False
        self._dsa = _DsaRows(
            group,
            builder,
            m.block_table_tensor,
            kernel_table,
            query_len,
            m.num_actual_tokens,
        )
        return True

    def dsa_rows(self, builder: Any) -> _DsaRows | None:
        rows = self._dsa
        return rows if rows is not None and rows.builder is builder else None

    def defer_req_id(self, m: Any, out: torch.Tensor, prev_extent: int) -> bool:
        """The sparse-MLA token -> request map of the same decode rows."""
        rows = self._dsa
        if (
            rows is None
            or rows.build is None
            or rows.req_id is not None
            or rows.num_tokens != m.num_actual_tokens
            or m.num_reqs * rows.query_len != rows.num_tokens
        ):
            return False
        rows.req_id, rows.req_extent = out, prev_extent
        return True

    # launches

    def flush(self) -> None:
        if self.kda is not None:
            self._launch_kda()
        if self._dsa is not None:
            self._launch_dsa()

    def _launch_kda(self) -> None:
        k, builders = self.kda, self._kda_builders
        assert k is not None and builders and not self._kda_pending
        ptrs = tuple(
            t.data_ptr()
            for b in builders
            for t in (
                b.spec_state_indices_tensor,
                b.spec_sequence_masks,
                b.spec_token_indx,
                b.spec_query_start_loc,
                b.num_accepted_tokens,
                b.spec_record_rows,
            )
        )
        aligned = k["aligned"]
        table = self._tables.get(ptrs)
        if table is None:
            # Uploaded once: the buffers live as long as their builders.
            table = async_tensor_h2d(
                list(ptrs), device=aligned.device, dtype=torch.int64
            )
            self._tables[ptrs] = table
        width = builders[0].num_spec + 1
        blocks = triton.cdiv(max(k["num_reqs"] + 1, k["tokens"]), _ROWS)
        _kda_inputs_kernel[(len(builders), blocks)](
            table,
            aligned,
            k["query_start_loc"],
            k["idx_mapping"],
            k["accepted_by_request"],
            k["accepted_batch"],
            k["request_indices"],
            k["num_real"],
            k["num_spec"],
            k["num_reqs"],
            k["tokens"],
            aligned.stride(0),
            aligned.stride(1),
            WIDTH=width,
            WIDTH_P2=triton.next_power_of_2(width),
            BLOCK=_ROWS,
            PAD=NULL_BLOCK_ID,
            num_warps=2,
        )

    def _launch_dsa(self) -> None:
        r = self._dsa
        assert r is not None and r.build is not None
        b = r.builder
        slots, lens = b.slot_mapping_buffer, b.decode_seq_lens_buffer
        extent = max(slots.numel(), lens.numel(), r.req_extent)
        self._run_dsa(
            r,
            r.num_tokens + triton.cdiv(extent - r.num_tokens, _FILL),
            query_len=r.query_len,
            has_req_id=r.req_id is not None,
            num_tokens=r.num_tokens,
            slot_capacity=slots.numel(),
            len_capacity=lens.numel(),
            req_extent=r.req_extent,
        )
        key = (
            r.kernel_table.shape[1],
            r.group.kv_cache_spec.block_size // r.group.kernel_block_size,
            b.kv_cache_spec.block_size,
            b.cp_kv_cache_interleave_size,
            b.dcp_world_size,
            r.build["global"] is not None,
            b.decode_threshold,
        )
        if key in self._built:
            return
        # The first decode step comes with the kernel warm-up. It also builds the
        # kernels of all other steps, with launches that write nothing: a build
        # during serving would let the other ranks wait inside a persistent kernel.
        self._built.add(key)
        for query_len in range(1, b.decode_threshold + 1):
            for has_req_id in (False, True):
                self._run_dsa(r, 1, query_len=query_len, has_req_id=has_req_id)
        # The ranks build at different speed. All of them take this branch in the same
        # step, as the key is the same on every rank.
        if (tp := get_tp_group()).world_size > 1:
            tp.barrier()
        logger.info_once(
            "Built the fused step inputs for 1 to %d tokens per request.",
            b.decode_threshold,
        )

    @staticmethod
    def _run_dsa(
        r: _DsaRows,
        programs: int,
        *,
        query_len: int,
        has_req_id: bool,
        num_tokens: int = 0,
        slot_capacity: int = 0,
        len_capacity: int = 0,
        req_extent: int = 0,
    ) -> None:
        """One launch. With the default sizes no program writes anything."""
        b, t, group = r.builder, r.build, r.group
        assert t is not None
        slots, lens = b.slot_mapping_buffer, b.decode_seq_lens_buffer
        subs = group.kv_cache_spec.block_size // group.kernel_block_size
        cols = r.kernel_table.shape[1]
        _dsa_inputs_kernel[(programs,)](
            t["seq_lens"],
            t["slot_mapping"],
            r.block_table,
            group.kernel_block_offsets,
            r.kernel_table,
            b.expanded_block_table_buffer,
            slots,
            lens,
            b.global_decode_seq_lens_buffer,
            b.decode_lens_buffer,
            b.per_req_decode_lens_buffer,
            lens if r.req_id is None else r.req_id,
            num_tokens,
            slot_capacity,
            len_capacity,
            req_extent,
            r.block_table.stride(0),
            r.kernel_table.stride(0),
            b.expanded_block_table_buffer.stride(0),
            b.dcp_rank,
            group.kernel_block_stride or subs,
            LEN=query_len,
            COLS=cols,
            SUB_BLOCKS=subs,
            BLOCK_SIZE=b.kv_cache_spec.block_size,
            DCP=b.dcp_world_size,
            INTERLEAVE=b.cp_kv_cache_interleave_size,
            LOCALIZE=t["global"] is not None,
            HAS_GLOBAL=t["global"] is not None and query_len > 1,
            HAS_REQ_ID=has_req_id,
            PAD_ID=-1,
            TABLE_BLOCK=min(1024, triton.next_power_of_2(cols)),
            FILL=_FILL,
            num_warps=4,
        )
