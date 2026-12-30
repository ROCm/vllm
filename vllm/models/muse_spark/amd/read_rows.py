# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Last layer of a prompt step on the rows that are read: the last token of each finished prompt
and the rows of decoding requests. All other rows get K and V only."""

import os
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import async_tensor_h2d

from .stages import DECODE_ROWS, MAX_ROWS

logger = init_logger(__name__)


class ReadRows(NamedTuple):
    rows: np.ndarray
    request: np.ndarray


def find(batch) -> ReadRows:
    """The read rows of an `InputBatch`."""
    n = batch.num_reqs
    ends = batch.seq_lens_cpu_upper_bound[:n].numpy() >= batch.prefill_len_np[:n]
    logits = np.diff(batch.cu_num_logits_np[: n + 1])
    counts = np.where(ends, logits, 0)
    stops = batch.query_start_loc_np[1 : n + 1].astype(np.int64)
    first = np.cumsum(counts) - counts
    rows = np.arange(int(counts.sum())) + np.repeat(stops - counts - first, counts)
    return ReadRows(rows, np.repeat(np.arange(n), counts))


def has_prompt(batch) -> bool:
    """Whether the step is one for `prompts`, not for the decode form."""
    starts = batch.query_start_loc_np[: batch.num_reqs + 1]
    return batch.num_tokens > MAX_ROWS or np.diff(starts).max() > DECODE_ROWS


class Share(NamedTuple):

    tokens: int
    own: torch.Tensor
    starts: torch.Tensor
    requests: torch.Tensor
    cut: torch.Tensor
    alone: torch.Tensor
    there: torch.Tensor
    rows: torch.Tensor

    def metadata(self, meta: Any) -> Any:
        lengths = meta.seq_lens[self.requests] - self.cut
        lengths = torch.where(self.alone > 0, self.alone, lengths)
        return replace(
            meta,
            num_actual_tokens=self.tokens,
            max_query_len=self.tokens,
            query_start_loc=self.starts,
            query_start_loc_cpu=None,
            seq_lens=lengths.to(meta.seq_lens.dtype),
            seq_lens_cpu=None,
            block_table=meta.block_table[self.requests],
        )


def share(read: ReadRows, tokens: int, rank: int, world: int, device: torch.device) -> Share | None:
    if tokens <= 64:
        return None
    owned = -(-tokens // world)
    owner = read.rows // owned
    counts = np.bincount(owner, minlength=world)
    n = int(counts.max())
    if 2 * n > owned:
        return None
    starts, requests, cut, alone, there = [0], [], [], [], []
    left = dict(zip(*np.unique(read.request, return_counts=True)))
    for o in range(world):
        of = read.request[owner == o]
        there += range(o * n, o * n + len(of))
        for request, count in zip(*np.unique(of, return_counts=True)):
            left[request] -= count
            requests.append(request)
            cut.append(left[request])
            alone.append(0)
            starts.append(starts[-1] + count)
        if (repeated := n - len(of)) > 0:
            requests.append(read.request[0])
            cut.append(0)
            alone.append(repeated)
            starts.append(starts[-1] + repeated)
    mine = read.rows[owner == rank] - rank * owned
    fill = mine[0] if len(mine) else 0
    own = np.concatenate([mine, np.full(n - len(mine), fill, np.int64)])
    on = lambda x, dtype: async_tensor_h2d(np.asarray(x, dtype), device=device)  # noqa: E731
    return Share(
        n * world,
        on(own, np.int64),
        on(starts, np.int32),
        on(requests, np.int64),
        on(cut, np.int32),
        on(alone, np.int32),
        on(there, np.int64),
        on(read.rows, np.int64),
    )


def refusal(vllm_config, model) -> str | None:
    """Why no step of this server may leave rows out, or None."""
    if os.environ.get("VLLM_MUSE_READ_ROWS") == "0":
        return "switched off"
    if model.stages is None or "prompts" not in model.stages.kernels:
        return "no prompt steps with the rows split"
    if "prompt_attention" not in model.stages.kernels:
        return "no attention kernel for such rows"
    if vllm_config.model_config.runner_type != "generate":
        return "pooling reads all rows"
    if vllm_config.aux_output_config.enabled:
        return "auxiliary outputs read all rows"
    last = model.layers[-1].self_attn
    if last.use_rope or last.attn.sliding_window is not None:
        return "the last layer is a window layer"
    spec = vllm_config.speculative_config
    if spec is None:
        return None
    taps = model.aux_hidden_state_layers
    if spec.method not in ("dspark", "dflash") or not taps or max(taps) >= len(model.layers):
        return f"a draft that may read all rows ({spec.method})"
    if spec.enable_adaptive_verification:
        return "adaptive verification: the host does not know the rows"
    return None


def model_state_cls(base: type) -> type:
    """`base`, handing the rows that are read to the model's forward."""

    class MuseReadRowsModelState(base):
        _read_rows_on: bool | None = None

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._prompt_row_reqs: set[str] = set()

        def add_request(self, req_index, new_req_data) -> None:
            super().add_request(req_index, new_req_data)
            params = new_req_data.sampling_params
            if params is not None and (
                params.prompt_logprobs is not None
                or params.prompt_logprob_token_ids is not None
            ):
                self._prompt_row_reqs.add(new_req_data.req_id)

        def remove_request(self, req_id: str) -> None:
            super().remove_request(req_id)
            self._prompt_row_reqs.discard(req_id)

        def prepare_inputs(self, input_batch, req_states) -> dict:
            inputs = super().prepare_inputs(input_batch, req_states)
            if self._read_rows_on is None:
                why = refusal(self.vllm_config, self.model.model)
                self._read_rows_on = why is None
                logger.info("Muse last layer on the rows that are read: %s", why or "on")
            if (
                self._read_rows_on
                and has_prompt(input_batch)
                and self._prompt_row_reqs.isdisjoint(input_batch.req_ids)
            ):
                inputs["read_rows"] = find(input_batch)
            return inputs

    return MuseReadRowsModelState
