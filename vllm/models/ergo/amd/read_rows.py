# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Last layer of a token-sharded prefill step on the rows that are read: the last token of each
finished prompt and the rows of decoding requests. All other rows get K and V only."""

import os
from dataclasses import dataclass, replace

import numpy as np
import torch

from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.utils.torch_utils import async_tensor_h2d

from .ops import global_attention_gfx1250 as global_attention
from .ops.boundary_gfx1250 import MAX_ROWS

logger = init_logger(__name__)


@dataclass
class ReadRows:
    """Rows of the batch whose final states are read, request by request."""

    count: int
    longest: int
    rows: torch.Tensor | None
    requests: torch.Tensor | None
    starts: torch.Tensor | None
    unread: torch.Tensor | None

    def context(self, layer_name: str) -> ForwardContext:
        context = get_forward_context()
        meta = context.attn_metadata[layer_name]
        assert self.rows is not None
        meta = replace(
            meta,
            num_actual_tokens=self.count,
            max_query_len=self.longest,
            query_start_loc=self.starts,
            seq_lens=meta.seq_lens[self.requests],
            block_table=meta.block_table[self.requests],
        )
        return replace(
            context,
            attn_metadata={layer_name: meta},
            slot_mapping={layer_name: self.rows.new_full((self.count,), -1)},
            is_padding=None,
        )


def find(batch, device: torch.device) -> ReadRows | None:
    """The read rows of an `InputBatch`, or None if the step gains nothing from them."""
    n = batch.num_reqs
    ends = batch.seq_lens_cpu_upper_bound[:n].numpy() >= batch.prefill_len_np[:n]
    logits = np.diff(batch.cu_num_logits_np[: n + 1])
    counts = np.where(ends, logits, 0)
    total = int(counts.sum())
    if total > MAX_ROWS or 2 * total > batch.num_tokens:
        return None
    if counts.max() > global_attention.MAX_QUERY_LEN:
        return None
    stops = batch.query_start_loc_np[1 : n + 1].astype(np.int64)

    def last(lengths: np.ndarray) -> torch.Tensor | None:
        if not (m := int(lengths.sum())):
            return None
        first = np.cumsum(lengths) - lengths
        rows = np.arange(m) + np.repeat(stops - lengths - first, lengths)
        return async_tensor_h2d(rows, device=device)

    rows, requests, starts = last(counts), None, None
    if rows is not None:
        with_rows = np.flatnonzero(counts)
        requests = async_tensor_h2d(with_rows, device=device)
        starts = np.concatenate([[0], np.cumsum(counts[with_rows])]).astype(np.int32)
        starts = async_tensor_h2d(starts, device=device)
    unread = last(np.where(ends, 0, logits))
    return ReadRows(total, int(counts.max()), rows, requests, starts, unread)


def refusal(vllm_config, model) -> str | None:
    """Why no step of this server may leave rows out, or None."""
    if os.environ.get("VLLM_ERGO_LAST_LAYER_READ_ROWS") == "0":
        return "switched off"
    if vllm_config.model_config.runner_type != "generate":
        return "pooling reads all rows"
    if vllm_config.aux_output_config.enabled:
        return "auxiliary outputs read all rows"
    if model.exchange is None:
        return "no prefill exchange"
    if model.layers[-1].attention.rotary_emb is not None:
        return "the last layer is a window layer"
    if not model.layers[-1].attention.fused_decode:
        return "no decode attention kernel"
    spec = vllm_config.speculative_config
    if spec is None:
        return None
    if spec.method not in ("dspark", "dflash") or not model.aux_hidden_state_layers:
        return f"a draft that may read all rows ({spec.method})"
    if spec.enable_adaptive_verification:
        return "adaptive verification: the host does not know the rows"
    return None


def model_state_cls(base: type) -> type:
    """`base`, handing the rows that are read to the model's forward."""

    class ErgoReadRowsModelState(base):
        _read_rows_on: bool | None = None

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._prompt_row_reqs: set[str] = set()

        def initialize_kv_cache(self, kv_cache_config, block_tables) -> None:
            super().initialize_kv_cache(kv_cache_config, block_tables)
            model = self.model.model
            if refusal(self.vllm_config, model) is None:
                last = model.layers[-1].attention
                width = last.wqkv.weight.shape[1]
                shape, rows = (self.max_num_tokens, width), 256
                x = torch.zeros(shape, dtype=self.dtype, device=self.device)
                while rows < 2 * self.max_num_tokens:
                    last.kv_product(x[:rows])
                    rows *= 2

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
                logger.info("Ergo last layer on the rows that are read: %s", why or "on")
                sizes = self.vllm_config.compilation_config
                sizes = sizes.prefill_cudagraph_capture_token_sizes
                self._graph_rows = max(sizes or [0])
            if (
                self._read_rows_on
                and input_batch.num_tokens > self._graph_rows
                and self._prompt_row_reqs.isdisjoint(input_batch.req_ids)
            ):
                inputs["read_rows"] = find(input_batch, self.device)
            return inputs

    return ErgoReadRowsModelState
