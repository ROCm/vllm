# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keeps the block hashes of recent prompts, so that a prompt with a known prefix hashes only its
new blocks."""

import threading
from collections import OrderedDict
from collections.abc import Callable

import numpy as np

from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.request import Request

MIN_TOKENS = 4096


def remember_prompts(
    hasher: Callable[[Request], list[BlockHash]],
    block_size: int,
    lookahead: int,
    entries: int = 64,
) -> Callable[[Request], list[BlockHash]]:
    memo, lock = PromptHashMemo(block_size, lookahead, entries), threading.Lock()

    def request_block_hasher(request: Request) -> list[BlockHash]:
        if (
            request.block_hashes
            or request.num_tokens < MIN_TOKENS
            or request.mm_features
            or request.lora_request
            or request.cache_salt
            or request.prompt_embeds is not None
        ):
            return hasher(request)
        ids = np.frombuffer(request._all_token_ids, dtype=np.int32).copy()
        with lock:
            known = memo.prefix(ids) or []
        own, request.block_hashes = request.block_hashes, known
        try:
            hashes = known + hasher(request)
        finally:
            request.block_hashes = own
        with lock:
            memo.store(ids, hashes)
        return hashes

    return request_block_hasher


class PromptHashMemo:
    """The last `entries` prompts and their hashes: 4 bytes a token and one list."""

    def __init__(self, block_size: int, lookahead: int, entries: int = 64) -> None:
        self.block_size, self.lookahead = block_size, lookahead
        self.entries = entries
        self.seen: OrderedDict[int, tuple[np.ndarray, list[BlockHash]]] = OrderedDict()
        self.count = 0

    def prefix(self, ids: np.ndarray) -> list[BlockHash] | None:
        best, found = 0, None
        for key in reversed(self.seen):
            old, hashes = self.seen[key]
            n = min(len(old), len(ids))
            if n <= best or old[best] != ids[best]:
                continue
            differ = old[:n] != ids[:n]
            same = int(differ.argmax()) if differ.any() else n
            if same > best:
                best, found = same, (key, hashes)
            if same == len(old):
                break
        if found is None:
            return None
        self.seen.move_to_end(found[0])
        return found[1][: max(best - self.lookahead, 0) // self.block_size]

    def store(self, ids: np.ndarray, hashes: list[BlockHash]) -> None:
        self.count += 1
        self.seen[self.count] = (ids, hashes)
        if len(self.seen) > self.entries:
            self.seen.popitem(last=False)
