# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Order in which the CPU pool evicts the blocks of a conversation."""

import pytest

from tests.v1.simple_kv_offload.test_scheduler import (
    BLOCK_SIZE,
    _alloc_and_register,
    _cpu_hit_tokens,
    _make_hybrid_attention_mamba_scheduler,
    _same_prompt,
    _store,
    _store_and_finish,
    make_request,
    make_scheduler,
    make_scheduler_output,
)
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock, get_request_block_hasher
from vllm.v1.request import Request, RequestStatus
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler

pytestmark = pytest.mark.skip_global_cleanup
STATE_BLOCK = 4 * BLOCK_SIZE


def _run_turn(
    sched: SimpleCPUOffloadScheduler,
    tokens: list[int],
    resumed: int,
    hit: str = "local",
    status: RequestStatus = RequestStatus.FINISHED_LENGTH_CAPPED,
) -> tuple[KVCacheBlock, list[KVCacheBlock]]:
    """Run one turn that resumes after `resumed` blocks, and return the state
    and the attention blocks it stored on the CPU."""
    request = Request(
        request_id=f"turn-{hash(tuple(tokens))}",
        prompt_token_ids=[*tokens, 1],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(STATE_BLOCK, sha256),
    )
    total = len(tokens) // STATE_BLOCK
    cached = {"num_local_cached_tokens": 0, "num_external_cached_tokens": 0}
    cached[f"num_{hit}_cached_tokens"] = resumed * STATE_BLOCK
    request.prefill_stats.set(num_prompt_tokens=request.num_prompt_tokens, **cached)
    sched.update_state_after_alloc(
        request, KVCacheBlocks(blocks=([], [])), num_external_tokens=0
    )
    pool = sched.cpu_block_pool
    attention = pool.get_new_blocks(total - resumed)
    state = pool.get_new_blocks(1)
    for group_id, blocks, start in ((0, attention, resumed), (1, state, total - 1)):
        pool.cache_full_blocks(
            request=request,
            blocks=[pool.null_block] * start + blocks,
            num_cached_blocks=start,
            num_full_blocks=total,
            block_size=STATE_BLOCK,
            kv_cache_group_id=group_id,
        )
        pool.free_blocks(blocks)
    request.status = status
    sched.request_finished(request, block_ids=[])
    return state[0], attention


def _cached_lru(sched: SimpleCPUOffloadScheduler) -> list[KVCacheBlock]:
    blocks = sched.cpu_block_pool.free_block_queue.get_all_free_blocks()
    return [block for block in blocks if block.block_hash is not None]


@pytest.mark.parametrize("hit", ["local", "external"])
def test_state_goes_first_after_two_longer_turns(hit: str) -> None:
    sched = _make_hybrid_attention_mamba_scheduler(
        num_cpu_blocks=32, block_size=STATE_BLOCK
    ).scheduler
    talk = list(range(4 * STATE_BLOCK))
    other, _ = _run_turn(sched, list(range(10**6, 10**6 + STATE_BLOCK)), 0)
    states = [_run_turn(sched, talk[:STATE_BLOCK], 0)[0]]
    states.append(_run_turn(sched, talk[: 2 * STATE_BLOCK], 1, hit)[0])
    assert _cached_lru(sched).index(other) < _cached_lru(sched).index(states[0])

    states.append(_run_turn(sched, talk[: 3 * STATE_BLOCK], 2, hit)[0])
    lru = _cached_lru(sched)
    assert lru[0] is states[0]
    assert lru.index(other) < lru.index(states[1]) < lru.index(states[2])

    states.append(_run_turn(sched, talk, 3, hit)[0])
    lru = _cached_lru(sched)
    assert lru[:2] == states[:2]
    assert lru.index(other) < lru.index(states[2]) < lru.index(states[3])


def test_shared_fork_point_and_aborted_turn_keep_their_state() -> None:
    sched = _make_hybrid_attention_mamba_scheduler(
        num_cpu_blocks=64, block_size=STATE_BLOCK
    ).scheduler
    talk = list(range(5 * STATE_BLOCK))
    fork = talk[: 2 * STATE_BLOCK] + list(range(2 * 10**6, 2 * 10**6 + 2 * STATE_BLOCK))
    other, _ = _run_turn(sched, list(range(10**6, 10**6 + STATE_BLOCK)), 0)
    first, _ = _run_turn(sched, talk[:STATE_BLOCK], 0)
    shared, _ = _run_turn(sched, talk[: 2 * STATE_BLOCK], 1)
    _run_turn(sched, talk[: 3 * STATE_BLOCK], 2, status=RequestStatus.FINISHED_ABORTED)
    assert _cached_lru(sched).index(other) < _cached_lru(sched).index(first)

    third, _ = _run_turn(sched, talk[: 3 * STATE_BLOCK], 2)
    assert _cached_lru(sched)[0] is first
    _run_turn(sched, fork[: 3 * STATE_BLOCK], 2)
    _run_turn(sched, talk[: 4 * STATE_BLOCK], 3)
    _run_turn(sched, fork, 3)
    lru = _cached_lru(sched)
    assert lru[0] is first
    assert lru.index(other) < lru.index(shared) and lru.index(other) < lru.index(third)


def test_recomputed_prefix_stays_cached_while_the_request_runs() -> None:
    fix = make_scheduler(num_cpu_blocks=5, num_gpu_blocks=16)
    sched = fix.scheduler
    first, second, third = (make_request(num_blocks=2) for _ in range(3))
    _store_and_finish(fix, first, 2)
    _store_and_finish(fix, second, 2)

    # The first prompt is computed again. Its CPU copy exists, so it is not
    # stored again, but it must not stay the next one to be evicted.
    again = _same_prompt(first, "again")
    blocks = _alloc_and_register(fix, again, 2)
    sched.update_state_after_alloc(again, blocks, num_external_tokens=0)
    meta = sched.build_connector_meta(
        make_scheduler_output(
            {again.request_id: 2 * BLOCK_SIZE},
            new_reqs={again.request_id: blocks.get_block_ids()},
        )
    )
    assert not meta.store_cpu_blocks

    _store(fix, third, 2)
    hits = [_cpu_hit_tokens(sched, request) for request in (first, second, third)]
    assert hits == [2 * BLOCK_SIZE, 0, 2 * BLOCK_SIZE]
