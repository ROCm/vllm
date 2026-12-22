# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gluon/Triton hardware-TDM monokernels for Kimi-K3.1 DSpark draft on gfx1250."""

from __future__ import annotations

import functools
import math

import torch
import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
    _cluster_issue_stage,
    _cluster_load_a,
    _cluster_load_b,
    _cluster_read_stages,
    _cluster_two_stage_step,
    create_cluster_layouts,
    create_shared_layouts,
    create_wmma_layouts,
)
from triton.experimental import gluon

HIDDEN = 7168
INTER = 3584
HEAD_DIM = 64
Q_HEADS = 24
KV_HEADS = 4
Q_SIZE = Q_HEADS * HEAD_DIM
KV_SIZE = KV_HEADS * HEAD_DIM
QKV_ROWS = Q_SIZE + 2 * KV_SIZE
NUM_LAYERS = 5
CTX_ROWS = NUM_LAYERS * 2 * KV_SIZE
MARKOV_RANK = 512


# ---------------------------------------------------------------------------
# 1. Fused Gluon TDM Markov step (embed + bias GEMM + base add + cache + Gumbel argmax)
# ---------------------------------------------------------------------------


@triton.jit
def _markov_init_emb_kernel(
    w1_ptr,
    input_ids_ptr,
    anchor_idx_ptr,
    emb_ptr,
    w1_stride,
    emb_stride,
    num_reqs,
    vocab,
    RANK: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= num_reqs:
        return
    anchor = tl.load(anchor_idx_ptr + r)
    tok = tl.load(input_ids_ptr + anchor).to(tl.int64)
    tok = tl.minimum(tl.maximum(tok, 0), vocab - 1)
    offs = tl.arange(0, RANK)
    val = tl.load(w1_ptr + tok * w1_stride + offs)
    tl.store(emb_ptr + r * emb_stride + offs, val)


@gluon.jit
def _gl_murmur3_rotl32(val, shift: gl.constexpr):
    return (val << shift) | (val >> (32 - shift))


@gluon.jit
def _gl_murmur3_mix(h, key):
    key = key * 0xCC9E2D51
    key = _gl_murmur3_rotl32(key, 15)
    key = key * 0x1B873593
    h = h ^ key
    h = _gl_murmur3_rotl32(h, 13)
    return h * 5 + 0xE6546B64


@gluon.jit
def _gl_gumbel_noise32(seed, pos, token_u32):
    """Exact fp32 Gumbel noise matching vllm.v1.worker.gpu.sample.gumbel."""
    seed64 = seed.to(gl.int64)
    pos64 = pos.to(gl.int64)
    h = gl.full(token_u32.shape, 0, dtype=gl.uint32, layout=token_u32.type.layout)
    h = _gl_murmur3_mix(h, (seed64 & 0xFFFFFFFF).to(gl.uint32))
    h = _gl_murmur3_mix(h, ((seed64 >> 32) & 0xFFFFFFFF).to(gl.uint32))
    h = _gl_murmur3_mix(h, (pos64 & 0xFFFFFFFF).to(gl.uint32))
    h = _gl_murmur3_mix(h, token_u32)
    h = h ^ 16
    h = h ^ (h >> 16)
    h = h * 0x85EBCA6B
    h = h ^ (h >> 13)
    h = h * 0xC2B2AE35
    h = h ^ (h >> 16)
    hi16 = (h >> 16).to(gl.int32)
    lo16 = (h & 0xFFFF).to(gl.int32)
    u = (
        hi16.to(gl.float32) * 1.52587890625e-05
        + (lo16.to(gl.float32) + 0.5) * 2.3283064365386963e-10
    )
    p = 1.0 / 8.0
    p = 1.0 / 7.0 + u * p
    p = 1.0 / 6.0 + u * p
    p = 1.0 / 5.0 + u * p
    p = 1.0 / 4.0 + u * p
    p = 1.0 / 3.0 + u * p
    p = 1.0 / 2.0 + u * p
    p = 1.0 + u * p
    series = -u * p
    direct = gl.log(gl.maximum(1.0 - u, 5.960464477539063e-08))
    l1p = gl.where(u < 0.25, series, direct)
    return -gl.log(-l1p)


@functools.cache
def _markov_layouts(
    BLOCK_M: int, BLOCK_N: int, BLOCK_K: int, num_warps: int, CHUNK_M: int
):
    # Split all warps along N since BLOCK_M == 16 (one WMMA row tile)
    warp_bases = tuple((0, 1 << i) for i in range(int(math.log2(num_warps))))
    wmma_layout, operand_a, operand_b = create_wmma_layouts(
        num_warps, warp_bases=warp_bases
    )
    shared_a, shared_b = create_shared_layouts(BLOCK_M, BLOCK_N, BLOCK_K, "TN", 16, 16)
    c_smem = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    # CHUNK_M == 1: all warps share 1 row; CHUNK_M == num_warps: 1 row/warp (0 barriers)
    if CHUNK_M == 1:
        elems_per_thread = max(1, BLOCK_N // (32 * num_warps))
        chunk_layout = gl.BlockedLayout(
            [1, elems_per_thread], [1, 32], [1, num_warps], [1, 0]
        )
    else:
        elems_per_thread = max(1, BLOCK_N // 32)
        chunk_layout = gl.BlockedLayout(
            [1, elems_per_thread], [1, 32], [CHUNK_M, num_warps // CHUNK_M], [1, 0]
        )
    rank_elems = max(1, MARKOV_RANK // (32 * num_warps))
    rank_layout = gl.BlockedLayout([rank_elems], [32], [num_warps], [0])
    return (
        shared_a,
        shared_b,
        wmma_layout,
        operand_a,
        operand_b,
        c_smem,
        chunk_layout,
        rank_layout,
    )


@gluon.jit
def _markov_tdm_kernel(
    a_ptr,  # [num_reqs, 512] bf16 current Markov embedding
    b_ptr,  # [512, vocab] bf16 view of markov_w2.T (stride_bk=1, stride_bn=512)
    base_ptr,  # [num_reqs, vocab] bf16 base_logits for this step
    cache_ptr,  # [max_reqs, n_spec, vocab] bf16 (or dummy when not HAS_CACHE)
    idx_map_ptr,  # [num_reqs, n_spec] int64
    pos_ptr,  # [num_reqs, n_spec] int64
    temp_ptr,  # [max_reqs] float32
    seeds_ptr,  # [max_reqs] int64
    tokens_ptr,  # [max_reqs, n_spec] int64
    w1_ptr,  # [vocab, 512] bf16
    next_emb_ptr,  # [max_reqs, 512] bf16 (ping-pong with a_ptr)
    slot_ptr,  # [max_reqs * 16] uint64 (zeroed between launches)
    count_ptr,  # [max_reqs * 32] int32 (zeroed between launches)
    M,  # num_reqs
    N,  # vocab
    K,  # 512
    step,
    n_spec,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_base_m,
    stride_cache_0,
    stride_cache_1,
    stride_tokens_0,
    stride_w1_0,
    stride_next_m,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    C_SMEM_LAYOUT: gl.constexpr,
    CHUNK_LAYOUT: gl.constexpr,
    RANK_LAYOUT: gl.constexpr,
    CHUNK_M: gl.constexpr,
    HAS_CACHE: gl.constexpr,
    WRITE_EMB: gl.constexpr,
    SHARD_VOCAB: gl.constexpr,
    GROUPED: gl.constexpr = False,
):
    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    if GROUPED:
        # Each XCC receives consecutive vocabulary tiles.
        pid_n = (pid_n % 8) * (num_pid_n // 8) + pid_n // 8

    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    m_rem = gl.minimum(M - m0, BLOCK_M)

    if SHARD_VOCAB:
        # All columns of a tile belong to one TP rank. Use that rank's
        # contiguous gather segment and retain global column IDs below.
        shard = n0 // SHARD_VOCAB
        base_ptr += shard * (M * stride_base_m - SHARD_VOCAB)

    a_base = a_ptr + m0.to(gl.int64) * stride_am
    b_base = b_ptr + n0.to(gl.int64) * stride_bn

    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_base,
        shape=(M - m0, K),
        strides=(stride_am, stride_ak),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SHARED_LAYOUT_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_base,
        shape=(N - n0, K),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SHARED_LAYOUT_B,
    )
    a_buffer = gl.allocate_shared_memory(
        a_ptr.type.element_ty,
        shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K],
        layout=SHARED_LAYOUT_A,
    )
    b_buffer = gl.allocate_shared_memory(
        b_ptr.type.element_ty,
        shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K],
        layout=SHARED_LAYOUT_B,
    )

    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
    num_k_tiles: gl.constexpr = 512 // BLOCK_K

    # Fill TDM pipeline
    for s in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], a_buffer.index(s % NUM_BUFFERS))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], b_buffer.index(s % NUM_BUFFERS))
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, BLOCK_K]
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, BLOCK_K]
        )

    # Steady-state K tiles (K=512 is an exact multiple of BLOCK_K)
    for k_idx in gl.static_range(num_k_tiles - (NUM_BUFFERS - 1)):
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index((k_idx + NUM_BUFFERS - 1) % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index((k_idx + NUM_BUFFERS - 1) % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)
        if k_idx + 1 < num_k_tiles - (NUM_BUFFERS - 1):
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buffer.index(k_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
        )
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buffer.index(k_idx % NUM_BUFFERS).permute([1, 0]), OPERAND_LAYOUT_B
        )
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)

    # Drain remaining buffered stages
    for i in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - i) * 2)
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buffer.index((num_k_tiles - (NUM_BUFFERS - 1) + i) % NUM_BUFFERS),
            OPERAND_LAYOUT_A,
        )
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buffer.index((num_k_tiles - (NUM_BUFFERS - 1) + i) % NUM_BUFFERS).permute(
                [1, 0]
            ),
            OPERAND_LAYOUT_B,
        )
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)

    # Stage bias BF16 to LDS (reuses LDS after K loop finishes)
    gl.barrier()
    c_buf = gl.allocate_shared_memory(
        gl.bfloat16, shape=[BLOCK_M, BLOCK_N], layout=C_SMEM_LAYOUT
    )
    c_buf.store(acc.to(gl.bfloat16))
    gl.barrier()
    zero_u64 = gl.full((), 0, dtype=gl.uint64)

    if CHUNK_M == 1:
        c_rows = c_buf.reinterpret(gl.bfloat16, [BLOCK_M, 1, BLOCK_N], C_SMEM_LAYOUT)
        ROW_1D: gl.constexpr = gl.SliceLayout(0, CHUNK_LAYOUT)
        offs_v = n0 + gl.arange(0, BLOCK_N, layout=ROW_1D)
        v_mask = offs_v < N
        offs_v_u32 = offs_v.to(gl.uint32)

        for r_loc in range(m_rem):
            r = (m0 + r_loc).to(gl.int64)
            bias_bf = c_rows.index(r_loc).load(CHUNK_LAYOUT).reshape([BLOCK_N])
            base_bf = gl.load(
                base_ptr + r * stride_base_m + offs_v.to(gl.int64),
                mask=v_mask,
                other=0.0,
            )
            x_bf = (base_bf.to(gl.float32) + bias_bf.to(gl.float32)).to(gl.bfloat16)

            if HAS_CACHE:
                req = gl.load(idx_map_ptr + r * n_spec + step).to(gl.int64)
                valid_req = req >= 0
                gl.store(
                    cache_ptr
                    + req * stride_cache_0
                    + (step * stride_cache_1)
                    + offs_v.to(gl.int64),
                    x_bf,
                    mask=v_mask & valid_req,
                )
                temp = gl.load(temp_ptr + req, mask=valid_req, other=0.0).to(gl.float32)
                seed = gl.load(seeds_ptr + req, mask=valid_req, other=0).to(gl.int64)
                seed = seed ^ (gl.full((), step, dtype=gl.int64) << 32)
            else:
                temp = 0.0
                seed = gl.full((), 0, dtype=gl.int64)

            pos = gl.load(pos_ptr + r * n_spec + step).to(gl.int64) - 1 + (1 << 30)
            x_f32 = x_bf.to(gl.float32)
            if temp != 0.0:
                x_f32 = x_f32 / temp + _gl_gumbel_noise32(seed, pos, offs_v_u32)

            score = gl.where(v_mask & (x_f32 == x_f32), x_f32, float("-inf"))
            bits = (score + 0.0).to(gl.uint32, bitcast=True)
            ordered = gl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
            low = (0xFFFFFFFF - offs_v_u32).to(gl.uint64)
            key = (ordered.to(gl.uint64) << 32) | low
            blk_key = gl.max(key, axis=0)

            old = gl.atomic_max(slot_ptr + r * 16, blk_key, sem="relaxed")
            inc = (old != 1).to(gl.int32)
            ticket = gl.atomic_add(count_ptr + r * 32, inc, sem="relaxed")
            if ticket == num_pid_n - 1:
                win = gl.atomic_xchg(slot_ptr + r * 16, zero_u64, sem="relaxed")
                gl.atomic_xchg(count_ptr + r * 32, 0, sem="relaxed")
                tok = (0xFFFFFFFF - (win & 0xFFFFFFFF)).to(gl.int64)
                tok = gl.minimum(gl.maximum(tok, 0), N - 1)
                gl.store(tokens_ptr + r * stride_tokens_0 + step, tok)
                if WRITE_EMB:
                    offs_k = gl.arange(0, 512, layout=RANK_LAYOUT)
                    emb_val = gl.load(w1_ptr + tok * stride_w1_0 + offs_k)
                    gl.store(next_emb_ptr + r * stride_next_m + offs_k, emb_val)
    else:
        # 1 row per warp (CHUNK_M rows in parallel): 0 cross-warp barriers, low VGPRs
        c_chunks = c_buf.reinterpret(
            gl.bfloat16, [BLOCK_M // CHUNK_M, CHUNK_M, BLOCK_N], C_SMEM_LAYOUT
        )
        R_LAYOUT: gl.constexpr = gl.SliceLayout(1, CHUNK_LAYOUT)
        V_LAYOUT: gl.constexpr = gl.SliceLayout(0, CHUNK_LAYOUT)
        offs_r_loc = gl.arange(0, CHUNK_M, layout=R_LAYOUT)
        offs_v = n0 + gl.arange(0, BLOCK_N, layout=V_LAYOUT)
        v_mask = offs_v < N
        v64 = offs_v.to(gl.int64)
        v_u32_2d = (
            gl.full([CHUNK_M, BLOCK_N], 0, dtype=gl.uint32, layout=CHUNK_LAYOUT)
            + offs_v.to(gl.uint32)[None, :]
        )
        num_chunks = gl.cdiv(m_rem, CHUNK_M)

        for ch in range(num_chunks):
            offs_r = m0 + ch * CHUNK_M + offs_r_loc
            r_mask = offs_r < M
            rv_mask = r_mask[:, None] & v_mask[None, :]
            r64 = offs_r.to(gl.int64)

            bias_2d = c_chunks.index(ch).load(CHUNK_LAYOUT)
            base_2d = gl.load(
                base_ptr + r64[:, None] * stride_base_m + v64[None, :],
                mask=rv_mask,
                other=0.0,
            )
            x_bf = (base_2d.to(gl.float32) + bias_2d.to(gl.float32)).to(gl.bfloat16)

            if HAS_CACHE:
                req = gl.load(
                    idx_map_ptr + r64 * n_spec + step, mask=r_mask, other=-1
                ).to(gl.int64)
                valid_req = r_mask & (req >= 0)
                gl.store(
                    cache_ptr
                    + req[:, None] * stride_cache_0
                    + (step * stride_cache_1)
                    + v64[None, :],
                    x_bf,
                    mask=valid_req[:, None] & v_mask[None, :],
                )
                temp = gl.load(temp_ptr + req, mask=valid_req, other=0.0).to(gl.float32)
                seed = gl.load(seeds_ptr + req, mask=valid_req, other=0).to(gl.int64)
                seed = seed ^ (gl.full((), step, dtype=gl.int64) << 32)
            else:
                temp = gl.full([CHUNK_M], 0.0, dtype=gl.float32, layout=R_LAYOUT)
                seed = gl.full([CHUNK_M], 0, dtype=gl.int64, layout=R_LAYOUT)

            pos = (
                gl.load(pos_ptr + r64 * n_spec + step, mask=r_mask, other=0).to(
                    gl.int64
                )
                - 1
                + (1 << 30)
            )
            x_f32 = x_bf.to(gl.float32)
            has_temp = temp != 0.0
            noise = _gl_gumbel_noise32(seed[:, None], pos[:, None], v_u32_2d)
            safe_temp = gl.where(has_temp, temp, 1.0)
            x_f32 = gl.where(
                has_temp[:, None], x_f32 / safe_temp[:, None] + noise, x_f32
            )

            score = gl.where(rv_mask & (x_f32 == x_f32), x_f32, float("-inf"))
            bits = (score + 0.0).to(gl.uint32, bitcast=True)
            ordered = gl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
            low = (0xFFFFFFFF - v_u32_2d).to(gl.uint64)
            key = (ordered.to(gl.uint64) << 32) | low
            blk_key = gl.max(key, axis=1)

            old = gl.atomic_max(
                slot_ptr + r64 * 16, blk_key, mask=r_mask, sem="relaxed"
            )
            inc = (old != 1).to(gl.int32)
            tickets = gl.atomic_add(
                count_ptr + r64 * 32, inc, mask=r_mask, sem="relaxed"
            )
            # Check if any row in this chunk arrived last
            any_last = gl.max(
                (r_mask & (tickets == num_pid_n - 1)).to(gl.int32), axis=0
            )
            if any_last != 0:
                offs_k = gl.arange(0, 512, layout=RANK_LAYOUT)
                for sub in gl.static_range(CHUNK_M):
                    r_sub = (m0 + ch * CHUNK_M + sub).to(gl.int64)
                    if r_sub < M:
                        # Only finalize rows whose ticket reached num_pid_n - 1
                        cur_c = gl.atomic_cas(
                            count_ptr + r_sub * 32, num_pid_n, 0, sem="relaxed"
                        )
                        if cur_c == num_pid_n:
                            win = gl.atomic_xchg(
                                slot_ptr + r_sub * 16, zero_u64, sem="relaxed"
                            )
                            tok = (0xFFFFFFFF - (win & 0xFFFFFFFF)).to(gl.int64)
                            tok = gl.minimum(gl.maximum(tok, 0), N - 1)
                            gl.store(tokens_ptr + r_sub * stride_tokens_0 + step, tok)
                            if WRITE_EMB:
                                emb_val = gl.load(w1_ptr + tok * stride_w1_0 + offs_k)
                                gl.store(
                                    next_emb_ptr + r_sub * stride_next_m + offs_k,
                                    emb_val,
                                )


def markov_tdm(
    w1: torch.Tensor,
    w2: torch.Tensor,
    base_logits: torch.Tensor,
    input_ids: torch.Tensor,
    anchor_idx: torch.Tensor,
    draft_tokens: torch.Tensor,
    idx_map: torch.Tensor,
    sample_pos: torch.Tensor,
    temperature: torch.Tensor | None,
    seeds: torch.Tensor,
    cache: torch.Tensor | None,
    emb_bufs: tuple[torch.Tensor, torch.Tensor],
    slot_buf: torch.Tensor,
    count_buf: torch.Tensor,
    num_reqs: int,
    n_spec: int,
    block_n: int | None = None,
    block_k: int | None = None,
    num_buffers: int | None = None,
    num_warps: int | None = None,
    chunk_m: int | None = None,
    warmup_only: bool = False,
    base_tp: int = 1,
):
    assert w1.is_cuda and w1.data_ptr() != 0 and w2.data_ptr() != 0
    assert base_logits.data_ptr() != 0 and draft_tokens.data_ptr() != 0
    assert slot_buf.numel() >= num_reqs * 16 and count_buf.numel() >= num_reqs * 32
    vocab = w2.shape[0]
    BLOCK_M = 16
    use_groups = (
        1 <= num_reqs <= 8
        and 1 <= n_spec <= 7
        and vocab == 163840
        and cache is not None
        and all(
            x is None for x in (block_n, block_k, num_buffers, num_warps, chunk_m)
        )
    )
    if base_tp == 4 and all(
        x is None for x in (block_n, block_k, num_buffers, num_warps, chunk_m)
    ):
        if num_reqs == 2:
            block_n, num_buffers, num_warps = 128, 3, 1
        elif 5 <= num_reqs <= 8:
            block_n, num_warps, chunk_m = 128, 8, 8
    if block_n is None:
        block_n = 256
    if block_k is None:
        block_k = 64
    if num_buffers is None:
        num_buffers = 2
    if num_warps is None:
        num_warps = 2 if num_reqs <= 2 else 4
    if chunk_m is None:
        chunk_m = 1 if num_reqs <= 2 else 4
    num_pid_n = triton.cdiv(vocab, block_n)
    (
        shared_a,
        shared_b,
        wmma_layout,
        operand_a,
        operand_b,
        c_smem,
        chunk_layout,
        rank_layout,
    ) = _markov_layouts(BLOCK_M, block_n, block_k, num_warps, chunk_m)

    has_cache = cache is not None
    cache_t = cache if has_cache else base_logits
    temp_t = temperature if temperature is not None else slot_buf
    w2_t = w2.T
    assert base_tp == 1 or (base_tp == 4 and vocab % (base_tp * block_n) == 0)
    shard_vocab = vocab // base_tp
    base_view = base_logits.view(base_tp, num_reqs, n_spec, shard_vocab)[0]
    grid = (triton.cdiv(num_reqs, BLOCK_M) * num_pid_n,)

    if warmup_only:
        step0_base = base_view[:, 0]
        return _markov_tdm_kernel.warmup(
            emb_bufs[0],
            w2_t,
            step0_base,
            cache_t,
            idx_map,
            sample_pos,
            temp_t,
            seeds,
            draft_tokens,
            w1,
            emb_bufs[1],
            slot_buf,
            count_buf,
            num_reqs,
            vocab,
            MARKOV_RANK,
            0,
            n_spec,
            emb_bufs[0].stride(0),
            emb_bufs[0].stride(1),
            w2_t.stride(0),
            w2_t.stride(1),
            step0_base.stride(0),
            cache_t.stride(0) if has_cache else 0,
            cache_t.stride(1) if has_cache else 0,
            draft_tokens.stride(0),
            w1.stride(0),
            emb_bufs[1].stride(0),
            BLOCK_M=BLOCK_M,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NUM_BUFFERS=num_buffers,
            SHARED_LAYOUT_A=shared_a,
            SHARED_LAYOUT_B=shared_b,
            WMMA_LAYOUT=wmma_layout,
            OPERAND_LAYOUT_A=operand_a,
            OPERAND_LAYOUT_B=operand_b,
            C_SMEM_LAYOUT=c_smem,
            CHUNK_LAYOUT=chunk_layout,
            RANK_LAYOUT=rank_layout,
            CHUNK_M=chunk_m,
            HAS_CACHE=has_cache,
            WRITE_EMB=True,
            SHARD_VOCAB=shard_vocab if base_tp > 1 else 0,
            GROUPED=use_groups and num_pid_n % 8 == 0,
            num_warps=num_warps,
            grid=grid,
        )

    _markov_init_emb_kernel[(num_reqs,)](
        w1,
        input_ids,
        anchor_idx,
        emb_bufs[0],
        w1.stride(0),
        emb_bufs[0].stride(0),
        num_reqs,
        vocab,
        RANK=MARKOV_RANK,
        num_warps=4,
    )
    for step in range(n_spec):
        cur_emb = emb_bufs[step & 1]
        nxt_emb = emb_bufs[(step + 1) & 1]
        step_base = base_view[:, step]
        _markov_tdm_kernel[grid](
            cur_emb,
            w2_t,
            step_base,
            cache_t,
            idx_map,
            sample_pos,
            temp_t,
            seeds,
            draft_tokens,
            w1,
            nxt_emb,
            slot_buf,
            count_buf,
            num_reqs,
            vocab,
            MARKOV_RANK,
            step,
            n_spec,
            cur_emb.stride(0),
            cur_emb.stride(1),
            w2_t.stride(0),
            w2_t.stride(1),
            step_base.stride(0),
            cache_t.stride(0) if has_cache else 0,
            cache_t.stride(1) if has_cache else 0,
            draft_tokens.stride(0),
            w1.stride(0),
            nxt_emb.stride(0),
            BLOCK_M=BLOCK_M,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NUM_BUFFERS=num_buffers,
            SHARED_LAYOUT_A=shared_a,
            SHARED_LAYOUT_B=shared_b,
            WMMA_LAYOUT=wmma_layout,
            OPERAND_LAYOUT_A=operand_a,
            OPERAND_LAYOUT_B=operand_b,
            C_SMEM_LAYOUT=c_smem,
            CHUNK_LAYOUT=chunk_layout,
            RANK_LAYOUT=rank_layout,
            CHUNK_M=chunk_m,
            HAS_CACHE=has_cache,
            WRITE_EMB=(step + 1 < n_spec),
            SHARD_VOCAB=shard_vocab if base_tp > 1 else 0,
            GROUPED=use_groups and num_pid_n % 8 == 0,
            num_warps=num_warps,
        )


# ---------------------------------------------------------------------------
# 2. Single-pass register-resident RMSNorm / Add+RMSNorm (H=7168)
# ---------------------------------------------------------------------------


@triton.jit
def _fast_add_rmsnorm_kernel(
    res_in_ptr,
    h_in_ptr,
    res_out_ptr,
    w_ptr,
    out_ptr,
    stride_res_in,
    stride_h_in,
    stride_res_out,
    stride_out,
    eps,
    HAS_H: tl.constexpr,
    WRITE_RES: tl.constexpr,
    W_FIRST: tl.constexpr,
    H_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < H_DIM
    rv = tl.load(res_in_ptr + row * stride_res_in + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_H:
        hv = tl.load(h_in_ptr + row * stride_h_in + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        xf = hv + rv
        if WRITE_RES:
            tl.store(
                res_out_ptr + row * stride_res_out + offs,
                xf.to(tl.bfloat16),
                mask=mask,
            )
    else:
        xf = rv
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ss = tl.sum(xf * xf, axis=0)
    rstd = tl.rsqrt(ss * (1.0 / H_DIM) + eps)
    yn = (
        ((xf * w) * rstd).to(tl.bfloat16)
        if W_FIRST
        else ((xf * rstd) * w).to(tl.bfloat16)
    )
    tl.store(out_ptr + row * stride_out + offs, yn, mask=mask)


def fast_add_rmsnorm(
    res_in: torch.Tensor,
    h_in: torch.Tensor | None,
    res_out: torch.Tensor | None,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    w_first: bool = True,
) -> torch.Tensor:
    assert res_in.is_cuda and res_in.data_ptr() != 0 and weight.data_ptr() != 0
    assert out.data_ptr() != 0
    M = res_in.shape[0]
    has_h = h_in is not None
    write_res = has_h and res_out is not None
    h_t = h_in if has_h else res_in
    ro_t = res_out if write_res else out
    _fast_add_rmsnorm_kernel[(M,)](
        res_in,
        h_t,
        ro_t,
        weight,
        out,
        res_in.stride(0),
        h_t.stride(0),
        ro_t.stride(0),
        out.stride(0),
        eps,
        HAS_H=has_h,
        WRITE_RES=write_res,
        W_FIRST=w_first,
        H_DIM=HIDDEN,
        BLOCK_K=8192,
        num_warps=8,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fused Gluon TDM QKV + q/k RMSNorm + NeoX RoPE + KV Cache Insert
# ---------------------------------------------------------------------------


@functools.cache
def _head_gemm_layouts(
    BLOCK_M: int, BLOCK_N: int, BLOCK_K: int, num_warps: int, sliced_k: bool
):
    if sliced_k:
        shared_a, shared_b, wmma_layout, operand_a, operand_b, red_smem, red_reg = (
            create_cluster_layouts(BLOCK_M, BLOCK_N, BLOCK_K, "TN", num_warps, 1, 1, 16)
        )
    else:
        warp_bases = (
            tuple((0, 1 << i) for i in range(int(math.log2(num_warps))))
            if (BLOCK_M == 16 and num_warps > 1)
            else None
        )
        wmma_layout, operand_a, operand_b = create_wmma_layouts(
            num_warps, warp_bases=warp_bases
        )
        shared_a, shared_b = create_shared_layouts(
            BLOCK_M, BLOCK_N, BLOCK_K, "TN", 16, 16
        )
        red_smem, red_reg = None, None
    rope_layout = gl.BlockedLayout([1, 1], [1, 32], [num_warps, 1], [1, 0])
    tpw_n = min(32, BLOCK_N)
    tpw_m = 32 // tpw_n
    tile_layout = gl.BlockedLayout(
        [1, BLOCK_N // tpw_n], [tpw_m, tpw_n], [num_warps, 1], [1, 0]
    )
    smem_bf16 = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    return (
        shared_a,
        shared_b,
        wmma_layout,
        operand_a,
        operand_b,
        red_smem,
        red_reg,
        rope_layout,
        tile_layout,
        smem_bf16,
    )


@gluon.jit
def _qkv_rope_kv_tdm_kernel(
    x_ptr,  # [M, 7168] bf16 normed input (contiguous)
    w_ptr,  # [7168, 2048] bf16 view of w_qkv.T (stride_bk=1, stride_bn=7168)
    w_q_norm_ptr,  # [64] bf16
    w_k_norm_ptr,  # [64] bf16
    cos_sin_ptr,  # [max_pos, 64] bf16
    positions_ptr,  # [M] int64
    slot_map_ptr,  # [M] int64
    q_out_ptr,  # [M, 1536] bf16
    kc_ptr,  # key_cache
    vc_ptr,  # value_cache
    tmp_ptr,  # [M, 2048] bf16 scratch (only used when BLOCK_N < 64)
    cnt_ptr,  # [max_m_tiles * 32 * 32] int32 zeroed counters
    M,
    eps,
    s_blk,
    s_slot,
    s_head,
    block_size,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SLICED_K: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    RED_SMEM: gl.constexpr,
    RED_REG: gl.constexpr,
    ROPE_LAYOUT: gl.constexpr,
    TILE_LAYOUT: gl.constexpr,
    SMEM_BF16_LAYOUT: gl.constexpr,
    GROUPED: gl.constexpr = False,
):
    TILES_PER_HEAD: gl.constexpr = 64 // BLOCK_N
    KS: gl.constexpr = gl.num_warps()
    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    if GROUPED:
        # Keep each token tile together and assign consecutive columns per XCC.
        N_TILES: gl.constexpr = 2048 // BLOCK_N
        pid_m = pid // N_TILES
        tile = pid % N_TILES
        pid_n = (tile % 8) * (N_TILES // 8) + tile // 8
    else:
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m
    head = pid_n // TILES_PER_HEAD  # 0..31 (0..23 Q, 24..27 K, 28..31 V)

    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    num_k_tiles: gl.constexpr = 7168 // BLOCK_K

    a_base = x_ptr + m0.to(gl.int64) * 7168
    b_base = w_ptr + n0.to(gl.int64) * 7168

    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_base,
        shape=(M - m0, 7168),
        strides=(7168, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SHARED_LAYOUT_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_base,
        shape=(BLOCK_N, 7168),
        strides=(7168, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SHARED_LAYOUT_B,
    )
    a_buffer = gl.allocate_shared_memory(
        gl.bfloat16, shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K], layout=SHARED_LAYOUT_A
    )
    b_buffer = gl.allocate_shared_memory(
        gl.bfloat16, shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K], layout=SHARED_LAYOUT_B
    )

    if SLICED_K:
        acc = gl.zeros((KS, BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
    else:
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    for s in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], a_buffer.index(s))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], b_buffer.index(s))
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, BLOCK_K]
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, BLOCK_K]
        )

    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
    if SLICED_K:
        cur_a = _cluster_load_a(a_buffer, 0, "TN", OPERAND_LAYOUT_A)
        cur_b = _cluster_load_b(b_buffer, 0, "TN", OPERAND_LAYOUT_B)
    else:
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buffer.index(0), OPERAND_LAYOUT_A
        )
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buffer.index(0).permute([1, 0]), OPERAND_LAYOUT_B
        )

    for k_idx in range(num_k_tiles - (NUM_BUFFERS - 1)):
        load_slot = (k_idx + NUM_BUFFERS - 1) % NUM_BUFFERS
        next_slot = (k_idx + 1) % NUM_BUFFERS
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], a_buffer.index(load_slot))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], b_buffer.index(load_slot))
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, BLOCK_K]
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, BLOCK_K]
        )
        if SLICED_K:
            nxt_a = _cluster_load_a(a_buffer, next_slot, "TN", OPERAND_LAYOUT_A)
            nxt_b = _cluster_load_b(b_buffer, next_slot, "TN", OPERAND_LAYOUT_B)
        else:
            nxt_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(next_slot), OPERAND_LAYOUT_A
            )
            nxt_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(next_slot).permute([1, 0]), OPERAND_LAYOUT_B
            )
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        cur_a = nxt_a
        cur_b = nxt_b

    for i in gl.static_range(NUM_BUFFERS - 2):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 3 - i) * 2)
        next_slot = (num_k_tiles - (NUM_BUFFERS - 2) + i) % NUM_BUFFERS
        if SLICED_K:
            nxt_a = _cluster_load_a(a_buffer, next_slot, "TN", OPERAND_LAYOUT_A)
            nxt_b = _cluster_load_b(b_buffer, next_slot, "TN", OPERAND_LAYOUT_B)
        else:
            nxt_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(next_slot), OPERAND_LAYOUT_A
            )
            nxt_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(next_slot).permute([1, 0]), OPERAND_LAYOUT_B
            )
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        cur_a = nxt_a
        cur_b = nxt_b
    acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)

    M_LAYOUT: gl.constexpr = gl.SliceLayout(1, ROPE_LAYOUT)
    D_LAYOUT: gl.constexpr = gl.SliceLayout(0, ROPE_LAYOUT)
    TM_LAYOUT: gl.constexpr = gl.SliceLayout(1, TILE_LAYOUT)
    TN_LAYOUT: gl.constexpr = gl.SliceLayout(0, TILE_LAYOUT)

    if SLICED_K:
        gl.barrier()
        red = gl.allocate_shared_memory(gl.float32, [KS, BLOCK_M, BLOCK_N], RED_SMEM)
        red.store(acc)
        gl.barrier()
        acc_bf = gl.sum(red.load(RED_REG), axis=0).to(gl.bfloat16)
    else:
        acc_bf = acc.to(gl.bfloat16)

    if TILES_PER_HEAD == 1:
        gl.barrier()
        p_smem = gl.allocate_shared_memory(
            gl.bfloat16, shape=[BLOCK_M, 64], layout=SMEM_BF16_LAYOUT
        )
        p_smem.store(acc_bf)
        gl.barrier()
        v_lo = p_smem.slice(0, 32, dim=1).load(ROPE_LAYOUT).to(gl.float32)
        v_hi = p_smem.slice(32, 32, dim=1).load(ROPE_LAYOUT).to(gl.float32)
    else:
        if SLICED_K:
            OUT_L: gl.constexpr = gl.SliceLayout(0, RED_REG)
            tm = m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, OUT_L))
            tn = n0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, OUT_L))
            t_val = acc_bf
        else:
            gl.barrier()
            p_smem = gl.allocate_shared_memory(
                gl.bfloat16, shape=[BLOCK_M, BLOCK_N], layout=SMEM_BF16_LAYOUT
            )
            p_smem.store(acc_bf)
            gl.barrier()
            t_val = p_smem.load(TILE_LAYOUT)
            tm = m0 + gl.arange(0, BLOCK_M, layout=TM_LAYOUT)
            tn = n0 + gl.arange(0, BLOCK_N, layout=TN_LAYOUT)
        gl.store(
            tmp_ptr + tm.to(gl.int64)[:, None] * 2048 + tn.to(gl.int64)[None, :],
            t_val,
            mask=(tm < M)[:, None],
            cache_modifier=".wt",
        )
        gl.inline_asm_elementwise(
            "s_wait_storecnt 0x0; v_mov_b32 $0, 0;",
            constraints="=v",
            args=[],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )
        gl.barrier()
        cnt_idx = (pid_m * 32 + head) * 32
        ticket = gl.atomic_add(cnt_ptr + cnt_idx, 1, sem="acq_rel")
        if ticket != TILES_PER_HEAD - 1:
            return
        gl.atomic_xchg(cnt_ptr + cnt_idx, 0, sem="relaxed")
        offs_m = m0 + gl.arange(0, BLOCK_M, layout=M_LAYOUT)
        m_mask = offs_m < M
        offs_d = gl.arange(0, 32, layout=D_LAYOUT)
        tb = tmp_ptr + offs_m.to(gl.int64)[:, None] * 2048 + head * 64
        v_lo = gl.load(
            tb + offs_d.to(gl.int64)[None, :],
            mask=m_mask[:, None],
            other=0.0,
            cache_modifier=".cg",
        ).to(gl.float32)
        v_hi = gl.load(
            tb + (offs_d + 32).to(gl.int64)[None, :],
            mask=m_mask[:, None],
            other=0.0,
            cache_modifier=".cg",
        ).to(gl.float32)

    offs_m = m0 + gl.arange(0, BLOCK_M, layout=M_LAYOUT)
    m_mask = offs_m < M
    offs_d = gl.arange(0, 32, layout=D_LAYOUT)
    m64 = offs_m.to(gl.int64)
    d64 = offs_d.to(gl.int64)
    h_col0 = head * 64

    if head < 28:
        ss = gl.sum(v_lo * v_lo + v_hi * v_hi, axis=1)
        rs = gl.rsqrt(ss * (1.0 / 64.0) + eps)
        wn_ptr = w_q_norm_ptr if head < 24 else w_k_norm_ptr
        w_lo = gl.load(wn_ptr + d64).to(gl.float32)
        w_hi = gl.load(wn_ptr + d64 + 32).to(gl.float32)
        n_lo = ((v_lo * rs[:, None]) * w_lo[None, :]).to(gl.bfloat16).to(gl.float32)
        n_hi = ((v_hi * rs[:, None]) * w_hi[None, :]).to(gl.bfloat16).to(gl.float32)
        pos = gl.load(positions_ptr + m64, mask=m_mask, other=0).to(gl.int64)
        cs_base = cos_sin_ptr + pos[:, None] * 64
        cos_v = gl.load(cs_base + d64[None, :], mask=m_mask[:, None], other=1.0).to(
            gl.float32
        )
        sin_v = gl.load(
            cs_base + (d64 + 32)[None, :], mask=m_mask[:, None], other=0.0
        ).to(gl.float32)
        out_lo = (n_lo * cos_v - n_hi * sin_v).to(gl.bfloat16)
        out_hi = (n_hi * cos_v + n_lo * sin_v).to(gl.bfloat16)
    else:
        out_lo = v_lo.to(gl.bfloat16)
        out_hi = v_hi.to(gl.bfloat16)

    if head < 24:
        q_base = q_out_ptr + m64[:, None] * 1536 + h_col0
        gl.store(q_base + d64[None, :], out_lo, mask=m_mask[:, None])
        gl.store(q_base + (d64 + 32)[None, :], out_hi, mask=m_mask[:, None])
    else:
        kvh = (head - 24) & 3
        slot = gl.load(slot_map_ptr + m64, mask=m_mask, other=-1).to(gl.int64)
        valid_s = m_mask & (slot >= 0)
        blk = slot // block_size
        soff = slot % block_size
        dst_ptr = kc_ptr if head < 28 else vc_ptr
        kv_base = dst_ptr + blk[:, None] * s_blk + soff[:, None] * s_slot + kvh * s_head
        gl.store(kv_base + d64[None, :], out_lo, mask=valid_s[:, None])
        gl.store(kv_base + (d64 + 32)[None, :], out_hi, mask=valid_s[:, None])


def _qkv_config(M: int) -> tuple[int, int, int, int, int, bool]:
    """(BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, num_warps, SLICED_K)"""
    if M <= 16:
        return (16, 16, 512, 8, 2, True)
    if M <= 64:
        return (16, 64, 256, 7, 4, True)
    return (32, 64, 256, 4, 4, True)


def qkv_rope_kv_tdm(
    x_norm: torch.Tensor,
    w_qkv: torch.Tensor,
    w_q_norm: torch.Tensor,
    w_k_norm: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    slot_map: torch.Tensor,
    q_out: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    tmp_buf: torch.Tensor,
    cnt_buf: torch.Tensor,
    eps: float,
    cfg: tuple[int, int, int, int, int, bool] | None = None,
    warmup_only: bool = False,
):
    assert x_norm.is_cuda and x_norm.data_ptr() != 0 and w_qkv.data_ptr() != 0
    assert x_norm.is_contiguous() and q_out.is_contiguous()
    M = x_norm.shape[0]
    BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, num_warps, sliced_k = cfg or _qkv_config(M)
    (
        shared_a,
        shared_b,
        wmma_layout,
        operand_a,
        operand_b,
        red_smem,
        red_reg,
        rope_layout,
        tile_layout,
        smem_bf16,
    ) = _head_gemm_layouts(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, sliced_k)
    w_t = w_qkv.T
    grid = (triton.cdiv(M, BLOCK_M) * (QKV_ROWS // BLOCK_N),)
    args = (
        x_norm,
        w_t,
        w_q_norm,
        w_k_norm,
        cos_sin,
        positions,
        slot_map,
        q_out,
        kc,
        vc,
        tmp_buf,
        cnt_buf,
        M,
        eps,
        kc.stride(0),
        kc.stride(1),
        kc.stride(2),
        kc.shape[1],
    )
    kwargs = dict(
        GROUPED=(
            cfg is None
            and 1 <= M <= 48
            and QKV_ROWS % (8 * BLOCK_N) == 0
        ),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        NUM_BUFFERS=NUM_BUFFERS,
        SLICED_K=sliced_k,
        SHARED_LAYOUT_A=shared_a,
        SHARED_LAYOUT_B=shared_b,
        WMMA_LAYOUT=wmma_layout,
        OPERAND_LAYOUT_A=operand_a,
        OPERAND_LAYOUT_B=operand_b,
        RED_SMEM=red_smem,
        RED_REG=red_reg,
        ROPE_LAYOUT=rope_layout,
        TILE_LAYOUT=tile_layout,
        SMEM_BF16_LAYOUT=smem_bf16,
        num_warps=num_warps,
    )
    if warmup_only:
        return _qkv_rope_kv_tdm_kernel.warmup(*args, grid=grid, **kwargs)
    _qkv_rope_kv_tdm_kernel[grid](*args, **kwargs)


# ---------------------------------------------------------------------------
# 4. Fused Gluon TDM Context K/V (5 layers + k_norm + RoPE + 5 KV caches)
# ---------------------------------------------------------------------------


@gluon.jit
def _ctx_kv_tdm_kernel(
    x_ptr,  # [M, 7168] bf16 normed context states (contiguous)
    w_ptr,  # [7168, 2560] bf16 view of fused_kv.T
    w_k_norms_ptr,  # [5, 64] bf16
    cos_sin_ptr,  # [max_pos, 64] bf16
    positions_ptr,  # [M] int64
    kc0,
    vc0,
    sm0,
    kc1,
    vc1,
    sm1,
    kc2,
    vc2,
    sm2,
    kc3,
    vc3,
    sm3,
    kc4,
    vc4,
    sm4,
    tmp_ptr,  # [M, 2560] bf16 scratch (only used when BLOCK_N < 64)
    cnt_ptr,  # [max_m_tiles * 40 * 32] int32 zeroed counters
    M,
    eps,
    s_blk,
    s_slot,
    s_head,
    block_size,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SLICED_K: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    RED_SMEM: gl.constexpr,
    RED_REG: gl.constexpr,
    ROPE_LAYOUT: gl.constexpr,
    TILE_LAYOUT: gl.constexpr,
    SMEM_BF16_LAYOUT: gl.constexpr,
):
    TILES_PER_HEAD: gl.constexpr = 64 // BLOCK_N
    KS: gl.constexpr = gl.num_warps()
    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    head = pid_n // TILES_PER_HEAD  # 0..39
    layer = head >> 3
    is_k = (head & 7) < 4
    kvh = head & 3

    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    num_k_tiles: gl.constexpr = 7168 // BLOCK_K

    a_base = x_ptr + m0.to(gl.int64) * 7168
    b_base = w_ptr + n0.to(gl.int64) * 7168

    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_base,
        shape=(M - m0, 7168),
        strides=(7168, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SHARED_LAYOUT_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_base,
        shape=(BLOCK_N, 7168),
        strides=(7168, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SHARED_LAYOUT_B,
    )
    a_buffer = gl.allocate_shared_memory(
        gl.bfloat16, shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K], layout=SHARED_LAYOUT_A
    )
    b_buffer = gl.allocate_shared_memory(
        gl.bfloat16, shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K], layout=SHARED_LAYOUT_B
    )

    if SLICED_K:
        acc = gl.zeros((KS, BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
    else:
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    for s in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], a_buffer.index(s))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], b_buffer.index(s))
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, BLOCK_K]
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, BLOCK_K]
        )

    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
    if SLICED_K:
        cur_a = _cluster_load_a(a_buffer, 0, "TN", OPERAND_LAYOUT_A)
        cur_b = _cluster_load_b(b_buffer, 0, "TN", OPERAND_LAYOUT_B)
    else:
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buffer.index(0), OPERAND_LAYOUT_A
        )
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buffer.index(0).permute([1, 0]), OPERAND_LAYOUT_B
        )

    for k_idx in range(num_k_tiles - (NUM_BUFFERS - 1)):
        load_slot = (k_idx + NUM_BUFFERS - 1) % NUM_BUFFERS
        next_slot = (k_idx + 1) % NUM_BUFFERS
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], a_buffer.index(load_slot))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], b_buffer.index(load_slot))
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, BLOCK_K]
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, BLOCK_K]
        )
        if SLICED_K:
            nxt_a = _cluster_load_a(a_buffer, next_slot, "TN", OPERAND_LAYOUT_A)
            nxt_b = _cluster_load_b(b_buffer, next_slot, "TN", OPERAND_LAYOUT_B)
        else:
            nxt_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(next_slot), OPERAND_LAYOUT_A
            )
            nxt_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(next_slot).permute([1, 0]), OPERAND_LAYOUT_B
            )
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        cur_a = nxt_a
        cur_b = nxt_b

    for i in gl.static_range(NUM_BUFFERS - 2):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 3 - i) * 2)
        next_slot = (num_k_tiles - (NUM_BUFFERS - 2) + i) % NUM_BUFFERS
        if SLICED_K:
            nxt_a = _cluster_load_a(a_buffer, next_slot, "TN", OPERAND_LAYOUT_A)
            nxt_b = _cluster_load_b(b_buffer, next_slot, "TN", OPERAND_LAYOUT_B)
        else:
            nxt_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(next_slot), OPERAND_LAYOUT_A
            )
            nxt_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(next_slot).permute([1, 0]), OPERAND_LAYOUT_B
            )
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        cur_a = nxt_a
        cur_b = nxt_b
    acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)

    M_LAYOUT: gl.constexpr = gl.SliceLayout(1, ROPE_LAYOUT)
    D_LAYOUT: gl.constexpr = gl.SliceLayout(0, ROPE_LAYOUT)
    TM_LAYOUT: gl.constexpr = gl.SliceLayout(1, TILE_LAYOUT)
    TN_LAYOUT: gl.constexpr = gl.SliceLayout(0, TILE_LAYOUT)

    if SLICED_K:
        gl.barrier()
        red = gl.allocate_shared_memory(gl.float32, [KS, BLOCK_M, BLOCK_N], RED_SMEM)
        red.store(acc)
        gl.barrier()
        acc_bf = gl.sum(red.load(RED_REG), axis=0).to(gl.bfloat16)
    else:
        acc_bf = acc.to(gl.bfloat16)

    if TILES_PER_HEAD == 1:
        gl.barrier()
        p_smem = gl.allocate_shared_memory(
            gl.bfloat16, shape=[BLOCK_M, 64], layout=SMEM_BF16_LAYOUT
        )
        p_smem.store(acc_bf)
        gl.barrier()
        v_lo = p_smem.slice(0, 32, dim=1).load(ROPE_LAYOUT).to(gl.float32)
        v_hi = p_smem.slice(32, 32, dim=1).load(ROPE_LAYOUT).to(gl.float32)
    else:
        if SLICED_K:
            OUT_L: gl.constexpr = gl.SliceLayout(0, RED_REG)
            tm = m0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, OUT_L))
            tn = n0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, OUT_L))
            t_val = acc_bf
        else:
            gl.barrier()
            p_smem = gl.allocate_shared_memory(
                gl.bfloat16, shape=[BLOCK_M, BLOCK_N], layout=SMEM_BF16_LAYOUT
            )
            p_smem.store(acc_bf)
            gl.barrier()
            t_val = p_smem.load(TILE_LAYOUT)
            tm = m0 + gl.arange(0, BLOCK_M, layout=TM_LAYOUT)
            tn = n0 + gl.arange(0, BLOCK_N, layout=TN_LAYOUT)
        gl.store(
            tmp_ptr + tm.to(gl.int64)[:, None] * 2560 + tn.to(gl.int64)[None, :],
            t_val,
            mask=(tm < M)[:, None],
            cache_modifier=".wt",
        )
        gl.inline_asm_elementwise(
            "s_wait_storecnt 0x0; v_mov_b32 $0, 0;",
            constraints="=v",
            args=[],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )
        gl.barrier()
        cnt_idx = (pid_m * 40 + head) * 32
        ticket = gl.atomic_add(cnt_ptr + cnt_idx, 1, sem="acq_rel")
        if ticket != TILES_PER_HEAD - 1:
            return
        gl.atomic_xchg(cnt_ptr + cnt_idx, 0, sem="relaxed")
        offs_m = m0 + gl.arange(0, BLOCK_M, layout=M_LAYOUT)
        m_mask = offs_m < M
        offs_d = gl.arange(0, 32, layout=D_LAYOUT)
        tb = tmp_ptr + offs_m.to(gl.int64)[:, None] * 2560 + head * 64
        v_lo = gl.load(
            tb + offs_d.to(gl.int64)[None, :],
            mask=m_mask[:, None],
            other=0.0,
            cache_modifier=".cg",
        ).to(gl.float32)
        v_hi = gl.load(
            tb + (offs_d + 32).to(gl.int64)[None, :],
            mask=m_mask[:, None],
            other=0.0,
            cache_modifier=".cg",
        ).to(gl.float32)

    offs_m = m0 + gl.arange(0, BLOCK_M, layout=M_LAYOUT)
    m_mask = offs_m < M
    offs_d = gl.arange(0, 32, layout=D_LAYOUT)
    m64 = offs_m.to(gl.int64)
    d64 = offs_d.to(gl.int64)

    if is_k:
        ss = gl.sum(v_lo * v_lo + v_hi * v_hi, axis=1)
        rs = gl.rsqrt(ss * (1.0 / 64.0) + eps)
        wn = w_k_norms_ptr + layer.to(gl.int64) * 64
        w_lo = gl.load(wn + d64).to(gl.float32)
        w_hi = gl.load(wn + d64 + 32).to(gl.float32)
        n_lo = ((v_lo * rs[:, None]) * w_lo[None, :]).to(gl.bfloat16).to(gl.float32)
        n_hi = ((v_hi * rs[:, None]) * w_hi[None, :]).to(gl.bfloat16).to(gl.float32)
        pos = gl.load(positions_ptr + m64, mask=m_mask, other=0).to(gl.int64)
        cs_base = cos_sin_ptr + pos[:, None] * 64
        cos_v = gl.load(cs_base + d64[None, :], mask=m_mask[:, None], other=1.0).to(
            gl.float32
        )
        sin_v = gl.load(
            cs_base + (d64 + 32)[None, :], mask=m_mask[:, None], other=0.0
        ).to(gl.float32)
        out_lo = (n_lo * cos_v - n_hi * sin_v).to(gl.bfloat16)
        out_hi = (n_hi * cos_v + n_lo * sin_v).to(gl.bfloat16)
    else:
        out_lo = v_lo.to(gl.bfloat16)
        out_hi = v_hi.to(gl.bfloat16)

    if layer == 0:
        sm_p = sm0
        dst_p = kc0 if is_k else vc0
    elif layer == 1:
        sm_p = sm1
        dst_p = kc1 if is_k else vc1
    elif layer == 2:
        sm_p = sm2
        dst_p = kc2 if is_k else vc2
    elif layer == 3:
        sm_p = sm3
        dst_p = kc3 if is_k else vc3
    else:
        sm_p = sm4
        dst_p = kc4 if is_k else vc4

    slot = gl.load(sm_p + m64, mask=m_mask, other=-1).to(gl.int64)
    valid_s = m_mask & (slot >= 0)
    blk = slot // block_size
    soff = slot % block_size
    kv_base = dst_p + blk[:, None] * s_blk + soff[:, None] * s_slot + kvh * s_head
    gl.store(kv_base + d64[None, :], out_lo, mask=valid_s[:, None])
    gl.store(kv_base + (d64 + 32)[None, :], out_hi, mask=valid_s[:, None])


def ctx_kv_tdm(
    x_norm: torch.Tensor,
    w_fused_kv: torch.Tensor,
    w_k_norms: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    caches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    tmp_buf: torch.Tensor,
    cnt_buf: torch.Tensor,
    eps: float,
    cfg: tuple[int, int, int, int, int, bool] | None = None,
    warmup_only: bool = False,
):
    assert x_norm.is_cuda and x_norm.data_ptr() != 0 and w_fused_kv.data_ptr() != 0
    assert x_norm.is_contiguous() and len(caches) == NUM_LAYERS
    M = x_norm.shape[0]
    BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, num_warps, sliced_k = cfg or _qkv_config(M)
    (
        shared_a,
        shared_b,
        wmma_layout,
        operand_a,
        operand_b,
        red_smem,
        red_reg,
        rope_layout,
        tile_layout,
        smem_bf16,
    ) = _head_gemm_layouts(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, sliced_k)
    w_t = w_fused_kv.T
    grid = (triton.cdiv(M, BLOCK_M) * (CTX_ROWS // BLOCK_N),)
    kc0 = caches[0][0]
    flat_caches = []
    for kc, vc, sm in caches:
        flat_caches.extend([kc, vc, sm])
    args = (
        x_norm,
        w_t,
        w_k_norms,
        cos_sin,
        positions,
        *flat_caches,
        tmp_buf,
        cnt_buf,
        M,
        eps,
        kc0.stride(0),
        kc0.stride(1),
        kc0.stride(2),
        kc0.shape[1],
    )
    kwargs = dict(
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        NUM_BUFFERS=NUM_BUFFERS,
        SLICED_K=sliced_k,
        SHARED_LAYOUT_A=shared_a,
        SHARED_LAYOUT_B=shared_b,
        WMMA_LAYOUT=wmma_layout,
        OPERAND_LAYOUT_A=operand_a,
        OPERAND_LAYOUT_B=operand_b,
        RED_SMEM=red_smem,
        RED_REG=red_reg,
        ROPE_LAYOUT=rope_layout,
        TILE_LAYOUT=tile_layout,
        SMEM_BF16_LAYOUT=smem_bf16,
        num_warps=num_warps,
    )
    if warmup_only:
        return _ctx_kv_tdm_kernel.warmup(*args, grid=grid, **kwargs)
    _ctx_kv_tdm_kernel[grid](*args, **kwargs)


# ---------------------------------------------------------------------------
# 5. Fused Gluon TDM gate_up + SiLU*mul (pre-interleaved [gate_16, up_16] weights)
# ---------------------------------------------------------------------------


def make_interleaved_gate_up_weight(w_gate_up: torch.Tensor) -> torch.Tensor:
    """Interleave [7168, 7168] ([gate; up]) into 224 [gate_16, up_16] pairs."""
    w_g = w_gate_up[:INTER].view(INTER // 16, 16, HIDDEN)
    w_u = w_gate_up[INTER:].view(INTER // 16, 16, HIDDEN)
    return torch.stack([w_g, w_u], dim=1).reshape(2 * INTER, HIDDEN).contiguous()


@functools.cache
def _gate_up_layouts(BLOCK_M: int, BLOCK_N: int, BLOCK_K: int, num_warps: int):
    shared_a, shared_b, wmma_layout, operand_a, operand_b, red_smem, red_reg = (
        create_cluster_layouts(BLOCK_M, BLOCK_N, BLOCK_K, "TN", num_warps, 1, 1, 16)
    )
    silu_red_reg = gl.BlockedLayout(
        [num_warps, 1, 2], [1, 4, 8], [1, num_warps, 1], [2, 1, 0]
    )
    return (
        shared_a,
        shared_b,
        wmma_layout,
        operand_a,
        operand_b,
        red_smem,
        red_reg,
        silu_red_reg,
    )


@gluon.jit
def _emit_silu_16(
    red,
    slice_col: gl.constexpr,
    out_ptr,
    pid_m,
    out_col0,
    M,
    BLOCK_M: gl.constexpr,
    SILU_RED_REG: gl.constexpr,
):
    g = gl.sum(red.slice(slice_col, 16, 2).load(SILU_RED_REG), axis=0)
    u = gl.sum(red.slice(slice_col + 16, 16, 2).load(SILU_RED_REG), axis=0)
    g = g.to(gl.bfloat16).to(gl.float32)
    u = u.to(gl.bfloat16).to(gl.float32)
    silu_g = (g / (1.0 + gl.exp2(-(g * 1.44269504089)))).to(gl.bfloat16).to(gl.float32)
    res = (silu_g * u).to(gl.bfloat16)

    OUT_LAYOUT: gl.constexpr = gl.SliceLayout(0, SILU_RED_REG)
    om = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, OUT_LAYOUT))
    on = gl.arange(0, 16, layout=gl.SliceLayout(0, OUT_LAYOUT))
    gl.store(
        out_ptr + om[:, None].to(gl.int64) * 3584 + out_col0 + on[None, :],
        res,
        mask=om[:, None] < M,
    )


@gluon.jit
def _gate_up_silu_tdm_kernel(
    a_ptr,  # [M, 7168] bf16 normed input
    b_ptr,  # [7168, 7168] bf16 view of w_gate_up_ilv.T (stride_bk=1, stride_bn=7168)
    out_ptr,  # [M, 3584] bf16
    M,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    RED_SMEM: gl.constexpr,
    SILU_RED_REG: gl.constexpr,
    GROUPED: gl.constexpr = False,
):
    gl.static_assert(BLOCK_N == 32 or BLOCK_N == 64, "BLOCK_N must be 32 or 64")
    KS: gl.constexpr = gl.num_warps()
    LAYOUT: gl.constexpr = "TN"
    SUB32: gl.constexpr = BLOCK_N // 32
    N_TOTAL: gl.constexpr = 7168
    K_TOTAL: gl.constexpr = 7168

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    if GROUPED:
        # Keep each token tile together and assign consecutive columns per XCC.
        N_TILES: gl.constexpr = 7168 // BLOCK_N
        pid_m = pid // N_TILES
        tile = pid % N_TILES
        pid_n = (tile % 8) * (N_TILES // 8) + tile // 8
    else:
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m

    a_base = a_ptr + (pid_m * BLOCK_M).to(gl.int64) * K_TOTAL
    b_base = b_ptr + (pid_n * BLOCK_N).to(gl.int64) * K_TOTAL

    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_base,
        shape=(M - pid_m * BLOCK_M, K_TOTAL),
        strides=(K_TOTAL, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SHARED_LAYOUT_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_base,
        shape=(N_TOTAL - pid_n * BLOCK_N, K_TOTAL),
        strides=(K_TOTAL, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SHARED_LAYOUT_B,
    )
    a_buffer = gl.allocate_shared_memory(
        gl.bfloat16, shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K], layout=SHARED_LAYOUT_A
    )
    b_buffer = gl.allocate_shared_memory(
        gl.bfloat16, shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K], layout=SHARED_LAYOUT_B
    )
    acc = gl.zeros((KS, BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
    num_k_tiles: gl.constexpr = K_TOTAL // BLOCK_K

    if NUM_BUFFERS >= 5:
        PRO: gl.constexpr = NUM_BUFFERS - 2 + NUM_BUFFERS % 2
        num_stages: gl.constexpr = (
            num_k_tiles + num_k_tiles % 2
            if num_k_tiles + num_k_tiles % 2 > PRO
            else PRO
        )
        num_steps: gl.constexpr = (num_stages - PRO) // 2

        for stage in gl.static_range(PRO):
            a_desc, b_desc = _cluster_issue_stage(
                a_desc, b_desc, a_buffer, b_buffer, stage, LAYOUT, True
            )
        gl.amd.gfx1250.tdm.async_wait((PRO - 2) * 2)
        x = _cluster_read_stages(
            a_buffer, b_buffer, 0, LAYOUT, OPERAND_LAYOUT_A, OPERAND_LAYOUT_B
        )
        if num_steps % 2 == 1:
            a_desc, b_desc, x, acc = _cluster_two_stage_step(
                a_desc, b_desc, a_buffer, b_buffer, x, acc, 0, LAYOUT, False
            )
        n_pairs: gl.constexpr = num_steps // 2 - 1 if num_steps // 2 > 1 else 0
        for i in range(n_pairs):
            j = num_steps % 2 + 2 * i
            a_desc, b_desc, y, acc = _cluster_two_stage_step(
                a_desc, b_desc, a_buffer, b_buffer, x, acc, j, LAYOUT, False
            )
            a_desc, b_desc, x, acc = _cluster_two_stage_step(
                a_desc, b_desc, a_buffer, b_buffer, y, acc, j + 1, LAYOUT, False
            )
        if num_steps >= 2:
            a_desc, b_desc, y, acc = _cluster_two_stage_step(
                a_desc, b_desc, a_buffer, b_buffer, x, acc, num_steps - 2, LAYOUT, False
            )
            a_desc, b_desc, x, acc = _cluster_two_stage_step(
                a_desc, b_desc, a_buffer, b_buffer, y, acc, num_steps - 1, LAYOUT, True
            )
        for q in gl.static_range(PRO // 2 - 1):
            gl.amd.gfx1250.tdm.async_wait((PRO - 4 - 2 * q) * 2)
            y = _cluster_read_stages(
                a_buffer,
                b_buffer,
                2 * (num_steps + q + 1),
                LAYOUT,
                OPERAND_LAYOUT_A,
                OPERAND_LAYOUT_B,
            )
            acc = gl.amd.gfx1250.wmma(x[0], x[1], acc)
            acc = gl.amd.gfx1250.wmma(x[2], x[3], acc)
            x = y
        acc = gl.amd.gfx1250.wmma(x[0], x[1], acc)
        acc = gl.amd.gfx1250.wmma(x[2], x[3], acc)
    else:
        for stage in gl.static_range(NUM_BUFFERS - 1):
            k0 = stage * BLOCK_K
            gl.amd.gfx1250.tdm.async_load(a_desc, [0, k0], a_buffer.index(stage))
            gl.amd.gfx1250.tdm.async_load(b_desc, [0, k0], b_buffer.index(stage))
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
        gl.barrier()
        a0 = _cluster_load_a(a_buffer, 0, LAYOUT, OPERAND_LAYOUT_A)
        b0 = _cluster_load_b(b_buffer, 0, LAYOUT, OPERAND_LAYOUT_B)
        for kt in range(num_k_tiles - (NUM_BUFFERS - 1)):
            ld_stage = kt + (NUM_BUFFERS - 1)
            k0 = ld_stage * BLOCK_K
            gl.amd.gfx1250.tdm.async_load(
                a_desc, [0, k0], a_buffer.index(ld_stage % NUM_BUFFERS)
            )
            gl.amd.gfx1250.tdm.async_load(
                b_desc, [0, k0], b_buffer.index(ld_stage % NUM_BUFFERS)
            )
            acc = gl.amd.gfx1250.wmma(a0, b0, acc)
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)
            gl.barrier()
            a0 = _cluster_load_a(
                a_buffer, (kt + 1) % NUM_BUFFERS, LAYOUT, OPERAND_LAYOUT_A
            )
            b0 = _cluster_load_b(
                b_buffer, (kt + 1) % NUM_BUFFERS, LAYOUT, OPERAND_LAYOUT_B
            )
        for rem in gl.static_range(NUM_BUFFERS - 2):
            acc = gl.amd.gfx1250.wmma(a0, b0, acc)
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 3 - rem) * 2)
            gl.barrier()
            slot = (num_k_tiles - (NUM_BUFFERS - 2) + rem) % NUM_BUFFERS
            a0 = _cluster_load_a(a_buffer, slot, LAYOUT, OPERAND_LAYOUT_A)
            b0 = _cluster_load_b(b_buffer, slot, LAYOUT, OPERAND_LAYOUT_B)
        acc = gl.amd.gfx1250.wmma(a0, b0, acc)

    gl.barrier()
    red = gl.allocate_shared_memory(gl.float32, [KS, BLOCK_M, BLOCK_N], RED_SMEM)
    red.store(acc)
    gl.barrier()

    for sub in gl.static_range(SUB32):
        _emit_silu_16(
            red,
            sub * 32,
            out_ptr,
            pid_m,
            (pid_n * SUB32 + sub) * 16,
            M,
            BLOCK_M,
            SILU_RED_REG,
        )


def _gate_up_config(M: int) -> tuple[int, int, int, int, int]:
    # (BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, num_warps)
    if M <= 16:
        return (16, 32, 512, 4, 2)
    if M <= 32:
        return (32, 32, 512, 4, 4)
    if M <= 64:
        return (64, 32, 512, 3, 8)
    return (64, 64, 256, 4, 4)


def gate_up_silu_tdm(
    x_norm: torch.Tensor,
    w_gate_up_ilv: torch.Tensor,
    out: torch.Tensor,
    cfg: tuple[int, int, int, int, int] | None = None,
    warmup_only: bool = False,
):
    assert x_norm.is_cuda and x_norm.data_ptr() != 0 and w_gate_up_ilv.data_ptr() != 0
    assert x_norm.is_contiguous() and out.is_contiguous()
    M = x_norm.shape[0]
    BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, num_warps = cfg or _gate_up_config(M)
    (
        shared_a,
        shared_b,
        wmma_layout,
        operand_a,
        operand_b,
        red_smem,
        _red_reg,
        silu_red_reg,
    ) = _gate_up_layouts(BLOCK_M, BLOCK_N, BLOCK_K, num_warps)
    w_t = w_gate_up_ilv.T
    grid = (triton.cdiv(M, BLOCK_M) * ((2 * INTER) // BLOCK_N),)
    args = (x_norm, w_t, out, M)
    kwargs = dict(
        GROUPED=(
            cfg is None
            and 1 <= M <= 48
            and (2 * INTER) % (8 * BLOCK_N) == 0
        ),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        NUM_BUFFERS=NUM_BUFFERS,
        SHARED_LAYOUT_A=shared_a,
        SHARED_LAYOUT_B=shared_b,
        WMMA_LAYOUT=wmma_layout,
        OPERAND_LAYOUT_A=operand_a,
        OPERAND_LAYOUT_B=operand_b,
        RED_SMEM=red_smem,
        SILU_RED_REG=silu_red_reg,
        num_warps=num_warps,
        waves_per_eu=1,
    )
    if warmup_only:
        return _gate_up_silu_tdm_kernel.warmup(*args, grid=grid, **kwargs)
    _gate_up_silu_tdm_kernel[grid](*args, **kwargs)
