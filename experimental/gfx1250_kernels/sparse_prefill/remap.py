import triton
import triton.language as tl
@triton.jit(do_not_specialize=["max_num_blocks_per_req", "workspace_rank_stride"])
def sparse_mla_index_remap_kernel(
    req_id_ptr,  # int32 [num_tokens]
    block_table_ptr,  # int32 [num_requests, max_num_blocks_per_req]
    token_indices_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    out_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    valid_count_ptr,  # int32 [num_tokens] - output valid count per row
    idx_mapping_ptr,  # int32 [num_requests] - block table row per request
    prefill_request_id_ptr,  # int32 [num_tokens], -1 for decode, >=0 for prefill
    workspace_starts_ptr,  # int32 [num_prefill_reqs+1] or nullptr
    workspace_rank_stride,  # rows per DCP rank of a gathered prefill workspace
    # shapes (compile-time where possible)
    max_num_blocks_per_req,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_STRIDE_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,  # tile width along columns
    NUM_TOPK_TOKENS: tl.constexpr,
    HAS_PREFILL: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr,
    COUNT_VALID: tl.constexpr,  # whether to count valid indices
    # BLOCK_N >= NUM_TOPK_TOKENS: one program owns the query, so its count
    # is an in-register reduction and needs no atomic.
    SINGLE_TILE: tl.constexpr,
    # When set, scatter valid slots to a contiguous prefix [0, valid_count) using
    # valid_count_ptr as an atomic slot allocator (DCP filtering leaves interior
    # -1 gaps; the trtllm-gen sparse kernel reads the first valid_count entries).
    # Requires COUNT_VALID; multi-tile output must be pre-filled with -1. The
    # prefix is unspecified (only the selected set matters).
    COMPACT_TO_FRONT: tl.constexpr,
    # DCP de-interleave: with DCP_SIZE == 1 these are an exact no-op
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    DCP_INTERLEAVE: tl.constexpr,
    # strides (in elements)
    bt_stride0,
    bt_stride1,
    ti_stride0,
    ti_stride1,
    out_stride0,
    out_stride1,
):
    # program_id(0) -> token_id (row)
    # program_id(1) -> tile index along columns
    token_id = tl.program_id(0)
    tile_id = tl.program_id(1)

    # Each program covers BLOCK_N consecutive columns
    indice_id = tile_id * BLOCK_N + tl.arange(0, BLOCK_N)

    # Load request id for this token (no mask: grid is exact)
    req = tl.load(req_id_ptr + token_id)
    if HAS_IDX_MAPPING:
        req = tl.maximum(tl.load(idx_mapping_ptr + req), 0)

    # Load token indices for this tile
    ti_ptr = token_indices_ptr + token_id * ti_stride0 + indice_id * ti_stride1
    tok = tl.load(ti_ptr, mask=indice_id < NUM_TOPK_TOKENS, other=-1)

    # Only token == -1 should propagate as -1
    is_invalid_tok = tok < 0
    is_prefill = False
    if HAS_PREFILL:
        prefill_req_id = tl.load(prefill_request_id_ptr + token_id)
        is_prefill = prefill_req_id >= 0

    # DCP de-interleave the global token id into this rank's local slot.
    # Tokens are interleaved in groups of DCP_INTERLEAVE across ranks. With
    # DCP_SIZE == 1 (and any interleave) owning_rank == 0 == DCP_RANK (never
    # remote) and local_idx == tok, so this reduces to the non-DCP path; with
    # DCP_INTERLEAVE == 1 it reduces to plain round-robin (tok % / // DCP_SIZE).
    owning_rank = (tok // DCP_INTERLEAVE) % DCP_SIZE
    is_remote = owning_rank != DCP_RANK
    local_idx = (
        tok // (DCP_SIZE * DCP_INTERLEAVE)
    ) * DCP_INTERLEAVE + tok % DCP_INTERLEAVE

    # Compute block id and in-block offset
    block_id = local_idx // BLOCK_SIZE
    inblock_off = local_idx % BLOCK_SIZE

    # Guard block_table access
    valid_block = (block_id < max_num_blocks_per_req) & (block_id >= 0)
    bt_ptr = block_table_ptr + req * bt_stride0 + block_id * bt_stride1
    is_invalid_tok |= ~valid_block | (is_remote & ~is_prefill)
    base = tl.load(bt_ptr, mask=valid_block & ~is_prefill & ~is_remote, other=0)
    out_val = base * BLOCK_STRIDE_ROWS + inblock_off

    # Override with prefill output if prefill is enabled
    if HAS_PREFILL:
        workspace_start = tl.load(
            workspace_starts_ptr + prefill_req_id, mask=is_prefill, other=0
        )
        # Under DCP the prefill workspace is the all-gather of every rank's
        # shard, rank-major. With DCP_SIZE == 1 this is workspace_start + tok.
        prefill_out = (
            owning_rank * workspace_rank_stride + workspace_start + local_idx
        )
        out_val = tl.where(is_prefill, prefill_out, out_val)
    out_val = tl.where(is_invalid_tok, -1, out_val)

    if COMPACT_TO_FRONT:
        # Scatter valid slots to a contiguous prefix. A per-tile exclusive prefix
        # sum gives each valid lane a distinct local offset; one atomic add of the
        # tile's valid count reserves a contiguous base across racing tiles. The
        # out buffer is pre-filled with -1, so unwritten tail slots stay -1.
        # With no racing tiles the base is 0 and the allocator becomes a store.
        is_valid = (~is_invalid_tok).to(tl.int32)
        local_offset = tl.cumsum(is_valid) - is_valid
        tile_valid_count = tl.sum(is_valid)
        if SINGLE_TILE:
            base = 0
            tl.store(valid_count_ptr + token_id, tile_valid_count)
        else:
            base = tl.atomic_add(valid_count_ptr + token_id, tile_valid_count)
        dest = base + local_offset
        out_ptr_dest = out_ptr + token_id * out_stride0 + dest * out_stride1
        tl.store(out_ptr_dest, out_val, mask=is_valid == 1)
        if SINGLE_TILE:
            # This program owns both the compacted prefix and its padding.
            # The stores are disjoint, so no separate initialization is needed.
            tl.store(
                out_ptr + token_id * out_stride0 + indice_id * out_stride1,
                -1,
                mask=(indice_id >= tile_valid_count)
                & (indice_id < NUM_TOPK_TOKENS),
            )
    else:
        # Store results in place (input column == output column).
        out_ptr_ij = out_ptr + token_id * out_stride0 + indice_id * out_stride1
        tl.store(out_ptr_ij, out_val, mask=indice_id < NUM_TOPK_TOKENS)

        # Accumulate the tile's valid count into the row total; a single tile's
        # reduction *is* the total.
        if COUNT_VALID:
            tile_valid_count = tl.sum((~is_invalid_tok).to(tl.int32))
            if SINGLE_TILE:
                tl.store(valid_count_ptr + token_id, tile_valid_count)
            else:
                tl.atomic_add(valid_count_ptr + token_id, tile_valid_count)

def apply(req,bt,tok,idx,counts,rank):
    assert req.shape==counts.shape==(7680,) and bt.shape==(1,32) and tok.shape==idx.shape==(7680,2048)
    assert all(t.is_contiguous() for t in (req,bt,tok,idx,counts))
    assert rank in (0,1,2,3)
    sparse_mla_index_remap_kernel[(7680,1)](
        req,bt,tok,idx,counts,None,None,None,0,32,
        BLOCK_SIZE=2560,BLOCK_STRIDE_ROWS=2560,BLOCK_N=2048,NUM_TOPK_TOKENS=2048,
        HAS_PREFILL=False,HAS_IDX_MAPPING=False,COUNT_VALID=True,SINGLE_TILE=True,
        COMPACT_TO_FRONT=True,DCP_SIZE=4,DCP_RANK=rank,DCP_INTERLEAVE=1,
        bt_stride0=32,bt_stride1=1,ti_stride0=2048,ti_stride1=1,out_stride0=2048,out_stride1=1,num_warps=8)
