# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# SPDX-License-Identifier: MIT

"""BF16 GEMM that sends each finished tile while it computes the next one. Used by
`owned_matrix_gfx1250`."""

import triton.experimental.gluon.language as gl
from triton.experimental import gluon

mover = gl.amd.gfx1250.tdm
to_registers = gl.amd.cdna4.async_copy.load_shared_relaxed
sender = gl.amd.gfx1250.async_copy


@gluon.jit
def _settle(any_scalar, num_warps: gl.constexpr):
    each: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    gl.inline_asm_elementwise(
        "s_wait_alu depctr_vm_vsrc(0)\n\tv_mov_b32_e32 $0, 0\n\t"
        "s_wait_alu depctr_va_vdst(0)\n\ts_mov_b32 exec_lo, 0x3f\n\tds_or_b32 $0, $0\n\t"
        "s_mov_b32 exec_lo, -1\n\ts_wait_dscnt 0x0\n\ts_wait_alu depctr_vm_vsrc(0)",
        "=&v,s",
        args=[gl.full((32 * num_warps,), any_scalar, gl.int32, layout=each)],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _send(
    tile_ptr,
    pieces,
    i,
    ROWS: gl.constexpr,
    COLUMNS: gl.constexpr,
    STRIDE: gl.constexpr,
    LAYOUT: gl.constexpr,
    CACHE: gl.constexpr,
):
    rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LAYOUT))
    columns = gl.arange(0, COLUMNS, layout=gl.SliceLayout(0, LAYOUT))
    to = tile_ptr + i * ROWS * STRIDE + (rows[:, None] * STRIDE + columns[None, :])
    sender.shared_to_global(to, pieces.index(i), cache_modifier=CACHE)
    sender.commit_group()


@gluon.jit
def _next_block(
    a_desc,
    b_desc,
    a_mem,
    b_mem,
    at,
    BLOCK_K: gl.constexpr,
    BUFFERS: gl.constexpr,
):
    mover.async_load(a_desc, None, a_mem.index((at + BUFFERS - 1) % BUFFERS))
    mover.async_load(b_desc, None, b_mem.index((at + BUFFERS - 1) % BUFFERS))
    a_desc = mover.update_tensor_descriptor(a_desc, add_offsets=[0, BLOCK_K])
    b_desc = mover.update_tensor_descriptor(b_desc, add_offsets=[0, BLOCK_K])
    return a_desc, b_desc


@gluon.jit(do_not_specialize=["first", "share", "tokens", "tiles"])
def owned_matrix_kernel(
    a_ptr,
    b_ptr,
    c0_ptr,
    c1_ptr,
    c2_ptr,
    c3_ptr,
    first,
    share,
    tokens,
    tiles,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    BUFFERS: gl.constexpr,
    PARTS: gl.constexpr,
    FIRST: gl.constexpr,
    GROUPS: gl.constexpr,
    CACHE: gl.constexpr,
    A_LAYOUT: gl.constexpr,
    B_LAYOUT: gl.constexpr,
    C_LAYOUT: gl.constexpr,
    PIECE_LAYOUT: gl.constexpr,
    SEND_LAYOUT: gl.constexpr,
    WARP_BASES: gl.constexpr,
    num_warps: gl.constexpr,
):
    """A[tokens, K] @ B[N, K].T."""
    AHEAD: gl.constexpr = BUFFERS - 1
    ROWS: gl.constexpr = BLOCK_M // PARTS
    BLOCKS: gl.constexpr = K // BLOCK_K
    FAR: gl.constexpr = 1 << 20
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=WARP_BASES, instr_shape=[16, 16, 32]
    )
    A: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=WMMA, k_width=8)
    B: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=WMMA, k_width=8)
    dtype: gl.constexpr = a_ptr.type.element_ty
    a_mem = gl.allocate_shared_memory(dtype, [BUFFERS, BLOCK_M, BLOCK_K], A_LAYOUT)
    b_mem = gl.allocate_shared_memory(dtype, [BUFFERS, BLOCK_N, BLOCK_K], B_LAYOUT)
    c_mem = gl.allocate_shared_memory(dtype, [BLOCK_M, BLOCK_N], C_LAYOUT)
    pieces = c_mem.reinterpret(shape=[PARTS, ROWS, BLOCK_N], layout=PIECE_LAYOUT)

    high = (share + BLOCK_M - 1) // BLOCK_M
    each = high * (N // BLOCK_N)
    done_ptr = c0_ptr
    for tile in range(gl.program_id(axis=0), tiles, GROUPS):
        d = tile // each
        t = tile % each
        if d < 3:
            d = (d + t) % 3
        row = t % high * BLOCK_M
        column = t // high * BLOCK_N
        a_row = (first + d) % 4 * share + row
        rows = gl.maximum(gl.minimum(share - row, tokens - a_row), 0)
        a_desc = mover.make_tensor_descriptor(
            base=a_ptr + a_row.to(gl.int64) * K,
            shape=(rows, FAR),
            strides=(K, 1),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=A_LAYOUT,
        )
        b_desc = mover.make_tensor_descriptor(
            base=b_ptr + column.to(gl.int64) * K,
            shape=(BLOCK_N, FAR),
            strides=(K, 1),
            block_shape=(BLOCK_N, BLOCK_K),
            layout=B_LAYOUT,
        )
        for i in gl.static_range(AHEAD):
            a_desc, b_desc = _next_block(
                a_desc, b_desc, a_mem, b_mem, i - AHEAD + BUFFERS, BLOCK_K, BUFFERS
            )
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA)
        mover.async_wait((AHEAD - 1) * 2)
        a = to_registers(a_mem.index(0), A)
        b = to_registers(b_mem.index(0).permute([1, 0]), B)
        at = 0
        if tile >= GROUPS:
            for i in gl.static_range(FIRST):
                _send(done_ptr, pieces, i, ROWS, BLOCK_N, N, SEND_LAYOUT, CACHE)
            for _ in range(PARTS - FIRST):
                acc = gl.amd.gfx1250.wmma(a, b, acc)
                a_desc, b_desc = _next_block(a_desc, b_desc, a_mem, b_mem, at, BLOCK_K, BUFFERS)
                _send(done_ptr, pieces, at + FIRST, ROWS, BLOCK_N, N, SEND_LAYOUT, CACHE)
                mover.async_wait((AHEAD - 1) * 2)
                a = to_registers(a_mem.index((at + 1) % BUFFERS), A)
                b = to_registers(b_mem.index((at + 1) % BUFFERS).permute([1, 0]), B)
                at += 1
        for _ in range(BLOCKS - AHEAD - at):
            acc = gl.amd.gfx1250.wmma(a, b, acc)
            a_desc, b_desc = _next_block(a_desc, b_desc, a_mem, b_mem, at, BLOCK_K, BUFFERS)
            mover.async_wait((AHEAD - 1) * 2)
            a = to_registers(a_mem.index((at + 1) % BUFFERS), A)
            b = to_registers(b_mem.index((at + 1) % BUFFERS).permute([1, 0]), B)
            at += 1
        for i in gl.static_range(AHEAD - 1):
            mover.async_wait((AHEAD - 2 - i) * 2)
            next_a = to_registers(a_mem.index((at + 1) % BUFFERS), A)
            next_b = to_registers(b_mem.index((at + 1) % BUFFERS).permute([1, 0]), B)
            acc = gl.amd.gfx1250.wmma(a, b, acc)
            a = next_a
            b = next_b
            at += 1
        acc = gl.amd.gfx1250.wmma(a, b, acc)

        sender.wait_group(0)
        gl.barrier()
        c_mem.store(acc.to(dtype))
        _settle(tile, num_warps)
        gl.barrier()
        c_ptr = c3_ptr
        if d == 0:
            c_ptr = c0_ptr
        if d == 1:
            c_ptr = c1_ptr
        if d == 2:
            c_ptr = c2_ptr
        done_ptr = c_ptr + row.to(gl.int64) * N + column
    for i in gl.static_range(PARTS):
        _send(done_ptr, pieces, i, ROWS, BLOCK_N, N, SEND_LAYOUT, CACHE)
    sender.wait_group(0)


def constants(columns: int, inputs: int, slack: int = 5, cache: str = ".wt") -> dict:
    m, n, k, buffers, warps, parts = 256, 256, 32, 4, 4, 64
    pad = gl.PaddedSharedLayout.with_identity_for
    return {
        "N": columns,
        "K": inputs,
        "BLOCK_M": m,
        "BLOCK_N": n,
        "BLOCK_K": k,
        "BUFFERS": buffers,
        "PARTS": parts,
        "FIRST": parts - (inputs // k - (buffers - 1) - slack),
        "GROUPS": 256,
        "CACHE": cache,
        "A_LAYOUT": pad([[k, 8]], [m, k], [1, 0]),
        "B_LAYOUT": pad([[k, 8]], [n, k], [1, 0]),
        "C_LAYOUT": pad([[n, 8]], [m, n], [1, 0]),
        "PIECE_LAYOUT": pad([[n, 8]], [m // parts, n], [1, 0]),
        "SEND_LAYOUT": gl.BlockedLayout([1, 8], [1, 32], [warps, 1], [1, 0]),
        "WARP_BASES": ((0, 1), (1, 0)),
        "num_warps": warps,
    }
