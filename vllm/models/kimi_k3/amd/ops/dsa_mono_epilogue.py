# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 Gluon TDM + WMMA fused DSA epilogue (`W_UV` batched GEMM + sigmoid gate)."""

import functools

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

_LOG2E_SIG = gl.constexpr(1.44269504089)  # matches aiter _sigmoid_exp2 bit-for-bit


@functools.cache
def _vup_gate_layouts(bm: int, bn: int, bk: int, layout: str, nw: int):
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
        create_shared_layouts,
        create_wmma_layouts,
    )

    wmma_l, op_a, op_b = create_wmma_layouts(nw)
    sh_a, sh_b = create_shared_layouts(bm, bn, bk, layout, 16)
    return wmma_l, op_a, op_b, sh_a, sh_b


@gluon.jit
def _dsa_vup_gate_tdm_kernel(
    a_ptr,  # [H, M, K] bf16 (att.transpose(0, 1))
    b_ptr,  # [H, K, N] bf16 (w_uv)
    gate_ptr,  # [M, H * N] bf16
    out_ptr,  # [M, H * N] bf16
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_gm,
    stride_om,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    LAYOUT: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    num_warps: gl.constexpr,
    waves_per_eu: gl.constexpr,
):
    batch_id = gl.program_id(axis=0)
    pid = gl.program_id(axis=1)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    a_base = a_ptr + batch_id * stride_ab + pid_m * BLOCK_M * stride_am
    b_base = b_ptr + batch_id * stride_bb + pid_n * BLOCK_N * stride_bn

    if LAYOUT[0] == "T":
        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(M - pid_m * BLOCK_M, K),
            strides=(stride_am, 1),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_A,
        )
        a_buffer = gl.allocate_shared_memory(
            a_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K],
            layout=SHARED_LAYOUT_A,
        )
    else:
        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(K, M - pid_m * BLOCK_M),
            strides=(stride_ak, 1),
            block_shape=(BLOCK_K, BLOCK_M),
            layout=SHARED_LAYOUT_A,
        )
        a_buffer = gl.allocate_shared_memory(
            a_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_K, BLOCK_M],
            layout=SHARED_LAYOUT_A,
        )

    if LAYOUT[1] == "T":
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(K, N - pid_n * BLOCK_N),
            strides=(stride_bk, 1),
            block_shape=(BLOCK_K, BLOCK_N),
            layout=SHARED_LAYOUT_B,
        )
        b_buffer = gl.allocate_shared_memory(
            b_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_K, BLOCK_N],
            layout=SHARED_LAYOUT_B,
        )
    else:
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(N - pid_n * BLOCK_N, K),
            strides=(stride_bn, 1),
            block_shape=(BLOCK_N, BLOCK_K),
            layout=SHARED_LAYOUT_B,
        )
        b_buffer = gl.allocate_shared_memory(
            b_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K],
            layout=SHARED_LAYOUT_B,
        )

    load_idx = 0
    compute_idx = 0
    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
    NUM_K_TILES: gl.constexpr = K // BLOCK_K

    for _ in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )
        if LAYOUT[0] == "T":
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
        else:
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[BLOCK_K, 0]
            )
        if LAYOUT[1] == "T":
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[BLOCK_K, 0]
            )
        else:
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
        load_idx += 1

    for _ in gl.static_range(NUM_K_TILES - (NUM_BUFFERS - 1)):
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)
        if LAYOUT[0] == "T":
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
        else:
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[BLOCK_K, 0]
            )
        if LAYOUT[1] == "T":
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[BLOCK_K, 0]
            )
        else:
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
        load_idx += 1

        if LAYOUT[0] == "T":
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
            )
        else:
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_A,
            )
        if LAYOUT[1] == "T":
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_B
            )
        else:
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_B,
            )
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        compute_idx += 1

    # Issue gate load early so it overlaps the draining WMMA tiles
    offs_cm = pid_m * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT)
    )
    offs_cn = pid_n * BLOCK_N + gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(0, WMMA_LAYOUT)
    )
    mask_c = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    col_base = batch_id * N
    gate_offs = (offs_cm[:, None] * stride_gm + (col_base + offs_cn[None, :])).to(
        gl.int32
    )
    gate_val = gl.amd.cdna4.buffer_load(
        ptr=gate_ptr, offsets=gate_offs, mask=mask_c, other=0.0
    )

    for i in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - i) * 2)
        if LAYOUT[0] == "T":
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
            )
        else:
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_A,
            )
        if LAYOUT[1] == "T":
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_B
            )
        else:
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_B,
            )
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        compute_idx += 1

    # Round W_UV to bf16, then multiply by _sigmoid_exp2(gate) (bit-exact to prod)
    v_bf16 = acc.to(gl.bfloat16).to(gl.float32)
    g_f32 = gate_val.to(gl.float32)
    sig = 1.0 / (1.0 + gl.exp2(-(g_f32 * _LOG2E_SIG)))
    out_val = (v_bf16 * sig).to(gl.bfloat16)

    out_offs = (offs_cm[:, None] * stride_om + (col_base + offs_cn[None, :])).to(
        gl.int32
    )
    gl.amd.cdna4.buffer_store(out_val, ptr=out_ptr, offsets=out_offs, mask=mask_c)


def _vup_gate_cfg(M: int) -> tuple[int, int, int, int, int, int]:
    """(BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, num_warps, waves_per_eu)."""
    if M <= 1:
        return (16, 32, 256, 2, 2, 1)
    if M <= 4:
        return (16, 16, 256, 2, 1, 1)
    if M <= 8:
        return (16, 32, 256, 2, 2, 1)
    if M <= 32:
        return (16, 64, 256, 2, 2, 1)
    if M <= 64:
        return (32, 64, 256, 2, 4, 1)
    return (64, 64, 128, 4, 4, 2)


def dsa_vup_gate_tdm(
    att: torch.Tensor,
    w_uv: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    cfg: tuple[int, int, int, int, int, int] | None = None,
) -> torch.Tensor:
    """out[M, H*V] = bf16(att @ W_UV) * sigmoid(gate) via Gluon TDM+WMMA."""
    M, H, K = att.shape
    N = w_uv.shape[2]
    assert att.dtype == torch.bfloat16 and w_uv.dtype == torch.bfloat16
    assert gate.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
    assert att.stride(2) == 1 and gate.stride(1) == 1 and out.stride(1) == 1
    assert all(t.data_ptr() != 0 for t in (att, w_uv, gate, out)), "null device pointer"

    xq = att.transpose(0, 1)  # [H, M, K]
    wq = w_uv  # [H, K, N]
    layout = ("T" if xq.stride(2) == 1 else "N") + ("T" if wq.stride(2) == 1 else "N")

    bm, bn, bk, nbuf, nw, wpe = cfg if cfg is not None else _vup_gate_cfg(M)
    nbuf = min(nbuf, K // bk)
    wmma_l, op_a, op_b, sh_a, sh_b = _vup_gate_layouts(bm, bn, bk, layout, nw)

    grid = (H, triton.cdiv(M, bm) * triton.cdiv(N, bn))
    _dsa_vup_gate_tdm_kernel[grid](
        xq,
        wq,
        gate,
        out,
        M,
        N,
        K,
        xq.stride(0),
        xq.stride(1),
        xq.stride(2),
        wq.stride(0),
        wq.stride(1),
        wq.stride(2),
        gate.stride(0),
        out.stride(0),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        NUM_BUFFERS=nbuf,
        LAYOUT=layout,
        SHARED_LAYOUT_A=sh_a,
        SHARED_LAYOUT_B=sh_b,
        WMMA_LAYOUT=wmma_l,
        OPERAND_LAYOUT_A=op_a,
        OPERAND_LAYOUT_B=op_b,
        num_warps=nw,
        waves_per_eu=wpe,
    )
    return out
