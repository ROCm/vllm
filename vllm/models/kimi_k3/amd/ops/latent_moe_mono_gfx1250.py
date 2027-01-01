# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gluon/Triton hardware-TDM Latent-MoE monokernels for Kimi-K3.1 on gfx1250."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
    _cluster_issue_stage,
    _cluster_load_a,
    _cluster_load_b,
    _cluster_read_stages,
    _cluster_set_extents,
    _cluster_two_stage_step,
    create_cluster_layouts,
)
from triton.experimental import gluon

from vllm.logger import init_logger
from vllm.utils.torch_utils import LayerNameType, direct_register_custom_op

logger = init_logger(__name__)

H = 7168
LAT = 3584
NE = 896
TOPK = 16
SH_I = 1536
UP_N = 1792
FRONT_N = 2 * SH_I + NE + LAT
TAIL_FUSED_MAX_M = 32


def make_interleaved_front_weight(
    w_sgu: torch.Tensor, w_gate: torch.Tensor, w_down: torch.Tensor
) -> torch.Tensor:
    """Interleave w_sgu [3072, 7168] into 96 [gate16, up16] pairs + w_gate + w_down."""
    # Copies into one new tensor instead of torch.stack + torch.cat: the first large
    # torch.cat after loading the weights sometimes never returned at startup.
    n_gate = w_gate.shape[0]
    out = torch.empty(
        (2 * SH_I + n_gate + w_down.shape[0], H), dtype=w_sgu.dtype, device=w_sgu.device
    )
    w_sgu_ilv = out[: 2 * SH_I].view(SH_I // 16, 2, 16, H)
    w_sgu_ilv[:, 0].copy_(w_sgu[:SH_I].view(SH_I // 16, 16, H))
    w_sgu_ilv[:, 1].copy_(w_sgu[SH_I:].view(SH_I // 16, 16, H))
    out[2 * SH_I : 2 * SH_I + n_gate].copy_(w_gate)
    out[2 * SH_I + n_gate :].copy_(w_down)
    return out


def make_folded_up_weight(w_up: torch.Tensor, w_lnorm: torch.Tensor) -> torch.Tensor:
    """Fold static RMSNorm weight [3584] into up_proj shard [1792, 3584] in BF16."""
    return (w_up.float() * w_lnorm.float()[None, :]).to(torch.bfloat16).contiguous()


@functools.cache
def _front_layouts(BLOCK_M: int, BLOCK_N: int, BLOCK_K: int, num_warps: int):
    shared_a, shared_b, wmma_layout, operand_a, operand_b, red_smem, red_reg = (
        create_cluster_layouts(BLOCK_M, BLOCK_N, BLOCK_K, "TN", num_warps, 1, 1, 16)
    )
    situ_red_reg = gl.BlockedLayout(
        [num_warps, 1, 2], [1, 4, 8], [1, num_warps, 1], [2, 1, 0]
    )
    quant_red_reg = gl.BlockedLayout(
        [num_warps, 1, 4], [1, 4, 8], [1, num_warps, 1], [2, 1, 0]
    )
    return (
        shared_a,
        shared_b,
        wmma_layout,
        operand_a,
        operand_b,
        red_smem,
        red_reg,
        situ_red_reg,
        quant_red_reg,
    )


@gluon.jit
def _emit_situ_16(
    red,
    slice_col: gl.constexpr,
    sh_act_ptr,
    pid_m,
    out_col0,
    M,
    stride_sh_m,
    BLOCK_M: gl.constexpr,
    SITU_RED_REG: gl.constexpr,
):
    g = gl.sum(red.slice(slice_col, 16, 2).load(SITU_RED_REG), axis=0)
    u = gl.sum(red.slice(slice_col + 16, 16, 2).load(SITU_RED_REG), axis=0)
    g = g.to(gl.bfloat16).to(gl.float32)
    u = u.to(gl.bfloat16).to(gl.float32)
    g_sig = 1.0 / (1.0 + gl.exp2(-(g * 1.44269504089)))
    g_tanh = 2.0 / (1.0 + gl.exp2(-(g * (0.5 * 1.44269504089)))) - 1.0
    u_tanh = 2.0 / (1.0 + gl.exp2(-(u * (0.08 * 1.44269504089)))) - 1.0
    res = ((4.0 * g_tanh * g_sig) * (25.0 * u_tanh)).to(gl.bfloat16)

    SITU_OUT_LAYOUT: gl.constexpr = gl.SliceLayout(0, SITU_RED_REG)
    om = pid_m * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, SITU_OUT_LAYOUT)
    )
    on = gl.arange(0, 16, layout=gl.SliceLayout(0, SITU_OUT_LAYOUT))
    gl.store(
        sh_act_ptr + om[:, None].to(gl.int64) * stride_sh_m + out_col0 + on[None, :],
        res,
        mask=om[:, None] < M,
    )


@gluon.jit
def _emit_mxfp8_32(
    red,
    slice_col: gl.constexpr,
    xq_ptr,
    xs_ptr,
    pid_m,
    blk_idx,
    M,
    stride_xq_m,
    stride_xs_m,
    BLOCK_M: gl.constexpr,
    QUANT_RED_REG: gl.constexpr,
):
    out_q = gl.sum(red.slice(slice_col, 32, 2).load(QUANT_RED_REG), axis=0)
    hf = out_q.to(gl.bfloat16).to(gl.float32)
    amax = gl.max(gl.abs(hf), axis=1)
    ai = (amax.to(gl.int32, bitcast=True) + 0x200000).to(
        gl.uint32, bitcast=True
    ) & 0xFF800000
    su = gl.floor(gl.log2(ai.to(gl.float32, bitcast=True))) - 8.0
    su = gl.minimum(gl.maximum(su, -127.0), 127.0)
    qs = gl.exp2(-su)
    q_val = (hf * qs[:, None]).to(xq_ptr.type.element_ty)
    q_sc = (su.to(gl.int32) + 127).to(gl.uint8)

    OUT_LAYOUT_Q: gl.constexpr = gl.SliceLayout(0, QUANT_RED_REG)
    om = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, OUT_LAYOUT_Q))
    on = gl.arange(0, 32, layout=gl.SliceLayout(0, OUT_LAYOUT_Q))
    gl.store(
        xq_ptr + om[:, None].to(gl.int64) * stride_xq_m + blk_idx * 32 + on[None, :],
        q_val,
        mask=om[:, None] < M,
    )
    gl.store(
        xs_ptr + om.to(gl.int64) * stride_xs_m + blk_idx,
        q_sc,
        mask=om < M,
    )


@gluon.jit
def _kimi_k31_fused_front_kernel(
    a_ptr,
    b_ptr,
    sh_act_ptr,
    rlog_ptr,
    xq_ptr,
    xs_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_sh_m,
    stride_rl_m,
    stride_xq_m,
    stride_xs_m,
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
    RED_REG: gl.constexpr,
    SITU_RED_REG: gl.constexpr,
    QUANT_RED_REG: gl.constexpr,
    SHARED_TILES: gl.constexpr,
    ROUTER_TILES: gl.constexpr,
):
    gl.static_assert(BLOCK_N == 32 or BLOCK_N == 64, "BLOCK_N must be 32 or 64")
    PRO: gl.constexpr = NUM_BUFFERS - 2 + NUM_BUFFERS % 2
    gl.static_assert(NUM_BUFFERS >= 5, "NUM_BUFFERS must be >= 5")
    KS: gl.constexpr = gl.num_warps()
    LAYOUT: gl.constexpr = "TN"
    SUB32: gl.constexpr = BLOCK_N // 32

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    a_base = a_ptr + (pid_m * BLOCK_M).to(gl.int64) * stride_am
    b_base = b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_bn

    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_base,
        shape=(M - pid_m * BLOCK_M, K),
        strides=(stride_am, stride_ak),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SHARED_LAYOUT_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_base,
        shape=(N - pid_n * BLOCK_N, K),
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

    num_k_tiles = gl.cdiv(K, BLOCK_K)
    num_stages = gl.maximum(num_k_tiles + num_k_tiles % 2, PRO)
    num_steps = (num_stages - PRO) // 2

    for stage in gl.static_range(PRO):
        a_desc, b_desc = _cluster_issue_stage(
            a_desc, b_desc, a_buffer, b_buffer, stage, LAYOUT, True
        )
    gl.amd.gfx1250.tdm.async_wait((PRO - 2) * 2)
    x = _cluster_read_stages(
        a_buffer, b_buffer, 0, LAYOUT, OPERAND_LAYOUT_A, OPERAND_LAYOUT_B
    )
    acc = gl.zeros((KS, BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    m_rem = M - pid_m * BLOCK_M
    n_rem = N - pid_n * BLOCK_N
    k_rem = gl.maximum(K - (num_stages - 2) * BLOCK_K, 0)
    if num_steps % 2 == 1:
        if num_steps == 1:
            a_desc, b_desc = _cluster_set_extents(
                a_desc, b_desc, m_rem, n_rem, k_rem, LAYOUT
            )
            a_desc, b_desc, x, acc = _cluster_two_stage_step(
                a_desc, b_desc, a_buffer, b_buffer, x, acc, 0, LAYOUT, True
            )
        else:
            a_desc, b_desc, x, acc = _cluster_two_stage_step(
                a_desc, b_desc, a_buffer, b_buffer, x, acc, 0, LAYOUT, False
            )
    for i in range(gl.maximum(num_steps // 2 - 1, 0)):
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
        a_desc, b_desc = _cluster_set_extents(
            a_desc, b_desc, m_rem, n_rem, k_rem, LAYOUT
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

    gl.barrier()
    red = gl.allocate_shared_memory(gl.float32, [KS, BLOCK_M, BLOCK_N], RED_SMEM)
    red.store(acc)
    gl.barrier()

    if pid_n < SHARED_TILES:
        for sub in gl.static_range(SUB32):
            _emit_situ_16(
                red,
                sub * 32,
                sh_act_ptr,
                pid_m,
                (pid_n * SUB32 + sub) * 16,
                M,
                stride_sh_m,
                BLOCK_M,
                SITU_RED_REG,
            )
    elif pid_n < SHARED_TILES + ROUTER_TILES:
        out_r = gl.sum(red.load(RED_REG), axis=0)
        OUT_LAYOUT_R: gl.constexpr = gl.SliceLayout(0, RED_REG)
        om_r = pid_m * BLOCK_M + gl.arange(
            0, BLOCK_M, layout=gl.SliceLayout(1, OUT_LAYOUT_R)
        )
        on_r = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, OUT_LAYOUT_R))
        col0_r = (pid_n - SHARED_TILES) * BLOCK_N
        gl.store(
            rlog_ptr
            + om_r[:, None].to(gl.int64) * stride_rl_m
            + col0_r
            + on_r[None, :],
            out_r,
            mask=om_r[:, None] < M,
        )
    else:
        blk_base = (pid_n - (SHARED_TILES + ROUTER_TILES)) * SUB32
        for sub in gl.static_range(SUB32):
            _emit_mxfp8_32(
                red,
                sub * 32,
                xq_ptr,
                xs_ptr,
                pid_m,
                blk_base + sub,
                M,
                stride_xq_m,
                stride_xs_m,
                BLOCK_M,
                QUANT_RED_REG,
            )


def _front_config(M: int) -> tuple[int, int, int, int, int, int]:
    if M <= 16:
        return (16, 32, 256, 10, 4, 0)
    if M <= 32:
        return (32, 32, 256, 9, 8, 0)
    if M <= 64:
        return (64, 32, 128, 9, 8, 0)
    return (128, 32, 128, 7, 8, 0)


def fused_front_tdm(
    x: torch.Tensor,
    w_front_ilv: torch.Tensor,
    warmup_only: bool = False,
):
    assert x.is_cuda and x.data_ptr() != 0 and w_front_ilv.data_ptr() != 0
    M, K = x.shape
    N, _ = w_front_ilv.shape
    BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, num_warps, waves_per_eu = _front_config(M)
    (
        shared_a,
        shared_b,
        wmma_layout,
        operand_a,
        operand_b,
        red_smem,
        red_reg,
        situ_red_reg,
        quant_red_reg,
    ) = _front_layouts(BLOCK_M, BLOCK_N, BLOCK_K, num_warps)

    sh_act = torch.empty((M, SH_I), dtype=torch.bfloat16, device=x.device)
    rlog = torch.empty((M, NE), dtype=torch.float32, device=x.device)
    xq = torch.empty((M, LAT), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((M, LAT // 32), dtype=torch.uint8, device=x.device)

    w_t = w_front_ilv.T
    grid = (triton.cdiv(M, BLOCK_M) * (N // BLOCK_N),)
    args = (
        x,
        w_t,
        sh_act,
        rlog,
        xq,
        xs,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w_t.stride(0),
        w_t.stride(1),
        sh_act.stride(0),
        rlog.stride(0),
        xq.stride(0),
        xs.stride(0),
    )
    kwargs = dict(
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
        RED_REG=red_reg,
        SITU_RED_REG=situ_red_reg,
        QUANT_RED_REG=quant_red_reg,
        SHARED_TILES=(2 * SH_I) // BLOCK_N,
        ROUTER_TILES=NE // BLOCK_N,
        num_warps=num_warps,
        num_ctas=1,
        waves_per_eu=waves_per_eu,
    )
    if warmup_only:
        return _kimi_k31_fused_front_kernel.warmup(*args, grid=grid, **kwargs)
    _kimi_k31_fused_front_kernel[grid](*args, **kwargs)
    return sh_act, rlog, xq, xs


@triton.jit
def _kimi_k31_fast_combine_kernel(
    y2_ptr,
    scatter_ptr,
    out_ptr,
    stride_y2_m,
    stride_out_m,
    BLOCK_N: tl.constexpr,
    TOPK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    n_groups: tl.constexpr = 3584 // BLOCK_N
    t = pid // n_groups
    cg = pid - t * n_groups
    offs_n = cg * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    s_base = scatter_ptr + t * TOPK_K
    for k in tl.static_range(TOPK_K):
        r = tl.load(s_base + k).to(tl.int64)
        v = tl.load(y2_ptr + r * stride_y2_m + offs_n).to(tl.float32)
        acc += v
    tl.store(out_ptr + t.to(tl.int64) * stride_out_m + offs_n, acc.to(tl.bfloat16))


def fast_combine_triton(
    y2: torch.Tensor,
    scatter_indx: torch.Tensor,
    out: torch.Tensor | None = None,
    warmup_only: bool = False,
):
    assert y2.is_cuda and y2.data_ptr() != 0 and scatter_indx.data_ptr() != 0
    T = (
        scatter_indx.shape[0] // TOPK
        if scatter_indx.ndim == 1
        else scatter_indx.shape[0]
    )
    if out is None:
        out = torch.empty((T, LAT), dtype=torch.bfloat16, device=y2.device)
    else:
        assert out.is_cuda and out.data_ptr() != 0
    grid = (T * (LAT // 128),)
    args = (y2, scatter_indx, out, y2.stride(0), out.stride(0))
    kwargs = dict(BLOCK_N=128, TOPK_K=TOPK, num_warps=1)
    if warmup_only:
        return _kimi_k31_fast_combine_kernel.warmup(*args, grid=grid, **kwargs)
    _kimi_k31_fast_combine_kernel[grid](*args, **kwargs)
    return out


@functools.cache
def _tail_layouts(
    BLOCK_M: int, BLOCK_N_SH: int, BLOCK_N_SD: int, BLOCK_K: int, num_warps: int
):
    shared_a, shared_b_sh, wmma_sh, op_a_sh, op_b_sh, red_smem_sh, red_reg_sh = (
        create_cluster_layouts(BLOCK_M, BLOCK_N_SH, BLOCK_K, "TN", num_warps, 1, 1, 16)
    )
    _, shared_b_sd, wmma_sd, op_a_sd, op_b_sd, red_smem_sd, red_reg_sd = (
        create_cluster_layouts(BLOCK_M, BLOCK_N_SD, BLOCK_K, "TN", num_warps, 1, 1, 16)
    )
    rstd_layout = gl.BlockedLayout([1, 16], [1, 32], [num_warps, 1], [1, 0])
    return (
        shared_a,
        shared_b_sh,
        wmma_sh,
        op_a_sh,
        op_b_sh,
        red_smem_sh,
        red_reg_sh,
        shared_b_sd,
        wmma_sd,
        op_a_sd,
        op_b_sd,
        red_smem_sd,
        red_reg_sd,
        rstd_layout,
    )


@gluon.jit
def _kimi_k31_fused_tail_kernel(
    sh_act_ptr,
    w_sdown_ptr,
    lat_ptr,
    w_up_eff_ptr,
    out_ptr,
    M,
    shard_start,
    norm_eps,
    stride_sh_m,
    stride_wsd_k,
    stride_wsd_n,
    stride_lat_m,
    stride_wup_k,
    stride_wup_n,
    stride_out_m,
    BLOCK_M: gl.constexpr,
    BLOCK_N_SH: gl.constexpr,
    BLOCK_N_SD: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUF_SH: gl.constexpr,
    NUM_BUF_NS: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B_SH: gl.constexpr,
    WMMA_LAYOUT_SH: gl.constexpr,
    OPERAND_LAYOUT_A_SH: gl.constexpr,
    OPERAND_LAYOUT_B_SH: gl.constexpr,
    RED_SMEM_SH: gl.constexpr,
    RED_REG_SH: gl.constexpr,
    SHARED_LAYOUT_B_SD: gl.constexpr,
    WMMA_LAYOUT_SD: gl.constexpr,
    OPERAND_LAYOUT_A_SD: gl.constexpr,
    OPERAND_LAYOUT_B_SD: gl.constexpr,
    RED_SMEM_SD: gl.constexpr,
    RED_REG_SD: gl.constexpr,
    RSTD_LAYOUT: gl.constexpr,
    N_SHARD_TILES: gl.constexpr,
):
    """Overlapped pure-TDM heterogeneous tail (0 cross-CTA barriers, 0 atomics)."""
    KS: gl.constexpr = gl.num_warps()
    K_SD: gl.constexpr = 1536
    K_UP: gl.constexpr = 3584
    SD_TILES: gl.constexpr = K_SD // BLOCK_K
    LAYOUT: gl.constexpr = "TN"
    gl.static_assert(BLOCK_K == 512, "fused tail requires BLOCK_K == 512")

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    m_off = pid_m * BLOCK_M
    m_rem = M - m_off

    if pid_n < N_SHARD_TILES:
        col_out = shard_start + pid_n * BLOCK_N_SH
        col_up = pid_n * BLOCK_N_SH

        a_sd = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=sh_act_ptr + m_off.to(gl.int64) * stride_sh_m,
            shape=(m_rem, K_SD),
            strides=(stride_sh_m, 1),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_A,
        )
        b_sd = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=w_sdown_ptr + col_out.to(gl.int64) * stride_wsd_n,
            shape=(BLOCK_N_SH, K_SD),
            strides=(stride_wsd_n, stride_wsd_k),
            block_shape=(BLOCK_N_SH, BLOCK_K),
            layout=SHARED_LAYOUT_B_SH,
        )
        a_up = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=lat_ptr + m_off.to(gl.int64) * stride_lat_m,
            shape=(m_rem, K_UP),
            strides=(stride_lat_m, 1),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_A,
        )
        b_up = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=w_up_eff_ptr + col_up.to(gl.int64) * stride_wup_n,
            shape=(BLOCK_N_SH, K_UP),
            strides=(stride_wup_n, stride_wup_k),
            block_shape=(BLOCK_N_SH, BLOCK_K),
            layout=SHARED_LAYOUT_B_SH,
        )

        a_buf = gl.allocate_shared_memory(
            gl.bfloat16, shape=[NUM_BUF_SH, BLOCK_M, BLOCK_K], layout=SHARED_LAYOUT_A
        )
        b_buf = gl.allocate_shared_memory(
            gl.bfloat16,
            shape=[NUM_BUF_SH, BLOCK_N_SH, BLOCK_K],
            layout=SHARED_LAYOUT_B_SH,
        )

        if NUM_BUF_SH == 7:
            for s in gl.static_range(3):
                a_sd, b_sd = _cluster_issue_stage(
                    a_sd, b_sd, a_buf, b_buf, s, LAYOUT, False
                )
            for u in gl.static_range(4):
                a_up, b_up = _cluster_issue_stage(
                    a_up, b_up, a_buf, b_buf, 3 + u, LAYOUT, False
                )

            r_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, RSTD_LAYOUT))
            r_k = gl.arange(0, 512, layout=gl.SliceLayout(0, RSTD_LAYOUT))
            r_m_clamped = gl.minimum(m_off + r_m, M - 1).to(gl.int64)
            ss = gl.zeros(
                (BLOCK_M,), dtype=gl.float32, layout=gl.SliceLayout(1, RSTD_LAYOUT)
            )
            for kc in gl.static_range(7):
                lv = gl.load(
                    lat_ptr
                    + r_m_clamped[:, None] * stride_lat_m
                    + (kc * 512 + r_k)[None, :]
                ).to(gl.float32)
                ss += gl.sum(lv * lv, axis=1)
            rstd_vec = gl.rsqrt(ss * (1.0 / 3584.0) + norm_eps)
            rstd_smem = gl.allocate_shared_memory(
                gl.float32,
                shape=[BLOCK_M],
                layout=gl.SwizzledSharedLayout(1, 1, 1, order=[0]),
            )
            rstd_smem.store(rstd_vec)

            acc_sd = gl.zeros(
                (KS, BLOCK_M, BLOCK_N_SH), dtype=gl.float32, layout=WMMA_LAYOUT_SH
            )
            gl.amd.gfx1250.tdm.async_wait(12)
            ca0 = _cluster_load_a(a_buf, 0, LAYOUT, OPERAND_LAYOUT_A_SH)
            cb0 = _cluster_load_b(b_buf, 0, LAYOUT, OPERAND_LAYOUT_B_SH)
            gl.amd.gfx1250.tdm.async_wait(10)
            ca1 = _cluster_load_a(a_buf, 1, LAYOUT, OPERAND_LAYOUT_A_SH)
            cb1 = _cluster_load_b(b_buf, 1, LAYOUT, OPERAND_LAYOUT_B_SH)
            acc_sd = gl.amd.gfx1250.wmma(ca0, cb0, acc_sd)
            gl.amd.gfx1250.tdm.async_wait(8)
            ca2 = _cluster_load_a(a_buf, 2, LAYOUT, OPERAND_LAYOUT_A_SH)
            cb2 = _cluster_load_b(b_buf, 2, LAYOUT, OPERAND_LAYOUT_B_SH)
            acc_sd = gl.amd.gfx1250.wmma(ca1, cb1, acc_sd)
            acc_sd = gl.amd.gfx1250.wmma(ca2, cb2, acc_sd)

            gl.barrier()
            for u in gl.static_range(3):
                a_up, b_up = _cluster_issue_stage(
                    a_up, b_up, a_buf, b_buf, u, LAYOUT, False
                )

            acc_up = gl.zeros(
                (KS, BLOCK_M, BLOCK_N_SH), dtype=gl.float32, layout=WMMA_LAYOUT_SH
            )
            gl.amd.gfx1250.tdm.async_wait(12)
            ua = _cluster_load_a(a_buf, 3, LAYOUT, OPERAND_LAYOUT_A_SH)
            ub = _cluster_load_b(b_buf, 3, LAYOUT, OPERAND_LAYOUT_B_SH)
            for s in gl.static_range(6):
                gl.amd.gfx1250.tdm.async_wait((5 - s) * 2)
                ua_n = _cluster_load_a(a_buf, (4 + s) % 7, LAYOUT, OPERAND_LAYOUT_A_SH)
                ub_n = _cluster_load_b(b_buf, (4 + s) % 7, LAYOUT, OPERAND_LAYOUT_B_SH)
                acc_up = gl.amd.gfx1250.wmma(ua, ub, acc_up)
                ua = ua_n
                ub = ub_n
            acc_up = gl.amd.gfx1250.wmma(ua, ub, acc_up)
        else:
            gl.static_assert(NUM_BUF_SH == 5, "NUM_BUF_SH must be 7 or 5")
            for s in gl.static_range(3):
                a_sd, b_sd = _cluster_issue_stage(
                    a_sd, b_sd, a_buf, b_buf, s, LAYOUT, False
                )
            for u in gl.static_range(2):
                a_up, b_up = _cluster_issue_stage(
                    a_up, b_up, a_buf, b_buf, 3 + u, LAYOUT, False
                )

            r_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, RSTD_LAYOUT))
            r_k = gl.arange(0, 512, layout=gl.SliceLayout(0, RSTD_LAYOUT))
            r_m_clamped = gl.minimum(m_off + r_m, M - 1).to(gl.int64)
            ss = gl.zeros(
                (BLOCK_M,), dtype=gl.float32, layout=gl.SliceLayout(1, RSTD_LAYOUT)
            )
            for kc in gl.static_range(7):
                lv = gl.load(
                    lat_ptr
                    + r_m_clamped[:, None] * stride_lat_m
                    + (kc * 512 + r_k)[None, :]
                ).to(gl.float32)
                ss += gl.sum(lv * lv, axis=1)
            rstd_vec = gl.rsqrt(ss * (1.0 / 3584.0) + norm_eps)
            rstd_smem = gl.allocate_shared_memory(
                gl.float32,
                shape=[BLOCK_M],
                layout=gl.SwizzledSharedLayout(1, 1, 1, order=[0]),
            )
            rstd_smem.store(rstd_vec)

            acc_sd = gl.zeros(
                (KS, BLOCK_M, BLOCK_N_SH), dtype=gl.float32, layout=WMMA_LAYOUT_SH
            )
            gl.amd.gfx1250.tdm.async_wait(8)
            ca0 = _cluster_load_a(a_buf, 0, LAYOUT, OPERAND_LAYOUT_A_SH)
            cb0 = _cluster_load_b(b_buf, 0, LAYOUT, OPERAND_LAYOUT_B_SH)
            gl.amd.gfx1250.tdm.async_wait(6)
            ca1 = _cluster_load_a(a_buf, 1, LAYOUT, OPERAND_LAYOUT_A_SH)
            cb1 = _cluster_load_b(b_buf, 1, LAYOUT, OPERAND_LAYOUT_B_SH)
            acc_sd = gl.amd.gfx1250.wmma(ca0, cb0, acc_sd)
            gl.amd.gfx1250.tdm.async_wait(4)
            ca2 = _cluster_load_a(a_buf, 2, LAYOUT, OPERAND_LAYOUT_A_SH)
            cb2 = _cluster_load_b(b_buf, 2, LAYOUT, OPERAND_LAYOUT_B_SH)
            acc_sd = gl.amd.gfx1250.wmma(ca1, cb1, acc_sd)
            acc_sd = gl.amd.gfx1250.wmma(ca2, cb2, acc_sd)

            gl.barrier()
            for u in gl.static_range(3):
                a_up, b_up = _cluster_issue_stage(
                    a_up, b_up, a_buf, b_buf, u, LAYOUT, False
                )
            acc_up = gl.zeros(
                (KS, BLOCK_M, BLOCK_N_SH), dtype=gl.float32, layout=WMMA_LAYOUT_SH
            )
            gl.amd.gfx1250.tdm.async_wait(8)
            ua0 = _cluster_load_a(a_buf, 3, LAYOUT, OPERAND_LAYOUT_A_SH)
            ub0 = _cluster_load_b(b_buf, 3, LAYOUT, OPERAND_LAYOUT_B_SH)
            gl.amd.gfx1250.tdm.async_wait(6)
            ua1 = _cluster_load_a(a_buf, 4, LAYOUT, OPERAND_LAYOUT_A_SH)
            ub1 = _cluster_load_b(b_buf, 4, LAYOUT, OPERAND_LAYOUT_B_SH)
            acc_up = gl.amd.gfx1250.wmma(ua0, ub0, acc_up)
            acc_up = gl.amd.gfx1250.wmma(ua1, ub1, acc_up)

            gl.barrier()
            for u in gl.static_range(2):
                a_up, b_up = _cluster_issue_stage(
                    a_up, b_up, a_buf, b_buf, 3 + u, LAYOUT, False
                )
            gl.amd.gfx1250.tdm.async_wait(8)
            ua = _cluster_load_a(a_buf, 0, LAYOUT, OPERAND_LAYOUT_A_SH)
            ub = _cluster_load_b(b_buf, 0, LAYOUT, OPERAND_LAYOUT_B_SH)
            for s in gl.static_range(4):
                gl.amd.gfx1250.tdm.async_wait((3 - s) * 2)
                ua_n = _cluster_load_a(a_buf, s + 1, LAYOUT, OPERAND_LAYOUT_A_SH)
                ub_n = _cluster_load_b(b_buf, s + 1, LAYOUT, OPERAND_LAYOUT_B_SH)
                acc_up = gl.amd.gfx1250.wmma(ua, ub, acc_up)
                ua = ua_n
                ub = ub_n
            acc_up = gl.amd.gfx1250.wmma(ua, ub, acc_up)

        rstd_wmma = rstd_smem.load(gl.SliceLayout(0, gl.SliceLayout(2, WMMA_LAYOUT_SH)))
        acc_comb = acc_sd + acc_up * rstd_wmma[None, :, None]
        gl.barrier()
        red_sh = gl.allocate_shared_memory(
            gl.float32, [KS, BLOCK_M, BLOCK_N_SH], RED_SMEM_SH
        )
        red_sh.store(acc_comb)
        gl.barrier()
        final = gl.sum(red_sh.load(RED_REG_SH), axis=0).to(gl.bfloat16)

        OUT_LAYOUT_SH: gl.constexpr = gl.SliceLayout(0, RED_REG_SH)
        om_sh = m_off + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, OUT_LAYOUT_SH))
        on_sh = gl.arange(0, BLOCK_N_SH, layout=gl.SliceLayout(0, OUT_LAYOUT_SH))
        gl.store(
            out_ptr
            + om_sh[:, None].to(gl.int64) * stride_out_m
            + col_out
            + on_sh[None, :],
            final,
            mask=om_sh[:, None] < M,
        )
    else:
        idx_ns = pid_n - N_SHARD_TILES
        raw_col_ns = idx_ns * BLOCK_N_SD
        col_out_ns = gl.where(raw_col_ns >= shard_start, raw_col_ns + 1792, raw_col_ns)

        a_ns = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=sh_act_ptr + m_off.to(gl.int64) * stride_sh_m,
            shape=(m_rem, K_SD),
            strides=(stride_sh_m, 1),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_A,
        )
        b_ns = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=w_sdown_ptr + col_out_ns.to(gl.int64) * stride_wsd_n,
            shape=(BLOCK_N_SD, K_SD),
            strides=(stride_wsd_n, stride_wsd_k),
            block_shape=(BLOCK_N_SD, BLOCK_K),
            layout=SHARED_LAYOUT_B_SD,
        )
        a_buf_ns = gl.allocate_shared_memory(
            gl.bfloat16, shape=[NUM_BUF_NS, BLOCK_M, BLOCK_K], layout=SHARED_LAYOUT_A
        )
        b_buf_ns = gl.allocate_shared_memory(
            gl.bfloat16,
            shape=[NUM_BUF_NS, BLOCK_N_SD, BLOCK_K],
            layout=SHARED_LAYOUT_B_SD,
        )

        acc_ns = gl.zeros(
            (KS, BLOCK_M, BLOCK_N_SD), dtype=gl.float32, layout=WMMA_LAYOUT_SD
        )
        for s_ns in gl.static_range(SD_TILES):
            a_ns, b_ns = _cluster_issue_stage(
                a_ns, b_ns, a_buf_ns, b_buf_ns, s_ns, LAYOUT, False
            )
        gl.amd.gfx1250.tdm.async_wait((SD_TILES - 1) * 2)
        na0 = _cluster_load_a(a_buf_ns, 0, LAYOUT, OPERAND_LAYOUT_A_SD)
        nb0 = _cluster_load_b(b_buf_ns, 0, LAYOUT, OPERAND_LAYOUT_B_SD)
        for s_ns in gl.static_range(SD_TILES - 1):
            gl.amd.gfx1250.tdm.async_wait((SD_TILES - 2 - s_ns) * 2)
            na_n = _cluster_load_a(a_buf_ns, s_ns + 1, LAYOUT, OPERAND_LAYOUT_A_SD)
            nb_n = _cluster_load_b(b_buf_ns, s_ns + 1, LAYOUT, OPERAND_LAYOUT_B_SD)
            acc_ns = gl.amd.gfx1250.wmma(na0, nb0, acc_ns)
            na0 = na_n
            nb0 = nb_n
        acc_ns = gl.amd.gfx1250.wmma(na0, nb0, acc_ns)

        gl.barrier()
        red_ns = gl.allocate_shared_memory(
            gl.float32, [KS, BLOCK_M, BLOCK_N_SD], RED_SMEM_SD
        )
        red_ns.store(acc_ns)
        gl.barrier()
        ns_out = gl.sum(red_ns.load(RED_REG_SD), axis=0).to(gl.bfloat16)

        OUT_LAYOUT_SD: gl.constexpr = gl.SliceLayout(0, RED_REG_SD)
        om_ns = m_off + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, OUT_LAYOUT_SD))
        on_ns = gl.arange(0, BLOCK_N_SD, layout=gl.SliceLayout(0, OUT_LAYOUT_SD))
        gl.store(
            out_ptr
            + om_ns[:, None].to(gl.int64) * stride_out_m
            + col_out_ns
            + on_ns[None, :],
            ns_out,
            mask=om_ns[:, None] < M,
        )


def fused_tail_tdm(
    sh_act: torch.Tensor,
    w_sdown: torch.Tensor,
    latent: torch.Tensor,
    w_up_eff: torch.Tensor,
    shard_start: int,
    norm_eps: float = 1e-5,
    out: torch.Tensor | None = None,
    warmup_only: bool = False,
):
    assert (
        sh_act.is_cuda
        and sh_act.data_ptr() != 0
        and w_sdown.data_ptr() != 0
        and latent.data_ptr() != 0
        and w_up_eff.data_ptr() != 0
    )
    M = sh_act.shape[0]
    if M <= 16:
        BLOCK_M, BLOCK_N_SH, BLOCK_N_SD, BLOCK_K, NUM_BUF_SH, NUM_BUF_NS, num_warps = (
            16,
            16,
            64,
            512,
            7,
            3,
            8,
        )
    else:
        BLOCK_M, BLOCK_N_SH, BLOCK_N_SD, BLOCK_K, NUM_BUF_SH, NUM_BUF_NS, num_warps = (
            32,
            16,
            64,
            512,
            5,
            3,
            8,
        )
    (
        shared_a,
        shared_b_sh,
        wmma_sh,
        op_a_sh,
        op_b_sh,
        red_smem_sh,
        red_reg_sh,
        shared_b_sd,
        wmma_sd,
        op_a_sd,
        op_b_sd,
        red_smem_sd,
        red_reg_sd,
        rstd_layout,
    ) = _tail_layouts(BLOCK_M, BLOCK_N_SH, BLOCK_N_SD, BLOCK_K, num_warps)

    if out is None:
        out = torch.empty((M, H), dtype=torch.bfloat16, device=sh_act.device)
    else:
        assert out.is_cuda and out.data_ptr() != 0

    w_sd_t = w_sdown.T
    w_up_t = w_up_eff.T
    n_sh = UP_N // BLOCK_N_SH
    n_ns = (H - UP_N) // BLOCK_N_SD
    grid = (triton.cdiv(M, BLOCK_M) * (n_sh + n_ns),)
    args = (
        sh_act,
        w_sd_t,
        latent,
        w_up_t,
        out,
        M,
        shard_start,
        norm_eps,
        sh_act.stride(0),
        w_sd_t.stride(0),
        w_sd_t.stride(1),
        latent.stride(0),
        w_up_t.stride(0),
        w_up_t.stride(1),
        out.stride(0),
    )
    kwargs = dict(
        BLOCK_M=BLOCK_M,
        BLOCK_N_SH=BLOCK_N_SH,
        BLOCK_N_SD=BLOCK_N_SD,
        BLOCK_K=BLOCK_K,
        NUM_BUF_SH=NUM_BUF_SH,
        NUM_BUF_NS=NUM_BUF_NS,
        SHARED_LAYOUT_A=shared_a,
        SHARED_LAYOUT_B_SH=shared_b_sh,
        WMMA_LAYOUT_SH=wmma_sh,
        OPERAND_LAYOUT_A_SH=op_a_sh,
        OPERAND_LAYOUT_B_SH=op_b_sh,
        RED_SMEM_SH=red_smem_sh,
        RED_REG_SH=red_reg_sh,
        SHARED_LAYOUT_B_SD=shared_b_sd,
        WMMA_LAYOUT_SD=wmma_sd,
        OPERAND_LAYOUT_A_SD=op_a_sd,
        OPERAND_LAYOUT_B_SD=op_b_sd,
        RED_SMEM_SD=red_smem_sd,
        RED_REG_SD=red_reg_sd,
        RSTD_LAYOUT=rstd_layout,
        N_SHARD_TILES=n_sh,
        num_warps=num_warps,
        num_ctas=1,
        waves_per_eu=0,
    )
    if warmup_only:
        return _kimi_k31_fused_tail_kernel.warmup(*args, grid=grid, **kwargs)
    _kimi_k31_fused_tail_kernel[grid](*args, **kwargs)
    return out


def run_latent_moe_mono(
    hidden_states: torch.Tensor,
    w_front_ilv: torch.Tensor,
    b_gate: torch.Tensor | None,
    w_sdown: torch.Tensor,
    gluon_weights: dict[str, torch.Tensor],
    w_lnorm: torch.Tensor,
    w_up: torch.Tensor,
    w_up_eff: torch.Tensor,
    *,
    shard_start: int = 0,
    norm_eps: float = 1e-5,
    routed_scaling_factor: float = 1.0,
    tp_all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
    persist_weights: dict[str, torch.Tensor] | None = None,
    use_persist: bool = False,
    persist_act_mode: str = "a8w4",
    peer_ctx=None,
    shard_front: bool = False,
) -> tuple[torch.Tensor, bool]:
    """Run the gfx1250 Latent-MoE decode monokernel (M <= 64).

    Returns ``(output, final_is_reduced)``.
    When ``use_persist=True`` and either single-GPU or Stage B TP4 ``peer_ctx``
    is provided, executes the true 1-launch 256-CTA persistent FlyDSL monokernel
    (``latent_moe_persist_gfx1250``) with in-kernel Latent + Final Sentinel AR!
    """
    m_rows = hidden_states.shape[0]
    if (
        use_persist
        and persist_weights is not None
        and b_gate is not None
        and 1 <= m_rows <= 48
        and (tp_all_reduce_fn is None or peer_ctx is not None)
    ):
        from vllm.models.kimi_k3.amd.ops.latent_moe_persist_gfx1250 import (
            run_latent_moe_persist,
        )

        res = run_latent_moe_persist(
            hidden_states,
            w_front_ilv,
            b_gate,
            w_sdown,
            persist_weights["w13_sh"],
            persist_weights["w13_scale_sh"],
            persist_weights["w2_sh"],
            persist_weights["w2_scale_sh"],
            w_up_eff,
            shard_start=shard_start,
            norm_eps=norm_eps,
            routed_scaling_factor=routed_scaling_factor,
            act_mode=persist_act_mode,
            shard_front=bool(
                shard_front and peer_ctx is not None and peer_ctx.tp_ranks == 4
            ),
            peer_ctx=peer_ctx,
            out=out,
        )
        return res, (peer_ctx is not None and peer_ctx.tp_ranks > 1)

    from aiter.ops.rmsnorm import rms_norm
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
    from aiter.ops.triton.moe.moe_routing.routing_gluon import routing_sigmoid

    sh_act, rlog, xq, xs = fused_front_tdm(hidden_states, w_front_ilv)
    rows = m_rows * TOPK // NE
    block_m = 16 if rows < 4 else max(32, min(triton.next_power_of_2(rows), 128))
    rd, gi, si = routing_sigmoid(
        rlog,
        TOPK,
        bias=b_gate,
        renorm=True,
        routed_scaling_factor=routed_scaling_factor,
        block_m=block_m,
        low_id_ties=True,
        hidden=None,
    )
    y1, y1s = moe_gemm_a8w4(
        xq,
        gluon_weights["w13"],
        xs,
        gluon_weights["w13_scale"],
        routing_data=rd,
        gather_indx=gi,
        swizzle_mx_scale="GFX1250_SCALE",
        preshuffled=True,
        apply_situ=True,
        situ_beta=4.0,
        situ_linear_beta=25.0,
        out_mx_quant=True,
        x_scale_tdm=True,
        prefill_variant="omar",
        omar_auto=True,
    )
    y2 = moe_gemm_a8w4(
        y1,
        gluon_weights["w2"],
        y1s,
        gluon_weights["w2_scale"],
        routing_data=rd,
        scatter_indx=None,
        gammas=rd.gate_scal,
        swizzle_mx_scale="GFX1250_SCALE",
        preshuffled=True,
        prefill_variant="omar",
        omar_auto=True,
    )
    fused = fast_combine_triton(y2, si)
    if tp_all_reduce_fn is not None:
        fused = tp_all_reduce_fn(fused)
    if m_rows <= TAIL_FUSED_MAX_M:
        return (
            fused_tail_tdm(
                sh_act,
                w_sdown,
                fused,
                w_up_eff,
                shard_start,
                norm_eps=norm_eps,
                out=out,
            ),
            False,
        )
    res = gemm_a16w16(sh_act, w_sdown, y=out)
    lat_n = rms_norm(fused, w_lnorm, float(norm_eps))
    gemm_a16w16(lat_n, w_up, y=res.narrow(-1, shard_start, UP_N), add_residual=True)
    return res, False


def _kimi_k3_latent_moe_mono_op(
    hidden_states: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
        _resolve_layer_name,
        get_layer_from_name,
    )

    runner = get_layer_from_name(_resolve_layer_name(layer_name))
    state = runner._mono_state
    tp_size = get_tensor_model_parallel_world_size()
    shard_start = (
        get_tensor_model_parallel_rank() * runner._up_proj_shard_size
        if tp_size > 1
        else 0
    )
    ar_fn = tensor_model_parallel_all_reduce if tp_size > 1 else None
    # Only run in-kernel Final AR inside standalone op when the caller expects reduced output
    use_persist = bool(
        state.get("use_persist", False)
        and (tp_size == 1 or not runner.moe_config.skip_final_all_reduce)
    )
    out, is_reduced = run_latent_moe_mono(
        hidden_states,
        state["w_front_ilv"],
        state["b_gate"],
        state["w_sdown"],
        state["gluon_weights"],
        state["w_lnorm"],
        state["w_up"],
        state["w_up_eff"],
        shard_start=shard_start,
        norm_eps=state["norm_eps"],
        routed_scaling_factor=state["routed_scaling_factor"],
        tp_all_reduce_fn=ar_fn,
        persist_weights=state.get("persist_weights"),
        use_persist=use_persist,
        persist_act_mode=state.get("persist_act_mode", "a8w4"),
        peer_ctx=state.get("peer_ctx"),
        shard_front=state.get("shard_front", False),
    )
    return runner._maybe_reduce_final_output(out, None, output_is_reduced=is_reduced)


def _kimi_k3_latent_moe_mono_fake(
    hidden_states: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="kimi_k3_latent_moe_mono",
    op_func=_kimi_k3_latent_moe_mono_op,
    fake_impl=_kimi_k3_latent_moe_mono_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _launch_stageb_k2(
    core: torch.Tensor,
    w_o: torch.Tensor,
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    mlp_ares_norm_w: torch.Tensor,
    mlp_ares_qk_w: torch.Tensor,
    post_attn_ln_w: torch.Tensor,
    next_ares_norm_w: torch.Tensor | None,
    next_ares_qk_w: torch.Tensor | None,
    next_out_norm_w: torch.Tensor | None,
    layer_name: LayerNameType,
    mlp_num_blocks: int,
    mlp_reset: bool,
    mlp_ares_eps: float,
    post_attn_ln_eps: float,
    next_num_blocks: int,
    next_block_write_idx: int,
    next_ares_eps: float,
    next_out_eps: float,
    **merged,
) -> torch.Tensor:
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
        _resolve_layer_name,
        get_layer_from_name,
    )
    from vllm.models.kimi_k3.amd.ops.latent_moe_persist_select import (
        SHORT_A4W4,
        SHORT_MAX_ROWS,
        short_module,
    )

    runner = get_layer_from_name(_resolve_layer_name(layer_name))
    state = runner._mono_state
    shard_start = get_tensor_model_parallel_rank() * runner._up_proj_shard_size
    pw = state["persist_weights"]
    if SHORT_A4W4 and core.shape[0] <= SHORT_MAX_ROWS:
        run_k2 = short_module().run_latent_moe_persist_k2
        peer_ctx, act_mode = state["short_peer_ctx"], "a4w4"
    else:
        from vllm.models.kimi_k3.amd.ops.latent_moe_persist_gfx1250 import (
            run_latent_moe_persist_k2 as run_k2,
        )

        peer_ctx, act_mode = state["peer_ctx"], state.get("persist_act_mode", "a8w4")
    return run_k2(
        core=core,
        w_o=w_o,
        prefix_sum=prefix_sum,
        block_residual=block_residual,
        mlp_ares_norm_w=mlp_ares_norm_w,
        mlp_ares_qk_w=mlp_ares_qk_w,
        post_attn_ln_w=post_attn_ln_w,
        w_front_ilv=state["w_front_ilv"],
        b_gate=state["b_gate"],
        w_sdown=state["w_sdown"],
        w13_sh=pw["w13_sh"],
        w13_scale_sh=pw["w13_scale_sh"],
        w2_sh=pw["w2_sh"],
        w2_scale_sh=pw["w2_scale_sh"],
        w_up_eff=state["w_up_eff"],
        peer_ctx=peer_ctx,
        mlp_num_blocks=mlp_num_blocks,
        mlp_reset=mlp_reset,
        mlp_ares_eps=mlp_ares_eps,
        post_attn_ln_eps=post_attn_ln_eps,
        shard_start=shard_start,
        norm_eps=state["norm_eps"],
        routed_scaling_factor=state["routed_scaling_factor"],
        act_mode=act_mode,
        shard_front=state.get("shard_front", False),
        next_ares_norm_w=next_ares_norm_w,
        next_ares_qk_w=next_ares_qk_w,
        next_out_norm_w=next_out_norm_w,
        next_num_blocks=next_num_blocks,
        next_block_write_idx=next_block_write_idx,
        next_ares_eps=next_ares_eps,
        next_out_eps=next_out_eps,
        **merged,
    )


def _kimi_k3_stageb_k2_post_op(
    core: torch.Tensor,
    w_o: torch.Tensor,
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    mlp_ares_norm_w: torch.Tensor,
    mlp_ares_qk_w: torch.Tensor,
    post_attn_ln_w: torch.Tensor,
    next_ares_norm_w: torch.Tensor | None,
    next_ares_qk_w: torch.Tensor | None,
    next_out_norm_w: torch.Tensor | None,
    layer_name: LayerNameType,
    mlp_num_blocks: int,
    mlp_reset: bool,
    mlp_ares_eps: float,
    post_attn_ln_eps: float,
    next_num_blocks: int,
    next_block_write_idx: int,
    next_ares_eps: float,
    next_out_eps: float,
) -> torch.Tensor:
    return _launch_stageb_k2(
        core,
        w_o,
        prefix_sum,
        block_residual,
        mlp_ares_norm_w,
        mlp_ares_qk_w,
        post_attn_ln_w,
        next_ares_norm_w,
        next_ares_qk_w,
        next_out_norm_w,
        layer_name,
        mlp_num_blocks,
        mlp_reset,
        mlp_ares_eps,
        post_attn_ln_eps,
        next_num_blocks,
        next_block_write_idx,
        next_ares_eps,
        next_out_eps,
    )


def run_stageb_k2_with_kda(
    *args, kda: dict, layer_idx: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """K2 of layer i and the KDA core of layer i + 1 in one launch. `args` are the
    arguments of kimi_k3_stageb_k2_post, `kda` comes from
    KimiK3DeltaAttention.merged_decode_inputs. Returns the KDA input (normalized)
    and the core [M, 3072]. The KDA state is updated: never run that KDA again."""
    from vllm.models.kimi_k3.amd.ops.latent_moe_persist_select import (
        merged_outputs,
        short_module,
    )

    core = args[0]
    out, next_core = merged_outputs(layer_idx, core.shape[0], core.device)
    desc = short_module().pack_kda_desc(core.device, x=out, core_buf=next_core, **kda)
    logger.info_once(
        "Kimi-K3.1 merged MoE + KDA decode launch: layer %d, %d rows",
        layer_idx,
        core.shape[0],
    )
    _launch_stageb_k2(*args, out=out, kda_desc=desc, kda_w_in=kda["w_in"])
    return out, next_core


def run_stageb_k2_with_dsa(
    *args, dsa, layer_idx: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Try K2 + the next DSA front, then its existing k47 L1b on the same stream.

    Before the callback the output buffer is only an address. After the callback
    K2 and index-cache writes are committed and it is unsafe to retry either one.
    """
    from vllm.models.kimi_k3.amd.ops.latent_moe_persist_select import (
        merged_outputs,
        short_module,
    )

    core = args[0]
    out, next_core = merged_outputs(layer_idx, core.shape[0], core.device)
    issued = False

    def merged_front(*front_args):
        nonlocal issued
        if issued or len(front_args) != 41:
            raise RuntimeError("expected exactly one k47 front with sample keys")
        desc = short_module().pack_dsa_desc(core.device, front_args[:-1], 2)
        issued = True
        _launch_stageb_k2(*args, out=out, dsa_desc=desc)

    result, fused_o = dsa.forward_decode(
        out, merged_front=merged_front, merged_core=next_core
    )
    if not issued:
        if result is not None or fused_o:
            raise RuntimeError("DSA executed without its merged front")
        return torch.ops.vllm.kimi_k3_stageb_k2_post(*args), None
    if result is not next_core or fused_o:
        raise RuntimeError("merged DSA did not return the requested core")
    logger.info_once(
        "Kimi-K3.1 merged MoE + DSA decode, layer %d, %d rows",
        layer_idx,
        core.shape[0],
    )
    return out, next_core


def _kimi_k3_stageb_k2_post_fake(
    core: torch.Tensor,
    w_o: torch.Tensor,
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    mlp_ares_norm_w: torch.Tensor,
    mlp_ares_qk_w: torch.Tensor,
    post_attn_ln_w: torch.Tensor,
    next_ares_norm_w: torch.Tensor | None,
    next_ares_qk_w: torch.Tensor | None,
    next_out_norm_w: torch.Tensor | None,
    layer_name: LayerNameType,
    mlp_num_blocks: int,
    mlp_reset: bool,
    mlp_ares_eps: float,
    post_attn_ln_eps: float,
    next_num_blocks: int,
    next_block_write_idx: int,
    next_ares_eps: float,
    next_out_eps: float,
) -> torch.Tensor:
    return torch.empty_like(prefix_sum)


direct_register_custom_op(
    op_name="kimi_k3_stageb_k2_post",
    op_func=_kimi_k3_stageb_k2_post_op,
    mutates_args=["prefix_sum", "block_residual"],
    fake_impl=_kimi_k3_stageb_k2_post_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)
