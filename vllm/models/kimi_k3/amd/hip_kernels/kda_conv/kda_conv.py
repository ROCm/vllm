# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal convolution of the KDA prefill, with AITER's FlyDSL kernel or the HIP kernel
in kda_conv.hip (see flydsl_kernel).

causal_conv1d_split_qkv has the call, the result bits and the state update of the
installed causal_conv1d_split_qkv_triton_tile_fn. The kernels do steps of MIN_TOKENS
tokens or more in the layout of Kimi K3.1: BF16 with a BF16 or FP32
weight (FP32: HIP only), width 4, SiLU, and for q, k and v each 128 contiguous channels
per head, with 24 heads per rank (TP4) or 12 (TP8). The installed function does the rest.
"""

import ctypes
import functools
import os

import torch
from aiter.ops.triton.gated_delta_net import (
    causal_conv1d_split_qkv_triton_tile_fn as _installed,
)
from aiter.ops.triton.utils._triton import arch_info
from vllm.models.kimi_k3.amd.hip_kernels import flydsl_kernel

# Channels of q, k and v each (24 or 12 heads) and the fewest tokens for the HIP kernel.
# With other kernels in between the installed one is up to 1 us faster below that.
MIN_TOKENS = {3072: 1472, 1536: 2049}
TILES = 85  # one workgroup per CU has q, k or v of one tile: 3 * 85 of 256 CUs
MAX_ROWS = 256  # largest tile of the kernel
# HIP also for so many tokens of 24 heads in so many sequences. Input and output fill the
# cache at one of these sizes, which one depends on where the memory of the process lies.
# Up to 200 tokens around it the FlyDSL kernel can be 8% slower, else it is 2 to 7% faster.
EDGE_TOKENS, EDGE_SEQS = range(3900, 5500), range(17, 90)


class _Args(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("x", "weight", "state", "cache_indices")),
        *((n, ctypes.c_void_p) for n in ("has_initial_state", "starts", "out")),
        *((n, ctypes.c_int64) for n in ("x_stride", "seq_stride", "dim_stride")),
        *((n, ctypes.c_int64) for n in ("tok_stride", "index_stride")),
        *((n, ctypes.c_int32) for n in ("seqs", "tokens", "pad_slot_id")),
        *((n, ctypes.c_int32) for n in ("k_dim", "v_dim", "rows", "fp32_weight")),
    ]


@functools.cache
def _flydsl():
    """AITER's kernels, compiled and loaded: a graph capture must not compile."""
    from aiter.ops.flydsl import causal_conv1d_split_qkv_gfx1250 as flydsl

    for k_dim in flydsl.MIN_TOKENS:
        flydsl.preload_causal_conv1d_split_qkv(k_dim)
    return flydsl


@functools.cache
def load():
    if flydsl_kernel("kda_conv"):
        _flydsl()
    here = os.path.dirname(os.path.abspath(__file__))
    launch = ctypes.CDLL(os.path.join(here, "libkda_conv.so")).kda_conv_launch
    launch.argtypes = [ctypes.POINTER(_Args), ctypes.c_int, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def tile_rows(tokens):
    """Rows per tile: at most TILES tiles per pass over the CUs, in half blocks of 4."""
    passes = -(-tokens // (TILES * MAX_ROWS))
    least = (
        12 if tokens <= 12 * TILES else 28
    )  # fewer and longer tiles are faster there
    return min(max(-(-tokens // (TILES * passes * 4)) * 4, least), MAX_ROWS)


def _plain(t, dtype, device):
    return (
        t.is_cuda
        and t.dtype == dtype
        and t.device == device
        and t.layout == torch.strided
        and not t.is_neg()
    )


def _fits(x, weight, bias, states, starts, k_dim, v_dim, indices, init, act, pad):
    if bias is not None or act not in ("silu", "swish") or pad is None:
        return False
    if os.environ.get("AITER_CONV1D_SPLIT_QKV_WINDOW", "1") == "0":
        return False
    if k_dim not in MIN_TOKENS or v_dim != k_dim or x.dim() != 2:
        return False
    channels = 3 * k_dim
    if x.shape[0] != channels or weight.shape != (channels, 4) or states.dim() != 3:
        return False
    if states.shape[1:] != (channels, 3) or starts.dim() != 1:
        return False
    seqs, tokens = starts.numel() - 1, x.shape[1]
    if seqs < 1 or not MIN_TOKENS[k_dim] <= tokens < 1 << 20:
        return False
    if not all(_plain(t, torch.bfloat16, x.device) for t in (x, states)):
        return False
    if not any(_plain(weight, t, x.device) for t in (torch.bfloat16, torch.float32)):
        return False
    if not _plain(starts, torch.int32, x.device) or not starts.is_contiguous():
        return False
    if indices is None:
        if seqs > states.shape[0]:
            return False
    else:
        if not _plain(indices, torch.int32, x.device) or indices.dim() != 1:
            return False
        if indices.numel() < seqs or indices.stride(0) < 1:
            return False
    if init is not None:
        if not _plain(init, torch.bool, x.device) or init.dim() != 1:
            return False
        if init.numel() < seqs or not init.is_contiguous():
            return False
    # The tensor data mover needs addresses and strides in multiples of 16 bytes
    seq_stride, dim_stride, tok_stride = states.stride()
    by_token = dim_stride == 1 and tok_stride >= channels and tok_stride % 8 == 0
    by_channel = dim_stride == 3 and tok_stride == 1
    slot = 3 * channels if by_channel else 2 * tok_stride + channels
    return (
        weight.is_contiguous()
        and x.stride(0) == 1
        and x.stride(1) >= channels
        and x.stride(1) % 8 == 0
        and (tokens + 3) * x.stride(1) + channels < 1 << 31
        and (by_token or by_channel)
        and tok_stride < 1 << 30
        and seq_stride % 8 == 0
        and seq_stride >= slot  # slots do not overlap
        and all(t.data_ptr() % 16 == 0 for t in (x, weight, states))
        and x.device.index == torch.cuda.current_device()
        and arch_info.get_arch() == "gfx1250"
    )


def causal_conv1d_split_qkv(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    k_dim,
    v_dim,
    cache_indices=None,
    has_initial_state=None,
    activation="silu",
    pad_slot_id=-1,
    block_m=64,
    block_n=32,
    num_warps=4,
    metadata=None,
    preserve_input_dtype=False,
):
    """Turn x [dim, tokens] into q, k, v [tokens, dim]. Updates conv_states in place."""
    at_edge = (
        k_dim == 3072
        and x.size(-1) in EDGE_TOKENS
        and query_start_loc.numel() - 1 in EDGE_SEQS
    )
    bf16 = weight.dtype == torch.bfloat16
    if flydsl_kernel("kda_conv") and bf16 and not at_edge:
        return _flydsl().causal_conv1d_split_qkv(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            k_dim,
            v_dim,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            pad_slot_id=pad_slot_id,
            block_m=block_m,
            block_n=block_n,
            num_warps=num_warps,
            metadata=metadata,
            preserve_input_dtype=preserve_input_dtype,
        )
    if not _fits(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        k_dim,
        v_dim,
        cache_indices,
        has_initial_state,
        activation,
        pad_slot_id,
    ):
        return _installed(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            k_dim,
            v_dim,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            pad_slot_id=pad_slot_id,
            block_m=block_m,
            block_n=block_n,
            num_warps=num_warps,
            metadata=metadata,
            preserve_input_dtype=preserve_input_dtype,
        )
    tokens, seqs = x.shape[1], query_start_loc.numel() - 1
    if cache_indices is None:
        cache_indices = torch.arange(seqs, dtype=torch.int32, device=x.device)
    if has_initial_state is None:
        has_initial_state = torch.zeros(seqs, dtype=torch.bool, device=x.device)
    out = torch.empty(3, tokens, k_dim, dtype=x.dtype, device=x.device)
    rows = tile_rows(tokens)
    args = _Args(
        x.data_ptr(),
        weight.data_ptr(),
        conv_states.data_ptr(),
        cache_indices.data_ptr(),
        has_initial_state.data_ptr(),
        query_start_loc.data_ptr(),
        out.data_ptr(),
        x.stride(1),
        *conv_states.stride(),
        cache_indices.stride(0),
        seqs,
        tokens,
        pad_slot_id,
        k_dim,
        k_dim,
        rows,
        weight.dtype == torch.float32,
    )
    # One group per tile and part. More only for the first rows of many sequences.
    groups = max(3 * -(-tokens // rows), min(3 * seqs, 256))
    stream = torch.cuda.current_stream(x.device).cuda_stream
    if error := load()(ctypes.byref(args), groups, stream):
        raise RuntimeError(f"kda_conv_launch failed with {error}")
    return tuple(out.unbind(0))
