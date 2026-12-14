# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This file contains ops for ViT attention to be compatible with torch.compile
as there are operations here not supported by torch.compile (for instance,
`.item()` in flash attention)

Using these ops and wrapping vision blocks with `torch.compile` can speed up
throughput in vision models by ~5% relative on H100, and improve token
latencies by ~7% (see qwen2_5_vl for example usage)

To use these ops, you must have a recent version of PyTorch installed (>= 2.4.0)
"""

import weakref
from typing import Any

import einops
import numpy as np
import torch
import torch.nn.functional as F

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.ops import rocm_rdna_encoder
from vllm.v1.utils import (
    create_attention_profiler_scope,
    profiler_scopes_enabled,
)

logger = init_logger(__name__)


def flash_attn_maxseqlen_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch_size: int,
    is_rocm_aiter: bool,
    fa_version: int | None,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
) -> torch.Tensor:
    kwargs: dict[str, Any] = {}
    if is_rocm_aiter:
        from aiter import flash_attn_varlen_func

        kwargs["window_size"] = (-1, -1)
    else:
        from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

        if not current_platform.is_rocm() and fa_version is not None:
            kwargs["fa_version"] = fa_version
        if fa_version == 3 and envs.VLLM_BATCH_INVARIANT:
            kwargs["num_splits"] = 1

    q_len = q.size(1)
    if cu_seqlens is None:
        cu_seqlens = torch.arange(
            0, (batch_size + 1) * q_len, step=q_len, dtype=torch.int32, device=q.device
        )
    if max_seqlen is None:
        max_seqlen = q_len
    else:
        # `flash_attn_varlen_func` needs a Python int for kernel launch bounds.
        with gpu_sync_allowed():
            max_seqlen = max_seqlen.item()

    # FIX: Ensure cu_seqlens is on the same device as q/k/v (GPU)
    # This was broken in the merge - cu_seqlens was coming in on CPU
    if cu_seqlens.device != q.device:
        cu_seqlens = cu_seqlens.to(q.device, non_blocking=True)

    q, k, v = (einops.rearrange(x, "b s ... -> (b s) ...") for x in [q, k, v])
    supports_out = not current_platform.is_rocm()
    if supports_out:
        if current_platform.is_cuda() and torch.cuda.is_current_stream_capturing():
            # workaround for encoder CUDA-graph replay paddings with NaNs edge case
            kwargs["out"] = torch.zeros(
                q.shape[0], q.shape[1], v.shape[-1], dtype=q.dtype, device=q.device
            )
        else:
            kwargs["out"] = torch.empty_like(q, memory_format=torch.contiguous_format)
    # Prepare profiling scope for attention metadata
    num_heads = q.shape[1]
    head_size = q.shape[2]
    num_kv_heads = k.shape[1]
    backend_name = "ROCM_AITER_FA" if is_rocm_aiter else "FLASH_ATTN"

    with create_attention_profiler_scope(
        backend_name=backend_name,
        batch_size=batch_size,
        max_query_len=max_seqlen,
        max_seq_len=max_seqlen,
        num_heads=num_heads,
        head_size=head_size,
        num_kv_heads=num_kv_heads,
        dtype=q.dtype,
        is_causal=False,
        v_token_stride=v.stride(0),
    ):
        output = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=0.0,
            causal=False,
            softmax_scale=scale,
            **kwargs,
        )
    if not supports_out:
        output = output.contiguous()
    context_layer = einops.rearrange(output, "(b s) h d -> b s h d", b=batch_size)
    return context_layer


def flash_attn_maxseqlen_wrapper_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch_size: int,
    is_rocm_aiter: bool,
    fa_version: int | None,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty_like(q, memory_format=torch.contiguous_format)


direct_register_custom_op(
    op_name="flash_attn_maxseqlen_wrapper",
    op_func=flash_attn_maxseqlen_wrapper,
    fake_impl=flash_attn_maxseqlen_wrapper_fake,
)


def vit_flash_attn_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch_size: int,
    is_rocm_aiter: bool,
    fa_version: int | None,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.vllm.flash_attn_maxseqlen_wrapper(
        q,
        k,
        v,
        batch_size,
        is_rocm_aiter,
        fa_version,
        scale,
        cu_seqlens,
        max_seqlen,
    )


def vit_aiter_fp8_attn_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    batch_size: int,
    output_dtype: torch.dtype,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
) -> torch.Tensor:
    return rocm_aiter_ops.fp8_attn_wrapper(
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        batch_size,
        output_dtype,
        scale,
        cu_seqlens,
        max_seqlen,
    )


def triton_attn_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch_size: int,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    from vllm.v1.attention.ops.triton_prefill_attention import context_attention_fwd

    q_len = q.size(1)
    if cu_seqlens is None:
        cu_seqlens = torch.arange(
            0, (batch_size + 1) * q_len, step=q_len, dtype=torch.int32, device=q.device
        )
    if max_seqlen is None:
        max_seqlen = q_len
    else:
        # `context_attention_fwd` needs a Python int.
        with gpu_sync_allowed():
            max_seqlen = max_seqlen.item()

    q, k, v = (einops.rearrange(x, "b s ... -> (b s) ...") for x in [q, k, v])
    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    if sequence_lengths is None:
        sequence_lengths = cu_seqlens[1:] - cu_seqlens[:-1]

    # Prepare profiling scope for attention metadata
    num_heads = q.shape[1]
    head_size = q.shape[2]
    num_kv_heads = k.shape[1]

    # Segment lengths for the profiler label of multi-segment batches: a host
    # read, so only when a scope records it and not under CUDA graph capture,
    # which forbids it.
    block_diagonal_segments: list[int] | None = None
    if (
        cu_seqlens.numel() > 2
        and profiler_scopes_enabled()
        and not torch.cuda.is_current_stream_capturing()
    ):
        block_diagonal_segments = sequence_lengths.tolist()

    with create_attention_profiler_scope(
        backend_name="TRITON_ATTN",
        batch_size=batch_size,
        max_query_len=max_seqlen,
        max_seq_len=max_seqlen,
        num_heads=num_heads,
        head_size=head_size,
        num_kv_heads=num_kv_heads,
        dtype=q.dtype,
        is_causal=False,
        v_token_stride=v.stride(0),
        block_diagonal_segments=block_diagonal_segments,
    ):
        context_attention_fwd(
            q,
            k,
            v,
            output,
            b_start_loc=cu_seqlens[:-1],
            b_seq_len=sequence_lengths,
            max_input_len=max_seqlen,
            is_causal=False,
            sliding_window_q=None,
            sliding_window_k=None,
            softmax_scale=scale,
        )

    context_layer = einops.rearrange(output, "(b s) h d -> b s h d", b=batch_size)
    return context_layer


def triton_attn_wrapper_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch_size: int,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty_like(q, memory_format=torch.contiguous_format)


direct_register_custom_op(
    op_name="triton_attn_wrapper",
    op_func=triton_attn_wrapper,
    fake_impl=triton_attn_wrapper_fake,
)


def vit_triton_attn_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch_size: int,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.vllm.triton_attn_wrapper(
        q,
        k,
        v,
        batch_size,
        scale,
        cu_seqlens,
        max_seqlen,
        sequence_lengths,
    )


# Segment lengths per live cu_seqlens tensor, which nothing changes in place:
# the host lengths MMEncoderAttention.maybe_recompute_cu_seqlens made it from,
# else read back from the device once. An entry goes with its tensor.
_RDNA_SEG_LENS: dict[int, list[int]] = {}


def _remember_rdna_seg_lens(cu_seqlens: torch.Tensor, seg_lens: list[int]) -> None:
    key = id(cu_seqlens)
    if key not in _RDNA_SEG_LENS:
        weakref.finalize(cu_seqlens, _RDNA_SEG_LENS.pop, key, None)
    _RDNA_SEG_LENS[key] = seg_lens


def remember_rdna_cu_seqlens(cu_seqlens: torch.Tensor, host: np.ndarray) -> None:
    """Note the host lengths of cu_seqlens."""
    _remember_rdna_seg_lens(cu_seqlens, np.diff(host).tolist())


def _rdna_segment_lengths(cu_seqlens: torch.Tensor) -> list[int]:
    seg_lens = _RDNA_SEG_LENS.get(id(cu_seqlens))
    if seg_lens is None:
        # The plan follows the host, as Triton's segment lengths do.
        with gpu_sync_allowed():
            bounds = cu_seqlens.tolist()
        seg_lens = [b - a for a, b in zip(bounds, bounds[1:])]
        _remember_rdna_seg_lens(cu_seqlens, seg_lens)
    return seg_lens


def rdna_attn_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch_size: int,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
) -> torch.Tensor:
    """ROCM_RDNA_ATTN's kernels, else triton_attn_wrapper."""
    # VllmConfig refuses cudagraph_mm_encoder with this backend: its launches
    # follow the host's segment lengths, which a graph would replay unchanged.
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("ROCM_RDNA_ATTN cannot run under CUDA graph capture")

    if scale is None:
        scale = q.shape[-1] ** -0.5
    qf, kf, vf = (einops.rearrange(x, "b s ... -> (b s) ...") for x in (q, k, v))
    why = rocm_rdna_encoder.unsupported(qf, kf.shape[1])
    if why is not None:
        logger.info_once("ROCM_RDNA_ATTN mm-encoder call on TRITON_ATTN: %s", why)
        return triton_attn_wrapper(q, k, v, batch_size, scale, cu_seqlens, max_seqlen)
    seg_lens = (
        [q.size(1)] * batch_size
        if cu_seqlens is None
        else _rdna_segment_lengths(cu_seqlens)
    )
    with create_attention_profiler_scope(
        backend_name="ROCM_RDNA_ATTN",
        batch_size=batch_size,
        max_query_len=max(seg_lens, default=0),
        max_seq_len=max(seg_lens, default=0),
        num_heads=qf.shape[1],
        head_size=qf.shape[2],
        num_kv_heads=kf.shape[1],
        dtype=q.dtype,
        is_causal=False,
        v_token_stride=vf.stride(0),
        block_diagonal_segments=seg_lens if len(seg_lens) > 1 else None,
    ):
        output = rocm_rdna_encoder.forward(qf, kf, vf, seg_lens, scale)
    return einops.rearrange(output, "(b s) h d -> b s h d", b=batch_size)


direct_register_custom_op(
    op_name="rdna_attn_wrapper",
    op_func=rdna_attn_wrapper,
    fake_impl=triton_attn_wrapper_fake,
)


def vit_rdna_attn_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    batch_size: int,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.vllm.rdna_attn_wrapper(
        q, k, v, batch_size, scale, cu_seqlens, max_seqlen
    )


def apply_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Input shape:
    (batch_size x seq_len x num_heads x head_size)
    """
    q, k, v = (einops.rearrange(x, "b s h d -> b h s d") for x in [q, k, v])

    # NOTE: No profiler scope here. The SDPA op is already wrapped by the
    # encoder-layer scope in MMEncoderAttention._forward_sdpa (matching how
    # FLASH_ATTN / TRITON_ATTN are counted). Adding a second scope with the
    # same name here caused torch profiler key_averages() to count every
    # SDPA op twice (inflating "Calls" and "CUDA total" ~2x).
    if current_platform.is_zen_cpu() and hasattr(torch.ops.zentorch, "zentorch_sdpa"):
        # Schema: (query, key, value, dropout_p=0., is_causal=False, *,
        # attn_mask=None, scale=None) -> (attention, logsumexp).
        # No enable_gqa: GQA is inferred from key.size(1) vs query.size(1).
        output, _ = torch.ops.zentorch.zentorch_sdpa(
            q, k, v, dropout_p=0.0, is_causal=False, scale=scale
        )
    else:
        output = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, scale=scale, enable_gqa=enable_gqa
        )
    output = einops.rearrange(output, "b h s d -> b s h d ")
    return output


# TODO: Once we have a torch 2.10, we can use tensor slices
# so we won't need to wrap this in custom ops
def torch_sdpa_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    # Never remove the contiguous logic for ROCm
    # Without it, hallucinations occur with the backend
    if current_platform.is_rocm():
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

    if cu_seqlens is None:
        return apply_sdpa(q, k, v, scale=scale, enable_gqa=enable_gqa).contiguous()

    outputs = []

    # `torch.split` needs Python int sizes.
    with gpu_sync_allowed():
        lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    q_chunks = torch.split(q, lens, dim=1)
    k_chunks = torch.split(k, lens, dim=1)
    v_chunks = torch.split(v, lens, dim=1)
    for q_i, k_i, v_i in zip(q_chunks, k_chunks, v_chunks):
        output_i = apply_sdpa(q_i, k_i, v_i, scale=scale, enable_gqa=enable_gqa)
        outputs.append(output_i)
    context_layer = torch.cat(outputs, dim=1)
    return context_layer


def torch_sdpa_wrapper_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    return torch.empty_like(q, memory_format=torch.contiguous_format)


direct_register_custom_op(
    op_name="torch_sdpa_wrapper",
    op_func=torch_sdpa_wrapper,
    fake_impl=torch_sdpa_wrapper_fake,
)


def vit_torch_sdpa_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    return torch.ops.vllm.torch_sdpa_wrapper(
        q, k, v, scale, cu_seqlens, enable_gqa=enable_gqa
    )


def flashinfer_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    workspace_buffer: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    o_data_type: torch.dtype | None = None,
) -> torch.Tensor:
    from flashinfer.prefill import cudnn_batch_prefill_with_kv_cache

    is_reshaped = q.dim() == 4

    if is_reshaped:
        reshape_batch_size = q.shape[0]
        q, k, v = (einops.rearrange(x, "b s ... -> (b s) ...") for x in [q, k, v])
    # cuDNN <= 9.10.2.21 requires q, k to be contiguous
    # this comes with no cost for ViTs with RoPE because
    # RoPE has already made q and k contiguous.
    q, k = q.contiguous(), k.contiguous()

    assert cu_seqlens is not None
    assert max_seqlen is not None
    assert sequence_lengths is not None
    assert len(cu_seqlens) % 2 == 0, "cu_seqlens must be divisible by 2"
    cu_seqlength = len(cu_seqlens) // 2
    batch_offsets_qko = cu_seqlens[:cu_seqlength].view(-1, 1, 1, 1)
    batch_offsets_v = cu_seqlens[cu_seqlength:].view(-1, 1, 1, 1)
    sequence_lengths = sequence_lengths.view(-1, 1, 1, 1)
    # `cudnn_batch_prefill_with_kv_cache` needs Python ints for the
    # max-token-per-seq bounds.
    with gpu_sync_allowed():
        max_seqlen = max_seqlen.item()

    output_buffer = torch.empty_like(
        q,
        dtype=o_data_type,
        memory_format=torch.contiguous_format,
    )
    output, _ = cudnn_batch_prefill_with_kv_cache(
        q,
        k,
        v,
        scale,
        workspace_buffer,
        max_token_per_sequence=max_seqlen,
        max_sequence_kv=max_seqlen,
        actual_seq_lens_q=sequence_lengths,
        actual_seq_lens_kv=sequence_lengths,
        causal=False,
        return_lse=False,
        batch_offsets_q=batch_offsets_qko,
        batch_offsets_k=batch_offsets_qko,
        batch_offsets_v=batch_offsets_v,
        batch_offsets_o=batch_offsets_qko,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        o_data_type=o_data_type,
        out=output_buffer,
    )

    if is_reshaped:
        output = einops.rearrange(output, "(b s) h d -> b s h d", b=reshape_batch_size)

    return output


def vit_flashinfer_wrapper_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    workspace_buffer: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    o_data_type: torch.dtype | None = None,
) -> torch.Tensor:
    return torch.empty_like(
        q,
        dtype=o_data_type,
        memory_format=torch.contiguous_format,
    )


direct_register_custom_op(
    op_name="flashinfer_wrapper",
    op_func=flashinfer_wrapper,
    fake_impl=vit_flashinfer_wrapper_fake,
)


def vit_flashinfer_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    workspace_buffer: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    o_data_type: torch.dtype | None = None,
) -> torch.Tensor:
    return torch.ops.vllm.flashinfer_wrapper(
        q,
        k,
        v,
        scale,
        workspace_buffer,
        cu_seqlens,
        max_seqlen,
        sequence_lengths,
        q_scale,
        k_scale,
        v_scale,
        o_data_type,
    )
