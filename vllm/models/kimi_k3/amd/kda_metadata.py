# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Kimi-K3 specialization of GDN attention metadata.

The request classification and cudagraph staging intentionally mirror
`GDNAttentionMetadataBuilder`. Only the FLA chunk metadata is built
differently on device rather than on the host.
"""

from dataclasses import replace

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointMetadata,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, CommonAttentionMetadata
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.worker.gpu import fused_inputs

_BLOCK_T = 256
_MIN_BLOCK_N = 128

# block_m of the fused prefill conv1d in kda.py; shared GDN builder prebuilds only 8
PREFILL_CONV_BLOCK_M = 128


@triton.jit(
    do_not_specialize=[
        "active",
        "batch",
        "state_stride",
        "query_stride",
        "accepted_stride",
    ],
    do_not_specialize_on_alignment=["states", "query", "accepted"],
)
def _stage_kda_spec_kernel(
    states,
    query,
    accepted,
    dst_states,
    dst_query,
    dst_accepted,
    dst_masks,
    dst_tokens,
    active,
    batch,
    state_stride: tl.int64,
    query_stride,
    accepted_stride,
    WIDTH: tl.constexpr,
    PAD: tl.constexpr,
):
    """Populate the five persistent buffers of a uniform spec-only FULL graph."""
    off = tl.arange(0, 64)
    row = off // WIDTH
    state = tl.load(
        states + row * state_stride + off % WIDTH,
        mask=row < active,
        other=PAD,
    )
    tl.store(dst_states + off, state, mask=row < batch)
    # Preserve the device offsets and pad using the last active request.
    q = tl.load(query + tl.minimum(off, active) * query_stride, mask=off <= batch)
    tl.store(dst_query + off, q, mask=off <= batch)
    count = tl.load(accepted + off * accepted_stride, mask=off < active, other=1)
    tl.store(dst_accepted + off, count, mask=off < batch)
    tl.store(dst_masks + off, off < active, mask=off < batch)
    tl.store(dst_tokens + off, off, mask=row < active)


@triton.jit(do_not_specialize=["N"])
def _chunk_metadata_kernel(
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    N,
    BT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    i_n = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    is_seq = offs_n < N
    bos = tl.load(cu_seqlens + offs_n, mask=is_seq, other=0).to(tl.int32)
    eos = tl.load(cu_seqlens + offs_n + 1, mask=is_seq, other=0).to(tl.int32)
    nt = tl.where(is_seq, tl.cdiv(eos - bos, BT), 0)

    base = tl.sum(tl.where(offs_n < i_n, nt, 0))
    num_chunks = tl.sum(tl.where(offs_n == i_n, nt, 0))

    tl.store(chunk_offsets + i_n, base)
    if i_n == 0:
        tl.store(chunk_offsets + N, tl.sum(nt))

    for t0 in range(0, num_chunks, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        mask_t = offs_t < num_chunks
        row = (base + offs_t) * 2
        tl.store(chunk_indices + row, tl.full([BLOCK_T], i_n, tl.int32), mask=mask_t)
        tl.store(chunk_indices + row + 1, offs_t.to(tl.int32), mask=mask_t)


def prepare_chunk_metadata_device(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build FLA chunk metadata on device, with no host<->device transfer."""
    num_seqs = cu_seqlens_cpu.numel() - 1
    seq_lens = cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]
    num_chunks = int(((seq_lens + chunk_size - 1) // chunk_size).sum())

    chunk_indices = torch.empty(
        num_chunks, 2, dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    chunk_offsets = torch.empty(
        num_seqs + 1, dtype=torch.int64, device=cu_seqlens.device
    )
    _chunk_metadata_kernel[(num_seqs,)](
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        num_seqs,
        BT=chunk_size,
        BLOCK_N=max(_MIN_BLOCK_N, next_power_of_2(num_seqs + 1)),
        BLOCK_T=_BLOCK_T,
        num_warps=4,
    )
    return chunk_indices, chunk_offsets


def _to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if PIN_MEMORY:
        t = t.pin_memory()
    return t.to(device, non_blocking=True)


def build_conv1d_chunk_schedule(
    query_start_loc_cpu: torch.Tensor, block_m: int, device: torch.device
) -> dict[str, int | torch.Tensor]:
    """Host-built AITER conv1d chunk schedule: no D2H sync, own buffers."""
    assert query_start_loc_cpu.device.type == "cpu"
    nums = (-(-query_start_loc_cpu.diff() // block_m)).to(torch.int64)
    tot = int(nums.sum())
    batch_ptr = torch.repeat_interleave(
        torch.arange(nums.numel(), dtype=torch.int32), nums
    )
    starts = torch.repeat_interleave(nums.cumsum(0) - nums, nums)
    token_chunk_offset_ptr = (torch.arange(tot, dtype=torch.int64) - starts).to(
        torch.int32
    )
    return {
        "tot": tot,
        "batch_ptr": _to_device(batch_ptr, device),
        "token_chunk_offset_ptr": _to_device(token_chunk_offset_ptr, device),
    }


def _adaptive_verification_enabled(vllm_config: VllmConfig) -> bool:
    speculative_config = vllm_config.speculative_config
    return speculative_config is not None and bool(
        getattr(speculative_config, "enable_adaptive_verification", False)
    )


class KimiK3ROCmKDAMetadataBuilder(GDNAttentionMetadataBuilder):
    # MRV2 can align all Mamba groups in one launch. Each KDA group keeps its
    # own state indices, checkpoint metadata and graph addresses.
    mamba_aligned_state_indices: torch.Tensor | None = None

    def _uniform_spec_graph(
        self,
        m: CommonAttentionMetadata,
        accepted: torch.Tensor | None,
        drafts: torch.Tensor | None,
    ) -> GDNAttentionMetadata | None:
        """Only the fully drafted prefix plus optional empty padding is regular."""
        batch, width = m.num_reqs, self.num_spec + 1
        states = self.mamba_aligned_state_indices
        if (
            states is None
            or drafts is None
            or accepted is None
            or not 1 <= batch <= 8
            or not 2 <= width <= 8
            or not self.use_full_cuda_graph
            or not self.use_spec_decode
            or self._adaptive_verification
            or self.kda_external_records
            or batch > self.decode_cudagraph_max_bs
            or not self.vllm_config.kernel_config.rocm_kda_decode_monokernel
            or not self.vllm_config.cache_config.enable_prefix_caching
            or self.num_speculative_blocks != self.num_spec
            or states.shape != (batch, width)
            or states.stride(1) != 1
            or accepted.shape != (batch,)
            or m.query_start_loc.shape != (batch + 1,)
            or not states.is_cuda
            or states.device != accepted.device
            or states.device != m.query_start_loc.device
            or states.device != self.spec_state_indices_tensor.device
            or drafts.device.type != "cpu"
            or drafts.shape != (batch,)
            or m.query_start_loc_cpu.device.type != "cpu"
            or m.query_start_loc_cpu.shape != (batch + 1,)
        ):
            return None
        # Do not derive GPU inputs from CPU lengths. The host check only selects
        # the same all-spec case handled by GDN, which assumes trailing padding.
        offsets = m.query_start_loc_cpu.tolist()
        tokens = offsets[-1]
        active = tokens // width
        if (
            not 1 <= active <= batch
            or tokens != active * width
            or not self._stage_spec_decode(0, 0, active, tokens)
            or offsets
            != list(range(0, tokens + 1, width)) + [tokens] * (batch - active)
            or drafts.tolist() != [self.num_spec] * active + [-1] * (batch - active)
        ):
            return None

        _stage_kda_spec_kernel[(1,)](
            states,
            m.query_start_loc,
            accepted,
            self.spec_state_indices_tensor,
            self.spec_query_start_loc,
            self.num_accepted_tokens,
            self.spec_sequence_masks,
            self.spec_token_indx,
            active,
            batch,
            states.stride(0),
            m.query_start_loc.stride(0),
            accepted.stride(0),
            WIDTH=width,
            PAD=NULL_BLOCK_ID,
            num_warps=1,
        )
        return GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=active,
            num_spec_decode_tokens=tokens,
            num_actual_tokens=m.num_actual_tokens,
            spec_query_start_loc=self.spec_query_start_loc[: batch + 1],
            spec_state_indices_tensor=self.spec_state_indices_tensor[:batch],
            spec_sequence_masks=self.spec_sequence_masks[:batch],
            spec_sequence_masks_cpu=drafts >= 0,
            spec_token_indx=self.spec_token_indx[:tokens],
            non_spec_token_indx=self.non_spec_token_indx[:0],
            num_accepted_tokens=self.num_accepted_tokens[:batch],
            uniform_spec_sequence_length=width,
        )

    def _fused_spec_graph(
        self, step: dict, m: CommonAttentionMetadata, drafts: torch.Tensor
    ) -> GDNAttentionMetadata:
        """Views of the graph buffers that `FusedStepInputs.flush()` writes."""
        batch, num_spec = step["num_reqs"], step["num_spec"]
        assert batch == m.num_reqs
        spec_tokens = min(num_spec * (self.num_spec + 1), step["tokens"])
        return GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=num_spec,
            num_spec_decode_tokens=step["tokens"],
            num_actual_tokens=m.num_actual_tokens,
            spec_query_start_loc=self.spec_query_start_loc[: batch + 1],
            spec_state_indices_tensor=self.spec_state_indices_tensor[:batch],
            spec_sequence_masks=self.spec_sequence_masks[:batch],
            spec_sequence_masks_cpu=drafts >= 0,
            spec_token_indx=self.spec_token_indx[:spec_tokens],
            non_spec_token_indx=self.non_spec_token_indx[:0],
            num_accepted_tokens=self.num_accepted_tokens[:batch],
            uniform_spec_sequence_length=step["uniform"],
            spec_record_rows=self.spec_record_rows[:batch],
        )

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls: type["KimiK3ROCmKDAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        if not _adaptive_verification_enabled(vllm_config):
            return None
        return max_decode_query_len(vllm_config)

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        fused = fused_inputs.current()
        if fused is not None and (step := fused.add_kda(self)) is not None:
            return self._fused_spec_graph(
                step, common_attn_metadata, num_decode_draft_tokens_cpu
            )
        uniform = self._uniform_spec_graph(
            common_attn_metadata, num_accepted_tokens, num_decode_draft_tokens_cpu
        )
        if uniform is not None:
            return uniform
        attn_metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            fast_build,
        )
        if attn_metadata.nums_dict is not None:
            # Same non-spec query_start_loc the base builder schedules over.
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
            if attn_metadata.spec_sequence_masks_cpu is not None:
                query_lens_cpu = query_start_loc_cpu.diff()[
                    ~attn_metadata.spec_sequence_masks_cpu
                ]
                query_start_loc_cpu = torch.zeros(
                    query_lens_cpu.numel() + 1, dtype=torch.int32
                )
                torch.cumsum(query_lens_cpu, dim=0, out=query_start_loc_cpu[1:])
            attn_metadata.nums_dict[PREFILL_CONV_BLOCK_M] = build_conv1d_chunk_schedule(
                query_start_loc_cpu,
                PREFILL_CONV_BLOCK_M,
                common_attn_metadata.query_start_loc.device,
            )
        if (
            attn_metadata.uniform_spec_sequence_length is not None
            and _adaptive_verification_enabled(self.vllm_config)
        ):
            attn_metadata = replace(attn_metadata, uniform_spec_sequence_length=None)
        if attn_metadata.checkpoint is None:
            return attn_metadata
        # The shared builder keys checkpoint rows on every request; the ROCm
        # prefill path indexes them by prefill_query_start_loc, so rebuild with
        # those rows.
        checkpoint = self._build_checkpoint_metadata(
            common_attn_metadata, attn_metadata, num_decode_draft_tokens_cpu
        )
        rows = None
        if checkpoint is not None:
            # Once per step: FlashKDA skips negative rows, vLLM marks none as NULL.
            idx = checkpoint.state_indices
            rows = torch.where(idx != NULL_BLOCK_ID, idx, -1)
        return replace(attn_metadata, checkpoint=checkpoint, checkpoint_rows=rows)

    def _build_checkpoint_metadata(
        self,
        m: CommonAttentionMetadata,
        attn_metadata: GDNAttentionMetadata,
        num_decode_draft_tokens_cpu: torch.Tensor | None,
    ) -> MambaPrefillCheckpointMetadata | None:
        if attn_metadata.num_prefills == 0:
            return None
        # request_rows must line up with prefill_query_start_loc, either the
        # prefill tail of a decode-first batch, or every non-spec row
        # including padding
        num_decodes = attn_metadata.num_decodes
        request_rows = list(
            range(num_decodes, num_decodes + attn_metadata.num_prefills)
        )
        if attn_metadata.spec_sequence_masks is not None:
            assert num_decode_draft_tokens_cpu is not None
            request_rows = (
                (num_decode_draft_tokens_cpu < 0).nonzero().flatten().tolist()
            )
        return self.checkpoint_builder.build(m, request_rows)

    def _build_chunk_metadata(
        self,
        prefill_query_start_loc: torch.Tensor,
        prefill_query_start_loc_cpu: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return prepare_chunk_metadata_device(
            prefill_query_start_loc,
            prefill_query_start_loc_cpu,
            FLA_CHUNK_SIZE,
        )


class KimiK3ROCmKDABackend(GDNAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "KIMI_K3_KDA_ROCM"

    @staticmethod
    def get_builder_cls() -> type[KimiK3ROCmKDAMetadataBuilder]:
        return KimiK3ROCmKDAMetadataBuilder

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True
