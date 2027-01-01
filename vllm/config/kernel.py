# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from collections.abc import Callable, Iterable
from dataclasses import asdict, fields
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

from pydantic import Field, field_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.parallel import ParallelConfig

logger = init_logger(__name__)


@config
class IrOpPriorityConfig:
    """Configuration for vLLM IR op priority for dispatching/lowering during the
    forward pass. Each member is a list of strings, which will be installed
    in worker init via vllm.ir.ops.<op_name>.set_default().
    A single comma-separated string is accepted as well,

    If specified manually, platform defaults will be appended to the lists.
    See KernelConfig.set_platform_defaults().
    """

    rms_norm: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.rms_norm"""

    fused_add_rms_norm: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.fused_add_rms_norm"""

    gelu_and_mul_sparse: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.gelu_and_mul_sparse"""

    rotary_embedding: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.rotary_embedding"""

    rotary_embedding_query_only: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.rotary_embedding_query_only"""

    def compile_factors(self) -> CompileFactors:
        """Produces a hash unique to the pass configuration.
        Any new fields that affect compilation should be added to the hash.
        Any future fields that don't affect compilation should be excluded.

        Also, manually add IR op impl UUIDs to make sure they affect the compile cache.
        """
        factors = get_compile_factors(self, set())

        # Implementations are hidden from Dynamo,
        # so they don't show up in the traced files list.
        from vllm.ir.op import IrOp
        from vllm.platforms import current_platform

        current_platform.import_ir_kernels()

        assert "_impls" not in factors
        factors["_impls"] = {
            name: {
                provider: IrOp.registry[name].impls[provider].uuid() for provider in p
            }
            for name, p in asdict(self).items()  # type: ignore[call-overload]
        }

        return factors

    @field_validator("*", mode="before")
    @classmethod
    def _to_list_str(cls, value: str | list[str]):
        if isinstance(value, str):
            value = value.replace(" ", "").split(",")

        assert all(isinstance(v, str) for v in value)
        return value

    def _iter_op_priorities(self):
        """Yield (IrOp, priority_list) for each field, after importing platform
        kernels and validating each entry.
        """
        from vllm.ir.op import IrOp
        from vllm.platforms import current_platform

        current_platform.import_ir_kernels()

        for field in fields(self):  # type: ignore[arg-type]
            op_priority = getattr(self, field.name)
            assert op_priority is not None, (
                f"IR op priority for {field.name} must be set"
            )
            logger.debug("Setting IR op priority for %s to %s", field.name, op_priority)
            yield IrOp.registry[field.name], op_priority

    def set_default(self) -> None:
        """Permanently set the IR op priority for all op members."""
        for ir_op, op_priority in self._iter_op_priorities():
            ir_op.set_default(op_priority)

    @contextlib.contextmanager
    def set_priority(self):
        """Context manager to set the IR op priority for all op members.
        It also imports IR kernel implementations for the current platform
        to ensure all implementations are made available.
        """
        with contextlib.ExitStack() as stack:
            for ir_op, op_priority in self._iter_op_priorities():
                stack.enter_context(ir_op.set_priority(op_priority))
            yield

    @classmethod
    def with_default(
        cls, default: list[str], /, **kwargs: list[str]
    ) -> "IrOpPriorityConfig":
        """A helper to create an IrOpPriorityConfig where fields not specified in kwargs
        use the given default list.
        """
        for field in fields(cls):  # type: ignore[arg-type]
            if field.name not in kwargs:
                kwargs[field.name] = list(default)

        return cls(**kwargs)


InTreeMoEBackend = Literal[
    "auto",
    "triton",
    "batched_triton",
    "deep_gemm",
    "deep_gemm_mega_moe",
    "cutlass",
    "flashinfer_trtllm",
    "flashinfer_cutlass",
    "flashinfer_cutedsl",
    "flashinfer_moe_ep_cutedsl",
    "flashinfer_b12x",
    "b12x",
    "flashinfer_moe_ep_mega_deep_gemm",
    "marlin",
    "humming",
    "triton_unfused",
    "aiter",
    "aiter_mega_moe",
    "aiter_triton_mxfp4_bf16",
    "aiter_triton_mxfp4_mxfp4",
    "aiter_flydsl_mxfp4_bf16",
    "aiter_triton_mxfp8_mxfp8",
    "aiter_gluon_a8w4",
    "flydsl",
    "hpc",
    "emulation",
    "rdna3",
    "rdna3_int4_int8",
]
# Out-of-tree platforms add names via `Platform.get_moe_backends`.
MoEBackend = InTreeMoEBackend | str


def validate_moe_backend(moe_backend: str) -> None:
    """Reject names that neither vLLM nor the platform plugin provides."""
    in_tree = get_args(InTreeMoEBackend)
    if moe_backend in in_tree:
        return
    from vllm.platforms import current_platform

    oot = current_platform.get_moe_backends()
    if moe_backend not in oot:
        raise ValueError(
            f"Unknown moe_backend={moe_backend!r}. Expected one of {[*in_tree, *oot]}."
        )


FLASHINFER_MOE_EP_CUTEDSL = "flashinfer_moe_ep_cutedsl"
FLASHINFER_MOE_EP_DEEP_GEMM = "flashinfer_moe_ep_mega_deep_gemm"

# Backends implemented by the shared FlashInfer MoE-EP adapter.
FLASHINFER_MOE_EP_BACKENDS = frozenset(
    {
        FLASHINFER_MOE_EP_CUTEDSL,
        FLASHINFER_MOE_EP_DEEP_GEMM,
    }
)
# Those backends dispatch and combine themselves, so the framework must not
# run a separate all2all around them.
PASSTHROUGH_ALL2ALL_BACKEND: Final = "passthrough"

# "Native" here meaning that the backend does not use the fused MoE path.
# Currently only relevant for the vLLM provided DeepGEMM MegaMoE.,
# TODO: migrate to the fused MoE path ultimately.
NATIVE_MEGA_MOE_BACKENDS = frozenset({"deep_gemm_mega_moe"})

# Every megakernel backend. The FlashInfer variants run through the standard
# fused-MoE model path; the quantization method binds the kernel.
MEGA_MOE_BACKENDS = NATIVE_MEGA_MOE_BACKENDS | FLASHINFER_MOE_EP_BACKENDS

SparseIndexerTopkBackend = Literal[
    "auto",
    "deep_select",
    "cooperative",
    "persistent",
    "per_row",
    "flashinfer",
    "flashinfer_gvr2",
    "torch",
    "aiter",
]

FlashInferSparseMLAKernel = Literal["auto", "trtllm", "prims_ts"]

# DeepGEMM consumes the DeepSeek-V4 MXFP4 checkpoint recipe. CuTeDSL is
# selected by quantization methods and is not architecture-specific.
FLASHINFER_MOE_EP_ARCHITECTURES = frozenset(
    {
        "DeepseekV4ForCausalLM",
        "DeepSeekV4MTPModel",
        "DeepseekV41ForCausalLM",
    }
)


def bind_passthrough_all2all_backend(
    moe_backend: str, parallel_config: "ParallelConfig"
) -> None:
    """Bind `all2all_backend="passthrough"` to MoE backends that own their
    expert-parallel communication (currently the FlashInfer MoE-EP megakernels).

    Such a deployment gets `passthrough` when the all2all backend is left at
    its default and rejects any other explicit choice; the value is meaningless
    with a MoE backend that relies on the framework to communicate. The CLI does
    not offer the value; the early return keeps repeated
    `set_platform_defaults` calls idempotent.
    """
    a2a = parallel_config.all2all_backend
    if moe_backend in FLASHINFER_MOE_EP_BACKENDS:
        if a2a == PASSTHROUGH_ALL2ALL_BACKEND:
            return
        if a2a != "allgather_reducescatter":
            raise ValueError(
                f"moe_backend={moe_backend!r} dispatches and combines itself and "
                f"cannot be paired with all2all_backend={a2a!r}; leave "
                f"--all2all-backend unset."
            )
        logger.info_once(
            "moe_backend=%r: using all2all_backend=%r (dispatch and combine run "
            "inside the MoE backend).",
            moe_backend,
            PASSTHROUGH_ALL2ALL_BACKEND,
        )
        parallel_config.all2all_backend = PASSTHROUGH_ALL2ALL_BACKEND
    elif a2a == PASSTHROUGH_ALL2ALL_BACKEND:
        raise ValueError(
            f"all2all_backend={a2a!r} is only valid with a moe_backend that "
            f"dispatches and combines itself ({sorted(FLASHINFER_MOE_EP_BACKENDS)}),"
            f" got moe_backend={moe_backend!r}."
        )


def validate_flashinfer_moe_ep_model(
    moe_backend: str, architectures: Iterable[str]
) -> None:
    """Reject model-specific FlashInfer MoE-EP backends."""
    if moe_backend != FLASHINFER_MOE_EP_DEEP_GEMM:
        return
    if not any(arch in FLASHINFER_MOE_EP_ARCHITECTURES for arch in architectures):
        raise ValueError(
            f"moe_backend={moe_backend!r} is only supported for DeepSeek-V4 "
            f"models ({sorted(FLASHINFER_MOE_EP_ARCHITECTURES)}), but the "
            f"model is {list(architectures)}."
        )


LinearBackend = Literal[
    "auto",
    "cutlass",
    "flashinfer_cutlass",
    "flashinfer_cutedsl",
    "flashinfer_trtllm",
    "flashinfer_cudnn",
    "flashinfer_b12x",
    "b12x",
    "marlin",
    "humming",
    "triton",
    "deep_gemm",
    "torch",
    "aiter",
    "aiter_gluon",
    "machete",
    "fbgemm",
    "conch",
    "exllama",
    "emulation",
    "xpu",
    "xpu_woq",
]


RDNAHybridW4A16PrefillDequantMode = Literal["enable", "disable"]


@config
class KernelConfig:
    """Configuration for kernel selection and warmup behavior."""

    ir_op_priority: IrOpPriorityConfig = Field(default_factory=IrOpPriorityConfig)
    """
    vLLM IR op priority for dispatching/lowering during the forward pass.
    Platform defaults appended automatically during VllmConfig.__post_init__.

    Deprecated: vLLM IR is being removed, and this option will be removed in
    v0.34.0. Kernels will be selected by the platform, as for other custom ops.
    """

    enable_flashinfer_autotune: bool = None  # type: ignore[assignment]
    """Benchmark FlashInfer kernel implementations during warmup and use the
    fastest. Enabled by default except at `-O0`; disable for faster startup."""

    enable_flashinfer_mm_encoder_autotune: bool = False
    """Include multimodal encoders and projectors in FlashInfer autotuning.
    Disabled by default because profiling can increase startup time. Requires
    enable_flashinfer_autotune and Model Runner V2. Skipped when
    skip_mm_profiling is set."""

    enable_rocm_segmented_attn_autotune: bool = False
    """If True, autotune ROCm segmented attention during kernel warmup on RDNA GPUs."""

    enable_rocm_aiter_gemm_warmup: bool = False
    """If True, run a dummy forward at every AITER tuned-GEMM token bucket up to
    `max_num_batched_tokens` during kernel warmup on ROCm, so AITER builds those
    kernels at startup instead of stalling the first requests that hit each
    bucket. Costs one dummy forward per bucket (164 at 8192 tokens)."""

    # TODO(roberto): Remove after registered CuTeDSL warmups are migrated
    # to the shared JIT warmup infrastructure.
    # https://github.com/vllm-project/vllm/pull/47451
    enable_cutedsl_warmup: bool = True
    """Deprecated: run legacy CuTeDSL warmup providers."""

    enable_jit_warmup: bool = True
    """If True, run JIT compile warmup during kernel warmup."""

    monokernel: bool = False
    """If True, run decode steps on the model's specialized decode (RFC #60904),
    e.g. a persistent kernel covering most or all of a decoder layer. Equivalent
    to `--additional-config '{"decode_backend": "latency_specialized"}'`. Which
    models, hardware and parallel layouts support it is model-specific; an
    unsupported deployment is refused at startup."""

    rocm_gluon_latent_up_proj: bool = False
    """If True, on gfx1250 the Kimi-K3 latent-MoE up-projection shard runs on
    aiter's Gluon gemm_a16w16 with an in-kernel residual add (one fp32 rounding,
    as addmm_) for batches of up to 16 tokens, instead of the hipBLASLt addmm_."""

    rocm_merged_moe_front: bool = False
    """If True, on gfx1250 the Kimi-K3 MoE front (router, latent down-projection
    and shared-expert gate_up) runs as one merged aiter Gluon GEMM with the SiTU
    epilogue for batches of up to 16 tokens, as gfx950 does with hipBLASLt."""

    rocm_latent_moe_monokernel: bool = False
    """If True, on gfx1250 the Kimi-K3.1 TP4 latent-MoE decode layer runs on the
    Gluon/Triton hardware-TDM monokernels for batches up to
    rocm_latent_moe_monokernel_max_tokens (auto-falling back above M*)."""

    rocm_latent_moe_monokernel_max_tokens: int = Field(default=64, ge=1, le=128)
    """Largest decode batch size routed to rocm_latent_moe_monokernel (M* = 64)."""

    rocm_moe_front_gemm: bool = False
    """If True, on gfx1250 the front of a Kimi-K3.1 TP4 latent-MoE layer (router,
    latent down-projection, shared-expert gate_up with its activation) runs as one
    AITER GEMM launch for steps above the MoE monokernel's limit and up to
    rocm_moe_front_gemm_max_tokens. Takes the place of rocm_merged_moe_front."""

    rocm_moe_front_gemm_max_tokens: int = Field(default=7168, ge=1, le=8192)
    """Largest step that runs rocm_moe_front_gemm; larger ones run three GEMMs."""

    rocm_fast_situ_and_mul: bool = False
    """If True, on gfx1250 the SiTU activation of the Kimi-K3 MLPs (beta 4, linear
    beta 25) runs on AITER's situ_and_mul_gfx1250. It also reads the interleaved
    gate_up output of rocm_latent_moe_monokernel and rocm_moe_front_gemm as it is,
    which the default kernel needs reordered first."""

    rocm_latent_moe_routed_first: bool = False
    """If True, the Kimi-K3 ROCm latent MoE captures its routed experts before the
    aux-stream shared experts (same fork point and kernels), so HIP graph replay
    keeps the routed chain on the launch queue and the cross-queue fork/join hops
    land on the shorter shared branch instead of the critical path."""

    rocm_kda_decode_monokernel: bool = False
    """If True, on gfx1250 the Kimi-K3.1 KDA decode layer runs f_b_proj, the short
    conv, the FP32 recurrence (ReplaySSM records included) and the gated RMSNorm as
    one HIP launch instead of the f_b_proj GEMM plus AITER's Gluon KDA kernel."""

    rocm_fused_dsa_prologue: bool = False
    """If True, on gfx1250 the Kimi-K3 MXFP4 DSA indexer runs its key LayerNorm,
    key quant + cache write, query quant and head weights as one Triton launch
    (bitwise the same bytes) instead of a copy, F.layer_norm and three kernels."""

    rocm_gluon_decode_topk: bool = False
    """If True, on gfx1250 the Kimi-K3.1 indexer's decode top-k (DCP and DCP1)
    runs on aiter's Gluon row-split kernel (top_k_per_row_decode_gluon) instead
    of the one-block radix kernel for steps of up to 64 rows, each row split
    over many workgroups. Under DCP the indices, order and values are the same;
    at DCP1, and on the paged MXFP4 indexer's dense decode, the indices come
    back in ascending order with smallest-index ties."""

    rocm_dsa_decode_monokernel: bool = False
    """If True, on gfx1250 a Kimi-K3.1 DSA layer runs decode-only steps of up to
    128 rows (under DCP1 or DCP2/4/8) with the fused monokernel chain: tuned
    merged front/mid GEMMs, fused indexer prologue + fp8_k3_mla_640 KV pack,
    zero-logits-HBM fused MXFP4 indexer logits + exact top-2048 (with scores
    under DCP and fused score-only DCP merge), tuned sparse MLA + 1-launch
    empty-shard mask + head-major LSE combine, and fused Gluon TDM+WMMA W_UV +
    sigmoid output gate. Any other step (or rows > 128) automatically falls back
    to the production path."""

    rocm_fused_ar_attn_res: bool = False
    """If True, on gfx1250 the Kimi-K3 attention o_proj and routed-MoE TP
    all-reduces run fused with the AttnRes that consumes them (aiter's Lamport
    one-shot all-reduce + AttnRes kernel) for steps of up to 128 rows; larger
    steps keep the all-reduce followed by AttnRes. The all-reduce is bit-exact;
    the AttnRes output may differ in the last bit (another fp32 sum order)."""

    rocm_attn_res_schedule: bool = False
    """If True, on gfx1250 eager Kimi-K3 steps of more than 1024 rows run AttnRes on
    aiter's mix-ahead schedule: from the fifth block on, one call also computes the
    block mixtures of up to 23 later calls. Allocates 23 FP32 rows per token of the
    largest step it takes (5.4 GB at 8192 rows), which the KV cache loses. Results
    differ in rounding only. Captured graphs, sequence-parallel prefill steps and
    quantized inputs keep the single calls. Weights are read at the first step, so
    do not reload them."""

    rocm_attn_res_schedule_max_tokens: int = Field(default=8192, ge=1025)
    """Largest step that runs rocm_attn_res_schedule. Its buffer has this size."""

    rocm_swa_split_draft_attn: bool = False
    """If True, on gfx1250 the Triton attention backend sends short multi-token
    queries over a causal sliding window (the DSpark drafter) to aiter's
    window-split swa_split_attention instead of unified_attention. Not used
    under VLLM_BATCH_INVARIANT or when the query heads are not a multiple of
    the KV heads."""

    rocm_dspark_draft_monokernel: bool = False
    """If True, on gfx1250 Kimi-K3.1's GQA DSpark drafter runs its decode steps
    on the Gluon/Triton hardware-TDM monokernels in
    vllm/models/kimi_k3/amd/dspark_mono (fused QKV + q/k RMSNorm + NeoX RoPE +
    KV cache insert, fused gate_up + SiLU*mul, fused 5-layer context K/V, fused
    add+RMSNorm, and fused 1-launch/step TDM Markov sampling, paired with stock
    swa_split_attention and row-parallel projections) for up to 128 draft rows.
    Same BF16 precision and exact Markov tokens as production. Other shapes and
    models automatically fall back to the stock path."""

    rocm_dspark_markov_loop: bool = False
    """Run the Markov loop of the DSpark draft monokernel as one launch behind
    the logits gather, for 1 to 8 requests. Same tokens and logits. It replaces
    the shared head kernel, which waits for the other GPUs in every step."""

    rocm_dspark_tp4_pair: bool = False
    """Use the reviewed TP4 communication kernels for small DSpark draft
    monokernel batches on gfx1250. Disable for the original collectives."""

    rocm_sparse_mla_fused_q: bool = False
    """If True, on gfx1250 the Kimi-K3 sparse MLA (fp8_k3_mla_640 cache) passes
    the bf16 (q_nope, q_pe) pair to aiter's sparse_mla_fwd, which quantizes q
    inside the attention kernel (the same bits), instead of packing it first
    with k3_mla_640_q_pack."""

    moe_backend: MoEBackend = "auto"
    """Backend for MoE expert computation kernels. Out-of-tree platforms can
    add names to the in-tree options:

    - "auto": Automatically select the best backend based on model and hardware
    - "triton": Use Triton-based fused MoE kernels
    - "batched_triton": Use batched Triton experts (moe_mmk) on the batched
      activation format ([E_local, max_num_tokens, K])
    - "deep_gemm": Use DeepGEMM kernels (FP8 block-quantized only)
    - "deep_gemm_mega_moe": Use DeepGEMM mega MoE kernels with MXFP4, MXFP8,
      NVFP4 or BF16 experts on SM100, or MXFP4 or 128x128 block-FP8 on SM90
    - "cutlass": Use vLLM CUTLASS kernels
    - "flashinfer_trtllm": Use FlashInfer with TRTLLM-GEN kernels
    - "flashinfer_cutlass": Use FlashInfer with CUTLASS kernels
    - "flashinfer_cutedsl": Use FlashInfer with CuteDSL kernels (NVFP4, and
      MXFP8 with `--all2all-backend deepep_low_latency` or `nixl_ep`, on
      Blackwell; unquantized bf16/fp16 on Hopper)
    - "flashinfer_moe_ep_cutedsl": Use FlashInfer's CuTeDSL MoE-EP
      mega-kernel with NVFP4 or MXFP4 weights on Blackwell (SM100/SM103,
      where MXFP4 checkpoints are requantized to NVFP4 at load, or SM107,
      where MXFP4 runs with MXFP8 activations), or with block-FP8 (128x128)
      or MXFP4 weights on Hopper; requires expert parallelism and NVSHMEM
    - "flashinfer_b12x": Use FlashInfer CuteDSL fused MoE for SM12x
      (RTX Pro 6000 / DGX Spark)
    - "b12x": Use b12x FP4 MoE kernels on SM12x
    - "flashinfer_moe_ep_mega_deep_gemm": Use the FlashInfer moe_ep
      expert-parallel mega-MoE with the DeepGEMM megakernel, which consumes an
      MXFP4 checkpoint verbatim (Blackwell, requires expert parallel;
      DeepSeek-V4 only)
    - "marlin": Use Marlin kernels (weight-only quantization)
    - "humming": Use Humming Mixed Precision kernels
    - "triton_unfused": Use Triton unfused MoE kernels
    - "aiter": Use AMD AITer kernels (ROCm only)
    - "aiter_mega_moe": Use the AITER MegaMoE fused dispatch/GEMM/combine
      kernel (ROCm gfx950, requires DP+EP with a MoRI all2all backend;
      DeepSeek-V4 and V4.1 only)
    - "aiter_triton_mxfp4_bf16": Use the AITER Triton MXFP4 W4A16
      (moe_gemm_a16w4) MoE kernel (ROCm gfx942/gfx950/gfx1250)
    - "aiter_triton_mxfp4_mxfp4": Use the AITER Triton/Gluon MXFP4 W4A4
      (moe_gemm_a4w4) MoE kernel (ROCm gfx1250)
    - "aiter_flydsl_mxfp4_bf16": Use the AITER FlyDSL MXFP4 SiTU MoE kernel
      (a8w4/a4w4, ROCm gfx1250; Kimi-K3). Opt-in only, never auto-selected.
    - "aiter_triton_mxfp8_mxfp8": Use the AITER Triton MXFP8 W8A8
      (moe_gemm_a8w8) MoE kernel (ROCm gfx942)
    - "aiter_gluon_a8w4": Use the AITER Gluon MXFP4 x MXFP8 SiTU MoE chain
      (sigmoid routing, GEMM1 + SiTU, GEMM2 + reduce; ROCm gfx1250; Kimi-K3)
      on the FlyDSL weight layout; batches below aiter_gluon_moe_min_tokens
      run the FlyDSL kernel. Opt-in only, never auto-selected.
    - "flydsl": Use AMD FlyDSL kernels (ROCm only)
    - "rdna3": Use the fused RDNA3 W4A16 HIP kernel (ROCm gfx1100 only)
    - "rdna3_int4_int8": Int4 MoE decode with int8 activations per 32 values
      on RDNA3/RDNA3.5 (ROCm gfx11) for up to 64 tokens, Triton WNA16
      otherwise; auto-selected for `quantization_config.moe.activation`
      `int8_per_group_32`
    - "hpc": Use HPC kernels (FP8 and Hopper only)
    - "emulation": use BF16/FP16 GEMM, dequantizing weights and
                   running QDQ on activations.
    """

    step5_attention_backend: Literal["native", "prims_ts"] = "native"
    """Step5 attention backend. PrimTS supports SM100, SM103 and SM107 and
    handles all FP8 attention and BF16 prefill.
    BF16 decode uses PrimTS for MTP=3/Q=4 batches with at least 32 requests,
    using the padded batch size for full CUDA graphs.
    """

    aiter_gluon_moe_min_tokens: int = Field(default=1, ge=1)
    """With moe_backend="aiter_gluon_a8w4": batches with fewer tokens run the
    AITER FlyDSL MoE kernel (same weights) instead of the Gluon chain."""

    aiter_gluon_moe_a4w4: bool = False
    """With moe_backend="aiter_gluon_a8w4": run the routed experts with MXFP4
    activations (AITER moe_a4w4_forward) instead of MXFP8. Same weights and
    layout; the outputs differ from a8w4, so check accuracy before serving."""

    sparse_indexer_topk_backend: SparseIndexerTopkBackend = "auto"
    """Backend for the DSA sparse indexer top-k kernel. Available options:

    - "auto": Decode uses the pre-existing chain (cooperative -> persistent ->
      per_row) on CUDA and per_row on ROCm; prefill ranks BF16 logits with
      DeepSelect on SM100a/SM103a (except under VLLM_BATCH_INVARIANT) and uses
      top_k_per_row_prefill elsewhere. The other backends are opt-in
    - "deep_select": Use DeepSelect kernels (SM100a/SM103a only)
    - "cooperative": Use vLLM's cooperative_topk kernel
    - "persistent": Use vLLM's persistent_topk kernel (CUDA and ROCm)
    - "per_row": Use vLLM's top_k_per_row_decode kernel
    - "flashinfer": Use FlashInfer's top_k_ragged_transform kernel
    - "flashinfer_gvr2": Use FlashInfer's self-sampling GVR V2 top-k
      (`top_k_varlen(backend="gvr_2")`). SM100 family, fp32 logits, topk in
      {512, 1024, 2048}. Also routes prefill chunks of >= 1024 row-relative
      rows to gvr_2. Its latency depends on the logit distribution (rows with
      strong position skew or many ties at the k-th value are slower)
    - "torch": Use a plain torch.topk implementation (debug reference)
    - "aiter": Use AITER's top_k_per_row_decode kernel (ROCm gfx950 only,
      requires VLLM_ROCM_USE_AITER)

    Explicit values raise RuntimeError when their constraints are not met.

    On SM100 decode without DCP, cooperative and persistent (including auto
    selecting them) read BF16 logits directly and widen scores inside the
    kernel, avoiding a full FP32 logits copy.
    """

    flashinfer_sparse_mla_kernel: FlashInferSparseMLAKernel = "auto"
    """Kernel of the SM100 FLASHINFER_MLA_SPARSE backend for D576 sparse MLA.
    Available options:

    - "auto": prims_ts for nvfp4_ds_mla, and for a per-tensor fp8 cache under
      DCP (decode_context_parallel_size > 1) when it can run; else trtllm-gen
    - "trtllm": trtllm-gen; nvfp4_ds_mla caches cannot use this backend
    - "prims_ts": FlashInfer's task-scheduled sparse MLA decode, also for a
      per-tensor fp8 cache
    """

    linear_backend: LinearBackend = "auto"
    """Backend for linear layer GEMM kernels. Available options:

    Layer types without an implementation from the requested backend use
    automatic selection.

    - "auto": Automatically select the best backend based on model and hardware
    - "cutlass": Use CUTLASS-based kernels
    - "flashinfer_cutlass": Use FlashInfer with CUTLASS kernels
    - "flashinfer_cutedsl": Use FlashInfer with CuTe-DSL kernels
      (BF16, NVFP4, MXFP8, W4A16_NVFP4)
    - "flashinfer_trtllm": Use FlashInfer with TensorRT-LLM kernels
    - "flashinfer_cudnn": Use FlashInfer with cuDNN kernels
    - "flashinfer_b12x": Use FlashInfer b12x CuteDSL NVFP4 GEMM (SM120+)
    - "b12x": Use native B12X FP8 and FP4 linear kernels on SM12x
    - "marlin": Use Marlin kernels
    - "triton": Use Triton-based kernels
    - "deep_gemm": Use DeepGEMM kernels
    - "torch": Use PyTorch native scaled_mm kernels
    - "aiter": Use AMD AITer kernels (ROCm only)
    - "aiter_gluon": Use AMD AITer Gluon kernels (gfx1250 only): the FP8
      per-token x per-channel (PTPC) GEMM
    - "machete": Use Machete kernels (mixed-precision)
    - "fbgemm": Use FBGEMM kernels
    - "conch": Use Conch mixed-precision kernels
    - "exllama": Use Exllama mixed-precision kernels
    - "emulation": Use slow dequant-to-BF16 emulation (for testing only)
    - "xpu": Use XPU kernels
    - "xpu_woq": Use XPU kernels for weight-only quantization (e.g. W8A16)
    """

    linear_backend_per_quant: dict[str, LinearBackend] | None = Field(
        default=None, min_length=1
    )
    """Backend overrides keyed by linear quantization scheme. Overrides take
    precedence over `linear_backend`; for example,
    `{"nvfp4_w4a16": "humming"}`."""

    rdna_hybrid_w4a16_prefill_dequant: RDNAHybridW4A16PrefillDequantMode = "disable"
    """Cache a dense dequantized copy of each weight for the RDNA hybrid W4A16
    linear kernel's prefill GEMM. Applies only on gfx11/gfx12 RDNA GPUs, where
    that kernel is selected; a no-op for every other kernel. Prefill GEMMs
    then run on the dense copy instead of dequantizing int4 every step,
    cutting TTFT by 20-25% on gfx1151 for Qwen3 and Gemma-4. Decode stays on
    int4, so TPOT is unchanged. The copy is ~4x the size of the int4 weight
    and comes out of the gpu_memory_utilization budget, leaving less room for
    KV cache, so it suits unified-memory parts where TTFT matters more than KV
    capacity. Available options:

    - "disable": Keep prefill on the int4 path (default)
    - "enable": Cache every layer's copy; startup fails if they do not fit in
      the budget
    """

    b12x_moe_uncompressed_scales: bool = False
    """Decode `csf`-compressed NVFP4 MoE block scales at load. By default the
    B12X MoE backend keeps them compressed on the GPU and expands the routed
    experts' scales on each call, which saves memory (2.57 GiB on
    Qwen3.8-Flash-Next-FP4-Local) at some latency at higher batch sizes."""

    @field_validator("moe_backend", mode="before")
    @classmethod
    def _normalize_moe_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    @field_validator("moe_backend")
    @classmethod
    def _validate_moe_backend(cls, value: str) -> str:
        validate_moe_backend(value)
        return value

    @field_validator("linear_backend", mode="before")
    @classmethod
    def _normalize_linear_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    @field_validator("sparse_indexer_topk_backend", mode="before")
    @classmethod
    def _normalize_sparse_indexer_topk_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    @field_validator("rdna_hybrid_w4a16_prefill_dequant", mode="before")
    @classmethod
    def _normalize_rdna_hybrid_w4a16_prefill_dequant(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    def compile_factors(self) -> CompileFactors:
        """Produces a hash unique to the pass configuration.
        Any new fields that affect compilation should be added to the hash.
        Any future fields that don't affect compilation should be excluded.
        """
        ignored_factors = {
            "enable_cutedsl_warmup",
            "enable_jit_warmup",
            "enable_flashinfer_autotune",
            "enable_flashinfer_mm_encoder_autotune",
            "enable_rocm_segmented_attn_autotune",
            "enable_rocm_aiter_gemm_warmup",
            "aiter_gluon_moe_min_tokens",
            "rocm_latent_moe_monokernel_max_tokens",
        }
        if self.linear_backend_per_quant is None:
            ignored_factors.add("linear_backend_per_quant")
        return get_compile_factors(self, ignored_factors)

    @field_validator(
        "enable_flashinfer_autotune",
        "enable_cutedsl_warmup",
        "enable_jit_warmup",
        mode="wrap",
    )
    @classmethod
    def _skip_none_validation(cls, value: Any, handler: Callable) -> Any:
        """Skip validation if the value is `None` when initialization is delayed."""
        if value is None:
            return value
        return handler(value)

    def set_platform_defaults(self, vllm_config: "VllmConfig") -> None:
        """Set platform-specific defaults for the kernel config."""
        from vllm.platforms import current_platform

        # `EngineArgs` assigns the field after construction.
        validate_moe_backend(self.moe_backend)
        if vllm_config.model_config is not None:
            validate_flashinfer_moe_ep_model(
                self.moe_backend, vllm_config.model_config.architectures
            )
        bind_passthrough_all2all_backend(self.moe_backend, vllm_config.parallel_config)

        platform_op_priority = current_platform.get_default_ir_op_priority(vllm_config)
        logger.debug(
            "Setting platform-specific IR op priority defaults: %s, user-defined: %s",
            platform_op_priority,
            self.ir_op_priority,
        )
        for op_name, op_priority in asdict(platform_op_priority).items():
            current_op_priority: list[str] = getattr(self.ir_op_priority, op_name)
            if current_op_priority is None:
                setattr(self.ir_op_priority, op_name, op_priority)
            else:
                # Append platform-specific priorities
                # Must be idempotent because vllm_config.set_platform_defaults() may be
                # called multiple times (due to VllmConfig.__post_init__ manual call).
                unique_op_priority = [
                    op for op in op_priority if op not in current_op_priority
                ]
                current_op_priority.extend(unique_op_priority)

        logger.info(
            "Final IR op priority after setting platform defaults: %s",
            self.ir_op_priority,
        )
