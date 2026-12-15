// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the wvSplitK skinny GEMM; kernels in skinny_gemms.cuh.
#include <stdexcept>
#include <string>
#include <type_traits>

#include "skinny_gemms.cuh"

torch::Tensor wvSplitK(const at::Tensor& in_a, const at::Tensor& in_b,
                       const std::optional<at::Tensor>& in_bias,
                       const int64_t CuCount) {
  auto M_in = in_a.size(0);
  auto K_in = in_a.size(1);
  auto N_in = in_b.size(0);
  auto Kap_in = in_a.stride(0);
  auto Kbp_in = in_b.stride(0);
  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  TORCH_CHECK(in_a.dtype() == in_b.dtype());
  TORCH_CHECK(K_in % 8 == 0, "k % 8 == 0");
  TORCH_CHECK(in_a.dtype() == torch::kFloat16 ||
              in_a.dtype() == torch::kBFloat16);

  auto out_c = torch::empty(
      {N_in, M_in},
      torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  dim3 grid(CuCount);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_a));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_lds_len = get_lds_size() / 2;

// WVSPLITK_CFG_AC arguments are: (THRDS, WVPRGRP, YTILE, UNRL, N, A_CHUNK).
//   THRDS   = wavefront width (32 on GFX11/GFX12, 64 on GFX9)
//   WVPRGRP = waves per group
//   YTILE   = output rows per thread tile
//   UNRL    = K-loop unroll factor
//   N       = batch size (passed through from the switch in wvSplitK)
//   A_CHUNK = elements per thread per load; above 8 it needs K % A_CHUNK == 0
#define WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N, _AC)             \
  {                                                                           \
    dim3 block(_THRDS, _WVPRGRP);                                             \
    int __wvPrGrp = mindiv(M_in, CuCount * _YTILE, _WVPRGRP);                 \
    if ((Kbp_in * N_in <= max_lds_len) && (M_in % _YTILE == 0))               \
      wvSplitK_hf_sml_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>      \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
    else if (Kbp_in * N_in <= max_lds_len * 1.2)                              \
      wvSplitK_hf_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>          \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
    else                                                                      \
      wvSplitK_hf_big_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>      \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
  }

#define WVSPLITK_CFG(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N) \
  WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N, 8)

// bf16 at N=5 on wave64 spills at YTILE 3 and 4 (its dot product widens to
// f32), so it stays at YTILE 2. fp16 and wave32 do not spill there.
#define WVSPLIT_TILE_GENERIC(_THRDS, _WVPRGRP, _sYT, __N) \
  {                                                       \
    bool fit_lds = (Kbp_in * N_in <= max_lds_len);        \
    if (_sYT <= 1)                                        \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 1, 4, __N)           \
    else if (__N == 5 && _THRDS == 64 &&                  \
             std::is_same_v<fptype, __hip_bfloat16>)      \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 2, 2, __N)           \
    else if ((__N == 1) || (!fit_lds) || (_sYT <= 4 * 2)) \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 2, 2, __N)           \
    else if (_sYT <= 4 * 3)                               \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 3, 2, __N)           \
    else if (__N == 4)                                    \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 4, 1, __N)           \
    else                                                  \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 4, 2, __N)           \
  }

// gfx1151 and the gfx1150 class take the tile that a sweep of every
// non-spilling (YTILE, UNRL, A_CHUNK, WVPRGRP) found within ~1% of the best
// one for nearly every (M, K, N) on that arch: 99.3-99.5% of the per-shape
// best on average (benchmarks/kernels/sweep_bf16_kernel.py). The other archs
// keep the generic rows.
#define WVSPLIT_TILE_CFG(_THRDS, _WVPRGRP, _sYT, __N)      \
  {                                                        \
    if constexpr (_THRDS == 32) {                          \
      if (on_gfx1151()) {                                  \
        if (K_in < 1024 || K_in % 16 != 0)                 \
          WVSPLITK_CFG(_THRDS, _WVPRGRP, 2, 4, __N)        \
        else                                               \
          WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, 1, 4, __N, 16) \
      } else if (on_gfx1150_class()) {                     \
        if (K_in % 16 != 0)                                \
          WVSPLITK_CFG(_THRDS, _WVPRGRP, 1, 4, __N)        \
        else if (_sYT <= 8)                                \
          WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, 1, 2, __N, 16) \
        else                                               \
          WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, 2, 1, __N, 16) \
      } else                                               \
        WVSPLIT_TILE_GENERIC(_THRDS, _WVPRGRP, _sYT, __N)  \
    } else                                                 \
      WVSPLIT_TILE_GENERIC(_THRDS, _WVPRGRP, _sYT, __N)    \
  }

#define WVSPLIT_TILE(_sYT, __N)                                             \
  {                                                                         \
    constexpr bool any32 = std::ranges::any_of(kRocmArchs, is_gfx<11, 12>); \
    constexpr bool all32 = std::ranges::all_of(kRocmArchs, is_gfx<11, 12>); \
    if constexpr (any32) {                                                  \
      if (all32 || on_gfx<11, 12>()) { /* gfx11xx/GFX12, wave32 */          \
        WVSPLIT_TILE_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, _sYT, __N)           \
      }                                                                     \
    }                                                                       \
    if constexpr (!all32) {                                                 \
      if (!any32 || !on_gfx<11, 12>()) { /* GFX9, wave64 */                 \
        WVSPLIT_TILE_CFG(/*THRDS=*/64, /*WVPRGRP=*/16, _sYT, __N)           \
      }                                                                     \
    }                                                                       \
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_b.scalar_type(), "wvSplitK", [&] {
    using fptype = typename scalar<scalar_t>::type;
    fptype* af4 = reinterpret_cast<fptype*>(in_a.data_ptr());
    const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.data_ptr());
    const fptype* biasf4 =
        (in_bias.has_value() && in_bias->numel() > 0)
            ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
            : nullptr;
    fptype* c = reinterpret_cast<fptype*>(out_c.data_ptr());

    // first shoot for biggest tile-size that keeps all simd busy,
    // then cut the active waves to balance their distribution...
    int sYT = (M_in + CuCount * 4 - 1) / (CuCount * 4);

    switch (N_in) {
      case 1:
        WVSPLIT_TILE(sYT, 1)
        break;
      case 2:
        WVSPLIT_TILE(sYT, 2)
        break;
      case 3:
        WVSPLIT_TILE(sYT, 3)
        break;
      case 4:
        WVSPLIT_TILE(sYT, 4)
        break;
      case 5:
        WVSPLIT_TILE(sYT, 5)
        break;
      default:
        throw std::runtime_error(
            "Unsupported N value: " + std::to_string(M_in) + "," +
            std::to_string(K_in) + "," + std::to_string(N_in));
    }
  });
  return out_c;
}

// META3-2: bf16/fp16 wvSplitK with a FUSED_SILU_MUL preamble.
//
// in_a: weight   [M, K]   (bf16/fp16)         (wvSplitK convention: in_a)
// in_b: activation [N=1, 2*K]  packed [gate(K) | up(K)] per row
// in_bias: optional bias
// out:  [N=1, M]
//
// Mirrors the int4 EXPERIMENT-g `fuse_silu_mul` flag but specialized to a
// single-call entry point so we don't have to retrofit the existing
// wvSplitK dispatch macros (which cover N=1..5 and 3 LDS-residency
// regimes).  Only the N=1 sml path is implemented; the caller (Python)
// is responsible for falling back to the unfused wvSplitK + silu_and_mul
// when preconditions don't hold.
//
// Note on parameter naming: the wvSplitK kernel's C-side argument names
// are confusingly cross-mapped vs. the wrapper's local variable names.
// Inside the kernel, `B` is the weight (= in_a here) and `A` is the
// activation (= in_b).  We mirror the original wvSplitK wrapper's call
// pattern so the kernel sees (B=af4=weight, A=bf4=activation) exactly as
// it does in the unfused path.
torch::Tensor wvSplitK_fused_silu_mul(const at::Tensor& in_a,
                                      const at::Tensor& in_b,
                                      const std::optional<at::Tensor>& in_bias,
                                      const int64_t CuCount) {
  auto M_in = in_a.size(0);      // weight output dim
  auto K_in = in_a.size(1);      // weight K (compute K)
  auto N_in = in_b.size(0);      // batch (must be 1)
  auto two_K = in_b.size(1);     // activation's last dim (must be 2*K)
  auto Kap_in = in_a.stride(0);  // weight row stride (passed as kernel's
                                 // Kbp); = K_in normally
  auto Kbp_in = in_b.stride(0);  // activation row stride (passed as
                                 // kernel's Kap); = 2*K_in normally

  TORCH_CHECK(in_a.dtype() == in_b.dtype(),
              "wvSplitK_fused_silu_mul: dtype mismatch");
  TORCH_CHECK(
      in_a.dtype() == torch::kFloat16 || in_a.dtype() == torch::kBFloat16,
      "wvSplitK_fused_silu_mul: only fp16/bf16 supported");
  TORCH_CHECK(K_in % 8 == 0,
              "wvSplitK_fused_silu_mul: K must be multiple of 8");
  TORCH_CHECK(N_in == 1, "wvSplitK_fused_silu_mul: only N=1 supported, got ",
              N_in);
  TORCH_CHECK(two_K == 2 * K_in,
              "wvSplitK_fused_silu_mul: in_b.size(-1) must equal 2*K=",
              2 * K_in, ", got ", two_K);

  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  auto out_c = torch::empty(
      {N_in, M_in},
      torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_a));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_lds_len = get_lds_size() / 2;

  // sml-path precondition: post-silu_mul K elements per row must fit LDS.
  // (The fused load reads 2*K from global but only K go into LDS.)
  TORCH_CHECK(K_in * N_in <= max_lds_len,
              "wvSplitK_fused_silu_mul: K*N must fit LDS (K=", K_in,
              ", N=", N_in, ", max_lds_len=", max_lds_len, ")");

  dim3 grid(CuCount);

  // Pick a small fixed config that matches what the unfused wvSplitK
  // dispatcher chooses for the canonical Qwen3.5-MoE shared_expert
  // down-projection (N=1, K=512, M=2048 on gfx1151): per the
  // WVSPLIT_TILE_CFG macro for K_in <= 2048 case, this lands at
  // THRDS=32, WvPrGrp=16, YTILE=1, UNRL=4 on wave32 (gfx1x) and
  // THRDS=64, WvPrGrp=16, YTILE=2, UNRL=2 on wave64 (gfx9).
  AT_DISPATCH_REDUCED_FLOATING_TYPES(
      in_b.scalar_type(), "wvSplitK_fused_silu_mul", [&] {
        using fptype = typename scalar<scalar_t>::type;
        fptype* af4 = reinterpret_cast<fptype*>(in_a.data_ptr());
        const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.data_ptr());
        const fptype* biasf4 =
            (in_bias.has_value() && in_bias->numel() > 0)
                ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
                : nullptr;
        fptype* c = reinterpret_cast<fptype*>(out_c.data_ptr());

        const bool use_wave32 = on_gfx<11, 12>();

        // Mirror the unfused wvSplitK launch site exactly, then flip the
        // FUSED_SILU_MUL template parameter to true.  Argument order is the
        // documented (K, Kap_in, Kbp_in, M, ..., af4=weight, bf4=activation)
        // -- same swap that wvSplitK does under the hood.  Inlined (not
        // macroized) because hipify mishandles the line-continuation '\'
        // in macro bodies that contain literal template args like 'true'.
        constexpr bool any32 = std::ranges::any_of(kRocmArchs, is_gfx<11, 12>);
        constexpr bool all32 = std::ranges::all_of(kRocmArchs, is_gfx<11, 12>);
        if constexpr (any32) {
          if (all32 || use_wave32) {
            // gfx11/12 (wave32): YTILE=1, UNRL=4 matches the K_in <= 2048,
            // N=1 branch of WVSPLIT_TILE_CFG -- same per-CU tile shape as
            // the unfused down_proj kernel for this model.
            constexpr int _THRDS = 32, _WVPRGRP = 16, _YTILE = 1, _UNRL = 4;
            dim3 block(_THRDS, _WVPRGRP);
            int __wvPrGrp = mindiv(M_in, CuCount * _YTILE, _WVPRGRP);
            wvSplitK_hf_sml_<fptype, _THRDS, _YTILE, _WVPRGRP, 8, _UNRL, 1,
                             true><<<grid, block, 0, stream>>>(
                K_in, Kap_in, Kbp_in, M_in, Bx_in, By_in, af4, bf4, biasf4, c,
                __wvPrGrp, CuCount);
          }
        }
        if constexpr (!all32) {
          if (!any32 || !use_wave32) {
            // wave64 (gfx9): YTILE=2, UNRL=2 mirrors the (__N==1) clause of
            // WVSPLIT_TILE_CFG.
            constexpr int _THRDS = 64, _WVPRGRP = 16, _YTILE = 2, _UNRL = 2;
            dim3 block(_THRDS, _WVPRGRP);
            int __wvPrGrp = mindiv(M_in, CuCount * _YTILE, _WVPRGRP);
            wvSplitK_hf_sml_<fptype, _THRDS, _YTILE, _WVPRGRP, 8, _UNRL, 1,
                             true><<<grid, block, 0, stream>>>(
                K_in, Kap_in, Kbp_in, M_in, Bx_in, By_in, af4, bf4, biasf4, c,
                __wvPrGrp, CuCount);
          }
        }
      });
  return out_c;
}

// META3-2 Phase 2: bf16/fp16 wvSplitK with both FUSED_SILU_MUL preamble
// AND a per-token FUSED_GATE_MUL epilogue.
//
// Same shape conventions as `wvSplitK_fused_silu_mul`, plus:
//   in_gate: [N, 1] (or [N]) per-token scalar weight that pre-multiplies
//            the GEMM output before write-back to C. Same dtype as in_b.
//
// Used by Qwen2MoeMLP.forward when expert_gate is set: collapses
// silu_and_mul + down_proj + (sigmoid(expert_gate(x)) * out) into one
// kernel.  Output is [N=1, M].
torch::Tensor wvSplitK_fused_silu_gate_mul(
    const at::Tensor& in_a, const at::Tensor& in_b, const at::Tensor& in_gate,
    const std::optional<at::Tensor>& in_bias, const int64_t CuCount) {
  auto M_in = in_a.size(0);      // weight output dim
  auto K_in = in_a.size(1);      // weight K (compute K)
  auto N_in = in_b.size(0);      // batch (must be 1)
  auto two_K = in_b.size(1);     // activation's last dim (must be 2*K)
  auto Kap_in = in_a.stride(0);  // weight row stride (kernel's Kbp)
  auto Kbp_in = in_b.stride(0);  // activation row stride (kernel's Kap)

  TORCH_CHECK(in_a.dtype() == in_b.dtype(),
              "wvSplitK_fused_silu_gate_mul: dtype mismatch a vs b");
  TORCH_CHECK(in_gate.dtype() == in_b.dtype(),
              "wvSplitK_fused_silu_gate_mul: dtype mismatch gate vs b");
  TORCH_CHECK(
      in_a.dtype() == torch::kFloat16 || in_a.dtype() == torch::kBFloat16,
      "wvSplitK_fused_silu_gate_mul: only fp16/bf16 supported");
  TORCH_CHECK(K_in % 8 == 0,
              "wvSplitK_fused_silu_gate_mul: K must be multiple of 8");
  TORCH_CHECK(N_in == 1,
              "wvSplitK_fused_silu_gate_mul: only N=1 supported, got ", N_in);
  TORCH_CHECK(two_K == 2 * K_in,
              "wvSplitK_fused_silu_gate_mul: in_b.size(-1) must equal 2*K=",
              2 * K_in, ", got ", two_K);
  TORCH_CHECK(in_gate.numel() == N_in,
              "wvSplitK_fused_silu_gate_mul: in_gate.numel() must equal N=",
              N_in, ", got ", in_gate.numel());

  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  auto out_c = torch::empty(
      {N_in, M_in},
      torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_a));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_lds_len = get_lds_size() / 2;

  TORCH_CHECK(K_in * N_in <= max_lds_len,
              "wvSplitK_fused_silu_gate_mul: K*N must fit LDS (K=", K_in,
              ", N=", N_in, ", max_lds_len=", max_lds_len, ")");

  dim3 grid(CuCount);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(
      in_b.scalar_type(), "wvSplitK_fused_silu_gate_mul", [&] {
        using fptype = typename scalar<scalar_t>::type;
        fptype* af4 = reinterpret_cast<fptype*>(in_a.data_ptr());
        const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.data_ptr());
        const fptype* gatef4 =
            reinterpret_cast<const fptype*>(in_gate.data_ptr());
        const fptype* biasf4 =
            (in_bias.has_value() && in_bias->numel() > 0)
                ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
                : nullptr;
        fptype* c = reinterpret_cast<fptype*>(out_c.data_ptr());

        const bool use_wave32 = on_gfx<11, 12>();

        // Same tile config as wvSplitK_fused_silu_mul; only the trailing
        // FUSED_GATE_MUL=true template flag and the GATE pointer differ.
        constexpr bool any32 = std::ranges::any_of(kRocmArchs, is_gfx<11, 12>);
        constexpr bool all32 = std::ranges::all_of(kRocmArchs, is_gfx<11, 12>);
        if constexpr (any32) {
          if (all32 || use_wave32) {
            constexpr int _THRDS = 32, _WVPRGRP = 16, _YTILE = 1, _UNRL = 4;
            dim3 block(_THRDS, _WVPRGRP);
            int __wvPrGrp = mindiv(M_in, CuCount * _YTILE, _WVPRGRP);
            wvSplitK_hf_sml_<fptype, _THRDS, _YTILE, _WVPRGRP, 8, _UNRL, 1,
                             true, true><<<grid, block, 0, stream>>>(
                K_in, Kap_in, Kbp_in, M_in, Bx_in, By_in, af4, bf4, biasf4, c,
                __wvPrGrp, CuCount, gatef4);
          }
        }
        if constexpr (!all32) {
          if (!any32 || !use_wave32) {
            constexpr int _THRDS = 64, _WVPRGRP = 16, _YTILE = 2, _UNRL = 2;
            dim3 block(_THRDS, _WVPRGRP);
            int __wvPrGrp = mindiv(M_in, CuCount * _YTILE, _WVPRGRP);
            wvSplitK_hf_sml_<fptype, _THRDS, _YTILE, _WVPRGRP, 8, _UNRL, 1,
                             true, true><<<grid, block, 0, stream>>>(
                K_in, Kap_in, Kbp_in, M_in, Bx_in, By_in, af4, bf4, biasf4, c,
                __wvPrGrp, CuCount, gatef4);
          }
        }
      });
  return out_c;
}

// Sweep function disabled by default to reduce compile time.
// Build with -DVLLM_SKINNY_GEMM_SWEEP_BF16 (or the umbrella
// -DVLLM_SKINNY_GEMM_SWEEP) to enable.  The caller picks every launch knob
// the dispatcher can: YTILE {1..4}, UNRL {1, 2, 4, 8}, A_CHUNK {8, 16, 32},
// WvPrGrp {16, 32}, for N = 1..5, and the kernel variant is chosen as in
// WVSPLITK_CFG_AC.  96 combos x 5 N x 3 kernel variants per dtype.
#ifdef VLLM_SKINNY_GEMM_SWEEP_BF16
torch::Tensor wvSplitK_sweep(const at::Tensor& in_a, const at::Tensor& in_b,
                             const std::optional<at::Tensor>& in_bias,
                             const int64_t CuCount, const int64_t ytile,
                             const int64_t unrl, const int64_t achunk,
                             const int64_t wvprgrp) {
  auto M_in = in_a.size(0);
  auto K_in = in_a.size(1);
  auto N_in = in_b.size(0);
  auto Kap_in = in_a.stride(0);
  auto Kbp_in = in_b.stride(0);
  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  TORCH_CHECK(in_a.dtype() == in_b.dtype());
  TORCH_CHECK(K_in % 8 == 0, "k % 8 == 0");
  TORCH_CHECK(in_a.dtype() == torch::kFloat16 ||
              in_a.dtype() == torch::kBFloat16);

  auto out_c = torch::empty(
      {N_in, M_in},
      torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  dim3 grid(CuCount);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_a));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_lds_len = get_lds_size() / 2;

  #define WVSPLITK_SWEEP_LAUNCH(_THRDS, _YTILE, _UNRL, _N, _AC, _WVPRGRP)   \
    {                                                                       \
      dim3 block(_THRDS, _WVPRGRP);                                         \
      int __wvPrGrp = mindiv(M_in, CuCount * _YTILE, _WVPRGRP);             \
      if ((Kbp_in * N_in <= max_lds_len) && (M_in % _YTILE == 0))           \
        wvSplitK_hf_sml_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>  \
            <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in, \
                                         By_in, af4, bf4, biasf4, c,        \
                                         __wvPrGrp, CuCount);               \
      else if (Kbp_in * N_in <= max_lds_len * 1.2)                          \
        wvSplitK_hf_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>      \
            <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in, \
                                         By_in, af4, bf4, biasf4, c,        \
                                         __wvPrGrp, CuCount);               \
      else                                                                  \
        wvSplitK_hf_big_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>  \
            <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in, \
                                         By_in, af4, bf4, biasf4, c,        \
                                         __wvPrGrp, CuCount);               \
    }

  #define WVSPLITK_SWEEP_N(_THRDS, _YTILE, _UNRL, _AC, _WVPRGRP)              \
    switch (N_in) {                                                           \
      case 1:                                                                 \
        WVSPLITK_SWEEP_LAUNCH(_THRDS, _YTILE, _UNRL, 1, _AC, _WVPRGRP) break; \
      case 2:                                                                 \
        WVSPLITK_SWEEP_LAUNCH(_THRDS, _YTILE, _UNRL, 2, _AC, _WVPRGRP) break; \
      case 3:                                                                 \
        WVSPLITK_SWEEP_LAUNCH(_THRDS, _YTILE, _UNRL, 3, _AC, _WVPRGRP) break; \
      case 4:                                                                 \
        WVSPLITK_SWEEP_LAUNCH(_THRDS, _YTILE, _UNRL, 4, _AC, _WVPRGRP) break; \
      case 5:                                                                 \
        WVSPLITK_SWEEP_LAUNCH(_THRDS, _YTILE, _UNRL, 5, _AC, _WVPRGRP) break; \
      default:                                                                \
        TORCH_CHECK(false, "Unsupported N=", N_in);                           \
    }

  #define WVSPLITK_SWEEP_WVPRGRP(_THRDS, _YTILE, _UNRL, _AC) \
    if (wvprgrp == 16) {                                     \
      WVSPLITK_SWEEP_N(_THRDS, _YTILE, _UNRL, _AC, 16)       \
    } else if (wvprgrp == 32) {                              \
      WVSPLITK_SWEEP_N(_THRDS, _YTILE, _UNRL, _AC, 32)       \
    } else {                                                 \
      TORCH_CHECK(false, "Unsupported wvprgrp=", wvprgrp,    \
                  "; allowed: 16, 32");                      \
    }

  #define WVSPLITK_SWEEP_AC(_THRDS, _YTILE, _UNRL)      \
    if (achunk == 8) {                                  \
      WVSPLITK_SWEEP_WVPRGRP(_THRDS, _YTILE, _UNRL, 8)  \
    } else if (achunk == 16) {                          \
      WVSPLITK_SWEEP_WVPRGRP(_THRDS, _YTILE, _UNRL, 16) \
    } else if (achunk == 32) {                          \
      WVSPLITK_SWEEP_WVPRGRP(_THRDS, _YTILE, _UNRL, 32) \
    } else {                                            \
      TORCH_CHECK(false, "Unsupported achunk=", achunk, \
                  "; allowed: 8, 16, 32");              \
    }

  #define WVSPLITK_SWEEP_UNRL(_THRDS, _YTILE)        \
    if (unrl == 1) {                                 \
      WVSPLITK_SWEEP_AC(_THRDS, _YTILE, 1)           \
    } else if (unrl == 2) {                          \
      WVSPLITK_SWEEP_AC(_THRDS, _YTILE, 2)           \
    } else if (unrl == 4) {                          \
      WVSPLITK_SWEEP_AC(_THRDS, _YTILE, 4)           \
    } else if (unrl == 8) {                          \
      WVSPLITK_SWEEP_AC(_THRDS, _YTILE, 8)           \
    } else {                                         \
      TORCH_CHECK(false, "Unsupported unrl=", unrl); \
    }

  #define WVSPLITK_SWEEP_YTILE(_THRDS)                                   \
    if (ytile == 1) {                                                    \
      WVSPLITK_SWEEP_UNRL(_THRDS, 1)                                     \
    } else if (ytile == 2) {                                             \
      WVSPLITK_SWEEP_UNRL(_THRDS, 2)                                     \
    } else if (ytile == 3) {                                             \
      WVSPLITK_SWEEP_UNRL(_THRDS, 3)                                     \
    } else if (ytile == 4) {                                             \
      WVSPLITK_SWEEP_UNRL(_THRDS, 4)                                     \
    } else {                                                             \
      TORCH_CHECK(false, "Unsupported ytile=", ytile, "; allowed: 1-4"); \
    }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_b.scalar_type(), "wvSplitK_sweep", [&] {
    using fptype = typename scalar<scalar_t>::type;
    fptype* af4 = reinterpret_cast<fptype*>(in_a.data_ptr());
    const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.data_ptr());
    const fptype* biasf4 =
        (in_bias.has_value() && in_bias->numel() > 0)
            ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
            : nullptr;
    fptype* c = reinterpret_cast<fptype*>(out_c.data_ptr());

    constexpr bool any11 = std::ranges::any_of(kRocmArchs, is_gfx<11>);
    constexpr bool all11 = std::ranges::all_of(kRocmArchs, is_gfx<11>);
    if constexpr (any11) {
      if (all11 || on_gfx<11>()) {
        WVSPLITK_SWEEP_YTILE(32)
      }
    }
    if constexpr (!all11) {
      if (!any11 || !on_gfx<11>()) {
        WVSPLITK_SWEEP_YTILE(64)
      }
    }
  });

  #undef WVSPLITK_SWEEP_LAUNCH
  #undef WVSPLITK_SWEEP_N
  #undef WVSPLITK_SWEEP_WVPRGRP
  #undef WVSPLITK_SWEEP_AC
  #undef WVSPLITK_SWEEP_UNRL
  #undef WVSPLITK_SWEEP_YTILE

  return out_c;
}
#endif  // VLLM_SKINNY_GEMM_SWEEP_BF16
