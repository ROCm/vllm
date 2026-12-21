#include "core/registration.h"
#include "rocm/ops.h"

// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, rocm_ops) {
  // vLLM custom ops for rocm

// The skinny GEMM sources (LLMM1/wvSplitK/wvSplitKrc/wvSplitKQ,
// csrc/rocm/skinny_gemms*.cu) are excluded on gfx1250 (gfx9/gfx11 ISA,
// unsupported there); skip these registrations to avoid undefined symbols. vLLM
// uses default/Triton GEMM for these ops on gfx1250.
#ifndef VLLM_SKIP_SKINNY_GEMMS
  // Custom gemm op for matrix-vector multiplication
  rocm_ops.def(
      "LLMM1(Tensor in_a, Tensor in_b, int rows_per_block) -> "
      "Tensor");
  rocm_ops.impl("LLMM1", torch::kCUDA, &LLMM1);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitK(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitK", torch::kCUDA, &wvSplitK);

  // META3-2: bf16/fp16 skinny GEMM with fused silu_and_mul preamble.
  // in_b is [N=1, 2*K] = [gate(K) | up(K)]; output is [N=1, M].
  rocm_ops.def(
      "wvSplitK_fused_silu_mul(Tensor in_a, Tensor in_b, Tensor? in_bias, "
      "int CuCount) -> Tensor");
  rocm_ops.impl("wvSplitK_fused_silu_mul", torch::kCUDA,
                &wvSplitK_fused_silu_mul);

  // META3-2 Phase 2: bf16/fp16 skinny GEMM with fused silu_and_mul preamble
  // AND a fused per-token scalar (gate) mul epilogue.
  // in_b is [N=1, 2*K] = [gate(K) | up(K)]; in_gate is [N=1, 1].  Output
  // is [N=1, M] = (silu(g)*u) @ in_a.T * in_gate.
  rocm_ops.def(
      "wvSplitK_fused_silu_gate_mul(Tensor in_a, Tensor in_b, "
      "Tensor in_gate, Tensor? in_bias, int CuCount) -> Tensor");
  rocm_ops.impl("wvSplitK_fused_silu_gate_mul", torch::kCUDA,
                &wvSplitK_fused_silu_gate_mul);

  #ifdef VLLM_SKINNY_GEMM_SWEEP_BF16
  // FP16/BF16 skinny GEMM sweep: all four tunable axes (ytile, unrl,
  // achunk, wvprgrp) as runtime args (benchmark only).  Allowed values:
  //   ytile   in {1, 2}
  //   unrl    in {1, 2, 4}
  //   achunk  in {8, 16}
  //   wvprgrp in {16, 32}
  rocm_ops.def(
      "wvSplitK_sweep(Tensor in_a, Tensor in_b, Tensor? in_bias, "
      "int CuCount, int ytile, int unrl, int achunk, int wvprgrp) -> Tensor");
  rocm_ops.impl("wvSplitK_sweep", torch::kCUDA, &wvSplitK_sweep);
  #endif

  // W8A16 skinny GEMM: int8 weights [M, K], scale [M] or [M, K/group_size]
  rocm_ops.def(
      "wvSplitK_int8(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_bias, int CuCount) -> Tensor");
  rocm_ops.impl("wvSplitK_int8", torch::kCUDA, &wvSplitK_int8);

  // W8A8 skinny GEMM: int8 weights, int8 or bf16/fp16 activations,
  // per-channel weight scale + optional per-tensor activation scale.
  // When a_scale is None, kernel computes dynamic per-row quantization.
  rocm_ops.def(
      "wvSplitK_w8a8(Tensor in_a, Tensor in_b, Tensor in_w_scale, "
      "Tensor? in_a_scale, Tensor? in_bias, int CuCount) -> Tensor");
  rocm_ops.impl("wvSplitK_w8a8", torch::kCUDA, &wvSplitK_w8a8);

  // W4A16 grouped skinny GEMM: packed int4 weights, per-group scales,
  // optional zero points [M/8, K/group_size] int32 for asymmetric
  // quantization
  rocm_ops.def(
      "wvSplitK_int4_g(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_zero_points, Tensor? in_bias, int CuCount, "
      "int group_size) -> Tensor");
  rocm_ops.impl("wvSplitK_int4_g", torch::kCUDA, &wvSplitK_int4_g);

  // Fused MoE wrapper around wvSplitK_int4_g: iterates expert runs in C++
  rocm_ops.def(
      "fused_moe_wvSplitK_int4_gemm(Tensor a, Tensor w, Tensor scales, "
      "Tensor c, Tensor expert_ids, int block_size_m, int CuCount, "
      "int group_size, Tensor zero_points, Tensor sorted_token_ids, "
      "int top_k) -> ()");
  rocm_ops.impl("fused_moe_wvSplitK_int4_gemm", torch::kCUDA,
                &fused_moe_wvSplitK_int4_gemm);

  #ifdef VLLM_SKINNY_GEMM_SWEEP
  rocm_ops.def(
      "wvSplitK_int4g_sweep(Tensor in_w, Tensor in_x, Tensor in_scale, "
      "int CuCount, int group_size, int ytile, int unrl, int achunk, "
      "int wvprgrp) -> Tensor");
  rocm_ops.impl("wvSplitK_int4g_sweep", torch::kCUDA, &wvSplitK_int4g_sweep);

  rocm_ops.def(
      "wvSplitK_int4g_sweep_skinny(Tensor in_w, Tensor in_x, Tensor in_scale, "
      "Tensor? in_zero_points, int CuCount, int group_size, int ytile, "
      "int unrl, int achunk, int wvprgrp) -> Tensor");
  rocm_ops.impl("wvSplitK_int4g_sweep_skinny", torch::kCUDA,
                &wvSplitK_int4g_sweep_skinny);

  rocm_ops.def(
      "wvSplitK_int4g_hf_sweep(Tensor in_w, Tensor in_x, Tensor in_scale, "
      "int CuCount, int group_size, int ytile, int unrl, int achunk, "
      "int wvprgrp) -> Tensor");
  rocm_ops.impl("wvSplitK_int4g_hf_sweep", torch::kCUDA,
                &wvSplitK_int4g_hf_sweep);

  // MoE int4 sweep: same args as fused_moe_wvSplitK_int4_gemm plus
  // (ytile, unrl, achunk, wvprgrp) as runtime knobs.
  rocm_ops.def(
      "fused_moe_wvSplitK_int4_gemm_sweep(Tensor a, Tensor w, Tensor scales, "
      "Tensor c, Tensor expert_ids, int block_size_m, int CuCount, "
      "int group_size, Tensor zero_points, Tensor sorted_token_ids, "
      "int top_k, bool fuse_silu_mul, int ytile, int unrl, int achunk, "
      "int wvprgrp) -> ()");
  rocm_ops.impl("fused_moe_wvSplitK_int4_gemm_sweep", torch::kCUDA,
                &fused_moe_wvSplitK_int4_gemm_sweep);

  // W8A8 skinny GEMM sweep: all tunable params as runtime args (benchmark only)
  rocm_ops.def(
      "wvSplitK_w8a8_sweep(Tensor in_a, Tensor in_b, Tensor in_w_scale, "
      "Tensor? in_a_scale, Tensor? in_bias, int CuCount, "
      "int ytile, int unrl, int achunk, int wvprgrp) -> Tensor");
  rocm_ops.impl("wvSplitK_w8a8_sweep", torch::kCUDA, &wvSplitK_w8a8_sweep);
  #endif  // VLLM_SKINNY_GEMM_SWEEP

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitKrc(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitKrc", torch::kCUDA, &wvSplitKrc);

  // wvSplitK for fp8
  rocm_ops.def(
      "wvSplitKQ(Tensor in_a, Tensor in_b, Tensor? in_bias, Tensor! out_c, "
      "Tensor scale_a, "
      "          Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQ", torch::kCUDA, &wvSplitKQ);

  rocm_ops.def(
      "swmmacGEMM(Tensor in_a, Tensor in_b, "
      "Tensor? in_bias, int logical_M, int CuCount) -> Tensor");
  rocm_ops.impl("swmmacGEMM", torch::kCUDA, &swmmacGEMM);
#endif  // VLLM_SKIP_SKINNY_GEMMS

#ifdef VLLM_ROCM_GFX1100
  // MXFP4 weights x int8 activations GEMV for RDNA3/RDNA3.5 (gfx11) decode,
  // 1 <= M <= 8. Weights [N, K/2] uint8 E2M1, scales [N, K/32] uint8 E8M0.
  rocm_ops.def(
      "mxfp4_w4a8_gemv_rdna3(Tensor a, Tensor b_q, Tensor b_scale) -> Tensor");
  rocm_ops.impl("mxfp4_w4a8_gemv_rdna3", torch::kCUDA, &mxfp4_w4a8_gemv_rdna3);

  // W4A16 GPTQ kernels for AMD RDNA3 (gfx1100).
  rocm_ops.def(
      "gptq_gemm_rdna3(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3", torch::kCUDA, &gptq_gemm_rdna3);

  rocm_ops.def(
      "gptq_gemm_rdna3_wmma(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3_wmma", torch::kCUDA, &gptq_gemm_rdna3_wmma);

  rocm_ops.def(
      "moe_gptq_gemm_rdna3(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_gptq_gemm_rdna3", torch::kCUDA, &moe_gptq_gemm_rdna3);
#endif

#ifdef VLLM_ROCM_GDN_CHUNKED
  // Gated delta net prefill in one launch (RDNA3.5). `g` is the raw per-token
  // log decay; the cumsum is taken inside the kernel.
  rocm_ops.def(
      "gdn_chunked(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor? initial_state, Tensor cu_seqlens, Tensor! out, "
      "Tensor! final_state, float scale) -> ()");
  rocm_ops.impl("gdn_chunked", torch::kCUDA, &gdn_chunked);
#endif

  // W4A16 MoE prefill WMMA GEMM for AMD RDNA3 (gfx11). Always registered; the
  // kernel body is gfx11-only (stub elsewhere) and Python gates calls on
  // on_gfx1x(). Mutates c in place; an unsupported shape raises via TORCH_CHECK
  // (callers gate via the Python prefill_uses_rdna_moe_gemm predicate).
  rocm_ops.def(
      "moe_gemm_w4a16(Tensor a, Tensor w_packed, Tensor w_scale, "
      "Tensor sorted_token_ids, Tensor expert_ids, Tensor! c, "
      "int n_valid_tokens, int top_k, int block_m, int num_blocks) -> ()");
  rocm_ops.impl("moe_gemm_w4a16", torch::kCUDA, &moe_gemm_w4a16);

#ifdef VLLM_ROCM_GFX11
  // Fused int4 x int8 (W4A8) MoE decode for RDNA3/RDNA3.5 (gfx11).
  rocm_ops.def(
      "moe_w4a8_decode_rdna3(Tensor! out, Tensor x, Tensor topk_ids, "
      "Tensor topk_weights, Tensor? expert_map, Tensor! workspace, "
      "Tensor w13, Tensor w13_scale, Tensor? w13_zp, Tensor w2, "
      "Tensor w2_scale, Tensor? w2_zp) -> ()");
  rocm_ops.impl("moe_w4a8_decode_rdna3", torch::kCUDA, &moe_w4a8_decode_rdna3);
#endif

#ifdef VLLM_ROCM_RDNA_ATTN
  // RDNA decode attention (gfx1150..gfx1153, RDNA4).
  rocm_ops.def("rdna_decode_configs() -> int[]", &rdna_decode_configs);
  rocm_ops.def("rdna_decode_batch_configs() -> int[]",
               &rdna_decode_batch_configs);
  rocm_ops.def(
      "rdna_decode_attn(int config, Tensor q, Tensor kv_cache, "
      "Tensor block_table, Tensor! out, Tensor! acc, Tensor! m, Tensor! l, "
      "Tensor! cnt, Tensor seq_lens, float scale, Tensor? mm_ranges=None, "
      "bool batched=False) -> ()");
  rocm_ops.impl("rdna_decode_attn", torch::kCUDA, &rdna_decode_attn);
  // RDNA prefill attention (gfx1150..gfx1153, RDNA4).
  rocm_ops.def("rdna_prefill_configs() -> int[]", &rdna_prefill_configs);
  rocm_ops.def("rdna_prefill_batch_configs() -> int[]",
               &rdna_prefill_batch_configs);
  rocm_ops.def(
      "rdna_prefill_attn(int config, Tensor q, Tensor kv_cache, "
      "Tensor block_table, Tensor! out, Tensor! partial_o, "
      "Tensor! partial_ml, Tensor! counters, Tensor seq_lens, "
      "int max_seq_len, float scale, Tensor? mm_ranges=None, "
      "Tensor? plan=None, Tensor? query_start_loc=None, int head_group=0) -> "
      "()");
  rocm_ops.impl("rdna_prefill_attn", torch::kCUDA, &rdna_prefill_attn);
  // The non-causal builds, on an encoder's Q, K and V in place; K and V may
  // hold their own tokens (cross-attention), seq_lens of them per sequence.
  rocm_ops.def(
      "rdna_encoder_attn(int config, Tensor q, Tensor k, Tensor v, "
      "Tensor! out, Tensor! partial_o, Tensor! partial_ml, Tensor! counters, "
      "Tensor seq_lens, int max_seq_len, float scale, Tensor? plan=None, "
      "Tensor? query_start_loc=None, int head_group=0, "
      "Tensor? key_start_loc=None) -> ()");
  rocm_ops.impl("rdna_encoder_attn", torch::kCUDA, &rdna_encoder_attn);
#endif

  // Custom attention op
  // Compute the attention between an input query and the cached
  // keys/values using PagedAttention.
  rocm_ops.def(
      "paged_attention(Tensor! out, Tensor exp_sums,"
      "                Tensor max_logits, Tensor tmp_out,"
      "                Tensor query, Tensor key_cache,"
      "                Tensor value_cache, int num_kv_heads,"
      "                float scale, Tensor block_tables,"
      "                Tensor seq_lens,"
      "                Tensor? query_start_loc,"
      "                int block_size,"
      "                int max_seq_len,"
      "                Tensor? alibi_slopes,"
      "                str kv_cache_dtype,"
      "                Tensor k_scale, Tensor v_scale,"
      "                Tensor? fp8_out_scale,"
      "                str mfma_type,"
      "                bool use_interleaved_v_cache=False) -> ()");
  rocm_ops.impl("paged_attention", torch::kCUDA, &paged_attention);

#ifdef VLLM_ROCM_GFX115X
  rocm_ops.def(
      "rdna35_gdn_chunked(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor? initial_state, Tensor cu_seqlens, Tensor! out, "
      "Tensor! final_state, float scale) -> ()");
  rocm_ops.impl("rdna35_gdn_chunked", torch::kCUDA, &rdna35_gdn_chunked);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
