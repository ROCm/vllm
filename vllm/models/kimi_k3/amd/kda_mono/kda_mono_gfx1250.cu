// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Kimi-K3.1 KDA decode-layer monokernel chain for gfx1250 (MI455X, wave32).
// Launch chain (no cross-workgroup waits; stages hand off at launch boundaries):
//   L1 kda_mono_gemm_kernel<7168>  in_proj   [M,7168] x [12448,7168]^T (TDM + WMMA)
//   L2 kda_mono_core_kernel        f_b_proj + conv1d + gate + FP32 delta-rule
//                                  recurrence (ReplaySSM records) + gated RMSNorm
//   L3 kda_mono_gemm_kernel<3072>  o_proj    [M,3072] x [7168,3072]^T (TDM + WMMA)
// The TP all-reduce (and its fused AttnRes) stays the production lamport kernel.

#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#include <torch/extension.h>
#include <stdint.h>
#include <stdexcept>
#include <string>

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4u __attribute__((ext_vector_type(4), aligned(2)));
typedef float f32x4u __attribute__((ext_vector_type(4), aligned(4)));
typedef int32_t i32x4 __attribute__((ext_vector_type(4)));
typedef int32_t i32x8 __attribute__((ext_vector_type(8)));

#define KDA_MAXT 8   // most tokens per sequence in one verify window (1 + K, K <= 7)
#define KDA_D 128    // KDA head dim (K == V)

struct KdaCoreParams {
    int64_t stride_proj;        // elements between in_proj output rows
    int64_t stride_out;         // elements between output rows
    int64_t stride_state_slot;  // fp32 elements between recurrent-state slots
    int64_t stride_cs_slot;     // conv_state strides (slot, channel, tap)
    int64_t stride_cs_dim;
    int64_t stride_cs_pos;
    int64_t stride_cw_group;    // conv weight strides ([3, W, P] view)
    int64_t stride_cw_width;
    int64_t stride_cw_ch;
    int32_t stride_idx_seq;     // state index table row stride
    int32_t num_slots;          // state index table width
    int32_t T;                  // tokens per sequence when cu_seqlens is null
    int32_t HV;                 // TP-local KDA heads
    int32_t cache_updates;      // ReplaySSM: slab at token 0, (a, k, err) records after
    float lower_bound;
    float norm_eps;
};

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

struct U32x8 { u32x4 lo, hi; };

__device__ __forceinline__ f32x8 kda_wmma_bf16(u32x4 alo, u32x4 ahi, u32x4 blo, u32x4 bhi, f32x8 acc) {
    U32x8 a{alo, ahi};
    U32x8 b{blo, bhi};
    return __builtin_amdgcn_wmma_f32_16x16x32_bf16(
        false, __builtin_bit_cast(bf16x16, a), false, __builtin_bit_cast(bf16x16, b),
        (short)0, acc, false, false);
}

// fp32 -> bf16 bits, round to nearest even (what a BF16 GEMM output store does)
__device__ __forceinline__ uint16_t kda_f32_to_bf16(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float kda_bf16_to_f32(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

// same form as AITER's Gluon sigmoid so fp32 results follow production
__device__ __forceinline__ float kda_sigmoid(float x) {
    return 0.5f + 0.5f * tanhf(0.5f * x);
}

// 2-D TDM tile load of bf16 rows into padded LDS rows (verified in kda/test_tdm_wmma.py)
template <int TILE_K, int PAD_ELEMS = 8>
__device__ __forceinline__ void kda_tdm_load_bf16(
    uint32_t lds_byte_addr, uint64_t global_base_bytes, uint32_t rem_k,
    uint32_t rem_rows, uint32_t tile_rows, uint64_t stride_elems)
{
    static_assert((TILE_K * 2) >= 128 && (TILE_K * 2) <= 1024 && ((TILE_K & (TILE_K - 1)) == 0));
    constexpr uint32_t enc_interval = __builtin_ctz((uint32_t)(TILE_K * 2)) - 3;
    constexpr uint32_t enc_amount = (PAD_ELEMS * 2) / 4 - 1;
    constexpr uint32_t g1_dw0 = (1u << 16) | (1u << 20) | (enc_interval << 22) | (enc_amount << 25);

    lds_byte_addr = __builtin_amdgcn_readfirstlane(lds_byte_addr);
    const uint32_t base_lo = __builtin_amdgcn_readfirstlane((uint32_t)global_base_bytes);
    const uint32_t base_hi = __builtin_amdgcn_readfirstlane((uint32_t)(global_base_bytes >> 32));
    rem_k = __builtin_amdgcn_readfirstlane(rem_k);
    rem_rows = __builtin_amdgcn_readfirstlane(rem_rows);
    tile_rows = __builtin_amdgcn_readfirstlane(tile_rows);
    const uint32_t stride_lo = __builtin_amdgcn_readfirstlane((uint32_t)stride_elems);
    const uint32_t stride_hi = __builtin_amdgcn_readfirstlane((uint32_t)(stride_elems >> 32));

    i32x4 g0;
    g0[0] = 1;
    g0[1] = (int32_t)lds_byte_addr;
    g0[2] = (int32_t)base_lo;
    g0[3] = (int32_t)((2u << 30) | (base_hi & 0x01FFFFFFu));

    i32x8 g1;
    g1[0] = (int32_t)g1_dw0;
    g1[1] = (int32_t)(rem_k << 16);
    g1[2] = (int32_t)((rem_k >> 16) | (rem_rows << 16));
    g1[3] = (int32_t)((rem_rows >> 16) | ((uint32_t)TILE_K << 16));
    g1[4] = (int32_t)(tile_rows & 0xFFFFu);
    g1[5] = (int32_t)stride_lo;
    g1[6] = (int32_t)(stride_hi & 0xFFFFu);
    g1[7] = 0;

    i32x4 g2 = {0, 0, 0, 0};
    i32x4 g3 = {0, 0, 0, 0};
    i32x8 unused = {0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(g0, g1, g2, g3, unused, 0);
}
#endif

// L1 / L3: skinny BF16 GEMM, Out[M,N] = X[M,K] @ W[N,K]^T with fp32 accumulation.
// 256 CTAs x 8 waves; each wave streams one (16-column, K-half) weight slice through
// a private 4-stage TDM ring (136 KiB static LDS per CTA) and reads X from L2.
template <int K_DIM, int MT>
__global__ void __launch_bounds__(256, 1)
kda_mono_gemm_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ Out,
    int M,
    int N)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
    constexpr int TILE_K = 128;
    constexpr int STAGES = 4;
    constexpr int B_PITCH = TILE_K + 8;
    constexpr int W_WAVE_STAGE = 16 * B_PITCH;
    constexpr int W_WAVE_RING = STAGES * W_WAVE_STAGE;
    constexpr int K_HALF = K_DIM / 2;
    constexpr int NUM_KT = K_HALF / TILE_K;
    constexpr int K32_STEPS = TILE_K / 32;
    static_assert(K_HALF % TILE_K == 0 && NUM_KT >= STAGES);

    __shared__ __attribute__((aligned(16))) uint16_t smem[8 * W_WAVE_RING];
    float* sRed = (float*)smem;  // reused for the K-half reduction after the K loop

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x;
    const int lane_h = lane >> 4;
    const int lane_r = lane & 15;

    const int ntiles16 = (N + 15) >> 4;
    const int base_t = ntiles16 >> 8;
    const int rem_t = ntiles16 & 255;
    const int t0 = bid * base_t + min(bid, rem_t);
    const int my_nt = base_t + (bid < rem_t ? 1 : 0);

    const int w_tile = wave >> 1;
    const int w_khalf = wave & 1;

    f32x8 acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt] = (f32x8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (w_tile < my_nt) {
        const int n0 = (t0 + w_tile) * 16;
        const int valid_rows = min(16, N - n0);
        const int k_start = w_khalf * K_HALF;
        uint16_t* my_ring = smem + wave * W_WAVE_RING;
        const uint32_t my_lds_base = (uint32_t)(uintptr_t)my_ring;
        const uint16_t* gW = W + (size_t)n0 * K_DIM;

        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            const int k0 = k_start + s * TILE_K;
            kda_tdm_load_bf16<TILE_K>(
                my_lds_base + (s * W_WAVE_STAGE) * 2, (uint64_t)(gW + k0),
                (uint32_t)(K_DIM - k0), (uint32_t)valid_rows, 16u, (uint64_t)K_DIM);
        }

        auto compute_one = [&](int s, int kt) {
            const uint16_t* pB = my_ring + s * W_WAVE_STAGE + lane_r * B_PITCH + lane_h * 8;
            #pragma unroll
            for (int j = 0; j < K32_STEPS; ++j) {
                const u32x4 blo = *(const u32x4u*)(pB + j * 32);
                const u32x4 bhi = *(const u32x4u*)(pB + j * 32 + 16);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint16_t* pA = X + (size_t)min(mt * 16 + lane_r, M - 1) * K_DIM
                        + k_start + kt * TILE_K + j * 32 + lane_h * 8;
                    const u32x4 alo = *(const u32x4u*)(pA);
                    const u32x4 ahi = *(const u32x4u*)(pA + 16);
                    acc[mt] = kda_wmma_bf16(alo, ahi, blo, bhi, acc[mt]);
                }
            }
        };

        for (int kt = 0; kt < NUM_KT - (STAGES - 1); ++kt) {
            const int s_load = (kt + STAGES - 1) % STAGES;
            const int k0 = k_start + (kt + STAGES - 1) * TILE_K;
            kda_tdm_load_bf16<TILE_K>(
                my_lds_base + (s_load * W_WAVE_STAGE) * 2, (uint64_t)(gW + k0),
                (uint32_t)(K_DIM - k0), (uint32_t)valid_rows, 16u, (uint64_t)K_DIM);
            __builtin_amdgcn_s_wait_tensorcnt(STAGES - 1);
            compute_one(kt % STAGES, kt);
        }
        {
            constexpr int ktB = NUM_KT - (STAGES - 1);
            __builtin_amdgcn_s_wait_tensorcnt(2);
            compute_one((ktB + 0) % STAGES, ktB + 0);
            __builtin_amdgcn_s_wait_tensorcnt(1);
            compute_one((ktB + 1) % STAGES, ktB + 1);
            __builtin_amdgcn_s_wait_tensorcnt(0);
            compute_one((ktB + 2) % STAGES, ktB + 2);
        }
    }

    __syncthreads();
    if (w_tile < my_nt && w_khalf == 1) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float* dst = sRed + ((mt * 4 + w_tile) * 32 + lane) * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = acc[mt][i];
        }
    }
    __syncthreads();
    if (w_tile < my_nt && w_khalf == 0) {
        const int col = (t0 + w_tile) * 16 + lane_r;
        if (col < N) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float* src = sRed + ((mt * 4 + w_tile) * 32 + lane) * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = mt * 16 + lane_h * 8 + i;
                    if (row < M) Out[(size_t)row * N + col] = kda_f32_to_bf16(acc[mt][i] + src[i]);
                }
            }
        }
    }
#endif
}

// L2: one CTA per (sequence, head), 4 waves; lane tid owns state row v = tid (128 fp32
// values in registers) and channel tid of q/k/v/g. No cross-workgroup communication.
__global__ void __launch_bounds__(128, 1)
kda_mono_core_kernel(
    const uint16_t* __restrict__ proj,      // in_proj output rows: q | k | v | g2 | f_a | beta
    const uint16_t* __restrict__ w_fb,      // [HV*128, 128] bf16
    const float* __restrict__ a_log,        // [HV]
    const float* __restrict__ dt_bias,      // [HV*128]
    const float* __restrict__ conv_w,       // [3, 4, HV*128] (strided)
    uint16_t* conv_state,                   // bf16 [slots, 3*HV*128, taps] (strided)
    float* state,                           // fp32 [slots, HV, 128, 128] (slot strided)
    const int32_t* __restrict__ state_idx,  // [N] or [N, num_slots]
    const int32_t* __restrict__ cu_seqlens, // [N + 1] or null
    const int32_t* __restrict__ num_acc,    // [N] or null
    const uint16_t* __restrict__ norm_w,    // [128] bf16
    uint16_t* __restrict__ out,             // [M, HV*128] bf16
    KdaCoreParams p)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
    constexpr int K = KDA_D;
    __shared__ float s_g1[KDA_MAXT * K];        // f_b_proj output (bf16-rounded)
    __shared__ float s_q[KDA_MAXT * K];         // conv + l2norm q (scaled)
    __shared__ float s_k[KDA_MAXT * K];         // conv + l2norm k
    __shared__ float s_a[KDA_MAXT * K];         // per-channel decay
    __shared__ float s_ra[(KDA_MAXT - 1) * K];  // replayed record decay
    __shared__ float s_rk[(KDA_MAXT - 1) * K];  // replayed record key
    __shared__ float s_o[KDA_MAXT * K];         // pre-norm output
    __shared__ float s_nrm[2 * KDA_MAXT];       // q / k l2norm factors
    __shared__ float s_rstd[KDA_MAXT];          // gated RMSNorm factors

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_h = lane >> 4;
    const int lane_r = lane & 15;
    const int i_n = blockIdx.x / p.HV;
    const int i_h = blockIdx.x % p.HV;
    const int64_t P = (int64_t)p.HV * K;

    int bos, n_tok;
    if (cu_seqlens != nullptr) {
        bos = cu_seqlens[i_n];
        n_tok = cu_seqlens[i_n + 1] - bos;
    } else {
        bos = i_n * p.T;
        n_tok = p.T;
    }
    n_tok = min(n_tok, KDA_MAXT);
    const int32_t* idx = state_idx + (int64_t)i_n * p.stride_idx_seq;
    int seed = 0;
    if (num_acc != nullptr) seed = min(max(num_acc[i_n] - 1, 0), p.num_slots - 1);
    const int slot0 = idx[0];
    const int slot_seed = idx[seed];
    const uint16_t* tok = proj + (int64_t)bos * p.stride_proj;
    uint16_t* o_p = out + (int64_t)bos * p.stride_out + i_h * K + tid;

    // padded sequence: zero rows, no state access (uniform per CTA, before any barrier)
    if (slot_seed <= 0 || n_tok <= 0) {
        for (int t = 0; t < n_tok; ++t) o_p[(int64_t)t * p.stride_out] = 0;
        return;
    }

    // state row v = tid: 128 fp32 in registers
    float S[K];
    {
        const int slot_in = p.cache_updates ? slot0 : slot_seed;
        const float* s_row = state + (int64_t)slot_in * p.stride_state_slot + ((int64_t)i_h * K + tid) * K;
        #pragma unroll
        for (int c = 0; c < K; c += 4) {
            const f32x4u v4 = *(const f32x4u*)(s_row + c);
            S[c] = v4[0]; S[c + 1] = v4[1]; S[c + 2] = v4[2]; S[c + 3] = v4[3];
        }
    }

    // f_b_proj: g1[t, c] = bf16(sum_j f_a[t, j] * w_fb[h*128 + c, j]); wave w does columns [32w, 32w+32)
    {
        const uint16_t* pA = tok + (int64_t)min(lane_r, n_tok - 1) * p.stride_proj + 4 * P + lane_h * 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = (wave * 2 + nt) * 16;
            const uint16_t* pB = w_fb + ((int64_t)i_h * K + col0 + lane_r) * K + lane_h * 8;
            f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int j = 0; j < K / 32; ++j) {
                acc = kda_wmma_bf16(
                    *(const u32x4u*)(pA + j * 32), *(const u32x4u*)(pA + j * 32 + 16),
                    *(const u32x4u*)(pB + j * 32), *(const u32x4u*)(pB + j * 32 + 16), acc);
            }
            if (lane_h == 0) {
                #pragma unroll
                for (int i = 0; i < KDA_MAXT; ++i)
                    s_g1[i * K + col0 + lane_r] = kda_bf16_to_f32(kda_f32_to_bf16(acc[i]));
            }
        }
    }

    // replay records of the accepted tokens (a[K], k[K], err[V] at slot j's head block)
    float e_r[KDA_MAXT - 1];
    #pragma unroll
    for (int j = 1; j < KDA_MAXT; ++j) {
        e_r[j - 1] = 0.f;
        if (p.cache_updates && j <= seed) {
            const float* r = state + (int64_t)idx[j] * p.stride_state_slot + (int64_t)i_h * K * K;
            s_ra[(j - 1) * K + tid] = r[tid];
            s_rk[(j - 1) * K + tid] = r[K + tid];
            e_r[j - 1] = r[2 * K + tid];
        }
    }

    // causal conv1d (W = 4) + SiLU on channel tid of q, k, v; rolls the bf16 window in place
    float v_t[KDA_MAXT];
    #pragma unroll
    for (int t = 0; t < KDA_MAXT; ++t) v_t[t] = 0.f;
    #pragma unroll
    for (int qkv = 0; qkv < 3; ++qkv) {
        const int64_t ch = qkv * P + (int64_t)i_h * K + tid;
        uint16_t* hp = conv_state + (int64_t)slot0 * p.stride_cs_slot + ch * p.stride_cs_dim;
        const float* wp = conv_w + qkv * p.stride_cw_group + ((int64_t)i_h * K + tid) * p.stride_cw_ch;
        const float w0 = wp[0];
        const float w1 = wp[p.stride_cw_width];
        const float w2 = wp[2 * p.stride_cw_width];
        const float w3 = wp[3 * p.stride_cw_width];
        uint16_t h0 = hp[(int64_t)seed * p.stride_cs_pos];
        uint16_t h1 = hp[(int64_t)(seed + 1) * p.stride_cs_pos];
        uint16_t h2 = hp[(int64_t)(seed + 2) * p.stride_cs_pos];
        uint16_t x[KDA_MAXT];
        #pragma unroll
        for (int t = 0; t < KDA_MAXT; ++t)
            x[t] = (t < n_tok) ? tok[(int64_t)t * p.stride_proj + ch] : (uint16_t)0;
        hp[0] = h1;
        hp[p.stride_cs_pos] = h2;
        #pragma unroll
        for (int t = 0; t < KDA_MAXT; ++t) {
            if (t < n_tok) {
                float acc = kda_bf16_to_f32(h0) * w0 + kda_bf16_to_f32(h1) * w1;
                acc += kda_bf16_to_f32(h2) * w2 + kda_bf16_to_f32(x[t]) * w3;
                hp[(int64_t)(2 + t) * p.stride_cs_pos] = x[t];
                const float y = acc * kda_sigmoid(acc);
                if (qkv == 0) s_q[t * K + tid] = y;
                else if (qkv == 1) s_k[t * K + tid] = y;
                else v_t[t] = y;
                h0 = h1; h1 = h2; h2 = x[t];
            }
        }
    }
    __syncthreads();

    // gate chain, beta, output gate (lane-private); q/k l2norm factors on lanes [0, 2*n_tok)
    const float a_exp = 0.5f * __builtin_expf(a_log[i_h]);
    const float b_bias = a_exp * dt_bias[(int64_t)i_h * K + tid];
    const float gate_c = p.lower_bound * 0.7213475204444817f;
    const float nw = kda_bf16_to_f32(norm_w[tid]);
    float b_t[KDA_MAXT], sg_t[KDA_MAXT];
    #pragma unroll
    for (int t = 0; t < KDA_MAXT; ++t) {
        b_t[t] = 0.f;
        sg_t[t] = 0.f;
        if (t < n_tok) {
            const uint16_t* row = tok + (int64_t)t * p.stride_proj;
            const float th = tanhf(s_g1[t * K + tid] * a_exp + b_bias);
            s_a[t * K + tid] = __builtin_exp2f(th * gate_c + gate_c);
            b_t[t] = kda_sigmoid(kda_bf16_to_f32(row[4 * P + K + i_h]));
            sg_t[t] = kda_sigmoid(kda_bf16_to_f32(row[3 * P + (int64_t)i_h * K + tid]));
        }
    }
    if (tid < 2 * n_tok) {
        const float* src = ((tid & 1) ? s_k : s_q) + (tid >> 1) * K;
        float part[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int c = 0; c < K; ++c) part[c & 7] += src[c] * src[c];
        const float ss = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
        const float rs = __builtin_amdgcn_rsqf(ss + 1e-6f);
        s_nrm[tid] = (tid & 1) ? rs : rs * 0.08838834764831845f;  // q scale = K ** -0.5
    }
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < KDA_MAXT; ++t) {
        if (t < n_tok) {
            s_q[t * K + tid] = s_q[t * K + tid] * s_nrm[2 * t];
            s_k[t * K + tid] = s_k[t * K + tid] * s_nrm[2 * t + 1];
        }
    }
    __syncthreads();

    // ReplaySSM: re-apply the accepted tokens' rank-1 updates to the slab
    #pragma unroll
    for (int j = 1; j < KDA_MAXT; ++j) {
        if (p.cache_updates && j <= seed) {
            const float* ra = s_ra + (j - 1) * K;
            const float* rk = s_rk + (j - 1) * K;
            #pragma unroll
            for (int c = 0; c < K; ++c) S[c] = __builtin_fmaf(e_r[j - 1], rk[c], S[c] * ra[c]);
        }
    }

    // delta rule per token: S = S * a; err = beta * (v - S k); S += err (x) k; o = S q
    float o_t[KDA_MAXT];
    #pragma unroll
    for (int t = 0; t < KDA_MAXT; ++t) o_t[t] = 0.f;
    for (int t = 0; t < n_tok; ++t) {
        const float* at = s_a + t * K;
        const float* kt = s_k + t * K;
        const float* qt = s_q + t * K;
        float part[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            S[c] = S[c] * at[c];
            part[c & 7] += S[c] * kt[c];
        }
        const float stored = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
        const float err = (v_t[t] - stored) * b_t[t];
        float po[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int c = 0; c < K; ++c) {
            S[c] = S[c] + err * kt[c];
            po[c & 7] += S[c] * qt[c];
        }
        const float o = ((po[0] + po[1]) + (po[2] + po[3])) + ((po[4] + po[5]) + (po[6] + po[7]));
        o_t[t] = kda_bf16_to_f32(kda_f32_to_bf16(o));

        const int out_slot = idx[min(t, p.num_slots - 1)];
        if (out_slot > 0) {
            float* dst = state + (int64_t)out_slot * p.stride_state_slot + (int64_t)i_h * K * K;
            if (!p.cache_updates || t == 0) {
                #pragma unroll
                for (int c = 0; c < K; c += 4) {
                    f32x4u v4 = {S[c], S[c + 1], S[c + 2], S[c + 3]};
                    *(f32x4u*)(dst + (int64_t)tid * K + c) = v4;
                }
            } else {
                dst[tid] = at[tid];
                dst[K + tid] = kt[tid];
                dst[2 * K + tid] = err;
            }
        }
    }

    // gated RMSNorm over the head's 128 outputs: one reduction lane per token
    #pragma unroll
    for (int t = 0; t < KDA_MAXT; ++t)
        if (t < n_tok) s_o[t * K + tid] = o_t[t];
    __syncthreads();
    if (tid < n_tok) {
        const float* src = s_o + tid * K;
        float part[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int c = 0; c < K; ++c) part[c & 7] += src[c] * src[c];
        const float ss = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
        s_rstd[tid] = __builtin_amdgcn_rsqf(ss / (float)K + p.norm_eps);
    }
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < KDA_MAXT; ++t) {
        if (t < n_tok) {
            const float y = o_t[t] * s_rstd[t] * nw * sg_t[t];
            o_p[(int64_t)t * p.stride_out] = kda_f32_to_bf16(y);
        }
    }
#endif
}

// ---------------------------------------------------------------------------------
// Host launchers: every pointer is asserted non-null and every HIP status is checked
// before the caller can synchronize.
// ---------------------------------------------------------------------------------

static void kda_require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("kda_mono: ") + what);
}

static void kda_check_launch(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess)
        throw std::runtime_error(std::string("kda_mono: ") + what + ": " + hipGetErrorString(e));
}

template <int K_DIM, int MT>
static void kda_launch_gemm(const uint16_t* x, const uint16_t* w, uint16_t* o, int M, int N) {
    (void)hipGetLastError();  // clear stale thread status so the check below is this launch's
    hipLaunchKernelGGL((kda_mono_gemm_kernel<K_DIM, MT>), dim3(256), dim3(256), 0,
                       at::hip::getCurrentHIPStream(), x, w, o, M, N);
    kda_check_launch("gemm launch");
}

void kda_mono_gemm(torch::Tensor X, torch::Tensor W, torch::Tensor Out) {
    kda_require(X.is_cuda() && W.is_cuda() && Out.is_cuda(), "gemm tensors must be on the GPU");
    kda_require(X.dtype() == torch::kBFloat16 && W.dtype() == torch::kBFloat16
                && Out.dtype() == torch::kBFloat16, "gemm tensors must be bf16");
    kda_require(X.dim() == 2 && W.dim() == 2 && Out.dim() == 2, "gemm tensors must be 2-D");
    kda_require(X.is_contiguous() && W.is_contiguous() && Out.is_contiguous(), "gemm tensors must be contiguous");
    const int64_t M = X.size(0), K = X.size(1), N = W.size(0);
    kda_require(W.size(1) == K && Out.size(0) == M && Out.size(1) == N, "gemm shape mismatch");
    kda_require(M >= 1 && M <= 128, "gemm M must be in [1, 128]");
    kda_require(N >= 16 && (N + 15) / 16 <= 4 * 256, "gemm N out of range");
    const uint16_t* x = (const uint16_t*)X.data_ptr();
    const uint16_t* w = (const uint16_t*)W.data_ptr();
    uint16_t* o = (uint16_t*)Out.data_ptr();
    kda_require(x != nullptr && w != nullptr && o != nullptr, "gemm null device pointer");
    const int mt = M <= 16 ? 1 : (M <= 32 ? 2 : (M <= 64 ? 4 : 8));
    if (K == 7168) {
        if (mt == 1) kda_launch_gemm<7168, 1>(x, w, o, (int)M, (int)N);
        else if (mt == 2) kda_launch_gemm<7168, 2>(x, w, o, (int)M, (int)N);
        else if (mt == 4) kda_launch_gemm<7168, 4>(x, w, o, (int)M, (int)N);
        else kda_launch_gemm<7168, 8>(x, w, o, (int)M, (int)N);
    } else if (K == 3072) {
        if (mt == 1) kda_launch_gemm<3072, 1>(x, w, o, (int)M, (int)N);
        else if (mt == 2) kda_launch_gemm<3072, 2>(x, w, o, (int)M, (int)N);
        else if (mt == 4) kda_launch_gemm<3072, 4>(x, w, o, (int)M, (int)N);
        else kda_launch_gemm<3072, 8>(x, w, o, (int)M, (int)N);
    } else {
        kda_require(false, "gemm K must be 7168 (in_proj) or 3072 (o_proj)");
    }
}

// cu_seqlens / num_acc: pass an empty tensor for "none" (plain decode, one token per sequence)
void kda_mono_core(
    torch::Tensor proj, torch::Tensor w_fb, torch::Tensor a_log, torch::Tensor dt_bias,
    torch::Tensor conv_w, torch::Tensor conv_state, torch::Tensor state,
    torch::Tensor state_idx, torch::Tensor cu_seqlens, torch::Tensor num_acc,
    torch::Tensor norm_w, torch::Tensor out,
    int64_t num_seqs, int64_t T, double lower_bound, double norm_eps, bool cache_updates)
{
    for (const torch::Tensor* t : {&proj, &w_fb, &a_log, &dt_bias, &conv_w, &conv_state,
                                   &state, &state_idx, &norm_w, &out}) {
        kda_require(t->defined() && t->is_cuda() && t->numel() > 0, "core tensor missing or not on the GPU");
        kda_require(t->data_ptr() != nullptr, "core null device pointer");
    }
    const bool has_cu = cu_seqlens.defined() && cu_seqlens.numel() > 0;
    const bool has_acc = num_acc.defined() && num_acc.numel() > 0;
    const int64_t HV = a_log.numel();
    const int64_t P = HV * KDA_D;
    kda_require(HV >= 1 && num_seqs >= 1 && num_seqs * HV <= 65535 * 16, "core grid out of range");
    kda_require(proj.dtype() == torch::kBFloat16 && proj.dim() == 2 && proj.stride(1) == 1
                && proj.size(1) >= 4 * P + KDA_D + HV, "proj must be bf16 [M, >= 4P + 128 + HV]");
    kda_require(out.dtype() == torch::kBFloat16 && out.dim() == 2 && out.stride(1) == 1
                && out.size(1) == P && out.size(0) == proj.size(0), "out must be bf16 [M, P]");
    kda_require(w_fb.dtype() == torch::kBFloat16 && w_fb.is_contiguous() && w_fb.dim() == 2
                && w_fb.size(0) == P && w_fb.size(1) == KDA_D, "w_fb must be bf16 [P, 128]");
    kda_require(a_log.dtype() == torch::kFloat32 && a_log.is_contiguous(), "A_log must be fp32");
    kda_require(dt_bias.dtype() == torch::kFloat32 && dt_bias.is_contiguous()
                && dt_bias.numel() == P, "dt_bias must be fp32 [P]");
    kda_require(conv_w.dtype() == torch::kFloat32 && conv_w.dim() == 3 && conv_w.size(0) == 3
                && conv_w.size(1) == 4 && conv_w.size(2) == P, "conv weight must be fp32 [3, 4, P]");
    kda_require(norm_w.dtype() == torch::kBFloat16 && norm_w.is_contiguous()
                && norm_w.numel() == KDA_D, "norm weight must be bf16 [128]");
    kda_require(state.dtype() == torch::kFloat32 && state.dim() == 4 && state.size(1) == HV
                && state.size(2) == KDA_D && state.size(3) == KDA_D
                && state.stride(1) == KDA_D * KDA_D && state.stride(2) == KDA_D && state.stride(3) == 1,
                "state must be fp32 [slots, HV, 128, 128], dense per slot");
    kda_require(state_idx.dtype() == torch::kInt32 && state_idx.dim() >= 1 && state_idx.dim() <= 2
                && (state_idx.dim() == 1 || state_idx.stride(1) == 1) && state_idx.size(0) >= num_seqs,
                "state index table must be int32 [N] or dense-row [N, slots]");
    const int64_t num_slots = state_idx.dim() == 2 ? state_idx.size(1) : 1;
    const int64_t stride_idx = state_idx.stride(0);
    kda_require(num_slots >= 1 && num_slots <= KDA_MAXT, "state index table wider than 8 slots");
    kda_require(conv_state.dtype() == torch::kBFloat16 && conv_state.dim() == 3
                && conv_state.size(1) == 3 * P && conv_state.size(2) >= 2 + num_slots,
                "conv_state must be bf16 [slots, 3P, >= 2 + num_slots]");
    if (has_cu) {
        kda_require(cu_seqlens.is_cuda() && cu_seqlens.dtype() == torch::kInt32 && cu_seqlens.is_contiguous()
                    && cu_seqlens.numel() >= num_seqs + 1, "cu_seqlens must be int32 [N + 1]");
        kda_require(cu_seqlens.data_ptr() != nullptr, "core null device pointer");
        kda_require(state_idx.dim() == 2, "varlen needs an [N, slots] state index table");
    } else {
        kda_require(T >= 1 && T <= num_slots && num_seqs * T <= proj.size(0), "T out of range");
    }
    if (has_acc) {
        kda_require(num_acc.is_cuda() && num_acc.dtype() == torch::kInt32 && num_acc.is_contiguous()
                    && num_acc.numel() >= num_seqs, "num_accepted must be int32 [N]");
        kda_require(num_acc.data_ptr() != nullptr, "core null device pointer");
    }
    kda_require(!cache_updates || state_idx.dim() == 2, "cache_updates needs an [N, slots] state index table");

    KdaCoreParams p;
    p.stride_proj = proj.stride(0);
    p.stride_out = out.stride(0);
    p.stride_state_slot = state.stride(0);
    p.stride_cs_slot = conv_state.stride(0);
    p.stride_cs_dim = conv_state.stride(1);
    p.stride_cs_pos = conv_state.stride(2);
    p.stride_cw_group = conv_w.stride(0);
    p.stride_cw_width = conv_w.stride(1);
    p.stride_cw_ch = conv_w.stride(2);
    p.stride_idx_seq = (int32_t)stride_idx;
    p.num_slots = (int32_t)num_slots;
    p.T = (int32_t)T;
    p.HV = (int32_t)HV;
    p.cache_updates = cache_updates ? 1 : 0;
    p.lower_bound = (float)lower_bound;
    p.norm_eps = (float)norm_eps;

    (void)hipGetLastError();  // clear stale thread status so the check below is this launch's
    hipLaunchKernelGGL(kda_mono_core_kernel, dim3((uint32_t)(num_seqs * HV)), dim3(128), 0,
                       at::hip::getCurrentHIPStream(),
                       (const uint16_t*)proj.data_ptr(), (const uint16_t*)w_fb.data_ptr(),
                       (const float*)a_log.data_ptr(), (const float*)dt_bias.data_ptr(),
                       (const float*)conv_w.data_ptr(), (uint16_t*)conv_state.data_ptr(),
                       (float*)state.data_ptr(), (const int32_t*)state_idx.data_ptr(),
                       has_cu ? (const int32_t*)cu_seqlens.data_ptr() : (const int32_t*)nullptr,
                       has_acc ? (const int32_t*)num_acc.data_ptr() : (const int32_t*)nullptr,
                       (const uint16_t*)norm_w.data_ptr(), (uint16_t*)out.data_ptr(), p);
    kda_check_launch("core launch");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("kda_mono_gemm", &kda_mono_gemm, "KDA in_proj / o_proj TDM + WMMA GEMM");
    m.def("kda_mono_core", &kda_mono_core, "KDA fused f_b + conv + recurrence + gated norm");
}
