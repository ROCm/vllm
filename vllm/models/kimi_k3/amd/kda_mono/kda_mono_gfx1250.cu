// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Kimi-K3.1 KDA decode monokernel for gfx1250 (MI455X, wave32): fuses f_b_proj,
// causal conv1d, lower-bound gate, ReplaySSM replay/record, FP32 recurrence, and gated RMSNorm.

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

#define KDA_MAXT 8
#define KDA_D 128
#define KDA_LOG2E 1.4426950408889634f

struct KdaCoreParams {
    int64_t stride_proj;
    int64_t stride_out;
    int64_t stride_state_slot;
    int64_t stride_cs_slot;
    int64_t stride_cs_dim;
    int64_t stride_cs_pos;
    int64_t stride_cw_group;
    int64_t stride_cw_width;
    int64_t stride_cw_ch;
    int64_t stride_rec_row;
    int64_t stride_rec_head;
    int64_t stride_rec_tok;
    int32_t stride_idx_seq;
    int32_t num_slots;
    int32_t num_state_slots;
    int32_t num_tokens;
    int32_t num_record_rows;
    int32_t rec_toks;
    int32_t T;
    int32_t HV;
    int32_t cache_updates;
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

__device__ __forceinline__ void kda_lds_barrier() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
}

template <int TILE_U16, int PAD_U16 = 8>
__device__ __forceinline__ void kda_tdm_load_u16(
    uint32_t lds_byte_addr, uint64_t global_base_bytes, uint32_t rem_k,
    uint32_t rem_rows, uint32_t tile_rows, uint64_t stride_u16)
{
    static_assert((TILE_U16 * 2) >= 128 && (TILE_U16 * 2) <= 1024 && ((TILE_U16 & (TILE_U16 - 1)) == 0));
    constexpr uint32_t enc_interval = __builtin_ctz((uint32_t)(TILE_U16 * 2)) - 3;
    constexpr uint32_t enc_amount = (PAD_U16 * 2) / 4 - 1;
    constexpr uint32_t g1_dw0 = (1u << 16) | (1u << 20) | (enc_interval << 22) | (enc_amount << 25);

    lds_byte_addr = __builtin_amdgcn_readfirstlane(lds_byte_addr);
    const uint32_t base_lo = __builtin_amdgcn_readfirstlane((uint32_t)global_base_bytes);
    const uint32_t base_hi = __builtin_amdgcn_readfirstlane((uint32_t)(global_base_bytes >> 32));
    rem_k = __builtin_amdgcn_readfirstlane(rem_k);
    rem_rows = __builtin_amdgcn_readfirstlane(rem_rows);
    tile_rows = __builtin_amdgcn_readfirstlane(tile_rows);
    const uint32_t stride_lo = __builtin_amdgcn_readfirstlane((uint32_t)stride_u16);
    const uint32_t stride_hi = __builtin_amdgcn_readfirstlane((uint32_t)(stride_u16 >> 32));

    i32x4 g0;
    g0[0] = 1;
    g0[1] = (int32_t)lds_byte_addr;
    g0[2] = (int32_t)base_lo;
    g0[3] = (int32_t)((2u << 30) | (base_hi & 0x01FFFFFFu));

    i32x8 g1;
    g1[0] = (int32_t)g1_dw0;
    g1[1] = (int32_t)(rem_k << 16);
    g1[2] = (int32_t)((rem_k >> 16) | (rem_rows << 16));
    g1[3] = (int32_t)((rem_rows >> 16) | ((uint32_t)TILE_U16 << 16));
    g1[4] = (int32_t)(tile_rows & 0xFFFFu);
    g1[5] = (int32_t)stride_lo;
    g1[6] = (int32_t)(stride_hi & 0xFFFFu);
    g1[7] = 0;

    i32x4 g2 = {0, 0, 0, 0};
    i32x4 g3 = {0, 0, 0, 0};
    i32x8 unused = {0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(g0, g1, g2, g3, unused, 0);
}

__device__ __forceinline__ float kda_exp2f(float x) {
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}

__device__ __forceinline__ uint32_t kda_cvt_pk_bf16(float a, float b) {
    uint32_t out;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

__device__ __forceinline__ uint16_t kda_f32_to_bf16(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float kda_bf16_to_f32(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}

__device__ __forceinline__ float kda_sigmoid(float x) {
    return __builtin_amdgcn_rcpf(1.0f + kda_exp2f(-x * KDA_LOG2E));
}

__device__ __forceinline__ float kda_warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// 4-row lane reduce-scatter over 32 lanes (returns sum of row lane>>3 on lanes [8r..8r+7]).
__device__ __forceinline__ float kda_reduce_scatter4(const float (&v)[4], int lane) {
    const bool b4 = (lane & 16) != 0;
    const bool b3 = (lane & 8) != 0;
    float a0 = (b4 ? v[2] : v[0]) + __shfl_xor(b4 ? v[0] : v[2], 16, 32);
    float a1 = (b4 ? v[3] : v[1]) + __shfl_xor(b4 ? v[1] : v[3], 16, 32);
    float x = (b3 ? a1 : a0) + __shfl_xor(b3 ? a0 : a1, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

// Companion 4-row all-gather matching kda_reduce_scatter4.
__device__ __forceinline__ void kda_all_gather4(float x, float (&out)[4], int lane) {
    const bool b4 = (lane & 16) != 0;
    const bool b3 = (lane & 8) != 0;
    const float p = __shfl_xor(x, 8, 32);
    const float g0 = b3 ? p : x;
    const float g1 = b3 ? x : p;
    const float h0 = __shfl_xor(g0, 16, 32);
    const float h1 = __shfl_xor(g1, 16, 32);
    out[0] = b4 ? h0 : g0;
    out[1] = b4 ? h1 : g1;
    out[2] = b4 ? g0 : h0;
    out[3] = b4 ? g1 : h1;
}

__device__ __forceinline__ uint64_t kda_pack_bf16x4(float a, float b, float c, float d) {
    return (uint64_t)kda_cvt_pk_bf16(a, b) | ((uint64_t)kda_cvt_pk_bf16(c, d) << 32);
}

__device__ __forceinline__ void kda_unpack_bf16x4(uint64_t u, float& a, float& b, float& c, float& d) {
    a = kda_bf16_to_f32((uint16_t)(u & 0xFFFFu));
    b = kda_bf16_to_f32((uint16_t)((u >> 16) & 0xFFFFu));
    c = kda_bf16_to_f32((uint16_t)((u >> 32) & 0xFFFFu));
    d = kda_bf16_to_f32((uint16_t)((u >> 48) & 0xFFFFu));
}

#endif

// 1 CTA per (seq, head), 32 waves (4 rows/wave): f_b + conv1d + ReplaySSM + recurrence + norm.
template <bool SINGLE_TOK, bool USE_TDM, bool EXTERNAL_RECORDS>
__global__ void __launch_bounds__(1024, 1)
kda_mono_core_kernel(
    const uint16_t* __restrict__ proj,
    const uint16_t* __restrict__ w_fb,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ conv_w,
    uint16_t* conv_state,
    float* state,
    const int32_t* __restrict__ state_idx,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_acc,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ out,
    float* replay_records,
    const int32_t* __restrict__ replay_record_rows,
    KdaCoreParams p)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1250__) || defined(__gfx1250_strict__))
    constexpr int K = KDA_D;
    constexpr int ROWS = 4;
    constexpr int MAXT = SINGLE_TOK ? 1 : KDA_MAXT;
    constexpr int S_PITCH = K + 4;

    __shared__ __attribute__((aligned(16))) float s_state[USE_TDM ? (K * S_PITCH) : 4];
    __shared__ float s_q[MAXT * K];
    __shared__ float s_k[MAXT * K];
    __shared__ float s_v[MAXT * K];
    __shared__ float s_a[MAXT * K];
    __shared__ float s_o[MAXT * K];
    __shared__ float s_beta[MAXT];
    __shared__ float s_nw[K];
    __shared__ float s_ra[SINGLE_TOK ? 1 : (KDA_MAXT - 1) * K];
    __shared__ float s_rk[SINGLE_TOK ? 1 : (KDA_MAXT - 1) * K];
    __shared__ float s_re[SINGLE_TOK ? 1 : (KDA_MAXT - 1) * K];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane_h = lane >> 4;
    const int lane_r = lane & 15;
    const int k0 = lane * 4;
    const int v_base = wave * ROWS;

    const int i_n = blockIdx.x / p.HV;
    const int i_h = blockIdx.x % p.HV;
    const int64_t P = (int64_t)p.HV * K;

    const int32_t* idx = state_idx + (int64_t)i_n * p.stride_idx_seq;
    const float alog_val = a_log[i_h];
    int slots[MAXT];
    int bos, n_tok, seed;
    if constexpr (SINGLE_TOK) {
        const int raw0 = idx[0];
        slots[0] = (raw0 > 0 && raw0 < p.num_state_slots) ? raw0 : 0;
        bos = i_n;
        n_tok = (bos < p.num_tokens) ? 1 : 0;
        seed = 0;
    } else {
        const int ns = p.num_slots;
        const int cu0 = (cu_seqlens != nullptr) ? cu_seqlens[i_n] : (i_n * p.T);
        const int cu1 = (cu_seqlens != nullptr) ? cu_seqlens[i_n + 1] : ((i_n + 1) * p.T);
        const int raw_acc = (num_acc != nullptr) ? num_acc[i_n] : 1;
        #pragma unroll
        for (int s = 0; s < KDA_MAXT; ++s) {
            const int raw_s = (s < ns) ? idx[s] : 0;
            slots[s] = (raw_s > 0 && raw_s < p.num_state_slots) ? raw_s : 0;
        }
        bos = cu0;
        n_tok = (bos >= 0 && bos < p.num_tokens) ? min(min(cu1 - cu0, ns), p.num_tokens - bos) : 0;
        seed = (num_acc != nullptr) ? max(raw_acc - 1, 0) : 0;
    }

    const int slot0 = slots[0];
    int slot_seed = 0;
    if constexpr (SINGLE_TOK) {
        slot_seed = slot0;
    } else {
        #pragma unroll
        for (int s = 0; s < KDA_MAXT; ++s) {
            if (seed == s) slot_seed = slots[s];
        }
    }

    const uint16_t* tok = proj + (int64_t)bos * p.stride_proj;
    if (slot0 <= 0 || slot_seed <= 0 || n_tok <= 0) {
        for (int t = 0; t < n_tok; ++t) {
            if (tid < K) out[(int64_t)(bos + t) * p.stride_out + (int64_t)i_h * K + tid] = 0;
        }
        return;
    }

    float* rec_p = nullptr;
    if constexpr (EXTERNAL_RECORDS) {
        const int rec_row = min(max(replay_record_rows[i_n], 0), p.num_record_rows - 1);
        rec_p = replay_records + (int64_t)rec_row * p.stride_rec_row + (int64_t)i_h * p.stride_rec_head;
    }

    // Issue Cycle-1 TDM state load into LDS (independent tensorcnt from loadcnt).
    const int slot_in = (!SINGLE_TOK && p.cache_updates) ? slot0 : slot_seed;
    if constexpr (USE_TDM) {
        const float* g_row = state + (int64_t)slot_in * p.stride_state_slot
                           + ((int64_t)i_h * K + v_base) * K;
        const uint32_t lds_addr = (uint32_t)(uintptr_t)(s_state + v_base * S_PITCH);
        kda_tdm_load_u16<256, 8>(
            lds_addr, (uint64_t)g_row, 256u, (uint32_t)ROWS, (uint32_t)ROWS, 256ull);
    }

    const float neg_a_log2e = -kda_exp2f(alog_val * KDA_LOG2E) * KDA_LOG2E;
    const float lb_log2e = p.lower_bound * KDA_LOG2E;

    // Parallel wave-role prologue: f_b (0..7) | conv (8..19) | replay (20..26) | beta+norm_w (27).
    if (wave < 8) {
        const int col0 = wave * 16;
        const uint16_t* pA = tok + (int64_t)min(lane_r, n_tok - 1) * p.stride_proj + 4 * P + lane_h * 8;
        const uint16_t* pB = w_fb + ((int64_t)i_h * K + col0 + lane_r) * K + lane_h * 8;
        const float dtb = dt_bias[(int64_t)i_h * K + col0 + lane_r];
        u32x4 alo[4], ahi[4], blo[4], bhi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            alo[j] = *(const u32x4u*)(pA + j * 32);
            ahi[j] = *(const u32x4u*)(pA + j * 32 + 16);
            blo[j] = *(const u32x4u*)(pB + j * 32);
            bhi[j] = *(const u32x4u*)(pB + j * 32 + 16);
        }
        f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc = kda_wmma_bf16(alo[j], ahi[j], blo[j], bhi[j], acc);
        }
        if (lane_h == 0) {
            #pragma unroll
            for (int t = 0; t < MAXT; ++t) {
                if (SINGLE_TOK || t < n_tok) {
                    const float g1 = kda_bf16_to_f32(kda_f32_to_bf16(acc[t]));
                    const float sig = __builtin_amdgcn_rcpf(1.0f + kda_exp2f(neg_a_log2e * (g1 + dtb)));
                    s_a[t * K + col0 + lane_r] = kda_exp2f(lb_log2e * sig);
                }
            }
        }
    } else if (wave < 20) {
        const int cid = (wave - 8) * 32 + lane;
        const int qkv = cid >> 7;
        const int c = cid & 127;
        const int64_t ch = qkv * P + (int64_t)i_h * K + c;
        uint16_t* hp = conv_state + (int64_t)slot0 * p.stride_cs_slot + ch * p.stride_cs_dim;
        const float* wp = conv_w + qkv * p.stride_cw_group + ((int64_t)i_h * K + c) * p.stride_cw_ch;
        const float w0 = wp[0], w1 = wp[p.stride_cw_width], w2 = wp[2 * p.stride_cw_width], w3 = wp[3 * p.stride_cw_width];
        uint16_t h0 = hp[(int64_t)seed * p.stride_cs_pos];
        uint16_t h1 = hp[(int64_t)(seed + 1) * p.stride_cs_pos];
        uint16_t h2 = hp[(int64_t)(seed + 2) * p.stride_cs_pos];
        uint16_t x_buf[MAXT];
        #pragma unroll
        for (int t = 0; t < MAXT; ++t)
            x_buf[t] = (SINGLE_TOK || t < n_tok) ? tok[(int64_t)t * p.stride_proj + ch] : (uint16_t)0;
        hp[0] = h1;
        hp[p.stride_cs_pos] = h2;
        #pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (SINGLE_TOK || t < n_tok) {
                float acc = kda_bf16_to_f32(h0) * w0 + kda_bf16_to_f32(h1) * w1
                          + kda_bf16_to_f32(h2) * w2 + kda_bf16_to_f32(x_buf[t]) * w3;
                hp[(int64_t)(2 + t) * p.stride_cs_pos] = x_buf[t];
                const float y = acc * kda_sigmoid(acc);
                if (qkv == 0) s_q[t * K + c] = y;
                else if (qkv == 1) s_k[t * K + c] = y;
                else s_v[t * K + c] = y;
                h0 = h1; h1 = h2; h2 = x_buf[t];
            }
        }
    } else if (wave < 27) {
        if constexpr (!SINGLE_TOK) {
            const int rec_w = wave - 20;
            if (p.cache_updates && rec_w < seed) {
                const float* rp = nullptr;
                if constexpr (EXTERNAL_RECORDS) {
                    rp = rec_p + (int64_t)rec_w * p.stride_rec_tok;
                } else {
                    int rslot = slots[1];
                    #pragma unroll
                    for (int s = 2; s < KDA_MAXT; ++s) {
                        if (rec_w + 1 == s) rslot = slots[s];
                    }
                    if (rslot > 0) {
                        rp = state + (int64_t)rslot * p.stride_state_slot + (int64_t)i_h * K * K;
                    }
                }
                if (rp != nullptr) {
                    *(f32x4u*)(s_ra + rec_w * K + k0) = *(const f32x4u*)(rp + k0);
                    *(f32x4u*)(s_rk + rec_w * K + k0) = *(const f32x4u*)(rp + K + k0);
                    *(f32x4u*)(s_re + rec_w * K + k0) = *(const f32x4u*)(rp + 2 * K + k0);
                } else {
                    *(f32x4u*)(s_ra + rec_w * K + k0) = {1.f, 1.f, 1.f, 1.f};
                    *(f32x4u*)(s_rk + rec_w * K + k0) = {0.f, 0.f, 0.f, 0.f};
                    *(f32x4u*)(s_re + rec_w * K + k0) = {0.f, 0.f, 0.f, 0.f};
                }
            }
        }
    } else if (wave == 27) {
        if (lane < n_tok) {
            s_beta[lane] = kda_sigmoid(kda_bf16_to_f32(tok[(int64_t)lane * p.stride_proj + 4 * P + K + i_h]));
        }
        const uint64_t nw_u = *(const uint64_t*)(norm_w + k0);
        float nw0, nw1, nw2, nw3;
        kda_unpack_bf16x4(nw_u, nw0, nw1, nw2, nw3);
        *(f32x4u*)(s_nw + k0) = {nw0, nw1, nw2, nw3};
    }

    f32x4u S[ROWS];
    if constexpr (!USE_TDM) {
        const float* s_base = state + (int64_t)slot_in * p.stride_state_slot
                            + ((int64_t)i_h * K + v_base) * K + k0;
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            S[r] = *(const f32x4u*)(s_base + r * K);
        }
    }

    kda_lds_barrier();

    if (wave < n_tok) {
        const int t = wave;
        f32x4u qv = *(const f32x4u*)(s_q + t * K + k0);
        f32x4u kv = *(const f32x4u*)(s_k + t * K + k0);
        float qss = kda_warp_sum32(qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3]);
        float kss = kda_warp_sum32(kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3]);
        qv = qv * (__builtin_amdgcn_rsqf(qss + 1e-6f) * 0.08838834764831845f);
        kv = kv * __builtin_amdgcn_rsqf(kss + 1e-6f);
        *(f32x4u*)(s_q + t * K + k0) = qv;
        *(f32x4u*)(s_k + t * K + k0) = kv;
    }

    if constexpr (USE_TDM) {
        __builtin_amdgcn_s_wait_tensorcnt(0);
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            S[r] = *(const f32x4u*)(s_state + (v_base + r) * S_PITCH + k0);
        }
    }

    kda_lds_barrier();

    if constexpr (!SINGLE_TOK) {
        if (p.cache_updates && seed > 0) {
            for (int j = 0; j < seed; ++j) {
                const f32x4u ra = *(const f32x4u*)(s_ra + j * K + k0);
                const f32x4u rk = *(const f32x4u*)(s_rk + j * K + k0);
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float er = s_re[j * K + v_base + r];
                    S[r][0] = __builtin_fmaf(er, rk[0], S[r][0] * ra[0]);
                    S[r][1] = __builtin_fmaf(er, rk[1], S[r][1] * ra[1]);
                    S[r][2] = __builtin_fmaf(er, rk[2], S[r][2] * ra[2]);
                    S[r][3] = __builtin_fmaf(er, rk[3], S[r][3] * ra[3]);
                }
            }
        }
    }

    auto step_token = [&](int t, bool store_full_state) {
        const f32x4u at = *(const f32x4u*)(s_a + t * K + k0);
        const f32x4u kt = *(const f32x4u*)(s_k + t * K + k0);
        const f32x4u qt = *(const f32x4u*)(s_q + t * K + k0);
        const float bt = s_beta[t];

        float kd_part[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            S[r] = S[r] * at;
            kd_part[r] = S[r][0]*kt[0] + S[r][1]*kt[1] + S[r][2]*kt[2] + S[r][3]*kt[3];
        }
        float kd[ROWS];
        kda_all_gather4(kda_reduce_scatter4(kd_part, lane), kd, lane);

        float qd_part[ROWS];
        float er_r[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float vt = s_v[t * K + v_base + r];
            const float err = (vt - kd[r]) * bt;
            er_r[r] = err;
            S[r][0] = __builtin_fmaf(err, kt[0], S[r][0]);
            S[r][1] = __builtin_fmaf(err, kt[1], S[r][1]);
            S[r][2] = __builtin_fmaf(err, kt[2], S[r][2]);
            S[r][3] = __builtin_fmaf(err, kt[3], S[r][3]);
            qd_part[r] = S[r][0]*qt[0] + S[r][1]*qt[1] + S[r][2]*qt[2] + S[r][3]*qt[3];
        }

        int out_slot = slots[0];
        if constexpr (!SINGLE_TOK) {
            #pragma unroll
            for (int s = 1; s < KDA_MAXT; ++s) {
                if (t == s) out_slot = slots[s];
            }
        }
        if (out_slot > 0) {
            if (store_full_state) {
                float* d_base = state + (int64_t)out_slot * p.stride_state_slot
                              + ((int64_t)i_h * K + v_base) * K + k0;
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    *(f32x4u*)(d_base + r * K) = S[r];
                }
            } else {
                float* rdst;
                if constexpr (EXTERNAL_RECORDS) {
                    rdst = rec_p + (int64_t)(t - 1) * p.stride_rec_tok;
                } else {
                    rdst = state + (int64_t)out_slot * p.stride_state_slot + (int64_t)i_h * K * K;
                }
                if (!EXTERNAL_RECORDS || (t - 1) < p.rec_toks) {
                    if (wave == 0) {
                        *(f32x4u*)(rdst + k0) = at;
                        *(f32x4u*)(rdst + K + k0) = kt;
                    }
                    if (lane == 0) {
                        f32x4u ev = {er_r[0], er_r[1], er_r[2], er_r[3]};
                        *(f32x4u*)(rdst + 2 * K + v_base) = ev;
                    }
                }
            }
        }

        const float qd_row = kda_reduce_scatter4(qd_part, lane);
        if ((lane & 7) == 0) {
            s_o[t * K + v_base + (lane >> 3)] = kda_bf16_to_f32(kda_f32_to_bf16(qd_row));
        }
    };

    if constexpr (SINGLE_TOK) {
        step_token(0, true);
    } else if (p.cache_updates) {
        step_token(0, true);
        for (int t = 1; t < n_tok; ++t) step_token(t, false);
    } else {
        for (int t = 0; t < n_tok; ++t) step_token(t, true);
    }

    kda_lds_barrier();

    if (wave < n_tok) {
        const int t = wave;
        const uint64_t g2_u = *(const uint64_t*)(tok + (int64_t)t * p.stride_proj + 3 * P + (int64_t)i_h * K + k0);
        const f32x4u ov = *(const f32x4u*)(s_o + t * K + k0);
        const f32x4u nw = *(const f32x4u*)(s_nw + k0);
        float ss = kda_warp_sum32(ov[0]*ov[0] + ov[1]*ov[1] + ov[2]*ov[2] + ov[3]*ov[3]);
        const float rstd = __builtin_amdgcn_rsqf(ss * (1.0f / (float)K) + p.norm_eps);
        float g0, g1, g2, g3;
        kda_unpack_bf16x4(g2_u, g0, g1, g2, g3);

        const uint64_t out_u = kda_pack_bf16x4(
            ov[0] * rstd * nw[0] * kda_sigmoid(g0),
            ov[1] * rstd * nw[1] * kda_sigmoid(g1),
            ov[2] * rstd * nw[2] * kda_sigmoid(g2),
            ov[3] * rstd * nw[3] * kda_sigmoid(g3));
        *(uint64_t*)(out + (int64_t)(bos + t) * p.stride_out + (int64_t)i_h * K + k0) = out_u;
    }
#endif
}

static void kda_require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("kda_mono: ") + what);
}

static void kda_check_launch(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess)
        throw std::runtime_error(std::string("kda_mono: ") + what + ": " + hipGetErrorString(e));
}

void kda_mono_core(
    torch::Tensor proj, torch::Tensor w_fb, torch::Tensor a_log, torch::Tensor dt_bias,
    torch::Tensor conv_w, torch::Tensor conv_state, torch::Tensor state,
    torch::Tensor state_idx, torch::Tensor cu_seqlens, torch::Tensor num_acc,
    torch::Tensor norm_w, torch::Tensor out,
    int64_t num_seqs, int64_t T, double lower_bound, double norm_eps,
    bool cache_updates, torch::Tensor replay_records, torch::Tensor replay_record_rows)
{
    for (const torch::Tensor* t : {&proj, &w_fb, &a_log, &dt_bias, &conv_w, &conv_state, &state, &state_idx, &norm_w, &out}) {
        kda_require(t->defined() && t->is_cuda() && t->numel() > 0 && t->data_ptr() != nullptr, "core tensor invalid");
    }
    const bool has_cu = cu_seqlens.defined() && cu_seqlens.numel() > 0;
    const bool has_acc = num_acc.defined() && num_acc.numel() > 0;
    const bool has_ext_rec = replay_records.defined() && replay_records.numel() > 0;
    const int64_t HV = a_log.numel();
    const int64_t P = HV * KDA_D;
    kda_require(HV >= 1 && num_seqs >= 1 && num_seqs * HV <= 65535 * 16, "core grid out of range");
    kda_require(proj.dtype() == torch::kBFloat16 && proj.dim() == 2 && proj.stride(1) == 1
                && ((uintptr_t)proj.data_ptr() & 7) == 0 && (proj.stride(0) & 3) == 0
                && proj.size(1) >= 4 * P + KDA_D + HV, "proj invalid");
    kda_require(out.dtype() == torch::kBFloat16 && out.dim() == 2 && out.stride(1) == 1
                && ((uintptr_t)out.data_ptr() & 7) == 0 && (out.stride(0) & 3) == 0
                && out.size(1) == P && out.size(0) == proj.size(0), "out invalid");
    kda_require(w_fb.dtype() == torch::kBFloat16 && w_fb.is_contiguous() && w_fb.size(0) == P && w_fb.size(1) == KDA_D, "w_fb invalid");
    kda_require(a_log.dtype() == torch::kFloat32 && a_log.is_contiguous(), "A_log invalid");
    kda_require(dt_bias.dtype() == torch::kFloat32 && dt_bias.is_contiguous() && dt_bias.numel() == P, "dt_bias invalid");
    kda_require(conv_w.dtype() == torch::kFloat32 && conv_w.dim() == 3 && conv_w.size(0) == 3 && conv_w.size(1) == 4 && conv_w.size(2) == P, "conv_w invalid");
    kda_require(norm_w.dtype() == torch::kBFloat16 && norm_w.is_contiguous() && ((uintptr_t)norm_w.data_ptr() & 7) == 0 && norm_w.numel() == KDA_D, "norm_w invalid");
    kda_require(state.dtype() == torch::kFloat32 && state.dim() == 4 && state.size(1) == HV && state.size(2) == KDA_D && state.size(3) == KDA_D
                && state.stride(1) == KDA_D * KDA_D && state.stride(2) == KDA_D && state.stride(3) == 1, "state invalid");
    kda_require(state_idx.dtype() == torch::kInt32 && state_idx.dim() >= 1 && state_idx.dim() <= 2
                && (state_idx.dim() == 1 || state_idx.stride(1) == 1) && state_idx.size(0) >= num_seqs, "state_idx invalid");
    const int64_t num_slots = state_idx.dim() == 2 ? state_idx.size(1) : 1;
    kda_require(num_slots >= 1 && num_slots <= KDA_MAXT, "num_slots invalid");
    kda_require(conv_state.dtype() == torch::kBFloat16 && conv_state.dim() == 3 && conv_state.size(1) == 3 * P && conv_state.size(2) >= 2 + num_slots, "conv_state invalid");
    if (has_cu) {
        kda_require(cu_seqlens.is_cuda() && cu_seqlens.dtype() == torch::kInt32 && cu_seqlens.is_contiguous() && cu_seqlens.numel() >= num_seqs + 1 && cu_seqlens.data_ptr() != nullptr, "cu_seqlens invalid");
    }
    if (has_acc) {
        kda_require(num_acc.is_cuda() && num_acc.dtype() == torch::kInt32 && num_acc.is_contiguous() && num_acc.numel() >= num_seqs && num_acc.data_ptr() != nullptr, "num_acc invalid");
    }
    if (has_ext_rec) {
        kda_require(cache_updates, "replay_records requires cache_updates");
        kda_require(replay_records.is_cuda() && replay_records.dtype() == torch::kFloat32 && replay_records.dim() == 4
                    && replay_records.stride(3) == 1 && replay_records.size(0) >= 1 && replay_records.size(1) == HV
                    && replay_records.size(2) >= num_slots - 1 && replay_records.size(3) == 3 * KDA_D
                    && replay_records.data_ptr() != nullptr, "replay_records invalid");
        kda_require(replay_record_rows.defined() && replay_record_rows.is_cuda() && replay_record_rows.dtype() == torch::kInt32
                    && replay_record_rows.is_contiguous() && replay_record_rows.numel() >= num_seqs
                    && replay_record_rows.data_ptr() != nullptr, "replay_record_rows invalid");
    }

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
    p.stride_rec_row = has_ext_rec ? replay_records.stride(0) : 0;
    p.stride_rec_head = has_ext_rec ? replay_records.stride(1) : 0;
    p.stride_rec_tok = has_ext_rec ? replay_records.stride(2) : 0;
    p.stride_idx_seq = (int32_t)state_idx.stride(0);
    p.num_slots = (int32_t)num_slots;
    p.num_state_slots = (int32_t)std::min(state.size(0), conv_state.size(0));
    p.num_tokens = (int32_t)proj.size(0);
    p.num_record_rows = has_ext_rec ? (int32_t)replay_records.size(0) : 1;
    p.rec_toks = has_ext_rec ? (int32_t)replay_records.size(2) : 0;
    p.T = (int32_t)T;
    p.HV = (int32_t)HV;
    p.cache_updates = cache_updates ? 1 : 0;
    p.lower_bound = (float)lower_bound;
    p.norm_eps = (float)norm_eps;

    const bool single_tok = (!has_cu && T == 1 && !has_acc && !cache_updates);
    const bool use_tdm = (((uintptr_t)state.data_ptr() & 15) == 0) && ((p.stride_state_slot & 3) == 0);
    const int32_t* cu_ptr = has_cu ? (const int32_t*)cu_seqlens.data_ptr() : nullptr;
    const int32_t* acc_ptr = has_acc ? (const int32_t*)num_acc.data_ptr() : nullptr;
    float* rec_ptr = has_ext_rec ? (float*)replay_records.data_ptr() : nullptr;
    const int32_t* rec_rows_ptr = has_ext_rec ? (const int32_t*)replay_record_rows.data_ptr() : nullptr;
    auto stream = at::hip::getCurrentHIPStream();
    (void)hipGetLastError();

    #define LAUNCH_CORE(ST, TDM, EXT) \
        hipLaunchKernelGGL((kda_mono_core_kernel<ST, TDM, EXT>), dim3((uint32_t)(num_seqs * p.HV)), dim3(1024), 0, stream, \
            (const uint16_t*)proj.data_ptr(), (const uint16_t*)w_fb.data_ptr(), (const float*)a_log.data_ptr(), \
            (const float*)dt_bias.data_ptr(), (const float*)conv_w.data_ptr(), (uint16_t*)conv_state.data_ptr(), \
            (float*)state.data_ptr(), (const int32_t*)state_idx.data_ptr(), cu_ptr, acc_ptr, \
            (const uint16_t*)norm_w.data_ptr(), (uint16_t*)out.data_ptr(), rec_ptr, rec_rows_ptr, p)

    if (single_tok) {
        if (use_tdm) LAUNCH_CORE(true, true, false);
        else LAUNCH_CORE(true, false, false);
    } else if (has_ext_rec) {
        if (use_tdm) LAUNCH_CORE(false, true, true);
        else LAUNCH_CORE(false, false, true);
    } else {
        if (use_tdm) LAUNCH_CORE(false, true, false);
        else LAUNCH_CORE(false, false, false);
    }
    #undef LAUNCH_CORE
    kda_check_launch("core launch");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "kda_mono_core",
        &kda_mono_core,
        "KDA fused f_b + conv + recurrence + gated norm",
        py::arg("proj"), py::arg("w_fb"), py::arg("a_log"), py::arg("dt_bias"),
        py::arg("conv_w"), py::arg("conv_state"), py::arg("state"),
        py::arg("state_idx"), py::arg("cu_seqlens"), py::arg("num_acc"),
        py::arg("norm_w"), py::arg("out"),
        py::arg("num_seqs"), py::arg("T"), py::arg("lower_bound"), py::arg("norm_eps"),
        py::arg("cache_updates"),
        py::arg("replay_records") = torch::Tensor(),
        py::arg("replay_record_rows") = torch::Tensor());
}
