// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// DSpark draft decode kernels for one TP4 rank of Kimi-K3.1 on gfx1250 (wave32).
// Stages hand off at launch boundaries or by a last-arriving-CTA counter; no kernel waits.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

namespace vllm_dspark_mono {

constexpr int NUM_LAYERS = 5;
constexpr int HIDDEN = 7168;
constexpr int INTER = 3584;
constexpr int HEAD_DIM = 64;
constexpr int Q_HEADS = 24;
constexpr int KV_HEADS = 4;
constexpr int QG = Q_HEADS / KV_HEADS;
constexpr int Q_SIZE = Q_HEADS * HEAD_DIM;
constexpr int KV_SIZE = KV_HEADS * HEAD_DIM;
constexpr int QKV_ROWS = Q_SIZE + 2 * KV_SIZE;
constexpr int QKV_HEADS = Q_HEADS + 2 * KV_HEADS;
constexpr int CTX_ROWS = NUM_LAYERS * 2 * KV_SIZE;
constexpr int CTX_HEADS = NUM_LAYERS * 2 * KV_HEADS;
constexpr int MARKOV_RANK = 512;
constexpr int CTAS = 256;
constexpr int THREADS = 256;
constexpr int WAVES = 8;
constexpr int M_TILE = 16;
constexpr int MAX_SPLITS = 32;
constexpr int PACKS_PER_ROW = HIDDEN / 8;

// Dynamic LDS bytes per kernel; every kernel stays under LDS_CAP (largest size known to run 256 CTAs).
constexpr int LDS_CAP = 139264;
constexpr int LDS_RED = 2 * WAVES * 32 * 8 * 4;
constexpr int LDS_NORM = M_TILE * WAVES * 4 + M_TILE * 4;
constexpr int LDS_QKV = M_TILE * (HIDDEN / 2 + 8) * 2 + LDS_RED + LDS_NORM + 16;
constexpr int LDS_CTX = M_TILE * (HIDDEN / 2 + 8) * 2 + LDS_RED + LDS_NORM + 16;
constexpr int LDS_GATE_UP = M_TILE * (HIDDEN / 2 + 8) * 2 + LDS_RED + LDS_NORM;
constexpr int LDS_ROWPAR = M_TILE * (INTER + 8) * 2 + LDS_RED;
constexpr int LDS_FINAL = (HIDDEN + 8) * 2 + LDS_NORM;
constexpr int ATT_HP = HEAD_DIM + 8;
constexpr int ATT_MAXQ = 48;
constexpr int LDS_ATTN = ATT_MAXQ * ATT_HP * 2 + 2 * 32 * ATT_HP * 2 + ATT_MAXQ * 32 * 4 + ATT_MAXQ * 32 * 2 + ATT_MAXQ * 4 * 3 + 16;
constexpr int MK_XS = MARKOV_RANK + 8;
constexpr int LDS_MARKOV = M_TILE * MK_XS * 2 + WAVES * 32 * 8 + 16;

typedef short i16x16 __attribute__((ext_vector_type(16)));
typedef short i16x8 __attribute__((ext_vector_type(8)));
typedef int v4i32 __attribute__((__vector_size__(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef i16x16 i16x16_a16 __attribute__((aligned(16)));
typedef f32x8 f32x8_a16 __attribute__((aligned(16)));

using g_b128_ptr = __attribute__((address_space(1))) v4i32*;
using l_b128_ptr = __attribute__((address_space(3))) v4i32*;

__device__ __forceinline__ uint16_t f2b(float v) {
    __hip_bfloat16 b = __float2bfloat16(v);
    return *reinterpret_cast<uint16_t*>(&b);
}

__device__ __forceinline__ float b2f(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float wave_sum32(float v) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) v += __shfl_xor(v, mask, 32);
    return v;
}

__device__ __forceinline__ float wave_max32(float v) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) v = fmaxf(v, __shfl_xor(v, mask, 32));
    return v;
}

// Counts this CTA into cnt after publishing its stores; true only in the last of n arriving CTAs.
__device__ __forceinline__ bool arrive_last(int32_t* cnt, int n, int32_t* flag_lds) {
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        int32_t seen = __hip_atomic_fetch_add(cnt, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (seen == n - 1) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        *flag_lds = (seen == n - 1) ? 1 : 0;
    }
    __syncthreads();
    return *flag_lds != 0;
}

// Stages RMSNorm(res_in + h_in) rows [m0, m0+mc), columns [k0, k0+KW) into LDS as BF16.
// Global loads are issued 4 packs ahead of their use; the FP32 operation order is unchanged.
template <int KW, bool W_FIRST>
__device__ __forceinline__ void stage_addnorm_x(
    uint16_t* __restrict__ x_lds, float* __restrict__ nrm_lds,
    const uint16_t* __restrict__ res_in, const uint16_t* __restrict__ h_in,
    uint16_t* __restrict__ res_out, const uint16_t* __restrict__ w_norm,
    float eps, int m0, int mc, int k0, int lds_rows, bool reuse_rstd)
{
    constexpr int XS = KW + 8;
    constexpr int KPACKS = KW / 8;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const bool add = (h_in != nullptr);
    // Pass 1: FP32 sum of squares of the unrounded sum; each pack of the BF16 residual has one writer.
    if (!reuse_rstd) {
        for (int r = 0; r < mc; ++r) {
            const int64_t row = int64_t(m0 + r) * HIDDEN;
            v4i32 rv[4], hv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int p = tid + i * THREADS;
                const int pc = (p < PACKS_PER_ROW) ? p : tid;
                rv[i] = *reinterpret_cast<const v4i32*>(res_in + row + pc * 8);
                if (add) hv[i] = *reinterpret_cast<const v4i32*>(h_in + row + pc * 8);
            }
            asm volatile("" ::: "memory");  // keeps the loads above issued before their first use
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int p = tid + i * THREADS;
                if (p < PACKS_PER_ROW) {
                    const uint16_t* r16 = reinterpret_cast<const uint16_t*>(&rv[i]);
                    const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&hv[i]);
                    float xf[8];
                    uint16_t o16[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        xf[j] = add ? (b2f(h16[j]) + b2f(r16[j])) : b2f(r16[j]);
                        o16[j] = f2b(xf[j]);
                    }
                    if (add && res_out != nullptr && ((m0 + r) * PACKS_PER_ROW + p) % CTAS == bid) {
                        *reinterpret_cast<v4i32*>(res_out + row + p * 8) = *reinterpret_cast<const v4i32*>(o16);
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) ss += xf[j] * xf[j];
                }
            }
            ss = wave_sum32(ss);
            if ((tid & 31) == 0) nrm_lds[r * WAVES + (tid >> 5)] = ss;
        }
        __syncthreads();
        if (tid < mc) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WAVES; ++w) tot += nrm_lds[tid * WAVES + w];
            nrm_lds[M_TILE * WAVES + tid] = rsqrtf(tot / float(HIDDEN) + eps);
        }
        __syncthreads();
    }
    // Pass 2: one BF16 rounding; W_FIRST = aiter add_rmsnorm_quant order, else vLLM rms_norm order.
    for (int idx0 = tid; idx0 < lds_rows * KPACKS; idx0 += 4 * THREADS) {
        v4i32 rv[4], hv[4], wv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = idx0 + i * THREADS;
            const int r = idx / KPACKS;
            const int c = k0 + (idx % KPACKS) * 8;
            const int64_t row = int64_t(m0 + ((r < mc) ? r : 0)) * HIDDEN;
            rv[i] = *reinterpret_cast<const v4i32*>(res_in + row + c);
            if (add) hv[i] = *reinterpret_cast<const v4i32*>(h_in + row + c);
            wv[i] = *reinterpret_cast<const v4i32*>(w_norm + c);
        }
        asm volatile("" ::: "memory");  // keeps the loads above issued before their first use
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = idx0 + i * THREADS;
            if (idx < lds_rows * KPACKS) {
                const int r = idx / KPACKS;
                const int c = (idx % KPACKS) * 8;
                uint16_t o16[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (r < mc) {
                    const uint16_t* r16 = reinterpret_cast<const uint16_t*>(&rv[i]);
                    const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&hv[i]);
                    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv[i]);
                    const float rs = nrm_lds[M_TILE * WAVES + r];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float xf = add ? (b2f(h16[j]) + b2f(r16[j])) : b2f(r16[j]);
                        o16[j] = W_FIRST ? f2b((xf * b2f(w16[j])) * rs) : f2b((xf * rs) * b2f(w16[j]));
                    }
                }
                *reinterpret_cast<v4i32*>(x_lds + r * XS + c) = *reinterpret_cast<const v4i32*>(o16);
            }
        }
    }
    __syncthreads();
}

// Stages plain BF16 rows [m0, m0+mc) of x[S, kw] into LDS with async DMA; pad rows are zero.
__device__ __forceinline__ void stage_plain_x(
    uint16_t* __restrict__ x_lds, const uint16_t* __restrict__ x, int kw, int m0, int mc)
{
    const int xs = kw + 8;
    const int kpacks = kw / 8;
    for (int idx = threadIdx.x; idx < M_TILE * kpacks; idx += THREADS) {
        const int r = idx / kpacks;
        const int c = (idx % kpacks) * 8;
        if (r < mc) {
            __builtin_amdgcn_global_load_async_to_lds_b128(
                (g_b128_ptr)const_cast<uint16_t*>(x + int64_t(m0 + r) * kw + c),
                (l_b128_ptr)(x_lds + r * xs + c), 0, 0);
        } else {
            v4i32 z4 = {0, 0, 0, 0};
            *reinterpret_cast<v4i32*>(x_lds + r * xs + c) = z4;
        }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    __syncthreads();
}

// WMMA GEMM of up to two 16-row weight tiles against the staged 16 tokens; K is split over the 8 waves.
__device__ __forceinline__ void gemm_2tile_ksplit(
    f32x8& out0, f32x8& out1,
    const uint16_t* __restrict__ w, int64_t ldw, int row0, int row1, bool two,
    int k0, int ksteps_per_wave,
    const uint16_t* __restrict__ x_lds, int xs, float* __restrict__ red_lds)
{
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int kb = wave * ksteps_per_wave * 32 + (lane >> 4) * 16;
    const uint16_t* xp = x_lds + (lane & 15) * xs + kb;
    const uint16_t* w0 = w + int64_t(row0 + (lane & 15)) * ldw + k0 + kb;
    const uint16_t* w1 = w + int64_t(row1 + (lane & 15)) * ldw + k0 + kb;
    f32x8 a0 = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 a1 = {0, 0, 0, 0, 0, 0, 0, 0};
    // Weight loads for 7 k-steps are in flight before the first WMMA of the batch consumes them.
    for (int s0 = 0; s0 < ksteps_per_wave; s0 += 7) {
        v4i32 f0[7][2], f1[7][2];
        #pragma unroll
        for (int i = 0; i < 7; ++i) {
            const int sc = ((s0 + i < ksteps_per_wave) ? (s0 + i) : (ksteps_per_wave - 1)) * 32;
            f0[i][0] = __builtin_nontemporal_load(reinterpret_cast<const v4i32*>(w0 + sc));
            f0[i][1] = __builtin_nontemporal_load(reinterpret_cast<const v4i32*>(w0 + sc + 8));
            if (two) {
                f1[i][0] = __builtin_nontemporal_load(reinterpret_cast<const v4i32*>(w1 + sc));
                f1[i][1] = __builtin_nontemporal_load(reinterpret_cast<const v4i32*>(w1 + sc + 8));
            }
        }
        asm volatile("" ::: "memory");  // keeps the loads above issued before their first use
        #pragma unroll
        for (int i = 0; i < 7; ++i) {
            if (s0 + i < ksteps_per_wave) {
                i16x16 xf = *reinterpret_cast<const i16x16_a16*>(xp + (s0 + i) * 32);
                i16x16 wf;
                *reinterpret_cast<v4i32*>(&wf) = f0[i][0];
                *(reinterpret_cast<v4i32*>(&wf) + 1) = f0[i][1];
                a0 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf, false, xf, 0, a0, false, false);
                if (two) {
                    *reinterpret_cast<v4i32*>(&wf) = f1[i][0];
                    *(reinterpret_cast<v4i32*>(&wf) + 1) = f1[i][1];
                    a1 = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf, false, xf, 0, a1, false, false);
                }
            }
        }
    }
    *reinterpret_cast<f32x8_a16*>(red_lds + (wave * 32 + lane) * 8) = a0;
    if (two) *reinterpret_cast<f32x8_a16*>(red_lds + ((WAVES + wave) * 32 + lane) * 8) = a1;
    __syncthreads();
    // Wave 0 sums the 8 K-slices in slice order; lane holds rows (lane>>4)*8+e of token lane&15.
    out0 = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    out1 = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    if (wave == 0) {
        #pragma unroll
        for (int q = 0; q < WAVES; ++q) {
            out0 += *reinterpret_cast<const f32x8_a16*>(red_lds + (q * 32 + lane) * 8);
            if (two) out1 += *reinterpret_cast<const f32x8_a16*>(red_lds + ((WAVES + q) * 32 + lane) * 8);
        }
    }
}

// o_proj / down_proj: h[S, N] = bf16(x[S, K] @ w[N, K]^T); every CTA owns whole output columns.
__global__ __launch_bounds__(THREADS, 1)
void dspark_rowpar_gemm_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, uint16_t* __restrict__ h_out,
    int32_t S, int32_t K, int32_t N)
{
    extern __shared__ uint8_t smem[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int xs = K + 8;
    uint16_t* x_lds = reinterpret_cast<uint16_t*>(smem);
    float* red_lds = reinterpret_cast<float*>(smem + M_TILE * xs * 2);
    const int n_tiles = N / 16;
    const bool two = (bid + CTAS) < n_tiles;
    if (bid >= n_tiles) return;
    for (int m0 = 0; m0 < S; m0 += M_TILE) {
        const int mc = (S - m0 < M_TILE) ? (S - m0) : M_TILE;
        stage_plain_x(x_lds, x, K, m0, mc);
        f32x8 s0, s1;
        gemm_2tile_ksplit(s0, s1, w, K, bid * 16, (bid + CTAS) * 16, two, 0, K / (32 * WAVES), x_lds, xs, red_lds);
        const int m = m0 + (tid & 15);
        if (tid < 32 && m < S) {
            uint16_t o16[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) o16[e] = f2b(s0[e]);
            *reinterpret_cast<v4i32*>(h_out + int64_t(m) * N + bid * 16 + (tid >> 4) * 8) = *reinterpret_cast<const v4i32*>(o16);
            if (two) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) o16[e] = f2b(s1[e]);
                *reinterpret_cast<v4i32*>(h_out + int64_t(m) * N + (bid + CTAS) * 16 + (tid >> 4) * 8) = *reinterpret_cast<const v4i32*>(o16);
            }
        }
        __syncthreads();
    }
}

// MLP front: residual add + post-attention RMSNorm + gate_up GEMM + silu(gate) * up, all inside each CTA.
__global__ __launch_bounds__(THREADS, 1)
void dspark_gate_up_kernel(
    const uint16_t* __restrict__ res_in, const uint16_t* __restrict__ h_in, uint16_t* __restrict__ res_out,
    const uint16_t* __restrict__ w_norm, const uint16_t* __restrict__ w_gate_up,
    uint16_t* __restrict__ act_out, int32_t S, float eps)
{
    extern __shared__ uint8_t smem[];
    constexpr int KW = HIDDEN / 2;
    constexpr int XS = KW + 8;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    uint16_t* x_lds = reinterpret_cast<uint16_t*>(smem);
    float* red_lds = reinterpret_cast<float*>(smem + M_TILE * XS * 2);
    float* nrm_lds = red_lds + LDS_RED / 4;
    for (int m0 = 0; m0 < S; m0 += M_TILE) {
        const int mc = (S - m0 < M_TILE) ? (S - m0) : M_TILE;
        // K is staged and multiplied one half at a time to keep LDS small; halves add in order.
        f32x8 g = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 u = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int kh = 0; kh < 2; ++kh) {
            stage_addnorm_x<KW, true>(x_lds, nrm_lds, res_in, h_in, res_out, w_norm, eps, m0, mc, kh * KW, M_TILE, kh != 0);
            if (bid < INTER / 16) {
                f32x8 gh, uh;
                gemm_2tile_ksplit(gh, uh, w_gate_up, HIDDEN, bid * 16, INTER + bid * 16, true, kh * KW, KW / (32 * WAVES), x_lds, XS, red_lds);
                g += gh;
                u += uh;
                __syncthreads();
            }
        }
        if (bid < INTER / 16) {
            const int m = m0 + (tid & 15);
            if (tid < 32 && m < S) {
                uint16_t o16[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    // vLLM silu_and_mul: silu rounds to BF16 before the multiply by up.
                    const float gf = b2f(f2b(g[e]));
                    const float sf = b2f(f2b(gf / (1.0f + expf(-gf))));
                    o16[e] = f2b(sf * b2f(f2b(u[e])));
                }
                *reinterpret_cast<v4i32*>(act_out + int64_t(m) * INTER + bid * 16 + (tid >> 4) * 8) = *reinterpret_cast<const v4i32*>(o16);
            }
            __syncthreads();
        }
    }
}

// Final residual add + RMSNorm; CTA r owns token row r.
__global__ __launch_bounds__(THREADS, 1)
void dspark_final_norm_kernel(
    const uint16_t* __restrict__ res_in, const uint16_t* __restrict__ h_in,
    const uint16_t* __restrict__ w_norm, uint16_t* __restrict__ out, int32_t S, float eps)
{
    extern __shared__ uint8_t smem[];
    constexpr int XS = HIDDEN + 8;
    const int tid = threadIdx.x;
    uint16_t* x_lds = reinterpret_cast<uint16_t*>(smem);
    float* nrm_lds = reinterpret_cast<float*>(smem + XS * 2);
    for (int r = blockIdx.x; r < S; r += CTAS) {
        stage_addnorm_x<HIDDEN, true>(x_lds, nrm_lds, res_in, h_in, nullptr, w_norm, eps, r, 1, 0, 1, false);
        for (int p = tid; p < PACKS_PER_ROW; p += THREADS) {
            *reinterpret_cast<v4i32*>(out + int64_t(r) * HIDDEN + p * 8) = *reinterpret_cast<const v4i32*>(x_lds + p * 8);
        }
        __syncthreads();
    }
}


struct KvCacheView {
    uint16_t* kc;
    uint16_t* vc;
    const int64_t* slot_map;
    int64_t s_blk;
    int64_t s_slot;
    int64_t s_head;
    int32_t block_size;
    int32_t _pad;
};

struct QkvArgs {
    const uint16_t* res_in;
    const uint16_t* h_in;
    uint16_t* res_out;
    const uint16_t* w_norm;
    const uint16_t* w_qkv;
    const uint16_t* w_q_norm;
    const uint16_t* w_k_norm;
    const uint16_t* cos_sin;
    const int64_t* positions;
    float* part;
    uint16_t* q_out;
    int32_t* cnt;
    KvCacheView kv;
    int32_t S;
    float eps;
};

struct CtxArgs {
    const uint16_t* x;
    const uint16_t* w_norm;
    const uint16_t* w_kv;
    const uint16_t* w_k_norms;
    const uint16_t* cos_sin;
    const int64_t* positions;
    float* part;
    int32_t* cnt;
    KvCacheView kv[NUM_LAYERS];
    int32_t M;
    float eps;
};

struct AttnArgs {
    const uint16_t* q;
    const uint16_t* kc;
    const uint16_t* vc;
    const int32_t* block_table;
    const int32_t* query_start_loc;
    const int32_t* seq_lens;
    float* seg_o;
    float* seg_m;
    float* seg_l;
    uint16_t* attn_out;
    int32_t* cnt;
    int64_t s_blk;
    int64_t s_slot;
    int64_t s_head;
    int32_t block_size;
    int32_t bt_stride;
    int32_t num_seqs;
    int32_t n_seg;
    int32_t S;
    int32_t window;
    float scale;
    int32_t _pad;
};

struct MarkovArgs {
    const uint16_t* w1;
    const uint16_t* w2;
    const uint16_t* base_logits;
    const int32_t* input_ids;
    const int64_t* anchor_idx;
    int64_t* draft_tokens;
    const int64_t* idx_map;
    const int64_t* sample_pos;
    const float* temperature;
    const int64_t* seeds;
    uint16_t* cache;
    unsigned long long* g_best;
    int32_t* cnt;
    int64_t tokens_stride;
    int64_t cache_s0;
    int64_t cache_s1;
    int32_t num_reqs;
    int32_t n_spec;
    int32_t step;
    int32_t vocab;
};

// Last CTA of a head: sums the K-slices in slice order, rounds to BF16, then q/k RMSNorm + NeoX RoPE + writes.
__device__ __forceinline__ void finalize_head(
    const float* __restrict__ p0, const float* __restrict__ p1, int ncols, int col0, int rows, int kind,
    const uint16_t* __restrict__ w_head_norm, const uint16_t* __restrict__ cos_sin,
    const int64_t* __restrict__ positions, float eps, uint16_t* __restrict__ q_dst,
    const KvCacheView& kv, int kvh)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int m = wave; m < rows; m += WAVES) {
        const int64_t off = int64_t(m) * ncols + col0 + lane;
        float vlo = p0[off];
        float vhi = p0[off + 32];
        if (p1 != nullptr) {
            vlo += p1[off];
            vhi += p1[off + 32];
        }
        vlo = b2f(f2b(vlo));
        vhi = b2f(f2b(vhi));
        uint16_t olo = f2b(vlo);
        uint16_t ohi = f2b(vhi);
        if (kind != 2) {
            const float ss = wave_sum32(vlo * vlo + vhi * vhi);
            const float rs = rsqrtf(ss / float(HEAD_DIM) + eps);
            const float nlo = b2f(f2b((vlo * rs) * b2f(w_head_norm[lane])));
            const float nhi = b2f(f2b((vhi * rs) * b2f(w_head_norm[lane + 32])));
            const int64_t pos = positions[m];
            const float cv = b2f(cos_sin[pos * HEAD_DIM + lane]);
            const float sv = b2f(cos_sin[pos * HEAD_DIM + 32 + lane]);
            olo = f2b(nlo * cv - nhi * sv);
            ohi = f2b(nhi * cv + nlo * sv);
        }
        if (kind == 0) {
            q_dst[int64_t(m) * Q_SIZE + col0 + lane] = olo;
            q_dst[int64_t(m) * Q_SIZE + col0 + lane + 32] = ohi;
        } else {
            const int64_t slot = kv.slot_map[m];
            if (slot >= 0) {
                const uint32_t blk = uint32_t(slot) / uint32_t(kv.block_size);
                const uint32_t so = uint32_t(slot) % uint32_t(kv.block_size);
                uint16_t* dst = ((kind == 1) ? kv.kc : kv.vc) + int64_t(blk) * kv.s_blk + int64_t(so) * kv.s_slot + int64_t(kvh) * kv.s_head;
                dst[lane] = olo;
                dst[lane + 32] = ohi;
            }
        }
    }
}

// Attention front: residual add + input RMSNorm + qkv GEMM (tile x K-half per CTA), head finalize by the last CTA.
__global__ __launch_bounds__(THREADS, 1)
void dspark_qkv_kernel(QkvArgs a)
{
    extern __shared__ uint8_t smem[];
    constexpr int KW = HIDDEN / 2;
    constexpr int XS = KW + 8;
    const int tid = threadIdx.x;
    const int tile = blockIdx.x >> 1;
    const int kh = blockIdx.x & 1;
    uint16_t* x_lds = reinterpret_cast<uint16_t*>(smem);
    float* red_lds = reinterpret_cast<float*>(smem + M_TILE * XS * 2);
    float* nrm_lds = red_lds + LDS_RED / 4;
    int32_t* flag_lds = reinterpret_cast<int32_t*>(nrm_lds + LDS_NORM / 4);
    for (int m0 = 0; m0 < a.S; m0 += M_TILE) {
        const int mc = (a.S - m0 < M_TILE) ? (a.S - m0) : M_TILE;
        stage_addnorm_x<KW, true>(x_lds, nrm_lds, a.res_in, a.h_in, a.res_out, a.w_norm, a.eps, m0, mc, kh * KW, M_TILE, false);
        f32x8 s0, s1;
        gemm_2tile_ksplit(s0, s1, a.w_qkv, HIDDEN, tile * 16, 0, false, kh * KW, KW / (32 * WAVES), x_lds, XS, red_lds);
        const int m = m0 + (tid & 15);
        if (tid < 32 && m < a.S) {
            *reinterpret_cast<f32x8_a16*>(a.part + (int64_t(kh) * a.S + m) * QKV_ROWS + tile * 16 + (tid >> 4) * 8) = s0;
        }
        __syncthreads();
    }
    const int hd = tile >> 2;
    if (arrive_last(a.cnt + hd, 8, flag_lds)) {
        const int kind = (hd < Q_HEADS) ? 0 : ((hd < Q_HEADS + KV_HEADS) ? 1 : 2);
        const int kvh = (hd - Q_HEADS) & (KV_HEADS - 1);
        finalize_head(a.part, a.part + int64_t(a.S) * QKV_ROWS, QKV_ROWS, hd * HEAD_DIM, a.S, kind,
                      (kind == 0) ? a.w_q_norm : a.w_k_norm, a.cos_sin, a.positions, a.eps, a.q_out, a.kv, kvh);
    }
}

// Context K/V: hidden RMSNorm + fused 5-layer KV GEMM (one 16-row tile per CTA), head finalize by the last CTA.
__global__ __launch_bounds__(THREADS, 1)
void dspark_ctx_kv_kernel(CtxArgs a)
{
    extern __shared__ uint8_t smem[];
    constexpr int KW = HIDDEN / 2;
    constexpr int XS = KW + 8;
    const int tid = threadIdx.x;
    const int tile = blockIdx.x;
    if (tile >= CTX_ROWS / 16) return;
    uint16_t* x_lds = reinterpret_cast<uint16_t*>(smem);
    float* red_lds = reinterpret_cast<float*>(smem + M_TILE * XS * 2);
    float* nrm_lds = red_lds + LDS_RED / 4;
    int32_t* flag_lds = reinterpret_cast<int32_t*>(nrm_lds + LDS_NORM / 4);
    for (int m0 = 0; m0 < a.M; m0 += M_TILE) {
        const int mc = (a.M - m0 < M_TILE) ? (a.M - m0) : M_TILE;
        f32x8 s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int kh = 0; kh < 2; ++kh) {
            f32x8 sh, s1;
            stage_addnorm_x<KW, false>(x_lds, nrm_lds, a.x, nullptr, nullptr, a.w_norm, a.eps, m0, mc, kh * KW, M_TILE, kh != 0);
            gemm_2tile_ksplit(sh, s1, a.w_kv, HIDDEN, tile * 16, 0, false, kh * KW, KW / (32 * WAVES), x_lds, XS, red_lds);
            s0 += sh;
            __syncthreads();
        }
        const int m = m0 + (tid & 15);
        if (tid < 32 && m < a.M) {
            *reinterpret_cast<f32x8_a16*>(a.part + int64_t(m) * CTX_ROWS + tile * 16 + (tid >> 4) * 8) = s0;
        }
        __syncthreads();
    }
    const int hd = tile >> 2;
    if (arrive_last(a.cnt + hd, 4, flag_lds)) {
        const int layer = hd >> 3;
        const int kind = ((hd & 7) < KV_HEADS) ? 1 : 2;
        finalize_head(a.part, nullptr, CTX_ROWS, hd * HEAD_DIM, a.M, kind,
                      a.w_k_norms + layer * HEAD_DIM, a.cos_sin, a.positions, a.eps, nullptr, a.kv[layer], hd & (KV_HEADS - 1));
    }
}


// Causal sliding-window GQA attention over the paged BF16 KV cache; one (sequence, KV head, segment) per CTA.
__global__ __launch_bounds__(THREADS, 1)
void dspark_attn_kernel(AttnArgs a)
{
    extern __shared__ uint8_t smem[];
    constexpr int HP = ATT_HP;
    constexpr int MAXQ = ATT_MAXQ;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    uint16_t* q_lds = reinterpret_cast<uint16_t*>(smem);
    uint16_t* k_lds = q_lds + MAXQ * HP;
    uint16_t* v_lds = k_lds + 32 * HP;
    float* s_lds = reinterpret_cast<float*>(v_lds + 32 * HP);
    uint16_t* p_lds = reinterpret_cast<uint16_t*>(s_lds + MAXQ * 32);
    float* al_lds = reinterpret_cast<float*>(p_lds + MAXQ * 32);
    float* ml_lds = al_lds + MAXQ;
    int32_t* flag_lds = reinterpret_cast<int32_t*>(ml_lds + 2 * MAXQ);

    // Rows past the active query tokens are padding: give o_proj zeros.
    const int active = a.query_start_loc[a.num_seqs];
    for (int idx = bid * THREADS + tid; idx < (a.S - active) * (Q_SIZE / 8); idx += CTAS * THREADS) {
        v4i32 z4 = {0, 0, 0, 0};
        *reinterpret_cast<v4i32*>(a.attn_out + int64_t(active) * Q_SIZE + idx * 8) = z4;
    }

    const int total = a.num_seqs * KV_HEADS * a.n_seg;
    for (int task = bid; task < total; task += CTAS) {
        const int grp = task / a.n_seg;
        const int sp = task % a.n_seg;
        const int seq = grp / KV_HEADS;
        const int kvh = grp % KV_HEADS;
        const int q_start = a.query_start_loc[seq];
        int q_len = a.query_start_loc[seq + 1] - q_start;
        q_len = (q_len < 0) ? 0 : ((q_len > MAXQ / QG) ? MAXQ / QG : q_len);
        const int seq_len = a.seq_lens[seq];
        const int nq_rows = q_len * QG;
        const int ctx_len = (seq_len > q_len) ? (seq_len - q_len) : 0;

        // Packed query rows: row = query_pos * 6 + head-in-group (the aiter swa_split order).
        for (int idx = tid; idx < MAXQ * (HEAD_DIM / 8); idx += THREADS) {
            const int qr = idx / (HEAD_DIM / 8);
            const int qc = (idx % (HEAD_DIM / 8)) * 8;
            v4i32 qv = {0, 0, 0, 0};
            if (qr < nq_rows) {
                qv = *reinterpret_cast<const v4i32*>(a.q + (int64_t(q_start + qr / QG) * Q_HEADS + kvh * QG + qr % QG) * HEAD_DIM + qc);
            }
            *reinterpret_cast<v4i32*>(q_lds + qr * HP + qc) = qv;
        }

        // Key tiles of 32 aligned to absolute position; segments split the window as swa_split does.
        int tile_start = ctx_len - a.window + 1;
        tile_start = ((tile_start > 0) ? tile_start : 0) / 32;
        const int tile_end = (seq_len + 31) / 32;
        const int tps = (tile_end - tile_start + a.n_seg - 1) / a.n_seg;
        const int loop_lo = tile_start + sp * tps;
        const int loop_hi = (loop_lo + tps < tile_end) ? (loop_lo + tps) : tile_end;

        const int sm_qr = tid >> 2;
        const int sm_g4 = tid & 3;
        float row_m = -INFINITY;
        float row_l = 1.0f;
        f32x8 pv0 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 pv1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const int hh = lane >> 4;
        __syncthreads();

        const int32_t* bt_row = a.block_table + int64_t(seq) * a.bt_stride;
        for (int tj = loop_lo; tj < loop_hi; ++tj) {
            {
                const int kt = tid >> 3;
                const int kd = (tid & 7) * 8;
                const int seq_off = tj * 32 + kt;
                const int load_off = (seq_off < seq_len) ? seq_off : (seq_len - 1);
                const int64_t kvoff = int64_t(bt_row[uint32_t(load_off) / uint32_t(a.block_size)]) * a.s_blk
                                    + int64_t(uint32_t(load_off) % uint32_t(a.block_size)) * a.s_slot + int64_t(kvh) * a.s_head + kd;
                __builtin_amdgcn_global_load_async_to_lds_b128(
                    (g_b128_ptr)const_cast<uint16_t*>(a.kc + kvoff), (l_b128_ptr)(k_lds + kt * HP + kd), 0, 0);
                if (ctx_len - seq_off < a.window) {
                    __builtin_amdgcn_global_load_async_to_lds_b128(
                        (g_b128_ptr)const_cast<uint16_t*>(a.vc + kvoff), (l_b128_ptr)(v_lds + kt * HP + kd), 0, 0);
                } else {
                    v4i32 z4 = {0, 0, 0, 0};
                    *reinterpret_cast<v4i32*>(v_lds + kt * HP + kd) = z4;
                }
                __builtin_amdgcn_s_wait_asynccnt(0);
            }
            __syncthreads();

            // S = scale * Q K^T: 3 query tiles x 2 key tiles on waves 0..5.
            if (wave < 6) {
                const int qm = wave >> 1;
                const int kn = wave & 1;
                f32x8 sacc = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int d0 = ks * 32 + hh * 16;
                    i16x16 qf = *reinterpret_cast<const i16x16_a16*>(q_lds + (qm * 16 + (lane & 15)) * HP + d0);
                    i16x16 kf = *reinterpret_cast<const i16x16_a16*>(k_lds + (kn * 16 + (lane & 15)) * HP + d0);
                    sacc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, qf, false, kf, 0, sacc, false, false);
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s_lds[(qm * 16 + hh * 8 + e) * 32 + kn * 16 + (lane & 15)] = sacc[e] * a.scale;
                }
            }
            __syncthreads();

            // Online softmax per query row (4 threads x 8 keys); P goes to BF16 for the PV product, L sums FP32 P.
            if (tid < MAXQ * 4) {
                const int q_abs = ctx_len + sm_qr / QG;
                const bool row_ok = (sm_qr < nq_rows);
                float sc[8];
                float m_loc = -INFINITY;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int k_pos = tj * 32 + sm_g4 * 8 + e;
                    const bool ok = row_ok && (k_pos <= q_abs) && ((q_abs - k_pos) < a.window);
                    sc[e] = ok ? s_lds[sm_qr * 32 + sm_g4 * 8 + e] : -INFINITY;
                    m_loc = fmaxf(m_loc, sc[e]);
                }
                m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 1, 32));
                m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 2, 32));
                const float m_new = fmaxf(row_m, m_loc);
                const float m_safe = (m_new > -INFINITY) ? m_new : 0.0f;
                const float alpha = expf(row_m - m_safe);
                uint16_t pb[8];
                float p_sum = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float pe = expf(sc[e] - m_safe);
                    p_sum += pe;
                    pb[e] = f2b(pe);
                }
                p_sum += __shfl_xor(p_sum, 1, 32);
                p_sum += __shfl_xor(p_sum, 2, 32);
                row_l = row_l * alpha + p_sum;
                row_m = m_new;
                *reinterpret_cast<v4i32*>(p_lds + sm_qr * 32 + sm_g4 * 8) = *reinterpret_cast<const v4i32*>(pb);
                if (sm_g4 == 0) al_lds[sm_qr] = alpha;
            }
            __syncthreads();

            // acc = acc * alpha + P V: 3 query tiles x 4 dim tiles; wave w owns tiles w and w + 8.
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                if (half == 1 && wave >= 4) break;
                const int tile_id = wave + half * 8;
                const int qm = tile_id >> 2;
                const int dn = tile_id & 3;
                f32x8 acc = half ? pv1 : pv0;
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] *= al_lds[qm * 16 + hh * 8 + e];
                i16x16 pf = *reinterpret_cast<const i16x16_a16*>(p_lds + (qm * 16 + (lane & 15)) * 32 + hh * 16);
                i16x8 v0, v1;
                const uint32_t va = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(
                    (__attribute__((address_space(3))) const void*)(v_lds + (16 * hh + (lane & 7)) * HP + dn * 16 + 8 * ((lane >> 3) & 1))));
                asm volatile("ds_load_tr16_b128 %0, %1\n\ts_wait_dscnt 0x0" : "=v"(v0) : "v"(va) : "memory");
                asm volatile("ds_load_tr16_b128 %0, %1\n\ts_wait_dscnt 0x0" : "=v"(v1) : "v"(va + 8 * HP * 2) : "memory");
                i16x16 vf;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    vf[e] = v0[e];
                    vf[e + 8] = v1[e];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, pf, false, vf, 0, acc, false, false);
                if (half) pv1 = acc; else pv0 = acc;
            }
            __syncthreads();
        }

        if (tid < MAXQ * 4 && sm_g4 == 0) {
            ml_lds[sm_qr] = row_m;
            ml_lds[MAXQ + sm_qr] = row_l;
        }
        __syncthreads();

        // Segment partials: unnormalized FP32 acc plus (max, expsum) per (token, q head).
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half == 1 && wave >= 4) break;
            const int tile_id = wave + half * 8;
            const int qm = tile_id >> 2;
            const int d_col = (tile_id & 3) * 16 + (lane & 15);
            const f32x8 acc = half ? pv1 : pv0;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int qr = qm * 16 + hh * 8 + e;
                if (qr < nq_rows) {
                    const int64_t soff = (int64_t(q_start + qr / QG) * Q_HEADS + kvh * QG + qr % QG) * a.n_seg + sp;
                    a.seg_o[soff * HEAD_DIM + d_col] = acc[e];
                    if (d_col == 0) {
                        a.seg_m[soff] = ml_lds[qr];
                        a.seg_l[soff] = ml_lds[MAXQ + qr];
                    }
                }
            }
        }

        // The last segment CTA of this (sequence, KV head) merges the segments in segment order.
        if (arrive_last(a.cnt + grp, a.n_seg, flag_lds)) {
            for (int item = wave; item < nq_rows; item += WAVES) {
                const int64_t th = int64_t(q_start + item / QG) * Q_HEADS + kvh * QG + item % QG;
                float sm = (lane < a.n_seg) ? a.seg_m[th * a.n_seg + lane] : -INFINITY;
                const float sl = (lane < a.n_seg) ? a.seg_l[th * a.n_seg + lane] : 0.0f;
                const bool valid = (sl > 0.0f) && (sm > -INFINITY);
                sm = valid ? sm : -INFINITY;
                const float m_all = wave_max32(sm);
                const float w_seg = valid ? expf(sm - m_all) : 0.0f;
                const float l_all = wave_sum32(sl * w_seg);
                float out_lo = 0.0f;
                float out_hi = 0.0f;
                for (int s = 0; s < a.n_seg; ++s) {
                    const float ws = __shfl(w_seg, s, 32);
                    const float* so = a.seg_o + (th * a.n_seg + s) * HEAD_DIM;
                    out_lo += so[lane] * ws;
                    out_hi += so[lane + 32] * ws;
                }
                uint16_t* dst = a.attn_out + th * HEAD_DIM;
                dst[lane] = f2b((l_all == 0.0f) ? 0.0f : (out_lo / l_all));
                dst[lane + 32] = f2b((l_all == 0.0f) ? 0.0f : (out_hi / l_all));
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = (key << 15) | (key >> 17);
    key *= 0x1B873593u;
    h ^= key;
    h = (h << 13) | (h >> 19);
    return h * 5u + 0xE6546B64u;
}

// vLLM gumbel.py fp32 path: murmur3 uniform keyed by (seed, pos, token) -> -log(-log1p_neg_stable(u)).
__device__ __forceinline__ float gumbel_noise32(int64_t seed, int64_t pos, uint32_t token) {
    #pragma clang fp contract(off)
    uint32_t h = murmur3_mix(0u, static_cast<uint32_t>(uint64_t(seed) & 0xFFFFFFFFULL));
    h = murmur3_mix(h, static_cast<uint32_t>(uint64_t(seed) >> 32));
    h = murmur3_mix(h, static_cast<uint32_t>(uint64_t(pos) & 0xFFFFFFFFULL));
    h = murmur3_mix(h, token);
    h ^= 16u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    const float u = float(int32_t(h >> 16)) * 1.52587890625e-05f + (float(int32_t(h & 0xFFFFu)) + 0.5f) * 2.3283064365386963e-10f;
    float p = 1.0f / 8.0f;
    p = 1.0f / 7.0f + u * p;
    p = 1.0f / 6.0f + u * p;
    p = 1.0f / 5.0f + u * p;
    p = 1.0f / 4.0f + u * p;
    p = 1.0f / 3.0f + u * p;
    p = 1.0f / 2.0f + u * p;
    p = 1.0f + u * p;
    const float l1p = (u < 0.25f) ? (-u * p) : logf(fmaxf(1.0f - u, 5.960464477539063e-08f));
    return -logf(-l1p);
}

// One sequential Markov step: embed(prev) -> bias GEMM (K ascending) -> bf16(base + bias) -> cache -> sample.
__global__ __launch_bounds__(THREADS, 1)
void dspark_markov_step_kernel(MarkovArgs a)
{
    extern __shared__ uint8_t smem[];
    constexpr int XS = MK_XS;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    uint16_t* e_lds = reinterpret_cast<uint16_t*>(smem);
    unsigned long long* best_lds = reinterpret_cast<unsigned long long*>(smem + M_TILE * XS * 2);
    int32_t* flag_lds = reinterpret_cast<int32_t*>(best_lds + WAVES * 32);

    // Markov embedding rows of the previous token of every request; pad rows are zero.
    for (int idx = tid; idx < M_TILE * (MARKOV_RANK / 8); idx += THREADS) {
        const int rq = idx / (MARKOV_RANK / 8);
        const int c = (idx % (MARKOV_RANK / 8)) * 8;
        v4i32 v = {0, 0, 0, 0};
        if (rq < a.num_reqs) {
            int64_t tok = (a.step == 0) ? int64_t(a.input_ids[a.anchor_idx[rq]]) : a.draft_tokens[rq * a.tokens_stride + a.step - 1];
            tok = (tok < 0) ? 0 : ((tok >= a.vocab) ? (a.vocab - 1) : tok);
            v = *reinterpret_cast<const v4i32*>(a.w1 + tok * MARKOV_RANK + c);
        }
        *reinterpret_cast<v4i32*>(e_lds + rq * XS + c) = v;
    }
    __syncthreads();

    // Per-lane request state: lane & 15 is the request row of every WMMA output column.
    const int rq = lane & 15;
    const bool rq_ok = (rq < a.num_reqs);
    int64_t req_state = -1;
    int64_t pos = 0;
    if (rq_ok) {
        req_state = a.idx_map[rq * a.n_spec + a.step];
        pos = a.sample_pos[rq * a.n_spec + a.step] - 1 + (1LL << 30);
    }
    const float temp = (req_state >= 0) ? a.temperature[req_state] : 0.0f;
    int64_t seed = (req_state >= 0) ? a.seeds[req_state] : 0;
    if (a.cache != nullptr) seed ^= (int64_t(a.step) << 32);
    const uint16_t* base_row = a.base_logits + (int64_t(rq) * a.n_spec + a.step) * a.vocab;
    uint16_t* cache_row = (a.cache != nullptr && req_state >= 0) ? (a.cache + req_state * a.cache_s0 + int64_t(a.step) * a.cache_s1) : nullptr;

    const int n_tiles = a.vocab / 16;
    const int tiles_per_cta = (n_tiles + CTAS - 1) / CTAS;
    const uint16_t* xp = e_lds + rq * XS + (lane >> 4) * 16;
    unsigned long long best = 0ULL;
    for (int ti = wave; ti < tiles_per_cta; ti += WAVES) {
        const int tile = bid * tiles_per_cta + ti;
        if (tile >= n_tiles) break;
        const uint16_t* wp = a.w2 + int64_t(tile * 16 + rq) * MARKOV_RANK + (lane >> 4) * 16;
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        // All 16 k-step loads of the tile are in flight before the WMMAs (K still ascending).
        v4i32 wfr[MARKOV_RANK / 32][2];
        #pragma unroll
        for (int s = 0; s < MARKOV_RANK / 32; ++s) {
            wfr[s][0] = __builtin_nontemporal_load(reinterpret_cast<const v4i32*>(wp + s * 32));
            wfr[s][1] = __builtin_nontemporal_load(reinterpret_cast<const v4i32*>(wp + s * 32 + 8));
        }
        asm volatile("" ::: "memory");  // keeps the loads above issued before their first use
        #pragma unroll
        for (int s = 0; s < MARKOV_RANK / 32; ++s) {
            i16x16 xf = *reinterpret_cast<const i16x16_a16*>(xp + s * 32);
            i16x16 wf;
            *reinterpret_cast<v4i32*>(&wf) = wfr[s][0];
            *(reinterpret_cast<v4i32*>(&wf) + 1) = wfr[s][1];
            acc = __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, wf, false, xf, 0, acc, false, false);
        }
        if (rq_ok) {
            const int v0 = tile * 16 + (lane >> 4) * 8;
            v4i32 bv = *reinterpret_cast<const v4i32*>(base_row + v0);
            const uint16_t* b16 = reinterpret_cast<const uint16_t*>(&bv);
            uint16_t l16[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                l16[e] = f2b(b2f(b16[e]) + b2f(f2b(acc[e])));
                float x = b2f(l16[e]);
                if (temp != 0.0f) x = x / temp + gumbel_noise32(seed, pos, uint32_t(v0 + e));
                // NaN counts as -inf; +0 and -0 tie; equal values resolve to the lowest token id.
                if (!(x == x)) x = -INFINITY;
                if (x == 0.0f) x = 0.0f;
                const uint32_t xb = __float_as_uint(x);
                const uint32_t ord = (xb >> 31) ? ~xb : (xb | 0x80000000u);
                const unsigned long long key = (static_cast<unsigned long long>(ord) << 32) | (0xFFFFFFFFu - uint32_t(v0 + e));
                best = (key > best) ? key : best;
            }
            if (cache_row != nullptr) {
                *reinterpret_cast<v4i32*>(cache_row + v0) = *reinterpret_cast<const v4i32*>(l16);
            }
        }
    }
    best_lds[tid] = best;
    __syncthreads();
    if (tid < a.num_reqs) {
        unsigned long long m = 0ULL;
        #pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            const unsigned long long c0 = best_lds[w * 32 + tid];
            const unsigned long long c1 = best_lds[w * 32 + 16 + tid];
            m = (c0 > m) ? c0 : m;
            m = (c1 > m) ? c1 : m;
        }
        atomicMax(a.g_best + tid, m);
    }
    // The last CTA sees every CTA's atomicMax: it writes the tokens and clears the keys for the next step.
    if (arrive_last(a.cnt, CTAS, flag_lds)) {
        if (tid < a.num_reqs) {
            const unsigned long long w = __hip_atomic_load(a.g_best + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            a.draft_tokens[tid * a.tokens_stride + a.step] = int64_t(0xFFFFFFFFu - uint32_t(w & 0xFFFFFFFFULL));
            __hip_atomic_store(a.g_best + tid, 0ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

} // namespace vllm_dspark_mono

namespace {

bool g_ready = false;

// Runs one checked launch: clears the sticky HIP error, launches, returns the launch error code.
template <typename Kernel, typename... Args>
int launch_checked(Kernel kernel, int lds_bytes, void* stream, Args... args) {
    using namespace vllm_dspark_mono;
    if (!g_ready) return -1;
    (void)hipGetLastError();
    hipLaunchKernelGGL(kernel, dim3(CTAS), dim3(THREADS), lds_bytes, static_cast<hipStream_t>(stream), args...);
    return static_cast<int>(hipGetLastError());
}

} // namespace

extern "C" {

// Sets the dynamic LDS limit of every kernel; returns the first failing HIP code (0 = ready).
int dspark_mono_init(void) {
    using namespace vllm_dspark_mono;
    const struct { const void* fn; int bytes; } attrs[] = {
        {reinterpret_cast<const void*>(dspark_qkv_kernel), LDS_QKV},
        {reinterpret_cast<const void*>(dspark_attn_kernel), LDS_ATTN},
        {reinterpret_cast<const void*>(dspark_rowpar_gemm_kernel), LDS_ROWPAR},
        {reinterpret_cast<const void*>(dspark_gate_up_kernel), LDS_GATE_UP},
        {reinterpret_cast<const void*>(dspark_final_norm_kernel), LDS_FINAL},
        {reinterpret_cast<const void*>(dspark_ctx_kv_kernel), LDS_CTX},
        {reinterpret_cast<const void*>(dspark_markov_step_kernel), LDS_MARKOV},
    };
    for (const auto& at : attrs) {
        if (at.bytes > LDS_CAP) return -3;
        hipError_t rc = hipFuncSetAttribute(at.fn, hipFuncAttributeMaxDynamicSharedMemorySize, at.bytes);
        if (rc != hipSuccess) return static_cast<int>(rc);
    }
    g_ready = true;
    return 0;
}

// Dynamic LDS bytes of every kernel, in dspark_mono_init order, for the host-side cap check.
void dspark_mono_lds(int32_t* out) {
    using namespace vllm_dspark_mono;
    const int bytes[7] = {LDS_QKV, LDS_ATTN, LDS_ROWPAR, LDS_GATE_UP, LDS_FINAL, LDS_CTX, LDS_MARKOV};
    for (int i = 0; i < 7; ++i) out[i] = bytes[i];
}

// Struct sizes so the ctypes mirror can assert the ABI before any launch.
void dspark_mono_abi(int32_t* out) {
    using namespace vllm_dspark_mono;
    out[0] = sizeof(KvCacheView);
    out[1] = sizeof(QkvArgs);
    out[2] = sizeof(CtxArgs);
    out[3] = sizeof(AttnArgs);
    out[4] = sizeof(MarkovArgs);
}

int dspark_mono_qkv(const vllm_dspark_mono::QkvArgs* a, void* stream) {
    using namespace vllm_dspark_mono;
    if (!a || !a->res_in || !a->w_norm || !a->w_qkv || !a->w_q_norm || !a->w_k_norm || !a->cos_sin || !a->positions
        || !a->part || !a->q_out || !a->cnt || !a->kv.kc || !a->kv.vc || !a->kv.slot_map
        || (a->h_in && !a->res_out) || a->S < 1 || a->kv.block_size < 1) return -2;
    return launch_checked(dspark_qkv_kernel, LDS_QKV, stream, *a);
}

int dspark_mono_attn(const vllm_dspark_mono::AttnArgs* a, void* stream) {
    using namespace vllm_dspark_mono;
    if (!a || !a->q || !a->kc || !a->vc || !a->block_table || !a->query_start_loc || !a->seq_lens || !a->seg_o
        || !a->seg_m || !a->seg_l || !a->attn_out || !a->cnt || a->num_seqs < 1 || a->n_seg < 1
        || a->n_seg > MAX_SPLITS || a->S < 1 || a->block_size < 1 || a->window < 1) return -2;
    return launch_checked(dspark_attn_kernel, LDS_ATTN, stream, *a);
}

int dspark_mono_rowpar(const void* x, const void* w, void* h_out, int32_t S, int32_t K, int32_t N, void* stream) {
    using namespace vllm_dspark_mono;
    if (!x || !w || !h_out || S < 1 || K < 256 || K > INTER || K % 256 != 0 || N < 16 || N % 16 != 0 || N > 2 * CTAS * 16) return -2;
    return launch_checked(dspark_rowpar_gemm_kernel, LDS_ROWPAR, stream,
                          static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(w), static_cast<uint16_t*>(h_out), S, K, N);
}

int dspark_mono_gate_up(const void* res_in, const void* h_in, void* res_out, const void* w_norm, const void* w_gate_up,
                        void* act_out, int32_t S, float eps, void* stream) {
    using namespace vllm_dspark_mono;
    if (!res_in || !h_in || !res_out || !w_norm || !w_gate_up || !act_out || S < 1) return -2;
    return launch_checked(dspark_gate_up_kernel, LDS_GATE_UP, stream,
                          static_cast<const uint16_t*>(res_in), static_cast<const uint16_t*>(h_in), static_cast<uint16_t*>(res_out),
                          static_cast<const uint16_t*>(w_norm), static_cast<const uint16_t*>(w_gate_up), static_cast<uint16_t*>(act_out), S, eps);
}

int dspark_mono_final_norm(const void* res_in, const void* h_in, const void* w_norm, void* out, int32_t S, float eps, void* stream) {
    using namespace vllm_dspark_mono;
    if (!res_in || !h_in || !w_norm || !out || S < 1) return -2;
    return launch_checked(dspark_final_norm_kernel, LDS_FINAL, stream,
                          static_cast<const uint16_t*>(res_in), static_cast<const uint16_t*>(h_in),
                          static_cast<const uint16_t*>(w_norm), static_cast<uint16_t*>(out), S, eps);
}

int dspark_mono_ctx_kv(const vllm_dspark_mono::CtxArgs* a, void* stream) {
    using namespace vllm_dspark_mono;
    if (!a || !a->x || !a->w_norm || !a->w_kv || !a->w_k_norms || !a->cos_sin || !a->positions || !a->part || !a->cnt || a->M < 1) return -2;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        if (!a->kv[l].kc || !a->kv[l].vc || !a->kv[l].slot_map || a->kv[l].block_size < 1) return -2;
    }
    return launch_checked(dspark_ctx_kv_kernel, LDS_CTX, stream, *a);
}

int dspark_mono_markov(const vllm_dspark_mono::MarkovArgs* a, void* stream) {
    using namespace vllm_dspark_mono;
    if (!a || !a->w1 || !a->w2 || !a->base_logits || !a->input_ids || !a->anchor_idx || !a->draft_tokens || !a->idx_map
        || !a->sample_pos || !a->temperature || !a->seeds || !a->g_best || !a->cnt || a->num_reqs < 1 || a->num_reqs > M_TILE
        || a->n_spec < 1 || a->step < 0 || a->step >= a->n_spec || a->vocab < 16 || a->vocab % 16 != 0) return -2;
    return launch_checked(dspark_markov_step_kernel, LDS_MARKOV, stream, *a);
}

} // extern "C"
