// Merged persistent own_select (v2 exact 10+11+11 radix) + remap_compact kernel for gfx1250.
// Base: ZERO sampling, ZERO window misses,
//       2-3 barriers on real rows (1-4 max), 100 VGPR / 68 SGPR base (28 spare VGPRs vs v1b!).
//
// Zero extra LDS over v2 (33,280 B -> 9 WG/CU, full 8 waves/SIMD on gfx1250):
//   - s.dump[0][0..3] (never read in v2; all writes finish before Bar #2/#3) is reused as s_wave_cnt[4].
//   - s.h0[0..1][0..1023] (8,192 B = 2,048 int32; all prior s.h0 reads retired by remap Barrier #1)
//     is reused as s_buf[2048] when STAGE_LDS=true.
//
// Same template signature, OwnRemapArgs ABI, edge-case guards, persistent grid-stride loop,
// in-place out == ids safety, and bit-exact ascending-column compaction as own_select_remap.hip.
#include "hk.h"
#include "code_pf.h"
#include "lines_v2.h"

constexpr int K = 2048, NW = 4;
constexpr uint32_t NONE_U = 0x80000000u;

#ifndef OSR_STAGE_LDS
#define OSR_STAGE_LDS 1
#endif

#ifndef OSR_ENABLE_R28
#define OSR_ENABLE_R28 0
#endif

struct LayoutV2 {
    uint32_t h0[NW][1024];  // 16,384 B: Pass 0/2 hist; [0..1] reused as s_buf[2048] after remap Bar #1
    uint32_t h1[2048];      //  8,192 B: Pass 1 hist; [0..3]=eq_w and [4..7]=eq_low (R=8) after Bar #3
    uint32_t dump[NW][32];  //    512 B: inc4_noexec dump; [0][0..3] reused as s_wave_cnt[4] in Stage 4b
    int32_t  own_k[K];      //  8,192 B: own rank `me` keys cached from b[] before Bar #1
};
static_assert(sizeof(LayoutV2) == 33280);

struct OwnRemapArgs {
    const int32_t* keys;
    const int32_t* ids;
    int32_t* out;
    const int32_t* req_id;
    const int32_t* block_table;
    int32_t* counts;
    int64_t k_rank_stride;
    int64_t k_row_stride;
    int64_t id_row_stride;
    int64_t out_row_stride;
    int64_t bt_row_stride;
    int rows;
    int me;
    int ranks;
    int margin;
    int max_num_blocks_per_req;
    int il;
    int block_size;
    int block_stride_rows;
    int write_tail;
};

DI uint32_t selu(uint32_t m, uint32_t a, uint32_t b) {
    uint32_t r;
    asm("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(r) : "v"(b), "v"(a), "s"(m));
    return r;
}

DI void inc4_noexec(const uint32_t* a, uint32_t one) {
    asm volatile(
        "ds_add_u32 %0, %4\n\tds_add_u32 %1, %4\n\tds_add_u32 %2, %4\n\tds_add_u32 %3, %4"
        :: "v"(a[0]), "v"(a[1]), "v"(a[2]), "v"(a[3]), "v"(one) : "memory");
}

DI void inc4_val_noexec(const uint32_t* a, const uint32_t* v) {
    asm volatile(
        "ds_add_u32 %0, %4\n\tds_add_u32 %1, %5\n\tds_add_u32 %2, %6\n\tds_add_u32 %3, %7"
        :: "v"(a[0]), "v"(a[1]), "v"(a[2]), "v"(a[3]), "v"(v[0]), "v"(v[1]), "v"(v[2]), "v"(v[3]) : "memory");
}

DI void hist_add_agg(uint32_t h_base, uint32_t d, uint32_t vm, uint32_t one) {
    if (!vm) return;
    const uint32_t d0 = (uint32_t)__builtin_amdgcn_readlane((int)d, __builtin_ctz(vm));
    const uint32_t hm = ballot(d == d0) & vm;
    inc1(hm & -hm, h_base + (d0 << 2), (uint32_t)bcnt(hm));
    vm &= ~hm;
    if (vm) inc1(vm, h_base + (d << 2), one);
}

struct FindRes { int bin, above, in; uint32_t wcnt[NW]; };

DI FindRes find1024_4w(const __shared__ uint32_t (*h0)[1024], int need, int l) {
    uint32_t sm = 0u;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < 8; ++j) {
        UNROLL for (int q = 0; q < NW; ++q) {
            const v4u v = *(const v4u*)&h0[q][l * 32 + j * 4];
            sm += (v.x + v.y) + (v.z + v.w);
        }
    }
    const int tot = wadd((int)sm);
    const int up = tot - wscan((int)sm, l);
    const int hl = __builtin_ctz(ballot(up < need && up + (int)sm >= need) | 0x80000000u);
    const int above_blk = __builtin_amdgcn_readlane(up, hl);

    const int idx = hl * 32 + l;
    uint32_t wv[NW];
    UNROLL for (int q = 0; q < NW; ++q) wv[q] = h0[q][idx];
    const int bsum = (int)((wv[0] + wv[1]) + (wv[2] + wv[3]));
    const int tot2 = wadd(bsum);
    const int up2 = above_blk + tot2 - wscan(bsum, l);
    const int hl2 = __builtin_ctz(ballot(up2 < need && up2 + bsum >= need) | 0x80000000u);

    FindRes r;
    r.bin = hl * 32 + hl2;
    r.above = __builtin_amdgcn_readlane(up2, hl2);
    r.in = __builtin_amdgcn_readlane(bsum, hl2);
    UNROLL for (int q = 0; q < NW; ++q) r.wcnt[q] = (uint32_t)__builtin_amdgcn_readlane((int)wv[q], hl2);
    return r;
}

DI FindRes find2048(const __shared__ uint32_t* h1, int need, int l) {
    uint32_t sm = 0u;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < 16; ++j) {
        const v4u v = *(const v4u*)&h1[l * 64 + j * 4];
        sm += (v.x + v.y) + (v.z + v.w);
    }
    const int tot = wadd((int)sm);
    const int up = tot - wscan((int)sm, l);
    const int hl = __builtin_ctz(ballot(up < need && up + (int)sm >= need) | 0x80000000u);
    const int above_blk = __builtin_amdgcn_readlane(up, hl);

    const v2u v = *(const v2u*)&h1[hl * 64 + l * 2];
    const int bsum = (int)(v.x + v.y);
    const int tot2 = wadd(bsum);
    const int up2 = above_blk + tot2 - wscan(bsum, l);
    const int hl2 = __builtin_ctz(ballot(up2 < need && up2 + bsum >= need) | 0x80000000u);
    const int u_ab = __builtin_amdgcn_readlane(up2, hl2);
    const int c1 = __builtin_amdgcn_readlane((int)v.y, hl2);
    const int c0 = __builtin_amdgcn_readlane((int)v.x, hl2);

    FindRes r;
    if (u_ab + c1 >= need) {
        r.bin = hl * 64 + hl2 * 2 + 1;
        r.above = u_ab;
        r.in = c1;
    } else {
        r.bin = hl * 64 + hl2 * 2;
        r.above = u_ab + c1;
        r.in = c0;
    }
    UNROLL for (int q = 0; q < NW; ++q) r.wcnt[q] = 0u;
    return r;
}

DI FindRes find2048_4w_packed(const __shared__ uint32_t (*h0)[1024], int need, int l) {
    uint32_t sm = 0u;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < 8; ++j) {
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        UNROLL for (int q = 0; q < NW; ++q) {
            const v4u v = *(const v4u*)&h0[q][l * 32 + j * 4];
            p0 += v.x; p1 += v.y; p2 += v.z; p3 += v.w;
        }
        sm += ((p0 & 0xffffu) + (p0 >> 16)) + ((p1 & 0xffffu) + (p1 >> 16))
            + ((p2 & 0xffffu) + (p2 >> 16)) + ((p3 & 0xffffu) + (p3 >> 16));
    }
    const int tot = wadd((int)sm);
    const int up = tot - wscan((int)sm, l);
    const int hl = __builtin_ctz(ballot(up < need && up + (int)sm >= need) | 0x80000000u);
    const int above_blk = __builtin_amdgcn_readlane(up, hl);

    const int idx = hl * 32 + l;
    uint32_t wv[NW];
    UNROLL for (int q = 0; q < NW; ++q) wv[q] = h0[q][idx];
    const uint32_t pk = (wv[0] + wv[1]) + (wv[2] + wv[3]);
    const int c0 = (int)(pk & 0xffffu), c1 = (int)(pk >> 16);
    const int bsum = c0 + c1;
    const int tot2 = wadd(bsum);
    const int up2 = above_blk + tot2 - wscan(bsum, l);
    const int hl2 = __builtin_ctz(ballot(up2 < need && up2 + bsum >= need) | 0x80000000u);

    const int ab_pair = __builtin_amdgcn_readlane(up2, hl2);
    const int in1 = __builtin_amdgcn_readlane(c1, hl2);
    const int in0 = __builtin_amdgcn_readlane(c0, hl2);
    const int bin10 = hl * 32 + hl2;

    FindRes r;
    if (ab_pair + in1 >= need) {
        r.bin = (bin10 << 1) | 1;
        r.above = ab_pair;
        r.in = in1;
        UNROLL for (int q = 0; q < NW; ++q) r.wcnt[q] = (uint32_t)__builtin_amdgcn_readlane((int)(wv[q] >> 16), hl2);
    } else {
        r.bin = (bin10 << 1);
        r.above = ab_pair + in1;
        r.in = in0;
        UNROLL for (int q = 0; q < NW; ++q) r.wcnt[q] = (uint32_t)__builtin_amdgcn_readlane((int)(wv[q] & 0xffffu), hl2);
    }
    return r;
}

template <int R, int IL, int BS_MODE>
DI void decode_tok(
    int32_t tok, uint32_t me_u, uint32_t eff_max_blocks,
    uint32_t bs_shift, uint32_t bs_mask, uint32_t bs_u, bool bs_pow2,
    bool& valid, uint32_t& block_id, int32_t& inblock_off) {
    static_assert(R == 2 || R == 4 || R == 8);
    static_assert(IL == 1 || IL == 64);
    static_assert(BS_MODE == 2560 || BS_MODE == 64 || BS_MODE == 0);
    constexpr uint32_t kDcpShift = (R == 2) ? 1u : (R == 4 ? 2u : 3u);
    constexpr uint32_t kDcpMask = (uint32_t)(R - 1);

    const uint32_t u = (uint32_t)tok;
    uint32_t owning = 0u;
    uint32_t local_idx = 0u;

    if constexpr (IL == 1) {
        owning = u & kDcpMask;
        local_idx = u >> kDcpShift;
    } else {
        const uint32_t q = u >> 6;
        owning = q & kDcpMask;
        const uint32_t lq = q >> kDcpShift;
        if constexpr (BS_MODE == 64) {
            block_id = lq;
            inblock_off = (int32_t)(u & 63u);
            valid = (tok >= 0) & (owning == me_u) & (block_id < eff_max_blocks);
            return;
        }
        local_idx = (lq << 6) | (u & 63u);
    }

    if constexpr (BS_MODE == 2560) {
        block_id = __umulhi(local_idx >> 9, 0xcccccccdU) >> 2;
        inblock_off = (int32_t)(local_idx - block_id * 2560u);
    } else if constexpr (BS_MODE == 64) {
        block_id = local_idx >> 6;
        inblock_off = (int32_t)(local_idx & 63u);
    } else {
        if (bs_pow2) {
            block_id = local_idx >> bs_shift;
            inblock_off = (int32_t)(local_idx & bs_mask);
        } else {
            block_id = local_idx / bs_u;
            inblock_off = (int32_t)(local_idx - block_id * bs_u);
        }
    }
    valid = (tok >= 0) & (owning == me_u) & (block_id < eff_max_blocks);
}

template <int R, int IL, int BS_MODE, bool WRITE_TAIL, bool STAGE_LDS>
__global__ __launch_bounds__(NW * 32)
__attribute__((amdgpu_waves_per_eu(8)))
void k_own_select_remap(
    const char* keys, const char* ids, char* out,
    const int32_t* req_id, const int32_t* block_table, int32_t* counts,
    int64_t k_rank_stride, int64_t k_row_stride,
    int64_t id_row_stride, int64_t out_row_stride, int64_t bt_row_stride,
    int rows, int me, int /*margin*/,
    int max_num_blocks_per_req, int block_size_rt, int block_stride_rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    static_assert(IL == 1 || IL == 64);
    static_assert(BS_MODE == 2560 || BS_MODE == 64 || BS_MODE == 0);
    constexpr int NV = R == 2 ? 8 : 16;
    prefetch_code<osr_v2_lines<R, IL, BS_MODE, WRITE_TAIL, STAGE_LDS>()>();

    __shared__ __align__(256) LayoutV2 s;
    const int l = threadIdx.x & 31, w = RFL(threadIdx.x >> 5);
    const uint32_t me_u = (uint32_t)me;
    const int row0 = (int)blockIdx.x, row_step = (int)gridDim.x;

    for (int row = row0; row < rows; row += row_step) {
        if (row != row0) bar(); // Retire all previous-row LDS reads before re-initializing s.

        const AS1 char* const keys_row = (const AS1 char*)keys + (int64_t)row * k_row_stride;
        const AS1 char* const r0_ptr = keys_row + (int64_t)(R == 2 ? (w >> 1) : R == 4 ? w : (2 * w)) * k_rank_stride;
        const uint32_t r0_base = R == 2 ? (uint32_t)((w & 1) * 1024) * 4u : 0u;
        const AS1 char* const own_i = (const AS1 char*)ids + (int64_t)row * id_row_stride + (int64_t)(w * 512) * 4;

        v4u b[NV];
        v4i iv[4];
        UNROLL for (int i = 0; i < NV; ++i)
            b[i] = *(const AS1 v4u*)(r0_ptr + r0_base + (uint32_t)(i * 128 + l * 4) * 4u);
        UNROLL for (int e = 0; e < 4; ++e)
            iv[e] = *(const AS1 v4i*)(own_i + (uint32_t)(e * 128 + l * 4) * 4u);

        const v4u z4 = {0, 0, 0, 0};
        UNROLL for (int j = 0; j < 8; ++j) *(v4u*)&s.h0[w][j * 128 + l * 4] = z4;
        UNROLL for (int j = 0; j < 4; ++j) *(v4u*)&s.h1[w * 512 + j * 128 + l * 4] = z4;

        const uint32_t h0_base = la(s.h0[w]);
        const uint32_t dump_a = la(&s.dump[w][l]);
        const uint32_t one = (uint32_t)hide(1);

        auto p0_scan = [&](const v4u* arr) {
            UNROLL for (int i = 0; i < NV; ++i) {
                uint32_t a[4];
                UNROLL for (int c = 0; c < 4; ++c)
                    a[c] = h0_base + (((arr[i][c] ^ NONE_U) >> 22) << 2);
                SB();
                inc4_noexec(a, one);
                SB();
            }
        };

        if constexpr (R == 2) {
            if ((w >> 1) == me) {
                const int off = (w & 1) * 1024;
                UNROLL for (int i = 0; i < 8; ++i)
                    *(v4u*)&s.own_k[off + i * 128 + l * 4] = b[i];
            }
            p0_scan(b);
        } else if constexpr (R == 4) {
            if (w == me) {
                UNROLL for (int i = 0; i < 16; ++i)
                    *(v4u*)&s.own_k[i * 128 + l * 4] = b[i];
            }
            p0_scan(b);
        } else {
            if (2 * w == me) {
                UNROLL for (int i = 0; i < 16; ++i)
                    *(v4u*)&s.own_k[i * 128 + l * 4] = b[i];
            }
            p0_scan(b);
            const AS1 char* const r1_ptr = keys_row + (int64_t)(2 * w + 1) * k_rank_stride;
            UNROLL for (int i = 0; i < 16; ++i)
                b[i] = *(const AS1 v4u*)(r1_ptr + (uint32_t)(i * 128 + l * 4) * 4u);
            if (2 * w + 1 == me) {
                UNROLL for (int i = 0; i < 16; ++i)
                    *(v4u*)&s.own_k[i * 128 + l * 4] = b[i];
            }
            p0_scan(b);
        }
        bar(); // Barrier #1: Pass 0 s.h0, zeroed s.h1, and s.own_k ready.

        const FindRes f0 = find1024_4w(s.h0, K, l);
        const uint32_t b0 = (uint32_t)f0.bin;
        int need = K - f0.above;
        int gt_all = f0.above;

        int T = (int)((b0 << 22) ^ NONE_U);
        bool exact_ge = (f0.in == need);
        bool need_tie_split = false;
        int own_tie_quota = 0;

        if (!exact_ge) {
            const uint32_t h1_base = la(s.h1);
            const bool hot1 = f0.in > (K * R >> 1);
            auto p1_fast_vec = [&](v4u v) {
                uint32_t a[4];
                UNROLL for (int c = 0; c < 4; ++c) {
                    const uint32_t u = v[c] ^ NONE_U;
                    a[c] = selu(ballot((u >> 22) == b0), h1_base + (((u >> 11) & 2047u) << 2), dump_a);
                }
                SB();
                inc4_noexec(a, one);
                SB();
            };
            auto p1_hot_vec = [&](v4u v) {
                UNROLL for (int c = 0; c < 4; ++c) {
                    const uint32_t u = v[c] ^ NONE_U;
                    const uint32_t m = ballot((u >> 22) == b0);
                    if (m) hist_add_agg(h1_base, (u >> 11) & 2047u, m, one);
                }
            };
            if (!hot1) {
                if constexpr (R == 2 || R == 4) {
                    UNROLL for (int i = 0; i < NV; ++i) p1_fast_vec(b[i]);
                } else {
                    const AS1 char* const rp0 = keys_row + (int64_t)(2 * w) * k_rank_stride;
                    #pragma clang loop unroll(disable)
                    for (int i = 0; i < 16; ++i)
                        p1_fast_vec(*(const AS1 v4u*)(rp0 + (uint32_t)(i * 128 + l * 4) * 4u));
                    UNROLL for (int i = 0; i < 16; ++i) p1_fast_vec(b[i]);
                }
            } else {
                if constexpr (R == 2 || R == 4) {
                    UNROLL for (int i = 0; i < NV; ++i) p1_hot_vec(b[i]);
                } else {
                    const AS1 char* const rp0 = keys_row + (int64_t)(2 * w) * k_rank_stride;
                    #pragma clang loop unroll(disable)
                    for (int i = 0; i < 16; ++i)
                        p1_hot_vec(*(const AS1 v4u*)(rp0 + (uint32_t)(i * 128 + l * 4) * 4u));
                    UNROLL for (int i = 0; i < 16; ++i) p1_hot_vec(b[i]);
                }
            }
            bar(); // Barrier #2

            const FindRes f1 = find2048(s.h1, need, l);
            const uint32_t prefix21 = (b0 << 11) | (uint32_t)f1.bin;
            need -= f1.above;
            gt_all += f1.above;
            T = (int)((prefix21 << 11) ^ NONE_U);
            exact_ge = (f1.in == need);

            if (!exact_ge) {
                UNROLL for (int j = 0; j < 8; ++j) *(v4u*)&s.h0[w][j * 128 + l * 4] = z4;
                auto p2_vec = [&](v4u v) {
                    uint32_t a[4], val[4];
                    UNROLL for (int c = 0; c < 4; ++c) {
                        const uint32_t u = v[c] ^ NONE_U;
                        a[c] = selu(ballot((u >> 11) == prefix21), h0_base + (((u >> 1) & 1023u) << 2), dump_a);
                        val[c] = 1u << ((u & 1u) << 4);
                    }
                    SB();
                    inc4_val_noexec(a, val);
                    SB();
                };
                if constexpr (R == 2 || R == 4) {
                    UNROLL for (int i = 0; i < NV; ++i) p2_vec(b[i]);
                } else {
                    const AS1 char* const rp0 = keys_row + (int64_t)(2 * w) * k_rank_stride;
                    #pragma clang loop unroll(disable)
                    for (int i = 0; i < 16; ++i)
                        p2_vec(*(const AS1 v4u*)(rp0 + (uint32_t)(i * 128 + l * 4) * 4u));
                    UNROLL for (int i = 0; i < 16; ++i) p2_vec(b[i]);
                }
                bar(); // Barrier #3

                const FindRes f2 = find2048_4w_packed(s.h0, need, l);
                const uint32_t u_T = (prefix21 << 11) | (uint32_t)f2.bin;
                gt_all += f2.above;
                need -= f2.above;
                T = (int)(u_T ^ NONE_U);

                if (u_T == 0u) {
                    exact_ge = false;
                    need_tie_split = false;
                    own_tie_quota = 0;
                } else if (f2.in == need) {
                    exact_ge = true;
                } else {
                    need_tie_split = true;
                    if constexpr (R == 2) {
                        const int eq_lower = me > 0 ? (int)(f2.wcnt[0] + f2.wcnt[1]) : 0;
                        own_tie_quota = imax(0, (K - gt_all) - eq_lower);
                    } else if constexpr (R == 4) {
                        int eq_lower = 0;
                        UNROLL for (int q = 0; q < 4; ++q) if (q < me) eq_lower += (int)f2.wcnt[q];
                        own_tie_quota = imax(0, (K - gt_all) - eq_lower);
                    }
                }
            }
        }

        // ---- Stage 4a: Produce selected tok_v[e][c] = win ? ~iv[e][c] : -1 inside iv[] ----
        {
            v4i kv[4];
            UNROLL for (int e = 0; e < 4; ++e)
                kv[e] = *(const v4i*)&s.own_k[w * 512 + e * 128 + l * 4];

            if (!need_tie_split) {
                UNROLL for (int e = 0; e < 4; ++e) {
                    UNROLL for (int c = 0; c < 4; ++c) {
                        const bool win = exact_ge ? (kv[e][c] >= T) : (kv[e][c] > T);
                        iv[e][c] = win ? ~iv[e][c] : -1;
                    }
                }
            } else {
                int my_eq = 0;
                UNROLL for (int e = 0; e < 4; ++e)
                    UNROLL for (int c = 0; c < 4; ++c)
                        my_eq += (kv[e][c] == T);
                const int w_eq = wadd(my_eq);
                if (l == 0) s.h1[w] = (uint32_t)w_eq;

                if constexpr (R == 8) {
                    int my_eq_low = 0;
                    if (2 * w < me) {
                        const AS1 char* const rp0 = keys_row + (int64_t)(2 * w) * k_rank_stride;
                        #pragma clang loop unroll(disable)
                        for (int i = 0; i < 16; ++i) {
                            const v4u v = *(const AS1 v4u*)(rp0 + (uint32_t)(i * 128 + l * 4) * 4u);
                            UNROLL for (int c = 0; c < 4; ++c) my_eq_low += ((int)v[c] == T);
                        }
                    }
                    if (2 * w + 1 < me) {
                        UNROLL for (int i = 0; i < 16; ++i)
                            UNROLL for (int c = 0; c < 4; ++c) my_eq_low += ((int)b[i][c] == T);
                    }
                    const int w_low = wadd(my_eq_low);
                    if (l == 0) s.h1[4 + w] = (uint32_t)w_low;
                }
                bar(); // Barrier #4 (tie split only)

                const v4u ew = *(const v4u*)&s.h1[0];
                int base_eq = (w > 0 ? (int)RFL(ew.x) : 0) + (w > 1 ? (int)RFL(ew.y) : 0) + (w > 2 ? (int)RFL(ew.z) : 0);
                if constexpr (R == 8) {
                    const v4u lw = *(const v4u*)&s.h1[4];
                    const int eq_lower = (int)RFL(lw.x) + (int)RFL(lw.y) + (int)RFL(lw.z) + (int)RFL(lw.w);
                    own_tie_quota = imax(0, (K - gt_all) - eq_lower);
                }

                UNROLL for (int e = 0; e < 4; ++e) {
                    int c_lane = 0;
                    UNROLL for (int c = 0; c < 4; ++c) c_lane += (kv[e][c] == T);
                    const int scan = wscan(c_lane, l);
                    int pos = base_eq + scan - c_lane;
                    UNROLL for (int c = 0; c < 4; ++c) {
                        const bool is_eq = (kv[e][c] == T);
                        const bool win = (kv[e][c] > T) || (is_eq && pos < own_tie_quota);
                        pos += is_eq;
                        iv[e][c] = win ? ~iv[e][c] : -1;
                    }
                    base_eq += RFL(__builtin_amdgcn_readlane(scan, 31));
                }
            }
        }

        // ---- Stage 4b: Merged remap + ascending-column compaction ----
        SB();
        const int tid = w * 32 + l;
        const uint32_t lane_bit = 1u << (uint32_t)l;
        const bool bs_pow2 = (BS_MODE == 0) && (block_size_rt > 0) && ((block_size_rt & (block_size_rt - 1)) == 0);
        const uint32_t bs_shift = (BS_MODE == 0 && bs_pow2) ? (uint32_t)__builtin_ctz((uint32_t)block_size_rt) : 0u;
        const uint32_t bs_mask = (BS_MODE == 0) ? (uint32_t)(block_size_rt - 1) : 0u;
        const uint32_t bs_u = (BS_MODE == 0) ? (uint32_t)block_size_rt : 1u;
        AS1 int32_t* const out_row = (AS1 int32_t*)((AS1 char*)out + (int64_t)row * out_row_stride);
        const int32_t req = RFL(((const AS1 int32_t*)req_id)[row]);
        const bool req_ok = (req >= 0) & (max_num_blocks_per_req > 0);
        const uint32_t eff_max_blocks = req_ok ? (uint32_t)max_num_blocks_per_req : 0u;
        const AS1 int32_t* const bt_row = (const AS1 int32_t*)block_table + (req_ok ? (int64_t)req * bt_row_stride : 0);

        uint32_t bid_arr[4][4];
        uint32_t m[4][4];
        UNROLL for (int e = 0; e < 4; ++e) {
            UNROLL for (int c = 0; c < 4; ++c) {
                bool ok = false;
                int32_t inb = 0;
                decode_tok<R, IL, BS_MODE>(
                    iv[e][c], me_u, eff_max_blocks,
                    bs_shift, bs_mask, bs_u, bs_pow2,
                    ok, bid_arr[e][c], inb);
                iv[e][c] = inb;
                m[e][c] = ballot(ok);
            }
        }

        int32_t bt_val[4][4];
        if (req_ok) {
            UNROLL for (int e = 0; e < 4; ++e) {
                UNROLL for (int c = 0; c < 4; ++c) {
                    const uint32_t safe_bid = lanes(m[e][c]) ? bid_arr[e][c] : 0u;
                    bt_val[e][c] = bt_row[safe_bid];
                }
            }
        } else {
            UNROLL for (int e = 0; e < 4; ++e) {
                UNROLL for (int c = 0; c < 4; ++c) {
                    bt_val[e][c] = 0;
                }
            }
        }

        int32_t ex[4];
        int32_t chunk_off[4];
        int32_t wave_total = 0;
        UNROLL for (int e = 0; e < 4; ++e) {
            const uint32_t m0 = m[e][0], m1 = m[e][1], m2 = m[e][2], m3 = m[e][3];
            chunk_off[e] = wave_total;
            wave_total += bcnt(m0) + bcnt(m1) + bcnt(m2) + bcnt(m3);
            uint32_t p = (uint32_t)mbc(m0, 0);
            p = (uint32_t)mbc(m1, (int)p);
            p = (uint32_t)mbc(m2, (int)p);
            p = (uint32_t)mbc(m3, (int)p);
            ex[e] = (int32_t)p;
        }

        // Reuse s.dump[0][0..3] (never read in v2) as s_wave_cnt[4].
        // Remap Barrier #1 retires all prior s.h0 reads and all waves' iv[] loads (in-place safe).
        if (l == 0) s.dump[0][w] = (uint32_t)wave_total;
        bar(); // Remap Barrier #1

        const int32_t wc0 = (int32_t)RFL(s.dump[0][0]);
        const int32_t wc1 = (int32_t)RFL(s.dump[0][1]);
        const int32_t wc2 = (int32_t)RFL(s.dump[0][2]);
        const int32_t wc3 = (int32_t)RFL(s.dump[0][3]);
        const int32_t total_count = wc0 + wc1 + wc2 + wc3;
        const int32_t wave_base = (w == 0) ? 0
                                : (w == 1) ? wc0
                                : (w == 2) ? (wc0 + wc1)
                                           : (wc0 + wc1 + wc2);

        if (w == 0 && l == 0) {
            ((AS1 int32_t*)counts)[row] = total_count;
        }

        if constexpr (!STAGE_LDS) {
            if (wave_total != 0) {
                UNROLL for (int e = 0; e < 4; ++e) {
                    const uint32_t any = m[e][0] | m[e][1] | m[e][2] | m[e][3];
                    if (any != 0u) {
                        int32_t pos = wave_base + chunk_off[e] + ex[e];
                        UNROLL for (int c = 0; c < 4; ++c) {
                            if ((m[e][c] & lane_bit) != 0u) {
                                out_row[pos++] = bt_val[e][c] * block_stride_rows + iv[e][c];
                            }
                        }
                    }
                }
            }
            if constexpr (WRITE_TAIL) {
                if (total_count < K) {
                    const int32_t aligned = (total_count + 3) & ~3;
                    if (tid < (aligned - total_count)) {
                        out_row[total_count + tid] = -1;
                    }
                    AS1 v4i* const out_v4 = reinterpret_cast<AS1 v4i*>(out_row);
                    const v4i neg1 = {-1, -1, -1, -1};
                    const int32_t start_v4 = aligned >> 2;
                    constexpr int32_t end_v4 = K >> 2;
                    UNROLL for (int i = 0; i < 4; ++i) {
                        const int32_t idx_v4 = start_v4 + i * (NW * 32) + tid;
                        if (idx_v4 < end_v4) {
                            out_v4[idx_v4] = neg1;
                        }
                    }
                }
            }
        } else {
            if constexpr (!WRITE_TAIL) {
                if (total_count == 0) continue;
            }
            AS3 int32_t* const s_buf = (AS3 int32_t*)&s.h0[0][0];
            if (wave_total != 0) {
                UNROLL for (int e = 0; e < 4; ++e) {
                    const uint32_t any = m[e][0] | m[e][1] | m[e][2] | m[e][3];
                    if (any != 0u) {
                        int32_t pos = wave_base + chunk_off[e] + ex[e];
                        UNROLL for (int c = 0; c < 4; ++c) {
                            if ((m[e][c] & lane_bit) != 0u) {
                                s_buf[pos++] = bt_val[e][c] * block_stride_rows + iv[e][c];
                            }
                        }
                    }
                }
            }
            if constexpr (WRITE_TAIL) {
                const int32_t aligned = (total_count + 3) & ~3;
                if (tid < (aligned - total_count)) {
                    s_buf[total_count + tid] = -1;
                }
            }
            bar(); // Remap Barrier #2

            AS1 v4i* const out_v4 = reinterpret_cast<AS1 v4i*>(out_row);
            const AS3 v4i* const s_buf_v4 = (const AS3 v4i*)&s.h0[0][0];
            if constexpr (WRITE_TAIL) {
                const int32_t aligned_v4 = (total_count + 3) >> 2;
                const v4i neg1 = {-1, -1, -1, -1};
                v4i out_v[4];
                UNROLL for (int i = 0; i < 4; ++i) {
                    const int32_t idx_v4 = i * (NW * 32) + tid;
                    out_v[i] = (idx_v4 < aligned_v4) ? s_buf_v4[idx_v4] : neg1;
                }
                UNROLL for (int i = 0; i < 4; ++i) {
                    const int32_t idx_v4 = i * (NW * 32) + tid;
                    out_v4[idx_v4] = out_v[i];
                }
            } else {
                const int32_t full_v4 = total_count >> 2;
                UNROLL for (int i = 0; i < 4; ++i) {
                    if (i * (NW * 32) < full_v4) {
                        const int32_t idx_v4 = i * (NW * 32) + tid;
                        if (idx_v4 < full_v4) {
                            out_v4[idx_v4] = s_buf_v4[idx_v4];
                        }
                    }
                }
                const int32_t rem_start = full_v4 << 2;
                if (rem_start < total_count && tid < (total_count - rem_start)) {
                    out_row[rem_start + tid] = s_buf[rem_start + tid];
                }
            }
        }
    }
}

template <int R, int IL, int BS_MODE, bool WRITE_TAIL>
static int launch_typed(const OwnRemapArgs* a, int eff_grid, hipStream_t st) {
    constexpr bool STAGE_LDS = (OSR_STAGE_LDS != 0);
    k_own_select_remap<R, IL, BS_MODE, WRITE_TAIL, STAGE_LDS><<<dim3((unsigned)eff_grid), dim3(NW * 32), 0, st>>>(
        (const char*)a->keys, (const char*)a->ids, (char*)a->out,
        a->req_id, a->block_table, a->counts,
        a->k_rank_stride, a->k_row_stride,
        a->id_row_stride, a->out_row_stride, a->bt_row_stride,
        a->rows, a->me, a->margin,
        a->max_num_blocks_per_req, a->block_size, a->block_stride_rows);
    return (int)hipGetLastError();
}

template <int R, int IL, bool WRITE_TAIL>
static int dispatch_bs(const OwnRemapArgs* a, int eff_grid, hipStream_t st) {
    if (a->block_size == 2560) return launch_typed<R, IL, 2560, WRITE_TAIL>(a, eff_grid, st);
    if (a->block_size == 64)   return launch_typed<R, IL, 64, WRITE_TAIL>(a, eff_grid, st);
    return launch_typed<R, IL, 0, WRITE_TAIL>(a, eff_grid, st);
}

template <int R, int IL>
static int dispatch_tail(const OwnRemapArgs* a, int eff_grid, hipStream_t st) {
    return a->write_tail ? dispatch_bs<R, IL, true>(a, eff_grid, st)
                         : dispatch_bs<R, IL, false>(a, eff_grid, st);
}

template <int R>
static int dispatch_il(const OwnRemapArgs* a, int eff_grid, hipStream_t st) {
    if (a->il == 1)  return dispatch_tail<R, 1>(a, eff_grid, st);
    if (a->il == 64) return dispatch_tail<R, 64>(a, eff_grid, st);
    return -1;
}

static bool spans_overlap(const void* p0, uint64_t bytes0, const void* p1, uint64_t bytes1) {
    if (!p0 || !p1 || bytes0 == 0 || bytes1 == 0) return false;
    const uintptr_t a = (uintptr_t)p0, b = (uintptr_t)p1;
    return (a < b + bytes1) && (b < a + bytes0);
}

extern "C" int launch_own_remap_part(const OwnRemapArgs* a, int grid_blocks, hipStream_t st) {
    if (!a || a->rows < 0 || a->rows >= (1 << 24)) return -1;
    if (grid_blocks <= 0 || grid_blocks >= (1 << 24)) return -1;
    if (a->ranks != 4
#if OSR_ENABLE_R28
        && a->ranks != 2 && a->ranks != 8
#endif
    ) return -1;
    if (a->me < 0 || a->me >= a->ranks) return -1;
    if (a->il != 1 && a->il != 64) return -1;
    if (a->block_size <= 0 || (a->block_size % a->il) != 0 || a->block_stride_rows < a->block_size) return -1;
    if (a->write_tail != 0 && a->write_tail != 1) return -1;
    if (a->bt_row_stride < 0) return -1;
    if (a->max_num_blocks_per_req > 0 && a->bt_row_stride < (int64_t)a->max_num_blocks_per_req) return -1;
    if (a->rows == 0) return 0;

    if (!a->keys || !a->ids || !a->out || !a->req_id || !a->block_table || !a->counts) return -2;
    if (a->k_row_stride < K * 4 || a->id_row_stride < K * 4 || a->out_row_stride < K * 4) return -3;
    if ((a->k_rank_stride | a->k_row_stride | a->id_row_stride | a->out_row_stride) & 15) return -3;
    if (((uintptr_t)a->keys | (uintptr_t)a->ids | (uintptr_t)a->out) & 15u) return -3;

    const uint64_t id_bytes  = (uint64_t)(a->rows - 1) * (uint64_t)a->id_row_stride + (uint64_t)(K * 4);
    const uint64_t out_bytes = (uint64_t)(a->rows - 1) * (uint64_t)a->out_row_stride + (uint64_t)(K * 4);
    const uint64_t cnt_bytes = (uint64_t)a->rows * 4u;
    const uint64_t req_bytes = (uint64_t)a->rows * 4u;
    if (a->out == a->ids) {
        if (a->out_row_stride != a->id_row_stride) return -4;
    } else if (spans_overlap(a->out, out_bytes, a->ids, id_bytes)) {
        return -4;
    }
    if (spans_overlap(a->out, out_bytes, a->req_id, req_bytes) ||
        spans_overlap(a->out, out_bytes, a->counts, cnt_bytes) ||
        spans_overlap(a->counts, cnt_bytes, a->req_id, req_bytes) ||
        spans_overlap(a->counts, cnt_bytes, a->ids, id_bytes)) {
        return -4;
    }

    const int eff = grid_blocks < a->rows ? grid_blocks : a->rows;
    switch (a->ranks) {
        case 4: return dispatch_il<4>(a, eff, st);
#if OSR_ENABLE_R28
        case 2: return dispatch_il<2>(a, eff, st);
        case 8: return dispatch_il<8>(a, eff, st);
#endif
        default: return -1;
    }
}

extern "C" int launch_own_remap(const OwnRemapArgs* a, hipStream_t st) {
    if (!a) return -1;
    return launch_own_remap_part(a, a->rows > 0 ? a->rows : 1, st);
}
