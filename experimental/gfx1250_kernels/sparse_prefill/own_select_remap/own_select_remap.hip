// Merged persistent own_select + remap_compact kernel for gfx1250 (MI455X, wave32).
// Base: installed v1b own_select.hip (2a0f2cc0b41c) with persistent grid-stride loop
//       (matching spush3_parts/own_select_part.hip) + remap_compact Stage 4
//       (matching remap_hip/remap_compact_prefix.hip & sparse_utils.py:172,183-198).
//
// Zero extra LDS over v1b (29,120 B for R=2,4; 37,320 B for R=8):
//   - s.h_samp[0..3] (dead after Barrier #3 on all paths) is reused as s_wave_cnt[4].
//   - s.band[0..1023] (8,192 B = 2,048 int32; all prior s.band/hb reads retired by
//     Stage-4 remap Barrier #1) is reused as s_buf[2048] when STAGE_LDS=true.
//
// Exact bit-for-bit semantics:
//   1. DCP top-2048 selection across R ranks using v1b's tie-break rule (matches prep.py:winners()).
//   2. Own candidate j in column order 0..2047 gets tok = win ? ~ids[row, j] : -1.
//   3. Remap & compact (ascending column order preserved via 4x ballot_w32 + chained mbcnt_lo + s_wave_cnt):
//      - req < 0 or max_num_blocks_per_req <= 0 -> eff_max_blocks = 0, skip block_table reads, counts[row] = 0.
//      - tok < 0 (incl. -1, INT32_MIN) or owning != me or block_id >= eff_max_blocks -> invalid (no OOB read).
//      - BS_MODE=2560 uses exact magic-div: block_id = __umulhi(local_idx >> 9, 0xcccccccdU) >> 2.
//      - BS_MODE=64 uses shift/mask (with IL=64 fast path avoiding shift/or).
//      - BS_MODE=0 supports arbitrary runtime block_size > 0 (pow2 shift or unsigned div).
//      - WRITE_TAIL=1 pads [counts[row], 2048) with -1; WRITE_TAIL=0 leaves tail untouched.
//      - STAGE_LDS=1 stages compacted prefix in s.band[0..1023] and emits coalesced v4i stores.
//      - STAGE_LDS=0 skips remap Barrier #2 and emits direct global_store_b32 (+ v4i tail if WRITE_TAIL=1).
//   4. Uniform barriers across all 4 waves on every path; uniform if (req_ok) wraps ONLY bt_row loads.
//   5. In-place safe for out == ids iff out_row_stride == id_row_stride (all iv[] loads retire before remap Barrier #1).
//   6. Persistent grid-stride: launches min(grid_blocks, rows) WGs; inter-row bar() retires prior-row LDS reads.
#include "hk.h"
#include "code_pf.h"
#include "lines.h"

constexpr int K = 2048, NW = 4, S = 512;
constexpr uint32_t NONE_U = 0x80000000u;

#ifndef OSR_STAGE_LDS
#define OSR_STAGE_LDS 1
#endif

#ifndef OSR_ENABLE_R28
#define OSR_ENABLE_R28 0
#endif

template <int NB, int HAS_OWN>
struct Layout {
    v2u band[NB + 32 * NW];   // Stage 2/3 band (or fallback hist[2][4][256]); reused as s_buf[2048] after remap Bar #1
    uint32_t h[S];            // Stage 3 band histogram (512 bins)
    uint32_t h_samp[256 + 32];// Stage 1 sample histogram; [0..3] reused as s_wave_cnt[4] in Stage 4 (dead since Bar #3)
    v2u bk[32];               // Stage 3 last-bin keys (<= 32)
    uint32_t wmax[NW];        // Stage 1 per-wave max (and R=8 fallback eq_lower)
    uint32_t wmin[NW];        // Stage 1 per-wave min (biased)
    uint32_t eq_w[NW];        // Stage 4 per-wave own key==T counts
    uint32_t cnt, nb, pad[2]; // cnt = n1 + (n2 << 16), nb = bk count
    int32_t own_k[HAS_OWN ? K : 1]; // R=2,4: own rank's 2,048 keys cached from b[] before Bar #1
};

struct OwnRemapArgs {
    const int32_t* keys;          // [R, M, 2048] rank-major signed int32 keys (0x80000000 = invalid)
    const int32_t* ids;           // [M, 2048] own rank's low words (tok = ~low)
    int32_t* out;                 // [M, 2048] compacted physical KV slots; may == ids iff row strides match
    const int32_t* req_id;        // [M] request index per row (< 0 -> skip bt read, counts=0)
    const int32_t* block_table;   // [num_requests, >= max_num_blocks_per_req] int32 block bases
    int32_t* counts;              // [M] output compacted valid count per row
    int64_t k_rank_stride;        // bytes between rank r and r+1 in keys (16B-aligned)
    int64_t k_row_stride;         // bytes between row m and m+1 in keys (16B-aligned, >= 8192)
    int64_t id_row_stride;        // bytes between row m and m+1 in ids (16B-aligned, >= 8192)
    int64_t out_row_stride;       // bytes between row m and m+1 in out (16B-aligned, >= 8192)
    int64_t bt_row_stride;        // int32 elements between req and req+1 in block_table
    int rows;                     // M (0 <= M < 2^24)
    int me;                       // own rank (0 <= me < R)
    int ranks;                    // R in {4} (plus {2, 8} when OSR_ENABLE_R28=1)
    int margin;                   // sample window half-width (<= 0 uses default per R)
    int max_num_blocks_per_req;   // <= 0 -> eff_max_blocks = 0 (skip bt read, counts=0)
    int il;                       // DCP_INTERLEAVE in {1, 64}
    int block_size;               // KV block size (> 0, divisible by il; fast paths: 2560, 64)
    int block_stride_rows;        // stride in rows between consecutive physical blocks (>= block_size)
    int write_tail;               // 0 = skip tail [-1], 1 = fill [counts[row], 2048) with -1
};

DI int umin(int a, int b) { return (uint32_t)a < (uint32_t)b ? a : b; }
DI int wminu(int v) {
    v = umin(v, dpp<0x161>(v, v)); v = umin(v, dpp<0x162>(v, v));
    v = umin(v, dpp<0x164>(v, v)); v = umin(v, dpp<0x168>(v, v));
    return RFL(umin(v, xrow(v)));
}
DI int sel(uint32_t m, int a, int b) {
    int r;
    asm("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(r) : "v"(b), "v"(a), "s"(m));
    return r;
}
DI void add1(__shared__ uint32_t* p, uint32_t n) {
    __hip_atomic_fetch_add(p, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}
DI int take(__shared__ uint32_t* p, int n) {
    int o;
    asm volatile("s_mov_b32 exec_lo, 1\n\tds_add_rtn_u32 %0, %1, %2\n\ts_mov_b32 exec_lo, -1\n\ts_wait_dscnt 0x0"
                 : "=v"(o) : "v"(la(p)), "v"(n) : "memory");
    return RFL(o);
}

// Monotone score compression from v1b own_select.hip: preserves exact order on signed int32 keys.
DI uint32_t coarse(uint32_t x, uint32_t anchor) {
    const uint32_t mask = (uint32_t)((int)x >> 31);
    const uint32_t m = (uint32_t)umin((int)(x ^ mask), 0x7f800000);
    return (__float_as_uint(__uint_as_float(m) + __uint_as_float(anchor)) - anchor) ^ mask;
}
DI uint32_t boundary(uint32_t x, uint32_t anchor) {
    const uint32_t mask = (uint32_t)((int)x >> 31);
    const uint32_t m = (uint32_t)umin((int)(x ^ mask), 0x7f800000u - anchor);
    return __float_as_uint(__uint_as_float(m + anchor) - __uint_as_float(anchor)) ^ mask;
}

struct Bin { int b, start, in; bool ok; };
DI Bin find512(const __shared__ uint32_t* h, int need, int l) {
    int c[17]; c[0] = 0;
    UNROLL for (int j = 0; j < 4; ++j) {
        const v4u q = *(const v4u*)&h[l * 16 + j * 4];
        UNROLL for (int k = 0; k < 4; ++k) c[j * 4 + k + 1] = (int)q[k];
    }
    UNROLL for (int k = 1; k < 17; ++k) c[k] += c[k - 1];
    const int L = wscan(c[16], l) - c[16];
    const uint32_t m = ballot(L < need && L + c[16] >= need);
    Bin r = {0, 0, 0, m != 0};
    int n = 0, sb = 0, eb = c[16];
    UNROLL for (int k = 1; k < 16; ++k) { const bool lt = L + c[k] < need; n += lt; sb = lt ? c[k] : sb; }
    UNROLL for (int k = 15; k > 0; --k) eb = L + c[k] < need ? eb : c[k];
    const int hl = __builtin_ctz(m | 0x80000000u);
    r.b = hl * 16 + __builtin_amdgcn_readlane(n, hl);
    r.start = __builtin_amdgcn_readlane(L + sb, hl);
    r.in = __builtin_amdgcn_readlane(eb - sb, hl);
    return r;
}

DI void hist_add_agg(uint32_t h_base, uint32_t d, uint32_t vm, uint32_t one) {
    if (!vm) return;
    const uint32_t d0 = (uint32_t)__builtin_amdgcn_readlane((int)d, __builtin_ctz(vm));
    const uint32_t hm = ballot(d == d0) & vm;
    inc1(hm & -hm, h_base + d0 * 4u, (uint32_t)bcnt(hm));
    vm &= ~hm;
    if (vm) inc1(vm, h_base + d * 4u, one);
}

// Decode global token id (exact unsigned arithmetic once tok >= 0).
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
        // 2560 = 5 * 512; exact up to local_idx = UINT32_MAX (incl. 2^29 - 1).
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

// Exact 8-bit 4-pass cooperative radix fallback from v1b own_select.hip.
// Note: for R=2,4, p=3 reads hb (s.band[512..1023]) with no trailing bar();
// Stage-4 remap Barrier #1 (publishing s.h_samp[0..3]) retires those reads before s_buf writes.
template <int R, int NB, int HAS_OWN, int NV>
DI void fallback_radix(__shared__ Layout<NB, HAS_OWN>& s, const v4u* b, const AS1 char* keys_row, int64_t k_rank_stride,
                       int w, int l, int me, int& T_out, int& quota_out) {
    static_assert(NB >= 1024);
    AS3 uint32_t* const hbuf = (AS3 uint32_t*)&s.band[0];
    const uint32_t one = (uint32_t)hide(1);
    const v4u z4 = {0, 0, 0, 0};

    uint32_t prefix = 0u;
    int need = K;
    int gt_all = 0;
    int bank = 0;
    uint32_t last_in_w[NW] = {0, 0, 0, 0};

    #pragma clang loop unroll(disable)
    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - p * 8;
        const uint32_t pmask = p == 0 ? 0u : (~0u << (shift + 8));
        AS3 uint32_t* const hb = hbuf + bank * 1024;
        AS3 uint32_t* const hb_w = hb + w * 256;
        const uint32_t h_base = (uint32_t)(uintptr_t)hb_w;

        *(AS3 v4u*)&hb_w[l * 4] = z4;
        *(AS3 v4u*)&hb_w[128 + l * 4] = z4;

        if constexpr (R == 2 || R == 4) {
            UNROLL for (int i = 0; i < NV; ++i) {
                UNROLL for (int c = 0; c < 4; ++c) {
                    const uint32_t u = b[i][c] ^ NONE_U;
                    const uint32_t vm = p == 0 ? ~0u : ballot((u & pmask) == prefix);
                    hist_add_agg(h_base, (u >> shift) & 255u, vm, one);
                }
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int half = 0; half < 2; ++half) {
                const int rk = 2 * w + half;
                const AS1 char* const rp = keys_row + (int64_t)rk * k_rank_stride;
                #pragma clang loop unroll(disable)
                for (int i = 0; i < 16; ++i) {
                    const v4u v = *(const AS1 v4u*)(rp + (uint32_t)(i * 128 + l * 4) * 4u);
                    UNROLL for (int c = 0; c < 4; ++c) {
                        const uint32_t u = v[c] ^ NONE_U;
                        const uint32_t vm = p == 0 ? ~0u : ballot((u & pmask) == prefix);
                        hist_add_agg(h_base, (u >> shift) & 255u, vm, one);
                    }
                }
            }
        }
        bar();

        uint32_t t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        UNROLL for (int q = 0; q < NW; ++q) {
            const v4u a0 = *(const AS3 v4u*)&hb[q * 256 + l * 8];
            const v4u a1 = *(const AS3 v4u*)&hb[q * 256 + l * 8 + 4];
            t[0] += a0.x; t[1] += a0.y; t[2] += a0.z; t[3] += a0.w;
            t[4] += a1.x; t[5] += a1.y; t[6] += a1.z; t[7] += a1.w;
        }
        const int sm = (int)((t[0] + t[1]) + (t[2] + t[3]) + (t[4] + t[5]) + (t[6] + t[7]));
        const int tot_pass = wadd(sm);
        const int up = tot_pass - wscan(sm, l);
        const int hl = __builtin_ctz(ballot(up < need && up + sm >= need) | 0x80000000u);
        int u_above = __builtin_amdgcn_readlane(up, hl);
        int j_win = 0;
        bool found = false;
        UNROLL for (int j = 7; j >= 0; --j) {
            if (!found) {
                const int qv = __builtin_amdgcn_readlane((int)t[j], hl);
                if (u_above + qv >= need) { j_win = j; found = true; }
                else u_above += qv;
            }
        }
        const int b_win = hl * 8 + j_win;
        prefix |= (uint32_t)b_win << shift;
        gt_all += u_above;
        need -= u_above;

        if (p == 3) {
            if constexpr (R == 2 || R == 4) {
                UNROLL for (int q = 0; q < NW; ++q) last_in_w[q] = RFL(hb[q * 256 + b_win]);
            }
        }
        bank ^= 1;
    }

    if (prefix == 0u) {
        T_out = (int)NONE_U;
        quota_out = 0;
        if constexpr (R == 8) {
            if (l == 0) s.wmax[w] = 0u;
            bar();
        }
        return;
    }

    const int T = (int)(prefix ^ NONE_U);
    int eq_lower = 0;
    if constexpr (R == 2) {
        eq_lower = me > 0 ? (int)(last_in_w[0] + last_in_w[1]) : 0;
    } else if constexpr (R == 4) {
        UNROLL for (int q = 0; q < 4; ++q) if (q < me) eq_lower += (int)last_in_w[q];
    } else {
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
            const AS1 char* const rp1 = keys_row + (int64_t)(2 * w + 1) * k_rank_stride;
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 16; ++i) {
                const v4u v = *(const AS1 v4u*)(rp1 + (uint32_t)(i * 128 + l * 4) * 4u);
                UNROLL for (int c = 0; c < 4; ++c) my_eq_low += ((int)v[c] == T);
            }
        }
        const int w_low = wadd(my_eq_low);
        if (l == 0) s.wmax[w] = (uint32_t)w_low;
        bar();
        const v4u lw = *(const v4u*)&s.wmax[0];
        eq_lower = (int)RFL(lw.x) + (int)RFL(lw.y) + (int)RFL(lw.z) + (int)RFL(lw.w);
    }
    T_out = T;
    quota_out = imax(0, (K - gt_all) - eq_lower);
}

template <int R, int IL, int BS_MODE, bool WRITE_TAIL, bool STAGE_LDS>
__global__ __launch_bounds__(NW * 32)
__attribute__((amdgpu_waves_per_eu(R == 8 ? 6 : 8)))
void k_own_select_remap(
    const char* keys, const char* ids, char* out,
    const int32_t* req_id, const int32_t* block_table, int32_t* counts,
    int64_t k_rank_stride, int64_t k_row_stride,
    int64_t id_row_stride, int64_t out_row_stride, int64_t bt_row_stride,
    int rows, int me, int margin,
    int max_num_blocks_per_req, int block_size_rt, int block_stride_rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    static_assert(IL == 1 || IL == 64);
    static_assert(BS_MODE == 2560 || BS_MODE == 64 || BS_MODE == 0);
    constexpr int NB = R == 8 ? 4096 : 2048;
    constexpr int HAS_OWN = (R == 2 || R == 4) ? 1 : 0;
    constexpr int NV = R == 2 ? 8 : 16;
    prefetch_code<osr_lines<R, IL, BS_MODE, WRITE_TAIL, STAGE_LDS>()>();

    __shared__ __align__(256) Layout<NB, HAS_OWN> s;
    const int l = threadIdx.x & 31, w = RFL(threadIdx.x >> 5);
    const uint32_t me_u = (uint32_t)me;

    const int row0 = (int)blockIdx.x, row_step = (int)gridDim.x;
    for (int row = row0; row < rows; row += row_step) {
        if (row != row0) bar(); // Retire all previous-row LDS reads before re-initializing s.

        const AS1 char* const keys_row = (const AS1 char*)keys + (int64_t)row * k_row_stride;
        const AS1 char* const r0_ptr = keys_row + (int64_t)(R == 2 ? (w >> 1) : R == 4 ? w : (2 * w)) * k_rank_stride;
        const uint32_t r0_base = R == 2 ? (uint32_t)((w & 1) * 1024) * 4u : 0u;
        const AS1 char* const own_i = (const AS1 char*)ids + (int64_t)row * id_row_stride + (int64_t)(w * 512) * 4;

        // Issue all primary rank loads + own ids prefetch + req_id at entry (100% coalesced 16B loads).
        v4u b[NV];
        v4i iv[4];
        UNROLL for (int i = 0; i < NV; ++i)
            b[i] = *(const AS1 v4u*)(r0_ptr + r0_base + (uint32_t)(i * 128 + l * 4) * 4u);
        UNROLL for (int e = 0; e < 4; ++e)
            iv[e] = *(const AS1 v4i*)(own_i + (uint32_t)(e * 128 + l * 4) * 4u);

        v4u rs8[2];
        if constexpr (R == 8) {
            const AS1 char* const r1_ptr = keys_row + (int64_t)(2 * w + 1) * k_rank_stride;
            rs8[0] = *(const AS1 v4u*)(r1_ptr + (uint32_t)(0 * 128 + l * 4) * 4u);
            rs8[1] = *(const AS1 v4u*)(r1_ptr + (uint32_t)(8 * 128 + l * 4) * 4u);
        }

        // Zero histograms and counters while loads are in flight.
        const v4u z4 = {0, 0, 0, 0};
        *(v4u*)&s.h[w * 128 + l * 4] = z4;
        if (w < 2) *(v4u*)&s.h_samp[w * 128 + l * 4] = z4;
        if (w == 0 && l == 0) { s.cnt = 0; s.nb = 0; }

        // Cache own rank's 2,048 keys into LDS s.own_k directly from b[] before Barrier #1.
        if constexpr (R == 2) {
            if ((w >> 1) == me) {
                const int off = (w & 1) * 1024;
                UNROLL for (int i = 0; i < 8; ++i) *(v4u*)&s.own_k[off + i * 128 + l * 4] = b[i];
            }
        } else if constexpr (R == 4) {
            if (w == me) {
                UNROLL for (int i = 0; i < 16; ++i) *(v4u*)&s.own_k[i * 128 + l * 4] = b[i];
            }
        }

        // ---- Stage 1: Balanced 2,048-key cooperative sample across all R ranks ----
        v4u sp[4];
        if constexpr (R == 2) {
            sp[0] = b[0]; sp[1] = b[2]; sp[2] = b[5]; sp[3] = b[7];
        } else if constexpr (R == 4) {
            sp[0] = b[0]; sp[1] = b[5]; sp[2] = b[10]; sp[3] = b[15];
        } else {
            sp[0] = b[0]; sp[1] = b[8]; sp[2] = rs8[0]; sp[3] = rs8[1];
        }

        int mx = (int)sp[0].x;
        uint32_t mu = ~0u;
        UNROLL for (int i = 0; i < 4; ++i)
            UNROLL for (int c = 0; c < 4; ++c) {
                mx = imax(mx, (int)sp[i][c]);
                mu = (uint32_t)umin((int)mu, (int)(sp[i][c] + 0x7fffffffu));
            }
        const int w_mx = wmax(mx), w_mu = wminu((int)mu);
        if (l == 0) { s.wmax[w] = (uint32_t)w_mx; s.wmin[w] = (uint32_t)w_mu; }
        bar(); // Barrier #1

        const v4u amx = *(const v4u*)&s.wmax[0], amu = *(const v4u*)&s.wmin[0];
        const uint32_t raw_max = (uint32_t)imax(imax((int)RFL(amx.x), (int)RFL(amx.y)), imax((int)RFL(amx.z), (int)RFL(amx.w)));
        const uint32_t raw_min = (uint32_t)umin(umin((int)RFL(amu.x), (int)RFL(amu.y)), umin((int)RFL(amu.z), (int)RFL(amu.w))) - 0x7fffffffu;

        const bool fold = (int)raw_min < 0 && raw_max != NONE_U;
        const uint32_t peak = (uint32_t)imax((int)raw_max, (int)~raw_min);
        const uint32_t anchor = fold ? (((uint32_t)umin((int)peak, 0x7e000000) & 0x7f800000u) + 0x00800000u) : 0u;
        const uint32_t MX = fold ? coarse(raw_max, anchor) : raw_max;
        const uint32_t MN = fold ? coarse(raw_min, anchor) : raw_min;
        const int span = imax(0, 24 - __builtin_clz((MX - MN) | 1u));
        const int s1 = (!fold && (int)MX > 0 && MN == 0) ? imin(span, 18) : span;

        const uint32_t hs_base = la(s.h_samp);
        const uint32_t one = (uint32_t)hide(1);
        UNROLL for (int i = 0; i < 4; ++i)
            UNROLL for (int c = 0; c < 4; ++c) {
                const uint32_t raw = sp[i][c];
                const uint32_t ordered = fold ? coarse(raw, anchor) : raw;
                const uint32_t bin = (uint32_t)umin((int)((MX - ordered) >> s1), 256 + l);
                hist_add_agg(hs_base, bin, ballot(raw != NONE_U), one);
            }
        bar(); // Barrier #2

        const v4u hp = *(const v4u*)&s.h_samp[l * 8], hq = *(const v4u*)&s.h_samp[l * 8 + 4];
        int sc[8] = {(int)hp.x, (int)hp.y, (int)hp.z, (int)hp.w, (int)hq.x, (int)hq.y, (int)hq.z, (int)hq.w};
        UNROLL for (int k = 1; k < 8; ++k) sc[k] += sc[k - 1];
        const int Lsc = wscan(sc[7], l) - sc[7];
        const bool custom_m = (margin > 0 && margin <= 1024);
        const int m_hi = custom_m ? margin : (R == 8 ? 120 : 180);
        const int m_lo = custom_m ? margin : (R == 8 ? 88 : 140);
        const int target = 2048 / R;
        uint32_t sm1[8], sm2[8];
        UNROLL for (int k = 0; k < 8; ++k) {
            sm1[k] = ballot(Lsc + sc[k] < target - m_hi);
            sm2[k] = ballot(Lsc + sc[k] < target + m_lo);
        }
        SB();
        int b1 = 0, b2 = 0;
        UNROLL for (int k = 0; k < 8; ++k) { b1 += bcnt(sm1[k]); b2 += bcnt(sm2[k]); }
        b2 = imin(b2, 255);
        const uint32_t nw = (uint32_t)(b2 + 1 - b1);
        int kk = __builtin_clz(nw | 1u) - 23;
        kk -= (nw << imax(kk, 0)) > S - 64 ? 1 : 0;
        const int sh = imax(s1 - kk, 0);
        const uint32_t d1 = (uint32_t)b1 << s1, d2 = ((uint32_t)b2 << s1) + ((1u << s1) - 1u), dm = MX - 0x80000001u;
        const bool bad = (raw_max == NONE_U) || (b1 > 255) || (sh > 22);
        const uint32_t upper = MX - d1, lower_u = MX - (d2 < dm ? d2 : dm);
        const int ht = (int)(fold ? boundary(upper, anchor) : upper);
        const int lo = imax((int)(fold ? boundary(lower_u, anchor) : lower_u), (int)0x80000001u);

        // ---- Stage 2: Count keys > ht and pack band [lo, ht] into s.band ----
        const int d_dump = NB + w * 32 + l;
        auto scan_chunk = [&](const v4u* arr, int nv, uint32_t is_low) {
            for (int base = 0; base < nv; base += 4) {
                uint32_t m2[16];
                int o2[16];
                int n1_c = 0, n2_c = 0;
                UNROLL for (int i = 0; i < 4; ++i) {
                    UNROLL for (int c = 0; c < 4; ++c) {
                        const int idx = i * 4 + c;
                        const int val = (int)arr[base + i][c];
                        const uint32_t g1 = ballot(val > ht);
                        const uint32_t g2 = ballot(val >= lo) & ~g1;
                        m2[idx] = g2;
                        o2[idx] = n2_c;
                        n1_c += bcnt(g1);
                        n2_c += bcnt(g2);
                    }
                }
                SB();
                const uint32_t o = (uint32_t)take(&s.cnt, n1_c + (n2_c << 16));
                const int p1 = (int)(o & 0xffffu), p2 = (int)(o >> 16);
                if (p1 + n1_c < K && p2 + n2_c <= NB) {
                    UNROLL for (int i = 0; i < 4; ++i) {
                        int q[4];
                        UNROLL for (int c = 0; c < 4; ++c) {
                            const int idx = i * 4 + c;
                            q[c] = sel(m2[idx], mbc(m2[idx], p2 + o2[idx]), d_dump);
                        }
                        SB();
                        UNROLL for (int c = 0; c < 4; ++c)
                            s.band[q[c]] = (v2u){arr[base + i][c], is_low};
                        SB();
                    }
                }
            }
        };

        const uint32_t is_low0 = (uint32_t)((R == 2 ? (w >> 1) : R == 4 ? w : (2 * w)) < me);
        scan_chunk(b, NV, is_low0);
        if constexpr (R == 8) {
            const AS1 char* const r1_ptr = keys_row + (int64_t)(2 * w + 1) * k_rank_stride;
            UNROLL for (int i = 0; i < 16; ++i)
                b[i] = *(const AS1 v4u*)(r1_ptr + (uint32_t)(i * 128 + l * 4) * 4u);
            scan_chunk(b, 16, (uint32_t)((2 * w + 1) < me));
        }
        bar(); // Barrier #3: s.h_samp[0..3] permanently dead after here across all paths.

        const uint32_t cn = RFL(s.cnt);
        const int n1 = (int)(cn & 0xffffu), n2 = (int)(cn >> 16), nr = (n2 + 31) >> 5;
        bool slow = bad || n1 >= K || n2 > NB || n1 + n2 < K;

        int T = (int)NONE_U;
        int own_tie_quota = 0;
        bool all_T_win = false;

        // ---- Stage 3: Histogram band in s.h[0..511] and rank last bin (<= 32 keys) ----
        if (!slow) {
            constexpr int NR = NB / 32 / NW;
            const uint32_t pad = (uint32_t)(S - 64 + l) << sh;
            const uint32_t top = coarse((uint32_t)ht, anchor);
            const auto dist_of = [&](uint32_t key_u, int lim) -> uint32_t {
                const uint32_t d = fold ? (uint32_t)umin((int)(top - coarse(key_u, anchor)), (int)(447u << sh))
                                        : (uint32_t)ht - key_u;
                return (uint32_t)sel(ballot(l < lim), (int)d, (int)pad);
            };
            #pragma clang loop unroll(disable)
            for (int r = 0; r < NR && r * NW < nr; r += 4) {
                v2u e[4];
                UNROLL for (int j = 0; j < 4; ++j)
                    e[j] = s.band[imin(((r + j) * NW + w) * 32 + l, n2 - 1)];
                UNROLL for (int j = 0; j < 4; ++j) {
                    const int lim = n2 - ((r + j) * NW + w) * 32;
                    const uint32_t xj = dist_of(e[j].x, lim);
                    add1(&s.h[xj >> sh], 1);
                }
            }
            bar(); // Barrier #4

            const Bin p = find512(s.h, K - n1, l);
            slow = (!p.ok) || (p.in > 32);
            if (!slow) {
                const uint32_t xb = (uint32_t)p.b << sh, xe = xb + ((1u << sh) - 1u);
                #pragma clang loop unroll(disable)
                for (int r = 0; r < NR && r * NW < nr; r += 4) {
                    v2u e[4];
                    UNROLL for (int j = 0; j < 4; ++j)
                        e[j] = s.band[imin(((r + j) * NW + w) * 32 + l, n2 - 1)];
                    UNROLL for (int j = 0; j < 4; ++j) {
                        const int lim = n2 - ((r + j) * NW + w) * 32;
                        const uint32_t xj = dist_of(e[j].x, lim);
                        const uint32_t m_in = ballot(xj >= xb && xj <= xe);
                        if (m_in) {
                            const int i0 = take(&s.nb, bcnt(m_in));
                            st2(m_in, la(s.bk) + ((uint32_t)mbc(m_in, i0) & 31) * 8u, e[j]);
                        }
                    }
                }
                bar(); // Barrier #5

                const int n_bk = imin(p.in, 32);
                const v2u kv = s.bk[imin(l, n_bk - 1)];
                const int my_k = (int)kv.x;
                const uint32_t my_low = kv.y;
                int rk = 0;
                for (int i = 0; i < n_bk; ++i) {
                    const int ki = __builtin_amdgcn_readlane(my_k, i);
                    rk += (ki > my_k || (ki == my_k && i < l)) ? 1 : 0;
                }
                const int need_in = K - (n1 + p.start);
                const int hl = __builtin_ctz(ballot(l < n_bk && rk == need_in - 1) | 0x80000000u);
                T = __builtin_amdgcn_readlane(my_k, hl);
                const int gt_in = bcnt(ballot(l < n_bk && my_k > T));
                const int eq_in = bcnt(ballot(l < n_bk && my_k == T));
                const int eq_lower_in = bcnt(ballot(l < n_bk && my_k == T && my_low != 0u));
                const int gt_all = n1 + p.start + gt_in;
                all_T_win = (gt_all + eq_in == K);
                own_tie_quota = imax(0, (K - gt_all) - eq_lower_in);
            }
        }

        if (slow) {
            fallback_radix<R, NB, HAS_OWN, NV>(s, b, keys_row, k_rank_stride, w, l, me, T, own_tie_quota);
        }

        // ---- Stage 4a: Produce selected tok_v[e][c] = win ? ~iv[e][c] : -1 in-place inside iv[] ----
        // (Frees kv[4] completely before remap decode/bt_row loads.)
        {
            v4i kv[4];
            if constexpr (HAS_OWN) {
                UNROLL for (int e = 0; e < 4; ++e)
                    kv[e] = *(const v4i*)&s.own_k[w * 512 + e * 128 + l * 4];
            } else {
                const AS1 char* const own_k = keys_row + (int64_t)me * k_rank_stride + (int64_t)(w * 512) * 4;
                UNROLL for (int e = 0; e < 4; ++e)
                    kv[e] = *(const AS1 v4i*)(own_k + (uint32_t)(e * 128 + l * 4) * 4u);
            }

            if (all_T_win || own_tie_quota == 0) {
                UNROLL for (int e = 0; e < 4; ++e) {
                    UNROLL for (int c = 0; c < 4; ++c) {
                        const bool win = all_T_win ? (kv[e][c] >= T) : (kv[e][c] > T);
                        iv[e][c] = win ? ~iv[e][c] : -1;
                    }
                }
            } else {
                int my_eq = 0;
                UNROLL for (int e = 0; e < 4; ++e)
                    UNROLL for (int c = 0; c < 4; ++c)
                        my_eq += (kv[e][c] == T);
                const int w_eq = wadd(my_eq);
                if (l == 0) s.eq_w[w] = (uint32_t)w_eq;
                bar(); // Tie-prefix barrier (partial tie split only).

                const v4u ew = *(const v4u*)&s.eq_w[0];
                int base_eq = (w > 0 ? (int)RFL(ew.x) : 0) + (w > 1 ? (int)RFL(ew.y) : 0) + (w > 2 ? (int)RFL(ew.z) : 0);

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
        // Exact column mapping matches remap_compact_prefix.hip 1-to-1: w*512 + e*128 + l*4 + c.
        // Prevent LICM from hoisting Stage-4b threadIdx-derived addresses across Stages 1-3 (b[16]+iv[4]).
        SB();
        int32_t t4 = (int32_t)threadIdx.x;
        asm volatile("" : "+v"(t4));
        const int w4 = RFL(t4 >> 5);
        const int l4 = t4 & 31;
        const int tid = t4;
        const uint32_t lane_bit = 1u << (uint32_t)l4;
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
                // Reuse iv[e][c] for inblock_off (tok is dead after decode_tok).
                iv[e][c] = inb;
                m[e][c] = ballot(ok);
            }
        }

        // Uniform if (req_ok) wraps ONLY branchless bt_row loads (NEVER barriers!).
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

        // Chained mbcnt_lo prefix overlaps with in-flight bt_row loads.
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

        // Reuse dead s.h_samp[0..3] for s_wave_cnt[4].
        // Remap Barrier #1 retires:
        //   (a) s.h_samp[w] write,
        //   (b) all prior s.band / fallback hb reads (incl. R=2,4 p=3 read),
        //   (c) all iv[] loads across all 4 waves (guaranteeing out == ids in-place safety).
        if (l4 == 0) s.h_samp[w4] = (uint32_t)wave_total;
        bar(); // Remap Barrier #1

        const int32_t wc0 = (int32_t)RFL(s.h_samp[0]);
        const int32_t wc1 = (int32_t)RFL(s.h_samp[1]);
        const int32_t wc2 = (int32_t)RFL(s.h_samp[2]);
        const int32_t wc3 = (int32_t)RFL(s.h_samp[3]);
        const int32_t total_count = wc0 + wc1 + wc2 + wc3;
        const int32_t wave_base = (w4 == 0) ? 0
                                : (w4 == 1) ? wc0
                                : (w4 == 2) ? (wc0 + wc1)
                                            : (wc0 + wc1 + wc2);

        if (w4 == 0 && l4 == 0) {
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
                if (total_count == 0) continue; // Uniform across all 4 waves; next row hits inter-row bar().
            }
            AS3 int32_t* const s_buf = (AS3 int32_t*)&s.band[0];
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
            bar(); // Remap Barrier #2: s_buf ready for coalesced v4i stores.

            AS1 v4i* const out_v4 = reinterpret_cast<AS1 v4i*>(out_row);
            const AS3 v4i* const s_buf_v4 = (const AS3 v4i*)&s.band[0];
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
    // Exact in-place out == ids is safe iff row strides match; reject partial overlap.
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
