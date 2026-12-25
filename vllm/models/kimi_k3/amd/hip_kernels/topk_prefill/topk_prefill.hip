// DSA prefill top-k (K = 2048) for gfx1250: ids of the K largest of logits[r, ks[r]:ke[r]],
// any order, NaN lowest, -0 == +0, any choice among ties, -1 after a short row.
// Single parameterized source for W = 4 (libtopk_prefill.so) and W = 8 (libtopk_prefill_wide.so),
// with optional -DLOAD_NT=1 for non-temporal streaming global loads (sample loads stay cached).
//
// Upgrades over final/vllm/hip_kernels/topk_prefill:
//   1. Line-interleaved 8 KB streaming groups (4 waves share every 8 KB group by 128 B cache lines,
//      ported from topk_pack v2) + TOPF=0.25 sample-range first-histogram shift (eliminates 2nd rounds
//      on correlated passages and multi-pass choice, and removes IEEE float div in threshold).
//   2. Zero EXEC-mask writes in put4 (stream), sample add(), sentinel pad, plain choice histogram,
//      and compaction via inline v_cndmask_b32_e64 to per-lane bank-conflict-free dump words
//      (dump_k[64], dump_p[64], and per-wave 4-row rotating dump_h[NW][4][32] to avoid 12-clk
//      same-word LDS atomic stalls), batching LDS ops into uninterrupted clauses (1 VALU->LDS drain).
//   3. Fast OR-tree empty-segment skip + 4-way parallel popcnt prefix-sum in stream, plus
//      2x-unrolled (256-entry) ds_load_b128 + 8-op ds_add_u32 burst in plain choice histogram.
//   4. SADDR global_load_b128 (scalar 64-bit base + 32-bit VGPR offset, optional TH_LOAD_NT)
//      eliminating v_add_nc_u64 and startup WAR s_wait_loadcnt stalls.
//   5. Dual s[NW]/s2[NW] slots removing 1 workgroup barrier before compaction (0 new barriers),
//      fused v_add_nc_u32_dpp in wadd, and single-load ds_load_b128 sum_nw/prefix_nw.
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#define DI __device__ __forceinline__
#define RFL(x) __builtin_amdgcn_readfirstlane(x)
#define CB() asm volatile("" ::: "memory")
#define AS1 __attribute__((address_space(1)))
#define UNROLL _Pragma("unroll")
#define SB() __builtin_amdgcn_sched_barrier(0)
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef v4u v4ua __attribute__((aligned(4)));

#ifndef W
#define W 4                                                                                // waves per row: 4 or 8
#endif
#ifndef D
#define D 3                                                                                // 8 KB groups in flight per wave (2 KB/wave each)
#endif
#ifndef ABL
#define ABL 0                                                                              // 1: no list/choice, 2: no choice
#endif
#ifndef WPE
#define WPE (32 / W)                                                                       // waves per SIMD allowed by registers: 8 for W=4, 4 for W=8
#endif
#ifndef LOAD_NT
#define LOAD_NT 0                                                                          // 1: TH_LOAD_NT on streaming loads (sample stays cached)
#endif
#ifndef AGG
#define AGG 1
#endif
#ifndef ZC
#define ZC 1
#endif
#ifndef TOPF
#define TOPF .25f                                                                          // fraction of K above first choice histogram
#endif
#ifndef PCS
#define PCS 12                                                                             // shift of first histogram after a cut
#endif
#ifndef SLL
#define SLL (W == 8 ? 1 : 2)                                                               // log2 of lanes sharing one sampled line
#endif
#ifndef PFL
#define PFL 0
#endif

static_assert(W == 4 || W == 8, "W must be 4 or 8");
constexpr int K = 2048, NW = W, CW = W == 8 ? 768 : 1024, NB = 1024, NV = 4, RB = 10, KW = K / NW, LW = W == 8 ? 8 : 7;
constexpr unsigned SB0 = 0x3a000000u;
constexpr int SSH = 18;

#if W == 8
#define OF1 "100"
constexpr int OF1_VAL = 100;
#else
#define OF1 "66"
constexpr int OF1_VAL = 66;
#endif

struct Lds {
    uint32_t key[NW * CW];
    uint32_t dump_k[NW * 32];                                                              // per-wave, per-lane disjoint sink; pos sits OF1_VAL * 256 B behind key
    uint32_t pos[NW * CW];
    uint32_t dump_p[NW * 32];                                                              // dump_p sits OF1_VAL * 256 B behind dump_k
    uint32_t h[NB];
    uint32_t dump_h[NW][4][32];                                                            // per-wave, 4 rotating rows x 32 lanes (0 atomic collision)
    uint32_t s[NW];
    uint32_t s2[NW];                                                                       // separate won[] array removes pre-compaction barrier
    uint32_t bk[32];
    uint32_t bp[32];
    uint32_t nb, full;
    uint32_t pad[62 - 2 * NW];                                                             // keep 256-byte multiple
};
static_assert(offsetof(Lds, pos) - offsetof(Lds, key) == OF1_VAL * 256);
static_assert(offsetof(Lds, dump_p) - offsetof(Lds, dump_k) == OF1_VAL * 256);
static_assert(sizeof(Lds) <= (W == 4 ? 40960 : 65536));                                    // preserves 8 WGs/CU (W=4) and 4 WGs/CU (W=8)

struct Args { const float* x; const int *ks, *ke; int* out; int64_t stride, ostride; int rows; float z; uint64_t* dbg; };

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-inline"
__device__ void ll_wait_ds(short) __asm("llvm.amdgcn.s.wait.dscnt");
__device__ void ll_wait_load(short) __asm("llvm.amdgcn.s.wait.loadcnt");
#pragma clang diagnostic pop

DI void bsig() { CB(); ll_wait_ds(0); __builtin_amdgcn_s_barrier_signal(-1); CB(); }
DI void bwait() { CB(); __builtin_amdgcn_s_barrier_wait(-1); CB(); }
DI void bar() { bsig(); bwait(); }
DI uint32_t ballot(bool b) { return __builtin_amdgcn_ballot_w32(b); }
DI bool lanes(uint32_t m) { return __builtin_amdgcn_inverse_ballot_w32(m); }
DI int mbc(uint32_t m, int base) { return __builtin_amdgcn_mbcnt_lo(m, base); }
DI int bcnt(uint32_t m) { return __builtin_popcount(m); }
DI int imax(int a, int b) { return a > b ? a : b; }
DI int hide(int v) { asm volatile("" : "+v"(v)); return v; }
DI uint32_t sel(uint32_t m, uint32_t t_val, uint32_t f_val) {                              // v_cndmask without EXEC region
    uint32_t out;
    asm("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(out) : "v"(f_val), "v"(t_val), "s"(m));
    return out;
}
template <int C> DI int dpp0(int v) { return __builtin_amdgcn_update_dpp(0, v, C, 0xf, 0xf, true); }
DI int wadd(int v) {
    v += dpp0<0x161>(v); v += dpp0<0x162>(v); v += dpp0<0x164>(v); v += dpp0<0x168>(v);
    return RFL(v + __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false));
}
DI int wscan(int v, int l) {
    v += dpp0<0x111>(v); v += dpp0<0x112>(v); v += dpp0<0x114>(v); v += dpp0<0x118>(v);
    const int c = __builtin_amdgcn_permlanex16(v, v, -1, -1, false, false);
    return l >= 16 ? v + c : v;
}
DI v4f gload(const AS1 char* base, uint32_t off, int imm) { return *(const AS1 v4f*)(base + (uintptr_t)off + imm); }
DI v4f gload_stream(const AS1 char* base, uint32_t off, int imm) {
#if LOAD_NT
    return __builtin_nontemporal_load((const AS1 v4f*)(base + (uint64_t)off + imm));
#else
    return *(const AS1 v4f*)(base + (uint64_t)off + imm);
#endif
}
DI int skey(uint32_t b) { const int i = (int)b; return i ^ ((i >> 31) & 0x7fffffff); }
DI uint32_t la(const void* p) { return (uint32_t)(uintptr_t)(const __attribute__((address_space(3))) void*)p; }
DI void gt4(uint32_t* m, const v4f& x, float T) {
    asm volatile("v_cmp_lt_f32_e64 %0, %8, %4\n\tv_cmp_lt_f32_e64 %1, %8, %5\n\tv_cmp_lt_f32_e64 %2, %8, %6\n\tv_cmp_lt_f32_e64 %3, %8, %7"
                 : "=&s"(m[0]), "=&s"(m[1]), "=&s"(m[2]), "=&s"(m[3])
                 : "v"(x.x), "v"(x.y), "v"(x.z), "v"(x.w), "s"(T));
}
DI void put4_noexec(const uint32_t* a, const v4f& x, const uint32_t* p) {
    asm volatile(
        "ds_store_2addr_stride64_b32 %0, %4, %8 offset1:" OF1 "\n\t"
        "ds_store_2addr_stride64_b32 %1, %5, %9 offset1:" OF1 "\n\t"
        "ds_store_2addr_stride64_b32 %2, %6, %10 offset1:" OF1 "\n\t"
        "ds_store_2addr_stride64_b32 %3, %7, %11 offset1:" OF1
        :: "v"(a[0]), "v"(a[1]), "v"(a[2]), "v"(a[3]),
           "v"(x.x), "v"(x.y), "v"(x.z), "v"(x.w),
           "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]) : "memory");
}
DI void inc4_noexec(const uint32_t* a, uint32_t one) {
    asm volatile(
        "ds_add_u32 %0, %4\n\tds_add_u32 %1, %4\n\tds_add_u32 %2, %4\n\tds_add_u32 %3, %4"
        :: "v"(a[0]), "v"(a[1]), "v"(a[2]), "v"(a[3]), "v"(one) : "memory");
}
DI void inc1(uint32_t m, uint32_t a, uint32_t one) {
    asm volatile("s_mov_b32 exec_lo, %0\n\tds_add_u32 %1, %2\n\ts_mov_b32 exec_lo, -1" :: "s"(m), "v"(a), "v"(one) : "memory");
}
DI int ldsinc(__shared__ uint32_t* p, int v) {
    int o = 0;
    if (mbc(~0u, 0) == 0) o = (int)__hip_atomic_fetch_add(p, (uint32_t)v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    return RFL(o);
}
DI int sum_nw(const uint32_t* p) {
    const v4u a = *(const v4u*)p;
    int r = (int)RFL(a.x) + (int)RFL(a.y) + (int)RFL(a.z) + (int)RFL(a.w);
    if constexpr (NW == 8) {
        const v4u b = *(const v4u*)(p + 4);
        r += (int)RFL(b.x) + (int)RFL(b.y) + (int)RFL(b.z) + (int)RFL(b.w);
    }
    return r;
}
DI int prefix_nw(const uint32_t* p, int w) {
    const v4u a = *(const v4u*)p;
    int c[NW];
    c[0] = (int)RFL(a.x); c[1] = (int)RFL(a.y); c[2] = (int)RFL(a.z); c[3] = (int)RFL(a.w);
    if constexpr (NW == 8) {
        const v4u b = *(const v4u*)(p + 4);
        c[4] = (int)RFL(b.x); c[5] = (int)RFL(b.y); c[6] = (int)RFL(b.z); c[7] = (int)RFL(b.w);
    }
    int g = 0;
    UNROLL for (int j = 0; j < NW - 1; ++j) if (j < w) g += c[j];
    return g;
}

template <int A, int B> DI void code_at() { if constexpr (A < B) { asm volatile("s_prefetch_inst_pc_rel %0, null, 31" :: "n"(A * 4096)); code_at<A + 1, B>(); } }
template <int N> DI void code_prefetch() { if constexpr (N > 0) { asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); code_at<0, N / 32>(); if constexpr (N % 32 > 0) asm volatile("s_prefetch_inst_pc_rel %0, null, %1" :: "n"(N / 32 * 4096), "n"(N % 32 - 1)); } }

struct Pick { int bin, above, in, sum; };
struct Tot { int c[4]; };
DI Tot totals(__shared__ Lds& s, int w, int l) {
    const int wb = w & 3;
    const v4u a = *(v4u*)&s.h[wb * 256 + l * 4], b = *(v4u*)&s.h[wb * 256 + 128 + l * 4];
    const int t = wadd(a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w);
    if (l == 0 && w < 4) s.s[w] = t;
    bar();
    const v4u p = *(v4u*)&s.s[0];
    return {{(int)RFL(p.x), (int)RFL(p.y), (int)RFL(p.z), (int)RFL(p.w)}};
}
DI Pick find(__shared__ Lds& s, const Tot& q, int need, int tot, int l) {
    const int* const c = q.c; const int sum = c[0] + c[1] + c[2] + c[3];
    int ab = tot < 0 ? 0 : tot - sum, pw = -1; Pick r = {-1, ab, 0, sum};
    if (ab >= need) return r;
    UNROLL for (int j = 3; j >= 0; --j) if (pw < 0) { if (ab + c[j] >= need) pw = j; else ab += c[j]; }
    r.above = ab; if (pw < 0) return r;
    const v4u e = *(v4u*)&s.h[pw * 256 + l * 8], f = *(v4u*)&s.h[pw * 256 + l * 8 + 4];
    const int v[8] = {(int)e.x, (int)e.y, (int)e.z, (int)e.w, (int)f.x, (int)f.y, (int)f.z, (int)f.w};
    const int sm = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
    const int up = ab + c[pw] - wscan(sm, l), hl = __builtin_ctz(ballot(up < need && up + sm >= need) | 0x80000000u);
    int u = __builtin_amdgcn_readlane(up, hl), bin = -1, in = 0;
    UNROLL for (int j = 7; j >= 0; --j) if (bin < 0) { const int qv = __builtin_amdgcn_readlane(v[j], hl); if (u + qv >= need) { bin = pw * 256 + hl * 8 + j; in = qv; } else u += qv; }
    r.bin = bin; r.above = u; r.in = in; return r;
}
DI void hzero(__shared__ Lds& s, int w, int l) {
    const v4u z = {0, 0, 0, 0};
    if constexpr (NW == 8) {
        *(v4u*)&s.h[w * 128 + l * 4] = z;
    } else {
        *(v4u*)&s.h[w * 256 + l * 4] = z;
        *(v4u*)&s.h[w * 256 + 128 + l * 4] = z;
    }
}

#define TS(i) do { if (PART == 2 && l0 == 0) { CB(); a.dbg[((int64_t)row * 8 + w) * 8 + (i)] = __builtin_readsteadycounter(); CB(); } } while (0)

template <int PART> __global__ __launch_bounds__(NW * 32) __attribute__((amdgpu_waves_per_eu(WPE))) void k_topk(Args a) {
    code_prefetch<PFL>();
    __shared__ __align__(256) Lds s;
    const int l0 = threadIdx.x & 31, w = RFL(threadIdx.x >> 5), row = a.rows - 1 - (int)blockIdx.x;
    const int ks = RFL(a.ks[row]), L = RFL(a.ke[row]) - ks;
    AS1 int* const out = (AS1 int*)(uint64_t)(a.out + (int64_t)row * a.ostride);
    if (L <= K) {
        constexpr int E = 16 / NW;
        UNROLL for (int e = 0; e < E; ++e) {
            const int i = w * KW + e * 128 + l0 * 4;
            const v4u v = {(uint32_t)(i < L ? i : -1), (uint32_t)(i + 1 < L ? i + 1 : -1), (uint32_t)(i + 2 < L ? i + 2 : -1), (uint32_t)(i + 3 < L ? i + 3 : -1)};
            *(AS1 v4ua*)(out + i) = v;
        }
        return;
    }
    const float* const x0 = a.x + (int64_t)row * a.stride + ks;
    const AS1 char* const ln = (const AS1 char*)((uint64_t)x0 & ~127ull);
    const int mis = (int)((uint64_t)x0 & 127) >> 2;
    const int END = mis + L, NG = (END + 2047) >> 11, LAST = ((END - 1) & ~3) - 2044;
    constexpr int GS = NW / 4;
    const uint32_t lp0 = (uint32_t)((l0 >> 3) * 128 + (w & 3) * 32 + (l0 & 7) * 4);
    const uint32_t lb = lp0 * 4u;
    const auto from = [&](int g) { const int f = g * 2048; return f < LAST ? f : LAST; };
    TS(0);
    for (int mode = 0; mode < 3; ++mode) {
        v4f b[D][NV];
        const auto load = [&](int j, int g) {
            uint64_t q = (uint64_t)ln + (int64_t)from(g) * 4;
            asm volatile("" : "+s"(q));
            UNROLL for (int v = 0; v < NV; ++v) b[j][v] = gload_stream((const AS1 char*)q, lb, v * 2048);
            SB();
        };
        const int l = hide(l0);
        int g = w >> 2, cnt = 0; float T = -__builtin_inff(); int sh = 22; bool tie_zero = false;
        const int SL = W == 8 && L > 100000 ? 11 : L > 20000 ? 9 : 8;
        constexpr int NS = W == 8 ? 8 : 4;
        v4f sx[NS];
        {
            const uint32_t p0 = (uint32_t)(2 * (w * 32 + l) + 1) * (uint32_t)L >> (SL + 1), sp = (uint32_t)L >> (SL - LW);
            const int gi = (w * 32 + l) >> SLL;
            const uint32_t q0 = (uint32_t)(2 * gi + 1) * (uint32_t)L >> (SL + 1 - SLL), hl = (uint32_t)(END & ~31) - 32;
            const auto at = [&](int e) {
                if (SLL == 0) return gload(ln, (p0 + e * sp + mis) * 4 & ~15u, 0);
                uint32_t q = (q0 + e * sp + mis) & ~31u; q = q < hl ? q : hl;
                const uint32_t sub = (uint32_t)(l & ((1 << SLL) - 1)) + (((uint32_t)(gi + e) * 5 & ((8 >> SLL) - 1)) << SLL);
                return gload(ln, (q + sub * 4) * 4, 0);
            };
            if constexpr (W == 4) { sx[0] = at(0); sx[1] = at(1); if (SL == 9) { sx[2] = at(2); sx[3] = at(3); } }
            else { sx[0] = at(0); if (SL >= 9) sx[1] = at(1); if (SL == 11) UNROLL for (int i = 2; i < NS; ++i) sx[i] = at(i); }
        }
        UNROLL for (int j = 0; j < D; ++j) load(j, g + j * GS);
        hzero(s, w, l);
        if (w == 0) { s.bk[l] = 0; s.bp[l] = 0; if (l == 0) { s.nb = 0; s.full = 0; } }
        bar();
        if (PART == 1) T = a.z;
        else if (mode < 2 && L > 2 * K) {
            const uint32_t one = (uint32_t)hide(1);
            const uint32_t h_base = la(s.h);
            uint32_t dh[4];
            UNROLL for (int c = 0; c < 4; ++c) dh[c] = la(s.dump_h[w][c]) + (uint32_t)l * 4u;
            int zeros = 0;
            const auto add4_prep = [&](const v4f& x, uint32_t* addr) {
                UNROLL for (int c = 0; c < 4; ++c) {
                    const uint32_t bits = __float_as_uint(x[c]);
                    const uint32_t mag = bits & 0x7fffffffu;
                    const uint32_t idx = mag < SB0 ? 0u : (mag - SB0) >> SSH;
                    const uint32_t pos = 512u + (idx > 511u ? 511u : idx);
                    const uint32_t bin = bits >> 31 ? 1023u - pos : pos;
                    uint32_t mz, mv;
                    asm("v_cmp_eq_u32_e64 %0, 0, %2\n\tv_cmp_gt_u32_e64 %1, 0x7f800001, %2" : "=&s"(mz), "=&s"(mv) : "v"(mag));
                    zeros += bcnt(mz);
                    mv &= ~mz;
                    addr[c] = sel(mv, bin * 4u + h_base, dh[c]);
                }
            };
            const auto add_pair = [&](const v4f& x0_, const v4f& x1_) {
                uint32_t aa[8];
                add4_prep(x0_, aa);
                add4_prep(x1_, aa + 4);
                SB();
                inc4_noexec(aa, one);
                inc4_noexec(aa + 4, one);
                SB();
            };
            const auto add_one = [&](const v4f& x0_) {
                uint32_t aa[4];
                add4_prep(x0_, aa);
                SB();
                inc4_noexec(aa, one);
                SB();
            };
            if constexpr (W == 4) {
                add_pair(sx[0], sx[1]);
                if (SL == 9) add_pair(sx[2], sx[3]);
            } else {
                if (SL == 8) { add_one(sx[0]); }
                else {
                    add_pair(sx[0], sx[1]);
                    if (SL == 11) { add_pair(sx[2], sx[3]); add_pair(sx[4], sx[5]); add_pair(sx[6], sx[7]); }
                }
            }
            if (l == 0) s.s2[w] = (uint32_t)zeros;
            bar();
            int sl = SL, Li = L; asm volatile("" : "+s"(sl), "+s"(Li));
            const int S_tot = 4 << sl;
            const float e = (float)K / (float)Li * (float)S_tot;
            const int rank = (int)(e * (mode == 0 ? a.z : 3.f)) + 2;
            const Tot q = totals(s, w, l);
            const int z_tot = sum_nw(s.s2);
            const int n_pos = q.c[2] + q.c[3];                                             // strictly > +0.0f (excl +-0.0f and NaN)
            if (n_pos < rank && n_pos + z_tot >= rank) {
                if (z_tot >= (S_tot >> 4) || n_pos > (int)e) {
                    T = 0.0f; sh = 21; tie_zero = true;                                    // z3 (incl unlucky rows) & z1/zeros skip all 0.0f!
                } else {
                    T = __uint_as_float(0x80000001u); sh = 22;                             // tiny z_tot -> include +-0.0f
                }
            } else {
                const int adj_rank = n_pos >= rank ? rank : (rank - z_tot);                // z_tot sits between bin 511 and bin 512
                const Pick p = find(s, q, adj_rank, -1, l);
                if (p.bin > 0) {
                    if (p.bin == 512) {
                        T = 0.0f; sh = 21; tie_zero = (z_tot >= (S_tot >> 4));             // sh=21 keeps ~0u sentinel >= NB!
                    } else {
                        const uint32_t u = p.bin > 512 ? SB0 + ((uint32_t)(p.bin - 512) << SSH) - 1u
                                                       : 0x80000000u | (SB0 + ((uint32_t)(512 - p.bin) << SSH));
                        T = __uint_as_float(u);
                        const Pick t = find(s, q, (int)(e * TOPF) + 1, -1, l);
                        const int bins = imax(t.bin, p.bin) - p.bin + 1;
                        sh = p.bin == 511 ? 22 : SSH - RB + (bins > 1 ? 32 - __builtin_clz((uint32_t)(bins - 1)) : 0);
                    }
                }
            }
        }
        bsig(); TS(1);
        bool again = false;
        const uint32_t dump_k_a = la(s.dump_k) + (uint32_t)((w * 32 + l0) * 4);
        const uint32_t key_base = la(s.key);
        const uint32_t pos_base = la(s.pos);
        for (int round = 0; round < 16 + (L >> 9); ++round) {
            const uint32_t lp = (uint32_t)hide((int)lp0);
            int g1 = NG; ll_wait_ds(0);
            do {
                UNROLL for (int j = 0; j < D; ++j) {
                    if (g < g1) {
                        const int f = from(g), lo = g ? g * 2048 : mis;
                        uint32_t m[NV][4];
                        UNROLL for (int v = 0; v < NV; ++v) gt4(m[v], b[j][v], T);
                        if (g == 0 || g == NG - 1)
                            UNROLL for (int v = 0; v < NV; ++v) UNROLL for (int c = 0; c < 4; ++c)
                                m[v][c] &= ballot((uint32_t)(f + v * 512 + c - lo) + lp < (uint32_t)(END - lo));
                        const uint32_t any0 = m[0][0] | m[0][1] | m[0][2] | m[0][3];
                        const uint32_t any1 = m[1][0] | m[1][1] | m[1][2] | m[1][3];
                        const uint32_t any2 = m[2][0] | m[2][1] | m[2][2] | m[2][3];
                        const uint32_t any3 = m[3][0] | m[3][1] | m[3][2] | m[3][3];
                        if (any0 | any1 | any2 | any3) {
                            const int s0 = bcnt(m[0][0]) + bcnt(m[0][1]) + bcnt(m[0][2]) + bcnt(m[0][3]);
                            const int s1 = bcnt(m[1][0]) + bcnt(m[1][1]) + bcnt(m[1][2]) + bcnt(m[1][3]);
                            const int s2 = bcnt(m[2][0]) + bcnt(m[2][1]) + bcnt(m[2][2]) + bcnt(m[2][3]);
                            const int s3 = bcnt(m[3][0]) + bcnt(m[3][1]) + bcnt(m[3][2]) + bcnt(m[3][3]);
                            const int base0 = w * CW + cnt;
                            const int total = base0 + (s0 + s1) + (s2 + s3);
                            if (!ABL && total > (w + 1) * CW) {
                                g1 = g;
                            } else {
                                uint32_t q[16], p[16];
                                const uint32_t pb0 = (uint32_t)(f - mis) + lp;
                                const uint32_t pb1 = pb0 + 512u, pb2 = pb0 + 1024u, pb3 = pb0 + 1536u;
                                UNROLL for (int c = 0; c < 4; ++c) {
                                    p[c]      = pb0 + (uint32_t)c;
                                    p[4 + c]  = pb1 + (uint32_t)c;
                                    p[8 + c]  = pb2 + (uint32_t)c;
                                    p[12 + c] = pb3 + (uint32_t)c;
                                }
                                int oo = base0;
                                UNROLL for (int v = 0; v < 4; ++v) {
                                    UNROLL for (int c = 0; c < 4; ++c) {
                                        const uint32_t me = m[v][c];
                                        const uint32_t dst = key_base + ((uint32_t)mbc(me, oo) << 2);
                                        q[v * 4 + c] = sel(me, dst, dump_k_a);
                                        if (v < 3 || c < 3) oo += bcnt(me);
                                    }
                                    if (v < 3) { asm volatile("" : "+s"(oo)); SB(); }
                                }
                                if (ABL != 1) {
                                    SB();
                                    put4_noexec(q + 0,  b[j][0], p + 0);
                                    put4_noexec(q + 4,  b[j][1], p + 4);
                                    put4_noexec(q + 8,  b[j][2], p + 8);
                                    put4_noexec(q + 12, b[j][3], p + 12);
                                    SB();
                                }
                                cnt = (total - w * CW) & (ABL ? 255 : -1);
                            }
                        }
                    }
                    load(j, g + D * GS); g += GS;
                }
            } while (g < g1);
            g = g < g1 ? g : g1;
            if (g < NG && l0 == 0) __hip_atomic_store(&s.full, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            {
            const int l = hide(l0); if (round == 0) TS(2);
            const int epad = (cnt + 127) & ~127;
            uint32_t sa[4];
            UNROLL for (int c = 0; c < 4; ++c) {
                const int i = cnt + l + c * 32;
                sa[c] = sel(ballot(i < epad), key_base + (uint32_t)(w * CW + i) * 4u, dump_k_a);
            }
            bwait();
            hzero(s, w, l);
            asm volatile(
                "ds_store_b32 %0, %4\n\tds_store_b32 %1, %4\n\tds_store_b32 %2, %4\n\tds_store_b32 %3, %4"
                :: "v"(sa[0]), "v"(sa[1]), "v"(sa[2]), "v"(sa[3]), "v"(~0u) : "memory");
            if (l == 0) { s.s[w] = cnt; s.s2[w] = cnt; }
            bar(); if (round == 0) TS(3);
            const bool fin = RFL(s.full) == 0;
            const int n = sum_nw(s.s);
            if (PART == 1 || ABL) {
                const v4u z = {0, 0, 0, 0};
                constexpr int E = 16 / NW;
                UNROLL for (int e = 0; e < E; ++e) *(AS1 v4ua*)(out + w * KW + e * 128 + l * 4) = z;
                break;
            }
            if (fin && n < K) {
                if (round == 0 && tie_zero) {
                    // Underfull exact-zero tie fill (zero provisional global writes):
                    // Scan first E*NW*128 floats (2,560 for W4 / 3,072 for W8, covers >=2,529 valid scores even at mis=31)
                    // into s.h[0..95] (masks) & s.h[128..128+NW-1] (wave totals). Emit ONLY if tot0 >= K-n; else clean mode=2 retry!
                    int wp = w, m0 = mis; asm volatile("" : "+s"(wp), "+s"(m0));
                    constexpr int E = 16 / NW + 1;
                    const int b_start = m0 & ~3, need_z = K - n;
                    int my_z0 = 0;
                    #pragma clang loop unroll(disable)
                    for (int e = 0; e < E; ++e) {
                        const int raw = b_start + (e * NW * 32 + wp * 32 + l) * 4;
                        const v4f zv = raw < END ? gload(ln, (uint32_t)raw * 4u, 0) : v4f{1.f, 1.f, 1.f, 1.f};
                        UNROLL for (int c = 0; c < 4; ++c) {
                            const uint32_t bits = __float_as_uint(zv[c]);
                            const uint32_t m = ballot((uint32_t)(raw + c - m0) < (uint32_t)L && (bits & 0x7fffffffu) == 0u);
                            if (l == 0) s.h[wp * (E * 4) + e * 4 + c] = m;
                            my_z0 += bcnt(m);
                        }
                    }
                    if (l == 0) s.h[128 + wp] = (uint32_t)my_z0;
                    bar();
                    const int tot0 = sum_nw(&s.h[128]);
                    if (tot0 >= need_z) {
                        const int pre0 = prefix_nw(&s.h[128], wp);
                        const int quota0 = need_z - pre0;
                        if (quota0 > 0 && my_z0 > 0) {
                            int base_out = n + pre0, left_z = quota0;
                            #pragma clang loop unroll(disable)
                            for (int e = 0; e < E; ++e) {
                                const int raw = b_start + (e * NW * 32 + wp * 32 + l) * 4;
                                UNROLL for (int c = 0; c < 4; ++c) {
                                    const uint32_t m = s.h[wp * (E * 4) + e * 4 + c];
                                    if (m) {
                                        const int idx = mbc(m, 0);
                                        if (lanes(m) && idx < left_z) out[base_out + idx] = raw + c - m0;
                                        const int bc = bcnt(m); base_out += bc; left_z -= bc;
                                    }
                                }
                            }
                        }
                        const int G = prefix_nw(s.s2, wp);
                        for (int e = 0; e < cnt; e += 128) {
                            const v4u p = *(v4u*)&s.pos[wp * CW + e + l * 4]; AS1 int* const q = out + G + e + l * 4;
                            if (e + 128 <= cnt) *(AS1 v4ua*)q = p;
                            else UNROLL for (int c = 0; c < 4; ++c) if (e + l * 4 + c < cnt) q[c] = (int)p[c];
                        }
                        break;
                    }
                    again = true; mode = 1; break;
                }
                again = true; break;
            }
            const bool cut = n >= K; int won = cnt, lo = 0, need = K, in = n; bool all = true, tie = false; int np = 0;
            if (cut) {
            lo = skey(__float_as_uint(T)); const bool neg = lo < 0;
            const uint32_t one = (uint32_t)hide(1);
            const uint32_t h_base = la(s.h);
            uint32_t dh[4];
            UNROLL for (int c = 0; c < 4; ++c) dh[c] = la(s.dump_h[w][c]) + (uint32_t)l * 4u;
            int tot = n; uint32_t lim = NB;
            const auto keys = [&](int e) {
                v4u k = *(v4u*)&s.key[w * CW + e + l * 4];
                if (neg) UNROLL for (int c = 0; c < 4; ++c) k[c] = (uint32_t)skey(k[c]);
                return k;
            };
            for (int pass = 0; pass < 8; ++pass) {
                if (PART == 2) ++np;
                const bool hot = (pass > 0 || neg || sh > 17) && in * 8 > n;
                if (AGG && hot) {
                    for (int e = 0; e < cnt; e += 128) {
                        const v4u k = keys(e);
                        UNROLL for (int c = 0; c < 4; ++c) {
                            const uint32_t d = (k[c] - (uint32_t)lo) >> sh;
                            uint32_t vm = ballot(d < lim); if (!vm) continue;
                            const uint32_t d0 = (uint32_t)__builtin_amdgcn_readlane((int)d, __builtin_ctz(vm)), hm = ballot(d == d0) & vm;
                            inc1(hm & -hm, d * 4u + h_base, (uint32_t)bcnt(hm));
                            vm &= ~hm;
                            if (vm) inc1(vm, d * 4u + h_base, one);
                        }
                    }
                } else {
                    int e = 0;
                    for (; e + 128 < cnt; e += 256) {
                        v4u k0 = *(v4u*)&s.key[w * CW + e + l * 4];
                        v4u k1 = *(v4u*)&s.key[w * CW + e + 128 + l * 4];
                        if (neg) {
                            UNROLL for (int c = 0; c < 4; ++c) k0[c] = (uint32_t)skey(k0[c]);
                            UNROLL for (int c = 0; c < 4; ++c) k1[c] = (uint32_t)skey(k1[c]);
                        }
                        uint32_t aa[8];
                        UNROLL for (int c = 0; c < 4; ++c) {
                            const uint32_t d = (k0[c] - (uint32_t)lo) >> sh;
                            aa[c] = sel(ballot(d < lim), d * 4u + h_base, dh[c]);
                        }
                        UNROLL for (int c = 0; c < 4; ++c) {
                            const uint32_t d = (k1[c] - (uint32_t)lo) >> sh;
                            aa[4 + c] = sel(ballot(d < lim), d * 4u + h_base, dh[c]);
                        }
                        SB();
                        inc4_noexec(aa, one);
                        inc4_noexec(aa + 4, one);
                        SB();
                    }
                    if (e < cnt) {
                        const v4u k0 = keys(e);
                        uint32_t aa[4];
                        UNROLL for (int c = 0; c < 4; ++c) {
                            const uint32_t d = (k0[c] - (uint32_t)lo) >> sh;
                            aa[c] = sel(ballot(d < lim), d * 4u + h_base, dh[c]);
                        }
                        SB();
                        inc4_noexec(aa, one);
                        SB();
                    }
                }
                bar();
                const Tot q = totals(s, w, l);
                const Pick p = find(s, q, need, tot, l);
                if (p.bin < 0) { lo = (int)((uint32_t)lo + ((uint32_t)NB << sh)); tot = p.above; sh = 21; lim = NB; }
                else {
                    lo = (int)((uint32_t)lo + ((uint32_t)p.bin << sh)); need -= p.above; in = p.in; tot = -1;
                    if (need == in || sh == 0 || (fin && in <= 32)) break;
                    if (ZC && in > 64 && lo <= 0 && (int)((uint32_t)lo + (1u << sh) - 1u) >= 0 && sh < 31) {
                        int z = 0, u = 0; const int hi = (int)((uint32_t)lo + (1u << sh) - 1u);
                        for (int e = 0; e < cnt; e += 128) {
                            const v4u k = keys(e);
                            UNROLL for (int c = 0; c < 4; ++c) { z += bcnt(ballot(k[c] == 0)); u += bcnt(ballot((int)k[c] > 0 && (int)k[c] <= hi)); }
                        }
                        bar(); if (l == 0) s.s[w] = (uint32_t)z << 16 | (uint32_t)u; bar();
                        const uint32_t zu = (uint32_t)sum_nw(s.s); const int za = zu >> 16, ua = zu & 0xffff;
                        if (ua < need && need <= ua + za) { lo = 0; sh = 0; need -= ua; in = za; break; }
                    }
                    const int s2 = sh > RB ? sh - RB : 0; lim = 1u << (sh - s2); sh = s2;
                }
                bar(); hzero(s, w, l); bar();
            }
            all = need == in; tie = !all && sh == 0;
            const int kw = all ? lo - 1 : (int)((uint32_t)lo + (1u << sh) - 1u);
            int quota = 0, seen = 0;
            if (tie) {
                int q = 0;
                for (int e = 0; e < cnt; e += 128) {
                    const v4u k = keys(e);
                    UNROLL for (int c = 0; c < 4; ++c) q += bcnt(ballot((int)k[c] == lo));
                }
                bar(); if (l == 0) s.s[w] = q; bar();
                quota = need - prefix_nw(s.s, w);
            }
            // No barrier needed here: compaction reads wave-private key/pos and writes s.s2[w], leaving s.s[] untouched.
            const uint32_t dump_p_a = la(s.dump_p) + (uint32_t)((w * 32 + l) * 4);
            int o = w * CW;
            for (int e = 0; e < cnt; e += 128) {
                v4u k = *(v4u*)&s.key[w * CW + e + l * 4];
                const v4u p = *(v4u*)&s.pos[w * CW + e + l * 4];
                if (neg) UNROLL for (int c = 0; c < 4; ++c) k[c] = (uint32_t)skey(k[c]);
                uint32_t m[4];
                UNROLL for (int c = 0; c < 4; ++c) m[c] = ballot((int)k[c] > kw);
                if (!all) {
                    uint32_t t[4];
                    UNROLL for (int c = 0; c < 4; ++c) t[c] = ballot((int)k[c] >= lo) & ~m[c];
                    if (t[0] | t[1] | t[2] | t[3]) {
                        UNROLL for (int c = 0; c < 4; ++c) if (t[c]) {
                            if (tie) { m[c] |= ballot(lanes(t[c]) && mbc(t[c], seen) < quota); seen += bcnt(t[c]); }
                            else { const int i = ldsinc(&s.nb, bcnt(t[c])); if (lanes(t[c])) { const int q = mbc(t[c], i) & 31; s.bk[q] = k[c]; s.bp[q] = p[c]; } }
                        }
                    }
                }
                const int c0 = bcnt(m[0]), c1 = bcnt(m[1]), c2 = bcnt(m[2]), c3 = bcnt(m[3]);
                const int o0 = o, o1 = o0 + c0, o2 = o1 + c1, o3 = o2 + c2;
                o = o3 + c3;
                if (fin) {
                    uint32_t qp[4];
                    qp[0] = sel(m[0], pos_base + ((uint32_t)mbc(m[0], o0) << 2), dump_p_a);
                    qp[1] = sel(m[1], pos_base + ((uint32_t)mbc(m[1], o1) << 2), dump_p_a);
                    qp[2] = sel(m[2], pos_base + ((uint32_t)mbc(m[2], o2) << 2), dump_p_a);
                    qp[3] = sel(m[3], pos_base + ((uint32_t)mbc(m[3], o3) << 2), dump_p_a);
                    SB();
                    asm volatile(
                        "ds_store_b32 %0, %4\n\tds_store_b32 %1, %5\n\tds_store_b32 %2, %6\n\tds_store_b32 %3, %7"
                        :: "v"(qp[0]), "v"(qp[1]), "v"(qp[2]), "v"(qp[3]),
                           "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]) : "memory");
                    SB();
                } else {
                    uint32_t qk[4];
                    qk[0] = sel(m[0], key_base + ((uint32_t)mbc(m[0], o0) << 2), dump_k_a);
                    qk[1] = sel(m[1], key_base + ((uint32_t)mbc(m[1], o1) << 2), dump_k_a);
                    qk[2] = sel(m[2], key_base + ((uint32_t)mbc(m[2], o2) << 2), dump_k_a);
                    qk[3] = sel(m[3], key_base + ((uint32_t)mbc(m[3], o3) << 2), dump_k_a);
                    v4f kv;
                    UNROLL for (int c = 0; c < 4; ++c) kv[c] = __uint_as_float(neg ? (uint32_t)skey(k[c]) : k[c]);
                    uint32_t pv[4] = {p[0], p[1], p[2], p[3]};
                    SB();
                    put4_noexec(qk, kv, pv);
                    SB();
                }
            }
            won = o - w * CW; if (l == 0) s.s2[w] = won; bar(); if (fin) TS(4);
            }
            const int G = prefix_nw(s.s2, w);
            if (fin) {
                for (int e = 0; e < won; e += 128) {
                    const v4u p = *(v4u*)&s.pos[w * CW + e + l * 4]; AS1 int* const q = out + G + e + l * 4;
                    if (e + 128 <= won) *(AS1 v4ua*)q = p;
                    else UNROLL for (int c = 0; c < 4; ++c) if (e + l * 4 + c < won) q[c] = (int)p[c];
                }
                if (!all && !tie && w == 0) {
                    const uint32_t r = s.bk[l] - (uint32_t)lo, p = s.bp[l];
                    uint32_t act = in >= 32 ? ~0u : (1u << in) - 1u, sel_m = 0; int nd = need;
                    for (int bit = sh - 1; bit >= 0 && nd < bcnt(act); --bit) {
                        const uint32_t t = ballot(r >> bit & 1) & act; const int c = bcnt(t);
                        if (nd <= c) act = t; else { nd -= c; sel_m |= t; act &= ~t; }
                    }
                    for (int bit = 23; bit >= 0 && nd < bcnt(act); --bit) {
                        const uint32_t t = ballot(!(p >> bit & 1)) & act; const int c = bcnt(t);
                        if (nd <= c) act = t; else { nd -= c; sel_m |= t; act &= ~t; }
                    }
                    sel_m |= act; if (lanes(sel_m)) out[K - need + mbc(sel_m, 0)] = (int)p;
                }
                TS(5);
                if (PART == 2 && l0 == 0) {
                    a.dbg[((int64_t)row * 8 + w) * 8 + 6] = (uint64_t)round | (uint64_t)mode << 8 | (uint64_t)np << 16 | (uint64_t)(uint32_t)n << 32;
                    a.dbg[((int64_t)row * 8 + w) * 8 + 7] = (uint64_t)(uint32_t)in | (uint64_t)sh << 32;
                }
                break;
            }
            // ---- a list was full: rebalance up to K winners, KW per wave ----
            {
                constexpr int E = KW / 32;
                uint32_t kk[E], pp[E];
                const v4u q = *(v4u*)&s.s2[0];
                int first[NW];
                first[0] = 0; first[1] = (int)RFL(q.x); first[2] = first[1] + (int)RFL(q.y); first[3] = first[2] + (int)RFL(q.z);
                if constexpr (NW == 8) {
                    const v4u r = *(v4u*)&s.s2[4];
                    first[4] = first[3] + (int)RFL(q.w);
                    first[5] = first[4] + (int)RFL(r.x);
                    first[6] = first[5] + (int)RFL(r.y);
                    first[7] = first[6] + (int)RFL(r.z);
                }
                UNROLL for (int e = 0; e < E; ++e) {
                    const int i = w * KW + e * 32 + l;
                    int f = i;
                    UNROLL for (int j = 1; j < NW; ++j) f = i >= first[j] ? j * CW + i - first[j] : f;
                    f = f < NW * CW ? f : NW * CW - 1;
                    kk[e] = s.key[f]; pp[e] = s.pos[f];
                }
                bar();
                UNROLL for (int e = 0; e < E; ++e) { s.key[w * CW + e * 32 + l] = kk[e]; s.pos[w * CW + e * 32 + l] = pp[e]; }
                const int c = (cut ? K : n) - w * KW; cnt = c < 0 ? 0 : c < KW ? c : KW;
            }
            if (cut) { T = __int_as_float(skey((uint32_t)(all ? lo - 1 : lo))); sh = lo > 0 ? PCS : (all ? 22 : 21); }
            if (w == 0 && l == 0) { s.nb = 0; s.full = 0; }
            bar();
            if (round + 1 < 16 + (L >> 9)) {
                bsig();
                UNROLL for (int j = 0; j < D; ++j) load(j, g + j * GS);
            }
            }
        }
        if (!again) return;
        ll_wait_load(0); bar();
    }
    // ---- fewer than K scores > -inf: the lists, then -inf, then NaN ----
    const int l = l0;
    const AS1 float* const xf = (const AS1 float*)ln + mis;
    const int won = RFL(s.s2[w]), G = prefix_nw(s.s2, w), n = sum_nw(s.s2);
    UNROLL for (int e = 0; e < CW / 32; ++e) if (e * 32 + l < won) out[G + e * 32 + l] = (int)s.pos[w * CW + e * 32 + l];
    bar(); if (w == 0 && l == 0) s.nb = n;
    for (int kind = 0; kind < 2; ++kind) {
        bar();
        for (int p = w * 32; p < L; p += NW * 32) {
            const int i = p + l; bool hit = false;
            if (i < L) { const float v = xf[i]; hit = kind ? v != v : v == -__builtin_inff(); }
            const uint32_t m = ballot(hit); if (!m) continue;
            const int o = ldsinc(&s.nb, bcnt(m));
            if (hit && mbc(m, o) < K) out[mbc(m, o)] = i;
            if (o >= K) break;
        }
    }
}

extern "C" void launch_topk(int part, const Args* a, hipStream_t st) {
    const dim3 g(a->rows), b(NW * 32);
    if (part == 0) k_topk<0><<<g, b, 0, st>>>(*a);
#ifdef STAMPS
    if (part == 2) k_topk<2><<<g, b, 0, st>>>(*a);
#endif
}
