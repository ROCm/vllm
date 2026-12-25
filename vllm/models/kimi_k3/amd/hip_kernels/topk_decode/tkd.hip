// DSA decode top-2048 for gfx1250. Row r: the 2048 largest of its first L scores, ids ascending, scores beside them. NaN is largest, -0 < +0, equal scores: smallest id first.
// One workgroup of 16 waves per row. No exchange between workgroups, no polling, no state on the device.
//   1. Loads: every lane takes 16 B out of each block of 2048 scores. The first SPEC blocks are requested before L is known. The LDS is cleared during that time.
//   2. T: histogram of a sample (short rows: from the registers, long rows: 1024 places of 4 scores, requested with the row). About K + 5 sigma scores of the row are >= T.
//   3. Stream: scores >= T (and NaN) go into the list of the wave: (score, place). No barrier, no atomic operation.
//   4. Choice: histogram of the lists between T and the largest sample gives the bin of the K-th key. Keys above the bin win, the few keys in the bin are ranked directly.
//      Crowded bin (equal scores): histogram on the key bits, then on the place.
//   5. Order: the winners set bits in a bitmap over the row, prefix sums of its words give each winner its place in the output.
// A list is full: all waves go back to the first block F that did not fit. The K best of blocks 0..F-1 stay, T becomes the next float above the K-th score, the stream goes on from F.
// Fewer than K scores >= T: the row runs again with T = -inf. Both cost time, never correctness. Every loop has a limit that does not depend on what stands in the LDS.
#include <stdint.h>
constexpr int K = 2048, NW = 16, NG = NW * 32, BK = NG * 4;                                // K, waves, lanes, scores per block
#ifndef SPEC
#define SPEC 8
#endif
#ifndef PRE
#define PRE 8
#endif
#ifndef RB
#define RB 8
#endif
#ifndef LSM
#define LSM 6144                                                                           // rows up to this length: all scores are candidates
#endif
constexpr int NB = 2048, CW = 1024, GM = 128;                                              // bins, list entries per wave, keys that are ranked directly
// LDS, byte addresses. The bitmap comes last, its size depends on the width: 8192 B (1024 words of bits, each with its prefix sum) per 32768 scores
enum : uint32_t { A_MM = 0, A_MM2 = 128, A_PS = 256, A_FW = 320, A_PC = 384, A_PB = 448, A_KM = 512, A_KX = 640, A_PR = 768, A_GN = 832, A_GK = 1024, A_GP = A_GK + GM * 4, A_HS = A_GP + GM * 4, A_HC = A_HS + NB * 4, A_ST = A_HS, A_LST = A_HC + NB * 4, A_BM = A_LST + NW * CW * 8 };
constexpr float INF = __builtin_inff(), QNAN = __builtin_nanf("");
#ifdef EMU
#include "emu.h"
#else
#include <hip/hip_runtime.h>
#define DI __device__ __forceinline__
#define KERNEL __global__ __launch_bounds__(NG)
#define UNROLL _Pragma("unroll")
#define CB() asm volatile("" ::: "memory")
#define SB() __builtin_amdgcn_sched_barrier(0)
#define STAT(i, v) ((void)0)
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef unsigned v2u __attribute__((ext_vector_type(2)));
typedef __amdgpu_buffer_rsrc_t Rsrc;
#define AS3 __attribute__((address_space(3)))
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-inline"
__device__ void ll_wait_ds(short) __asm("llvm.amdgcn.s.wait.dscnt");
#pragma clang diagnostic pop
DI void bar() { CB(); ll_wait_ds(0); __builtin_amdgcn_s_barrier_signal(-1); __builtin_amdgcn_s_barrier_wait(-1); CB(); }      // global loads stay in flight across it
DI int rfl(int v) { return __builtin_amdgcn_readfirstlane(v); }
DI float rfl(float v) { return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v))); }
DI int rlane(int v, int i) { return __builtin_amdgcn_readlane(v, i); }
DI uint32_t ballot(bool b) { return __builtin_amdgcn_ballot_w32(b); }
DI int mbc(uint32_t m, int base) { return __builtin_amdgcn_mbcnt_lo(m, base); }
DI int bcnt(uint32_t m) { return __builtin_popcount(m); }
DI int hide(int v) { asm volatile("" : "+v"(v)); return v; }
DI int hides(int v) { asm volatile("" : "+s"(v)); return v; }
DI void wait_ds() { ll_wait_ds(0); }
template <int C> DI int xm(int v) { return __builtin_amdgcn_mov_dpp(v, 0x160 + C, 0xf, 0xf, true); }                             // the value of lane l ^ C
template <int C> DI int dpp(int old, int v) { return __builtin_amdgcn_update_dpp(old, v, C, 0xf, 0xf, false); }
DI int px16(int v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false); }
DI int px16l(int v) { return __builtin_amdgcn_permlanex16(v, v, -1, -1, false, false); }
DI int lut16(int t, int i) { return __builtin_amdgcn_permlane16_var(t, t, i, false, false); }                                  // t of lane i of my half wave
DI Rsrc mkr(const void* p, uint32_t bytes) { return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), 0, bytes, 0x31004000u); }
DI v4u bld(Rsrc r, uint32_t off) { return __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 0); }                          // 0 behind the end
// All lanes on or off for the loads that follow. A load without active lanes costs one cycle and no traffic. No branch around loads: the compiler counts loads in flight, and behind a branch it waits for too many
DI void lanes_on(bool on) { SB(); asm volatile("s_mov_b32 exec_lo, %0" :: "s"(on ? ~0u : 0u) : "memory"); SB(); }
DI void gst4(void* p, v4u v) { typedef v4u v4ua __attribute__((aligned(4))); *(__attribute__((address_space(1))) v4ua*)p = v; }
DI v4u ld4(uint32_t a) { return *(AS3 v4u*)a; }
DI v2u ld2(uint32_t a) { return *(AS3 v2u*)a; }
DI uint32_t ld1(uint32_t a) { return *(AS3 uint32_t*)a; }
DI void wr4(uint32_t a, v4u v) { *(AS3 v4u*)a = v; }
DI void wr2(uint32_t a, v2u v) { *(AS3 v2u*)a = v; }
DI void wr1(uint32_t a, uint32_t v) { *(AS3 uint32_t*)a = v; }
DI uint32_t fadd1(uint32_t a, uint32_t v) { return __hip_atomic_fetch_add((AS3 uint32_t*)a, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
// Lanes with !(x < T), so NaN is in. Not a plain compare: the compiler would move it up to the load and wait there
DI void ge4(uint32_t* m, v4u x, float T) { asm volatile("v_cmp_ngt_f32_e64 %0, %8, %4\n\tv_cmp_ngt_f32_e64 %1, %8, %5\n\tv_cmp_ngt_f32_e64 %2, %8, %6\n\tv_cmp_ngt_f32_e64 %3, %8, %7" : "=&s"(m[0]), "=&s"(m[1]), "=&s"(m[2]), "=&s"(m[3]) : "v"((uint32_t)x.x), "v"((uint32_t)x.y), "v"((uint32_t)x.z), "v"((uint32_t)x.w), "s"(T)); }
// Masked LDS operations without branches. All 32 lanes are active around them.
DI void put4(const uint32_t* m, const uint32_t* a, v4u x, const uint32_t* p) {             // (score, place) of the lanes m[c] at byte address a[c], the place 4096 B behind the score
    asm volatile("s_mov_b32 exec_lo, %0\n\tds_store_2addr_stride64_b32 %4, %8, %12 offset1:16\n\ts_mov_b32 exec_lo, %1\n\tds_store_2addr_stride64_b32 %5, %9, %13 offset1:16\n\t"
                 "s_mov_b32 exec_lo, %2\n\tds_store_2addr_stride64_b32 %6, %10, %14 offset1:16\n\ts_mov_b32 exec_lo, %3\n\tds_store_2addr_stride64_b32 %7, %11, %15 offset1:16\n\ts_mov_b32 exec_lo, -1"
                 :: "s"(m[0]), "s"(m[1]), "s"(m[2]), "s"(m[3]), "v"(a[0]), "v"(a[1]), "v"(a[2]), "v"(a[3]), "v"((uint32_t)x.x), "v"((uint32_t)x.y), "v"((uint32_t)x.z), "v"((uint32_t)x.w), "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]) : "memory"); }
DI void st1(uint32_t m, uint32_t a, uint32_t v) { asm volatile("s_mov_b32 exec_lo, %0\n\tds_store_b32 %1, %2\n\ts_mov_b32 exec_lo, -1" :: "s"(m), "v"(a), "v"(v) : "memory"); }
DI void st2k(uint32_t m, uint32_t a, uint32_t v, uint32_t u) { asm volatile("s_mov_b32 exec_lo, %0\n\tds_store_2addr_stride64_b32 %1, %2, %3 offset1:32\n\ts_mov_b32 exec_lo, -1" :: "s"(m), "v"(a), "v"(v), "v"(u) : "memory"); }      // the second word 8192 B behind
DI void st2(uint32_t m, uint32_t a, uint32_t v, uint32_t u) { asm volatile("s_mov_b32 exec_lo, %0\n\tds_store_2addr_b32 %1, %2, %3 offset1:1\n\ts_mov_b32 exec_lo, -1" :: "s"(m), "v"(a), "v"(v), "v"(u) : "memory"); }
template <int OF> DI void inc1(uint32_t m, uint32_t a, uint32_t v) { asm volatile("s_mov_b32 exec_lo, %0\n\tds_add_u32 %1, %2 offset:%3\n\ts_mov_b32 exec_lo, -1" :: "s"(m), "v"(a), "v"(v), "i"(OF) : "memory"); }
DI void or1(uint32_t m, uint32_t a, uint32_t v) { asm volatile("s_mov_b32 exec_lo, %0\n\tds_or_b32 %1, %2\n\ts_mov_b32 exec_lo, -1" :: "s"(m), "v"(a), "v"(v) : "memory"); }
DI float fsqrt(float x) { return __builtin_amdgcn_sqrtf(x); }
DI float frcp(float x) { return __builtin_amdgcn_rcpf(x); }
DI int cvt(float y) { int r; asm("v_cvt_u32_f32_e32 %0, %1" : "=v"(r) : "v"(y)); return r; }                                      // below 0: 0
#define LANE_ID (threadIdx.x & 31)
#define WAVE_ID (threadIdx.x >> 5)
#define ROW_ID blockIdx.x
#endif
#ifndef PFL
#define PFL 0
#endif
#ifndef EMU
// Loads PFL lines of 128 B of the code behind this point, so that the kernel does not wait for its code when other kernels ran in between. It must not reach past the end of the kernel (pflines.py checks it).
template <int A, int B> DI void code_at() { if constexpr (A < B) { asm volatile("s_prefetch_inst_pc_rel %0, null, 31" :: "n"(A * 4096)); code_at<A + 1, B>(); } }
template <int N> DI void code_prefetch() {
    if constexpr (N > 0) { asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); code_at<0, N / 32>(); if constexpr (N % 32 > 0) asm volatile("s_prefetch_inst_pc_rel %0, null, %1" :: "n"(N / 32 * 4096), "n"(N % 32 - 1)); }
}
#else
template <int N> DI void code_prefetch() {}
#endif
DI float asf(uint32_t b) { return __builtin_bit_cast(float, b); }
DI uint32_t asu(float f) { return __builtin_bit_cast(uint32_t, f); }
DI uint32_t okey(uint32_t b) { return (b & 0x7fffffff) > 0x7f800000 ? ~0u : b ^ ((uint32_t)((int)b >> 31) | 0x80000000u); }        // order key: -inf .. -0 < +0 .. +inf < NaN (all equal)
DI uint32_t unkey(uint32_t k) { return k >> 31 ? k ^ 0x80000000u : ~k; }
// reductions: all 32 lanes, or 16 values that stand in both halves of the wave
template <class F> DI int red16(int v, F f) { v = f(v, xm<1>(v)); v = f(v, xm<2>(v)); v = f(v, xm<4>(v)); return f(v, xm<8>(v)); }
template <class F> DI int red32(int v, F f) { v = red16(v, f); return f(v, px16(v)); }
DI int iadd(int a, int b) { return a + b; }
DI int imin(int a, int b) { return a < b ? a : b; }
DI int umin(int a, int b) { return (uint32_t)a < (uint32_t)b ? a : b; }
DI int umax(int a, int b) { return (uint32_t)a > (uint32_t)b ? a : b; }
DI int fmn(int a, int b) { return (int)asu(__builtin_fminf(asf(a), asf(b))); }
DI int fmx(int a, int b) { return (int)asu(__builtin_fmaxf(asf(a), asf(b))); }
DI int scan16(int v) { v += dpp<0x111>(0, v); v += dpp<0x112>(0, v); v += dpp<0x114>(0, v); return v + dpp<0x118>(0, v); }       // sum over the lanes 0..l of my half
DI int scan32(int v, int l) { v = scan16(v); const int c = px16l(v); return l >= 16 ? v + c : v; }

// tie-bitmap shortcut: select first K-positives unset bits in A_BM[0..63] on wave 0.
struct TiePair { uint32_t x, y; int left; };
DI TiePair first_bits(uint32_t x, uint32_t y, int need, int l) {
    const int a = bcnt(x), n = a + bcnt(y), end = scan32(n, l), begin = end - n, total = rlane(end, 31);
    if (need >= total) return {x, y, need - total};
    if (need <= 0) return {0u, 0u, 0};
    const int owner = __builtin_ctz(ballot(begin < need && end >= need) | 0x80000000u);
    const uint32_t z = need <= begin + a ? x : y;
    const int pre = need <= begin + a ? begin : begin + a;
    const uint32_t word = (uint32_t)rlane((int)z, owner);
    const int rem = need - rlane(pre, owner);
    const uint32_t keep = word & ballot(mbc(word, 0) < rem);
    return {begin >= need ? 0u : begin + a >= need ? keep : x, begin + a >= need ? 0u : end >= need ? keep : y, 0};
}
DI TiePair relu2048(uint32_t x, uint32_t y, int positives, int l) {
    const TiePair r = first_bits(~x, ~y, K - positives, l);
    return {x | r.x, y | r.y, r.left};
}

struct Pick { int bin, above, in, tot; };
// bin of the need-th entry from the top, `above` entries lie in higher bins, `in` in this one. bin -1: fewer than need entries. ps: 16 words for the sums of the waves
DI Pick pick(uint32_t h, uint32_t ps, int need, int w, int l) {
    const v4u a = ld4(h + w * 512 + l * 16); const int t = red32((int)(a.x + a.y + a.z + a.w), iadd); st1(1, ps + w * 4, t);
    bar();
    const int p = (int)ld1(ps + (l & 15) * 4), in = scan16(p), tot = rlane(in, 15), dn = tot - in + p; Pick r = {-1, 0, 0, tot}; if (tot < need) return r;      // dn: entries in this quarter and above
    const int pw = __builtin_ctz(ballot(dn - p < need) & ballot(dn >= need)), A = rlane(dn, pw);
    const v4u e = ld4(h + pw * 512 + l * 16); const int sm = (int)(e.x + e.y + e.z + e.w), up = A - scan32(sm, l), hl = __builtin_ctz(ballot(up < need) & ballot(up + sm >= need));
    const int u3 = rlane(up, hl), e3 = rlane((int)e.w, hl), e2 = rlane((int)e.z, hl), e1 = rlane((int)e.y, hl), e0 = rlane((int)e.x, hl), u2 = u3 + e3, u1 = u2 + e2, u0 = u1 + e1; int j = 0, u = u0, q = e0;
    if (u0 >= need) { j = 1; u = u1; q = e1; } if (u1 >= need) { j = 2; u = u2; q = e2; } if (u2 >= need) { j = 3; u = u3; q = e3; }
    r.bin = pw * 128 + hl * 4 + j; r.in = q; r.above = u; return r;
}
DI float bscale(float lo, float hi) { return __builtin_fminf(__builtin_fmaxf((float)NB * frcp(hi - lo), 1e-30f), 3e38f); }         // bins per unit. Never 0 or inf: the order of the bins stays right for +-inf, NaN and equal scores
DI int fbin(uint32_t b, float of, float sc) { return cvt(__builtin_fminf(__builtin_fmaf(asf(b), sc, of), (float)(NB - 1))); }       // of = -lo * sc. Never falls when the score rises, NaN in the last bin

KERNEL void k_tkd(const float* x, const int* seq, int* out, float* val, int stride, int ostride, int vstride, int width, int nn, float zs, float zl) {
    code_prefetch<PFL>();
    const int l0 = LANE_ID, w = rfl((int)WAVE_ID), row = (int)ROW_ID; int l = l0, g = w * 32 + l;
    int q = row, md = 0; if (nn > 1) { q = row / nn; md = row - q * nn; }
    const int64_t L64 = (int64_t)seq[q] - nn + md + 1; int L = L64 < 0 ? 0 : L64 > width ? width : (int)L64;
    const float* const xr = x + (int64_t)row * stride; const Rsrc r0 = mkr(xr, ((uint32_t)width * 4 + 15) & ~15u);
    const uint32_t lo16 = w * 512 + l0 * 16; v4u v[RB];                                     // v[b]: scores b * 2048 + w * 128 + l * 4 + 0..3
    UNROLL for (int b = 0; b < SPEC; ++b) { v[b] = bld(r0, lo16 + b * 8192); SB(); }
    const auto blocks = [&](Rsrc r, uint32_t at, int b0, int b1, int n) {      // blocks b0 .. b1 - 1, in groups of up to 8 that are skipped when the row (n blocks) ends in front of them
        UNROLL for (int b = b0; b < b1; ++b) { if (b == b0 || (b & 7) == 0) lanes_on(n > b); v[b] = bld(r, at + b * 8192); SB(); } lanes_on(true); };
    // ---- during the latency: clear the LDS ----
    { const v4u f4 = {~0u, ~0u, ~0u, ~0u}; const uint32_t at = A_LST + w * 8192 + l * 16; UNROLL for (int e = 0; e < CW / 128; ++e) wr4(at + CW * 4 + e * 512, f4); }      // free places of the list: a place behind the row
    const v4u z4 = {0, 0, 0, 0}; wr4(A_HS + g * 16, z4); wr4(A_HC + g * 16, z4); wr4(A_BM + g * 16, z4); if (g == 0) wr1(A_GN, 0);
    L = rfl(L);
    if (L <= K) {
        v4u o, u; UNROLL for (int j = 0; j < 4; ++j) { const int i = g * 4 + j; o[j] = i < L ? (uint32_t)i : ~0u; const uint32_t t = v[0][j]; u[j] = i < L ? t : 0xff800000u; }
        gst4(out + (int64_t)row * ostride + g * 4, o); if (val) gst4(val + (int64_t)row * vstride + g * 4, u);
        return;
    }
    const int nb = (L + BK - 1) / BK, W = (L >> 5) + 1, lgU = W > 1024 ? 32 - __builtin_clz((uint32_t)(W - 1) >> 10) : 0;      // blocks, words of the bitmap (the bit of place L is in it, and stays 0), log2 of the pairs of words per lane
    for (int u = 1; u < 1 << lgU; ++u) wr4(A_BM + u * 8192 + g * 16, z4);
    // ---- sample ----
    const bool lng = nb > SPEC; const Rsrc r1 = mkr(xr, ((uint32_t)L * 4 + 15) & ~15u); uint32_t s[SPEC]; int S;
    const uint32_t p0 = (uint32_t)hide((int)(((uint32_t)(2 * g + 1) * (uint32_t)L >> 11 & ~3u) * 4)), p1 = (uint32_t)hide((int)(((uint32_t)(2 * (g + NG) + 1) * (uint32_t)L >> 11 & ~3u) * 4));      // byte offsets
    lanes_on(lng); const v4u q0 = bld(r1, p0); SB(); const v4u q1 = bld(r1, p1); SB(); blocks(r1, lo16, SPEC, PRE, nb);        // the sample comes before the row
    if (lng) {
        UNROLL for (int c = 0; c < 4; ++c) { s[c] = q0[c]; s[4 + c] = q1[c]; } UNROLL for (int c = 8; c < SPEC; ++c) s[c] = asu(QNAN);
        S = 8 * NG;
    } else {
        UNROLL for (int b = 0; b < SPEC; ++b) { const uint32_t t = v[b][b & 3]; s[b] = b * BK + w * 128 + l * 4 + (b & 3) < L ? t : asu(QNAN); }
        const int rem = (L - (nb - 1) * BK - ((nb - 1) & 3) + 3) >> 2; S = (nb - 1) * NG + (rem < NG ? rem : NG);
    }
    float lo, hi;
    { int a = (int)s[0], z = a; UNROLL for (int e = 1; e < SPEC; ++e) { a = fmn(a, (int)s[e]); z = fmx(z, (int)s[e]); } a = red32(a, fmn); z = red32(z, fmx);
      st2(1, A_MM + w * 8, a, z); bar();
      const v2u t = ld2(A_MM + (l & 15) * 8); lo = rfl(asf(red16((int)t.x, fmn))); hi = rfl(asf(red16((int)t.y, fmx)));
      if (__builtin_expect(!(hi - lo < 3e38f), 0)) {                                       // NaN or inf in the sample: the range of the finite ones
          int a = asu(QNAN), z = a; UNROLL for (int e = 0; e < SPEC; ++e) { const int t = (s[e] & 0x7f800000) == 0x7f800000 ? (int)asu(QNAN) : (int)s[e]; a = fmn(a, t); z = fmx(z, t); } a = red32(a, fmn); z = red32(z, fmx);
          st2(1, A_MM2 + w * 8, a, z); bar();
          const v2u t = ld2(A_MM2 + (l & 15) * 8); lo = rfl(asf(red16((int)t.x, fmn))); hi = rfl(asf(red16((int)t.y, fmx))); if (!(lo <= hi)) lo = hi = 0; } }
    // ---- T ----
    const float sc0 = rfl(bscale(lo, hi)), of0 = -lo * sc0; float T = -INF, bsc = sc0, bof = of0;                                     // bins of the candidates
    const auto bins = [&](float t) { bsc = rfl(bscale(t, hi)); bof = -t * bsc; };
    if (L > LSM) {
        const float pv = lo < 0 && hi > 0 ? 0.f : lo; const uint32_t one = hide(1);          // the likely ties, zero or the smallest score, are not counted: many additions to one bin run one after the other
        UNROLL for (int e = 0; e < SPEC; ++e) inc1<A_HS>(ballot((s[e] & 0x7fffffffu) <= 0x7f800000u) & ballot(asf(s[e]) != pv), fbin(s[e], of0, sc0) << 2, one);      // not islessgreater: inside ballot the compiler makes v_cmp_neq of it, true for NaN
        bar();
        const float lam = (float)K * (float)S * frcp((float)L); const int m1 = imin((int)(lam + (lng ? zl : zs) * fsqrt(lam)) + 2, S - 1), m = rfl(m1 < 1 ? 1 : m1); const Pick p = pick(A_HS, A_PS, m, w, l);
        const int bz = rfl(fbin(asu(pv), of0, sc0)); if (p.bin > bz) T = rfl(lo + ((float)p.bin - 0.0625f) * ((hi - lo) * (1.f / NB)));
        else if (pv == lo && (p.tot > (int)lam || (lo == 0.f && S - p.tot >= (S >> 2)))) { const uint32_t k = okey(asu(lo == 0.f ? 0.f : lo)); T = rfl(asf(unkey(k < 0xff800000u ? k + 1u : k))); }      // large +0 floor -> T = next above +0 even if sample expects <K above it; underfull hits relu2048 shortcut
        else if (S - p.tot >= m || p.bin < 0) T = pv; else if (p.bin > 0) T = rfl(lo + ((float)p.bin - 0.0625f) * ((hi - lo) * (1.f / NB))); else T = lo;
        if (!(__builtin_fabsf(T) < 3e38f)) T = -INF; else bins(T);
    }
    blocks(r1, lo16, PRE, RB, nb);
    // ---- stream, choice, order. More than one round only after a full list or a T that was too high ----
    const int c0 = (int)(A_LST >> 2) + w * 2 * CW; int cnt = c0, seg = 0;                   // list slots in words, first block in the registers
    const auto each = [&](auto f) { for (int e = c0; e < cnt; e += 128) { const uint32_t at = (uint32_t)e * 4 + l * 16; const v4u a = ld4(at), p = ld4(at + CW * 4); UNROLL for (int c = 0; c < 4; ++c) { const uint32_t aa = a[c], pp = p[c]; f(aa, pp); } } };
    const auto count = [&](uint32_t m, int d) { inc1<A_HC>(m, (uint32_t)d << 2, (uint32_t)hide(1)); };      // histogram of the lanes m
    const auto counth = [&](uint32_t m, int d) {                                           // the same with many equal keys: one lane counts for all lanes of a bin
        const uint32_t a = (uint32_t)d << 2; for (int t = 0; t < 2 && m; ++t) { const uint32_t hm = ballot(d == rlane(d, __builtin_ctz(m))) & m; inc1<A_HC>(hm & -hm, a, (uint32_t)bcnt(hm)); m &= ~hm; }
        if (m) inc1<A_HC>(m, a, (uint32_t)hide(1)); };
    const auto each_free = [&]() { for (int e = (cnt - c0) & ~127; e < CW; e += 128) { UNROLL for (int c = 0; c < 4; ++c) { const int i = c0 + e + c * 32 + l; st1(ballot(i >= cnt), (uint32_t)i * 4 + CW * 4, ~0u); } } };      // the places behind the list
    bool rl = false;
    for (int round = 0; round < 128; ++round) {                                            // at most 1 + 2 * 43 rounds are possible. The limit is for a broken LDS: no launch may run for ever
        int fw = nb;
        for (;;) {                                                                         // two blocks at a time. What stands behind the row in its last blocks may get into the list, it does not count later
            if (rl) { const uint32_t at = (uint32_t)hide(w * 512 + l0 * 16 + seg * 8192); blocks(r1, at & 0x3fffff, 0, RB, nb - seg); }
            wait_ds();                                                                     // here once, or the compiler waits in every step
            const int n0 = nb - seg < RB ? nb - seg : RB; int nr = n0; const int l4 = l0 * 4;
            const auto pair = [&](int b) {
                if (b < nr) {
                    uint32_t m[8]; int o[9]; ge4(m, v[b], T); ge4(m + 4, v[b + 1], T); o[0] = cnt; UNROLL for (int j = 0; j < 8; ++j) o[j + 1] = o[j] + bcnt(m[j]);
                    if (o[8] > c0 + CW) nr = b;                                            // my list is full: no more blocks
                    else if (o[8] != cnt) {
                        uint32_t a[8], p[8]; const int p0 = hide(l4 + hides((seg + b) * BK + w * 128)), p1 = hide(p0 + BK); UNROLL for (int j = 0; j < 8; ++j) { a[j] = (uint32_t)mbc(m[j], o[j]) << 2; p[j] = (j < 4 ? p0 : p1) + (j & 3); }
                        put4(m, a, v[b], p); put4(m + 4, a + 4, v[b + 1], p + 4); cnt = o[8]; }
                } };
            UNROLL for (int b = 0; b < SPEC; b += 2) pair(b);
            if (nr > SPEC) UNROLL for (int b = SPEC; b < RB; b += 2) pair(b);
            if (nr < n0) fw = seg + nr;
            if (nr < n0 || nb - seg <= RB) break;
            seg += RB; rl = true;
        }
        l = hide(l0); g = w * 32 + l;
        st1(1, A_FW + w * 4, fw);
        int lim = L;                                                                       // places >= lim do not count
        if (__builtin_expect(cnt - c0 <= 400, 1)) each([&](uint32_t a, uint32_t p) { count(ballot(p < (uint32_t)lim), fbin(a, bof, bsc)); });
        else each([&](uint32_t a, uint32_t p) { counth(ballot(p < (uint32_t)lim), fbin(a, bof, bsc)); });
        bar();
        const int F = rfl(red16((int)ld1(A_FW + (l & 15) * 4), imin)); const bool ovf = F < nb;
        if (__builtin_expect(ovf, 0)) { lim = F * BK; wr4(A_HC + g * 16, z4); bar(); each([&](uint32_t a, uint32_t p) { counth(ballot(p < (uint32_t)lim), fbin(a, bof, bsc)); }); bar(); }
        const Pick P = pick(A_HC, A_PC, K, w, l); STAT(0, 1); STAT(1, P.tot); STAT(2, ovf);
        bool tie_ok = false, dirty_bm = false;
        if (__builtin_expect(P.tot < K && !ovf, 0)) {                                      // T was too high, or <K scores above +0
            if (round == 0 && asu(T) == 0x00000001u && P.tot >= 0) {                       // first-K tie shortcut (ReLU scores): if first K valid scores have no sign bits, fill K-P.tot ties in A_BM[0..63]
                const v4u b0 = bld(r1, lo16);
                st1(1, A_FW + w * 4, ballot(((b0.x | b0.y | b0.z | b0.w) >> 31) != 0u) != 0u ? 1u : 0u);
                bar();
                if (rfl(red16((int)ld1(A_FW + (l & 15) * 4), iadd)) == 0) {
                    dirty_bm = true;
                    each([&](uint32_t, uint32_t p) { or1(ballot(p < (uint32_t)lim), A_BM + (p >> 5) * 8, 1u << (p & 31)); });
                    bar();
                    if (w == 0) {
                        const uint32_t a0 = A_BM + (uint32_t)(2 * l) * 8u, a1 = a0 + 8u;
                        const TiePair r = relu2048(ld1(a0), ld1(a1), P.tot, l);
                        wr1(a0, r.x); wr1(a1, r.y);
                        if (l == 0) wr1(A_GN, (uint32_t)r.left);
                    }
                    bar();
                    tie_ok = rfl((int)ld1(A_GN)) == 0;
                }
            }
            if (!tie_ok) {
                STAT(3, 1); T = -INF; bsc = sc0; bof = of0; cnt = c0; seg = 0; rl = true;
                bar();
                wr4(A_HC + g * 16, z4);
                if (dirty_bm) { for (int u = 0; u < 1 << lgU; ++u) wr4(A_BM + u * 8192 + g * 16, z4); if (g == 0) wr1(A_GN, 0); }
                each_free(); bar(); continue;
            }
        }
        // ---- bins > wb win, bin gb is ranked ----
        if (__builtin_expect(!tie_ok, 1)) {
        int need = 0, in = 0, wb = -1, gb = -2; bool keyed = false; uint32_t klo = 0, khi = 0, plo = 0, phi = ~0u;
        if (P.tot >= K) { need = K - P.above; in = P.in; wb = need == in ? P.bin - 1 : P.bin; gb = need == in ? -2 : P.bin; }
        if (__builtin_expect(need != in && in > GM, 0)) {                                  // crowded bin: smaller and smaller intervals of the keys, then of the places
            keyed = true; uint32_t kn = ~0u, kx = 0; STAT(4, 1);
            each([&](uint32_t a, uint32_t p) { const bool t = p < (uint32_t)lim && fbin(a, bof, bsc) == P.bin; const uint32_t k = okey(a); kn = t && k < kn ? k : kn; kx = t && k > kx ? k : kx; });
            kn = red32((int)kn, umin); kx = red32((int)kx, umax); st2(1, A_KX + w * 8, kn, kx); bar();
            const v2u t = ld2(A_KX + (l & 15) * 8); klo = (uint32_t)rfl(red16((int)t.x, umin)); khi = (uint32_t)rfl(red16((int)t.y, umax)); phi = (uint32_t)lim - 1;
            for (int it = 0; it < 16 && need != in && in > GM; ++it) {                     // at most 5
                const bool bk = klo != khi; const uint32_t rng = bk ? khi - klo : phi - plo; const int sh = rng < (uint32_t)NB ? 0 : 21 - __builtin_clz(rng); STAT(5, 1);
                bar(); wr4(A_HC + g * 16, z4); bar();
                each([&](uint32_t a, uint32_t p) { const uint32_t k = okey(a); const bool t = p < (uint32_t)lim && k >= klo && k <= khi && p >= plo && p <= phi; counth(ballot(t), bk ? (int)((k - klo) >> sh) & (NB - 1) : NB - 1 - ((int)((p - plo) >> sh) & (NB - 1))); });
                bar(); const Pick r = pick(A_HC, A_PR, need, w, l); need -= r.above; in = r.in;
                const uint32_t span = (1u << sh) - 1u;                                     // no sum may pass 2^32
                if (bk) { klo += (uint32_t)r.bin << sh; khi = khi - klo > span ? klo + span : khi; }
                else { plo += (uint32_t)(NB - 1 - r.bin) << sh; phi = phi - plo > span ? plo + span : phi; }
            }
        }
        const auto gather = [&](uint32_t mg, uint32_t a, uint32_t p) { int i = 0; if (mbc(~0u, 0) == 0) i = (int)fadd1(A_GN, (uint32_t)bcnt(mg)); i = mbc(mg, rfl(i)) & (GM - 1); st1(mg, A_GK + (uint32_t)i * 4, okey(a)); st1(mg, A_GP + (uint32_t)i * 4, p); };
        if (__builtin_expect(!keyed, 1)) each([&](uint32_t a, uint32_t p) {
            const uint32_t ok = ballot(p < (uint32_t)lim); const int d = fbin(a, bof, bsc); or1(ballot(d > wb) & ok, A_BM + (p >> 5) * 8, 1u << (p & 31)); const uint32_t mg = ballot(d == gb) & ok; if (__builtin_expect(mg != 0, 0)) gather(mg, a, p); });
        else each([&](uint32_t a, uint32_t p) {
            const uint32_t ok = ballot(p < (uint32_t)lim), k = okey(a), t = ballot(k >= klo && k <= khi && p >= plo && p <= phi) & ok; const uint32_t mw = ballot(k > khi || (k == khi && p < plo)) & ok;
            or1(need == in ? mw | t : mw, A_BM + (p >> 5) * 8, 1u << (p & 31)); if (need != in && t) gather(t, a, p); });
        bar();
        if (need != in) {                                                                  // rank of each gathered key among them
            const int gn = in < GM ? in : GM; if (w * 32 < gn) {
                const uint64_t me = (uint64_t)ld1(A_GK + g * 4) << 32 | (uint32_t)~ld1(A_GP + g * 4); int r = 0;
                for (int t = 0; t < gn; t += 32) { const int kk = (int)ld1(A_GK + (t + l) * 4), pp = (int)ld1(A_GP + (t + l) * 4); for (int j = 0; j < 32 && t + j < gn; ++j) r += ((uint64_t)(uint32_t)rlane(kk, j) << 32 | (uint32_t)~rlane(pp, j)) > me; }
                const uint32_t p = ~(uint32_t)me; or1(ballot(g < gn && r < need), A_BM + (p >> 5) * 8, 1u << (p & 31)); }
            bar(); }
        }
        // ---- prefix sums over the bitmap. Lane g has the pairs of words g << lgU .. ----
        { int sum = 0; for (int u = 0; u < 1 << lgU; ++u) { const v4u b = ld4(A_BM + ((g << lgU) + u) * 16); sum += bcnt(b.x) + bcnt(b.z); }
          const int in = scan32(sum, l); int ac = in - sum; const int tot = rlane(in, 31); st1(1, A_PB + w * 4, tot);
          for (int u = 0; u < 1 << lgU; ++u) { const uint32_t at = A_BM + ((g << lgU) + u) * 16; const v4u b = ld4(at); wr1(at + 4, ac); ac += bcnt(b.x); wr1(at + 12, ac); ac += bcnt(b.z); } }
        bar();
        const int pt = (int)ld1(A_PB + (l & 15) * 4), base = scan16(pt) - pt;              // lane i of each half: winners in front of the words of wave i
        if (__builtin_expect(tie_ok, 0)) {                                                 // 512 lanes x 4 positions = exact [0, 2048), wave 0 base == 0, disjoint ranks!
            const uint32_t widx = (uint32_t)g >> 3, bit0 = ((uint32_t)g & 7u) * 4u;
            const v2u bm = ld2(A_BM + widx * 8u); const uint32_t bt = bm.x;
            int rk = (int)bm.y + bcnt(bt & ((1u << bit0) - 1u));
            UNROLL for (int c = 0; c < 4; ++c) {
                const uint32_t on = (bt >> (bit0 + c)) & 1u;
                st2k(ballot(on != 0u && (uint32_t)rk < (uint32_t)K), A_ST + (uint32_t)rk * 4u, (uint32_t)(g * 4 + c), 0u);
                rk += (int)on;
            }
            bar();                                                                         // wait before strictly-above scatter overwrites with exact bits/NaN payloads
        }
        each([&](uint32_t a, uint32_t p) {
            const uint32_t t = p < (uint32_t)lim ? p : (uint32_t)lim; const v2u b = ld2(A_BM + (t >> 5) * 8); const uint32_t bt = b.x;
            const int r = lut16(base, (int)(t >> (11 + lgU))) + (int)b.y + bcnt(bt & ((1u << (t & 31)) - 1u)); st2k(ballot(bt >> (t & 31) & 1), A_ST + (uint32_t)r * 4, p, a); });
        bar();
        const v4u oi = ld4(A_ST + g * 16), ov = ld4(A_ST + K * 4 + g * 16);
        if (__builtin_expect(!ovf, 1)) { gst4(out + (int64_t)row * ostride + g * 4, oi); if (val) gst4(val + (int64_t)row * vstride + g * 4, ov); return; }
        // ---- a list was full: 128 of the best keys so far to each wave, go on from block F ----
        const int nk = P.tot < K ? P.tot : K, mine = nk - w * 128; cnt = c0 + (mine < 0 ? 0 : mine < 128 ? mine : 128);
        v4u oj = oi; UNROLL for (int c = 0; c < 4; ++c) if (g * 4 + c >= nk) oj[c] = ~0u;            // no two lanes write different values to one place
        wr4((uint32_t)c0 * 4 + l * 16, ov); wr4((uint32_t)c0 * 4 + l * 16 + CW * 4, oj); each_free();
        if (P.tot >= K) { uint32_t kn = ~0u; UNROLL for (int c = 0; c < 4; ++c) { const uint32_t t = ov[c]; kn = (uint32_t)umin((int)kn, (int)okey(t)); } kn = red32((int)kn, umin); st1(1, A_KM + w * 4, kn); }
        bar();
        if (P.tot >= K) { uint32_t kn = (uint32_t)rfl(red16((int)ld1(A_KM + (l & 15) * 4), umin));
            if (kn == ~0u) { gst4(out + (int64_t)row * ostride + g * 4, oi); if (val) gst4(val + (int64_t)row * vstride + g * 4, ov); return; }      // K scores are NaN: nothing behind them can win
            kn = kn < 0xff800000u ? kn + 1 : 0xff800000u; T = rfl(asf(unkey(kn))); bins(T); }      // later places lose against an equal key
        wr4(A_HC + g * 16, z4); for (int u = 0; u < 1 << lgU; ++u) wr4(A_BM + u * 8192 + g * 16, z4); if (g == 0) wr1(A_GN, 0);
        bar(); seg = F; rl = true;
    }
    const v4u no = {~0u, ~0u, ~0u, ~0u}, mi = {0xff800000u, 0xff800000u, 0xff800000u, 0xff800000u}; gst4(out + (int64_t)row * ostride + g * 4, no); if (val) gst4(val + (int64_t)row * vstride + g * 4, mi);      // only after the limit: an empty row
}
#ifndef EMU
struct Args { const float* x; const int* seq; int* out; float* val; int stride, ostride, vstride, width, nn, rows; float zs, zl; };
extern "C" int tkd_lds(int width) { const int W = (width >> 5) + 1; int u = 1; while (u * 1024 < W) u *= 2; return (int)A_BM + u * 8192; }      // LDS bytes per workgroup
KERNEL void k_nop(int* p) { extern __shared__ __align__(256) uint8_t smem[]; if (p) { smem[threadIdx.x] = 1; *p = smem[threadIdx.x ^ 1]; } }                  // the launch alone: same grid, same LDS
extern "C" int tkd_abi() { return (int)sizeof(Args); }
extern "C" void launch_tkd_nop(const Args* a, hipStream_t st) { k_nop<<<dim3(a->rows), dim3(NG), tkd_lds(a->width), st>>>(nullptr); }
extern "C" void launch_tkd(const Args* a, hipStream_t st) { k_tkd<<<dim3(a->rows), dim3(NG), tkd_lds(a->width), st>>>(a->x, a->seq, a->out, a->val, a->stride, a->ostride, a->vstride, a->width, a->nn, a->zs, a->zl); }
#endif
