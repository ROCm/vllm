// Prefill causal convolution (width 4) with split q, k, v and SiLU for BF16 rows with contiguous channels, gfx1250, wave32.
// One workgroup of 3 teams owns the channels of q, k or v for one tile of BT tokens: 3,072 channels (24 heads) in 24 waves or 1,536 channels (12 heads) in 12 waves.
// A team has TW = 1,024 or 512 channels and one wave per 128 channels.
// Tensor loads stream the rows through a ring of NS blocks of 8 rows in LDS, so a block is loaded while the one before is computed. All waves meet once per block.
// The vector instructions run in the order of kda_conv_sched.h: the SiLU of a half block overlaps with the convolution of the next one.
// Results go back into the ring, into the place of their input, and tensor stores write them to memory. Vector stores would take 1.5 us more.
// Same float operations in the same order as _causal_conv1d_fwd_split_qkv_window_kernel, so the bits are the same.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stddef.h>
#define DI __device__ __forceinline__
#define AS1 __attribute__((address_space(1)))
#define AS3 __attribute__((address_space(3)))
#define AS4 __attribute__((address_space(4)))
#define RFL(x) __builtin_amdgcn_readfirstlane(x)
#define UNROLL _Pragma("unroll")
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v2f __attribute__((ext_vector_type(2)));
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-inline"
__device__ void ll_wait_tensor(short) __asm("llvm.amdgcn.s.wait.tensorcnt");                              // until at most n tensor operations of this wave are open
#pragma clang diagnostic pop
DI uint64_t rfl64(uint64_t v) { return ((uint64_t)(uint32_t)RFL((int)(v >> 32)) << 32) | (uint32_t)RFL((int)v); }
// Tensor data mover: rows of rowb bytes between memory (stride in bytes, 16-byte aligned) and LDS (packed)
DI void tdm(uint32_t lds, uint64_t ga, uint32_t rowb, uint32_t rows, uint32_t stride, bool store) {
    const v4i g0 = {1, (int)lds, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))}, z = {0, 0, 0, 0};
    const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0}, g1 = {0, (int)(rowb << 16), (int)((rowb >> 16) | (rows << 16)), (int)((rows >> 16) | (rowb << 16)), (int)rows, (int)stride, 1 << 16, 0};
    if (store) __builtin_amdgcn_tensor_store_from_lds(g0, g1, z, z, z8, 0); else __builtin_amdgcn_tensor_load_to_lds(g0, g1, z, z, z8, 0);
}
DI void load2d(uint32_t lds, uint64_t ga, uint32_t rowb, uint32_t rows, uint32_t stride) { tdm(lds, ga, rowb, rows, stride, false); }
DI void store2d(uint32_t lds, uint64_t ga, uint32_t rowb, uint32_t rows, uint32_t stride) { tdm(lds, ga, rowb, rows, stride, true); }
typedef uint32_t v2u __attribute__((ext_vector_type(2)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef __bf16 v2h __attribute__((ext_vector_type(2)));

DI float asf(uint32_t u) { return __builtin_bit_cast(float, u); }
DI v2f wide(uint32_t r) { return {asf(r << 16), asf(r & 0xFFFF0000u)}; }                                  // two BF16 to two FP32
DI v2f fma2(v2f a, v2f b, v2f c) { return __builtin_elementwise_fma(a, b, c); }
DI uint32_t silu2(v2f y) {                                                                                // y * rcp(1 + 2^(-y log2 e)), as BF16 pair
    const v2f a = y * 1.44269504089f; v2f d = {__builtin_amdgcn_exp2f(-a.x), __builtin_amdgcn_exp2f(-a.y)};
    d += 1.0f;
    const v2f r = {__builtin_amdgcn_rcpf(d.x), __builtin_amdgcn_rcpf(d.y)};
    return __builtin_bit_cast(uint32_t, __builtin_convertvector(y * r, v2h));
}
struct Row { v2f a, b; };                                                                                 // four channels of one token
DI Row wide(v2u r) { return {wide(r.x), wide(r.y)}; }
DI void wgb() { asm volatile("s_wait_dscnt 0" ::: "memory"); __builtin_amdgcn_s_barrier(); asm volatile("" ::: "memory"); }     // own LDS accesses are done, then workgroup barrier

struct ConvArgs {
    const uint16_t *x, *w; uint16_t* st; const int32_t* ci; const uint8_t* hi; const int32_t* qsl; uint16_t* out;
    int64_t sx, s_seq, s_dim, s_tok, s_ci; int32_t n_seq, T, pad, KD, VD, BT, wf;
};                                                                                                        // wf: 1 if the weight is FP32, 0 if it is BF16

// Kernel arguments as they lie in memory. The head jobs read their part through a hidden pointer, otherwise the compiler keeps all of it in registers during the loop
struct Kernarg { const uint16_t *x, *wt; const int32_t* qsl; uint16_t* out; const int32_t* ci; const uint8_t* hi; int32_t sx, n_seq, T, BT, groups, s_ci; ConvArgs all; };
DI const AS4 ConvArgs& far_args() { const AS4 char* p = (const AS4 char*)__builtin_amdgcn_kernarg_segment_ptr() + offsetof(Kernarg, all); asm("" : "+s"(p)); return *(const AS4 ConvArgs*)p; }

// Head job: first three outputs and new state of one sequence for the TW channels of a team. Three tensor loads bring the first rows, the last rows and the old state into LDS
// into ring places that the stream does not need any more, so the job costs no waiting and no registers.
// No arrays of rows here: an array that stays in memory is moved to LDS by the compiler, and then every wave reads the dispatch packet from host memory (20 us)
typedef uint32_t v6u __attribute__((ext_vector_type(6)));
struct Head { int a, L, slot, init; };                                                                    // in vector registers until is_job(), so that nothing waits for them; L is the end of the sequence until then
DI void head1(Head& q, const int32_t* qsl, const int32_t* ci, const uint8_t* hi, int64_t s_ci, int s) { asm("" : "+v"(s)); q.a = qsl[s]; q.L = qsl[s + 1]; q.slot = ci[s * s_ci]; q.init = hi[s]; }
DI v6u cat(v2u a, v2u b, v2u c) { return {a.x, a.y, b.x, b.y, c.x, c.y}; }
DI uint32_t lo2(uint32_t a, uint32_t b) { return (a & 0xFFFFu) | b << 16; }
DI uint32_t hi2(uint32_t a, uint32_t b) { return a >> 16 | (b & 0xFFFF0000u); }
// 24 bytes [channel][3 entries] <-> [entry][4 channels]
DI v6u by_entry(v6u d) { const uint32_t a = d[0], b = d[1], c = d[2], e = d[3], f = d[4], g = d[5];       // a: c0e0 c0e1, b: c0e2 c1e0, c: c1e1 c1e2, e: c2e0 c2e1, f: c2e2 c3e0, g: c3e1 c3e2
    return {(a & 0xFFFFu) | (b & 0xFFFF0000u), (e & 0xFFFFu) | (f & 0xFFFF0000u), a >> 16 | c << 16, e >> 16 | g << 16, (b & 0xFFFFu) | (c & 0xFFFF0000u), (f & 0xFFFFu) | (g & 0xFFFF0000u)}; }
DI v6u by_channel(v6u n) { const uint32_t a0 = n[0], b0 = n[1], a1 = n[2], b1 = n[3], a2 = n[4], b2 = n[5];
    return {lo2(a0, a1), (a2 & 0xFFFFu) | (a0 & 0xFFFF0000u), hi2(a1, a2), lo2(b0, b1), (b2 & 0xFFFFu) | (b0 & 0xFFFF0000u), hi2(b1, b2)}; }
DI v6u ld24(uint32_t a, uint32_t d) { return cat(*(const AS3 v2u*)(uintptr_t)a, *(const AS3 v2u*)(uintptr_t)(a + d), *(const AS3 v2u*)(uintptr_t)(a + 2 * d)); }
// Starts the loads. l: LDS for the first and the last rows (6 rows of P = 2 * TW bytes), lh: 3 rows for the old state, c: first channel of the team, w: wave in the team. Returns the number of loads this wave has started
// Only waves without open stores may load here: waves 1 to 3 of 8, or waves 0 and 1 of 4
template <int TW> DI int head2(const Head& q, const AS4 ConvArgs& p, uint32_t l, uint32_t lh, int c, int w) {
    const int64_t sxb = p.sx * 2; const uint64_t x = (uint64_t)p.x + (int64_t)q.a * sxb + c * 2;
    constexpr uint32_t P = TW * 2; constexpr int A = TW == 1024 ? 1 : 0, B = TW == 1024 ? 2 : 1, C = TW == 1024 ? 3 : 0; int n = 0;
    if (w == A) { load2d(RFL(l), rfl64(x), P, RFL(min(3, q.L)), (uint32_t)sxb); ++n; }
    if (w == B && q.L >= 3) { load2d(RFL(l + 3 * P), rfl64(x + (int64_t)(q.L - 3) * sxb), P, 3, (uint32_t)sxb); ++n; }
    if (w == C && q.init) { load2d(RFL(lh), rfl64((uint64_t)p.st + ((int64_t)q.slot * p.s_seq + (int64_t)c * p.s_dim) * 2), P, 3, p.s_dim == 1 ? (uint32_t)p.s_tok * 2 : P); ++n; }
    return n;
}
struct Taps { v2f a0, a1, a2, a3, b0, b1, b2, b3; };
#pragma clang fp contract(off)
DI v2u head_y(const Taps& w, Row r0, Row r1, Row r2, Row r3) {
    const v2f ya = w.a0 * r0.a + w.a1 * r1.a + w.a2 * r2.a + w.a3 * r3.a, yb = w.b0 * r0.b + w.b1 * r1.b + w.b2 * r2.b + w.b3 * r3.b; return {silu2(ya), silu2(yb)};
}
// l, lh: as in head2, c: first channel of the team, k: channel of the lane in the team (multiple of 4)
template <int TW> DI void head3(const Head& q, const AS4 ConvArgs& p, const Taps& w, uint32_t l, uint32_t lh, int c, int k, int seg, int W) {
    constexpr uint32_t P = TW * 2; const bool flat = p.s_dim == 1; const v2u z = {0u, 0u}; v6u h = (v6u)0u; if (q.init) { h = flat ? ld24(lh + k * 2, P) : by_entry(ld24(lh + k * 6, 8)); }
    const v6u g = ld24(l + k * 2, P), t = ld24(l + 3 * P + k * 2, P);
    const v2u x0 = h.s01, x1 = h.s23, x2 = h.s45, x3 = g.s01, x4 = q.L > 1 ? g.s23 : z, x5 = q.L > 2 ? g.s45 : z;
    char* const o = (char*)p.out + ((int64_t)seg * p.T * p.KD + (int64_t)q.a * W + (c + k - seg * p.KD)) * 2;
    const Row r1 = wide(x1), r2 = wide(x2), r3 = wide(x3), r4 = wide(x4);
    *(v2u*)o = head_y(w, wide(x0), r1, r2, r3);
    if (q.L > 1) *(v2u*)(o + (int64_t)W * 2) = head_y(w, r1, r2, r3, r4);
    if (q.L > 2) *(v2u*)(o + (int64_t)W * 4) = head_y(w, r2, r3, r4, wide(x5));
    const v6u n = q.L >= 3 ? t : q.L == 2 ? cat(x2, x3, x4) : cat(x1, x2, x3);                            // last three entries of [old state | x]
    char* const sb = (char*)p.st + ((int64_t)q.slot * p.s_seq + (int64_t)(c + k) * p.s_dim) * 2; const int64_t d = flat ? p.s_tok * 2 : 8; const v6u m = flat ? n : by_channel(n);
    *(v2u*)sb = m.s01; *(v2u*)(sb + d) = m.s23; *(v2u*)(sb + 2 * d) = m.s45;
}
#pragma clang fp contract(on)

DI void sb() { __builtin_amdgcn_sched_barrier(0); }
DI v2f wide2(uint32_t r, uint32_t hm) { return {asf(r << 16), asf(r & hm)}; }
DI uint32_t pk(v2f y) { return __builtin_bit_cast(uint32_t, __builtin_convertvector(y, v2h)); }
#include "kda_conv_sched.h"

// Loads N * 128 bytes of the code behind this point into the instruction cache. Without it the kernel waits for its code when other kernels ran in between.
// N must not reach past the end of the kernel, check_prefetch.py checks it.
template <int A, int B> DI void code_at() { if constexpr (A < B) { asm volatile("s_prefetch_inst_pc_rel %0, null, 31" :: "n"(A * 4096)); code_at<A + 1, B>(); } }
template <int N> DI void code_prefetch() {
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); code_at<0, N / 32>();
    if constexpr (N % 32 > 0) asm volatile("s_prefetch_inst_pc_rel %0, null, %1" :: "n"(N / 32 * 4096), "n"(N % 32 - 1));
}
// What every wave needs is preloaded into registers, the head part reads the rest from the argument block. Tile tr has BT rows.
#define SIG const uint16_t *x, const uint16_t *wt, const int32_t* qsl, uint16_t* out, const int32_t* ci, const uint8_t* hi, int32_t sx, int32_t n_seq, int32_t T, int32_t BT, int32_t groups, int32_t s_ci
template <int TW, bool WF> __global__ void __launch_bounds__(TW / 128 * 96, 1) kda_conv_qkv_kernel(SIG, const ConvArgs all) {
    constexpr int TEAMS = 3, RB = 8, NS = 3, R = 6, W = 3 * TW, NC = 9; constexpr uint32_t P = TW * 2, HALO = R * RB * P, TL = HALO + 3 * P;
    constexpr int WT = TW / 128, LW = WT / 2, RL = RB / LW, W2 = LW + LW / 2;                              // waves per team, those that load, rows per tensor operation, first wave that stores first half blocks
    code_prefetch<TW == 1024 ? 100 : 100>();
    __shared__ __align__(256) char lds[TEAMS * TL];                                                        // per team: ring of R blocks, three rows before the tile
    const int id = threadIdx.x, lane = id & 31, wv = RFL(id >> 5), u = wv / WT, w = wv % WT;
    const int g = blockIdx.x * TEAMS + u, c = g % NC, tr = g / NC, t0 = tr * BT, rows = max(min(BT, T - t0), 0);     // the three teams have the same tile
    const int nb = (rows + RB - 1) / RB, c0 = c * TW + w * 128, seg = c / 3; const bool two_last = rows > (nb - 1) * RB + 4;           // two_last: the last block has a second half
    const uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds + u * TL, lx = lane * 8;
    // The first half of the waves of a team loads RL rows per block and wave (4 KB), the other half stores. A wave never has both kinds in flight, because its counter does not tell them apart
    const int64_t sxb = (int64_t)sx * 2; const uint64_t xb = (uint64_t)x + (int64_t)t0 * sxb + c * P;
    int lr = w * RL; uint64_t xa = xb + (int64_t)lr * sxb;                                                  // next own rows: number, address
    const auto load = [&](int slot) {
        if (w < LW) { const uint32_t l = RFL(L + (slot * RB + w * RL) * P); if (lr + RL <= rows) load2d(l, xa, P, RL, (uint32_t)sxb); else if (lr < rows) load2d(l, xa, P, RL == 2 ? 1 : rows - lr, (uint32_t)sxb); }
        lr += RB; xa += RB * sxb;
    };
    // Head jobs: the tiles in reverse order take one sequence each, same channels, so the taps are the same. Its loads depend on these values, so they go out before everything else
    const int ntr = groups * TEAMS / NC; int hs = tr < ntr ? ntr - 1 - tr : n_seq; bool job = hs < n_seq; int nh = 0; uint32_t hl = L; Head hd;
    if (job) head1(hd, qsl, ci, hi, s_ci, hs);
    load(0);
    if (t0 && rows > 0 && w == 0) load2d(RFL(L + HALO), xb - 3 * sxb, P, 3, (uint32_t)sxb);
    // Taps of the four channels of the lane
    const AS1 char* const wp = (const AS1 char*)wt + (int64_t)c0 * (WF ? 16 : 8); const uint32_t lo = lane * (WF ? 64 : 32); v4u wq[WF ? 4 : 2];     // FP32: one channel each, BF16: two
    UNROLL for (int i = 0; i < (WF ? 4 : 2); ++i) wq[i] = *(const AS1 v4u*)(wp + lo + i * 16);
    // Rows that this tile must not write, one bit per row, 32 per lane: rows behind the tile and the first three of a sequence (the head jobs write them)
    uint32_t bits; { const int v = rows - (lane & 7) * 32; bits = v <= 0 ? 0xFFFFFFFFu : v >= 32 ? 0u : 0xFFFFFFFFu << (v & 31); }
    for (int q = 0; q < n_seq; q += 32) {
        const int s = q + lane, d = (s < n_seq ? qsl[s] : 0x7FFFFFFF) - t0;
        for (uint32_t m = __builtin_amdgcn_ballot_w32(s < n_seq && d > -3 && d < rows); m; m &= m - 1) {
            const int k = __builtin_amdgcn_readlane(d, __builtin_ctz(m)) - (lane & 7) * 32; if (k > -3 && k < 32) bits |= (uint32_t)((7ull << (k + 3)) >> 3);
        }
    }
    const auto is_job = [&] { hd.a = RFL(hd.a); hd.L = RFL(hd.L) - hd.a; hd.slot = RFL(hd.slot); hd.init = RFL(hd.init); return hd.L > 0 && hd.slot != far_args().pad; };
    uint32_t hm = 0xFFFF0000u; asm("" : "+s"(hm));
    v2f w0a, w1a, w2a, w3a, w0b, w1b, w2b, w3b;
    if constexpr (WF) {
        const v4u c0t = wq[0], c1t = wq[1], c2t = wq[2], c3t = wq[3];
        w0a = {asf(c0t.x), asf(c1t.x)}; w1a = {asf(c0t.y), asf(c1t.y)}; w2a = {asf(c0t.z), asf(c1t.z)}; w3a = {asf(c0t.w), asf(c1t.w)};
        w0b = {asf(c2t.x), asf(c3t.x)}; w1b = {asf(c2t.y), asf(c3t.y)}; w2b = {asf(c2t.z), asf(c3t.z)}; w3b = {asf(c2t.w), asf(c3t.w)};
    } else {
        const v4u wa = wq[0], wb = wq[1];
        w0a = {asf(wa.x << 16), asf(wa.z << 16)}; w1a = {asf(wa.x & hm), asf(wa.z & hm)}; w2a = {asf(wa.y << 16), asf(wa.w << 16)}; w3a = {asf(wa.y & hm), asf(wa.w & hm)};
        w0b = {asf(wb.x << 16), asf(wb.z << 16)}; w1b = {asf(wb.x & hm), asf(wb.z & hm)}; w2b = {asf(wb.y << 16), asf(wb.w << 16)}; w3b = {asf(wb.y & hm), asf(wb.w & hm)};
    }
    const Taps tp{w0a, w1a, w2a, w3a, w0b, w1b, w2b, w3b};
    UNROLL for (int k = 1; k < NS - 1; ++k) load(k);                                                       // late, so that the first block of all workgroups comes first
    // Waves that store: next own rows (waves below W2 the second half of block b - 2, the others the first half of block b - 1), number, address, place in the ring
    int sr = RL * w - 20; uint64_t oa = (uint64_t)out + ((int64_t)seg * T * W + (int64_t)(t0 + sr) * W + (c0 - w * 128 - seg * W)) * 2; int so = w < W2 ? (R - 2) * RB + RL * w - 4 : (R - 1) * RB + RL * w - 12;
    uint32_t sent = 0;                                                                                     // one bit per round, newest first: this wave has started a store
    const auto store = [&] {
        sent <<= 1;
        if (sr >= 0 && sr < rows) {
            constexpr uint32_t F = (1u << RL) - 1; const uint32_t m = (uint32_t)__builtin_amdgcn_readlane((int)bits, sr >> 5) >> (sr & 31) & F, l = RFL(L + so * P); if (m != F) sent |= 1;
            if constexpr (RL == 2) { if (m == 0) store2d(l, oa, P, 2, W * 2); else if (m == 2) store2d(l, oa, P, 1, W * 2); else if (m == 1) store2d(l + P, oa + W * 2, P, 1, W * 2); }
            else if (m != F) { const uint32_t f = m ^ F; const int a = __builtin_ctz(f); store2d(l + a * P, oa + (uint64_t)(a * W * 2), P, __builtin_popcount(f), W * 2); }      // the rows left are neighbours: a gap has at least three rows
        }
        sr += RB; oa += RB * W * 2; so += RB; if (so >= R * RB) so -= R * RB;
    };
    const auto ldl = [](uint32_t a) { return *(const AS3 v2u*)(uintptr_t)a; };
    #define PUT(a, r, p, q) { *(AS3 v2u*)(uintptr_t)((a) + (r) * P) = p; *(AS3 v2u*)(uintptr_t)((a) + ((r) + 1) * P) = q; }
    // Half blocks A (rows 0 to 3 of a block) and B (4 to 7)
    v2f NA[8] = {}, NB[8] = {}, YA[8] = {}, YB[8] = {}; int slot = 0, ls = NS - 1; uint32_t ao = L + (R - 1) * RB * P + 4 * P + w * 256 + lx;       // ls: place of the next load, ao: place of the results of half block B
    // Round b: the results of A of block b - 1 and of B of block b - 2 are in LDS and go to memory, block b + NS - 1 is loaded into the place of block b + NS - 1 - R
    // The head job loads into the place of the first block behind the tile (round hb) and into the place of the three rows before the tile, which only round 0 reads
    // Short tiles never use the last two places of the ring for the stream, so their head job loads at once: after block NS - 2, before all later blocks
    const int nr = rows > 0 ? nb + 1 + two_last : 0, hb = max(nb - NS + 1, 1); const bool early = nb <= R - 2; const uint32_t lh = early ? L + (R - 1) * RB * P : L + HALO;
    if (early && rows > 0 && job) { job = is_job(); hl = L + (R - 2) * RB * P; if (job) nh = head2<TW>(hd, far_args(), hl, lh, c * TW, w); }
    for (int b = 0; b < nr; ++b) {
        int open = 0;                                                                                      // operations of this wave that may still be open: only those that came later
        if (w < LW) { UNROLL for (int k = 1; k < NS - 1; ++k) if ((b + k) * RB + w * RL < rows) ++open; if (!early || b < NS - 1) open += nh; }                   // own loads of block b are done
        else open = __builtin_popcount(sent & ((w < W2 ? 1u << (R - NS - 2) : 1u << (R - NS - 1)) - 1));    // own stores of block b + NS - 1 - R are done, so its place is free
        if (open == 0) ll_wait_tensor(0); else if (open == 1) ll_wait_tensor(1); else if (open == 2) ll_wait_tensor(2); else ll_wait_tensor(3);
        wgb();
        if (w < LW) load(ls); else store();
        if (!early && b == hb && job) { job = is_job(); hl = L + ls * RB * P; if (job) nh = head2<TW>(hd, far_args(), hl, lh, c * TW, w); }
        ls = ls == R - 1 ? 0 : ls + 1;
        if (b < nb) {
            const uint32_t an = L + slot * RB * P + w * 256 + lx, a = an; v2u r[RB], Z[4]; v2f Q[8]; UNROLL for (int i = 0; i < 4; ++i) r[i] = ldl(a + i * P);
            if (b == 0) UNROLL for (int i = 0; i < 3; ++i) { const v2u t = ldl(L + HALO + i * P + w * 256 + lx); NB[2 * i + 2] = wide2(t.x, hm); NB[2 * i + 3] = wide2(t.y, hm); }
            SLOT_A
            if (b * RB + 4 < rows) { SLOT_B } else { ACT_A }
            ao = an + 4 * P; slot = slot == R - 1 ? 0 : slot + 1;
        } else if (b == nb && two_last) { v2u Z[4]; v2f Q[8]; ACT_B }
    }
    // Head job of this tile (its rows are in LDS by now), workgroups without a tile, more sequences than tiles. The three teams have the same sequence, so all waves of the workgroup take the same way
    const auto head = [&] { int k = w * 128 + lane * 4; asm("" : "+v"(k)); head3<TW>(hd, far_args(), tp, hl, lh, c * TW, k, seg, W); };
    for (bool first = rows > 0; hs < n_seq; hs += ntr, first = false) {
        if (!first) { ll_wait_tensor(0); { const AS4 ConvArgs& f = far_args(); head1(hd, f.qsl, f.ci, f.hi, f.s_ci, hs); } job = is_job(); if (job) { wgb(); head2<TW>(hd, far_args(), hl, lh, c * TW, w); } }     // the barrier: all stores have read the ring
        if (job) { if (w < LW) ll_wait_tensor(0); wgb(); head(); wgb(); }                                  // open stores of the other waves may still read the ring, the job only reads it
        job = false;
    }
    ll_wait_tensor(0);
}

#define ARGS p->x, p->w, p->qsl, p->out, p->ci, p->hi, (int32_t)p->sx, p->n_seq, p->T, p->BT, groups, (int32_t)p->s_ci, *p
extern "C" int kda_conv_launch(const ConvArgs* p, int groups, hipStream_t s) {
    (void)hipGetLastError();
    if ((p->KD != 3072 && p->KD != 1536) || p->VD != p->KD || p->BT < 4 || p->BT > 256 || (p->BT < 8 && p->BT < p->T) || groups < 3 * ((p->T + p->BT - 1) / p->BT)) return -1;
    if (p->KD == 3072) { if (p->wf) kda_conv_qkv_kernel<1024, true><<<groups, 768, 0, s>>>(ARGS); else kda_conv_qkv_kernel<1024, false><<<groups, 768, 0, s>>>(ARGS); }
    else if (p->wf) kda_conv_qkv_kernel<512, true><<<groups, 384, 0, s>>>(ARGS); else kda_conv_qkv_kernel<512, false><<<groups, 384, 0, s>>>(ARGS);
    return (int)hipGetLastError();
}
