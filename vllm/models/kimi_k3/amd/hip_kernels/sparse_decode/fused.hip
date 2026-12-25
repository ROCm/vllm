// Sparse MLA on the fp8_k3_mla_640 cache, all 96 heads of a query in one workgroup (gfx1250). sm96 with a new tile loop, after the trace att/sm96a.
// Hardware dependency checks enabled. -DTH=1.f sends nearly every row through the slow path (test build).
// Every vector and LDS instruction of a tile sits behind one of its 63 products: at most 4 vector slots and 1 or 2 LDS instructions per product.
// Iteration t: QK(t) + barrier + P(t-1) loads, then PV(t-1) with softmax(t), V(t), K(t+1). One barrier per tile, no maxima or sums through LDS inside the row.
// The base of the exponent is the maximum of tile 0. A row whose sum passes TH = 2^60 runs again right away on a slow path with its true maximum. No atomics, no polling.
#include "tdm.h"
#include <type_traits>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-inline"
__device__ void ll_wait_load(short) __asm("llvm.amdgcn.s.wait.loadcnt");
#pragma clang diagnostic pop
#ifndef PRE
#define PRE 0          // 1: Q and K of the next row load behind the products of the last tile
#endif
#ifndef TH
#define TH 0x1p60f
#endif
typedef __bf16 v2b __attribute__((ext_vector_type(2)));
typedef __bf16 v8b __attribute__((ext_vector_type(8)));
typedef __bf16 v16b __attribute__((ext_vector_type(16)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef unsigned v2u __attribute__((ext_vector_type(2)));
typedef v2i v2ia __attribute__((aligned(4)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
#define AS1 __attribute__((address_space(1)))
#define SB() __builtin_amdgcn_sched_barrier(0)
#define UNROLL _Pragma("clang loop unroll(full)")
#define RL(x, l) __builtin_amdgcn_readlane(x, l)
#define AI __attribute__((always_inline))
#define PIN(x) asm volatile("" : "+v"(x))
// Places of the LDS groups of a tile. An LDS instruction waits until the products in front of it are done, so there are few groups: P behind the barrier (QK product 3), KG: K and its scales of the next tile, VG: P and scales of this tile out, V and its scales in
#ifndef KG
#define KG 3
#endif
#ifndef BS
#define BS 2           // QK product with the barrier signal, as in the versions before. Do not move it without a review: it also says that this wave has finished reading the slot that is filled next
#endif
#ifndef PUMP0
#define PUMP0 3        // tiles of K requested in front of the query pack, the other free slots (8 in all) one by one behind its batches
#endif
static_assert(PUMP0 >= 2 && PUMP0 <= 8);
#ifndef VG
#define VG 40
#endif
#ifndef SG
#define SG 37          // the scale of sg to BF16
#endif
constexpr int NH = 96, HB = 6, NS = 11, PITCH = 720, SLOT = 32 * PITCH, PP = 80;                       // PP: pitch of a head in the P buffer
constexpr int O_P = (NS + 1) * SLOT, PB = NH * PP, O_EX = O_P + 2 * PB, EB = NH * 32, O_SC = O_EX + 2 * EB, O_OUT = O_SC + 2 * 512, OP = 272, LDSB = O_OUT + 4 * 16 * OP;
static_assert(LDSB <= 327680);
struct Args {
    const char *q,*kv; const uint32_t *scores; const int *local,*req,*pages,*seq;
    __bf16* out; float* lse; int* debug;
    int rows,slots,rank,reqs,maxblocks,btstride,page,phys,prod; float scale; int drop;        // drop: leave out keys without a page (persistent stage), else they read record 0
    int bf16;                                                                                  // q is BF16 [ranks, rows, 96 / ranks, 576] and is packed here
    int ranks;                                                                                 // DCP ranks: 2, 4 or 8. Packed queries with the ranks first [4, rows, 24, 640] exist only for 4 ranks
    unsigned inv;                                                                              // set by launch_fused
};
DI uint32_t ballot(bool b) { return __builtin_amdgcn_ballot_w32(b); }
DI v4i ld16(uint32_t a) { return *(AS3 v4i*)a; }
DI void st16(uint32_t a, v4i v) { *(AS3 v4i*)a = v; }
DI uint32_t opq(uint32_t x) { return x; }                    // = x, keeps "base register + constant" addresses (inline asm would force v0-v255)
DI v16b cat2(v8b a, v8b b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }
template <int R> DI v8f qk1(v16i k, v16i q, v8f c, int ks, int qs) { return __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, k, 0, q, 0, c, R, 0, ks, R, 0, qs, false, false); }
DI v8f pv1(v16b v, v16b p, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, v, 0, p, 0, c, false, false); }
template <int CP> DI void gather8(uint32_t lds, uint64_t ga, uint32_t nrow, v4i a, v4i b) {                // 8 whole records, 32-bit row numbers
    v4i g0 = {(int)0xC0000001u, (int)lds, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))};
    v8i g1 = {g1w0<4>(), (int)(640u << 16), (int)(nrow << 16), (int)((nrow >> 16) | (640u << 16)), 8, 640, 1 << 16, 0};
    v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0}; __builtin_amdgcn_tensor_load_to_lds(g0, g1, a, b, z8, CP);
}
#include "merge.h"
#include "qlds.h"
// Code prefetch at the kernel start: lines of 128 bytes from the start of the kernel, for BF16 (WB) or packed (WP) queries and 2, 4, 8 ranks.
// The window must end inside the code of the kernel, and more than 62.5 KB make every size slower. MODE bit 24 allows prefetches.
#ifndef WB2
#define WB2 0
#endif
#ifndef WB4
#define WB4 0
#endif
#ifndef WB8
#define WB8 0
#endif
#ifndef WP2
#define WP2 0
#endif
#ifndef WP4
#define WP4 0
#endif
#ifndef WP8
#define WP8 0
#endif
constexpr int window(int bf, int ranks) { return bf ? (ranks == 2 ? WB2 : ranks == 4 ? WB4 : WB8) : (ranks == 2 ? WP2 : ranks == 4 ? WP4 : WP8); }
template <int A, int B> DI void code_at() { if constexpr (A < B) { asm volatile("s_prefetch_inst_pc_rel %0, null, 31" :: "n"(A * 4096)); code_at<A + 1, B>(); } }
template <int LINES> DI void code_prefetch() {
    if constexpr (LINES > 0) { asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); code_at<0, LINES / 32>(); if constexpr (LINES % 32 > 0) asm volatile("s_prefetch_inst_pc_rel %0, null, %1" :: "n"(LINES / 32 * 4096), "n"(LINES % 32 - 1)); }
}
#ifndef LP0
#define LP0 0
#endif
#ifndef LPN
#define LPN 0
#endif
#ifndef LPN8
#define LPN8 LPN       // 8 ranks have a larger selection
#endif
// The BF16 kernel runs more code than the instruction cache holds. The part behind the first window comes when the query pack is over: LPN times 4 KB from LP0 bytes behind the PC of the first block. Absolute address, so the place of the instruction does not matter; late.py checks the end in the library.
template <int I, int N> DI void code_late(uint64_t pc) { if constexpr (I < N) { asm volatile("s_prefetch_inst %0, %1, null, 31" :: "s"(pc), "n"(LP0 + I * 4096)); code_late<I + 1, N>(pc); } }
template <int CP, int BF, int R> __global__ __launch_bounds__(128) __attribute__((amdgpu_num_vgpr(1024))) void k_fused(Args a) {
    __shared__ __align__(256) char lds[LDSB+8192]; static_assert(LDSB+8192<=327680);
    uint64_t pc0 = 0; code_prefetch<window(BF, R)>(); constexpr int late = BF ? (R == 8 ? LPN8 : LPN) : 0;      // LPN 0: the normal path of 2 and 4 ranks fits the first window
    if constexpr (late > 0) asm volatile("s_getpc_b64 %0" : "=s"(pc0));
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1");
    const uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds;
    const int w = RFL(threadIdx.x >> 5), lane = threadIdx.x & 31, wa = w >> 1, wb = w & 1, l15 = lane & 15, lhi = lane >> 4;

    const int N=a.rows, r0=blockIdx.x, r1=r0+1;
    int* const ids=(int*)(lds+LDSB);
    // A single row per group lets us read Q in parallel with candidate
    // selection. The temporary counters use the reserved recovery slot,
    // disjoint from Q and dead at the final workgroup barrier in compact.
    static_assert(3*SLOT<=NS*SLOT && NS*SLOT+288*sizeof(int)<=LDSB);
    QPack<3, R> qp;
    if constexpr (!BF) UNROLL for (int fi=0; fi<3; ++fi) {
        const uint32_t dst=RFL(L+fi*SLOT+w*8*PITCH);
        tdm2d<4, CP>(dst, rfl64((uint64_t)a.q + (a.prod ? (uint64_t)r0 * (96*640) + (fi*32+w*8)*640 : ((uint64_t)((fi*4+w)/3)*N + r0) * (24 * 640) + ((fi*4+w)%3)*8*640)), 640, 8, 640);
    }
    SB();
    const int live=compact<R, BF != 0>(a,r0,(int*)(lds+NS*SLOT),ids,w,lane,[&]() AI { if constexpr (BF) qp.load(a.q, N, r0, 0, w, lane); });
    if (live==0) twait(0);
    const int fb=0,cb=0;
    auto row_info = [&](int unused,int r,int& s,int& n){s=0;n=live;};
    int fr = r0, fs = 0, fn = 0, fi = 3, fslot = 3, issued = 3; v4u idc, idn; int inr = 0, inb = 0, ins = 0, inn = 0;          // idn: ids of block inb of row inr
    auto next_row = [&](int r, int& s, int& n) { while (r < r1) { row_info(fb, r, s, n); if (n > 0) break; ++r; } return r; };
    auto load_ids = [&](int s, int n, int b) { const int p0 = b * 512 + (lane >> 1) * 32 + w * 8 + (lane & 1) * 4; v4u v;
        UNROLL for (int i = 0; i < 4; ++i) v[i] = ids[s + (p0 + i < n ? p0 + i : 0)];                    // inactive keys: the row's first id
        return v; };
    auto fetch_one = [&]() {
        const uint32_t dst = RFL(L + fslot * SLOT + w * 8 * PITCH);
        {
            const int t = fi - 3, j = (t & 15) * 2;
            if (j == 0) { SB(); const uint32_t last=(uint32_t)a.slots-1;
                UNROLL for (int j=0; j<4; ++j) idc[j]=idn[j] < last ? idn[j] : last;
                SB();                                                  // the block that was asked for 16 tiles ago; ask for the one after it
                if ((inb + 1) * 512 < inn) ++inb; else { int s = 0, n = 0; const int r = next_row(inr + 1, s, n); inr = r; inb = 0; ins = s; inn = n; }
                if (inr < r1) idn = load_ids(ins, inn, inb); }
            v4i x, y; UNROLL for (int i = 0; i < 4; ++i) { x[i] = RL((int)idc[i], j); y[i] = RL((int)idc[i], j + 1); }
            gather8<CP>(dst, rfl64((uint64_t)a.kv), a.slots, x, y);
        }
        ++issued; fslot = fslot + 1 == NS ? 0 : fslot + 1;
        if (++fi == 3 + (fn + 31) / 32) { fi = 0; fr = next_row(fr + 1, fs, fn); }
    };
    // ---- compute side ----
    v8f acc[HB][8]; v16i q[3][5]; int qs[3][3]; v16i k[5]; int ks[3]; v8f s[3]; v16b p[HB]; v2i vf[8][2]; v2b vb[2][8], sc[2][8]; float mg[3], lg[3], mb[3], vn[3], vs[3], sut[3], pa[3][4]; v4f xe[3]; v8b pc; uint32_t qb[3], qsb[3];
    const __amdgpu_buffer_rsrc_t rout = __builtin_amdgcn_make_buffer_rsrc((void*)a.out, 0, (uint32_t)N * (NH * 1024u), 0);
    int ci = 0, cslot = 0, freed = 0;                                                                     // ci: item number of tile t - 1
    auto slot_of = [&](int d) { int x = cslot + d; return (uint32_t)RFL((x >= NS ? x - NS : x) * SLOT); };
    auto pump = [&]() { while (issued < freed + NS && fr < r1) fetch_one(); };
    auto landed = [&](int item) { const int open = issued - 1 - item; twait(open < 0 ? 0 : open); };       // my part of this item is in LDS
    auto bsig = [&]() { SB(); ll_wait_ds(0); __builtin_amdgcn_s_barrier_signal(-1); SB(); };
    auto bwait = [&]() { SB(); __builtin_amdgcn_s_barrier_wait(-1); SB(); };
    // fixed addresses
    const uint32_t A_k = opq(L + (16 * wa + l15) * PITCH + lhi * 16), A_ks = opq(L + (16 * wa + l15) * PITCH + 640 + lhi * 4);
    const uint32_t A_v = opq(L + (16 * lhi + (lane >> 3 & 1) * 4 + (lane & 3)) * PITCH + w * 144 + (lane >> 2 & 1) * 8);   // tr8 transposes over the lanes {b..b+3, b+8..b+11}
    const uint32_t A_pl = opq(L + O_P + l15 * PP + lhi * 32), A_ps = opq(L + O_P + (48 * wb + l15) * PP + (16 * wa + 8 * lhi) * 2);
    const uint32_t A_sl = opq(L + O_SC + 2 * w * 64 + lhi * 32), A_ss = opq(L + O_SC + (wb * 4 + lhi * 2) * 64 + (16 * wa + l15) * 2);
    const uint32_t A_es = opq(L + O_EX + (48 * wb + l15) * 32 + (2 * wa + lhi) * 4), A_el = opq(L + O_EX + lane * 32);
    const uint32_t scr = L + O_OUT + w * 16 * OP;
    // one load of K: 0..15 chunks 0-3, 16, 17 chunk 4 (its other half stays zero), 18..20 scale dwords
    auto load_k = [&](uint32_t kb, int i) AI { const int c = i >> 2, j = i & 3; if (i == 16) k[4] = (v16i)(0); const v4i x = ld16(kb + c * 144 + j * 32); k[c][j * 4] = x[0]; k[c][j * 4 + 1] = x[1]; k[c][j * 4 + 2] = x[2]; k[c][j * 4 + 3] = x[3]; };
    auto load_ks = [&](uint32_t sb, int j) AI { ks[j] = *(AS3 int*)(sb + j * 8); };                      // scale dword 2j for lanes 0-15, 2j + 1 for lanes 16-31
    auto load_v = [&](uint32_t vb_, int j, int h) AI { vf[j][h] = __builtin_amdgcn_ds_load_tr8_b64_v2i32((AS3 v2i*)(vb_ + j * 16 + h * 8 * PITCH)); };
    auto load_p = [&](uint32_t pb, int i, int h) AI { const v8b x = (v8b)ld16(pb + i * 16 * PP + h * 16); UNROLL for (int e = 0; e < 8; ++e) p[i][h * 8 + e] = x[e]; };
    auto load_sc = [&](uint32_t sb, int j, int h) AI { const v8b x = (v8b)ld16(sb + j * 64 + h * 16); UNROLL for (int e = 0; e < 4; ++e) sc[j][h * 4 + e] = (v2b){x[2 * e], x[2 * e + 1]}; };
    auto store_sc = [&](uint32_t x) AI { const uint32_t s0_ = (uint32_t)ks[0], s1_ = (uint32_t)ks[1], d = ((wb ? s1_ : s0_) & 0x00FF00FFu) << 7; *(AS3 uint16_t*)x = (uint16_t)d; *(AS3 uint16_t*)(x + 64) = (uint16_t)(d >> 16); };   // 2^(e - 127) as bf16 per 64-column block
    auto q_base = [&](int d) { UNROLL for (int b = 0; b < 3; ++b) { const int h0 = 48 * wb + b * 16; const uint32_t x = L + slot_of(d + (h0 >> 5)) + ((h0 & 31) + l15) * PITCH; qb[b] = opq(x + lhi * 16); qsb[b] = opq(x + 640 + lhi * 4); } };   // d: distance of the first Q item from cslot
    auto load_next = [&](int i, uint32_t kb, uint32_t sb) AI {                                           // the 84 loads of a row start: 63 of Q (16-byte pieces 32 apart, a scale byte belongs to 32 values), 18 of K, 3 K scales
        if (i < 54) { const int b = i % 3, n = i / 3, c = n >> 2, j = n & 3; if (n == 16) q[b][4] = (v16i)(0); const v4i z = ld16(qb[b] + c * 144 + j * 32); q[b][c][j * 4] = z[0]; q[b][c][j * 4 + 1] = z[1]; q[b][c][j * 4 + 2] = z[2]; q[b][c][j * 4 + 3] = z[3]; }
        else if (i < 63) qs[i % 3][(i - 54) / 3] = *(AS3 int*)(qsb[i % 3] + (i - 54) / 3 * 8);
        else if (i < 81) load_k(kb, i - 63); else load_ks(sb, i - 81); };
    auto qk = [&](int i) AI { const int c = i / 3, b = i % 3; s[b] = c == 0 ? qk1<0>(k[0], q[b][0], (v8f)(0.f), ks[0], qs[b][0]) : (c & 1) ? qk1<1>(k[c], q[b][c], s[b], ks[c >> 1], qs[b][c >> 1]) : qk1<0>(k[c], q[b][c], s[b], ks[c >> 1], qs[b][c >> 1]); };
    // softmax of a tile in 21 slots, in place in s: per head block 4 fma, 4 x 2 exp, 4 cvt, store and first sums
    auto sm = [&](int i, uint32_t ps) AI {
        if (i >= 21) return; const int b = i / 7, st = i % 7; v8f& e0 = s[b];
        if (st == 0) UNROLL for (int e = 0; e < 8; e += 2) { const v2f x = {e0[e], e0[e + 1]}, sv = {a.scale, a.scale}, mv = {-mb[b], -mb[b]}; const v2f y = __builtin_elementwise_fma(x, sv, mv); e0[e] = y[0]; e0[e + 1] = y[1]; }
        else if (st < 5) UNROLL for (int e = (st - 1) * 2; e < st * 2; ++e) e0[e] = __builtin_amdgcn_exp2f(e0[e]);
        else if (st == 5) { UNROLL for (int e = 0; e < 8; ++e) pc[e] = (__bf16)e0[e]; }
        else { st16(ps + b * 16 * PP, (v4i)pc);
            // Normalize PV by its own rounded probabilities. Retain FP32 sums for LSE and overflow checks.
            auto pair_sum=[&](int j) AI {
                uint32_t p=((v4u)pc)[j];
                return __uint_as_float(p<<16)+__uint_as_float(p&0xffff0000u);
            };
            float q0=pair_sum(0),q1=pair_sum(1),q2=pair_sum(2),q3=pair_sum(3);
            vs[b]+= (q0+q1)+(q2+q3); UNROLL for (int h = 0; h < 4; h += 2) { const v2f x = (v2f){e0[2 * h], e0[2 * h + 1]} + (v2f){e0[2 * h + 2], e0[2 * h + 3]}; pa[b][h] = x[0]; pa[b][h + 1] = x[1]; } }
    };
    // The same softmax in steps of at most 4 instructions: 18 steps, then the first sums in 5 more. pq: rounded probabilities of the three head blocks until their store
    v2b pq[3][4]; v2f lf[3][2], lr[3][2], fin[3], tot[3];
    auto s_fma = [&](int b, int e) AI { const v2f x = {s[b][e], s[b][e + 1]}, sv = {a.scale, a.scale}, mv = {-mb[b], -mb[b]}; const v2f y = __builtin_elementwise_fma(x, sv, mv); s[b][e] = y[0]; s[b][e + 1] = y[1]; };
    auto soft = [&](int i) AI {
        if (i < 0) return;
        if (i < 18) { const int b = i / 6, x = i % 6; if (x == 0) UNROLL for (int e = 0; e < 8; e += 2) s_fma(b, e); else if (x < 5) UNROLL for (int e = 2 * x - 2; e < 2 * x; ++e) s[b][e] = __builtin_amdgcn_exp2f(s[b][e]); else UNROLL for (int e = 0; e < 4; ++e) { v2b y = {(__bf16)s[b][2 * e], (__bf16)s[b][2 * e + 1]}; PIN(y); pq[b][e] = y; } }
        else if (i < 20) { UNROLL for (int e = 0; e < 3; ++e) { const int y = (i - 18) * 3 + e, b = y >> 1, h = y & 1; lf[b][h] = (v2f){s[b][4 * h], s[b][4 * h + 1]} + (v2f){s[b][4 * h + 2], s[b][4 * h + 3]}; } }
        else if (i < 23) { const int b = i - 20; UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int e = 0; e < 2; ++e) { float x = (float)pq[b][h + 2 * e][0] + (float)pq[b][h + 2 * e][1]; PIN(x); lr[b][h][e] = x; } } };      // {q0 + q1, q4 + q5}, {q2 + q3, q6 + q7}
    auto sums = [&](int i) AI { const int b = i % 3; if (i < 3) lr[b][0] = lr[b][0] + lr[b][1]; else if (i < 6) lf[b][0] = lf[b][0] + lf[b][1]; else if (i < 9) { float x = lr[b][0][0] + lr[b][0][1], y = lf[b][0][0] + lf[b][0][1]; PIN(x); PIN(y); fin[b] = (v2f){x, y}; } else if (i < 12) tot[b] = tot[b] + fin[b]; };      // the last sums of a tile, behind the QK products of the next one. tot: {rounded, FP32}
    auto store_p1 = [&](uint32_t ps, int b) AI { v4i x; UNROLL for (int e = 0; e < 4; ++e) x[e] = __builtin_bit_cast(int, pq[b][e]); st16(ps + b * 16 * PP, x); };
    auto sum = [&](int st, int b) AI { float* e = pa[b]; if (st == 0) { const v2f x = (v2f){e[0], e[1]} + (v2f){e[2], e[3]}; e[0] = x[0]; e[1] = x[1]; } else if (st == 1) e[0] += e[1]; else sut[b] += e[0]; };   // rest of the sums of a tile, s holds the next tile already
    auto max3 = [&](float* mx) AI { UNROLL for (int x = 0; x < 8; x += 2) UNROLL for (int b = 0; b < 3; ++b) mx[b] = __builtin_fmaxf(__builtin_fmaxf(mx[b], s[b][x]), s[b][x + 1]); };
    // V to bf16 times the key's scale, block j of 16 columns: 0 both conversions, 1 and 2 half of the products each
    auto conv = [&](int j, int st) AI { v2b* d = vb[j & 1];
        if (st == 0) UNROLL for (int h = 0; h < 2; ++h) { const v8b x = __builtin_amdgcn_cvt_scale_pk8_bf16_fp8((v2u)vf[j][h], 0x7f, 0); UNROLL for (int i = 0; i < 4; ++i) d[h * 4 + i] = (v2b){x[2 * i], x[2 * i + 1]}; }
        else UNROLL for (int i = (st - 1) * 4; i < st * 4; ++i) { v2b x = d[i] * sc[j >> 2][i]; PIN(x); d[i] = x; } };
    auto vop = [&](int j) AI { v16b v; UNROLL for (int i = 0; i < 8; ++i) { v[2 * i] = vb[j & 1][i][0]; v[2 * i + 1] = vb[j & 1][i][1]; } return v; };
    auto spread = [&](const float* f, float* o6) { UNROLL for (int g = 0; g < 3; ++g) *(AS3 float*)(scr + (g * 32 + lane) * 4) = f[g]; UNROLL for (int i = 0; i < HB; ++i) o6[i] = *(AS3 float*)(scr + (i * 16 + l15) * 4); };   // [head] -> one register per 16-head block
    auto set_mb = [&]() { float x[HB], u[3]; UNROLL for (int g = 0; g < 3; ++g) u[g] = mg[g] == -__builtin_inff() ? 0.f : mg[g]; spread(u, x); UNROLL for (int b = 0; b < 3; ++b) mb[b] = wb ? x[3 + b] : x[b]; };
    auto store_ex = [&](int buf, const float* f) { UNROLL for (int b = 0; b < 3; ++b) *(AS3 float*)(A_es + buf * EB + b * 512) = f[b]; };   // [96 heads][4 quarters of the keys], pitch 32 bytes
    auto store_v = [&](const float* f) { UNROLL for (int b = 0; b < 3; ++b) *(AS3 float*)(A_es + EB + 16 + b * 512) = f[b]; };
    auto load_vn = [&]() { UNROLL for (int g=0;g<3;++g) { v4f z=*(AS3 v4f*)(A_el + EB + 16 + g*1024); vn[g]=(z[0]+z[1])+(z[2]+z[3]); } };
    auto load_ex = [&](int buf) { UNROLL for (int g = 0; g < 3; ++g) xe[g] = *(AS3 v4f*)(A_el + buf * EB + g * 1024); };
    auto ex_max = [&](int g) { return __builtin_fmaxf(__builtin_fmaxf(xe[g][0], xe[g][1]), __builtin_fmaxf(xe[g][2], xe[g][3])); };
    auto ex_sum = [&](int g) { return (xe[g][0] + xe[g][1]) + (xe[g][2] + xe[g][3]); };
    fr = next_row(r0, fs, fn); const bool any = fr < r1; if (any) { idn = load_ids(fs, fn, 0); inr = fr; inb = 0; ins = fs; inn = fn; if constexpr (BF) { UNROLL for (int i = 0; i < PUMP0; ++i) if (fr < r1) fetch_one(); SB(); qp.store(a.q, N, r0, 0, w, lane, L, PITCH, [&](int i) AI { if (i < 8 - PUMP0 && fr < r1) fetch_one(); SB(); }); } else pump(); landed(3); bsig(); bwait(); }      // the barrier covers the packed Q as it covers the fetched one: bsig waits for all LDS stores
    code_late<0, late>(pc0);                                                                       // every wave comes here, with and without keys
    // One row again with its true maxima, tile by tile in the spare slot, Q is still in the registers. Two passes: maxima, then everything. All waves take this path together.
    auto slow = [&](int rs, int n, int nt, int rem) __attribute__((always_inline)) {
        const uint32_t X = NS * SLOT; float mx[3]; UNROLL for (int b = 0; b < 3; ++b) { mx[b] = -__builtin_inff(); vs[b] = sut[b] = 0.f; }
        for (int pass = 0; pass < 2; ++pass) {
            for (int t = 0; t < nt; ++t) {
                const int p0 = t * 32 + w * 8 + (lane & 7); uint32_t v = ids[rs + (p0 < n ? p0 : 0)]; const uint32_t mxs = (uint32_t)a.slots - 1; v = v < mxs ? v : mxs;
                v4i x, y; UNROLL for (int i = 0; i < 4; ++i) { x[i] = RL((int)v, i); y[i] = RL((int)v, i + 4); }
                gather8<CP>(RFL(L + X + w * 8 * PITCH), rfl64((uint64_t)a.kv), a.slots, x, y); twait(0); bsig(); bwait();
                { const uint32_t kb = opq(A_k + X), sb = opq(A_ks + X); UNROLL for (int i = 0; i < 18; ++i) load_k(kb, i); UNROLL for (int j = 0; j < 3; ++j) load_ks(sb, j); } SB();
                UNROLL for (int i = 0; i < 15; ++i) qk(i);
                if (t == nt - 1) UNROLL for (int i = 0; i < 8; ++i) if (16 * wa + 8 * lhi + i >= rem) UNROLL for (int b = 0; b < 3; ++b) s[b][i] = -__builtin_inff();
                if (pass == 0) { max3(mx); bsig(); bwait(); continue; }                                       // every wave has read the slot
                UNROLL for (int i = 0; i < 21; ++i) sm(i, A_ps); UNROLL for (int st = 0; st < 3; ++st) UNROLL for (int b = 0; b < 3; ++b) sum(st, b);
                store_sc(A_ss); bsig(); bwait();
                UNROLL for (int i = 0; i < 12; ++i) load_p(A_pl, i >> 1, i & 1); UNROLL for (int i = 0; i < 4; ++i) load_sc(A_sl, i >> 1, i & 1); { const uint32_t v0 = opq(A_v + X); UNROLL for (int i = 0; i < 16; ++i) load_v(v0, i >> 1, i & 1); } SB();
                UNROLL for (int j = 0; j < 8; ++j) { UNROLL for (int st = 0; st < 3; ++st) conv(j, st); UNROLL for (int i = 0; i < HB; ++i) acc[i][j] = pv1(vop(j), p[i], acc[i][j]); SB(); }
                bsig(); bwait();
            }
            if (pass == 0) { UNROLL for (int b = 0; b < 3; ++b) mx[b] *= a.scale; store_ex(0, mx); bsig(); bwait(); load_ex(0); SB(); UNROLL for (int g = 0; g < 3; ++g) mg[g] = ex_max(g); set_mb(); SB(); }
        }
        store_ex(1, sut); store_v(vs); bsig(); bwait(); load_ex(1); load_vn(); SB(); UNROLL for (int g = 0; g < 3; ++g) lg[g] = ex_sum(g); bsig(); bwait();
    };
    bool have_q = false;
    for (int r = r0; r < r1; ++r) {
        int rs, n; row_info(cb, r, rs, n);
        if (__builtin_expect(n <= 0, 0)) {                                                                                     // no key of this rank: zeros and -inf
            const v4u z = {0, 0, 0, 0}; UNROLL for (int i = 0; i < 48; ++i) __builtin_amdgcn_raw_buffer_store_b128(z, rout, lane * 16, ((uint32_t)r * NH + w * 24) * 1024u + i * 512, 0);
            if (w < 3) a.lse[(int64_t)r * NH + w * 32 + lane] = -__builtin_inff(); continue;
        }
        const int nt = (n + 31) / 32, rem = n - (nt - 1) * 32;
        // ---- row start: Q and tile 0. The 3 items and tile 0 are complete for all waves ----
        if (!have_q) { q_base(0); const uint32_t s3 = slot_of(3), kb = opq(A_k + s3), sb = opq(A_ks + s3); UNROLL for (int i = 0; i < 84; ++i) load_next(i, kb, sb); }
        SB(); ci += 3; cslot = cslot + 3 >= NS ? cslot + 3 - NS : cslot + 3;                               // cslot: slot of tile 0
        float mx[3]; UNROLL for (int b = 0; b < 3; ++b) { mx[b] = -__builtin_inff(); vs[b] = sut[b] = 0.f; }
        auto mask_tail = [&]() { UNROLL for (int i = 0; i < 8; ++i) if (16 * wa + 8 * lhi + i >= rem) UNROLL for (int b = 0; b < 3; ++b) s[b][i] = -__builtin_inff(); };
        UNROLL for (int i = 0; i < 15; ++i) { qk(i); if (i == 0) store_sc(A_ss); SB(); }
        if (nt == 1 && rem < 32) mask_tail();
        max3(mx); UNROLL for (int b = 0; b < 3; ++b) mx[b] *= a.scale;
        store_ex(0, mx); if (nt > 1) landed(ci + 1);
        bsig(); bwait(); freed = ci; pump();                                                              // the slots of the row before and of Q are free
        load_ex(0); { const uint32_t v0 = opq(A_v + slot_of(0)); UNROLL for (int i = 0; i < 16; ++i) load_v(v0, i >> 1, i & 1); UNROLL for (int i = 0; i < 4; ++i) load_sc(A_sl, i >> 1, i & 1); }
        if (nt > 1) { const uint32_t s1 = slot_of(1), kb = opq(A_k + s1), sb = opq(A_ks + s1); UNROLL for (int j = 0; j < 3; ++j) load_ks(sb, j); UNROLL for (int i = 0; i < 18; ++i) load_k(kb, i); }
        SB(); UNROLL for (int g = 0; g < 3; ++g) mg[g] = ex_max(g);
        set_mb(); SB();
        UNROLL for (int b = 0; b < 3; ++b) tot[b] = (v2f){0.f, 0.f};
        UNROLL for (int i = 0; i < 23; ++i) soft(i); UNROLL for (int b = 0; b < 3; ++b) store_p1(A_ps, b);
        if (nt > 1) store_sc(A_ss + 512);
        SB();
        // ---- tiles ----
        bool bad = false;
        uint32_t pt = 0, ct = 512, so1 = slot_of(1), so2 = slot_of(2);                                    // for tile t: buffers of P(t - 1) and of its V scales, slots of the tiles t and t + 1
        auto body = [&](auto hv, auto hk, auto first, int t) AI {                                                      // HV: tile t exists, HK: tile t + 1 exists
            constexpr bool HV = decltype(hv)::value, HK = decltype(hk)::value;
            const uint32_t bp = pt, bn = pt ^ PB, sn = ct, sx = ct ^ 512, s1 = so1, s2 = so2;
            uint32_t pl = A_pl + bp, ps = 0, v1 = 0, k2 = 0, b2 = 0, sl = 0, ss = 0, sg = 0; if (!HV) PIN(pl);
            // sg: scales of the V block of this wave in the next tile
            auto addr = [&](int i) AI { if (i == 0) { ps = A_ps + bn; PIN(pl); PIN(ps); } if (i == 1) { v1 = A_v + s1; k2 = A_k + s2; PIN(v1); PIN(k2); } if (i == 2) { b2 = A_ks + s2; ss = A_ss + sx; PIN(b2); PIN(ss); } if (i == 13) { sl = A_sl + sn; PIN(sl); } };
            if (HV) UNROLL for (int i = 0; i < 15; ++i) {
                qk(i); addr(i);
                if (i >= 4 && i < 7) { sums((i - 4) * 2); sums((i - 4) * 2 + 1); } if (i >= 7 && i < 13) sums(i - 1);
                if (i == 1 && HK) { if (fr < r1) twait(NS-3); else twait(0); }
                if (i == BS) bsig(); if (i == 3) { bwait(); UNROLL for (int x = 0; x < 12; ++x) load_p(pl, x >> 1, x & 1); SB(); }
                // At row start pump() fills all free slots or exhausts the stream.
                // Each following body releases exactly one more slot, so no while loop is needed.
                if (i == 9) { SB(); freed = ci + 1; if (fr < r1) fetch_one(); }
                if (i >= 11 && i < 14) conv(0, i - 11);                                                   // block 0 of V(t - 1)
                SB();
            } else {
                UNROLL for (int i = 0; i < 12; ++i) sums(i); UNROLL for (int b = 0; b < 3; ++b) { vs[b] = tot[b][0]; sut[b] = tot[b][1]; }
                store_ex(1, sut); store_v(vs); landed(ci + 4); bsig(); bwait(); freed = ci + 1; if (fr < r1) fetch_one();                    // the next row's Q and tile 0
                UNROLL for (int i = 0; i < 12; ++i) load_p(pl, i >> 1, i & 1); load_ex(1); load_vn(); SB();
                UNROLL for (int st = 0; st < 3; ++st) conv(0, st);
                UNROLL for (int g = 0; g < 3; ++g) lg[g] = ex_sum(g);
                bad = ballot(!(lg[0] <= TH) || !(lg[1] <= TH) || !(lg[2] <= TH)) != 0;
                if (__builtin_expect(bad, 0)) { UNROLL for (int i = 0; i < HB; ++i) UNROLL for (int j = 0; j < 8; ++j) acc[i][j] = (v8f)(0.f); return; } SB();
            }
            if (HV && !HK && rem < 32) mask_tail();
            uint32_t nk = 0, nb = 0; if (!HV) { const uint32_t s4 = slot_of(4); nk = opq(A_k + s4); nb = opq(A_ks + s4); q_base(1); } SB();
            UNROLL for (int m = 0; m < 48; ++m) {
                const int j = m / 6, i = m % 6; acc[i][j] = pv1(vop(j), p[i], decltype(first)::value ? (v8f)(0.f) : acc[i][j]);
                if (j < 7 && i >= 1 && i < 4) conv(j + 1, i - 1);
                if (HV) {
                    if (i == 0) soft(3 * j); if (i > 3) soft(3 * j + i - 3);
                    if (HK && m == KG) { SB(); sg = *(AS3 int*)(b2 + (wb ? 8 : 0)); UNROLL for (int x = 0; x < 18; ++x) load_k(k2, x); }
                    if (HK && m == SG) { sg = (sg & 0x00FF00FFu) << 7; PIN(sg); }
                    if (m == VG) { SB(); if (HK) UNROLL for (int x = 0; x < 3; ++x) load_ks(b2, x); UNROLL for (int b = 0; b < 3; ++b) store_p1(ps, b); if (HK) { *(AS3 uint16_t*)ss = (uint16_t)sg; *(AS3 uint16_t*)(ss + 64) = (uint16_t)(sg >> 16); }
                        UNROLL for (int x = 0; x < 4; ++x) load_sc(sl, x >> 1, x & 1); UNROLL for (int x = 0; x < 16; ++x) load_v(v1, x >> 1, x & 1); }
                } else {                                                                                      // Q, K and scales of the next row's tile 0
                    if (PRE) UNROLL for (int x = m * 7 / 4; x < (m + 1) * 7 / 4; ++x) load_next(x, nk, nb);
                }
                SB();
            }
        };
        int t = 1; const auto Y = std::true_type{}; const auto Z = std::false_type{};
        auto next_tile = [&]() { ++ci; cslot = cslot + 1 == NS ? 0 : cslot + 1; ++t; pt ^= PB; ct ^= 512; so1 = so2; so2 = so2 == (NS - 1) * SLOT ? 0 : so2 + SLOT; };
        if (nt == 1) body(Z, Z, Y, 1);
        else {
            if (nt == 2) body(Y, Z, Y, 1); else { body(Y, Y, Y, 1); next_tile(); for (; t < nt - 1;) { body(Y, Y, Z, t); next_tile(); } body(Y, Z, Z, t); }
            next_tile(); body(Z, Z, Z, t);
        }
        if (__builtin_expect(bad, 0)) slow(rs, n, nt, rem);
        ++ci; cslot = cslot + 1 == NS ? 0 : cslot + 1; have_q = PRE && !bad;
        // ---- output: [16 heads, 128 columns] per block through LDS, so that a store instruction writes whole 128-byte lines; LDS runs in order, one buffer is enough ----
        float iv[3], i6[HB]; UNROLL for (int g = 0; g < 3; ++g) iv[g] = __builtin_amdgcn_rcpf(mg[g] == -__builtin_inff() ? 1.f : vn[g]); spread(iv, i6); SB();
        v4u od[2][8]; const uint32_t o_s = opq(scr + l15 * OP + lhi * 16), o_l = opq(scr + lhi * OP + l15 * 16), o_v = opq(lhi * 1024 + l15 * 16 + ((uint32_t)r * NH) * 1024u + w * 256);
        // Keep the scalar address unchanged across all output vector stores.
        // Otherwise the compiler reuses a pair of SGPRs and inserts an xcnt
        // wait after each pair of 128-bit stores.
        
        auto o_store = [&](int i) AI { UNROLL for (int j = 0; j < 8; ++j) { const v8f x = acc[i][j] * i6[i]; v8b y; UNROLL for (int e = 0; e < 8; ++e) y[e] = (__bf16)x[e]; st16(o_s + j * 32, (v4i)y); } SB(); UNROLL for (int e = 0; e < 8; ++e) od[i & 1][e] = (v4u)ld16(o_l + e * 2 * OP); SB(); };
        auto o_write = [&](int i) AI { UNROLL for (int e = 0; e < 8; ++e) __builtin_amdgcn_raw_buffer_store_b128(od[i & 1][e], rout, o_v + ((i * 16 + e * 2) * 1024u), 0, 0); SB(); };
        o_store(0); UNROLL for (int i = 1; i < HB; ++i) { o_store(i); o_write(i - 1); } o_write(HB - 1);
        if (w < 3) { const float m = w == 0 ? mg[0] : w == 1 ? mg[1] : mg[2], l = w == 0 ? lg[0] : w == 1 ? lg[1] : lg[2]; a.lse[(int64_t)r * NH + w * 32 + lane] = (m + __builtin_amdgcn_logf(l)) * 0.6931471805599453f; }
    }
}
// One workgroup per row, any number of rows. No group reads or writes anything of another one.
template <int BF> void start(const Args& a, dim3 grid, hipStream_t st) {
    if (a.ranks == 2) k_fused<0, BF, 2><<<grid, 128, 0, st>>>(a); else if (a.ranks == 8) k_fused<0, BF, 8><<<grid, 128, 0, st>>>(a); else k_fused<0, BF, 4><<<grid, 128, 0, st>>>(a);
}
extern "C" void launch_fused(const Args* p, hipStream_t st) { Args a = *p; a.inv = (unsigned)(((1ull << 32) + a.page - 1) / a.page); if (a.bf16) { if (a.prod) { fprintf(stderr, "sparse_decode: BF16 scores with the ranks behind the rows are not built\n"); abort(); } start<1>(a, a.rows, st); } else start<0>(a, a.rows, st); }      // BF16 queries come only with the ranks first
