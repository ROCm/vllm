// Sparse MLA prefill on the fp8_k3_mla_640 cache, all 96 heads of a query in one workgroup (gfx1250). Same arithmetic as the version before (Dec 24, 2026), other order of the work.
// Every vector and LDS instruction of a tile has a fixed place behind a product. Rule: a memory instruction stands at least 8 vector instructions behind the ones that write its registers, so the queue of products never drains.
// Build with -mllvm -amdgpu-expert-scheduling-mode, then relax.py (exact waits), and check the listing with hazard.py and barrier.py. -DTH=1.f sends nearly every row through the second pass (test build).
//
// The rows of a group are one stream of tiles of 32 keys. Step T: QK(T) and a barrier, then PV(T - 1). Behind the products of PV(T - 1) run the softmax of tile T, the loads of V(T) and K(T + 1) and the scales.
// The stream does not stop at the end of a row: QK of the next row's first tile runs in front of the last PV of the old row, its Q loads behind the PV before that one. Steps of a row: first, second, middle ..., last.
// A row has at least 3 tiles, missing tiles hold only masked keys. The base of the exponent is the maximum of the first tile (one more barrier in the first step).
// A row whose sum passes TH = 2^60 is done again after the stream, with its true maximum. No atomics, no polling.
#include "tdm.h"
#include <type_traits>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-inline"
__device__ void ll_wait_load(short) __asm("llvm.amdgcn.s.wait.loadcnt");
__device__ void ll_wait_store(short) __asm("llvm.amdgcn.s.wait.storecnt");
#pragma clang diagnostic pop
#ifndef TH
#define TH 0x1p60f
#endif
#ifndef RING
#define RING 11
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
#define PIN(x) asm volatile("" : "+v"(x))                                                                 // the value is computed here and not later
#define SPIN(x) asm volatile("" : "+s"(x))                                                                // the same for a scalar: vector additions of it run in the fast pipe, a multiply-add would not
#define KEEP(x) asm volatile("" :: "v"(x))                                                                // the registers of the value stay in use until here
#include "../peer.h"
constexpr float INF = __builtin_inff();
constexpr int NH = 96, HB = 6, NS = RING, PITCH = 720, SLOT = 32 * PITCH, PP = 80;                     // PP: pitch of a head in the P buffer
constexpr int O_P = NS * SLOT, PB = NH * PP, O_EX = O_P + 2 * PB, EB = NH * 32, O_SC = O_EX + 2 * EB, O_OUT = O_SC + 4 * 512, OP = 272, OB = 16 * OP, O_SPR = O_OUT + 4 * 2 * OB, O_BAD = O_SPR + 4 * 384, O_NB = O_BAD + 1024, LDSB = O_NB + 16;
static_assert(LDSB <= 327680 && NS >= 7);
// Queries use [4, rows, 24, 640]. Each contiguous eight-head group
// belongs to one rank, including in the overflow replay.
DI int q_record(int row, int head, int rows) {
    return ((head / 24) * rows + row) * 24 + head % 24;
}
struct Args { const char* q; const char* kv; const int* idx; const int* indptr; __bf16* out; float* lse; int rows, slots, lbs, blk_rows, tot_rows; float scale; };   // out [rows, 96, 512], lse [rows, 96], both dense
DI uint32_t ballot(bool b) { return __builtin_amdgcn_ballot_w32(b); }
DI v4i ld16(uint32_t a) { return *(AS3 v4i*)a; }
DI void st16(uint32_t a, v4i v) { *(AS3 v4i*)a = v; }
template <int R> DI v8f qk1(v16i k, v16i q, v8f c, int ks, int qs) { return __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, k, 0, q, 0, c, R, 0, ks, R, 0, qs, false, false); }
DI v8f pv1(v16b v, v16b p, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, v, 0, p, 0, c, false, false); }
template <int CP> DI void gather8(uint32_t lds, uint64_t ga, uint32_t nrow, v4i a, v4i b) {                // 8 whole records, 32-bit row numbers
    v4i g0 = {(int)0xC0000001u, (int)lds, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))};
    v8i g1 = {g1w0<4>(), (int)(640u << 16), (int)(nrow << 16), (int)((nrow >> 16) | (640u << 16)), 8, 640, 1 << 16, 0};
    v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0}; __builtin_amdgcn_tensor_load_to_lds(g0, g1, a, b, z8, CP);
}
struct RowBlk { int base; v2i v; };
typedef v4i v4ia __attribute__((aligned(4)));
DI int scan32(int x) {                                                                                    // sum over the lanes up to this one
    UNROLL for (int i = 0; i < 4; ++i) { constexpr int D[4] = {0x111, 0x112, 0x114, 0x118}; x += i == 0 ? __builtin_amdgcn_update_dpp(0, x, D[0], 15, 15, false) : i == 1 ? __builtin_amdgcn_update_dpp(0, x, D[1], 15, 15, false) : i == 2 ? __builtin_amdgcn_update_dpp(0, x, D[2], 15, 15, false) : __builtin_amdgcn_update_dpp(0, x, D[3], 15, 15, false); }
    const int h = RL(x, 15); return x + (__builtin_amdgcn_mbcnt_lo(-1, 0) > 15 ? h : 0);
}
// ---- which rows a group takes: consecutive ones, borders at equal parts of the cost, nearest row. Every wave finds the same two borders by itself ----
// Cost of a row in keys (a tile of 32 keys takes 770 clk, the end of a row 2,550): its keys, at least 80 (a row has three tiles or more), and 122.
DI int row_cost(int n) { return (n > 80 ? n : 80) + 122; }
// Limit: 16 blocks of 16 rows per lane, 8,192 rows. Nothing behind indptr[N] is read: quads only from whole blocks, the entry behind the last whole block and the rows after it by themselves.
template <int I, int S, class T> DI void upto(int n, T&& f) { if constexpr (I < S) { if (I < n) { f(I); upto<I + 1, S>(n, f); } } }      // f(0), f(1), ... f(n - 1), unrolled, n <= S
DI void split(const AS1 int* ip, int N, uint32_t g, uint32_t G, RowBlk& rb, int& r0, int& r1) {
    constexpr int S = 16; const int lane = __builtin_amdgcn_mbcnt_lo(-1, 0), nb = (N + 511) / 512, full = N / 16, q0 = lane * nb * 4; v4i v[4 * S]; int F[S];
    auto quad = [&](int k) AI { return *(const AS1 v4ia*)(ip + 4 * (k < 4 * full ? k : 4 * full - 1)); };
    auto rows = [&](int p) AI { return *(const AS1 v2ia*)(ip + (p < N ? p : N - 1)); };
    upto<0, S>(full > 0 ? nb : 0, [&](int s) AI { UNROLL for (int i = 0; i < 4; ++i) v[4 * s + i] = quad(q0 + 4 * s + i); });
    int u[9]; const int gl = lane * 8; auto at = [&](int i) AI { const int x = gl + i; return (int)((uint32_t)(x < (int)G ? x : (int)G) * (uint32_t)N / G); }; UNROLL for (int i = 0; i < 9; ++i) u[i] = ip[at(i)]; const int gr = (int)(g * (uint32_t)N / G); const v2i wr = rows(gr + lane);      // wr: the lengths of the first rows if the borders are at equal numbers of rows
    const int e = ip[(lane + 1) * nb < full ? (lane + 1) * nb * 16 : full * 16], z = ip[full * 16]; const v2i t = rows(full * 16 + lane); int sum = 0;      // e: first entry of the next lane, z: the one behind the last whole block, t: the rows after it
    upto<0, S>(nb, [&](int s) AI { F[s] = lane * nb + s < (N + 15) / 16 ? sum : 1 << 28; int c = 16 * 122, a = v[4 * s][0];
        UNROLL for (int i = 1; i <= 16; ++i) { const int b = i < 16 ? v[4 * s + (i >> 2)][i & 3] : s + 1 == S || s + 1 == nb ? e : lane * nb + s + 1 == full ? z : v[4 * (s + 1) & (4 * S - 1)][0]; c += b - a > 80 ? b - a : 80; a = b; }
        sum += lane * nb + s < full ? c : 0; });
    const int up = scan32(sum), ex = up - sum, tail = full * 16 + lane < N ? row_cost(t.y - t.x) : 0;
    const uint32_t C = 2u * (uint32_t)(RL(up, 31) + RL(scan32(tail), 31)), Q = C / G, M = C % G;
    uint32_t X[2]; int f[2], b[2]; v2i w[2];
    UNROLL for (int k = 0; k < 2; ++k) { X[k] = Q * (g + k) + M * (g + k) / G; int n = 0, m = 0;          // the last block that starts at or before X: n blocks start there, m is the cost in front of it
        upto<0, S>(nb, [&](int s) AI { const bool y = 2u * (uint32_t)(ex + F[s]) <= X[k]; n += __builtin_popcount(ballot(y)); m = y ? ex + F[s] : m; });
        f[k] = RL(m, (n - 1) / nb); b[k] = (n - 1) * 16; w[k] = rows(b[k] + lane); }
    // Rows of about the same cost: borders at equal numbers of rows, if no group gets more than the mean and half a row that way. All groups see the same numbers, so all decide alike.
    int top = 0; UNROLL for (int i = 0; i < 8; ++i) { const int m = at(i + 1) - at(i), k = u[i + 1] - u[i], c = (k > 80 * m ? k : 80 * m) + 122 * m; top = c > top ? c : top; }
    if (ballot(2u * (uint32_t)top > Q + C / (uint32_t)N) == 0) { r0 = gr; r1 = (int)((g + 1) * (uint32_t)N / G); rb = {gr, wr}; return; }
    int r[2]; UNROLL for (int k = 0; k < 2; ++k) { const bool in = b[k] + lane < N; const int c = in ? row_cost(w[k].y - w[k].x) : 0, h = f[k] + scan32(c) - c; r[k] = b[k] + __builtin_popcount(ballot(in && 2u * (uint32_t)h + c <= X[k])); }      // rows whose middle is at or before X
    r0 = r[0]; r1 = r[1]; rb = {b[0], w[0]};
}
// Code prefetch. The hardware prefetches only the first 32,640 bytes of a kernel at launch. PF0..PF1: 4 KB pages of this kernel's own code that are prefetched at the start,
// PFT: lines of 128 bytes of the page after them. Pages must end inside the code of the kernel (check with codesize.py). MODE bit 24 allows prefetches.
#ifndef PF0
#define PF0 0
#endif
#ifndef PF1
#define PF1 0
#endif
#ifndef PFT
#define PFT 0
#endif
template <int A, int B> DI void code_at() { if constexpr (A < B) { asm volatile("s_prefetch_inst_pc_rel %0, null, 31" :: "n"(A * 4096)); code_at<A + 1, B>(); } }
DI void code_prefetch() {
    if constexpr (PF1 > PF0) { asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); code_at<PF0, PF1>(); if constexpr (PFT > 0) asm volatile("s_prefetch_inst_pc_rel %0, null, %1" :: "n"(PF1 * 4096), "n"(PFT - 1)); }
}
// ---- places of the LDS loads behind product m of PV: block of V, load of K (-1: none). [0]: middle and last tiles, [1]: first tile, where nothing may be open around its second barrier (products 4 to 13) ----
constexpr int VAT[2][48] = {{ 0, -1, -1, -1,  1, -1, -1, -1, -1, -1,  2, -1, -1, -1, -1, -1,  3, -1, -1, -1, -1, -1,  4, -1, -1, -1, -1, -1,  5, -1, -1, -1, -1, -1,  6, -1, -1, -1, -1, -1,  7, -1, -1, -1, -1, -1, -1, -1},
                            {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  1, -1, -1,  2, -1,  3, -1, -1, -1,  4, -1, -1, -1,  5, -1, -1, -1, -1, -1,  6, -1, -1, -1, -1, -1,  7, -1, -1, -1, -1, -1, -1, -1}};
constexpr int KAT[2][48] = {{-1, -1,  0,  1, -1,  2,  3,  4,  5,  6, -1,  7,  8,  9, 10, 11, -1, 12, 13, 14, 15, -1, -1, 16, 17, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
                            {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  1, -1,  2, -1,  3,  4,  5, -1,  6,  7,  8, -1,  9, 10, 11, 12, 13, -1, 14, 15, 16, 17, -1, -1, -1, -1, -1, -1, -1, -1, -1}};
#ifndef CHK
#define CHK 40
#endif
constexpr int KS_AT[2] = {17, 20}, SC0_AT = 21, ST_AT = 39, QL0 = 2, QL1 = 40, RL_AT = 4, GO_AT = 13, CHK_AT = CHK;                            // K scales, first half of the V scales (two loads), stores of P (three places) and of the scales, first and last + 1 place of the next row's Q
template <int CP> __global__ __launch_bounds__(128) __attribute__((amdgpu_num_vgpr(1024))) void k_sm97_peerq(Args a, Push send) {
    // Only the last groups broadcast the second 3,840 rows. These groups
    // never access the first Q buffer or use a workgroup barrier.
    constexpr unsigned attention_groups = 160;
    if (blockIdx.x >= attention_groups) {
        broadcast_half<96,attention_groups>(send);
        return;
    }
    __shared__ __align__(256) char lds[LDSB];
    code_prefetch();
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1");
    const uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds;
    int lane = threadIdx.x & 31; const int w = RFL(threadIdx.x >> 5), wa = w >> 1, wb = w & 1; int l15 = lane & 15, lhi = lane >> 4;
    const AS1 int* const ip = (const AS1 int*)a.indptr; const int N = a.rows;
    int r0, r1; RowBlk fb; { int n_ = N; const AS1 int* i_ = ip; SPIN(n_); SPIN(i_); split(i_, n_, blockIdx.x, attention_groups, fb, r0, r1); SPIN(r0); SPIN(r1); SPIN(fb.base); }      // SPIN: the stream does not keep what this part has computed
    RowBlk cb = fb;
    if (r0 >= r1) return;
    const __amdgpu_buffer_rsrc_t rout = __builtin_amdgcn_make_buffer_rsrc((void*)a.out, 0, (uint32_t)N * (NH * 1024u), 0);
    auto bsig = [&]() AI { SB(); ll_wait_ds(0); __builtin_amdgcn_s_barrier_signal(-1); SB(); };
    auto bwait = [&]() AI { SB(); __builtin_amdgcn_s_barrier_wait(-1); SB(); };
    auto my_lane = [&]() AI { int all = -1; SPIN(all); int x = __builtin_amdgcn_mbcnt_lo(all, 0); PIN(x); return x; };      // the lane number without a register that stays in use (all 32 lanes are active everywhere)
    auto row_info = [&](RowBlk& b, int r, int& s, int& n) AI { if ((unsigned)(r - b.base) >= 32u) { b.base = r; const int p = r + my_lane(); b.v = *(const AS1 v2ia*)(ip + (p < N ? p : N - 1)); } s = RL(b.v.x, r - b.base); n = RL(b.v.y, r - b.base) - s;
        // ip is still the prefix sum for split and counts. Each row's
        // valid slots now occupy idx[r, :n], with 2048 columns allocated.
        s = r * 2048;
    };
    // ---- fetch side: items of 32 records, for each row 3 of Q, then its tiles. NS slots in a ring. Behind the last row it goes on with records that nobody reads, so the number of open loads is known at every place ----
    // Lanes fj, fj + 1 of idc hold the 8 record numbers of this wave for the next item. fcheck: at the first Q item and at every 16th tile idc gets the next numbers. frl: readlanes (a scalar instruction behind a readlane waits for it,
    // so none may follow for about 4 products). fgo: the load itself.
    v4u idc = {0, 0, 0, 0}, idn = {0, 0, 0, 0}; int inr = 0, inb = 0, ins = 0, inn = 0;                    // idn: ids of block inb (512 keys) of row inr, asked for early
    auto next_row = [&](int r, int& s, int& n) { while (r < r1) { row_info(fb, r, s, n); if (n > 0) break; ++r; } return r; };
    auto tiles_of = [&](int n) { const int t = (n + 31) >> 5; return t < 3 ? 3 : t; };
    auto load_ids = [&](int s, int n, int b) { const int ln = my_lane(), p0 = b * 512 + (ln >> 1) * 32 + w * 8 + (ln & 1) * 4; v4u v;
        UNROLL for (int i = 0; i < 4; ++i) v[i] = ((const AS1 uint32_t*)a.idx)[s + (p0 + i < n ? p0 + i : 0)];                    // inactive keys: the row's first id
        return v; };
    const uint32_t fl0 = RFL(L + w * 8 * PITCH); uint32_t fo = 0, ga0 = 0, ga1 = 0, nr0 = 0, nr1 = 0; int fj = 0, fj1 = 1, left = 0, ft = 0, fend = 0; v4i fx, fy;      // left: items until the next look at idc, ft: next tile of the row at that moment
    auto desc = [&](uint64_t ga, uint32_t nrow) AI { uint32_t hi = (uint32_t)(ga >> 32); SPIN(hi); SPIN(nrow); ga0 = (uint32_t)ga; ga1 = (hi & 0x01FFFFFFu) | (2u << 30); nr0 = nrow << 16; nr1 = (nrow >> 16) | (640u << 16); };
    auto fcheck = [&]() AI {
        if (__builtin_expect(left == 0, 0)) {
            if (ft == fend) {                                                                             // Q of row inr
                // frl reads lanes 0..5 for the three Q items. Keep unused lanes in range too.
                const int ln = my_lane(), tile = ln < 6 ? ln >> 1 : 0;
                const int head = tile * 32 + w * 8 + (ln & 1) * 4;
                const int b = q_record(inr < N ? inr : N - 1, head, N);
                UNROLL for (int i = 0; i < 4; ++i) idc[i] = b + i;
                desc((uint64_t)a.q, N * NH); left = 3; ft = 0; fend = tiles_of(inn);
            } else {                                                                                      // the block that was asked for 16 tiles ago; ask for the one after it
                ll_wait_load(0); SB(); const uint32_t last = (uint32_t)a.slots - 1; UNROLL for (int j = 0; j < 4; ++j) { uint32_t x = idn[j] < last ? idn[j] : last; PIN(x); idc[j] = x; } SB();      // PIN: done before the next loads write idn, otherwise they get other registers and a copy waits for them
                if ((inb + 1) * 512 < inn) ++inb; else { int s = 0, n = 0; const int r = next_row(inr + 1, s, n); inr = r; inb = 0; if (r < r1) { ins = s; inn = n; } }
                if (inr < r1) idn = load_ids(ins, inn, inb);
                desc((uint64_t)a.kv, a.slots); left = fend - ft < 16 ? fend - ft : 16; ft += left; }
            fj = 0; fj1 = 1; } };
    auto frl = [&](int i) AI { fx[i] = RL((int)idc[i], fj); fy[i] = RL((int)idc[i], fj1); };
    auto fgo = [&]() AI {
        const v4i g0 = {(int)0xC0000001u, (int)(fl0 + fo), (int)ga0, (int)ga1}; const v8i g1 = {g1w0<4>(), (int)(640u << 16), (int)nr0, (int)nr1, 8, 640, 1 << 16, 0}, z8 = {0, 0, 0, 0, 0, 0, 0, 0};
        __builtin_amdgcn_tensor_load_to_lds(g0, g1, fx, fy, z8, CP); fo = fo == (NS - 1) * SLOT ? 0 : fo + SLOT; fj += 2; fj1 += 2; --left; };
    auto fetch = [&]() AI { UNROLL for (int i = 0; i < 4; ++i) frl(i); SB(); fgo(); SB(); fcheck(); };      // the look at idc for the item after this one
    // ---- compute side ----
    v8f acc[HB][8]; v16i q[3][5]; int qs[3][3]; v16i k[5]; int ks[3]; v8f s[3]; v16b p[HB]; v2i vf[8][2]; v2b vb[2][8], sc[2][8], pc[3][4]; float mg[3], lg[3], mb[3], vn[3]; v2f tot[3], lr[3][2], lf[3][2], fin[3]; uint32_t qb[3], qsb[3];
    uint32_t so = 3 * SLOT, sn = 4 * SLOT, pt = 0, ct = 0;                                                // offsets: slot of tile T and of T + 1, buffer for P (2, T modulo 2) and for the scales (4, T modulo 4)
    auto wrap = [&](uint32_t x) AI { return x >= (uint32_t)(NS * SLOT) ? x - (uint32_t)(NS * SLOT) : x; };
    auto slot_of = [&](int d) AI { return d == 0 ? so : d == 1 ? sn : wrap(so + (uint32_t)(d * SLOT)); };
    auto step = [&](int d) AI { so = d == 1 ? sn : wrap(so + (uint32_t)(d * SLOT)); sn = wrap(so + SLOT); pt ^= PB; ct = (ct + 512) & 1536; };
    uint32_t A_k, A_ks, A_v, A_pl, A_ps, A_sl, A_ss;
    auto warm = [&]() AI {
        A_k = L + (16 * wa + l15) * PITCH + lhi * 16; A_ks = L + (16 * wa + l15) * PITCH + 640 + lhi * 4;
        A_v = L + (16 * lhi + (lane >> 3 & 1) * 4 + (lane & 3)) * PITCH + w * 144 + (lane >> 2 & 1) * 8;    // tr8 transposes over the lanes {b..b+3, b+8..b+11}
        A_pl = L + O_P + l15 * PP + lhi * 32; A_ps = L + O_P + (48 * wb + l15) * PP + (16 * wa + 8 * lhi) * 2;
        A_sl = L + O_SC + 2 * w * 64 + lhi * 32; A_ss = L + O_SC + (wb * 4 + lhi * 2) * 64 + (16 * wa + l15) * 2; };
    warm();
    const uint32_t scr = L + O_OUT + w * 2 * OB; uint32_t A_es, A_el, A_eb, A_sps, A_spl, o_s, o_l, o_c;    // used once per row: computed there, so that no register holds them in the middle tiles
    v2f sc2 = {a.scale, a.scale}; PIN(sc2);
    auto cold1 = [&]() AI { const int ln = my_lane(), f = ln & 15; A_es = L + O_EX + (48 * wb + f) * 32 + (2 * wa + (ln >> 4)) * 4; A_el = L + O_EX + ln * 32; A_eb = L + O_EX + (48 * wb + f) * 32; PIN(A_es); PIN(A_el); PIN(A_eb); };
    auto cold2 = [&]() AI { const int ln = my_lane(), f = ln & 15, h = ln >> 4; A_sps = L + O_SPR + w * 384 + ln * 4; A_spl = L + O_SPR + w * 384 + f * 4; o_s = scr + f * OP + h * 16; o_l = scr + h * OP + f * 16; o_c = h * 1024 + f * 16 + w * 256; PIN(A_sps); PIN(A_spl); PIN(o_s); PIN(o_l); PIN(o_c); o_c &= 2047; };      // o_c: place of this lane in a row of the output. 11 bits, so that the compiler puts the rest of the address into the offset field of the stores
    UNROLL for (int e = 8; e < 16; ++e) { k[4][e] = 0; UNROLL for (int b = 0; b < 3; ++b) q[b][4][e] = 0; }      // dims 576 to 639 do not exist
    // ---- loads and stores ----
    auto load_k = [&](uint32_t kb, int i) AI { const int c = i >> 2, j = i & 3; const v4i x = ld16(kb + c * 144 + j * 32); UNROLL for (int e = 0; e < 4; ++e) k[c][j * 4 + e] = x[e]; };      // 0..15 chunks 0-3, 16, 17 chunk 4
    int zero = 0, kh = 0; SPIN(zero);                                                                     // scales of a product must be in v0 to v255: the last one of a tile waits in any register (kh) and is moved shortly before its use
    auto load_ks = [&](uint32_t sb, int j) AI { const int x = *(AS3 int*)(sb + j * 8); if (j == 2) kh = x; else ks[j] = x; };                      // scale dword 2j for lanes 0-15, 2j + 1 for lanes 16-31
    auto load_v = [&](uint32_t vb_, int j, int h) AI { vf[j][h] = __builtin_amdgcn_ds_load_tr8_b64_v2i32((AS3 v2i*)(vb_ + j * 16 + h * 8 * PITCH)); };
    auto load_p = [&](uint32_t pb, int i, int h) AI { const v8b x = (v8b)ld16(pb + i * 16 * PP + h * 16); UNROLL for (int e = 0; e < 8; ++e) p[i][h * 8 + e] = x[e]; };
    auto load_sc = [&](uint32_t sb, int j, int h) AI { const v8b x = (v8b)ld16(sb + j * 64 + h * 16); UNROLL for (int e = 0; e < 4; ++e) sc[j][h * 4 + e] = (v2b){x[2 * e], x[2 * e + 1]}; };
    auto q_base1 = [&](int d, int b) AI { const int h0 = 48 * wb + b * 16; const int ln = my_lane(); const uint32_t x = L + wrap(so + (uint32_t)((d + (h0 >> 5)) * SLOT)) + ((h0 & 31) + (ln & 15)) * PITCH; qb[b] = x + (ln >> 4) * 16; qsb[b] = x + 640 + (ln >> 4) * 4; PIN(qb[b]); PIN(qsb[b]); };   // d: distance of the first Q item from tile T
    auto q_base = [&](int d) AI { UNROLL for (int b = 0; b < 3; ++b) q_base1(d, b); };
    auto load_q = [&](int i) AI {                                                                         // 63 loads: 54 pieces of 16 bytes in the order of their use, 9 scale dwords
        if (i < 54) { const int b = i % 3, n = i / 3, c = n >> 2, j = n & 3; const v4i z = ld16(qb[b] + c * 144 + j * 32); UNROLL for (int e = 0; e < 4; ++e) q[b][c][j * 4 + e] = z[e]; }
        else qs[i % 3][(i - 54) / 3] = *(AS3 int*)(qsb[i % 3] + (i - 54) / 3 * 8); };
    uint32_t sx = 0;
    auto sc_val = [&](int st) AI { if (st == 0) sx = (uint32_t)(wb ? ks[1] : ks[0]); else sx = (sx & 0x00FF00FFu) << 7; };      // 2^(e - 127) as bf16 per 64-column block
    auto sc_store = [&](uint32_t x) AI { *(AS3 uint16_t*)x = (uint16_t)sx; *(AS3 uint16_t*)(x + 64) = (uint16_t)(sx >> 16); };
    // ---- the operations of a tile, one vector instruction each ----
    auto qk = [&](int i, v8f c0) AI { const int c = i / 3, b = i % 3; s[b] = c == 0 ? qk1<0>(k[0], q[b][0], c0, ks[0], qs[b][0]) : (c & 1) ? qk1<1>(k[c], q[b][c], s[b], ks[c >> 1], qs[b][c >> 1]) : qk1<0>(k[c], q[b][c], s[b], ks[c >> 1], qs[b][c >> 1]); };
    auto s_fma = [&](int b, int x) AI { const v2f y = __builtin_elementwise_fma((v2f){s[b][2 * x], s[b][2 * x + 1]}, sc2, (v2f){-mb[b], -mb[b]}); s[b][2 * x] = y[0]; s[b][2 * x + 1] = y[1]; };
    auto s_exp = [&](int b, int e) AI { s[b][e] = __builtin_amdgcn_exp2f(s[b][e]); };
    auto s_cvt = [&](int b, int x) AI { v2b y = (v2b){(__bf16)s[b][2 * x], (__bf16)s[b][2 * x + 1]}; PIN(y); pc[b][x] = y; };
    // PV is normalized by the sum of its own rounded probabilities (r), the LSE and the overflow check use the FP32 sum (f). Order of the additions as in the version before
    auto s_f1 = [&](int b, int h) AI { lf[b][h] = (v2f){s[b][4 * h], s[b][4 * h + 1]} + (v2f){s[b][4 * h + 2], s[b][4 * h + 3]}; };
    auto s_r1 = [&](int b, int h) AI { UNROLL for (int e = 0; e < 2; ++e) { float x = (float)pc[b][h + 2 * e][0] + (float)pc[b][h + 2 * e][1]; PIN(x); lr[b][h][e] = x; } };      // {q0 + q1, q4 + q5}, {q2 + q3, q6 + q7}: one v_fma_mix_f32_bf16 per pair
    auto s_2 = [&](int b, int f) AI { if (f) lf[b][0] = lf[b][0] + lf[b][1]; else lr[b][0] = lr[b][0] + lr[b][1]; };
    auto s_3 = [&](int b) AI { float x = lr[b][0][0] + lr[b][0][1], y = lf[b][0][0] + lf[b][0][1]; PIN(x); PIN(y); fin[b] = (v2f){x, y}; };
    auto s_4 = [&](int b, bool first) AI { tot[b] = first ? fin[b] : tot[b] + fin[b]; };
    auto sums = [&](int i, bool first) AI { const int b = i % 3; if (i < 3) s_2(b, 0); else if (i < 6) s_2(b, 1); else if (i < 9) s_3(b); else if (i < 12) s_4(b, first); };                   // the 12 last steps of the sums, behind the QK products of the next tile
    auto sums_at = [&](int i, bool first) AI { if (i >= 4 && i < 7) { sums((i - 4) * 2, first); sums((i - 4) * 2 + 1, first); } if (i >= 7 && i < 13) sums(i - 1, first); };
    auto store_p1 = [&](uint32_t ps, int b) AI { v4i x; UNROLL for (int e = 0; e < 4; ++e) x[e] = __builtin_bit_cast(int, pc[b][e]); st16(ps + b * 16 * PP, x); };
    auto store_p = [&](uint32_t ps) AI { UNROLL for (int b = 0; b < 3; ++b) store_p1(ps, b); };
    auto soft = [&](int i) AI {                                                                           // softmax in 18 groups of 4 slots, first steps of the sums in 6 more
        if (i < 18) { const int b = i / 6, x = i % 6; if (x == 0) UNROLL for (int e = 0; e < 4; ++e) s_fma(b, e); else if (x < 5) { s_exp(b, 2 * x - 2); s_exp(b, 2 * x - 1); } else UNROLL for (int e = 0; e < 4; ++e) s_cvt(b, e); }
        else if (i < 20) { UNROLL for (int e = 0; e < 3; ++e) { const int y = (i - 18) * 3 + e; s_f1(y >> 1, y & 1); } }
        else if (i < 23) { UNROLL for (int e = 0; e < 2; ++e) { const int y = (i - 20) * 2 + e; s_r1(y >> 1, y & 1); } } };
    // V to bf16 times the key's scale, block j of 16 columns: two conversions behind one product, then twice four multiplies
    auto cv8 = [&](int j, int h) AI { const v8b x = __builtin_amdgcn_cvt_scale_pk8_bf16_fp8((v2u)vf[j][h], 0x7f, 0); UNROLL for (int i = 0; i < 4; ++i) vb[j & 1][h * 4 + i] = (v2b){x[2 * i], x[2 * i + 1]}; };
    auto cvm = [&](int j, int x) AI { v2b y = vb[j & 1][x] * sc[j >> 2][x]; PIN(y); vb[j & 1][x] = y; };
    auto conv = [&](int j, int i) AI { if (i == 1) { cv8(j, 0); cv8(j, 1); } if (i == 2) UNROLL for (int x = 0; x < 4; ++x) cvm(j, x); if (i == 3) UNROLL for (int x = 4; x < 8; ++x) cvm(j, x); };
    auto conv_all = [&](int j) AI { UNROLL for (int i = 0; i < 4; ++i) conv(j, i); };
    auto pv = [&](int m, bool fresh) AI { const int j = m / 6, i = m % 6; v16b v; UNROLL for (int x = 0; x < 8; ++x) { v[2 * x] = vb[j & 1][x][0]; v[2 * x + 1] = vb[j & 1][x][1]; } acc[i][j] = pv1(v, p[i], fresh ? (v8f)(0.f) : acc[i][j]); };
    auto loads = [&](int m, int F, uint32_t v1, uint32_t k2, uint32_t b2, uint32_t sl) AI {               // V and scales of tile T, K of tile T + 1
        if (VAT[F][m] >= 0) { load_v(v1, VAT[F][m], 0); load_v(v1, VAT[F][m], 1); }
        if (KAT[F][m] >= 0) load_k(k2, KAT[F][m]);
        if (m == KS_AT[F]) UNROLL for (int j = 0; j < 3; ++j) load_ks(b2, j);
        if (m == SC0_AT || m == SC0_AT + 1) load_sc(sl, 0, m - SC0_AT); };
    auto mask = [&](int left) AI { UNROLL for (int i = 0; i < 8; ++i) if (16 * wa + 8 * lhi + i >= left) UNROLL for (int b = 0; b < 3; ++b) s[b][i] = -INF; };      // keys behind the end of the row
    // ---- sums and maxima over the group: [96 heads][4 quarters of the keys], pitch 32 bytes; buffer 0 maxima, buffer 1 sums {FP32 x 4, rounded x 4} ----
    auto store_mx = [&](const float* f) AI { UNROLL for (int b = 0; b < 3; ++b) *(AS3 float*)(A_es + b * 512) = f[b]; };
    auto store_tot = [&]() AI { UNROLL for (int b = 0; b < 3; ++b) { *(AS3 float*)(A_es + EB + b * 512) = tot[b][1]; *(AS3 float*)(A_es + EB + 16 + b * 512) = tot[b][0]; } };
    v4f xb[3], xg[3], xf[3], xr[3];
    auto max4 = [&](v4f x) AI { return __builtin_fmaxf(__builtin_fmaxf(x[0], x[1]), __builtin_fmaxf(x[2], x[3])); };
    auto sum4 = [&](v4f x) AI { return (x[0] + x[1]) + (x[2] + x[3]); };
    float mt[3][3];
    auto mx1 = [&](int b, int x) AI { mt[b][x] = x < 2 ? __builtin_fmaxf(__builtin_fmaxf(s[b][3 * x], s[b][3 * x + 1]), s[b][3 * x + 2]) : __builtin_fmaxf(__builtin_fmaxf(s[b][6], s[b][7]), -INF); };
    auto mx2 = [&](int b) AI { mt[b][0] = __builtin_fmaxf(__builtin_fmaxf(mt[b][0], mt[b][1]), mt[b][2]) * a.scale; };
    auto put_max = [&]() AI { const float f[3] = {mt[0][0], mt[1][0], mt[2][0]}; store_mx(f); };
    auto load_max = [&](int i) AI { if (i < 3) xb[i] = *(AS3 v4f*)(A_eb + i * 512); else xg[i - 3] = *(AS3 v4f*)(A_el + (i - 3) * 1024); };      // for the 3 head blocks of this wave, and for heads 32 g + lane
    auto set_mb = [&](int b) AI { const float x = max4(xb[b]); mb[b] = x == -INF ? 0.f : x; };
    auto load_tot = [&](int i) AI { if (i < 3) xf[i] = *(AS3 v4f*)(A_el + EB + i * 1024); else xr[i - 3] = *(AS3 v4f*)(A_el + EB + 16 + (i - 3) * 1024); };
    // ---- end of a row: normalize, round, transpose through LDS so that a store writes whole lines of 128 bytes. A pipeline of 48 blocks [16 heads, 16 columns] ----
    float iv[3], i6[HB];
    auto inv = [&](int g, const float* M) AI { iv[g] = __builtin_amdgcn_rcpf(M[g] == -INF ? 1.f : vn[g]); };
    auto spread0 = [&]() AI { UNROLL for (int g = 0; g < 3; ++g) *(AS3 float*)(A_sps + g * 128) = iv[g]; };
    auto spread1 = [&]() AI { UNROLL for (int i = 0; i < HB; ++i) i6[i] = *(AS3 float*)(A_spl + i * 64); };      // [head] -> one register per block of 16 heads
    // Block x: multiply in step x, convert in x + 1, store in x + OS; loads start when the 8 blocks of a head block are stored, the output store waits OD steps for its load
    constexpr int OS = 4, OL = OS + 8, OD = 12, OSTEPS = 48 + OL + OD; v8f oz; v8b oy[8]; v4u od[16];
    auto out_step = [&](int x, uint32_t o_r) AI {                                                         // o_r: offset of the row
        if (x >= 1 && x < 49) { UNROLL for (int e = 0; e < 8; ++e) oy[(x - 1) & 7][e] = (__bf16)oz[e]; }
        if (x < 48) oz = acc[x >> 3][x & 7] * i6[x >> 3];
        if (x >= OS + 3 && x < 51 + OS) KEEP((v4i)oy[(x - OS - 3) & 7]);                                       // the next conversions take other registers
        if (x >= OS && x < 48 + OS) { const int y = x - OS; st16(o_s + (y >> 3 & 1) * OB + (y & 7) * 32, (v4i)oy[y & 7]); }
        if (x >= OL && x < 48 + OL) { const int y = x - OL; od[y & 15] = (v4u)ld16(o_l + (y >> 3 & 1) * OB + (y & 7) * 2 * OP); }
        if (x >= OL + OD) { const int y = x - OL - OD; __builtin_amdgcn_raw_buffer_store_b128(od[y & 15], rout, o_c | ((y >> 3) * 16 + (y & 7) * 2) * 1024u, o_r, 0); }
        SB(); };
    auto o_addr = [&](int r) AI { return (uint32_t)r * (NH * 1024u); };
    auto put_lse = [&](int r, const float* M) AI { if (w < 3) { const float m = w == 0 ? M[0] : w == 1 ? M[1] : M[2], l = w == 0 ? lg[0] : w == 1 ? lg[1] : lg[2]; ((AS1 float*)a.lse)[(int64_t)r * NH + w * 32 + my_lane()] = (m + __builtin_amdgcn_logf(l)) * 0.6931471805599453f; } };
    int nbad = 0;                                                                                         // only the count of wave 0 is used
    auto check = [&](int r) AI {                                                                          // wave 0 alone keeps the list for the second pass
        if (__builtin_expect(ballot(!(lg[0] <= TH) || !(lg[1] <= TH) || !(lg[2] <= TH)) != 0, 0)) { ++nbad; if (threadIdx.x == 0) *(AS3 uint32_t*)(L + O_BAD + ((r - r0) >> 5) * 4) |= 1u << ((r - r0) & 31); } };
    // ---- rows of the compute side ----
    int r = r0, rs = 0, n = 0, nt = 3, rem = 0;
    auto walk = [&](int x) AI {                                                                           // next row with keys. Rows without a key of this rank: zeros and -inf
        while (x < r1) { row_info(cb, x, rs, n); if (__builtin_expect(n > 0, 1)) break;
            const v4u z = {0, 0, 0, 0}; UNROLL for (int i = 0; i < 48; ++i) __builtin_amdgcn_raw_buffer_store_b128(z, rout, my_lane() * 16, ((uint32_t)x * NH + w * 24) * 1024u + i * 512, 0);
            if (w < 3) ((AS1 float*)a.lse)[(int64_t)x * NH + w * 32 + my_lane()] = -INF; ++x; }
        const int t = (n + 31) >> 5; nt = t < 3 ? 3 : t; rem = n - (nt - 1) * 32; return x; };

    // ---- the part of a step in front of PV: QK of tile T, the barrier, loads of P(T - 1) and of the second half of its V scales, the last steps of its sums ----
    uint32_t ps = 0, pl = 0, sl = 0, ss = 0, v1 = 0, k2 = 0, b2 = 0;                                      // sl keeps the buffer of tile T - 1 until product 13
    auto qkpart = [&](int i, v8f c0, int d, bool S) AI {                                                  // d: distance to the slot of the next tile of K
        qk(i, c0);
        if (i == 0) { ps = A_ps + pt; pl = A_pl + (PB - pt); PIN(pl); PIN(ps); }
        if (i == 1) { v1 = A_v + slot_of(0); k2 = A_k + slot_of(d); PIN(v1); PIN(k2); }
        if (i == 2) { b2 = A_ks + slot_of(d); ss = A_ss + ((ct + 512) & 1536); PIN(b2); PIN(ss); bsig(); }
        if (i == 3) bwait();
        if (i == 7) ks[2] = kh ^ zero;
        if (i >= 4 && i < 10) { load_p(pl, i - 4, 0); load_p(pl, i - 4, 1); } sums_at(i, S);
        if (i == 10 || i == 11) load_sc(sl, 1, i - 10); if (i == 13) { sl = A_sl + ct; PIN(sl); } };
    // ---- tile T > 0 of its row, 1 barrier. KD 0: second tile (PV starts new sums), 1: middle, 2: last (Q of the next row, masked keys) ----
    auto mid = [&](auto kd) AI {
        constexpr int KD = decltype(kd)::value; constexpr bool S = KD == 0, E = KD == 2;
        v8f c0 = (v8f)(0.f); if (E) { const int c = rem - 1 - 16 * wa - 8 * lhi; UNROLL for (int e = 0; e < 8; ++e) c0[e] = c - e < 0 ? -INF : 0.f; } SB();      // masked keys start at -inf
        UNROLL for (int i = 0; i < 15; ++i) {
            if (i == 1) twait(E ? NS - 6 : NS - 3);                                                       // tile T + 1 (last tile: Q and the first tile of the next row) is complete
            qkpart(i, c0, E ? 4 : 1, S);
            if (i >= RL_AT && i < RL_AT + 4) frl(i - RL_AT); if (i == GO_AT) fgo(); if (E && i >= 12) q_base1(1, i - 12); SB();
        }
        if (S && n < 64) { mask(n - 32); SB(); }
        UNROLL for (int m = 0; m < 48; ++m) {
            const int j = m / 6, i = m % 6; pv(m, S); conv((j + 1) & 7, i);                               // the last group prepares block 0 of tile T
            if (i == 0) soft(3 * j); if (i > 3) soft(3 * j + i - 3);
            if (m == 25) sc_val(0); if (m == 26) sc_val(1);
            loads(m, 0, v1, k2, b2, sl);
            if (m >= ST_AT && m < ST_AT + 3) store_p1(ps, m - ST_AT); if (m == ST_AT - 1) sc_store(ss); if (m == CHK_AT) fcheck();
            if (E && m >= QL0 && m < QL1) UNROLL for (int x = (m - QL0) * 63 / (QL1 - QL0); x < (m - QL0 + 1) * 63 / (QL1 - QL0); ++x) load_q(x);
            SB();
        }
    };
    // ---- first tile of a row, 2 barriers, with the last PV and the output of the row before (ro) ----
    auto first = [&](int ro) AI {
        const float mo[3] = {mg[0], mg[1], mg[2]};
        UNROLL for (int i = 0; i < 15; ++i) { if (i == 1) twait(NS - 6); qkpart(i, (v8f)(0.f), 1, false); if (i == 12) cold1(); if (i >= RL_AT && i < RL_AT + 4) frl(i - RL_AT); if (i == GO_AT) { fgo(); SB(); fcheck(); } SB(); }
        if (n < 32) { mask(n); SB(); }
        UNROLL for (int m = 0; m < 48; ++m) {
            const int j = m / 6, i = m % 6; pv(m, false); conv((j + 1) & 7, i);
            if (m < 3) { UNROLL for (int x = 0; x < 3; ++x) mx1(m, x); } if (m > 0 && m < 4) mx2(m - 1);
            if (m == 5) store_tot(); if (m == 6) put_max(); if (m == 12) bsig(); if (m == 13) bwait();
            if (m == 14 || m == 15) UNROLL for (int x = 0; x < 3; ++x) load_max((m - 14) * 3 + x); if (m == 16 || m == 17) UNROLL for (int x = 0; x < 3; ++x) load_tot((m - 16) * 3 + x);
            if (m == 18) cold2();
            if (m >= 26 && m < 29) { set_mb(m - 26); mg[m - 26] = max4(xg[m - 26]); }
            if (m >= 30 && m < 33) { lg[m - 30] = sum4(xf[m - 30]); vn[m - 30] = sum4(xr[m - 30]); } if (m == 33) check(ro); if (m == 34) UNROLL for (int g = 0; g < 3; ++g) inv(g, mo); if (m == 35) put_lse(ro, mo);
            if (m == 37) spread0(); if (m == 38) spread1();
            if (m == 25) sc_val(0); if (m == 26) sc_val(1);
            if (m >= 29) soft(m - 29);
            constexpr int FA[3] = {1, 15, 40}; UNROLL for (int f = 0; f < 3; ++f) { if (m == FA[f] || m == FA[f] + 1) { frl(2 * (m - FA[f])); frl(2 * (m - FA[f]) + 1); } if (m == FA[f] + 6) { fgo(); SB(); fcheck(); } }      // four slots came free (last tile of the old row and Q): one load behind QK, three here
            loads(m, 1, v1, k2, b2, sl);
            SB();
        }
        const uint32_t o_v = o_addr(ro);
        UNROLL for (int x = 0; x < OSTEPS; ++x) { if (x < 5) soft(19 + x); if (x >= 5 && x < 8) store_p1(ps, x - 5); if (x == 8) sc_store(ss); out_step(x, o_v); }
    };
    // ---- start: first tile of the first row, nothing before it, 1 barrier ----
    auto start = [&]() AI {
        cold1();
        const uint32_t v1 = A_v + so, k2 = A_k + sn, b2 = A_ks + sn; sl = A_sl;
        ks[2] = kh; UNROLL for (int i = 0; i < 15; ++i) { qk(i, (v8f)(0.f)); if (i == 0) { sc_val(0); sc_val(1); sc_store(A_ss); } SB(); }
        if (n < 32) { mask(n); SB(); }
        UNROLL for (int b = 0; b < 3; ++b) { UNROLL for (int x = 0; x < 3; ++x) mx1(b, x); mx2(b); } put_max(); twait(NS - 5); bsig(); bwait();
        UNROLL for (int i = 0; i < 6; ++i) load_max(i);
        UNROLL for (int m = 0; m < 48; ++m) loads(m, 0, v1, k2, b2, A_sl); SB();
        UNROLL for (int i = 0; i < 3; ++i) { set_mb(i); mg[i] = max4(xg[i]); } SB();
        UNROLL for (int i = 0; i < 24; ++i) soft(i); conv_all(0);
        store_p(A_ps); sc_val(0); sc_val(1); sc_store(A_ss + 512); SB();
        UNROLL for (int i = 0; i < 3; ++i) fetch(); SB();
    };
    // ---- end: the last PV of the last row, 1 barrier ----
    auto end = [&](int ro) AI {
        const uint32_t pl = A_pl + (PB - pt); cold1(); UNROLL for (int i = 0; i < 12; ++i) sums(i, false); store_tot(); bsig(); bwait();
        UNROLL for (int i = 0; i < 12; ++i) load_p(pl, i >> 1, i & 1); UNROLL for (int i = 0; i < 2; ++i) load_sc(sl, 1, i); UNROLL for (int i = 0; i < 6; ++i) load_tot(i); cold2(); SB();
        UNROLL for (int m = 0; m < 48; ++m) { const int j = m / 6; pv(m, false); if (j < 7) conv(j + 1, m % 6); SB(); }
        UNROLL for (int g = 0; g < 3; ++g) { lg[g] = sum4(xf[g]); vn[g] = sum4(xr[g]); inv(g, mg); } check(ro); put_lse(ro, mg); spread0(); spread1(); SB();
        const uint32_t o_v = o_addr(ro); UNROLL for (int x = 0; x < OSTEPS; ++x) out_step(x, o_v);
    };
    // Barriers of every wave, for R rows with keys and nt(r) = max(3, tiles of row r):
    //   stream       1 + 1 (start) + sum over the rows of (nt(r) - 1) + 2 (R - 1) (first) + 1 (end)
    //   list         1
    //   second pass  for each listed row with t tiles: 1 (Q) + 2 t (maxima) + 1 + 3 t (sums) + 1 + 1
    // r0, r1, R and nt come from indptr, which nobody writes during the launch. The list and its length come from LDS: wave 0 alone writes them, all waves read them behind the "list" barrier. No other branch around a barrier.
    r = walk(r0);
    if (r < r1) {
        { const uint32_t A_bad = L + O_BAD + threadIdx.x * 4; *(AS3 uint32_t*)A_bad = 0; *(AS3 uint32_t*)(A_bad + 512) = 0; }
        { int s_ = 0, n_ = 0; inr = next_row(r0, s_, n_); idn = load_ids(s_, n_, 0); ins = s_; inn = n_; }
        fcheck(); for (int i = 0; i < NS; ++i) fetch();
        twait(NS - 4); bsig(); bwait();                                                                   // Q and tile 0 are complete
        q_base(-3); { const uint32_t s0 = slot_of(0); UNROLL for (int i = 0; i < 63; ++i) load_q(i); UNROLL for (int i = 0; i < 18; ++i) load_k(A_k + s0, i); UNROLL for (int j = 0; j < 3; ++j) load_ks(A_ks + s0, j); } SB();
        start();
        for (;;) {
            step(1); mid(std::integral_constant<int, 0>{});
            for (int t = 2; t < nt - 1; ++t) { step(1); mid(std::integral_constant<int, 1>{}); }
            step(1); mid(std::integral_constant<int, 2>{});
            const int ro = r; r = walk(ro + 1); step(4);
            if (r >= r1) { end(ro); break; }
            first(ro);
        }
        twait(0);
        // ---- second pass for the rows with an overflow: true maxima, then everything, tile by tile ----
        if (threadIdx.x == 0) *(AS3 int*)(L + O_NB) = nbad;
        bsig(); bwait();
        if (__builtin_expect(RFL(*(AS3 int*)(L + O_NB)) != 0, 0)) {
            ll_wait_store(0); SB();                                                                       // the first output of these rows is written before the second one
            uint32_t X = 3 * SLOT; asm volatile("" : "+s"(X));
            for (int x = r0; x < r1; ++x) {
                if (!(RFL(*(AS3 uint32_t*)(L + O_BAD + ((x - r0) >> 5) * 4)) >> ((x - r0) & 31) & 1)) continue;
                row_info(cb, x, rs, n); const int t1 = (n + 31) >> 5, left = n - (t1 - 1) * 32; float mx[3]; lane = my_lane(); l15 = lane & 15; lhi = lane >> 4; warm();      // the addresses of this pass are not kept in registers during the stream
                UNROLL for (int i = 0; i < 3; ++i) tdm2d<4, CP>(RFL(L + i * SLOT + w * 8 * PITCH), rfl64((uint64_t)a.q + (uint64_t)q_record(x, i * 32 + w * 8, N) * 640), 640, 8, 640);
                twait(0); bsig(); bwait(); so = 0; sn = SLOT; q_base(0); UNROLL for (int i = 0; i < 63; ++i) load_q(i); SB();
                UNROLL for (int b = 0; b < 3; ++b) { mx[b] = -INF; tot[b] = (v2f){0.f, 0.f}; } UNROLL for (int i = 0; i < HB; ++i) UNROLL for (int j = 0; j < 8; ++j) acc[i][j] = (v8f)(0.f);
                for (int pass = 0; pass < 2; ++pass) {
                    for (int t = 0; t < t1; ++t) {
                        const int p0 = t * 32 + w * 8 + (my_lane() & 7); uint32_t v = ((const AS1 uint32_t*)a.idx)[rs + (p0 < n ? p0 : 0)]; const uint32_t mxs = (uint32_t)a.slots - 1; v = v < mxs ? v : mxs;
                        v4i gx, gy; UNROLL for (int i = 0; i < 4; ++i) { gx[i] = RL((int)v, i); gy[i] = RL((int)v, i + 4); }
                        gather8<CP>(RFL(L + X + w * 8 * PITCH), rfl64((uint64_t)a.kv), a.slots, gx, gy); twait(0); bsig(); bwait();
                        UNROLL for (int i = 0; i < 18; ++i) load_k(A_k + X, i); UNROLL for (int j = 0; j < 3; ++j) load_ks(A_ks + X, j); SB(); ks[2] = kh;
                        UNROLL for (int i = 0; i < 15; ++i) qk(i, (v8f)(0.f));
                        if (t == t1 - 1) mask(left);
                        if (pass == 0) { UNROLL for (int e = 0; e < 8; ++e) UNROLL for (int b = 0; b < 3; ++b) mx[b] = __builtin_fmaxf(mx[b], s[b][e]); bsig(); bwait(); continue; }      // every wave has read the slot
                        UNROLL for (int i = 0; i < 24; ++i) soft(i); UNROLL for (int i = 0; i < 12; ++i) sums(i, false);
                        store_p(A_ps); sc_val(0); sc_val(1); sc_store(A_ss); bsig(); bwait();
                        UNROLL for (int i = 0; i < 12; ++i) load_p(A_pl, i >> 1, i & 1); UNROLL for (int i = 0; i < 4; ++i) load_sc(A_sl, i >> 1, i & 1); UNROLL for (int i = 0; i < 16; ++i) load_v(A_v + X, i >> 1, i & 1); SB();
                        UNROLL for (int j = 0; j < 8; ++j) { conv_all(j); UNROLL for (int i = 0; i < HB; ++i) pv(j * 6 + i, false); SB(); }
                        bsig(); bwait();
                    }
                    if (pass == 0) { UNROLL for (int b = 0; b < 3; ++b) mx[b] *= a.scale; cold1(); store_mx(mx); bsig(); bwait(); UNROLL for (int i = 0; i < 6; ++i) load_max(i); SB(); UNROLL for (int i = 0; i < 3; ++i) { set_mb(i); mg[i] = max4(xg[i]); } SB(); }
                }
                cold1(); store_tot(); bsig(); bwait(); UNROLL for (int i = 0; i < 6; ++i) load_tot(i); SB();
                UNROLL for (int g = 0; g < 3; ++g) { lg[g] = sum4(xf[g]); vn[g] = sum4(xr[g]); inv(g, mg); } put_lse(x, mg); cold2(); spread0(); spread1(); SB();
                const uint32_t o_v = o_addr(x); UNROLL for (int i = 0; i < OSTEPS; ++i) out_step(i, o_v);
                bsig(); bwait();                                                                          // the slots of Q are free again
            }
        }
    }
}
extern "C" int launch_peerq(const Args* a, const Push* p, hipStream_t stream) {
    k_sm97_peerq<0><<<256, 128, 0, stream>>>(*a, *p);
    return (int)hipGetLastError();
}
