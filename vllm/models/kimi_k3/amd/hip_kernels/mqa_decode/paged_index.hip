// K3.1 MQA decode logits over paged MXFP4 keys, 1 to 8 query rows per request, any mix. EXACT: FP32 head sum in the order of the installed kernel
// (aiter fp8_mqa_logits.py::_head_sum_fp32), so the output bits are the same for finite inputs.
// A group is ceil(N / 2) waves x 2 rows, all rows of one request, N = most rows per request. The pages of a group are read once for all its rows. How the pages are cut into groups:
//   BY_REQUEST: every request is cut into S equal pieces, grid S x requests. For requests of nearly the same length.
//   BY_PAGES:   all pieces have the same size PP = ceil(all pages / wanted groups). Every group looks at all contexts (one request per lane, HM passes of 32) and finds its request
//               with a prefix sum over the lanes. The launch grid depends on the number of requests and on the logits width only, so a captured graph covers every length of a replay.
//   UNEVEN:     as BY_PAGES, but start[b] .. start[b + 1] are the rows of request b, 0 to N of them. Tables, contexts and queries then have one row per query row.
// A piece can have any number of pages, in chunks of W pages, one loaded by each wave. LDS is a ring of 4 chunks; when all waves are through with a chunk, its slots are used again.
// No group waits for another group. The waves of a group pass one barrier round (signal, later wait) per chunk, all of them the same number of times: request, first page and number of pages are the same in all waves.
// NaN: a scale of 0xFF gives relu 0 here, the installed kernel keeps a positive NaN. Valid caches do not hold 0xFF.
#include "tdm.h"
#include <initializer_list>
#include <utility>
typedef int v2i __attribute__((ext_vector_type(2))); typedef float v4f __attribute__((ext_vector_type(4)));
typedef int v2iu __attribute__((ext_vector_type(2), aligned(4))); typedef int v4iu __attribute__((ext_vector_type(4), aligned(4)));
#define G1 __attribute__((address_space(1)))
#define AS4 __attribute__((address_space(4)))
#define SB() __builtin_amdgcn_sched_barrier(0)
#define CB() asm volatile("" ::: "memory")
enum { KROW = 272, SOFF = 16 * KROW, SLOT = 17 * KROW };   // a page: 16 rows of 4 keys, 1 row of 64 scales, 16 B pad after every 256 B
struct Args {   // the struct of X/drafts/mqa_decode.hip: q and k strides in bytes, bt and out strides in elements
    const unsigned char *q, *qs, *k; const float* w; const int *ctx, *bt, *start; float* out;   // start: null, or first row of each request and the number of rows behind the last one
    int64_t sq, sk, sbt, so; int batch, n, pages, blocks, length, per;
};
template <int SEL> DI v16f wm(v16i a, v8i b, int sa, int sb) { return __builtin_amdgcn_wmma_scale_f32_32x16x128_f4(a, b, (short)0, (v16f)(0.f), 0, 0, sa, SEL, 0, sb, 0, 0); }
DI float fold(const v16f& x, const v2f (&w)[8]) {   // two chains (heads h and h + 16), order h = 0 4 2 6 1 5 3 7: do not change. Registers 2 j, 2 j + 1 hold the heads of link j, see PI below
    v2f s;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { const v2f p = __builtin_elementwise_max((v2f){x[2 * j], x[2 * j + 1]}, (v2f)(0.f)); s = j ? __builtin_elementwise_fma(p, w[j], s) : p * w[0]; }
    return s.x + s.y;
}
// Row i of the query matrix holds head PI(i) = bit permutation (i0 i3 i1 i2 i4). A product row is one head, so its bits do not depend on the row number. This puts the
// two heads of a chain link into neighbouring registers of different banks: relu issues in pairs, in place, and v_pk_fma_f32 takes the pair as it is.
DI int PI(int i) { return ((i & 1) << 4) | (i & 8) | ((i & 2) << 1) | ((i & 4) >> 1) | (i >> 4); }
DI float xhalf(float x) { return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, x), __builtin_bit_cast(int, x), 0x76543210, 0xfedcba98, false, false)); }
// all + its value in lane ^ M. One instruction for M < 16: the search of the request is on the longest path in front of the first page
template <int M> DI int with_partner(int all) {
    int r;
    if constexpr (M == 16) r = all + __builtin_amdgcn_permlanex16(all, all, 0x76543210, 0xfedcba98, false, false);
    else asm volatile("v_add_nc_u32_dpp %0, %1, %1 row_xmask:%2 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(all), "n"(M));
    return r;
}
template <int M> DI void sstep(int lane, int& pre, int& all) { const int r = with_partner<M>(all); if (lane & M) pre += r - all; all = r; }
DI int scan(int lane, int v, int& all) { int pre = 0; all = v; sstep<1>(lane, pre, all); sstep<2>(lane, pre, all); sstep<4>(lane, pre, all); sstep<8>(lane, pre, all); sstep<16>(lane, pre, all); return pre; }   // exec: all lanes
enum { BY_REQUEST, BY_PAGES, UNEVEN };
enum { MOST = 4 };   // passes of 32 requests: 1, 2 or 4, one kernel for each. BY_PAGES and UNEVEN: at most 128 requests
DI void tw(int n) { if (n <= 0) ll_wait_tensor(0); else if (n == 1) ll_wait_tensor(1); else if (n == 2) ll_wait_tensor(2); else ll_wait_tensor(3); }

// Code prefetch, 128 B lines from the start of the kernel. The launch prefetches too, but when other kernels have replaced the instruction cache it does not come in time.
// The number must not reach past the end of the kernel (kda_decode/core/pflines.py checks it). MODE bit 24 allows prefetches.
template <int CL> DI void code_prefetch() {
    if constexpr (CL <= 0) return;
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); asm volatile("s_prefetch_inst_pc_rel 0, null, %0" :: "n"(CL > 32 ? 31 : CL - 1));
    if constexpr (CL > 32) asm volatile("s_prefetch_inst_pc_rel 0x1000, null, %0" :: "n"(CL > 64 ? 31 : CL - 33));
    if constexpr (CL > 64) asm volatile("s_prefetch_inst_pc_rel 0x2000, null, %0" :: "n"(CL > 96 ? 31 : CL - 65));
}
#ifndef LINES
#include "lines.h"
#else
constexpr int lines(int, int, int) { return LINES; }
#endif
template <int N, int SPLIT, int HM> __global__ __launch_bounds__(((N + 1) / 2) * 32) __attribute__((amdgpu_waves_per_eu(4, 4)))
void k_idx(const char* kv, const int* bt, const int* ctx, const int* start, int64_t sbt, uint64_t inv, int pages, int blocks, int length, int pb,
           const char* q, const char* qs, const char* w, char* out, int64_t sq, int sk, int so) {   // 112 bytes: all preloaded into SGPRs. One more word would be a read of 500 to 3,000 clk
    code_prefetch<lines(N, SPLIT, HM)>();
    constexpr int W = (N + 1) / 2, C = 4, P = C * W;                                          // C chunks of W pages are in LDS at the same time
    __shared__ __align__(16) char lds[P * SLOT];
    AS3 char* const L = (AS3 char*)lds; const uint32_t L0 = (uint32_t)(uintptr_t)L;
    const int lane = threadIdx.x & 31, wv = RFL(threadIdx.x >> 5), m = lane & 15, ha = lane >> 4;
    const int r0 = 2 * wv, per = pb & 1;
    int b, lo, n, end, PP = 1, c[2] = {0, 0}, nb = N; int64_t f;   // request, first page and pages of this group; keys that the request's longest row and this wave's rows see; rows of the request, its first row
    v16i aq[2]; int sa[2]; v2f wp[2][8]; const int pm = PI(m), pl = PI(lane);                                 // PI(m + 16) = PI(m) + 1
    v4i qr[2][4]; v4f wr[2][4];                                                                               // as they come from memory
    const auto read_query = [&]() {
        for (int r = 0; r < 2; ++r) {
            const int rr = max(0, min(r0 + r, nb - 1)); const int64_t rc = f + rr;
            const G1 char* qp = (const G1 char*)q + (SPLIT == UNEVEN ? rc * sq : (int64_t)b * sq + rr * 2048);
            for (int v = 0; v < 4; ++v) qr[r][v] = *(const G1 v4i*)(qp + (pm + (v >> 1)) * 64 + (ha + (v & 1) * 2) * 16);
            sa[r] = *(const G1 int*)((const G1 char*)qs + (rc * 32 + pl) * 4);
            const G1 char* wq = (const G1 char*)w + rc * 128 + ha * 32;
            for (int j = 0; j < 4; ++j) wr[r][j] = *(const G1 v4f*)(wq + (j >> 1) * 64 + (j & 1) * 16);
        }
        SB();
    };
    // Order of the registers. Called behind the page loads: the moves wait for the queries, and the pages must not
    const auto arrange = [&]() {
        for (int r = 0; r < 2; ++r) {
            for (int v = 0; v < 4; ++v) for (int j = 0; j < 4; ++j) aq[r][v * 4 + j] = qr[r][v][j];
            for (int h = 0; h < 8; ++h) wp[r][((h & 1) << 2) | (h & 2) | (h >> 2)] = (v2f){wr[r][h >> 2][h & 3], wr[r][2 + (h >> 2)][h & 3]};   // link l = bit reversal of h
        }
    };
    if constexpr (SPLIT == BY_REQUEST) {
        const int x = (int)blockIdx.x; b = (int)blockIdx.y; f = (int64_t)b * N;
        if (per) {
            const AS4 int* cp = (const AS4 int*)ctx + f; int t[N];
            if constexpr (N >= 4) { const v4i a = *(const AS4 v4iu*)cp; for (int j = 0; j < 4; ++j) t[j] = a[j]; }
            if constexpr (N == 8) { const v4i a = *(const AS4 v4iu*)(cp + 4); for (int j = 0; j < 4; ++j) t[4 + j] = a[j]; }
            else for (int j = N >= 4 ? 4 : 0; j < N; ++j) t[j] = cp[j];
            SB(); read_query();
            end = t[0]; for (int j = 1; j < N; ++j) end = max(end, t[j]);
            end = max(0, min(end, length));
            for (int j = 0; j < N; ++j) { if (j == r0) c[0] = min(t[j], end); if (j == r0 + 1) c[1] = min(t[j], end); }
        } else { int ce = ((const AS4 int*)ctx)[b]; SB(); read_query(); end = max(0, min(ce, length)); c[0] = end - N + r0 + 1; c[1] = c[0] + 1; }
        const int pc = (end + 63) >> 6;
        lo = (int)(((uint64_t)(uint32_t)(x * pc) * inv) >> 32); n = (int)(((uint64_t)(uint32_t)((x + 1) * pc) * inv) >> 32) - lo;
        if (n <= 0) return;                                                                                       // the whole group, before any tensor load or barrier
        PP = n;
    } else {
        const int g = (int)blockIdx.x, batch = pb >> 1, nh = HM == 1 ? 1 : (batch + 31) >> 5;
        int tl[HM][N], pg[HM], f0[HM], nr[HM], e_[HM], mine = 0;                                                  // lane i, pass h: contexts, pages, first row, rows and longest context of request i + 32 h
        #pragma unroll
        for (int h = 0; h < HM; ++h) {
            pg[h] = f0[h] = e_[h] = 0; nr[h] = N; for (int j = 0; j < N; ++j) tl[h][j] = 0;
            if (h == 0 || h < nh) {
                const int rq = lane + 32 * h, rc = min(rq, batch - 1); int e = 0;
                if constexpr (SPLIT == UNEVEN) {
                    const v2i u = *(const G1 v2iu*)((const G1 int*)start + rc); f0[h] = u.x; nr[h] = max(0, min(u.y - u.x, N));
                    #pragma unroll
                    for (int j = 0; j < N; ++j) if (j < nr[h]) tl[h][j] = ((const G1 int*)ctx)[u.x + j];
                    for (int j = 0; j < N; ++j) e = max(e, tl[h][j]);
                } else if (per) {
                    const G1 int* cp = (const G1 int*)ctx + rc * N;
                    if constexpr (N >= 4) { const v4i u = *(const G1 v4iu*)cp; for (int j = 0; j < 4; ++j) tl[h][j] = u[j]; }
                    if constexpr (N == 8) { const v4i u = *(const G1 v4iu*)(cp + 4); for (int j = 0; j < 4; ++j) tl[h][4 + j] = u[j]; }
                    else if constexpr (N % 4 >= 2) { const v2i d = *(const G1 v2iu*)(cp + N / 4 * 4); tl[h][N / 4 * 4] = d.x; tl[h][N / 4 * 4 + 1] = d.y; }
                    if constexpr (N % 2) tl[h][N - 1] = cp[N - 1];
                    for (int j = 0; j < N; ++j) e = max(e, tl[h][j]);
                } else { e = ((const G1 int*)ctx)[rc]; for (int j = 0; j < N; ++j) tl[h][j] = e; }
                e_[h] = max(0, min(e, length)); pg[h] = rq < batch ? (e_[h] + 63) >> 6 : 0;
            }
            mine += pg[h];
        }
        int T; scan(lane, mine, T); T = RFL(T);                                                                   // T = 0: every request has 0 pieces, no lane is found below
        PP = 1 + (int)(((uint64_t)(uint32_t)max(T - 1, 0) * inv) >> 32); const float rp = __builtin_amdgcn_rcpf((float)PP);
        const auto pieces = [&](int p) { const int x = p + PP - 1, y = (int)((float)x * rp), r = x - y * PP; return y + (r >= PP) - (r < 0); };   // ceil(p / PP): the estimate is at most 1 off
        // the lane whose request holds piece g: at most one in all passes. before: pieces of the passes so far
        int st[HM], src = 0, h_ = -1, before = 0;
        #pragma unroll
        for (int h = 0; h < HM; ++h) {
            int all; const int gr = pieces(pg[h]); st[h] = scan(lane, gr, all) + before; before += all;
            const uint32_t hit = __builtin_amdgcn_ballot_w32((uint32_t)(g - st[h]) < (uint32_t)gr); if (hit) { src = __builtin_ctz(hit); h_ = h; }
        }
        if (h_ < 0) return;                                                                                       // a group behind the last piece: before any load or barrier
        b = src + 32 * h_; f = (int64_t)b * N; lo = n = end = 0;
        #pragma unroll
        for (int h = 0; h < HM; ++h) if (HM == 1 || h == h_) {
            lo = (g - __builtin_amdgcn_readlane(st[h], src)) * PP; n = min(PP, (int)__builtin_amdgcn_readlane(pg[h], src) - lo); end = __builtin_amdgcn_readlane(e_[h], src);   // end: keys that the request's longest row sees
            #pragma unroll
            for (int j = 0; j < N; ++j) { const int t = __builtin_amdgcn_readlane(tl[h][j], src); if (j == r0) c[0] = t; if (j == r0 + 1) c[1] = t; }
            if constexpr (SPLIT == UNEVEN) { f = __builtin_amdgcn_readlane(f0[h], src); nb = __builtin_amdgcn_readlane(nr[h], src); }
        }
        if (per || SPLIT == UNEVEN) { c[0] = min(c[0], end); c[1] = min(c[1], end); } else { c[0] = end - N + r0 + 1; c[1] = c[0] + 1; }   // keys that this wave's rows see
    }
    const int own = wv < n ? (n - wv + W - 1) / W : 0;                                                        // chunks with a page for this wave
    const auto entry = [&](int ch) { return ((const AS4 int*)bt)[(SPLIT == UNEVEN ? f : (int64_t)b) * sbt + min(lo + wv + ch * W, pages - 1)]; };   // page table
    const auto page_of = [&](int e) { return max(0, min(e, blocks - 1)); };
    const auto load = [&](int ch, int id) { tdm2d<5, 0>(L0 + (wv + (ch & (C - 1)) * W) * SLOT, (uint64_t)kv + (uint64_t)id * sk, 256, 17, 256); };
    int id[C]; for (int j = 0; j < C; ++j) id[j] = entry(j);
    SB();
    if constexpr (SPLIT != BY_REQUEST) read_query();
    // Loads of a wave: page 1; page 2 when page 1 is there; page 3 with chunk 0; then page ch + 2 with chunk ch. Groups of one wave: pages 1 and 2; 3 and 4 when page 1 is there; then page ch + 3.
    // One page per wave in flight fills the memory (3,000 waves x 4.4 KB). More at once only makes the first pages late: 4 cost 1.5 us at 16 requests x 6 rows
    constexpr int AHEAD = W == 1 ? 3 : 2, FIRST = W == 1 ? 2 : 1, PRO = W == 1 ? 4 : 2;                         // PRO: loads in front of chunk 0
    if (own > 0) load(0, page_of(id[0]));
    for (int j = 1; j < PRO; ++j) if (j < own) { if (j == FIRST) { CB(); tw(FIRST - 1); CB(); } load(j, page_of(id[j])); }
    const uint32_t kb = m * KROW + ha * 16, sb_ = SOFF + m * 16 + ha * 8, vo = (uint32_t)ha * (uint32_t)(so * 4) + m * 16;
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void*)(out + (f + r0) * so * 4), 0, 0xffffffffu, 0);
    const int cmin = min(c[0], c[1]);

    v8i K[4]; v2i sc;                                                                                         // the page that this wave computes next: 4 key vectors and 2 scales per lane
    const auto get = [&](int slot) {
        AS3 char* const s = L + slot * SLOT + kb;
        for (int t = 0; t < 4; ++t) { const v4i u = *(AS3 const v4i*)(s + t * 64), d = *(AS3 const v4i*)(s + t * 64 + 32); K[t] = (v8i)__builtin_shufflevector(u, d, 0, 1, 2, 3, 4, 5, 6, 7); }
        sc = *(AS3 const v2i*)(L + slot * SLOT + sb_);
    };
    // One page. `fetch` runs behind the last products: this wave has then read all it needs of the page, and the registers of K are free for the next one, which arrives while the sums run.
    // WHOLE: every key of the page is seen by all rows of this wave
    const auto page = [&]<int R, bool WHOLE>(int p, auto&& fetch) {
        float a[2][4]; v16f C[2], O[2];
        SB();
        const auto step = [&]<int T>() {   // products of step T, then the head sums of step T - 1 (no idle wait states between a product and its reader)
            for (int r = 0; r < R; ++r) C[r] = wm<(T >> 1)>(aq[r], K[T], sa[r], (T & 1) ? sc.y : sc.x);
            SB();
            if constexpr (T == 3) { fetch(); SB(); }
            if constexpr (T > 0) { for (int r = 0; r < R; ++r) { a[r][T - 1] = fold(O[r], wp[r]); if (T < 3) asm volatile("" :: "v"(a[r][T - 1])); } SB(); }   // asm: else the compiler moves the sum behind `fetch`
            for (int r = 0; r < R; ++r) O[r] = C[r];
        };
        step.template operator()<0>(); step.template operator()<1>(); step.template operator()<2>(); step.template operator()<3>();
        for (int r = 0; r < R; ++r) a[r][3] = fold(O[r], wp[r]);
        v4f z;   // lower lanes finish row r0, upper lanes row r0 + 1: own half + the other half of the wave
        for (int t = 0; t < 4; ++t) z[t] = R == 2 ? (ha ? a[1][t] : a[0][t]) + xhalf(ha ? a[0][t] : a[1][t]) : a[0][t] + xhalf(a[0][t]);
        const int key = (lo + p) * 64;
        if (WHOLE || __builtin_expect(key + 64 <= (R == 2 ? cmin : c[0]), 1)) { if (R == 2 || !ha) __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, z), rs, vo, key * 4, 0); }
        else if (R == 2 || !ha) { const int mine = ha ? c[1] : c[0]; for (int t = 0; t < 4; ++t) if (const float y = z[t]; key + 4 * m + t < mine) __builtin_amdgcn_raw_buffer_store_b32(__builtin_bit_cast(int, y), rs, vo + t * 4, key * 4, 0); }   // y: a bit_cast of z[t] itself reads z[0]
    };
    // Chunks of W pages, one loaded by each wave. Every wave computes its own page of a chunk first. One round of the workgroup barrier per chunk, split in two:
    //   signal: my page of the chunk is in LDS, and I have read all pages of the chunk before it;   wait: the pages of all waves are in LDS, and the slots of the chunk before are free
    const auto run = [&]<int R>() {
        const int nc = (n + W - 1) / W; int next = own > AHEAD + 1 ? entry(AHEAD + 1) : 0;
        const auto ready = [&](int ch) {                                                                      // my page of chunk ch; loads asked for before it: PRO in front of chunk 0, then up to chunk ch - 1 + AHEAD
            CB(); if (ch < own) tw(min(own, ch == 0 ? PRO : AHEAD + ch) - 1 - ch); CB();
            if constexpr (W > 1) { asm volatile("s_wait_dscnt 0" ::: "memory"); __builtin_amdgcn_s_barrier_signal(-1); CB(); }
            if constexpr (R > 0) if (ch < own) get((ch & (C - 1)) * W + wv);
        };
        // Behind the last products of page i of chunk ch: reads the next page of this wave from the LDS. This is also the place of the barrier rounds and of the loads for later chunks
        const auto after = [&](int ch, int i, bool whole) {
            const int j = wv + i, jj = j >= W ? j - W : j;
            if (i == 0) {
                if constexpr (W > 1) { CB(); __builtin_amdgcn_s_barrier_wait(-1); CB(); }
                if constexpr (PRO <= AHEAD) if (ch == 0) for (int x = PRO; x <= AHEAD; ++x) if (x < own) load(x, page_of(id[x]));
                if (ch > 0 && ch + AHEAD < own) { load(ch + AHEAD, page_of(next)); CB(); next = entry(ch + AHEAD + 1); }
            }
            if (i + 1 < W) { if constexpr (R > 0) { const int e = jj + 1 == W ? 0 : jj + 1; if (whole || ch * W + e < n) get((ch & (C - 1)) * W + e); } }
            else if (ch + 1 < nc) ready(ch + 1);
        };
        const auto whole_chunk = [&](int ch) {     // all W pages exist and all their keys are seen: no branches inside
            const auto one = [&]<int I>(auto&& self) {
                const int j = wv + I, jj = j >= W ? j - W : j;
                page.template operator()<R, true>(ch * W + jj, [&]() { after(ch, I, true); });
                if constexpr (I + 1 < W) self.template operator()<I + 1>(self);
            };
            if constexpr (R > 0) one.template operator()<0>(one);
        };
        const auto part_chunk = [&](int ch) {      // one copy of the page code: a few pages per launch come here
            #pragma clang loop unroll(disable)
            for (int i = 0; i < W; ++i) {
                const int j = wv + i, jj = j >= W ? j - W : j, p = ch * W + jj;
                if constexpr (R > 0) if (p < n) { page.template operator()<R, false>(p, [&]() { after(ch, i, false); }); continue; }
                after(ch, i, false);
            }
        };
        // The hardware prefers the oldest wave of a SIMD, which then ends long before the others and leaves the SIMD half empty (at 262,144 keys 10% of the launch).
        // So a wave gives way the less work it has left: priority 3, 2 from 1/2 of a full piece on, 1 from 1/4, 0 from 1/8
        const int full = (PP + W - 1) / W; int level = 3; __builtin_amdgcn_s_setprio(3);
        const auto priority = [&](int left) {
            while (level > 0 && left <= max(full >> (4 - level), level - 1)) { --level; if (level == 2) __builtin_amdgcn_s_setprio(2); else if (level == 1) __builtin_amdgcn_s_setprio(1); else __builtin_amdgcn_s_setprio(0); }
        };
        ready(0);
        #pragma clang loop unroll(disable)
        for (int ch = 0; ch < nc; ++ch) {
            priority(nc - ch);
            if (__builtin_expect(R > 0 && (ch + 1) * W <= n && (lo + (ch + 1) * W) * 64 <= (R == 2 ? cmin : c[0]), 1)) whole_chunk(ch); else part_chunk(ch);
        }
    };
    arrange();
    if constexpr (SPLIT == UNEVEN) { const int mine = nb - r0; if (mine >= 2) run.template operator()<2>(); else if (mine == 1) run.template operator()<1>(); else run.template operator()<0>(); }   // a wave without a row still loads its pages
    else if constexpr (N == 1) run.template operator()<1>();
    else if ((N & 1) && wv == W - 1) run.template operator()<1>(); else run.template operator()<2>();
}
struct Grid { int x, y; uint64_t inv; };
// inputs of this kernel; everything else belongs to the installed one
static bool takes(const Args& a, int split, int v) {
    const auto off = [](std::initializer_list<const void*> ps, int n) { uintptr_t x = 0; for (const void* p : ps) x |= p ? (uintptr_t)p : 1; return x % n != 0; };   // null counts as not aligned
    return a.n >= 1 && a.n <= 8 && split >= 0 && split <= 2 && a.batch >= 1 && a.batch <= (split == BY_REQUEST ? 65535 : 32 * MOST) && (split != UNEVEN || (a.start && a.per && a.n >= 2)) &&
           a.blocks >= 1 && a.pages >= 1 && a.length >= 1 && a.length <= (1 << 27) && v >= 1 && v <= 16 &&
           a.sq >= (split == UNEVEN ? 2048 : 2048 * a.n) && a.sk >= 4352 && a.sbt >= a.pages && a.so >= a.length && a.sq % 16 == 0 && a.sk % 16 == 0 && a.so % 4 == 0 && a.sq <= (1ll << 40) && a.sk <= (1ll << 30) && a.sbt <= (1ll << 40) && a.so <= (1ll << 28) &&
           !off({a.q, a.k, a.w, a.out}, 16) && !off({a.qs, a.ctx, a.bt}, 4) && (uintptr_t)a.start % 4 == 0;
}
// want: groups that should be resident at once. Lengths do not enter (they change between the replays of a graph), the logits width only as a limit. x = 0: not possible in 32 bits.
static Grid plan(const Args& a, int split, int want) {
    const int np = (a.length + 63) / 64;
    if (split == BY_REQUEST) { const int S = min(np, max(1, want / a.batch)); return {(int64_t)S * np < (1ll << 31) ? S : 0, a.batch, ((1ull << 32) + S - 1) / S}; }
    want += a.batch / 2; const int D = max(1, want - a.batch); return {   // the last piece of a request is half empty on average
        (int)min((int64_t)max(want, a.batch), (int64_t)a.batch * np), 1, ((1ull << 32) + D - 1) / D};         // the sum of ceil(pages / PP) stays below D + requests, and at most one group per page
}
template <int N, int SPLIT, int HM> void go(const Args& a, const Grid& g, hipStream_t st) {
    k_idx<N, SPLIT, HM><<<dim3(g.x, g.y), ((N + 1) / 2) * 32, 0, st>>>((const char*)a.k, a.bt, a.ctx, a.start, a.sbt, g.inv, a.pages, a.blocks, a.length, (a.per ? 1 : 0) | a.batch << 1,
                                                                  (const char*)a.q, (const char*)a.qs, (const char*)a.w, (char*)a.out, a.sq, (int)a.sk, (int)a.so);
}
template <int N> void pick(const Args& a, const Grid& g, int split, hipStream_t st) {
    if (split == BY_REQUEST) go<N, BY_REQUEST, 1>(a, g, st);
    else if (split == BY_PAGES) { if (a.batch <= 32) go<N, BY_PAGES, 1>(a, g, st); else if (a.batch <= 64) go<N, BY_PAGES, 2>(a, g, st); else go<N, BY_PAGES, 4>(a, g, st); }
    else if constexpr (N % 2 == 0) { if (a.batch <= 32) go<N, UNEVEN, 1>(a, g, st); else if (a.batch <= 64) go<N, UNEVEN, 2>(a, g, st); else go<N, UNEVEN, 4>(a, g, st); }
}
// split: BY_REQUEST, BY_PAGES or UNEVEN (n = most rows per request, taken up to the next even number). v: groups per CU that should be resident at once, at most 16 / ceil(n / 2) fit.
// Returns 0, -1 for inputs that belong to the installed kernel, else an error of the runtime.
extern "C" int paged_index(const Args* p, int split, int v, hipStream_t st) {
    if (!p) return -1;
    Args a = *p; if (split == UNEVEN) a.n += a.n & 1;
    if (!takes(a, split, v)) return -1;
    hipDevice_t d; int cus = 0; if (hipGetDevice(&d) != hipSuccess || hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, d) != hipSuccess || cus < 1) return -2;
    const Grid g = plan(a, split, v * cus); if (!g.x) return -1;
    hipGetLastError();                                                                                        // forget errors of earlier calls
    switch (a.n) {
        case 1: pick<1>(a, g, split, st); break; case 2: pick<2>(a, g, split, st); break; case 3: pick<3>(a, g, split, st); break; case 4: pick<4>(a, g, split, st); break;
        case 5: pick<5>(a, g, split, st); break; case 6: pick<6>(a, g, split, st); break; case 7: pick<7>(a, g, split, st); break; default: pick<8>(a, g, split, st);
    }
    return (int)hipGetLastError();
}
