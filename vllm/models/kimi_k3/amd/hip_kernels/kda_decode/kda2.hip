// KDA decode core for gfx1250 (wave32), ReplaySSM with external records, 1 to 8 rows per request, 24 or 12 heads per rank.
// One workgroup of 8 waves per (request, head), 16 state rows per wave. One kernel per number of columns MT of the slot table; a request may have fewer rows.
// The same math as kda_mono_core, written for a short critical path, because one wave is serial code and the SIMDs are idle most of the time:
//  - the request table is loaded first of all, then what does not depend on it (weights), then the inputs, then the state;
//  - every wave loads the inputs of its own tasks, so nothing waits between a load and its use;
//  - the accepted tokens of the last step are merged before they meet the state: S (a1 a2 .. a0) + sum e(j) (k(j) a(j+1) .. a0), one rank per token;
//  - the later tokens do not touch the state: S(t-1) D k = S(0) (D k) + sum e(i) <k(i) D, k>;
//  - no branch per token: all MT tokens are computed, rows behind the last token repeat its input and are never stored.
// Three workgroup barriers, all on the straight path: after convolution and decays, after the merged products, before the norm.
#include "tdm.h"
#define UNROLL _Pragma("unroll")
#define AS1 __attribute__((address_space(1)))
#define AS4 __attribute__((address_space(4)))      // constant memory: scalar loads
#define LOG2E 1.4426950408889634f
typedef float v4f __attribute__((ext_vector_type(4)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef uint16_t v4s __attribute__((ext_vector_type(4)));
typedef uint32_t v2u __attribute__((ext_vector_type(2)));
typedef __bf16 v16bf __attribute__((ext_vector_type(16)));

struct KdaCoreParams {
    int64_t stride_proj, stride_out, stride_state_slot, stride_cs_slot, stride_cs_dim, stride_cs_pos, stride_cw_group, stride_cw_width, stride_cw_ch, stride_rec_row, stride_rec_head, stride_rec_tok;
    int32_t stride_idx_seq, num_slots, num_state_slots, num_tokens, num_record_rows, rec_toks, T, HV, cache_updates;
    float lower_bound, norm_eps;
};

DI v4u ldu(uint32_t a) { return *(const AS3 v4u*)(uintptr_t)a; }
DI v4f ldf(uint32_t a) { return *(const AS3 v4f*)(uintptr_t)a; }
DI float ld1(uint32_t a) { return *(const AS3 float*)(uintptr_t)a; }
DI v4s lds4(uint32_t a) { return *(const AS3 v4s*)(uintptr_t)a; }
DI void st4(uint32_t a, v4f v) { *(AS3 v4f*)(uintptr_t)a = v; }
DI void st1(uint32_t a, float v) { *(AS3 float*)(uintptr_t)a = v; }
DI float bf(uint16_t h) { return __builtin_bit_cast(float, (uint32_t)h << 16); }
DI v4f bf4(v4s h) { return {bf(h.x), bf(h.y), bf(h.z), bf(h.w)}; }
// x t + y with x the low or the high half of a register with two BF16 values: no register for the converted value
DI float mixl(uint32_t x, float t, float y) { float o; asm("v_fma_mix_f32_bf16 %0, %1, %2, %3 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "=v"(o) : "v"(x), "v"(t), "v"(y)); return o; }
DI float mixh(uint32_t x, float t, float y) { float o; asm("v_fma_mix_f32_bf16 %0, %1, %2, %3 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(o) : "v"(x), "v"(t), "v"(y)); return o; }
DI v4f mix4(v4s x, v4f t, v4f y) { const v2u u = __builtin_bit_cast(v2u, x); return {mixl(u.x, t.x, y.x), mixh(u.x, t.y, y.y), mixl(u.y, t.z, y.z), mixh(u.y, t.w, y.w)}; }
DI float rbf(float f) { uint32_t u = __builtin_bit_cast(uint32_t, f); u += 0x7FFFu + ((u >> 16) & 1u); return __builtin_bit_cast(float, u & 0xFFFF0000u); }   // round to BF16
DI float ex2(float x) { return __builtin_amdgcn_exp2f(x); }   // not inline asm: the compiler must see that it may not write into a running matrix product
DI float sigm(float x) { return __builtin_amdgcn_rcpf(1.0f + ex2(-x * LOG2E)); }
DI uint32_t pkbf(float a, float b) { uint32_t o; asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(o) : "v"(a), "v"(b)); return o; }
DI v8f wmma(v4u al, v4u ah, v4u bl, v4u bh, v8f c) {
    struct P { v4u l, h; }; const P a{al, ah}, b{bl, bh};
    return __builtin_amdgcn_wmma_f32_16x16x32_bf16(false, __builtin_bit_cast(v16bf, a), false, __builtin_bit_cast(v16bf, b), (short)0, c, false, false);
}
// Sum of the 128 products of a gate: GSUM = 0 in one chain over the four pieces of 32, 2 or 4: so many chains, added at the end. 3: pieces 0 and 2 in one chain, 1 and 3 in the other, the order of AITER's f_b product at 33 to 64 rows. Shorter chains round less, so fewer gates close to a BF16 tie go to the other side
#ifndef GSUM
#define GSUM 0
#endif
struct GateSum {
    static constexpr int N = GSUM == 3 ? 2 : GSUM > 0 ? GSUM : 1; v8f p[N];
    DI GateSum() { UNROLL for (int i = 0; i < N; ++i) p[i] = (v8f){0, 0, 0, 0, 0, 0, 0, 0}; }
    DI v8f& at(int j) { return p[GSUM == 3 ? j & 1 : j * N / 4]; }
    DI v8f total() const { if constexpr (N == 4) return (p[0] + p[1]) + (p[2] + p[3]); else if constexpr (N == 2) return p[0] + p[1]; else return p[0]; }
};
typedef float v2x __attribute__((__vector_size__(8)));
// C += A B, 16 x 16 x 4 in single precision. A: lane r + 16 h has A[r][2 h + 0..1], B: lane c + 16 h has B[2 h + 0..1][c], C: lane c + 16 h has C[8 h + 0..7][c]
DI v8f wmf(v2f a, v2f b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x4_f32(false, (v2x){a.x, a.y}, false, (v2x){b.x, b.y}, (short)0, c, false, false); }
template <int C> DI float dpp(float x) { return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), C, 0xf, 0xf, true)); }
template <int N> DI float xorl(float x) { return dpp<0x160 + N>(x); }                                                      // value of lane ^ N, row_xmask, N < 16
DI float xor16(float x) { return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(uint32_t, x), __builtin_bit_cast(uint32_t, x), 0x76543210, 0xfedcba98, false, true)); }
DI float sum32(float v) { v += xor16(v); v += xorl<8>(v); v += xorl<4>(v); v += xorl<2>(v); v += xorl<1>(v); return v; }
DI void bsig() { asm volatile("s_wait_dscnt 0" ::: "memory"); __builtin_amdgcn_s_barrier_signal(-1); }
DI void bwait() { __builtin_amdgcn_s_barrier_wait(-1); asm volatile("" ::: "memory"); }
DI void bar() { bsig(); bwait(); }
// tile of rows x pitch bytes in LDS, only the first rowb bytes of every row are written
DI void tstore(uint32_t lds, uint64_t ga, uint32_t rowb, uint32_t pitch, uint32_t rows, uint32_t stride) {
    const v4i g0 = {1, (int)lds, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))}, z = {0, 0, 0, 0};
    const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0}, g1 = {0, (int)(rowb << 16), (int)(rows << 16), (int)(pitch << 16), (int)rows, (int)stride, 1 << 16, 0};
    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z, z, z8, 0);
}

// HV: heads per rank, 24 (TP4) or 12 (TP8). PROJ: elements per row of the input projection, padded to 16
template <int HV> struct Dim { static constexpr int P = HV * 128, PROJ = (4 * P + 128 + HV + 15) / 16 * 16; };
template <int HV, int MT> DI KdaCoreParams params(KdaCoreParams p) { return p; }
template <int HV, int MT> DI KdaCoreParams params(uint32_t counts, uint32_t shape) {
    constexpr int P = Dim<HV>::P;
    // The host checked every compressed dimension and stride before this call.
    // Fourteen pointers and two packed words fit the 30 preloaded SGPRs.
    KdaCoreParams p{};
    const int pages = shape >> 16;
    p.num_state_slots = counts & 65535;
    p.num_record_rows = counts >> 16;
    p.num_slots = MT;                                                         // start() chose the kernel by this number
    p.rec_toks = 1 + ((shape >> 3) & 7);
    p.num_tokens = 1 + ((shape >> 6) & 1023);
    p.stride_idx_seq = p.num_slots;
    p.stride_proj = Dim<HV>::PROJ;
    p.stride_out = P;
    const int dense = -(int)(pages == 0);                                     // masks, a choice would become a branch
    p.stride_state_slot = pages * 512 + (dense & P * 128);
    p.stride_cs_slot = pages * 1024 + (dense & (MT + 2) * 3 * P);
    p.stride_cs_pos = 3 * P;
    p.stride_cw_group = 4 * P;
    p.stride_cw_width = P;
    p.stride_rec_tok = 384;
    p.stride_rec_head = p.rec_toks * 384;
    p.stride_rec_row = p.rec_toks * 384 * HV;
    p.lower_bound = -5.f;
    p.norm_eps = 1.e-5f;
    return p;
}


// Registers of the 16 state rows of a wave: S[q][b], lane = 8 g + c: row 4 g + q, columns 32 (b ^ g) + 4 c + 0..3. Every load and store has four full lines
template <int N> DI void prio() { asm volatile("s_setprio %0" :: "n"(N) : "memory"); }                                           // wave priority with 2 or more columns: 3 while a wave asks for memory, 0 in its state math, 1 there if its group has more heads to do
struct Vec4 { v4f v[4]; };
DI Vec4 ldv4(uint32_t a, const uint32_t (&lo)[4]) { return {{ldf(a + lo[0]), ldf(a + lo[1]), ldf(a + lo[2]), ldf(a + lo[3])}}; }                    // vector of 128 columns in the order of the state
// Two sums in one step: lanes with bit N clear get a + a(lane ^ N), the others b + b(lane ^ N). bank_mask of a DPP add cannot do it, it selects groups of four lanes
template <int N> DI float addx(float a, float b) { const bool o = threadIdx.x & N; const float d = o ? b : a, s = o ? a : b; return d + xorl<N>(s); }
// S . y: lane 8 g + c gets the sum of row 4 g + (c & 3)
DI float dots(const v4f (&S)[4][4], const Vec4& y) {
    v2f c[4]; float x[4];
    UNROLL for (int q = 0; q < 4; ++q) c[q] = S[q][0].xy * y.v[0].xy;
    UNROLL for (int q = 0; q < 4; ++q) c[q] = S[q][0].zw * y.v[0].zw + c[q];
    UNROLL for (int b = 1; b < 4; ++b) { UNROLL for (int q = 0; q < 4; ++q) c[q] = S[q][b].xy * y.v[b].xy + c[q]; UNROLL for (int q = 0; q < 4; ++q) c[q] = S[q][b].zw * y.v[b].zw + c[q]; }
    UNROLL for (int q = 0; q < 4; ++q) x[q] = c[q].x + c[q].y;
    const float u = addx<2>(addx<1>(x[0], x[1]), addx<1>(x[2], x[3])); return u + xorl<4>(u);
}
DI void rank1(v4f (&S)[4][4], const float (&e)[4], const Vec4& k) { UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] = e[q] * k.v[b] + S[q][b]; }
DI float dot4(v4f a, v4f b) { const v2f c = a.zw * b.zw + a.xy * b.xy; return c.x + c.y; }

// Keeps an address register until this point: if it is overwritten while a load may still translate its address, the compiler inserts s_wait_xcnt 0 and the wave stands still
template <class T> DI void alive(T p) { asm volatile("" :: "s"(p)); }
template <class T> DI T hide(T p) { asm("" : "+s"(p)); return p; }                                                               // the compiler takes this register as it is

// LDS map in bytes. Rows of WP bytes hold 256 bytes of BF16 data
template <int MT> struct Map4 {
    static constexpr uint32_t WP = 272, WFB = 0, FA = 128 * WP, FS = MT * WP, A = FA + 8 * FS, Q = A + MT * 512, KK = Q + MT * 512, V = KK + MT * 512, REC = V + MT * 512, G2 = REC + (MT - 1) * 1536, NW = G2 + MT * 256, END = NW + 256 > FA + MT * 512 + (MT + 8) * 528 ? NW + 256 : FA + MT * 512 + (MT + 8) * 528,
                              // second use after the first barrier. In the place of the f_b weights half of the state rows (64 columns). In the place of FA the merged replay (W, KD), the decayed keys (rows 0 .. MT - 1) and queries (MT .. 2 MT - 1), the factors of the
                              // triangular system in the same order. Outputs replace the queries, errors the values
                              SC = 0, SR = 272, W = FA, KD = W + 512, VB = KD + (MT - 1) * 512, VR = 528, GM = VB + 2 * MT * VR, END2 = GM + 2 * MT * 32, O = Q, E = V;
};

// Triangular system of 8 rows per lane, lane & 15 = column. Step t: the row of lane t times the factor of the own column, the factors of the columns up to t are zero
template <int T, int MT> DI void solve(float (&y)[8], const float (&cf)[8], int n_tok) {
    if constexpr (T < MT) { if (T >= n_tok) return; UNROLL for (int i = 0; i < 8; ++i) y[i] = dpp<0x150 + T>(y[i]) * cf[T] + y[i]; solve<T + 1, MT>(y, cf, n_tok); }
}
DI void order() { __builtin_amdgcn_sched_barrier(0); }                // the scheduler moves nothing across: no wait for old loads may slip in front of new ones

template <int A, int B> DI void code_at() { if constexpr (A < B) { asm volatile("s_prefetch_inst_pc_rel %0, null, 31" :: "n"(A * 4096)); code_at<A + 1, B>(); } }
template <int N> DI void code_prefetch() {      // N * 128 bytes of the code behind this point into the instruction cache, must end inside the kernel (pflines.py)
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1" ::: "memory"); code_at<0, N / 32>();
    if constexpr (N % 32 > 0) asm volatile("s_prefetch_inst_pc_rel %0, null, %1" :: "n"(N / 32 * 4096), "n"(N % 32 - 1));
}
template <int MT> constexpr int code_lines5() { constexpr int nD[8] = {36, 58, 76, 89, 108, 85, 97, 103}; return nD[MT - 1]; }
template <int MT> constexpr int code_lines() { constexpr int nA[8] = {35, 57, 75, 87, 107, 84, 97, 103}; return nA[MT - 1]; }                 // the whole rest of the kernel, checked with pflines.py after every change
// Convolution tasks, 4 bits per wave: waves 0 to 2 queries, 3 to 5 keys, 6 and 7 values. first token, number of tokens
constexpr int task_t0(int MT, int w) { return w >= 6 ? (w == 6 ? 0 : (MT + 1) / 2) : w % 3 == 0 ? 0 : w % 3 == 1 ? (MT + 2) / 3 : (MT + 2) / 3 + (MT + 1) / 3; }
constexpr int task_m(int MT, int w) { return w >= 6 ? (MT + 7 - w) / 2 : (MT + 2 - w % 3) / 3; }
constexpr uint32_t task_t0s(int MT) { uint32_t v = 0; for (int w = 0; w < 8; ++w) v |= (uint32_t)task_t0(MT, w) << 4 * w; return v; }
constexpr uint32_t task_ms(int MT) { uint32_t v = 0; for (int w = 0; w < 8; ++w) v |= (uint32_t)task_m(MT, w) << 4 * w; return v; }

#ifndef LATEV
#define LATEV {0, 0, 3, 3, 3, 3, 3, 3}
#endif
#ifndef STAGV
#define STAGV {0, 0, 8, 8, 8, 8, 8, 8}
#endif
#ifndef MXA
#define MXA 6
#endif
// By number of columns. LATE4: the state is asked for when the small inputs are there. Behind the state loads of all groups they would take 4,000 clk instead of 1,200. With 1 or 2 columns the first part is too short for that
// STAG4: the second and third group of a CU ask for their state 512 and 1,024 clk later (units of 64 clk), so that the group in front gets its data first
constexpr int LATE4[8] = LATEV, STAG4[8] = STAGV;
#ifndef CLUA
#define CLUA __cluster_dims__(4)
#endif
template <int MT, int HV, bool TL, typename... Args> DI void kda4_body(char* lds, const uint16_t* __restrict__ proj, const uint16_t* __restrict__ w_fb, const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ conv_w,
    uint16_t* conv_state, float* state, const int32_t* __restrict__ state_idx, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ num_acc, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out,
    float* records, const int32_t* __restrict__ record_rows, Args... args) {
    using M = Map4<MT>; constexpr int K = 128, P = HV * K; static_assert(M::END2 <= M::A && M::VB + (MT + 8) * M::VR <= M::END);
    const KdaCoreParams p = params<HV, MT>(args...);
    const uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds; const int lane = threadIdx.x & 31, w = RFL(threadIdx.x >> 5), i_n = blockIdx.x / HV, i_h = blockIdx.x % HV;
    if constexpr (MT > 1) prio<3>();
    // 1. The table of the request: everything else that takes long hangs on it
    const AS4 int32_t* const cup = hide((const AS4 int32_t*)(cu_seqlens + i_n)); const AS1 int32_t* const idx = hide((const AS1 int32_t*)(state_idx + (int64_t)i_n * p.stride_idx_seq)); const int col = min(lane, MT - 1);
    const int cu0 = cup[0], cu1 = cup[1], raw_acc = num_acc[i_n], rec_raw = record_rows[i_n];
    const int raw_slot = idx[col]; const float alog = a_log[i_h];
    order(); code_prefetch<TL ? code_lines5<MT>() : code_lines<MT>()>();
    // 2. Loads that do not depend on the request. Convolution tasks: waves 0 to 2 queries, 3 to 5 keys, 6 and 7 values, tokens t0 .. t0 + m - 1
    constexpr uint32_t T0S = task_t0s(MT), MS = task_ms(MT); const int c = 0x22111000u >> 4 * w & 15, t0 = T0S >> 4 * w & 15, m = MS >> 4 * w & 15;
    const int lr = lane & 15, half = lane >> 4, g = lane >> 3;
    tdm2d<5, 0>(RFL(L + M::WFB + w * 16 * M::WP), (uint64_t)(w_fb + (i_h * K + w * 16) * K), 256, 16, 256);
    v4f tap[4]; { const AS1 float* const cw = (const AS1 float*)(conv_w + (int64_t)c * p.stride_cw_group + i_h * K); UNROLL for (int i = 0; i < 4; ++i) tap[i] = *(const AS1 v4f*)(cw + (int64_t)i * p.stride_cw_width + lane * 4); }
    const float dtb = dt_bias[i_h * K + w * 16 + lr];
    const int kc = c * P + i_h * K;
    order();
    // 3. What the table says. The same for all waves of the group
    const int n_tok = min(min(cu1 - cu0, MT), p.num_tokens - cu0) & -(int)(cu0 >= 0 & cu0 < p.num_tokens), seed = max(raw_acc, 1) - 1, last = n_tok - 1;
    const int valid_slot = (raw_slot > 0 && raw_slot < p.num_state_slots) ? raw_slot : 0;                                            // lane = column
    const int slot0 = __builtin_amdgcn_readlane(valid_slot, 0), slot_out = __builtin_amdgcn_readlane(valid_slot, w), slot_seed = __builtin_amdgcn_readlane(valid_slot, seed & 7) & -(int)(seed < MT);
    const uint16_t* const tok = proj + (int64_t)cu0 * p.stride_proj;
    alive(idx); alive(cup); asm volatile("" :: "v"(col)); alive(num_acc); alive(record_rows); alive(a_log); alive(dt_bias); alive(conv_w); alive(i_n); alive(i_h);
    if (slot0 <= 0 || slot_seed <= 0 || n_tok <= 0) {                                                                                 // as today: zeros in the output, nothing else
        if (threadIdx.x < K) for (int t = 0; t < n_tok; ++t) out[(int64_t)(cu0 + t) * p.stride_out + i_h * K + threadIdx.x] = 0;
        ll_wait_tensor(0); asm volatile("s_wait_loadcnt 0" :: "v"(dtb) : "memory"); return;
    }
    // 4. Inputs of this wave, then its state rows
    uint16_t* const hp = conv_state + (int64_t)slot0 * p.stride_cs_slot + i_h * K; float* const rec = records + (int64_t)min(max(rec_raw, 0), p.num_record_rows - 1) * p.stride_rec_row + (int64_t)i_h * p.stride_rec_head;
    tdm2d<5, 0>(RFL(L + M::FA + w * M::FS), (uint64_t)(tok + 4 * P), 256, n_tok, (uint32_t)p.stride_proj * 2);
    if (w == 4) tdm2d<0, 0>(RFL(L + M::G2), (uint64_t)(tok + 3 * P + i_h * K), 256, n_tok, (uint32_t)p.stride_proj * 2);
    if (w == 5) tdm2d<0, 0>(RFL(L + M::NW), (uint64_t)norm_w, 256, 1, 256);
    if (MT > 1 && w == 3 && seed > 0) tdm2d<0, 0>(RFL(L + M::REC), (uint64_t)rec, 1536, seed, (uint32_t)p.stride_rec_tok * 4);
    constexpr int MW = (MT + 1) / 2, MR = MW + 3; v4s x[MR]; const uint16_t* xa[MR];                                                  // rows t0 .. t0 + m + 2 of [history (3 rows) | tokens], a wave with fewer tasks reads its last row again
    const uint64_t h0 = (uint64_t)(hp + c * P), k0 = (uint64_t)(tok + kc); const uint32_t hs = (uint32_t)p.stride_cs_pos * 2, ts = (uint32_t)p.stride_proj * 2;      // 32-bit offsets: at most 1,024 rows
    UNROLL for (int j = 0; j < MR; ++j) {
        const int r = t0 + min(j, m + 2), old = -(int)(r < 3); const uint64_t old2 = (uint64_t)(int64_t)old;                                        // masks, a choice would become a branch
        xa[j] = (const uint16_t*)(((h0 & old2) | (k0 & ~old2)) + (((uint32_t)(seed + r) * hs & old) | ((uint32_t)min(r - 3, last) * ts & ~old))); x[j] = *((const AS1 v4s*)xa[j] + lane);
    }
    const uint16_t be_raw = tok[(int64_t)min(lane & 7, last) * p.stride_proj + 4 * P + K + i_h];
    order();                                                                                                                           // loads come back in order: the small ones must not wait for the state
    if (LATE4[MT - 1]) UNROLL for (int j = 0; j < MR; ++j) asm volatile("" :: "v"(x[j]));
    if (LATE4[MT - 1] & 2) ll_wait_tensor(0);
    if (!TL && STAG4[MT - 1] > 0) { if (blockIdx.x >= 256) __builtin_amdgcn_s_sleep(STAG4[MT - 1]); if (blockIdx.x >= 512) __builtin_amdgcn_s_sleep(STAG4[MT - 1]); }
    AS1 char* const sp = (AS1 char*)(state + (int64_t)slot0 * p.stride_state_slot + (int64_t)(i_h * K + w * 16) * K); v4f S[4][4];
    // TL: the state goes to LDS behind the small inputs, and the operands of the decays are read before the convolution, so that the waits overlap
    constexpr uint32_t TS = (M::END + 255) & ~255u; constexpr bool GL = TL && (LATE4[MT - 1] & 2); v4u ga[GL ? 16 : 1];
    if constexpr (TL) tdm2d<6, 0>(RFL(L + TS + w * 16 * 528), (uint64_t)sp, 512, 16, 512);
    if constexpr (GL) { order(); const uint32_t pa = L + M::FA + w * M::FS + min((lr & 7) + (lr >> 3) * ((MT + 1) / 2), last) * M::WP + half * 16, pb = L + M::WFB + (w * 16 + lr) * M::WP + half * 16;
        UNROLL for (int j = 0; j < 4; ++j) { ga[4 * j] = ldu(pa + j * 64); ga[4 * j + 1] = ldu(pa + j * 64 + 32); ga[4 * j + 2] = ldu(pb + j * 64); ga[4 * j + 3] = ldu(pb + j * 64 + 32); } }
    if constexpr (!TL) { uint32_t so[4]; UNROLL for (int b = 0; b < 4; ++b) so[b] = g * 2048 + (((lane & 15) ^ ((b & 1) << 3)) + (b >> 1) * 16) * 16;
    UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] = *(const AS1 v4f*)(sp + so[b] + q * 512); }
    order();
    // 5. Convolution, SiLU, norm of queries and keys
    {
        UNROLL for (int j = 0; j < MR; ++j) { asm volatile("" :: "v"(x[j])); alive(xa[j]); }
        UNROLL for (int j = 0; j < MW; ++j) if (j < m) {
            v4f y = {0.0f, 0.0f, 0.0f, 0.0f}; UNROLL for (int i = 0; i < 4; ++i) y = mix4(x[j + i], tap[i], y);
            y *= (v4f){sigm(y.x), sigm(y.y), sigm(y.z), sigm(y.w)};
            if (c < 2) { const float ss = sum32(y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w); y *= __builtin_amdgcn_rsqf(ss + 1e-6f) * (c ? 1.0f : 0.08838834764831845f); }
            st4(L + (c == 0 ? M::Q : c == 1 ? M::KK : M::V) + (t0 + j) * 512 + lane * 16, y);
        }
    }
    alive(tok); alive(sp); order();
    // 6. Decays of 16 columns. Rows 0..7 of the product are tokens 0 .. MH - 1, rows 8..15 the tokens from MH on
    const float be = sigm(bf(be_raw)); float bt[MT]; UNROLL for (int t = 0; t < MT; ++t) bt[t] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, be), t));      // lane = token
    {
        constexpr int MH = (MT + 1) / 2; ll_wait_tensor(TL);
        const uint32_t pa = L + M::FA + w * M::FS + min((lr & 7) + (lr >> 3) * MH, last) * M::WP + half * 16, pb = L + M::WFB + (w * 16 + lr) * M::WP + half * 16; GateSum gs;
        UNROLL for (int j = 0; j < 4; ++j) { v8f& r = gs.at(j); if constexpr (GL) r = wmma(ga[4 * j], ga[4 * j + 1], ga[4 * j + 2], ga[4 * j + 3], r); else r = wmma(ldu(pa + j * 64), ldu(pa + j * 64 + 32), ldu(pb + j * 64), ldu(pb + j * 64 + 32), r); }
        const v8f r = gs.total();
        const float na = -ex2(alog * LOG2E) * LOG2E, lb = p.lower_bound * LOG2E;
        UNROLL for (int t = 0; t < MH; ++t) if (t + MH < MT || !half) st1(L + M::A + (t + half * MH) * 512 + (w * 16 + lr) * 4, ex2(lb * __builtin_amdgcn_rcpf(1.0f + ex2(na * (rbf(r[t]) + dtb)))));
    }
    bar();                                                                                                                             // barrier 1
    const uint16_t* xs[MR]; UNROLL for (int j = 1; j < MR; ++j) xs[j] = hide(hp + (int64_t)(min(t0 + min(j, m + 2), n_tok + 2) - 1) * p.stride_cs_pos + c * P);
    // 7. Wave 0 merges the replay, wave t the products of token t: G[i] = <k(i) a(i+1..t), k(t)>, H[i] = <k(i) a(i+1..t), q(t)>, and D k(t), D q(t) with D = a(1) .. a(t)
    const uint32_t la = lane * 16; const v4f one = {1.0f, 1.0f, 1.0f, 1.0f};
    const bool keep = w > 0 && w < n_tok && slot_out > 0 && w <= p.rec_toks; AS1 v4f* const rw = (AS1 v4f*)(rec + (int64_t)w * p.stride_rec_tok - p.stride_rec_tok);
    if (w == 0) {
        v4f d = ldf(L + M::A + la);
        UNROLL for (int j = MT - 2; j >= 0; --j) if (j < seed) { const v4f ra = ldf(L + M::REC + j * 1536 + la), rk = ldf(L + M::REC + j * 1536 + 512 + la); st4(L + M::KD + j * 512 + la, rk * d); d *= ra; }
        st4(L + M::W + la, d);
    }
    if (w < MT) {
        v4f uq = ldf(L + M::Q + w * 512 + la), uk = ldf(L + M::KK + w * 512 + la); float pr[16];
        UNROLL for (int i = MT - 1; i >= 0; --i) {
            const v4f ki = ldf(L + M::KK + i * 512 + la); pr[i] = dot4(ki, uk); pr[8 + i] = dot4(ki, uq);
            if (i > 0) { v4f ai = ldf(L + M::A + i * 512 + la); if (i > w) ai = one; uk *= ai; uq *= ai; }
        }
        st4(L + M::VB + w * M::VR + la, uk); st4(L + M::VB + (MT + w) * M::VR + la, uq);
        UNROLL for (int i = MT; i < 8; ++i) pr[i] = pr[8 + i] = 0.0f;
        const float nb[2] = {-be, -xorl<4>(be)}; float z[4];                                                                          // four sums per register: lane & 3 = earlier token i, times -b(i), exact zeros where i is not earlier
        UNROLL for (int r = 0; r < 4; ++r) if ((r & 1) * 4 < MT) { z[r] = addx<2>(addx<1>(pr[4 * r], pr[4 * r + 1]), addx<1>(pr[4 * r + 2], pr[4 * r + 3])); z[r] += xorl<4>(z[r]); z[r] += xorl<8>(z[r]); z[r] += xor16(z[r]);
            z[r] = (r & 1) * 4 + lane < w + (r >> 1) ? z[r] * nb[r & 1] : 0.0f; }
        if (lane < 4) UNROLL for (int r = 0; r < 4; ++r) if ((r & 1) * 4 < MT) st1(L + M::GM + ((r >> 1) * MT + w) * 32 + (r & 1) * 16 + lane * 4, z[r]);
    }
    bsig();                                                                                                                            // barrier 2
    // History of the next step while the others finish: rows 1 .. n_tok + 2 move to the places 0 .. n_tok + 1 (barrier 1: all waves have read the old rows). Decays and keys of the record
    // Row r belongs to place r - 1. A wave with rows of its neighbour stores them too, the same value to the same place, so that there is no branch
    UNROLL for (int j = 1; j < MR; ++j) *((AS1 v4s*)xs[j] + lane) = x[j];
    v4f ra, rk; if (keep) { ra = ldf(L + M::A + w * 512 + la); rk = ldf(L + M::KK + w * 512 + la); rw[lane] = ra; rw[32 + lane] = rk; }
    bwait(); UNROLL for (int j = 1; j < MR; ++j) alive(xs[j]); order();
    int l2 = lane; asm("" : "+v"(l2)); uint32_t lo[4]; UNROLL for (int b = 0; b < 4; ++b) lo[b] = (((l2 & 15) ^ ((b & 1) << 3)) + (b >> 1) * 16) * 16;
    if constexpr (TL) { ll_wait_tensor(0); const uint32_t st = L + TS + (w * 16 + g * 4) * 528; UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] = ldf(st + q * 528 + lo[b]); }
    if constexpr (MT > 1) prio<0>();
    // 8. Decay and replay. er: errors of the four rows of the lane group
    {
        const uint32_t rows4 = (w * 16 + g * 4) * 4; const Vec4 d = ldv4(L + M::W, lo); Vec4 kd; v4f er; if constexpr (MT > 1) { kd = ldv4(L + M::KD, lo); er = ldf(L + M::REC + 1024 + rows4); }
        UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] *= d.v[b];
        UNROLL for (int j = 0; j < MT - 1; ++j) {
            if (j >= seed) break;
            Vec4 nk = kd; v4f ne = er; if (j + 2 < MT) { nk = ldv4(L + M::KD + (j + 1) * 512, lo); ne = ldf(L + M::REC + (j + 1) * 1536 + 1024 + rows4); }
            const float e[4] = {er.x, er.y, er.z, er.w}; rank1(S, e, kd); kd = nk; er = ne;
        }
    }
    // 9. All tokens at once: state times keys and queries (lane & 15 = column c: key of token c, query of token c - 8), then the triangular system
    //    e(t) = b(t) (v(t) - Pk(t) - sum e(i) G[t][i]), o(t) = Pq(t) + sum e(i) H[t][i]
    {
        const int c = lr, tl = lane & 7; const uint32_t sr = L + M::SC + (w * 16 + g * 4) * M::SR, ar = L + M::SC + (w * 16 + lr) * M::SR + half * 16, br = L + M::VB + (c < 8 ? c : MT + c - 8) * M::VR + half * 16;
        const uint32_t ow = (w * 16 + half * 8) * 4; v8f P[2]; UNROLL for (int i = 0; i < 2; ++i) P[i] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
        constexpr int CH = 2; v4f a[CH], b[CH];                                                                                        // pieces of 8 CH columns, the next one is loaded before the products of this one
        UNROLL for (int u = 0; u < 2; ++u) {
            UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int e = 0; e < 2; ++e) st4(sr + q * M::SR + ((lr ^ (e << 3)) * 16), S[q][2 * u + e]);
            UNROLL for (int k = 0; k < 8 / CH; ++k) {
                v4f na[CH], nv[CH]; UNROLL for (int m = 0; m < CH; ++m) { na[m] = ldf(ar + (k * CH + m) * 32); nv[m] = ldf(br + u * 256 + (k * CH + m) * 32); }
                order();
                if (u + k > 0) UNROLL for (int m = 0; m < CH; ++m) { P[0] = wmf(a[m].xy, b[m].xy, P[0]); P[1] = wmf(a[m].zw, b[m].zw, P[1]); }
                UNROLL for (int m = 0; m < CH; ++m) { a[m] = na[m]; b[m] = nv[m]; }
            }
        }
        UNROLL for (int m = 0; m < CH; ++m) { P[0] = wmf(a[m].xy, b[m].xy, P[0]); P[1] = wmf(a[m].zw, b[m].zw, P[1]); }
        const v4f v0 = ldf(L + M::V + min(tl, MT - 1) * 512 + ow), v1 = ldf(L + M::V + min(tl, MT - 1) * 512 + ow + 16); const uint32_t gr = L + M::GM + (c < 8 ? c : MT + c - 8) * 32;
        v4f f0 = ldf(gr), f1; if constexpr (MT > 4) f1 = ldf(gr + 16); float y[8], cf[8]; UNROLL for (int i = 0; i < 4; ++i) { cf[i] = f0[i]; if constexpr (MT > 4) cf[4 + i] = f1[i]; }
        UNROLL for (int i = 0; i < 8; ++i) y[i] = (c < 8 ? (i < 4 ? v0[i & 3] : v1[i & 3]) : 0.0f) - (P[0][i] + P[1][i]);              // queries with the other sign, so that both parts have the same update
        solve<0, MT>(y, cf, n_tok);
        const float fb = c < 8 ? be : -1.0f; UNROLL for (int i = 0; i < 8; ++i) y[i] *= fb;
        if (tl < MT) { const uint32_t eo = L + (c < 8 ? M::E : M::O) + tl * 512 + ow; st4(eo, (v4f){y[0], y[1], y[2], y[3]}); st4(eo + 16, (v4f){y[4], y[5], y[6], y[7]}); }
        const Vec4 k = ldv4(L + M::KK, lo); float eq[4]; UNROLL for (int q = 0; q < 4; ++q) { const float e0 = dpp<0x150>(y[q]), e1 = dpp<0x150>(y[4 + q]); eq[q] = g & 1 ? e1 : e0; }
        rank1(S, eq, k);                                                                                                               // the state behind token 0
    }
    if constexpr (MT > 1) prio<3>(); bsig();                                                            // barrier 3
    // The state goes out here: a store holds back every later vector instruction of its wave until its data has left the registers, so no wave has work left that the others wait for
    { uint32_t so[4]; UNROLL for (int b = 0; b < 4; ++b) so[b] = g * 2048 + lo[b]; UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) *(AS1 v4f*)(sp + so[b] + q * 512) = S[q][b]; }
    bwait();
    // 10. Wave t: norm, gate and output of token t, errors to the record
    if (w < n_tok) {
        const v4f ou = ldf(L + M::O + w * 512 + la), ov = {rbf(ou.x), rbf(ou.y), rbf(ou.z), rbf(ou.w)}, nf = bf4(lds4(L + M::NW + lane * 8)), gf = bf4(lds4(L + M::G2 + w * 256 + lane * 8));
        const float rs = __builtin_amdgcn_rsqf(sum32(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w) * (1.0f / K) + p.norm_eps);
        const v2f o = {__builtin_bit_cast(float, pkbf(ov.x * rs * nf.x * sigm(gf.x), ov.y * rs * nf.y * sigm(gf.y))), __builtin_bit_cast(float, pkbf(ov.z * rs * nf.z * sigm(gf.z), ov.w * rs * nf.w * sigm(gf.w)))};
        *((AS1 v2f*)(out + (int64_t)(cu0 + w) * p.stride_out + i_h * K) + lane) = o;
        if (keep) rw[64 + lane] = ldf(L + M::E + w * 512 + la);
    }
}
// 1 to 5 columns: products of state and vectors with packed operations and sums over the lanes. The matrix instruction always takes 16 vectors, that pays from 6 columns on
namespace few {
template <int MT> struct Map4 {
    static constexpr uint32_t WP = 272, WFB = 0, FA = 128 * WP, FS = MT * WP, A = FA + 8 * FS, Q = A + MT * 512, KK = Q + MT * 512, V = KK + MT * 512, REC = V + MT * 512, G2 = REC + (MT - 1) * 1536, NW = G2 + MT * 256, END = NW + 256,
                              // second use of the f_b weights, after the first barrier: merged replay, decayed keys and queries, corrections [t][16], outputs, errors. ONE is written before it, into the place of FA of wave 7 it never reads
                              W = 0, KD = W + 512, DK = KD + (MT - 1) * 512, DQ = DK + (MT - 1) * 512, GH = DQ + (MT - 1) * 512, O = GH + MT * 64, E = O + MT * 512, END2 = E + MT * 512;
};
// e(t) = (v(t) - Pk(t) - sum e(i) G[t][i]) b(t), o(t) = Pq(t) + sum e(i) H[t][i]. gh: lane i of 16 has G[t][i], lane 8 + i H[t][i]
template <int I, int N, int O> DI float tri(float a, float gh, const float* e) { if constexpr (I < N) return tri<I + 1, N, O>(dpp<0x150 + O + I>(gh) * e[I] + a, gh, e); else return a; }
template <int T, int MT> DI void solve(const float* Pk, const float* Pq, const float* v, const float* gh, const float* b, float* e, float* o) {
    if constexpr (T < MT) {
       
        e[T] = (v[T] - tri<1, T, 0>(Pk[T], gh[T], e)) * b[T]; o[T] = rbf(tri<1, T + 1, 8>(Pq[T], gh[T], e)); solve<T + 1, MT>(Pk, Pq, v, gh, b, e, o);
    }
}
template <int MT, int HV, bool TL, typename... Args> DI void kda4_body(char* lds, const uint16_t* __restrict__ proj, const uint16_t* __restrict__ w_fb, const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ conv_w,
    uint16_t* conv_state, float* state, const int32_t* __restrict__ state_idx, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ num_acc, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out,
    float* records, const int32_t* __restrict__ record_rows, Args... args) {
    using M = Map4<MT>; constexpr int K = 128, P = HV * K; static_assert(M::END2 <= M::FA);
    const KdaCoreParams p = params<HV, MT>(args...);
    const uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds; const int lane = threadIdx.x & 31, w = RFL(threadIdx.x >> 5), i_n = blockIdx.x / HV, i_h = blockIdx.x % HV;
    if constexpr (MT > 1) prio<3>();
    // 1. The table of the request: everything else that takes long hangs on it
    const AS4 int32_t* const cup = hide((const AS4 int32_t*)(cu_seqlens + i_n)); const AS1 int32_t* const idx = hide((const AS1 int32_t*)(state_idx + (int64_t)i_n * p.stride_idx_seq)); const int col = min(lane, MT - 1);
    const int cu0 = cup[0], cu1 = cup[1], raw_acc = num_acc[i_n], rec_raw = record_rows[i_n];
    const int raw_slot = idx[col]; const float alog = a_log[i_h];
    order(); code_prefetch<TL ? code_lines5<MT>() : code_lines<MT>()>();
    // 2. Loads that do not depend on the request. Convolution tasks: waves 0 to 2 queries, 3 to 5 keys, 6 and 7 values, tokens t0 .. t0 + m - 1
    constexpr uint32_t T0S = task_t0s(MT), MS = task_ms(MT); const int c = 0x22111000u >> 4 * w & 15, t0 = T0S >> 4 * w & 15, m = MS >> 4 * w & 15;
    const int lr = lane & 15, half = lane >> 4, g = lane >> 3;
    tdm2d<5, 0>(RFL(L + M::WFB + w * 16 * M::WP), (uint64_t)(w_fb + (i_h * K + w * 16) * K), 256, 16, 256);
    v4f tap[4]; { const AS1 float* const cw = (const AS1 float*)(conv_w + (int64_t)c * p.stride_cw_group + i_h * K); UNROLL for (int i = 0; i < 4; ++i) tap[i] = *(const AS1 v4f*)(cw + (int64_t)i * p.stride_cw_width + lane * 4); }
    const float dtb = dt_bias[i_h * K + w * 16 + lr];
    const int kc = c * P + i_h * K;
    order();
    // 3. What the table says. The same for all waves of the group
    const int n_tok = min(min(cu1 - cu0, MT), p.num_tokens - cu0) & -(int)(cu0 >= 0 & cu0 < p.num_tokens), seed = max(raw_acc, 1) - 1, last = n_tok - 1;
    const int valid_slot = (raw_slot > 0 && raw_slot < p.num_state_slots) ? raw_slot : 0;                                            // lane = column
    const int slot0 = __builtin_amdgcn_readlane(valid_slot, 0), slot_out = __builtin_amdgcn_readlane(valid_slot, w), slot_seed = __builtin_amdgcn_readlane(valid_slot, seed & 7) & -(int)(seed < MT);
    const uint16_t* const tok = proj + (int64_t)cu0 * p.stride_proj;
    alive(idx); alive(cup); asm volatile("" :: "v"(col)); alive(num_acc); alive(record_rows); alive(a_log); alive(dt_bias); alive(conv_w); alive(i_n); alive(i_h);
    if (slot0 <= 0 || slot_seed <= 0 || n_tok <= 0) {                                                                                 // as today: zeros in the output, nothing else
        if (threadIdx.x < K) for (int t = 0; t < n_tok; ++t) out[(int64_t)(cu0 + t) * p.stride_out + i_h * K + threadIdx.x] = 0;
        ll_wait_tensor(0); asm volatile("s_wait_loadcnt 0" :: "v"(dtb) : "memory"); return;
    }
    // 4. Inputs of this wave, then its state rows
    uint16_t* const hp = conv_state + (int64_t)slot0 * p.stride_cs_slot + i_h * K; float* const rec = records + (int64_t)min(max(rec_raw, 0), p.num_record_rows - 1) * p.stride_rec_row + (int64_t)i_h * p.stride_rec_head;
    tdm2d<5, 0>(RFL(L + M::FA + w * M::FS), (uint64_t)(tok + 4 * P), 256, n_tok, (uint32_t)p.stride_proj * 2);
    if (w == 4) tdm2d<0, 0>(RFL(L + M::G2), (uint64_t)(tok + 3 * P + i_h * K), 256, n_tok, (uint32_t)p.stride_proj * 2);
    if (w == 5) tdm2d<0, 0>(RFL(L + M::NW), (uint64_t)norm_w, 256, 1, 256);
    if (MT > 1 && w == 3 && seed > 0) tdm2d<0, 0>(RFL(L + M::REC), (uint64_t)rec, 1536, seed, (uint32_t)p.stride_rec_tok * 4);
    constexpr int MW = (MT + 1) / 2, MR = MW + 3; v4s x[MR]; const uint16_t* xa[MR];                                                  // rows t0 .. t0 + m + 2 of [history (3 rows) | tokens], a wave with fewer tasks reads its last row again
    const uint64_t h0 = (uint64_t)(hp + c * P), k0 = (uint64_t)(tok + kc); const uint32_t hs = (uint32_t)p.stride_cs_pos * 2, ts = (uint32_t)p.stride_proj * 2;      // 32-bit offsets: at most 1,024 rows
    UNROLL for (int j = 0; j < MR; ++j) {
        const int r = t0 + min(j, m + 2), old = -(int)(r < 3); const uint64_t old2 = (uint64_t)(int64_t)old;                                        // masks, a choice would become a branch
        xa[j] = (const uint16_t*)(((h0 & old2) | (k0 & ~old2)) + (((uint32_t)(seed + r) * hs & old) | ((uint32_t)min(r - 3, last) * ts & ~old))); x[j] = *((const AS1 v4s*)xa[j] + lane);
    }
    const uint16_t be_raw = tok[(int64_t)min(lane, last) * p.stride_proj + 4 * P + K + i_h];
    order();                                                                                                                           // loads come back in order: the small ones must not wait for the state
    if (LATE4[MT - 1]) UNROLL for (int j = 0; j < MR; ++j) asm volatile("" :: "v"(x[j]));
    if (LATE4[MT - 1] & 2) ll_wait_tensor(0);
    if (!TL && STAG4[MT - 1] > 0) { if (blockIdx.x >= 256) __builtin_amdgcn_s_sleep(STAG4[MT - 1]); if (blockIdx.x >= 512) __builtin_amdgcn_s_sleep(STAG4[MT - 1]); }
    AS1 char* const sp = (AS1 char*)(state + (int64_t)slot0 * p.stride_state_slot + (int64_t)(i_h * K + w * 16) * K); v4f S[4][4];
    // TL: the state goes to LDS behind the small inputs, and the operands of the decays are read before the convolution, so that the waits overlap
    constexpr uint32_t TS = (M::END + 255) & ~255u; constexpr bool GL = TL && (LATE4[MT - 1] & 2); v4u ga[GL ? 16 : 1];
    if constexpr (TL) tdm2d<6, 0>(RFL(L + TS + w * 16 * 528), (uint64_t)sp, 512, 16, 512);
    if constexpr (GL) { order(); const uint32_t pa = L + M::FA + w * M::FS + min((lr & 7) + (lr >> 3) * ((MT + 1) / 2), last) * M::WP + half * 16, pb = L + M::WFB + (w * 16 + lr) * M::WP + half * 16;
        UNROLL for (int j = 0; j < 4; ++j) { ga[4 * j] = ldu(pa + j * 64); ga[4 * j + 1] = ldu(pa + j * 64 + 32); ga[4 * j + 2] = ldu(pb + j * 64); ga[4 * j + 3] = ldu(pb + j * 64 + 32); } }
    if constexpr (!TL) { uint32_t so[4]; UNROLL for (int b = 0; b < 4; ++b) so[b] = g * 2048 + (lane ^ (b << 3)) * 16;
    UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] = *(const AS1 v4f*)(sp + so[b] + q * 512); }
    order();
    // 5. Convolution, SiLU, norm of queries and keys
    {
        UNROLL for (int j = 0; j < MR; ++j) { asm volatile("" :: "v"(x[j])); alive(xa[j]); }
        UNROLL for (int j = 0; j < MW; ++j) if (j < m) {
            v4f y = {0.0f, 0.0f, 0.0f, 0.0f}; UNROLL for (int i = 0; i < 4; ++i) y = mix4(x[j + i], tap[i], y);
            y *= (v4f){sigm(y.x), sigm(y.y), sigm(y.z), sigm(y.w)};
            if (c < 2) { const float ss = sum32(y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w); y *= __builtin_amdgcn_rsqf(ss + 1e-6f) * (c ? 1.0f : 0.08838834764831845f); }
            st4(L + (c == 0 ? M::Q : c == 1 ? M::KK : M::V) + (t0 + j) * 512 + lane * 16, y);
        }
    }
    alive(tok); alive(sp); order();
    // 6. Decays of 16 columns. Rows 0..7 of the product are tokens 0 .. MH - 1, rows 8..15 the tokens from MH on
    const float be = sigm(bf(be_raw)); float bt[MT]; UNROLL for (int t = 0; t < MT; ++t) bt[t] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, be), t));      // lane = token
    {
        constexpr int MH = (MT + 1) / 2; ll_wait_tensor(TL);
        const uint32_t pa = L + M::FA + w * M::FS + min((lr & 7) + (lr >> 3) * MH, last) * M::WP + half * 16, pb = L + M::WFB + (w * 16 + lr) * M::WP + half * 16; GateSum gs;
        UNROLL for (int j = 0; j < 4; ++j) { v8f& r = gs.at(j); if constexpr (GL) r = wmma(ga[4 * j], ga[4 * j + 1], ga[4 * j + 2], ga[4 * j + 3], r); else r = wmma(ldu(pa + j * 64), ldu(pa + j * 64 + 32), ldu(pb + j * 64), ldu(pb + j * 64 + 32), r); }
        const v8f r = gs.total();
        const float na = -ex2(alog * LOG2E) * LOG2E, lb = p.lower_bound * LOG2E;
        UNROLL for (int t = 0; t < MH; ++t) st1(L + M::A + min(t + half * MH, MT - 1) * 512 + (w * 16 + lr) * 4, ex2(lb * __builtin_amdgcn_rcpf(1.0f + ex2(na * (rbf(r[t]) + dtb)))));
    }
    bar();                                                                                                                             // barrier 1
    const uint16_t* xs[MR]; UNROLL for (int j = 1; j < MR; ++j) xs[j] = hide(hp + (int64_t)(min(t0 + min(j, m + 2), n_tok + 2) - 1) * p.stride_cs_pos + c * P);
    // 7. Wave 0 merges the replay, wave t the products of token t: G[i] = <k(i) a(i+1..t), k(t)>, H[i] = <k(i) a(i+1..t), q(t)>, and D k(t), D q(t) with D = a(1) .. a(t)
    const uint32_t la = lane * 16; const v4f one = {1.0f, 1.0f, 1.0f, 1.0f};
    const bool keep = w > 0 && w < n_tok && slot_out > 0 && w <= p.rec_toks; AS1 v4f* const rw = (AS1 v4f*)(rec + (int64_t)w * p.stride_rec_tok - p.stride_rec_tok);
    if (w == 0) {
        v4f d = ldf(L + M::A + la);
        UNROLL for (int j = MT - 2; j >= 0; --j) if (j < seed) { const v4f ra = ldf(L + M::REC + j * 1536 + la), rk = ldf(L + M::REC + j * 1536 + 512 + la); st4(L + M::KD + j * 512 + la, rk * d); d *= ra; }
        st4(L + M::W + la, d);
    }
    if constexpr (MT > 1) if (w > 0 && w < MT) {
        v4f uq = ldf(L + M::Q + w * 512 + la), uk = ldf(L + M::KK + w * 512 + la); float pr[16];
        UNROLL for (int i = MT - 1; i > 0; --i) {
            const v4f ki = ldf(L + M::KK + i * 512 + la); v4f ai = ldf(L + M::A + i * 512 + la); if (i > w) ai = one;
            pr[i] = dot4(ki, uk); pr[8 + i] = dot4(ki, uq); uk *= ai; uq *= ai;
        }
        st4(L + M::DK - 512 + w * 512 + la, uk); st4(L + M::DQ - 512 + w * 512 + la, uq);
        pr[0] = pr[8] = 0.0f; UNROLL for (int i = MT; i < 8; ++i) pr[i] = pr[8 + i] = 0.0f;
        float z[4]; UNROLL for (int r = 0; r < 4; ++r) if ((r & 1) * 4 < MT) { z[r] = addx<2>(addx<1>(pr[4 * r], pr[4 * r + 1]), addx<1>(pr[4 * r + 2], pr[4 * r + 3])); z[r] += xorl<4>(z[r]); z[r] += xorl<8>(z[r]); z[r] += xor16(z[r]); }      // four sums per register, lane & 3
        if (lane < 4) UNROLL for (int r = 0; r < 4; ++r) if ((r & 1) * 4 < MT) st1(L + M::GH + w * 64 + r * 16 + lane * 4, z[r]);
    }
    bsig();                                                                                                                            // barrier 2
    // History of the next step while the others finish: rows 1 .. n_tok + 2 move to the places 0 .. n_tok + 1 (barrier 1: all waves have read the old rows). Decays and keys of the record
    // Row r belongs to place r - 1. A wave with rows of its neighbour stores them too, the same value to the same place, so that there is no branch
    UNROLL for (int j = 1; j < MR; ++j) *((AS1 v4s*)xs[j] + lane) = x[j];
    v4f ra, rk; if (keep) { ra = ldf(L + M::A + w * 512 + la); rk = ldf(L + M::KK + w * 512 + la); rw[lane] = ra; rw[32 + lane] = rk; }
    bwait(); UNROLL for (int j = 1; j < MR; ++j) alive(xs[j]); order();
    int l2 = lane; asm("" : "+v"(l2)); uint32_t lo[4]; UNROLL for (int b = 0; b < 4; ++b) lo[b] = (l2 ^ (b << 3)) * 16;
    if constexpr (TL) { ll_wait_tensor(0); const uint32_t st = L + TS + (w * 16 + g * 4) * 528; UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] = ldf(st + q * 528 + lo[b]); }
    if constexpr (MT > 1) prio<0>();
    // 8. Replay and token 0. er: errors of the four rows of the lane group
    const uint32_t rows4 = (w * 16 + g * 4) * 4, row1 = (w * 16 + g * 4 + (lane & 3)) * 4;
    {
        const Vec4 d = ldv4(L + M::W, lo); Vec4 kd; v4f er; if constexpr (MT > 1) { kd = ldv4(L + M::KD, lo); er = ldf(L + M::REC + 1024 + rows4); }
        UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] *= d.v[b];
        UNROLL for (int j = 0; j < MT - 1; ++j) {
            if (j >= seed) break;
            Vec4 nk = kd; v4f ne = er; if (j + 2 < MT) { nk = ldv4(L + M::KD + (j + 1) * 512, lo); ne = ldf(L + M::REC + (j + 1) * 1536 + 1024 + rows4); }
            const float e4[4] = {er.x, er.y, er.z, er.w}; rank1(S, e4, kd); kd = nk; er = ne;
        }
    }
    {
        const Vec4 k = ldv4(L + M::KK, lo); const float e = (ld1(L + M::V + row1) - dots(S, k)) * bt[0]; const float e4[4] = {dpp<0x00>(e), dpp<0x55>(e), dpp<0xAA>(e), dpp<0xFF>(e)}; rank1(S, e4, k);
    }
    const bool first = !(lane & 4); const float o0 = rbf(dots(S, ldv4(L + M::Q, lo))); if (first) st1(L + M::O + row1, o0);                 // lanes c and c + 4 hold the same row, one of them writes
    const bool early = MT > 1 && (0x55 >> w & 1); if (early) { order(); { uint32_t so[4]; UNROLL for (int b = 0; b < 4; ++b) so[b] = g * 2048 + lo[b]; UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) *(AS1 v4f*)(sp + so[b] + q * 512) = S[q][b]; } order(); }
    // 9. Later tokens: dot products with the state behind token 0, then the small triangular system. Lanes with the same row have the same value
    if constexpr (MT > 1) {
        float Pk[MT], Pq[MT], vt[MT], gh[MT], er[MT], o[MT];
        UNROLL for (int t = 1; t < MT; ++t) {
            Pk[t] = dots(S, ldv4(L + M::DK + (t - 1) * 512, lo)); Pq[t] = dots(S, ldv4(L + M::DQ + (t - 1) * 512, lo));
        }
        UNROLL for (int t = 1; t < MT; ++t) { vt[t] = ld1(L + M::V + t * 512 + row1); gh[t] = ld1(L + M::GH + t * 64 + lr * 4); }
        solve<1, MT>(Pk, Pq, vt, gh, bt, er, o); if (first) UNROLL for (int t = 1; t < MT; ++t) { st1(L + M::E + t * 512 + row1, er[t]); st1(L + M::O + t * 512 + row1, o[t]); }
    }
    if constexpr (MT > 1) prio<3>(); bsig();                                                            // barrier 3
    // The state goes out here: a store holds back every later vector instruction of its wave until its data has left the registers, so no wave has work left that the others wait for
    if (!early) { uint32_t so[4]; UNROLL for (int b = 0; b < 4; ++b) so[b] = g * 2048 + lo[b]; UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) *(AS1 v4f*)(sp + so[b] + q * 512) = S[q][b]; }
    bwait();
    // 10. Wave t: norm, gate and output of token t, errors to the record
    if (w < n_tok) {
        const v4f ov = ldf(L + M::O + w * 512 + la), nf = bf4(lds4(L + M::NW + lane * 8)), gf = bf4(lds4(L + M::G2 + w * 256 + lane * 8));
        const float rs = __builtin_amdgcn_rsqf(sum32(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w) * (1.0f / K) + p.norm_eps);
        const v2f o = {__builtin_bit_cast(float, pkbf(ov.x * rs * nf.x * sigm(gf.x), ov.y * rs * nf.y * sigm(gf.y))), __builtin_bit_cast(float, pkbf(ov.z * rs * nf.z * sigm(gf.z), ov.w * rs * nf.w * sigm(gf.w)))};
        *((AS1 v2f*)(out + (int64_t)(cu0 + w) * p.stride_out + i_h * K) + lane) = o;
        if (keep) rw[64 + lane] = ldf(L + M::E + w * 512 + la);
    }
}
}
template <int MT> constexpr int code_lines6() { constexpr int nB[8] = {64, 92, 106, 119, 138, 120, 132, 134}; return nB[MT - 1]; }
#ifndef LATE
#define LATE 3
#endif
// Many requests. More heads than places on the chip: PLACES groups, each works on every PLACES-th head: same head number, so weights and taps are loaded once, other request.
// While a group works on one head, the table and the small inputs of its next head are on the way, and the next state is asked for right behind the stores of this one. Same three barriers per head, one more before the first head of a run
#ifndef MXB
#define MXB 6
#endif
constexpr int ROUNDS = 16;                                                                                                             // most heads of a group: size of its table in LDS. More requests: one group per head
#ifndef PL
#define PL 768
#endif
#ifndef STAG
#define STAG 16
#endif
constexpr int PLACES = PL;                                                                                                            // 3 groups on each of 256 CUs, a multiple of 24 and 12
template <int MT> struct Map6 {
    static constexpr uint32_t WP = 272, WFB = 0, SC = 0, SR = 272, FA = 128 * WP, X = FA + MT * WP, XS = (MT + 3) * 256, A = X + 3 * XS, Q = A + MT * 512, KK = Q + MT * 512, V = KK + MT * 512, O = V + MT * 512, E = O + MT * 512,
                              REC = E + MT * 512, G2 = REC + (MT - 1) * 1536, W = G2 + MT * 256, KD = W + 512, VB = KD + (MT - 1) * 512, VR = 528, GM = VB + (MT + 8) * VR, NW = GM + (MT + 8) * 32, TP = NW + 256, TB = TP + 3 * 2048, END = TB + ROUNDS * 48;
    static_assert(END <= 327680 / (PLACES / 256));
};
struct Tab { int cu0, cu1, acc, rec, slot; };                                                                                          // raw table of a request, slot: one column per lane
struct Req { int cu0, n_tok, seed, slot0, rec, keep, ok; };                                                                              // keep: this wave writes the record of its token

// e(t) = (v(t) - Pk(t) - sum e(i) G[t][i]) b(t), o(t) = Pq(t) + sum e(i) H[t][i]. gh: lane i of 16 has G[t][i], lane 8 + i H[t][i], b: lane t of 8 has b(t)
template <int I, int N, int O> DI float tri(float a, float gh, const float* e) { if constexpr (I < N) return tri<I + 1, N, O>(dpp<0x150 + O + I>(gh) * e[I] + a, gh, e); else return a; }
template <int T, int MT> DI void solved(const float* Pk, const float* Pq, const float* v, const float* gh, float b, float* e, float* o) {
    if constexpr (T < MT) { e[T] = (v[T] - tri<1, T, 0>(Pk[T], gh[T], e)) * dpp<0x150 + T>(b); o[T] = rbf(tri<1, T + 1, 8>(Pq[T], gh[T], e)); solved<T + 1, MT>(Pk, Pq, v, gh, b, e, o); }
}
template <int MT, int HV> DI void kda6_body(char* lds, const uint16_t* __restrict__ proj, const uint16_t* __restrict__ w_fb, const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ conv_w,
    uint16_t* conv_state, float* state, const int32_t* __restrict__ state_idx, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ num_acc, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out,
    float* records, const int32_t* __restrict__ record_rows, uint32_t counts, uint32_t shape, int n_req) {
    using M = Map6<MT>; constexpr int K = 128, P = HV * K, NS = PLACES / HV; static_assert(PLACES % HV == 0);
    constexpr bool MX = MT >= MXB;                                                                                                 // products of state and vectors: matrix instruction (always 16 vectors), below 6 columns packed products and lane sums. Then the f_b weights stay in LDS for all heads of the group
    const KdaCoreParams p = params<HV, MT>(counts, shape);
    int w = RFL(threadIdx.x >> 5), i_h = blockIdx.x % HV;
    // Lane, wave, head number and LDS base are new to the compiler in every round. Otherwise it keeps about 100 addresses in registers over the whole loop
    uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds, la; int lane = threadIdx.x & 31, lr, half, g; auto again = [&]() { asm volatile("" : "+v"(lane), "+s"(L), "+s"(w), "+s"(i_h)); lr = lane & 15; half = lane >> 4; g = lane >> 3; la = lane * 16; }; again();
    const uint32_t ts = (uint32_t)p.stride_proj * 2, hs = (uint32_t)p.stride_cs_pos * 2;
    // Tables and what they say. The same for all waves of the group
    auto table = [&](int n) { const AS4 int32_t* const cup = (const AS4 int32_t*)(cu_seqlens + n); return Tab{cup[0], cup[1], *(const AS4 int32_t*)(num_acc + n), *(const AS4 int32_t*)(record_rows + n), *(const AS1 int32_t*)(state_idx + (int64_t)n * p.stride_idx_seq + min(lane, MT - 1))}; };
    auto decode = [&](const Tab& t) {
        Req r; r.cu0 = t.cu0; r.n_tok = min(min(t.cu1 - t.cu0, MT), p.num_tokens - t.cu0) & -(int)(t.cu0 >= 0 & t.cu0 < p.num_tokens); r.seed = max(t.acc, 1) - 1;
        const int vs = (t.slot > 0 && t.slot < p.num_state_slots) ? t.slot : 0, slot_seed = __builtin_amdgcn_readlane(vs, r.seed & 7) & -(int)(r.seed < MT);
        r.slot0 = __builtin_amdgcn_readlane(vs, 0); r.ok = r.slot0 > 0 && slot_seed > 0 && r.n_tok > 0; r.keep = w > 0 && w < r.n_tok && __builtin_amdgcn_readlane(vs, w) > 0 && w <= p.rec_toks;
        r.rec = min(max(t.rec, 0), p.num_record_rows - 1); return r;
    };
    // Tables of all heads of this group: 48 B each in LDS [cu0, cu1, accepted, record row | 8 slots], loaded by waves 2 to 7 at the start. A table on its way in registers would have to arrive before the next round can begin
    auto gather = [&]() { const int j = lane >> 1, e = lane & 1, q = w < 2 ? 0 : w - 2, m0 = blockIdx.x / HV + j * NS, m = m0 < n_req ? m0 : (int)(blockIdx.x / HV);
        const AS1 int32_t* a = (const AS1 int32_t*)cu_seqlens + m + e; if (q == 1) a = (const AS1 int32_t*)(e ? record_rows : num_acc) + m; if (q > 1) a = (const AS1 int32_t*)state_idx + (int64_t)m * p.stride_idx_seq + min(2 * q - 4 + e, MT - 1); return *a; };
    auto table_lds = [&](int k) { const uint32_t a = L + M::TB + k * 48; const v4u f = ldu(a); return Tab{RFL((int)f.x), RFL((int)f.y), RFL((int)f.z), RFL((int)f.w), *(const AS3 int32_t*)(uintptr_t)(a + 16 + min(lane, MT - 1) * 4)}; };
    // Addresses are made where they are used: a pointer per input would take too many scalar registers for two heads
    auto tok = [&](const Req& r) { return proj + (int64_t)r.cu0 * p.stride_proj; };
    auto hp = [&](const Req& r) { return conv_state + (int64_t)r.slot0 * p.stride_cs_slot + i_h * K; };
    auto rec = [&](const Req& r) { return records + (int64_t)r.rec * p.stride_rec_row + (int64_t)i_h * p.stride_rec_head; };
    auto sp = [&](const Req& r) { return (AS1 char*)(state + (int64_t)r.slot0 * p.stride_state_slot + (int64_t)(i_h * K + w * 16) * K); };
    // Small inputs. Rows of the convolution [3 history rows | tokens] by waves 1 to 3, FA by wave 5: there before barrier 3 of the head in front. Gate rows by wave 4. Records by wave 0, which needs them first
    auto ask_rows = [&](const Req& r) {
        if (w >= 1 && w < 4) { const int c = w - 1; tdm2d<0, 0>(RFL(L + M::X + c * M::XS), (uint64_t)(hp(r) + (int64_t)r.seed * p.stride_cs_pos + c * P), 256, 3, hs); tdm2d<0, 0>(RFL(L + M::X + c * M::XS + 768), (uint64_t)(tok(r) + c * P + i_h * K), 256, r.n_tok, ts); }
        if (w == 5) tdm2d<5, 0>(RFL(L + M::FA), (uint64_t)(tok(r) + 4 * P), 256, r.n_tok, ts);
    };
    auto ask_rec = [&](const Req& r) { if (MT > 1 && w == 0 && r.seed > 0) tdm2d<0, 0>(RFL(L + M::REC), (uint64_t)rec(r), 1536, r.seed, (uint32_t)p.stride_rec_tok * 4); };
    auto ask_gate = [&](const Req& r) { if (w == 4) tdm2d<0, 0>(RFL(L + M::G2), (uint64_t)(tok(r) + 3 * P + i_h * K), 256, r.n_tok, ts); };
    auto ask_fb = [&]() { tdm2d<5, 0>(RFL(L + M::WFB + w * 16 * M::WP), (uint64_t)(w_fb + (i_h * K + w * 16) * K), 256, 16, 256); };
    // hide(): with one column the compiler sees one address for all lanes, and then it loses this 16-bit load on the way to the next round (wrong results, no message)
    auto beta = [&](const Req& r) { return (uint32_t)tok(r)[(int64_t)min(lane & 7, hide(r.n_tok) - 1) * p.stride_proj + 4 * P + K + i_h]; };
    struct Off { uint32_t v[4]; }; auto columns = [&]() { Off o; UNROLL for (int b = 0; b < 4; ++b) o.v[b] = ((lr ^ ((b & 1) << 3)) + (b >> 1) * 16) * 16; return o; };       // place of S[q][b] within a row


    // 10. Wave t: norm, gate and output of token t, errors to the record. If there is a next head: behind the request of its state. O, E and the gate rows stay as they are until barrier 1 of that head
    auto emit = [&](const Req& o) {
        if (w < o.n_tok) {
            const v4f ou = ldf(L + M::O + w * 512 + la), ov = {rbf(ou.x), rbf(ou.y), rbf(ou.z), rbf(ou.w)}, nf = bf4(lds4(L + M::NW + lane * 8)), gf = bf4(lds4(L + M::G2 + w * 256 + lane * 8));
            const float rs = __builtin_amdgcn_rsqf(sum32(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w) * (1.0f / K) + p.norm_eps);
            const v2f u = {__builtin_bit_cast(float, pkbf(ov.x * rs * nf.x * sigm(gf.x), ov.y * rs * nf.y * sigm(gf.y))), __builtin_bit_cast(float, pkbf(ov.z * rs * nf.z * sigm(gf.z), ov.w * rs * nf.w * sigm(gf.w)))};
            *((AS1 v2f*)(out + (int64_t)(o.cu0 + w) * p.stride_out + i_h * K) + lane) = u;
            if (o.keep) ((AS1 v4f*)(rec(o) + (int64_t)w * p.stride_rec_tok - p.stride_rec_tok))[64 + lane] = ldf(L + M::E + w * 512 + la);
        }
    };
    if constexpr (MT > 1) prio<3>();
    // Once per group: weights, taps, norm row
    int n = blockIdx.x / HV, k = 0; const Tab t0 = table(n); const int later = gather(); const float alog = *(const AS4 float*)(a_log + i_h), dtb = dt_bias[i_h * K + w * 16 + lr];
    order(); code_prefetch<code_lines6<MT>()>(); ask_fb();
    if (w >= 4 && w < 7) { const int c = w - 4; tdm2d<0, 0>(RFL(L + M::TP + c * 2048), (uint64_t)(conv_w + (int64_t)c * p.stride_cw_group + i_h * K), 512, 4, (uint32_t)p.stride_cw_width * 4); }
    if (w == 7) tdm2d<0, 0>(RFL(L + M::NW), (uint64_t)norm_w, 256, 1, 256);
    order();
    constexpr uint32_t T0S = task_t0s(MT), MS = task_ms(MT); constexpr int MW = (MT + 1) / 2, MR = MW + 3;
    const v4f one = {1.0f, 1.0f, 1.0f, 1.0f};
    Req r = decode(t0), old = r; uint32_t be_raw = 0; bool fresh = true, weights = true, first = true;
    for (;;) {
        again();
        if (!r.ok) {                                                                                                                   // as today: zeros in the output, nothing else
            if (threadIdx.x < K) for (int t = 0; t < r.n_tok; ++t) out[(int64_t)(r.cu0 + t) * p.stride_out + i_h * K + threadIdx.x] = 0;
            n += NS; ++k; if (n >= n_req) break; r = decode(table(n)); fresh = true; continue;
        }
        if (fresh) {                                                                                                                   // first head of a run: nothing is on the way yet
            if (MX && !weights) ask_fb(); ask_rows(r); ask_rec(r); be_raw = beta(r); if (LATE & 1) ll_wait_tensor(0); if (STAG > 0 && first) { if (blockIdx.x >= 256) __builtin_amdgcn_s_sleep(STAG); if (blockIdx.x >= 512) __builtin_amdgcn_s_sleep(STAG); } }                    // small inputs first: behind the state loads of all groups they take 4,000 clk instead of 1,200
        // The state of this head: 16 rows per wave, S[q][b]: lane 8 g + c has row 4 g + q, columns lo[b] / 4 + 0 .. 3. Asked for before anything else of this head, behind the stores of the head in front
        if (!fresh && (LATE & 2)) emit(old);
        order(); v4f S[4][4]; { const Off o = columns(); AS1 char* const s = sp(r); UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] = *(const AS1 v4f*)(s + (uint32_t)(g * 2048 + o.v[b]) + q * 512); } order();
        if (!fresh && !(LATE & 2)) emit(old);
        if (fresh) { if (!(LATE & 1)) ll_wait_tensor(0); if (first && w > 1) st1(L + M::TB + (lane >> 1) * 48 + (2 * w - 4 + (lane & 1)) * 4, __builtin_bit_cast(float, later)); first = false; bar(); }
        const bool more = n + NS < n_req; const int c = 0x22111000u >> 4 * w & 15, tt = T0S >> 4 * w & 15, m = MS >> 4 * w & 15;
        // 5. Convolution, SiLU, norm of queries and keys
        v4s x[MR];
        {
            const uint32_t xr = L + M::X + c * M::XS + tt * 256 + lane * 8; UNROLL for (int j = 0; j < MR; ++j) x[j] = *(const AS3 v4s*)(uintptr_t)(xr + min(j, m + 2) * 256);
            v4f tap[4]; UNROLL for (int i = 0; i < 4; ++i) tap[i] = ldf(L + M::TP + c * 2048 + i * 512 + la);
            UNROLL for (int j = 0; j < MW; ++j) if (j < m) {
                v4f y = {0.0f, 0.0f, 0.0f, 0.0f}; UNROLL for (int i = 0; i < 4; ++i) y = mix4(x[j + i], tap[i], y);
                y *= (v4f){sigm(y.x), sigm(y.y), sigm(y.z), sigm(y.w)};
                if (c < 2) { const float ss = sum32(y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w); y *= __builtin_amdgcn_rsqf(ss + 1e-6f) * (c ? 1.0f : 0.08838834764831845f); }
                st4(L + (c == 0 ? M::Q : c == 1 ? M::KK : M::V) + (tt + j) * 512 + la, y);
            }
        }
        // 6. Decays of 16 columns. The weights of this wave are there, the records of wave 0 may be still on the way (asked behind the weights)
        if (MT > 1 && w == 0 && r.seed > 0 && !fresh) ll_wait_tensor(1); else ll_wait_tensor(0);
        const float be = sigm(bf(be_raw));
        {
            constexpr int MH = (MT + 1) / 2;
            const uint32_t pa = L + M::FA + min((lr & 7) + (lr >> 3) * MH, r.n_tok - 1) * M::WP + half * 16, pb = L + M::WFB + (w * 16 + lr) * M::WP + half * 16; GateSum gs;
            order(); UNROLL for (int j = 0; j < 4; ++j) { v8f& u = gs.at(j); u = wmma(ldu(pa + j * 64), ldu(pa + j * 64 + 32), ldu(pb + j * 64), ldu(pb + j * 64 + 32), u); if (j == 1) order(); }
            const v8f u = gs.total(); const float na = -ex2(alog * LOG2E) * LOG2E, lb = p.lower_bound * LOG2E;
            UNROLL for (int t = 0; t < MH; ++t) if (t + MH < MT || !half) st1(L + M::A + (t + half * MH) * 512 + (w * 16 + lr) * 4, ex2(lb * __builtin_amdgcn_rcpf(1.0f + ex2(na * (rbf(u[t]) + dtb)))));
        }
        bsig();                                                                                                                        // barrier 1: the input rows are free again, and all waves are done with the gate rows of the head in front
        // History of the next step: rows 1 .. n_tok + 2 move to the places 0 .. n_tok + 1. The old rows left the memory before the head began
        { AS1 char* const hq = (AS1 char*)(hp(r) + c * P); const int lim = min(m, r.n_tok - tt);
        if (tt == 0) { ((AS1 v4s*)hq)[lane] = x[1]; ((AS1 v4s*)(hq + hs))[lane] = x[2]; }
        UNROLL for (int j = 0; j < MW; ++j) if (j < lim) ((AS1 v4s*)(hq + (uint32_t)(2 + tt + j) * hs))[lane] = x[3 + j]; }
        bwait();
        ask_gate(r);
        Req rn; rn.ok = 0; uint32_t be_next = 0; if (more) { rn = decode(table_lds(k + 1)); if (rn.ok) { ask_rows(rn); be_next = beta(rn); } }
        order();
        // 7. Wave 0 merges the replay, wave t the products of token t with the tokens before it, and its key and query times the decays 1 .. t
        if (w == 0) {
            ll_wait_tensor(0);                                                                                                         // records
            v4f d = ldf(L + M::A + la);
            UNROLL for (int j = MT - 2; j >= 0; --j) if (j < r.seed) { const v4f ra = ldf(L + M::REC + j * 1536 + la), rk = ldf(L + M::REC + j * 1536 + 512 + la); st4(L + M::KD + j * 512 + la, rk * d); d *= ra; }
            st4(L + M::W + la, d);
        }
        if constexpr (!MX && MT > 1) if (w > 0 && w < MT) {                                                                           // G[t][i] = <k(i) a(i+1..t), k(t)>, H[t][i] = <k(i) a(i+1..t), q(t)>, i <= t
            v4f uq = ldf(L + M::Q + w * 512 + la), uk = ldf(L + M::KK + w * 512 + la); float pr[16], z[4];
            UNROLL for (int i = MT - 1; i > 0; --i) {
                const v4f ki = ldf(L + M::KK + i * 512 + la); v4f ai = ldf(L + M::A + i * 512 + la); if (i > w) ai = one;
                pr[i] = dot4(ki, uk); pr[8 + i] = dot4(ki, uq); uk *= ai; uq *= ai;
            }
            st4(L + M::VB + w * M::VR + la, uk); st4(L + M::VB + (MT + w) * M::VR + la, uq);
            pr[0] = pr[8] = 0.0f; UNROLL for (int i = MT; i < 8; ++i) pr[i] = pr[8 + i] = 0.0f;
            UNROLL for (int a = 0; a < 4; ++a) if ((a & 1) * 4 < MT) { z[a] = addx<2>(addx<1>(pr[4 * a], pr[4 * a + 1]), addx<1>(pr[4 * a + 2], pr[4 * a + 3])); z[a] += xorl<4>(z[a]); z[a] += xorl<8>(z[a]); z[a] += xor16(z[a]); }
            if (lane < 4) UNROLL for (int a = 0; a < 4; ++a) if ((a & 1) * 4 < MT) st1(L + M::GM + w * 64 + a * 16 + lane * 4, z[a]);
        }
        if constexpr (MX) if (w < MT) {
            v4f uq = ldf(L + M::Q + w * 512 + la), uk = ldf(L + M::KK + w * 512 + la); float pr[16];
            UNROLL for (int i = MT - 1; i >= 0; --i) {
                const v4f ki = ldf(L + M::KK + i * 512 + la); pr[i] = dot4(ki, uk); pr[8 + i] = dot4(ki, uq);
                if (i > 0) { v4f ai = ldf(L + M::A + i * 512 + la); if (i > w) ai = one; uk *= ai; uq *= ai; }
                if (i > 1 && ((MT - 1 - i) & 1)) order();                                                                              // two steps in flight, else the loads of all steps take 40 registers
            }
            st4(L + M::VB + w * M::VR + la, uk); st4(L + M::VB + (MT + w) * M::VR + la, uq);
            UNROLL for (int i = MT; i < 8; ++i) pr[i] = pr[8 + i] = 0.0f;
            const float nb[2] = {-be, -xorl<4>(be)}; float z[4];
            UNROLL for (int a = 0; a < 4; ++a) if ((a & 1) * 4 < MT) { z[a] = addx<2>(addx<1>(pr[4 * a], pr[4 * a + 1]), addx<1>(pr[4 * a + 2], pr[4 * a + 3])); z[a] += xorl<4>(z[a]); z[a] += xorl<8>(z[a]); z[a] += xor16(z[a]);
                z[a] = (a & 1) * 4 + lane < w + (a >> 1) ? z[a] * nb[a & 1] : 0.0f; }
            if (lane < 4) UNROLL for (int a = 0; a < 4; ++a) if ((a & 1) * 4 < MT) st1(L + M::GM + ((a >> 1) * MT + w) * 32 + (a & 1) * 16 + lane * 4, z[a]);
        }
        bsig(); bwait(); order();                                                                                                      // barrier 2
        // Decays and keys of the record. Not before all waves have passed the barrier: wave 0 may still load the old ones from the same place
        if (r.keep) { AS1 v4f* const rw = (AS1 v4f*)(rec(r) + (int64_t)w * p.stride_rec_tok - p.stride_rec_tok); const v4f ra = ldf(L + M::A + w * 512 + la), rk = ldf(L + M::KK + w * 512 + la); rw[lane] = ra; rw[32 + lane] = rk; }
        order(); again(); const Off lo_ = columns(); const uint32_t (&lo)[4] = lo_.v; order();                             // the state is there
        if constexpr (MT > 1) { if (more) prio<1>(); else prio<0>(); }
        // 8. Decay and replay
        {
            const uint32_t rows4 = (w * 16 + g * 4) * 4; const Vec4 d = ldv4(L + M::W, lo); Vec4 kd; v4f er; if constexpr (MT > 1) { kd = ldv4(L + M::KD, lo); er = ldf(L + M::REC + 1024 + rows4); }
            UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] *= d.v[b];
            UNROLL for (int j = 0; j < MT - 1; ++j) {
                if (j >= r.seed) break;
                Vec4 nk = kd; v4f ne = er; if (j + 2 < MT) { nk = ldv4(L + M::KD + (j + 1) * 512, lo); ne = ldf(L + M::REC + (j + 1) * 1536 + 1024 + rows4); }
                const float e[4] = {er.x, er.y, er.z, er.w}; rank1(S, e, kd); kd = nk; er = ne;
            }
        }
        const bool early = !MX && MT > 1 && (0x55 >> w & 1);                                                                // one wave per SIMD stores its state rows as soon as they are final, the others behind the barrier: not all stores at once
        // 9. All tokens at once, as above
        if constexpr (MX) {
            const int c = lr, tl = lane & 7; const uint32_t sr = L + M::SC + (w * 16 + g * 4) * M::SR, ar = L + M::SC + (w * 16 + lr) * M::SR + half * 16, br = L + M::VB + (c < 8 ? c : MT + c - 8) * M::VR + half * 16;
            const uint32_t ow = (w * 16 + half * 8) * 4; v8f P[2]; UNROLL for (int i = 0; i < 2; ++i) P[i] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
            constexpr int CH = 2; v4f a[CH], b[CH];                                                                                        // pieces of 8 CH columns, the next one is loaded before the products of this one
            UNROLL for (int u = 0; u < 2; ++u) {
                UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int e = 0; e < 2; ++e) st4(sr + q * M::SR + ((lr ^ (e << 3)) * 16), S[q][2 * u + e]);
                UNROLL for (int k = 0; k < 8 / CH; ++k) {
                    v4f na[CH], nv[CH]; UNROLL for (int m = 0; m < CH; ++m) { na[m] = ldf(ar + (k * CH + m) * 32); nv[m] = ldf(br + u * 256 + (k * CH + m) * 32); }
                    order();
                    if (u + k > 0) UNROLL for (int m = 0; m < CH; ++m) { P[0] = wmf(a[m].xy, b[m].xy, P[0]); P[1] = wmf(a[m].zw, b[m].zw, P[1]); }
                    UNROLL for (int m = 0; m < CH; ++m) { a[m] = na[m]; b[m] = nv[m]; }
                }
            }
            UNROLL for (int m = 0; m < CH; ++m) { P[0] = wmf(a[m].xy, b[m].xy, P[0]); P[1] = wmf(a[m].zw, b[m].zw, P[1]); }
            const v4f v0 = ldf(L + M::V + min(tl, MT - 1) * 512 + ow), v1 = ldf(L + M::V + min(tl, MT - 1) * 512 + ow + 16); const uint32_t gr = L + M::GM + (c < 8 ? c : MT + c - 8) * 32;
            v4f f0 = ldf(gr), f1; if constexpr (MT > 4) f1 = ldf(gr + 16); float y[8], cf[8]; UNROLL for (int i = 0; i < 4; ++i) { cf[i] = f0[i]; if constexpr (MT > 4) cf[4 + i] = f1[i]; }
            UNROLL for (int i = 0; i < 8; ++i) y[i] = (c < 8 ? (i < 4 ? v0[i & 3] : v1[i & 3]) : 0.0f) - (P[0][i] + P[1][i]);              // queries with the other sign, so that both parts have the same update
            solve<0, MT>(y, cf, r.n_tok);
            const float fb = c < 8 ? be : -1.0f; UNROLL for (int i = 0; i < 8; ++i) y[i] *= fb;
            if (tl < MT) { const uint32_t eo = L + (c < 8 ? M::E : M::O) + tl * 512 + ow; st4(eo, (v4f){y[0], y[1], y[2], y[3]}); st4(eo + 16, (v4f){y[4], y[5], y[6], y[7]}); }
            const Vec4 k = ldv4(L + M::KK, lo); float eq[4]; UNROLL for (int q = 0; q < 4; ++q) { const float e0 = dpp<0x150>(y[q]), e1 = dpp<0x150>(y[4 + q]); eq[q] = g & 1 ? e1 : e0; }
            rank1(S, eq, k);                                                                                                               // the state behind token 0
        }
        else {                                                                                                                         // token 0, then the later ones with the state behind it. Lanes c and c + 4 of a group have the same row, one of them writes
            const uint32_t row1 = (w * 16 + g * 4 + (lane & 3)) * 4; const bool one_of = !(lane & 4);
            { const Vec4 k = ldv4(L + M::KK, lo); const float e = (ld1(L + M::V + row1) - dots(S, k)) * dpp<0x150>(be); const float e4[4] = {dpp<0x00>(e), dpp<0x55>(e), dpp<0xAA>(e), dpp<0xFF>(e)}; rank1(S, e4, k); }
            const float o0 = rbf(dots(S, ldv4(L + M::Q, lo))); if (one_of) st1(L + M::O + row1, o0);
            if (early) { order(); { AS1 char* const s = sp(r); UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) *(AS1 v4f*)(s + (uint32_t)(g * 2048 + lo[b]) + q * 512) = S[q][b]; } order(); }
            if constexpr (MT > 1) {
                float Pk[MT], Pq[MT], vt[MT], gh[MT], er[MT], o[MT];
                UNROLL for (int t = 1; t < MT; ++t) { Pk[t] = dots(S, ldv4(L + M::VB + t * M::VR, lo)); Pq[t] = dots(S, ldv4(L + M::VB + (MT + t) * M::VR, lo)); if (t & 1) order(); }
                UNROLL for (int t = 1; t < MT; ++t) { vt[t] = ld1(L + M::V + t * 512 + row1); gh[t] = ld1(L + M::GM + t * 64 + lr * 4); }
                solved<1, MT>(Pk, Pq, vt, gh, be, er, o); if (one_of) UNROLL for (int t = 1; t < MT; ++t) { st1(L + M::E + t * 512 + row1, er[t]); st1(L + M::O + t * 512 + row1, o[t]); }
            }
        }
        ll_wait_tensor(0); if constexpr (MT > 1) prio<3>(); bsig();                                                            // barrier 3: the rows of the next head and the gate rows of this one are there
        if (!early) { AS1 char* const s = sp(r); UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) *(AS1 v4f*)(s + (uint32_t)(g * 2048 + lo[b]) + q * 512) = S[q][b]; }
        order();
        if (MX && rn.ok) ask_fb();                                                                                                     // the state rows were in their place
        bwait(); if (rn.ok) ask_rec(rn);                                                                                               // all waves have used the errors of the old records
        if (!rn.ok) emit(r);
        if (!more) break;
        n += NS; ++k; old = r; r = rn; if (rn.ok) be_raw = be_next; fresh = !rn.ok; weights = rn.ok;
    }
    ll_wait_tensor(0); asm volatile("s_wait_loadcnt 0" :: "v"(dtb) : "memory");                                                      // a group without any valid head leaves with open loads otherwise
}
template <int MT> constexpr int code_lines7() { constexpr int nC[8] = {50, 98, 119, 133, 153, 110, 40, 40}; return nC[MT - 1]; }
// More heads than places, few columns: as kda6, but the state comes through LDS. A tensor load takes nothing from vector registers, so the wave works on while the data is on the way. Behind 16 vector loads it stands still until the
// last address has left the registers (up to 700 clk behind the stores of other waves), and its next LDS loads wait too. Room for the state: the decays of all heads of a group are made once, before barrier 1 of its first head, then the place of the weights is free.
// The state of the next head is asked for as soon as a wave has its rows of this head in registers
template <int MT> struct Map7 {
    static constexpr int RH = 4;                                                                                              // most heads of a group: tables and decays of all of them are in LDS
    // Two uses of one place: the weights (until barrier 0b) lie in the state rows of waves 3 to 7, the inputs of the decays (FA, until barrier 0b) in E .. GM, W and KD in the records, queries times decays in Q, the outputs O of head k in its decays (free behind barrier 2)
    static constexpr uint32_t WP = 272, ST = 0, WFB = 65536 - 128 * WP, X = 65536, XS = (MT + 3) * 256, TP = X + 3 * XS, Q = TP + 6144, KK = Q + MT * 512, V = KK + MT * 512, REC = V + MT * 512, W = REC, KD = REC + 512, E1 = REC + (MT > 1 ? (MT - 1) * 1536 : 512), E = E1 - 512,      // E: rows 1 .. MT - 1
                              G2 = E1 + (MT - 1) * 512, VB = G2 + MT * 256, GM = VB + (MT - 1) * 512, NW = GM + MT * 64, BE = NW + 256, TB = BE + RH * 32, A = TB + RH * 48, END0 = A + RH * MT * 512, FA = MT > 3 ? E1 : END0, END = MT > 3 ? END0 : END0 + RH * MT * WP;
    static_assert(MT > 1 && MT <= 5 && RH % 2 == 0 && END <= 327680 / (PLACES / 256) && WFB >= 3 * 8192 && (MT <= 3 || FA + RH * MT * WP <= NW));
};
template <int MT, int HV> DI void kda7_body(char* lds, const uint16_t* __restrict__ proj, const uint16_t* __restrict__ w_fb, const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ conv_w,
    uint16_t* conv_state, float* state, const int32_t* __restrict__ state_idx, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ num_acc, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out,
    float* records, const int32_t* __restrict__ record_rows, uint32_t counts, uint32_t shape, int n_req) {
    using M = Map7<MT>; constexpr int K = 128, P = HV * K, NS = PLACES / HV, RH = M::RH; static_assert(PLACES % HV == 0);
    const KdaCoreParams p = params<HV, MT>(counts, shape);
    int w = RFL(threadIdx.x >> 5), i_h = blockIdx.x % HV;
    uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds, la; int lane = threadIdx.x & 31, lr, half, g; auto again = [&]() { asm volatile("" : "+v"(lane), "+s"(L), "+s"(w), "+s"(i_h)); lr = lane & 15; half = lane >> 4; g = lane >> 3; la = lane * 16; }; again();
    const uint32_t ts = (uint32_t)p.stride_proj * 2, hs = (uint32_t)p.stride_cs_pos * 2;
    auto table = [&](int n) { const AS4 int32_t* const cup = (const AS4 int32_t*)(cu_seqlens + n); return Tab{cup[0], cup[1], *(const AS4 int32_t*)(num_acc + n), *(const AS4 int32_t*)(record_rows + n), *(const AS1 int32_t*)(state_idx + (int64_t)n * p.stride_idx_seq + min(lane, MT - 1))}; };
    auto tokens = [&](int a, int b) { return min(min(b - a, MT), p.num_tokens - a) & -(int)(a >= 0 & a < p.num_tokens); };              // rows of a request, 0 or less: none
    auto decode = [&](const Tab& t) {
        Req r; r.cu0 = t.cu0; r.n_tok = tokens(t.cu0, t.cu1); r.seed = max(t.acc, 1) - 1;
        const int vs = (t.slot > 0 && t.slot < p.num_state_slots) ? t.slot : 0, slot_seed = __builtin_amdgcn_readlane(vs, r.seed & 7) & -(int)(r.seed < MT);
        r.slot0 = __builtin_amdgcn_readlane(vs, 0); r.ok = r.slot0 > 0 && slot_seed > 0 && r.n_tok > 0; r.keep = w > 0 && w < r.n_tok && __builtin_amdgcn_readlane(vs, w) > 0 && w <= p.rec_toks;
        r.rec = min(max(t.rec, 0), p.num_record_rows - 1); return r;
    };
    // Tables of all heads of this group: 48 B each in LDS [cu0, cu1, accepted, record row | 8 slots], loaded by waves 2 to 7 at the start
    auto request = [&](int k) { const int m = blockIdx.x / HV + k * NS; return m < n_req ? m : (int)(blockIdx.x / HV); };                    // request of head k of this group, behind the last one: that of head 0
    auto gather = [&]() { const int e = lane & 1, q = w < 2 ? 0 : w - 2, m = request(min(lane >> 1, RH - 1));
        const AS1 int32_t* a = (const AS1 int32_t*)cu_seqlens + m + e; if (q == 1) a = (const AS1 int32_t*)(e ? record_rows : num_acc) + m; if (q > 1) a = (const AS1 int32_t*)state_idx + (int64_t)m * p.stride_idx_seq + min(2 * q - 4 + e, MT - 1); return *a; };
    auto table_lds = [&](int k) { const uint32_t a = L + M::TB + k * 48; const v4u f = ldu(a); return Tab{RFL((int)f.x), RFL((int)f.y), RFL((int)f.z), RFL((int)f.w), *(const AS3 int32_t*)(uintptr_t)(a + 16 + min(lane, MT - 1) * 4)}; };
    auto tok = [&](const Req& r) { return proj + (int64_t)r.cu0 * p.stride_proj; };
    auto hp = [&](const Req& r) { return conv_state + (int64_t)r.slot0 * p.stride_cs_slot + i_h * K; };
    auto rec = [&](const Req& r) { return records + (int64_t)r.rec * p.stride_rec_row + (int64_t)i_h * p.stride_rec_head; };
    auto sp = [&](const Req& r) { return (AS1 char*)(state + (int64_t)r.slot0 * p.stride_state_slot + (int64_t)(i_h * K + w * 16) * K); };
    // Tensor loads of a wave end in the order of their start, the waits count on it. Rows of the convolution of a later head [3 history rows | tokens] by waves 1 to 3, gate rows by wave 4, records by wave 0, state: every wave its 16 rows
    auto ask_rows = [&](const Req& r) { if (w >= 1 && w < 4) { const int c = w - 1; tdm2d<0, 0>(RFL(L + M::X + c * M::XS), (uint64_t)(hp(r) + (int64_t)r.seed * p.stride_cs_pos + c * P), 256, 3, hs); tdm2d<0, 0>(RFL(L + M::X + c * M::XS + 768), (uint64_t)(tok(r) + c * P + i_h * K), 256, r.n_tok, ts); } };
    auto ask_rec = [&](const Req& r) { if (MT > 1 && w == 0 && r.seed > 0) tdm2d<0, 0>(RFL(L + M::REC), (uint64_t)rec(r), 1536, r.seed, (uint32_t)p.stride_rec_tok * 4); };
    auto ask_gate = [&](const Req& r) { if (w == 4) tdm2d<0, 0>(RFL(L + M::G2), (uint64_t)(tok(r) + 3 * P + i_h * K), 256, r.n_tok, ts); };
    auto ask_state = [&](const Req& r) { tdm2d<0, 0>(RFL(L + M::ST + w * 8192), (uint64_t)sp(r), 512, 16, 512); };
    struct Off { uint32_t v[4]; }; auto columns = [&]() { Off o; UNROLL for (int b = 0; b < 4; ++b) o.v[b] = (lane ^ (b << 3)) * 16; return o; };       // place of S[q][b] within a row: the four rows of a load are in four different quarters
    // 10. Wave t: norm, gate and output of token t, errors to the record. E and the gate rows stay as they are until barrier 1 of the next head, the outputs until the end
    auto emit = [&](const Req& o, int ko) {
        if (w < o.n_tok) {
            const v4f ov = ldf(L + M::A + ko * MT * 512 + w * 512 + la), nf = bf4(lds4(L + M::NW + lane * 8)), gf = bf4(lds4(L + M::G2 + w * 256 + lane * 8));
            const float rs = __builtin_amdgcn_rsqf(sum32(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w) * (1.0f / K) + p.norm_eps);
            const v2f u = {__builtin_bit_cast(float, pkbf(ov.x * rs * nf.x * sigm(gf.x), ov.y * rs * nf.y * sigm(gf.y))), __builtin_bit_cast(float, pkbf(ov.z * rs * nf.z * sigm(gf.z), ov.w * rs * nf.w * sigm(gf.w)))};
            *((AS1 v2f*)(out + (int64_t)(o.cu0 + w) * p.stride_out + i_h * K) + lane) = u;
            if (o.keep) ((AS1 v4f*)(rec(o) + (int64_t)w * p.stride_rec_tok - p.stride_rec_tok))[64 + lane] = ldf(L + M::E + w * 512 + la);
        }
    };
    // Once per group: tables, weights, taps, norm row, decays of all heads
    prio<3>();
    int n = blockIdx.x / HV, k = 0; const Tab t0 = table(n); const int later = gather(); const float alog = *(const AS4 float*)(a_log + i_h), dtb = dt_bias[i_h * K + w * 16 + lr];
    const int hq = w >= 4 && w - 4 < RH ? w - 4 : 0; const AS4 int32_t* const cq = (const AS4 int32_t*)(cu_seqlens + request(hq)); const int qa = cq[0], qb = cq[1];                 // waves 4 .. 7: inputs of the decays of head w - 4
    int ba, bb; if (w == 3) { const AS1 int32_t* const q = (const AS1 int32_t*)(cu_seqlens + request(min(lane >> 3, RH - 1))); ba = q[0]; bb = q[1]; }                                         // wave 3: beta of all heads, lane 8 k + t
    order(); code_prefetch<code_lines7<MT>()>(); tdm2d<5, 0>(RFL(L + M::WFB + w * 16 * M::WP), (uint64_t)(w_fb + (i_h * K + w * 16) * K), 256, 16, 256);
    if (w >= 4 && w < 7) { const int c = w - 4; tdm2d<0, 0>(RFL(L + M::TP + c * 2048), (uint64_t)(conv_w + (int64_t)c * p.stride_cw_group + i_h * K), 512, 4, (uint32_t)p.stride_cw_width * 4); }
    if (w == 7) tdm2d<0, 0>(RFL(L + M::NW), (uint64_t)norm_w, 256, 1, 256);
    order();
    if (w >= 4 && w - 4 < RH) { const int t = tokens(qa, qb); if (t > 0) tdm2d<5, 0>(RFL(L + M::FA + hq * MT * M::WP), (uint64_t)(proj + (int64_t)qa * p.stride_proj + 4 * P), 256, t, ts); }
    Req r = decode(t0), old = r; bool fresh = false;
    if (r.ok) { ask_rows(r); ask_rec(r); }
    if (w == 3) {
        const int t = tokens(ba, bb), row = t > 0 ? ba + min(lane & 7, t - 1) : 0; const uint32_t raw = ((const AS1 uint16_t*)proj)[(int64_t)row * p.stride_proj + 4 * P + K + i_h];
        if (lane < 8 * RH) st1(L + M::BE + lane * 4, __builtin_bit_cast(float, raw));
    }
    if (w > 1 && lane < 2 * RH) st1(L + M::TB + (lane >> 1) * 48 + (2 * w - 4 + (lane & 1)) * 4, __builtin_bit_cast(float, later));
    ll_wait_tensor(0);                                                                                                                 // small inputs first, as above
    if (r.ok && w < 3) ask_state(r);
    bar(); order();                                                                                                                    // barrier 0a: the small inputs are there
    {
        // 6. Decays of 16 columns for all heads of the group: rows 0 .. 7 of a product are tokens of head 2 q, rows 8 .. 15 of head 2 q + 1. Rows behind the last token are not used by anyone
        const uint32_t pb = L + M::WFB + (w * 16 + lr) * M::WP + half * 16; const float na = -ex2(alog * LOG2E) * LOG2E, lb = p.lower_bound * LOG2E;
        UNROLL for (int q = 0; q < RH / 2; ++q) {
            if (q > 0 && (int)(blockIdx.x / HV) + 2 * q * NS >= n_req) break;
            const uint32_t pa = L + M::FA + (min(lr & 7, MT - 1) + (2 * q + (lr >> 3)) * MT) * M::WP + half * 16; GateSum gs;
            UNROLL for (int j = 0; j < 4; ++j) { v8f& u = gs.at(j); u = wmma(ldu(pa + j * 64), ldu(pa + j * 64 + 32), ldu(pb + j * 64), ldu(pb + j * 64 + 32), u); }
            const v8f u = gs.total();
            UNROLL for (int t = 0; t < MT; ++t) st1(L + M::A + ((2 * q + half) * MT + t) * 512 + (w * 16 + lr) * 4, ex2(lb * __builtin_amdgcn_rcpf(1.0f + ex2(na * (rbf(u[t]) + dtb)))));
        }
    }
    bar(); order();                                                                                                                    // barrier 0b: the decays are done, the place of the weights is free
    if (r.ok && w >= 3) ask_state(r);
    constexpr uint32_t T0S = task_t0s(MT), MS = task_ms(MT); constexpr int MW = (MT + 1) / 2, MR = MW + 3; const v4f one = {1.0f, 1.0f, 1.0f, 1.0f};
    const int c = 0x22111000u >> 4 * w & 15, tt = T0S >> 4 * w & 15, m = MS >> 4 * w & 15; bool later_head = false;
    for (;;) {
        again();
        if (!r.ok) {                                                                                                                   // as today: zeros in the output, nothing else
            if (threadIdx.x < K) for (int t = 0; t < r.n_tok; ++t) out[(int64_t)(r.cu0 + t) * p.stride_out + i_h * K + threadIdx.x] = 0;
            n += NS; ++k; if (n >= n_req) break; r = decode(table(n)); fresh = true; later_head = false; continue;
        }
        if (fresh) { ask_rows(r); ask_rec(r); ll_wait_tensor(0); ask_state(r); bar(); }                                                // behind a head without a valid request nothing is on the way yet
        v4s x[MR]; const uint32_t xr = L + M::X + c * M::XS + tt * 256 + lane * 8; UNROLL for (int j = 0; j < MR; ++j) x[j] = *(const AS3 v4s*)(uintptr_t)(xr + min(j, m + 2) * 256);
        v4f tap[4]; UNROLL for (int i = 0; i < 4; ++i) tap[i] = ldf(L + M::TP + c * 2048 + i * 512 + la);
        order(); if (later_head) emit(old, k - 1);
        // 5. Convolution, SiLU, norm of queries and keys
        UNROLL for (int j = 0; j < MW; ++j) if (j < m) {
            v4f y = {0.0f, 0.0f, 0.0f, 0.0f}; UNROLL for (int i = 0; i < 4; ++i) y = mix4(x[j + i], tap[i], y);
            y *= (v4f){sigm(y.x), sigm(y.y), sigm(y.z), sigm(y.w)};
            if (c < 2) { const float ss = sum32(y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w); y *= __builtin_amdgcn_rsqf(ss + 1e-6f) * (c ? 1.0f : 0.08838834764831845f); }
            st4(L + (c == 0 ? M::Q : c == 1 ? M::KK : M::V) + (tt + j) * 512 + la, y);
        }
        if (w == 0 && later_head) ll_wait_tensor(0);                                                                                   // the old records, asked for behind the state. They must be in LDS before barrier 1, because the other waves store the new ones to the same place behind it
        bsig();                                                                                                                        // barrier 1
        // History of the next step: rows 1 .. n_tok + 2 move to the places 0 .. n_tok + 1. The old rows left the memory before the head began
        { AS1 char* const q = (AS1 char*)(hp(r) + c * P); const int lim = min(m, r.n_tok - tt);
        if (tt == 0) { ((AS1 v4s*)q)[lane] = x[1]; ((AS1 v4s*)(q + hs))[lane] = x[2]; }
        UNROLL for (int j = 0; j < MW; ++j) if (j < lim) ((AS1 v4s*)(q + (uint32_t)(2 + tt + j) * hs))[lane] = x[3 + j]; }
        bwait();
        ask_gate(r); const bool more = n + NS < n_req; Req rn; rn.ok = 0; if (more) { rn = decode(table_lds(k + 1)); if (rn.ok) ask_rows(rn); }
        order(); const uint32_t da = L + M::A + k * MT * 512;
        // 7. Wave 0 merges the replay (keys of the records in place), wave t the products of token t with the tokens before it, and its key and query times the decays 1 .. t
        if (w == 0) {
            v4f d = ldf(da + la);
            UNROLL for (int j = MT - 2; j >= 0; --j) if (j < r.seed) { const v4f ra = ldf(L + M::REC + j * 1536 + la), rk = ldf(L + M::REC + j * 1536 + 512 + la); st4(L + M::KD + j * 1536 + la, rk * d); d *= ra; }
            st4(L + M::W + la, d);
        }
        if constexpr (MT > 1) if (w > 0 && w < MT) {                                                                                   // G[t][i] = <k(i) a(i+1..t), k(t)>, H[t][i] = <k(i) a(i+1..t), q(t)>, i <= t
            v4f uq = ldf(L + M::Q + w * 512 + la), uk = ldf(L + M::KK + w * 512 + la); const v4f rk = uk, ra = ldf(da + w * 512 + la); float pr[16], z[4];
            UNROLL for (int i = MT - 1; i > 0; --i) {
                const v4f ki = ldf(L + M::KK + i * 512 + la); v4f ai = ldf(da + i * 512 + la); if (i > w) ai = one;
                pr[i] = dot4(ki, uk); pr[8 + i] = dot4(ki, uq); uk *= ai; uq *= ai;
            }
            st4(L + M::VB + (w - 1) * 512 + la, uk); st4(L + M::Q + w * 512 + la, uq);                                                 // only this wave reads row w of the queries, the products go into its place
            pr[0] = pr[8] = 0.0f; UNROLL for (int i = MT; i < 8; ++i) pr[i] = pr[8 + i] = 0.0f;
            UNROLL for (int a = 0; a < 4; ++a) if ((a & 1) * 4 < MT) { z[a] = addx<2>(addx<1>(pr[4 * a], pr[4 * a + 1]), addx<1>(pr[4 * a + 2], pr[4 * a + 3])); z[a] += xorl<4>(z[a]); z[a] += xorl<8>(z[a]); z[a] += xor16(z[a]); }
            if (lane < 4) UNROLL for (int a = 0; a < 4; ++a) if ((a & 1) * 4 < MT) st1(L + M::GM + w * 64 + a * 16 + lane * 4, z[a]);
            if (r.keep) { AS1 v4f* const rw = (AS1 v4f*)(rec(r) + (int64_t)w * p.stride_rec_tok - p.stride_rec_tok); rw[lane] = ra; rw[32 + lane] = rk; }      // decays and key of the record: read before barrier 2, behind it the outputs take the place of the decays
        }
        bsig();                                                                                                                        // barrier 2
        if (w >= 1 && w < 4 && rn.ok) ll_wait_tensor(2); else if (w == 4) ll_wait_tensor(1); else ll_wait_tensor(0);                   // the state is there. Behind it only the rows of the next head (waves 1 to 3) and the gate rows (wave 4) may be open
        bwait(); order(); again(); const Off lo_ = columns(); const uint32_t (&lo)[4] = lo_.v; v4f S[4][4];
        { const uint32_t st = L + M::ST + w * 8192 + g * 2048; UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] = ldf(st + q * 512 + lo[b]); }
        if (more) prio<1>(); else prio<0>();
        // 8. Decay and replay
        {
            const uint32_t rows4 = (w * 16 + g * 4) * 4; const Vec4 d = ldv4(L + M::W, lo); Vec4 kd; v4f er; if constexpr (MT > 1) { kd = ldv4(L + M::KD, lo); er = ldf(L + M::REC + 1024 + rows4); }
            UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) S[q][b] *= d.v[b];
            if (rn.ok) { asm volatile("s_wait_dscnt 0" ::: "memory"); order(); ask_state(rn); order(); }                              // all rows of this wave are in registers, the next ones may come
            UNROLL for (int j = 0; j < MT - 1; ++j) {
                if (j >= r.seed) break;
                Vec4 nk = kd; v4f ne = er; if (j + 2 < MT) { nk = ldv4(L + M::KD + (j + 1) * 1536, lo); ne = ldf(L + M::REC + (j + 1) * 1536 + 1024 + rows4); }
                const float e[4] = {er.x, er.y, er.z, er.w}; rank1(S, e, kd); kd = nk; er = ne;
            }
        }
        // 9. Token 0, then the later ones with the state behind it. Lanes c and c + 4 of a group have the same row, one of them writes
        const uint32_t row1 = (w * 16 + g * 4 + (lane & 3)) * 4; const bool one_of = !(lane & 4), early = n_req <= NS && (0x55 >> w & 1);
        auto save = [&]() { AS1 char* const s = sp(r); UNROLL for (int q = 0; q < 4; ++q) UNROLL for (int b = 0; b < 4; ++b) *(AS1 v4f*)(s + (uint32_t)(g * 2048 + lo[b]) + q * 512) = S[q][b]; };
        const float be = sigm(bf((uint16_t)*(const AS3 uint32_t*)(uintptr_t)(L + M::BE + k * 32 + (lane & 7) * 4)));
        { const Vec4 k0 = ldv4(L + M::KK, lo); const float e = (ld1(L + M::V + row1) - dots(S, k0)) * dpp<0x150>(be); const float e4[4] = {dpp<0x00>(e), dpp<0x55>(e), dpp<0xAA>(e), dpp<0xFF>(e)}; rank1(S, e4, k0); }
        const float o0 = rbf(dots(S, ldv4(L + M::Q, lo))); if (one_of) st1(da + row1, o0);
        if (early) { order(); save(); order(); }                                                                                       // one head per group: the state is final behind token 0, one wave of every SIMD stores it now. With more heads that store holds up the load of the next state
        if constexpr (MT > 1) {
            float Pk[MT], Pq[MT], vt[MT], gh[MT], er[MT], o[MT];
            UNROLL for (int t = 1; t < MT; ++t) { Pk[t] = dots(S, ldv4(L + M::VB + (t - 1) * 512, lo)); Pq[t] = dots(S, ldv4(L + M::Q + t * 512, lo)); if (t & 1) order(); }
            UNROLL for (int t = 1; t < MT; ++t) { vt[t] = ld1(L + M::V + t * 512 + row1); gh[t] = ld1(L + M::GM + t * 64 + lr * 4); }
            solved<1, MT>(Pk, Pq, vt, gh, be, er, o); if (one_of) UNROLL for (int t = 1; t < MT; ++t) { st1(L + M::E + t * 512 + row1, er[t]); st1(da + t * 512 + row1, o[t]); }
        }
        if (rn.ok) ll_wait_tensor(1); else ll_wait_tensor(0);                                                                          // all but the next state
        prio<3>(); bsig();                                                            // barrier 3: the rows of the next head and the gate rows of this one are there
        if (!early) save();
        order(); bwait(); if (rn.ok) ask_rec(rn);                                                                                      // all waves have used the errors of the old records
        if (!rn.ok) emit(r, k);
        if (!more) break;
        n += NS; ++k; old = r; r = rn; fresh = !rn.ok; later_head = rn.ok;
    }
    ll_wait_tensor(0);
}
#define KDA_PAR const uint16_t* __restrict__ proj, const uint16_t* __restrict__ w_fb, const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ conv_w, uint16_t* conv_state, float* state, \
    const int32_t* __restrict__ state_idx, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ num_acc, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ out, float* records, const int32_t* __restrict__ record_rows, Args... args
#define KDA_FWD proj, w_fb, a_log, dt_bias, conv_w, conv_state, state, state_idx, cu_seqlens, num_acc, norm_w, out, records, record_rows, args...
template <int MT, int HV, typename... Args> __global__ void __launch_bounds__(256, 1) CLUA kda4_kernel(KDA_PAR) {
    if constexpr (MT >= MXA) { __shared__ __align__(256) char lds[Map4<MT>::END]; kda4_body<MT, HV, false>(lds, KDA_FWD); } else { __shared__ __align__(256) char lds[few::Map4<MT>::END]; few::kda4_body<MT, HV, false>(lds, KDA_FWD); }
}
template <int MT, int HV, typename... Args> __global__ void __launch_bounds__(256, 1) CLUA kda5_kernel(KDA_PAR) {
    if constexpr (MT >= MXA) { __shared__ __align__(256) char lds[((Map4<MT>::END + 255) & ~255u) + 128 * 528]; kda4_body<MT, HV, true>(lds, KDA_FWD); } else { __shared__ __align__(256) char lds[((few::Map4<MT>::END + 255) & ~255u) + 128 * 528]; few::kda4_body<MT, HV, true>(lds, KDA_FWD); }
}

#define KDA_PAR0 const uint16_t* __restrict__ proj, const uint16_t* __restrict__ w_fb, const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ conv_w, uint16_t* conv_state, float* state, \
    const int32_t* __restrict__ state_idx, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ num_acc, uint16_t* __restrict__ out, float* records, const int32_t* __restrict__ record_rows
#ifndef CLU
#define CLU __cluster_dims__(4)
#endif
template <int MT, int HV> __global__ void __launch_bounds__(256, 1) CLU __attribute__((amdgpu_num_vgpr(160))) kda6_kernel(KDA_PAR0, uint32_t counts, uint32_t shape, int n_req, const uint16_t* __restrict__ norm_w) { __shared__ __align__(256) char lds[Map6<MT>::END]; kda6_body<MT, HV>(lds, proj, w_fb, a_log, dt_bias, conv_w, conv_state, state, state_idx, cu_seqlens, num_acc, norm_w, out, records, record_rows, counts, shape, n_req); }
template <int MT, int HV> __global__ void __launch_bounds__(256, 1) CLU __attribute__((amdgpu_num_vgpr(168))) kda7_kernel(KDA_PAR0, uint32_t counts, uint32_t shape, int n_req, const uint16_t* __restrict__ norm_w) { __shared__ __align__(256) char lds[Map7<MT>::END]; kda7_body<MT, HV>(lds, proj, w_fb, a_log, dt_bias, conv_w, conv_state, state, state_idx, cu_seqlens, num_acc, norm_w, out, records, record_rows, counts, shape, n_req); }

// Encode page stride in 2 KiB units. Zero selects separate dense state arrays.
// All dimension, stride and floating point checks run before packing.
template <int HV> static bool compact_params(const KdaCoreParams& p, uint32_t& counts, uint32_t& shape) {
    constexpr int P = Dim<HV>::P;
    if (p.num_slots < 1 || p.num_slots > 8 || p.stride_idx_seq != p.num_slots ||
        p.stride_proj != Dim<HV>::PROJ || p.stride_out != P || p.stride_cs_pos != 3 * P ||
        p.stride_cw_group != 4 * P || p.stride_cw_width != P || p.stride_rec_tok != 384 ||
        p.lower_bound != -5.f || p.norm_eps != 1.e-5f || p.num_tokens < 1 || p.num_tokens > 1024 ||
        p.num_state_slots < 1 || p.num_state_slots > 65535 || p.num_record_rows < 1 || p.num_record_rows > 65535 ||
        p.rec_toks < 1 || p.rec_toks > 8 || p.stride_rec_head != p.rec_toks*384 || p.stride_rec_row != p.rec_toks*384*HV) return false;
    uint32_t pages = 0;
    if (p.stride_state_slot != P * 128 || p.stride_cs_slot != (p.num_slots + 2) * 3 * P) {
        if (p.stride_state_slot <= 0 || p.stride_state_slot > 65535*512 || p.stride_state_slot%512 ||
            p.stride_cs_slot != p.stride_state_slot*2) return false;
        pages = p.stride_state_slot / 512;
    }
    counts = ((uint32_t)p.num_record_rows<<16) | (uint32_t)p.num_state_slots;
    shape = (pages<<16) | ((uint32_t)(p.num_tokens - 1)<<6) | ((p.rec_toks-1)<<3) | (p.num_slots-1);
    return true;
}


#define KDA_ARGS (const uint16_t*)proj, (const uint16_t*)w_fb, (const float*)a_log, (const float*)dt_bias, (const float*)conv_w, \
    (uint16_t*)conv_state, (float*)state, (const int32_t*)state_idx, (const int32_t*)cu, (const int32_t*)acc, \
    (const uint16_t*)norm_w, (uint16_t*)out, (float*)rec, (const int32_t*)rec_rows
#define KDA_SIG int groups, const void* proj, const void* w_fb, const void* a_log, const void* dt_bias, const void* conv_w, void* conv_state, void* state, const void* state_idx, \
    const void* cu, const void* acc, const void* norm_w, void* out, void* rec, const void* rec_rows, const KdaCoreParams* p, hipStream_t stream
constexpr int ONE = PLACES / 3, TWO = PLACES / 3 * 2, RH7 = Map7<5>::RH;                                              // the state goes through LDS: 3 to 5 columns from more than two groups per CU on, 2 columns with more groups than places. Up to 4 heads per group
extern "C" int wide_groups; int wide_groups = PLACES;                                                 // more groups than places: groups that work on several heads
template <int MT, int HV> static void start(KDA_SIG) {
    if (p->num_slots == MT) {
        uint32_t counts, shape;
        if (!compact_params<HV>(*p, counts, shape)) kda4_kernel<MT, HV><<<groups, 256, 0, stream>>>(KDA_ARGS, *p);
        else if (MT > 1 && MT <= 5 && groups > min(wide_groups, MT > 2 ? TWO : PLACES) && groups <= PLACES * RH7) { if constexpr (MT > 1 && MT <= 5) kda7_kernel<MT, HV><<<groups < PLACES ? groups : PLACES, 256, 0, stream>>>((const uint16_t*)proj, (const uint16_t*)w_fb, (const float*)a_log, (const float*)dt_bias, (const float*)conv_w, (uint16_t*)conv_state, (float*)state, (const int32_t*)state_idx, (const int32_t*)cu, (const int32_t*)acc, (uint16_t*)out, (float*)rec, (const int32_t*)rec_rows, counts, shape, groups / HV, (const uint16_t*)norm_w); }
        else if (groups > wide_groups && groups <= PLACES * ROUNDS) kda6_kernel<MT, HV><<<groups < PLACES ? groups : PLACES, 256, 0, stream>>>((const uint16_t*)proj, (const uint16_t*)w_fb, (const float*)a_log, (const float*)dt_bias, (const float*)conv_w, (uint16_t*)conv_state, (float*)state, (const int32_t*)state_idx, (const int32_t*)cu, (const int32_t*)acc, (uint16_t*)out, (float*)rec, (const int32_t*)rec_rows, counts, shape, groups / HV, (const uint16_t*)norm_w);
        else if (MT > 2 && groups > ONE && groups <= TWO) kda5_kernel<MT, HV><<<groups, 256, 0, stream>>>(KDA_ARGS, counts, shape);
        else kda4_kernel<MT, HV><<<groups, 256, 0, stream>>>(KDA_ARGS, counts, shape);
    } else if constexpr (MT < 8) start<MT + 1, HV>(groups, proj, w_fb, a_log, dt_bias, conv_w, conv_state, state, state_idx, cu, acc, norm_w, out, rec, rec_rows, p, stream);
}

extern "C" int kda_launch(int single_tok, int use_tdm, int ext, KDA_SIG) {
    (void)hipGetLastError();
    if (single_tok || !use_tdm || !ext || !p->cache_updates || (p->HV != 24 && p->HV != 12) || p->stride_cs_dim != 1 || p->stride_cw_ch != 1 || !cu || !acc || !rec || !rec_rows || p->num_slots < 1 || p->num_slots > 8 || p->num_record_rows < 1 || p->rec_toks < p->num_slots - 1 || p->stride_idx_seq < p->num_slots || groups % p->HV) return -1;
    if (p->stride_proj <= 0 || p->stride_cs_pos <= 0 || p->stride_proj >= 1 << 27 || p->stride_cs_pos >= 1 << 27) return -1;                     // offsets of up to 8 token rows and 14 history rows are 32-bit byte counts
    if (p->HV == 24) start<1, 24>(groups, proj, w_fb, a_log, dt_bias, conv_w, conv_state, state, state_idx, cu, acc, norm_w, out, rec, rec_rows, p, stream);
    else start<1, 12>(groups, proj, w_fb, a_log, dt_bias, conv_w, conv_state, state, state_idx, cu, acc, norm_w, out, rec, rec_rows, p, stream);
    return (int)hipGetLastError();
}
