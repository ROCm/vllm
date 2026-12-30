// Global top-2,048 cut of a row from windows of the ranks' own keys, plus fused remap_compact (R=4, IL=1, BS=2560, WRITE_TAIL=1, STAGE_LDS=1).
// The same source runs in emu.cpp on the CPU.
// k_window: every rank finds, per row, about 252 of its own keys around its 512th best and counts the keys above them,
//           and writes 1 KB per row to each rank. 2048 WGs x 128 threads (4 waves, 1 row/WG), 8 WGs/CU on 256 CUs.
// k_decide_remap: from the four windows the exact cut T, and with it the own winners remapped through req/bt and compacted
//                 into out[r][0..2047] (-1 tail) with counts[r]. T is only accepted where every window encloses it, so
//                 that all keys equal to T are inside the windows. All ranks take the same decision from the same bytes.
//                 Rows without a decision skip req/bt/out/counts, write all 2,048 own keys directly to all 4 peers and
//                 append to the list; librest_remap.so handles them with all keys.
// A k_decide_remap workgroup is 32 waves, eight rows with four waves each. All barriers are unconditional: the rows stay in step.
constexpr int K = 2048, CAP = 252, SLACK = 120, LEFT = 384, WORDS = 256, TEAMS = 8;
constexpr int NONE = (int)0x80000000u, TOP = 0x7fffffff;

struct WindowTeam {
    uint32_t h1[4][260];   // private per-wave coarse histogram (+16 B pad per wave to avoid bank aliasing)
    uint32_t h2[256];      // fine histogram (halved from 512)
    uint32_t key[WORDS];
    uint32_t ext[12];
    uint32_t cnt, above;
    uint32_t pad[6];       // 16B alignment + +16 B bank pad
};
struct DecideTeam {
    union {
        struct { uint32_t h[512], head[16], bk[64], gt, nb, pad[6]; };
        int32_t buf[2048]; // overlays dead h/head/bk/gt/nb/pad after Remap Barrier #1
    };
    uint32_t eq[4];        // tie prefix counts across 4 waves
    uint32_t wc[4];        // valid remap counts across 4 waves (disjoint from eq[] -> no extra barrier)
    uint32_t pad2[20];     // 2076 dw = 8304 B (+16 B bank pad, 2076 % 32 == 28 -> 8-way non-aliasing across TEAMS=8)
};
struct WindowArgs { const v4u* keys; v4u* slot[4]; uint32_t* list; int rows; };
struct DecideArgs {
    const v4u* window; const v4u* keys; const v4u* ids;
    int32_t* out; uint32_t* list; v4u* slot[4];
    const int32_t* req; const int32_t* bt; int32_t* counts;
    int64_t bt_stride;
    int rows, me, max_blocks, page_stride;
};

static_assert(sizeof(WindowTeam) == 6288);
static_assert(sizeof(DecideTeam) == 8304 && (sizeof(DecideTeam) / 4) % 32 == 28);
static_assert(sizeof(WindowArgs) == 56 && sizeof(DecideArgs) == 120);

DI uint32_t anchor_of(int top, int bottom) {
    const int peak = imin(imax(top, ~bottom), 0x7e000000);
    return bottom < 0 ? ((uint32_t)peak & 0x7f800000u) + 0x00800000u : 0u;
}
// Monotone. With an anchor, differences near zero follow the value and not the exponent (as in own_select.hip).
DI uint32_t coarse(int x, uint32_t anchor) {
    const int m = x >> 31;
    const uint32_t f = __float_as_uint(__uint_as_float((uint32_t)imin(x ^ m, 0x7f800000)) + __uint_as_float(anchor)) - anchor;
    return anchor ? f ^ (uint32_t)m : (uint32_t)x;
}
// Exact DCP=4, IL=1, block_size=2560 token decoder (magic-div by 5 after >> 9).
template <int R, int IL, int BS_MODE>
DI void decode_tok(
    int32_t tok, uint32_t me_u, uint32_t eff_max_blocks,
    bool& valid, uint32_t& block_id, int32_t& inblock_off) {
    static_assert(R == 4 && IL == 1 && BS_MODE == 2560);
    const uint32_t u = (uint32_t)tok;
    const uint32_t owning = u & 3u;
    const uint32_t local_idx = u >> 2;
    block_id = __umulhi(local_idx >> 9, 0xcccccccdU) >> 2;
    inblock_off = (int32_t)(local_idx - block_id * 2560u);
    valid = (tok >= 0) & (owning == me_u) & (block_id < eff_max_blocks);
}
#ifdef __HIP_DEVICE_COMPILE__
#define WIN_SCHED() do { CB(); SB(); } while (0)
DI uint64_t rfl64(uint64_t v) {
    return ((uint64_t)(uint32_t)RFL((int)(v >> 32)) << 32) | (uint32_t)RFL((int)v);
}
DI int sload_u32(uint64_t addr) {
    int r;
    asm volatile("s_load_b32 %0, %1, 0x0\n\ts_wait_kmcnt 0x0" : "=s"(r) : "s"(addr) : "memory");
    return r;
}
DI void wait_ld1(int imm, v4u& a) {
    if (imm == 3) asm volatile("s_wait_loadcnt 3" : "+v"(a) :: "memory");
    else if (imm == 2) asm volatile("s_wait_loadcnt 2" : "+v"(a) :: "memory");
    else if (imm == 1) asm volatile("s_wait_loadcnt 1" : "+v"(a) :: "memory");
    else asm volatile("s_wait_loadcnt 0" : "+v"(a) :: "memory");
}
DI void wait_ld2_8(v4u& a, v4u& b) {
    asm volatile("s_wait_loadcnt 8" : "+v"(a), "+v"(b) :: "memory");
}
DI void wait_ld4_4(v4u& a, v4u& b, v4u& c, v4u& d) {
    asm volatile("s_wait_loadcnt 4" : "+v"(a), "+v"(b), "+v"(c), "+v"(d) :: "memory");
}
DI void wait_ld4_0(v4u& a, v4u& b, v4u& c, v4u& d) {
    asm volatile("s_wait_loadcnt 0" : "+v"(a), "+v"(b), "+v"(c), "+v"(d) :: "memory");
}
DI void ld4_u2048_nowait(v4u (&b)[4], uint32_t voff, uint64_t base) {
    asm volatile(
        "s_clause 0x3\n\t"
        "global_load_b128 %0, %4, %5 offset:0\n\t"
        "global_load_b128 %1, %4, %5 offset:2048\n\t"
        "global_load_b128 %2, %4, %5 offset:4096\n\t"
        "global_load_b128 %3, %4, %5 offset:6144"
        : "=&v"(b[0]), "=&v"(b[1]), "=&v"(b[2]), "=&v"(b[3])
        : "v"(voff), "s"(base)
        : "memory");
}
DI void ld10_decide(v4u (&x)[2], v4u (&own)[4], v4u (&ids)[4], uint32_t l16, uint32_t voff,
                    uint64_t wbase, uint64_t kbase, uint64_t ibase, int wave, int rows, int r) {
    const uint64_t ws = rfl64(wbase + (((int64_t)wave * rows + r) << 10));
    const uint64_t roff = (uint64_t)((int64_t)r << 13);
    const uint64_t ks = rfl64(kbase + roff), is = rfl64(ibase + roff);
    // own/ids use contiguous-per-wave layout: voff = ((wave << 7) + l) << 4, offsets 0/512/1024/1536 (512 keys/wave).
    asm volatile(
        "s_clause 0x1\n\t"
        "global_load_b128 %0, %10, %12 offset:0\n\t"
        "global_load_b128 %1, %10, %12 offset:512\n\t"
        "s_clause 0x3\n\t"
        "global_load_b128 %2, %11, %13 offset:0\n\t"
        "global_load_b128 %3, %11, %13 offset:512\n\t"
        "global_load_b128 %4, %11, %13 offset:1024\n\t"
        "global_load_b128 %5, %11, %13 offset:1536\n\t"
        "s_clause 0x3\n\t"
        "global_load_b128 %6, %11, %14 offset:0\n\t"
        "global_load_b128 %7, %11, %14 offset:512\n\t"
        "global_load_b128 %8, %11, %14 offset:1024\n\t"
        "global_load_b128 %9, %11, %14 offset:1536\n\t"
        "s_wait_xcnt 0x0"
        : "=&v"(x[0]), "=&v"(x[1]),
          "=&v"(own[0]), "=&v"(own[1]), "=&v"(own[2]), "=&v"(own[3]),
          "=&v"(ids[0]), "=&v"(ids[1]), "=&v"(ids[2]), "=&v"(ids[3])
        : "v"(l16), "v"(voff), "s"(ws), "s"(ks), "s"(is)
        : "memory");
}
// Contiguous-per-wave store matching k_decide_remap's 512-keys/wave layout: voff = ((wave << 7) + l) << 4, offsets 0/512/1024/1536.
// Ends with s_wait_xcnt 0x0 so saddr can be safely reused on the next row.
DI void st4_u2048(uint64_t obase, int r, uint32_t voff, v4u v0, v4u v1, v4u v2, v4u v3) {
    asm volatile("" : "+s"(r));
    const uint64_t base = rfl64(obase + ((int64_t)r << 13));
    asm volatile(
        "s_clause 0x3\n\t"
        "global_store_b128 %0, %1, %5 offset:0\n\t"
        "global_store_b128 %0, %2, %5 offset:512\n\t"
        "global_store_b128 %0, %3, %5 offset:1024\n\t"
        "global_store_b128 %0, %4, %5 offset:1536\n\t"
        "s_wait_xcnt 0x0"
        :: "v"(voff), "v"(v0), "v"(v1), "v"(v2), "v"(v3), "s"(base)
        : "memory");
}
#ifndef DECIDE_OVERLAP_PEER_STORES
#define DECIDE_OVERLAP_PEER_STORES 1
#endif
// Overlapped peer stores across 4 distinct SGPR base pairs with a single s_wait_xcnt 0x0.
DI void st4x4_u2048(uint64_t o0, uint64_t o1, uint64_t o2, uint64_t o3,
                    int r, uint32_t voff, v4u v0, v4u v1, v4u v2, v4u v3) {
    asm volatile("" : "+s"(r));
    const int64_t roff = (int64_t)r << 13;
    const uint64_t b0 = rfl64(o0 + roff);
    const uint64_t b1 = rfl64(o1 + roff);
    const uint64_t b2 = rfl64(o2 + roff);
    const uint64_t b3 = rfl64(o3 + roff);
    asm volatile(
        "s_clause 0x3\n\t"
        "global_store_b128 %0, %1, %5 offset:0\n\t"
        "global_store_b128 %0, %2, %5 offset:512\n\t"
        "global_store_b128 %0, %3, %5 offset:1024\n\t"
        "global_store_b128 %0, %4, %5 offset:1536\n\t"
        "s_clause 0x3\n\t"
        "global_store_b128 %0, %1, %6 offset:0\n\t"
        "global_store_b128 %0, %2, %6 offset:512\n\t"
        "global_store_b128 %0, %3, %6 offset:1024\n\t"
        "global_store_b128 %0, %4, %6 offset:1536\n\t"
        "s_clause 0x3\n\t"
        "global_store_b128 %0, %1, %7 offset:0\n\t"
        "global_store_b128 %0, %2, %7 offset:512\n\t"
        "global_store_b128 %0, %3, %7 offset:1024\n\t"
        "global_store_b128 %0, %4, %7 offset:1536\n\t"
        "s_clause 0x3\n\t"
        "global_store_b128 %0, %1, %8 offset:0\n\t"
        "global_store_b128 %0, %2, %8 offset:512\n\t"
        "global_store_b128 %0, %3, %8 offset:1024\n\t"
        "global_store_b128 %0, %4, %8 offset:1536\n\t"
        "s_wait_xcnt 0x0"
        :: "v"(voff), "v"(v0), "v"(v1), "v"(v2), "v"(v3),
           "s"(b0), "s"(b1), "s"(b2), "s"(b3)
        : "memory");
}
#else
#define WIN_SCHED() do {} while (0)
DI void wait_ld1(int, v4u&) {}
DI void wait_ld2_8(v4u&, v4u&) {}
DI void wait_ld4_4(v4u&, v4u&, v4u&, v4u&) {}
DI void wait_ld4_0(v4u&, v4u&, v4u&, v4u&) {}
#endif
template <int N> struct Scan { int c[N], h[N]; };
// Running counts of 32 * N bins, N per lane.
template <int N> DI Scan<N> scan_bins(const AS3 uint32_t* h, int l) {
    Scan<N> s;
    v4u v[N / 4];
    UNROLL for (int j = 0; j < N / 4; ++j) v[j] = lds4(h + l * N + j * 4);
    WIN_SCHED();
    UNROLL for (int j = 0; j < N / 4; ++j)
        UNROLL for (int k = 0; k < 4; ++k) s.h[j * 4 + k] = (int)v[j][k];
    int sum = 0;
    UNROLL for (int k = 0; k < N; ++k) { sum += s.h[k]; s.c[k] = sum; }
    const int before = wscan(sum, l) - sum;
    UNROLL for (int k = 0; k < N; ++k) s.c[k] += before;
    return s;
}
// Running counts of 256 coarse bins summed across the 4 private per-wave histograms, 8 bins per lane.
DI Scan<8> scan_h1(const AS3 uint32_t (&h)[4][260], int l) {
    Scan<8> s;
    v4u v[4][2];
    UNROLL for (int w = 0; w < 4; ++w)
        UNROLL for (int j = 0; j < 2; ++j)
            v[w][j] = lds4(h[w] + l * 8 + j * 4);
    WIN_SCHED();
    int sum = 0;
    UNROLL for (int j = 0; j < 2; ++j) {
        UNROLL for (int c = 0; c < 4; ++c) {
            const int val = (int)(v[0][j][c] + v[1][j][c] + v[2][j][c] + v[3][j][c]);
            s.h[j * 4 + c] = val;
            sum += val;
            s.c[j * 4 + c] = sum;
        }
    }
    const int before = wscan(sum, l) - sum;
    UNROLL for (int k = 0; k < 8; ++k) s.c[k] += before;
    return s;
}

DI void window_body(const WindowArgs& p, AS3 WindowTeam* s, int tid, int block, int blocks) {
    const int tl = tid, w = tid >> 5, l = tid & 31;
    const int wave = RFL(w);
    const uint32_t tl16 = (uint32_t)(tl << 4);
    if (block == 0 && tl == 0) p.list[0] = 0u;
    for (int row = block; row < p.rows; row += blocks) {
        if (row != block) bar();                                 // the previous row has left the local memory
        v4u b[4];
#ifdef __HIP_DEVICE_COMPILE__
        WIN_SCHED();
        const uint64_t kbase = rfl64((uint64_t)(uintptr_t)p.keys + ((int64_t)row << 13));
        ld4_u2048_nowait(b, tl16, kbase);
        put4(s->h1[wave] + l * 4, V4(0u));
        put4(s->h1[wave] + 128 + l * 4, V4(0u));
        if (tl < 64) { put4(s->h2 + tl * 4, V4(0u)); put4(s->key + tl * 4, V4(0x80000000u)); }
        if (tl == 0) put2(&s->cnt, 0u, 0u);
        WIN_SCHED();
        asm volatile("s_wait_xcnt 0x0" :: "s"(kbase) : "memory");
#else
        const AS1 v4u* const src = (const AS1 v4u*)p.keys + (int64_t)row * (K / 4);
        UNROLL for (int i = 0; i < 4; ++i) b[i] = src[i * 128 + tl];
        put4(s->h1[wave] + l * 4, V4(0u));
        put4(s->h1[wave] + 128 + l * 4, V4(0u));
        if (tl < 64) { put4(s->h2 + tl * 4, V4(0u)); put4(s->key + tl * 4, V4(0x80000000u)); }
        if (tl == 0) put2(&s->cnt, 0u, 0u);
#endif
        int mx = NONE, valid = 0; uint32_t mu = ~0u, in[16];
        UNROLL for (int i = 0; i < 4; ++i) {
            wait_ld1(3 - i, b[i]);
            UNROLL for (int c = 0; c < 4; ++c) {
                in[i * 4 + c] = ballot((int)b[i][c] != NONE);
                valid += bcnt(in[i * 4 + c]);
                mx = imax(mx, (int)b[i][c]);
                mu = umin(mu, b[i][c] + 0x7fffffffu);            // no key: ~0
            }
        }
        const int wmx = wmax(mx); const uint32_t wmu = wminu(mu);
        if (l == 0) { put1(&s->ext[wave], (uint32_t)wmx); put1(&s->ext[4 + wave], wmu); put1(&s->ext[8 + wave], (uint32_t)valid); }
        bar();

        const v4u e0 = lds4(s->ext), e1 = lds4(s->ext + 4), e2 = lds4(s->ext + 8);
        WIN_SCHED();
        const int nv = RFL((int)(e2.x + e2.y + e2.z + e2.w));
        const int top = RFL(imax(imax((int)e0.x, (int)e0.y), imax((int)e0.z, (int)e0.w)));
        const int bottom = (int)(RFL(umin(umin(e1.x, e1.y), umin(e1.z, e1.w))) - 0x7fffffffu);
        const uint32_t anchor = anchor_of(top, bottom), MX = coarse(top, anchor);
        const int s1 = imax(0, 24 - clz32((MX - coarse(bottom, anchor)) | 1u));
        uint32_t d[16];
        UNROLL for (int i = 0; i < 16; ++i) d[i] = MX - coarse((int)b[i >> 2][i & 3], anchor);
        // Every fourth key gives the bracket. Each wave writes its own private h1[wave].
        UNROLL for (int i = 0; i < 16; i += 4) add_if(in[i], s->h1[wave] + ((d[i] >> s1) & 255u));
        bar();

        int b1 = 0, b2 = 0;
        {
            const Scan<8> c = scan_h1(s->h1, l);
            const int t1 = imin(LEFT, nv - CAP) - SLACK, t2 = imin(LEFT + CAP, nv) + SLACK;
            UNROLL for (int k = 0; k < 8; ++k) {
                b1 += bcnt(ballot(4 * c.c[k] <= t1));
                b2 += bcnt(ballot(4 * c.c[k] < t2));
            }
            b2 = imin(b2, 255);
            b1 = imin(b1, b2);
        }
        // b1 <= b2 <= 255 => 1 <= nb <= 256. Clamp kk >= 0 so nb in [225, 256] uses kk = 0 (all 256 bins of h2) without UB.
        const int nb = b2 + 1 - b1;
        int kk = imax(0, clz32((uint32_t)nb) - 24);
        kk = imin(imax(0, kk - ((nb << kk) > 224 ? 1 : 0)), s1);
        const int sh = s1 - kk;
        const uint32_t base = (uint32_t)b1 << s1;
        int over = 0;
        UNROLL for (int i = 0; i < 16; ++i) {
            const uint32_t bin = d[i] >> s1;
            over += bcnt(in[i] & ballot(bin < (uint32_t)b1));
            in[i] &= ballot(bin - (uint32_t)b1 <= (uint32_t)(b2 - b1));
            d[i] = ((d[i] - base) >> sh) & 255u;
            add_if(in[i], s->h2 + d[i]);
        }
        ldsinc(&s->above, over);
        bar();

        const int a0 = RFL((int)lds1(&s->above));
        int p1 = 0, p2 = 0, q = 0, a = a0, n = 0;
        {
            const Scan<8> c = scan_bins<8>(s->h2, l);
            UNROLL for (int k = 0; k < 8; ++k) {
                const int C = c.c[k] + a0;
                const uint32_t m1 = ballot(C <= LEFT), m2 = ballot(nv - C + c.h[k] > CAP);
                p1 += bcnt(m1); p2 += bcnt(m2);
                a = lanes(m1 & m2) ? C : a;
            }
            a = wmax(a);
            UNROLL for (int k = 0; k < 8; ++k) {
                const int C = c.c[k] + a0;
                q += bcnt(ballot(C <= a + CAP));
                n = C <= a + CAP ? imax(C - a, n) : n;
            }
            n = wmax(n);
        }
        const int first_bin = imin(p1, p2);
        int o[16], mine = 0;
        UNROLL for (int i = 0; i < 16; ++i) {
            in[i] &= ballot(d[i] - (uint32_t)first_bin < (uint32_t)(q - first_bin));
            o[i] = mine;
            mine += bcnt(in[i]);
        }
        const int at = ldsinc(&s->cnt, mine) + 4;
        UNROLL for (int i = 0; i < 16; ++i) {
            const int to = mbc(in[i], at + o[i]);
            put1_if(in[i], s->key + (to & (WORDS - 1)), b[i >> 2][i & 3]);
        }
        if (tl == 0) put4(s->key, v4u{(uint32_t)a, (uint32_t)n, a + n == nv ? 1u : 0u, (uint32_t)nv});
        bar();

        AS1 v4u* const dst = (AS1 v4u*)p.slot[wave] + (int64_t)row * (WORDS / 4);
        const v4u v0 = lds4(s->key + l * 4), v1 = lds4(s->key + 128 + l * 4);
        dst[l] = v0; dst[32 + l] = v1;
#ifdef __HIP_DEVICE_COMPILE__
        asm volatile("s_wait_xcnt 0x0" ::: "memory");
#endif
    }
    release();
}

DI void decide_remap_body(const DecideArgs& p, AS3 DecideTeam* teams, int tid, int block, int blocks) {
    const int team = tid >> 7, tl = tid & 127, w = (tid >> 5) & 3, l = tid & 31;
    AS3 DecideTeam* const s = teams + RFL(team);
    const int wave = RFL(w), step = blocks * TEAMS;
    const uint32_t l16 = (uint32_t)(l << 4);
    const uint32_t voff = (uint32_t)(((wave << 7) + l) << 4);
    for (int first = block * TEAMS; first < p.rows; first += step) {
        if (first != block * TEAMS) bar();
        const int row = first + RFL(team), r = imin(row, p.rows - 1);
        put4(s->h + tl * 4, V4(0u));
        if (tl == 0) { put1(&s->gt, 0u); put1(&s->nb, 0u); }
        WIN_SCHED();
        v4u x[2], own[4], ids[4];
#ifdef __HIP_DEVICE_COMPILE__
        ld10_decide(x, own, ids, l16, voff,
            (uint64_t)(uintptr_t)p.window,
            (uint64_t)(uintptr_t)p.keys,
            (uint64_t)(uintptr_t)p.ids,
            wave, p.rows, r);
#else
        const AS1 v4u* const wsrc = (const AS1 v4u*)p.window + ((int64_t)wave * p.rows + r) * (WORDS / 4);
        const AS1 v4u* const ksrc = (const AS1 v4u*)p.keys + (int64_t)r * (K / 4);
        const AS1 v4u* const isrc = (const AS1 v4u*)p.ids + (int64_t)r * (K / 4);
        x[0] = wsrc[l]; x[1] = wsrc[32 + l];
        UNROLL for (int i = 0; i < 4; ++i) { own[i] = ksrc[tl + 96 * wave + i * 32]; ids[i] = isrc[tl + 96 * wave + i * 32]; }   // a wave has 512 places in a row: ties go by place
#endif
        wait_ld2_8(x[0], x[1]);
        const int a = readlane((int)x[0].x, 0), n = readlane((int)x[0].y, 0), ex_hdr = readlane((int)x[0].z, 0), nv = readlane((int)x[0].w, 0);
        const bool hdr_ok = a >= 0 && n >= 0 && nv <= K && n <= CAP && a <= nv && n <= nv - a && ex_hdr == (a + n == nv ? 1 : 0);
        if (l == 0) x[0] = V4(0x80000000u);                      // the head is no key
        int mx = NONE; uint32_t mu = ~0u;
        UNROLL for (int i = 0; i < 2; ++i) UNROLL for (int c = 0; c < 4; ++c) {
            mx = imax(mx, (int)x[i][c]);
            mu = umin(mu, x[i][c] + 0x7fffffffu);
        }
        const int wmx = wmax(mx); const uint32_t wmu = wminu(mu);
        if (l == 0) put4(s->head + wave * 4, v4u{hdr_ok ? (uint32_t)a : 0u, hdr_ok ? ((uint32_t)n | (uint32_t)ex_hdr << 31) : (1u << 30), (uint32_t)wmx, wmu});
        bar();

        int above = 0, inside = 0, hi = TOP, lo = NONE + 1, most = NONE; uint32_t all = 1u, least = ~0u, good = 1u;
        UNROLL for (int k = 0; k < 4; ++k) {
            const v4u h = lds4(s->head + k * 4);
            const int ka = RFL((int)h.x), kn = RFL((int)h.y), km = RFL((int)h.z); const uint32_t ku = RFL(h.w);
            above += ka; inside += kn & 0x3fffffff; all &= (uint32_t)kn >> 31; good &= 1u ^ (((uint32_t)kn >> 30) & 1u);
            hi = ka > 0 ? imin(hi, km) : hi;                                          // keys above exist: T <= this window's best
            lo = kn < 0 ? lo : imax(lo, (kn & 0x3fffffff) ? (int)(ku - 0x7fffffffu) : TOP);  // keys below exist: T >= its last
            most = imax(most, km); least = umin(least, ku);
        }
        const bool none = good && all && above + inside < K;     // fewer than 2,048 keys on all ranks: every key wins
        const int need = K - above;
        const int top = imin(hi, most), bottom = imax(lo, (int)(least - 0x7fffffffu));
        bool ok = good && need >= 1 && need <= inside && top >= bottom && least != ~0u;
        const uint32_t anchor = anchor_of(top, bottom), MX = coarse(top, anchor);
        const int sh = imax(0, 23 - clz32((MX - coarse(bottom, anchor)) | 1u));
        uint32_t d[8], in[8]; int gt = 0;
        UNROLL for (int i = 0; i < 8; ++i) {
            const int v = (int)x[i >> 2][i & 3];
            gt += bcnt(ballot(v > top));
            in[i] = ballot(v <= top && v >= bottom && v != NONE);
            d[i] = ((MX - coarse(v, anchor)) >> sh) & 511u;
            add_if(in[i], s->h + d[i]);
        }
        ldsinc(&s->gt, gt);
        bar();

        const int gt_all = RFL((int)lds1(&s->gt)), need2 = need - gt_all;
        int bin = 0, before = 0, total;
        {
            const Scan<16> c = scan_bins<16>(s->h, l);
            total = readlane(c.c[15], 31);
            UNROLL for (int k = 0; k < 16; ++k) {
                const uint32_t m = ballot(c.c[k] < need2);
                bin += bcnt(m);
                before = lanes(m) ? c.c[k] : before;
            }
            before = wmax(before);
        }
        ok = ok && need2 >= 1 && need2 <= total;
        if (tl < 16) put4(s->bk + tl * 4, v4u{0x80000000u, 0u, 0x80000000u, 0u});
        bar();                                                   // the table is empty before the first key arrives
        int o[8], mine = 0;
        UNROLL for (int i = 0; i < 8; ++i) {
            in[i] &= ballot(d[i] == (uint32_t)bin);
            o[i] = mine;
            mine += bcnt(in[i]);
        }
        const int at = ldsinc(&s->nb, mine);
        UNROLL for (int i = 0; i < 8; ++i) {
            const int to = mbc(in[i], at + o[i]);                // more than 32: counted, not stored, the row goes on the list
            put2_if(in[i] & ballot(to < 32), s->bk + (to & 31) * 2, x[i >> 2][i & 3], wave < p.me ? 1u : 0u);
        }
        bar();

        const int nk = RFL((int)lds1(&s->nb));
        ok = ok && nk <= 32;
        const v2u mk = lds2(s->bk + l * 2);
        const int my = (int)mk.x;
        int rank = 0;
        uint32_t eq_i = 0u;
        UNROLL for (int i = 0; i < 32; ++i) {
            const int k = readlane(my, i);
            rank += k > my ? 1 : 0;
            eq_i |= k == my ? (1u << i) : 0u;
        }
        rank += bcnt(eq_i & ((1u << l) - 1u));
        const uint32_t hit = ballot(rank == need2 - before - 1);
        int T = readlane(my, ctz32(hit | 0x80000000u));
        const int gt_in = bcnt(ballot(my > T)), eq_low = bcnt(ballot(my == T && mk.y != 0u));
        int quota = imax(0, K - (above + gt_all + before + gt_in) - eq_low);
        T = none ? NONE : T;
        quota = none ? 0 : quota;
        ok = ok || none;

        wait_ld4_4(own[0], own[1], own[2], own[3]);
        int eq[4], sum = 0;
        UNROLL for (int e = 0; e < 4; ++e) {
            int c4 = 0;
            UNROLL for (int c = 0; c < 4; ++c) c4 += (int)own[e][c] == T ? 1 : 0;
            const int run = wscan(c4, l);
            eq[e] = sum + run - c4;                              // equal keys of this wave in front of this lane's four
            sum += readlane(run, 31);
        }
        if (l == 0) put1(&s->eq[wave], (uint32_t)sum);
        bar();
        const v4u q = lds4(s->eq);
        const int front = RFL((wave > 0 ? (int)q.x : 0) + (wave > 1 ? (int)q.y : 0) + (wave > 2 ? (int)q.z : 0));
        wait_ld4_0(ids[0], ids[1], ids[2], ids[3]);

        // Contiguous-per-wave layout: col = wave*512 + e*128 + l*4 + c, so wc[4] suffices (no eq16/wc16).
        const bool active_ok = (row < p.rows) && ok;
        uint32_t m[4][4];
        int32_t bt_val[4][4];
        int32_t chunk_off[4];
        int32_t ex[4];
        int32_t wave_total = 0;
        if (active_ok) {
#ifdef __HIP_DEVICE_COMPILE__
            const int32_t req = sload_u32(rfl64((uint64_t)(uintptr_t)p.req + ((int64_t)r << 2)));
#else
            const int32_t req = RFL(p.req[r]);
#endif
            const bool req_ok = (req >= 0) && (p.max_blocks > 0);
            const uint32_t eff_max_blocks = req_ok ? (uint32_t)p.max_blocks : 0u;
            const uint32_t me_u = (uint32_t)p.me;
            uint32_t bid[4][4];
            UNROLL for (int e = 0; e < 4; ++e) {
                int at_e = front + eq[e];
                UNROLL for (int c = 0; c < 4; ++c) {
                    const int k = (int)own[e][c];
                    const bool same = k == T;
                    const int32_t tok = (k > T || (same && at_e < quota)) ? (int32_t)(~ids[e][c]) : -1;
                    at_e += same ? 1 : 0;
                    bool valid = false;
                    int32_t inb = 0;
                    decode_tok<4, 1, 2560>(tok, me_u, eff_max_blocks, valid, bid[e][c], inb);
                    ids[e][c] = (uint32_t)inb;
                    m[e][c] = ballot(valid);
                }
            }
            if (req_ok) {
                const AS1 int32_t* const bt_row = (const AS1 int32_t*)p.bt + (int64_t)req * p.bt_stride;
                UNROLL for (int e = 0; e < 4; ++e) {
                    UNROLL for (int c = 0; c < 4; ++c) {
                        const uint32_t safe_bid = lanes(m[e][c]) ? bid[e][c] : 0u;
                        bt_val[e][c] = bt_row[safe_bid];
                    }
                }
            } else {
                UNROLL for (int e = 0; e < 4; ++e)
                    UNROLL for (int c = 0; c < 4; ++c)
                        bt_val[e][c] = 0;
            }
            UNROLL for (int e = 0; e < 4; ++e) {
                const uint32_t m0 = m[e][0], m1 = m[e][1], m2 = m[e][2], m3 = m[e][3];
                chunk_off[e] = wave_total;
                wave_total += bcnt(m0) + bcnt(m1) + bcnt(m2) + bcnt(m3);
                // mbc sums popcount(m_c & ((1u << l) - 1)) across c=0..3 -> exact ascending (l, c) offset within chunk e.
                uint32_t qm = (uint32_t)mbc(m0, 0);
                qm = (uint32_t)mbc(m1, (int)qm);
                qm = (uint32_t)mbc(m2, (int)qm);
                qm = (uint32_t)mbc(m3, (int)qm);
                ex[e] = (int32_t)qm;
            }
        } else {
            UNROLL for (int e = 0; e < 4; ++e) {
                chunk_off[e] = 0;
                ex[e] = 0;
                UNROLL for (int c = 0; c < 4; ++c) {
                    m[e][c] = 0u;
                    bt_val[e][c] = 0;
                }
            }
            if (row < p.rows) {
                // Fused resend: write all 2,048 own keys of this listed row to all 4 peers before Remap Barrier #1.
#ifdef __HIP_DEVICE_COMPILE__
#if DECIDE_OVERLAP_PEER_STORES
                st4x4_u2048((uint64_t)(uintptr_t)p.slot[0], (uint64_t)(uintptr_t)p.slot[1],
                            (uint64_t)(uintptr_t)p.slot[2], (uint64_t)(uintptr_t)p.slot[3],
                            r, voff, own[0], own[1], own[2], own[3]);
#else
                UNROLL for (int peer = 0; peer < 4; ++peer)
                    st4_u2048((uint64_t)(uintptr_t)p.slot[peer], r, voff, own[0], own[1], own[2], own[3]);
#endif
#else
                UNROLL for (int peer = 0; peer < 4; ++peer) {
                    AS1 v4u* const dst = (AS1 v4u*)p.slot[peer] + (int64_t)r * (K / 4);
                    UNROLL for (int e = 0; e < 4; ++e) dst[tl + 96 * wave + e * 32] = own[e];
                }
#endif
                if (tl == 0) {
                    p.list[1 + global_inc(p.list)] = (uint32_t)r;
                }
            }
        }
        if (l == 0) put1(&s->wc[wave], (uint32_t)wave_total);
        bar(); // Remap Barrier #1: unconditional across all 32 waves; retires eq[], bk[], h[], head[], ids[], wc[].

        const v4u wc = lds4(s->wc);
        const int32_t wc0 = (int32_t)RFL(wc.x), wc1 = (int32_t)RFL(wc.y), wc2 = (int32_t)RFL(wc.z), wc3 = (int32_t)RFL(wc.w);
        const int32_t total_count = wc0 + wc1 + wc2 + wc3;
        const int32_t wave_base = (wave > 0 ? wc0 : 0) + (wave > 1 ? wc1 : 0) + (wave > 2 ? wc2 : 0);

        if (active_ok) {
            if (tl == 0) ((AS1 int32_t*)p.counts)[r] = total_count;
            if (wave_total != 0) {
                const uint32_t lane_bit = 1u << (uint32_t)l;
                UNROLL for (int e = 0; e < 4; ++e) {
                    const uint32_t any = m[e][0] | m[e][1] | m[e][2] | m[e][3];
                    if (any != 0u) {
                        int32_t pos = wave_base + chunk_off[e] + ex[e];
                        UNROLL for (int c = 0; c < 4; ++c) {
                            if ((m[e][c] & lane_bit) != 0u) {
                                put1((AS3 uint32_t*)&s->buf[pos], (uint32_t)(bt_val[e][c] * p.page_stride + (int32_t)ids[e][c]));
                                ++pos;
                            }
                        }
                    }
                }
            }
            const int32_t aligned = (total_count + 3) & ~3;
            if (tl < (aligned - total_count)) put1((AS3 uint32_t*)&s->buf[total_count + tl], (uint32_t)-1);
        }
        bar(); // Remap Barrier #2: unconditional across all 32 waves; retires s->buf writes (in-place out==ids safe).

        if (active_ok) {
            const int32_t aligned_v4 = (total_count + 3) >> 2;
            const v4u neg1 = V4((uint32_t)-1);
            v4u vo[4];
            UNROLL for (int e = 0; e < 4; ++e) {
                const int32_t idx_v4 = (wave << 7) + (e << 5) + l;
                vo[e] = idx_v4 < aligned_v4 ? lds4((const AS3 uint32_t*)s->buf + (idx_v4 << 2)) : neg1;
            }
#ifdef __HIP_DEVICE_COMPILE__
            st4_u2048((uint64_t)(uintptr_t)p.out, r, voff, vo[0], vo[1], vo[2], vo[3]);
#else
            AS1 v4u* const dst = (AS1 v4u*)p.out + (int64_t)r * (K / 4);
            UNROLL for (int e = 0; e < 4; ++e) dst[tl + 96 * wave + e * 32] = vo[e];
#endif
        }
    }
    release();
}
