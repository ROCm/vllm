// The 2,048 best of the R x 2,048 scores of a row (R ranks, exact), then the KV rows of the winners of this rank, in the order of their list.
// The scores of R / 4 planes are spread over the lanes of a wave (R = 2: half a plane). Every wave computes the same threshold.
//   1. Scores become unsigned keys. Every plane has 2,048 keys, so the threshold is not below the largest of the minima of the planes. This and the maximum give the range.
//   2. The bits of the threshold in this range are found from the top, four at a time: bit planes of the keys, 16 counters, the counter with the 2,048th key.
//   3. It ends when all keys with these bits win, usually after 4 or 5 rounds, or after the last bit, when there are equal scores at the threshold.
// Equal scores at the threshold: lower plane first, then the order of the list. The scratch in LDS (1.2 KB) is free again after the last barrier.
constexpr unsigned U_LO = 0x007fffffu, U_HI = 0xff800000u;                                                // keys of -inf and +inf, NaN lies outside
DI unsigned ukey(unsigned x) { return x ^ ((unsigned)((int)x >> 31) | 0x80000000u); }                     // unsigned order of the floats
DI unsigned no_nan(unsigned u) { return u - U_LO > U_HI - U_LO ? 1u : u; }                                // NaN counts as the smallest score. 0 is left for empty places
DI unsigned umax(unsigned a, unsigned b) { return __builtin_elementwise_max(a, b); }
DI unsigned umin(unsigned a, unsigned b) { return __builtin_elementwise_min(a, b); }
template <int C> DI int dppi(int v) { return __builtin_amdgcn_mov_dpp(v, C, 15, 15, true); }
DI int swap16(int v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, true, true); }   // the value of lane l ^ 16
template <unsigned M, class T> DI T pick(T a, T b) { return __builtin_amdgcn_inverse_ballot_w32(M) ? a : b; }                          // a on the lanes in M
DI int scan32(int x, int lane) {                                                                          // sum of the lanes up to this one
    x += dppi<0x111>(x); x += dppi<0x112>(x); x += dppi<0x114>(x); x += dppi<0x118>(x);
    const int y = __builtin_amdgcn_permlanex16(x, x, 0xffffffffu, 0xffffffffu, true, true); return x + pick<0xffff0000u>(y, 0);
}
DI int total32(int x) { x += swap16(x); x += dppi<0x168>(x); x += dppi<0x164>(x); x += dppi<0x162>(x); return x + dppi<0x161>(x); }
DI unsigned max32(unsigned x) { x = umax(x, swap16(x)); x = umax(x, dppi<0x168>(x)); x = umax(x, dppi<0x164>(x)); x = umax(x, dppi<0x162>(x)); return umax(x, dppi<0x161>(x)); }
DI unsigned min32(unsigned x) { return ~max32(~x); }
#ifndef PIN
#define PIN(x) asm volatile("" : "+v"(x))
#endif
#define HOLD(x) asm volatile("" :: "s"(x))    // the scalar register pair of x stays in use until here
DI void lds_sync() { asm volatile("" ::: "memory"); SB(); ll_wait_ds(0); __builtin_amdgcn_s_barrier_signal(-1); __builtin_amdgcn_s_barrier_wait(-1); SB(); asm volatile("" ::: "memory"); }      // the LDS writes of this wave are done, then all waves meet. Global loads stay open
DI unsigned bfi(unsigned m, unsigned a, unsigned b) { return (a & m) | (b & ~m); }
// Byte i of 32 keys as 8 bit planes, r[0] = highest bit. Key 4 j + e is in byte 3 - e of the plane, bit 7 - j.
DI void planes(const unsigned* x, int i, unsigned* r) {
    const unsigned sel = (unsigned)(4 + i) << 24 | (unsigned)i << 16;
    UNROLL for (int j = 0; j < 8; ++j) r[j] = __builtin_amdgcn_perm(__builtin_amdgcn_perm(x[4 * j], x[4 * j + 1], sel), __builtin_amdgcn_perm(x[4 * j + 2], x[4 * j + 3], sel), 0x07060302u);
    auto step = [&](int s, unsigned m) AI { UNROLL for (int j = 0; j < 8; ++j) if (!(j & s)) { const unsigned a = r[j], b = r[j + s]; r[j] = bfi(m, a, b >> s); r[j + s] = bfi(m, a << s, b); } };
    step(4, 0xF0F0F0F0u); step(2, 0xCCCCCCCCu); step(1, 0xAAAAAAAAu);
}

template <int R = 4, bool RANKS_FIRST = false, class T> DI int compact(const Args& a, int row, int* tmp, int* ids, int w, int lane, T&& more_loads) {      // more_loads: loads that may arrive during the search
    constexpr int B = 2048, K = 16 * R, PW = R > 4 ? R / 4 : 1, W = K / 32;
    const int tid = 32 * w + lane, p0 = R >= 4 ? w * PW : w >> 1;                                          // p0: first plane of this wave
    int *const cnt16 = tmp + 16, *const few = tmp + 144, *const dump = tmp + 160;                          // tmp: 4 places per wave. cnt16: two times 16 counters x 4 waves. few: 4 x 4 places. dump: 128 places for unused stores
    using Meta = const int __attribute__((address_space(4)));
    const int req = ((Meta*)a.req)[row]; const bool prod = !RANKS_FIRST && a.prod;                         // prod: scores [rows, R x 2,048], else [R, rows, 2,048]
    // The own list first: the page table loads depend on it. Scores can be 4-byte aligned.
    // A base address per plane, in registers of its own (HOLD): an address register can be written again only when the loads before are translated, and that wait would block the wave.
    v4i lr[4]; v4u kr[K / 4], mr[4]; typedef v4u quad4 __attribute__((aligned(4))); using Word = const int __attribute__((address_space(1))); using Quad = const quad4 __attribute__((address_space(1)));
    auto plane = [&](int p) AI { return (Word*)rfl64((uint64_t)(a.scores + (int64_t)(prod ? row * R + p : p * a.rows + row) * B + (R == 2 ? (w & 1) * 1024 : 0))); };
    Word *const b_list = (Word*)rfl64((uint64_t)(a.local + (int64_t)row * B + w * 512)), *const b_own = (Word*)rfl64((uint64_t)(a.scores + (int64_t)(prod ? row * R + a.rank : a.rank * a.rows + row) * B + w * 512)); Word* b_all[PW]; UNROLL for (int p = 0; p < PW; ++p) b_all[p] = plane(p0 + p);
    UNROLL for (int j = 0; j < 4; ++j) lr[j] = (v4i)*(Quad*)(b_list + lane * 16 + 4 * j);
    SB();
    UNROLL for (int j = 0; j < K / 4; ++j) kr[j] = *(Quad*)(b_all[j >> 4] + lane * 4 + (j & 15) * 128);
    UNROLL for (int j = 0; j < 4; ++j) mr[j] = *(Quad*)(b_own + lane * 16 + 4 * j);
    SB(); more_loads(); SB();
    HOLD(b_list); HOLD(b_own); UNROLL for (int p = 0; p < PW; ++p) HOLD(b_all[p]);
    const unsigned sr = (unsigned)req < (unsigned)a.reqs ? req : 0;
    const bool active = (unsigned)req < (unsigned)a.reqs && (!a.seq || ((Meta*)a.seq)[sr] > 0);
    // Every lane reads a valid table entry, also for negative or unmapped ids. The wrapper checks reqs >= 1 and maxblocks >= 1.
    // An id without a page: record 0, or with drop no winner. Negative ids and rows without a valid request never win, so their places do not matter.
    const int* bt = a.pages + (int64_t)sr * a.btstride; int pg[16], in_page[16]; bool mapped[16];
    UNROLL for (int i = 0; i < 16; ++i) {
        const int id = lr[i >> 2][i & 3]; const unsigned x = id < 0 ? 0 : (unsigned)id;
        unsigned b = __umulhi(x, a.inv); b -= b * (unsigned)a.page > x;                                    // x / page: inv = ceil(2^32 / page) gives the quotient or one more
        mapped[i] = b < (unsigned)a.maxblocks; in_page[i] = (int)(x - b * (unsigned)a.page); PIN(in_page[i]); pg[i] = bt[mapped[i] ? b : 0];
    }
    SB();
    // ---- keys and their range ----
    unsigned x[K], my[16], lo[PW], hi;
    auto range = [&](bool fix) AI {
        unsigned l[PW][4], h[4]; UNROLL for (int c = 0; c < 4; ++c) { h[c] = 0u; UNROLL for (int p = 0; p < PW; ++p) l[p][c] = ~0u; }
        UNROLL for (int j = 0; j < K; ++j) { x[j] = fix ? no_nan(x[j]) : ukey(kr[j >> 2][j & 3]); l[j >> 6][j & 3] = umin(l[j >> 6][j & 3], x[j]); h[j & 3] = umax(h[j & 3], x[j]); }
        UNROLL for (int p = 0; p < PW; ++p) lo[p] = umin(umin(l[p][0], l[p][1]), umin(l[p][2], l[p][3]));
        hi = umax(umax(h[0], h[1]), umax(h[2], h[3]));
    };
    range(false); UNROLL for (int j = 0; j < 16; ++j) my[j] = ukey(mr[j >> 2][j & 3]);
    const bool odd = __builtin_amdgcn_ballot_w32(umin(lo[0], lo[PW - 1]) < U_LO || hi > U_HI) != 0;          // a NaN in this wave
    if (__builtin_expect(odd, 0)) range(true);
    { const v4i s = {(int)min32(lo[0]), PW > 1 ? (int)min32(lo[PW - 1]) : 0, (int)max32(hi), odd}; if (lane == 0) *(v4i*)(tmp + w * 4) = s; }
    lds_sync();
    unsigned v = tmp[lane & 15]; { const unsigned y = dppi<0x164>(v); v = R == 2 ? pick<0x33333333u>(umin(v, y), umax(v, y)) : umax(v, y); } v = umax(v, dppi<0x168>(v));      // R = 2: a plane is spread over two waves
    const unsigned least = PW > 1 ? umax(RL(v, 0), RL(v, 1)) : RL(v, 0), most = RL(v, 2); const bool nan = RL(v, 3) != 0, all = prod && nan;
    if (__builtin_expect(nan, 0)) UNROLL for (int j = 0; j < 16; ++j) my[j] = no_nan(my[j]);
    UNROLL for (int j = 0; j < 16; ++j) my[j] = lr[j >> 2][j & 3] < 0 ? 0u : my[j];                          // empty places of the list never win
    // x: distance to base, shifted to the top, 0 only below the smallest possible threshold. Keys are at least 1, so most > base and bits is 1 to 32.
    const unsigned base = all ? 0u : least - 1; const int sh = __builtin_clz(most - base), bits = 32 - sh;
    UNROLL for (int j = 0; j < K; ++j) x[j] = __builtin_elementwise_sub_sat(x[j], base) << sh;
    // ---- threshold th (its first bits) and the number of equal scores to take. ties: there are more equal scores than that ----
    unsigned th = 0, M[W]; int remain = B, known = 0; bool ties = true; UNROLL for (int i = 0; i < W; ++i) M[i] = ~0u;                            // M: keys that begin with the known bits, after the last bit those equal to the threshold
    // One round finds 4 bits. Every wave runs the same number of rounds. The counters alternate between two places, so that they are read before they are written again.
    auto round = [&](const unsigned (&r)[W][8], int h) AI {                                                // true: the search is over
        int c[16]; UNROLL for (int q = 0; q < 16; ++q) c[q] = 0;                                           // counter q: keys with the bits 15 - q
        UNROLL for (int i = 0; i < W; ++i) UNROLL for (int n = 0; n < 4; ++n) {
            const unsigned *p = r[i] + h, node = M[i] & (n & 2 ? p[0] : ~p[0]) & (n & 1 ? p[1] : ~p[1]);
            UNROLL for (int l = 0; l < 4; ++l) c[15 - 4 * n - l] += __builtin_popcount(node & (l & 2 ? p[2] : ~p[2]) & (l & 1 ? p[3] : ~p[3]));
        }
        int s[8]; UNROLL for (int q = 0; q < 8; ++q) s[q] = c[2 * q] | c[2 * q + 1] << 16;                  // sums over the lanes: lanes 2 q and 2 q + 1 get counter q
        UNROLL for (int q = 0; q < 4; ++q) s[q] = pick<0xffff0000u>(s[q + 4], s[q]) + swap16(pick<0xffff0000u>(s[q], s[q + 4]));
        UNROLL for (int q = 0; q < 2; ++q) s[q] = pick<0xff00ff00u>(s[q + 2], s[q]) + dppi<0x168>(pick<0xff00ff00u>(s[q], s[q + 2]));
        s[0] = pick<0xf0f0f0f0u>(s[1], s[0]) + dppi<0x164>(pick<0xf0f0f0f0u>(s[0], s[1]));
        { const int e = s[0] & 0xffff, o = (int)((unsigned)s[0] >> 16); s[0] = pick<0xccccccccu>(o, e) + dppi<0x162>(pick<0xccccccccu>(e, o)); }
        s[0] += dppi<0x161>(s[0]);
        int* const at = cnt16 + (known & 4) * 16 + (lane >> 1) * 4; if (!(lane & 1)) at[w] = s[0];
        lds_sync();
        const v4i g = *(const v4i*)at; const int sum = pick<0x55555555u>(g[0] + g[1] + g[2] + g[3], 0), up = scan32(sum, lane), f = __builtin_ctz(__builtin_amdgcn_ballot_w32(up >= remain) | 1u << 31);
        const int in = RL(sum, f); remain -= RL(up, f) - in; const unsigned q = 15 - (f >> 1); th = th << 4 | q; known += 4;      // in: keys with these bits, remain of them win
        if (in == remain) { ties = false; return true; }
        UNROLL for (int i = 0; i < W; ++i) UNROLL for (int b = 0; b < 4; ++b) M[i] &= r[i][h + b] ^ ((q >> (3 - b) & 1) - 1u);
        return known >= bits;
    };
    if (__builtin_expect(all, 0)) {                                                                       // with NaN in the row the packed path keeps every other score and the first NaN
        int n0 = 0; UNROLL for (int i = 0; i < W; ++i) { M[i] = 0; UNROLL for (int j = 0; j < 32; ++j) M[i] |= x[32 * i + j] == 1u << sh ? 1u << j : 0u; n0 += __builtin_popcount(M[i]); }
        n0 = total32(n0); if (lane == 0) few[w] = n0;
        lds_sync(); const int nn = RFL(few[0] + few[1] + few[2] + few[3]); remain = nn < B ? nn : B; th = 1u << sh; known = 32;
    } else _Pragma("clang loop unroll(disable)") for (int by = 3; by >= 0; --by) {
        unsigned r[W][8]; UNROLL for (int i = 0; i < W; ++i) planes(x + 32 * i, by, r[i]);
        if (round(r, 0)) break; if (round(r, 4)) break;
    }
    unsigned t = base + (th << (32 - known) >> sh);                                                       // known: 4 to 32
    if (ties) {                                                                                           // usual at contexts below 2,048 tokens (equal -inf), so this code stays inside the window of the code prefetch
        int prev = 0, eq = 0; UNROLL for (int i = 0; i < W; ++i) prev += __builtin_popcount(M[i] & (p0 + (i >> 1) < a.rank ? ~0u : 0u));      // equal scores of the planes in front
        prev = total32(prev); if (lane == 31) few[4 + w] = prev;
        UNROLL for (int i = 0; i < 16; ++i) eq += my[i] == t;
        const int sum = scan32(eq, lane); if (lane == 31) few[8 + w] = sum;
        lds_sync();
        const v4i f = *(const v4i*)(few + 4), g = *(const v4i*)(few + 8); int pos = f[0] + f[1] + f[2] + f[3] + sum - eq; UNROLL for (int j = 0; j < 3; ++j) pos += j < w ? g[j] : 0;
        UNROLL for (int i = 0; i < 16; ++i) { const bool tie = my[i] == t; my[i] += tie && pos < remain; pos += tie; }
        ++t;
    }
    // ---- winners of this rank, in the order of the list: my >= t, t is at least 1, places without a winner have 0 ----
    int slot[16]; UNROLL for (int i = 0; i < 16; ++i) { const uint64_t v = (uint64_t)(unsigned)pg[i] * (unsigned)a.phys + (unsigned)in_page[i]; slot[i] = mapped[i] & (v < (uint64_t)a.slots) ? (int)v : a.drop ? -1 : 0; }      // a negative page is a very large one here
    if (!active) UNROLL for (int i = 0; i < 16; ++i) my[i] = 0;
    if (a.drop) UNROLL for (int i = 0; i < 16; ++i) my[i] = slot[i] < 0 ? 0u : my[i];                      // the persistent stage leaves out keys without a page, after the choice among equal scores
    int cnt = 0; UNROLL for (int i = 0; i < 16; ++i) cnt += my[i] >= t;
    const int cum = scan32(cnt, lane); if (lane == 31) few[12 + w] = cum;
    lds_sync();
    int off = cum - cnt, n = 0; UNROLL for (int j = 0; j < 4; ++j) { const int x = few[12 + j]; off += j < w ? x : 0; n += x; }
    UNROLL for (int i = 0; i < 16; ++i) { const bool in = my[i] >= t; *(in ? ids + off : dump + tid) = slot[i]; off += in; }
    lds_sync();
    if (__builtin_expect(a.debug != nullptr, 0)) {
        if (tid == 0) a.debug[row * (B + 1)] = n;
        UNROLL for (int i = 0; i < 16; ++i) if (tid + i * 128 < n) a.debug[row * (B + 1) + 1 + tid + i * 128] = ids[tid + i * 128];
    }
    return RFL(n);
}
