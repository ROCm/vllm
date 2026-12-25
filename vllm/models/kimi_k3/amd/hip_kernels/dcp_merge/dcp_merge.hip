// Merge of the DCP top-k candidates for gfx1250: ids of the K = 2048 largest of R x 2048 packed int64 keys per row (score, then ~id), any order in the row, -1 for missing ones.
// One workgroup of 4 waves per row, 8*R loads of 512 bytes per wave, up to 24 in flight:
//   1. One wave takes its first 16 loads, spread over all R lists and issued before all others, as a sample of 1,024 keys. It gives a window of scores that holds the K-th key.
//   2. All waves: keys above the window go to the winners, keys inside to the band, both packed in LDS. One counter word per row hands out the places.
//   3. A histogram of the band gives the bin of the K-th key. Band keys above the bin are winners too, the at most 32 keys of the bin are ranked by comparison.
// The counts of 2. prove that the window was right. If not, or for more than 32 keys in the bin (equal scores) or fewer than K valid keys: `general` reads the row again and searches
// over all bits of the key. Losers go to a dump word per lane, because a change of EXEC costs about 10 clocks, and masks are handled in groups, because a scalar
// instruction waits about 20 clocks for a mask. No atomics on global memory, no polling.
#include "hk.h"
#include "code_pf.h"
#include "lines.h"
constexpr int K = 2048, NW = 4, S = 512, NI = 8;     // NB: band size, S: bins, NQ register banks of NI loads, NT steps
template<int NB> struct Layout { v2u key[K + NB + 32 * NW]; uint32_t h[S]; v4u par[32]; v2u bk[32]; uint32_t cnt, nb, pad[2]; };      // cnt: winners + (keys in the band << 16), nb: keys in bk
struct Args { const int64_t* x; int* out; int64_t stride, ostride; int rows, margin; uint64_t* dbg; };
#define TS(i) do { if (PART == 2 && l == 0 && w == 0) { CB(); a.dbg[(int64_t)row * 8 + (i)] = __builtin_readcyclecounter(); CB(); } } while (0)
DI int umin(int a, int b) { return (uint32_t)a < (uint32_t)b ? a : b; }
// Coarse ordering only. The packed raw high and low words are retained
// for exact final ranking, even if adding the bias rounds distinct scores
// to the same bin. The compressed key is monotone for every raw high word.
DI uint32_t coarse(uint32_t x,uint32_t anchor) {
    const uint32_t mask=(uint32_t)((int)x>>31);
    const uint32_t m=(uint32_t)umin((int)(x^mask),0x7f800000);
    return (__float_as_uint(__uint_as_float(m)+__uint_as_float(anchor))-anchor)^mask;
}
// Decompress sample endpoints into a proposed inclusive raw-score range.
// Rounding a boundary is safe. Count checks validate that the Kth key is
// in this interval, and a missed row takes the exact fallback.
DI uint32_t boundary(uint32_t x,uint32_t anchor) {
    const uint32_t mask=(uint32_t)((int)x>>31);
    const uint32_t m=(uint32_t)umin((int)(x^mask),0x7f800000u-anchor);
    return __float_as_uint(__uint_as_float(m+anchor)-__uint_as_float(anchor))^mask;
}
DI int wminu(int v) { v = umin(v, dpp<0x161>(v, v)); v = umin(v, dpp<0x162>(v, v)); v = umin(v, dpp<0x164>(v, v)); v = umin(v, dpp<0x168>(v, v)); return RFL(umin(v, xrow(v))); }
DI int sel(uint32_t m, int a, int b) { int r; asm("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(r) : "v"(b), "v"(a), "s"(m)); return r; }      // m ? a : b, never a branch
DI void add1(__shared__ uint32_t* p, uint32_t n) { __hip_atomic_fetch_add(p, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
// bin of h with the need-th entry, start: entries in the bins before it, in: its entries. False: fewer than need entries
struct Bin { int b, start, in; bool ok; };
DI Bin find(__shared__ uint32_t* h, int need, int l) {
    int c[17]; c[0] = 0; UNROLL for (int j = 0; j < 4; ++j) { const v4u q = *(v4u*)&h[l * 16 + j * 4]; UNROLL for (int k = 0; k < 4; ++k) c[j * 4 + k + 1] = (int)q[k]; }
    UNROLL for (int k = 1; k < 17; ++k) c[k] += c[k - 1];
    const int L = wscan(c[16], l) - c[16]; const uint32_t m = ballot(L < need && L + c[16] >= need); Bin r = {0, 0, 0, m != 0};
    int n = 0, sb = 0, eb = c[16]; UNROLL for (int k = 1; k < 16; ++k) { const bool lt = L + c[k] < need; n += lt; sb = lt ? c[k] : sb; } UNROLL for (int k = 15; k > 0; --k) eb = L + c[k] < need ? eb : c[k];
    const int hl = __builtin_ctz(m | 0x80000000u); r.b = hl * 16 + __builtin_amdgcn_readlane(n, hl); r.start = __builtin_amdgcn_readlane(L + sb, hl); r.in = __builtin_amdgcn_readlane(eb - sb, hl); return r;
}
DI void zero(__shared__ uint32_t* h, int l) { const v4u z = {0, 0, 0, 0}; UNROLL for (int j = 0; j < S / 128; ++j) *(v4u*)&h[j * 128 + l * 4] = z; }
DI int take(__shared__ uint32_t* p, int n) { int o; asm volatile("s_mov_b32 exec_lo, 1\n\tds_add_rtn_u32 %0, %1, %2\n\ts_mov_b32 exec_lo, -1\n\ts_wait_dscnt 0x0" : "=v"(o) : "v"(la(p)), "v"(n) : "memory"); return RFL(o); }      // the old value. The wait stands inside: the compiler does not see the load
#define HI(b, i) (b[(i) >> 1][((i) & 1) * 2 + 1])
#define LW(b, i) (b[(i) >> 1][((i) & 1) * 2])
// Exact threshold on (signed high word, unsigned low word). All 4 waves
// process 512*R keys each. No histogram updates or polling. Each step
// publishes one wave count and reads the four counts after a group barrier.
// Double buffering leaves one complete barrier between read and reuse.
DI int total4(v4u a) { return (a.x+a.y)+(a.z+a.w); }
DI int before4(v4u a, int w) {
    return (w>0 ? a.x : 0)+(w>1 ? a.y : 0)+(w>2 ? a.z : 0);
}
template<int R> DI void general(__shared__ Layout<(R==8 ? 4096 : 2048)>& s, const AS1 char* in0, int w, int l) {
    constexpr int V=8*R, N=2*V, PER=32*N;
    const AS1 v4u* const row=(const AS1 v4u*)in0+w*32+l;
    uint32_t cut=0, hi=0;
    v4u greater={0,0,0,0}, ge={PER,PER,PER,PER};
    // At entry to the ID phase, ge and greater are the counts >= and >
    // the exact score. Even a threshold word of zero retains correct counts.
    #pragma clang loop unroll(disable)
    for (int phase=0; phase<2; ++phase) {
        uint32_t word[N];
        UNROLL for(int i=0;i<V;++i) {
            const v4u b=row[i*(32*NW)];
            UNROLL for (int j=0;j<2;++j) {
                const uint32_t h=b[2*j+1]^0x80000000u;
                word[2*i+j]=phase==0 ? h : (h==hi && h!=0 ? b[2*j] : 0u);
            }
        }
        const v4u base=greater;
        cut=0;
        #pragma clang loop unroll(disable)
        for (int bit=31;bit>=0;--bit) {
            const uint32_t x=cut|(1u<<bit);
            int sum=0;
            UNROLL for (int i=0;i<N;++i) sum+=word[i]>=x;
            const int votes=wadd(sum), bank=4*(bit&1);
            if(l==0) s.h[bank+w]=(uint32_t)votes;
            bar();
            const v4u t=*(v4u*)&s.h[bank];
            const v4u count=base+(v4u){(uint32_t)RFL(t.x),(uint32_t)RFL(t.y),(uint32_t)RFL(t.z),(uint32_t)RFL(t.w)};
            if(total4(count)>=K) { cut=x; ge=count; }
            else greater=count;
        }
        if (phase==0) hi=cut;
    }
    // All strictly larger keys win. Equal keys receive the remaining slots
    // in wave order. If fewer than K are valid the threshold is (0,0)
    // and an invalid key contributes low=0, decoded as -1.
    int gt=before4(greater,w), eq=total4(greater)+before4(ge-greater,w);
    #pragma clang loop unroll(disable)
    for(int first=0;first<V;first+=NI) {
        v4u b[NI];
        UNROLL for(int i=0;i<NI;++i) b[i]=row[(first+i)*(32*NW)];
        UNROLL for(int i=0;i<2*NI;++i) {
            const uint32_t h=HI(b,i)^0x80000000u, id=h ? LW(b,i) : 0u;
            const uint32_t win=ballot(h>hi || (h==hi && id>cut)), tie=ballot(h==hi && id==cut);
            const int wi=mbc(win,gt), ti=mbc(tie,eq);
            const uint32_t keep=win|(tie&ballot(ti<K));
            st1(keep,la(s.key)+(uint32_t)sel(win,wi,ti)*8,id);
            gt+=bcnt(win); eq+=bcnt(tie);
        }
    }
}

// 4 vector-pairs per step. Changing rank count redistributes the pairs
// over rank and quarter. Over R steps each rank sees all four quarters.
template<int R> DI uint32_t tile(int t, int i) {
    int z=4*t+(i>>1);
    return (z%R)*16384+(i&1)*2048+((z/R+i)&3)*512;
}
template <int R, int PART> __global__ __launch_bounds__(NW * 32) __attribute__((amdgpu_waves_per_eu(R==8 ? 4 : R==4 ? 6 : 8))) void k_merge(Args a) {   // PART 1: memory side only, 2: with time stamps
    static_assert(R==2 || R==4 || R==8);
    constexpr int NB=R==8 ? 4096 : 2048, NT=R, NQ=R<3 ? R : 3;
    prefetch_code<line_counts[R==2 ? 0 : R==4 ? 1 : 2][PART]>();
    __shared__ __align__(256) Layout<NB> s;
    const int l = threadIdx.x & 31, w = RFL(threadIdx.x >> 5), row = (int)blockIdx.x, ws = (row ^ row >> 8) & (NW - 1); const uint32_t vo = l * 16;      // ws: the wave with the sample, not always on the same SIMD
    const AS1 char* in0 = (const AS1 char*)(a.x + (int64_t)row * a.stride); AS1 char* out = (AS1 char*)(a.out + (int64_t)row * a.ostride); asm volatile("" : "+s"(in0), "+s"(out));
    v4u b[NQ][NI]; uint32_t vi[4]; TS(0);
    // Spread the sample across the rank's 2048 candidates in groups of
    // 16. The same bijection serves every later pass. The ID is packed
    // in the low word and travels with its score.
    UNROLL for (int c=0; c<4; ++c)
        vi[c] = (uint32_t)((w ^ c)*128 + (l & 7)*16 + (l >> 3)*4096);
#define LD(t, i) *(const AS1 v4u*)(in0 + (uint64_t)vi[((i) * 3 + ((i) >> 2) + (t)) & 3] + tile<R>((t),(i)))
    if (w != ws) bar();                                                                    // the sample goes to the memory before everything else: the others start when its loads are out
    UNROLL for (int t = 0; t < 2; ++t) UNROLL for (int i = 0; i < NI; ++i) b[t][i] = LD(t, i);
    if (w == ws) bar();
    UNROLL for (int t = 2; t < NQ; ++t) UNROLL for (int i = 0; i < NI; ++i) b[t][i] = LD(t, i);
    if (PART == 1) {
        v4u x = {0, 0, 0, 0};
        UNROLL for (int t = 0; t < NT; ++t) { UNROLL for (int i = 0; i < NI; ++i) x ^= b[t % NQ][i]; if (t + NQ < NT) UNROLL for (int i = 0; i < NI; ++i) b[t % NQ][i] = LD(t + NQ, i); }
        UNROLL for (int e = 0; e < 4; ++e) *(AS1 v4ua*)(out + (uint64_t)vo + (uint32_t)((w * 4 + e) * 512)) = x; return;
    }
    // ---- 1. window from the sample ----
    if (w == ws) {
        zero(s.h, l); if (l == 0) { s.cnt = 0; s.nb = 0; } int mx = (int)HI(b[0], 0); uint32_t mu = ~0u;     // mu: smallest valid score, an invalid one becomes the largest unsigned number
        UNROLL for (int t = 0; t < 2; ++t) UNROLL for (int i = 0; i < 2 * NI; ++i) { mx = imax(mx, (int)HI(b[t], i)); mu = (uint32_t)umin((int)mu, (int)(HI(b[t], i) + 0x7fffffffu)); }
        const uint32_t raw_max=(uint32_t)wmax(mx), raw_min=(uint32_t)wminu((int)mu)-0x7fffffffu;
        // Bias by a power of two near the largest absolute sampled score.
        // A subnormal sample uses the smallest normal power of two.
        const bool fold=(int)raw_min<0 && raw_max!=0x80000000u;
        const uint32_t peak=(uint32_t)imax((int)raw_max,(int)~raw_min);
        const uint32_t anchor=fold ? (((uint32_t)umin((int)peak,0x7e000000)&0x7f800000u)+0x00800000u) : 0u;
        const uint32_t MX=fold ? coarse(raw_max,anchor) : raw_max;
        const uint32_t MN=fold ? coarse(raw_min,anchor) : raw_min;
        const int span=imax(0,24-__builtin_clz((MX-MN)|1u));
        const int s1=(!fold && (int)MX>0 && MN==0) ? imin(span,18) : span;
        UNROLL for(int t=0;t<2;++t) UNROLL for(int i=0;i<2*NI;++i) {
            const uint32_t raw=HI(b[t],i);
            const uint32_t ordered=fold ? coarse(raw,anchor) : raw;
            add1(&s.h[umin((int)((MX-ordered)>>s1),256+l)],1);
        }
        CB(); ll_wait_ds(0); CB(); const v4u p = *(v4u*)&s.h[l * 8], q = *(v4u*)&s.h[l * 8 + 4]; int c[8] = {(int)p.x, (int)p.y, (int)p.z, (int)p.w, (int)q.x, (int)q.y, (int)q.z, (int)q.w}; UNROLL for (int k = 1; k < 8; ++k) c[k] += c[k - 1];
        const int L = wscan(c[7], l) - c[7]; uint32_t m1[8], m2[8]; UNROLL for (int k = 0; k < 8; ++k) { m1[k] = ballot(L + c[k] < 1024 / R - a.margin); m2[k] = ballot(L + c[k] < 1024 / R + a.margin); } SB();
        int b1 = 0, b2 = 0; UNROLL for (int k = 0; k < 8; ++k) { b1 += bcnt(m1[k]); b2 += bcnt(m2[k]); } b2 = imin(b2, 255);                                 // bins of these two ranks
        const uint32_t nw = (uint32_t)(b2 + 1 - b1); int k = __builtin_clz(nw | 1u) - 23; k -= (nw << imax(k, 0)) > S - 64 ? 1 : 0; const int sh = imax(s1 - k, 0);         // nw << k <= 448
        const uint32_t d1 = (uint32_t)b1 << s1, d2 = ((uint32_t)b2 << s1) + ((1u << s1) - 1u), dm = MX - 0x80000001u;     // distances of the window ends from MX, dm: of the smallest valid score
        const bool bad=raw_max==0x80000000u || b1>255 || sh>22;
        const uint32_t upper=MX-d1, lower=MX-(d2<dm ? d2 : dm);
        const uint32_t ht=fold ? boundary(upper,anchor) : upper;
        const uint32_t lo=fold ? boundary(lower,anchor) : lower;
        s.par[l]=(v4u){ht,lo,(uint32_t)sh,(uint32_t)bad | anchor};
    }
    bar(); TS(1);
    // ---- 2. winners and band ----
    const v4u pr = s.par[l], z = {0, 0, 0, 0}; const int ht = (int)pr.x, lo = (int)pr.y, d = K + NB + w * 32 + l; *(v4u*)&s.h[w * 128 + l * 4] = z;      // d: my dump word
    UNROLL for (int t = 0; t < NT; ++t) {
        const v4u* const g = b[t % NQ]; uint32_t m1[2 * NI], m2[2 * NI]; int o1[2 * NI], o2[2 * NI];
        UNROLL for (int i = 0; i < 2 * NI; ++i) { m1[i] = ballot((int)HI(g, i) > ht); m2[i] = ballot((int)HI(g, i) >= lo); } SB();
        int n1 = 0, n2 = 0; UNROLL for (int i = 0; i < 2 * NI; ++i) { m2[i] &= ~m1[i]; o1[i] = n1; o2[i] = n2; n1 += bcnt(m1[i]); n2 += bcnt(m2[i]); } SB();
        const uint32_t o = (uint32_t)take(&s.cnt, n1 + (n2 << 16)); const int p1 = (int)(o & 0xffffu), p2 = (int)(o >> 16);
        if (p1 + n1 < K && p2 + n2 <= NB) {                                                   // else the row goes the general way
            UNROLL for (int i = 0; i < 2 * NI; ++i) { o1[i] += p1; o2[i] += p2 + K; } SB();
            UNROLL for (int e = 0; e < 2 * NI; e += 8) { int q[8]; UNROLL for (int i = 0; i < 8; ++i) q[i] = sel(m1[e + i], mbc(m1[e + i], o1[e + i]), sel(m2[e + i], mbc(m2[e + i], o2[e + i]), d)); SB();
                UNROLL for (int i = 0; i < 8; ++i) s.key[q[i]] = (v2u){LW(g, e + i), HI(g, e + i)}; SB(); }
        }
        if (t + NQ < NT) UNROLL for (int i = 0; i < NI; ++i) b[t % NQ][i] = LD(t + NQ, i);
    }
    bar(); TS(2);
    // ---- 3. histogram of the band, row r of it to wave r & 3 ----
    const uint32_t cn = RFL(s.cnt); const int n1 = (int)(cn & 0xffffu), n2 = (int)(cn >> 16), sh = RFL(pr.z), nr = (n2 + 31) >> 5; const uint32_t anchor=RFL(pr.w)&~1u; const bool fold=anchor!=0; bool slow=(RFL(pr.w)&1u)!=0 || n1 >= K || n2 > NB || n1 + n2 < K;
    int won = 0, in = 0, need = 0;
    if (!slow) {
        constexpr int NR = NB / 32 / NW; v2u e[NR]; uint32_t x[NR]; const uint32_t pad = (uint32_t)(S - 64 + l) << sh;                        // pad: bins that are never reached
        UNROLL for (int r = 0; r < NR; r += 4) if (r * NW < nr) UNROLL for (int j = r; j < r + 4; ++j) e[j] = s.key[K + imin((j * NW + w) * 32 + l, n2 - 1)];
        const uint32_t top=coarse((uint32_t)ht,anchor);
        UNROLL for(int r=0;r<NR;r+=4) if(r*NW<nr) UNROLL for(int j=r;j<r+4;++j) {
            const int lim=n2-(j*NW+w)*32;
            const uint32_t high=e[j].y;
            const uint32_t dist=fold ? (uint32_t)umin((int)(top-coarse(high,anchor)),(int)(447u<<sh))
                                     : (uint32_t)ht-high;
            x[j]=(uint32_t)sel(ballot(l<lim),(int)dist,(int)pad);
            add1(&s.h[x[j]>>sh],1);
        }
        bar(); if (w == (ws ^ 2)) { const Bin p = find(s.h, K - n1, l); s.par[l] = (v4u){(uint32_t)p.b, (uint32_t)p.start, (uint32_t)p.in, 0u}; } bar();
        const v4u g = s.par[l]; const Bin p = {RFL(g.x), RFL(g.y), RFL(g.z), true}; const uint32_t xb = (uint32_t)p.b << sh, xe = xb + ((1u << sh) - 1u); slow = p.in > 32;
        if (!slow) {
            // Limit live masks to sixteen rounds, including DCP8.
            UNROLL for (int start = 0; start < NR; start += 16) if (start * NW < nr) {
                uint32_t m1[NR], m2[NR], any = 0; int o[NR], n = 0; UNROLL for (int r = start; r < start+16; r += 4) if (r * NW < nr) UNROLL for (int j = r; j < r + 4; ++j) { m1[j] = ballot(x[j] < xb); m2[j] = ballot(x[j] <= xe); } SB();
                UNROLL for (int r = start; r < start+16; r += 4) if (r * NW < nr) UNROLL for (int j = r; j < r + 4; ++j) { o[j] = n; n += bcnt(m1[j]); m2[j] &= ~m1[j]; any |= m2[j]; } SB();
                const int o0 = take(&s.cnt, n) & 0xffff;
                UNROLL for (int r = start; r < start+16; r += 4) if (r * NW < nr) { int q[4]; UNROLL for (int j = 0; j < 4; ++j) q[j] = sel(m1[r + j], mbc(m1[r + j], o[r + j] + o0), d); UNROLL for (int j = 0; j < 4; ++j) s.key[q[j]].x = e[r + j].x; }
                if (any) UNROLL for (int j = start; j < start+16; ++j) if (j * NW < nr && m2[j]) { const int i = take(&s.nb, bcnt(m2[j])); st2(m2[j], la(s.bk) + ((uint32_t)mbc(m2[j], i) & 31) * 8, (v2u){e[j].x, 0x7fffffffu - e[j].y}); }
                SB();
            }
        }
        won = n1 + p.start; in = p.in; need = K - won;
    }
    if (slow) {
        bar(); // retire every earlier histogram and winner access before reuse
        general<R>(s,in0,w,l);
        won=K; in=need=0;
    }
    bar();
    if (PART == 2 && l == 0 && w == 0) { a.dbg[(int64_t)row * 8 + 4] = slow; a.dbg[(int64_t)row * 8 + 5] = (uint64_t)n1; a.dbg[(int64_t)row * 8 + 6] = (uint64_t)n2; a.dbg[(int64_t)row * 8 + 7] = (uint64_t)in; }
    // ---- 4. the last wave ranks the last bin, every wave writes its part ----
    if (w == NW - 1 && in > 0 && need > 0) {
        const v2u r = s.bk[imin(l, in - 1)]; int rk = 0; const int n = imin(in, 32);                        // y: distance from above, small is better
        for (int i = 0; i < n; ++i) { const uint32_t kl = (uint32_t)__builtin_amdgcn_readlane((int)r.x, i), kh = (uint32_t)__builtin_amdgcn_readlane((int)r.y, i); rk += kh < r.y || (kh == r.y && (kl > r.x || (kl == r.x && i < l))) ? 1 : 0; }
        st1(ballot(l < n && rk < need), la(s.key) + (uint32_t)((won + rk) & (K - 1)) * 8, r.x);
    }
    // Only x is defined for winners inserted in the second pass.
    v4u o[4]; CB(); ll_wait_ds(0);
    UNROLL for (int j = 0; j < 4; ++j) UNROLL for (int c = 0; c < 4; ++c)
        o[j][c] = ~s.key[(w * 4 + j) * 128 + l * 4 + c].x;
    UNROLL for (int j = 0; j < 4; ++j) *(AS1 v4ua*)(out + (uint64_t)vo + (uint32_t)((w * 4 + j) * 512)) = o[j];
    TS(3);
}

template<int R> static void submit(int part, const Args* a, hipStream_t st) {
    const dim3 g(a->rows), b(NW*32);
    if (part==1) k_merge<R,1><<<g,b,0,st>>>(*a);
    else if (part==2) k_merge<R,2><<<g,b,0,st>>>(*a);
    else k_merge<R,0><<<g,b,0,st>>>(*a);
}
// Low byte selects production / memory / timestamps. Preserve selectors
// 0,1,2 for DCP4. Do not infer width from a potentially padded stride.
extern "C" void launch_merge(int selector, const Args* a, hipStream_t st) {
    const int ranks=selector<256 ? 4 : selector>>8, part=selector&255;
    if (a->rows<=0 || part>2 || (part==2 && a->dbg==nullptr)) return;
    switch (ranks) {
        case 2: submit<2>(part,a,st); break;
        case 4: submit<4>(part,a,st); break;
        case 8: submit<8>(part,a,st); break;
    }
}
