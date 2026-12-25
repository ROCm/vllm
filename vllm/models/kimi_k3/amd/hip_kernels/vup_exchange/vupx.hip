// W_UV of all gathered heads and the DCP exchange in one launch (gfx1250, DCP4 or DCP8, 24 or 12 heads per rank, 512 -> 128).
//   v = o[m, h] @ W_UV[h] for every head on this rank's KV shard. Foreign heads go to their owner, the local heads are merged over all shards by their LSE.
// Job = one head x 128 rows, one workgroup of 4 waves, wave = 32 rows x 128 columns = one message: 8 KB of values and one line with 32 LSEs.
//
// No deadlock: job = group ID, the same list on every rank, and the receive job of (head, rows) stands behind the send jobs of the same (head, rows). Sends never wait. Groups start in the order
// of their IDs in every part of the GPU, so the unfinished job with the lowest number of all ranks is always running. A wait also ends after `limit` ticks of the steady clock: the rows become
// NaN, *fail is set for the host, and all later waits of this process end at once.
//
// Call number: `state` counts the groups that have read it, normalized to 2^16 per launch (group 0 adds the rest). While a group of launch k has not added its part, state >> 16 is k.
// So a launch needs no argument that changes, and replays of a captured graph work.
//
// Inbox: [2 buffers][R-1 senders][local heads][qb blocks of 32 rows], a fixed place for a (head, block) whatever M is. The parity of the call number picks the buffer. Empty = all bits set in every
// dword, a value never has this pattern. The reader sets a message back to empty after it has read it. A sender writes call k + 2 only when its call k + 1 is over. For that it had a message of
// call k + 1 from the reader, which the reader sends after its call k is over. All launches of one inbox must run one after the other in one stream, in the same order on all ranks.
#include "tdm.h"
#include <cstring>
typedef __bf16 v8b __attribute__((ext_vector_type(8)));
typedef __bf16 v16b __attribute__((ext_vector_type(16)));
typedef short v8s __attribute__((ext_vector_type(8)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));
#define SB() __builtin_amdgcn_sched_barrier(0)
#define UNROLL _Pragma("clang loop unroll(full)")
#ifndef PRELSE
#define PRELSE 1                                                                                          // the first look at the LSE lines of the peers goes out before the last products
#endif
#ifndef ORDER
#define ORDER 1                                                                                           // the receive job takes another place in every pair of 4 jobs: group IDs go round the 8 chiplets, so all of them get the same number
#endif
#include "code_pf.h"
#include "lines.h"
constexpr int MSG = 8192, SYS = 24, MAXQB = 256;                                                 // SYS: scope:SCOPE_SYS
struct Args {
    const char *o, *wuv; const float* lse; char* out; const int *seq, *qsl; uint32_t *state, *fail; char* b[8];
    int64_t o_sb, o_sh, l_sb, l_sh, limit;                                                                // strides in elements, limit in ticks of the steady clock
    int M, rank, nseq, lag, jobs, loop, qb, heads;                                                               // qb: blocks of 32 rows that the inbox holds per head
};
__device__ uint32_t vx_gave_up = 0;
template <int PI, int CP> DI void tdm2dz(uint32_t lds, uint64_t ga, uint32_t rowb, uint32_t rows, uint32_t stride, uint32_t nrow) {   // rows >= nrow are zero filled without a fetch
    v4i g0 = {1, (int)lds, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))};
    v8i g1 = {g1w0<PI>(), (int)(rowb << 16), (int)((rowb >> 16) | (nrow << 16)), (int)((nrow >> 16) | (rowb << 16)), (int)rows, (int)stride, 1 << 16, 0};
    v4i z = {0, 0, 0, 0}; v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(g0, g1, z, z, z8, CP);
}
DI v4i ld16(uint32_t a) { return *(AS3 v4i*)a; }
DI v16b cat2(v8b a, v8b b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }
DI v8b tr16(uint32_t a) { return (v8b)__builtin_amdgcn_ds_load_tr16_b128_v8i16((AS3 v8s*)a); }           // 8 lanes, 8 rows of 8 halves: lane i gets column i
DI float lse_ok(float v) { return (v != v || v == __builtin_inff()) ? -__builtin_inff() : v; }
DI void barrier() { SB(); __builtin_amdgcn_s_barrier_signal(-1); __builtin_amdgcn_s_barrier_wait(-1); SB(); }

// KC: K values per chunk, NS: chunks in the LDS ring, RB: row blocks of 16 that a receiver handles at a time (1: fewer registers, 2: one round trip less)
constexpr int PW = 272;
template <int KC, int NS> constexpr int lds_bytes() { return NS * (128 * (KC * 2 + 16) + KC * PW) + 256; }
template <int R, int KC, int NS, int RB, int CJ> DI void body(const Args& a, const uint32_t L) {
    constexpr int S=R-1;
    static_assert((R==4 || R==8) && (CJ==4 || CJ==8));
    const int HL=a.heads;
    constexpr int NC = 512 / KC, PA = KC * 2 + 16, AB = 128 * PA, SLOT = AB + KC * PW, TK = NS * SLOT;
    constexpr int PIA = KC == 128 ? 5 : 4; static_assert(KC == 128 || KC == 64); static_assert(lds_bytes<KC, NS>() <= 327680);
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1");
    const int w = RFL(threadIdx.x >> 5), lane = threadIdx.x & 31, l15 = lane & 15, lhi = lane >> 4; const float ninf = -__builtin_inff();
    const int t = blockIdx.x, M = a.M, rank = a.rank, nb = (M + 127) >> 7, G = HL * nb, lag = a.lag;
    bool recv = false; int g, d = 0;
    // S senders per g. The middle region overlaps g's receiver with
    // sends for g+lag. Even at lag 1 every dependency has a lower ID.
    if (t < S * lag) { g = t / S; d = t - S * g; }
    else {
        const int u = t - S * lag, mid = R * (G - lag);
        if (u < mid) {
            g = u / R;
            const int rotate = R == 4 ? g >> 1 : g;
            d = (ORDER ? u - rotate - 1 : u) & (R-1);
            recv = d == S;
            if (!recv) g += lag;
        } else { recv = true; g = G - lag + (u - mid); }
    }
    const int hl = g / nb, b = g - hl * nb, peer = (rank + 1 + d) & (R-1), h = (recv ? rank : peer) * HL + hl, m0 = b * 128 + w * 32;
    const int left = M - m0, nrow = left < 0 ? 0 : left > 32 ? 32 : left;
    // ---- loads ----
    const int lr = nrow ? m0 : 0, ln = nrow ? nrow : 1;                                                    // a wave without rows loads row 0 and ignores it
    const uint64_t oa = rfl64((uint64_t)a.o + (uint64_t)(((int64_t)lr * a.o_sb + (int64_t)h * a.o_sh) * 2)), wa = rfl64((uint64_t)a.wuv + (uint64_t)h * (512 * 256) + w * (KC / 4) * 256);
    int issued = 0;
    auto issue = [&](int c) { const uint32_t s = RFL(L + (c % NS) * SLOT);
        tdm2dz<PIA, 0>(RFL(s + w * 32 * PA), oa + c * (KC * 2), KC * 2, 32, (uint32_t)a.o_sb * 2, ln);
        tdm2d<5, 0>(RFL(s + AB + w * (KC / 4) * PW), wa + c * (KC * 256), 256, KC / 4, 256); issued += 2; };
    UNROLL for (int c = 0; c < NS && c < NC; ++c) issue(c);
    // ---- the call number: one lane reads it, everybody has it after the first barrier ----
    if (w == 0) {                                                                                          // an atomic addition of 0, hidden from the compiler: it would make a load of it, and that could hit an old value in a cache
        uint32_t none = 0; asm volatile("" : "+s"(none)); if (lane == 0) *(AS3 uint32_t*)(L + TK) = __scoped_atomic_fetch_add(a.state, none, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); SB(); ll_wait_ds(0); }
    // ---- LSE of rows m0 + l15 and m0 + 16 + l15, -inf for a request without keys on this rank ----
    float ls[2]; bool val[2];
    UNROLL for (int i = 0; i < 2; ++i) { const int r = i * 16 + l15; val[i] = r < nrow; ls[i] = lse_ok(a.lse[(int64_t)(lr + (val[i] ? r : 0)) * a.l_sb + (int64_t)h * a.l_sh]); }
    if (a.qsl != nullptr) {
        const int n = a.nseq;
        const int last = n > 0 ? RFL(a.qsl[n]) : 0;
        UNROLL for (int i = 0; i < 2; ++i) if (m0 + i * 16 + l15 >= last) ls[i] = ninf;
        // Nondecreasing row boundaries, repeated starts allowed. Limit the
        // inner walk to empty shards intersecting these 32 rows.
        #pragma clang loop unroll(disable)
        for (int first=0; first<n; first+=32) {
            const int s=first+lane, j=s<n ? s : n-1;
            const int begin=a.qsl[j], end=a.qsl[j+1];
            unsigned z=__builtin_amdgcn_ballot_w32(s<n && a.seq[j]==0 && begin<end && begin<m0+32 && end>m0);
            while (z) {
                int b=__builtin_ctz(z); z&=z-1;
                int q0=__builtin_amdgcn_readlane(begin,b), q1=__builtin_amdgcn_readlane(end,b);
                UNROLL for (int i=0;i<2;++i) {
                    const int m=m0+i*16+l15;
                    if (m>=q0 && m<q1) ls[i]=ninf;
                }
            }
            if (__builtin_amdgcn_readlane(end,31)>=m0+32) break;
        }
    }
    UNROLL for (int i = 0; i < 2; ++i) if (!val[i]) ls[i] = ninf;
    // ---- the inbox of the reader: one descriptor, the place goes into the offset ----
    const int64_t SIDE = (int64_t)HL * a.qb * MSG; const uint32_t LOFF = (uint32_t)(2 * S * SIDE), LSIDE = (uint32_t)(SIDE >> 6), q = (uint32_t)(hl * a.qb + (m0 >> 5));
    const int idx = a.loop ? d : (rank - peer - 1) & (R-1);
    const auto box = __builtin_amdgcn_make_buffer_rsrc((void*)rfl64((uint64_t)a.b[recv || a.loop ? rank : peer]), 0, 0x7fffffffu, 0);
    uint32_t dat[S], lin[S], e[S][2]; int buf = 0; const uint32_t lp = lane * 16;
    auto places = [&](int p, int k) { const uint32_t s = buf * S + p; dat[k] = RFL(s * (uint32_t)SIDE + q * MSG) + lp; lin[k] = RFL(LOFF + s * LSIDE + q * 128); };
    auto look = [&]() { UNROLL for (int p = 0; p < S; ++p) UNROLL for (int i = 0; i < 2; ++i) e[p][i] = (uint32_t)__builtin_amdgcn_raw_buffer_load_b32(box, lin[p] + (i * 16 + l15) * 4, 0, SYS); };
    // ---- 32 x 128 = (32 x 512) @ (512 x 128) ----
    v8f acc[2][8]; UNROLL for (int i = 0; i < 2; ++i) UNROLL for (int j = 0; j < 8; ++j) acc[i][j] = (v8f)(0.f);
    UNROLL for (int c = 0; c < NC; ++c) {
        SB(); twait(issued - 2 * (c + 1));
        barrier();                                                                                         // chunk c is in LDS, all waves are done with chunk c - 1
        if (c >= 1 && c - 1 + NS < NC) issue(c - 1 + NS);
        if (c == 0) {
            buf = RFL(*(AS3 uint32_t*)(L + TK)) >> 16 & 1;
            if (w == 0 && lane == 0) __scoped_atomic_fetch_add(a.state, t ? 1u : 65537u - (uint32_t)a.jobs, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if (recv) UNROLL for (int p = 0; p < S; ++p) places(p, p); else places(idx, 0);
        }
        if (PRELSE && c == NC - 1 && recv) look();
        const uint32_t s = L + (c % NS) * SLOT;
        if (nrow > 0) UNROLL for (int k = 0; k < KC / 32; ++k) {
            v16b x[2], y[8];
            UNROLL for (int i = 0; i < 2; ++i) { const uint32_t p = s + (w * 32 + i * 16 + l15) * PA + lhi * 32 + k * 64; x[i] = cat2((v8b)ld16(p), (v8b)ld16(p + 16)); }
            UNROLL for (int j = 0; j < 8; ++j) { const uint32_t p = s + AB + (lhi * 16 + (lane & 7)) * PW + ((lane >> 3) & 1) * 16 + k * 32 * PW + j * 32; y[j] = cat2(tr16(p), tr16(p + 8 * PW)); }
            UNROLL for (int i = 0; i < 2; ++i) UNROLL for (int j = 0; j < 8; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, y[j], 0, x[i], 0, acc[i][j], false, false);
        }
        SB(); ll_wait_ds(0);
    }
    if (nrow == 0) return;
    if (!recv) {
        // ---- send: all values first, then all stores ----
        v4u v[2][8];
        UNROLL for (int i = 0; i < 2; ++i) { const uint32_t lim = ls[i] == ninf ? 0u : 0xfffffffeu;       // no weight: zeros, whatever o holds. Else never the empty pattern
            UNROLL for (int j = 0; j < 8; ++j) { v8b z; UNROLL for (int c = 0; c < 8; ++c) z[c] = (__bf16)acc[i][j][c]; v[i][j] = __builtin_elementwise_min((v4u)z, (v4u)(lim)); } }
        const uint32_t le = __float_as_uint(lhi ? ls[1] : ls[0]); SB();
        UNROLL for (int i = 0; i < 2; ++i) UNROLL for (int j = 0; j < 8; ++j) __builtin_amdgcn_raw_buffer_store_b128(v[i][j], box, dat[0] + (i * 8 + j) * 512, 0, SYS);
        __builtin_amdgcn_raw_buffer_store_b32(le, box, lin[0] + lane * 4, 0, SYS);                        // last: a reader looks at this line until it is there
        return;
    }
    // ---- receive: wait for the LSE lines, then read the values. Both are checked, no order between them is assumed ----
    uint32_t trips = 0; uint64_t t0 = 0; bool lost = false;
    auto over = [&]() { asm volatile("" ::: "memory"); if ((++trips & 255) == 0) {                         // now and then: is the time up, or did another job give up ?
            const uint64_t now = __builtin_readsteadycounter(); if (t0 == 0) t0 = now;
            lost = trips >= (1u << 29) || now - t0 > (uint64_t)a.limit || RFL(__scoped_atomic_load_n(&vx_gave_up, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)) != 0; }
        return lost; };
    if (!PRELSE) look();
    for (;;) { uint32_t mx = 0; UNROLL for (int p = 0; p < S; ++p) UNROLL for (int i = 0; i < 2; ++i) mx = mx > e[p][i] ? mx : e[p][i];
        if (__builtin_amdgcn_ballot_w32(mx == 0xffffffffu) == 0 || over()) break; look(); SB(); }
    const auto ro = __builtin_amdgcn_make_buffer_rsrc((void*)rfl64((uint64_t)a.out + (uint64_t)((int64_t)m0 * (HL * 128) + hl * 128) * 2), 0, 0x7fffffffu, 0);
    const v4u ff = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    UNROLL for (int i0=0; i0<2; i0+=RB) {
        // As in the DCP4 kernel the local product remains FP32. Peer
        // products arrive as BF16, combined in ascending inbox order.
        float f[RB][R];
        UNROLL for (int i=0; i<RB; ++i) {
            f[i][0]=ls[i0+i];
            float mx=f[i][0];
            UNROLL for (int p=0; p<S; ++p) {
                f[i][p+1]=__uint_as_float(e[p][i0+i]);
                mx=__builtin_fmaxf(mx,f[i][p+1]);
            }
            if (mx==ninf) mx=0.f;
            float sum=0.f;
            UNROLL for (int p=0; p<R; ++p) {
                f[i][p]=expf(f[i][p]-mx);
                sum+=f[i][p];
            }
            const float inv=sum>0.f ? 1.f/sum : 0.f;
            UNROLL for (int p=0; p<R; ++p) f[i][p]*=inv;
        }
        UNROLL for (int j0=0; j0<8; j0+=CJ) {
            v4u r[S][RB][CJ], y[RB][CJ];
            #pragma clang loop unroll(disable)
            for (;;) {
                asm volatile("" ::: "memory");
                UNROLL for (int p=0;p<S;++p) UNROLL for(int i=0;i<RB;++i) UNROLL for(int j=0;j<CJ;++j)
                    r[p][i][j]=__builtin_amdgcn_raw_buffer_load_b128(box,dat[p]+((i0+i)*8+j0+j)*512,0,SYS);
                SB();
                uint32_t mx=0;
                UNROLL for (int p=0;p<S;++p) UNROLL for(int i=0;i<RB;++i) UNROLL for(int j=0;j<CJ;++j)
                    UNROLL for(int c=0;c<4;++c) mx=__builtin_elementwise_max(mx,r[p][i][j][c]);
                if (!__builtin_amdgcn_ballot_w32(mx==0xffffffffu) || lost || over()) break;
            }
            SB();
            UNROLL for (int i=0;i<RB;++i) UNROLL for(int j=0;j<CJ;++j) {
                v8f z;
                UNROLL for (int c=0;c<8;++c) {
                    const float x=f[i][0]==0.f ? 0.f : acc[i0+i][j0+j][c];
                    z[c]=__builtin_fmaf(x,f[i][0],lost ? __builtin_nanf("") : 0.f);
                }
                UNROLL for (int p=0;p<S;++p) {
                    const float weight=f[i][p+1];
                    const v8b a=(v8b)(r[p][i][j] & (v4u)(weight==0.f ? 0u : ~0u));
                    UNROLL for(int c=0;c<8;++c) z[c]=__builtin_fmaf((float)a[c],weight,z[c]);
                }
                v8b b;
                UNROLL for(int c=0;c<8;++c) b[c]=(__bf16)z[c];
                y[i][j]=(v4u)b;
            }
            SB();
            UNROLL for(int i=0;i<RB;++i) {
                const int row=(i0+i)*16+l15;
                if (row<nrow) UNROLL for(int j=0;j<CJ;++j)
                    __builtin_amdgcn_raw_buffer_store_b128(y[i][j],ro,row*(HL*256)+lhi*16+(j0+j)*32,0,0);
            }
            SB();
            UNROLL for(int p=0;p<S;++p) UNROLL for(int i=0;i<RB;++i) UNROLL for(int j=0;j<CJ;++j)
                __builtin_amdgcn_raw_buffer_store_b128(ff,box,dat[p]+((i0+i)*8+j0+j)*512,0,SYS);
            SB();
        }
    }
    UNROLL for (int p = 0; p < S; ++p) __builtin_amdgcn_raw_buffer_store_b32(0xffffffffu, box, lin[p] + lane * 4, 0, SYS);
    if (lost && lane == 0) { __scoped_atomic_fetch_add(&vx_gave_up, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE); __scoped_atomic_store_n(a.fail, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM); }
}
#define KERNEL(name, R, KC, NS, RB, CJ, NV, IX) __global__ __launch_bounds__(128) __attribute__((amdgpu_num_vgpr(NV))) void name(Args a) { __shared__ __align__(256) char lds[lds_bytes<KC, NS>()]; prefetch_code<lines[IX]>(); body<R, KC, NS, RB, CJ>(a, (uint32_t)(uintptr_t)(AS3 char*)lds); }
KERNEL(k_v0,4,128,4,2,8,1024,0)
KERNEL(k_v1,4,128,2,2,8,512,1)
KERNEL(k_v2,4,64,3,1,8,336,2)
KERNEL(k_v3,8,128,4,2,8,1024,3)
KERNEL(k_v4,8,128,2,1,8,512,4)
KERNEL(k_v5,8,64,3,1,4,336,5)
#define EXP extern "C" __attribute__((visibility("default")))
EXP int64_t vx_bytes_ex(int qb, int ranks, int heads) {
    if (qb<4 || qb>MAXQB || !((ranks==4 && (heads==12 || heads==24)) || (ranks==8 && heads==12))) return -1;
    return (int64_t)2 * (ranks-1) * heads * qb * (MSG+128);
}
EXP int64_t vx_bytes(int qb) { return vx_bytes_ex(qb,4,24); }
EXP int vx_alloc(void** p, int64_t n, int uncached) { *p = nullptr; return uncached ? hipExtMallocWithFlags(p, n, hipDeviceMallocUncached) : hipMalloc(p, n); }
EXP int vx_free(void* p) { return hipFree(p); }
EXP int vx_host_word(void** host, void** dev) { *host = *dev = nullptr; int e = hipHostMalloc(host, 64, hipHostMallocCoherent | hipHostMallocMapped); if (e) return e; memset(*host, 0, 64); return hipHostGetDevicePointer(dev, *host, 0); }
EXP int vx_host_free(void* p) { return hipHostFree(p); }
EXP int vx_handle(void* p, void* h64) { return hipIpcGetMemHandle((hipIpcMemHandle_t*)h64, p); }
EXP int vx_open(void** p, const void* h64) { *p = nullptr; hipIpcMemHandle_t h; memcpy(&h, h64, sizeof(h)); return hipIpcOpenMemHandle(p, h, hipIpcMemLazyEnablePeerAccess); }
EXP int vx_close(void* p) { return hipIpcCloseMemHandle(p); }
EXP int vx_reset_ex(void* inbox, uint32_t* state, int qb, int ranks, int heads) {
    const int64_t n=vx_bytes_ex(qb,ranks,heads);
    if (n<0 || !inbox || !state) return -1;
    int e = hipMemsetD32((hipDeviceptr_t)inbox, (int)0xffffffff, n / 4); if (e) return e; e = hipMemsetD32((hipDeviceptr_t)state, 0, 1); if (e) return e; return hipDeviceSynchronize(); }
EXP int vx_reset(void* inbox, uint32_t* state, int qb) { return vx_reset_ex(inbox,state,qb,4,24); }
EXP int64_t vx_late() { uint32_t n = 0; if (hipMemcpyFromSymbol(&n, HIP_SYMBOL(vx_gave_up), sizeof(n)) != hipSuccess) return -1; return n; }
// p: o, wuv, lse, out, seq, qsl, state, fail, b0..b[ranks-1].  s: o_sb, o_sh, l_sb, l_sh, M, rank, nseq, lag, loop, qb, limit.  Returns 0, a HIP error, or -1 for arguments that the kernel does not take
EXP int vx_run_ex(hipStream_t st, void* const* p, const int64_t* s, int variant, int ranks, int HL) {
    if (!p || !s || vx_bytes_ex(4,ranks,HL)<0 || variant<0 || variant>2) return -1;
    Args a{}; a.heads=HL; a.o = (const char*)p[0]; a.wuv = (const char*)p[1]; a.lse = (const float*)p[2]; a.out = (char*)p[3]; a.seq = (const int*)p[4]; a.qsl = (const int*)p[5]; a.state = (uint32_t*)p[6]; a.fail = (uint32_t*)p[7];
    for (int i = 0; i < ranks; ++i) { a.b[i] = (char*)p[8 + i]; if (!a.b[i] || ((uint64_t)a.b[i] & 127)) return -1; }
    if (!a.o || !a.wuv || !a.lse || !a.out || !a.state || !a.fail || (((uint64_t)a.o | (uint64_t)a.wuv | (uint64_t)a.out) & 15) || ((uint64_t)a.lse & 3)) return -1;
    if (s[9] < 4 || s[9] > MAXQB || s[4] < 1 || s[4] > s[9] * 32 || s[5] < 0 || s[5] >= ranks || s[6] < 0 || s[6] > 8192 || s[10] < 1) return -1;
    if (a.qsl && s[6] > 0 && !a.seq) return -1;
    if (s[0] < 1 || s[0] > (1ll << 29) || s[1] < 1 || s[1] > (1ll << 40) || ((s[0] | s[1]) & 7) || s[2] < 1 || s[3] < 1) return -1;
    a.o_sb = s[0]; a.o_sh = s[1]; a.l_sb = s[2]; a.l_sh = s[3]; a.M = (int)s[4]; a.rank = (int)s[5]; a.nseq = (int)s[6]; a.loop = s[8] != 0; a.qb = (int)s[9]; a.limit = s[10];
    const int G = HL * ((a.M + 127) / 128); a.jobs = ranks * G; a.lag = s[7] <= 0 || s[7] > G ? G : (int)s[7];
    (void)hipGetLastError();
    switch (variant+(ranks==8 ? 3 : 0)) {
    case 0: k_v0<<<a.jobs, 128, 0, st>>>(a); break;
    case 1: k_v1<<<a.jobs, 128, 0, st>>>(a); break;
    case 2: k_v2<<<a.jobs, 128, 0, st>>>(a); break;
    case 3: k_v3<<<a.jobs, 128, 0, st>>>(a); break;
    case 4: k_v4<<<a.jobs, 128, 0, st>>>(a); break;
    case 5: k_v5<<<a.jobs, 128, 0, st>>>(a); break;
    default: return -1;
    }
    return (int)hipGetLastError();
}
EXP int vx_run(hipStream_t st, void* const* p, const int64_t* s, int variant) {
    return vx_run_ex(st,p,s,variant,4,24);
}
