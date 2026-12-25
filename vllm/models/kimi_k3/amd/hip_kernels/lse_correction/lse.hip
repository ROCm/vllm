// In-place natural-log DCP correction. Each one-wave group owns its output.
// Keep -ffp-contract=off. The butterfly order follows the stock gfx1250 code.
#include "sk.h"
#include "code_pf.h"
#include "lines.h"
template<int N,int J> DI void warm() {
    constexpr int r = N==2 ? 0 : N==4 ? 1 : 2;
    constexpr int c = J==96 ? 5 : J==32 ? 4 : J==8 ? 3 : J==4 ? 2 : J==2 ? 1 : 0;
    prefetch_code<line_counts[r][c]>();
}
constexpr float INF = __builtin_inff();
struct LseArgs { char* out; const char* lses; char* lse; int64_t pitch; int rank; };       // pitch: bytes from rank to rank
DI float clean(float x) { return x < INF ? x : -INF; }                                     // NaN and +inf give -inf
DI float scaled(float x) { return x * 1.4426950408889634f; }
DI v4u times(v4u x, float f, uint32_t keep) {
    v4u r; UNROLL for (int c = 0; c < 4; ++c) { const v2f p = (v2f){u2f(x[c] << 16), u2f(x[c] & 0xffff0000u)} * (v2f){f, f}; r[c] = cvt_bf16(p.x, p.y) & keep; } return r;
}

// Reduction partners are 4,2,1 at R8, 2,1 at R4 and 1 at R2.
template<int N> DI float factor(const float* t, int rank, char* lse_out, uint32_t v4, bool write=true) {
    float x[N], m[N];
    float local=t[0];
    UNROLL for (int i=0; i<N; ++i) {
        x[i]=m[i]=clean(t[i]);
        if (rank==i) local=t[i];
    }
    UNROLL for (int d=N/2; d; d/=2)
        UNROLL for (int i=0; i<d; ++i) m[i]=__builtin_fmaxf(m[i],m[i+d]);
    const float mx=m[0]==-INF ? 0.f : m[0];
    UNROLL for (int i=0; i<N; ++i) x[i]=__builtin_exp2f(scaled(x[i]-mx));
    UNROLL for (int d=N/2; d; d/=2)
        UNROLL for (int i=0; i<d; ++i) x[i]+=x[i+d];
    const float lse=mx+__builtin_logf(x[0]), delta=local-lse;
    if (write) gst1(lse_out,v4,f2u(lse));
    return __builtin_exp2f(delta<INF ? scaled(delta) : -INF);
}

// Loads and stores move whole 128-byte lines with the non-temporal hint. A store to a line that is still in the L2 is slow if both lines of a 256-byte pair are written at the same time,
// so the even lines of piece g go out together with the odd lines of piece g - 1. NB pieces are held in registers.
typedef __amdgpu_buffer_rsrc_t R;
DI v4u ld(R r, uint32_t v) { return __builtin_bit_cast(v4u, __builtin_amdgcn_raw_buffer_load_b128(r, v, 0, 1)); }
DI void sto(R r, uint32_t v, v4u x) { __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4i, x), r, v, 0, 1); }
#define LINE(g, i) (vo + (g) * 8192 + (i) * 512 - ((i) & 1) * 384)                         // piece g, head i / 2, i even: lines 0 2 4 6, i odd: lines 1 3 5 7 of this head
template<int N> KERNEL void k_big(LseArgs a) {
    warm<N,96>();
    constexpr int NG = 12, NB = 4; const int l = LANE; const int64_t row = GROUP; const uint32_t v4 = l * 4, vo = (l & 7) * 16 + (l >> 3) * 256;
    const R o = __builtin_amdgcn_make_buffer_rsrc((void*)(a.out + row * (NG * 8192)), 0, 0xffffffffu, 0); float t[3][N], f[3]; v4u b[NB][16];
    UNROLL for (int s = 0; s < 3; ++s) UNROLL for (int i = 0; i < N; ++i) t[s][i] = u2f(gld1(a.lses + i * a.pitch + row * 384 + s * 128, v4));
    UNROLL for (int k = 0; k < NB - 1; ++k) UNROLL for (int i = 0; i < 16; ++i) b[k][i] = ld(o, LINE(k, i));
    SB();
    UNROLL for (int s = 0; s < 3; ++s) f[s] = factor<N>(t[s], a.rank, a.lse + row * 384 + s * 128, v4);
    UNROLL for (int g = 0; g <= NG; ++g) {
        SB();
        if (g < NG) {
            float fh[8]; v4u* const c = b[g % NB]; UNROLL for (int h = 0; h < 8; ++h) fh[h] = rlane(f[g >> 2], (g & 3) * 8 + h);
            UNROLL for (int i = 0; i < 16; ++i) c[i] = times(c[i], fh[i >> 1], fh[i >> 1] == 0.f ? 0u : ~0u);
            SB(); UNROLL for (int i = 0; i < 16; i += 2) sto(o, LINE(g, i), c[i]);
        }
        if (g > 0) UNROLL for (int i = 1; i < 16; i += 2) sto(o, LINE(g - 1, i), b[(g - 1) % NB][i]);
        SB(); if (g + NB - 1 < NG) UNROLL for (int i = 0; i < 16; ++i) b[(g + NB - 1) % NB][i] = ld(o, LINE(g + NB - 1, i));
    }
}

// 32 KB per wave, 8 heads are in flight while 8 are written: all even lines, then all odd lines.
template<int N> KERNEL void k_small(LseArgs a) {
    warm<N,32>();
    const int l = LANE; const int64_t job = GROUP; const uint32_t v4 = l * 4, vo = (l & 7) * 16 + (l >> 3) * 256;
    char* const o = a.out + job * 32768; float t[N]; v4u b[2][16];
    UNROLL for (int i = 0; i < N; ++i) t[i] = u2f(gld1(a.lses + i * a.pitch + job * 128, v4));
    UNROLL for (int k = 0; k < 2; ++k) UNROLL for (int i = 0; i < 16; ++i) b[k][i] = gld4(o, vo, k * 8192 + i * 512 - (i & 1) * 384);
    SB(); const float f = factor<N>(t, a.rank, a.lse + job * 128, v4);
    UNROLL for (int g = 0; g < 4; ++g) {
        v4u* const c = b[g & 1]; char* const p = o + g * 8192;
        if (g > 0 && g < 3) UNROLL for (int i = 0; i < 16; ++i) b[(g + 1) & 1][i] = gld4(p, vo, 8192 + i * 512 - (i & 1) * 384);
        SB(); float fh[8]; UNROLL for (int h = 0; h < 8; ++h) fh[h] = rlane(f, g * 8 + h);
        SB(); UNROLL for (int i = 0; i < 16; ++i) c[i] = times(c[i], fh[i >> 1], fh[i >> 1] == 0.f ? 0u : ~0u);
        UNROLL for (int i = 0; i < 16; i += 2) gst4(p, vo, i * 512, c[i]);
        UNROLL for (int i = 0; i < 16; i += 2) gst4(p, vo, i * 512 + 128, c[i + 1]);
    }
}

// Each wave owns J consecutive heads. Lane h is the only writer of its LSE.
// Wrapping the read keeps even inactive lanes inside the current job.
template<int N, int J> KERNEL void k_tiny(LseArgs a) {
    warm<N,J>();
    const int l=LANE;
    const int64_t first=(int64_t)GROUP*J;
    const uint32_t v4=(l&(J-1))*4, vo=(l&7)*16+(l>>3)*256;
    char* const o=a.out+first*1024;
    float t[N]; v4u b[2*J];
    UNROLL for(int r=0;r<N;++r) t[r]=u2f(gld1(a.lses+r*a.pitch+first*4,v4));
    UNROLL for(int i=0;i<2*J;++i) b[i]=gld4(o,vo,i*512-(i&1)*384);
    SB();
    const float f=factor<N>(t,a.rank,a.lse+first*4,v4,l<J);
    UNROLL for(int i=0;i<2*J;++i) {
        const float q=rlane(f,i>>1);
        b[i]=times(b[i],q,q==0.f ? 0u : ~0u);
    }
    UNROLL for(int i=0;i<2*J;i+=2) gst4(o,vo,i*512,b[i]);
    UNROLL for(int i=0;i<2*J;i+=2) gst4(o,vo,i*512+128,b[i+1]);
}

template<int N> static void submit(const LseArgs* a, int rows, int heads, int j, hipStream_t st) {
    const int n=rows*heads;
    switch(j) {
        case 1: k_tiny<N,1><<<n,32,0,st>>>(*a); break;
        case 2: k_tiny<N,2><<<n/2,32,0,st>>>(*a); break;
        case 4: k_tiny<N,4><<<n/4,32,0,st>>>(*a); break;
        case 8: k_tiny<N,8><<<n/8,32,0,st>>>(*a); break;
        case 32: if(heads==96) k_small<N><<<n/32,32,0,st>>>(*a); break;
        case 96: if(heads==96) k_big<N><<<rows,32,0,st>>>(*a); break;
    }
}
// Preserve the old struct and selectors 0,1 (4 ranks, 96 heads).
// New selectors carry rank count in the high byte and heads per wave in the low.
extern "C" void launch_lse(const LseArgs* a, int rows, int mode, hipStream_t st) {
    if(rows<=0 || rows>=(1<<24)) return;
    const int h=a->pitch==(int64_t)rows*96*4 ? 96 : 48;
    if(a->pitch!=(int64_t)rows*h*4) return;
    const int nr=mode<2 ? 4 : mode>>8, j=mode<2 ? (mode ? 96 : 32) : mode&255;
    if(a->rank<0 || a->rank>=nr) return;
    switch(nr) {
        case 2: submit<2>(a,rows,h,j,st); break;
        case 4: submit<4>(a,rows,h,j,st); break;
        case 8: submit<8>(a,rows,h,j,st); break;
    }
}
