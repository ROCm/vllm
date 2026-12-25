// One gfx1250 wave per (local head, row). Lamport inbox format matches
// AITER custom_all_reduce_gfx1250.cuh. No dependence on Torch headers.
#include <hip/hip_runtime.h>
#include <stdint.h>
#define DI __device__ __forceinline__
#define SB() __builtin_amdgcn_sched_barrier(0)
#define UNROLL _Pragma("unroll")
#include "code_pf.h"
#include "lines.h"

namespace {
using U = uint32_t __attribute__((vector_size(16)));
using G = __attribute__((address_space(1))) U*;
using V = __bf16 __attribute__((ext_vector_type(8)));
struct Peers { char* p[8]; };
constexpr int GROUPS=2, PACKS=64, D=512, BUFS=3, MAX_ROWS=512;
constexpr unsigned POLLS=1u<<20;
static __device__ uint32_t expired=0;
DI uint32_t sentinel(uint32_t w) {
    uint32_t x=~w;
    return ((((x&0x7fff7fffu)+0x7fff7fffu)|x)&0x80008000u)^0x80008000u;
}
DI void send(void* p,U v) {
    __builtin_amdgcn_global_store_b128((G)p,v,"");
}
DI U receive(const void* p) {
    return __builtin_amdgcn_global_load_b128((G)p,"");
}
DI float clean(float f) { return f<INFINITY ? f : -INFINITY; }
DI bool empty_shard(const int* seq,const int* starts,int n,int m,int lane) {
    // Upper bound on request ends. Skip repeated ends (padded requests).
    // Inactive lanes always read the last valid entry. The result is wave uniform.
    #pragma clang loop unroll(disable)
    for(int first=0;first<n;first+=32) {
        const int i=first+lane;
        const int a=i<n ? i : n-1;
        const int stop=starts[a+1], len=seq[a];
        const unsigned matches=__builtin_amdgcn_ballot_w32(i<n && stop>m);
        const unsigned zero=__builtin_amdgcn_ballot_w32(len==0);
        if(matches) return (zero & (matches & -matches))!=0;
    }
    return true;
}

template<int R> __global__ __launch_bounds__(256,1)
void exchange(const V* __restrict__ o, const float* __restrict__ lse, V* __restrict__ out,
              uint32_t* __restrict__ rounds, int slot, int rank, int rows, int heads,
              const int* __restrict__ seq, const int* __restrict__ starts, int requests,
              Peers peers, bool loopback) {
    prefetch_code<lines[R==2 ? 0 : R==4 ? 1 : 2]>();
    const int w=__builtin_amdgcn_readfirstlane((int)(blockIdx.x*blockDim.x+threadIdx.x)>>5);
    if(w>=rows*heads) return;
    const int lane=threadIdx.x&31, h=w/rows, m=w-h*rows, p=w*PACKS;
    const int64_t esc=(int64_t)BUFS*R*slot*16;
    char* own=peers.p[rank];
    const unsigned r0=rounds[w*2], r1=rounds[w*2+1];
    V x[R][GROUPS]; float mine[R];
    UNROLL for(int d=0;d<R;++d) {
        const int peer=(rank+d)&(R-1);
        const int j=(m*R+peer)*heads+h;
        mine[d]=lse[j];
        UNROLL for(int k=0;k<GROUPS;++k) x[d][k]=o[j*PACKS+k*32+lane];
    }
    const bool empty=empty_shard(seq,starts,requests,m,lane);
    UNROLL for(int d=0;d<R;++d) mine[d]=empty ? -INFINITY : clean(mine[d]);

    // Send every destination before waiting. The LSE nonce is independent
    // of the data sentinels. There is one writer per (round, sender, pack).
    UNROLL for(int d=1;d<R;++d) {
        const int g=(rank+d)&(R-1);
        char* dst=loopback ? own : peers.p[g];
        const int src=loopback ? g : rank;
        UNROLL for(int k=0;k<GROUPS;++k) {
            U val=__builtin_bit_cast(U,x[d][k]);
            UNROLL for(int i=0;i<4;++i) val[i]^=sentinel(val[i]);
            const int64_t ix=(int64_t)((k ? r1 : r0)*R+src)*slot+p+k*32+lane;
            send((U*)dst+ix,val);
        }
        if(lane==0)
            __scoped_atomic_store_n((uint32_t*)(dst+esc)+(int64_t)(r0*R+src)*slot+p,
                                     ~__float_as_uint(mine[d]),__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
    }
    // One finite receive loop, per wave. Timeout is a fatal communicator error.
    // No inter-wave, LDS, or grid rendezvous. A tail wave owns no peer slots.
    U rx[R][GROUPS]; uint32_t e[R];
    bool pending; unsigned trips=0;
    #pragma clang loop unroll(disable)
    do {
        asm volatile("" ::: "memory");
        UNROLL for(int g=0;g<R;++g) {
            if(g==rank) continue;
            UNROLL for(int k=0;k<GROUPS;++k) {
                const int64_t ix=(int64_t)((k ? r1 : r0)*R+g)*slot+p+k*32+lane;
                rx[g][k]=receive((U*)own+ix);
            }
            e[g]=__scoped_atomic_load_n((uint32_t*)(own+esc)+(int64_t)(r0*R+g)*slot+p,
                                         __ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
        }
        SB();
        uint32_t missing=0;
        UNROLL for(int g=0;g<R;++g) if(g!=rank) {
            missing|=e[g]==0;
            UNROLL for(int k=0;k<GROUPS;++k)
                UNROLL for(int i=0;i<4;++i) missing|=sentinel(rx[g][k][i]);
        }
        pending=__builtin_amdgcn_ballot_w32(missing!=0)!=0;
    } while(pending && ++trips<POLLS);
    if(pending) __scoped_atomic_fetch_add(&expired,1u,__ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);

    float l[R], f[R], mx=-INFINITY;
    UNROLL for(int g=0;g<R;++g) {
        l[g]=g==rank ? mine[0] : __uint_as_float(~e[g]);
        mx=fmaxf(mx,l[g]);
    }
    if(mx==-INFINITY) mx=0.f;
    float sum=0;
    UNROLL for(int g=0;g<R;++g) sum+=expf(l[g]-mx);
    const float total=logf(sum)+mx;
    UNROLL for(int g=0;g<R;++g) f[g]=expf(clean(l[g]-total));
    UNROLL for(int k=0;k<GROUPS;++k) {
        V y;
        UNROLL for(int j=0;j<8;++j) {
            float t[R];
            UNROLL for(int g=0;g<R;++g) {
                const V v=g==rank ? x[0][k] : __builtin_bit_cast(V,rx[g][k]);
                t[g]=f[g]==0.f ? 0.f : (float)v[j]*f[g];
            }
            UNROLL for(int s=1;s<R;s*=2) UNROLL for(int i=0;i<R;i+=s*2) t[i]+=t[i+s];
            y[j]=(__bf16)(pending ? NAN : t[0]);
        }
        out[p+k*32+lane]=y;
    }
    const U clear={~0u,~0u,~0u,~0u};
    UNROLL for(int g=0;g<R;++g) if(g!=rank) {
        UNROLL for(int k=0;k<GROUPS;++k) {
            const uint32_t prev=((k ? r1 : r0)+2)%BUFS;
            send((U*)own+(int64_t)(prev*R+g)*slot+p+k*32+lane,clear);
        }
        if(lane==0)
            __scoped_atomic_store_n((uint32_t*)(own+esc)+(int64_t)(r0*R+g)*slot+p,0u,
                                     __ATOMIC_RELAXED,__MEMORY_SCOPE_SYSTEM);
    }
    if(lane==0) {
        UNROLL for(int k=0;k<GROUPS;++k) {
            const uint32_t next=((k ? r1 : r0)+1)%BUFS;
            rounds[w*2+k]=rounds[slot/32+w*2+k]=next;
        }
    }
}

template<int R> int run(hipStream_t st,const int64_t* q,const void* o,const void* lse,void* out,
                        int rows,int heads,const int* seq,const int* starts,int n,int threads,bool self) {
    Peers peers={};
    UNROLL for(int i=0;i<R;++i) {
        if(!q[4+i] || (q[4+i]&15)) return 3;
        peers.p[i]=(char*)q[4+i];
    }
    const int groups=(rows*heads*32+threads-1)/threads;
    exchange<R><<<groups,threads,0,st>>>((const V*)o,(const float*)lse,(V*)out,(uint32_t*)q[0],
        (int)q[1],(int)q[2],rows,heads,seq,starts,n,peers,self);
    return (int)hipGetLastError();
}
}
extern "C" int run_merge(void* stream,const int64_t* q,void* o,void* lse,void* out,int rows,int heads,
                         int* seq,int* starts,int n,int threads,int kn) {
    if(!q || !q[0] || !o || !lse || !out || !seq || !starts || rows<1 || rows>MAX_ROWS ||
       heads<1 || heads>48 || n<1 || n>MAX_ROWS || (q[1]&63) || q[1]<rows*heads*PACKS ||
       q[1]>INT32_MAX || q[2]<0 || q[2]>=q[3] || (q[3]!=2 && q[3]!=4 && q[3]!=8) ||
       heads*q[3]>192 || ((uintptr_t(o)|uintptr_t(out))&15) ||
       threads<32 || threads>256 || (threads&31)) return 1;
    if(kn!=2 && kn!=18) return 2;
    (void)hipGetLastError();
#define CALL(R) run<R>((hipStream_t)stream,q,o,lse,out,rows,heads,seq,starts,n,threads,kn==18)
    if(q[3]==2) return CALL(2);
    if(q[3]==4) return CALL(4);
    return CALL(8);
#undef CALL
}
extern "C" int64_t timeouts() {
    uint32_t n=0;
    return hipMemcpyFromSymbol(&n,HIP_SYMBOL(expired),sizeof(n))==hipSuccess ? (int64_t)n : -1;
}

// The exchange uses an exclusive cached allocation, independent of the
// all-reduce pool. The host shares its handle only through the DCP CPU group.
static_assert(sizeof(hipIpcMemHandle_t)==64);
extern "C" int k31_make_inbox(void* stream, int r, int slot, void** ptr,
                               hipIpcMemHandle_t* handle, char* bus) {
    *ptr=nullptr;
    if ((r!=2 && r!=4 && r!=8) || slot<64 || slot%64) return -1;
    const size_t count=(size_t)BUFS*r*slot;
    hipStream_t st=(hipStream_t)stream;
    int dev;
    hipError_t rc=hipGetDevice(&dev);
    if(rc==hipSuccess) rc=hipDeviceGetPCIBusId(bus,32,dev);
    if(rc==hipSuccess) rc=hipMalloc(ptr,count*20);
    if(rc==hipSuccess) rc=hipMemsetAsync(*ptr,255,count*16,st);
    if(rc==hipSuccess) rc=hipMemsetAsync((char*)*ptr+count*16,0,count*4,st);
    if(rc==hipSuccess) rc=hipStreamSynchronize(st);
    if(rc==hipSuccess) rc=hipIpcGetMemHandle(handle,*ptr);
    if(rc!=hipSuccess && *ptr) { (void)hipFree(*ptr); *ptr=nullptr; }
    return (int)rc;
}
extern "C" int k31_map_inbox(void** ptr, const hipIpcMemHandle_t* handle) {
    *ptr=nullptr;
    return (int)hipIpcOpenMemHandle(ptr,*handle,hipIpcMemLazyEnablePeerAccess);
}
extern "C" int k31_unmap_inbox(void* ptr) { return (int)hipIpcCloseMemHandle(ptr); }
extern "C" int k31_free_inbox(void* ptr) { return (int)hipFree(ptr); }
