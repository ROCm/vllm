#include "tdm.h"
typedef unsigned v4u __attribute__((ext_vector_type(4)));
#define AS1 __attribute__((address_space(1)))
#include "../score.h"
#include "../peer.h"
template<unsigned groups> __global__ __launch_bounds__(128) void k_push_scores(Scores p) {
    broadcast_scores<groups>(p);
}
template<unsigned groups> __global__ __launch_bounds__(128) void k_push_q(Push p) {
    broadcast_half<groups,0>(p);
}
// lds: bytes of LDS that a group reserves and never touches. Nearly a whole CU (320,000 of 327,680) keeps every other
// group that needs LDS off this CU: the stores to the other GPUs would block the memory path of all waves on it.
extern "C" int launch_scores(const Scores* p, int groups, int lds, hipStream_t stream) {
    switch (groups) {
        case 64: k_push_scores<64><<<64,128,lds,stream>>>(*p); break;
        case 96: k_push_scores<96><<<96,128,lds,stream>>>(*p); break;
        case 128: k_push_scores<128><<<128,128,lds,stream>>>(*p); break;
        case 256: k_push_scores<256><<<256,128,lds,stream>>>(*p); break;
        default: return -1;
    }
    return (int)hipGetLastError();
}
extern "C" int launch_q(const Push* p, int groups, int lds, hipStream_t stream) {
    switch (groups) {
        case 96: k_push_q<96><<<96,128,lds,stream>>>(*p); break;
        case 120: k_push_q<120><<<120,128,lds,stream>>>(*p); break;
        case 160: k_push_q<160><<<160,128,lds,stream>>>(*p); break;
        case 192: k_push_q<192><<<192,128,lds,stream>>>(*p); break;
        default: return -1;
    }
    return (int)hipGetLastError();
}
