#include "tdm.h"
typedef unsigned v4u __attribute__((ext_vector_type(4)));
#define AS1 __attribute__((address_space(1)))
#include "../peer.h"
template<int CP> __global__ __launch_bounds__(128) void k_push_half(Push p) {
    broadcast_half<240,0>(p);
}
extern "C" int launch_push(const Push* p, hipStream_t stream) {
    k_push_half<0><<<240,128,0,stream>>>(*p);
    return (int)hipGetLastError();
}
