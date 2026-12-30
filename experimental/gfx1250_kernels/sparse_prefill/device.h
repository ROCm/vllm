// The helpers of win.h on the GPU.
#pragma once
#include "hk.h"
DI v4u V4(uint32_t v) { return v4u{v, v, v, v}; }
DI uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
DI int clz32(uint32_t v) { return __builtin_clz(v); }       // never called with 0
DI int ctz32(uint32_t v) { return __builtin_ctz(v); }
DI int readlane(int v, int i) { return __builtin_amdgcn_readlane(v, i); }
DI uint32_t wminu(uint32_t v) {
    v = umin(v, dpp<0x161>(v, v)); v = umin(v, dpp<0x162>(v, v)); v = umin(v, dpp<0x164>(v, v)); v = umin(v, dpp<0x168>(v, v));
    return RFL(umin(v, xrow(v)));
}
DI uint32_t lds1(const AS3 uint32_t* p) { return *p; }
DI v2u lds2(const AS3 uint32_t* p) { return *(const AS3 v2u*)p; }
DI v4u lds4(const AS3 uint32_t* p) { return *(const AS3 v4u*)p; }
DI void put1(AS3 uint32_t* p, uint32_t v) { *p = v; }
DI void put2(AS3 uint32_t* p, uint32_t v, uint32_t u) { *(AS3 v2u*)p = v2u{v, u}; }
DI void put4(AS3 uint32_t* p, v4u v) { *(AS3 v4u*)p = v; }
// Only for the lanes of m, without a branch.
DI void add_if(uint32_t m, AS3 uint32_t* p) { inc1(m, (uint32_t)(uintptr_t)p, (uint32_t)hide(1)); }
DI void put1_if(uint32_t m, AS3 uint32_t* p, uint32_t v) { st1(m, (uint32_t)(uintptr_t)p, v); }
DI void put2_if(uint32_t m, AS3 uint32_t* p, uint32_t v, uint32_t u) { st2(m, (uint32_t)(uintptr_t)p, v2u{v, u}); }
DI int ldsinc(AS3 uint32_t* p, int v) { return ldsinc((uint32_t*)p, v); }
DI int global_inc(uint32_t* p) { return (int)__hip_atomic_fetch_add(p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
DI void release() { __atomic_thread_fence(__ATOMIC_RELEASE); }
