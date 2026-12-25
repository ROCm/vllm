// Short names on top of hk.h: global memory (g*), LDS by byte address (lw*, sw*), lane operations.
#pragma once
#include "hk.h"
typedef float v2f __attribute__((ext_vector_type(2)));
#define KERNEL __global__ __launch_bounds__(32)
#define LANE ((int)threadIdx.x)
#define GROUP ((int)blockIdx.x)
#define LDS(name, words) __shared__ __align__(16) uint32_t name##_[words]; const uint32_t name = la(name##_)
#define LDS_DYN(name) extern __shared__ __align__(16) uint32_t name##_[]; const uint32_t name = la(name##_)
DI float u2f(uint32_t v) { return __builtin_bit_cast(float, v); }
DI uint32_t f2u(float v) { return __builtin_bit_cast(uint32_t, v); }
DI uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
DI uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }
DI uint32_t rotr(uint32_t v, int n) { return __builtin_rotateright32(v, n); }
DI int rfl(int v) { return RFL(v); }
DI float rlane(float v, int i) { return u2f((uint32_t)__builtin_amdgcn_readlane((int)f2u(v), i)); }
DI int sel(uint32_t m, int a, int b) { int r; asm("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(r) : "v"(b), "v"(a), "s"(m)); return r; }      // m ? a : b, never a branch
DI int addc(int a, uint32_t m) { int r; asm("v_add_co_ci_u32_e64 %0, null, %1, 0, %2" : "=v"(r) : "v"(a), "s"(m)); return r; }             // a + 1 on the lanes of m
DI uint32_t cvt_bf16(float lo, float hi) { uint32_t r; asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(lo), "v"(hi)); return r; }
DI void ack() { asm volatile("s_wait_storecnt 0" ::: "memory"); }                                                                           // my stores have arrived
// address = base (uniform) + v (per lane, unsigned) + c
DI v4u gld4(const char* b, uint32_t v, int c) { return *(const AS1 v4ua*)((const AS1 char*)b + (uint64_t)v + c); }
DI uint32_t gld1(const char* b, uint32_t v) { return *(const AS1 uint32_t*)((const AS1 char*)b + (uint64_t)v); }
DI void gst4(char* b, uint32_t v, int c, v4u x) { *(AS1 v4ua*)((AS1 char*)b + (uint64_t)v + c) = x; }
DI void gst1(char* b, uint32_t v, uint32_t x) { *(AS1 uint32_t*)((AS1 char*)b + (uint64_t)v) = x; }
DI void gst2(char* b, uint32_t x) { *(AS1 uint16_t*)b = (uint16_t)x; }
DI uint32_t lw1(uint32_t a) { return *(const AS3 uint32_t*)a; }
DI v4u lw4(uint32_t a) { return *(const AS3 v4u*)a; }
DI void sw1(uint32_t a, uint32_t x) { *(AS3 uint32_t*)a = x; }
