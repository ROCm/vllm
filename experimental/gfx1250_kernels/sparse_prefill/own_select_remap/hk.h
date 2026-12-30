// Helpers for hand-written gfx1250 kernels: barriers, ballots, lane sums, masked LDS stores, tensor data mover.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#define DI __device__ __forceinline__
#define RFL(x) __builtin_amdgcn_readfirstlane(x)
#define CB() asm volatile("" ::: "memory")
#define AS1 __attribute__((address_space(1)))
#define AS3 __attribute__((address_space(3)))
#define AS4 __attribute__((address_space(4)))
#define UNROLL _Pragma("unroll")
#define SB() __builtin_amdgcn_sched_barrier(0)
typedef int v4i __attribute__((ext_vector_type(4)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef unsigned v2u __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef v4u v4ua __attribute__((aligned(4)));
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-inline"
__device__ void ll_wait_ds(short) __asm("llvm.amdgcn.s.wait.dscnt");
__device__ void ll_wait_load(short) __asm("llvm.amdgcn.s.wait.loadcnt");
__device__ void ll_wait_tensor(short) __asm("llvm.amdgcn.s.wait.tensorcnt");
#pragma clang diagnostic pop
DI void bsig() { CB(); ll_wait_ds(0); __builtin_amdgcn_s_barrier_signal(-1); CB(); }       // my LDS writes are done
DI void bwait() { CB(); __builtin_amdgcn_s_barrier_wait(-1); CB(); }
DI void bar() { bsig(); bwait(); }                                                         // global loads stay in flight across it
DI uint32_t ballot(bool b) { return __builtin_amdgcn_ballot_w32(b); }
DI bool lanes(uint32_t m) { return __builtin_amdgcn_inverse_ballot_w32(m); }
DI int mbc(uint32_t m, int base) { return __builtin_amdgcn_mbcnt_lo(m, base); }
DI int bcnt(uint32_t m) { return __builtin_popcount(m); }
DI int hide(int v) { asm volatile("" : "+v"(v)); return v; }
template <int C> DI int dpp(int old, int v) { return __builtin_amdgcn_update_dpp(old, v, C, 0xf, 0xf, false); }
DI int xrow(int v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false); }                          // the same lane of the other 16
DI int wadd(int v) { v += dpp<0x161>(v, v); v += dpp<0x162>(v, v); v += dpp<0x164>(v, v); v += dpp<0x168>(v, v); return RFL(v + xrow(v)); }   // sum over the 32 lanes, all active
DI int imax(int a, int b) { return a > b ? a : b; }
DI int imin(int a, int b) { return a < b ? a : b; }
DI int wmax(int v) { v = imax(v, dpp<0x161>(v, v)); v = imax(v, dpp<0x162>(v, v)); v = imax(v, dpp<0x164>(v, v)); v = imax(v, dpp<0x168>(v, v)); return RFL(imax(v, xrow(v))); }
DI int wscan(int v, int l) { v += dpp<0x111>(0, v); v += dpp<0x112>(0, v); v += dpp<0x114>(0, v); v += dpp<0x118>(0, v); const int c = __builtin_amdgcn_permlanex16(v, v, -1, -1, false, false); return l >= 16 ? v + c : v; }
DI uint32_t la(const void* p) { return (uint32_t)(uintptr_t)(const AS3 void*)p; }
DI void st1(uint32_t m, uint32_t a, uint32_t v) { asm volatile("s_mov_b32 exec_lo, %0\n\tds_store_b32 %1, %2\n\ts_mov_b32 exec_lo, -1" :: "s"(m), "v"(a), "v"(v) : "memory"); }
DI void st2(uint32_t m, uint32_t a, v2u v) { asm volatile("s_mov_b32 exec_lo, %0\n\tds_store_b64 %1, %2\n\ts_mov_b32 exec_lo, -1" :: "s"(m), "v"(a), "v"(v) : "memory"); }
DI void inc1(uint32_t m, uint32_t a, uint32_t one) { asm volatile("s_mov_b32 exec_lo, %0\n\tds_add_u32 %1, %2\n\ts_mov_b32 exec_lo, -1" :: "s"(m), "v"(a), "v"(one) : "memory"); }
DI int ldsinc(__shared__ uint32_t* p, int v) { int o = 0; if (mbc(~0u, 0) == 0) o = (int)__hip_atomic_fetch_add(p, (uint32_t)v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); return RFL(o); }   // one per wave, returns the old value
