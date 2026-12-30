# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Down projection of the experts for ReLU^2 activations at decode sizes: y = act @ W2.T, MXFP4
weights laid out by input row, MXFP8 activations, one output row a route. Input rows that are zero
for all routes of a tile are skipped."""

import ctypes
import functools
import os
import struct
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.model_executor.layers.rocm_placement_gfx1250 import PLACEMENT, placement_flags
from vllm.model_executor.layers.rocm_replay_gfx1250 import MOVER_ROOM, build_hip

from .rocm_near_memory_gfx1250 import NEAR_DIE

logger = init_logger(__name__)

HIDDEN = 8192
INTERMEDIATE = 4096
_SLICES = 16
_STEPS = 16
_GROUPS = 256
_THREADS = 1024
MAX_ROWS = 448

_SOURCE = (
    CODE_FETCH
    + r"""
#include <hip/hip_runtime.h>
typedef int v2i __attribute__((vector_size(8)));
typedef int v4i __attribute__((vector_size(16)));
typedef int v8i __attribute__((vector_size(32)));
typedef int v16i __attribute__((vector_size(64)));
typedef float v8f __attribute__((vector_size(32)));
typedef float f4 __attribute__((ext_vector_type(4)));
#define LD __attribute__((address_space(3)))
typedef LD volatile int vi;
typedef LD volatile v2i vv;
typedef __attribute__((address_space(1))) v2i g2;
typedef LD v2i l2;
typedef LD v4i l4;
"""
    + PLACEMENT
    + NEAR_DIE
    + r"""
#ifndef NEAR
#define NEAR 0
#endif
#define UNROLL _Pragma("unroll")
#ifndef DELAY
#define DELAY
#endif
#define ORDER                        \
  {                                  \
    asm volatile("" : : : "memory"); \
    DELAY                            \
  }
#define RFL __builtin_amdgcn_readfirstlane
#define RL __builtin_amdgcn_readlane
extern "C" __device__ __attribute__((convergent, const)) int writelane(
    int value, int lane, int old) __asm__("llvm.amdgcn.writelane.i32");
constexpr int K = 4096, NSL = 16, NG = 256, NLW = 16,
              NCW = 16;
constexpr int CH = 16,
              STRIDE =
                  264;
constexpr int NC = 40, R = NC * CH;
constexpr int NE = 40;
constexpr int START = 1 << 20;
#ifndef KEEP
#define KEEP 0
#endif
#ifdef BESIDE
#ifndef PATIENCE
#define PATIENCE 2000000000ull
#endif
struct Wait {
  int looks = 0;
  unsigned long long first = 0;
  __device__ __forceinline__ void again() {
    __builtin_amdgcn_s_sleep(1);
    if (++looks & 255) return;
    const unsigned long long now = wall_clock64();
    if (!first) first = now;
    if (now - first > PATIENCE) asm volatile("s_trap 2");
  }
};
__device__ __forceinline__ int tile_word(const int* at, int v) {
  for (Wait wait; __builtin_expect(__builtin_amdgcn_ballot_w32(v == -2) != 0, 0);) {
    wait.again();
    asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_load_b32 %0, %1, off scope:SCOPE_DEV\n\ts_wait_alu depctr_vm_vsrc(0)\n\ts_wait_loadcnt 0x0" : "=&v"(v) : "v"(at) : "memory");
  }
  return v;
}
__device__ __forceinline__ int no_byte(unsigned z) {
  return (z - 0x01010101u) & ~z & 0x80808080u;
}
__device__ __forceinline__ bool no_scale(int four) {
  return no_byte(~(unsigned)four);
}
__device__ __forceinline__ int no_code(int four) { return no_byte((unsigned)four ^ 0x80808080u); }
#endif
extern "C" __global__ __launch_bounds__(1024)
    __attribute__((amdgpu_num_vgpr(128))) void down_rows(
        const char* act, const unsigned char* as, const char* W, const char* WS,
        const int* tiles, unsigned short* y, float* squares, int max_tiles, int act_rows) {
  __shared__ __align__(16) char LW[R * STRIDE];
  __shared__ __align__(16) char LA[NE * 2048];
  __shared__ __align__(16)
      v2i ES[NE][32];
  __shared__ __align__(16)
      v2i AD[NE][32];
  __shared__ __align__(16) unsigned short I[K];
  __shared__ __align__(16) int CNT[NLW];
  __shared__ __align__(16)
      v2i LND[NLW];
  __shared__ __align__(16)
      v2i FRE[NCW][32];
  __shared__ __align__(16) int SY[NLW][32], SUM[8][32],
      OUT[8][32];
  __shared__ int CBS[4];
  __shared__ int ASKED;
  __shared__ __align__(16) float SQ[8][16];
  __shared__ __align__(16)
      v4i PS[8][8][32];
  __shared__ __align__(16) v4i CL[4];
  const int t = threadIdx.x, l = t & 31, m = l & 15, w = RFL(t >> 5), k8 = l & 7;
  const int group = eights_by_half(blockIdx.x);

  PREFETCH_CODE(code_end);
#define BACK (NEAR ? NG - 16 - (group & ~15) + (group & 15) : NG - 1 - group)
#define ITEM(n) (SEQ(n) * NG + (SEQ(n) & 1 ? BACK : group))
#ifdef BESIDE
#define WORD(at) tile_word(&tiles[at], tiles[at])
#else
#define WORD(at) tiles[at]
#endif
#define TILE(item) (((item) >> 4) < max_tiles ? WORD((item) >> 4) : -1)
  const int round = l & 7, tile = (round * NG + (round & 1 ? BACK : group)) >> 4,
            near_word = min(tile, max_tiles - 1), first_word = tiles[near_word];
  if (w == 0 && l == 0) ASKED = 0;
  if (w == 0) {
    if (l < NLW) LND[l] = v2i{START, START};
    asm volatile("s_wait_alu 0x0\n\tds_or_b32 %0, %1\n\ts_wait_dscnt 0x0"
                 : : "v"((int)(LD char*)&ASKED), "v"(0) : "memory");
  }
  if (w < 2) UNROLL for (int i = w * 8; i < w * 8 + 8; i++) {
      FRE[i][l] = v2i{0, 0};
      SY[i][l] = 0;
      if (w) SUM[i & 7][l] = OUT[i & 7][l] = 0;
    }
  __syncthreads();
#ifdef BESIDE
  const int word = tile_word(&tiles[near_word], first_word);
#else
  const int word = first_word;
#endif
  const int words = tile < max_tiles ? word : -1;
  const int count = __builtin_popcount(__builtin_amdgcn_ballot_w32(words >= 0) & 0xff);
  const int turned = blockIdx.x & 16 && count < 8 ? count : 0;
#define SEQ(n) ((n) < turned ? turned - 1 - (n) : (n))
#define NEXT_TD(n) ((n) + 1 < 8 ? RL(words, SEQ((n) + 1)) : TILE(ITEM((n) + 1)))
  int item = ITEM(0), td = RL(words, SEQ(0));

  if (w >= NCW) {
    const int j0 = w - NCW, l0 = l;
#define FRESH                          \
  int l = l0, j = j0;                  \
  asm volatile("" : "+v"(l), "+s"(j)); \
  const int m = l & 15,                \
            k8 = l & 7;
    const int j = j0;
    auto sync = [=](int v) __attribute__((always_inline)) {
      ORDER;
      ((vi*)SY[j])[l] = v;
      ORDER;
      while (__builtin_amdgcn_ballot_w32(((vi*)SY[m])[l] < v))
        __builtin_amdgcn_s_sleep(1);
      ORDER;
    };
    auto room = [=](int chunks, int entries) __attribute__((always_inline)) {
      while (1) {
        const v2i f = *(vv*)&FRE[m][l];
        if (!__builtin_amdgcn_ballot_w32(f[0] < chunks || f[1] < entries)) break;
        __builtin_amdgcn_s_sleep(1);
      }
      ORDER;
    };
    int CB = 0, EB = 0, freed = 0;
    v2i x[16], sa;
    const char* a_;
    const unsigned char* sa_at;
#define ASK(td, item)                                                               \
  {                                                                                 \
    const int rows = ((td) >> 8 & 15) + 1, r0 = (td) >> 12,                         \
              rt = (l & 3) + (l >> 3 & 1) * 4 + (l >> 4) * 8;                       \
    const char* a =                                                                 \
        act + (size_t)(r0 + (rt < rows ? rt : 0)) * K + j * 256 + (l >> 2 & 1) * 8; \
    a_ = a;                                                                         \
    UNROLL for (int c = 0; c < 16; c++) x[c] =                                      \
        __builtin_amdgcn_global_load_tr8_b64_v2i32((g2*)(a + c * 16));              \
    const int ar = r0 + (m < rows ? m : 0);                                         \
    sa_at = NEAR ? as + ((size_t)(j >> 3) * act_rows + ar) * 64 + (j & 7) * 8       \
                 : as + (size_t)ar * 128 + j * 8;                                   \
    sa = *(const v2i*)sa_at;                                                        \
  }
    if (td >= 0) {
      ASK(td, item)
      ORDER;
      if (l == 0)
        __hip_atomic_fetch_add(&ASKED, 1, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    _Pragma("nounroll") for (int n = 0; td >= 0; n++) {
      FRESH
      const int e = td & 0x7f, rows = (td >> 8 & 15) + 1, sl = item & 15;
      const int kept = RFL(td >> 7 & 1);
      const unsigned below = (1u << m) - 1;
      const int lane = (int)(LD char*)&LA[(l >> 4) * 8],
                NONE = 1 << 20;
      const int item2 = ITEM(n + 1), td2 = NEXT_TD(n);
      const int have = max(0, min(8, rows - (l >> 4) * 8));
      const unsigned long long keep = have == 8 ? ~0ull : (1ull << (have * 8)) - 1;
      const int klo = (int)keep, khi = (int)(keep >> 32);
#ifdef BESIDE
      unsigned bl[16];
      for (Wait wait;; wait.again()) {
        int signs = 0;
        UNROLL for (int c = 0; c < 16; c++) {
          x[c] = v2i{x[c][0] & klo, x[c][1] & khi};
          const int both = x[c][0] | x[c][1];
          signs |= both;
          bl[c] = __builtin_amdgcn_ballot_w32((both & 0x7f7f7f7f) != 0);
        }
        if (__builtin_expect(!__builtin_amdgcn_ballot_w32((signs & 0x80808080) != 0), 1)) break;
        int none = 0;
        UNROLL for (int c = 0; c < 16; c++) none |= no_code(x[c][0]) | no_code(x[c][1]);
        if (!__builtin_amdgcn_ballot_w32(none != 0)) break;
#define TWO(k) "global_load_tr8_b64 %" #k ", %16, off offset:16*" #k " scope:SCOPE_DEV\n\t"
        asm volatile("s_wait_alu depctr_va_vdst(0)\n\t" TWO(0) TWO(1) TWO(2) TWO(3) TWO(4) TWO(5) TWO(6) TWO(7) TWO(8) TWO(9) TWO(10) TWO(11) TWO(12) TWO(13) TWO(14) TWO(15)
                     "s_wait_alu depctr_vm_vsrc(0)\n\ts_wait_loadcnt 0x0"
                     : "=&v"(x[0]), "=&v"(x[1]), "=&v"(x[2]), "=&v"(x[3]), "=&v"(x[4]), "=&v"(x[5]), "=&v"(x[6]), "=&v"(x[7]), "=&v"(x[8]),
                       "=&v"(x[9]), "=&v"(x[10]), "=&v"(x[11]), "=&v"(x[12]), "=&v"(x[13]), "=&v"(x[14]), "=&v"(x[15])
                     : "v"(a_) : "memory");
#undef TWO
      }
#endif
      unsigned bits[8], fs;
      int live, at, mine, after, mp = 0;
      {
#ifndef BESIDE
        unsigned bl[16];
        UNROLL for (int c = 0; c < 16; c++) {
          x[c] = v2i{x[c][0] & klo, x[c][1] & khi};
          bl[c] = __builtin_amdgcn_ballot_w32(((x[c][0] | x[c][1]) & 0x7f7f7f7f) != 0);
        }
#endif
        int full = 0;
        mine = 0;
        UNROLL for (int i = 0; i < 8; i++) {
          const unsigned b0 = bl[2 * i] | bl[2 * i] >> 16,
                         b1 = bl[2 * i + 1] | bl[2 * i + 1] >> 16;
          bits[i] = (b0 & 0xffffu) | b1 << 16;
          const int cnt = __builtin_popcount(bits[i]);
          full |= cnt > 16;
          mine += cnt;
        }
        if (l == 0) CNT[j] = mine | full << 24;
        sync(3 * n + 1);
        const int cv = CNT[m], c0 = cv & 0xfff;
        int s0 = c0 | (m < j ? c0 << 16 : 0), s1 = (cv >> 24) << m;
        UNROLL for (int q = 8; q; q >>= 1) s0 += __shfl_xor(s0, q, 32);
        UNROLL for (int q = 8; q; q >>= 1) s1 += __shfl_xor(s1, q, 32);
        live = RFL(s0) & 0xffff, at = (unsigned)RFL(s0) >> 16;
        fs = RFL(s1);
        after = j == 15 ? 0 : RL(cv, (j + 1) & 15) & 0xfff;
      }
      const int full = fs >> j & 1, ne = 16 + __builtin_popcount(fs),
                e1 = EB + j + __builtin_popcount(fs & ((1u << j) - 1)),
                nch = (live + CH - 1) / CH, base = CB % NC * CH + at;
      {
        int before = 0, lf = l;
        asm volatile("" : "+v"(lf));
        int il[8];
        UNROLL for (int q = 0; q < 8; q++) {
          mp = writelane(before, q, mp);
          mp = writelane(before, q + 16, mp);
          il[q] = __builtin_amdgcn_mbcnt_lo(bits[q], before);
          before += __builtin_popcount(bits[q]);
        }
        const int list = (int)(LD char*)&I[at];
        UNROLL for (int q = 0; q < 8; q++) il[q] =
            __builtin_amdgcn_inverse_ballot_w32(bits[q]) ? list + 2 * il[q] : NONE;
        UNROLL for (int q = 0; q < 8; q++) {
          const int ch = (j * 8 + q) * 32 + lf;
          *(LD unsigned short*)il[q] =
              NEAR ? ch & 63 | near_down_die(e, sl, ch) << 6 | ch >> 6 << 7 : ch;
        }
      }
      sync(3 * n + 2);
      const char* wb = W + ((size_t)e << 24) + (NEAR ? (size_t)(sl & 7) << 21 : (size_t)sl << 20);
      int C = CB + ((j - CB) & 15), cs = C % NC;
      auto fetch = [&](bool wait) __attribute__((always_inline)) {
        _Pragma("nounroll") for (; C < CB + nch; C += 16) {
          if (C >= freed + NC) {
            if (!wait) return;
            freed = C - NC + 1;
            room(freed, 0);
          }
          const int rows2 = ((LD int*)&I[(C - CB) * CH])[k8] & (NEAR ? 0x1fff1fff : 0x0fff0fff);
          const unsigned long long from = (unsigned long long)wb;
          const int to = (int)(LD char*)LW + cs * CH * STRIDE,
                    landed = (int)(LD char*)&LND[j] >> 3 & 0xffff;
          const v4i where = {(int)(1u << 31 | 1), RFL(to), RFL((int)from),
                             RFL((int)((unsigned)(from >> 32) | 1u << 31))},
                    first = {RL(rows2, 0), RL(rows2, 1), RL(rows2, 2), RL(rows2, 3)},
                    second = {RL(rows2, 4), RL(rows2, 5), RL(rows2, 6), RL(rows2, 7)};
          const v8i shape = {1 << 25 | 5 << 22 | 1 << 20 | 1 << 18, RFL(landed | 256 << 16),
                             (NEAR ? 2 * K : K) << 16, 256 << 16, CH, 256, 0, 0};
#define GATHER(hint) \
  "tensor_load_to_lds %0, %1, %2, %3 " hint "\n\tv_nop_e32\n\tv_nop_e32\n"
#if KEEP
          asm volatile(
              "s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\t"
              "MOVER_ROOMs_cmp_eq_u32 %4, 0\n\ts_cbranch_scc1 .Lonce%=\n\t" GATHER("")
              "\ts_branch .Lnext%=\n.Lonce%=:\n\t" GATHER("th:TH_LOAD_NT") ".Lnext%=:"
              : : "s"(where), "s"(shape), "s"(first), "s"(second), "s"(kept)
              : "memory", "scc");
#else
          asm volatile(
              "s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\tMOVER_ROOM" GATHER("th:TH_LOAD_NT")
              : : "s"(where), "s"(shape), "s"(first), "s"(second) : "memory");
#endif
          cs += 16;
          if (cs >= NC) cs -= NC;
        }
      };
      fetch(false);
      int to[16];
      UNROLL for (int c = 0; c < 16; c++) {
        const unsigned h = c & 1 ? bits[c / 2] >> 16 : bits[c / 2] & 0xffffu;
        const int q = __builtin_popcount(h & below) +
                      (c & 1 ? __builtin_popcount(bits[c / 2] & 0xffffu) : 0);
        to[c] = __builtin_amdgcn_inverse_ballot_w32(h | h << 16)
                    ? lane + (c & 2 ? q ^ 8 : q) * 16
                    : NONE;
      }
      room(0, EB + ne - NE);
      const int b00 = (unsigned)e1 % NE, b01 = (unsigned)(e1 + 1) % NE;
      const v4i zero = {0, 0, 0, 0};
#define CLEAR(b) \
  UNROLL for (int i = 0; i < 4; i++) * (l4*)&LA[(b) * 2048 + i * 512 + l * 16] = zero;
      CLEAR(b00)
      if (full) {
        CLEAR(b01)
        UNROLL for (int c = 0; c < 16; c++) to[c] +=
            to[c] >= lane + 256 ? (b01 - b00) * 2048 - 256 : 0;
      }
#undef CLEAR
      UNROLL for (int c = 0; c < 16; c++) {
        *(l2*)(to[c] + b00 * 2048 + (c / 2) * 256) = x[c];
      }
#ifdef BESIDE
      for (Wait wait; __builtin_expect(__builtin_amdgcn_ballot_w32(no_scale(sa[0]) || no_scale(sa[1])) != 0, 0);) {
        wait.again();
        asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_load_b64 %0, %1, off scope:SCOPE_DEV\n\ts_wait_alu depctr_vm_vsrc(0)\n\ts_wait_loadcnt 0x0" : "=&v"(sa) : "v"(sa_at) : "memory");
      }
#endif
      if (m >= rows) sa = v2i{0x7f7f7f7f, 0x7f7f7f7f};
      const int e_next =
          e1 + 1 + full + 1 + (int)(fs >> (j + 1) & 1);
      const unsigned rk[4] = {(unsigned)__builtin_amdgcn_permlane16(
                                  mp, mp, 0x00000000u, 0x22222222u, false, false),
                              (unsigned)__builtin_amdgcn_permlane16(
                                  mp, mp, 0x11111111u, 0x33333333u, false, false),
                              (unsigned)__builtin_amdgcn_permlane16(
                                  mp, mp, 0x44444444u, 0x66666666u, false, false),
                              (unsigned)__builtin_amdgcn_permlane16(
                                  mp, mp, 0x55555555u, 0x77777777u, false, false)};
      const int rk0 = base + (l & 7) + (l >> 4) * 8,
                need = CB + (at + mine + CH - 1) / CH;
#define META(p, b)                                                                   \
  {                                                                                  \
    unsigned q[4];                                                                   \
    UNROLL for (int i = 0; i < 4; i++) {                                             \
      const unsigned o = (rk[i] + rk0 + p * 16) % R;                                 \
      q[i] = (o * STRIDE + (unsigned)(LD char*)LW) >> 3;                             \
    }                                                                                \
    AD[b][l] = v2i{(int)(q[0] | q[1] << 16), (int)(q[2] | q[3] << 16)};              \
    *(l2*)((l < 16 ? 0 : NONE) + (int)(LD char*)&ES[b][m]) = sa;                     \
    if (l == 16)                                                                     \
      ES[b][16] = v2i{                                                               \
          (int)(need | (CB + (p == 0 && full ? at : at + mine + after) / CH) << 16), \
          (int)((e1 + p) | (p == 0 && full ? e1 + 1 : e_next) << 16)};               \
  }
      META(0, b00)
      if (full) META(1, b01)
#undef META
      if (j == 0 && l == 0) {
        CL[n & 3] = v4i{item, td, EB, (int)(ne | fs << 16)};
        CBS[n & 3] = CB + nch;
      }
      ORDER;
      ((vi*)SY[j])[l] = 3 * n + 3;
      ORDER;
      if (td2 >= 0) ASK(td2, item2)
      fetch(true);
      CB += nch;
      EB += ne;
      item = item2;
      td = td2;
    }
#undef ASK_LIVE
#undef ASK
    asm volatile("s_wait_tensorcnt 0x0" : : : "memory");
    return;
  }

  const int par = w >> 3, wo = w & 7;
  const int l1 = l;
  v2i sb[2][8];
#define SCALES(k, td, item)                                                   \
  {                                                                           \
    const v2i* p =                                                            \
        (const v2i*)(WS + ((size_t)((td) & 0x7f) << 20) +                     \
                     (size_t)((item) & 15) * 65536 + (2 * (k) + par) * 4096 + \
                     wo * 512 + (size_t)((unsigned)l1 * 8u));                 \
    UNROLL for (int h = 0; h < 2; h++) sb[h][k] =                             \
        __builtin_nontemporal_load(&p[h * 32]);                               \
  }
  if (td < 0) return;
  while (RFL(*(vi*)&ASKED) < NLW) __builtin_amdgcn_s_sleep(1);
  ORDER;
  UNROLL for (int k = 0; k < 8; k++) SCALES(k, td, item)
#define FRESHC                \
  int l = l1;                 \
  asm volatile("" : "+v"(l)); \
  const int m = l & 15, k8 = l & 7;
      const int odd = l >> 3 & 1,
                la = ((l & 3) + odd * 4) * 16 + (l >> 2 & 1) * 8 + (l >> 4) * 384;
  _Pragma("nounroll") for (int n = 0;; n++) {
    FRESHC
    while (__builtin_amdgcn_ballot_w32(((vi*)SY[m])[l] < 3 * n + 3))
      __builtin_amdgcn_s_sleep(1);
    ORDER;
    const v4i ds = CL[n & 3];
    const int EB = RFL(ds[2]), pk = RFL(ds[3]), rows = (td >> 8 & 15) + 1,
              r0 = td >> 12, sl = item & 15;
    const int ne = pk & 63, CE = RFL(CBS[n & 3]);
    const unsigned twice =
        (unsigned)pk >> 16 >>
        par;
    const int item2 = ITEM(n + 1), td2 = NEXT_TD(n);
    v8f acc[4] = {};
    int landed, ad0, ad1, ad2, ad3, en, fr, done, need,
        e_abs = EB + (par ? 1 + ((unsigned)pk >> 16 & 1) : 0);
    unsigned behind;
    v2i sa, ad_, sa_;
#define META(k)                \
  {                            \
    en = (unsigned)e_abs % NE; \
    ORDER;                     \
    ad_ = *(l2*)&AD[en][l];    \
    sa_ = *(l2*)&ES[en][l];    \
    landed = *(vi*)&LND[m]; \
  }
#define LATE (START - landed < ((need - m + 15) >> 4))
#define READY                                                \
  {                                                          \
    ad0 = (ad_[0] & 0xffff) * 8 + wo * 32;                   \
    ad1 = ((unsigned)ad_[0] >> 16) * 8 + wo * 32;            \
    ad2 = (ad_[1] & 0xffff) * 8 + wo * 32;                   \
    ad3 = ((unsigned)ad_[1] >> 16) * 8 + wo * 32;            \
    sa = sa_;                                                \
    const unsigned h0 = RL(sa_[0], 16), h1 = RL(sa_[1], 16); \
    need = h0 & 0xffff;                                      \
    fr = h0 >> 16;                                           \
    done = h1 & 0xffff;                                      \
    e_abs = h1 >> 16;                                        \
    behind = __builtin_amdgcn_ballot_w32(LATE);              \
  }
    META(0) READY v16i a, b[2];
    int at, fr0, done0;
    unsigned long long ka;
#define WAIT_ROWS(k)                            \
  while (__builtin_expect(behind != 0, 0)) {    \
    __builtin_amdgcn_s_sleep(1);                \
    landed = *(vi*)&LND[m];                  \
    behind = __builtin_amdgcn_ballot_w32(LATE); \
  }                                             \
  ORDER;
#define ACTS                                                 \
  UNROLL for (int q = 0; q < 8; q++) {                       \
    const v2i v = __builtin_amdgcn_ds_load_tr8_b64_v2i32(    \
        (l2*)&LA[(q & 1 ? at ^ 128 : at) + (q >> 1) * 512]); \
    a[q * 2] = v[0];                                         \
    a[q * 2 + 1] = v[1];                                     \
  }
#define TR(c, q, ad)                                                           \
  {                                                                            \
    const v2i v = __builtin_amdgcn_ds_load_tr4_b64_v2i32((l2*)(ad + (c) * 8)); \
    b[(c) & 1][q * 2] = v[0];                                                  \
    b[(c) & 1][q * 2 + 1] = v[1];                                              \
  }
#define ROWS(c) TR(c, 0, ad0) TR(c, 1, ad1) TR(c, 2, ad2) TR(c, 3, ad3)
#define MM(c, k)                                               \
  acc[c] = __builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4( \
      0, a, 4, b[(c) & 1], 0, acc[c], 0, 0, ka, (c) & 1, 0,    \
      __builtin_bit_cast(unsigned long long, sb[(c) >> 1][k]), 0, 0)
#define FENCE __builtin_amdgcn_sched_barrier(0);
#define STEP(k, next)                                \
  {                                                  \
    WAIT_ROWS(k)                                     \
    at = en * 2048 + la, fr0 = fr, done0 = e_abs;    \
    ka = __builtin_bit_cast(unsigned long long, sa); \
    META(next) ACTS ROWS(0) ROWS(1) MM(0, k);        \
    FENCE ROWS(2) MM(1, k);                          \
    FENCE ROWS(3) READY MM(2, k);                    \
    MM(3, k);                                        \
    ORDER;                                           \
    *(vv*)&FRE[w][l] = v2i{fr0, done0};              \
    ORDER;                                           \
  }
    UNROLL for (int k = 0; k < 8; k++) {
      if (__builtin_expect(twice >> 2 * k & 1, 0)) STEP(k, k)
      STEP(k, min(k + 1, 7))
      if (__builtin_expect(td2 >= 0, 0)) SCALES(k, td2, item2)
    }
#undef STEP
#undef TR
#undef ROWS
#undef MM
    ORDER;
    *(vv*)&FRE[w][l] = v2i{CE, EB + ne};
    ORDER;
    const int half = l >> 4;
    if (!par) {
      while (RFL(((vi*)OUT[wo])[l]) < n)
        __builtin_amdgcn_s_sleep(1);
      ORDER;
      UNROLL for (int i = 0; i < 8; i++) {
        if (i >= rows) break;
        const v8f a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
        const f4 v = {a0[i], a1[i], a2[i], a3[i]};
        PS[wo][i][l] = __builtin_bit_cast(v4i, v);
      }
      ORDER;
      ((vi*)SUM[wo])[l] = n + 1;
      ORDER;
    } else {
      while (RFL(((vi*)SUM[wo])[l]) <= n) __builtin_amdgcn_s_sleep(1);
      ORDER;
      const int ot = (int)(LD char*)&PS[wo][0][0], NONE = 1 << 20;
      _Pragma("nounroll") for (int g = 0; g < min(rows, 8); g += 4) {
        f4 v[4];
        UNROLL for (int i = 0; i < 4; i++) v[i] =
            __builtin_bit_cast(f4, *(l4*)&PS[wo][g + i][l]);
        ORDER;
        f4 u[4];
        float sq[4];
        UNROLL for (int c = 0; c < 4; c++) {
          const v8f ac = acc[c];
          UNROLL for (int i = 0; i < 4; i++) u[i][c] = g ? ac[4 + i] : ac[i];
        }
        UNROLL for (int i = 0; i < 4; i++) {
          u[i] += v[i];
          sq[i] = u[i].x * u[i].x + u[i].y * u[i].y + u[i].z * u[i].z + u[i].w * u[i].w;
        }
        UNROLL for (int q = 8; q; q >>= 1) UNROLL for (int i = 0; i < 4; i++) sq[i] +=
            __shfl_xor(sq[i], q, 32);
        UNROLL for (int i = 0; i < 4; i++) {
          UNROLL for (int c = 0; c < 4; c++) *
              (LD __bf16*)(ot + ((half * 8 + g + i) * 64 + c * 16 + m) * 2) =
              (__bf16)u[i][c];
          *(LD float*)((m ? NONE : (int)(LD char*)&SQ[wo][half * 8]) + (g + i) * 4) =
              sq[i];
        }
      }
      ORDER;
      if (l < rows) squares[(size_t)(r0 + l) * 128 + sl * 8 + wo] = SQ[wo][m];
      UNROLL for (int i = 0; i < 4; i++) {
        const int row = i * 4 + (l >> 3);
        if (i * 4 >= rows) break;
        const v4i u = *(l4*)(ot + row * 128 + k8 * 16);
        if (row < rows)
          *(v4i*)(y + (size_t)(r0 + row) * 8192 + sl * 512 + wo * 64 + k8 * 8) = u;
      }
      ORDER;
      ((vi*)OUT[wo])[l] = n + 1;
      ORDER;
    }
    if (td2 < 0) break;
    td = td2;
    item = item2;
  }
}
CODE_END
""".replace("MOVER_ROOM", MOVER_ROOM)
)


_FLAGS = [
    "-mllvm",
    "-amdgpu-kernarg-preload-count=14",
    "-mllvm",
    "-amdgpu-expert-scheduling-mode",
]


@dataclass(slots=True)
class DownRows:
    values: torch.Tensor
    scales: (
        torch.Tensor
    )
    near: bool = False
    sample: tuple | None = None

    @property
    def shape(self) -> torch.Size:
        return torch.Size((self.values.shape[0], INTERMEDIATE, HIDDEN))


def fits(hidden: int, intermediate: int) -> bool:
    return (hidden, intermediate) == (HIDDEN, INTERMEDIATE)


def serves(num_tokens: int) -> bool:
    return 0 < num_tokens <= MAX_ROWS


@torch.no_grad()
def relayout_(weight: torch.Tensor, scale: torch.Tensor) -> DownRows:
    E = weight.shape[0]
    assert weight.shape == (E, HIDDEN, INTERMEDIATE // 2) and weight.is_contiguous()
    assert scale.shape == (E, HIDDEN, INTERMEDIATE // 32) and scale.is_contiguous()
    per_slice = HIDDEN // _SLICES
    values = weight.data.view(torch.uint8).view(
        E, _SLICES, INTERMEDIATE, per_slice // 2
    )
    scales = scale.data.view(torch.uint8).view(E, _SLICES, _STEPS, per_slice, -1)
    for e in range(E):
        w = weight.data[e].view(torch.uint8)
        nibbles = torch.stack((w & 15, w >> 4), -1).flatten(1)
        rows = (nibbles[0::2] | (nibbles[1::2] << 4)).T
        values[e] = rows.reshape(INTERMEDIATE, _SLICES, -1).transpose(0, 1)
        by_output = scales[e].clone().view(_SLICES, per_slice, _STEPS, -1)
        scales[e] = by_output.transpose(1, 2)
    return DownRows(values, scales)


@functools.cache
def _hip() -> ctypes.CDLL:
    path = os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so")
    if not os.path.exists(path):
        with open("/proc/self/maps") as f:
            path = next(x.split()[-1] for x in f if "libamdhip64.so" in x)
    lib = ctypes.CDLL(path)
    p = ctypes.c_void_p
    lib.hipModuleLoadData.argtypes = [ctypes.POINTER(p), ctypes.c_char_p]
    lib.hipModuleGetFunction.argtypes = [ctypes.POINTER(p), p, ctypes.c_char_p]
    lib.hipModuleLaunchKernel.argtypes = [p] + [ctypes.c_uint] * 7 + [p, p, p]
    return lib


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed: HIP error {rc}")


@functools.cache
def _function(
    name: str, device: int, defines: tuple[str, ...] = ()
) -> ctypes.c_void_p:
    return load_kernel(_SOURCE, name, (*_FLAGS, *defines))


def load_kernel(source: str, name: str, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    """Kernel `name` of `source`, for the current GPU."""
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = build_hip(source, [*defines, *placement_flags(source)])
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, name.encode())
    _check(rc, f"kernel {name}")
    return fn


@functools.cache
def ext_launch():
    launch, p, u32 = _hip().hipExtModuleLaunchKernel, ctypes.c_void_p, ctypes.c_uint32
    launch.argtypes = [p, *[u32] * 6, ctypes.c_size_t, *[p] * 5, u32]
    return launch


def launch_kernel(
    fn: ctypes.c_void_p, form: str, args: tuple, groups: int, threads: int, beside: bool = False
):
    packed = struct.pack(form, *args)
    buf = ctypes.create_string_buffer(packed, len(packed))
    size = ctypes.c_size_t(len(packed))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream, grid = torch.cuda.current_stream().cuda_stream, (groups, 1, 1, threads, 1, 1)
    if beside:
        grid, extra_at = (groups * threads, *grid[1:]), ctypes.addressof(extra)
        _check(ext_launch()(fn, *grid, 0, stream, None, extra_at, None, None, 1), "launch beside")
        return
    rc = _hip().hipModuleLaunchKernel(fn, *grid, 0, stream, None, ctypes.addressof(extra))
    _check(rc, "launch")


def _form(near: bool, keep: bool, beside: bool) -> tuple[str, ...]:
    on = {"-DNEAR=1": near, "-DKEEP=1": keep, "-DBESIDE=1": beside}
    return tuple(define for define, wanted in on.items() if wanted)


def prepare_beside(device: int) -> None:
    """Builds what only recorded steps launch, outside of a recording."""
    for keep in (False, True):
        _function("down_rows", device, _form(True, keep, True))


def down(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: DownRows,
    tiles: torch.Tensor,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    defines: tuple[str, ...] = (),
    keep: bool = False,
    beside: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = act.shape[0]
    assert act.shape == (n, INTERMEDIATE) and act.is_contiguous()
    assert act_scale.shape == (n, INTERMEDIATE // 32) and act_scale.is_contiguous()
    assert tiles.dtype == torch.int32 and tiles.is_contiguous()
    assert weight.values.shape[0] <= 128
    logger.info_once("Row-skipping expert down kernel serves decode steps.")
    if out is None:
        y = torch.empty(n, HIDDEN, dtype=torch.bfloat16, device=act.device)
        squares = torch.empty(n, 128, dtype=torch.float32, device=act.device)
    else:
        y, squares = (x[:n] for x in out)
        assert y.shape == (n, HIDDEN) and squares.shape == (n, 128)
    tensors = (act, act_scale, weight.values, weight.scales, tiles, y, squares)
    args = (*(t.data_ptr() for t in tensors), tiles.shape[0], n)
    form = _form(weight.near, keep, beside)
    fn = _function("down_rows", act.device.index, (*form, *defines))
    launch_kernel(fn, "<7Q2i", args, _GROUPS, _THREADS, beside)
    return y, squares
