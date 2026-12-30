# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experts' half of a decode step of few rows in one launch: tables, both MXFP4 matrices, norm
behind each expert and weighted sum."""

import ctypes
import functools
import os
import struct

import torch

from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip

from ..stages import Rows, Turns, starts_early, tag_set
from .front_gfx1250 import (
    _COMMON,
    _FLAGS,
    _GROUPS,
    LOCAL_EXPERTS,
    SIZE,
    TOP_K,
    RoutedRows,
    _launch,
)
from .expert_ring_gfx1250 import RING_TILES, ring_defines
from .near_weights_gfx1250 import wanted

FEW = 64
_WAVES = 32
_COUNTS = 6
_CODES = SIZE + SIZE // 32
_SUMS = FEW * _CODES // (2 * SIZE) + 1

_LAYER = r"""
#ifndef LINE_TILE
#define LINE_TILE 135
#endif
#define LINE_START 60
#define LEAD 6
constexpr int HEIGHT = 16, NW = CODE_WAVES, NL = 8, NM = NW - NL, SLOTS = 32, SLOT = 8192 + 512,
              XP = D / 2 + 72, XSP = D / 32 + 8, POOL = 280 * 1024, START = 1 << 20,
              FEW = 64, WM = FEW / 32, FETCH = 16, KU = 16, KD = 8,
              TILES = 96;
#ifdef ROWS_FIRST
constexpr int ROOM = 3 * HEIGHT, ABREAST = NM - 3;
#else
constexpr int ROOM = 2 * HEIGHT, ABREAST = NM - 1;
#endif
static_assert((POOL - ROOM * XP) / SLOT >= ABREAST, "every block of a pass has a slot");
static_assert(E + (FEW * TOPK - E) / HEIGHT <= TILES);
constexpr int SUM = 3, NS = 16, BRING = SUM + NS, OWN = D / (NS * 32);
static_assert(BRING + 2 <= ABREAST);
constexpr long COUNTS = 2 * TILES * 256;
static_assert(COUNTS == 6 * D * 2, "_COUNTS");
struct Args {
  const char *info, *codes, *scales;
  const float *coef;
  const char *W, *S, *W2, *S2;
  unsigned char *act, *scale;
  char *set;
  long other;
  const float *factor;
  unsigned short *out;
  char *out8;
  unsigned *tags;
  float eps;
  int T, number, tag;
  char *lay;
  long lay_bytes;
};
__device__ __forceinline__ unsigned round_(float f) {
  const unsigned b = __float_as_uint(f);
  return (b + 0x7fffu + (b >> 16 & 1u)) >> 16;
}
template <int Q> __device__ __forceinline__ int across(int v) {
  if (Q == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, true, false);
  return __builtin_amdgcn_update_dpp(v, v, 0x160 + (Q & 15), 15, 15, true);
}
template <int Q> __device__ __forceinline__ float plus(float v) { return v + __int_as_float(across<Q>(__float_as_int(v))); }
__device__ __forceinline__ int before(int own) {
  int s = own;
  s += __builtin_amdgcn_update_dpp(0, s, 0x111, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x112, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x114, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x118, 15, 15, 1);
  const int half = __builtin_amdgcn_readlane(s, 15);
  return s + ((threadIdx.x & 31) >= 16 ? half : 0) - own;
}
""" + RING_TILES + r"""
#ifdef COPIES
constexpr int EXPERTS_ = EG;
#else
constexpr int EXPERTS_ = E;
#endif
constexpr int EXPERT = 0, FIRST = 1, ROWS = 2, WORDS = 3;
extern "C" __global__ __launch_bounds__(NW * 32) __attribute__((amdgpu_num_vgpr(128)))
    void expert_layer(
        const char *info, char *set, long other, int T_, int number_, const char *W, const char *S, const char *codes, const char *scales, const float *coef,
        const char *W2, const char *S2, unsigned char *act, unsigned char *scale, const float *factor, unsigned short *out, char *out8, unsigned *tags, float eps, int tag, char *lay, long lay_bytes
#ifdef COPIES
        , unsigned *tally
#endif
  ) {
  const Args a_{info, codes, scales, coef, W, S, W2, S2, act, scale, set, other, factor, out, out8, tags, eps, T_, number_, tag, lay, lay_bytes};
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) char RING[POOL];
  __shared__ __align__(16) unsigned char XS[ROOM][XSP];
  __shared__ __align__(16) unsigned MASK[EXPERTS_][WM];
  __shared__ int BASE[EXPERTS_];
  __shared__ __align__(16) v2i LND[NL][32];
  __shared__ __align__(16) int USED[SLOTS][32];
  __shared__ int BEHIND;
  __shared__ __align__(16) int TAB[2 * WORDS + 1];
  __shared__ int TOKEN[2][HEIGHT];
  __shared__ int ACT[2];
  __shared__ float PART[TOPK][NS];
  __shared__ int CNT[8];
  const int T = a_.T, number = a_.number;
  const int t = threadIdx.x, l = t & 31, m = l & 15, hk = l >> 4, w = RFL(t >> 5);
  const Dealt own_ = dealt(NG);
  const int share = own_.share, side = own_.side;
  const int words = (T + 31) >> 5;
  const int ib = blockIdx.x, mine = (ib & 7) * 2 + (ib >> 3 & 1) + (ib >> 4) * 16;
  int *const count = (int *)a_.set;
  char *const down_rows = a_.set + COUNTS;
  const auto say = [&](int i) __attribute__((always_inline)) {
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (l == 0) __hip_atomic_fetch_add((int *)&CNT[i], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  };
  const auto wait_for = [&](int i, int waves) __attribute__((always_inline)) {
    ORDER;
    for (Deadline wait; RFL(((vi *)CNT)[i]) < waves; wait.check()) __builtin_amdgcn_s_sleep(1);
    ORDER;
  };
  if (w < NL) LND[w][l] = v2i{START, START};
  if (w < SLOTS / 2) UNROLL for (int i = 0; i < 2; i++) USED[w + i * 16][l] = 0;
  if (t < EXPERTS_ * WM) ((LD unsigned *)MASK)[t] = 0;
#ifdef COPIES
  if (t < EXPERTS_) BASE[t] = -1;
#endif
  if (t < 8) CNT[t] = 0;
  if (t < 2) ACT[t] = 0;
  if (t == 0) BEHIND = 0;
#ifdef ROWS_FIRST
  __shared__ int IN;
  if (t == 1) IN = 0;
#endif
  lbar();
  if (w == NW - 2) {
    DELAY
    if (!l && ib < TILES) UNROLL for (int i = 0; i < 2; i++) *(int *)(a_.set + a_.other + (i * TILES + ib) * 256) = -1;
    v4i *const rows = (v4i *)(a_.set + a_.other + COUNTS + (size_t)ib * T * 256);
    NOUNROLL for (int i = l; i < T * 16; i += 32) rows[i] = v4i{-1, -1, -1, -1};
    if (!a_.tags) {
#ifndef NOT_LAID
      NOUNROLL for (int i = ib; i * 512 < T * (D + D / 32); i += NG) *(v4i *)(a_.out8 + a_.other + i * 512 + l * 16) = v4i{-1, -1, -1, -1};
#endif
    }
    if (a_.lay) NOUNROLL for (long i = ib; i * 512 < a_.lay_bytes; i += NG) *(v4i *)(a_.lay + i * 512 + l * 16) = v4i{-1, -1, -1, -1};
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
  }
  const auto bring = [&](const char *from, const char *scale, int r, int place) __attribute__((always_inline)) {
    const int to = (int)(LD char *)RING + POOL - (place + 1) * XP + l * 16;
    UNROLL for (int i = 0; i < 4; i++) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(from + (size_t)r * (D / 2) + l * 16 + i * 512), (l4 *)(to + i * 512), 0, SE_NT);
    if (l < 8) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)scale, (l4 *)&XS[place][l * 16], 0, SE_NT);
  };
  const auto row_there = [&](int r) __attribute__((always_inline)) {
    const char *const at = info + (size_t)r * INFO;
    v4i q;
    for (Deadline wait;; wait.check()) {
      ASK(q, at, 0);
      ASKED;
      HERE(q);
      if (!__builtin_amdgcn_ballot_w32(q[3] != number)) break;
      __builtin_amdgcn_s_sleep(1);
    }
    ORDER;
    return q;
  };
#ifdef ROWS_FIRST
  constexpr int BRINGERS = 8, FROM = NL + SUM + NS - BRINGERS;
  if (w >= FROM && w < FROM + BRINGERS)
    NOUNROLL for (int r = w - FROM; r < T; r += BRINGERS) {
      row_there(r);
      bring(a_.codes, a_.scales + (size_t)r * (D / 32) + l * 16, r, r);
      __builtin_amdgcn_s_wait_asynccnt(0);
      DELAY
      ORDER;
      if (l == 0) __hip_atomic_fetch_or(&IN, 1 << r, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
#endif
  if (w < words) {
    const int r = w * 32 + l;
    v4i q;
    const char *const at = info + (size_t)min(r, T - 1) * INFO;
    const auto enter = [&]() __attribute__((always_inline)) {
      UNROLL for (int k = 0; k < TOPK; k++) {
        const int slot = q[k >> 2] >> 8 * (k & 3) & 255;
#ifdef COPIES
        const bool counts = q[0] != -1;
#else
        const bool counts = slot < E;
#endif
        const int to = counts ? (int)(LD char *)MASK + (slot * WM + w) * 4 : 1 << 20;
        __hip_atomic_fetch_or((LD unsigned *)to, 1u << l, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      }
    };
#ifdef ROWS_FIRST
    bool due = r < T;
    for (Deadline wait;; wait.check()) {
      ASK(q, at, 0);
      ASKED;
      HERE(q);
      if (due && q[2] == number) due = false, enter();
      if (!__builtin_amdgcn_ballot_w32(due)) break;
      __builtin_amdgcn_s_sleep(1);
    }
#else
    for (Deadline wait;; wait.check()) {
      ASK(q, at, 0);
      ASKED;
      HERE(q);
      if (!__builtin_amdgcn_ballot_w32(r < T && q[2] != number)) break;
      __builtin_amdgcn_s_sleep(2);
    }
    ORDER;
    if (r >= T) q = v4i{-1, -1, 0, 0};
    enter();
#endif
    say(0);
  }
  if (w == NL + 1 || w == NL + 2) {
    wait_for(0, words);
    const int j = w - (NL + 1);
#ifdef COPIES
    unsigned picked[4][2];
    static_assert(WM == 2);
    UNROLL for (int g = 0; g < 4; g++) {
      const v4i q = *(l4 *)MASK[g * E + l * 2];
      picked[g][0] = __builtin_popcount(q[0]) + __builtin_popcount(q[1]), picked[g][1] = __builtin_popcount(q[2]) + __builtin_popcount(q[3]);
    }
    int h[4];
    deal(picked, h);
    const Order o_ = in_order(h);
    if (!j) UNROLL for (int k = 0; k < 4; k++) if (h[k]) BASE[expert_of(l, k)] = o_.row[k];
    const int n = o_.tiles, lo = share * n >> 1, hi = (share + 1) * n >> 1, want = lo / PER + j;
    const bool some = want * PER < hi && hi > lo;
    const Found f = tile_at(o_, want);
    const int d = f.nth, expert = expert_of(f.lane, f.k);
    if (l == 0) {
      TAB[j * WORDS + EXPERT] = place_of(f.lane, f.k);
      TAB[j * WORDS + FIRST] = f.first;
      TAB[j * WORDS + ROWS] = some ? f.rows : 0;
      if (j == 0) TAB[2 * WORDS] = n;
    }
#else
    int h[2] = {0, 0};
    UNROLL for (int i = 0; i < WM; i++) UNROLL for (int e = 0; e < 2; e++) h[e] += __builtin_popcount(MASK[l * 2 + e][i]);
    const int z0 = (h[0] + HEIGHT - 1) / HEIGHT, z1 = (h[1] + HEIGHT - 1) / HEIGHT,
              own = (h[0] + h[1]) | (z0 + z1) << 16, s = before(own),
              n = __builtin_amdgcn_readlane(s + own, 31) >> 16;
    if (!j) {
      BASE[l * 2] = s;
      BASE[l * 2 + 1] = s + (h[0] | z0 << 16);
    }
    const int lo = share * n >> 1, hi = (share + 1) * n >> 1, want = lo / PER + j;
    const bool some = want * PER < hi && hi > lo;
    const int d0 = want - (s >> 16), d1 = d0 - z0, r0 = s & 0xffff, r1 = r0 + h[0];
    const unsigned in0 = __builtin_amdgcn_ballot_w32((unsigned)d0 < (unsigned)z0),
                   in1 = __builtin_amdgcn_ballot_w32((unsigned)d1 < (unsigned)z1);
    const int i = in1 != 0, win = __builtin_ctz(in0 | in1 | 1u << 31),
              d = __builtin_amdgcn_readlane(i ? d1 : d0, win),
              H = __builtin_amdgcn_readlane(i ? h[1] : h[0], win),
              first = __builtin_amdgcn_readlane(i ? r1 : r0, win) + d * HEIGHT;
    if (l == 0) {
      TAB[j * WORDS + EXPERT] = win * 2 + i;
      TAB[j * WORDS + FIRST] = first;
      TAB[j * WORDS + ROWS] = some ? min(HEIGHT, H - d * HEIGHT) : 0;
      if (j == 0) TAB[2 * WORDS] = n;
    }
    const int expert = win * 2 + i;
#endif
    say(4);
#ifndef ROWS_FIRST
    int rank = -d * HEIGHT;
    UNROLL for (int q = 0; q < WM; q++) {
      const unsigned k = RFL(MASK[expert][q]);
      const int at = __builtin_amdgcn_mbcnt_lo(k, rank);
      if ((k >> l & 1) && (unsigned)at < HEIGHT) TOKEN[j][at] = q * 32 + l;
      rank += __builtin_popcount(k);
    }
#endif
    say(1);
#ifdef COPIES
    if (!ib && j) add_tally(MASK, o_, tally);
#endif
  }
#if defined(COPIES) && defined(ROWS_FIRST)
  constexpr int MOST = 8, QUARTERS = 2;
  if (w >= NL + BRING && w < NL + BRING + 2 * QUARTERS) {
    static_assert(COPIES == 32, "16 lanes have two such experts each");
    const int part = w - (NL + BRING);
    unsigned asked = 0;
    for (Deadline wait;; wait.check()) {
      ORDER;
      const bool all = RFL(((vi *)CNT)[0]) >= words;
      ORDER;
      const v4i q = wait.looks < 1024 ? *(volatile l4 *)MASK[ME * E + l * 2] : v4i{};
      unsigned stay = __builtin_amdgcn_ballot_w32(l >= 16 && (q[0] | q[1])) >> 16 | (__builtin_amdgcn_ballot_w32(l >= 16 && (q[2] | q[3])) & 0xffff0000u);
      NOUNROLL for (unsigned left = stay & ~asked; left && __builtin_popcount(asked) < MOST; left &= left - 1) {
        const int at = __builtin_ctz(left), e = 32 + (at & 15) * 2 + (at >> 4);
        INTO_L2(a_.W + near_block(e, share * 2 + (part & 1) + side * 256, 0, 9) + (part >> 1) * 8192 + l * 256);
        asked |= 1u << at;
      }
      if (all) break;
      __builtin_amdgcn_s_sleep(1);
    }
  }
#endif
  wait_for(4, 2);
  const long long begun = w == NW - 1 ? wall_clock64() : 0;
  const int tab_ = TAB[min(l, 2 * WORDS)];
#define TILE(j, word) __builtin_amdgcn_readlane(tab_, (j) * WORDS + (word))
  const int n = __builtin_amdgcn_readlane(tab_, 2 * WORDS);
  const int b0 = share * n >> 1, nb = ((share + 1) * n >> 1) - b0, t0 = b0 / PER, chunks = nb * (KU + KD), wm = w - NL;
  const int n0 = TILE(0, ROWS);
#ifdef ROWS_FIRST
  const int acts = T, all = T + n0 + TILE(1, ROWS);
#else
  const int acts = 0, all = n0 + TILE(1, ROWS);
#endif
  const int ring = min(SLOTS, (POOL - all * XP) / SLOT);
  const auto pass = [&](int base) __attribute__((always_inline)) { return min(ABREAST, nb - base); };
#ifndef ROWS_FIRST
  if (wm >= 0 && wm < FETCH) {
    wait_for(1, 2);
    NOUNROLL for (int r = wm; r < all; r += FETCH) {
      const int row = RFL(TOKEN[r >= n0][r - (r >= n0 ? n0 : 0)]);
      row_there(row);
      bring(a_.codes, a_.scales + (size_t)row * (D / 32) + l * 16, row, r);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    DELAY
    say(2);
  }
#endif
  const auto watch = [&]() __attribute__((always_inline)) {
    const int one = l < NL ? START - ((vi *)&LND[l][0])[0] : 0;
    int in = 0;
    UNROLL for (int i = 0; i < NL; i++) in += __builtin_amdgcn_readlane(one, i);
    if (in >= chunks) return false;
    const int now = (int)min(wall_clock64() - begun, 1ll << 20),
              due = (now - LINE_START) * 256 / (LINE_TILE * n);
    if (l == 0) *(vi *)&BEHIND = in * 256 / chunks + LEAD < due;
    ORDER;
    return true;
  };
  if (w == NW - 1) {
    for (Deadline wait; watch(); wait.check()) {}
    return;
  }
  if (w < NL) {
    const int ex[2] = {TILE(0, EXPERT), TILE(1, EXPERT)};
    int acts_there = 0, down = 0, kc = 0, b = w, sl = w, freed = 0, behind = 0, base = 0, np = pass(0);
    const auto settle = [&]() __attribute__((always_inline)) {
      while (b >= np && np > 0) {
        b -= np;
        if (++kc == (down ? KD : KU)) {
          kc = 0;
          base += np;
          if (base == nb && !down) down = 1, base = 0;
          np = pass(base);
        }
      }
    };
    settle();
    NOUNROLL for (int c = w; c < chunks; c += NL) {
      const int B = b0 + base + b, e = ex[B / PER - t0];
      const size_t strip = B % PER + side * PER;
      const char *p, *ps;
      if (down) {
        p = a_.W2 + (NEAR ? near_block(e, strip * 2, kc >> 2, 8) + (kc & 3) * 4096 : ((size_t)e << 23) + (strip << 16) + kc * 4096);
        ps = a_.S2 + ((size_t)e << 19) + strip * 4096 + kc * 512;
      } else {
        p = a_.W + (NEAR ? near_block(e, strip * 4, kc >> 3, 9) + (kc & 7) * 2048 : ((size_t)e << 24) + (strip << 17) + kc * 2048);
        ps = a_.S + ((size_t)e << 20) + strip * 8192 + kc * 256;
      }
      p += l * 16;
      ps += down ? l * 16 : (l >> 4) * 4096 + m * 16;
      const int slot = (int)(LD char *)RING + sl * SLOT;
      const char *from[16];
      int to[16], ts = slot + 8192 + l * 16;
      UNROLL for (int r = 0; r < 16; r++) {
        from[r] = p + (down ? (r >> 3) * 32768 + (r & 7) * 512 : (r >> 2) * 32768 + (r & 3) * 512);
        to[r] = slot + r * 512 + l * 16;
        asm volatile("" : "+v"(from[r]), "+v"(to[r]));
      }
      asm volatile("" : "+v"(ps), "+v"(ts));
#ifdef HOLD_DOWN
      if (down && !RFL(acts_there))
        __builtin_amdgcn_s_wait_asynccnt(0);
      else
#endif
      if (RFL(behind))
        __builtin_amdgcn_s_wait_asynccnt(35);
      else
        __builtin_amdgcn_s_wait_asynccnt(17);
      for (Deadline wait; __builtin_amdgcn_ballot_w32(freed < c - ring + 1); wait.check()) {
        __builtin_amdgcn_s_sleep(1);
        freed = ((vi *)USED[sl])[l];
      }
      ORDER;
      DELAY
      UNROLL for (int r = 0; r < 16; r++) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)from[r], (l4 *)to[r], 0, 1);
      __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)ps, (l4 *)ts, 0, 1);
      __builtin_amdgcn_ds_atomic_async_barrier_arrive_b64((LD long *)&LND[w][l]);
      sl += NL;
      if (sl >= ring) sl -= ring;
      freed = ((vi *)USED[sl])[l];
      behind = *(vi *)&BEHIND;
#ifdef HOLD_DOWN
      acts_there = ((vi *)ACT)[0];
#endif
      b += NL;
      settle();
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    say(7);
    return;
  }
  struct Operands {
    v16i A, W0, W1;
    int ka, kb;
  };
  struct Addresses {
    int x, w, ka, kb;
  };
  int xl = hk * 16 - (m + 1) * XP, wl = m * 16 + hk * 256, al = m * XSP, bl = l * 4;
  asm volatile("" : "+v"(xl), "+v"(wl), "+v"(al), "+v"(bl));
  const auto addresses = [&](int sl, int xb, int k) __attribute__((always_inline)) {
    const int from = (int)(LD char *)RING + sl * SLOT;
    return Addresses{(int)(LD char *)RING + POOL - xb * XP + k * 64 + xl, from + wl,
                     (int)(LD unsigned char *)XS + xb * XSP + k * 4 + al, from + 8192 + bl};
  };
  const auto fetch = [&](const Addresses &a, int k, int w0, int w1, int kb) __attribute__((always_inline)) {
    Operands p;
    UNROLL for (int q = 0; q < 2; q++) {
      const v4i x = *(l4 *)(a.x + k * 64 + q * 32), v = *(l4 *)(a.w + w0 + k * 1024 + q * 512),
                u = *(l4 *)(a.w + w1 + k * 1024 + q * 512);
      UNROLL for (int o = 0; o < 4; o++) {
        p.A[q * 4 + o] = x[o];
        p.W0[q * 4 + o] = v[o];
        p.W1[q * 4 + o] = u[o];
      }
    }
    p.ka = *(LD int *)(a.ka + k * 4);
    p.kb = *(LD int *)(a.kb + kb + k * 128);
    return p;
  };
  const auto product = [&](const Operands &p, v8f (&acc)[2]) __attribute__((always_inline)) {
    acc[0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, p.A, 4, p.W0, 0, acc[0], 0, 0, p.ka, 0, 0, p.kb, 0, 0);
    acc[1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, p.A, 4, p.W1, 0, acc[1], 0, 0, p.ka, 1, 0, p.kb, 0, 0);
  };
  const auto landed = [&](int c) __attribute__((always_inline)) {
    ORDER;
    const int v = START - ((vi *)&LND[c & (NL - 1)][l])[0];
    ORDER;
    return v;
  };
  const auto stream = [&](int c, int np, int steps, auto &&place, auto &&quarter, auto &&times) __attribute__((always_inline)) {
    const int step = np % ring;
    int sl = c % ring, kc = 0, in = landed(c);
    const auto here = [&]() __attribute__((always_inline)) { return __builtin_amdgcn_ballot_w32(in < (c >> 3) + 1) == 0; };
    const auto wait_here = [&]() __attribute__((always_inline)) {
      for (Deadline wait; !here(); wait.check()) {
        __builtin_amdgcn_s_sleep(1);
        in = landed(c);
      }
    };
    wait_here();
    Addresses a = place(sl, 0);
    Operands p = quarter(a, 0), q = quarter(a, 1);
    NOUNROLL for (;;) {
      in = landed(c + np);
      times(p, 0);
      p = quarter(a, 2);
      times(q, 1);
      q = quarter(a, 3);
      ORDER;
      ((vi *)USED[sl])[l] = c + 1;
      ORDER;
      times(p, 0);
      if (++kc == steps) {
        times(q, 1);
        break;
      }
      c += np;
      sl += step;
      if (sl >= ring) sl -= ring;
      a = place(sl, kc);
      DELAY
      if (here()) {
        p = quarter(a, 0);
        times(q, 1);
      } else {
        times(q, 1);
        wait_here();
        p = quarter(a, 0);
      }
      q = quarter(a, 1);
    }
  };
#ifndef ROWS_FIRST
  if (wm < min(nb, ABREAST)) wait_for(2, FETCH);
#endif
  NOUNROLL for (int base = 0; base + wm < nb && wm < ABREAST; base += ABREAST) {
    const int B = b0 + base + wm, q = B / PER - t0;
#ifdef ROWS_FIRST
    constexpr int xb = 0;
    const int place = TILE(q, EXPERT);
#ifdef COPIES
    const unsigned its = RFL(MASK[place < E ? ME * E + place : PREVIOUS * E + place - E][0]);
#else
    const unsigned its = RFL(MASK[place][0]);
#endif
    ORDER;
    for (Deadline wait; its & ~RFL(*(vi *)&IN); wait.check()) __builtin_amdgcn_s_sleep(1);
    ORDER;
    int row = 0, nth = 0;
    NOUNROLL for (unsigned left = its; left; left &= left - 1, nth++) row = m == nth ? __builtin_ctz(left) : row;
    xl = hk * 16 - (row + 1) * XP, al = row * XSP;
    asm volatile("" : "+v"(xl), "+v"(al));
#else
    const int xb = q ? n0 : 0;
#endif
    v8f acc[2][2] = {};
    stream(base * KU + wm, pass(base), KU, [&](int sl, int kc) __attribute__((always_inline)) { return addresses(sl, xb, kc * 2); },
           [&](const Addresses &a, int i) __attribute__((always_inline)) { return fetch(a, i >> 1, (i & 1) * 4096, (i & 1) * 4096 + 2048, (i & 1) * 256); },
           [&](const Operands &p, int c) __attribute__((always_inline)) { product(p, acc[c]); });
    const int rows = TILE(q, ROWS), r0 = TILE(q, FIRST), at = B % PER;
    unsigned char *y = a_.act + (size_t)(r0 + hk * 8) * (D / 2) + (at + side * PER) * 16,
                  *ys = NEAR ? a_.scale + ((size_t)side * T * TOPK + r0 + hk * 8) * (D / 64) + at
                             : a_.scale + (size_t)(r0 + hk * 8) * (D / 32) + at;
    int lane = m;
    asm volatile("" : "+v"(lane));
    UNROLL for (int r = 0; r < 8; r++) {
      if (r >= rows) break;
      float v[4], top = 0;
      UNROLL for (int c = 0; c < 4; c++) {
        const float own = acc[c / 2][c % 2][r], other = __shfl_xor(own, 1, 32),
                    gate = lane & 1 ? other : own, up = lane & 1 ? own : other,
                    d = 1.0f + __builtin_amdgcn_exp2f(gate * -1.4426950408889634f);
        v[c] = (float)(__bf16)(gate * __builtin_amdgcn_rcpf(d) * up);
        top = fmaxf(top, fabsf(v[c]));
      }
      UNROLL for (int q = 8; q > 1; q >>= 1) top = fmaxf(top, __shfl_xor(top, q, 32));
      const int sc = scale_of(top);
      v4i o;
      UNROLL for (int c = 0; c < 4; c++) {
        vf8 z = {};
        z[0] = v[c];
        z[1] = __shfl_xor(v[c], 2, 32);
        unsigned b = (__builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(z, two_to(sc)) & 255) << (lane >> 2) * 8;
        b |= __shfl_xor(b, 4, 32);
        o[c] = b | __shfl_xor(b, 8, 32);
      }
      if (hk * 8 + r < rows && lane == 0) {
        *(v4i *)(y + r * (D / 2)) = o;
        ys[r * (NEAR ? D / 64 : D / 32)] = sc;
      }
    }
    DELAY
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    if (l == 0) __hip_atomic_fetch_add(count + (side * TILES + B / PER) * 64, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (wm == BRING || wm == BRING + 1) {
    const int q = wm - BRING, rows = TILE(q, ROWS), first = TILE(q, FIRST);
    if (rows) {
      const int *const its = count + (t0 + q) * 64;
      for (Deadline wait;; wait.check()) {
        const int lower = __hip_atomic_load(its, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), upper = __hip_atomic_load(its + TILES * 64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (RFL(lower + upper) == 128 - 2) break;
        __builtin_amdgcn_s_sleep(1);
      }
      ORDER;
      NOUNROLL for (int r = 0; r < rows; r++) {
        const size_t row = first + r;
        const unsigned char *const s = a_.scale + (NEAR ? ((size_t)(l >> 2) * T * TOPK + row) * (D / 64) + (l & 3) * 16 : row * (D / 32) + l * 16);
        bring((const char *)a_.act, (const char *)s, row, acts + (q ? n0 : 0) + r);
      }
      __builtin_amdgcn_s_wait_asynccnt(0);
      DELAY
      ORDER;
      if (l == 0) ((vi *)ACT)[q] = 1;
      ORDER;
    }
  }
  NOUNROLL for (int base = 0; base + wm < nb && wm < ABREAST; base += ABREAST) {
    const int B = b0 + base + wm, q = B / PER - t0, xb = acts + (q ? n0 : 0);
#ifdef ROWS_FIRST
    xl = hk * 16 - (m + 1) * XP, al = m * XSP;
    asm volatile("" : "+v"(xl), "+v"(al));
#endif
    ORDER;
    for (Deadline wait; !RFL(((vi *)ACT)[q]); wait.check()) __builtin_amdgcn_s_sleep(1);
    ORDER;
    v8f acc[2] = {};
    stream(nb * KU + base * KD + wm, pass(base), KD, [&](int sl, int kc) __attribute__((always_inline)) { return addresses(sl, xb, kc * 4); },
           [&](const Addresses &a, int i) __attribute__((always_inline)) { return fetch(a, i, 0, 4096, 0); },
           [&](const Operands &p, int) __attribute__((always_inline)) { product(p, acc); });
    const int rows = TILE(q, ROWS), r0 = TILE(q, FIRST);
    char *const y = down_rows + (size_t)r0 * (D * 2) + (B % PER + side * PER) * 64;
    int own = l;
    asm volatile("" : "+v"(own));
    const int lane = own & 7, eight = (own >> 3 & 1) * 16, lower = own >> 4 << 3;
    unsigned v[8];
    typedef __bf16 b2 __attribute__((ext_vector_type(2)));
    UNROLL for (int r = 0; r < 8; r++) v[r] = __builtin_bit_cast(unsigned, b2{(__bf16)acc[0][r], (__bf16)acc[1][r]});
    UNROLL for (int q = 4; q; q >>= 1) UNROLL for (int r = 0; r < 8; r++) if (!(r & q)) {
      const bool low = !(lane & q);
      unsigned a = v[r], b = v[r | q];
      asm volatile("" : "+v"(a), "+v"(b));
      const unsigned got = __shfl_xor(low ? b : a, q, 32);
      v[r] = low ? a : got;
      v[r | q] = low ? got : b;
    }
    typedef unsigned v4u __attribute__((vector_size(16)));
    v4u o[2];
    UNROLL for (int i = 0; i < 4; i++) {
      o[0][i] = min((v[2 * i] & 0xffff) | v[2 * i + 1] << 16, ~1u);
      o[1][i] = min(v[2 * i] >> 16 | (v[2 * i + 1] & 0xffff0000u), ~1u);
    }
    const int row = lower + lane;
    DELAY
    if (row < rows) UNROLL for (int s = 0; s < 2; s++) *(v4u *)(y + (size_t)row * (D * 2) + s * 32 + eight) = o[s];
  }
  if (mine < T && wm >= SUM && wm < SUM + NS) {
    const int part = wm - SUM, col = part * 32 + l;
    v4f f[OWN / 4];
    UNROLL for (int i = 0; i < OWN / 4; i++) f[i] = ((const v4f *)(a_.factor + col * OWN))[i];
    wait_for(1, 2);
    const v4i picks = row_there(mine);
    const int four = l & 4 ? picks[1] : picks[0];
#ifdef COPIES
    const int there = four >> 8 * (l & 3) & 255, base_ = BASE[there];
    const bool here_ = four != -1 && base_ >= 0;
    int at_ = base_;
#else
    const int slot = four >> 8 * (l & 3) & 255, there = slot < E ? slot : 0;
    const bool here_ = slot < E;
    int at_ = BASE[there] & 0xffff;
#endif
    UNROLL for (int i = 0; i < WM; i++) at_ += __builtin_popcount(MASK[there][i] & (mine >= i * 32 + 32 ? ~0u : mine < i * 32 ? 0u : (1u << (mine & 31)) - 1));
    const unsigned ours = __builtin_amdgcn_ballot_w32(l < TOPK && here_);
    const int routes = __builtin_popcount(ours), nth = __builtin_popcount(ours & ((1u << (l & 7)) - 1));
    int lane_[TOPK];
    {
      unsigned left = ours;
      UNROLL for (int k = 0; k < TOPK; k++) lane_[k] = left ? __builtin_ctz(left) : 0, left &= left - 1;
    }
#define EACH_ROUTE(k) UNROLL for (int k = 0; k < TOPK; k++) if (k < routes)
    const float weight = __hip_atomic_load(a_.coef + mine * TOPK + (l & 7), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    wait_for(7, NL);
    v4i v[TOPK];
    const int along = col * (OWN * 2);
    const char *from[TOPK];
    UNROLL for (int k = 0; k < TOPK; k++) from[k] = down_rows + (size_t)__builtin_amdgcn_readlane(at_, lane_[k]) * (D * 2);
    for (Deadline wait;; wait.check()) {
      EACH_ROUTE(k)
        asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_load_b128 %0, %1, %2 scope:SCOPE_SE\n\ts_wait_alu depctr_vm_vsrc(0)" : "=&v"(v[k]) : "v"(along), "s"(from[k]) : "memory");
      ASKED;
      UNROLL for (int k = 0; k < TOPK; k++) asm volatile("" : : "s"(from[k]));
      unsigned most = 0;
      EACH_ROUTE(k) {
        HERE(v[k]);
        UNROLL for (int i = 0; i < 4; i++) most = max(most, (unsigned)v[k][i]);
      }
      if (!__builtin_amdgcn_ballot_w32(most == ~0u)) break;
      __builtin_amdgcn_s_sleep(1);
    }
    const auto value = [&](int k, int i) __attribute__((always_inline)) {
      const unsigned u = v[k][i / 2];
      return __uint_as_float(i & 1 ? u & 0xffff0000u : u << 16) * f[i / 4][i % 4];
    };
    EACH_ROUTE(k) {
      float s = 0;
      UNROLL for (int i = 0; i < OWN; i++) {
        const float z = value(k, i);
        s = fmaf(z, z, s);
      }
      s = plus<16>(plus<8>(plus<4>(plus<2>(plus<1>(s)))));
      if (l == 0) PART[k][part] = s;
    }
    say(5);
    wait_for(5, NS);
    UNROLL for (int i = 0; i < OWN / 4; i++) HERE(f[i]);
    float sum[OWN] = {};
    {
      float s = 0;
      UNROLL for (int i = 0; i < NS; i++) s += PART[nth][i];
      s = weight * __builtin_amdgcn_rsqf(s * (1.f / D) + a_.eps);
      EACH_ROUTE(k) {
        const float by = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(s), lane_[k]));
        UNROLL for (int i = 0; i < OWN; i++) sum[i] = fmaf(value(k, i), by, sum[i]);
      }
    }
    v4i o;
    unsigned top = 0;
    UNROLL for (int i = 0; i < OWN; i += 2) {
      const unsigned a = round_(sum[i]), b = round_(sum[i + 1]);
      o[i / 2] = b << 16 | a;
      top = max(top, max(a & 0x7fffu, b & 0x7fffu));
    }
    if (a_.out8) {
      top = max(top, (unsigned)across<1>((int)top));
      top = max(top, (unsigned)across<2>((int)top));
      const unsigned bits = (top << 16) + 0x200000u;
      const int sc = bits >= 0x7f800000u ? 254 : max((int)(bits >> 23) - 8, 0);
      const float by = __uint_as_float((unsigned)max(sc, 1) << 23);
      typedef __bf16 b8 __attribute__((vector_size(16)));
      v2i c = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, o), by);
      UNROLL for (int i = 0; i < 2; i++) c[i] = c[i] == -1 ? 0x7f7f7f7f : c[i];
      int four = sc << 8 * (l >> 2 & 3);
      four |= across<4>(four);
      four |= across<8>(four);
      DELAY
      *(v2i *)(a_.out8 + (size_t)mine * D + col * OWN) = c;
      if (!m) *(int *)(a_.out8 + (size_t)T * D + mine * (D / 32) + col / 4) = four;
    }
    if (a_.out) *(v4i *)(a_.out + (size_t)mine * D + col * OWN) = o;
    if (!a_.tags) {
      return;
    }
    DELAY
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    int before_ = 0;
    if (l == 0) before_ = __hip_atomic_fetch_add((int *)&CNT[6], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    if (RFL(before_) == NS - 1 && l == 0)
      asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_store_b32 %0, %1, off scope:SCOPE_DEV\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"(a_.tags + mine * 32), "v"(a_.tag) : "memory");
  }
}
CODE_END
"""

_SOURCE = f"#define CODE_WAVES {_WAVES}\n" + _COMMON + _LAYER
_BUILDS = {"expert_layer": (), "expert_layer_near": ("-DNEAR=1",)}
_RING = ("-DFEWEST_FIRST",)
HEIGHT = 16
logger = init_logger(__name__)


def _rows_first(rows: int) -> tuple[str, ...]:
    if rows > HEIGHT or os.environ.get("VLLM_MUSE_EXPERT_ROWS_FIRST") == "0":
        return ()
    return ("-DROWS_FIRST", *("-DHOLD_DOWN",) * (os.environ.get("VLLM_MUSE_EXPERT_HOLD_DOWN") != "0"))


@functools.cache
def _function(device: int, defines: tuple[str, ...]) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, flags=(*_FLAGS, *defines))
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, b"expert_layer")
    _check(rc, "expert_layer")
    return fn


class ExpertLayer:

    def __init__(self, device: torch.device) -> None:
        for title, defines in _BUILDS.items():
            if title == "expert_layer" or wanted():
                for rows in (1, FEW):
                    _function(device.index, (*defines, *_rows_first(rows)))
        self.rank = 0
        self.tags = tag_set(device, 2, 32 * FEW)
        shape = 2, _COUNTS + FEW * TOP_K + _SUMS, SIZE
        self.sets = torch.empty(shape, dtype=torch.bfloat16, device=device)
        self.few = Turns(device, TOP_K * 2 * SIZE + _CODES, head=_COUNTS * 2 * SIZE)
        self.laid = [False, False]
        self.number = self.turn = self.rows = 0

    def ring(self, copies: int, rank: int) -> None:
        self.rank = rank
        kind = (*_BUILDS["expert_layer_near"], *_RING, *ring_defines(copies, rank))
        for rows in (1, FEW):
            _function(self.sets.device.index, (*kind, *_rows_first(rows)))

    def new_step(self) -> None:
        self.rows = 0
        self.few.new_step()

    def __call__(
        self,
        r: RoutedRows,
        up: torch.Tensor,
        up_scale: torch.Tensor,
        down: torch.Tensor,
        down_scale: torch.Tensor,
        factor: torch.Tensor,
        eps: float,
        *,
        codes: bool = False,
        near: bool = False,
        marks: bool = False,
        lay: tuple[int, int] = (0, 0),
        barrier: bool = True,
        tally: torch.Tensor | None = None,
        defines: tuple[str, ...] = (),
    ) -> tuple[Rows, tuple[torch.Tensor, ...]]:
        T, dev = r.picks.shape[0], r.picks.device
        assert 0 < T <= FEW and r.codes is not None and r.scales is not None
        assert up.numel() == LOCAL_EXPERTS * SIZE * SIZE
        assert up.stride() == (SIZE * SIZE, 1, SIZE * 8)
        assert up_scale.numel() == LOCAL_EXPERTS * SIZE * SIZE // 16
        assert up_scale.stride() == (SIZE * SIZE // 16, 1, SIZE)
        assert down.numel() == LOCAL_EXPERTS * SIZE * SIZE // 2
        assert down.stride() == (SIZE * SIZE // 2, 1, SIZE * 8)
        assert down_scale.numel() == LOCAL_EXPERTS * SIZE * SIZE // 32
        assert factor.shape == (SIZE,) and factor.dtype == torch.float32
        n = T * TOP_K
        early = starts_early()
        if early:
            self.rows, self.laid = T, [True, True]
        if not self.rows:
            used = _COUNTS + n + -(-T * _CODES // (2 * SIZE))
            self.sets[:, :used].view(torch.int32).fill_(-1)
            self.rows, self.turn, self.laid = T, 0, [True, True]
        assert T == self.rows, "the sets are laid out for one number of rows a step"
        act = torch.empty(n, SIZE // 2, dtype=torch.uint8, device=dev)
        scale = torch.empty(n, SIZE // 32, dtype=torch.uint8, device=dev)
        turn, self.turn = self.turn, 1 - self.turn
        self.number = self.number % 0x7FFFFFFF + 1
        set_, other = self.few.next() if early else (self.sets[turn], self.sets[1 - turn])
        tags = out = coded = None
        if marks:
            assert codes and self.laid[turn], "the marks of this buffer were not reset before use; restart the server"
            self.laid[turn], self.laid[1 - turn] = False, True
            coded = set_.view(-1).view(torch.uint8)[(_COUNTS + n) * 2 * SIZE :][: T * _CODES]
        else:
            assert not early, "these tags have two sets"
            tags = self.tags[turn]
            out = torch.empty(T, SIZE, dtype=torch.bfloat16, device=dev)
            if codes:
                coded = torch.empty(T * _CODES, dtype=torch.uint8, device=dev)
        pointers = (
            *(up, up_scale, r.codes, r.scales, r.coef),
            *(down, down_scale, act, scale, factor, out, coded, tags),
        )
        args = struct.pack(
            "<2Qq2i13QfiQq",
            *(r.info.data_ptr(), set_.data_ptr()),
            *(other.data_ptr() - set_.data_ptr(), T, r.number),
            *(0 if t is None else t.data_ptr() for t in pointers),
            *(eps, self.number),
            *lay,
        )
        kind = _BUILDS["expert_layer_near" if near else "expert_layer"]
        assert near or not r.copies
        if r.copies:
            assert tally is not None
            kind += (*_RING, *ring_defines(r.copies, self.rank))
            args += struct.pack("<Q", tally.data_ptr())
        if first := _rows_first(T):
            logger.info_once("Muse experts to %d rows: a group has all rows before it asks for weights", HEIGHT)
        fn = _function(dev.index, (*kind, *first, *defines))
        _launch(fn, _GROUPS, _WAVES * 32, args, not barrier, dev)
        if out is None:
            x = torch.empty(T, SIZE, dtype=torch.bfloat16, device="meta")
            return Rows(x, marks=True, codes=coded), (act, scale)
        return Rows(out, tags, self.number, codes=coded), (act, scale, out)
