# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experts' half of a decode step in one launch for layers with BF16 experts, weights packed to
12.25 bits a value without loss: tables, both matrices, norm and weighted sum."""

import ctypes
import functools
import struct

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.rocm_near_memory_gfx1250 import BLOCK, die_of
from vllm.model_executor.utils import refill_derived
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip

from ..stages import Rows, tag_set
from .expert_ring_gfx1250 import RING_TILES, ring_defines
from .front_gfx1250 import _COMMON, _FLAGS, _GROUPS, LOCAL_EXPERTS, SIZE, TOP_K, RoutedRows, _launch

logger = init_logger(__name__)

FEW = 128
_WAVES = 24
_TILES = 128
_USES = 2
_STRIP = 64
_BLOCKS = 25
_LISTED = 16

_LAYER = r"""
constexpr int HEIGHT = 16, NW = CODE_WAVES, NL = 8, NM = NW - NL, ABREAST = NM / 2,
              SUBS = 4, STEPS = D / (SUBS * 32), SLOT = 12544, BLKS = 25,
              UNDER_WAY = 26,
              XP = D * 2 + 16, POOL = 304 * 1024, SLOTS = 28, START = 1 << 20, FEW = 128, WM = FEW / 32, UPS = 64, DOWNS = 32, TILES = 128, NS = 16, OWN = D / (NS * 32);
typedef __attribute__((address_space(1))) v2i g2;
typedef LD v2i l2;
#define APART() __builtin_amdgcn_sched_barrier(0)
struct Eight { unsigned v[8]; };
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
__device__ __forceinline__ void open2(unsigned lo0, unsigned lo1, unsigned n, unsigned base, unsigned *o) {
  const unsigned a = ((n & 0x07070707u) + base) + ((n & 0x08080808u) << 4);
  const unsigned r = (n >> 4 & 0x07070707u) + base, b = (n & 0x80808080u) | (r & 0x7f7f7f7fu);
  o[0] = __builtin_amdgcn_perm(a, lo0, 0x05010400u), o[1] = __builtin_amdgcn_perm(a, lo0, 0x07030602u);
  o[2] = __builtin_amdgcn_perm(b, lo1, 0x05010400u), o[3] = __builtin_amdgcn_perm(b, lo1, 0x07030602u);
}
__device__ __forceinline__ size_t near_at(int J, int side) { return (size_t)J << 15 | (size_t)((side ^ __builtin_popcount(J & 0x924)) & 1) << 14; }
static_assert((POOL - HEIGHT * XP) / SLOT >= ABREAST, "every strip of a pass has a slot");
static_assert(E + (FEW * TOPK - E) / HEIGHT <= TILES);
constexpr int EXPERT = 0, FIRST = 1, ROWS = 2, WORDS = 3;
extern "C" __global__ __launch_bounds__(NW * 32) __attribute__((amdgpu_num_vgpr(160)))
    void expert_layer_bf16(const char *info, int *count, int T, int number, const char *P, const char *P2, const char *x, const float *coef, char *mid,
              char *rows_, const float *factor, unsigned short *out, char *out8, unsigned *tags, float eps, int tag
#ifdef COPIES
              , unsigned *tally
#endif
              ) {
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) char RING[POOL];
  __shared__ __align__(16) unsigned MASK[EXPERTS_][WM];
  __shared__ int BASE[EXPERTS_];
  __shared__ __align__(16) v2i LND[NL][32];
  __shared__ __align__(16) int USED[2][SLOTS][32];
  __shared__ __align__(16) int TAB[2 * WORDS + 1];
  __shared__ int TOKEN[2][HEIGHT];
  __shared__ int PICKS[2];
  __shared__ float PART[TOPK][NS];
  __shared__ int CNT[16];
  const int t = threadIdx.x, l = t & 31, m = l & 15, hk = l >> 4, w = RFL(t >> 5), wm = w - NL, ib = blockIdx.x, at_ = by_chiplet(ib);
  const int side = at_ >> 2 & 1, share = (at_ & 3) * 32 + ib / 8, words = (T + 31) >> 5;
  const int mine = (ib & 7) * 2 + (ib >> 3 & 1) + (ib >> 4) * 16;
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
  if (w < SLOTS / 2) UNROLL for (int i = 0; i < 4; i++) USED[i & 1][w + (i >> 1) * (SLOTS / 2)][l] = 0;
#ifdef COPIES
  UNROLL for (int i = 0; i < 2; i++) ((LD unsigned *)MASK)[t % (EXPERTS_ * WM / 2) + i * (EXPERTS_ * WM / 2)] = 0;
  if (t < EXPERTS_) BASE[t] = -1;
#else
  if (t < E * WM) ((LD unsigned *)MASK)[t] = 0;
#endif
  if (t < 16) CNT[t] = 0;
  lbar();
  if (w < words) {
    const int r = w * 32 + l;
    v4i q;
    const char *const at = info + (size_t)min(r, T - 1) * INFO;
    for (Deadline wait;; wait.check()) {
      ASK(q, at, 0);
      ASKED;
      HERE(q);
      if (!__builtin_amdgcn_ballot_w32(r < T && q[2] != number)) break;
      __builtin_amdgcn_s_sleep(2);
    }
    ORDER;
    if (r >= T) q = v4i{-1, -1, 0, 0};
    if (r == mine) UNROLL for (int i = 0; i < 2; i++) PICKS[i] = q[i];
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
    say(0);
  }
  if (w == NL + 1 || w == NL + 2) {
    wait_for(0, words);
    const int j = w - (NL + 1);
#ifdef COPIES
    unsigned picked[4][2] = {};
    UNROLL for (int g = 0; g < 4; g++) UNROLL for (int e = 0; e < 2; e++) UNROLL for (int i = 0; i < WM; i++) picked[g][e] += __builtin_popcount(MASK[g * E + l * 2 + e][i]);
    int h[4];
    deal(picked, h);
    const Order o_ = in_order(h);
    if (!j) UNROLL for (int k = 0; k < 4; k++) if (h[k]) BASE[expert_of(l, k)] = o_.row[k] | o_.tile[k] << 16;
    const int n = o_.tiles, lo = share * n >> 1, hi = (share + 1) * n >> 1, want = lo / UPS + j;
    const bool some = want * UPS < hi && hi > lo;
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
    const int lo = share * n >> 1, hi = (share + 1) * n >> 1, want = lo / UPS + j;
    const bool some = want * UPS < hi && hi > lo;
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
    int rank = -d * HEIGHT;
    UNROLL for (int q = 0; q < WM; q++) {
      const unsigned k = RFL(MASK[expert][q]);
      const int at = __builtin_amdgcn_mbcnt_lo(k, rank);
      if ((k >> l & 1) && (unsigned)at < HEIGHT) TOKEN[j][at] = q * 32 + l;
      rank += __builtin_popcount(k);
    }
    say(1);
#ifdef COPIES
    if (!ib && j) add_tally(MASK, o_, tally);
#endif
  }
  wait_for(4, 2);
  const int tab_ = TAB[min(l, 2 * WORDS)];
#define TILE(j, word) __builtin_amdgcn_readlane(tab_, (j) * WORDS + (word))
  const int n = __builtin_amdgcn_readlane(tab_, 2 * WORDS);
  const int u0 = share * n >> 1, nu = ((share + 1) * n >> 1) - u0, d0 = share * n >> 2, nd = ((share + 1) * n >> 2) - d0, t0 = u0 / UPS, chunks = (nu + nd) * STEPS;
  const int n0 = TILE(0, ROWS), n1 = TILE(1, ROWS), seq = n0 + n1 > 16, ring = min(SLOTS, (POOL - (seq ? max(n0, n1) : n0 + n1) * XP) / SLOT);
  const int c1 = seq ? min(nu, (t0 + 1) * UPS - u0) : nu, c2 = nu, c3 = nu + (seq ? min(nd, (t0 + 1) * DOWNS - d0) : nd), c4 = nu + nd;
  const auto wide = [&](int i) __attribute__((always_inline)) { return min(ABREAST, (i < c1 ? c1 : i < c2 ? c2 : i < c3 ? c3 : c4) - i); };
  if (w < NL) {
    const int ex[2] = {TILE(0, EXPERT), TILE(1, EXPERT)};
    const int by16 = l * 16, by8 = l * 8;
    int i0 = 0, np = wide(0), kc = 0, b = w, sl = w, freed = 0;
    const auto settle = [&]() __attribute__((always_inline)) {
      while (b >= np && np > 0) {
        b -= np;
        if (++kc == STEPS) kc = 0, i0 += np, np = wide(i0);
      }
      while (sl >= ring) sl -= ring;
    };
    settle();
    NOUNROLL for (int c = w; c < chunks; c += NL) {
      const int i = i0 + b, down = i >= nu, B = down ? d0 + i - nu : u0 + i, q = B / (down ? DOWNS : UPS), e = ex[q - t0], J = (B + (e - q) * (down ? DOWNS : UPS)) * BLKS;
      const char *const from = down ? P2 : P;
      const int to = (int)(LD char *)RING + sl * SLOT;
      const char *const low = from + near_at(J + (kc >> 1), side) + (kc & 1) * 8192, *const nib = from + near_at(J + 16 + (kc >> 2), side) + (kc & 3) * 4096 - 8192, *const bas = from + near_at(J + 24, side) + kc * 256;
      __builtin_amdgcn_s_wait_asynccnt(UNDER_WAY);
      for (Deadline wait; __builtin_amdgcn_ballot_w32(freed < c - ring + 1); wait.check()) {
        __builtin_amdgcn_s_sleep(1);
        freed = min(((vi *)USED[0][sl])[l], ((vi *)USED[1][sl])[l]);
      }
      ORDER;
      DELAY
#define GET(p, r) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)((p) + (size_t)(unsigned)by16), (l4 *)(to + by16), (r) * 512, 1);
#define GET8(p, r) GET(p, r) GET(p, r + 1) GET(p, r + 2) GET(p, r + 3) GET(p, r + 4) GET(p, r + 5) GET(p, r + 6) GET(p, r + 7)
      GET8(low, 0) GET8(low, 8) GET8(nib, 16)
      __builtin_amdgcn_global_load_async_to_lds_b64((g2 *)(bas + (size_t)(unsigned)by8), (l2 *)(to + 12288 + by8), 0, 1);
      __builtin_amdgcn_ds_atomic_async_barrier_arrive_b64((LD long *)&LND[w][l]);
      sl += NL;
      b += NL;
      settle();
      freed = min(((vi *)USED[0][sl])[l], ((vi *)USED[1][sl])[l]);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    return;
  }
  const auto place = [&](int r) __attribute__((always_inline)) { return (int)(LD char *)RING + POOL - (r + 1) * XP; };
  const int half = wm & 1, st = wm >> 1;
  wait_for(1, 2);
  int last = -1;
  NOUNROLL for (int s = 0; s < 4; s++) {
    const int lo = s == 0 ? 0 : s == 1 ? c1 : s == 2 ? c2 : c3, hi = s == 0 ? c1 : s == 1 ? c2 : s == 2 ? c3 : c4, down = s >> 1, only = s & 1;
    if (lo == hi) continue;
    if (last >= 0) wait_for(12 + last, NM);
    if (down) {
      const int at = seq ? only : min(l & 1, n1 ? 1 : 0);
      const int *const its = count + (t0 + at) * 64;
      for (Deadline wait;; wait.check()) {
        const int lower = __hip_atomic_load(its, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), upper = __hip_atomic_load(its + TILES * 64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (!__builtin_amdgcn_ballot_w32(lower + upper != 2 * UPS * 2)) break;
        __builtin_amdgcn_s_sleep(1);
      }
      ORDER;
    }
    const int have = seq ? (only ? n1 : n0) : n0 + n1;
    NOUNROLL for (int p = wm; p < have * 4; p += NM) {
      const int r = p >> 2, q = seq ? only : r >= n0, in = r - (!seq && q ? n0 : 0), first = (p & 3) * 2048 + l * 16;
      const char *const from = down ? mid + (size_t)(TILE(q, FIRST) + in) * (D * 2) : x + (size_t)RFL(TOKEN[q][in]) * (D * 2);
      v4i v[4];
      UNROLL for (int i = 0; i < 4; i++) v[i] = *(const g4 *)(from + first + i * 512);
      UNROLL for (int i = 0; i < 4; i++) *(l4 *)(place(r) + first + i * 512) = v[i];
    }
    say(8 + s);
    wait_for(8 + s, NM);
    int np;
    NOUNROLL for (int i0 = lo; i0 < hi; i0 += np) {
      np = min(ABREAST, hi - i0);
      if (st >= np) continue;
      const int i = i0 + st, B = down ? d0 + i - nu : u0 + i, q = B / (down ? DOWNS : UPS) - t0, strip = B & ((down ? DOWNS : UPS) - 1), rows = TILE(q, ROWS), r0 = !seq && q ? n0 : 0;
      const g4 *const list = (const g4 *)((down ? P2 : P) + near_at((B + (TILE(q, EXPERT) - t0 - q) * (down ? DOWNS : UPS)) * BLKS + 24, side) + 8192 + half * 2048 + m * 128);
      v4i few[2] = {list[0], list[1]};
      v8f acc[2] = {};
      const int step = np % ring, xl = place(r0 + min(m, rows - 1)) + hk * 32;
      int c = i0 * STEPS + st, sl = c % ring;
      NOUNROLL for (int kc = 0; kc < STEPS; kc++) {
        ORDER;
        for (Deadline wait; __builtin_amdgcn_ballot_w32(START - ((vi *)&LND[c & (NL - 1)][l])[0] < (c >> 3) + 1); wait.check()) __builtin_amdgcn_s_sleep(1);
        ORDER;
        const int from = (int)(LD char *)RING + sl * SLOT;
        v4i a[SUBS][2], lo4[SUBS][2];
        UNROLL for (int u = 0; u < SUBS; u++) UNROLL for (int k = 0; k < 2; k++) a[u][k] = *(l4 *)(xl + (kc * SUBS + u) * 64 + k * 16);
        v2i nb[SUBS][2];
        const v2i th = *(l2 *)(from + 12288 + m * 16 + half * 8);
        UNROLL for (int u = 0; u < SUBS; u++) UNROLL for (int k = 0; k < 2; k++) lo4[u][k] = *(l4 *)(from + (u * 4 + half * 2 + k) * 512 + l * 16), nb[u][k] = *(l2 *)(from + 8192 + (u * 4 + half * 2 + k) * 256 + l * 8);
        ORDER;
        ((vi *)USED[half][sl])[l] = c + 1;
        ORDER;
        UNROLL for (int u = 0; u < SUBS; u++) {
          const b16 xs = __builtin_bit_cast(b16, a[u]);
          UNROLL for (int k = 0; k < 2; k++) {
            Eight o;
            const unsigned base = __builtin_amdgcn_perm(0, (unsigned)th[k], u * 0x01010101u);
            open2(lo4[u][k][0], lo4[u][k][1], nb[u][k][0], base, o.v), open2(lo4[u][k][2], lo4[u][k][3], nb[u][k][1], base, o.v + 4);
            acc[k] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, xs, 0, __builtin_bit_cast(b16, o), 0, acc[k], 0, 0);
          }
        }
        c += np;
        sl += step;
        if (sl >= ring) sl -= ring;
      }
      const int xr = place(r0);
      NOUNROLL for (int at = 0;; ) {
        UNROLL for (int j = 0; j < 4; j++) {
          const int k = few[j >> 1][(j & 1) * 2], on = k < 0;
          if (!__builtin_amdgcn_ballot_w32(on)) break;
          const unsigned both = on ? (unsigned)few[j >> 1][(j & 1) * 2 + 1] : 0u;
          const float stored = -__uint_as_float(both & 0xffff0000u), value = __uint_as_float(both << 16);
          const bool second = k >> 12 & 1;
          unsigned short y[8];
          UNROLL for (int r = 0; r < 8; r++) y[r] = *(LD unsigned short *)(xr - min(hk * 8 + r, rows - 1) * XP + (k & 4095) * 2);
          UNROLL for (int r = 0; r < 8; r++) {
            const float f = __uint_as_float((unsigned)y[r] << 16), f0 = second ? 0.f : f, f1 = second ? f : 0.f;
            acc[0][r] = fmaf(f0, value, fmaf(f0, stored, acc[0][r]));
            acc[1][r] = fmaf(f1, value, fmaf(f1, stored, acc[1][r]));
          }
        }
        if (!__builtin_amdgcn_ballot_w32(few[1][2] < 0) || (at += 2) >= 8) break;
        few[0] = list[at], few[1] = list[at + 1];
      }
      DELAY
      if (!down) {
        char *const y = mid + (size_t)(TILE(q, FIRST) + hk * 8) * (D * 2) + side * D + strip * 64 + half * 32 + m * 2;
        UNROLL for (int r = 0; r < 8; r++) {
          const float gate = acc[0][r];
          unsigned z = round_(gate * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(gate * -1.4426950408889634f)) * acc[1][r]);
          z |= (unsigned)across<1>((int)z) << 16;
          if (hk * 8 + r < rows && !(l & 1)) *(unsigned *)(y + r * (D * 2)) = z;
        }
      } else {
        char *const y = rows_ + (size_t)(TILE(q, FIRST) + hk * 8) * (D * 4) + (strip * 2 + side) * 256 + half * 128 + m * 4;
        UNROLL for (int r = 0; r < 8; r++) if (hk * 8 + r < rows) UNROLL for (int k = 0; k < 2; k++) *(float *)(y + r * (D * 4) + k * 64) = acc[k][r];
      }
      asm volatile("s_wait_storecnt 0x0" : : : "memory");
      if (l == 0) __hip_atomic_fetch_add(count + ((down * 2 + side) * TILES + t0 + q) * 64, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    say(12 + s);
    last = s;
  }
  if (mine >= T) return;
  {
    const int part = wm, col = part * 32 + l;
    v4f f[OWN / 4];
    UNROLL for (int i = 0; i < OWN / 4; i++) f[i] = ((const v4f *)(factor + col * OWN))[i];
    const int slot = PICKS[l >> 2 & 1] >> 8 * (l & 3) & 255;
#ifdef COPIES
    const int there = slot, first = BASE[there];
    const bool own = l < TOPK && PICKS[0] != -1 && first >= 0;
#else
    const int there = slot < E ? slot : 0, first = BASE[there];
    const bool own = l < TOPK && slot < E;
#endif
    int rank = 0;
    UNROLL for (int i = 0; i < WM; i++) rank += __builtin_popcount(MASK[there][i] & (mine >= i * 32 + 32 ? ~0u : mine < i * 32 ? 0u : (1u << (mine & 31)) - 1));
    const int row = (first & 0xffff) + rank, tile = (first >> 16) + rank / HEIGHT;
    const unsigned ours = __builtin_amdgcn_ballot_w32(own);
    const int routes = __builtin_popcount(ours), nth = __builtin_popcount(ours & ((1u << (l & 7)) - 1));
    int lane_[TOPK];
    {
      unsigned left = ours;
      UNROLL for (int k = 0; k < TOPK; k++) lane_[k] = left ? __builtin_ctz(left) : 0, left &= left - 1;
    }
#define EACH_ROUTE(k) UNROLL for (int k = 0; k < TOPK; k++) if (k < routes)
    const float weight = __hip_atomic_load(coef + mine * TOPK + (l & 7), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const int *const its = count + (2 * TILES + tile) * 64;
    for (Deadline wait;; wait.check()) {
      const int lower = __hip_atomic_load(its, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), upper = __hip_atomic_load(its + TILES * 64, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (!__builtin_amdgcn_ballot_w32(own && lower + upper != 2 * DOWNS * 2)) break;
      __builtin_amdgcn_s_sleep(1);
    }
    ORDER;
    float v[TOPK][OWN];
    UNROLL for (int half_ = 0; half_ < 2; half_++) {
      v4f a[4][2];
      UNROLL for (int k = 0; k < 4; k++) if (half_ * 4 + k < routes) {
        const char *const from = rows_ + (size_t)__builtin_amdgcn_readlane(row, lane_[half_ * 4 + k]) * (D * 4) + col * (OWN * 4);
        UNROLL for (int i = 0; i < 2; i++) a[k][i] = *(const v4f *)(from + i * 16);
      }
      UNROLL for (int k = 0; k < 4; k++) if (half_ * 4 + k < routes) UNROLL for (int i = 0; i < OWN; i++) v[half_ * 4 + k][i] = a[k][i / 4][i % 4] * f[i / 4][i % 4];
    }
    EACH_ROUTE(k) {
      float s = 0;
      UNROLL for (int i = 0; i < OWN; i++) s = fmaf(v[k][i], v[k][i], s);
      s = plus<16>(plus<8>(plus<4>(plus<2>(plus<1>(s)))));
      if (l == 0) PART[k][part] = s;
    }
    say(5);
    wait_for(5, NS);
    float sum[OWN] = {};
    {
      float s = 0;
      UNROLL for (int i = 0; i < NS; i++) s += PART[nth][i];
      s = weight * __builtin_amdgcn_rsqf(s * (1.f / D) + eps);
      EACH_ROUTE(k) {
        const float by = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(s), lane_[k]));
        UNROLL for (int i = 0; i < OWN; i++) sum[i] = fmaf(v[k][i], by, sum[i]);
      }
    }
    v4i o;
    unsigned top = 0;
    UNROLL for (int i = 0; i < OWN; i += 2) {
      const unsigned a = round_(sum[i]), b = round_(sum[i + 1]);
      o[i / 2] = b << 16 | a;
      top = max(top, max(a & 0x7fffu, b & 0x7fffu));
    }
    if (out8) {
      top = max(top, (unsigned)across<1>((int)top));
      top = max(top, (unsigned)across<2>((int)top));
      const unsigned bits = (top << 16) + 0x200000u;
      const int sc = bits >= 0x7f800000u ? 254 : max((int)(bits >> 23) - 8, 0);
      const float by = __uint_as_float((unsigned)max(sc, 1) << 23);
      typedef __bf16 b8 __attribute__((vector_size(16)));
      const v2i c = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, o), by);
      int four = sc << 8 * (l >> 2 & 3);
      four |= across<4>(four);
      four |= across<8>(four);
      DELAY
      *(v2i *)(out8 + (size_t)mine * D + col * OWN) = c;
      if (!m) *(int *)(out8 + (size_t)T * D + mine * (D / 32) + col / 4) = four;
    }
    *(v4i *)(out + (size_t)mine * D + col * OWN) = o;
    DELAY
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    int before_ = 0;
    if (l == 0) before_ = __hip_atomic_fetch_add((int *)&CNT[6], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    if (RFL(before_) == NS - 1 && l == 0)
      asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_store_b32 %0, %1, off scope:SCOPE_DEV\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"(tags + mine * 32), "v"(tag) : "memory");
  }
}
CODE_END
"""
_SOURCE = f"#define CODE_WAVES {_WAVES}\n" + _COMMON + _LAYER


@functools.cache
def _function(device: int, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, flags=(*_FLAGS, *defines))
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, b"expert_layer_bf16")
    _check(rc, "expert_layer_bf16")
    return fn


def _columns(up: bool, device: torch.device) -> torch.Tensor:
    strips = 2 * SIZE // _STRIP if up else SIZE // _STRIP
    s, g, m = torch.meshgrid(
        *(torch.arange(n, device=device) for n in (strips, 4, 16)), indexing="ij"
    )
    if up:
        hidden = (s & 1) * SIZE // 2 + (s >> 1) * 32 + (g >> 1) * 16 + m
        return (hidden * 2 + (g & 1)).flatten(1)
    return (s * _STRIP + g * 16 + m).flatten(1)


def _lists(x: torch.Tensor, base: torch.Tensor, under: torch.Tensor) -> torch.Tensor | None:
    s, g, m, block, k = under.nonzero(as_tuple=True)
    value = x[s, g, m, block, k]
    stored = value & 0x80FF | base[s, g, m, block] << 8

    lists = torch.zeros(x.shape[0] * 32 * _LISTED, 2, dtype=torch.int32, device=x.device)
    key, order = ((s * 2 + (g >> 1)) * 16 + m).sort(stable=True)
    place = torch.arange(len(key), device=x.device) - torch.searchsorted(key, key)
    if len(key) and place.max() >= _LISTED:
        return None
    word = (block * 32 + k | (g & 1) << 12).int() | -(2**31)
    lists[key * _LISTED + place, 0] = word[order]
    lists[key * _LISTED + place, 1] = (stored << 16 | value)[order].int()
    return lists.view(x.shape[0], -1).view(torch.uint8)


def packed_order(blocks: int, places: range, device: torch.device) -> torch.Tensor:
    place = torch.arange(places.start, places.stop, device=device)[:, None, None]
    strip = torch.arange(blocks // _BLOCKS, device=device)[:, None]
    pair = (place * blocks // (2 * _BLOCKS) + (strip >> 1)) * _BLOCKS + torch.arange(_BLOCKS, device=device)
    return (pair << 1 | die_of(pair * 2 * BLOCK) ^ (strip & 1)).flatten(1)


@torch.no_grad()
def pack_experts(weight: torch.Tensor, room: int = 0) -> torch.Tensor | None:
    experts, inputs, outputs = weight.shape
    assert weight.dtype == torch.bfloat16 and inputs == SIZE and outputs in (SIZE, 2 * SIZE)
    dev, strips = weight.device, outputs // _STRIP
    columns = _columns(outputs != SIZE, dev).flatten()
    out = torch.zeros((experts + room) * strips * _BLOCKS * BLOCK, dtype=torch.uint8, device=dev)
    for e, one in enumerate(weight):
        x = one.t()[columns].contiguous().view(torch.int16).int() & 0xFFFF
        x = x.view(strips, 4, 16, SIZE // 32, 32)
        high = x >> 8 & 127
        base = (high.amax(-1) - 7).clamp(min=0)
        above = high - base[..., None]
        if (lists := _lists(x, base, above < 0)) is None:
            return None
        nibble = (x >> 15 << 3 | above.clamp(0, 7)).view(strips, 4, 16, 32, 4, 2, 2, 2, 4)
        nibble = nibble[..., 0, :] | nibble[..., 1, :] << 4
        packed = torch.zeros(strips, _BLOCKS, BLOCK, dtype=torch.uint8, device=dev)
        low = (x & 255).view(strips, 4, 16, 32, 4, 2, 16)
        packed[:, :16] = low.permute(0, 3, 4, 1, 5, 2, 6).reshape(strips, 16, BLOCK)
        packed[:, 16:24] = nibble.permute(0, 3, 4, 1, 5, 2, 6, 7).reshape(strips, 8, BLOCK)
        bases = base.view(strips, 4, 16, 32, 4).permute(0, 3, 2, 1, 4)
        packed[:, 24, : BLOCK // 2] = bases.reshape(strips, -1)
        packed[:, 24, BLOCK // 2 : BLOCK * 3 // 4] = lists
        block = packed_order(strips * _BLOCKS, range(e, e + 1), dev)
        out.view(-1, BLOCK)[block[0]] = packed.flatten(0, 1)
    return out


def wanted() -> bool:
    from ..more_weights import setting

    return setting("VLLM_MUSE_PACKED_EXPERTS", "1") != "0"


def keep_packed(layer: torch.nn.Module) -> None:
    from ..expert_copies import wanted as copies
    from ..expert_moves import enabled as moves

    layer.packed_experts, layer.packed_copies = None, 0
    if not wanted() or layer.w13_weight.shape != (LOCAL_EXPERTS, SIZE, 2 * SIZE):
        return
    if moves():
        logger.info("Muse BF16 experts stay unpacked: VLLM_MUSE_MOVES moves experts")
        return
    packed = [pack_experts(w.data, copies()) for w in (layer.w13_weight, layer.w2_weight)]
    if any(p is None for p in packed):
        logger.warning("Muse BF16 experts stay unpacked: too many values under their base")
        return
    layer.packed_experts = tuple(
        refill_derived(layer, f"_packed_{i}", p) for i, p in enumerate(packed)
    )
    size = sum(p.numel() for p in packed) / 2**30
    logger.info(
        "Muse BF16 experts of a layer are kept in 12.25 bits as well, %.1f GiB", size
    )


def check_places(layer: torch.nn.Module, table: torch.Tensor) -> None:
    if getattr(layer, "packed_experts", None) is not None:
        if (most := int(table[:, 1].max())) >= LOCAL_EXPERTS:
            raise ValueError(f"packed BF16 experts: an expert in place {most} of {LOCAL_EXPERTS}")


class PackedExpertLayer:

    def __init__(self, device: torch.device) -> None:
        _function(device.index)
        self.tags = tag_set(device, _USES, 32 * FEW)
        self.counts = tag_set(device, _USES, 4 * _TILES * 64)
        self.number = self.uses = 0
        self.rank: int | None = None

    def ring(self, copies: int, rank: int) -> None:
        self.rank = rank
        _function(self.tags.device.index, ring_defines(copies, rank))

    def new_step(self) -> None:
        self.uses = 0

    def __call__(
        self,
        r: RoutedRows,
        up: torch.Tensor,
        down: torch.Tensor,
        factor: torch.Tensor,
        eps: float,
        *,
        codes: bool = False,
        tally: torch.Tensor | None = None,
        defines: tuple[str, ...] = (),
    ) -> tuple[Rows, tuple[torch.Tensor, ...]]:
        T, dev = r.picks.shape[0], r.picks.device
        assert 0 < T <= FEW and r.codes is not None and r.scales is None
        assert r.codes.shape == (T, SIZE) and r.codes.dtype == torch.bfloat16
        assert up.numel() == 2 * down.numel() >= (LOCAL_EXPERTS + r.copies) * SIZE * _BLOCKS * 512
        assert factor.shape == (SIZE,) and factor.dtype == torch.float32
        assert self.uses < _USES, "a set of counts serves once a step"
        use, self.uses = self.uses, self.uses + 1
        self.number = self.number % 0x7FFFFFFF + 1
        act = torch.empty(T * TOP_K, SIZE, dtype=torch.bfloat16, device=dev)
        rows = torch.empty(T * TOP_K, SIZE, dtype=torch.float32, device=dev)
        out = torch.empty(T, SIZE, dtype=torch.bfloat16, device=dev)
        coded = None
        if codes:
            coded = torch.empty(T * (SIZE + SIZE // 32), dtype=torch.uint8, device=dev)
        pointers = (up, down, r.codes, r.coef, act, rows, factor, out, coded, self.tags[use])
        args = struct.pack(
            "<2Q2i10Qfi",
            *(r.info.data_ptr(), self.counts[use].data_ptr(), T, r.number),
            *(0 if t is None else t.data_ptr() for t in pointers),
            *(eps, self.number),
        )
        if r.copies:
            assert tally is not None and self.rank is not None
            defines = (*ring_defines(r.copies, self.rank), *defines)
            args += struct.pack("<Q", tally.data_ptr())
        fn = _function(dev.index, defines)
        _launch(fn, _GROUPS, _WAVES * 32, args, False, dev)
        return Rows(out, self.tags[use], self.number, codes=coded), (act, rows, out)
