# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Down projection of the MXFP4 experts for decode steps: one BF16 row a route. The weights are
shared out evenly over the workgroups."""

import ctypes
import functools
import struct

import torch

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip

from .expert_ring_gfx1250 import RING_CUT, RING_TILES, ring_defines
from .front_gfx1250 import _COMMON, _FLAGS, _GROUPS, LOCAL_EXPERTS, SIZE, _launch

_DOWN = r"""
#ifndef LINE_START
#define LINE_START 60
#define LINE_TILE 348
#define LEAD 6
#endif
constexpr bool PAIRS = HEIGHT > 32;
constexpr int NW = CODE_WAVES, NL = 8, NM = NW - NL, SLOTS = 32, SLOT = 8192 + 512, KS = 8,
              HR = PAIRS ? 2 : HEIGHT / 16, XP = D / 2 + 72, XSP = D / 32 + 8, POOL = 280 * 1024, START = 1 << 20,
              ROOM = PAIRS ? HEIGHT : 2 * HEIGHT;
static_assert((POOL - ROOM * XP) / SLOT >= NL, "a loader starts at its own slot");
#ifndef EDGE
#define EDGE 100
#endif
__host__ __device__ constexpr int block_weight(int rows) { return 32 + (rows * 9 >> 5) + (PAIRS && rows > 32 ? 3 : 0); }
__host__ __device__ constexpr int tile_weight(int rows) { return rows ? PER * block_weight(rows) + (PAIRS && rows > 32 ? 2 * EDGE : 0) : 0; }
constexpr int LIGHT = PER * 32, FULL = tile_weight(HEIGHT);
constexpr int SHARES = NG * PER / 128;
extern "C" __device__ __attribute__((convergent, const)) int writelane(
    int value, int lane, int old) __asm__("llvm.amdgcn.writelane.i32");
__device__ __forceinline__ int before(int own) {
  int s = own;
  s += __builtin_amdgcn_update_dpp(0, s, 0x111, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x112, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x114, 15, 15, 1);
  s += __builtin_amdgcn_update_dpp(0, s, 0x118, 15, 15, 1);
  const int half = __builtin_amdgcn_readlane(s, 15);
  return s + ((threadIdx.x & 31) >= 16 ? half : 0) - own;
}
""" + RING_TILES + RING_CUT + r"""
constexpr int EXPERT = 0, FIRST = 1, ROWS = 2, WORDS = 3;
constexpr int AGAIN = 256;
constexpr bool KEEP = HEIGHT > 16;
extern "C" __global__ __launch_bounds__(NW * 32)
    __attribute__((amdgpu_num_vgpr(NW == 32 ? 128 : 168)))
    void down(const char *codes, const char *scales, const int *hist, const char *W, const char *S, char *y,
              int total) {
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) char RING[POOL];
  __shared__ __align__(16) unsigned char XS[ROOM][XSP];
  __shared__ __align__(16) v2i LND[NL][32];
  __shared__ __align__(16) int USED[SLOTS][32];
  __shared__ __align__(16) int USED2[PAIRS ? SLOTS : 1][32];
  __shared__ int BEHIND;
  __shared__ __align__(16) int TAB[2 * WORDS + 3];
  __shared__ int CNT[8];
  const int t = threadIdx.x, l = t & 31, m = l & 15, hk = l >> 4, w = RFL(t >> 5);
  const Dealt mine = dealt(NG);
  const int g = mine.share, side = mine.side;
  const auto say = [&](int i) __attribute__((always_inline)) {
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (l == 0) __hip_atomic_fetch_add((int *)&CNT[i], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  };
  const auto wait_for = [&](int i, int waves) __attribute__((always_inline)) {
    ORDER;
    for (Deadline wait; RFL(((vi *)CNT)[i]) < waves; wait.check()) __builtin_amdgcn_s_sleep(1);
    ORDER;
  };
#ifdef COPIES
  int h[4] = {};
#else
  int h[2] = {0, 0};
#endif
  const bool tables = w == NL + 1 || w == NL + 2;
#ifndef AWAIT
  if (tables) UNROLL for (int e = 0; e < 2; e++) h[e] = hist[l * 2 + e];
#ifdef COPIES
  if (tables && exists(l, 2)) UNROLL for (int e = 0; e < 2; e++) h[2 + e] = hist[E + l * 2 + e];
#endif
#endif
  if (w < NL) LND[w][l] = v2i{START, START};
  if (w < SLOTS / 2) UNROLL for (int i = 0; i < 2; i++) {
    USED[w + i * 16][l] = 0;
    if (PAIRS) USED2[w + i * 16][l] = 0;
  }
  if (t < 8) CNT[t] = 0;
  if (t == 0) BEHIND = 0;
  lbar();
#ifdef AWAIT
  if (tables)
    for (Deadline wait;; wait.check()) {
      v2i q;
      asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_load_b64 %0, %1, off scope:SCOPE_SE\n\ts_wait_alu depctr_vm_vsrc(0)" : "=&v"(q) : "v"(hist + l * 2) : "memory");
#ifdef COPIES
      v2i c = {};
      if (exists(l, 2)) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tglobal_load_b64 %0, %1, off scope:SCOPE_SE\n\ts_wait_alu depctr_vm_vsrc(0)" : "=&v"(c) : "v"(hist + E + l * 2) : "memory");
      ASKED;
      HERE(c);
      h[2] = c[0], h[3] = c[1];
#else
      ASKED;
#endif
      HERE(q);
      h[0] = q[0], h[1] = q[1];
#ifdef COPIES
      if (!__builtin_amdgcn_ballot_w32((h[0] | h[1] | h[2] | h[3]) < 0)) break;
#else
      if (!__builtin_amdgcn_ballot_w32((h[0] | h[1]) < 0)) break;
#endif
      __builtin_amdgcn_s_sleep(1);
    }
#endif
  if (tables) {
    const int j = w - (NL + 1);
#ifdef COPIES
    int b0, e0;
    const Order o = in_order(h);
    cut(o, g, SHARES, b0, e0);
    const Found f = tile_at(o, min(b0 / PER + j, max(e0, 0) / PER));
    bool several = false;
    if constexpr (KEEP) several = f.nth || __builtin_amdgcn_readlane(f.k == 0 ? o.h[0] : f.k == 1 ? o.h[1] : f.k == 2 ? o.h[2] : o.h[3], f.lane) > HEIGHT;
    if (l == 0) {
      TAB[j * WORDS + EXPERT] = place_of(f.lane, f.k) | (several ? AGAIN : 0);
      TAB[j * WORDS + FIRST] = f.first;
      TAB[j * WORDS + ROWS] = f.rows;
      if (j == 0) TAB[2 * WORDS] = o.tiles, TAB[2 * WORDS + 1] = b0, TAB[2 * WORDS + 2] = e0 + 1 - b0;
    }
#else
    const int z0 = (h[0] + HEIGHT - 1) / HEIGHT, z1 = (h[1] + HEIGHT - 1) / HEIGHT,
              own = (h[0] + h[1]) | (z0 + z1) << 16, s = before(own),
              n = __builtin_amdgcn_readlane(s + own, 31) >> 16;
    int b0 = g * n >> 1, e0 = ((g + 1) * n >> 1) - 1;
    {
      const auto weight = [](int h) { return h / HEIGHT * FULL + tile_weight(h % HEIGHT); };
      const int q0 = weight(h[0]), q1 = weight(h[1]), p0 = before(q0 + q1), p1 = p0 + q0,
                every = __builtin_amdgcn_readlane(p1 + q1, 31);
      const auto block_at = [&](int at) __attribute__((always_inline)) {
        if (at >= every) return n * PER;
        const int i = at >= p1, off = at - (i ? p1 : p0), tile = off / FULL,
                  rows = min((i ? h[1] : h[0]) - tile * HEIGHT, HEIGHT),
                  in = off - tile * FULL - (PAIRS && rows > 32 ? EDGE : 0),
                  block = ((s >> 16) + (i ? z0 : 0) + tile) * PER + min(max(in, 0) / block_weight(max(rows, 0)), PER);
        const unsigned there = __builtin_amdgcn_ballot_w32(at >= p0 && at < p1 + q1);
        return (int)__builtin_amdgcn_readlane(block, __builtin_ctz(there | 1u << 31));
      };
      if (every <= SHARES * LIGHT) {
        b0 = block_at((int)((long long)g * every / SHARES));
        e0 = block_at((int)((long long)(g + 1) * every / SHARES)) - 1;
      }
    }
    const int want = min(b0 / PER + j, max(e0, 0) / PER);
    const int d0 = want - (s >> 16), d1 = d0 - z0, r0 = s & 0xffff, r1 = r0 + h[0];
    const unsigned in0 = __builtin_amdgcn_ballot_w32((unsigned)d0 < (unsigned)z0),
                   in1 = __builtin_amdgcn_ballot_w32((unsigned)d1 < (unsigned)z1);
    const int i = in1 != 0, win = __builtin_ctz(in0 | in1 | 1u << 31),
              d = __builtin_amdgcn_readlane(i ? d1 : d0, win), H = __builtin_amdgcn_readlane(i ? h[1] : h[0], win),
              first = __builtin_amdgcn_readlane(i ? r1 : r0, win) + d * HEIGHT;
    if (l == 0) {
      TAB[j * WORDS + EXPERT] = win * 2 + i | (KEEP && H > HEIGHT ? AGAIN : 0);
      TAB[j * WORDS + FIRST] = first;
      TAB[j * WORDS + ROWS] = min(HEIGHT, H - d * HEIGHT);
      if (j == 0) {
        TAB[2 * WORDS] = n;
        TAB[2 * WORDS + 1] = b0;
        TAB[2 * WORDS + 2] = e0 + 1 - b0;
      }
    }
#endif
    say(4);
  }
  wait_for(4, 2);
  const long long begun = w == NW - 1 || (PAIRS && !w) ? wall_clock64() : 0;
  const int tab_ = TAB[min(l, 2 * WORDS + 2)];
#define TILE(j, word) __builtin_amdgcn_readlane(tab_, (j) * WORDS + (word))
  const int n = __builtin_amdgcn_readlane(tab_, 2 * WORDS);
  const int b0 = __builtin_amdgcn_readlane(tab_, 2 * WORDS + 1),
            nb = __builtin_amdgcn_readlane(tab_, 2 * WORDS + 2),
            t0 = b0 / PER, chunks = nb * KS;
  if (nb <= 0) return;
  const int two = t0 != (b0 + nb - 1) / PER, n0 = TILE(0, ROWS), n1 = two ? TILE(1, ROWS) : 0;
  const bool both = !PAIRS || n0 + n1 <= HEIGHT;
  const int all = both ? n0 + n1 : max(n0, n1), ring = min(SLOTS, (POOL - all * XP) / SLOT),
            split = two ? PER - b0 % PER : nb;
  const int wm = w - NL;
  const auto pass = [&](int base) __attribute__((always_inline)) {
    const int second = PAIRS && base >= split, tall = PAIRS && (second ? n1 : n0) > 32,
              left = (PAIRS && !second ? split : nb) - base, most = NM >> tall;
    if (!PAIRS || left <= most) return min(most, left);
    int passes = 2, wide = most;
    NOUNROLL while (passes * most < left) passes++;
    NOUNROLL while ((wide - 1) * passes >= left) wide--;
    return wide;
  };
  const auto bring = [&](int tile) __attribute__((always_inline)) {
    const int end = both ? n0 + n1 : tile ? n1 : n0;
    NOUNROLL for (int r = wm; r < end; r += 16) {
      const int s = both ? r >= n0 : tile, row = TILE(s, FIRST) + r - (both && s ? n0 : 0);
      const char *from = codes + (size_t)row * (D / 2) + l * 16,
                 *from_s = scales + (NEAR ? ((size_t)(l >> 2) * total + row) * (D / 64) + (l & 3) * 16
                                          : (size_t)row * (D / 32) + l * 16);
      const int to = (int)(LD char *)RING + POOL - (r + 1) * XP + l * 16;
#ifdef AWAIT
      v4i v[4], s8 = {};
      for (Deadline wait;; wait.check()) {
        UNROLL for (int i = 0; i < 4; i++) ASK(v[i], from, i * 512);
        if (l < 8) ASK(s8, from_s, 0);
        ASKED;
        UNROLL for (int i = 0; i < 4; i++) HERE(v[i]);
        HERE(s8);
        unsigned least = ~0u, full = 0;
        UNROLL for (int i = 0; i < 16; i++) least = min(least, (unsigned)v[i / 4][i % 4] ^ (unsigned)NO_CODES);
        UNROLL for (int i = 0; i < 4; i++)
          full |= (~(unsigned)s8[i] - 0x01010101u) & (unsigned)s8[i] & 0x80808080u;
#ifdef ROWS_UNSEEN
        break;
#endif
        if (!__builtin_amdgcn_ballot_w32(least == 0 || full != 0)) break;
        __builtin_amdgcn_s_sleep(1);
      }
      UNROLL for (int i = 0; i < 4; i++) *(l4 *)(to + i * 512) = v[i];
      if (l < 8) *(l4 *)&XS[r][l * 16] = s8;
#else
      UNROLL for (int i = 0; i < 4; i++) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)(from + i * 512), (l4 *)(to + i * 512), 0, SE_NT);
      if (l < 8) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)from_s, (l4 *)&XS[r][l * 16], 0, SE_NT);
#endif
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    DELAY
  };
  if (wm >= 0 && wm < 16) {
    bring(0);
    say(2);
  }
  const auto watch = [&]() __attribute__((always_inline)) {
    const int one = l < NL ? START - ((vi *)&LND[l][0])[0] : 0;
    int in = 0;
    UNROLL for (int i = 0; i < NL; i++) in += __builtin_amdgcn_readlane(one, i);
    if (in >= chunks) return false;
    const int now = (int)min(wall_clock64() - begun, 1ll << 20), due = (now - LINE_START) * 2048 / (LINE_TILE * n);
    if (l == 0) *(vi *)&BEHIND = in * 256 / chunks + LEAD < due;
    ORDER;
    return true;
  };
  if (!PAIRS && w == NW - 1 && wm >= nb) {
    for (Deadline wait; watch(); wait.check()) {}
    return;
  }
  if (w < NL) {
    const int ex[2] = {TILE(0, EXPERT), TILE(1, EXPERT)};
    int kc = 0, b = w, sl = w, freed = 0, behind = 0, base = 0, np = pass(0);
    const auto settle = [&]() __attribute__((always_inline)) {
      while (b >= np) {
        b -= np;
        if (++kc == KS) {
          kc = 0;
          base += np;
          np = pass(base);
          if (np <= 0) break;
        }
      }
    };
    settle();
    const auto freed_of = [&](int slot) __attribute__((always_inline)) {
      const int one = ((vi *)USED[slot])[l];
      return PAIRS ? min(one, (int)((vi *)USED2[slot])[l]) : one;
    };
    NOUNROLL for (int c = w; c < chunks; c += NL) {
      const int place = sl, B = b0 + base + b, e = KEEP ? ex[B / PER - t0] & AGAIN - 1 : ex[B / PER - t0];
      const bool again = KEEP && ex[B / PER - t0] & AGAIN;
      const size_t col = (B % PER + side * PER) * 32;
      const char *p = W + (NEAR ? near_block(e, col / 16, kc >> 2, 8) + (kc & 3) * 4096 : ((size_t)e << 23) + col * 2048 + kc * 4096) + l * 16,
                 *ps = S + ((size_t)e << 19) + col * 128 + kc * 512 + l * 16;
      const int slot = (int)(LD char *)RING + place * SLOT;
      const char *from[16];
      int to[16], ts = slot + 8192 + l * 16;
      UNROLL for (int r = 0; r < 16; r++) {
        from[r] = p + (r >> 3) * 32768 + (r & 7) * 512;
        to[r] = slot + r * 512 + l * 16;
        asm volatile("" : "+v"(from[r]), "+v"(to[r]));
      }
      asm volatile("" : "+v"(ps), "+v"(ts));
      if (RFL(behind)) __builtin_amdgcn_s_wait_asynccnt(35);
      else __builtin_amdgcn_s_wait_asynccnt(17);
      for (Deadline wait; __builtin_amdgcn_ballot_w32(freed < c - ring + 1); wait.check()) {
        __builtin_amdgcn_s_sleep(1);
        freed = freed_of(sl);
      }
      ORDER;
      DELAY
      if (again) {
        UNROLL for (int r = 0; r < 16; r++) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)from[r], (l4 *)to[r], 0, 0);
        __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)ps, (l4 *)ts, 0, 0);
      } else {
        UNROLL for (int r = 0; r < 16; r++) __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)from[r], (l4 *)to[r], 0, 1);
        __builtin_amdgcn_global_load_async_to_lds_b128((g4 *)ps, (l4 *)ts, 0, 1);
      }
      __builtin_amdgcn_ds_atomic_async_barrier_arrive_b64((LD long *)&LND[w][l]);
      sl += NL;
      if (sl >= ring) sl -= ring;
      freed = freed_of(sl);
      behind = *(vi *)&BEHIND;
      if (PAIRS && !w) watch();
      b += NL;
      settle();
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    return;
  }
  if (wm >= (PAIRS ? 16 : nb)) return;
  wait_for(2, 16);
  struct Operands {
    v16i A[HR], W0, W1;
    int ka[HR], kb;
  };
  int xl = hk * 16 - (m + 1) * XP, wl = m * 16 + hk * 256, al = m * XSP, bl = l * 4;
  asm volatile("" : "+v"(xl), "+v"(wl), "+v"(al), "+v"(bl));
  struct Addresses {
    int x, w, ka, kb;
  };
  const auto addresses = [&](int sl, int kc, int b, int part) __attribute__((always_inline)) {
    const int xb = ((b0 + b) / PER == t0 || !both ? 0 : n0) + part * 32, at = (int)(LD char *)RING + sl * SLOT;
    return Addresses{(int)(LD char *)RING + POOL - xb * XP + kc * 256 + xl, at + wl,
                     (int)(LD unsigned char *)XS + xb * XSP + kc * 16 + al, at + 8192 + bl};
  };
  const auto fetch = [&](const Addresses &a, int k) __attribute__((always_inline)) {
    Operands p;
    UNROLL for (int h = 0; h < HR; h++) {
      UNROLL for (int q = 0; q < 2; q++) {
        const v4i x = *(l4 *)(a.x - h * 16 * XP + k * 64 + q * 32);
        UNROLL for (int o = 0; o < 4; o++) p.A[h][q * 4 + o] = x[o];
      }
      p.ka[h] = *(LD int *)(a.ka + h * 16 * XSP + k * 4);
    }
    UNROLL for (int q = 0; q < 2; q++) {
      const v4i v = *(l4 *)(a.w + k * 1024 + q * 512), u = *(l4 *)(a.w + 4096 + k * 1024 + q * 512);
      UNROLL for (int o = 0; o < 4; o++) {
        p.W0[q * 4 + o] = v[o];
        p.W1[q * 4 + o] = u[o];
      }
    }
    p.kb = *(LD int *)(a.kb + k * 128);
    return p;
  };
  const auto landed = [&](int c) __attribute__((always_inline)) {
    ORDER;
    const int v = START - ((vi *)&LND[c & (NL - 1)][l])[0];
    ORDER;
    return v;
  };
  NOUNROLL for (int base = 0, np; base < nb; base += np) {
    np = pass(base);
    if (!both && base == split) {
      say(5);
      wait_for(5, 16);
      bring(1);
      say(6);
      wait_for(6, 16);
    }
    const int tall = PAIRS && (base >= split ? n1 : n0) > 32, part = tall ? wm & 1 : 0, own_ = wm >> tall;
    if (own_ >= np) continue;
    v8f acc[HR][2] = {};
    const auto product = [&](const Operands &p) __attribute__((always_inline)) {
      UNROLL for (int h = 0; h < HR; h++) {
        acc[h][0] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, p.A[h], 4, p.W0, 0, acc[h][0], 0, 0, p.ka[h], 0, 0, p.kb, 0, 0);
        acc[h][1] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, p.A[h], 4, p.W1, 0, acc[h][1], 0, 0, p.ka[h], 1, 0, p.kb, 0, 0);
      }
    };
    const int b = base + own_, step = np % ring;
    int c = base * KS + own_, sl = c % ring, kc = 0, in = landed(c);
    const auto here = [&]() __attribute__((always_inline)) { return __builtin_amdgcn_ballot_w32(in < (c >> 3) + 1) == 0; };
    const auto wait_here = [&]() __attribute__((always_inline)) {
#ifndef NO_WAIT
      for (Deadline wait; !here(); wait.check()) {
        __builtin_amdgcn_s_sleep(1);
        in = landed(c);
      }
#endif
    };
    wait_here();
    Addresses a = addresses(sl, 0, b, part);
    Operands p = fetch(a, 0), q = fetch(a, 1);
    NOUNROLL for (;;) {
      in = landed(c + np);
      product(p);
      p = fetch(a, 2);
      product(q);
      q = fetch(a, 3);
      ORDER;
      if (!part) ((vi *)USED[sl])[l] = c + 1;
      if (PAIRS && (part || !tall)) ((vi *)USED2[sl])[l] = c + 1;
      ORDER;
      product(p);
      if (++kc == KS) {
        product(q);
        break;
      }
      c += np;
      sl += step;
      if (sl >= ring) sl -= ring;
      a = addresses(sl, kc, b, part);
      DELAY
      if (here()) {
        p = fetch(a, 0);
        product(q);
      } else {
        product(q);
        wait_here();
        p = fetch(a, 0);
      }
      q = fetch(a, 1);
    }
    const int B = b0 + b, ti = B / PER, rows = TILE(ti - t0, ROWS) - part * 32,
              r0 = TILE(ti - t0, FIRST) + part * 32, col = (B % PER + side * PER) * 32;
    int own = l;
    asm volatile("" : "+v"(own));
    const int lane = own & 7, eight = (own >> 3 & 1) * 16, lower = own >> 4 << 3;
    UNROLL for (int h = 0; h < HR; h++) {
      if (h * 16 >= rows) break;
      unsigned v[8];
      typedef __bf16 b2 __attribute__((ext_vector_type(2)));
      UNROLL for (int r = 0; r < 8; r++) v[r] = __builtin_bit_cast(unsigned, b2{(__bf16)acc[h][0][r], (__bf16)acc[h][1][r]});
      UNROLL for (int q = 4; q; q >>= 1) UNROLL for (int r = 0; r < 8; r++) if (!(r & q)) {
        const bool low = !(lane & q);
        unsigned a = v[r], b = v[r | q];
        asm volatile("" : "+v"(a), "+v"(b));
        const unsigned got = __shfl_xor(low ? b : a, q, 32);
        v[r] = low ? a : got;
        v[r | q] = low ? got : b;
      }
      v4i o[2];
      UNROLL for (int i = 0; i < 4; i++) {
        o[0][i] = (v[2 * i] & 0xffff) | v[2 * i + 1] << 16;
        o[1][i] = v[2 * i] >> 16 | (v[2 * i + 1] & 0xffff0000u);
      }
      const int row = h * 16 + lower + lane;
      if (row < rows) UNROLL for (int s = 0; s < 2; s++)
        *(v4i *)(y + (size_t)(r0 + row) * (D * 2) + col * 2 + s * 32 + eight) = o[s];
    }
  }
}
CODE_END
"""

_SOURCE = _COMMON + _DOWN
_WAVES = {16: 32, 32: 24, 64: 24}
_BESIDE = ("-DAWAIT", "-DSHARED")


def _defines(height: int) -> tuple[str, ...]:
    return f"-DHEIGHT={height}", f"-DCODE_WAVES={_WAVES[height]}"


@functools.cache
def _function(device: int, defines: tuple[str, ...]) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, flags=(*_FLAGS, *defines))
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(_hip().hipModuleGetFunction(ctypes.byref(fn), module, b"down"), "down")
    return fn


def prepare(device: torch.device) -> None:
    """Builds the kernels, outside graph capture."""
    for height in _WAVES:
        for near in (), ("-DNEAR=1",):
            _function(device.index, (*_defines(height), *near))
        _function(device.index, (*_defines(height), *_BESIDE, "-DNEAR=1"))


def prepare_ring(device: torch.device, copies: int, rank: int) -> None:
    for height in _WAVES:
        _function(device.index, (*_defines(height), *_BESIDE, *ring_defines(copies, rank), "-DNEAR=1"))


def expert_down(
    codes: torch.Tensor,
    scales: torch.Tensor,
    hist: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    height: int,
    defines: tuple[str, ...] = (),
    near: bool = False,
    beside: bool = False,
    copies: int = 0,
    rank: int = 0,
) -> torch.Tensor:
    """`[n, 4096]` bf16, the unweighted rows of all routes; written are as many as `hist` counts."""
    n, dev = codes.shape[0], codes.device
    assert codes.shape == (n, SIZE // 2) and scales.numel() == n * SIZE // 32
    assert codes.is_contiguous() and scales.is_contiguous()
    assert hist.dtype == torch.int32 and hist.numel() == LOCAL_EXPERTS + copies
    halves = near or any(d.startswith("-DNEAR=") and d != "-DNEAR=0" for d in defines)
    tiles = min(n, LOCAL_EXPERTS + max(n - LOCAL_EXPERTS, 0) // height)
    assert tiles <= (_GROUPS // 2 if halves else _GROUPS)
    assert weight.numel() == LOCAL_EXPERTS * SIZE * SIZE // 2
    assert weight.stride() == (SIZE * SIZE // 2, 1, SIZE * 8)
    assert weight_scale.numel() == LOCAL_EXPERTS * SIZE * SIZE // 32
    out = torch.empty(n, SIZE, dtype=torch.bfloat16, device=dev)
    pointers = codes, scales, hist, weight, weight_scale, out
    args = struct.pack("<6Qi4x", *(t.data_ptr() for t in pointers), n)
    assert near or not beside
    assert beside or not copies
    if beside:
        defines = (*_BESIDE, *ring_defines(copies, rank), *defines)
    if near:
        defines = (*defines, "-DNEAR=1")
    fn = _function(dev.index, (*_defines(height), *defines))
    _launch(fn, _GROUPS, _WAVES[height] * 32, args, beside, dev)
    return out
