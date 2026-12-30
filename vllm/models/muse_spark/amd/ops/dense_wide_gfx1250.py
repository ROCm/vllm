# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QKV and gate for 129 to 512 rows in MXFP8: 144 workgroups of 128 columns and 2,048 inputs,
partial sums added across four."""

import ctypes
import functools
import os

import torch

from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip

from ..stages import Rows, fill, rows_to_mark
from . import dense_fp8_gfx1250 as dense
from .dense_fp8_gfx1250 import INPUTS, MAX_ROWS, QKVG, _address
from .early_lines_gfx1250 import EARLY_LINES

logger = init_logger(__name__)

FIRST_ROWS = dense.OWN_ROWS + 1
_HEAD = dense._SOURCE[: dense._SOURCE.index("// Where a workgroup's sums lie")]
_HEAD = _HEAD[: _HEAD.index("__device__ __forceinline__ unsigned tag_load(")] + EARLY_LINES
_SOURCE = (
    _HEAD
    + r"""
typedef int v8i __attribute__((vector_size(32)));
typedef __attribute__((address_space(3))) f4 lf4;
typedef __attribute__((address_space(1))) char gc;
constexpr int RING = 4;
constexpr int AHEAD = 6;
constexpr int P = 4, KQ = K / P, KW2 = KQ / 2, KL = KW2 / 2, ST = KW2 / 128, BLOCKS = 4, COLS = 4608;
constexpr int RP = KL / 16 + 1, SP = 17, KEPT = RING * 2 * 16 * RP, SEG = KEPT + 132 * 32, SUMS = SEG + KEPT, WORDS = SUMS + 2 * 4 * 16 * SP;
constexpr int CHUNK = 32 * 96, ROOM = SEG + 3 * CHUNK;
static_assert(CHUNK <= KEPT && WORDS + 32 * 4 <= ROOM);
constexpr size_t ROW = 3 * 512, OWN = 132 * ROW, GROUP = P * OWN, YROW = (size_t)COLS * 2;
__device__ __forceinline__ int one(int v) { return __builtin_amdgcn_readfirstlane(v); }
template <int I> struct constant { static constexpr int value = I; constexpr operator int() const { return I; } };
template <int N, int I = 0, class F> __device__ __forceinline__ void each(const F &f) { if constexpr (I < N) { f(constant<I>{}); each<N, I + 1>(f); } }
__device__ __forceinline__ int held(int v) { v = one(v); asm("" : "+s"(v)); return v; }
__device__ __forceinline__ unsigned long long held(unsigned long long v) { return (unsigned)held((int)v) | (unsigned long long)(unsigned)held((int)(v >> 32)) << 32; }
__device__ __forceinline__ gc *held(gc *p) { return (gc *)held((unsigned long long)p); }
template <class T> __device__ __forceinline__ T *scalar(T *p) { return (T *)held((unsigned long long)p); }
#define HERE asm volatile("" : : : "memory")
#define LANDED(LEFT) do { __builtin_amdgcn_s_wait_asynccnt(LEFT); asm volatile("s_wait_tensorcnt %0" : : "n"(LEFT) : "memory"); } while (0)
extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1)))
void dense_wide(const char *x, const char *xs, const char *w, const char *ws, char *parts, unsigned *mail, char *y, char *other, const unsigned *gate, const int *real, int rows, int need, int number, int lay) {
  PREFETCH_CODE(code_end);
  __shared__ v4i room[ROOM];
  const int t = threadIdx.x, l = t & 31, wv = one(t >> 5), q = l & 15, h = l >> 4, kh = wv & 1, ch = wv >> 1;
  const int id = one(by_chiplet(blockIdx.x)), part = id % P, cg = id / P, n = one((rows + 15) / 16);
  const int k0 = part * KQ + kh * KW2, kl = k0 + ch * KL;
  v4i *const pair = room + kh * SEG;
  v16i b[BLOCKS][ST];
  int wk[BLOCKS][ST];
  UNROLL for (int o = 0; o < 2; o++) {
    const int block = cg * 8 + ch * 4 + o * 2;
    const char *a = w + (size_t)block * (K * 16) + k0 * 16 + l * 16, *c = ws + (size_t)(block / 2) * K + k0 + q * 4 + h * 128;
    asm volatile("" : "+v"(a), "+v"(c));
    UNROLL for (int j = 0; j < 2; j++) UNROLL for (int s = 0; s < ST; s += 2) wk[o * 2 + j][s] = *(const gi *)(c + j * 64 + s * 128);
    UNROLL for (int j = 0; j < 2; j++) UNROLL for (int s = 0; s < ST; s++) UNROLL for (int r = 0; r < 4; r++) {
      const v4i v = *(const gi4 *)(a + j * (K * 16) + s * 2048 + r * 512);
      UNROLL for (int i = 0; i < 4; i++) b[o * 2 + j][s][r * 4 + i] = v[i];
    }
  }
  const int there = real ? one(min(rows, *real)) : rows;
  if (other) for (int j = wv; j * 4 + part < lay; j += 4) *(gi2 *)(other + (size_t)(j * 4 + part) * YROW + cg * 256 + l * 8) = v2i{-1, -1};
  UNROLL for (int j = 0; j < BLOCKS; j++) UNROLL for (int s = 0; s < ST; s += 2) {
    const int both = wk[j][s], swapped = (int)__builtin_amdgcn_permlanex16(both, both, 0x76543210, 0xfedcba98, true, true);
    wk[j][s] = h ? swapped : both, wk[j][s + 1] = h ? both : swapped;
  }
  const int to_room = one((int)(unsigned)(unsigned long)(li4 *)(pair + ch * 16 * RP)), last_tile = n - 1, over = one(rows - last_tile * 16);
  const int tag_tile = one(max(there - 1, 0) / 16), full = q * 128, some = min(q, max(there - 1, 0) - tag_tile * 16) * 128;
  const auto look = [=](int tile) __attribute__((always_inline)) {
    const int at = min(tile, tag_tile);
    gc *const base = scalar((gc *)gate + (unsigned long long)(unsigned)at * 2048);
    return __scoped_atomic_load_n((__attribute__((address_space(1))) const int *)(base + (at < tag_tile ? full : some)), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  };
  const int mine_full = (wv * 4 + (l & 3)) * 128, mine_some = min(wv * 4 + (l & 3), max(there - 1, 0) - tag_tile * 16) * 128;
  typedef __attribute__((address_space(3))) int li;
  li *const words = (li *)(room + WORDS);
  const int said_at = (int)(unsigned)(unsigned long)(words + wv * 4 + (l & 3)), heard_at = (int)(unsigned)(unsigned long)(words + q);
  UNROLL for (int k = 0; k < 4; k++) words[wv * 128 + k * 32 + l] = 0;
  const unsigned any = there > 0 ? ~0u : 0u;
  const int line_at = early_share(id, P * COLS / 128, 512, t, 128), scale_at = early_share(id, P * COLS / 128, 16, t, 128);
  const auto early = [&](int tile) __attribute__((always_inline)) {
    const unsigned first = one(min(tile * 16, max(rows, 16) - 16));
    gc *const row = scalar((gc *)x + (unsigned long long)first * 8192), *const scale_row = scalar((gc *)xs + (unsigned long long)first * 256);
    ask_early(row + line_at), ask_early(scale_row + scale_at);
  };
  int load_to, load_lo, load_hi, load_rows, load_rows16;
  const auto prepare = [&](int tile) __attribute__((always_inline)) {
    const int at = min(tile, last_tile), slot = (int)((unsigned)tile % RING), count = tile < last_tile ? 16 : over;
    const unsigned long long from = (unsigned long long)(x + kl) + (unsigned long long)(unsigned)at * (16 * K);
    load_to = held(to_room + slot * (2 * 16 * RP * 16)), load_lo = held((int)from), load_hi = held((int)(from >> 32) | 1 << 31), load_rows = held(count), load_rows16 = held(count << 16);
  };
  const auto load = [&]() __attribute__((always_inline)) {
    const v4i where = {1, load_to, load_lo, load_hi};
    const v8i shape = {3 << 25 | 6 << 22 | 1 << 20, KL << 16, load_rows16, KL << 16, load_rows, K, 0, 0};
    asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
  };
  v16i a[2][ST];
  int ak[2][ST];
  const int scale_full = q * 256, scale_some = min(q, over - 1) * 256;
  typedef __attribute__((address_space(1))) const v4i cgi4;
  v4i coming[2][2];
  const auto scales = [&](gc *from, auto P_) __attribute__((always_inline)) { constexpr int p = P_; coming[p][0] = *(cgi4 *)from, coming[p][1] = *(cgi4 *)(from + 16); };
  const auto came = [&](auto P_, auto K_) __attribute__((always_inline)) { each<4>([&](auto E) __attribute__((always_inline)) { constexpr int e = E, p = P_, k = K_; ak[p][k * 4 + e] = coming[p][k][e]; }); };
  const auto operand = [&](const li4 *row, auto P_, auto K_) __attribute__((always_inline)) {
    constexpr int p = P_, k = K_;
    const v4i c = row[k / 16 * (16 * RP) + k / 4 % 4 * 8 + k % 4 * 2];
    each<4>([&](auto E) __attribute__((always_inline)) { constexpr int e = E; a[p][k / 4][k % 4 * 4 + e] = c[e]; });
  };
  const int row_base = (int)(unsigned)(unsigned long)(li4 *)(pair + q * RP + h);
  const auto row_of = [=](int tile) __attribute__((always_inline)) { return (const li4 *)(unsigned long)(unsigned)(row_base + (int)((unsigned)tile % RING) * (32 * RP * 16)); };
#undef LANDED
#define LANDED(LEFT) asm volatile("s_wait_tensorcnt %0" : : "n"(LEFT) : "memory")
  UNROLL for (int i = 0; i < RING; i++) {
    Deadline wait;
    _Pragma("clang loop unroll(disable)") while (__ballot(look(i) != need) & any) { __builtin_amdgcn_s_sleep(1); wait.check(); }
    prepare(i);
    load();
  }
  int told = 0;
  __syncthreads();
  const auto ask = [=](gc *base, int lane, int to) __attribute__((always_inline)) { __builtin_amdgcn_global_load_async_to_lds_b32((gi *)(base + lane), (li *)(unsigned long)(unsigned)to, 0, 16); };
  {
    UNROLL for (int i = 0; i < 3; i++) { const int at = min(RING + i, tag_tile); ask(scalar((gc *)gate + at * 2048), at < tag_tile ? mine_full : mine_some, said_at + at * 64); }
    UNROLL for (int i = 0; i < AHEAD + 1; i++) early(RING + i);
    scales(scalar((gc *)xs + k0 / 32) + (last_tile > 0 ? scale_full : scale_some), constant<0>{});
    came(constant<0>{}, constant<0>{}), came(constant<0>{}, constant<1>{});
    scales(scalar((gc *)xs + (last_tile > 0 ? 4096 : 0) + k0 / 32) + (last_tile > 1 ? scale_full : scale_some), constant<1>{});
    LANDED(RING - 1);
    __builtin_amdgcn_s_wait_asynccnt(0);
    __syncthreads();
    { const li4 *const row = row_of(0); each<32>([&](auto K_) __attribute__((always_inline)) { operand(row, constant<0>{}, K_); }); }
    LANDED(RING - 2);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
  }
  prepare(RING);
  const auto missing = [=](int told, int tile) __attribute__((always_inline)) { return __ballot(told != need) & any & (tile < n ? ~0u : 0u); };
  f8 acc[2][BLOCKS] = {};
  f4 parts2[2][4] = {}, done[4] = {};
  gc *const all_sent = (gc *)parts + cg * GROUP;
  const auto lane_of = [=](int k) __attribute__((always_inline)) { return (int)((part + k & 3) * OWN + (kh * 2 + h) * ROW + (3 - k) * 512 + ch * 256 + q * 16); };
  const int lane_sent[3] = {lane_of(1), lane_of(2), lane_of(3)};
  const int kept_base = (int)(unsigned)(unsigned long)(li4 *)(room + KEPT + (kh * 2 + h) * 32 + ch * 16 + q);
  const auto sums_at = [=](int slot, int wave) __attribute__((always_inline)) { return (lf4 *)(room + SUMS + ((slot * 4 + wave) * 16 + q) * SP + h * 2); };
  lf4 *const out_sums[2] = {sums_at(0, wv), sums_at(1, wv)};
  const auto row_at = [=](int k) __attribute__((always_inline)) { return (const lf4 *)(room + SUMS + (ch * 2 * 16 + kh * 8 + (k + part & 3) + h * 4) * SP + q); };
  const lf4 *const in_sums[4] = {row_at(0), row_at(1), row_at(2), row_at(3)};
  gc *send_at = all_sent;
  int keep_at = 0;
  unsigned hold = missing(*(li *)(unsigned long)(unsigned)(heard_at + min(RING, tag_tile) * 64), RING);
  const int last_rows = one(max(rows, 16) - 16);
  int at_load, next_slot = 32 * RP * 16, hear_slot = min(RING + 1, tag_tile) * 64, at_tag = min(RING + 3, tag_tile), say_slot = at_tag * 64, at_scale = min(2, last_tile);
  int first = min((RING + AHEAD + 1) * 16, last_rows);
  unsigned long long from_load;
  gc *scale_base = (gc *)xs + (unsigned long long)(unsigned)at_scale * 4096 + k0 / 32, *tag_base = (gc *)gate + (unsigned long long)(unsigned)at_tag * 2048;
  gc *early_row = (gc *)x + (unsigned long long)(unsigned)first * 8192, *early_scale = (gc *)xs + (unsigned long long)(unsigned)first * 256;
  unsigned hold_next = 0;
  const auto ask_at = [=](gc *from, li *to) __attribute__((always_inline)) { __builtin_amdgcn_global_load_async_to_lds_b32((gi *)from, to, 0, 16); };
#define S(V) (V = held(V))
  const auto send_done = [&]() __attribute__((always_inline)) {
    gc *const to[3] = {send_at + lane_sent[0], send_at + lane_sent[1], send_at + lane_sent[2]};
    *(lf4 *)(unsigned long)(unsigned)(kept_base + keep_at) = done[0];
    *(gf4 *)to[0] = done[1], *(gf4 *)to[1] = done[2], *(gf4 *)to[2] = done[3];
  };
  const auto step = [&](int i, auto P_) __attribute__((always_inline)) {
    constexpr int p = P_;
    __builtin_amdgcn_s_barrier_wait(-1);
    if (hold) {
      Deadline wait;
      _Pragma("clang loop unroll(disable)") while (__ballot(look(i + RING) != need) & any) { __builtin_amdgcn_s_sleep(1); wait.check(); }
    }
    const li4 *const next_row = (const li4 *)(unsigned long)(unsigned)(row_base + next_slot);
    li *const hear = (li *)(unsigned long)(unsigned)(heard_at + hear_slot), *const ask_to = (li *)(unsigned long)(unsigned)(said_at + say_slot);
    gc *const early_at = early_row + line_at, *const early_scale_at = early_scale + scale_at;
    gc *const ask_from = tag_base + (at_tag < tag_tile ? mine_full : mine_some), *const scale_from = scale_base + (at_scale < last_tile ? scale_full : scale_some);
    send_done();
    told = *hear;
    HERE;
    const auto memory = [&](auto K_) __attribute__((always_inline)) {
      constexpr int o = K_;
      if constexpr (o < 8) parts2[o % 2][o / 2] = in_sums[o / 2][((1 - p) * 64 + o % 2 * 16) * SP];
      else if constexpr (o < 40) operand(next_row, constant<1 - p>{}, constant<o - 8>{});
      else if constexpr (o < 48) { constexpr int k = o - 40; const f8 &e = acc[1 - p][k / 2]; out_sums[p][k / 2 * 4 + k % 2] = k % 2 ? f4{e[4], e[5], e[6], e[7]} : f4{e[0], e[1], e[2], e[3]}; }
    };
    constexpr int OPS = 8 + 32 + 8;
    each<BLOCKS * ST>([&](auto M_) __attribute__((always_inline)) {
      constexpr int m = M_, j = m / ST, e = m % ST;
      acc[p][j] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[j][e], 0, a[p][e], 0, e ? acc[p][j] : f8{}, 0, 0, wk[j][e], 0, 0, ak[p][e], 0, 0);
      HERE;
      if constexpr (m * 2 < OPS) memory(constant<m * 2>{}), memory(constant<m * 2 + 1>{});
      HERE;
      if (m == 1) load();
      if constexpr (m >= 20 && m < 24) done[m - 20] = parts2[0][m - 20] + parts2[1][m - 20];
      if constexpr (m == 3) at_load = min(i + RING + 1, last_tile), from_load = (unsigned long long)(x + kl) + (unsigned long long)(unsigned)at_load * (16 * K), S(at_load), S(from_load);
      if constexpr (m == 5) load_to = held(to_room + (i + RING + 1 & RING - 1) * (2 * 16 * RP * 16)), load_lo = held((int)from_load), load_hi = held((int)(from_load >> 32) | 1 << 31);
      if constexpr (m == 7) load_rows = held(at_load < last_tile ? 16 : over), load_rows16 = held(load_rows << 16);
      if constexpr (m == 9) at_scale = min(i + 3, last_tile), scale_base = (gc *)xs + (unsigned long long)(unsigned)at_scale * 4096 + k0 / 32, S(scale_base);
      if constexpr (m == 11) at_tag = min(i + RING + 4, tag_tile), tag_base = (gc *)gate + (unsigned long long)(unsigned)at_tag * 2048, S(tag_base);
      if constexpr (m == 12) say_slot = at_tag * 64, S(say_slot);
      if constexpr (m == 13) first = min((i + RING + AHEAD + 2) * 16, last_rows), S(first), early_row = (gc *)x + (unsigned long long)(unsigned)first * 8192, S(early_row);
      if constexpr (m == 14) early_scale = (gc *)xs + (unsigned long long)(unsigned)first * 256, S(early_scale);
      if constexpr (m == 17) hear_slot = min(i + RING + 2, tag_tile) * 64, S(hear_slot);
      if constexpr (m == 15) next_slot = (i + 2 & RING - 1) * (32 * RP * 16), S(next_slot);
      if constexpr (m == 16) send_at = all_sent + (unsigned long long)(unsigned)max(i - 2, 0) * (4 * ROW), S(send_at), keep_at = max(i - 2, 0) * (4 * 512), S(keep_at);
      if constexpr (m == 20) hold_next = missing(told, i + RING + 1);
      if constexpr (m == 28) hold = hold_next;
      if constexpr (m == 25) ask_early(early_at), ask_early(early_scale_at);
      if constexpr (m == 24 || m == 25) came(constant<1 - p>{}, constant<m - 24>{});
      if constexpr (m == 2) scales(scale_from, P_);
      if constexpr (m == 29) ask_at(ask_from, ask_to);
    });
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    LANDED(RING - 2);
    __builtin_amdgcn_s_barrier_signal(-1);
  };
  int i = 0;
  _Pragma("clang loop unroll(disable)") for (;;) {
    step(i, constant<0>{}); if (++i == n + 2) break;
    step(i, constant<1>{}); if (++i == n + 2) break;
  }
  __builtin_amdgcn_s_barrier_wait(-1);
  send_done();
  LANDED(0);
  __builtin_amdgcn_s_wait_asynccnt(0);
  {
    if (l < 6) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tds_or_b32 %0, %1\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"((int)(unsigned)(unsigned long)(li4 *)room), "v"(0) : "memory");
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    unsigned *const box = mail + cg * (P * 64);
    if (l < P) __scoped_atomic_store_n(box + l * 64 + part * 4 + wv, (unsigned)number, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    {
      Deadline wait;
      _Pragma("clang loop unroll(disable)") while (__ballot(__scoped_atomic_load_n(box + part * 64 + q, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) != (unsigned)number)) wait.check();
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_CLUSTR);
    __syncthreads();
    if (!wv && q == l) __scoped_atomic_store_n(box + part * 64 + q, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    const gc *const mine = (gc *)parts + cg * GROUP + part * OWN;
    const int all = (rows - part + 3) / 4, share = one((all + 3) / 4), j0 = one(wv * share), count = one(max(min(all - j0, share), 0));
    if (count > 0) {
      const unsigned long long from = (unsigned long long)(mine + (size_t)(unsigned)j0 * ROW);
      const int place = wv ? SEG + (wv - 1) * CHUNK : 0;
      const v4i where = {1, one((int)(unsigned)(unsigned long)(li4 *)(room + place)), one((int)from), one((int)(from >> 32) | 1 << 31)};
      const v8i shape = {0, (int)ROW << 16, count << 16, (int)ROW << 16, count, (int)ROW, 0, 0};
      asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
      LANDED(0);
      HERE;
      const lf4 *row = (const lf4 *)(room + place + l), *own = (const lf4 *)(room + KEPT + j0 * 32 + l);
      gc *to = (gc *)y + (size_t)(j0 * 4 + part) * YROW + cg * 256 + l * 8;
      typedef __bf16 b2 __attribute__((vector_size(4)));
      int j = j0;
      const auto rows_of = [&](auto N_) __attribute__((always_inline)) {
        constexpr int N = N_;
        f4 v[N][P];
        each<N * P>([&](auto O) __attribute__((always_inline)) { constexpr int k = O / P, o = O % P; v[k][o] = o ? row[k * 96 + (o - 1) * 32] : own[k * 32]; });
        v2i out[N];
        each<N>([&](auto K_) __attribute__((always_inline)) {
          constexpr int k = K_;
          const f4 f = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]);
          const int kept = (j + k) * 4 + part < there ? -1 : 0;
          out[k] = v2i{__builtin_bit_cast(int, b2{(__bf16)f[0], (__bf16)f[1]}) & kept, __builtin_bit_cast(int, b2{(__bf16)f[2], (__bf16)f[3]}) & kept};
        });
        each<N>([&](auto K_) __attribute__((always_inline)) { constexpr int k = K_; ((gi2 *)to)[k * (4 * YROW / 8)] = out[k]; });
        row += N * 96, own += N * 32, to += N * 4 * YROW, j += N;
      };
      int left = count;
      _Pragma("clang loop unroll(disable)") for (; left >= 8; left -= 8) rows_of(constant<8>{});
      _Pragma("clang loop unroll(disable)") for (; left; left--) rows_of(constant<1>{});
    }
  }
}
CODE_END
"""
)
_FLAGS = (
    "-fno-slp-vectorize",
    *("-mllvm", "-amdgpu-expert-scheduling-mode"),
    *("-mllvm", "-enable-misched=false"),
    *("-mllvm", "-enable-post-misched=false"),
    *("-mllvm", "-disable-machine-sink"),
    *("-mllvm", "-instcombine-code-sinking=false"),
)
_COLUMN_GROUPS, _PARTS, _ROOM = 36, 4, 132


def enabled(device: torch.device) -> bool:
    units = torch.cuda.get_device_properties(device).multi_processor_count
    serves = os.environ.get("VLLM_MUSE_QKV_WIDE", "1") != "0" and units >= 256
    if not serves:
        logger.info("Muse dense: AITER's GEMM for QKV above %d rows", dense.OWN_ROWS)
    return serves


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip, module, fn = _hip(), ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, 0, _FLAGS)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class Wide:
    """`x @ w.T` in BF16 for QKV and gate, from `x.codes`."""

    def __init__(self, device: torch.device) -> None:
        _function("dense_wide", device.index)
        groups = _COLUMN_GROUPS * _PARTS
        size = groups * _ROOM * (_PARTS - 1) * 128
        self.parts = torch.empty(size, dtype=torch.float32, device=device)
        self.mail = torch.zeros(groups * 64, dtype=torch.int32, device=device)
        self.there = torch.full((MAX_ROWS * 32,), 1, dtype=torch.int32, device=device)
        self.pair = torch.empty(2, MAX_ROWS, QKVG, dtype=torch.bfloat16, device=device)
        self.number = self.uses = self.last = 0

    def new_step(self) -> None:
        fill(rows_to_mark(self.pair), -1)
        self.uses = self.last = 0

    def turn(self, rows: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        assert rows <= self.pair.shape[1]
        y, other = (self.pair[(self.uses + i) % 2] for i in range(2))
        lay, self.last, self.uses = self.last, rows, self.uses + 1
        return y[:rows], other[:rows], lay

    def __call__(self, codes, scales, x: Rows, real=None, marks=False) -> Rows:
        rows, device = x.x.shape[0], codes.device
        logger.info_once(
            "Muse dense serves QKV for %d to %d rows in one launch", FIRST_ROWS, MAX_ROWS
        )
        if marks:
            y, other, lay = self.turn(rows)
        else:
            lay = 0
            y, other = torch.empty(rows, QKVG, dtype=torch.bfloat16, device=device), None
        tags, need = (self.there, 1) if x.tags is None else (x.tags, x.number)
        self.number = self.number % 0x7FFFFFFF + 1
        first = x.codes.data_ptr()
        tensors = codes, scales, self.parts, self.mail, y, other, tags, real
        pointers = first, first + rows * INPUTS, *map(_address, tensors)
        args = *pointers, rows, need, self.number, lay
        groups, beside = _COLUMN_GROUPS * _PARTS, x.tags is not None
        dense._launch("dense_wide", "<10Q4i", args, groups, 128, device, beside, _function)
        return Rows(y, marks=marks)
