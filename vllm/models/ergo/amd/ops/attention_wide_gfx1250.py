# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention half of a window layer in one launch, 33 to 168 rows: QKV product, norms and
rotation, cache write, attention, output product, rows sent to all ranks."""

import ctypes
import functools
import struct

import torch

from .attention_half_gfx1250 import LeftCount
from .boundary_gfx1250 import INBOX_ROWS, _check, _hip, compile_hip
from .exchange_gfx1250 import MIN_TOKENS
from .row_tiles_gfx1250 import _SOURCE as _TILES
from .window_attention_gfx1250 import _launcher

QKV_GROUPS = 160
MIN_ROWS, MAX_ROWS, MAX_REQUESTS, MAX_QUERY_LEN = 33, 256, 48, 8
FEW_REQUESTS, SOME_REQUESTS = 12, 24
_THREADS = 256

_LANE = "const int l = threadIdx.x % 32, q = l % 16, h = l / 16;\n  auto fetch"
_TILES = _TILES[: _TILES.index("struct TileArgs")]
assert _TILES.count(_LANE) == 1
_TILES = _TILES.replace(_LANE, _LANE.replace("threadIdx.x % 32", "__builtin_amdgcn_mbcnt_lo(~0u, 0)"))
_SOURCE = "#define CODE_WAVES 8\n" + _TILES + r"""
constexpr int W = 512, NA = 160, PI = 33;
struct WideArgs {
  QkvArgs q;
  const char *o, *wo; void *y; char *kv, *o_other;
  const int *table, *seq, *start; const long *slots, *pos; const float *rope, *qw, *kw;
  long block, head, token;
  char *const *box;
  unsigned *notes, *notes_other, *left;
  int first_out, per, reqs, stride, page, shift; float eps, scale; int me, pad;
};
__device__ inline int uni(int x) { return (int)__builtin_amdgcn_readfirstlane(x); }
__device__ inline float uni_lane(float x, int lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), lane)); }
__device__ inline unsigned lds_at(const i4 *p) { return (unsigned)(unsigned long)(__attribute__((address_space(3))) const i4 *)p; }
__device__ inline void run(const char *from, unsigned off, unsigned to) { asm volatile("global_load_async_to_lds_b128 %0, %1, %2" : : "v"(to), "v"(off), "s"(from) : "memory"); }
__device__ inline void store8(void *p, u2 v) { asm volatile("global_store_b64 %0, %1, off scope:" HAND : : "v"(p), "v"(v) : "memory"); }
__device__ inline unsigned top(u4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }
__device__ inline unsigned unlike_mark(unsigned v) { return v == MARK ? 0x7fc07fc0u : v; }
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline b16 operand(const i4 *at) { return __builtin_bit_cast(b16, U4{__builtin_bit_cast(u4, at[0]), __builtin_bit_cast(u4, at[1])}); }
__device__ inline int lane() { return __builtin_amdgcn_mbcnt_lo(~0u, 0); }
__device__ inline int wave() {
  unsigned v;
  asm("s_bfe_u32 %0, ttmp8, 0x50019" : "=s"(v));
  return (int)v;
}
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)
typedef float f2 __attribute__((ext_vector_type(2)));
template <int CT, class Store> __device__ inline void stream(i4 *room, const b16 (&w)[CT][ST], const char *rows_at, long row_bytes, int rows, Store store) {
  constexpr int RING = 2, TILE = 16 * PITCH, SP = CT * 4 + 1, SUMS = 2 * 16 * SP, HAS = CT * 4;
  const int l = lane(), wv = wave(), q = l % 16, h = l / 16, n = (rows + 15) / 16;
  i4 *const mine = room + wv * RING * TILE, *const sums = room + NW * RING * TILE;
  auto load = [&](int i) {
    const int first = i * 16;
#pragma unroll
    for (int r = 0; r < 16; r++)
      asm volatile("global_load_async_to_lds_b128 %0, %1, %2 scope:SCOPE_SE" : : "v"(lds_at(mine) + (unsigned)(i % RING * TILE + r * PITCH + l) * 16), "v"(l * 16), "s"(rows_at + min(first + r, rows - 1) * row_bytes) : "memory");
  };
  auto take = [&](b16 (&x)[ST], int i) {
    const li4 *tile = (const li4 *)&mine[i % RING * TILE + q * PITCH + h * 2];
#pragma unroll
    for (int s = 0; s < ST; s++) x[s] = __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, tile[s * 4]), __builtin_bit_cast(b8, tile[s * 4 + 1])});
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
  };
  auto whole = [&](b16 (&x)[ST], int i) {
    Deadline wait;
#pragma clang loop unroll(disable)
    for (;;) {
      unsigned most = 0;
#pragma unroll
      for (int s = 0; s < ST; s++) { const U4 v = __builtin_bit_cast(U4, x[s]); most = max(most, max(top(v.a), top(v.b))); }
      if (!__ballot(most == MARK)) return;
      const unsigned *word = (const unsigned *)(rows_at + min(i * 16 + (int)(l % 16), rows - 1) * row_bytes + (blockIdx.x * 5 + l / 16 * 17) % 32 * 16);
#pragma clang loop unroll(disable)
      do {
        __builtin_amdgcn_s_sleep(2);
        wait.check();
      } while (__ballot(tag_load(word) == MARK));
      load(i);
      __builtin_amdgcn_s_wait_asynccnt(0);
      asm volatile("" : : : "memory");
      take(x, i);
    }
  };
  const int two = wv + h * NW;
  auto read_sums = [&](f4 (&part)[NW], int i) {
    const li4 *at = (const li4 *)&sums[((i & 1) * 16 + two) * SP + q % HAS];
#pragma unroll
    for (int v = 0; v < NW; v++) part[v] = __builtin_bit_cast(f4, at[v * SUMS]);
  };
  auto finish = [&](f4 (&part)[NW], int i) {
#pragma unroll
    for (int k = NW / 2; k; k >>= 1)
#pragma unroll
      for (int v = 0; v < k; v++) part[v] = part[2 * v] + part[2 * v + 1];
    if (q < HAS && i * 16 + two < rows) store(i * 16 + two, q * 4, part[0]);
  };
  if (!wv) {
    const char *line = rows_at + (size_t)(blockIdx.x % rows) * row_bytes + blockIdx.x / rows % NW * (KC * 2) + l * 16;
    Deadline wait;
#pragma clang loop unroll(disable)
    while (__ballot(top(__builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)line, __ATOMIC_RELAXED, "agent"))) == MARK)) wait.check();
  }
  lds_meet();
  b16 x[2][ST];
  load(0);
  if (n > 1) load(1);
  if (n > 1) __builtin_amdgcn_s_wait_asynccnt(16); else __builtin_amdgcn_s_wait_asynccnt(0);
  asm volatile("" : : : "memory");
  take(x[0], 0);
  whole(x[0], 0);
  if (n > 2) load(2);
  auto step = [&](int i, b16 (&now)[ST], b16 (&then)[ST]) __attribute__((always_inline)) {
    if (i + 1 < n) {
      if (i + 2 < n) __builtin_amdgcn_s_wait_asynccnt(16); else __builtin_amdgcn_s_wait_asynccnt(0);
      asm volatile("" : : : "memory");
      take(then, i + 1);
    }
    f8 acc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) {
      acc[c] = f8{};
#pragma unroll
      for (int s = 0; s < ST; s++) acc[c] = MMA(w[c][s], now[s], acc[c]);
    }
#pragma unroll
    for (int c = 0; c < CT; c++) asm volatile("" : : "v"(acc[c]));
    if (i) __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    li4 *own = (li4 *)&sums[wv * SUMS + ((i & 1) * 16 + q) * SP + h * 2];
#pragma unroll
    for (int c = 0; c < CT; c++) {
      own[c * 4] = __builtin_bit_cast(i4, f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]});
      own[c * 4 + 1] = __builtin_bit_cast(i4, f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]});
    }
    asm volatile("" : : : "memory");
    f4 part[NW];
    if (i) read_sums(part, i - 1);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    if (i) finish(part, i - 1);
    if (i + 1 < n) whole(then, i + 1);
    if (i + 3 < n) load(i + 3);
  };
#pragma clang loop unroll(disable)
  for (int i = 0;;) {
    step(i, x[0], x[1]);
    if (++i == n) break;
    step(i, x[1], x[0]);
    if (++i == n) break;
  }
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("" : : : "memory");
  f4 part[NW];
  read_sums(part, n - 1);
  finish(part, n - 1);
}
__device__ inline u2 norm_rope(const float *raw, f4 weight, bool turns, f4 turn, float eps) {
  float v[4] = {raw[0], raw[1], raw[2], raw[3]};
  float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int n = 16; n; n >>= 1) s += __shfl_xor(s, n, 32);
  const float r = __builtin_amdgcn_rsqf(s / D + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] *= r * weight[i];
  if (turns)
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const float a = v[2 * i], b = v[2 * i + 1], cs = turn[i], sn = turn[i + 2];
      v[2 * i] = a * cs - b * sn;
      v[2 * i + 1] = a * sn + b * cs;
    }
  return u2{pack(v[0], v[1]), pack(v[2], v[3])};
}
template <bool MAX> __device__ inline float tree(const f8 (&s)[5]) {
  float v[40];
#pragma unroll
  for (int i = 0; i < 40; i++) v[i] = s[i / 8][i % 8];
#pragma unroll
  for (int n = 40; n > 1; n = (n + 1) / 2)
#pragma unroll
    for (int i = 0; i < n / 2; i++) v[i] = MAX ? fmaxf(v[i], v[n - 1 - i]) : v[i] + v[n - 1 - i];
  return v[0];
}
template <int NH> __device__ inline void attend(const WideArgs &p, i4 *room, int b) {
  constexpr int NQ = NH / 2, HB = NH < 4 ? NH : 4;
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, w = uni(t / 32), cols = p.q.cols;
  const int r = b / p.per, hd0 = b % p.per * NH, kh = hd0 / 8;
  const int st = p.start[r], n = p.start[r + 1] - st, seq = p.seq[r], ctx = seq - n;
  if (n <= 0) return;
  if (ctx < 0) {
#pragma clang loop unroll(disable)
    for (int i = t; i < n * NH * 16; i += NT) store_dev((char *)p.o + (st + i / (NH * 16)) * 4096l + hd0 * 256 + i % (NH * 16) * 16, u4{0, 0, 0, 0});
    return;
  }
  const int first = ctx >= W ? ctx - W + 1 : 0, k0 = first + w * 64, newest = ctx - 1;
  const f4 q_weight = ((const f4 *)p.qw)[l], k_weight = ((const f4 *)p.kw)[l];
  f4 turn{};
  const bool has = w < n;
  int slot_ = -1;
  if (has) {
    slot_ = (int)p.slots[st + w];
    if (p.rope) {
      const float *c = p.rope + p.pos[st + w] * D + 2 * l;
      turn = f4{c[0], c[1], c[D / 2], c[D / 2 + 1]};
    }
  }
  const int slot = uni(slot_);
  const unsigned base = lds_at(room);
  if (ctx > 0) {
    const int *blocks = p.table + (size_t)r * p.stride;
    const int b0 = min(k0, newest) >> p.shift, b1 = min(k0 + 63, newest) >> p.shift;
    const long v0 = uni(blocks[b0]) * p.block, v1 = uni(blocks[b1]) * p.block;
    const char *from = p.kv + kh * p.head;
#pragma unroll
    for (int c = 0; c < 64; c++) {
      const int k = uni(min(k0 + c, newest));
      run(from + ((k >> p.shift) == b0 ? v0 : v1) + (k & (p.page - 1)) * p.token, l * 16, base + ((w * 64 + c) * PI + l) * 16);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
  } else
#pragma clang loop unroll(disable)
    for (int c = 0; c < 64; c++) room[(w * 64 + c) * PI + l] = i4{0, 0, 0, 0};
  b16 key[4][4], value[2][8];
  float hidden[4][8], hidden_new[8];
  auto values = [&](const i4 *at, int pitch) {
    return __builtin_bit_cast(b16, B8{__builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)(at + l % 8 * pitch)), __builtin_amdgcn_ds_load_tr16_b128_v8bf16((lb8 *)(at + (l % 8 + 8) * pitch))});
  };
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const i4 *at = &room[(w * 64 + i / 2 * 32 + q / 8 * 16 + i % 2 * 8 + q % 8) * PI + h * 2];
#pragma unroll
    for (int k = 0; k < 4; k++) key[i][k] = operand(at + k * 4);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int k = k0 + i / 2 * 32 + h * 16 + i % 2 * 8 + e;
      hidden[i][e] = k < ctx && k > ctx + q % 8 - W ? 0.f : -HUGE_VALF;
      asm volatile("" : "+v"(hidden[i][e]));
    }
  }
#pragma unroll
  for (int j = 0; j < 2; j++)
#pragma unroll
    for (int d = 0; d < 8; d++) value[j][d] = values(&room[(w * 64 + j * 32 + h * 16) * PI + 16 + d * 2 + l / 8 % 2], PI);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    hidden_new[e] = w == NW - 1 && !h && e <= q % 8 && e < n ? 0.f : -HUGE_VALF;
    asm volatile("" : "+v"(hidden_new[e]));
  }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  const char *sums = (const char *)p.q.sums + (st + w) * (long)cols * 4;
  const long PART = (long)PART_ROWS * cols * 4;
  auto word = [&](int i, int k) {
    const int block = i < NH ? hd0 + i : 16 + (i - NH) * 2 + kh;
    return __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)(sums + k * PART + block * 512l + l * 16), __ATOMIC_RELAXED, "agent"));
  };
  if (has) {
    Deadline wait;
#pragma clang loop unroll(disable)
    while (__ballot(top(word(0, w % 4)) == MARK)) wait.check();
  }
  lds_meet();
  i4 *const ql = room + NW * 64 * PI, *const kl = ql + NH * 8 * 17, *const vl = kl + 16 * 17;
  f2 *const ends = (f2 *)(vl + 16 * 17);
  static_assert(NW * 64 * PI + (NH * 8 + 32) * 17 + NW * NH * 8 / 2 <= Room<4>::ALL + 2048);
  auto sum4 = [&](const u4 (&u)[4], float *f) {
    const f4 s = (__builtin_bit_cast(f4, u[0]) + __builtin_bit_cast(f4, u[1])) + (__builtin_bit_cast(f4, u[2]) + __builtin_bit_cast(f4, u[3]));
    f[0] = bf(s.x), f[1] = bf(s.y), f[2] = bf(s.z), f[3] = bf(s.w);
  };
#pragma unroll
  for (int from = NH - HB; from >= 0; from -= HB) {
    const int count = from == NH - HB ? HB + 2 : HB;
    u4 v[HB + 2][4];
    if (has) {
      Deadline wait;
#pragma clang loop unroll(disable)
      for (;;) {
        unsigned most = 0;
#pragma unroll
        for (int i = 0; i < count; i++)
#pragma unroll
          for (int k = 0; k < 4; k++) v[i][k] = word(from + i, k);
#pragma unroll
        for (int i = 0; i < count; i++)
#pragma unroll
          for (int k = 0; k < 4; k++) most = max(most, top(v[i][k]));
        if (!__ballot(most == MARK)) break;
        wait.check();
      }
    }
    float f[4], x[4];
#pragma unroll
    for (int i = 0; i < HB; i++) {
      u2 d{0, 0};
      if (has) {
        sum4(v[i], f);
        d = norm_rope(f, q_weight, p.rope, turn, p.eps);
      }
      ((u2 *)(ql + ((from + i) * 8 + w) * 17))[l] = d;
    }
    if (count > HB) {
      u2 k{0, 0}, y{0, 0};
      if (has) {
        sum4(v[HB], f), sum4(v[HB + 1], x);
        k = norm_rope(f, k_weight, p.rope, turn, p.eps), y = u2{pack(x[0], x[1]), pack(x[2], x[3])};
        if (hd0 % 8 == 0 && slot >= 0) {
          char *cell = p.kv + (slot >> p.shift) * p.block + kh * p.head + (slot & (p.page - 1)) * p.token;
          ((u2 *)cell)[l] = k;
          ((u2 *)(cell + 2 * D))[l] = y;
        }
      }
      ((u2 *)(kl + w * 17))[l] = k;
      ((u2 *)(vl + w * 17))[l] = y;
    }
  }
  if (l < 17) kl[(8 + w) * 17 + l] = vl[(8 + w) * 17 + l] = i4{0, 0, 0, 0};
  lds_meet();
  b16 own_key[4], own_value[8];
#pragma unroll
  for (int k = 0; k < 4; k++) own_key[k] = w == NW - 1 ? operand(kl + q * 17 + k * 4 + h * 2) : b16{};
  i4 *const rest = room + w * 64 * PI;
#pragma unroll
  for (int j = 0; j < NQ; j++) {
    b16 query[4];
#pragma unroll
    for (int k = 0; k < 4; k++) query[k] = operand(ql + (j * 16 + q) * 17 + k * 4 + h * 2);
    f8 acc[8] = {}, s[5] = {};
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
      for (int i = 0; i < 4; i++) s[i] = MMA(key[i][k], query[k], s[i]);
    if (w == NW - 1) {
#pragma unroll
      for (int k = 0; k < 4; k++) s[4] = MMA(own_key[k], query[k], s[4]);
    }
#pragma unroll
    for (int i = 0; i < 5; i++) asm volatile("" : : "v"(s[i]));
#pragma unroll
    for (int i = 0; i < 5; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) s[i][e] = __builtin_fmaf(s[i][e], p.scale, i < 4 ? hidden[i & 3][e] : hidden_new[e]);
    float ref = fmaxf(tree<true>(s), -1e30f);
    ref = fmaxf(ref, __shfl_xor(ref, 16, 32));
#pragma unroll
    for (int i = 0; i < 5; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) s[i][e] = __builtin_amdgcn_exp2f(s[i][e] - ref);
    float sum = tree<false>(s);
    b16 weight[3];
#pragma unroll
    for (int i = 0; i < 2; i++) weight[i] = __builtin_bit_cast(b16, U4{pack8((float *)&s[2 * i]), pack8((float *)&s[2 * i + 1])});
    weight[2] = __builtin_bit_cast(b16, U4{pack8((float *)&s[4]), u4{0, 0, 0, 0}});
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int d = 0; d < 8; d++) acc[d] = MMA(value[i][d], weight[i], acc[d]);
    if (w == NW - 1) {
#pragma unroll
      for (int d = 0; d < 8; d++) {
        b16 u = values(vl + d * 2 + l / 8 % 2, 17);
        if (h) u = b16{};
        acc[d] = MMA(u, weight[2], acc[d]);
      }
    }
#pragma unroll
    for (int d = 0; d < 8; d++) asm volatile("" : : "v"(acc[d]));
    sum += __shfl_xor(sum, 16, 32);
    if (!h) ends[(w * NQ + j) * 16 + q] = f2{ref, sum};
    f4 *mine = (f4 *)rest + (j * 16 + q) * PI + h * 2;
#pragma unroll
    for (int d = 0; d < 8; d++) mine[d * 4] = f4{acc[d][0], acc[d][1], acc[d][2], acc[d][3]}, mine[d * 4 + 1] = f4{acc[d][4], acc[d][5], acc[d][6], acc[d][7]};
  }
  lds_meet();
#pragma unroll
  for (int from = 0; from < NH; from += HB) {
    const f2 end = ends[l % 8 * NQ * 16 + (from + l / 8 % HB) * 8 + w];
    f4 part[HB][NW];
#pragma unroll
    for (int i = 0; i < HB; i++)
#pragma unroll
      for (int k = 0; k < NW; k++) part[i][k] = ((const f4 *)(room + k * 64 * PI))[((from + i) * 8 + w) * PI + l];
    float most = end.x;
#pragma unroll
    for (int k = 4; k; k >>= 1) most = fmaxf(most, __shfl_xor(most, k, 32));
    const float factor = __builtin_amdgcn_exp2f(end.x - most);
    float all = end.y * factor;
#pragma unroll
    for (int k = 4; k; k >>= 1) all += __shfl_xor(all, k, 32);
    const float mine = factor * __builtin_amdgcn_rcpf(all);
#pragma unroll
    for (int i = 0; i < HB; i++) {
#pragma unroll
      for (int k = 0; k < NW; k++) part[i][k] *= uni_lane(mine, i * 8 + k);
      const f4 out = ((part[i][0] + part[i][1]) + (part[i][2] + part[i][3])) + ((part[i][4] + part[i][5]) + (part[i][6] + part[i][7]));
      if (has) store8((char *)p.o + (st + w) * 4096l + (hd0 + from + i) * 256 + l * 8, u2{unlike_mark(pack(out.x, out.y)), unlike_mark(pack(out.z, out.w))});
    }
  }
}
#define LOCAL __shared__ i4 room[Room<4>::ALL + 2048]
KERNEL void attention_wide(WideArgs a) {
  asm volatile(
      "s_load_b64 s[102:103], %1, %0\n\t"
      "s_getpc_b64 s[100:101]\n.Lwide:\n\t"
      "s_wait_kmcnt 0x0\n\t"
      "s_mov_b32 s99, role_qkv-.Lwide\n\t"
      "s_cmp_lt_u32 ttmp9, s102\n\t"
      "s_cselect_b32 s99, s103, s99\n\t"
      "s_cmp_eq_u32 s99, 4\n\t"
      "s_cselect_b32 s99, role_attend4-.Lwide, s99\n\t"
      "s_cmp_eq_u32 s99, 2\n\t"
      "s_cselect_b32 s99, role_attend8-.Lwide, s99\n\t"
      "s_cmp_eq_u32 s99, 8\n\t"
      "s_cselect_b32 s99, role_attend2-.Lwide, s99\n\t"
      "s_cmp_lt_u32 ttmp9, 160\n\t"
      "s_cselect_b32 s99, role_qkv-.Lwide, s99\n\t"
      "s_add_u32 s100, s100, s99\n\ts_addc_u32 s101, s101, 0\n\ts_mov_b64 s[0:1], %1\n\tv_mov_b32 v0, %2\n\ts_setpc_b64 s[100:101]"
      : : "i"(__builtin_offsetof(WideArgs, first_out)), "s"(__builtin_amdgcn_kernarg_segment_ptr()), "v"(threadIdx.x) : "memory", "scc", "s99", "s100", "s101", "s102", "s103");
  LOCAL;
  room[threadIdx.x] = i4{a.reqs, 0, 0, 0};
  __syncthreads();
  b16 all[62];
#pragma unroll
  for (int i = 0; i < 62; i++) all[i] = *(volatile b16 *)&room[i * 64 + threadIdx.x];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 62; i++) *(volatile b16 *)&room[i * 64 + threadIdx.x * a.per] = all[i];
}
#ifndef GRACE
#define GRACE 100000
#endif
#ifndef BEFORE_REPORT
#define BEFORE_REPORT()
#endif
#define LAST_IN room[Room<4>::ALL + 2040][0]
#define LEFT room[Room<4>::ALL + 2041][0]
__device__ inline int note_of(int g) { return 64 + (g + FIRST_CHIPLET) % 8 / 4 * 64 + g / 8 * 4 + (g + FIRST_CHIPLET) % 4; }
#define BECOME(NAME) \
  asm volatile("s_getpc_b64 s[100:101]\n.Lbecome%=:\n\ts_add_u32 s100, s100, " #NAME "-.Lbecome%=\n\ts_addc_u32 s101, s101, 0\n\t" \
               "s_mov_b64 s[0:1], %0\n\tv_mov_b32 v0, %1\n\ts_setpc_b64 s[100:101]" \
               : : "s"(__builtin_amdgcn_kernarg_segment_ptr()), "v"(wave() * 32 + lane()) : "memory", "scc", "s100", "s101")
#define REPORT() \
  __syncthreads(); \
  BEFORE_REPORT(); \
  if (t == 0) LAST_IN = __hip_atomic_fetch_add(a.notes, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == (unsigned)a.first_out - 1; \
  __syncthreads()
#define ROLE_END() \
  lds_meet(); \
  if (__builtin_expect(__ballot(LAST_IN != 0) != 0, 0)) { \
    BECOME(role_rest); \
  }
#define ROLE_START(NEXT) \
  PREFETCH_CODE(NEXT); \
  LOCAL; \
  const QkvArgs &p = a.q; \
  const int t = threadIdx.x, l = t % 32, wv = uni(t / 32), g = blockIdx.x
__device__ inline int half_of(int g) { return (g + FIRST_CHIPLET) % 8 / 4; }
__device__ inline int in_half(int g) { return g / 8 * 4 + (g + FIRST_CHIPLET) % 4; }
template <int CT> __device__ inline void out_columns(const WideArgs &a, i4 *room, int first) {
  const QkvArgs &p = a.q;
  const int wv = wave();
  b16 w[CT][ST];
  load_weights<CT>(a.wo + ((size_t)first * KS + wv * KC) * 2, KS * 2, &room[wv * ROOM], w);
  lds_meet();
  char *box[4] = {};
  const int me = a.me;
  if (a.box)
#pragma unroll
    for (int d = 0; d < 4; d++) box[d] = a.box[d];
  stream<CT>(room, w, a.o + wv * KC * 2, KS * 2, p.rows, [&](int row, int at, f4 s) {
    const u2 v{pack(s.x, s.y), pack(s.z, s.w)};
    if (!a.box) {
      *(u2 *)((unsigned short *)a.y + (size_t)row * 8192 + first + at) = v;
      return;
    }
    const u2 sent{min(v.x, ~1u), min(v.y, ~1u)};
    const long to = ((long)row * 4 + me) * 2 * 16384 + (first + at) * 2;
#pragma unroll
    for (int d = 1; d <= 4; d++) asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(box[(me + d) % 4] + to), "v"(sent) : "memory");
  });
}
KERNEL void role_qkv(WideArgs a) {
  ROLE_START(role_attend2);
  REPORT();
  if (t == 0 && in_half(g) < 64) tag_store(a.notes_other + note_of(g), MARK);
  if (t == 0 && g == 0) tag_store(a.notes_other, 0u);
  constexpr int K = 8192;
  const int part = g % 4, block = g / 4;
  const size_t place = (size_t)part * ROWS * p.cols + block * 64, k0 = part * KS + wv * KC;
  if (l < 16)
#pragma clang loop unroll(disable)
    for (int r = wv; r < p.rows; r += NW) *(u4 *)(p.other + place + (size_t)r * p.cols + l * 4) = u4{MARK, MARK, MARK, MARK};
#pragma clang loop unroll(disable)
  for (int i = g * NW + wv; i < p.rows * 8; i += NA * NW) ((u4 *)(a.o_other + i * 512l))[l] = u4{MARK, MARK, MARK, MARK};
#pragma clang loop unroll(disable)
  for (int i = *p.real * 8 + g * NW + wv; i < p.rows * 8; i += NA * NW) ((u4 *)(p.out + i * 512l))[l] = u4{0, 0, 0, 0};
  float *const to = p.sums + place;
  tiles<4>(room, p.w + ((size_t)block * 64 * K + k0) * 2, K * 2, p.x + k0 * 2, K * 2, p.rows, p.gate, p.need, [&](int row, int at, f4 s) {
    asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(to + (size_t)row * p.cols + at), "v"(s) : "memory");
  });
  lds_meet();
  if (in_half(g) < 64) {
    if (wave() + lane() == 0) {
      const unsigned all = a.first_out;
      bool full = tag_load(a.notes) == all;
      const long long from = full ? 0 : wall_clock64();
      while (!full && wall_clock64() - from < GRACE) {
        __builtin_amdgcn_s_sleep(16);
        full = tag_load(a.notes) == all;
      }
      LEFT = !full;
      tag_store(a.notes + note_of(g), full ? 1u : 2u);
      if (!full) __hip_atomic_fetch_add(a.left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    lds_meet();
    if (!__ballot(LEFT != 0)) out_columns<4>(a, room, half_of(g) * 4096 + in_half(g) * 64);
  }
  ROLE_END();
}
KERNEL void role_attend2(WideArgs a) {
  ROLE_START(role_attend4);
  REPORT();
  attend<2>(a, room, g - NA);
  ROLE_END();
}
KERNEL void role_attend4(WideArgs a) {
  ROLE_START(role_attend8);
  REPORT();
  attend<4>(a, room, g - NA);
  ROLE_END();
}
KERNEL void role_attend8(WideArgs a) {
  ROLE_START(role_rest);
  REPORT();
  attend<8>(a, room, g - NA);
  ROLE_END();
}
KERNEL void role_rest(WideArgs a) {
  ROLE_START(code_end);
  unsigned what = 1;
  for (Deadline wait; __ballot(t < 128 && (what = tag_load(a.notes + 64 + t)) == MARK);) wait.check();
  if (t < 128) room[Room<4>::ALL + t / 4][t % 4] = what;
  room[Room<4>::ALL + 64 + wv][0] = __ballot(t < 128 && what == 2) != 0;
  __syncthreads();
  bool any = false;
#pragma unroll
  for (int k = 0; k < NW; k++) any |= room[Room<4>::ALL + 64 + k][0] != 0;
  if (!__ballot(any)) return;
#pragma clang loop unroll(disable)
  for (int other = 0; other < NA; other++) {
    if (in_half(other) >= 64) continue;
    __syncthreads();
    if (t == 0) {
      const int n = note_of(other) - 64;
      LEFT = room[Room<4>::ALL + n / 4][n % 4] == 2;
    }
    __syncthreads();
    if (!__ballot(LEFT != 0)) continue;
    const int first = half_of(other) * 4096 + in_half(other) * 64;
#pragma clang loop unroll(disable)
    for (int half = 0; half < 64; half += 32) out_columns<2>(a, room, first + half);
  }
}
CODE_END
"""
_SOURCE = _SOURCE.replace("struct WideArgs {", "template <int N> struct Num { static constexpr int value = N; };\nstruct WideArgs {", 1)


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def prepare(device: torch.device) -> None:
    """Compile and load outside of graph capture."""
    assert MAX_ROWS <= INBOX_ROWS and MAX_ROWS < MIN_TOKENS
    _function("attention_wide", device.index)


class Notes:
    """What the groups of a launch tell each other about running, for two launches in turn."""

    def __init__(self, device: torch.device) -> None:
        words = torch.full((2 * 192 + 64,), -1, dtype=torch.int32, device=device)
        words = words[(-words.data_ptr() % 256) // 4 :]
        self.sets = words[:192], words[192:384]
        for s in self.sets:
            s[0] = 0
        self.left = LeftCount("from 33 rows")
        self.turn = 1

    def next(self, first: bool) -> tuple[torch.Tensor, torch.Tensor, LeftCount]:
        if first and self.turn != 1:
            raise RuntimeError("Ergo: a step used the wide attention launch an odd number of times; restart the server")
        self.turn = 0 if first else 1 - self.turn
        return self.sets[self.turn], self.sets[1 - self.turn], self.left


def attention_wide(
    qkv_args: bytes,
    outputs: tuple[torch.Tensor, torch.Tensor],
    out_weight: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    scale: float,
    rows: int,
    beside: bool,
    notes: tuple[torch.Tensor, torch.Tensor, LeftCount],
    comm=None,
) -> torch.Tensor | None:
    requests, device = seq_lens.shape[0], out_weight.device
    per = 8 if requests <= FEW_REQUESTS else 4 if requests <= SOME_REQUESTS else 2
    y = None
    if comm is None:
        y = torch.empty(rows, out_weight.shape[0], dtype=torch.bfloat16, device=device)
    pointers = (outputs[0], out_weight, y, kv_cache, outputs[1], block_table, seq_lens)
    pointers += (query_start_loc, slot_mapping, positions, cos_sin, q_weight, k_weight)
    page = kv_cache.shape[2]
    args = qkv_args + struct.pack(
        "<13Q3q4Q6i2f2i",
        *(0 if t is None else t.data_ptr() for t in pointers),
        *(2 * n for n in kv_cache.stride()[:3]),
        0 if comm is None else comm.outbox()[0],
        *(notes[0].data_ptr(), notes[1].data_ptr(), notes[2].address),
        *(QKV_GROUPS + requests * per, per, requests, block_table.stride(0)),
        *(page, page.bit_length() - 1),
        *(eps, scale * 1.4426950408889634),
        *(0 if comm is None else comm.rank, 0),
    )
    groups = QKV_GROUPS + requests * per
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * _THREADS, 1, 1, _THREADS, 1, 1)
    fn = _function("attention_wide", device.index)
    rc = _launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(beside))
    _check(rc, "attention_wide")
    return y
