# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Whole-context attention for decode steps in one launch with FP8 queries, keys and values. A
step's plan cuts each request's keys into runs, one a wave."""

import ctypes
import functools
import struct

import torch

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.request_shares_gfx1250 import SHARES
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON, _launcher

from ..stages import Rows
from . import attention_window_gfx1250 as windows
from .attention_window_gfx1250 import FINISH, pack_output
from .out_product_codes_gfx1250 import WIDE_ROWS

GROUPS, FEWER_GROUPS = 256, 192
MAX_QUERY_LEN = 8
MAX_REQUESTS = 64
_HEAD_DIM = 64
PLAN_BYTES = 256 + 128 * 512 + 512 * 32

_SOURCE = COMMON.replace("constexpr int D = 128;", "constexpr int D = 64;") + FINISH + r"""
constexpr int WIDE = 2 * D, H = 2, J = 4, PAIRS = 2, HEADS = 16, WAVES = 8, NW = WAVES / H, CK = 64, PK = 17, QP = 5, DEPTH = 4;
constexpr int COLS = 4 * WIDE * (HEADS / 2 + 1), PLACES = 512, PART = 256, FEW = 16, LEAST = NW / 2;
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i8 __attribute__((vector_size(32)));
typedef int i16 __attribute__((vector_size(64)));
typedef __attribute__((address_space(3))) u4 lu4;
typedef __attribute__((address_space(3))) i2 li2;
typedef __attribute__((address_space(3))) float lfloat;
constexpr unsigned EMPTY = 0xffffffffu;
#define FENCE __builtin_amdgcn_sched_barrier(0)
#undef CODE_WAVES
#define CODE_WAVES WAVES
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x64_fp8_fp8(a, b, 0, c, 0, 0)
#define SCALED(a, b, kb, c) __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, a, 0, b, 0, c, 0, 0, 0x7f7f7f7f, 0, 0, kb, 0, 0)
""" + SHARES + r"""
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline unsigned fp8(float f) {
  const unsigned bits = __builtin_bit_cast(unsigned, f), sign = bits >> 24 & 0x80;
  const float a = fminf(__builtin_fabsf(f), 448.f);
  unsigned b = __builtin_bit_cast(unsigned, a);
  if (a < 0x1p-6f) b = __builtin_bit_cast(unsigned, a + 16384.f) - 0x46800000u;
  else b = (b - (120u << 23) + 0x7ffffu + (b >> 20 & 1)) >> 20;
  return b | sign;
}
__device__ inline unsigned fp8x4(const float *v, float by) {
  return fp8(v[0] * by) | fp8(v[1] * by) << 8 | fp8(v[2] * by) << 16 | fp8(v[3] * by) << 24;
}
__device__ inline int piece(int lane) { return lane / 8 * 64 + lane % 8 * 4; }
__device__ inline float *sums(float *part) { return part + (size_t)PLACES * 64 * PART; }
struct Its { int r, st, n, old, first, waves, line, unused; };
struct Group { Its its[2]; int cut, teams, c0[NW], c1[NW], unused[6]; long slots[2][WAVES], at[NW][DEPTH]; long pad[16]; };
static_assert(sizeof(Group) == 512);
struct Row { int r, st, n, old, place, second, splits, unused; };
struct Step {
  const int *table; long block, head, token; int page, shift, stride, reqs, rows; float eps, scale, k_code, v_code, v_scale;
  int unused[46];
};
struct Plan_ { Step step; Group groups[128]; Row rows[512]; };
static_assert(sizeof(Step) == 256 - 0 || true);
struct PlanArgs {
  const int *start, *seq, *table; const long *slots; const float *ks, *vs; Plan_ *plan;
  long block, head, token; int page, shift, stride, reqs, rows, per; float eps, scale;
};
constexpr int EARLY = 80, ALONE = 200000;
constexpr int FAST = 9, SLOW = 7;
__device__ inline int parts_before(int i) { return i / NW * (NW / 2 * (FAST + SLOW)) + min(i % NW, NW / 2) * FAST + max(i % NW - NW / 2, 0) * SLOW; }
__device__ inline int chunks(int old) { return 1 + (old + CK - 1) / CK; }
extern "C" __global__ __launch_bounds__(WAVES * 32) void long_plan(PlanArgs p) {
  const int w = uni(threadIdx.x / 32), l = threadIdx.x % 32, g = blockIdx.x;
  if (p.reqs == 1 && p.seq[0] <= ALONE) p.per = EARLY;
  const Shares shares = share(p, chunks);
  if (g < 128) {
    Group *to = p.plan->groups + g;
    const int begins = g * NW;
    const Plan one = shares.pick(shares.at(begins));
    const int cut = one.r < 0 ? 0 : min(one.first + one.waves - begins, NW);
    const Plan two = one.r >= 0 && cut < NW ? shares.pick(shares.at(begins + cut)) : Plan{-1};
    auto its = [&](const Plan &q) {
      Its i{q.r, q.st, q.n, q.old, q.first, q.waves, 0, 0};
      if (q.r < 0) return i;
      i.line = chunks(q.old);
      return i;
    };
    const Its a = its(one), b = its(two), &mine = w < cut ? a : b;
    int c0 = 0, c1 = 0;
    if (mine.r >= 0 && w < NW) {
      const int k = begins + w - mine.first;
      const bool uneven = mine.line >= 12 * mine.waves;
      auto before = [&](int i) { return uneven ? parts_before(mine.first + i) - parts_before(mine.first) : i; };
      const int parts = before(mine.waves);
      auto begin = [&](int i) { return (int)(((long)mine.line * before(i) + parts - 1) / parts); };
      c0 = begin(k), c1 = begin(k + 1);
    }
    if (!l) {
      if (w < NW) to->c0[w] = c0, to->c1[w] = c1;
      for (int i = 0; i < DEPTH && w < NW; i++) {
        const int c = c0 + i;
        if (c > 0 && c < c1) to->at[w][i] = p.table[(long)mine.r * p.stride + (((c - 1) * CK) >> p.shift)] * p.block + (((c - 1) * CK) & (p.page - 1)) * p.token;
      }
      if (!w) to->its[0] = a, to->its[1] = b, to->cut = cut, to->teams = b.r < 0 ? 1 : 2;
      if (a.r >= 0) to->slots[0][w] = w < a.n ? p.slots[a.st + w] : -1;
      if (b.r >= 0) to->slots[1][w] = w < b.n ? p.slots[b.st + w] : -1;
      if (!g && !w) {
        Step *s = &p.plan->step;
        s->table = p.table, s->block = p.block, s->head = p.head, s->token = p.token, s->page = p.page, s->shift = p.shift, s->stride = p.stride;
        s->reqs = p.reqs, s->rows = p.rows, s->eps = p.eps, s->scale = p.scale * *p.ks, s->k_code = 1.f / *p.ks, s->v_code = 1.f / *p.vs, s->v_scale = *p.vs;
      }
    }
  }
  const int row = g * WAVES + w;
  if (row >= p.rows) return;
  Row o{-1, 0, 0, -1, 0, 0, 0, 0};
  if (const int r = of_row(shares, row); r >= 0) {
    const Plan q = shares.pick(r);
    o = Row{r, q.st, q.n, q.old, q.first / NW, q.first % NW ? 1 : 0, (q.first + q.waves - 1) / NW - q.first / NW + 1, 0};
  } else if (row < p.start[p.reqs]) o.r = 0;
  if (!l) p.plan->rows[row] = o;
}
template <int N, class At> __device__ inline void load_lines(const char *qkv, int marked_too, u2 (&raw)[N], At at) {
  Deadline wait;
#pragma clang loop unroll(disable)
  for (;;) {
#pragma unroll
    for (int i = 0; i < N; i++) {
      const long a = at(i);
      raw[i] = a < 0 ? u2{0, 0} : get_dev(qkv + a * 2 + threadIdx.x % 32 * 8);
    }
    bool missing = false;
#pragma unroll
    for (int i = 0; i < N; i++) missing |= marked(raw[i]);
    if (!marked_too || !__ballot(missing)) return;
    wait.check();
  }
}
__device__ inline void norm4(u2 raw, float eps, float *v, float by = 1.f) {
  v[0] = lo(raw.x), v[1] = hi(raw.x), v[2] = lo(raw.y), v[3] = hi(raw.y);
  const float r = by * __builtin_amdgcn_rsqf(head_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / D + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] *= r;
}
__device__ inline float load_word(const float *p) { return __builtin_bit_cast(float, __hip_atomic_load((const unsigned *)p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)); }
__device__ inline u4 load_four(const float *p) { return __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)p, __ATOMIC_RELAXED, "agent")); }
__device__ inline bool empty(u4 w) { return max(max(w.x, w.y), max(w.z, w.w)) == EMPTY; }
template <bool B> struct Flag { static constexpr bool value = B; };
#define CONST(T) const __attribute__((address_space(4))) T
struct Late { char *out, *codes, *ones; int lines, rows, groups, unused; };
struct All { const char *qkv; char *kv; const Plan_ *plan; float *part; Arrival arrival; Late late; };
__device__ inline All arguments() {
  auto at = (CONST(char) *)__builtin_amdgcn_kernarg_segment_ptr();
  asm volatile("" : "+s"(at));
  return *(CONST(All) *)at;
}
struct Where { int kh, rank; };
__device__ inline Where where_am_i() {
  int g = blockIdx.x;
  asm volatile("" : "+s"(g));
  const int id = by_chiplet(g);
  return Where{id >> 2 & 1, id / 8 * 4 + id % 4};
}
constexpr int M = 16;
struct Output_ { int row, head, r, old, splits, last; float *all; char *from; unsigned at[M]; };
struct Share_ { int kh, rank, ranks, at_once, team, mine; };
__device__ inline Share_ share_of(int rows, const Where &us, int ranks) {
  const int mine = (rows * 8 - us.rank + ranks - 1) / ranks, at_once = mine <= 1 ? 1 : mine <= 2 ? 2 : mine <= 4 ? 4 : 8;
  return Share_{us.kh, us.rank, ranks, at_once, WAVES / at_once, mine};
}
__device__ inline unsigned part_offset(int p, int second) { return (unsigned)(p * 2 + (p ? 0 : second)) * (64 * PART * 4); }
__device__ inline Output_ output_of(const Plan_ *plan, float *part, const Share_ &us, int k, int w) {
  Output_ o;
  const int i = us.rank + us.ranks * k, q = w / us.at_once;
  const auto &r_ = *(CONST(Row) *)&plan->rows[i / 8];
  const int place = (us.kh * 128 + r_.place) * 2, second = r_.second;
  o.row = i / 8, o.head = us.kh * 8 + i % 8, o.r = r_.r, o.old = r_.old, o.splits = r_.splits;
  const int query = i % 8 / 4 * 32 + (o.row - r_.st) * 4 + i % 4;
  o.all = sums(part) + (size_t)query * 2 * PLACES + place;
  o.from = (char *)(part + ((size_t)place * 64 + query) * PART);
  o.last = min(M - 1, (o.splits - 1 - q) / us.team);
#pragma unroll
  for (int e = 0; e < M; e++) o.at[e] = part_offset(q + min(e, max(o.last, 0)) * us.team, second);
  return o;
}
struct First { Output_ o; Share_ us; };
union Words { First of; int word[32]; };
static_assert(sizeof(First) == 128);
__device__ inline int packed(const First &o) {
  Words w{o};
  int all = 0;
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("v_writelane_b32 %0, %1, %2" : "+v"(all) : "s"(uni(w.word[i])), "n"(i));
  return all;
}
__device__ inline First unpacked(int all) {
  Words w;
  FENCE;
#pragma unroll
  for (int i = 0; i < 32; i++) w.word[i] = __builtin_amdgcn_readlane(all, i);
  FENCE;
  return w.of;
}
template <class F> __device__ inline void stream(const char *qkv, char *kv, const Plan_ *plan, const Arrival &arrival, F meanwhile) {
  __shared__ u4 ring[NW * DEPTH * CK * PK];
  __shared__ u4 queries[2][H * 64 * QP];
  __shared__ float added[WAVES][64];
  __shared__ int landed[NW][H], consumed[NW][H];
  const int w = uni(threadIdx.x / 32), l = threadIdx.x % 32, lane = l % 16, half = l / 16;
  const auto [kh, rank] = where_am_i();
  const int h = w % H, run = w / H;
  const auto &s_ = *(CONST(Step) *)&plan->step;
  const auto &g_ = *(CONST(Group) *)&plan->groups[rank];
  const int cut = g_.cut, teams = g_.teams, c0 = g_.c0[run], c1 = g_.c1[run];
  const Group &gv_ = plan->groups[rank];
  const long slots[2] = {gv_.slots[0][w], gv_.slots[1][w]}, at_first[DEPTH] = {gv_.at[run][0], gv_.at[run][1], gv_.at[run][2], gv_.at[run][3]};
  const long block = s_.block, pair = s_.head, token = s_.token;
  const int shift = s_.shift, page = 1 << shift, stride = s_.stride;
  const float eps = plan->step.eps, scale = s_.scale, k_code = plan->step.k_code, v_code = plan->step.v_code;
  CONST(int) *table = (CONST(int) *)s_.table;
  const int none = g_.its[0].r;
  const unsigned *tags_ = arrival.tags;
  const int marked_ = arrival.marked;
  asm volatile("" : : "s"(none), "s"(cut), "s"(teams), "s"(c0), "s"(c1), "s"(block), "s"(shift), "s"(table), "s"(tags_), "s"(marked_));
  if (none < 0) return meanwhile();
#ifdef ABSENT
  if (rank == ABSENT && !kh) return meanwhile();
#endif
  const int team = run < cut ? 0 : 1, begins = rank * NW;
  const int r = g_.its[team].r, old = g_.its[team].old;
  const unsigned ring_at = (unsigned)(unsigned long)(__attribute__((address_space(3))) u4 *)ring;
  auto place_at = [&](int c) { return uni((run * DEPTH + (unsigned)c % DEPTH) * CK * PK * 16); };
  const char *cache_of = kv + kh * pair;
  auto mine = [&](int c) { return c % H == h; };
  auto find = [&](int c) {
    const unsigned base = uni((c - 1) * CK);
    return cache_of + table[(long)r * stride + (base >> shift)] * block + (base & (page - 1)) * token;
  };
  auto load_first = [&]() {
#pragma unroll
    for (int i = 0; i < DEPTH; i++)
      if (c0 + i > 0 && c0 + i < c1 && mine(c0 + i)) load_chunk(cache_of + at_first[i], ring_at + place_at(c0 + i), token);
  };
#pragma clang loop unroll(disable)
  for (int m = 0; m < teams; m++) {
    CONST(Its) *its = &g_.its[m];
    asm volatile("" : "+s"(its));
    const int st = its->st, n = its->n, begin = its->first - begins, row0 = run * 2;
    const bool fills = begin >= 0 && w < n;
    u2 raw[10];
    const bool waits_here = arrival.tags || arrival.marked;
    if (waits_here && !m) load_first();
    if (!m) meanwhile();
    wait_rows(arrival, st, st + n);
    load_lines(qkv, arrival.marked, raw, [&](int k) -> long {
      if (k >= 8) return fills ? (st + w) * (long)COLS + (HEADS + kh + (k - 8) * PAIRS) * WIDE : -1;
      const int row = row0 + k / 4;
      return row < n ? (st + row) * (long)COLS + (kh * 8 + h * 4 + k % 4) * WIDE : -1;
    });
    if (!waits_here && !m) load_first();
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
      f8 both;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        float v[4];
        norm4(raw[k + i], eps, v, scale);
#pragma unroll
        for (int e = 0; e < 4; e++) both[i * 4 + e] = v[e];
      }
      const auto o = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(both, 1.f);
#pragma unroll
      for (int i = 0; i < 2; i++) ((unsigned *)&queries[m][(((h * 4 + run) * 8 + k + i) * 2 + half) * QP])[lane] = (unsigned)o[i];
    }
    if (begin < 0) continue;
    unsigned k = 0, v = 0;
    const int at = half * WIDE / 4 + lane;
    if (fills) {
      float x[4] = {lo(raw[9].x), hi(raw[9].x), lo(raw[9].y), hi(raw[9].y)};
      v = fp8x4(x, v_code);
      norm4(raw[8], eps, x);
#pragma unroll
      for (int i = 0; i < 4; i++) x[i] = bf(x[i]);
      k = fp8x4(x, k_code);
      if (const long slot = m ? slots[1] : slots[0]; slot >= 0) {
        unsigned *cache = (unsigned *)(kv + (slot >> shift) * block + kh * pair + (slot & (page - 1)) * token);
        cache[at] = k, cache[at + D / 4] = v;
      }
    }
#pragma unroll
    for (int e = 0; e < CK; e += WAVES) {
      unsigned *to = (unsigned *)&ring[(begin * DEPTH * CK + w + e) * PK];
      to[at] = e ? 0 : k, to[at + D / 4] = e ? 0 : v;
    }
  }
  if (l < H && !h) landed[run][l] = consumed[run][l] = 0;
  lds_barrier();
  i8 qr[J];
#pragma unroll
  for (int j = 0; j < J; j++) {
    const u4 *b = &queries[team][(h * 64 + j * 16 + lane) * QP + half * 2];
    qr[j] = __builtin_bit_cast(i8, U4{b[0], b[1]});
  }
  f8 acc[4][J], total[J];
#pragma unroll
  for (int j = 0; j < J; j++) {
    total[j] = f8{};
#pragma unroll
    for (int d = 0; d < 4; d++) acc[d][j] = f8{};
  }
  const i16 ones16 = i16{} + 0x38383838;
  typedef volatile __attribute__((address_space(3))) int word_t;
  auto tell = [&](const int *word, int v) {
    FENCE;
    if (threadIdx.x % 32 == 0) *(word_t *)word = v;
  };
  auto wait_until = [&](const int *word, int v) {
    Deadline wait;
#pragma clang loop unroll(disable)
    while (uni(*(word_t *)word) < v) wait.check();
  };
  i16 weights[J];
  int scales[J];
  auto last_of = [&](int c) { return !c ? 0 : c * CK > old ? old - (c - 1) * CK - 1 : CK; };
  auto arrive = [&](int c, bool two) __attribute__((always_inline)) {
    const int own = mine(c) ? c : c + 1;
    if (own < c1) {
      if (own + H < c1) CHUNKS_LEFT(1);
      else CHUNKS_LEFT(0);
      const unsigned v = lane_again();
      if (const int last = last_of(own); own && last < CK)
#pragma clang loop unroll(disable)
        for (int e = v / 16; e < CK; e += 2)
          if (e > last) ((u4 *)((char *)ring + place_at(own)))[e * PK + v % 16] = u4{0, 0, 0, 0};
      tell(&landed[run][h], own + 1);
    }
    if (two || own != c) wait_until(&landed[run][1 - h], own == c ? c + 2 : c + 1);
  };
  auto score = [&](int c, int part) __attribute__((always_inline)) {
    const unsigned v = lane_again();
    const int at_ = place_at(c), last_key = last_of(c), last_row = !c;
    const bool cut_ = last_key < CK;
    i8 k[4];
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const lu4 *b = (lu4 *)((char *)ring + at_ + h * WIDE + s * 16 * PK * 16 + v % 16 * PK * 16 + v / 16 * 32);
      k[s] = __builtin_bit_cast(i8, U4{b[0], b[1]});
    }
#pragma unroll
    for (int g = 0; g < J; g += 2) {
      f8 x[2][4];
#pragma unroll
      for (int i = 0; i < 8; i++) x[i / 4][i % 4] = MMA(k[i % 4], qr[g + i / 4], f8{});
      if (cut_) {
#pragma unroll
        for (int s = 0; s < 4; s++)
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const int seen = last_key + last_row * ((g + i) * 2 + (int)(v % 16 / 8)) + 1 - (s * 16 + (int)(v / 16 * 8));
            const unsigned bits = (1u << min(max(seen, 0), 8)) - 1;
#pragma unroll
            for (int e = 0; e < 8; e++) {
              const unsigned keeps = (int)(bits << (31 - e)) >> 31;
              float y = x[i][s][e];
              x[i][s][e] = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, y) & keeps | 0xff800000u & ~keeps);
            }
          }
      }
#pragma unroll
      for (int i = 0; i < 2; i++) {
        float top = x[i][0][0];
#pragma unroll
        for (int e = 1; e < 32; e++) top = fmaxf(top, x[i][e / 8][e % 8]);
        const int two_to = (int)__builtin_ceilf(fmaxf(fmaxf(top, __shfl_xor(top, 16, 32)), -100.f)) + 127 - 7;
        scales[g + i] = part ? scales[g + i] | two_to << 16 : two_to;
#pragma unroll
        for (int s = 0; s < 4; s++) {
#if FORM == 1
          f8 y;
#pragma unroll
          for (int e = 0; e < 8; e++) y[e] = __builtin_amdgcn_exp2f(x[i][s][e]);
          const auto o = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(y, __uint_as_float((unsigned)two_to << 23));
#else
          unsigned o[2] = {0, 0};
#pragma unroll
          for (int e = 0; e < 8; e++) o[e / 4] = __builtin_amdgcn_cvt_pk_u8_f32((x[i][s][e] - (float)(two_to - 127)) * 8.f + 56.f, e % 4, o[e / 4]);
#endif
          weights[g + i][part * 8 + s * 2] = (int)o[0], weights[g + i][part * 8 + s * 2 + 1] = (int)o[1];
        }
      }
    }
    FENCE;
  };
#pragma clang loop unroll(disable)
  for (int c = c0; c < c1; c = uni(c + 2)) {
    const bool two = c + 1 < c1;
    arrive(c, two);
    score(c, 0);
    if (two) score(c + 1, 1);
    else {
#pragma unroll
      for (int j = 0; j < J; j++)
#pragma unroll
        for (int e = 8; e < 16; e++) weights[j][e] = 0;
    }
    const unsigned v = lane_again();
    i16 values[4];
#pragma unroll
    for (int part = 0; part < 2; part++) {
      const char *column = (char *)ring + place_at(two ? c + part : c) + h * WIDE + D + (v / 16 * 8 + (v & 3) + (v >> 3 & 1) * 4) * PK * 16 + (v & 4) * 2;
#pragma unroll
      for (int d = 0; d < 4; d++)
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const i2 x = __builtin_amdgcn_ds_load_tr8_b64_v2i32((li2 *)(column + d * 16 + s * 16 * PK * 16));
          values[d][part * 8 + s * 2] = x.x, values[d][part * 8 + s * 2 + 1] = x.y;
        }
    }
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int kb = scales[j] | scales[j] << 8;
#pragma unroll
      for (int d = 0; d < 4; d++) acc[d][j] = SCALED(values[d], weights[j], kb, acc[d][j]);
      total[j] = SCALED(ones16, weights[j], kb, total[j]);
    }
    asm volatile("s_wait_dscnt 0" : : : "memory");
    FENCE;
    const int next = mine(c) ? c + DEPTH : c + DEPTH + 1;
    tell(&consumed[run][h], c + 2);
    if (next < c1) {
      wait_until(&consumed[run][1 - h], c + 2);
      load_chunk(find(next), ring_at + place_at(next), token);
    }
  }
  tell(&consumed[run][h], 1 << 30);
  wait_until(&consumed[run][1 - h], 1 << 30);
  constexpr int RUN = DEPTH * CK * PK, OWN = 8 * J * 32, NEXT = H * OWN;
  static_assert(NEXT + H * OWN <= RUN && NEXT * 16 < 65536);
  const auto outputs_of = [&](int run_) { return run_ * RUN + (run_ % 2 ? 0 : RUN - NEXT) + h * OWN; };
  const All all_ = arguments();
  float *sums_to = all_.part;
  const Where us = where_am_i();
  const auto &end_ = *(CONST(Group) *)&all_.plan->groups[us.rank];
  const int split = end_.cut, both_ = end_.teams, rows_[2] = {end_.its[0].n, end_.its[1].n}, waves_ = end_.its[1].waves;
#pragma unroll
  for (int j = 0; j < J; j++) {
    added[h * NW + run][j * 16 + lane] = total[j][0];
#pragma unroll
    for (int d = 0; d < 4; d++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const unsigned c = d * 2 + e;
        const f4 v = f4{acc[d][j][e * 4], acc[d][j][e * 4 + 1], acc[d][j][e * 4 + 2], acc[d][j][e * 4 + 3]};
        ring[outputs_of(run) + (c * J + j) * 32 + (c * 2 ^ lane) + half * 16] = __builtin_bit_cast(u4, v);
      }
  }
  const unsigned lane_ = lane_again(), c_ = lane_ % 16 / 4 * 2 + lane_ % 2;
  const lu4 *at_[8][NW / 2];
#pragma unroll
  for (int i = 0; i < 8 * NW / 2; i++) {
    const int y = i / (NW / 2), pair_ = i % (NW / 2);
    at_[y][pair_] = (const lu4 *)ring + outputs_of(pair_ * 2) + (c_ * J + run) * 32 + (c_ * 2 ^ (y * 2 + lane_ / 16)) + lane_ / 2 % 2 * 16;
    asm volatile("" : "+v"(at_[y][pair_]));
  }
  const lfloat *added_at = (const lfloat *)added + h * NW * 64 + run * 16 + lane_ % 16;
  asm volatile("" : "+v"(added_at));
  lds_barrier();
  f4 got[8][NW];
  float one_[NW];
#pragma unroll
  for (int k = 0; k < NW; k++) one_[k] = added_at[k * 64];
#pragma unroll
  for (int y = 0; y < 8; y++)
#pragma unroll
    for (int k = 0; k < NW; k++) got[y][k] = __builtin_bit_cast(f4, (u4)at_[y][k / 2][k % 2 * NEXT]);
  FENCE;
  const auto hand_over = [&]<bool SHARED>(int m) __attribute__((always_inline)) {
    const int n = m ? rows_[1] : rows_[0], place = (us.kh * 128 + us.rank) * 2 + m, from = m ? split : 0, to = m ? min(NW, split + waves_) : split;
    const auto its = [&](int k) { return !SHARED || (k >= from && k < to); };
    char *part_ = (char *)(sums_to + ((size_t)place * 64 + h * 32 + run * 8) * PART);
    const unsigned piece_ = piece(lane_) * 4;
#pragma unroll
    for (int y = 0; y < 8; y++) {
      f4 o{0, 0, 0, 0};
#pragma unroll
      for (int k = 0; k < NW; k++) if (its(k)) o += got[y][k];
      if (run * 2 + y / 4 < n) store_dev((float *)(part_ + (y * PART * 4 + piece_)), __builtin_bit_cast(u4, o));
    }
    float s = 0;
#pragma unroll
    for (int k = 0; k < NW; k++) if (its(k)) s += one_[k];
    if (lane_ < 16 && run * 2 + (int)lane_ / 8 < n)
      asm volatile("global_store_b32 %0, %1, off scope:" HAND : : "v"(sums(sums_to) + (size_t)(h * 64 + run * 16 + lane_) * PLACES + place), "v"(s) : "memory");
  };
  if (both_ == 1) hand_over.template operator()<false>(0);
  else hand_over.template operator()<true>(0), hand_over.template operator()<true>(1);
}
__device__ inline bool any_empty(const u4 (&v)[M], unsigned x) {
  unsigned top[M * 4 + 1];
#pragma unroll
  for (int e = 0; e < M * 4; e++) top[e] = v[e / 4][e % 4];
  top[M * 4] = x;
#pragma unroll
  for (int n = M * 4 + 1; n > 1; n = (n + 2) / 3)
#pragma unroll
    for (int i = 0; i < (n + 2) / 3; i++) top[i] = max(max(top[i * 3], top[min(i * 3 + 1, n - 1)]), top[min(i * 3 + 2, n - 1)]);
  return top[0] == EMPTY;
}
template <bool ONE> __device__ __attribute__((always_inline)) inline void collect(const char *qkv, const Plan_ *plan, float *part, const Output &out, bool waits, const Arrival &arrival, const Share_ &us, Output_ o, f4 (*four)[32], float (*seen)[H]) {
  const int w = uni(threadIdx.x / 32), l = threadIdx.x % 32, half = l / 16;
  const auto &s_ = *(CONST(Step) *)&plan->step;
  const float eps = s_.eps, v_scale = s_.v_scale;
  const int at_once = ONE ? 1 : us.at_once, team = ONE ? WAVES : us.team, mine = ONE ? min(us.mine, 1) : us.mine, q = w / at_once, first = w % at_once;
  if (team > 1 && first >= mine) lds_barrier();
#pragma clang loop unroll(disable)
  for (int k = first; k < mine; k = uni(k + at_once)) {
    if (k != first) o = output_of(plan, part, us, k, w);
    const int row = o.row, head = o.head, r = o.r, old = o.old, splits = o.splits;
    const long line = (long)row * COLS;
    f4 acc{0, 0, 0, 0};
    float s = 0;
    u2 gate[1] = {{0, 0}};
    const bool ahead = r >= 0 && old >= 0 && !q && !arrival.tags;
    if (ahead) gate[0] = get_dev(qkv + (line + (HEADS + 2 * PAIRS + head) * WIDE) * 2 + l * 8);
    auto offset = [&](int p) { return part_offset(p, ((CONST(Row) *)&plan->rows[row])->second) + piece(l) * 4; };
    auto clear = [&]() {
#pragma clang loop unroll(disable)
      for (int c = q; old >= 0 && c < splits; c = uni(c + team)) store_dev((float *)(o.from + offset(c)), u4{EMPTY, EMPTY, EMPTY, EMPTY});
    };
    if (old >= 0) {
#pragma clang loop unroll(disable)
      for (int c = q; c < splits; c = uni(c + M * team)) {
        u4 v[M];
        const bool sums_here = l % 16 < M && c + l % 16 * team < splits;
        const int its = sums_here ? c + l % 16 * team : c;
        const int last = c == q ? o.last : min(M - 1, (splits - 1 - c) / team);
        if (c != q)
#pragma unroll
          for (int e = 0; e < M; e++) o.at[e] = part_offset(c + min(e, last) * team, ((CONST(Row) *)&plan->rows[row])->second);
        const float *all = o.all + (half ? PLACES : 0) + (its * 2 + (its ? 0 : ((CONST(Row) *)&plan->rows[row])->second));
        Deadline wait;
        const unsigned piece_ = piece(l) * 4, last_at = o.at[M - 1] + piece_;
        for (; __ballot(empty(load_four((const float *)(o.from + (size_t)last_at)))); wait.check());
        unsigned x;
#pragma clang loop unroll(disable)
        for (;;) {
#pragma unroll
          for (int e = 0; e < M; e++) v[e] = load_four((const float *)(o.from + (size_t)(o.at[e] + piece_)));
          x = __builtin_bit_cast(unsigned, load_word(all));
          if (!__ballot(any_empty(v, x))) break;
          wait.check();
        }
        if (sums_here) s += __builtin_bit_cast(float, x), *(unsigned *)all = EMPTY;
#pragma unroll
        for (int e = 0; e < M; e++) acc += e <= last ? __builtin_bit_cast(f4, v[e]) : f4{0, 0, 0, 0};
      }
#pragma unroll
      for (int n = 8; n; n >>= 1) s += __shfl_xor(s, n, 32);
    }
    f4 open;
    const bool here = ahead && !(arrival.marked && __ballot(marked(gate[0])));
    if (here) open = opened(gate[0]);
    if (team > 1) {
      four[w][l] = acc;
      if (l % 16 == 0) seen[w][half] = s;
      const lu4 *four_at = (const lu4 *)&four[w % at_once][l];
      const lfloat *seen_at = (const lfloat *)&seen[w % at_once][half];
      asm volatile("" : "+v"(four_at), "+v"(seen_at));
      lds_barrier();
      if (q) {
        clear();
        break;
      }
      f4 got[WAVES];
      float one[WAVES];
#pragma unroll
      for (int n = 0; n < WAVES; n++)
        if (n < team) got[n] = __builtin_bit_cast(f4, (u4)four_at[n * at_once * 32]), one[n] = seen_at[n * at_once * H];
        else got[n] = f4{0, 0, 0, 0}, one[n] = 0;
      FENCE;
      acc = f4{0, 0, 0, 0}, s = 0;
#pragma unroll
      for (int n = 0; n < WAVES; n++) acc += got[n], s += one[n];
    }
    if (r >= 0 && !here) {
      wait_rows(arrival, row, row + 1);
      u2 raw[3];
      load_lines(qkv, arrival.marked, raw, [&](int e) -> long {
        return e == 0 ? line + (HEADS + 2 * PAIRS + head) * WIDE : old >= 0 ? -1 : e == 1 ? line + head * WIDE : head < 2 * PAIRS ? line + (HEADS + head) * WIDE : -1;
      });
      asm volatile("" : : "v"(raw[1]), "v"(raw[2]));
      open = opened(raw[0]);
    }
    if (old >= 0) store_wide(out, row, head, finished(acc, s, open, v_scale, eps));
    else if (r >= 0 || !waits) store_wide(out, row, head, u2{0, 0});
    clear();
  }
}
extern "C" __global__ __launch_bounds__(WAVES * 32) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2))) void attention_long(
    const char *qkv, char *kv, const Plan_ *plan, float *part, Arrival arrival, Late) {
  PREFETCH_CODE(code_end);
  const int w = uni(threadIdx.x / 32);
  if (w < 4) __builtin_amdgcn_s_setprio(3); else __builtin_amdgcn_s_setprio(1);
  if (!w) __builtin_prefetch(&plan->rows[where_am_i().rank / 8 + 16 * (threadIdx.x % 32)]);
  __shared__ f4 four[WAVES][32];
  __shared__ float seen[WAVES][H];
  __shared__ int kept[WAVES][32];
  stream(qkv, kv, plan, arrival, [&]() __attribute__((always_inline)) {
    const All a = arguments();
    First f{Output_{}, share_of(a.late.rows, where_am_i(), a.late.groups / 2)};
    if (w % f.us.at_once < f.us.mine) f.o = output_of(a.plan, a.part, f.us, w % f.us.at_once, w);
    kept[w][threadIdx.x % 32] = packed(f);
  });
  const First f = unpacked(kept[w][threadIdx.x % 32]);
  const All a = arguments();
  fill_ones(a.late.ones, a.late.lines, a.late.groups, WAVES);
  const Output out{a.late.out, a.late.codes, a.late.rows, HEADS};
  if (f.us.at_once == 1) collect<true>(a.qkv, a.plan, a.part, out, a.late.ones != nullptr, a.arrival, f.us, f.o, four, seen);
  else collect<false>(a.qkv, a.plan, a.part, out, a.late.ones != nullptr, a.arrival, f.us, f.o, four, seen);
}
CODE_END
"""


@functools.cache
def _functions(device: int) -> dict[str, ctypes.c_void_p]:
    hip, module, found = _hip(), ctypes.c_void_p(), {}
    source = f"#define FORM {windows.FORMS[windows.form]}\n" + _SOURCE
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(source)), "module load")
    for name in ("long_plan", "attention_long"):
        fn = found[name] = ctypes.c_void_p()
        _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return found


def groups_for(rows: int) -> int:
    """Workgroups of the launches of a step with so many rows."""
    return FEWER_GROUPS if rows in WIDE_ROWS else GROUPS


def blocker(device: torch.device) -> str | None:
    """Why the kernel cannot run here, or None."""
    if windows.form == "bf16":
        return "BF16 queries stay with the kernel of two launches"
    units = torch.cuda.get_device_properties(device).multi_processor_count
    return None if units >= GROUPS else f"{units} compute units for {GROUPS} workgroups"


def long_plan(
    plan: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    beside: bool = False,
) -> None:
    requests, rows, page = seq_lens.shape[0], slot_mapping.shape[0], kv_cache.shape[2]
    tensors = (query_start_loc, seq_lens, block_table, slot_mapping, k_scale, v_scale, plan)
    block, head, token = kv_cache.stride()[:3]
    args = struct.pack(
        "<7Q3q6i2f",
        *(x.data_ptr() for x in tensors),
        *(block, 2 * head, token, page, page.bit_length() - 1, block_table.stride(0)),
        *(requests, rows, groups_for(rows) // 2, eps, scale * 1.4426950408889634),
    )
    windows.launch(_functions(plan.device.index)["long_plan"], args, 128, 256, 0, beside)


def long_attention(
    qkvg: torch.Tensor,
    kv_cache: torch.Tensor,
    plan: torch.Tensor,
    rows: int,
    parts: torch.Tensor,
    out: torch.Tensor | None,
    comes: Rows,
    ones: torch.Tensor | None,
    codes: torch.Tensor | None = None,
    barrier: bool = False,
) -> None:
    assert comes.parts == 1
    beside = (comes.marks or comes.tags is not None) and not barrier
    pointers = (qkvg, kv_cache, plan, parts)
    args = struct.pack("<4Q", *(x.data_ptr() for x in pointers)) + windows.pack_arrival(comes)
    codes_at, ones_at, lines = pack_output(codes, ones)
    args += struct.pack("<3Q", 0 if out is None else out.data_ptr(), codes_at, ones_at)
    groups = groups_for(rows)
    args += struct.pack("<3i4x", lines, rows, groups)
    windows.launch(_functions(qkvg.device.index)["attention_long"], args, groups, 256, 0, beside)
