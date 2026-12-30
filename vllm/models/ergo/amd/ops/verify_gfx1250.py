# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check of drafted tokens on vocabulary shards in one launch: scaled logits, top-p cut,
acceptance, and the next token."""

import functools
import struct
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from .markov_gfx1250 import COMMON, GROUPS, VOCAB_SHARD, WORLD, function, launch, map_peers
from .verify_many_gfx1250 import KERNEL as _MANY

STEPS = 6


class Form(NamedTuple):
    reqs: int
    groups: int
    name: str = "verify"
    threads: int = 512

    @property
    def rows(self) -> int:
        return self.reqs * (STEPS + 1)


HALF = Form(4, GROUPS // 2)
MANY = Form(64, GROUPS, "verify_many", 1024)
_WORDS = 96

_DECLARATIONS = (
    COMMON
    + r"""
constexpr int L = ROWS, R = REQS, S = 6, B = 64, N = 66;
constexpr int HV = NT / C, WH = C / 32;
constexpr int H = 4;
constexpr int P = 96;
struct Req { int slot, row, rows, start, len, prompt, prefill, pad; float temp, draft_temp, top_p, width; long long seed; };
struct Args {
  const v4 *logits, *cache;
  const int *ids; const long long *pos;
  const unsigned *excluded;
  int *scanned; unsigned char *closed;
  int *total, *computed, *all_ids, *bins;
  long long *last; const long long *drafts;
  const float *rates;
  long long *out; int *num_sampled, *num_rejected; long long *drafted, *verified;
  u64 *const *peers; u64 *slots, *result;
  int all_stride, bins_stride, out_stride, end_id, rank, reqs, rows, cut;
  unsigned short tag[L], req_tag[R];
  Req req[R];
};
__device__ inline float ex(float x) { return exp2f(x * 1.44269504088896341f); }
__device__ inline float log1m(float r) {
  float p = 1.f / 8;
  p = 1.f / 7 + r * p; p = 1.f / 6 + r * p; p = 1.f / 5 + r * p; p = 1.f / 4 + r * p;
  p = 1.f / 3 + r * p; p = 1.f / 2 + r * p; p = 1.f + r * p;
  return r < 0.25f ? -r * p : ln(fmaxf(1.f - r, 5.960464477539063e-08f));
}
__device__ inline float uniform(u64 seed, u64 at) {
  unsigned c0 = (unsigned)at, c1 = (unsigned)(at >> 32), c2 = 0, c3 = 0, k0 = (unsigned)seed, k1 = (unsigned)(seed >> 32);
#pragma unroll
  for (int i = 0; i < 10; i++) {
    const u64 b = (u64)0xCD9E8D57u * c2, a = (u64)0xD2511F53u * c0;
    c0 = (unsigned)(b >> 32) ^ c1 ^ k0; c2 = (unsigned)(a >> 32) ^ c3 ^ k1;
    c1 = (unsigned)b; c3 = (unsigned)a;
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
  const int x = (int)c0;
  return fmaxf((float)(x < 0 ? ~x : x) * 4.6566127342e-10f, 4.6566127342e-10f);
}
template <class T>
__device__ inline T shared(const T &x) {
  static_assert(sizeof(T) == 4);
  int v = 0;
  if ((threadIdx.x & 31) == 0) v = __builtin_bit_cast(int, x);
  return __builtin_bit_cast(T, __builtin_amdgcn_readfirstlane(v));
}
enum { OPEN = 1, FIRST = 2, GREEDY = 4, DRAFTED = 8 };
__device__ inline u64 max64(u64 a, u64 b) { return a > b ? a : b; }
__device__ inline u64 key(float v, unsigned tag) { return ((u64)((unsigned)ordered(v) ^ 0x80000000u) << 32) | (tag << 18); }
__device__ inline float value_of(u64 w) {
  const int o = (int)((unsigned)(w >> 32) ^ 0x80000000u);
  return __builtin_bit_cast(float, o >= 0 ? o : o ^ 0x7fffffff);
}
__device__ inline u64 number(float v, unsigned tag) { return ((u64)__builtin_bit_cast(unsigned, v) << 32) | (tag << 18); }
__device__ inline float number_of(u64 w) { return __builtin_bit_cast(float, (unsigned)(w >> 32)); }
__device__ inline u64 wave_max(u64 m) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    m = max64(m, (u64)__shfl_xor((unsigned)(m >> 32), d, 32) << 32 | __shfl_xor((unsigned)m, d, 32));
  return m;
}
__device__ inline float wave_sum(float v) {
#pragma unroll
  for (int d = 16; d; d >>= 1) v += __shfl_xor(v, d, 32);
  return v;
}
__device__ inline unsigned tag_of_use(unsigned use, int phase) { return 1 + (use * 8 + phase) % 0x3fff; }
template <int K, bool PEER = false>
__device__ inline void await_all(u64 (&m)[K], const u64 *p, size_t step, unsigned tag, Patience &w) {
  for (;;) {
#pragma unroll
    for (int k = 0; k < K; k++) m[k] = PEER ? load_sys(p + k * step) : load_dev(p + k * step);
    bool all = true;
#pragma unroll
    for (int k = 0; k < K; k++) all &= tag_of(m[k]) == tag;
    if (all) return;
    w.wait();
  }
}
__device__ inline u64 await_dev(const u64 *p, unsigned tag, Patience &w) {
  u64 m[1];
  await_all(m, p, 1, tag, w);
  return m[0];
}
#ifdef BLOCK
enum { LEFT = 16, FLAG_BITS = 5 };
__device__ inline u64 amount(float v) { return (u64)(v * 1099511627776.f + 0.5f); }
__device__ inline u64 pack_amount(u64 v, unsigned tag) { return v >> 18 << 32 | tag << 18 | (v & IDS); }
__device__ inline u64 amount_of(u64 w) { return w >> 32 << 18 | (w & IDS); }
__device__ inline u64 from_lane(u64 v, int d) {
  return (u64)__shfl_xor((unsigned)(v >> 32), d, 32) << 32 | __shfl_xor((unsigned)v, d, 32);
}
__device__ inline float residual(float target, float draft, float &mass) {
  const float ratio = ex(draft - target);
  mass = ratio < 1.f ? ex(target) * (1.f - ratio) : 0.f;
  return ratio < 1.f ? target + log1m(ratio) : -INFINITY;
}
__device__ inline float running(const float *ratio, int step) {
  float run = 0;
#pragma unroll
  for (int j = S; j > 0; j--)
    if (j <= step) run = fminf(run + ratio[-j], 0.f);
  return run;
}
__device__ inline void join_row(const u64 *words, u64 *const (&peer)[W], size_t at, int rank, unsigned tag, u64 (*part)[4], Patience &w) {
  constexpr int WAVES = G / 32;
  const int t = threadIdx.x, wv = __builtin_amdgcn_readfirstlane(t / 32);
  if (wv < 2 * WAVES) {
    u64 m = await_dev(words + t, tag, w);
    if (wv < WAVES) m = wave_max(m);
    else {
      m = amount_of(m);
#pragma unroll
      for (int d = 16; d; d >>= 1) m += from_lane(m, d);
    }
    if (t % 32 == 0) part[wv][0] = m;
  }
  meet();
  if (t < 2 * W) {
    const bool mass = t >= W;
    u64 m = 0;
#pragma unroll
    for (int i = 0; i < WAVES; i++) { const u64 o = part[mass * WAVES + i][0]; m = mass ? m + o : max64(m, o); }
    store_sys(peer[t % W] + at + (t - t % W) + rank, mass ? pack_amount(m, tag) : m);
  }
  meet();
}
template <class Row>
__device__ inline u64 decide(const u64 *box, const Req &q, const Row *row, const int *best, const float *run, u64 (*part)[4], int &keep, Patience &w) {
  const int t = threadIdx.x, i = t / (2 * W), c = q.row + i;
  const bool mass = t / W % 2, here = i < q.rows;
  if (t < 64) {
    u64 m[1] = {0};
    if (here) await_all<1, true>(m, box + c * 2 * W + t % (2 * W), 1, tag_of_use(row[c].use, 4), w);
    if (mass) m[0] = amount_of(m[0]);
#pragma unroll
    for (int d = 1; d < W; d <<= 1) { const u64 o = from_lane(m[0], d); m[0] = mass ? m[0] + o : max64(m[0], o); }
    if (here && t % W == 0) {
      if (!mass) part[i][0] = m[0];
      else if (i) {
        const auto &before = row[c - 1];
        bool ok = before.draft >= 0;
        if (before.flags & GREEDY) ok &= best[c - 1] == before.draft;
        else {
          const float p = ex(run[c]), left = (float)m[0] * 9.094947017729282e-13f, rest = left + 1.f - p;
          const float limit = row[c].draft < 0 ? p : rest > 0.f ? left / rest : 1.f;
          ok &= uniform((u64)q.seed ^ (u64)(i - 1) << 32, (u64)before.pos) <= limit;
        }
        part[i][1] = ok;
      }
    }
  }
  meet();
  keep = 0;
  if (t) return 0;
  bool on = true;
  for (int j = 1; j < q.rows; j++) {
    const auto &before = row[q.row + j - 1];
    const bool ok = part[j][1];
    on &= before.draft >= 0 && (ok || !(before.flags & GREEDY));
    if (on && ok) keep = j;
  }
  return part[keep][0];
}
#endif

"""
)

_KERNEL = r"""
extern "C" __global__ __launch_bounds__(NT) void verify(Args a) {
  __shared__ float xs[L][C + 4], ds[L][C + 4];
  __shared__ u64 hist[L][N + 1];
  __shared__ u64 part[L][NW][2];
  __shared__ u64 lead_part[NW][4];
  __shared__ float lead_sum[N][NW + 1], lead_bin[N], upto[B], carry[2];
  __shared__ unsigned reached[2];
  __shared__ struct { long long pos; int slot, draft, step, flags; unsigned use; float scale, draft_scale, width, top_p; } row[L];
  __shared__ Req req[R];
  __shared__ int source[L];
  __shared__ int far[L][C + 4];
  __shared__ float weight[L][C + 4];
  __shared__ float top[L], draft_top[L], at[L], draft_at[L], mass[L], draft_mass[L], above[L];
  __shared__ int best[L], cut[L];
  __shared__ int accepted[R][S + 2];
  const int t = threadIdx.x, wv = t / 32, l = t % 32, g = blockIdx.x, n = a.reqs, rows = a.rows;
  const int half = t / C, col = t % C;
  const unsigned token = a.rank * V + g * C;
  const int helps = g < H * rows ? g / H : -1, quarter = g % H, lead = quarter == 0 ? helps : -1;
  Patience w;
  auto slot_of = [&](int r, int g) { return a.slots + ((size_t)r * G + g) * P; };
  auto mail_of = [&](u64 *box, int phase, int r, int rank) { return box + (((size_t)phase * L + r) * W + rank) * H * P; };
  u64 *const finals = a.slots + (size_t)L * G * P;
  constexpr size_t LAST = (size_t)4 * L * W * H * P;
  u64 *peer[W];
#pragma unroll
  for (int r = 0; r < W; r++) peer[r] = a.peers[r];
  for (int k = t; k < rows * (C / 4); k += NT)
    __builtin_amdgcn_global_load_async_to_lds_b128(
        (__attribute__((address_space(1))) i4 *)(a.logits + (size_t)(k / (C / 4)) * (V / 4) + g * (C / 4) + k % (C / 4)),
        (__attribute__((address_space(3))) i4 *)&xs[k / (C / 4)][k % (C / 4) * 4], 0, 0);
  const unsigned bans = a.excluded[(g * C + col) / 32];
  if (t < n) req[t] = a.req[t];
  if (t < n * S) {
    const Req &q = a.req[t / S];
    if (t % S + 1 < q.rows) source[q.row + t % S] = q.slot * S + t % S;
    if (t % S == 0) source[q.row + q.rows - 1] = -1;
  }
  if (t < n * (S + 1)) {
    const int r = t / (S + 1), i = t % (S + 1);
    const Req &q = a.req[r];
    if (i < q.rows) {
      auto &o = row[q.row + i];
      const int k = q.start + q.len - q.rows + i;
      const long long p = a.pos[k];
      int id[S + 2];
#pragma unroll
      for (int j = 0; j < S + 2; j++) id[j] = j <= q.rows - 1 ? a.ids[k - i + j] : -1;
      const int have = a.total[q.slot], seen = a.closed ? a.scanned[q.slot] : have;
      bool open = a.closed && !a.closed[q.slot];
      const bool placeholder = p < q.prefill;
      int flags = (i + 1 < q.rows ? DRAFTED : 0) | (q.temp == 0.f ? GREEDY : 0) | (p + 1 == q.prompt ? FIRST : 0);
      if (open)
        for (int c = seen; c < have; c++) open &= a.all_ids[(size_t)q.slot * a.all_stride + c] != a.end_id;
#pragma unroll
      for (int j = 1; j <= S; j++) open &= j > i || id[j] != a.end_id;
      o.slot = q.slot; o.step = i; o.pos = p; o.use = a.tag[q.row + i]; o.top_p = q.top_p;
      o.draft = placeholder ? -1 : id[i + 1];
      o.scale = q.temp == 0.f ? 1.f : 1.f / q.temp;
      o.draft_scale = q.draft_temp == 0.f ? 1.f : 1.f / q.draft_temp;
      o.width = q.width;
      o.flags = flags | (open ? OPEN : 0);
    }
  }
  const unsigned banned = bans >> (col % 32) & 1;
  meet();
  for (int k = t; k < rows * (C / 4); k += NT) {
    const int from = source[k / (C / 4)];
    if (from >= 0)
      __builtin_amdgcn_global_load_async_to_lds_b128(
          (__attribute__((address_space(1))) i4 *)(a.cache + (size_t)from * (V / 4) + g * (C / 4) + k % (C / 4)),
          (__attribute__((address_space(3))) i4 *)&ds[k / (C / 4)][k % (C / 4) * 4], 0, 0);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  meet();
  SLOW_WAVE(0);
  constexpr int Q = 4;
  for (int r0 = half; r0 < rows; r0 += HV * Q) {
    int flags[Q];
    float scale[Q], draft_scale[Q], x[Q], d[Q];
#pragma unroll
    for (int i = 0; i < Q; i++) {
      const int r = r0 + HV * i < rows ? r0 + HV * i : r0;
      flags[i] = shared(row[r].flags); scale[i] = shared(row[r].scale); draft_scale[i] = shared(row[r].draft_scale);
      x[i] = xs[r][col]; d[i] = ds[r][col];
    }
    u64 m[2 * Q];
#pragma unroll
    for (int i = 0; i < Q; i++) {
      const bool off = (flags[i] & OPEN) && (banned || ((flags[i] & FIRST) && token + col == (unsigned)a.end_id));
      x[i] = off ? -INFINITY : x[i] * scale[i];
      d[i] = flags[i] & DRAFTED ? d[i] * draft_scale[i] : -INFINITY;
      m[2 * i] = word(ordered(x[i]), 0, token + col);
      m[2 * i + 1] = key(d[i], 0);
    }
#pragma unroll
    for (int e = 16; e; e >>= 1)
#pragma unroll
      for (int i = 0; i < 2 * Q; i++)
        m[i] = max64(m[i], (u64)__shfl_xor((unsigned)(m[i] >> 32), e, 32) << 32 | __shfl_xor((unsigned)m[i], e, 32));
#pragma unroll
    for (int i = 0; i < Q; i++) {
      const int r = r0 + HV * i;
      if (r >= rows) break;
      xs[r][col] = x[i]; ds[r][col] = d[i];
      if (l == 0) { part[r][wv % WH][0] = m[2 * i]; part[r][wv % WH][1] = m[2 * i + 1]; }
    }
  }
  if (col < N)
    for (int r = half; r < rows; r += HV) hist[r][col] = 0;
  meet();
  if (t < rows) {
    const unsigned tag = tag_of_use(row[t].use, 0) << 18;
    u64 m = part[t][0][0], f = part[t][0][1];
#pragma unroll
    for (int i = 1; i < WH; i++) { m = max64(m, part[t][i][0]); f = max64(f, part[t][i][1]); }
    const int d = row[t].draft - (int)token;
    const bool here = d >= 0 && d < C && row[t].draft >= 0;
    const float x = here ? xs[t][d] : -INFINITY, y = here ? ds[t][d] : -INFINITY;
    u64 *s = slot_of(t, g);
    store_dev(s, m | tag); store_dev(s + 1, f | tag);
    store_dev(s + 2, key(x, 0) | tag); store_dev(s + 3, key(y, 0) | tag);
  }
  if (lead >= 0) {
    const unsigned tag = tag_of_use(shared(row[lead].use), 0);
    constexpr int PER = G * 4 / NT;
    u64 some[PER];
    await_all(some, slot_of(lead, t / 4) + t % 4, (size_t)NT / 4 * P, tag, w);
    u64 m = some[0];
#pragma unroll
    for (int i = 1; i < PER; i++) m = max64(m, some[i]);
#pragma unroll
    for (int d = 16; d > 2; d >>= 1)
      m = max64(m, (u64)__shfl_xor((unsigned)(m >> 32), d, 32) << 32 | __shfl_xor((unsigned)m, d, 32));
    if (l < 4) lead_part[wv][l] = m;
    meet();
    if (t < 4 * W) {
      m = lead_part[0][t % 4];
#pragma unroll
      for (int i = 1; i < NW; i++) m = max64(m, lead_part[i][t % 4]);
      store_sys(mail_of(peer[t / 4], 0, lead, a.rank) + t % 4, m);
    }
  }
  SLOW(0);
  for (int k = t; k < rows * 4; k += NT) {
    const int r = k / 4, f = k % 4;
    const unsigned tag = tag_of_use(row[r].use, 0);
    u64 from[W];
    await_all<W, true>(from, mail_of(peer[a.rank], 0, r, 0) + f, H * P, tag, w);
    const u64 m = max64(max64(from[0], from[1]), max64(from[2], from[3]));
    if (f == 0) { top[r] = value_of(m); best[r] = id_of(m); }
    else (f == 1 ? draft_top : f == 2 ? at : draft_at)[r] = value_of(m);
  }
  meet();
  auto distance = [](float x, float top, float width) {
    const float d = (top - x) * width;
    return d < 262143.f ? (int)d : 262144;
  };
  const int phases = a.cut ? 3 : 1;
  for (int ph = 1; ph <= phases; ph++) {
    const int shift = 18 - 6 * ph;
    if (ph == 1) {
      for (int r0 = half; r0 < rows; r0 += HV * Q) {
        float peak[Q], draft_peak[Q], width[Q], e[Q], tail[Q], drafts[Q];
        int d[Q];
#pragma unroll
        for (int i = 0; i < Q; i++) {
          const int r = r0 + HV * i < rows ? r0 + HV * i : r0;
          peak[i] = shared(top[r]); draft_peak[i] = shared(draft_top[r]); width[i] = shared(row[r].width);
          e[i] = xs[r][col]; drafts[i] = ds[r][col];
        }
#pragma unroll
        for (int i = 0; i < Q; i++) {
          d[i] = distance(e[i], peak[i], width[i]);
          e[i] = ex(e[i] - peak[i]) * 1099511627776.f;
          tail[i] = d[i] < 262144 ? 0.f : e[i];
          drafts[i] = drafts[i] == -INFINITY ? 0.f : ex(drafts[i] - draft_peak[i]) * 1099511627776.f;
        }
#pragma unroll
        for (int k = 16; k; k >>= 1)
#pragma unroll
          for (int i = 0; i < Q; i++) { tail[i] += __shfl_xor(tail[i], k, 32); drafts[i] += __shfl_xor(drafts[i], k, 32); }
#pragma unroll
        for (int i = 0; i < Q; i++) {
          const int r = r0 + HV * i;
          if (r >= rows) break;
          far[r][col] = d[i]; weight[r][col] = e[i];
          if (d[i] < 262144) __atomic_fetch_add(&hist[r][d[i] >> shift], (u64)e[i], __ATOMIC_RELAXED);
          if (l == 0) {
            __atomic_fetch_add(&hist[r][B], (u64)tail[i], __ATOMIC_RELAXED);
            __atomic_fetch_add(&hist[r][B + 1], (u64)drafts[i], __ATOMIC_RELAXED);
          }
        }
      }
    } else {
      for (int r = half; r < rows; r += HV) {
        const int d = far[r][col];
        if (d >> (shift + 6) == shared(cut[r])) __atomic_fetch_add(&hist[r][(d >> shift) & 63], (u64)weight[r][col], __ATOMIC_RELAXED);
      }
    }
    meet();
    SLOW_WAVE(ph);
    const int words = ph == 1 ? N : B;
    for (int k = t; k < rows * P; k += NT) {
      const int r = k / P, b = k % P;
      const unsigned tag = tag_of_use(shared(row[r].use), ph);
      if (b < words) {
        store_dev(slot_of(r, g) + b, number((float)hist[r][b] * 9.094947017729282e-13f, tag));
        hist[r][b] = 0;
      }
    }
    if (helps >= 0) {
      const unsigned tag = tag_of_use(shared(row[helps].use), ph);
      constexpr int F = G / H / NW, T = 3;
      const int thirds = ph == 1 && l < N - B ? T : 2;
      u64 got[T * F];
      for (;;) {
        bool all = true;
#pragma unroll
        for (int i = 0; i < T * F; i++)
          got[i] = i % T < thirds ? load_dev(slot_of(helps, quarter * (G / H) + i / T * NW + wv) + i % T * 32 + l) : tag << 18;
#pragma unroll
        for (int i = 0; i < T * F; i++) all &= tag_of(got[i]) == tag;
        if (all) break;
        w.wait();
      }
#pragma unroll
      for (int k = 0; k < T; k++) {
        float v = 0;
#pragma unroll
        for (int i = 0; i < F; i++) v += number_of(got[i * T + k]);
        if (k < thirds) lead_sum[k * 32 + l][wv] = v;
      }
      meet();
      SLOW_WAVE(ph);
      if (t < P * W && t % P < words) {
        const int b = t % P;
        float v = 0;
#pragma unroll
        for (int i = 0; i < NW; i++) v += lead_sum[b][i];
        store_sys(mail_of(peer[t / P], ph, helps, a.rank) + quarter * P + b, number(v, tag));
      }
    }
    SLOW(ph);
    if (lead >= 0) {
      const unsigned tag = tag_of_use(shared(row[lead].use), ph);
      const float base = ph == 1 ? 0.f : shared(above[lead]);
      float sum = 0;
      if (t < words) {
        u64 from[W * H];
        await_all<W * H, true>(from, mail_of(peer[a.rank], ph, lead, 0) + t, P, tag, w);
#pragma unroll
        for (int i = 0; i < W * H; i++) sum += number_of(from[i]);
        lead_bin[t] = sum;
      }
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const float o = __shfl_up(sum, d, 32); if (l >= d) sum += o; }
      if (t < B && l == 31) carry[wv] = sum;
      meet();
      const float total = ph == 1 ? shared(carry[0]) + shared(carry[1]) + shared(lead_bin[B]) : shared(mass[lead]), p = shared(row[lead].top_p);
      if (t < B) {
        upto[t] = base + sum + (wv ? shared(carry[0]) : 0.f);
        const unsigned m = __ballot(upto[t] >= p * total);
        if (l == 0) reached[wv] = m;
      }
      meet();
      if (t == 0) {
        const bool filter = p < 1.f && !(row[lead].flags & GREEDY);
        const int b = reached[0] ? __ffs(reached[0]) - 1 : reached[1] ? 31 + __ffs(reached[1]) : B - 1;
        const float before = b ? upto[b - 1] : base;
        const int c = filter ? (ph == 1 ? 0 : cut[lead] << 6) + b : -1;
        u64 *q = a.result + lead * 4;
        store_dev(q, ((u64)(unsigned)c << 32) | (tag << 18));
        store_dev(q + 1, number(!filter ? total : ph == phases ? upto[b] : before, tag));
        if (ph == 1) { store_dev(q + 2, number(total, tag)); store_dev(q + 3, number(lead_bin[B + 1], tag)); }
      }
    }
    if (t < rows) {
      const unsigned tag = tag_of_use(row[t].use, ph);
      const u64 *q = a.result + t * 4;
      if (ph == 1) {
        u64 m[4];
        await_all(m, q, 1, tag, w);
        cut[t] = (int)(m[0] >> 32); above[t] = number_of(m[1]); mass[t] = number_of(m[2]); draft_mass[t] = number_of(m[3]);
      } else {
        u64 m[2];
        await_all(m, q, 1, tag, w);
        cut[t] = (int)(m[0] >> 32); above[t] = number_of(m[1]);
      }
    }
    meet();
  }
  auto kept = [&](float x, float top, float width, int cut) { return cut < 0 || distance(x, top, width) <= cut; };
  SLOW_WAVE(4);
#ifdef BLOCK
  typedef int __attribute__((may_alias)) Any;
  Any (*const own)[4] = (Any (*)[4])&hist[0][0];
  if (t < rows) {
    const bool counts = row[t].draft >= 0 && !(row[t].flags & GREEDY);
    const float target = at[t] - top[t] - ln(above[t]), draft = draft_at[t] - draft_top[t] - ln(draft_mass[t]);
    mass[t] = !counts ? 0.f : kept(at[t], top[t], row[t].width, cut[t]) ? target - draft : -INFINITY;
  }
  meet();
  if (t < n * (S + 1)) {
    const Req &q = req[t / (S + 1)];
    const int i = t % (S + 1), c = q.row + i;
    if (i < q.rows) {
      const bool left = row[c].draft >= 0 && !(row[c].flags & GREEDY);
      const float run = running(mass + c, i), shift = (left ? run : 0.f) - top[c] - ln(above[c]);
      own[c][0] = row[c].flags | (left ? LEFT : 0) | (cut[c] + 1) << FLAG_BITS;
      own[c][1] = row[c].flags & GREEDY ? best[c] : __builtin_bit_cast(int, shift);
      own[c][2] = __builtin_bit_cast(int, -draft_top[c] - ln(draft_mass[c]));
      own[c][3] = (int)prefix((u64)q.seed, (u64)row[c].pos);
      above[c] = run;
    }
  }
  meet();
  for (int r0 = half; r0 < rows; r0 += HV * Q) {
    const int r_ = r0 + HV * (l / 4 % Q), lane = own[r_ < rows ? r_ : r0][l % 4];
    u64 m[Q];
    float x[Q], d[Q], left[Q];
    int far_[Q];
#pragma unroll
    for (int i = 0; i < Q; i++) {
      const int r = r0 + HV * i < rows ? r0 + HV * i : r0;
      x[i] = xs[r][col]; d[i] = ds[r][col]; far_[i] = far[r][col];
    }
#pragma unroll
    for (int i = 0; i < Q; i++) {
      const int flags = __builtin_amdgcn_readlane(lane, i * 4), first = __builtin_amdgcn_readlane(lane, i * 4 + 1);
      const float draft = d[i] + __builtin_bit_cast(float, __builtin_amdgcn_readlane(lane, i * 4 + 2));
      const int last = (flags >> FLAG_BITS) - 1;
      float y = last < 0 || far_[i] <= last ? x[i] + __builtin_bit_cast(float, first) : -INFINITY;
      const float over = residual(y, draft, left[i]);
      y = (flags & LEFT ? over : y) + gumbel((unsigned)__builtin_amdgcn_readlane(lane, i * 4 + 3), token + col);
      if (flags & GREEDY) y = token + col == (unsigned)first ? 0.f : -INFINITY;
      left[i] = flags & LEFT ? left[i] : 0.f;
      m[i] = word(ordered(y), 0, token + col);
    }
#pragma unroll
    for (int e = 16; e; e >>= 1)
#pragma unroll
      for (int i = 0; i < Q; i++) { m[i] = max64(m[i], from_lane(m[i], e)); left[i] += __shfl_xor(left[i], e, 32); }
    if (l == 0)
#pragma unroll
      for (int i = 0; i < Q; i++)
        if (r0 + HV * i < rows) { part[r0 + HV * i][wv % WH][0] = m[i]; part[r0 + HV * i][wv % WH][1] = amount(left[i]); }
  }
  meet();
  if (t < rows) {
    const unsigned tag = tag_of_use(row[t].use, 4);
    u64 m = part[t][0][0], s = part[t][0][1];
#pragma unroll
    for (int i = 1; i < WH; i++) { m = max64(m, part[t][i][0]); s += part[t][i][1]; }
    u64 *const o = finals + (size_t)t * 2 * G + place(g);
    store_dev(o, m | (tag << 18)); store_dev(o + G, pack_amount(s, tag));
  }
  SLOW_WAVE(5);
  meet();
  for (int lead = g; lead < rows; lead += G)
    join_row(finals + (size_t)lead * 2 * G, peer, LAST + lead * 2 * W, a.rank, tag_of_use(shared(row[lead].use), 4), lead_part, w);
  SLOW(5);
  if (g % (G / R) || g / (G / R) >= n) return;
  const int me = g / (G / R);
  int stands = 0;
  const u64 m = decide(peer[a.rank] + LAST, req[me], row, best, above, lead_part, stands, w);
  if (t) return;
  accepted[me][S + 1] = stands;
#else
  if (t < n * S) {
    const int r = t / S, i = t % S;
    const Req &q = req[r];
    int ok = 0;
    if (i + 1 < q.rows) {
      const int c = q.row + i;
      if (row[c].draft >= 0) {
        const float u = uniform((u64)q.seed, (u64)row[c].pos);
        if (a.rates) ok = u < a.rates[i];
        else if (row[c].flags & GREEDY) ok = best[c] == row[c].draft;
        else if (kept(at[c], top[c], row[c].width, cut[c])) {
          const float target = at[c] - top[c] - ln(above[c]), draft = draft_at[c] - draft_top[c] - ln(draft_mass[c]);
          ok = target > ln(u) + draft;
        }
      }
    }
    accepted[r][i] = ok;
  }
  meet();
  int stands = 0;
  if (t < n) while (stands < S && accepted[t][stands]) stands++;
  if (t < n) accepted[t][S + 1] = stands;
  meet();
  for (int r = half; r < n; r += HV) {
    const int c = shared(req[r].row) + shared(accepted[r][S + 1]), flags = shared(row[c].flags);
    const float x = xs[c][col], peak = shared(top[c]);
    const float all = ln(shared(above[c]));
    float y = kept(x, peak, shared(row[c].width), shared(cut[c])) ? x - peak - all : -INFINITY;
    if (flags & GREEDY) y = token + col == (unsigned)shared(best[c]) ? 0.f : -INFINITY;
    else {
      if (shared(row[c].draft) >= 0) {
        const float ratio = ex(ds[c][col] - shared(draft_top[c]) - ln(shared(draft_mass[c])) - y);
        y = ratio < 1.f ? y + log1m(ratio) : -INFINITY;
      }
      const u64 seed = (u64)shared(((unsigned *)&req[r].seed)[1]) << 32 | shared(((unsigned *)&req[r].seed)[0]);
      const u64 pos = (u64)shared(((unsigned *)&row[c].pos)[1]) << 32 | shared(((unsigned *)&row[c].pos)[0]);
      y += gumbel(prefix(seed, pos), token + col);
    }
    const u64 m = wave_max(word(ordered(y), 0, token + col));
    if (l == 0) part[r][wv % WH][0] = m;
  }
  meet();
  if (t < n) {
    u64 m = part[t][0][0];
#pragma unroll
    for (int i = 1; i < WH; i++) m = max64(m, part[t][i][0]);
    store_dev(finals + t * G + g, m | (tag_of_use(a.req_tag[t], 4) << 18));
  }
  SLOW_WAVE(5);
  if (g % 32 || g / 32 >= n) return;
  const int me = g / 32;
  const unsigned tag = tag_of_use(a.req_tag[me], 4);
  if (t < G) {
    const u64 m = wave_max(await_dev(finals + me * G + t, tag, w));
    if (l == 0) lead_part[wv][0] = m;
  }
  meet();
  if (t < W) {
    u64 m = lead_part[0][0];
#pragma unroll
    for (int i = 1; i < G / 32; i++) m = max64(m, lead_part[i][0]);
    store_sys(peer[t] + LAST + me * W + a.rank, m);
  }
  if (t) return;
  u64 from[W];
  await_all<W, true>(from, peer[a.rank] + LAST + me * W, 1, tag, w);
  const u64 m = max64(max64(from[0], from[1]), max64(from[2], from[3]));
#endif
  const Req &q = req[me];
  const int keep = accepted[me][S + 1], have = a.total[q.slot], was = a.computed[q.slot];
  const bool chunk = was + q.len < q.prefill;
  const int got = chunk ? 0 : keep + 1, lost = chunk ? 0 : q.rows - got;
  bool ends = false;
  for (int i = 0; i <= keep; i++) {
    const int id = i < keep ? row[q.row + i].draft : (int)id_of(m);
    a.out[me * a.out_stride + i] = id;
    if (chunk) continue;
    a.all_ids[(size_t)q.slot * a.all_stride + have + i] = id;
    __hip_atomic_fetch_add(a.bins + (size_t)q.slot * a.bins_stride + id, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    ends |= id == a.end_id;
    if (i == keep) a.last[q.slot] = id;
  }
  a.num_sampled[me] = got;
  a.num_rejected[me] = lost;
  a.computed[q.slot] = was + q.len - lost;
  a.total[q.slot] = have + got;
  if (a.closed) {
    if (ends || !(row[q.row].flags & OPEN)) a.closed[q.slot] = 1;
    a.scanned[q.slot] = have + got;
  }
  int made = 0;
  for (int i = 0; i < S; i++) made += a.drafts[(size_t)q.slot * S + i] != -1;
  a.drafted[me] = made;
  a.verified[me] = q.rows - 1 < made ? q.rows - 1 : made;
}
"""


def source(form: Form, block: bool = False) -> str:
    text = "#define BLOCK\n" * block + _DECLARATIONS
    for old, new in (
        ("L = ROWS, R = REQS,", f"L = {form.rows}, R = {form.reqs},"),
        ("G = 256,", f"G = {form.groups},"),
        ("NT = 512, NW = 16,", f"NT = {form.threads}, NW = {form.threads // 32},"),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text + (_MANY if form is MANY else _KERNEL)


_REQ = np.dtype(
    [
        *((n, "<i4") for n in ("slot", "row", "rows", "start", "len", "prompt")),
        *((n, "<i4") for n in ("prefill", "pad")),
        *((n, "<f4") for n in ("temp", "draft_temp", "top_p", "width")),
        ("seed", "<i8"),
    ]
)


class ShardVerify:
    """One rank's side, created collectively."""

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        excluded,
        end_id: int,
        form: Form,
        block: bool = False,
    ) -> None:
        self.rank, self.device = dist.get_rank(cpu_group), device
        self.end_id = end_id
        self.form, self.max_rows, self.max_reqs = form, form.rows, form.reqs
        self.block = block
        words = self.max_rows * _WORDS + (2 * self.max_rows if block else self.max_reqs)
        self.peers = map_peers(words * 4 * 4 * WORLD * 8, cpu_group, device)
        new = functools.partial(torch.zeros, dtype=torch.int64, device=device)
        self.slots, self.result = new(words * form.groups), new(self.max_rows * 4)
        bits = np.zeros(VOCAB_SHARD, dtype=np.uint8)
        start = self.rank * VOCAB_SHARD
        ids = np.asarray(list(excluded), dtype=np.int64) - start
        bits[ids[(ids >= 0) & (ids < VOCAB_SHARD)]] = 1
        packed = np.packbits(bits, bitorder="little").view(np.int32)
        self.excluded = torch.from_numpy(packed.copy()).to(device)
        self.uses = np.zeros(self.max_rows, dtype=np.int64)
        self.req_uses = np.zeros(self.max_reqs, dtype=np.int64)
        self.fn = function(source(form, block), form.name, device.index)
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def __call__(
        self,
        logits: torch.Tensor,
        cache: torch.Tensor,
        reqs: np.ndarray,
        state: dict[str, torch.Tensor | None],
        out: torch.Tensor,
        counts: tuple[torch.Tensor, ...],
        beside: bool = False,
    ) -> None:
        assert not torch.cuda.is_current_stream_capturing(), (
            "the check of drafted tokens cannot be recorded: launch it between the graphs"
        )
        n, rows = len(reqs), logits.shape[0]
        assert 0 < n <= self.max_reqs and 0 < rows <= self.max_rows
        assert rows == reqs["rows"].sum() and reqs["rows"].max() <= STEPS + 1
        assert logits.shape[1] == VOCAB_SHARD and logits.is_contiguous()
        assert cache.shape[1:] == (STEPS, VOCAB_SHARD) and cache.is_contiguous()
        assert logits.dtype == cache.dtype == torch.float32
        i32, i64 = torch.int32, torch.int64
        kinds = dict(
            ids=i32,
            pos=i64,
            scanned=i32,
            closed=torch.bool,
            total=i32,
            computed=i32,
            all_ids=i32,
            bins=i32,
            last=i64,
            drafts=i64,
            rates=torch.float32,
        )
        for name, dtype in kinds.items():
            x = state[name]
            assert x is None or x.dtype == dtype, f"{name} is {x.dtype}"
        assert not self.block or state["rates"] is None
        sampled, rejected, drafted, verified = counts
        assert sampled.dtype == rejected.dtype == i32
        assert out.dtype == drafted.dtype == verified.dtype == i64
        cut = bool(np.any((reqs["top_p"] < 1.0) & (reqs["temp"] != 0.0)))
        cut |= bool(np.any(self.uses[:rows] % 8192 == 0))

        def ptr(x):
            return 0 if x is None else x.data_ptr()

        tags = np.zeros(self.max_rows + self.max_reqs, dtype=np.uint16)
        tags[: self.max_rows] = self.uses % 0x3FFF
        tags[self.max_rows :] = self.req_uses % 0x3FFF
        self.uses[:rows] += 1
        self.req_uses[:n] += 1
        table = np.zeros(self.max_reqs, dtype=_REQ)
        table[:n] = reqs
        head = struct.pack(
            "<22Q8i",
            *(ptr(x) for x in (logits, cache, state["ids"], state["pos"], self.excluded)),
            *(ptr(state[k]) for k in ("scanned", "closed", "total", "computed")),
            *(ptr(state[k]) for k in ("all_ids", "bins", "last", "drafts", "rates")),
            *(ptr(x) for x in (out, *counts, self.peers, self.slots, self.result)),
            state["all_ids"].stride(0),
            state["bins"].stride(0),
            out.stride(0),
            self.end_id,
            self.rank,
            n,
            rows,
            int(cut),
        )
        args = head + tags.tobytes() + table.tobytes()
        launch(self.fn, args, self.form.groups, self.form.threads, self.device, beside)


def describe(**fields: np.ndarray) -> np.ndarray:
    """The host's description of a step's requests, in batch order."""
    reqs = np.zeros(len(fields["slot"]), dtype=_REQ)
    for name, x in fields.items():
        reqs[name] = x
    reqs["row"] = np.cumsum(reqs["rows"]) - reqs["rows"]
    p = np.where(reqs["temp"] == 0.0, 0.0, np.minimum(reqs["top_p"], 1 - 2.0**-24))
    reach = np.log(VOCAB_SHARD * WORLD / (1.0 - p.astype(np.float64)))
    reqs["width"] = 262144.0 / reach
    return reqs
