# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The check of `verify_gfx1250` for up to 64 requests; rows pass through group memory in batches."""

KERNEL = r"""
constexpr int BR = 32, DEPTH = 3;
constexpr int E = 2;
constexpr int OVER = 16;
enum Of { FLAGS, SCALE, DRAFT_SCALE, WIDTH, TOP, DRAFT_TOP, CUT, USE, FIELDS };
template <int Q>
struct Rows {
  int v[Q / 4];
  __device__ inline Rows(const int (*of)[FIELDS], int first, int end) {
    const int l = threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < Q / 4; j++) {
      const int r = first + HV * (j * 4 + l / FIELDS);
      v[j] = of[r < end ? r : first][l % FIELDS];
    }
  }
  __device__ inline int i(int r, Of f) const { return __builtin_amdgcn_readlane(v[r / 4], r % 4 * FIELDS + f); }
  __device__ inline float f(int r, Of f) const { return __builtin_bit_cast(float, i(r, f)); }
};
__device__ inline void wait_async(int n) {
  n = __builtin_amdgcn_readfirstlane(n);
#define AT_MOST(K) if (n >= K) { __builtin_amdgcn_s_wait_asynccnt(K); return; }
  AT_MOST(16) AT_MOST(8) AT_MOST(4)
  __builtin_amdgcn_s_wait_asynccnt(0);
}
extern "C" __global__ __launch_bounds__(NT) void verify_many(Args a) {
  __shared__ float xs[DEPTH * BR][C + 4], ds[DEPTH * BR][C + 4];
  __shared__ u64 hist[BR][N + 1];
  static_assert(DEPTH * BR >= R);
  constexpr int KEEP = DEPTH * BR * (C + 4) / L;
  float *const kept_x = &ds[0][0];
  __shared__ int kept_n[L], overflow;
  __shared__ u64 lead_part[NW][4];
  __shared__ union { u64 best[R > BR ? R : BR][WH][2]; float sums[E][N][G / H + 1]; } apart;
  auto &part = apart.best;
  auto &lead_sum = apart.sums;
  __shared__ float lead_bin[N], upto[B], carry[2];
  __shared__ unsigned reached[2];
  __shared__ struct { long long pos; int slot, draft, step, flags; unsigned use; float top_p; } row[L];
  __shared__ int of[L][FIELDS];
  __shared__ Req req[R];
  __shared__ int source[L];
  __shared__ float top[L], draft_top[L], at[L], draft_at[L], mass[L], draft_mass[L], above[L];
  __shared__ int best[L], cut[L];
  __shared__ int accepted[R][S + 2];
  __shared__ int of_drawn[R][FIELDS], draw[R][8];
  const int t = threadIdx.x, wv = __builtin_amdgcn_readfirstlane(t / 32), l = t % 32, g = blockIdx.x, n = a.reqs, rows = a.rows;
  const int half = wv / (C / 32), col = t % C;
  const unsigned token = a.rank * V + g * C;
  Patience w;
  auto slot_of = [&](int r, int g) { return a.slots + ((size_t)r * G + g) * P; };
  auto mail_of = [&](u64 *box, int phase, int r, int rank) { return box + (((size_t)phase * L + r) * W + rank) * H * P; };
  u64 *const finals = a.slots + (size_t)L * G * P;
  constexpr size_t LAST = (size_t)4 * L * W * H * P;
  u64 *peer[W];
#pragma unroll
  for (int r = 0; r < W; r++) peer[r] = a.peers[r];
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
      o.flags = flags | (open ? OPEN : 0);
      int *const w = of[q.row + i];
      w[FLAGS] = o.flags; w[USE] = (int)o.use; w[CUT] = -1;
      w[SCALE] = __builtin_bit_cast(int, q.temp == 0.f ? 1.f : 1.f / q.temp);
      w[DRAFT_SCALE] = __builtin_bit_cast(int, q.draft_temp == 0.f ? 1.f : 1.f / q.draft_temp);
      w[WIDTH] = __builtin_bit_cast(int, q.width);
    }
  }
  const unsigned banned = bans >> (col % 32) & 1;
  if (col < N)
    for (int r = half; r < BR; r += HV) hist[r][col] = 0;
  meet();
  const int batches = (rows + BR - 1) / BR;
  auto count = [&](int b) { return rows - b * BR < BR ? rows - b * BR : BR; };
  auto loads = [&](int b) { const int v = count(b) * (C / 4) - wv * 32; return v > 0 ? (v + NT - 1) / NT : 0; };
  auto fetch = [&](int b, bool both) {
    for (int k = t; k < count(b) * (C / 4); k += NT) {
      const int r = b * BR + k / (C / 4), at = b % DEPTH * BR + k / (C / 4), c = k % (C / 4);
      __builtin_amdgcn_global_load_async_to_lds_b128(
          (__attribute__((address_space(1))) i4 *)(a.logits + (size_t)r * (V / 4) + g * (C / 4) + c),
          (__attribute__((address_space(3))) i4 *)&xs[at][c * 4], 0, 0);
      if (!both) continue;
      const int from = source[r];
      __builtin_amdgcn_global_load_async_to_lds_b128(
          (__attribute__((address_space(1))) i4 *)((from < 0 ? a.logits + (size_t)r * (V / 4) : a.cache + (size_t)from * (V / 4)) + g * (C / 4) + c),
          (__attribute__((address_space(3))) i4 *)&ds[at][c * 4], 0, 0);
    }
  };
  auto each_batch = [&](bool both, auto work) {
    for (int b = 0; b < batches && b < DEPTH; b++) fetch(b, both);
    for (int b = 0; b < batches; b++) {
      int later = 0;
      for (int k = b + 1; k < batches && k < b + DEPTH; k++) later += loads(k) * (both ? 2 : 1);
      wait_async(later);
      meet();
      work(b * BR, b % DEPTH * BR, count(b));
      meet();
      if (b + DEPTH < batches) fetch(b + DEPTH, both);
    }
  };
  const unsigned hide = (banned ? 1u << OPEN | 1u << (OPEN | FIRST) : 0) | (token + col == (unsigned)a.end_id ? 1u << (OPEN | FIRST) : 0);
  auto masked = [&](float x, int flags, float scale) {
    return hide >> (flags & (OPEN | FIRST)) & 1 ? -INFINITY : x * scale;
  };
  SLOW_WAVE(0);
  constexpr int Q = 4;
  each_batch(true, [&](int base, int at0, int cnt) {
    for (int r0 = half; r0 < cnt; r0 += HV * Q) {
      int flags[Q];
      float scale[Q], draft_scale[Q], x[Q], d[Q];
#pragma unroll
      for (int i = 0; i < Q; i++) {
        const int r = r0 + HV * i < cnt ? r0 + HV * i : r0;
        x[i] = xs[at0 + r][col]; d[i] = ds[at0 + r][col];
      }
      const Rows<Q> k(of + base, r0, cnt);
#pragma unroll
      for (int i = 0; i < Q; i++) { flags[i] = k.i(i, FLAGS); scale[i] = k.f(i, SCALE); draft_scale[i] = k.f(i, DRAFT_SCALE); }
      int m[2 * Q], own[Q];
      u64 most = 0;
#pragma unroll
      for (int i = 0; i < Q; i++) {
        x[i] = masked(x[i], flags[i], scale[i]);
        d[i] = flags[i] & DRAFTED ? d[i] * draft_scale[i] : -INFINITY;
        m[2 * i] = own[i] = ordered(x[i]);
        m[2 * i + 1] = ordered(d[i]);
      }
#pragma unroll
      for (int e = 16; e; e >>= 1)
#pragma unroll
        for (int i = 0; i < 2 * Q; i++) { const int o = __shfl_xor(m[i], e, 32); m[i] = o > m[i] ? o : m[i]; }
#pragma unroll
      for (int i = 0; i < Q; i++) {
        const int r = r0 + HV * i;
        const unsigned first = __ffs((unsigned)__ballot(own[i] == m[2 * i])) - 1;
        most = l == 2 * i ? word(m[2 * i], 0, token + wv % WH * 32 + first) : l == 2 * i + 1 ? (u64)((unsigned)m[2 * i + 1] ^ 0x80000000u) << 32 : most;
        if (r >= cnt) continue;
        xs[at0 + r][col] = x[i]; ds[at0 + r][col] = d[i];
      }
      if (l < 2 * Q && r0 + HV * (l / 2) < cnt) part[r0 + HV * (l / 2)][wv % WH][l % 2] = most;
    }
    meet();
    if (t < cnt) {
      const int r = base + t;
      const unsigned tag = tag_of_use(row[r].use, 0) << 18;
      u64 m = part[t][0][0], f = part[t][0][1];
#pragma unroll
      for (int i = 1; i < WH; i++) { m = max64(m, part[t][i][0]); f = max64(f, part[t][i][1]); }
      const int d = row[r].draft - (int)token;
      const bool here = d >= 0 && d < C && row[r].draft >= 0;
      const float x = here ? xs[at0 + t][d] : -INFINITY, y = here ? ds[at0 + t][d] : -INFINITY;
      u64 *s = slot_of(r, g);
      store_dev(s, m | tag); store_dev(s + 1, f | tag);
      store_dev(s + 2, key(x, 0) | tag); store_dev(s + 3, key(y, 0) | tag);
    }
  });
  for (int lead = g; lead < rows; lead += G) {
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
    meet();
  }
  SLOW(0);
  for (int k = t; k < rows * 4; k += NT) {
    const int r = k / 4, f = k % 4;
    const unsigned tag = tag_of_use(row[r].use, 0);
    u64 from[W];
    await_all<W, true>(from, mail_of(peer[a.rank], 0, r, 0) + f, H * P, tag, w);
    const u64 m = max64(max64(from[0], from[1]), max64(from[2], from[3]));
    if (f == 0) { top[r] = value_of(m); best[r] = id_of(m); of[r][TOP] = __builtin_bit_cast(int, top[r]); }
    else (f == 1 ? draft_top : f == 2 ? at : draft_at)[r] = value_of(m);
    if (f == 1) of[r][DRAFT_TOP] = __builtin_bit_cast(int, value_of(m));
  }
  meet();
  auto distance = [](float x, float top, float width) {
    const float d = (top - x) * width;
    return d < 262143.f ? (int)d : 262144;
  };
  const int phases = a.cut ? 3 : 1;
  constexpr int QC = 4;
  bool fits = false;
  for (int ph = 1; ph <= phases; ph++) {
    const int shift = 18 - 6 * ph;
    const int words = ph == 1 ? N : B;
    if (ph == 2) {
      for (int r = t; r < rows; r += NT) kept_n[r] = 0;
      if (t == 0) overflow = 0;
      meet();
    }
    auto send = [&](int base, int cnt) {
      constexpr int J = BR * P / NT;
      static_assert(J * NT == BR * P && J <= 32);
      const int mine = (t - l + l % J * NT) / P;
      const unsigned uses = mine < cnt ? of[base + mine][USE] : 0;
      u64 sum[J];
#pragma unroll
      for (int j = 0; j < J; j++) {
        const int r = (t + j * NT) / P, b = (t + j * NT) % P;
        sum[j] = b < words ? hist[r][b] : 0;
      }
#pragma unroll
      for (int j = 0; j < J; j++) {
        const int r = (t + j * NT) / P, b = (t + j * NT) % P;
        const unsigned tag = tag_of_use(__builtin_amdgcn_readlane(uses, j), ph);
        if (r < cnt && b < words) {
          store_dev(slot_of(base + r, g) + b, number((float)sum[j] * 9.094947017729282e-13f, tag));
          hist[r][b] = 0;
        }
      }
    };
    auto own = [&](int base, int at0, int cnt) {
      if (ph == 1) {
        for (int r0 = half; r0 < cnt; r0 += HV * Q) {
          float peak[Q], draft_peak[Q], width[Q], scale[Q], draft_scale[Q], e[Q], tail[Q], drafts[Q];
          int d[Q], flags[Q];
#pragma unroll
          for (int i = 0; i < Q; i++) {
            const int r = r0 + HV * i < cnt ? r0 + HV * i : r0;
            e[i] = xs[at0 + r][col]; drafts[i] = ds[at0 + r][col];
          }
          const Rows<Q> k(of + base, r0, cnt);
#pragma unroll
          for (int i = 0; i < Q; i++) {
            peak[i] = k.f(i, TOP); width[i] = k.f(i, WIDTH); flags[i] = k.i(i, FLAGS);
            draft_peak[i] = flags[i] & DRAFTED ? k.f(i, DRAFT_TOP) : 0.f;
            scale[i] = k.f(i, SCALE); draft_scale[i] = k.f(i, DRAFT_SCALE);
          }
#pragma unroll
          for (int i = 0; i < Q; i++) {
            e[i] = masked(e[i], flags[i], scale[i]);
            drafts[i] = flags[i] & DRAFTED ? drafts[i] * draft_scale[i] : -INFINITY;
            d[i] = distance(e[i], peak[i], width[i]);
            e[i] = ex(e[i] - peak[i]) * 1099511627776.f;
            tail[i] = d[i] < 262144 ? 0.f : e[i];
            drafts[i] = ex(drafts[i] - draft_peak[i]) * 1099511627776.f;
          }
#pragma unroll
          for (int k = 16; k; k >>= 1)
#pragma unroll
            for (int i = 0; i < Q; i++) { tail[i] += __shfl_xor(tail[i], k, 32); drafts[i] += __shfl_xor(drafts[i], k, 32); }
          u64 mass[Q], sum = 0;
          int bin[Q];
#pragma unroll
          for (int i = 0; i < Q; i++) {
            const bool near = d[i] < 262144;
            mass[i] = (u64)(near ? e[i] : 0.f); bin[i] = near ? d[i] >> shift : col & 63;
          }
          float one = 0;
#pragma unroll
          for (int i = 0; i < Q; i++) one = l == 2 * i ? tail[i] : l == 2 * i + 1 ? drafts[i] : one;
          sum = (u64)one;
#pragma unroll
          for (int i = 0; i < Q; i++)
            if (r0 + HV * i < cnt) __atomic_fetch_add(&hist[r0 + HV * i][bin[i]], mass[i], __ATOMIC_RELAXED);
          if (l < 2 * Q && r0 + HV * (l / 2) < cnt) __atomic_fetch_add(&hist[r0 + HV * (l / 2)][B + l % 2], sum, __ATOMIC_RELAXED);
        }
      } else {
        for (int r0 = half; r0 < cnt; r0 += HV * QC) {
          float x[QC], peak[QC];
          int d[QC], want[QC];
#pragma unroll
          for (int i = 0; i < QC; i++) {
            const int r = r0 + HV * i < cnt ? r0 + HV * i : r0;
            x[i] = xs[at0 + r][col];
          }
          const Rows<QC> k(of + base, r0, cnt);
#pragma unroll
          for (int i = 0; i < QC; i++) {
            x[i] = masked(x[i], k.i(i, FLAGS), k.f(i, SCALE));
            peak[i] = k.f(i, TOP); want[i] = k.i(i, CUT);
            d[i] = distance(x[i], peak[i], k.f(i, WIDTH));
          }
          unsigned hits[QC];
          int adds = 0;
#pragma unroll
          for (int i = 0; i < QC; i++) {
            hits[i] = __ballot(r0 + HV * i < cnt && d[i] >> (shift + 6) == want[i]);
            adds = l == i ? __builtin_popcount(hits[i]) : adds;
          }
          int place = 0;
          if (ph == 2 && l < QC && adds) place = __atomic_fetch_add(&kept_n[base + r0 + HV * l], adds, __ATOMIC_RELAXED);
#pragma unroll
          for (int i = 0; i < QC; i++)
            if (hits[i] >> l & 1) {
              const int r = r0 + HV * i;
              __atomic_fetch_add(&hist[r][(d[i] >> shift) & 63], (u64)(ex(x[i] - peak[i]) * 1099511627776.f), __ATOMIC_RELAXED);
              if (ph == 2) {
                const int k = __builtin_amdgcn_readlane(place, i) + __builtin_amdgcn_mbcnt_lo(hits[i], 0);
                if (k < KEEP) kept_x[(base + r) * KEEP + k] = x[i];
              }
            }
        }
      }
      meet();
      send(base, cnt);
    };
    if (ph < 3 || !fits) each_batch(ph == 1, own);
    else
      for (int r0 = 0; r0 < rows; r0 += BR) {
        const int cnt = rows - r0 < BR ? rows - r0 : BR;
        for (int k = t; k < cnt * KEEP; k += NT) {
          const int r = k / KEEP, c = r0 + r, i = k % KEEP;
          if (i >= kept_n[c]) continue;
          const float x = kept_x[c * KEEP + i];
          const int d = distance(x, top[c], __builtin_bit_cast(float, of[c][WIDTH]));
          if (d >> 6 == cut[c]) __atomic_fetch_add(&hist[r][d & 63], (u64)(ex(x - top[c]) * 1099511627776.f), __ATOMIC_RELAXED);
        }
        meet();
        send(r0, cnt);
        meet();
      }
    if (ph == 2) {
      bool all = true;
      for (int r = t; r < rows; r += NT) all &= kept_n[r] <= KEEP;
      if (!all) __atomic_store_n(&overflow, 1, __ATOMIC_RELAXED);
      meet();
      fits = !shared(overflow);
    }
    SLOW_WAVE(ph);
    for (int first = g; first < rows * H; first += G * E) {
      constexpr int F = G / H / NW, T = 3;
      const int thirds = ph == 1 && l < N - B ? T : 2;
      const u64 *from[E];
      unsigned tags[E];
      bool on[E];
#pragma unroll
      for (int e = 0; e < E; e++) {
        on[e] = first + e * G < rows * H;
        const int task = on[e] ? first + e * G : first;
        tags[e] = tag_of_use(shared(row[task / H].use), ph);
        from[e] = slot_of(task / H, task % H * (G / H) + wv);
      }
      u64 got[E][T * F];
      for (;;) {
        bool all = true;
#pragma unroll
        for (int e = 0; e < E; e++)
#pragma unroll
          for (int i = 0; i < T * F; i++)
            got[e][i] = on[e] && i % T < thirds ? load_dev(from[e] + (i / T * NW * P + i % T * 32 + l)) : (u64)tags[e] << 18;
#pragma unroll
        for (int e = 0; e < E; e++)
#pragma unroll
          for (int i = 0; i < T * F; i++) all &= tag_of(got[e][i]) == tags[e];
        if (all) break;
        w.wait();
      }
#pragma unroll
      for (int e = 0; e < E; e++)
#pragma unroll
        for (int k = 0; k < T; k++)
#pragma unroll
          for (int i = 0; i < F; i++)
            if (k < thirds) lead_sum[e][k * 32 + l][i * NW + wv] = number_of(got[e][i * T + k]);
      meet();
      SLOW_WAVE(ph);
      if (t < P * W && t % P < words) {
        const int b = t % P;
#pragma unroll
        for (int e = 0; e < E; e++) {
          if (!on[e]) continue;
          const int task = first + e * G;
          float v = 0;
          constexpr int WAVES = 16;
#pragma unroll
          for (int i = 0; i < WAVES; i++) {
            float x = 0;
#pragma unroll
            for (int j = 0; j < G / H / WAVES; j++) x += lead_sum[e][b][j * WAVES + i];
            v += x;
          }
          store_sys(mail_of(peer[t / P], ph, task / H, a.rank) + task % H * P + b, number(v, tags[e]));
        }
      }
      meet();
    }
    SLOW(ph);
    for (int lead = g; lead < rows; lead += G) {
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
      meet();
    }
    if (t < rows) {
      const unsigned tag = tag_of_use(row[t].use, ph);
      const u64 *q = a.result + t * 4;
      if (ph == 1) {
        u64 m[4];
        await_all(m, q, 1, tag, w);
        cut[t] = of[t][CUT] = (int)(m[0] >> 32); above[t] = number_of(m[1]); mass[t] = number_of(m[2]); draft_mass[t] = number_of(m[3]);
      } else {
        u64 m[2];
        await_all(m, q, 1, tag, w);
        cut[t] = of[t][CUT] = (int)(m[0] >> 32); above[t] = number_of(m[1]);
      }
    }
    meet();
  }
  auto kept = [&](float x, float top, float width, int cut) { return cut < 0 || distance(x, top, width) <= cut; };
  SLOW_WAVE(4);
#ifdef BLOCK
  constexpr Of BEFORE = CUT, DRAFT_SHIFT = DRAFT_TOP, HASH = USE;
  if (t < rows) {
    const bool counts = row[t].draft >= 0 && !(row[t].flags & GREEDY);
    const float target = at[t] - top[t] - ln(above[t]), draft = draft_at[t] - draft_top[t] - ln(draft_mass[t]);
    mass[t] = !counts ? 0.f : kept(at[t], top[t], __builtin_bit_cast(float, of[t][WIDTH]), cut[t]) ? target - draft : -INFINITY;
  }
  meet();
  if (t < n * (S + 1)) {
    const Req &q = req[t / (S + 1)];
    const int i = t % (S + 1), c = q.row + i;
    if (i < q.rows) {
      const bool left = row[c].draft >= 0 && !(row[c].flags & GREEDY);
      const float run = running(mass + c, i), shift = (left ? run : 0.f) - top[c] - ln(above[c]);
      int *const o = of[c];
      o[FLAGS] = row[c].flags | (left ? LEFT : 0) | (cut[c] + 1) << FLAG_BITS;
      o[BEFORE] = row[c].flags & GREEDY ? best[c] : __builtin_bit_cast(int, shift);
      o[DRAFT_SHIFT] = __builtin_bit_cast(int, -draft_top[c] - ln(draft_mass[c]));
      o[HASH] = (int)prefix((u64)q.seed, (u64)row[c].pos);
      above[c] = run;
    }
  }
  meet();
  each_batch(true, [&](int base, int at0, int cnt) {
    for (int r0 = half; r0 < cnt; r0 += HV * Q) {
      u64 m[Q];
      float x[Q], d[Q], left[Q];
#pragma unroll
      for (int i = 0; i < Q; i++) {
        const int r = r0 + HV * i < cnt ? r0 + HV * i : r0;
        x[i] = xs[at0 + r][col]; d[i] = ds[at0 + r][col];
      }
      const Rows<Q> k(of + base, r0, cnt);
#pragma unroll
      for (int i = 0; i < Q; i++) {
        const int flags = k.i(i, FLAGS), last = (flags >> FLAG_BITS) - 1;
        x[i] = masked(x[i], flags, k.f(i, SCALE));
        float y = kept(x[i], k.f(i, TOP), k.f(i, WIDTH), last) ? x[i] + k.f(i, BEFORE) : -INFINITY;
        const float over = residual(y, d[i] * k.f(i, DRAFT_SCALE) + k.f(i, DRAFT_SHIFT), left[i]);
        y = (flags & LEFT ? over : y) + gumbel((unsigned)k.i(i, HASH), token + col);
        if (flags & GREEDY) y = token + col == (unsigned)k.i(i, BEFORE) ? 0.f : -INFINITY;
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
          if (r0 + HV * i < cnt) { part[r0 + HV * i][wv % WH][0] = m[i]; part[r0 + HV * i][wv % WH][1] = amount(left[i]); }
    }
    meet();
    if (t < cnt) {
      const int r = base + t;
      const unsigned tag = tag_of_use(row[r].use, 4);
      u64 m = part[t][0][0], s = part[t][0][1];
#pragma unroll
      for (int i = 1; i < WH; i++) { m = max64(m, part[t][i][0]); s += part[t][i][1]; }
      u64 *const o = finals + (size_t)r * 2 * G + place(g);
      store_dev(o, m | (tag << 18)); store_dev(o + G, pack_amount(s, tag));
    }
  });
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
        else if (kept(at[c], top[c], __builtin_bit_cast(float, of[c][WIDTH]), cut[c])) {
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
  if (t < n) {
    const int c = req[t].row + stands;
    accepted[t][S + 1] = stands; accepted[t][S] = c;
#pragma unroll
    for (int f = 0; f < FIELDS; f++) of_drawn[t][f] = of[c][f];
    int *const w = draw[t];
    w[0] = c; w[1] = (int)prefix((u64)req[t].seed, (u64)row[c].pos); w[2] = best[c];
    w[3] = __builtin_bit_cast(int, above[c]); w[4] = __builtin_bit_cast(int, draft_mass[c]); w[5] = row[c].draft;
  }
  meet();
  for (int k = t; k < n * (C / 4); k += NT) {
    const int r = k / (C / 4), c = k % (C / 4), at = accepted[r][S], from = source[at];
    __builtin_amdgcn_global_load_async_to_lds_b128(
        (__attribute__((address_space(1))) i4 *)(a.logits + (size_t)at * (V / 4) + g * (C / 4) + c),
        (__attribute__((address_space(3))) i4 *)&xs[r][c * 4], 0, 0);
    if (from >= 0)
      __builtin_amdgcn_global_load_async_to_lds_b128(
          (__attribute__((address_space(1))) i4 *)(a.cache + (size_t)from * (V / 4) + g * (C / 4) + c),
          (__attribute__((address_space(3))) i4 *)&ds[r][c * 4], 0, 0);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  meet();
  for (int r0 = half; r0 < n; r0 += HV * Q) {
    u64 m[Q];
    int flags[Q], drawn[Q], last[Q];
    unsigned hash[Q];
    float x[Q], d[Q], peak[Q], draft_peak[Q], all[Q], draft_all[Q], width[Q];
    const int at_ = r0 + HV * (l / 8), r_ = at_ < n ? at_ : r0;
    const int lane = draw[r_][l % 8];
    const Rows<Q> k(of_drawn, r0, n);
    auto word_of = [&](int i, int f) { return __builtin_amdgcn_readlane(lane, i * 8 + f); };
#pragma unroll
    for (int i = 0; i < Q; i++) {
      const int r = r0 + HV * i < n ? r0 + HV * i : r0;
      hash[i] = word_of(i, 1); drawn[i] = word_of(i, 2); all[i] = __builtin_bit_cast(float, word_of(i, 3)); draft_all[i] = __builtin_bit_cast(float, word_of(i, 4));
      flags[i] = k.i(i, FLAGS) | (word_of(i, 5) >= 0 ? OVER : 0);
      last[i] = k.i(i, CUT); peak[i] = k.f(i, TOP); draft_peak[i] = k.f(i, DRAFT_TOP); width[i] = k.f(i, WIDTH);
      x[i] = masked(xs[r][col], flags[i], k.f(i, SCALE)); d[i] = ds[r][col] * k.f(i, DRAFT_SCALE);
    }
#pragma unroll
    for (int i = 0; i < Q; i++) {
      float y = kept(x[i], peak[i], width[i], last[i]) ? x[i] - peak[i] - ln(all[i]) : -INFINITY;
      const float ratio = ex(d[i] - draft_peak[i] - ln(draft_all[i]) - y);
      const float over = ratio < 1.f ? y + log1m(ratio) : -INFINITY;
      y = (flags[i] & OVER ? over : y) + gumbel(hash[i], token + col);
      if (flags[i] & GREEDY) y = token + col == (unsigned)drawn[i] ? 0.f : -INFINITY;
      m[i] = word(ordered(y), 0, token + col);
    }
#pragma unroll
    for (int e = 16; e; e >>= 1)
#pragma unroll
      for (int i = 0; i < Q; i++)
        m[i] = max64(m[i], (u64)__shfl_xor((unsigned)(m[i] >> 32), e, 32) << 32 | __shfl_xor((unsigned)m[i], e, 32));
    if (l == 0)
#pragma unroll
      for (int i = 0; i < Q; i++)
        if (r0 + HV * i < n) part[r0 + HV * i][wv % WH][0] = m[i];
  }
  meet();
  if (t < n) {
    u64 m = part[t][0][0];
#pragma unroll
    for (int i = 1; i < WH; i++) m = max64(m, part[t][i][0]);
    store_dev(finals + t * G + g, m | (tag_of_use(a.req_tag[t], 4) << 18));
  }
  SLOW_WAVE(5);
  if (g % (G / R) || g / (G / R) >= n) return;
  const int me = g / (G / R);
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
