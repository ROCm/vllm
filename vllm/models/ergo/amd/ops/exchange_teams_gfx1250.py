# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill exchange behind the experts in which every workgroup both sums rows and sends them.
Shares the buffers of `exchange_gfx1250`."""

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH, LONG_FETCH

WORKERS = 255

SOURCE = LONG_FETCH + CODE_FETCH + r"""
#ifndef DELAY
#define DELAY(k)
#endif
constexpr int PW = 4, PC = H / 8 / (PW * 32);
constexpr int TEAMS = 3, PER = 2, SLOTS = PER * TEAMS;
constexpr int JOBS = 128;
struct Job { int row, slot; float w; };
struct Box { unsigned full[SLOTS], next, over; int job[SLOTS]; };
struct Team {
  unsigned *count; float (*sums)[PW]; unsigned met; int l, part, k;
  __device__ inline void meet() {
    asm volatile("s_wait_dscnt 0x0" : : : "memory"); met += PW;
    if (l == 0) __hip_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    for (;;) { unsigned v = 0; if (l == 0) v = __hip_atomic_load(count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); if (__builtin_amdgcn_readfirstlane(v) >= met) break; }
    asm volatile("" : : : "memory"); }
  __device__ inline float sum(float z) { const int i = k++ & 3; z = wave_sum(z); if (!l) sums[i][part] = z; meet(); return wave_sum(l < PW ? sums[i][l] : 0.f); }
  __device__ inline int same(int v) { const int i = k++ & 3; if (l == 0 && part == 0) sums[i][0] = __builtin_bit_cast(float, v); meet(); float f = 0; if (l == 0) f = sums[i][0]; return __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, f)); }
};
__device__ inline void sender(const Px &q, int d, v4 *slots, Box &box, unsigned call) {
  const int l = threadIdx.x & 31, me = q.me, o = (me + 1 + d) & 3; const u64 want = word_of(q, call); const int set = PARITY(call);
  v4 *const area = landing(q, o, 0, me, 0) + l, *const next = q.full[o] + ((size_t)me * q.n) * (H / 8) + l; u64 *const words = q.word[o] + set + SENT + me * MAXN; unsigned *const tags = TAG(o, me * q.n);
  const auto look = [&](const unsigned *p) { unsigned v = 0; if (l == 0) v = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); return (unsigned)__builtin_amdgcn_readfirstlane(v); };
  const auto done = [&](int i, int job) {
    if (l == 0) { if (job >= 0) tell(words + job / 3, want); else mark(tags - 1 - job, call); __hip_atomic_fetch_and(&box.full[i], ~(1u << d), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); } };
  int before = -1, before_job = 0, from = 0;
  for (bool end = false;;) {
    int found = -1;
    for (int k = 0; k < SLOTS && found < 0; k++) { const int i = from + k < SLOTS ? from + k : from + k - SLOTS; if (i != before && look(&box.full[i]) >> d & 1) found = i; }
    if (found < 0) {
      if (before >= 0) { asm volatile("s_wait_asynccnt 0x0" : : : "memory"); done(before, before_job); before = -1; continue; }
      if (end) break;
      end = look(&box.over) == TEAMS; continue;
    }
    end = false; from = found + 1 < SLOTS ? found + 1 : 0;
    int job = 0; if (l == 0) job = box.job[found]; job = __builtin_amdgcn_readfirstlane(job);
    DELAY(2); v4 *mine = slots + found * 1024 + l, *to = job >= 0 ? area + (size_t)(job / 3) * (H / 8) : next + (size_t)(-1 - job) * (H / 8); lds_to_stores(mine);
#pragma unroll
    for (int k = 0; k < 32; k++) { push(to + k * 32, mine + k * 32); if (k == 15) DELAY(3); }
    if (before >= 0) { landed_upto<32>(); DELAY(4); done(before, before_job); }
    before = found; before_job = job;
  }
  landed(); if (l == 0) tell(q.word[o] + set + DONE + me * MAXG + (int)blockIdx.x, want);
}
__device__ inline void teams(const Px &q, v4 *room, unsigned *count, float (*sums)[4][PW], Job (*table)[8], Box &box) {
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), r = wv / PW, part = wv % PW, me = q.me, b = blockIdx.x, U = q.workers;
  const int last = q.tokens - me * q.n, rows = last < q.n ? last : q.n; const unsigned call = (unsigned)q.number; const u64 want = word_of(q, call); const int set = PARITY(call); const u64 *words = q.word[me] + set;
  const int NP = b < 3 * q.n ? (3 * q.n - b + U - 1) / U : 0, NR = b < rows ? (rows - b + U - 1) / U : 0;
  f4 *wpb = (f4 *)room, *wrc = wpb + 2048, *wnw = wrc + 2048, *wss = wnw + 2048; v4 *slots = room + 8192;
  const auto owner_of = [&](int p) { return (me + 1 + p % 3) & 3; };
  if (l == 0 && part == 0) count[r * 32] = 0;
  if (t < SLOTS) box.full[t] = 0;
  if (t == 0) box.next = box.over = 0;
  for (int c = t; c < 2048; c += NT) { wpb[c] = q.pw[c] * q.bc[c]; wrc[c] = q.rc[c]; wnw[c] = q.nw[c]; wss[c] = q.ss[c]; }
  for (int j = t / 8; j < NP + NR; j += NT / 8) {
    const int p = b + j * U, g = j < NP ? p / 3 : b + (j - NP) * U, o = j < NP ? owner_of(p) : me; const size_t tok = (size_t)o * q.n + g; const bool on = tok < (size_t)q.tokens; const size_t at = (on ? tok : 0) * 8 + l % 8;
    const int e = q.ids[at], row = q.row[at]; const float w = q.weight[at]; const int s = q.slot[e];
    table[j][l % 8] = Job{row, on ? s : -1, w};
  }
  group_barrier();
  if (r >= TEAMS) { if (wv < TEAMS * PW + 3) sender(q, wv - TEAMS * PW, room + 8192, box, call); return; }
  DELAY(7); Team team{&count[r * 32], sums[r], 0, l, part, 0};
  unsigned pl = part * 32 + l;
#define HIDE asm volatile("" : "+v"(pl) : : "memory")
  const auto routed = [&](int j, unsigned (&y)[4 * PC]) __attribute__((always_inline)) {
    Job e{}; e.slot = -1; if (l < 8) e = table[j][l];
    const unsigned have = (unsigned)__builtin_amdgcn_ballot_w32(e.slot >= 0); if (!have) return false;
    float acc[8 * PC] = {}; v4 next[PC];
    const auto ask = [&](int i) __attribute__((always_inline)) { HIDE; const size_t rr = (size_t)(unsigned)__builtin_amdgcn_readlane(e.row, i) * (H / 8); const v4 *xs = q.rows + rr + pl;
#pragma unroll
      for (int k = 0; k < PC; k++) next[k] = xs[k * PW * 32]; };
    ask(__builtin_ctz(have));
    for (unsigned m = have; m; m &= m - 1) {
      const int i = __builtin_ctz(m); const size_t rr = (size_t)(unsigned)__builtin_amdgcn_readlane(e.row, i) * (H / 8), sc = (size_t)(unsigned)__builtin_amdgcn_readlane(e.slot, i) * (H / 4); const float wt = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, e.w), i));
      HIDE; v4 x[PC]; f4 c[2 * PC]; const v4 *xs = q.rows + rr + pl; const f4 *cs = q.scale + sc + pl * 2;
#pragma unroll
      for (int k = 0; k < PC; k++) { x[k] = next[k]; asm volatile("" : "+v"(x[k])); }
#pragma unroll
      for (int k = 0; k < PC; k++) { c[2 * k] = cs[k * PW * 64]; c[2 * k + 1] = cs[k * PW * 64 + 1]; }
      if (m & (m - 1)) ask(__builtin_ctz(m & (m - 1)));
      float z = 0;
#pragma unroll
      for (int k = 0; k < PC; k++) { const unsigned v[4] = {x[k].x, x[k].y, x[k].z, x[k].w};
#pragma unroll
        for (int h = 0; h < 4; h++) { const float a = lo(v[h]), d = hi(v[h]); z += a * a; z += d * d; } }
      const float rn = __builtin_amdgcn_rsqf(team.sum(z) / H + q.eps);
#pragma unroll
      for (int k = 0; k < PC; k++) { asm volatile("" : "+v"(x[k])); const unsigned v[4] = {x[k].x, x[k].y, x[k].z, x[k].w};
#pragma unroll
        for (int h = 0; h < 4; h++) { const int a = 8 * k + 2 * h; acc[a] += bf(lo(v[h]) * rn * c[a >> 2][a & 3]) * wt; acc[a + 1] += bf(hi(v[h]) * rn * c[a >> 2][(a & 3) + 1]) * wt; asm volatile("" : "+v"(acc[a]), "+v"(acc[a + 1])); } }
    }
#pragma unroll
    for (int k = 0; k < 4 * PC; k++) y[k] = pack(acc[2 * k], acc[2 * k + 1]);
    return true; };
  int turn = 0;
  const auto slot_free = [&]() { const int i = r * PER + turn; for (;;) { unsigned v = 0; if (l == 0) v = __hip_atomic_load(&box.full[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); if (!__builtin_amdgcn_readfirstlane(v)) break; } asm volatile("" : : : "memory"); DELAY(0); return i; };
  const auto slot_full = [&](int i, int job) { team.meet(); DELAY(1); if (l == 0 && part == 0) { box.job[i] = job; asm volatile("s_wait_dscnt 0x0" : : : "memory"); __hip_atomic_store(&box.full[i], job >= 0 ? 1u << job % 3 : 7u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); } turn = turn + 1 < PER ? turn + 1 : 0; };
  for (;;) {
    int j = 0; if (l == 0 && part == 0) j = (int)__hip_atomic_fetch_add(&box.next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); j = team.same(j);
    if (j >= NP + NR) break;
    if (j < NP) {
      const int p = b + j * U, g = p / 3, o = owner_of(p); if ((size_t)o * q.n + g >= (size_t)q.tokens) continue;
      unsigned y[4 * PC];
      if (!routed(j, y)) { if (part == 0 && l == 0) tell(q.word[o] + set + SENT + me * MAXN + g, want | EMPTY); continue; }
      const int i = slot_free();
      HIDE; v4 *mine = slots + i * 1024 + pl;
#pragma unroll
      for (int k = 0; k < PC; k++) { if (k == PC / 2) DELAY(8); mine[k * PW * 32] = v4{y[4 * k], y[4 * k + 1], y[4 * k + 2], y[4 * k + 3]}; }
      slot_full(i, p); continue;
    }
    j -= NP;
    const int g = b + j * U; unsigned own[4 * PC] = {}, b0[4 * PC], a1[4 * PC]; const bool any = routed(NP + j, own);
    int none = 0; if (part == 0) { if (l < W && l != me) none = poll(q, words + SENT + l * MAXN + g, want); none = (int)__builtin_amdgcn_ballot_w32(none != 0); }
    const unsigned nm = (unsigned)team.same(none) | (any ? 0u : 1u << me);
    float z = 0;
    const auto add = [&](int input, unsigned (&a)[4 * PC], float &sq) __attribute__((always_inline)) {
      const v4 *at[W]; unsigned keep[W];
#pragma unroll
      for (int s = 0; s < W; s++) { at[s] = (input && s == me ? q.s + ((size_t)me * q.n + g) * (H / 8) : q.box[me] + ((size_t)(input * (W - 1) + ((s - me - 1 + W) & 3) % (W - 1)) * MAXN + g) * (H / 8)) + pl; keep[s] = input || !(nm >> s & 1) ? ~0u : 0u; }
      HIDE; v4 in[W][PC];
#pragma unroll
      for (int s = 0; s < W; s++)
#pragma unroll
        for (int i = 0; i < PC; i++) in[s][i] = !input && s == me ? v4{} : at[s][i * PW * 32];
#pragma unroll
      for (int i = 0; i < PC; i++) {
          float f[8] = {};
#pragma unroll
          for (int s = 0; s < W; s++) { const bool mine = !input && s == me; const unsigned w[4] = {(mine ? own[4 * i] : in[s][i].x) & keep[s], (mine ? own[4 * i + 1] : in[s][i].y) & keep[s], (mine ? own[4 * i + 2] : in[s][i].z) & keep[s], (mine ? own[4 * i + 3] : in[s][i].w) & keep[s]};
#pragma unroll
            for (int k = 0; k < 4; k++) { f[2 * k] += lo(w[k]); f[2 * k + 1] += hi(w[k]); } }
#pragma unroll
          for (int k = 0; k < 4; k++) { const float v0 = bf(f[2 * k]), v1 = bf(f[2 * k + 1]); sq += v0 * v0 + v1 * v1; unsigned y = pack(v0, v1); asm volatile("" : "+v"(y)); a[4 * i + k] = y; }
      } };
    DELAY(5);
    float dummy = 0; add(0, b0, dummy); DELAY(6); add(1, a1, z);
    const float rs = __builtin_amdgcn_rsqf(team.sum(z) / H + q.eps); z = 0;
#pragma unroll
    for (int i = 0; i < 2 * PC; i++) { if (!(i & 1)) HIDE; const f4 sc = wss[(pl + (i >> 1) * PW * 32) * 2 + (i & 1)]; float f2[4];
#pragma unroll
      for (int k = 0; k < 4; k++) { const int e = 4 * i + k; const unsigned x = b0[e >> 1], y = a1[e >> 1]; const float v = bf((e & 1 ? hi(x) : lo(x)) + bf((e & 1 ? hi(y) : lo(y)) * rs * sc[k])); f2[k] = v; z += v * v; }
      unsigned y0 = pack(f2[0], f2[1]), y1 = pack(f2[2], f2[3]); asm volatile("" : "+v"(y0), "+v"(y1)); b0[2 * i] = y0; b0[2 * i + 1] = y1; }
    const float rb = __builtin_amdgcn_rsqf(team.sum(z) / H + q.eps); z = 0; HIDE; f4 res[2 * PC]; float b_[8 * PC];
#pragma unroll
    for (int i = 0; i < 2 * PC; i++) res[i] = q.res[(size_t)g * 2048 + (pl + (i >> 1) * PW * 32) * 2 + (i & 1)];
#pragma unroll
    for (int i = 0; i < 2 * PC; i++) { if (!(i & 1)) HIDE; const int c = (pl + (i >> 1) * PW * 32) * 2 + (i & 1); const f4 pb = wpb[c], rc = wrc[c];
#pragma unroll
      for (int k = 0; k < 4; k++) { const unsigned x = b0[2 * i + (k >> 1)]; const float v = (k & 1 ? hi(x) : lo(x)) * rb * pb[k] + rc[k] * res[i][k]; b_[4 * i + k] = v; z += v * v; }
      put((v4 *)(q.rout + (size_t)g * 2048 + c), __builtin_bit_cast(v4, f4{b_[4 * i], b_[4 * i + 1], b_[4 * i + 2], b_[4 * i + 3]})); }
    const float rn = __builtin_amdgcn_rsqf(team.sum(z) / H + q.eps);
    const int i = slot_free();
    HIDE; v4 *mine = slots + i * 1024 + pl; const size_t to = ((size_t)me * q.n + g) * (H / 8) + pl;
#pragma unroll
    for (int k = 0; k < PC; k++) { unsigned w[4];
#pragma unroll
      for (int h = 0; h < 2; h++) { const f4 nw = wnw[(pl + k * PW * 32) * 2 + h]; const float *v = b_ + 8 * k + 4 * h; w[2 * h] = pack(v[0] * rn * nw.x, v[1] * rn * nw.y); w[2 * h + 1] = pack(v[2] * rn * nw.z, v[3] * rn * nw.w); }
      const v4 y{w[0], w[1], w[2], w[3]}; mine[k * PW * 32] = y; put(q.full[me] + to + k * PW * 32, y); }
    DELAY(9); asm volatile("s_wait_storecnt 0x0" : : : "memory");
    slot_full(i, -1 - g); if (l == 0 && part == 0) mark(TAG(me, me * q.n + g), call);
  }
  asm volatile("s_wait_storecnt 0x0" : : : "memory"); team.meet(); if (l == 0 && part == 0 && __hip_atomic_fetch_add(&box.over, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP) == TEAMS - 1) tell(q.word[me] + set + DONE + me * MAXG + b, want);
}
extern "C" __global__ __launch_bounds__(NT) void exchange_teams(Px q) {
  PREFETCH_CODE(code_end);
  if ((int)blockIdx.x == q.workers) { finish(q, (unsigned)q.number); return; }
  __shared__ v4 room[(8 + SLOTS) * 1024];
  __shared__ unsigned count[NW / PW * 32];
  __shared__ float sums[NW / PW][4][PW];
  __shared__ Job table[JOBS][8];
  __shared__ Box box;
  teams(q, room, count, sums, table, box);
}
CODE_END
"""
