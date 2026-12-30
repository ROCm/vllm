# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill exchange behind the attention that sends each finished row as MXFP8, and sends the
experts that the row's owner has chosen to the other ranks."""

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH, LONG_FETCH

CHOICE_GROUPS = 16
CHOICE_WORDS = 2 * 4 * CHOICE_GROUPS

SOURCE = LONG_FETCH + CODE_FETCH + r"""
#ifndef DELAY
#define DELAY(k)
#endif
constexpr int PW = 4, PC = H / 8 / (PW * 32), TEAMS = 3, PER = 2, SLOTS = PER * TEAMS, CB = H + H / 32;
struct Box { unsigned full[SLOTS], next, over; int job[SLOTS]; };
typedef int vi2_ __attribute__((vector_size(8))); typedef __bf16 vb8_ __attribute__((vector_size(16))); typedef unsigned short us2_ __attribute__((ext_vector_type(2)));
__device__ inline us2_ pmax_(us2_ a, us2_ b) { return __builtin_elementwise_max(a, b); }
__device__ __forceinline__ int scale_of(float amax) { const unsigned r = __float_as_uint(amax) + 0x200000u; return r >= 0x7f800000u ? 254 : max((int)(r >> 23 & 0xff) - 8, 0); }
__device__ __forceinline__ float two_to(int s) { return __uint_as_float((unsigned)max(s, 1) << 23); }
__device__ inline char *codes_of(const Px &q, int rank) {
  u64 at[4] = {(u64)q.s, (u64)q.ss, (u64)q.rows, (u64)q.scale};
#pragma unroll
  for (int r = 0; r < 4; r++) asm volatile("" : "+s"(at[r]));
  return (char *)(rank == 0 ? at[0] : rank == 1 ? at[1] : rank == 2 ? at[2] : at[3]);
}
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
__device__ inline void carrier(const Px &q, int d, v4 *slots, v4 *room, Box &box, unsigned call) {
  const int l = threadIdx.x & 31, me = q.me, o = (me + 1 + d) & 3, b = blockIdx.x; const u64 want = word_of(q, call); const int set = PARITY(call), last = q.tokens - o * q.n, theirs = last < q.n ? last : q.n;
  v4 *const area = landing(q, o, 0, me, 0) + l; const v4 *const from = q.a + ((size_t)o * q.n) * (H / 8) + l; char *const codes = codes_of(q, o) + ((size_t)me * q.n) * H, *const scales = codes_of(q, o) + (size_t)q.tokens * H + ((size_t)me * q.n) * (H / 32);
  u64 *const words = q.word[o] + set + SENT + me * MAXN; unsigned *const tags = TAG(o, me * q.n);
  const auto look = [&](const unsigned *p) { unsigned v = 0; if (l == 0) v = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); return (unsigned)__builtin_amdgcn_readfirstlane(v); };
  int before = -1, id = 0, look_from = 0, g = b, turn = 0;
  const auto done = [&]() { if (l == 0) { if (before == SLOTS) tell(words + id, want); else if (before >= 0) { mark(tags + id, call); __hip_atomic_fetch_and(&box.full[before], ~(1u << d), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); } } before = -1; };
#ifdef ROWS_LANDED
  DELAY(6);
  for (; g < theirs; g += q.workers) if (l == 0) tell(words + g, want);
#endif
  for (bool end = false;;) {
    int found = -1;
    for (int k = 0; k < SLOTS && found < 0; k++) { const int i = look_from + k < SLOTS ? look_from + k : look_from + k - SLOTS; if (i != before && look(&box.full[i]) >> d & 1) found = i; }
    if (found >= 0) {
      end = false; look_from = found + 1 < SLOTS ? found + 1 : 0; int job = 0; if (l == 0) job = box.job[found]; job = __builtin_amdgcn_readfirstlane(job);
      v4 *mine = slots + found * (CB / 16) + l; DELAY(3); lds_to_stores(mine);
#pragma unroll
      for (int k = 0; k < H / 512; k++) push((v4 *)(codes + (size_t)job * H) + l + k * 32, mine + k * 32);
      if (l < H / 32 / 16) push((v4 *)(scales + (size_t)job * (H / 32)) + l, mine + H / 16);
      if (before >= 0) { landed_upto<H / 512 + 1>(); DELAY(4); done(); }
      before = found; id = job; continue;
    }
    if (g < theirs) {
      v4 *mine = room + (turn++ & 1) * 1024 + l;
#pragma unroll
      for (int k = 0; k < 32; k++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4_ *)(from + (size_t)g * (H / 8) + k * 32), (li4_ *)(mine + k * 32), 0, 16);
      asm volatile("s_wait_asynccnt 0x0" : : : "memory"); done(); DELAY(2); lds_to_stores(mine);
#pragma unroll
      for (int k = 0; k < 32; k++) push(area + (size_t)g * (H / 8) + k * 32, mine + k * 32);
      before = SLOTS; id = g; g += q.workers; continue;
    }
    if (before >= 0) { asm volatile("s_wait_asynccnt 0x0" : : : "memory"); done(); continue; }
    if (end) break;
    end = look(&box.over) == TEAMS;
  }
  landed(); if (l == 0) tell(q.word[o] + set + DONE + me * MAXG + b, want);
}
__device__ inline void finishers(const Px &q, v4 *room, unsigned *count, float (*sums)[4][PW], Box &box) {
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), r = wv / PW, part = wv % PW, me = q.me, b = blockIdx.x, U = q.workers, last = q.tokens - me * q.n, rows = last < q.n ? last : q.n;
  const unsigned call = (unsigned)q.number; const u64 want = word_of(q, call); const int set = PARITY(call); const u64 *words = q.word[me] + set;
  f4 *wpb = (f4 *)room, *wrc = wpb + 2048, *wnw = wrc + 2048; v4 *slots = room + 6144, *rooms = slots + SLOTS * (CB / 16);
  if (l == 0 && part == 0) count[r * 32] = 0;
  if (t < SLOTS) box.full[t] = 0;
  if (t == 0) box.next = box.over = 0;
  for (int c = t; c < 2048; c += NT) { wpb[c] = q.pw[c] * q.bc[c]; wrc[c] = q.rc[c]; wnw[c] = q.nw[c]; }
  group_barrier();
  if (r >= TEAMS) { if (wv < TEAMS * PW + 3) carrier(q, wv - TEAMS * PW, slots, rooms + (wv - TEAMS * PW) * 2048, box, call); return; }
  DELAY(7); Team team{&count[r * 32], sums[r], 0, l, part, 0}; unsigned pl = part * 32 + l; int turn = 0;
#define HIDE asm volatile("" : "+v"(pl) : : "memory")
  for (;;) {
    int j = 0; if (l == 0 && part == 0) j = (int)__hip_atomic_fetch_add(&box.next, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); j = team.same(j); const int g = b + j * U; if (g >= rows) break;
    HIDE; f4 res[2 * PC];
#pragma unroll
    for (int i = 0; i < 2 * PC; i++) res[i] = q.res[(size_t)g * 2048 + (pl + (i >> 1) * PW * 32) * 2 + (i & 1)];
    if (part == 0 && l < W && l != me) poll(q, words + SENT + l * MAXN + g, want);
    team.meet(); DELAY(5); HIDE; v4 in[W][PC];
#pragma unroll
    for (int s = 0; s < W; s++) { const v4 *at = (s == me ? q.a + ((size_t)me * q.n + g) * (H / 8) : q.box[me] + ((size_t)(((s - me - 1 + W) & 3) % (W - 1)) * MAXN + g) * (H / 8)) + pl;
#pragma unroll
      for (int i = 0; i < PC; i++) in[s][i] = at[i * PW * 32]; }
    unsigned b0[4 * PC]; float z = 0;
#pragma unroll
    for (int i = 0; i < PC; i++) { float f[8] = {};
#pragma unroll
      for (int s = 0; s < W; s++) { const unsigned w[4] = {in[s][i].x, in[s][i].y, in[s][i].z, in[s][i].w};
#pragma unroll
        for (int k = 0; k < 4; k++) { f[2 * k] += lo(w[k]); f[2 * k + 1] += hi(w[k]); } }
#pragma unroll
      for (int k = 0; k < 4; k++) { const float u = bf(f[2 * k]), v = bf(f[2 * k + 1]); z += u * u + v * v; unsigned y = pack(u, v); asm volatile("" : "+v"(y)); b0[4 * i + k] = y; } }
    const float rb = __builtin_amdgcn_rsqf(team.sum(z) / H + q.eps); z = 0; float b_[8 * PC];
#pragma unroll
    for (int i = 0; i < 2 * PC; i++) { if (!(i & 1)) HIDE; const int c = (pl + (i >> 1) * PW * 32) * 2 + (i & 1); const f4 pb = wpb[c], rc = wrc[c];
#pragma unroll
      for (int k = 0; k < 4; k++) { const unsigned x = b0[2 * i + (k >> 1)]; const float v = (k & 1 ? hi(x) : lo(x)) * rb * pb[k] + rc[k] * res[i][k]; b_[4 * i + k] = v; z += v * v; }
      put((v4 *)(q.rout + (size_t)g * 2048 + c), __builtin_bit_cast(v4, f4{b_[4 * i], b_[4 * i + 1], b_[4 * i + 2], b_[4 * i + 3]})); }
    const float rn = __builtin_amdgcn_rsqf(team.sum(z) / H + q.eps); const int slot = r * PER + turn; turn = turn + 1 < PER ? turn + 1 : 0;
    for (;;) { unsigned v = 0; if (l == 0) v = __hip_atomic_load(&box.full[slot], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); if (!__builtin_amdgcn_readfirstlane(v)) break; }
    asm volatile("" : : : "memory"); DELAY(0); HIDE; char *const mine = (char *)(slots + slot * (CB / 16)), *const home = codes_of(q, me); const size_t tok = (size_t)me * q.n + g;
#pragma unroll
    for (int k = 0; k < PC; k++) { unsigned w[4]; const int at = pl + k * PW * 32;
#pragma unroll
      for (int h = 0; h < 2; h++) { const f4 nw = wnw[at * 2 + h]; const float *v = b_ + 8 * k + 4 * h; w[2 * h] = pack(v[0] * rn * nw.x, v[1] * rn * nw.y); w[2 * h + 1] = pack(v[2] * rn * nw.z, v[3] * rn * nw.w); }
      const v4 y{w[0], w[1], w[2], w[3]}; put(q.full[me] + tok * (H / 8) + at, y);
      const us2_ p = pmax_(pmax_(__builtin_bit_cast(us2_, w[0] & 0x7fff7fff), __builtin_bit_cast(us2_, w[1] & 0x7fff7fff)), pmax_(__builtin_bit_cast(us2_, w[2] & 0x7fff7fff), __builtin_bit_cast(us2_, w[3] & 0x7fff7fff)));
      int mx = p.x > p.y ? p.x : p.y; int o_ = __builtin_amdgcn_update_dpp(mx, mx, 0x160 + 1, 15, 15, true); mx = mx > o_ ? mx : o_; o_ = __builtin_amdgcn_update_dpp(mx, mx, 0x160 + 2, 15, 15, true); mx = mx > o_ ? mx : o_;
      const int sc = scale_of(__builtin_bit_cast(float, (unsigned)mx << 16)); const vi2_ c = (vi2_)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(vb8_, y), two_to(sc));
      *(vi2_ *)(mine + at * 8) = c; *(vi2_ *)(home + tok * H + at * 8) = c; if (!(l & 3)) { mine[H + at / 4] = sc; home[(size_t)q.tokens * H + tok * (H / 32) + at / 4] = sc; } }
    DELAY(9); asm volatile("s_wait_storecnt 0x0" : : : "memory"); team.meet(); DELAY(1);
    if (l == 0 && part == 0) { mark(TAG(me, tok), call); box.job[slot] = g; asm volatile("s_wait_dscnt 0x0" : : : "memory"); __hip_atomic_store(&box.full[slot], 7u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
  }
  asm volatile("s_wait_storecnt 0x0" : : : "memory"); team.meet(); if (l == 0 && part == 0 && __hip_atomic_fetch_add(&box.over, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP) == TEAMS - 1) tell(q.word[me] + set + DONE + me * MAXG + b, want);
}
extern "C" __global__ __launch_bounds__(NT) void exchange_codes(Px q) {
  PREFETCH_CODE(code_end);
  if ((int)blockIdx.x == q.workers) { finish(q, (unsigned)q.number); return; }
  __shared__ v4 room[6144 + SLOTS * (CB / 16) + 6144];
  __shared__ unsigned count[NW / PW * 32];
  __shared__ float sums[NW / PW][4][PW];
  __shared__ Box box;
  finishers(q, room, count, sums, box);
}
CODE_END
"""

CHOICES = r"""
#include <hip/hip_runtime.h>
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef unsigned long long u64;
constexpr int W = 4, G = GROUPS, NT = 512;
#ifndef DELAY
#define DELAY(k)
#endif
struct Args { const v4 *ids, *weights; v4 *all[W]; u64 *word[W]; u64 number; int me, n, tokens, pad; };
extern "C" __global__ __launch_bounds__(NT) void choices(Args q) {
  const int t = threadIdx.x, b = blockIdx.x, last = q.tokens - q.me * q.n, rows = last < q.n ? last : q.n; const size_t home = (size_t)q.me * q.n * 2;
  v4 *to[W]; for (int r = 0; r < W; r++) to[r] = q.all[r];
  for (int i = b * NT + t; i < rows * 2; i += G * NT) {
    const v4 a = q.ids[i], w = q.weights[i];
#pragma unroll
    for (int r = 0; r < W; r++) { asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(to[r] + home + i), "v"(a) : "memory"); asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(to[r] + (size_t)q.tokens * 2 + home + i), "v"(w) : "memory"); }
  }
  asm volatile("s_wait_storecnt 0x0" : : : "memory"); __syncthreads();
  DELAY(0);
  const int set = (int)(q.number & 1) * W * G;
  if (t < W) {
    asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(q.word[t] + set + q.me * G + b), "v"(q.number) : "memory");
    const u64 *at = q.word[q.me] + set + t * G + b; u64 t0 = 0;
    for (unsigned k = 1;; k++) { u64 v; asm volatile("global_load_b64 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0" : "=&v"(v) : "v"(at) : "memory"); if (v == q.number) break; if (!(k & 255)) { const u64 now = wall_clock64(); if (!t0) t0 = now; if (now - t0 > 6000000000ull) asm volatile("s_trap 2"); } }
  }
}
"""
