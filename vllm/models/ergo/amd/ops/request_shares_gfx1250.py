# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP text for decode attention: shares the workgroups of a launch out to its requests and cuts
each request's keys into runs, one a wave."""

from vllm.model_executor.layers.rocm_replay_gfx1250 import MOVER_ROOM

SHARES = r"""
__device__ inline int uni(int x) { return (int)__builtin_amdgcn_readfirstlane(x); }
__device__ inline int uni_lane(int x, int lane) { return (int)__builtin_amdgcn_readlane(x, lane); }
__device__ inline float uni_lane(float x, int lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), lane)); }
struct Plan { int r, first, waves, st, n, old; };
struct Shares {
  int waves[2], st[2], n[2], old[2], used, reqs;
  int front;
  __device__ static int of(const int (&v)[2], int r) { return r < 32 ? uni_lane(v[0], r) : uni_lane(v[1], r - 32); }
  __device__ static bool same(int its, bool half) { return LEAST == NW || (its < NW) == half; }
  __device__ int at(int wave) const {
    const bool half = LEAST < NW && wave < front;
    if (LEAST < NW && !half) wave -= front;
#pragma clang loop unroll(disable)
    for (int r = 0; r < reqs; r++) {
      const int its = of(waves, r);
      if (same(its, half) && (wave -= its) < 0) return r;
    }
    return -1;
  }
  __device__ Plan pick(int r) const {
    if (r < 0) return Plan{-1};
    const int l = threadIdx.x % 32, its = of(waves, r);
    const bool half = its < NW;
    auto before = [&](int r1, int its1) { return r1 < r && same(its1, half) ? its1 : 0; };
    int first = before(l, waves[0]) + before(l + 32, waves[1]);
#pragma unroll
    for (int k = 16; k; k >>= 1) first += __shfl_xor(first, k, 32);
    return Plan{r, uni(first) + (LEAST == NW || half ? 0 : front), its, of(st, r), of(n, r), of(old, r)};
  }
};
__device__ inline int wave_sum(int x) {
#pragma unroll
  for (int k = 16; k; k >>= 1) x += __shfl_xor(x, k, 32);
  return uni(x);
}
template <class Args, class Line> __device__ inline Shares share(const Args &p, Line line_of) {
#pragma clang fp contract(off)
  const int l = threadIdx.x % 32, all = p.per * NW;
  Shares q{};
  q.reqs = p.reqs;
  int line[2] = {};
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const int r = l + 32 * k;
    if (r >= p.reqs) continue;
    q.st[k] = p.start[r];
    q.n[k] = p.start[r + 1] - q.st[k];
    q.old[k] = p.seq[r] - q.n[k];
    if (q.old[k] < 0) q.n[k] = 0;
    if (q.n[k] > 0) line[k] = line_of(q.old[k]);
  }
  const int total = wave_sum(line[0] + line[1]);
  int each = max((total + all - 1) / all, 1);
  const int unit = each > 4 && p.reqs > FEW ? 1 : NW;
  auto least = [&](int waves) { return unit == 1 && waves <= LEAST ? LEAST : max(waves, NW); };
#pragma clang loop unroll(disable)
  for (;; each += 1 + each / 32) {
    const float by = 1.f / (each * unit);
#pragma unroll
    for (int k = 0; k < 2; k++) q.waves[k] = line[k] ? least((int)ceilf(line[k] * by - 0x1p-8f) * unit) : 0;
    q.used = wave_sum(q.waves[0] + q.waves[1]);
    if (q.used <= all) break;
  }
  if (each > 1) {
    const float more = (float)all / q.used;
#pragma unroll
    for (int k = 0; k < 2; k++)
      if (q.waves[k] >= NW) q.waves[k] = (int)(q.waves[k] / unit * more + 0x1p-8f) * unit;
    q.used = wave_sum(q.waves[0] + q.waves[1]);
  }
  if (LEAST < NW) q.front = wave_sum((q.waves[0] < NW ? q.waves[0] : 0) + (q.waves[1] < NW ? q.waves[1] : 0));
  return q;
}
__device__ inline int of_row(const Shares &s, int row) {
  auto lane_of = [&](int k) { return __builtin_ffs((int)__ballot(row >= s.st[k] && row < s.st[k] + s.n[k])) - 1; };
  const int low = lane_of(0), high = low < 0 ? lane_of(1) : -1;
  return high < 0 ? low : high + 32;
}
__device__ inline void lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier_signal(-1);
  __builtin_amdgcn_s_barrier_wait(-1);
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline unsigned lane_again() {
  unsigned l = threadIdx.x % 32;
  asm volatile("" : "+v"(l));
  return l;
}
typedef int v4s __attribute__((vector_size(16)));
typedef int v8s __attribute__((vector_size(32)));
__device__ inline void load_chunk(const char *from, unsigned to, long token) {
  constexpr int ROW = PK * 16 - 16;
  static_assert(ROW == 256 || ROW == 512);
  const unsigned long long at = (unsigned long long)from;
  const v4s where = {1, uni(to), uni((int)at), uni((int)((unsigned)(at >> 32) | 1u << 31))};
  const v8s shape = {3 << 25 | (ROW == 256 ? 5 : 6) << 22 | 1 << 20, ROW << 16, CK << 16, ROW << 16, CK, (int)token, 0, 0};
  asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\tMOVER_ROOMtensor_load_to_lds %0, %1 th:TH_LOAD_NT\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
#define CHUNKS_LEFT(N) asm volatile("s_wait_tensorcnt " #N : : : "memory")
""".replace("MOVER_ROOM", MOVER_ROOM)
