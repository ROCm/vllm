# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP text: the K best tokens of a row of BF16 logits on a vocabulary shard, in one workgroup,
sent to all ranks."""

from vllm.models.ergo.amd.ops.markov_gfx1250 import COMMON as _COMMON

WORLD = 4
SHARD = 50512
THREADS = 512

_SIZES = "W = 4, NT = 512, NW = 16, G = 256, V = 65536, C = V / G"
assert _COMMON.count(_SIZES) == 1

COMMON = (
    _COMMON.replace(_SIZES, f"W = 4, NT = 512, NW = 16, G = 256, V = {SHARD}")
    + r"""
typedef __bf16 b2 __attribute__((vector_size(4)));
typedef __attribute__((address_space(1))) i4 gi4;
typedef __attribute__((address_space(3))) i4 li4;
__device__ inline int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ inline unsigned uni(unsigned v) { return (unsigned)__builtin_amdgcn_readfirstlane((int)v); }
__device__ inline float ex(float x) { return __builtin_amdgcn_exp2f(x * 1.44269504088896341f); }
__device__ inline float wave_sum(float v) {
#pragma unroll
  for (int d = 16; d; d >>= 1) v += __shfl_xor(v, d, 32);
  return v;
}
__device__ inline float wave_max(float v) {
#pragma unroll
  for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32));
  return v;
}
__device__ inline unsigned order16(unsigned v) { v &= 0xffffu; return v & 0x8000u ? 0xffffu ^ v : v | 0x8000u; }
__device__ inline float value16(unsigned o) { return __builtin_bit_cast(float, (o & 0x8000u ? o ^ 0x8000u : 0xffffu ^ o) << 16); }
__device__ inline v4 load_row(const v4 *p) { return *p; }
__device__ inline v4 look(const v4 *p) {
  v4 v;
  asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0" : "=&v"(v) : "v"(p) : "memory");
  return v;
}
__device__ inline void put(v4 *p, v4 v) {
  asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(p), "v"(v) : "memory");
}
__device__ inline float capped(float raw, float mul, float cap) {
  const float x = fmaxf(-40.f, fminf(40.f, raw * mul / cap)), a = ex(2.f * x);
  return cap * ((a - 1.f) / (a + 1.f));
}
__device__ inline void capped_all(float (&v)[8], float mul, float cap) {
  float n[8], d[8], r[8], q[8];
  auto quotients = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int k = 0; k < 8; k++) r[k] = __builtin_amdgcn_rcpf(d[k]);
#pragma unroll
    for (int k = 0; k < 8; k++) q[k] = __builtin_fmaf(-d[k], r[k], 1.f);
#pragma unroll
    for (int k = 0; k < 8; k++) r[k] = __builtin_fmaf(q[k], r[k], r[k]);
#pragma unroll
    for (int k = 0; k < 8; k++) q[k] = n[k] * r[k];
#pragma unroll
    for (int k = 0; k < 8; k++) n[k] = __builtin_fmaf(-d[k], q[k], n[k]);
#pragma unroll
    for (int k = 0; k < 8; k++) q[k] = __builtin_fmaf(n[k], r[k], q[k]);
  };
#pragma unroll
  for (int k = 0; k < 8; k++) n[k] = v[k] * mul, d[k] = cap;
  quotients();
#pragma unroll
  for (int k = 0; k < 8; k++) q[k] = fmaxf(-40.f, fminf(40.f, q[k]));
#pragma unroll
  for (int k = 0; k < 8; k++) q[k] = ex(2.f * q[k]);
#pragma unroll
  for (int k = 0; k < 8; k++) n[k] = q[k] - 1.f, d[k] = q[k] + 1.f;
  quotients();
#pragma unroll
  for (int k = 0; k < 8; k++) v[k] = cap * q[k];
}
constexpr int LOADS = 13, WIDE = 256;
constexpr int ROOM = 256, MOST = 512;
static_assert(NW * LOADS * WIDE >= V && V <= 0xffff);
struct alignas(16) Best {
  alignas(16) unsigned list[MOST + 32];
  unsigned found[NW][ROOM];
  float top[NW], low[NW];
  int count[NW][16], many[NW];
};
__device__ inline float step_to(float from, float to, int i) { return i == 15 ? to : from + (to - from) * ((i + 1) * .0625f); }
template <int K> __device__ inline void best_tokens(const char *row, Best &m, unsigned *out) {
  const int t = threadIdx.x, l = t % 32, wv = uni(t / 32);
  v4 x[LOADS];
  const int first = wv * LOADS * WIDE + l * 8;
#pragma unroll
  for (int k = 0; k < LOADS; k++) {
    const int at = first + k * WIDE;
    x[k] = load_row((const v4 *)(row + (size_t)(at < V ? at : 0) * 2));
  }
  b2 run[LOADS];
#pragma unroll
  for (int k = 0; k < LOADS; k++) {
    if (wv == NW - 1 && first + k * WIDE >= V) x[k] = v4{0xff80ff80u, 0xff80ff80u, 0xff80ff80u, 0xff80ff80u};
    const unsigned d[4] = {x[k].x, x[k].y, x[k].z, x[k].w};
    const b2 a = __builtin_elementwise_max(__builtin_bit_cast(b2, d[0]), __builtin_bit_cast(b2, d[1]));
    const b2 b = __builtin_elementwise_max(__builtin_bit_cast(b2, d[2]), __builtin_bit_cast(b2, d[3]));
    run[k] = __builtin_elementwise_max(a, b);
  }
  b2 all = run[0];
#pragma unroll
  for (int k = 1; k < LOADS; k++) all = __builtin_elementwise_max(all, run[k]);
  const float mine = fmaxf((float)all[0], (float)all[1]), high = wave_max(mine);
  const float least = -wave_max(mine > -HUGE_VALF ? -mine : -HUGE_VALF);
  if (!l) m.top[wv] = high, m.low[wv] = least;
  meet();
  const float top = wave_max(l < NW ? m.top[l] : -HUGE_VALF), low = -wave_max(l < NW ? -m.low[l] : -HUGE_VALF);
  const float own = mine == mine ? mine : -HUGE_VALF;
  auto search = [&](auto bound) __attribute__((always_inline)) {
    int n_own = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const int n = __builtin_popcount(__ballot(own >= bound(i)));
      if (l == i) n_own = n;
    }
    if (l < 16) m.count[wv][l] = n_own;
    meet();
    int sum = 0;
    if (l < 16) {
      int part[NW];
#pragma unroll
      for (int w = 0; w < NW; w++) part[w] = m.count[w][l];
#pragma unroll
      for (int w = 0; w < NW; w++) asm volatile("" : "+v"(part[w]));
#pragma unroll
      for (int w = 0; w < NW; w++) sum += part[w];
    }
    const unsigned enough = __ballot(l < 16 && sum >= K);
    return enough ? (int)__builtin_ctz(enough) : 16;
  };
  const int step = search([&](int i) { return step_to(top, low, i); });
  float floor_ = -HUGE_VALF;
  if (step < 16) {
    const float near = step ? step_to(top, low, step - 1) : top, far = step_to(top, low, step);
    meet();
    const int part = search([&](int i) { return step_to(near, far, i); });
    floor_ = step_to(near, far, min(part, 15));
  }
  int n = 0;
  unsigned any[LOADS];
#pragma unroll
  for (int k = 0; k < LOADS; k++) any[k] = __ballot(fmaxf((float)run[k][0], (float)run[k][1]) >= floor_);
#pragma unroll
  for (int k = 0; k < LOADS; k++) {
    if (!any[k]) continue;
    const unsigned d[4] = {x[k].x, x[k].y, x[k].z, x[k].w};
    unsigned bits[8], hits[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      bits[j] = j & 1 ? d[j >> 1] >> 16 : d[j >> 1] & 0xffffu;
      hits[j] = __ballot(__builtin_bit_cast(float, bits[j] << 16) >= floor_ && first + k * WIDE + j < V);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      if (!hits[j]) continue;
      const int at = n + (int)__builtin_amdgcn_mbcnt_lo(hits[j], 0), token = first + k * WIDE + j;
      if ((hits[j] >> l & 1) && at < ROOM) m.found[wv][at] = order16(bits[j]) << 16 | (0xffffu - (unsigned)token);
      n += __builtin_popcount(hits[j]);
    }
  }
  if (!l) m.many[wv] = n;
  meet();
  const int many = l < NW ? m.many[l] : 0;
  int start = 0, total = 0, most = 0;
#pragma unroll
  for (int w = 0; w < NW; w++) {
    const int c = __builtin_amdgcn_readlane(many, w);
    if (w < wv) start += c;
    total += c;
    most = max(most, c);
  }
  if (total >= K && total <= MOST && most <= ROOM) {
#pragma clang loop unroll(disable)
    for (int i = l; i < n; i += 32) m.list[start + i] = m.found[wv][i];
#pragma clang loop unroll(disable)
    for (int i = total + t; i < ((total + 31) & ~31); i += NT) m.list[i] = 0;
    meet();
    const unsigned word = t < total ? m.list[t] : 0;
    int above = 0;
    if (wv * 32 < total)
#pragma clang loop unroll(disable)
      for (int c = 0; c < total; c += 32) {
        v4 v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = *(const v4 *)&m.list[c + ((l + i) & 7) * 4];
#pragma unroll
        for (int i = 0; i < 8; i++) above += (v[i].x > word) + (v[i].y > word) + (v[i].z > word) + (v[i].w > word);
      }
    if (t < total && above < K) out[above] = word;
    meet();
    return;
  }
  meet();
  auto each = [&](auto use) __attribute__((always_inline)) {
#pragma clang loop unroll(disable)
    for (int k = 0; k < LOADS; k++) {
      const int at = first + k * WIDE;
      const v4 v = load_row((const v4 *)(row + (size_t)(at < V ? at : 0) * 2));
      const unsigned d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const unsigned bits = j & 1 ? d[j >> 1] >> 16 : d[j >> 1] & 0xffffu;
        const float f = __builtin_bit_cast(float, bits << 16);
        use(at + j < V ? (f == f ? order16(bits) << 16 : 0u) | (0xffffu - (unsigned)(at + j)) : 0u);
      }
    }
  };
  auto count_from = [&](unsigned bound) {
    int c = 0;
    each([&](unsigned w) { c += w >= bound; });
#pragma unroll
    for (int d = 16; d; d >>= 1) c += __shfl_xor(c, d, 32);
    if (!l) m.many[wv] = c;
    meet();
    int s = 0;
    const int part = l < NW ? m.many[l] : 0;
#pragma unroll
    for (int w = 0; w < NW; w++) s += __builtin_amdgcn_readlane(part, w);
    meet();
    return s;
  };
  unsigned bound = 0;
#pragma clang loop unroll(disable)
  for (int b = 31; b >= 0; b--)
    if (count_from(bound | 1u << b) >= K) bound |= 1u << b;
  if (t < K) m.list[t] = out[t] = 0;
  meet();
  n = 0;
  each([&](unsigned w) {
    const unsigned hits = __ballot(w >= bound);
    if (w >= bound) m.found[wv][n + (int)__builtin_amdgcn_mbcnt_lo(hits, 0)] = w;
    n += __builtin_popcount(hits);
  });
  if (!l) m.many[wv] = n;
  meet();
  const int kept = l < NW ? m.many[l] : 0;
  start = 0;
#pragma unroll
  for (int w = 0; w < NW; w++) {
    const int c = __builtin_amdgcn_readlane(kept, w);
    if (w < wv) start += c;
  }
#pragma clang loop unroll(disable)
  for (int i = l; i < n; i += 32) m.list[start + i] = m.found[wv][i];
  meet();
  if (t < K) {
    const unsigned w = m.list[t];
    int above = 0;
#pragma clang loop unroll(disable)
    for (int c = 0; c < K; c++) above += m.list[(c + t) % K] > w;
    if (w) out[above] = w;
  }
  meet();
}
template <int K> __device__ inline void send_words(const unsigned *words, char *const *boxes, size_t place, int rank) {
  constexpr int N = K / 4;
  if (threadIdx.x >= N) return;
  const v4 v = *(const v4 *)&words[threadIdx.x * 4];
  const auto *const by_rank = (char *const __attribute__((address_space(4))) *)boxes;
  v4 *to[W];
#pragma unroll
  for (int d = 0; d < W; d++) to[d] = (v4 *)(by_rank[(rank + d + 1) % W] + place) + threadIdx.x;
#pragma unroll
  for (int d = 0; d < W; d++) asm volatile("" : "+v"(to[d]));
#pragma unroll
  for (int d = 0; d < W; d++) put(to[d], v);
}
"""
)
