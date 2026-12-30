# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The rounds of `markov_gfx1250` for up to 64 requests, in tiles of 16 requests."""

KERNEL = r"""
extern "C" __global__ __launch_bounds__(NT) void markov_many(Args a) {
  constexpr int KP = K / 8;
  constexpr int CP = C / 4;
  constexpr int CW = C / 16;
  constexpr int SIDES = NW / CW;
  __shared__ i4 emb[R][KP + 1];
  __shared__ float base[R][C + 4], noise[R][C + 4];
  __shared__ unsigned hash[R][S];
  __shared__ int of[R][2];
  __shared__ int greedy[R];
  __shared__ u64 part[R][CW + 1];
  __shared__ u64 led_part[G / 32];
  __shared__ unsigned next_id[R];
  const int t = threadIdx.x, wv = __builtin_amdgcn_readfirstlane(t / 32), l = t % 32, q = l % 16, h = l / 16, g = blockIdx.x, n = a.reqs;
  const int cw = wv % CW, col = cw * 16 + q;
  const unsigned tok = g * C + col;
  const int row = (q % 8) * 2 + q / 8;
  const int lead = g % (G / R) == 0 ? g / (G / R) : R;
  Patience patience;
  u64 *peer[W];
#pragma unroll
  for (int r = 0; r < W; r++) peer[r] = a.peers[r];
  b16 b[KS];
  const v4 *wp = a.w2 + ((size_t)g * CW + cw) * KS * 2 * 32 + l;
#pragma unroll
  for (int s = 0; s < KS; s++) b[s] = __builtin_bit_cast(b16, U8{wp[s * 64], wp[s * 64 + 32]});
  auto fetch_base = [&](int s) {
    for (int k = t; k < n * CP; k += NT)
      __builtin_amdgcn_global_load_async_to_lds_b128(
          (__attribute__((address_space(1))) i4 *)((const i4 *)(a.base + ((size_t)(k / CP) * S + s) * V + g * C) + k % CP),
          (__attribute__((address_space(3))) i4 *)&base[k / CP][k % CP * 4], 0, 0);
  };
  auto fetch_emb = [&](int k, int id) {
    __builtin_amdgcn_global_load_async_to_lds_b128(
        (__attribute__((address_space(1))) i4 *)((const i4 *)a.w1 + (size_t)id * KP + k % KP),
        (__attribute__((address_space(3))) i4 *)&emb[k / KP][k % KP], 0, 0);
  };
  fetch_base(0);
  for (int k = t; k < n * KP; k += NT) fetch_emb(k, a.anchor[(k / KP) * a.anchor_stride]);
  if (t < n) {
    const int slot = (int)a.slot[t * S];
    const float temp = slot >= 0 ? a.temp[slot] : 0.f;
    of[t][0] = slot;
    of[t][1] = __builtin_bit_cast(int, temp != 0.f ? 1.f / temp : 1.f);
    greedy[t] = temp == 0.f;
  } else if (t < R) {
    of[t][0] = -1; of[t][1] = 0; greedy[t] = 1;
  }
  if (t < n * S) {
    const int r = t / S, s = t % S, slot = (int)a.slot[r * S];
    const u64 seed = slot >= 0 ? (u64)a.seed[slot] : 0, at = (u64)(a.pos[r * S + s] - 1 + (1ll << 30));
    hash[r][s] = prefix(seed ^ ((u64)s << 32), at);
  }
  const unsigned stored = t < n ? a.epoch[t] : 0, led = lead < n ? a.epoch[lead] : 0;
  auto make_noise = [&](int s) {
    constexpr int HV = NT / C;
    const int half = wv / (C / 32), c = t % C, mine = half + l * HV;
    const int prefixes = mine < n ? (int)hash[mine][s] : 0, still = mine < n ? greedy[mine] : 0;
#pragma unroll 4
    for (int i = 0; half + i * HV < n; i++) {
      const float z = gumbel((unsigned)__builtin_amdgcn_readlane(prefixes, i), a.rank * V + g * C + c);
      noise[half + i * HV][c] = __builtin_amdgcn_readlane(still, i) ? 0.f : z;
    }
  };
  meet();
  make_noise(0);
  for (int s = 0; s < S; s++) {
    __builtin_amdgcn_s_wait_asynccnt(0);
    meet();
    for (int j = wv / CW; j * 16 < n; j += SIDES) {
      f8 c{};
      b16 e[KS];
#pragma unroll
      for (int k = 0; k < KS; k++) e[k] = __builtin_bit_cast(b16, I8{emb[j * 16 + row][k * 4 + h * 2], emb[j * 16 + row][k * 4 + h * 2 + 1]});
#pragma unroll
      for (int k = 0; k < KS; k++) c = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, e[k], 0, b[k], 0, c, 0, 0);
      asm volatile("" : : "v"(c));
      const int w = of[j * 16 + l / 2][l % 2];
      int order[8], best[8];
      float x[8];
#pragma unroll
      for (int v = 0; v < 8; v++) x[v] = base[j * 16 + v * 2 + h][col] + c[v];
      const bool full = __ballot(l % 2 || w >= 0) == ~0u;
      auto keep = [&](bool all) {
#pragma unroll
        for (int v = 0; v < 8; v++) {
          const int slot = h ? __builtin_amdgcn_readlane(w, v * 4 + 2) : __builtin_amdgcn_readlane(w, v * 4);
          if (all || slot >= 0) a.cache[((size_t)slot * S + s) * V + tok] = x[v];
        }
      };
      if (full) keep(true); else keep(false);
#pragma unroll
      for (int v = 0; v < 8; v++) {
        const int r = j * 16 + v * 2 + h;
        const int scale = h ? __builtin_amdgcn_readlane(w, v * 4 + 3) : __builtin_amdgcn_readlane(w, v * 4 + 1);
        order[v] = r < n ? ordered(x[v] * __builtin_bit_cast(float, scale) + noise[r][col]) : (int)0x80000000;
        best[v] = order[v];
      }
#pragma unroll
      for (int d = 8; d; d >>= 1)
#pragma unroll
        for (int v = 0; v < 8; v++) { const int o = __shfl_xor(best[v], d, 32); best[v] = o > best[v] ? o : best[v]; }
      int top = 0;
      unsigned first = 0;
#pragma unroll
      for (int v = 0; v < 8; v++) {
        const unsigned same = __ballot(order[v] == best[v]);
        const unsigned at = h ? __ffs(same >> 16) - 1 : __ffs(same & 0xffff) - 1;
        if (q == v) { top = best[v]; first = at; }
      }
      if (q < 8 && j * 16 + q * 2 + h < n) part[j * 16 + q * 2 + h][cw] = word(top, 0, a.rank * V + g * C + cw * 16 + first);
    }
    meet();
    SLOW_WAVE(s);
    if (t < n) {
      u64 m = part[t][0];
#pragma unroll
      for (int i = 1; i < CW; i++) m = larger(m, part[t][i]);
      store_dev(a.slots + t * G + place(g), m | (u64)(tag_at(stored, s) << 18));
    }
    if (s + 1 < S) fetch_base(s + 1);
    if (lead < n) {
      if (t < G) {
        const unsigned tag = tag_at(led, s);
        const u64 *p = a.slots + lead * G + t;
        u64 m;
        while (tag_of(m = load_dev(p)) != tag) patience.wait();
#pragma unroll
        for (int d = 16; d; d >>= 1)
          m = larger(m, (u64)__shfl_xor((unsigned)(m >> 32), d, 32) << 32 | __shfl_xor((unsigned)m, d, 32));
        if (l == 0) led_part[wv] = m;
      }
      meet();
      if (t < W) {
        u64 m = led_part[0];
#pragma unroll
        for (int i = 1; i < G / 32; i++) m = larger(m, led_part[i]);
        store_sys(peer[t] + (s * R + lead) * W + a.rank, m);
      }
    }
    SLOW(s);
    if (s + 1 < S) make_noise(s + 1);
    if (t < n) {
      const unsigned tag = tag_at(stored, s);
      const u64 *p = peer[a.rank] + (s * R + t) * W;
      u64 m[W];
      for (;;) {
#pragma unroll
        for (int i = 0; i < W; i++) m[i] = load_sys(p + i);
        if (tag_of(m[0]) == tag && tag_of(m[1]) == tag && tag_of(m[2]) == tag && tag_of(m[3]) == tag) break;
        patience.wait();
      }
      const unsigned id = id_of(larger(larger(m[0], m[1]), larger(m[2], m[3])));
      next_id[t] = id;
      if (t == lead) a.out[t * a.out_stride + s] = id;
    }
    if (s + 1 < S) {
      meet();
      for (int k = t; k < n * KP; k += NT) fetch_emb(k, next_id[k / KP]);
    }
  }
  if (t == 0 && __hip_atomic_fetch_add(a.left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == G - 1) {
    __hip_atomic_store(a.left, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    for (int r = 0; r < n; r++) __hip_atomic_fetch_add(a.epoch + r, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}
"""
