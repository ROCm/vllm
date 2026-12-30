# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft's Markov rounds of a decode step in one launch, up to 16 requests: each rank scores
its shard of the vocabulary, a workgroup has 256 tokens, the ranks exchange the best token of
every round."""

import ctypes
import functools
import struct

import torch
import torch.distributed as dist

from .boundary_gfx1250 import _check, _hip, _IpcHandle, compile_hip
from .markov_many_gfx1250 import KERNEL as _MANY

WORLD = 4
GROUPS = 256
VOCAB_SHARD = 65536
RANK = 256
MAX_REQS = 16
MANY_REQS = 64
_THREADS = 512
_MANY_THREADS = 1024
_UNCACHED = 0x3

COMMON = r"""
#include <hip/hip_runtime.h>
typedef unsigned long long u64;
typedef unsigned v4 __attribute__((ext_vector_type(4)));
typedef __bf16 b16 __attribute__((vector_size(32)));
typedef float f8 __attribute__((vector_size(32)));
typedef int i4 __attribute__((vector_size(16)));
struct I8 { i4 a, b; };
struct U8 { v4 a, b; };
constexpr int W = 4, NT = 512, NW = 16, G = 256, V = 65536, C = V / G;
constexpr unsigned IDS = 0x3ffff;
#ifndef PATIENCE
#define PATIENCE 6000000000ull
#endif
#ifndef SLOW
#define SLOW(k)
#define SLOW_WAVE(k)
#endif
struct Patience {
  u64 t0 = 0;
  int polls = 0;
  __device__ inline void wait() {
    if (++polls & 255) return;
    const u64 now = wall_clock64();
    if (!t0) t0 = now;
    if (now - t0 > PATIENCE) asm volatile("s_trap 2");
  }
};
__device__ inline unsigned rotl(unsigned v, int s) { return (v << s) | (v >> (32 - s)); }
__device__ inline unsigned mix(unsigned h, unsigned k) {
  k *= 0xCC9E2D51u; k = rotl(k, 15); k *= 0x1B873593u;
  h ^= k; h = rotl(h, 13);
  return h * 5 + 0xE6546B64u;
}
__device__ inline unsigned prefix(u64 seed, u64 pos) {
  return mix(mix(mix(0u, (unsigned)seed), (unsigned)(seed >> 32)), (unsigned)pos);
}
__device__ inline float ln(float x) { return __builtin_amdgcn_logf(x) * 0.693147180559945f; }
__device__ inline float gumbel(unsigned h, unsigned key) {
  h = mix(h, key) ^ 16u;
  h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
  const float u = (float)(int)(h >> 16) * 1.52587890625e-05f + ((float)(int)(h & 0xffff) + 0.5f) * 2.3283064365386963e-10f;
  float p = 1.f / 8;
  p = 1.f / 7 + u * p; p = 1.f / 6 + u * p; p = 1.f / 5 + u * p; p = 1.f / 4 + u * p;
  p = 1.f / 3 + u * p; p = 1.f / 2 + u * p; p = 1.f + u * p;
  const float l = u < 0.25f ? u * p : -ln(fmaxf(1.f - u, 5.960464477539063e-08f));
  return -ln(l);
}
__device__ inline int place(int g) { return (g & 7) * (G / 8) + g / 8; }
__device__ inline void meet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline int ordered(float v) {
  v = v != v ? __builtin_nanf("") : v + 0.f;
  const int b = __builtin_bit_cast(int, v);
  return b >= 0 ? b : b ^ 0x7fffffff;
}
__device__ inline u64 word(int order, unsigned tag, unsigned id) {
  return ((u64)((unsigned)order ^ 0x80000000u) << 32) | (tag << 18) | (IDS - id);
}
__device__ inline unsigned tag_of(u64 w) { return ((unsigned)w >> 18) & 0x3fff; }
__device__ inline unsigned id_of(u64 w) { return IDS - ((unsigned)w & IDS); }
__device__ inline u64 load_dev(const u64 *p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ inline u64 load_sys(const u64 *p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ inline void store_dev(u64 *p, u64 v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ inline void store_sys(u64 *p, u64 v) { __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); }
"""

_DECLARATIONS = (
    COMMON
    + r"""
constexpr int K = 256, S = STEPS, R = 16, KS = K / 32;
struct Args {
  const float *base;
  const v4 *w1, *w2;
  const int *anchor;
  const long long *slot;
  const long long *pos;
  const float *temp; const long long *seed;
  float *cache;
  long long *out;
  u64 *const *peers;
  u64 *slots;
  unsigned *epoch, *left;
  int anchor_stride, out_stride, rank, reqs;
};
__device__ inline unsigned tag_at(unsigned epoch, int s) { return 1 + (epoch * S + s) % 0x3fff; }
__device__ inline u64 larger(u64 a, u64 b) { return a > b ? a : b; }

"""
)

_KERNEL = r"""
template <int M>
__device__ inline void markov(const Args &a) {
  __shared__ i4 emb[R][K / 8 + 1];
  __shared__ u64 part[R][NW];
  __shared__ u64 led_part[G / 32];
  __shared__ u64 got[R * W];
  constexpr int KP = K / 8;
  const int t = threadIdx.x, wv = t / 32, l = t % 32, q = l % 16, h = l / 16, g = blockIdx.x, n = a.reqs;
  const unsigned tok = g * C + wv * 16 + q;
  const int row = (q % 8) * 2 + q / 8;
  const int lead = g % (G / R) == 0 ? g / (G / R) : R;
  Patience patience;
  u64 *peer[W];
#pragma unroll
  for (int r = 0; r < W; r++) peer[r] = a.peers[r];
  b16 b[KS];
  const v4 *wp = a.w2 + ((size_t)g * NW + wv) * KS * 2 * 32 + l;
#pragma unroll
  for (int s = 0; s < KS; s++) b[s] = __builtin_bit_cast(b16, U8{wp[s * 64], wp[s * 64 + 32]});
  float base[M], scale[M], noise[M];
  long long seed[M], pos[M];
  int slot[M];
  bool draw[M], mine[M];
#pragma unroll
  for (int v = 0; v < M; v++) {
    const int r = v * 2 + h;
    mine[v] = r < n;
    slot[v] = -1; scale[v] = 1; seed[v] = 0; pos[v] = 0; base[v] = 0; noise[v] = 0; draw[v] = false;
    if (mine[v]) {
      base[v] = a.base[(size_t)(r * S) * V + tok];
      slot[v] = (int)a.slot[r * S];
      pos[v] = a.pos[r * S];
    }
  }
#pragma unroll
  for (int v = 0; v < M; v++)
    if (slot[v] >= 0) {
      const float temp = a.temp[slot[v]];
      seed[v] = a.seed[slot[v]];
      draw[v] = temp != 0.f;
      if (draw[v]) scale[v] = 1.f / temp;
    }
  const unsigned stored = t < n ? a.epoch[t] : 0, led = lead < n ? a.epoch[lead] : 0,
                 polled = t < n * W ? a.epoch[t / W] : 0;
  if (t < n * KP) {
    const int id = a.anchor[(t / KP) * a.anchor_stride];
    emb[t / KP][t % KP] = (i4)a.w1[(size_t)id * KP + t % KP];
  }
  auto make_noise = [&](int s) {
#pragma unroll
    for (int v = 0; v < M; v++) {
      const u64 at = (u64)(pos[v] - 1 + (1ll << 30));
      const float z = gumbel(prefix((u64)seed[v] ^ ((u64)s << 32), at), a.rank * V + tok);
      noise[v] = draw[v] ? z : 0.f;
    }
  };
  make_noise(0);
  meet();
  for (int s = 0; s < S; s++) {
    f8 c{};
    b16 e[KS];
#pragma unroll
    for (int k = 0; k < KS; k++) e[k] = b16{};
    if (row < n)
#pragma unroll
      for (int k = 0; k < KS; k++) e[k] = __builtin_bit_cast(b16, I8{emb[row][k * 4 + h * 2], emb[row][k * 4 + h * 2 + 1]});
#pragma unroll
    for (int k = 0; k < KS; k++) c = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, e[k], 0, b[k], 0, c, 0, 0);
    asm volatile("" : : "v"(c));
    int order[M], best[M];
#pragma unroll
    for (int v = 0; v < M; v++) {
      const float x = base[v] + c[v];
      if (slot[v] >= 0) a.cache[((size_t)slot[v] * S + s) * V + tok] = x;
      order[v] = mine[v] ? ordered(x * scale[v] + noise[v]) : (int)0x80000000;
      best[v] = order[v];
    }
#pragma unroll
    for (int d = 8; d; d >>= 1)
#pragma unroll
      for (int v = 0; v < M; v++) { const int o = __shfl_xor(best[v], d, 32); best[v] = o > best[v] ? o : best[v]; }
#pragma unroll
    for (int v = 0; v < M; v++) {
      const unsigned same = (__ballot(order[v] == best[v]) >> (h * 16)) & 0xffff;
      if (mine[v] && q == __ffs(same) - 1) part[v * 2 + h][wv] = word(order[v], 0, a.rank * V + tok);
    }
    meet();
    SLOW_WAVE(s);
    if (t < n) {
      u64 m = part[t][0];
#pragma unroll
      for (int i = 1; i < NW; i++) m = larger(m, part[t][i]);
      store_dev(a.slots + t * G + place(g), m | (u64)(tag_at(stored, s) << 18));
    }
    if (s + 1 < S)
#pragma unroll
      for (int v = 0; v < M; v++) if (mine[v]) {
        const int next = (v * 2 + h) * S + s + 1;
        base[v] = a.base[(size_t)next * V + tok];
        pos[v] = a.pos[next];
      }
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
    if (t < n * W) {
      const unsigned tag = tag_at(polled, s);
      const u64 *p = peer[a.rank] + s * R * W + t;
      u64 m;
      while (tag_of(m = load_sys(p)) != tag) patience.wait();
      got[t] = m;
    }
    meet();
    if (t < n * KP) {
      const int r = t / KP, k = t % KP;
      u64 m = got[r * W];
#pragma unroll
      for (int i = 1; i < W; i++) m = larger(m, got[r * W + i]);
      const unsigned id = id_of(m);
      if (r == lead && k == 0) a.out[r * a.out_stride + s] = id;
      if (s + 1 < S) emb[r][k] = (i4)a.w1[(size_t)id * KP + k];
    }
    meet();
  }
  if (t == 0 && __hip_atomic_fetch_add(a.left, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == G - 1) {
    __hip_atomic_store(a.left, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    for (int r = 0; r < n; r++) __hip_atomic_fetch_add(a.epoch + r, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}
#define E(M) extern "C" __global__ __launch_bounds__(NT) void markov##M(Args a) { markov<M>(a); }
E(1) E(2) E(4) E(8)
"""


def source(steps: int, many: bool) -> str:
    text = _DECLARATIONS
    reqs = MANY_REQS if many else MAX_REQS
    changes = [("STEPS", str(steps)), ("R = 16,", f"R = {reqs},")]
    if many:
        changes.append(("NT = 512, NW = 16,", f"NT = {_MANY_THREADS}, NW = {_MANY_THREADS // 32},"))
    for old, new in changes:
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text + (_MANY if many else _KERNEL)


def map_peers(size: int, cpu_group, device: torch.device) -> torch.Tensor:
    hip = _hip()
    rank = dist.get_rank(cpu_group)
    world = dist.get_world_size(cpu_group)
    ptr = ctypes.c_void_p()
    rc = hip.hipExtMallocWithFlags(ctypes.byref(ptr), size, _UNCACHED)
    _check(rc, "mailbox allocation")
    _check(hip.hipMemsetD32(ptr, 0, size // 4), "mailbox reset")
    torch.cuda.synchronize(device)
    handle = _IpcHandle()
    _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "IPC handle")
    raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
    addrs = []
    for r, src in enumerate(sorted(dist.get_process_group_ranks(cpu_group))):
        box = [raw if r == rank else None]
        dist.broadcast_object_list(box, src=src, group=cpu_group, device="cpu")
        if r == rank:
            addrs.append(ptr.value)
            continue
        peer, p = _IpcHandle(), ctypes.c_void_p()
        ctypes.memmove(ctypes.addressof(peer), box[0], ctypes.sizeof(peer))
        _check(hip.hipIpcOpenMemHandle(ctypes.byref(p), peer, 1), "IPC open")
        addrs.append(p.value)
    assert len(addrs) == world
    return torch.tensor(addrs, dtype=torch.int64, device=device)


def map_tensor(x: torch.Tensor, cpu_group, device: torch.device) -> torch.Tensor:
    """The addresses of every rank's `x`, readable here (collective)."""
    hip = _hip()
    p, z = ctypes.c_void_p, ctypes.c_size_t
    start, size = p(), z()
    hip.hipMemGetAddressRange.argtypes = [ctypes.POINTER(p), ctypes.POINTER(z), p]
    rc = hip.hipMemGetAddressRange(ctypes.byref(start), ctypes.byref(size), x.data_ptr())
    _check(rc, "address range")
    handle = _IpcHandle()
    _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), start), "IPC handle")
    raw = ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))
    mine = (raw, x.data_ptr() - start.value)
    rank, addrs = dist.get_rank(cpu_group), []
    for r, src in enumerate(sorted(dist.get_process_group_ranks(cpu_group))):
        box = [mine if r == rank else None]
        dist.broadcast_object_list(box, src=src, group=cpu_group, device="cpu")
        if r == rank:
            addrs.append(x.data_ptr())
            continue
        peer, at = _IpcHandle(), p()
        ctypes.memmove(ctypes.addressof(peer), box[0][0], ctypes.sizeof(peer))
        _check(hip.hipIpcOpenMemHandle(ctypes.byref(at), peer, 1), "IPC open")
        addrs.append(at.value + box[0][1])
    return torch.tensor(addrs, dtype=torch.int64, device=device)


@functools.cache
def function(source: str, name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(source)), name)
    rc = hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode())
    _check(rc, f"kernel {name}")
    return fn


def launch(
    fn,
    args: bytes,
    groups: int,
    threads: int,
    device: torch.device,
    beside: bool = False,
) -> None:
    """`beside`: no barrier in front of the launch (hipExtAnyOrderLaunch)."""
    assert len(args) % 8 == 0, "pad the arguments to the size of the struct"
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    if beside:
        from .window_attention_gfx1250 import _launcher

        grid = (groups * threads, 1, 1, threads, 1, 1)
        rc = _launcher()(
            fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, 1
        )
    else:
        rc = _hip().hipModuleLaunchKernel(
            fn, groups, 1, 1, threads, 1, 1, 0, stream, None, ctypes.addressof(extra)
        )
    _check(rc, "launch")


def pack(w: torch.Tensor) -> torch.Tensor:
    """`w` [N, K] in the order the kernel's waves load it; same bytes, same shape."""
    n, k = w.shape
    v = w.view(n // 16, 16, k // 32, 2, 2, 8)
    return v.permute(0, 2, 4, 3, 1, 5).contiguous().view(n, k)


class MarkovChain:
    """One rank's side of the chain, created collectively."""

    def __init__(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        steps: int,
        cpu_group,
        device,
        many: bool = False,
    ) -> None:
        self.rank, self.device, self.steps = dist.get_rank(cpu_group), device, steps
        assert dist.get_world_size(cpu_group) == WORLD
        assert steps >= 2
        assert steps * MANY_REQS <= _THREADS
        assert w1.dtype == w2.dtype == torch.bfloat16 and w1.is_contiguous()
        assert w1.shape[1] == w2.shape[1] == RANK
        self.w1 = w1
        start = self.rank * VOCAB_SHARD
        self.w2 = pack(w2[start : start + VOCAB_SHARD])
        self.max_reqs = MANY_REQS if many else MAX_REQS
        self.threads = _MANY_THREADS if many else _THREADS
        self.peers = map_peers(steps * self.max_reqs * WORLD * 8, cpu_group, device)
        new = functools.partial(torch.zeros, device=device)
        self.slots = new(self.max_reqs, GROUPS, dtype=torch.int64)
        self.counts = new(self.max_reqs + 32, dtype=torch.int32)
        names = {2 * m: f"markov{m}" for m in (1, 2, 4, 8)}
        names = {MANY_REQS: "markov_many"} if many else names
        text = source(steps, many)
        self.fns = {m: function(text, name, device.index) for m, name in names.items()}
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def __call__(
        self,
        base: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_stride: int,
        slot: torch.Tensor,
        pos: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        cache: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        n = base.shape[0] // self.steps
        assert 0 < n <= self.max_reqs
        assert base.shape == (n * self.steps, VOCAB_SHARD) and base.is_contiguous()
        assert cache.shape[1:] == (self.steps, VOCAB_SHARD) and cache.is_contiguous()
        assert base.dtype == cache.dtype == temperature.dtype == torch.float32
        assert input_ids.dtype == torch.int32
        assert all(x.dtype == torch.int64 for x in (slot, pos, seeds, out))
        epoch = self.counts.data_ptr()
        tensors = (base, self.w1, self.w2, input_ids, slot, pos, temperature, seeds)
        args = struct.pack(
            "<14Q4i",
            *(x.data_ptr() for x in (*tensors, cache, out, self.peers, self.slots)),
            epoch,
            epoch + (self.max_reqs + 16) * 4,
            anchor_stride,
            out.stride(0),
            self.rank,
            n,
        )
        fn = next(self.fns[m] for m in sorted(self.fns) if n <= m)
        launch(fn, args, GROUPS, self.threads, self.device)
