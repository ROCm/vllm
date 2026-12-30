# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft's context for up to 512 rows: from the target's states to K and V in the caches of
the draft's five layers."""

import ctypes
import functools
import itertools
import struct

import torch

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import _launcher

from ..stages import tag_set
from .draft_half_gfx1250 import STREAM, tiles
from .draft_wide_gfx1250 import FORMS, MAX_GROUPS
from .draft_wide_gfx1250 import _function as wide_function

H = 8192
OWN = 2048
TAPS = 5
MAX_ROWS = 64
KV = 2560
assert FORMS["context"][0] == FORMS["qkv"][0] and FORMS["context"][2] == FORMS["qkv"][2]
COLUMNS, PARTS = FORMS["qkv"][0] * 16, FORMS["qkv"][2]

_SOURCE = (
    STREAM
    + r"""
constexpr int WORLD = 4, OWN = 2048, TAPS = 5, HEAD = 128;
__device__ inline unsigned rounded(float a, float b) {
  const auto r = [](float f) { const unsigned u = __builtin_bit_cast(unsigned, f); return (u + 0x7fffu + (u >> 16 & 1u)) >> 16; };
  return r(a) | r(b) << 16;
}
struct GatherArgs { const f4 *tap[TAPS]; u2 *out; unsigned *tags; int number; };
extern "C" __global__ __launch_bounds__(512) void context_gather(GatherArgs p) {
  constexpr int N = H / 4 / 512;
  const int t = threadIdx.x;
  const size_t row = (size_t)blockIdx.x * (H / 4);
  f4 x[TAPS][N];
#pragma unroll
  for (int i = 0; i < TAPS; i++)
#pragma unroll
    for (int k = 0; k < N; k++) x[i][k] = p.tap[i][row + k * 512 + t];
#pragma unroll
  for (int i = 0; i < TAPS; i++)
#pragma unroll
    for (int k = 0; k < N; k++) {
      const f4 v = x[i][k];
      p.out[row * TAPS + i * (H / 4) + k * 512 + t] = u2{rounded(v.x, v.y), rounded(v.z, v.w)};
    }
  if (p.tags) done(p.tags, p.number);
}

extern "C" __global__ __launch_bounds__(512) void context_gather_one(const f4 *tap, u2 *out, unsigned *tags, int number) {
  constexpr int N = H / 4 / 512;
  const size_t row = blockIdx.x;
#pragma unroll
  for (int k = 0; k < N; k++) {
    const f4 v = tap[row * (H / 4) + k * 512 + threadIdx.x];
    out[row * TAPS * (H / 4) + k * 512 + threadIdx.x] = u2{rounded(v.x, v.y), rounded(v.z, v.w)};
  }
  done(tags, number);
}

struct PartArgs { const char *x, *w; char *sums; const unsigned *gate; unsigned *tags; int need, number, rows; };
template <int RT> __device__ inline void parts(const PartArgs &p) {
  __shared__ __align__(16) i4 room[room_of<4, RT, RT == 4 ? 2 : 3, 1>()];
  const int t = threadIdx.x, l = t % 32, wv = uni(t / 32), g = blockIdx.x, tap = g / 32, first = g % 32 * 64;
  stream<4, RT, H, RT == 4 ? 1 : 3, RT == 4 ? 2 : 3, 1, TAPS * H * 2, TAPS * H * 2>(p.x + tap * (H * 2), p.rows, room,
      [&](int i) { return p.w + (size_t)(first + i) * (TAPS * H * 2) + tap * (H * 2); }, [&](int) { await_rows(p.gate, p.need, p.rows); }, [] {});
#pragma unroll
  for (int i = 0; i < RT; i++) {
    const int r = i * 16 + wv * 2 + l / 16;
    if (r < p.rows) *(f4 *)(p.sums + ((size_t)(tap * MAXR + r) * OWN + first) * 4 + l % 16 * 16) = total<4, RT, NW>(room, 0, r, l % 16);
  }
  done(p.tags, p.number);
}
KERNEL void context_parts_1(PartArgs p) { PREFETCH_CODE(context_parts_2); parts<1>(p); }
KERNEL void context_parts_2(PartArgs p) { PREFETCH_CODE(context_parts_4); parts<2>(p); }
KERNEL void context_parts_4(PartArgs p) { PREFETCH_CODE(context_send); parts<4>(p); }

__device__ inline f4 fresh(const char *p) {
  const auto part = [&](int i) { return __builtin_bit_cast(float2, __scoped_atomic_load_n((const unsigned long *)(p + i), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)); };
  const float2 a = part(0), b = part(8);
  return f4{a.x, a.y, b.x, b.y};
}
constexpr int BLOCK_W = BLOCK_WIDE, PARTS_W = PARTS_WIDE;
struct SendArgs { const char *sums; const unsigned *before; char *const *box; int need, rows, me; };
template <bool WIDE> __device__ inline void send(const SendArgs &p) {
  constexpr int TILES = WIDE ? 8 : MAXR / 16;
  const int t = threadIdx.x, l = t % 32, wv = uni(t / 32), others = (WORLD - 1) * (OWN / 64), g = blockIdx.x;
  const bool own = g >= others;
  const int column = ((own ? p.me * (OWN / 64) + g - others : g + (g >= p.me * (OWN / 64) ? OWN / 64 : 0))) * 64;
  char *box[4];
#pragma unroll
  for (int d = 0; d < 4; d++) box[d] = p.box[d];
  if (own) {
    if (wv == 0) {
      Deadline wait;
      if constexpr (WIDE) {
        const int from = (g - others) * 64 / BLOCK_W, to = ((g - others) * 64 + 63) / BLOCK_W;
#pragma clang loop unroll(disable)
        while (__ballot(from + l / 8 <= to && tag_load(p.before + ((from + l / 8) * PARTS_W + l % 8) * 32) != (unsigned)p.need)) wait.check();
      } else
#pragma clang loop unroll(disable)
      while (__ballot(l < TAPS && tag_load(p.before + (l * 32 + g - others) * 32) != (unsigned)p.need)) wait.check();
    }
    meet();
  }
  u2 out[TILES];
#pragma unroll
  for (int i = 0; i < TILES; i++) {
    const int r = i * 16 + wv * 2 + l / 16;
    if constexpr (WIDE) {
      const char *at = p.sums + ((size_t)min(r, p.rows - 1) * OWN + (g - others) * 64 + l % 16 * 4) * 2;
      const u2 v = own ? __builtin_bit_cast(u2, __scoped_atomic_load_n((const unsigned long *)at, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)) : u2{0, 0};
      out[i] = u2{min(v.x, ~1u), min(v.y, ~1u)};
      continue;
    }
    float s[4] = {0, 0, 0, 0};
    if (own && r < p.rows)
#pragma unroll
      for (int k = 0; k < TAPS; k++) {
        const f4 v = fresh(p.sums + ((size_t)(k * MAXR + r) * OWN + (g - others) * 64) * 4 + l % 16 * 16);
        s[0] += v.x, s[1] += v.y, s[2] += v.z, s[3] += v.w;
      }
    out[i] = u2{min(pack(s[0], s[1]), ~1u), min(pack(s[2], s[3]), ~1u)};
  }
#pragma unroll
  for (int i = 0; i < TILES; i++) {
    const int r = i * 16 + wv * 2 + l / 16;
    if (r >= p.rows) continue;
    const long at = ((long)r * 4 + p.me) * 2 * 16384 + column * 2 + l % 16 * 8;
#pragma unroll
    for (int d = 1; d <= 4; d++)
      asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(box[(p.me + d) % 4] + at), "v"(out[i]) : "memory");
  }
}
extern "C" __global__ __launch_bounds__(NT) void context_send(SendArgs p) { send<false>(p); }
extern "C" __global__ __launch_bounds__(NT) void context_send_wide(SendArgs p) { send<true>(p); }

struct KvArgs { const char *x, *w; char *kv; const unsigned *gate; unsigned *tags; int need, number, rows; };
template <int RT> __device__ inline void keys_values(const KvArgs &p) {
  __shared__ __align__(16) i4 room[NW * ROOM16<RT>];
  __shared__ __align__(16) float sums[NW][RT * 16 * 17];
  const int t = threadIdx.x, g = blockIdx.x;
  columns16<RT>(p.x, p.rows, room, sums, [&](int c) { return p.w + (size_t)(g * 16 + c) * (H * 2); },
                [&]() { await_rows(p.gate, p.need, p.rows); }, [] {});
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int at = i * NT + t, r = at / 8, c = at % 8 * 2;
    if (r >= p.rows) continue;
    float a = 0, b = 0;
#pragma unroll
    for (int v = 0; v < NW; v++) a += sums[v][r * 17 + c], b += sums[v][r * 17 + c + 1];
    *(unsigned *)(p.kv + ((size_t)g * MAXR + r) * 32 + c * 2) = pack(a, b);
  }
  done(p.tags, p.number);
}
KERNEL void context_kv_1(KvArgs p) { PREFETCH_CODE(context_kv_2); keys_values<1>(p); }
KERNEL void context_kv_2(KvArgs p) { PREFETCH_CODE(context_kv_4); keys_values<2>(p); }
KERNEL void context_kv_4(KvArgs p) { PREFETCH_CODE(context_insert); keys_values<4>(p); }

struct InsertArgs {
  const char *kv; const unsigned *before; const long long *pos, *slot;
  const float *weight;
  const char *turn;
  char *cache[5];
  long long block, head, token;
  int need, page, shift; float eps;
  int each;
};
__device__ inline f4 four(const char *p) { const u2 v = *(const u2 *)p; return f4{lo(v.x), hi(v.x), lo(v.y), hi(v.y)}; }
template <bool WIDE, int BLOCK_W = ::BLOCK_W, int PARTS_W = ::PARTS_W> __device__ inline void insert(const InsertArgs &a) {
  const int t = threadIdx.x, wv = uni(t / 32), l = t % 32, row = blockIdx.x, layer = wv / 4, side = wv / 2 % 2, head = wv % 2;
  const long long slot = a.slot[row];
  const f4 w = ((const f4 *)(a.weight + layer * HEAD))[l];
  const char *turn = a.turn + a.pos[row] * HEAD * 2;
  const f4 c = four(turn + l % 16 * 8), n = four(turn + (l % 16 + 16) * 8);
  char *const to = a.cache[layer] + (slot >> a.shift) * a.block + head * a.head + (slot & (a.page - 1)) * a.token + side * HEAD * 2;
  const int first = wv * (HEAD / 16), block = wv * HEAD / BLOCK_W;
  const int waits = WIDE ? (wv * HEAD + HEAD - 1) / BLOCK_W - block + 1 : HEAD / 16;
  Deadline wait;
#pragma clang loop unroll(disable)
  while (__ballot(l < waits && tag_load(a.before + (WIDE ? (block + l) * PARTS_W + row / a.each : first + l) * 32) != (unsigned)a.need)) wait.check();
  if (slot < 0) return;
  const u2 raw = __builtin_bit_cast(u2, __scoped_atomic_load_n((const unsigned long *)(a.kv + (WIDE ? ((size_t)row * (20 * HEAD) + wv * HEAD + l * 4) * 2 : ((size_t)(first + l / 4) * MAXR + row) * 32 + l % 4 * 8)), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
  u2 out = raw;
  if (side == 0) {
    float v[4] = {lo(raw.x), hi(raw.x), lo(raw.y), hi(raw.y)};
    float s = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
    for (int d = 16; d; d >>= 1) s += __shfl_xor(s, d, 32);
    const float r = __builtin_amdgcn_rsqf(s / HEAD + a.eps);
    v[0] *= r * w.x, v[1] *= r * w.y, v[2] *= r * w.z, v[3] *= r * w.w;
    const float cs[4] = {c.x, c.y, c.z, c.w}, sn[4] = {n.x, n.y, n.z, n.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float o = __shfl_xor(v[i], 16, 32);
      v[i] = l < 16 ? v[i] * cs[i] - o * sn[i] : v[i] * cs[i] + o * sn[i];
    }
    out = u2{pack(v[0], v[1]), pack(v[2], v[3])};
  }
  ((u2 *)to)[l] = out;
}
extern "C" __global__ __launch_bounds__(640) void context_insert(InsertArgs a) { insert<false>(a); }
extern "C" __global__ __launch_bounds__(640) void context_insert_wide(InsertArgs a) { insert<true>(a); }
extern "C" __global__ __launch_bounds__(640) void context_insert_many(InsertArgs a) { insert<true, 128, 4>(a); }

struct OutArgs { const char *own; const unsigned *before; char *const *box; int need, rows, me, each; long long first; };
extern "C" __global__ __launch_bounds__(NT) void context_out(OutArgs p) {
  const int t = threadIdx.x, l = t % 32, wv = uni(t / 32), g = blockIdx.x;
  char *box[WORLD];
#pragma unroll
  for (int d = 0; d < WORLD; d++) box[d] = p.box[d];
  if (wv == 0) {
    Deadline wait;
#pragma clang loop unroll(disable)
    while (__ballot(l < 4 && l * p.each < p.rows && tag_load(p.before + (g / 2 * 4 + l) * 32) != (unsigned)p.need)) wait.check();
  }
  meet();
  u2 out[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = min(i * 16 + wv * 2 + l / 16, p.rows - 1);
    const u2 v = __builtin_bit_cast(u2, __scoped_atomic_load_n((const unsigned long *)(p.own + ((size_t)r * OWN + g * 64 + l % 16 * 4) * 2), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    out[i] = u2{min(v.x, ~1u), min(v.y, ~1u)};
  }
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = i * 16 + wv * 2 + l / 16;
    if (r >= p.rows) continue;
    const long long at = ((p.first + r) * H + p.me * OWN + g * 64 + l % 16 * 4) * 2;
#pragma unroll
    for (int d = 1; d <= WORLD; d++)
      asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(box[(p.me + d) % WORLD] + at), "v"(out[i]) : "memory");
  }
}
typedef unsigned u4 __attribute__((ext_vector_type(4)));
struct RowArgs { char *box; const f4 *weight; char *rows; unsigned *tags; int number; float eps; };
extern "C" __global__ __launch_bounds__(512) void context_rows(RowArgs p) {
  __shared__ float part[16];
  const int t = threadIdx.x, row = blockIdx.x;
  char *const at = p.box + (size_t)row * H * 2 + t * 16;
  u4 v[2];
  Deadline wait;
#pragma clang loop unroll(disable)
  for (;;) {
#pragma unroll
    for (int i = 0; i < 2; i++) asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS" : "=&v"(v[i]) : "v"(at + i * 8192) : "memory");
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
    unsigned top = 0;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      asm volatile("" : "+v"(v[i]));
      top = max(max(top, max(v[i].x, v[i].y)), max(v[i].z, v[i].w));
    }
    if (!__ballot(top == ~0u)) break;
    wait.check();
  }
  float x[16], s = 0;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const unsigned u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int k = 0; k < 4; k++) x[i * 8 + k * 2] = lo(u[k]), x[i * 8 + k * 2 + 1] = hi(u[k]);
  }
#pragma unroll
  for (int k = 0; k < 16; k++) s += x[k] * x[k];
#pragma unroll
  for (int d = 16; d; d >>= 1) s += __shfl_xor(s, d, 32);
  if (t % 32 == 0) part[t / 32] = s;
  meet();
  s = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) s += part[i];
  const float r = __builtin_amdgcn_rsqf(s / H + p.eps);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const f4 a = p.weight[(i * 512 + t) * 2], b = p.weight[(i * 512 + t) * 2 + 1];
    const float *y = x + i * 8;
    *(u4 *)(p.rows + (size_t)row * H * 2 + t * 16 + i * 8192) = u4{pack(y[0] * r * a.x, y[1] * r * a.y), pack(y[2] * r * a.z, y[3] * r * a.w), pack(y[4] * r * b.x, y[5] * r * b.y), pack(y[6] * r * b.z, y[7] * r * b.w)};
    *(u4 *)(at + i * 8192) = u4{~0u, ~0u, ~0u, ~0u};
  }
  done(p.tags, p.number);
}
CODE_END
"""
).replace("BLOCK_WIDE", str(COLUMNS)).replace("PARTS_WIDE", str(PARTS))


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class ContextChain:
    """The five launches and the buffers between them."""

    def __init__(self, comm, device: torch.device, wide=None) -> None:
        self.comm, self.device, self.wide = comm, device, wide
        self.max_rows = rows = MAX_ROWS if wide is None else wide.ROWS[-1]
        self.sums = torch.zeros(TAPS, MAX_ROWS, OWN, dtype=torch.float32, device=device)
        self.kv = torch.zeros(KV // 16, MAX_ROWS, 16, dtype=torch.bfloat16, device=device)
        groups = 0 if wide is None else MAX_GROUPS
        self.tags_rows = tag_set(device, rows * 32)
        self.tags_sums = tag_set(device, max(TAPS * 32, groups) * 32)
        self.tags_kv = tag_set(device, max(KV // 16, groups) * 32)
        if wide is not None:
            self.own = torch.zeros(rows, OWN, dtype=torch.bfloat16, device=device)
            self.kv_wide = torch.zeros(rows, KV, dtype=torch.bfloat16, device=device)
        self.none = torch.zeros(rows, H, dtype=torch.float32, device=device)
        self.rest = torch.zeros_like(self.none)
        self.rows = torch.zeros(rows, H, dtype=torch.bfloat16, device=device)
        self.numbers = itertools.count(1)
        kinds = (f"context_{x}_{n}" for x in ("parts", "kv") for n in (1, 2, 4))
        ends = (f"context_{x}{w}" for x in ("send", "insert") for w in ("", "_wide"))
        for name in (*kinds, "context_gather", "context_gather_one", *ends, "context_insert_many", "context_out", "context_rows"):
            _function(name, device.index)

    @staticmethod
    def takes(fc: torch.Tensor, kv: torch.Tensor, layers: int) -> bool:
        return (
            fc.shape == (OWN, TAPS * H)
            and kv.shape == (KV, H)
            and all(w.dtype == torch.bfloat16 and w.is_contiguous() for w in (fc, kv))
            and layers == KV // 512
        )

    def _launch(self, name, args: bytes, groups: int, threads: int, beside: bool) -> None:
        assert len(args) % 8 == 0
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        grid = (groups * threads, 1, 1, threads, 1, 1)
        fn, params = _function(name, self.device.index), ctypes.addressof(extra)
        rc = _launcher()(fn, *grid, 0, stream, None, params, None, None, int(beside))
        _check(rc, name)

    def gather(self, taps: list[torch.Tensor], out: torch.Tensor) -> int:
        n, tagged = out.shape[0], out.shape[0] <= self.max_rows
        assert len(taps) == TAPS and out.shape[1] == TAPS * H and out.is_contiguous()
        assert out.dtype == torch.bfloat16
        for x in taps:
            assert x.shape == (n, H) and x.dtype == torch.float32 and x.is_contiguous()
        number = next(self.numbers) if tagged else 0
        address = [x.data_ptr() for x in (*taps, out)]
        address.append(self.tags_rows.data_ptr() if tagged else 0)
        args = struct.pack("<7Qi4x", *address, number)
        self._launch("context_gather", args, n, 512, True)
        return number

    def project(self, states: torch.Tensor, fc: torch.Tensor, gathered: int = 0) -> int:
        n, number = states.shape[0], next(self.numbers)
        assert 0 < n <= self.max_rows and n % 8 == 0
        assert states.dtype == torch.bfloat16 and states.is_contiguous()
        self.comm.keep(states)
        gate = self.tags_rows.data_ptr() if gathered else 0
        if n > MAX_ROWS:
            done = self.tags_sums.data_ptr(), number
            self.wide.beside("context", states, fc, self.own[:n], (gate, gathered), done)
            return number
        address = [t.data_ptr() for t in (states, fc, self.sums)]
        address += [gate, self.tags_sums.data_ptr()]
        args = struct.pack("<5Q3i4x", *address, gathered, number, n)
        self._launch(f"context_parts_{tiles(n)}", args, TAPS * 32, 256, bool(gathered))
        return number

    def store(
        self, projected, kv, norm, k_norms, turn, positions, slots, caches, eps, box=None
    ) -> None:
        n, comm = positions.shape[0], self.comm
        assert slots.shape[0] == n
        assert positions.dtype == slots.dtype == torch.int64
        assert positions.is_contiguous() and slots.is_contiguous()
        first, second = projected, next(self.numbers)
        comm.keep(positions, slots)
        wide = n > MAX_ROWS
        ending, each = "_wide" if wide else "", -(-n // PARTS)
        address = [(self.own if wide else self.sums).data_ptr(), self.tags_sums.data_ptr()]
        box = comm.context_box() if box is None else box
        args = struct.pack("<3Q3i4x", *address, box, first, n, comm.rank)
        self._launch(f"context_send{ending}", args, H // 64, 256, True)
        into = (self.rest[:n], self.rows[:n])
        rows = comm.receive(self.none[:n], norm, eps, 0, box, into)[1]
        gate, need = comm.gate(rows)
        if wide:
            done = self.tags_kv.data_ptr(), second
            self.wide.beside("qkv", rows, kv, self.kv_wide[:n], (gate, need), done)
        else:
            address = [rows.data_ptr(), kv.data_ptr(), self.kv.data_ptr(), gate]
            args = struct.pack("<5Q3i4x", *address, self.tags_kv.data_ptr(), need, second, n)
            self._launch(f"context_kv_{tiles(n)}", args, KV // 16, 256, True)
        c = caches[0]
        page = c.shape[2]
        written = self.kv_wide if wide else self.kv
        tensors = (written, self.tags_kv, positions, slots, k_norms, turn, *caches)
        args = struct.pack(
            "<11Q3q3ifi4x",
            *(t.data_ptr() for t in tensors),
            *(2 * s for s in c.stride()[:3]),
            *(second, page, page.bit_length() - 1),
            eps,
            each,
        )
        self._launch(f"context_insert{ending}", args, n, 640, True)

    def __call__(
        self, states, fc, kv, norm, k_norms, turn, positions, slots, caches, eps, box=None
    ) -> None:
        weights = (kv, norm, k_norms, turn)
        projected = self.project(states, fc)
        self.store(projected, *weights, positions, slots, caches, eps, box)


class ContextByState:
    """The context of 129 to 512 rows."""

    BLOCK, MOST = 128, 512
    STATE, KEYS, PARTS = 64, 80, 4
    max_rows = MOST

    def __init__(self, chain: ContextChain, fc: torch.Tensor, cpu_group) -> None:
        self.chain, self.device, self.fc, self.comm = chain, chain.device, fc, chain.comm
        device, most, blocks = self.device, self.MOST, self.MOST // self.BLOCK
        self.sums = torch.zeros(most, OWN, dtype=torch.float32, device=device)
        self.own = torch.zeros(most, OWN, dtype=torch.bfloat16, device=device)
        self.rows = torch.zeros(most, H, dtype=torch.bfloat16, device=device)
        self.kv = torch.zeros(most, KV, dtype=torch.bfloat16, device=device)
        self.partial = torch.empty(blocks, self.KEYS * 2**14, dtype=torch.float32, device=device)
        self.mail = tag_set(device, blocks, self.KEYS * self.PARTS * 32)
        self.tags_state, self.tags_rows = (tag_set(device, most * 32) for _ in range(2))
        self.tags_own = tag_set(device, blocks, self.STATE * 32)
        self.tags_kv = tag_set(device, blocks, self.KEYS * 32)
        box = self.comm._mailboxes(2 * most * H * 2, cpu_group)
        self.boxes = (box, box + most * H * 2)
        self.mine = [int(b[self.comm.rank]) for b in self.boxes]
        for r in (5, 6, 8):
            for name in (f"state_{r}_part", f"kv_{r}_beside"):
                wide_function(name, device.index)

    def blocks(self, rows: int) -> range:
        return range(-(-rows // self.BLOCK))

    def _of(self, block: int, rows: int) -> tuple[int, int]:
        first = block * self.BLOCK
        assert 0 <= first < rows <= self.MOST
        return first, min(rows - first, self.BLOCK)

    def _product(self, name: str, rows: int, args: bytes, groups: int, beside: bool) -> None:
        buf, size = ctypes.create_string_buffer(args, len(args)), ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        fn = wide_function(name.format(next(r for r in (5, 6, 8) if rows <= r * 16)), self.device.index)
        grid = (groups * 128, 1, 1, 128, 1, 1)
        _check(_launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(beside)), name)

    def gather(self, state: torch.Tensor, k: int, staging: torch.Tensor) -> int:
        n, number = state.shape[0], next(self.chain.numbers)
        assert state.shape == (n, H) and state.dtype == torch.float32 and state.is_contiguous()
        assert staging.shape == (n, TAPS * H) and staging.dtype == torch.bfloat16
        out = staging.data_ptr() + k * H * 2
        args = struct.pack("<3Qi4x", state.data_ptr(), out, self.tags_state.data_ptr(), number)
        self.chain._launch("context_gather_one", args, n, 512, True)
        return number

    def part(self, k: int, block: int, staging: torch.Tensor, gathered: int = 0, beside: bool = True) -> int:
        first, rows = self._of(block, staging.shape[0])
        number, last = next(self.chain.numbers), k == TAPS - 1
        sums = self.sums[first:].data_ptr()
        y = self.own[first:].data_ptr() if last else sums
        x = staging.data_ptr() + (first * TAPS + k) * H * 2
        shared = self.partial[block].data_ptr(), self.mail[block].data_ptr()
        args = struct.pack("<5Q4i", x, self.fc.data_ptr() + k * H * 2, y, *shared, rows, OWN, number, self.STATE)
        gate = self.tags_state[first * 32 :].data_ptr() if gathered else 0
        args += struct.pack("<2Q2i", gate, self.tags_own[block].data_ptr(), gathered, number)
        args += struct.pack("<Q2i", sums if k else 0, int(last), 0)
        self._product("state_{}_part", rows, args, self.STATE, beside)
        return number

    def store(self, made: list[int], kv, norm, k_norms, turn, positions, slots, caches, eps, recorded=None) -> None:
        n, chain = positions.shape[0], self.chain
        assert len(made) == len(self.blocks(n)) and slots.shape[0] == n
        assert positions.dtype == slots.dtype == torch.int64
        assert positions.is_contiguous() and slots.is_contiguous()
        self.comm.keep(positions, slots)
        if recorded is None:
            recorded = torch.cuda.is_current_stream_capturing()
        box = self.boxes[recorded]
        for block in self.blocks(n):
            first, rows = self._of(block, n)
            args = struct.pack("<3Q4iq", self.own[first:].data_ptr(), self.tags_own[block].data_ptr(), box.data_ptr(), made[block], rows, self.comm.rank, -(-rows // self.PARTS), first)
            chain._launch("context_out", args, OWN // 64, 256, True)
        there = next(chain.numbers)
        args = struct.pack("<4Qif", self.mine[recorded], norm.data_ptr(), self.rows.data_ptr(), self.tags_rows.data_ptr(), there, eps)
        chain._launch("context_rows", args, n, 512, True)
        page = caches[0].shape[2]
        for block in self.blocks(n):
            first, rows = self._of(block, n)
            number, y = next(chain.numbers), self.kv[first:].data_ptr()
            shared = self.partial[block].data_ptr(), self.mail[block].data_ptr()
            args = struct.pack("<5Q4i", self.rows[first:].data_ptr(), kv.data_ptr(), y, *shared, rows, KV, number, self.KEYS)
            args += struct.pack("<2Q2i", self.tags_rows[first * 32 :].data_ptr(), self.tags_kv[block].data_ptr(), there, number)
            self._product("kv_{}_beside", rows, args, self.KEYS, True)
            tensors = (positions[first:], slots[first:], k_norms, turn, *caches)
            args = struct.pack(
                "<11Q3q3ifi4x",
                *(y, self.tags_kv[block].data_ptr(), *(t.data_ptr() for t in tensors)),
                *(2 * s for s in caches[0].stride()[:3]),
                *(number, page, page.bit_length() - 1),
                eps,
                -(-rows // self.PARTS),
            )
            chain._launch("context_insert_many", args, rows, 640, True)

    def __call__(self, states, kv, norm, k_norms, turn, positions, slots, caches, eps, recorded=None) -> None:
        self.comm.keep(states)
        made = []
        for k in range(TAPS):
            made = [self.part(k, b, states, beside=b > 0) for b in self.blocks(states.shape[0])]
        self.store(made, kv, norm, k_norms, turn, positions, slots, caches, eps, recorded)
