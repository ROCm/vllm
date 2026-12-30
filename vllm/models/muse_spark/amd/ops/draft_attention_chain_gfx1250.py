# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention half of a DFlash2 block for 33 to 128 rows: QKV product, attention and output product
in launches that overlap; the convolution in front of them for up to 384 rows."""

import ctypes
import functools
import itertools
import struct

import torch

from vllm.models.ergo.amd.ops import attention_products_gfx1250 as ergo
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip

from ..stages import tag_set
from . import draft_products_gfx1250 as few
from .draft_exchange_gfx1250 import SEND_ROWS

COLUMNS, INNER, H = few.COLUMNS, few.INNER, few.H
MAX_ROWS = 128
_ENTER = 128
WIDE_ROWS = 3 * MAX_ROWS
_KERNELS = ("enter_many", "qkv_many", "output_many")

_SOURCE = ergo._SOURCE[: ergo._SOURCE.index("#define KERNEL")] + SEND_ROWS + r"""
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
#define APART() __builtin_amdgcn_sched_barrier(0)
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)
constexpr int TILE = 16 * PITCH, HALF = ST / 2;
__device__ __forceinline__ void take(b16 (&x)[HALF], const i4 *tile, int half) {
  const int l = threadIdx.x % 32;
  const i4 *at = &tile[l % 16 * PITCH + half * HALF * 4 + l / 16 * 2];
#pragma unroll
  for (int s = 0; s < HALF; s++) x[s] = __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[s * 4]), __builtin_bit_cast(b8, at[s * 4 + 1])});
}
template <int CT> __device__ __forceinline__ void add(f8 (&acc)[CT], const b16 (&w)[CT][ST], const b16 (&x)[HALF], int half) {
  APART();
#pragma unroll
  for (int s = 0; s < HALF; s++)
#pragma unroll
    for (int c = 0; c < CT; c++) acc[c] = MMA(w[c][half * HALF + s], x[s], acc[c]);
#pragma unroll
  for (int c = 0; c < CT; c++) asm volatile("" : "+v"(acc[c]));
  APART();
}
template <int CT> __device__ __forceinline__ void put(i4 *to, const f8 (&acc)[CT]) {
  const int l = threadIdx.x % 32;
  f4 *at = (f4 *)&to[l % 16 * (CT * 4 + 1) + l / 16 * 2];
#pragma unroll
  for (int c = 0; c < CT; c++) at[c * 4] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]}, at[c * 4 + 1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
}
__device__ __forceinline__ f4 pairs(f4 (&s)[NW]) {
#pragma unroll
  for (int n = NW / 2; n; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
  return s[0];
}

constexpr int AHEAD = 3, ROWS_ROOM = NW * AHEAD * TILE;
template <int CT> constexpr int SUMS_ROOM = NW * 16 * (CT * 4 + 1);
template <int CT, bool MARKED, class F> __device__ __forceinline__ void row_tiles(i4 *room, const b16 (&w)[CT][ST], const char *slice, long row_bytes, int rows, F finish) {
  const int l = threadIdx.x % 32, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), n = (rows + 15) / 16;
  i4 *const mine = room + wv * AHEAD * TILE;
  auto sums = [&](int i) { return room + ROWS_ROOM + (i & 1) * SUMS_ROOM<CT>; };
  auto tile = [&](int i) { return (const i4 *)mine + i % AHEAD * TILE; };
  auto load = [&](int i) {
    const char *row = slice + (size_t)i * 16 * row_bytes;
    const int left = rows - i * 16;
#pragma unroll
    for (int half = 0; half < 16; half += 8) {
      li4 *to[8];
#pragma unroll
      for (int r = 0; r < 8; r++) to[r] = (li4 *)&mine[i % AHEAD * TILE + (half + r) * PITCH + l];
      asm volatile("" : "+v"(to[0]), "+v"(to[1]), "+v"(to[2]), "+v"(to[3]), "+v"(to[4]), "+v"(to[5]), "+v"(to[6]), "+v"(to[7]));
#pragma unroll
      for (int r = 0; r < 8; r++) {
        asm volatile("" : "+s"(row));
        __builtin_amdgcn_global_load_async_to_lds_b128(&((gi4 *)row)[(unsigned)l], to[r], 0, BULK);
        if (half + r + 1 < left) row += row_bytes;
      }
    }
  };
  auto arrived = [&](int i) {
    const int behind = n - 1 - i;
    if (behind >= 2) __builtin_amdgcn_s_wait_asynccnt(32);
    else if (behind == 1) __builtin_amdgcn_s_wait_asynccnt(16);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
  };
  Deadline wait;
  auto operands = [&](b16 (&x)[HALF], int i, int half) __attribute__((always_inline)) {
    take(x, tile(i), half);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if constexpr (MARKED)
#pragma clang loop unroll(disable)
      for (;;) {
        unsigned top = 0;
#pragma unroll
        for (int s = 0; s < HALF; s++) {
          const U4 v = __builtin_bit_cast(U4, x[s]);
#pragma unroll
          for (int e = 0; e < 4; e++) top = max(top, max(v.a[e], v.b[e]));
        }
        if (!__ballot(top == MARK)) break;
        wait.check();
        load(i);
        __builtin_amdgcn_s_wait_asynccnt(0);
        asm volatile("" : : : "memory");
        take(x, tile(i), half);
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
      }
  };
#pragma clang loop unroll(disable)
  for (int i = 0; i < AHEAD && i < n; i++) load(i);
  b16 x[2][HALF];
  arrived(0);
  operands(x[0], 0, 0), operands(x[1], 0, 1);
  if (AHEAD < n) load(AHEAD);
#pragma clang loop unroll(disable)
  for (int i = 0; i < n; i++) {
    f8 acc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) acc[c] = f8{};
    const bool more = i + 1 < n;
    add<CT>(acc, w, x[0], 0);
    if (more) arrived(i + 1), operands(x[0], i + 1, 0);
    add<CT>(acc, w, x[1], 1);
    if (more) operands(x[1], i + 1, 1);
    if (i) __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    put<CT>(sums(i) + wv * (16 * (CT * 4 + 1)), acc);
    if (i) finish(i - 1, (const i4 *)sums(i - 1));
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (i + 1 + AHEAD < n) load(i + 1 + AHEAD);
    __builtin_amdgcn_s_barrier_signal(-1);
  }
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("" : : : "memory");
  finish(n - 1, (const i4 *)sums(n - 1));
}
template <int CT> __device__ __forceinline__ void waves_of(f4 (&s)[NW], const i4 *sums, int row, int piece) {
#pragma unroll
  for (int v = 0; v < NW; v++) s[v] = __builtin_bit_cast(f4, sums[(v * 16 + row) * (CT * 4 + 1) + piece]);
}

template <int CT, class C> __device__ inline void load_columns(C column, long row, i4 *mine, b16 (&b)[CT][ST]) {
  static_assert(CT <= 4);
  const int l = threadIdx.x % 32;
#pragma unroll
  for (int c = 0; c < CT; c++) {
    const char *from = column(c);
#pragma unroll
    for (int i = 0; i < 16; i++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(from + i * row + l * 16), (li4 *)&mine[(c * 16 + i) * PITCH + l], 0, 0);
  }
#pragma unroll
  for (int c = 0; c < CT; c++) {
    if (CT - c == 4) __builtin_amdgcn_s_wait_asynccnt(48);
    else if (CT - c == 3) __builtin_amdgcn_s_wait_asynccnt(32);
    else if (CT - c == 2) __builtin_amdgcn_s_wait_asynccnt(16);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
    b16 half[HALF];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      take(half, mine + c * TILE, k);
#pragma unroll
      for (int s = 0; s < HALF; s++) b[c][k * HALF + s] = half[s];
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
  }
}
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline u4 get16(const char *p) { return __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)p, __ATOMIC_RELAXED, "agent")); }

struct EnterManyArgs { const char *x, *w; const f4 *table; char *y, *coefs, *parts; unsigned *mail, *tags; const unsigned *gate; int number, rows, need, of_block, of_row, of_tap; };
KERNEL void enter_many(EnterManyArgs p) {
  PREFETCH_CODE(qkv_many);
  constexpr int CT = 4, K = 8192, MOST = 128, LDS = ROWS_ROOM + 2 * SUMS_ROOM<CT>;
  static_assert(LDS >= NW * CT * TILE);
  __shared__ i4 room[LDS];
  __shared__ f4 coef[MOST / 4][16];
  const int t = threadIdx.x, l = t % 32, q = l % 16, wv = __builtin_amdgcn_readfirstlane(t / 32);
  const int id = by_chiplet(blockIdx.x), part = id % 4, block = id / 4, rows = p.rows, each = (rows + 3) / 4;
  const size_t k0 = part * KS + wv * KC;
  b16 w[CT][ST];
  load_columns<CT>([&](int c) { return p.w + ((size_t)(c * 512 + block * 16) * K + k0) * 2; }, K * 2, &room[wv * CT * TILE], w);
  lds_meet();
  if (p.gate) {
    if (t < rows) {
      Deadline wait;
#pragma clang loop unroll(disable)
      while (tag_load(p.gate + t * 32) != (unsigned)p.need) wait.check();
    }
    lds_meet();
  }
  auto sums_of = [&](int k, int row, int piece) { return p.parts + ((size_t)(block * 4 + k) * MOST + row) * 256 + piece * 16; };
  const int two = wv * 2 + l / 16;
  row_tiles<CT, false>(room, w, p.x + k0 * 2, K * 2, rows, [&](int i, const i4 *sums) __attribute__((always_inline)) {
    f4 s[NW];
    waves_of<CT>(s, sums, two, q);
    const f4 sum = pairs(s);
    if (i * 16 + two < rows) asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(sums_of(part, i * 16 + two, q)), "v"(sum) : "memory");
  });
  const int u = t % 32, mine = part * each;
  const char *const own = p.x + (size_t)block * 512 + u * 16;
  constexpr int LAPS = MOST / 4 * 32 / NT;
  u4 a[LAPS], b[LAPS];
#pragma unroll
  for (int i = 0; i < LAPS; i++) {
    const int row = min(mine + i * 8 + t / 32, rows - 1);
    a[i] = get16(own + (size_t)row * (K * 2)), b[i] = get16(own + (size_t)(row % 8 ? row - 1 : row) * (K * 2));
  }
  const f4 *const at = p.table + block * 64 + u * 2;
  const f4 t0 = at[0], t1 = at[1], u0 = at[K / 4], u1 = at[K / 4 + 1];
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  lds_meet();
  if (t == 0) tag_store(p.mail + id * 32, p.number);
  if (t < 4) {
    Deadline wait;
#pragma clang loop unroll(disable)
    while (tag_load(p.mail + (block * 4 + t) * 32) != (unsigned)p.number) wait.check();
  }
  lds_meet();
  f4 v[2][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int k = 0; k < 4; k++) v[i][k] = __builtin_bit_cast(f4, get16(sums_of(k, min(mine + i * 16 + t / 16, rows - 1), t % 16)));
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const f4 s = (v[i][0] + v[i][1]) + (v[i][2] + v[i][3]);
    coef[i * 16 + t / 16][t % 16] = f4{bf(s.x), bf(s.y), bf(s.z), bf(s.w)};
  }
  lds_meet();
  float c0[LAPS], c1[LAPS];
#pragma unroll
  for (int i = 0; i < LAPS; i++) {
    const float *c = (const float *)coef[i * 8 + t / 32] + u / 2;
    c0[i] = c[0], c1[i] = c[16];
  }
  const float base[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w}, prev[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int i = 0; i < LAPS; i++) {
    const int row = mine + i * 8 + t / 32;
    const float back = row % 8 ? 1.f : 0.f;
    u4 out;
#pragma unroll
    for (int e = 0; e < 4; e++)
      out[e] = pack((base[2 * e] + c0[i]) * lo(a[i][e]) + back * (prev[2 * e] + c1[i]) * lo(b[i][e]), (base[2 * e + 1] + c0[i]) * hi(a[i][e]) + back * (prev[2 * e + 1] + c1[i]) * hi(b[i][e]));
    if (row < min(mine + each, rows)) asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p.y + (size_t)row * (K * 2) + block * 512 + u * 16), "v"(out) : "memory");
  }
  if (const int row = mine + t / 4; t < each * 4 && row < rows) {
    const float *c = (const float *)coef[t / 4] + 32 + t % 4 * 8;
    const u4 out{pack(c[0], c[1]), pack(c[2], c[3]), pack(c[4], c[5]), pack(c[6], c[7])};
    asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p.coefs + (size_t)block * p.of_block + (size_t)row * p.of_row + t % 4 / 2 * p.of_tap + t % 2 * 16), "v"(out) : "memory");
  }
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  lds_meet();
  if (t == 0) tag_store(p.tags + id * 32, p.number);
}

struct QkvManyArgs { const char *x, *w; float *sums, *other; const unsigned *gate; char *other_out, *ends; int rows, need; };
KERNEL void qkv_many(QkvManyArgs p) {
  PREFETCH_CODE(output_many);
  constexpr int CT = 5, COLS = CT * 16, ALL = 2560, K = 8192, LDS = ROWS_ROOM + 2 * SUMS_ROOM<CT>;
  static_assert(LDS >= NW * ROOM && LDS * 16 <= 320 * 1024);
  __shared__ i4 room[LDS];
  const int t = threadIdx.x, l = t % 32, wv = __builtin_amdgcn_readfirstlane(t / 32);
  const int id = by_chiplet(blockIdx.x), at = id / 8, side = id >> 2 & 1, part = id % 4;
  const int block = at < 13 ? side * 13 + at : (int)((side ? 0x1f1e1bu : 0x1d1c1au) >> (at - 13) * 8 & 31);
  const size_t k0 = part * KS + wv * KC, place = (size_t)part * ROWS * ALL + block * COLS;
  b16 w[CT][ST];
  load_weights<CT>(p.w + ((size_t)block * COLS * K + k0) * 2, K * 2, &room[wv * ROOM], w);
  lds_meet();
  if (t < 32) {
    Deadline wait;
#pragma clang loop unroll(disable)
    while ((int)(tag_load(p.gate + (part * 32 + t) * 32) - (unsigned)p.need) < 0) wait.check();
  }
  lds_meet();
  const int rows = p.rows;
  if (l < COLS / 4)
#pragma clang loop unroll(disable)
    for (int r = wv; r < rows; r += NW) *(u4 *)(p.other + place + (size_t)r * ALL + l * 4) = u4{MARK, MARK, MARK, MARK};
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * NW + wv; i < rows * (KS * 2 / 512); i += 32 * 4 * NW)
    ((u4 *)(p.other_out + (size_t)i * 512))[l] = u4{MARK, MARK, MARK, MARK};
  if (const int i = blockIdx.x * NW + wv; i < 256) ((u4 *)(p.ends + (size_t)i * 512))[l] = u4{MARK, MARK, MARK, MARK};
  row_tiles<CT, false>(room, w, p.x + k0 * 2, K * 2, rows, [&](int i, const i4 *sums) __attribute__((always_inline)) {
    if (!i) asm volatile("s_wait_storecnt 0x0" : : : "memory");
    if (l >= COLS / 4) return;
    f4 s[2][NW];
#pragma unroll
    for (int two = 0; two < 2; two++) waves_of<CT>(s[two], sums, wv + two * NW, l);
#pragma unroll
    for (int two = 0; two < 2; two++) {
      const int r = i * 16 + wv + two * NW;
      const f4 sum = pairs(s[two]);
      if (r < rows) asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p.sums + place + (size_t)r * ALL + l * 4), "v"(sum) : "memory");
    }
  });
}

struct OutManyArgs { const char *x, *w; const int *real; char *const *box; const f4 *table; const char *coefs; const unsigned *gate; int rows, me, block, group, row, tap, need; };
KERNEL void output_many(OutManyArgs p) {
  PREFETCH_CODE(code_end);
  constexpr int CT = 4, TILES = 8, LDS = ROWS_ROOM + 2 * SUMS_ROOM<CT>;
  static_assert(LDS >= NW * ROOM && LDS * 16 + TILES * NT * 12 <= 320 * 1024);
  __shared__ i4 room[LDS];
  __shared__ __align__(16) u2 done[TILES][NT];
  __shared__ unsigned both[TILES][NT];
  const int t = threadIdx.x, l = t % 32, q = l % 16, wv = __builtin_amdgcn_readfirstlane(t / 32);
  const int g = by_chiplet(blockIdx.x);
  b16 w[CT][ST];
  load_weights<CT>(p.w + ((size_t)g * 64 * KS + wv * KC) * 2, KS * 2, &room[wv * ROOM], w);
  const int real = __builtin_amdgcn_readfirstlane(*p.real), rows = p.rows, two = wv * 2 + l / 16;
  char *box[4];
#pragma unroll
  for (int d = 0; d < 4; d++) box[d] = p.box[d];
  const f4 t0 = p.table[g * 16 + q], t1 = p.table[H_ / 4 + g * 16 + q];
  if (p.gate && !t)
    for (Deadline wait; tag_load(p.gate + g % rows * 32) != (unsigned)p.need;) wait.check();
  if (!wv && real > 0) {
    const char *line = p.x + (size_t)(g % real) * (KS * 2) + g / real % NW * (KC * 2) + l * 16;
    Deadline wait;
#pragma clang loop unroll(disable)
    for (;;) {
      const u4 v = __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)line, __ATOMIC_RELAXED, "agent"));
      if (!__ballot(marked(v.xy) || marked(v.zw))) break;
      wait.check();
    }
  }
  lds_meet();
  unsigned short c[TILES][2];
#pragma unroll
  for (int i = 0; i < TILES; i++) {
    const char *co = p.coefs + (size_t)(g / 4) * p.block + g % 4 * p.group + (size_t)min(i * 16 + two, rows - 1) * p.row + q / 4 * 2;
    c[i][0] = __scoped_atomic_load_n((const unsigned short *)co, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    c[i][1] = __scoped_atomic_load_n((const unsigned short *)(co + p.tap), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  }
#pragma unroll
  for (int i = 0; i < TILES; i++) both[i][t] = c[i][0] | (unsigned)c[i][1] << 16;
  if (real > 0) row_tiles<CT, true>(room, w, p.x + wv * (KC * 2), KS * 2, real, [&](int i, const i4 *sums) __attribute__((always_inline)) {
    const bool first = two % 8 == 0;
    f4 s[2][NW];
    waves_of<CT>(s[0], sums, two, q), waves_of<CT>(s[1], sums, first ? two : two - 1, q);
    const unsigned co = both[i][t];
    const f4 a = pairs(s[0]), b = pairs(s[1]);
    const float c0 = lo(co), c1 = hi(co), back = first ? 0.f : 1.f;
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) v[e] = (t0[e] + c0) * a[e] + back * (t1[e] + c1) * b[e];
    done[i][t] = u2{min(pack(v[0], v[1]), ~1u), min(pack(v[2], v[3]), ~1u)};
  });
#pragma unroll
  for (int i = 0; i < TILES; i++)
    if (i * 16 + two >= real) done[i][t] = u2{0, 0};
  lds_to_stores(done[0] + wv * 32);
#pragma unroll
  for (int i = 0; i < TILES; i += 2) {
    const int r = (i + l / 16) * 16 + wv * 2 + q / 8;
    if (i * 16 >= rows) break;
    if (r < rows) send16(box, p.me, r, g * 128 + q % 8 * 16, &done[i + l / 16][wv * 32 + q * 2]);
  }
  sent_all();
}
CODE_END
"""
_SOURCE = _SOURCE.replace("H_ / 4", str(H // 4))


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class DraftAttentionChain(few.DraftProducts):

    MAX_ROWS = MAX_ROWS

    def __init__(self, comm, device: torch.device) -> None:
        super().__init__(comm, device)
        for name in _KERNELS:
            _function(name, device.index)
        new = functools.partial(torch.zeros, device=device)
        self.x = new(MAX_ROWS, H, dtype=torch.bfloat16)
        self.coefs = new(H // 256, MAX_ROWS, 2, 16, dtype=torch.bfloat16)
        self.matrix = new(MAX_ROWS, 2048, dtype=torch.bfloat16)
        self.parts = new(_ENTER, MAX_ROWS, 64, dtype=torch.float32)
        self.mail, self.tags = (tag_set(device, _ENTER * 32) for _ in range(2))
        self.numbers = itertools.count(1)
        self.wide_x = new(WIDE_ROWS, H, dtype=torch.bfloat16)
        self.wide_coefs = new(2, WIDE_ROWS, 2048, dtype=torch.bfloat16)
        self.wide_parts = [torch.zeros_like(self.parts) for _ in range(WIDE_ROWS // MAX_ROWS)]
        self.wide_turn = 0

    def enter(
        self, x: torch.Tensor, project: torch.Tensor, before: torch.Tensor, barrier: bool, matrix=False
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, int]]:
        assert 0 < x.shape[0] <= MAX_ROWS and x.is_contiguous() and x.dtype == torch.bfloat16
        number = next(self.numbers)
        gate, need = (0, 0) if barrier else self.comm.gate(x)
        self.comm.keep(x)
        coefs, at, steps = self.coefs, 0, (8192, 64, 32)
        if matrix:
            coefs, at, steps = self.matrix[: x.shape[0]], 2048, (32, 4096, 1024)
        tensors = (self.parts, self.mail, self.tags)
        pointers = [t.data_ptr() for t in (x, project, before, self.x)]
        pointers += [coefs.data_ptr() + at, *(t.data_ptr() for t in tensors), gate]
        args = struct.pack("<9Q6i", *pointers, number, x.shape[0], need, *steps)
        self._launch("enter_many", args, _ENTER, bool(gate))
        return self.x[: x.shape[0]], coefs, (self.tags, number)

    def enter_wide(
        self, x: torch.Tensor, project: torch.Tensor, before: torch.Tensor, barrier: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = x.shape[0]
        assert MAX_ROWS < rows <= WIDE_ROWS and rows % 8 == 0
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        gate, need = (0, 0) if barrier else self.comm.gate(x)
        self.comm.keep(x)
        self.wide_turn = 1 - self.wide_turn
        coefs = self.wide_coefs[self.wide_turn][:rows]
        each = -(-rows // (8 * -(-rows // MAX_ROWS))) * 8
        for i, first in enumerate(range(0, rows, each)):
            n = min(each, rows - first)
            number = next(self.numbers)
            pointers = [x.data_ptr() + first * 2 * H, project.data_ptr(), before.data_ptr()]
            pointers += [self.wide_x.data_ptr() + first * 2 * H]
            pointers += [coefs.data_ptr() + first * 4096 + 2048, self.wide_parts[i].data_ptr()]
            pointers += [self.mail.data_ptr() + i * 4, self.tags.data_ptr() + i * 4]
            pointers += [gate + first * 128 if gate else 0]
            args = struct.pack("<9Q6i", *pointers, number, n, need, 32, 4096, 1024)
            self._launch("enter_many", args, _ENTER, bool(gate) or i > 0)
        return self.wide_x[:rows], coefs

    def _launch(self, name: str, args: bytes, groups: int, *more) -> None:
        if name not in _KERNELS:
            return super()._launch(name, args, groups, *more)
        beside = more[0] if more else True
        assert len(args) % 8 == 0
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        grid = (groups * ergo._THREADS, 1, 1, ergo._THREADS, 1, 1)
        fn, params = _function(name, self.device.index), ctypes.addressof(extra)
        rc = few._launcher()(fn, *grid, 0, stream, None, params, None, None, int(beside))
        _check(rc, name)

    def qkv(self, x: torch.Tensor, weight: torch.Tensor, gate: tuple) -> torch.Tensor:
        if self.rows <= few.MAX_ROWS:
            return super().qkv(x, weight, gate)
        e = self.turn = 1 - self.turn
        tensors = (x, weight, self.sums[e], self.sums[1 - e], gate[0])
        tensors += (self.outputs[1 - e], self.ends[1 - e])
        args = struct.pack("<7Q2i", *(t.data_ptr() for t in tensors), self.rows, gate[1])
        self._launch("qkv_many", args, few._GROUPS)
        return self.sums[e]

    def output(self, weight, table, coefs, real: torch.Tensor, emptied=(0, 0)) -> None:
        if self.rows <= few.MAX_ROWS:
            return super().output(weight, table, coefs, real, emptied)
        pointers = (self.outputs[self.turn].data_ptr(), weight.data_ptr(), real.data_ptr())
        steps = {
            3: (4096, 1024, 16, 8),
            4: (8192, 8, 64, 32),
        }[coefs.dim()]
        pointers += (self.comm.outbox(0), table.data_ptr(), coefs.data_ptr())
        numbers = (self.rows, self.comm.rank, *steps, emptied[1])
        args = struct.pack("<7Q7i4x", *pointers, emptied[0], *numbers)
        self._launch("output_many", args, H // 64)
