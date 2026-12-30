# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two BF16 matrices of the shared expert for 33 to 448 rows, in tiles of 16 rows that start
when their rows are complete."""

import ctypes
import functools
import struct

import torch

from .attention_products_gfx1250 import _SOURCE as _PRODUCTS
from .boundary_gfx1250 import _check, _hip, compile_hip
from .gemm_gfx1250 import MAX_ROWS as SMALL_ROWS
from .gemm_gfx1250 import DecodeGemm
from .window_attention_gfx1250 import _launcher

MAX_ROWS = 448
_COLUMNS = 64
_THREADS = 256

_SOURCE = _PRODUCTS[: _PRODUCTS.index("#define KERNEL")] + r"""
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
#ifndef AHEAD_TILES
#define AHEAD_TILES 3
#endif
template <int CT> struct Room {
  static constexpr int TILE = 16 * PITCH, SP = CT * 4 + 1, ROWS = AHEAD_TILES * TILE, SUMS = 2 * 16 * SP;
  static constexpr int ALL = NW * (ROWS + SUMS);
  static_assert((NW - 1) * SUMS * 16 < 65536);
};
template <int CT, class Store> __device__ inline void tiles(i4 *room, const char *weights_at, long column_bytes, const char *rows_at, long row_bytes, int rows, const unsigned *gate, int need, Store store) {
  using R = Room<CT>;
  const int t = threadIdx.x, l = t % 32, wv = __builtin_amdgcn_readfirstlane(t / 32), q = l % 16, h = l / 16;
  i4 *const mine = room + wv * R::ROWS, *const sums = room + NW * R::ROWS;
  const int n = (rows + 15) / 16;
  constexpr int COUNT = 16;
  static_assert(KC == 256 && (AHEAD_TILES - 1) * COUNT < 64 && AHEAD_TILES <= CT);
  auto load = [&](int at) {
    const bool weights = at < CT;
    const char *from = weights ? weights_at : rows_at;
    const long bytes = weights ? column_bytes : row_bytes;
    const int first = (weights ? at : at - CT) * 16, last = weights ? CT * 16 : rows;
    if (gate && at == CT) {
      Deadline wait;
#pragma clang loop unroll(disable)
      for (int row = wv * 32 + l; row < rows; row += NT)
#pragma clang loop unroll(disable)
        while (tag_load(gate + row * 32) != (unsigned)need) wait.check();
      lds_meet();
    }
    const char *row = from + first * bytes;
    auto rows16 = [&](auto more) __attribute__((always_inline)) {
#pragma unroll
      for (int half = 0; half < 16; half += 8) {
        li4 *to[8];
#pragma unroll
        for (int r = 0; r < 8; r++) to[r] = (li4 *)&mine[at % AHEAD_TILES * R::TILE + (half + r) * PITCH + l];
        asm volatile("" : "+v"(to[0]), "+v"(to[1]), "+v"(to[2]), "+v"(to[3]), "+v"(to[4]), "+v"(to[5]), "+v"(to[6]), "+v"(to[7]));
#pragma unroll
        for (int r = 0; r < 8; r++) {
          asm volatile("" : "+s"(row));
          __builtin_amdgcn_global_load_async_to_lds_b128(&((gi4 *)row)[(unsigned)l], to[r], 0, BULK);
          if (more(half + r)) row += bytes;
        }
      }
    };
    if (first + 16 <= last) rows16([](int) { return true; });
    else rows16([&](int r) { return first + r + 1 < last; });
  };
  auto tile_at = [&](int at) { return (const li4 *)&mine[at % AHEAD_TILES * R::TILE + q * PITCH + h * 2]; };
  auto take = [&](b16 (&x)[ST], const li4 *tile) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
      const li4 *from = &tile[s * 4];
      x[s] = __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, from[0]), __builtin_bit_cast(b8, from[1])});
    }
  };
  auto arrived = [&](int at) {
    const int behind = CT + n - 1 - at;
    if (behind >= AHEAD_TILES - 1) __builtin_amdgcn_s_wait_asynccnt((AHEAD_TILES - 1) * COUNT);
    else if (behind == 1) __builtin_amdgcn_s_wait_asynccnt(COUNT);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
  };
  b16 w[CT][ST];
#pragma unroll
  for (int at = 0; at < AHEAD_TILES; at++) load(at);
#pragma unroll
  for (int c = 0; c < CT; c++) {
    arrived(c);
    take(w[c], tile_at(c));
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (c + AHEAD_TILES < CT + n) load(c + AHEAD_TILES);
  }
  static_assert(CT * 4 == 16 && NW == 8);
  const int two = wv + h * NW;
  auto sums_at = [&](int i) { return (const li4 *)&sums[((i & 1) * 16 + two) * R::SP + q]; };
  auto read_sums = [&](f4 (&part)[NW], const li4 *at) {
#pragma unroll
    for (int v = 0; v < NW; v++) part[v] = __builtin_bit_cast(f4, at[v * R::SUMS]);
  };
  auto finish = [&](f4 (&part)[NW], int i) {
#pragma unroll
    for (int k = NW / 2; k; k >>= 1)
#pragma unroll
      for (int v = 0; v < k; v++) part[v] = part[2 * v] + part[2 * v + 1];
    store(min(i * 16 + two, rows - 1), q * 4, part[0]);
  };
  b16 x[2][ST];
  arrived(CT);
  take(x[0], tile_at(CT));
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  if (AHEAD_TILES < n) load(CT + AHEAD_TILES);
  auto step = [&](int i, b16 (&now)[ST], b16 (&then)[ST]) __attribute__((always_inline)) {
    const li4 *before = sums_at(i ? i - 1 : 0), *next = tile_at(CT + (i + 1 < n ? i + 1 : i));
    li4 *own = (li4 *)&sums[wv * R::SUMS + ((i & 1) * 16 + q) * R::SP + h * 2];
    asm volatile("" : "+v"(before), "+v"(next), "+v"(own));
    if (i + 1 < n) arrived(CT + i + 1);
    take(then, next);
    f8 acc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) {
      acc[c] = f8{};
#pragma unroll
      for (int s = 0; s < ST; s++) acc[c] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, w[c][s], 0, now[s], 0, acc[c], 0, 0);
    }
    f4 part[NW];
    if (i) __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    read_sums(part, before);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
#pragma unroll
    for (int c = 0; c < CT; c++) {
      own[c * 4] = __builtin_bit_cast(i4, f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]});
      own[c * 4 + 1] = __builtin_bit_cast(i4, f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]});
    }
    if (i) finish(part, i - 1);
    if (i + 1 + AHEAD_TILES < n) load(CT + i + 1 + AHEAD_TILES);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
  };
#pragma clang loop unroll(disable)
  for (int i = 0;;) {
    step(i, x[0], x[1]);
    if (++i == n) break;
    step(i, x[1], x[0]);
    if (++i == n) break;
  }
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("" : : : "memory");
  f4 part[NW];
  read_sums(part, sums_at(n - 1));
  finish(part, n - 1);
}
struct TileArgs { const char *x, *w; void *y; int rows, cols; };
KERNEL void row_tiles(TileArgs p) {
  constexpr int CT = 4, COLS = CT * 16;
  __shared__ i4 room[Room<CT>::ALL];
  const int t = threadIdx.x, wv = __builtin_amdgcn_readfirstlane(t / 32), first = blockIdx.x * COLS;
  tiles<CT>(room, p.w + ((size_t)first * KS + wv * KC) * 2, KS * 2, p.x + wv * KC * 2, KS * 2, p.rows, nullptr, 0, [&](int row, int at, f4 s) {
    *(u2 *)((unsigned short *)p.y + (size_t)row * p.cols + first + at) = u2{pack(s.x, s.y), pack(s.z, s.w)};
  });
}
KERNEL void qkv_tiles(QkvArgs p) {
  PREFETCH_CODE(up_parts);
  constexpr int CT = 4, COLS = CT * 16, K = 8192;
  __shared__ i4 room[Room<CT>::ALL];
  const int t = threadIdx.x, l = t % 32, wv = __builtin_amdgcn_readfirstlane(t / 32);
  const int part = blockIdx.x % 4, block = blockIdx.x / 4;
  const size_t place = (size_t)part * ROWS * p.cols + block * COLS, k0 = part * KS + wv * KC;
  if (l < COLS / 4)
#pragma clang loop unroll(disable)
    for (int r = wv; r < p.rows; r += NW) *(u4 *)(p.other + place + (size_t)r * p.cols + l * 4) = u4{MARK, MARK, MARK, MARK};
  if (p.out)
#pragma clang loop unroll(disable)
    for (int i = *p.real * (KS * 2 / 512) + blockIdx.x * NW + wv; i < p.rows * (KS * 2 / 512); i += p.cols / COLS * 4 * NW)
      ((u4 *)(p.out + (size_t)i * 512))[l] = u4{0, 0, 0, 0};
  float *const to = p.sums + place;
  tiles<CT>(room, p.w + ((size_t)block * COLS * K + k0) * 2, K * 2, p.x + k0 * 2, K * 2, p.rows, p.gate, p.need, [&](int row, int at, f4 s) {
    asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(to + (size_t)row * p.cols + at), "v"(s) : "memory");
  });
}
struct PartArgs { const char *x, *w; float *parts; const unsigned *gate; int rows, cols, need; };
KERNEL void up_parts(PartArgs p) {
  PREFETCH_CODE(up_sum);
  constexpr int CT = 4, COLS = CT * 16, K = 8192;
  __shared__ i4 room[Room<CT>::ALL];
  const int t = threadIdx.x, wv = __builtin_amdgcn_readfirstlane(t / 32);
  const int id = blockIdx.x, part = id % 4;
  const size_t first = id / 4 * COLS, k0 = part * KS + wv * KC;
  float *const to = p.parts + (size_t)part * p.rows * p.cols + first;
  tiles<CT>(room, p.w + (first * K + k0) * 2, K * 2, p.x + k0 * 2, K * 2, p.rows, p.gate, p.need, [&](int row, int at, f4 s) {
    *(f4 *)(to + (size_t)row * p.cols + at) = s;
  });
}
struct SumArgs { const float *parts; unsigned short *y; int rows, cols; };
extern "C" __global__ __launch_bounds__(512) void up_sum(SumArgs p) {
  PREFETCH_CODE(code_end);
  const size_t part = (size_t)p.rows * p.cols, at = (size_t)blockIdx.x * p.cols + threadIdx.x * 4;
  f4 v[4];
#pragma unroll
  for (int q = 0; q < 4; q++) v[q] = *(const f4 *)(p.parts + q * part + at);
  const f4 s = (v[0] + v[1]) + (v[2] + v[3]);
  auto act = [](float f) { return f > 0 ? f * f : 0.f; };
  *(u2 *)(p.y + at) = u2{pack(act(s.x), act(s.y)), pack(act(s.z), act(s.w))};
}
CODE_END
"""


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def _launch(
    name: str, args: bytes, groups: int, threads: int, device: torch.device, beside: bool
) -> None:
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * threads, 1, 1, threads, 1, 1)
    fn = _function(name, device.index)
    rc = _launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(beside))
    _check(rc, name)


def prepare_qkv(device: torch.device) -> None:
    _function("qkv_tiles", device.index)


def launch_qkv(args: bytes, columns: int, device: torch.device, beside: bool) -> None:
    assert columns % _COLUMNS == 0
    _launch("qkv_tiles", args, columns // _COLUMNS * 4, _THREADS, device, beside)


def product(
    x: torch.Tensor, w: torch.Tensor, y: torch.Tensor | None = None, beside: bool = False
) -> torch.Tensor:
    """`y = x @ w.T`."""
    (rows, inner), columns = x.shape, w.shape[0]
    if y is None:
        y = torch.empty(rows, columns, dtype=torch.bfloat16, device=x.device)
    assert inner == w.shape[1] == 2048 and columns % _COLUMNS == 0
    assert y.shape == (rows, columns)
    assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in (x, w, y))
    args = struct.pack("<3Q2i", x.data_ptr(), w.data_ptr(), y.data_ptr(), rows, columns)
    _launch("row_tiles", args, columns // _COLUMNS, _THREADS, x.device, beside)
    return y


class SharedDown(DecodeGemm):
    """`DecodeGemm` for the shared experts' second matrix, up to `MAX_ROWS` rows."""

    def __init__(self, weight: torch.Tensor, comm) -> None:
        super().__init__(weight, comm, MAX_ROWS)
        _function("row_tiles", weight.device.index)

    @staticmethod
    def takes(weight: torch.Tensor) -> bool:
        return (
            DecodeGemm.takes(weight)
            and weight.shape[1] == 2048
            and weight.shape[0] % _COLUMNS == 0
            and weight.is_contiguous()
        )

    def __call__(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if x.shape[0] <= SMALL_ROWS:
            return super().__call__(x, **kwargs)
        return product(x, self.weight, **kwargs)


class SharedUp:

    MIN_ROWS, MAX_ROWS = SMALL_ROWS + 1, MAX_ROWS
    PARTS = 4

    def __init__(self, weight: torch.Tensor, comm) -> None:
        self.weight, self.comm = weight.data, comm
        for name in ("up_parts", "up_sum"):
            _function(name, weight.device.index)

    @staticmethod
    def takes(weight: torch.Tensor) -> bool:
        return (
            DecodeGemm.takes(weight)
            and weight.shape == (2048, 8192)
            and weight.is_contiguous()
        )

    def serves(self, x: torch.Tensor) -> bool:
        return (
            self.MIN_ROWS <= x.shape[0] <= self.MAX_ROWS
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )

    def parts(self, x: torch.Tensor) -> torch.Tensor:
        rows, columns = x.shape[0], self.weight.shape[0]
        parts = torch.empty(self.PARTS, rows, columns, device=x.device)
        gate = self.comm.gate_of(x)
        tags, need = (None, 0) if gate is None else gate[:2]
        pointers = (0 if t is None else t.data_ptr() for t in (x, self.weight, parts, tags))
        args = struct.pack("<4Q3i4x", *pointers, rows, columns, need)
        groups = columns // _COLUMNS * self.PARTS
        _launch("up_parts", args, groups, _THREADS, x.device, gate is not None)
        return parts

    def empty(self, parts: torch.Tensor, rows: int) -> torch.Tensor:
        return parts.new_empty(rows, parts.shape[2], dtype=torch.bfloat16)

    def add(self, parts: torch.Tensor, y: torch.Tensor, beside: bool = True) -> None:
        _, rows, columns = parts.shape
        assert y.shape == (rows, columns) and y.is_contiguous() and y.dtype == torch.bfloat16
        args = struct.pack("<2Q2i", parts.data_ptr(), y.data_ptr(), rows, columns)
        _launch("up_sum", args, rows, 2 * _THREADS, y.device, beside)
