# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QKV and pooler for 25 to 128 rows in MXFP8: a workgroup has 144 or 128 columns and 1,024
inputs, partial sums are added across eight workgroups."""

import functools

import torch

from ..stages import Rows
from . import dense_fp8_gfx1250 as dense
from .dense_fp8_gfx1250 import COLUMN_GROUPS, INPUTS, PARTS, _address

_HEAD = dense._SOURCE[: dense._SOURCE.index("// Where a workgroup's sums lie")]
_SOURCE = (
    _HEAD
    + r"""
__device__ __forceinline__ int tag_at(int cg, int part) { return (cg / 8 * PARTS + part) * 64 + cg % 8; }
template <int CT>
__device__ __forceinline__ void many(const char *x, const char *xs, const char *w, const char *ws, char *out, const unsigned *gate, const int *real, unsigned *done, int rows, int need, int number) {
  constexpr int STEPS = KP / 128, HALF = KP / 32, RP = HALF + 1, RING = 3, LOADS = 9, KEPT = CT == 9 ? 3 : 2;
  constexpr int SEGMENT = 4096;
  __shared__ v4i store_[SEGMENT + RING * 16 * RP + RING * 32];
  const auto place = [&](int tile, int half, int row) __attribute__((always_inline)) { return store_ + half * SEGMENT + (tile % RING * 16 + row) * RP; };
  const auto scale_at = [&](int tile, int row) __attribute__((always_inline)) { return store_ + SEGMENT + RING * 16 * RP + tile % RING * 32 + row * 2; };
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), q = l & 15, h = l >> 4;
  const int part = blockIdx.x % PARTS, cg = blockIdx.x / PARTS, k0 = part * KP, n = (rows + 15) / 16;
  const int first = wv * 2;
  v16i b[KEPT][STEPS];
  int wk[KEPT][STEPS];
  UNROLL for (int j = 0; j < KEPT; j++) {
    const int block = cg * CT + (j < 2 ? first + j : 8);
    const char *from = w + (size_t)block * (K * 16) + k0 * 16 + l * 16, *scale = ws + (size_t)(block / 2) * K + k0 + (block % 2 * 16 + q) * 4 + h * 128;
    const int swap = (wv & 1) * STEPS / 2;
    UNROLL for (int s = 0; s < STEPS; s += 2) wk[j][s] = *(const gi *)(scale + (s ^ swap) * 128);
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int r = 0; r < 4; r++) {
      const v4i v = *(const gi4 *)(from + (s ^ swap) * 2048 + r * 512);
      UNROLL for (int i = 0; i < 4; i++) b[j][s][r * 4 + i] = v[i];
    }
  }
  const int there = real ? __builtin_amdgcn_readfirstlane(min(rows, *real)) : rows;
  if (gate) {
    Deadline wait;
    _Pragma("clang loop unroll(disable)") for (int row = t; row < there; row += NW * 32)
      while (tag_load(gate + row * 32) != (unsigned)need) wait.check();
    __syncthreads();
  }
  UNROLL for (int j = 0; j < KEPT; j++) UNROLL for (int s = 0; s < STEPS; s += 2) {
    const int both = wk[j][s], swapped = (int)__builtin_amdgcn_permlanex16(both, both, 0x76543210, 0xfedcba98, true, true);
    wk[j][s] = h ? swapped : both, wk[j][s + 1] = h ? both : swapped;
  }
  const auto load = [&](int tile) __attribute__((always_inline)) {
    v4i *const to = place(tile, wv / 2, 0) + wv % 2 * 16 + q;
    const int r0 = tile * 16;
    if (r0 + 16 <= there) {
      const char *from = x + (size_t)(r0 + h) * K + k0 + wv * KW + q * 16;
      UNROLL for (int i = 0; i < 8; i++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(from + i * 2 * K), (li4 *)(to + (i * 2 + h) * RP), 0, BULK);
    } else {
      UNROLL for (int i = 0; i < 8; i++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(x + (size_t)max(min(r0 + i * 2 + h, there - 1), 0) * K + k0 + wv * KW + q * 16), (li4 *)(to + (i * 2 + h) * RP), 0, BULK);
    }
    const int r = wv * 4 + l / 8;
    __builtin_amdgcn_global_load_async_to_lds_b32((gi *)(xs + (size_t)max(min(r0 + r, there - 1), 0) * (K / 32) + k0 / 32 + l % 8 * 4), (__attribute__((address_space(3))) int *)scale_at(tile, r) + l % 8, 0, BULK);
  };
  const auto arrived = [&](int behind) __attribute__((always_inline)) {
    if (behind >= 2) __builtin_amdgcn_s_wait_asynccnt(2 * LOADS);
    else if (behind == 1) __builtin_amdgcn_s_wait_asynccnt(LOADS);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
  };
  v16i a[2][STEPS];
  v4i ak[2][STEPS / 4];
  const auto take = [&](int tile, int p) __attribute__((always_inline)) {
    UNROLL for (int i = 0; i < STEPS / 4; i++) ak[p][i] = ((const li4 *)scale_at(tile, q))[i ^ (wv & 1)];
    UNROLL for (int half = 0; half < 2; half++) {
      const li4 *const row = (const li4 *)place(tile, half ^ (wv & 1), q) + h;
      UNROLL for (int s = 0; s < STEPS / 2; s++) UNROLL for (int i = 0; i < 4; i++) {
        const v4i v = row[s * 8 + i * 2];
        UNROLL for (int e = 0; e < 4; e++) a[p][half * STEPS / 2 + s][i * 4 + e] = v[e];
      }
    }
  };
  char *const to = out + (size_t)(cg * PARTS + part) * n * (CT * 1024) + l * 16;
  const auto put = [&](const f8 &acc, int tile, int block) __attribute__((always_inline)) {
    char *const at = to + ((size_t)tile * CT + block) * 1024;
    *(gf4 *)at = f4{acc[0], acc[1], acc[2], acc[3]};
    *(gf4 *)(at + 512) = f4{acc[4], acc[5], acc[6], acc[7]};
  };
  const auto products = [&](f8 (&acc)[KEPT], int blocks, int p) __attribute__((always_inline)) {
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int j = 0; j < blocks; j++)
      acc[j] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[j][s], 0, a[p][s], 0, s ? acc[j] : f8{}, 0, 0, wk[j][s], 0, 0, ak[p][s / 4][s % 4], 0, 0);
  };
  UNROLL for (int i = 0; i < RING; i++) if (i < n) load(i);
  arrived(min(n, RING) - 1);
  __syncthreads();
  take(0, 0);
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  arrived(n > 2);
  __builtin_amdgcn_s_barrier_signal(-1);
  const auto step = [&](int i, int p) __attribute__((always_inline)) {
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    if (i + RING < n) load(i + RING);
    if (i + 1 < n) take(i + 1, 1 - p);
    f8 acc[KEPT];
    const bool mine = CT == 9 && i % NW == wv;
    if (mine) products(acc, KEPT, p);
    else products(acc, 2, p);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    arrived(i + RING < n);
    __builtin_amdgcn_s_barrier_signal(-1);
    put(acc[0], i, first), put(acc[1], i, first + 1);
    if (mine) put(acc[KEPT - 1], i, 8);
  };
  _Pragma("clang loop unroll(disable)") for (int i = 0; i < n; i += 2) {
    step(i, 0);
    if (i + 1 < n) step(i + 1, 1);
  }
  __builtin_amdgcn_s_barrier_wait(-1);
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  if (!t) tag_store(done + tag_at(cg, part), number);
}
template <int CT>
__device__ __forceinline__ void turn(const char *in, char *y, char *other, const unsigned *done, const int *real, int rows, int sets, int number) {
  constexpr int N = CT * 16 * CGROUPS, LINES = N / 128;
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), q = l & 15, h = l >> 4, n = (rows + 15) / 16;
  const int line = blockIdx.x % LINES, block = line * 8 + wv, cg = block / CT, c = block % CT, there = real ? __builtin_amdgcn_readfirstlane(min(rows, *real)) : rows;
  const size_t part = (size_t)n * (CT * 1024);
  if (other) for (int tile = blockIdx.x / LINES; tile < n; tile += sets)
    if (tile * 16 + q < rows) *(gi4 *)(other + (size_t)(tile * 16 + q) * (N * 2) + block * 32 + h * 16) = v4i{-1, -1, -1, -1};
  if (!wv && l < 2 * PARTS) {
    Deadline wait;
    const int of = (line * 8 + l / PARTS * 7) / CT;
    while (tag_load(done + tag_at(of, l % PARTS)) != (unsigned)number) { __builtin_amdgcn_s_sleep(1); wait.check(); }
  }
  __syncthreads();
  _Pragma("clang loop unroll(disable)") for (int tile = blockIdx.x / LINES; tile < n; tile += sets) {
    const int row = tile * 16 + q;
    const char *from = in + part * (cg * PARTS) + (size_t)tile * (CT * 1024) + c * 1024 + l * 16;
    f4 v[2][PARTS];
    const char *a[PARTS];
    UNROLL for (int p = 0; p < PARTS; p++) a[p] = from + p * part;
    UNROLL for (int p = 0; p < PARTS; p++) UNROLL for (int o = 0; o < 2; o++)
      asm volatile("global_load_b128 %0, %1, off offset:%2 scope:SCOPE_SE" : "=&v"(v[o][p]) : "v"(a[p]), "i"(o * 512) : "memory");
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
    v4i sums;
    UNROLL for (int o = 0; o < 2; o++) {
      UNROLL for (int p = 0; p < PARTS; p++) asm volatile("" : "+v"(v[o][p]));
      const f4 f = ((v[o][0] + v[o][1]) + (v[o][2] + v[o][3])) + ((v[o][4] + v[o][5]) + (v[o][6] + v[o][7]));
      const f4 g = row < there ? f : f4{};
      sums[o * 2] = (int)((unsigned)rnd(g[0]) | (unsigned)rnd(g[1]) << 16), sums[o * 2 + 1] = (int)((unsigned)rnd(g[2]) | (unsigned)rnd(g[3]) << 16);
    }
    if (row < rows) *(gi4 *)(y + (size_t)row * (N * 2) + block * 32 + h * 16) = sums;
  }
}
#define MANY(CT, NEXT)                                                                                                         \
  extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1)))               \
  void dense_many_##CT(const char *x, const char *xs, const char *w, const char *ws, char *out, const unsigned *gate, const int *real, unsigned *done, int rows, int need, int number) { \
    PREFETCH_CODE(dense_turn_##CT);                                                                                            \
    many<CT>(x, xs, w, ws, out, gate, real, done, rows, need, number);                                                         \
  }                                                                                                                            \
  extern "C" __global__ __launch_bounds__(256)                                                                                 \
  void dense_turn_##CT(const char *in, char *y, char *other, const unsigned *done, const int *real, int rows, int sets, int number) { \
    PREFETCH_CODE(NEXT);                                                                                                       \
    turn<CT>(in, y, other, done, real, rows, sets, number);                                                                    \
  }
MANY(9, dense_many_8)
MANY(8, code_end)
CODE_END
"""
)


@functools.cache
def _function(name: str, device: int):
    return dense.load(_SOURCE, name, device)


def many(codes, scales, x: Rows, real=None, keep=None, marks=False) -> Rows:
    rows, columns, device = x.x.shape[0], codes.shape[0], codes.device
    y, other = dense.output(rows, columns, device, marks)
    blocks, n = columns // (16 * COLUMN_GROUPS), -(-rows // 16)
    size = COLUMN_GROUPS * PARTS * n * blocks * 256
    summed = torch.empty(size, dtype=torch.float32, device=device)
    if keep is not None:
        keep(summed)
    tags = _tags(device, columns)
    done, number, beside = tags.tags.data_ptr(), tags.next(), x.tags is not None
    first = x.codes.data_ptr()
    pointers = [_address(t) for t in (codes, scales, summed, x.tags, real)]
    args = first, first + rows * INPUTS, *pointers, done, rows, x.number, number
    groups, launch = COLUMN_GROUPS * PARTS, functools.partial(dense._launch, of=_function)
    launch(f"dense_many_{blocks}", "<8Q3i4x", args, groups, 128, device, beside)
    lines = columns // 128
    sets = min(n, 256 // lines)
    pointers = [_address(t) for t in (summed, y, other)]
    args = *pointers, done, _address(real), rows, sets, number
    groups = lines * sets
    launch(f"dense_turn_{blocks}", "<5Q3i4x", args, groups, 256, device, True)
    return Rows(y, marks=marks)


@functools.cache
def _tags(device: torch.device, columns: int):
    return dense._Tags(device)
