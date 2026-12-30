# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Down projection of the shared experts in MXFP8 for decode steps of many rows: 128 columns and a
part of the rows for each workgroup, BF16 output."""

import functools
import struct

import torch

from . import shared_fp8_gfx1250 as shared

_COLUMNS, _TILE = 128, 16
_SHARES = (1,), (8, 6), (12, 9, 6), (9, 8, 6, 4)

_HEAD = shared._SOURCE[: shared._SOURCE.index("// relu(x @ w.T) squared for K = 8192")]
_SOURCE = (
    _HEAD
    + r"""
typedef int v8i __attribute__((vector_size(32)));
typedef __attribute__((address_space(1))) int gi;
constexpr int K = I, NW = 4, CT = 8, KEPT = CT / NW, STEPS = K / 128, HALF = STEPS / 2;
__device__ __forceinline__ int two_bf16(float a, float b) {
  typedef __bf16 b2 __attribute__((ext_vector_type(2)));
  return __builtin_bit_cast(int, b2{(__bf16)a, (__bf16)b});
}
#define LOCAL_DONE __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup", "local")
extern "C" __global__ __launch_bounds__(NW * 32) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1)))
void down_many(const char *x, const char *w, const char *ws, char *y, int rows, unsigned long long cuts, const unsigned *gate, int count) {
  PREFETCH_CODE(code_end);
  constexpr int RP = K / 32 + 1, RING = 6, SEGMENT = 4096, TILE = 16 * RP, SCALED = RING / 2 * TILE;
  static_assert(SCALED + RING / 2 * 64 <= SEGMENT && 4 * SEGMENT * 16 > 160 * 1024);
  __shared__ v4i room[4 * SEGMENT];
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), q = l & 15, h = l >> 4, odd = wv & 1;
  constexpr int COLUMNS = H / (CT * 16);
  const int piece = blockIdx.x / COLUMNS, cg = blockIdx.x % COLUMNS;
  const int first = (int)(cuts >> piece * 8 & 255), n = (int)(cuts >> (piece + 1) * 8 & 255) - first;
  const int base = __builtin_amdgcn_readfirstlane((int)(__attribute__((address_space(3))) char *)room);
  const auto place = [&](int tile) __attribute__((always_inline)) { const int at = tile % RING; return base + (at & 1) * (2 * SEGMENT * 16) + (at >> 1) * (TILE * 16); };
  const auto scales_of = [&](int tile) __attribute__((always_inline)) { const int at = tile % RING; return base + SCALED * 16 + (at & 1) * (2 * SEGMENT * 16) + (at >> 1) * 1024; };
  constexpr int ASKED = 2;
  const auto load = [&](int tile) __attribute__((always_inline)) {
    const auto ask = [&](int row, int most, unsigned long long from, int to, int bytes, int pitch, int pad) __attribute__((always_inline)) {
#define ONE __builtin_amdgcn_readfirstlane
      const int count = ONE(max(1, min(most, rows - row)));
      const v4i where = {1, ONE(to), ONE((int)from), (int)((unsigned)ONE((int)(from >> 32)) | 1u << 31)};
      const v8i shape = {pad, bytes << 16, count << 16, bytes << 16, count, pitch, 0, 0};
      asm volatile("s_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
    };
    const int row = min((first + tile) * 16 + odd * 8, rows - 1), four = min((first + tile) * 16 + wv * 4, rows - 1);
    ask(row, 8, (unsigned long long)x + (size_t)row * K + wv / 2 * (K / 2), place(tile) + wv / 2 * (SEGMENT * 16) + odd * (8 * RP * 16), K / 2, K, 3 << 25 | 7 << 22 | 1 << 20);
    ask(four, 4, (unsigned long long)x + (size_t)rows * K + (size_t)four * SCALES, scales_of(tile) + wv * 256, K / 32, SCALES, 0);
  };
#define LEFT(N) asm volatile("s_wait_tensorcnt %0" : : "i"((N) * ASKED) : "memory")
  const auto arrived = [&](int behind) __attribute__((always_inline)) {
    if (behind >= 4) LEFT(4); else if (behind == 3) LEFT(3); else if (behind == 2) LEFT(2); else if (behind == 1) LEFT(1); else LEFT(0);
  };
  Early early(gate, count);
  v16i b[KEPT][STEPS];
  int bk[KEPT][STEPS];
  UNROLL for (int j = 0; j < KEPT; j++) {
    const int block = cg * CT + wv * KEPT + j;
    const char *from = w + (size_t)block * (K * 16) + l * 16, *scale = ws + (size_t)(block / 2) * K + (block % 2 * 16 + q) * 4 + h * 128;
    const int swap = odd * HALF;
    UNROLL for (int s = 0; s < STEPS; s += 2) bk[j][s] = *(const gi *)(scale + (s ^ swap) * 128);
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int r = 0; r < 4; r++) {
      const v4i v = *(const gi4 *)(from + (s ^ swap) * 2048 + r * 512);
      UNROLL for (int i = 0; i < 4; i++) b[j][s][r * 4 + i] = v[i];
    }
    if (!j) {
      if (gate) early.all();
      UNROLL for (int i = 0; i < 2; i++) if (i < n) load(i);
    }
  }
  UNROLL for (int i = 2; i < RING - 1; i++) if (i < n) load(i);
  UNROLL for (int j = 0; j < KEPT; j++) UNROLL for (int s = 0; s < STEPS; s += 2) {
    const int both = bk[j][s], swapped = (int)__builtin_amdgcn_permlanex16(both, both, 0x76543210, 0xfedcba98, true, true);
    bk[j][s] = h ? swapped : both, bk[j][s + 1] = h ? both : swapped;
  }
  v16i a[2][HALF];
  v4i ak[2][HALF / 4];
  const auto take = [&](int tile, int half) __attribute__((always_inline)) {
    const li4 *const scale = (const li4 *)(scales_of(tile) + q * 64), *const row = (const li4 *)(place(tile) + (half ^ odd) * (SEGMENT * 16) + (q * RP + h) * 16);
    UNROLL for (int i = 0; i < HALF / 4; i++) ak[half][i] = scale[(half ^ odd) * 2 + i];
    UNROLL for (int s = 0; s < HALF; s++) UNROLL for (int i = 0; i < 4; i++) {
      const v4i v = row[s * 8 + i * 2];
      UNROLL for (int e = 0; e < 4; e++) a[half][s][i * 4 + e] = v[e];
    }
  };
  arrived(min(n, RING - 1) - 1);
  __syncthreads();
  take(0, 0);
  LOCAL_DONE;
  arrived(min(n, RING - 1) - 2);
  __builtin_amdgcn_s_barrier_signal(-1);
  char *to = y + (size_t)first * 16 * (H * 2) + q * (H * 2) + cg * 256 + wv * 64 + h * 16;
  _Pragma("clang loop unroll(disable)") for (int i = 0; i < n; i++) {
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    f8 acc[KEPT];
    const auto products = [&](int half, int from, int to_) __attribute__((always_inline)) {
      UNROLL for (int s = from; s < to_; s++) UNROLL for (int j = 0; j < KEPT; j++) {
        const int at = half * HALF + s;
        acc[j] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[j][at], 0, a[half][s], 0, at ? acc[j] : f8{}, 0, 0, bk[j][at], 0, 0, ak[half][s / 4][s % 4], 0, 0);
      }
      asm volatile("" : "+v"(acc[0]), "+v"(acc[1]) : : "memory");
    };
    take(i, 1);
    asm volatile("" : "+v"(a[0][0]) : : "memory");
    products(0, 0, 2);
    if (i + RING - 1 < n) load(i + RING - 1);
    products(0, 2, HALF);
    LOCAL_DONE;
    if (i + 1 < n) take(i + 1, 0);
    asm volatile("" : "+v"(a[1][0]) : : "memory");
    products(1, 0, HALF);
    v4i out[KEPT];
    UNROLL for (int j = 0; j < KEPT; j++) UNROLL for (int e = 0; e < 4; e++) out[j][e] = two_bf16(acc[j][2 * e], acc[j][2 * e + 1]);
    const auto put = [&]() __attribute__((always_inline)) { UNROLL for (int j = 0; j < KEPT; j++) *(gi4 *)(to + j * 32) = out[j]; };
    if ((first + i) * 16 + 16 <= rows) put();
    else {
      asm volatile("");
      if ((first + i) * 16 + q < rows) put();
    }
    to += 16 * (H * 2);
    LOCAL_DONE;
    if (i + RING <= n) LEFT(RING - 3);
    else arrived(n - 1 - (i + 2));
    __builtin_amdgcn_s_barrier_signal(-1);
  }
  __builtin_amdgcn_s_barrier_wait(-1);
}
CODE_END
"""
)


@functools.cache
def _function(name: str, device: int):
    return shared.load(_SOURCE, name, device)


def prepare(device: int) -> None:
    _function("down_many", device)


def cuts(rows: int, pieces: int = 0) -> list[int]:
    """The first tile of each piece of the rows, and the number of tiles."""
    tiles = -(-rows // _TILE)
    shares = _SHARES[(pieces or 1 + (rows > 168) + (rows > 288)) - 1]
    at = [round(tiles * sum(shares[:i]) / sum(shares)) for i in range(len(shares) + 1)]
    assert all(a < b for a, b in zip(at, at[1:])), (rows, at)
    return at


def product(x, w: "shared.Mxfp8Weight", y: torch.Tensor, beside: bool, pieces: int = 0, gate=(None, 0)) -> None:
    """`y = x @ w.T` for `x` as `SharedUpParts.add` leaves it: [rows, `PACKED`] bytes."""
    rows = y.shape[0]
    assert w.codes.shape == (shared.HIDDEN, shared.INTERMEDIATE)
    at, columns = cuts(rows, pieces), shared.HIDDEN // _COLUMNS
    pointers = (t.data_ptr() for t in (x, w.codes, w.scales, y))
    args = struct.pack("<4Qi4xQ", *pointers, rows, sum(a << 8 * i for i, a in enumerate(at)))
    tags, count = gate
    assert tags is None or count <= 128, "a lane waits for one tag"
    args += struct.pack("<Qi4x", 0 if tags is None else tags.data_ptr(), count)
    groups = columns * (len(at) - 1)
    shared.launch(_function("down_many", y.device.index), args, groups, 128, y.device, beside)
