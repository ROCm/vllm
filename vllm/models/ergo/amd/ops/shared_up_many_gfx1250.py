# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Up projection of the shared experts in MXFP8 for decode steps of many rows: 128 columns and
1,024 inputs for each workgroup. A second launch adds the parts and writes squared ReLU as MXFP8."""

import functools
import struct

import torch

from . import shared_fp8_gfx1250 as shared

PARTS, COLUMN_GROUPS = 8, 16
_COLUMNS, _TILE = 128, 16

_HEAD = shared._SOURCE[: shared._SOURCE.index("// relu(x @ w.T) squared for K = 8192")]
_SOURCE = (
    _HEAD
    + r"""
typedef int v8i __attribute__((vector_size(32)));
typedef __attribute__((address_space(1))) int gi;
typedef __attribute__((address_space(1))) f4 gf4;
constexpr int PARTS = 8, KP = H / PARTS, NW = 4, CT = 8, KEPT = CT / NW, STEPS = KP / 128;
#define LOCAL_DONE __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup", "local")
extern "C" __global__ __launch_bounds__(NW * 32) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1)))
void up_many(const char *x, const char *xs, const char *w, const char *ws, char *out, const unsigned *gate, int rows, int need) {
  PREFETCH_CODE(up_many_sum);
  constexpr int RP = KP / 32 + 1, RING = 7, SEGMENT = 4096;
  constexpr int USED = SEGMENT + RING * 16 * RP + RING * 32, ROOM = 161 * 1024 / 16;
  static_assert(RING * 16 * RP <= SEGMENT && USED <= ROOM);
  __shared__ v4i room[ROOM];
  const auto place = [&](int tile, int half, int row) __attribute__((always_inline)) { return room + half * SEGMENT + (tile % RING * 16 + row) * RP; };
  const auto scale_at = [&](int tile, int row) __attribute__((always_inline)) { return room + SEGMENT + RING * 16 * RP + tile % RING * 32 + row * 2; };
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), q = l & 15, h = l >> 4, odd = wv & 1;
  const int part = blockIdx.x % PARTS, cg = blockIdx.x / PARTS, k0 = part * KP, n = (rows + 15) / 16;
  v16i b[KEPT][STEPS];
  int bk[KEPT][STEPS];
  UNROLL for (int j = 0; j < KEPT; j++) {
    const int block = cg * CT + wv * KEPT + j;
    const char *from = w + (size_t)block * (H * 16) + k0 * 16 + l * 16, *scale = ws + (size_t)(block / 2) * H + k0 + (block % 2 * 16 + q) * 4 + h * 128;
    const int swap = odd * STEPS / 2;
    UNROLL for (int s = 0; s < STEPS; s += 2) bk[j][s] = *(const gi *)(scale + (s ^ swap) * 128);
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int r = 0; r < 4; r++) {
      const v4i v = *(const gi4 *)(from + (s ^ swap) * 2048 + r * 512);
      UNROLL for (int i = 0; i < 4; i++) b[j][s][r * 4 + i] = v[i];
    }
  }
  if (gate) {
    Deadline wait;
    _Pragma("clang loop unroll(disable)") for (int row = t; row < rows; row += NW * 32)
      while (tag_load(gate + row * CODE_TAG) != (unsigned)need) wait.check();
    __syncthreads();
  }
  UNROLL for (int j = 0; j < KEPT; j++) UNROLL for (int s = 0; s < STEPS; s += 2) {
    const int both = bk[j][s], swapped = (int)__builtin_amdgcn_permlanex16(both, both, 0x76543210, 0xfedcba98, true, true);
    bk[j][s] = h ? swapped : both, bk[j][s + 1] = h ? both : swapped;
  }
  const auto load = [&](int tile) __attribute__((always_inline)) {
    const int row = __builtin_amdgcn_readfirstlane(min(tile * 16 + odd * 8, rows - 1)), count = __builtin_amdgcn_readfirstlane(min(8, rows - row));
    const int to = __builtin_amdgcn_readfirstlane((int)(unsigned)(unsigned long)(li4 *)place(tile, wv / 2, odd * 8));
    const unsigned long long from = (unsigned long long)(x + (size_t)row * H + k0 + wv / 2 * (KP / 2));
    const v4i where = {1, to, __builtin_amdgcn_readfirstlane((int)from), (int)((unsigned)__builtin_amdgcn_readfirstlane((int)(from >> 32)) | 1u << 31)};
    const v8i shape = {3 << 25 | 6 << 22 | 1 << 20, (KP / 2) << 16, count << 16, (KP / 2) << 16, count, H, 0, 0};
    asm volatile("s_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
    const int r = wv * 4 + l / 8;
    __builtin_amdgcn_global_load_async_to_lds_b32((gi *)(xs + (size_t)min(tile * 16 + r, rows - 1) * SCALES + k0 / 32 + l % 8 * 4), (__attribute__((address_space(3))) int *)scale_at(tile, r) + l % 8, 0, 8);
  };
  const auto arrived = [&](int behind) __attribute__((always_inline)) {
#define LEFT(N) { asm volatile("s_wait_tensorcnt " #N : : : "memory"); __builtin_amdgcn_s_wait_asynccnt(N); }
    if (behind >= 6) LEFT(6) else if (behind == 5) LEFT(5) else if (behind == 4) LEFT(4) else if (behind == 3) LEFT(3)
    else if (behind == 2) LEFT(2) else if (behind == 1) LEFT(1) else LEFT(0)
#undef LEFT
    asm volatile("" : : : "memory");
  };
  v16i a[2][STEPS];
  v4i ak[2][STEPS / 4];
  const auto take = [&](int tile, int p) __attribute__((always_inline)) {
    UNROLL for (int i = 0; i < STEPS / 4; i++) ak[p][i] = ((const li4 *)scale_at(tile, q))[i ^ odd];
    UNROLL for (int half = 0; half < 2; half++) {
      const li4 *const row = (const li4 *)place(tile, half ^ odd, q) + h;
      UNROLL for (int s = 0; s < STEPS / 2; s++) UNROLL for (int i = 0; i < 4; i++) {
        const v4i v = row[s * 8 + i * 2];
        UNROLL for (int e = 0; e < 4; e++) a[p][half * STEPS / 2 + s][i * 4 + e] = v[e];
      }
    }
  };
  char *const to = out + (size_t)(cg * PARTS + part) * n * (CT * 1024) + wv * KEPT * 1024 + l * 16;
  UNROLL for (int i = 0; i < RING; i++) if (i < n) load(i);
  arrived(min(n, RING) - 1);
  __syncthreads();
  take(0, 0);
  LOCAL_DONE;
  arrived(min(n, RING) - 2);
  __builtin_amdgcn_s_barrier_signal(-1);
  const auto step = [&](int i, int p) __attribute__((always_inline)) {
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" : : : "memory");
    if (i + RING < n) load(i + RING);
    if (i + 1 < n) take(i + 1, 1 - p);
    f8 acc[KEPT];
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int j = 0; j < KEPT; j++)
      acc[j] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[j][s], 0, a[p][s], 0, s ? acc[j] : f8{}, 0, 0, bk[j][s], 0, 0, ak[p][s / 4][s % 4], 0, 0);
    UNROLL for (int j = 0; j < KEPT; j++) {
      char *const at = to + ((size_t)i * CT + j) * 1024;
      *(gf4 *)at = f4{acc[j][0], acc[j][1], acc[j][2], acc[j][3]};
      *(gf4 *)(at + 512) = f4{acc[j][4], acc[j][5], acc[j][6], acc[j][7]};
    }
    LOCAL_DONE;
    arrived(min(i + RING, n - 1) - (i + 2));
    __builtin_amdgcn_s_barrier_signal(-1);
  };
  _Pragma("clang loop unroll(disable)") for (int i = 0; i < n; i += 2) {
    step(i, 0);
    if (i + 1 < n) step(i + 1, 1);
  }
  __builtin_amdgcn_s_barrier_wait(-1);
}
extern "C" __global__ __launch_bounds__(256) void up_many_sum(const char *in, char *codes, unsigned *tags, int rows) {
  PREFETCH_CODE(code_end);
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), q = l & 15, h = l >> 4, n = (rows + 15) / 16;
  const int tile = blockIdx.x / 64 * 8 + blockIdx.x % 8, c0 = blockIdx.x / 8 % 8 * 256 + wv * 32, row = tile * 16 + q;
  if (tile >= n) return;
  const size_t part = (size_t)n * (CT * 1024);
  const char *const from = in + (size_t)(c0 / 128) * PARTS * part + (size_t)tile * (CT * 1024) + c0 % 128 / 16 * 1024 + l * 16;
  f4 v[2][2][PARTS];
  const char *a[PARTS];
  UNROLL for (int i = 0; i < PARTS; i++) a[i] = from + i * part;
  UNROLL for (int i = 0; i < PARTS; i++) UNROLL for (int j = 0; j < 2; j++) UNROLL for (int o = 0; o < 2; o++)
    asm volatile("global_load_b128 %0, %1, off offset:%2 scope:SCOPE_SE" : "=&v"(v[j][o][i]) : "v"(a[i]), "i"(j * 1024 + o * 512) : "memory");
  asm volatile("s_wait_loadcnt 0x0" : : : "memory");
  const auto act = [](float f) __attribute__((always_inline)) { return rnd(f > 0 ? f * f : 0.f); };
  int two[2][4];
  u16x2 top = {0, 0};
  UNROLL for (int j = 0; j < 2; j++) UNROLL for (int o = 0; o < 2; o++) {
    f4 *const p = v[j][o];
    UNROLL for (int i = 0; i < PARTS; i++) asm volatile("" : "+v"(p[i]));
    const f4 s = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    const u16x2 c = {act(s[0]), act(s[1])}, d = {act(s[2]), act(s[3])};
    top = pmax(top, pmax(c, d));
    two[j][o * 2] = __builtin_bit_cast(int, c), two[j][o * 2 + 1] = __builtin_bit_cast(int, d);
  }
  int mx = max((int)top.x, (int)top.y);
  mx = max(mx, (int)__builtin_amdgcn_permlanex16(mx, mx, 0x76543210, 0xfedcba98, true, true));
  const int sc = scale_of(__uint_as_float((unsigned)mx << 16));
  if (row < rows) {
    char *const to = codes + (size_t)row * I + c0 + h * 8;
    UNROLL for (int j = 0; j < 2; j++) {
      const v4i eight = {two[j][0], two[j][1], two[j][2], two[j][3]};
      *(v2i *)(to + j * 16) = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(vb8, eight), two_to(sc));
    }
    if (!h) codes[(size_t)rows * I + (size_t)row * SCALES + c0 / 32] = sc;
  }
  if (tags) sign(tags + (tile * 8 + c0 / 256) * CODE_TAG, 1);
}
CODE_END
"""
)


@functools.cache
def _function(name: str, device: int):
    return shared.load(_SOURCE, name, device)


def prepare(device: int) -> None:
    _function("up_many", device), _function("up_many_sum", device)


def products(codes, w: "shared.Mxfp8Weight", tags, number: int, rows: int) -> torch.Tensor:
    """FP32 [column groups, parts, tiles, 2048] of `codes` (`row_codes`' output for `rows` rows)."""
    assert w.codes.shape == (COLUMN_GROUPS * _COLUMNS, shared.HIDDEN)
    parts = torch.empty(COLUMN_GROUPS, PARTS, -(-rows // _TILE), 2048, device=codes.device)
    x = codes.data_ptr()
    pointers = (t.data_ptr() for t in (w.codes, w.scales, parts, tags))
    args = struct.pack("<6Q2i", x, x + rows * shared.HIDDEN, *pointers, rows, number)
    function = _function("up_many", codes.device.index)
    shared.launch(function, args, COLUMN_GROUPS * PARTS, 128, codes.device, True)
    return parts


def add(parts: torch.Tensor, y: torch.Tensor, beside: bool, tags=None) -> None:
    rows = y.shape[0]
    assert parts.shape == (COLUMN_GROUPS, PARTS, -(-rows // _TILE), 2048)
    to = 0 if tags is None else tags.data_ptr()
    args = struct.pack("<3Qi4x", parts.data_ptr(), y.data_ptr(), to, rows)
    function = _function("up_many_sum", y.device.index)
    shared.launch(function, args, -(-rows // (8 * _TILE)) * 64, 256, y.device, beside)
