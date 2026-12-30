# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tile tables of the experts for a decode step, made by one workgroup from the routes. With
copies of experts on the next GPU it also deals the routes out over both places, the same way on
all ranks."""

import functools

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH

from . import rocm_moe_down_gfx1250 as down_kernel

MAX_ROWS, TOP_K = 448, 8
_THREADS = 512

BY_ROW = r"""
#include <hip/hip_runtime.h>
constexpr int ROOM_ROW = 128 + 32, ROOM_BYTES = 16 * ROOM_ROW;
#define ROOM_OF(place) (ROOM_BYTES + (((place) & 3) * 32 + ((place) >> 2)) * 4)
#define EACH(i, n) _Pragma("unroll") for (int i = 0; i < n; i++)
#define IN_ORDER __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront", "local")

__device__ __forceinline__ void rows_in_wave(const int *at, int *rank, int *many, int *room, int w, int l) {
  const int *const own = room + w * ROOM_ROW;
  IN_ORDER;
  const int4 n = *(const int4 *)&own[l * 4];
  EACH(k, 8) rank[k] = own[max(at[k], 0)];
  many[0] = __builtin_popcount(n.x), many[1] = __builtin_popcount(n.y);
  many[2] = __builtin_popcount(n.z), many[3] = __builtin_popcount(n.w);
  EACH(q, 4) ((unsigned char *)&room[ROOM_OF(l * 4 + q)])[w] = many[q];
  EACH(k, 8) rank[k] = __builtin_amdgcn_mbcnt_lo(rank[k], 0);
}
__device__ __forceinline__ void rows_in_front(const int *at, int *rank, int *room, int w, int l) {
  int *const own = room + w * ROOM_ROW;
  int4 n[4], front;
  EACH(q, 4) n[q] = *(const int4 *)&room[ROOM_OF(l * 4 + q)];
  EACH(q, 4) {
    const unsigned four[4] = {(unsigned)n[q].x, (unsigned)n[q].y, (unsigned)n[q].z, (unsigned)n[q].w};
    unsigned sum = 0;
    EACH(i, 4) {
      const int in = w - i * 4;
      sum = __builtin_amdgcn_udot4(four[i], in >= 4 ? 0x01010101u : in > 0 ? 0x01010101u & (1u << 8 * in) - 1 : 0, sum, false);
    }
    (&front.x)[q] = sum;
  }
  *(int4 *)&own[l * 4] = front;
  IN_ORDER;
  EACH(k, 8) rank[k] += own[max(at[k], 0)];
}
"""

_SOURCE = (
    CODE_FETCH
    + BY_ROW
    + r"""
#include <hip/hip_runtime.h>
typedef int i4 __attribute__((ext_vector_type(4)));
#define RFL __builtin_amdgcn_readfirstlane
#define RL __builtin_amdgcn_readlane
#define BALLOT __builtin_amdgcn_ballot_w32
#define MBCNT __builtin_amdgcn_mbcnt_lo
#define UNROLL _Pragma("unroll")
#define NOUNROLL _Pragma("nounroll")
#define DPP(x, how) __builtin_amdgcn_update_dpp(0, x, how, 15, 15, 1)
static_assert(PLACES >= 64 && PLACES <= 128);
#ifdef COPIES
constexpr int E = 64, PREVIOUS = ME + 3 & 3;
static_assert(COPIES > 0 && COPIES % 2 == 0 && PLACES == E + COPIES);
#endif
__device__ __forceinline__ int running(int s, int l) {
  s += DPP(s, 0x111), s += DPP(s, 0x112), s += DPP(s, 0x114), s += DPP(s, 0x118);
  return s + (l & 16 ? RL(s, 15) : 0);
}
__device__ __forceinline__ void meet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
extern "C" __global__ __launch_bounds__(512) void tables(
    const i4 *ids, int *gather, i4 *row, i4 *slot, int *hist, int *first, int *first_tile, int *tiles,
    int *packed, int *map, unsigned *tally, int rows, int tall, int keep, int max_tiles, int max_packed) {
  PREFETCH_CODE(code_end);
  const int t = threadIdx.x, l = t & 31, w = RFL(t >> 5);
  __shared__ __align__(16) int GATHER[3584 + 32], TILES[512 + 32], PACKED[512 + 32], COUNT[128], FIRST[128];
  __shared__ int RESTS[16];
#ifdef COPIES
  __shared__ __align__(16) int ROUTES[256 + 32];
  __shared__ short PLACE[256];
  if (t < 256 + 32) ROUTES[t] = 0;
#endif
  const bool mine = t < rows;
  i4 pick[2] = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
  if (mine) pick[0] = ids[t * 2], pick[1] = ids[t * 2 + 1];
  if (t < 128) COUNT[t] = 0;
  *(i4 *)&GATHER[w * ROOM_ROW + l * 4] = i4{0, 0, 0, 0};
  TILES[t] = PACKED[t] = -1;
  meet();
#ifdef COPIES
  int id[8], rank[8], s[8];
  UNROLL for (int k = 0; k < 8; k++) id[k] = pick[k / 4][k % 4];
  int at[8], many[4];
  UNROLL for (int k = 0; k < 8; k++) {
    const int g = id[k] >> 6, e = id[k] & 63;
    const bool copy = (g == PREVIOUS) & (e < COPIES);
    at[k] = (g == ME) | copy ? e | copy << 6 : -1;
  }
  UNROLL for (int k = 0; k < 8; k++) {
    int *const to = at[k] >= 0 ? &GATHER[w * ROOM_ROW + at[k]] : &ROUTES[id[k] >= 0 ? id[k] : 256 + l];
    __hip_atomic_fetch_add(to, at[k] >= 0 ? 1 << l : 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  }
  rows_in_wave(at, rank, many, GATHER, w, l);
  UNROLL for (int q = 0; q < 4; q++) __hip_atomic_fetch_add(
      &ROUTES[(l < 16 ? ME : PREVIOUS) * E + (l & 15) * 4 + q], many[q], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  meet();
  if (w == 0) {
    int h[4][2], load[4], n[4], x[4], ones[4], every = 0;
    unsigned one[4][2], done = 0, asked = 0;
    UNROLL for (int g = 0; g < 4; g++) {
      load[g] = 0;
      UNROLL for (int i = 0; i < 2; i++) {
        const int r = h[g][i] = ROUTES[g * E + l * 2 + i];
        load[g] += (r + (1 << tall) - 1 >> tall) + (r + 15 >> 4);
        one[g][i] = BALLOT(r > 0 && r <= 16 && l * 2 + i < COPIES);
      }
      ones[g] = __builtin_popcount(one[g][0]) + __builtin_popcount(one[g][1]);
    }
    UNROLL for (int g = 0; g < 4; g += 2) {
      const int s = RL(running(load[g] | load[g + 1] << 16, l), 31);
      n[g] = s & 0xffff, n[g + 1] = s >> 16, every += n[g] + n[g + 1];
    }
    UNROLL for (int g = 0; g < 4; g++) x[g] = 0;
    if (COPIES) NOUNROLL for (int most = every + 3 >> 2;; most++) {
      UNROLL for (int g = 0; g < 4; g++) x[g] = 0;
      UNROLL for (int turn = 0; turn < 3; turn++) UNROLL for (int g = 0; g < 4; g++)
        x[g] = max(0, n[g] + 2 * x[g + 3 & 3] - most) + 1 >> 1;
      int room = 0;
      UNROLL for (int g = 0; g < 4; g++) room |= (ones[g] - x[g]) | (most - (n[g] - 2 * x[g] + 2 * x[g + 3 & 3]));
      if (room >= 0) break;
    }
    UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) {
      const int e = l * 2 + i, nth = MBCNT(one[g][1], MBCNT(one[g][0], 0)) + (i ? one[g][0] >> l & 1 : 0);
      const bool on = (one[g][i] >> l & 1) && nth < x[g];
      const int at = g == ME && !on ? e : g == PREVIOUS && on ? E + e : -1;
      PLACE[g * E + e] = (short)at;
      if (g == ME || g == PREVIOUS) *(at >= 0 ? &COUNT[at] : &ROUTES[256 + l]) = h[g][i];
      const unsigned m = h[g][i] * ((unsigned)(g * E + e) * 2654435761u | 1u);
      asked += m, done += at >= 0 ? m : 0;
    }
    const unsigned add[2] = {(unsigned)running(done, l), (unsigned)running(asked, l)};
    if (l == 31) UNROLL for (int i = 0; i < 2; i++) __hip_atomic_fetch_add(tally + i, add[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (w) rows_in_front(at, rank, GATHER, w, l);
  meet();
  UNROLL for (int k = 0; k < 8; k++) s[k] = id[k] >= 0 ? PLACE[id[k] & 255] : -1;
#else
  int s[8], rank[8];
  UNROLL for (int k = 0; k < 8; k++) s[k] = pick[k / 4][k % 4], s[k] = s[k] >> 6 == ME ? s[k] & 63 : -1;
  int many[4];
  UNROLL for (int k = 0; k < 8; k++) __hip_atomic_fetch_add(
      &GATHER[w * ROOM_ROW + (s[k] >= 0 ? s[k] : 128 + l)], 1 << l, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  rows_in_wave(s, rank, many, GATHER, w, l);
  UNROLL for (int q = 0; q < 4; q++) __hip_atomic_fetch_add(
      &COUNT[l * 4 + q], many[q], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  meet();
  rows_in_front(s, rank, GATHER, w, l);
#endif
  const i4 h = *(i4 *)&COUNT[l * 4];
  i4 word, before;
  UNROLL for (int q = 0; q < 4; q++) word[q] = h[q] | (h[q] + (1 << tall) - 1 >> tall) << 12 | (h[q] >> 4) << 21;
  const int own = word.x + word.y + word.z + word.w;
  const int sum = running(own, l);
  const int total = RL(sum, 31), routes = total & 4095, tiles_ = total >> 12 & 511, fulls = total >> 21;
  before.x = sum - own, before.y = before.x + word.x, before.z = before.y + word.y, before.w = before.z + word.z;
  if (w == 0) *(i4 *)&FIRST[l * 4] = before & 4095;
  UNROLL for (int k = 0; k < 8; k++) asm volatile("" : "+v"(rank[k]));
  const int used = (h.x > 0) + (h.y > 0) + (h.z > 0) + (h.w > 0);
  int turn = running(used, l) - used, kinds = 0;
  i4 odd, nth;
  UNROLL for (int q = 0; q < 4; q++) odd[q] = turn & 1, turn += h[q] > 0, kinds += (word[q] >> 12 & 511) << 16 * odd[q];
  const int upto = running(kinds, l), last = RL(upto, 31), pairs = min(last >> 16, last & 0xffff);
  int in_front = upto - kinds;
  UNROLL for (int q = 0; q < 4; q++) nth[q] = in_front >> 16 * odd[q] & 0xffff, in_front += (word[q] >> 12 & 511) << 16 * odd[q];
  for (int n = w; n < 32; n += 16) UNROLL for (int q = 0; q < 4; q++) {
    const int e = l * 4 + q, mark = keep && h[q] > 16 ? 128 : 0, m = nth[q] + n;
    TILES[n < (word[q] >> 12 & 511) ? (m < pairs ? 2 * m + odd[q] : pairs + m) : 512 + l] = n << 16 | e;
    PACKED[n < h[q] >> 4 ? (before[q] >> 21) + n : 512 + l] = e | mark | 15 << 8 | (before[q] & 4095) + n * 16 << 12;
  }
  const i4 rest = h & 15;
  unsigned same[4];
  UNROLL for (int q = 0; q < 4; q++) same[q] = w ? BALLOT(rest[q] == 16 - w) : 0;
  if (l == 0) RESTS[w] = __builtin_popcount(same[0]) + __builtin_popcount(same[1]) +
                         __builtin_popcount(same[2]) + __builtin_popcount(same[3]);
  meet();
  {
    int more = l < w ? RESTS[l & 15] : 0;
    int at = fulls + RL(running(more, l), 15);
    UNROLL for (int q = 0; q < 4; q++) at += MBCNT(same[q], 0);
    UNROLL for (int q = 0; q < 4; q++) {
      const int e = l * 4 + q, mark = keep && h[q] > 16 ? 128 : 0, here = same[q] >> l & 1;
      PACKED[here ? at : 512 + l] = e | mark | rest[q] - 1 << 8 | (before[q] & 4095) + (h[q] & ~15) << 12;
      at += here;
    }
  }
  if (mine) {
    int to[8];
    UNROLL for (int k = 0; k < 8; k++) to[k] = s[k] >= 0 ? FIRST[s[k] & 127] + rank[k] : -1;
    UNROLL for (int k = 0; k < 8; k++) GATHER[to[k] >= 0 ? to[k] : 3584 + l] = t * 8 + k;
    UNROLL for (int k = 0; k < 2; k++) {
      row[t * 2 + k] = i4{to[k * 4], to[k * 4 + 1], to[k * 4 + 2], to[k * 4 + 3]};
      slot[t * 2 + k] = i4{s[k * 4], s[k * 4 + 1], s[k * 4 + 2], s[k * 4 + 3]};
    }
  }
  meet();
  for (int n = t * 4; n < rows * 8; n += 2048) *(i4 *)&gather[n] = *(i4 *)&GATHER[n];
  if (t < max_tiles) tiles[t] = TILES[t];
  if (t < max_packed) packed[t] = PACKED[t];
#ifdef COPIES
  if (t < 256) map[t] = PLACE[t];
#endif
  if (w == 0) {
    UNROLL for (int q = 0; q < 4; q++) {
      const int e = l * 4 + q;
      if (e < PLACES) hist[e] = h[q], first[e] = before[q] & 4095, first_tile[e] = before[q] >> 12 & 511;
    }
    if (l == 0) first[PLACES] = routes, first_tile[PLACES] = tiles_;
  }
}
CODE_END
"""
)
_OPTIONS = ("-mllvm", "-amdgpu-kernarg-preload-count=16")


@functools.cache
def _function(device: int, places: int, rank: int, copies: int = 0):
    defines = (f"-DPLACES={places}", f"-DME={rank}")
    defines += (f"-DCOPIES={copies}",) if copies else ()
    return down_kernel.load_kernel(_SOURCE, "tables", (*_OPTIONS, *defines))


def prepare(device: torch.device, places: int, rank: int, copies: int = 0) -> None:
    _function(device.index, places, rank, copies)


def tables(ids, outputs, up_tile: int, keep: bool, rank: int, dealt=None) -> None:
    rows, top_k = ids.shape
    assert 0 < rows <= MAX_ROWS and top_k == TOP_K and ids.dtype == torch.int32
    assert ids.is_contiguous() and all(x.is_contiguous() for x in outputs)
    _, _, _, hist, _, _, tiles, packed = outputs
    assert tiles.numel() <= 512 and packed.numel() <= 512
    copies, *more = dealt or (0,)
    pointers = [x.data_ptr() for x in (ids, *outputs, *more)] + [0] * (2 - len(more))
    sizes = rows, up_tile.bit_length() - 1, int(keep), tiles.numel(), packed.numel()
    function = _function(ids.device.index, hist.numel(), rank, copies)
    down_kernel.launch_kernel(function, "<11Q5i4x", (*pointers, *sizes), 1, _THREADS)
