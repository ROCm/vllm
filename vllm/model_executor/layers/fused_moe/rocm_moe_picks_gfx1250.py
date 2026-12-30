# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-8 of the router and the experts' tile tables of a decode step in one launch. The up
projection starts beside it, one record a tile tells it when its rows can be read. Serves steps
from 33 rows on."""

import contextlib
import ctypes
import functools
import os
import threading

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.triton_utils import argument_block

from . import rocm_moe_down_gfx1250 as down_kernel
from .rocm_moe_tables_gfx1250 import BY_ROW
from .router import rocm_sigmoid_bias_flat_topk as flat_topk

MIN_ROWS, MAX_ROWS, TOP_K, EXPERTS, LOCAL = 33, 448, 8, 256, 64
RECORDS, RECORD_WORDS = 256, 64
BESIDE_ROWS = 0 if os.environ.get("VLLM_ERGO_DOWN_BESIDE") == "0" else 224
_TILES, _TAGS = 512, 224
ROUTE_ROWS = 0 if os.environ.get("VLLM_ERGO_CROSS_BESIDE") == "0" else 128
_ROUTE_ROWS, _ROUTE_TAGS = 128, 129
_WEIGHT_LINES = -(-_ROUTE_ROWS * TOP_K // 64)
NO_CODES = 0x80808080 - (1 << 32)
RECORD_PIECES = 5
_THREADS = 512
CHIPLETS, UNITS = 8, 32

_SOURCE = (
    "#define CODE_WAVES 16\n"
    + CODE_FETCH
    + BY_ROW
    + r"""
#include <hip/hip_runtime.h>
typedef int i4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
#define RFL __builtin_amdgcn_readfirstlane
#define RL __builtin_amdgcn_readlane
#define BALLOT __builtin_amdgcn_ballot_w32
#define UNROLL _Pragma("unroll")
static_assert(PLACES >= 64 && PLACES <= 128);
#ifdef COPIES
constexpr int E = 64, PREVIOUS = ME + 3 & 3;
static_assert(COPIES > 0 && COPIES % 2 == 0 && PLACES == E + COPIES);
#define MBCNT __builtin_amdgcn_mbcnt_lo
#define NOUNROLL _Pragma("nounroll")
#endif
struct Args {
  const f4 *scores;
  const f4 *bias;
  i4 *box;
  float *weights;
  int *ids;
  const unsigned char *padding;
  __device__ __forceinline__ i4 *mail(int r) const { return box + r / 8 * 16 + r % 8; }
  int rows, how;
  float scale;
};
#define DPP(x, how) __builtin_amdgcn_update_dpp(0, x, how, 15, 15, 1)
__device__ __forceinline__ float largest(float m) {
  int i = __builtin_bit_cast(int, m);
  m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, true, true)));
  UNROLL for (int k = 0; k < 4; k++) {
    i = __builtin_bit_cast(int, m);
    const int o = k == 0 ? DPP(i, 0x168) : k == 1 ? DPP(i, 0x164) : k == 2 ? DPP(i, 0x162) : DPP(i, 0x161);
    m = fmaxf(m, __builtin_bit_cast(float, o));
  }
  return m;
}
__device__ __forceinline__ int running(int s, int l) {
  s += DPP(s, 0x111), s += DPP(s, 0x112), s += DPP(s, 0x114), s += DPP(s, 0x118);
  return s + (l & 16 ? RL(s, 15) : 0);
}
__device__ __forceinline__ void meet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void put(i4 *to, i4 what) {
  asm volatile("global_store_b128 %0, %1, off scope:SCOPE_DEV" : : "v"(to), "v"(what) : "memory");
}

__device__ __forceinline__ float sigmoid(float x) {
  const float s = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(x * -1.4426950408889634f));
  return s == s ? s : 0.0f;
}

__device__ __forceinline__ void top8(const Args &p, int r) {
  const int l = threadIdx.x & 31;
  f4 x[2], b[2];
  UNROLL for (int h = 0; h < 2; h++) x[h] = p.scores[r * 64 + l * 2 + h], b[h] = p.bias[l * 2 + h];
  float v[8];
  UNROLL for (int q = 0; q < 8; q++) v[q] = sigmoid(x[q / 4][q % 4]) + b[q / 4][q % 4];
  int id = 0;
  UNROLL for (int k = 0; k < 8; k++) {
    float m = v[0];
    UNROLL for (int q = 1; q < 8; q++) m = fmaxf(m, v[q]);
    m = largest(m);
    int q0_ = -1;
    UNROLL for (int q = 7; q >= 0; q--) q0_ = v[q] == m ? q : q0_;
    const int lane = __builtin_ctz(BALLOT(q0_ >= 0)), q0 = RL(q0_, lane);
    const int kill = l == lane ? q0 : -1;
    UNROLL for (int q = 0; q < 8; q++) v[q] = q == kill ? -INFINITY : v[q];
    id = l == k ? lane * 8 + q0 : id;
  }
  float w = l < 8 ? sigmoid(((const float *)p.scores)[r * 256 + id]) : 0.0f;
  float sum = w;
  if (p.how >> 9) UNROLL for (int d = 4; d; d >>= 1) sum += __shfl_xor(sum, d, 32);
  w *= p.how >> 9 ? p.scale / fmaxf(sum, 1e-20f) : p.scale;
  const bool nobody = p.padding && p.padding[r];
  if (l < 8) {
    asm volatile("global_store_b32 %0, %1, off scope:SCOPE_DEV" : : "v"(p.weights + r * 8 + l), "v"(w) : "memory");
    p.ids[r * 8 + l] = nobody ? -1 : id;
  }
  int lo = 0, hi = 0;
  UNROLL for (int k = 0; k < 4; k++) lo |= RL(id, k) << 8 * k, hi |= RL(id, k + 4) << 8 * k;
  if (l == 0) *(volatile i4 *)p.mail(r) = i4{lo, hi, nobody ? 2 : 1, 0};
}

constexpr int RECORD_LINES = 256, TILE_LINES = 8, TAG_LINES = 224;
constexpr int WEIGHT_LINES = 16, ROUTE_LINES = WEIGHT_LINES + 129;
constexpr int NO_CODES = (int)0x80808080u;
struct Used {
  const int *head;
  char *records, *tiles, *tags, *act, *scales;
  char *routes;
};
__device__ __forceinline__ void lay(const Used &u, int groups) {
  const int l = threadIdx.x & 31, w = RFL(threadIdx.x >> 5);
  int rows = 0, routes = 0;
  if (u.head) asm volatile("global_load_b32 %0, %2, off scope:SCOPE_DEV\n\tglobal_load_b32 %1, %2, off offset:4 scope:SCOPE_DEV\n\ts_wait_loadcnt 0x0"
               : "=&v"(rows), "=&v"(routes) : "v"(u.head) : "memory");
  const int act = routes * 16, half = (routes + 3) / 4;
  const int always = RECORD_LINES + (u.routes ? ROUTE_LINES : 0), rows_from = always + TILE_LINES + TAG_LINES;
  const int from[7] = {0, RECORD_LINES, always, always + TILE_LINES, rows_from, rows_from + act, rows_from + act + half};
  char *const at[7] = {u.records, u.routes, u.tiles, u.tags, u.act, u.scales, u.scales + (size_t)rows * (8 * 64)};
  for (int n = ((blockIdx.x - 1) * 12 + w - 4) * 2 + (l >> 4); n < (u.head ? from[6] + half : always); n += groups * 24) {
    char *to = nullptr;
    int first = 0;
    UNROLL for (int k = 0; k < 7; k++) to = n >= from[k] ? at[k] : to, first = n >= from[k] ? from[k] : first;
    const bool minus_two = n < RECORD_LINES + (u.routes ? WEIGHT_LINES : 0) || (n >= from[2] && n < from[3]);
    const int word = minus_two ? -2 : n >= from[4] && n < from[5] ? NO_CODES : -1;
    asm volatile("global_store_b128 %0, %1, off scope:SCOPE_DEV"
                 : : "v"(to + (size_t)(n - first) * 256 + (l & 15) * 16), "v"(i4{word, word, word, word}) : "memory");
  }
}

extern "C" __global__ __launch_bounds__(512) void picks_and_tables(
    const f4 *scores, const f4 *bias, i4 *box, float *weights, int *ids, const unsigned char *padding,
    int rows, int how, float scale, int sizes, int *gather, i4 *row, i4 *slot, int *hist, int *first,
    int *first_tile, i4 *records, int *packed, int *map, unsigned *tally,
    Used used, int *head, int marked, int *told) {
  const Args p = {scores, bias, box, weights, ids, padding, rows, how, scale};
  const int t = threadIdx.x, l = t & 31, w = RFL(t >> 5);
  PREFETCH_CODE(code_end);
  if (blockIdx.x) {
    const int r = (blockIdx.x - 1) * 4 + w;
    if (w < 4 && r < p.rows) top8(p, r);
    if (w >= 4 && used.records) lay(used, p.rows + 3 >> 2);
    return;
  }
  __shared__ __align__(16) int GATHER[3584 + 32], TILES[512 + 32], PACKED[512 + 32], COUNT[128], FIRST[128];
  __shared__ int RESTS[16];
#ifdef COPIES
  __shared__ __align__(16) int ROUTES[256 + 32];
  __shared__ short PLACE[256];
  if (t < 256 + 32) ROUTES[t] = 0;
#endif
  if (t < 128) COUNT[t] = 0;
  *(i4 *)&GATHER[w * ROOM_ROW + l * 4] = i4{0, 0, 0, 0};
  TILES[t] = PACKED[t] = -1;
  meet();
  const bool mine = t < p.rows;
  i4 b = {0, 0, 0, 0};
  if (BALLOT(mine)) {
    const unsigned long long since = wall_clock64();
    for (unsigned looks = 1;; looks++) {
      if (mine) b = *(volatile i4 *)p.mail(t);
      if (!BALLOT(mine && b.z == 0)) break;
      if (looks % 256 == 0 && wall_clock64() - since > 6000000000ull) __builtin_trap();
    }
  }
  const int tall = how & 255, keep = how >> 8 & 1, max_tiles = sizes & 0xffff, max_packed = sizes >> 16;
  int id[8], s[8], rank[8];
  UNROLL for (int k = 0; k < 8; k++) id[k] = mine && b.z == 1 ? (k < 4 ? b.x : b.y) >> 8 * (k & 3) & 255 : -1;
#ifdef COPIES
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
    NOUNROLL for (int most = every + 3 >> 2;; most++) {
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
  UNROLL for (int k = 0; k < 8; k++) s[k] = id[k] >= 0 && id[k] >> 6 == ME ? id[k] & 63 : -1;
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
  UNROLL for (int q = 0; q < 4; q++) word[q] =
      h[q] | (h[q] + (1 << tall) - 1 >> tall) << 12 | (h[q] >> 4) << 21;
  const int own = word.x + word.y + word.z + word.w;
  const int sum = running(own, l);
  const int total = RL(sum, 31), routes = total & 4095, tiles_ = total >> 12 & 511, fulls = total >> 21;
  before.x = sum - own, before.y = before.x + word.x, before.z = before.y + word.y, before.w = before.z + word.z;
  if (w == 0) *(i4 *)&FIRST[l * 4] = before & 4095;
  UNROLL for (int k = 0; k < 8; k++) asm volatile("" : "+v"(rank[k]));
  for (int n = w; n < 32; n += 16) UNROLL for (int q = 0; q < 4; q++) {
    const int e = l * 4 + q;
    TILES[n < (word[q] >> 12 & 511) ? (before[q] >> 12 & 511) + n : 512 + l] = n << 16 | e;
  }
  meet();
  int to[8];
  if (mine) {
    UNROLL for (int k = 0; k < 8; k++) to[k] = FIRST[s[k] & 127] + rank[k], to[k] = s[k] >= 0 ? to[k] : -1;
    UNROLL for (int k = 0; k < 8; k++) GATHER[to[k] >= 0 ? to[k] : 3584 + l] = t * 8 + k;
  }
  meet();
  for (int n = t; n < max_tiles * 4; n += 512) {
    const int o = TILES[n >> 2], x = o & 127, last = COUNT[x] - 1, from = FIRST[x], at = (o >> 16 << tall) + (n & 3) * 8;
    int r[8];
    UNROLL for (int j = 0; j < 8; j++) r[j] = o < 0 ? 0 : GATHER[from + (at + j < last ? at + j : last)] >> 3;
    put(&records[(n >> 2) * 16 + 1 + (n & 3)], i4{r[0] | r[1] << 16, r[2] | r[3] << 16, r[4] | r[5] << 16, r[6] | r[7] << 16});
  }
  if (t < max_tiles) {
    const int o = TILES[t], x = o & 127;
    put(&records[t * 16], i4{o, o < 0 ? 0 : COUNT[x], o < 0 ? 0 : FIRST[x], 0});
  }
  for (int n = t * 4; n < rows * 8; n += 2048) *(i4 *)&gather[n] = *(i4 *)&GATHER[n];
  for (int n = w; n < 32; n += 16) UNROLL for (int q = 0; q < 4; q++) {
    const int e = l * 4 + q, mark = keep && h[q] > 16 ? 128 : 0;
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
    UNROLL for (int q = 0; q < 4; q++) at += __builtin_amdgcn_mbcnt_lo(same[q], 0);
    UNROLL for (int q = 0; q < 4; q++) {
      const int e = l * 4 + q, mark = keep && h[q] > 16 ? 128 : 0;
      const int here = same[q] >> l & 1;
      PACKED[here ? at : 512 + l] = e | mark | rest[q] - 1 << 8 | (before[q] & 4095) + (h[q] & ~15) << 12;
      at += here;
    }
  }
  if (mine) {
    UNROLL for (int k = 0; k < 2; k++) {
      row[t * 2 + k] = i4{to[k * 4], to[k * 4 + 1], to[k * 4 + 2], to[k * 4 + 3]};
      slot[t * 2 + k] = i4{s[k * 4], s[k * 4 + 1], s[k * 4 + 2], s[k * 4 + 3]};
    }
  }
  meet();
  if (t < max_packed) packed[t] = PACKED[t];
  if (mine) *p.mail(t) = i4{0, 0, 0, 0};
  if (w == 0) {
    UNROLL for (int q = 0; q < 4; q++) {
      const int e = l * 4 + q;
      if (e < PLACES) hist[e] = h[q], first[e] = before[q] & 4095, first_tile[e] = before[q] >> 12 & 511;
    }
    if (l == 0) first[PLACES] = routes, first_tile[PLACES] = tiles_;
    if (l < 2 && head) head[l] = !marked ? 0 : l ? routes : p.rows;
  }
#ifdef COPIES
  if (t < 256) map[t] = PLACE[t];
#endif
  if (told) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    if (!t) asm volatile("global_store_b32 %0, %1, off scope:SCOPE_DEV" : : "v"(told), "v"(1) : "memory");
  }
}
CODE_END
"""
)
assert f"RECORD_LINES = {RECORDS}, TILE_LINES = {_TILES // 64}, TAG_LINES = {_TAGS};" in _SOURCE
assert _TAGS >= BESIDE_ROWS, "a tag for each row down may start beside"
assert f"WEIGHT_LINES = {_WEIGHT_LINES}, ROUTE_LINES = WEIGHT_LINES + {_ROUTE_TAGS};" in _SOURCE

_OPTIONS = ("-mllvm", "-amdgpu-kernarg-preload-count=16")


def picks_groups(rows: int) -> int:
    groups = 1 + -(-rows // 4)
    assert -(-groups // CHIPLETS) <= UNITS, f"{groups} groups do not fit beside a waiting up"
    return groups


def tiles_for(rows: int, places: int, height: int) -> int:
    """Entries of a tile table, as AITER sizes it: every route may be a local one."""
    routes = rows * TOP_K
    return places - 1 - (places - routes - 1) // height if routes > places else routes


def enabled() -> bool:
    return os.environ.get("VLLM_ERGO_EXPERT_FRONT33") != "0"


@functools.cache
def _function(device: int, places: int, rank: int):
    defines = [f"-DPLACES={places}", f"-DME={rank}"]
    if places > LOCAL:
        defines.append(f"-DCOPIES={places - LOCAL}")
    return down_kernel.load_kernel(_SOURCE, "picks_and_tables", (*_OPTIONS, *defines))


@functools.cache
def _mailbox(device: torch.device) -> torch.Tensor:
    return torch.zeros(MAX_ROWS // 8, 64, dtype=torch.int32, device=device)


class Marks:

    def __init__(self, device: torch.device) -> None:
        full = lambda n, value: torch.full((n,), value, dtype=torch.int32, device=device)
        routes = BESIDE_ROWS * TOP_K
        self.act = full(routes * 1024, NO_CODES).view(torch.float8_e4m3fn).view(routes, 4096)
        self.scales = full(routes * 32, -1).view(torch.uint8)
        self.tiles = full(_TILES, -2)
        self.tags = full(_TAGS * 64, -1)
        self.head = full(64, 0)

    def rows(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = rows * TOP_K
        return self.act[:n], self.scales[: n * 128].view(n, 128)

    def lay(self) -> None:
        for x, value in ((self.act.view(torch.uint8), 0x80), (self.scales, 0xFF), (self.tags, -1)):
            x.fill_(value)
        self.tiles.fill_(-2), self.head.zero_()


class RouteMarks:

    def __init__(self, device: torch.device) -> None:
        self.words = torch.empty((_WEIGHT_LINES + _ROUTE_TAGS) * 64, dtype=torch.int32, device=device)
        self.weights = self.words[: _ROUTE_ROWS * TOP_K].view(torch.float32).view(-1, TOP_K)
        self.tags = self.words[_WEIGHT_LINES * 64 :]
        self.lay()

    def lay(self) -> None:
        self.words[: _WEIGHT_LINES * 64].fill_(-2), self.tags.fill_(-1)


def link(fronts: list["Front"]) -> bool:
    """Makes a ring of the layers, in the order in which every step runs them."""
    if not fronts or len(fronts) % 3:
        return False
    if all(front.before is fronts[i - 1] for i, front in enumerate(fronts)):
        return True
    beside = BESIDE_ROWS > 0 and (fronts[0].places == LOCAL or ROUTE_ROWS > 0)
    if beside:
        down_kernel.prepare_beside(fronts[0].device.index)
    marks = [Marks(fronts[0].device) for _ in range(3)] if beside else [None] * 3
    routes = [RouteMarks(fronts[0].device) for _ in range(3)] if ROUTE_ROWS else [None] * 3
    for i, front in enumerate(fronts):
        front.before, front.marks, front.marks_before = fronts[i - 1], marks[i % 3], marks[i % 3 - 1]
        front.routes, front.routes_before = routes[i % 3], routes[i % 3 - 1]
    return True


def part_from_exchange(fronts: list["Front"]) -> None:
    """The exchange behind the experts gets its barrier back, in all layers of a ring."""
    for front in fronts:
        front.routes = front.routes_before = None


class Front:

    before: "Front | None" = None
    marks: Marks | None = None
    marks_before: Marks | None = None
    routes: RouteMarks | None = None
    routes_before: RouteMarks | None = None

    def __init__(self, device: torch.device, places: int, rank: int, tally=None) -> None:
        assert (places > LOCAL) == (tally is not None)
        assert up_waits(), "records of another form"
        self.device, self.places, self.rank, self.tally = device, places, rank, tally
        shape = RECORDS * RECORD_WORDS
        self.records = torch.full((shape,), -2, dtype=torch.int32, device=device)
        self.made: tuple | None = None
        self.exchange = None
        self.handing: RouteMarks | None = None
        self.held: list = []
        _function(device.index, places, rank), _mailbox(device)

    @contextlib.contextmanager
    def arm(self, rows: int, exchange=None):
        self.made, self.handing, self.exchange = None, None, exchange
        serves = MIN_ROWS <= rows <= MAX_ROWS and down_kernel.serves(rows)
        if self.before is None and torch.cuda.is_current_stream_capturing():
            serves = False
        if not serves:
            yield None
            return
        assert flat_topk.instead is None
        flat_topk.instead = self._launch
        try:
            yield self
        finally:
            flat_topk.instead, self.made, self.handing, self.exchange = None, None, None, None

    def marks_for(self, rows: int) -> Marks | None:
        if self.marks is None or self.places > LOCAL and self.handing is None:
            return None
        return self.marks if rows <= self.beside_rows else None

    @property
    def beside_rows(self) -> int:
        if self.places == LOCAL:
            return BESIDE_ROWS
        return 0 if self.routes is None else min(BESIDE_ROWS, ROUTE_ROWS)

    def sum_tags(self, rows: int) -> torch.Tensor | None:
        marks = None if self.made is None else self.marks_for(rows)
        return None if marks is None else marks.tags

    def shared_done(self) -> torch.Tensor | None:
        return None if self.handing is None else self.handing.tags

    def down_out(self, rows: int, *reads) -> tuple | None:
        if self.handing is None:
            return None
        out = self.exchange.routed_rows(rows, *reads, tags=self.handing.tags)
        assert out is not None
        return out

    def hold(self, *what) -> None:
        if self.handing is not None:
            self.held.extend(what)

    def _lay_alone(self) -> None:
        if not torch.cuda.is_current_stream_capturing():
            self.records.fill_(-2)
            for marks in (self.marks, self.routes):
                if marks is not None:
                    marks.lay()

    def done(self) -> None:
        self._lay_alone()

    def _launch(self, scores, bias, weights, ids, renorm, scale, padding) -> bool:
        from . import rocm_moe_decode_glue as glue

        rows = scores.shape[0]
        fits = scores.shape == (rows, EXPERTS) and ids.shape == weights.shape == (rows, TOP_K)
        fits = fits and scores.dtype == bias.dtype == weights.dtype == torch.float32
        if not (fits and ids.dtype == torch.int32 and self.made is None):
            return False
        if not all(x.is_contiguous() for x in (scores, bias, weights, ids)):
            return False
        height, routes = glue.up_tile(rows), rows * TOP_K
        tiles, packed_tiles = (tiles_for(rows, self.places, n) for n in (height, 16))
        if tiles > RECORDS or packed_tiles > _THREADS:
            return False
        sizes = [routes] * 3 + [self.places] + [self.places + 1] * 2 + [packed_tiles, EXPERTS]
        ints = torch.empty(sum(sizes), dtype=torch.int32, device=self.device)
        gather, row, slot, hist, first, first_tile, packed, places = ints.split(sizes)
        self._lay_alone()
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and self.routes is not None and self.exchange is not None and rows <= ROUTE_ROWS:
            self.handing = self.routes
            weights.set_(self.handing.weights[:rows])
        marks, used = self.marks_for(rows), [None] * 7
        if marks is not None:
            packed = marks.tiles[:packed_tiles]
        if self.before is not None:
            used[1] = self.before.records
            if (was := self.marks_before) is not None:
                used[:6] = was.head, used[1], was.tiles, was.tags, was.act, was.scales
            used[6] = None if self.routes_before is None else self.routes_before.words
        how = height.bit_length() - 1 | (rows >= glue.KEEP_ROWS) << 8 | bool(renorm) << 9
        args = [x.data_ptr() for x in (scores, bias, _mailbox(self.device), weights, ids)]
        args += [0 if padding is None else padding.data_ptr(), rows, how, float(scale)]
        args.append(tiles | packed_tiles << 16)
        tables = gather, row, slot, hist, first, first_tile, self.records, packed
        args += [x.data_ptr() for x in (*tables, places)]
        args.append(0 if self.tally is None else self.tally.data_ptr())
        used.append(None if self.marks is None else self.marks.head)
        told = None if self.handing is None else self.handing.tags[-64:]
        args += [0 if x is None else x.data_ptr() for x in used] + [marks is not None]
        args.append(0 if told is None else told.data_ptr())
        function = _function(self.device.index, self.places, self.rank)
        down_kernel.launch_kernel(function, "<6Q2ifi18Qi4xQ", args, picks_groups(rows), _THREADS)
        if self.before is not None:
            self.before.held.clear()
        self.hold(scores, bias, weights, ids, ints)
        self.made = gather, row, slot, hist, first, first_tile, self.records[:tiles], packed, places
        return True

    def beside(self, out: tuple[torch.Tensor, torch.Tensor] | None = None):
        return _beside() if out is None else _beside({"Y": out[0], "YMxScale": out[1]})

    def dispatch(self, rows: int, quantized):
        if self.made is None:
            return None
        from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData

        from . import rocm_moe_decode_glue as glue

        gather, row, slot, hist, first, first_tile, records, packed, places = self.made
        expt = ExptData(hist, first, first_tile, records)
        routing = RoutingData(glue.up_tile(rows), None, hist, self.places, TOP_K, expt)
        return glue.DecodeDispatch(
            *quantized,
            gather_idx=gather,
            row_of_route=row.view(rows, TOP_K),
            slot_of_route=slot.view(rows, TOP_K),
            routing_data=glue.up_routing(routing, rows, arriving=True),
            packed_tiles=packed,
            places=None if self.tally is None else places,
        )


def wanted() -> bool:
    """Whether a layer whose weights lie by die is to have a `Front`."""
    return enabled() and up_waits()


def up_waits() -> bool:
    """Whether this AITER's up kernel can wait for records of this form."""
    import aiter.ops.triton.moe.moe_op_gemm_a8w4 as up

    form = getattr(up, "TILE_RECORD_WORDS", None), getattr(up, "TILE_RECORD_PIECES", 1)
    return form == (RECORD_WORDS, RECORD_PIECES)


_lock = threading.Lock()


@contextlib.contextmanager
def _beside(instead: dict[str, torch.Tensor] | None = None):
    from triton.runtime import driver
    from triton.runtime.jit import JITFunction

    thread, run = threading.get_ident(), JITFunction.run

    def launch(fn, *args, grid, warmup, **kwargs):
        if warmup or threading.get_ident() != thread:
            return run(fn, *args, grid=grid, warmup=warmup, **kwargs)
        assert not callable(grid) and len(grid) == 1, grid
        kernel = run(fn, *args, grid=grid, warmup=True, **kwargs)
        device = driver.active.get_current_device()
        values = list(fn.device_caches[device][4](*args, **kwargs)[0].values())
        for name, x in (instead or {}).items():
            at = list(kernel.src.signature).index(name)
            old = values[at]
            assert (old.dtype, old.numel()) == (x.dtype, x.numel()), name
            values[at] = x
        values = [v.data_ptr() if isinstance(v, torch.Tensor) else v for v in values]
        packed = argument_block.pack(argument_block.arguments(kernel, values))
        if not getattr(kernel, "function", None):
            kernel._init_handles()
        meta = kernel.metadata
        lanes = meta.num_warps * meta.target.warp_size
        _launch_any_order(kernel.function, grid[0], lanes, meta.shared, packed, device)
        return kernel

    with _lock:
        JITFunction.run = launch
        try:
            yield
        finally:
            JITFunction.run = run


def _launch_any_order(function, groups: int, lanes: int, shared: int, args: bytes, device: int):
    buf, size = ctypes.create_string_buffer(args, len(args)), ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * lanes, 1, 1, lanes, 1, 1)
    rc = down_kernel.ext_launch()(function, *grid, shared, stream, None, ctypes.addressof(extra), None, None, 1)
    down_kernel._check(rc, "up beside the picks")
