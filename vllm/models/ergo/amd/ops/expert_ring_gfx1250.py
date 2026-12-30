# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Shares the tiles of a step out over the two places of the experts that have a copy on the next
GPU, and counts the routes to compare the ranks."""

import ctypes
import functools
import struct

import torch

from vllm.triton_utils.prepared_launch import current_raw_stream

from .boundary_gfx1250 import _check
from .markov_gfx1250 import function, launch

RING_TILES = r"""
#ifdef COPIES
constexpr int PREVIOUS = ME + 3 & 3, PLACES = E + COPIES;
static_assert(COPIES % 2 == 0 && COPIES <= 64);
__device__ __forceinline__ int expert_of(int lane, int k) { return (k < 2 ? ME : PREVIOUS) * E + lane * 2 + (k & 1); }
__device__ __forceinline__ int place_of(int lane, int k) { return (k < 2 ? 0 : E) + lane * 2 + (k & 1); }
__device__ __forceinline__ bool exists(int lane, int k) { return k < 2 || lane < COPIES / 2; }
__device__ __forceinline__ void deal(const unsigned (&all)[4][2], int (&h)[4]) {
  const int l = threadIdx.x & 31;
  constexpr unsigned COPIED = COPIES == 64 ? ~0u : (1u << COPIES / 2) - 1;
  unsigned tiles = 0, one[4][2];
  int n[4], x[4], ones[4], every = 0;
  UNROLL for (int g = 0; g < 4; g++) {
    const unsigned a = (all[g][0] + HEIGHT - 1) / HEIGHT, b = (all[g][1] + HEIGHT - 1) / HEIGHT;
    tiles |= a + b << 8 * g;
    one[g][0] = __builtin_amdgcn_ballot_w32(a == 1) & COPIED, one[g][1] = __builtin_amdgcn_ballot_w32(b == 1) & COPIED;
    ones[g] = __builtin_popcount(one[g][0]) + __builtin_popcount(one[g][1]);
  }
  const unsigned sum = __builtin_amdgcn_readlane(before(tiles) + tiles, 31);
  UNROLL for (int g = 0; g < 4; g++) n[g] = sum >> 8 * g & 255, every += n[g];
  NOUNROLL for (int T = every + 3 >> 2;; T++) {
    UNROLL for (int g = 0; g < 4; g++) x[g] = 0;
    UNROLL for (int turn = 0; turn < 2; turn++) UNROLL for (int g = 0; g < 4; g++) x[g] = max(0, n[g] + x[g + 3 & 3] - T);
    int room = 0;
    UNROLL for (int g = 0; g < 4; g++) room |= (ones[g] - x[g]) | (T - (n[g] - x[g] + x[g + 3 & 3]));
    if (room >= 0) break;
  }
#ifndef TAKES_LESS
#define TAKES_LESS 0
#endif
  UNROLL for (int k = 0; k < 4; k++) {
    const int g = k < 2 ? ME : PREVIOUS, i = k & 1;
#ifdef FEWEST_FIRST
    const unsigned a = __builtin_amdgcn_ballot_w32(all[g][0] == 1) & COPIED, b = __builtin_amdgcn_ballot_w32(all[g][1] == 1) & COPIED,
                   light = i ? b : a, rest = one[g][i] & ~light;
    const int lights = __builtin_popcount(a) + __builtin_popcount(b),
              nth = light >> l & 1 ? __builtin_amdgcn_mbcnt_lo(light, i ? __builtin_popcount(a) : 0)
                                   : __builtin_amdgcn_mbcnt_lo(rest, lights + (i ? __builtin_popcount(one[g][0] & ~a) : 0));
#else
    const int nth = __builtin_amdgcn_mbcnt_lo(one[g][i], i ? __builtin_popcount(one[g][0]) : 0);
#endif
    const bool on = (one[g][i] >> l & 1) && nth < x[g] - TAKES_LESS * (k > 1);
    h[k] = (k < 2 ? !on : on) ? all[g][i] : 0;
  }
}
struct Order {
  v4i h, z, row, tile;
  int rows, tiles;
};
__device__ __forceinline__ Order in_order(const int (&h)[4]) {
  Order o;
  UNROLL for (int k = 0; k < 4; k++) o.h[k] = h[k], o.z[k] = (h[k] + HEIGHT - 1) / HEIGHT;
  const int own = (h[0] + h[1] + h[2] + h[3]) | (o.z[0] + o.z[1] + o.z[2] + o.z[3]) << 16, s = before(own), all = __builtin_amdgcn_readlane(s + own, 31);
  o.rows = all & 0xffff, o.tiles = all >> 16, o.row[0] = s & 0xffff, o.tile[0] = s >> 16;
  UNROLL for (int k = 1; k < 4; k++) o.row[k] = o.row[k - 1] + h[k - 1], o.tile[k] = o.tile[k - 1] + o.z[k - 1];
  return o;
}
struct Found {
  int lane, k, nth, first, rows;
};
__device__ __forceinline__ Found tile_at(const Order &o, int want) {
  int k_ = 0, tile = o.tile[0], h = o.h[0], row = o.row[0];
  UNROLL for (int k = 1; k < 4; k++) k_ = want >= o.tile[k] ? k : k_, tile = want >= o.tile[k] ? o.tile[k] : tile, h = want >= o.tile[k] ? o.h[k] : h, row = want >= o.tile[k] ? o.row[k] : row;
  const int lane = __builtin_ctz(__builtin_amdgcn_ballot_w32(want >= o.tile[0] && want < o.tile[3] + o.z[3]) | 1u << 31), nth = want - __builtin_amdgcn_readlane(tile, lane);
  return {lane, (int)__builtin_amdgcn_readlane(k_, lane), nth, (int)__builtin_amdgcn_readlane(row, lane) + nth * HEIGHT, min(HEIGHT, (int)__builtin_amdgcn_readlane(h, lane) - nth * HEIGHT)};
}
template <int WM_> __device__ __forceinline__ void add_tally(const unsigned (*mask)[WM_], const Order &o, unsigned *tally) {
  const int l = threadIdx.x & 31;
  unsigned own = 0, every = 0;
  UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) {
    const int e = g * E + l * 2 + i;
    unsigned m = 0;
    UNROLL for (int w = 0; w < WM_; w++) m += mask[e][w] * (2 * w + 1);
    m *= (unsigned)e * 2654435761u | 1u;
    every += m;
    own += (g == ME && o.h[i]) || (g == PREVIOUS && o.h[2 + i]) ? m : 0;
  }
  own += before(own), every += before(every);
  const int add[4] = {(int)own, (int)every, o.rows, o.tiles};
  if (l == 31) UNROLL for (int i = 0; i < 4; i++) __hip_atomic_fetch_add(tally + i, (unsigned)add[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#endif
"""

RING_CUT = r"""
#ifdef COPIES
__device__ __forceinline__ void cut(const Order &o, int share, int shares, int &b0, int &e0) {
  const int n = o.tiles;
  b0 = share * n >> 1, e0 = ((share + 1) * n >> 1) - 1;
  int q[4], p[4], own = 0;
  UNROLL for (int k = 0; k < 4; k++) q[k] = o.h[k] / HEIGHT * FULL + tile_weight(o.h[k] % HEIGHT), own += q[k];
  p[0] = before(own);
  UNROLL for (int k = 1; k < 4; k++) p[k] = p[k - 1] + q[k - 1];
  const int every = __builtin_amdgcn_readlane(p[3] + q[3], 31);
  const auto block_at = [&](int at) __attribute__((always_inline)) {
    if (at >= every) return n * PER;
    int from = p[0], first = o.tile[0], h = o.h[0];
    UNROLL for (int k = 1; k < 4; k++) from = at >= p[k] ? p[k] : from, first = at >= p[k] ? o.tile[k] : first, h = at >= p[k] ? o.h[k] : h;
    const int off = at - from, tile = off / FULL, rows = min(h - tile * HEIGHT, HEIGHT), in = off - tile * FULL - (PAIRS && rows > 32 ? EDGE : 0),
              block = (first + tile) * PER + min(max(in, 0) / block_weight(max(rows, 0)), PER);
    const unsigned there = __builtin_amdgcn_ballot_w32(at >= p[0] && at < p[3] + q[3]);
    return (int)__builtin_amdgcn_readlane(block, __builtin_ctz(there | 1u << 31));
  };
  if (every <= shares * LIGHT) b0 = block_at((int)((long long)share * every / shares)), e0 = block_at((int)((long long)(share + 1) * every / shares)) - 1;
}
#endif
"""


_CHECK = r"""
#include <hip/hip_runtime.h>
typedef int v4i __attribute__((vector_size(16)));
extern "C" __global__ __launch_bounds__(32) void ring_check(const v4i *tally, char *const *boxes, int *said, int me, int turn) {
  if (threadIdx.x) return;
  const v4i sums = *(const volatile v4i *)tally, mine = {turn, sums[0], sums[1], turn};
  char *box[4];
  for (int g = 0; g < 4; g++) box[g] = boxes[g];
  for (int g = 0; g < 4; g++) *(volatile v4i *)(box[g] + ((turn & 3) * 4 + me) * 256) = mine;
  if (turn < 2) return;
  unsigned own = 0, every[4];
  bool there = true, good = true;
  for (int g = 0; g < 4; g++) {
    v4i q;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0x0" : "=&v"(q) : "v"(box[me] + (((turn - 1) & 3) * 4 + g) * 256) : "memory");
    there &= q[0] == turn - 1 && q[3] == turn - 1;
    own += q[1], every[g] = q[2];
  }
  if (!there) return;
  for (int g = 0; g < 4; g++) good &= every[g] == own;
  if (!good) *(volatile int *)(said + 1) = turn;
  *(volatile int *)said = turn;
}
"""
BOX = 16 * 256


def prepare_check(device: torch.device) -> None:
    function(_CHECK, "ring_check", device.index)


def check(tally: torch.Tensor, boxes: torch.Tensor, said: torch.Tensor, rank: int, turn: int) -> None:
    assert said.is_pinned() and turn > 0
    args = struct.pack("<3Q2i", tally.data_ptr(), boxes.data_ptr(), said.data_ptr(), rank, turn)
    launch(function(_CHECK, "ring_check", tally.device.index), args, 1, 32, tally.device)


def ring_defines(copies: int, rank: int) -> tuple[str, ...]:
    return (f"-DCOPIES={copies}", f"-DME={rank}") if copies else ()


_PLACES = r"""
#include <hip/hip_runtime.h>
typedef int v4i __attribute__((vector_size(16)));
#define UNROLL _Pragma("unroll")
#define NOUNROLL _Pragma("nounroll")
constexpr int E = 64, PREVIOUS = ME + 3 & 3;
static_assert(COPIES <= 32 && GROUPS % 4 == 0);
__device__ __forceinline__ int wave_max(int v) { UNROLL for (int q = 16; q; q >>= 1) v = max(v, __shfl_xor(v, q, 32)); return v; }
__device__ __forceinline__ int wave_add(int v) { UNROLL for (int q = 16; q; q >>= 1) v += __shfl_xor(v, q, 32); return v; }
__device__ __forceinline__ void stored() { asm volatile("s_wait_storecnt 0x0" : : : "memory"); }
extern "C" __global__ __launch_bounds__(1024) void places(const v4i *ids, int *counts, int *map, unsigned *tally, int tokens, int log2) {
  __shared__ int count[256], part[4][256], total[4][2], last;
  __shared__ unsigned handed[4];
  const int t = threadIdx.x, l = t & 31, w = t >> 5, groups = GROUPS;
  if (t < 256) count[t] = 0;
  __syncthreads();
  for (int i = blockIdx.x * 1024 + t; i < tokens * 2; i += groups * 1024) {
    const v4i id = ids[i];
    UNROLL for (int k = 0; k < 4; k++) if (id[k] >= 0) __hip_atomic_fetch_add(&count[id[k] & 255], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  }
  __syncthreads();
  if (t < 256) counts[blockIdx.x * 256 + t] = count[t];
  stored();
  __syncthreads();
  if (t == 0) last = __hip_atomic_fetch_add(counts + groups * 256, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == groups - 1;
  __syncthreads();
  if (!last) return;
  {
    int all = 0, n[GROUPS / 4];
    UNROLL for (int g = 0; g < GROUPS / 4; g++) n[g] = counts[((t >> 8) * (GROUPS / 4) + g) * 256 + (t & 255)];
    UNROLL for (int g = 0; g < GROUPS / 4; g++) all += n[g];
    part[t >> 8][t & 255] = all;
  }
  __syncthreads();
  int routes = 0;
  if (t < 256) routes = part[0][t] + part[1][t] + part[2][t] + part[3][t], count[t] = routes + (1 << log2) - 1 >> log2;
  __syncthreads();
  if (w < 4) {
    const int a = count[w * E + l], n = wave_add(a + count[w * E + 32 + l]), copied = l < COPIES ? a : 0, room = wave_add(copied);
    if (l == 0) total[w][0] = n, total[w][1] = room;
    __syncthreads();
    int x[4] = {}, every = 0;
    UNROLL for (int g = 0; g < 4; g++) every += total[g][0];
    UNROLL for (int turn = 0; turn < 2; turn++) UNROLL for (int g = 0; g < 4; g++) x[g] = min(total[g][1], max(0, total[g][0] + x[g + 3 & 3] - (every + 3 >> 2)));
    int rest = x[w];
    unsigned on = 0;
    NOUNROLL for (int i = 0; i < COPIES; i++) {
      const int best = wave_max(copied && copied <= rest && !(on >> l & 1) ? copied << 5 | 31 - l : 0);
      if (!best) break;
      on |= 1u << 31 - (best & 31), rest -= best >> 5;
    }
    if (l == 0) handed[w] = on;
    __syncthreads();
  } else {
    __syncthreads();
    __syncthreads();
  }
  if (t < 256) {
    const int g = t / E, i = t % E;
    const bool on = i < COPIES && handed[g] >> (i & 31) & 1;
    const int at = map[t] = g == ME && !on ? i : g == PREVIOUS && on ? E + i : -1;
    const unsigned m = routes * ((unsigned)t * 2654435761u | 1u), own = wave_add(at >= 0 ? (int)m : 0), every = wave_add((int)m);
    if (l == 0) __hip_atomic_fetch_add(tally, own, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), __hip_atomic_fetch_add(tally + 1, every, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (t == 0) counts[groups * 256] = 0;
}
"""
_COUNTERS = 64


@functools.cache
def _counts(device: int) -> torch.Tensor:
    shape = _COUNTERS * 256 + 64
    return torch.zeros(shape, dtype=torch.int32, device=f"cuda:{device}")


@functools.cache
def _places(device: int, copies: int, rank: int) -> ctypes.c_void_p:
    defines = f"#define COPIES {copies}\n#define ME {rank}\n#define GROUPS {_COUNTERS}\n"
    return function(defines + _PLACES, "places", device)


class Places:

    layout = struct.Struct("<4Q2i")
    MIN_TOKENS = 1500

    def __init__(self, copies: int, rank: int, tally: torch.Tensor) -> None:
        from .window_attention_gfx1250 import _launcher

        device = tally.device.index
        self.function, self.launch = _places(device, copies, rank), _launcher()
        self.device, self.map = device, torch.empty(256, dtype=torch.int32, device=f"cuda:{device}")
        self.fixed = _counts(device).data_ptr(), self.map.data_ptr(), tally.data_ptr()
        self.args = ctypes.create_string_buffer(self.layout.size)
        self.size = ctypes.c_size_t(self.layout.size)
        self.block = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(self.args), 2, ctypes.addressof(self.size), 3
        )
        self.extra = ctypes.addressof(self.block)

    def __call__(self, picks: torch.Tensor, tile: int, beside: bool = False) -> torch.Tensor:
        tokens, _ = picks.shape
        self.layout.pack_into(
            self.args, 0, picks.data_ptr(), *self.fixed, tokens, tile.bit_length() - 1
        )
        grid = (_COUNTERS * 1024, 1, 1, 1024, 1, 1)
        stream = current_raw_stream(self.device)
        rc = self.launch(
            self.function, *grid, 0, stream, None, self.extra, None, None, int(beside)
        )
        _check(rc, "places")
        return self.map
