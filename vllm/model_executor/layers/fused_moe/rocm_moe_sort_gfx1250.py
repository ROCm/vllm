# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sorts the routes of a prefill step by expert in one launch and makes the tile tables. With
copies of experts on the next GPU it also deals the routes out over both places, the same way on
all ranks."""

import ctypes
import functools
import struct
from typing import NamedTuple

import torch

from vllm.model_executor.layers.rocm_code_fetch_gfx1250 import CODE_FETCH
from vllm.triton_utils.prepared_launch import current_raw_stream

from . import rocm_moe_down_gfx1250 as down_kernel

MIN_TOKENS, MAX_TOKENS, TOP_K = 449, 16384, 8
_GROUPS, _THREADS = 128, 512

_SOURCE = (
    CODE_FETCH
    + r"""
#include <hip/hip_runtime.h>
typedef int i4 __attribute__((ext_vector_type(4)));
typedef unsigned short u16;
#define RFL __builtin_amdgcn_readfirstlane
#define RL __builtin_amdgcn_readlane
#define BALLOT __builtin_amdgcn_ballot_w32
#define UNROLL _Pragma("unroll")
#define NOUNROLL _Pragma("nounroll")
#define DPP(x, how) __builtin_amdgcn_update_dpp(0, x, how, 15, 15, 1)
#ifndef DELAY
#define DELAY(k)
#endif
#ifndef DEADLINE
#define DEADLINE 6000000000ll
#endif
static_assert(PLACES >= 64 && PLACES <= 128 && GROUPS % 16 == 0);
#ifdef COPIES
constexpr int PREVIOUS = ME + 3 & 3;
static_assert(COPIES > 0 && COPIES <= 32 && PLACES == 64 + COPIES);
#endif
#ifdef GUESTS
#ifdef COPIES
#error "a guest stands at the first copy's place"
#endif
static_assert(GUESTS == 1 && PLACES == 65);
constexpr int HEAD = 4;
#else
constexpr int HEAD = 0;
#endif
constexpr int SETS = GROUPS / 16;
__device__ __forceinline__ int running(int s, int l) {
  s += DPP(s, 0x111), s += DPP(s, 0x112), s += DPP(s, 0x114), s += DPP(s, 0x118);
  return s + (l & 16 ? RL(s, 15) : 0);
}
__device__ __forceinline__ int largest(int m) {
  m = max(m, (int)__builtin_amdgcn_permlanex16(m, m, 0x76543210, 0xfedcba98, true, true));
  m = max(m, DPP(m, 0x168)), m = max(m, DPP(m, 0x164)), m = max(m, DPP(m, 0x162));
  return max(m, DPP(m, 0x161));
}
__device__ __forceinline__ void meet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ i4 now_there(const i4 *p) {
  i4 v;
  asm volatile("global_load_b128 %0, %1, off scope:SCOPE_DEV\n\ts_wait_loadcnt 0x0" : "=&v"(v) : "v"(p) : "memory");
  return v;
}
extern "C" __global__ __launch_bounds__(512) void sort_routes(
    const i4 *ids, i4 *counts, int *out, unsigned *tally,
#ifdef GUESTS
    unsigned long long room,
#endif
    int tokens, int log2, int half, int dealt) {
  PREFETCH_CODE(code_end);
  const int routes = tokens * 8, max_tiles = routes > PLACES ? PLACES - 1 + (routes - PLACES + (1 << log2) >> log2) : routes;
  int *const gather = out, *const hist = out + 2 * routes + 128 + HEAD, *const first = hist + PLACES, *const first_tile = first + PLACES + 1, *const tiles = first_tile + PLACES + 1;
  i4 *const row = (i4 *)(out + routes + 128);
#if defined(COPIES) || defined(GUESTS)
  int *const map = tiles + max_tiles;
#endif
  const int t = threadIdx.x, l = t & 31, w = RFL(t >> 5), me = blockIdx.x;
  __shared__ __align__(16) int COUNT[256 + 32], ALL[16][256], BEFORE[16][256], START[256];
  const int share = (tokens + GROUPS - 1) / GROUPS, from = me * share, mine = min(share, tokens - from) * 2;
  const bool on = t < mine;
  i4 pick = {-1, -1, -1, -1};
  if (on) pick = ids[from * 2 + t];
  if (t < 256 + 32) COUNT[t] = 0;
  DELAY(0);
  i4 *const other = counts + ((half ^ 1) * GROUPS + me) * 32;
  if (w == 0) other[l] = i4{-1, -1, -1, -1};
  meet();
  i4 rank = {};
  if (BALLOT(on)) UNROLL for (int k = 0; k < 4; k++) rank[k] = __hip_atomic_fetch_add(
      &COUNT[pick[k] >= 0 ? pick[k] & 255 : 256 + l], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  meet();
  i4 *const set = counts + half * GROUPS * 32;
  DELAY(1);
  if (w == 0) {
    i4 v;
    UNROLL for (int q = 0; q < 4; q++) v[q] = COUNT[l * 8 + q * 2] | COUNT[l * 8 + q * 2 + 1] << 16;
    set[me * 32 + l] = v;
  }
  {
    int all[8] = {}, before[8] = {};
    NOUNROLL for (int s = 0; s < SETS; s++) {
      const int g = s * 16 + w;
      i4 v = now_there(set + g * 32 + l);
      long long since = 0;
      for (unsigned looks = 1; BALLOT((v.x & v.y & v.z & v.w) == -1); looks++) {
        v = now_there(set + g * 32 + l);
        if (looks % 256) continue;
        const long long now = wall_clock64();
        if (!since) since = now;
        if (now - since > DEADLINE) __builtin_trap();
      }
      UNROLL for (int q = 0; q < 8; q++) {
        const int n = v[q / 2] >> 16 * (q & 1) & 0xffff;
        all[q] += n, before[q] += g < me ? n : 0;
      }
    }
    UNROLL for (int q = 0; q < 8; q++) ALL[w][l * 8 + q] = all[q], BEFORE[w][l * 8 + q] = before[q];
  }
  DELAY(2);
  meet();
  if (t < 256) {
    int all = 0, before = 0;
    UNROLL for (int i = 0; i < 16; i++) all += ALL[i][t], before += BEFORE[i][t];
    COUNT[t] = all, START[t] = before;
  }
  meet();
  if (w == 0) {
    int h[4][2];
    UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) h[g][i] = COUNT[g * 64 + i * 32 + l];
    unsigned handed[4] = {};
#ifdef COPIES
    {
      int copied[4], n[4], room[4], x[4] = {}, every = 0;
      UNROLL for (int g = 0; g < 4; g++) {
        const int a = h[g][0] + (1 << log2) - 1 >> log2, b = h[g][1] + (1 << log2) - 1 >> log2;
        copied[g] = l < COPIES ? a : 0;
        const int s = RL(running(a + b | copied[g] << 16, l), 31);
        n[g] = s & 0xffff, room[g] = s >> 16, every += n[g];
      }
      UNROLL for (int turn = 0; turn < 2; turn++) UNROLL for (int g = 0; g < 4; g++)
        x[g] = dealt ? min(room[g], max(0, n[g] + x[g + 3 & 3] - (every + 3 >> 2))) : 0;
      NOUNROLL for (int i = 0; i < COPIES; i++) {
        int any = 0;
        UNROLL for (int g = 0; g < 4; g++) {
          const int best = RFL(largest(copied[g] && copied[g] <= x[g] && !(handed[g] >> l & 1) ? copied[g] << 5 | 31 - l : 0));
          handed[g] |= best ? 1u << 31 - (best & 31) : 0, x[g] -= best >> 5, any |= best;
        }
        if (!any) break;
      }
    }
#endif
#ifdef GUESTS
    int owner = 0, helper = 0, guest = -1, guests_routes = 0;
    if (dealt) {
      int n[4], own[2] = {}, best = 0;
      UNROLL for (int g = 0; g < 4; g++)
        n[g] = RL(running((h[g][0] + (1 << log2) - 1 >> log2) + (h[g][1] + (1 << log2) - 1 >> log2), l), 31);
      UNROLL for (int g = 1; g < 4; g++) owner = n[g] > n[owner] ? g : owner, helper = n[g] < n[helper] ? g : helper;
      UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) own[i] = g == owner ? h[g][i] : own[i];
      const int most = n[owner] - n[helper] - LOADER >> 1;
      UNROLL for (int i = 0; i < 2; i++) {
        const int x = own[i] + (1 << log2) - 1 >> log2;
        best = max(best, x >= LEAST && x <= most ? x << 6 | 63 - (i * 32 + l) : 0);
      }
      best = RFL(largest(best));
      if (best) guest = 63 - (best & 63), guests_routes = RL(guest & 32 ? own[1] : own[0], guest & 31);
    }
    const bool leaves = guest >= 0 && owner == ME, comes = guest >= 0 && helper == ME;
    const auto is_guest = [&](int g, int i) { return guest >= 0 && g == owner && i * 32 + l == guest; };
#endif
    constexpr int PARTS = (PLACES + 31) / 32;
    int r[PARTS], z[PARTS], rows = 0, sums = 0;
    UNROLL for (int p = 0; p < PARTS; p++) {
      const bool gone = p == 0 && handed[ME] >> l & 1;
#ifdef COPIES
      r[p] = p < 2 ? (gone ? 0 : h[ME][p]) : handed[PREVIOUS] >> l & 1 ? h[PREVIOUS][0] : 0;
#elif defined(GUESTS)
      r[p] = p < 2 ? (leaves && is_guest(ME, p) ? 0 : h[ME][p & 1]) : comes && l == 0 ? guests_routes : 0;
#else
      r[p] = p < 2 ? h[ME][p & 1] : 0;
#endif
      z[p] = r[p] + (1 << log2) - 1 >> log2;
    }
    int start[4][2];
    UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) start[g][i] = -1;
    UNROLL for (int p = 0; p < PARTS; p++) {
      const int a = running(r[p], l), b = running(z[p], l), at = rows + a - r[p], tile = sums + b - z[p];
      rows += RL(a, 31), sums += RL(b, 31);
#ifdef COPIES
      if (p < 2) start[ME][p] = r[p] ? at : -1;
      else start[PREVIOUS][0] = r[p] ? at : -1;
#elif defined(GUESTS)
      if (p < 2) start[ME][p] = r[p] ? at : -1;
      else if (comes) {
        const int first_of_guest = RL(at, 0);
        UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) start[g][i] = is_guest(g, i) ? first_of_guest : start[g][i];
      }
#else
      if (p < 2) start[ME][p] = at;
#endif
      const int place = p * 32 + l;
      if (me == 0 && place < PLACES) {
        hist[place] = r[p], first[place] = at, first_tile[place] = tile;
        NOUNROLL for (int b = 0; b < z[p]; b++) tiles[tile + b] = b << 16 | place;
      }
    }
    if (me == 0 && l == 0) first[PLACES] = rows, first_tile[PLACES] = sums;
    if (me == 0) NOUNROLL for (int i = sums + l; i < max_tiles; i += 32) tiles[i] = -1;
#ifdef GUESTS
    if (me == 0 && l == 0) *(i4 *)(hist - HEAD) = i4{guest < 0 ? -1 : guest | owner << 8 | helper << 16, guests_routes, (int)room, (int)(room >> 32)};
#endif
#if defined(COPIES) || defined(GUESTS)
    unsigned done = 0, asked = 0;
#endif
    UNROLL for (int g = 0; g < 4; g++) UNROLL for (int i = 0; i < 2; i++) {
      const int e = g * 64 + i * 32 + l;
      START[e] = start[g][i] < 0 ? -1 : start[g][i] + START[e];
#if defined(COPIES) || defined(GUESTS)
      const unsigned m = h[g][i] * ((unsigned)e * 2654435761u | 1u);
      asked += m, done += start[g][i] >= 0 ? m : 0;
      const int at = i * 32 + l;
#endif
#ifdef GUESTS
      if (me == 0) map[e] = is_guest(g, i) ? (comes ? 64 : -1) : g == ME ? at : -1;
#elif defined(COPIES)
      if (me == 0) map[e] = g == ME && !(i == 0 && handed[g] >> l & 1) ? at : g == PREVIOUS && i == 0 && handed[g] >> l & 1 ? 64 + at : -1;
#endif
    }
#if defined(COPIES) || defined(GUESTS)
    if (me == 0) {
      const unsigned add[2] = {(unsigned)running(done, l), (unsigned)running(asked, l)};
      if (l == 31) UNROLL for (int i = 0; i < 2; i++) __hip_atomic_fetch_add(tally + i, add[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
#endif
  }
  DELAY(3);
  meet();
  if (on) {
    i4 to;
    UNROLL for (int k = 0; k < 4; k++) {
      const int s = pick[k] >= 0 ? START[pick[k] & 255] : -1;
      to[k] = s >= 0 ? s + rank[k] : -1;
    }
    row[from * 2 + t] = to;
    UNROLL for (int k = 0; k < 4; k++) if (to[k] >= 0) gather[to[k]] = (from * 2 + t) * 4 + k;
  }
}
CODE_END
"""
)
_OPTIONS = ("-mllvm", "-amdgpu-kernarg-preload-count=16")


GUEST_LOADER, GUEST_LEAST = 6, 3
GUEST_HEAD = 4


def defines(places: int, rank: int, copies: int = 0, guests: int = 0) -> tuple[str, ...]:
    out = (f"-DPLACES={places}", f"-DME={rank}", f"-DGROUPS={_GROUPS}")
    if guests:
        out += (f"-DGUESTS={guests}", f"-DLOADER={GUEST_LOADER}", f"-DLEAST={GUEST_LEAST}")
    return (*out, f"-DCOPIES={copies}") if copies else out


@functools.cache
def _function(
    device: int, places: int, rank: int, copies: int, more: tuple[str, ...] = (), guests: int = 0
) -> ctypes.c_void_p:
    options = (*_OPTIONS, *defines(places, rank, copies, guests), *more)
    return down_kernel.load_kernel(_SOURCE, "sort_routes", options)


class Sorted(NamedTuple):
    """`route_of_row`: token * 8 + rank, by row."""

    ids: torch.Tensor
    tile: int
    route_of_row: torch.Tensor
    row_of_route: torch.Tensor
    tables: tuple[torch.Tensor, ...]
    places: torch.Tensor | None
    guest: torch.Tensor | None = None


class RouteSort:
    """The launch, for all layers of a GPU."""

    layout = struct.Struct("<4Q4i")
    DEAL_TOKENS = 1024

    def __init__(
        self,
        device: int,
        places: int,
        rank: int,
        copies: int = 0,
        tally: torch.Tensor | None = None,
        more: tuple[str, ...] = (),
        room: int = 0,
    ) -> None:
        guests = int(room != 0)
        assert (copies + guests > 0) == (tally is not None) and places >= 64 + copies
        assert not guests or (copies == 0 and places == 65)
        self.device, self.places, self.copies, self.calls = device, places, copies, 0
        self.function, self.tally = _function(device, places, rank, copies, more, guests), tally
        self.room = (room,) if guests else ()
        if guests:
            self.layout = struct.Struct("<5Q4i")
        shape = 2, _GROUPS, 128
        self.counts = torch.full(shape, -1, dtype=torch.int32, device=f"cuda:{device}")
        self.fixed = self.counts.data_ptr(), 0 if tally is None else tally.data_ptr()
        self.args = ctypes.create_string_buffer(self.layout.size)
        self.size = ctypes.c_size_t(self.layout.size)
        self.block = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(self.args), 2, ctypes.addressof(self.size), 3
        )
        self.extra = ctypes.addressof(self.block)

    @staticmethod
    def serves(tokens: int, top_k: int) -> bool:
        return MIN_TOKENS <= tokens <= MAX_TOKENS and top_k == TOP_K

    def __call__(self, ids: torch.Tensor) -> Sorted:
        tokens, top_k = ids.shape
        assert 0 < tokens <= MAX_TOKENS and top_k == TOP_K and ids.dtype == torch.int32
        assert ids.is_contiguous() and not torch.cuda.is_current_stream_capturing()
        routes, E = tokens * top_k, self.places
        tile = max(16, min(1 << (max(1, routes // 256) - 1).bit_length(), 128))
        guests = bool(self.room)
        dealt = guests or (self.copies > 0 and tokens >= self.DEAL_TOKENS)
        most = E - 1 - ((E - routes - 1) // tile) if routes > E else routes
        sizes = [routes + 128, routes, GUEST_HEAD * guests, E, E + 1, E + 1, most, 256]
        ints = torch.empty(sum(sizes), dtype=torch.int32, device=ids.device)
        gather, row, guest, *tables, places = ints.split(sizes)
        self.calls ^= 1
        counts, tally = self.fixed
        numbers = tokens, tile.bit_length() - 1, self.calls, int(dealt)
        self.layout.pack_into(
            *(self.args, 0, ids.data_ptr(), counts, ints.data_ptr(), tally),
            *(*self.room, *numbers),
        )
        rc = down_kernel._hip().hipModuleLaunchKernel(
            *(self.function, _GROUPS, 1, 1, _THREADS, 1, 1, 0),
            *(current_raw_stream(self.device), None, self.extra),
        )
        down_kernel._check(rc, "sort_routes")
        rows = gather[:routes], row.view(tokens, top_k)
        places = places if dealt else None
        return Sorted(ids, tile, *rows, tuple(tables), places, guest if guests else None)
