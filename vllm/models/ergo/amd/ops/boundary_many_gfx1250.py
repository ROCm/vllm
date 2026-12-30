# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Exchange behind the experts for decode steps of many rows on four ranks: sums the ranks' parts
of each row, adds the residual and writes the normed row to every rank."""

import ctypes
import functools
import heapq
import struct

import torch

from vllm.logger import init_logger

from .boundary_gfx1250 import (
    HELPERS,
    MAX_ROWS,
    WORLD,
    H,
    _check,
    _hip,
    compile_hip,
)

logger = init_logger(__name__)

UNITS = 255
LANES = 640
MIN_ROWS = 217
_FINISHED = 3
assert UNITS % WORLD and MAX_ROWS <= 2 * UNITS

_SOURCE = (
    HELPERS
    + f"constexpr int UNITS = {UNITS}, FINISHED = {_FINISHED};\n"
    + r"""
#undef CODE_WAVES
#define CODE_WAVES 20
constexpr int MAKES = 2, L = H / 8, AT_ONCE = 4;
constexpr int SENDERS = 4, FIRST_SENDER = 4;
struct Desk { unsigned shared, made[MAKES], summed; };
__device__ inline unsigned seen(const unsigned *p) {
  unsigned v = 0;
  if ((threadIdx.x & 31) == 0) v = __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  return __builtin_amdgcn_readfirstlane(v);
}
__device__ inline void count_in(unsigned *p) {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) == 0) __hip_atomic_fetch_add(p, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}
extern "C" __global__ __launch_bounds__((NW + SENDERS) * 32) void owners_many(
    unsigned *uses, char *const *bufs, const v4 *shared, const int *rrow, const int *rslot, const float *rweight,
    const int *plan , int me, int rows,
    const v4 *rrows, const f4 *rscale, const f4 *rsquares, const f4 *res, f4 *rout, const f4 *pw, const f4 *bc, const f4 *rc, const f4 *nw,
    const f4 *ss, v4 *next, unsigned *gate, int number, float eps, float reps) {
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) v4 lds[MAKES][2][L];
  __shared__ float part[3][NW];
  __shared__ Desk desk;
  __shared__ __amdgpu_named_workgroup_barrier_t meetings[2];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), l = threadIdx.x & 31, b = blockIdx.x;
  const bool sends = wave >= FIRST_SENDER && wave < FIRST_SENDER + SENDERS;
  const int makes = b + UNITS < rows ? 2 : b < rows ? 1 : 0;
  const auto row_of = [&](int k) { return b + k * UNITS; };
  const auto set_of = [&](unsigned use, int g) { return (long)((use & 1) * MAXR + g) * W; };
  char *buf[W];
#pragma unroll
  for (int i = 0; i < W; i++) buf[i] = bufs[i];
  unsigned use[MAKES];
#pragma unroll
  for (int k = 0; k < MAKES; k++) use[k] = *use_of(uses, k < makes ? row_of(k) : 0);
  if (threadIdx.x == 0) desk.shared = desk.made[0] = desk.made[1] = desk.summed = 0;
  if (wave == 0) __builtin_amdgcn_s_barrier_init(&meetings[1], NW);
  if (sends) {
    meet(); meet();
    const int first = (wave - FIRST_SENDER) * (L / SENDERS) + l;
    const auto send = [&](v4 *row, char *to, bool raw) __attribute__((always_inline)) {
      v4 *from = row + first;
      lds_to_stores(from);
#pragma unroll
      for (int j = 0; j < L / SENDERS; j += 32) {
        char *at = to + (first + j) * 16;
        if (raw) {
          const v4 v = from[j];
          if (__builtin_expect(gap(v), 0)) { put(at, sendable(v)); continue; }
        }
        __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)at, (li4 *)(from + j), 0, 24);
      }
    };
    const auto until = [&](const unsigned *p) __attribute__((always_inline)) {
      while (seen(p) < NW) __builtin_amdgcn_s_sleep(1);
      asm volatile("" : : : "memory");
    };
    int own = -1;
#pragma clang loop unroll(disable)
    for (int k = 0; k < makes; k++) {
      const int g = row_of(k), to = g % W;
      if (to == me) { own = k; continue; }
      until(&desk.shared);
      send(lds[k][1], buf[to] + ((set_of(use[k], g) + me) * 2 + 1) * ROWB, true);
    }
#pragma clang loop unroll(disable)
    for (int k = 0; k < makes; k++) {
      if (k == own) continue;
      const int g = row_of(k);
      until(&desk.made[k]);
      send(lds[k][0], buf[g % W] + (set_of(use[k], g) + me) * 2 * ROWB, false);
    }
    if (own >= 0) {
      until(&desk.summed);
#pragma unroll
      for (int d = 1; d < W; d++) send(lds[own][0], buf[(me + d) % W] + (set_of(use[own], row_of(own)) + me) * 2 * ROWB, false);
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    __syncthreads();
    return;
  }
  const int t = (wave < FIRST_SENDER ? wave : wave - SENDERS) * 32 + l;
  int row[MAKES], slot[MAKES], weight[MAKES], fin[FINISHED];
#pragma unroll
  for (int k = 0; k < MAKES; k++) {
    const int at = (k < makes ? row_of(k) : 0) * 8 + (t & 7);
    row[k] = rrow[at]; slot[k] = rslot[at]; weight[k] = __builtin_bit_cast(int, rweight[at]);
  }
#pragma unroll
  for (int k = 0; k < FINISHED; k++) fin[k] = plan[b * 4 + k];
#pragma unroll
  for (int k = 0; k < MAKES; k++)
    if (k < makes)
#pragma unroll
      for (int p = 0; p < 2; p++)
        __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)&shared[(size_t)row_of(k) * L + t + p * NT], (li4 *)&lds[k][1][t + p * NT], 0, 0);
  meet();
  __builtin_amdgcn_s_barrier_join(&meetings[1]);
  meet();
  const auto working_meet = [&]() __attribute__((always_inline)) {
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    __builtin_amdgcn_s_barrier_signal_var(&meetings[1], NW);
    __builtin_amdgcn_s_barrier_wait(1);
    asm volatile("" : : : "memory");
  };
  const auto sum_all = [&](float v, float *at) __attribute__((always_inline)) {
    v = wave_sum(v);
    if (l == 0) at[t >> 5] = v;
    working_meet();
    return wave_sum(l < NW ? at[l] : 0.f);
  };
  bool told = false;
  const auto shared_is_here = [&]() __attribute__((always_inline)) {
    if (told) return;
    __builtin_amdgcn_s_wait_asynccnt(0);
    count_in(&desk.shared);
    told = true;
  };
#pragma clang loop unroll(disable)
  for (int k = 0; k < makes; k++) {
    const int row_ = k ? row[1] : row[0], slot_ = k ? slot[1] : slot[0], weight_ = k ? weight[1] : weight[0];
    unsigned live = __builtin_amdgcn_ballot_w32(row_ >= 0) & 255;
    float acc[16] = {};
#pragma clang loop unroll(disable)
    while (live) {
      v4 x[AT_ONCE][2]; f4 sq[AT_ONCE], c[AT_ONCE][4]; float w[AT_ONCE];
      const int count = __builtin_popcount(live);
#pragma unroll
      for (int i = 0; i < AT_ONCE; i++) {
        if (i >= count) continue;
        const int j = __builtin_ctz(live);
        live &= live - 1;
        const size_t from = (size_t)(unsigned)__builtin_amdgcn_readlane(row_, j) * L;
        const f4 *scale = rscale + (size_t)(unsigned)__builtin_amdgcn_readlane(slot_, j) * (H / 4);
        w[i] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(weight_, j));
        sq[i] = rsquares[from / L * 32 + l];
#pragma unroll
        for (int p = 0; p < 2; p++) {
          x[i][p] = rrows[from + t + p * NT];
          c[i][2 * p] = scale[(t + p * NT) * 2];
          c[i][2 * p + 1] = scale[(t + p * NT) * 2 + 1];
        }
      }
      shared_is_here();
#pragma unroll
      for (int i = 0; i < AT_ONCE; i++) {
        if (i >= count) continue;
        const float norm = __builtin_amdgcn_rsqf(wave_sum(sq[i].x + sq[i].y + sq[i].z + sq[i].w) / H + reps);
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const unsigned d[4] = {x[i][p].x, x[i][p].y, x[i][p].z, x[i][p].w};
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int a = p * 8 + 2 * j;
            acc[a] += bf(lo(d[j]) * norm * c[i][a >> 2][a & 3]) * w[i];
            acc[a + 1] += bf(hi(d[j]) * norm * c[i][a >> 2][(a & 3) + 1]) * w[i];
          }
        }
      }
    }
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const float *f = acc + p * 8;
      lds[k][0][t + p * NT] = sendable(v4{pack(f[0], f[1]), pack(f[2], f[3]), pack(f[4], f[5]), pack(f[6], f[7])});
    }
    shared_is_here();
    count_in(&desk.made[k]);
  }
  const int own = makes && row_of(0) % W == me ? 0 : makes > 1 && row_of(1) % W == me ? 1 : -1;
  f4 vpb[4], vrc[4], vnw[4], vss[4], vres[4];
  unsigned fin_use[FINISHED];
#pragma unroll
  for (int k = 0; k < FINISHED; k++) {
    fin[k] = __builtin_amdgcn_readfirstlane(fin[k]);
    fin_use[k] = *use_of(uses, fin[k] < 0 ? 0 : fin[k]);
  }
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int c = (t + (k >> 1) * NT) * 2 + (k & 1);
    vpb[k] = pw[c] * bc[c]; vrc[k] = rc[c]; vnw[k] = nw[c]; vss[k] = ss[c];
  }
  const auto residual = [&](int g) __attribute__((always_inline)) {
#pragma unroll
    for (int k = 0; k < 4; k++) vres[k] = res[(size_t)g * L * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)];
  };
  const v4 ones{~0u, ~0u, ~0u, ~0u};
#pragma clang loop unroll(disable)
  for (int k = own < 0 ? 0 : -1; k < FINISHED; k++) {
    float v[16];
    int g;
    if (k < 0) {
      g = row_of(own);
      char *const slot_at = buf[me] + set_of(use[own], g) * 2 * ROWB + t * 16;
      residual(g);
      v4 in[16];
#pragma unroll
      for (int j = 0; j < 16; j++) in[j] = j / 2 % W == me ? sendable(lds[own][j / 8][t + j % 2 * NT]) : ones;
      Deadline wait;
      for (;;) {
        unsigned open[16], any = 0;
#pragma unroll
        for (int j = 0; j < 16; j++) { open[j] = __builtin_amdgcn_ballot_w32(gap(in[j])); any |= open[j]; }
        if (!any) break;
        wait.check();
        ask(in, slot_at, open, true);
      }
#pragma unroll
      for (int j = 0; j < 16; j++) if (j / 2 % W != me) put(slot_at + (j / 2 % W * 2 + j / 8) * ROWB + j % 2 * NT * 16, ones);
      float a[2][16], z = 0;
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int p = 0; p < 2; p++) {
          float sum[8];
#pragma unroll
          for (int k = 0; k < W; k++) {
            const v4 v = in[i * 8 + k * 2 + p];
            const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
              sum[2 * j] = k ? sum[2 * j] + lo(w[j]) : lo(w[j]);
              sum[2 * j + 1] = k ? sum[2 * j + 1] + hi(w[j]) : hi(w[j]);
            }
          }
#pragma unroll
          for (int j = 0; j < 8; j++) a[i][p * 8 + j] = bf(sum[j]);
        }
#pragma unroll
      for (int j = 0; j < 16; j++) z += a[1][j] * a[1][j];
      const float rms = __builtin_amdgcn_rsqf(sum_all(z, part[0]) / H + eps);
#pragma unroll
      for (int j = 0; j < 16; j++) a[0][j] = bf(a[0][j] + bf(a[1][j] * rms * vss[j >> 2][j & 3]));
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const float *f = a[0] + p * 8;
        lds[own][0][t + p * NT] = sendable(v4{pack(f[0], f[1]), pack(f[2], f[3]), pack(f[4], f[5]), pack(f[6], f[7])});
      }
      count_in(&desk.summed);
#pragma unroll
      for (int j = 0; j < 16; j++) v[j] = a[0][j];
    } else {
      g = k == 0 ? fin[0] : k == 1 ? fin[1] : fin[2];
      if (g < 0) break;
      const unsigned u = __builtin_amdgcn_readfirstlane(k == 0 ? fin_use[0] : k == 1 ? fin_use[1] : fin_use[2]);
      residual(g);
      char *const at = buf[me] + (set_of(u, g) + g % W) * 2 * ROWB + t * 16;
      v4 in[2] = {ones, ones};
      Deadline wait;
      for (;;) {
        const unsigned open0 = __builtin_amdgcn_ballot_w32(gap(in[0])), open1 = __builtin_amdgcn_ballot_w32(gap(in[1]));
        if (!(open0 | open1)) break;
        wait.check();
        unsigned all;
        asm volatile("s_mov_b32 %0, exec_lo\n\ts_and_b32 exec_lo, %0, %4\n\tglobal_load_b128 %1, %3, off scope:" MB_LOAD
                     "\n\ts_and_b32 exec_lo, %0, %5\n\tglobal_load_b128 %2, %3, off offset:8192 scope:" MB_LOAD
                     "\n\ts_mov_b32 exec_lo, %0\n\ts_wait_loadcnt 0x0"
                     : "=&s"(all), "+&v"(in[0]), "+&v"(in[1]) : "v"(at), "s"(open0), "s"(open1) : "memory", "scc");
      }
#pragma unroll
      for (int p = 0; p < 2; p++) {
        put(at + p * NT * 16, ones);
        const unsigned w[4] = {in[p].x, in[p].y, in[p].z, in[p].w};
#pragma unroll
        for (int j = 0; j < 4; j++) { v[p * 8 + 2 * j] = lo(w[j]); v[p * 8 + 2 * j + 1] = hi(w[j]); }
      }
    }
    float z = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) z += v[j] * v[j];
    const float rb = __builtin_amdgcn_rsqf(sum_all(z, part[1]) / H + eps);
    z = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int f = j >> 2, e = j & 3;
      v[j] = v[j] * rb * vpb[f][e] + vrc[f][e] * vres[f][e];
      z += v[j] * v[j];
    }
#pragma unroll
    for (int k = 0; k < 4; k++) rout[(size_t)g * L * 2 + (t + (k >> 1) * NT) * 2 + (k & 1)] = f4{v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]};
    const float rn = __builtin_amdgcn_rsqf(sum_all(z, part[2]) / H + eps);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      unsigned w[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int e = p * 8 + 2 * j;
        w[j] = pack(v[e] * rn * vnw[e >> 2][e & 3], v[e + 1] * rn * vnw[(e + 1) >> 2][(e + 1) & 3]);
      }
      asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(next + (size_t)g * L + t + p * NT), "v"(v4{w[0], w[1], w[2], w[3]}) : "memory");
    }
  }
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  if (gate) {
    working_meet();
    if (t == 0) {
      if (own >= 0) tag_store(gate + row_of(own) * 32, (unsigned)number);
      for (int k = 0; k < FINISHED; k++) if (fin[k] >= 0) tag_store(gate + fin[k] * 32, (unsigned)number);
    }
  }
  __syncthreads();
  for (int k = 0; k < makes; k++) leave(uses, row_of(k), use[k], k == own ? 0 : 1);
  for (int k = 0; k < FINISHED; k++) if (fin[k] >= 0) leave(uses, fin[k], fin_use[k], 1);
  asm volatile("s_nop 0\n\ts_barrier_leave\n\ts_wait_kmcnt 0x0" : : : "memory", "scc");
}
CODE_END
"""
)


def finish_plan(rows: int, rank: int) -> list[list[int]]:
    """[UNITS][4]: the rows owned by other ranks that each workgroup finishes, -1 behind the last."""
    load = [0.0] * UNITS
    for g in range(rows):
        load[g % UNITS] += 1.6 if g % WORLD == rank else 0.6
    heap = [(x, b) for b, x in enumerate(load)]
    heapq.heapify(heap)
    plan: list[list[int]] = [[] for _ in range(UNITS)]
    for g in range(rows):
        if g % WORLD == rank:
            continue
        x, b = heapq.heappop(heap)
        plan[b].append(g)
        if len(plan[b]) < _FINISHED:
            heapq.heappush(heap, (x + 1, b))
    return [p + [-1] * (4 - len(p)) for p in plan]


@functools.cache
def _function(device: int) -> ctypes.c_void_p:
    hip, module, fn = _hip(), ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    rc = hip.hipModuleGetFunction(ctypes.byref(fn), module, b"owners_many")
    _check(rc, "kernel owners_many")
    return fn


class ManyRows:
    """The plans of all row counts, made before a step is recorded."""

    def __init__(self, rank: int, device: torch.device) -> None:
        self.rank, self.device = rank, device
        units = torch.cuda.get_device_properties(device).multi_processor_count
        self.fits = units > UNITS
        if not self.fits:
            logger.warning_once("Ergo exchange for many rows is off: %d compute units are too few", units)
        plans = [finish_plan(m, rank) for m in range(MIN_ROWS, MAX_ROWS + 1)]
        self.plans = torch.tensor(plans, dtype=torch.int32, device=device)
        _function(device.index)

    def serves(self, rows: int, routes: tuple | None, shared: torch.Tensor | None) -> bool:
        given = routes is not None and routes[-1] is not None and shared is not None
        return self.fits and given and MIN_ROWS <= rows <= MAX_ROWS

    def __call__(
        self,
        shared: torch.Tensor,
        mailboxes: torch.Tensor,
        uses: torch.Tensor,
        residual: torch.Tensor,
        residual_out: torch.Tensor,
        weights: list[torch.Tensor],
        next_input: torch.Tensor,
        routes: tuple,
        tags: tuple[int, int],
        eps: float,
    ) -> None:
        rows = shared.shape[0]
        assert self.serves(rows, routes, shared) and len(weights) == 5
        routed, scale, weight, row, slot, routes_eps, squares = routes
        first = (uses, mailboxes, shared, row, slot, weight, self.plans[rows - MIN_ROWS])
        rest = (routed, scale, squares, residual, residual_out, *weights, next_input)
        args = struct.pack("<7Q2i", *(p.data_ptr() for p in first), self.rank, rows)
        args += struct.pack("<11Q", *(p.data_ptr() for p in rest))
        args += struct.pack("<Qi2f", *tags, eps, routes_eps)
        buf, size = ctypes.create_string_buffer(args, len(args)), ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        grid = (UNITS * LANES, 1, 1, LANES, 1, 1)
        rc = _hip().hipExtModuleLaunchKernel(
            _function(self.device.index), *grid, 0, stream, None, ctypes.addressof(extra), None, None, 0
        )
        _check(rc, "owners_many launch")
