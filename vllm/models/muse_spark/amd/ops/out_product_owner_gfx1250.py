# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Output matrix in MXFP8 for steps in which every row has an owner: stores each row's part at the
rank that owns it."""

import ctypes
import functools
import os
import struct
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON, _launcher

from ..stages import Rows
from .out_product_gfx1250 import _in_mxfp8, _inputs
from .overlapping_gfx1250 import FLAGS, guarded

if TYPE_CHECKING:
    from ..stages import Stages
    from .owned_gfx1250 import OwnedRows

logger = init_logger(__name__)

H, K = 8192, 2048
COLUMNS = 128
_THREADS = 256
FEW_ROWS = 128
TILES = 4

_SOURCE = (
    f"#define CODE_WAVES 8\n#define TILES {TILES}\n#define COLUMNS {COLUMNS}\n"
    + COMMON
    + r"""
#define UNROLL _Pragma("unroll")
#define LOOP _Pragma("clang loop unroll(disable)")
typedef int v2i __attribute__((vector_size(8)));
typedef int v16i __attribute__((vector_size(64)));
typedef __attribute__((address_space(1))) int gi;
constexpr int K = 2048, ROWB = 16384, NW = 8, KW = K / NW, ST = KW / 128;
constexpr int CT = COLUMNS / 16, PITCH = 17, SP = CT * 4 + 1;
constexpr int CODES = 16 * PITCH + 8, TILE = 16 * SP > CODES ? 16 * SP : CODES;
constexpr int EACH = 16 / NW, LINE = CT * 2;
__device__ __forceinline__ constexpr int room_of(int wave, int tile) { return ((wave / 4 * TILES + tile) * 4 + wave % 4) * TILE; }
constexpr int NEXT = 4 * TILE;
static_assert(TILES * TILE * NW * 16 <= 320 * 1024 && EACH * LINE == 32);
#ifndef DELAY
#define DELAY
#endif
struct Args {
  const char *x, *w, *ws;
  const int *real;
  char *const *box;
  int rows, me, marks;
  int stored, skip;
  int each;
};
__device__ __forceinline__ void lds_meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ inline void lds_to_stores(void *word) {
  asm volatile("s_wait_asynccnt 0x0\n\ts_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) < 6) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tds_or_b32 %0, %1\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"((unsigned)(unsigned long)(li4 *)word), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
extern "C" __global__ __launch_bounds__(NW * 32) __attribute__((amdgpu_num_vgpr(384), amdgpu_waves_per_eu(1, 2))) void out_send(Args p) {
  PREFETCH_CODE(code_end);
  __shared__ i4 room[NW * TILES * TILE];
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = __builtin_amdgcn_readfirstlane(t / 32);
  constexpr int GROUPS = 8192 / COLUMNS;
  const int group = blockIdx.x % GROUPS, lo = blockIdx.x / GROUPS * p.each, hi = min(lo + p.each, p.rows), k0 = wv * KW;
  if (lo >= hi) return;
  i4 *const mine = &room[room_of(wv, 0)];
  v16i b[CT][ST];
  int wk[CT][ST];
  const long pitch = p.stored * 16;
  const char *from = p.w + (size_t)group * CT * pitch + (p.skip + k0) * 16 + l * 16;
  const char *scale = p.ws + (size_t)group * (CT / 2) * p.stored + p.skip + k0 + q * 4;
  asm volatile("" : "+v"(from), "+v"(scale));
  UNROLL for (int c = 0; c < CT; c++) UNROLL for (int s = 0; s < ST; s++) wk[c][s] = *(const gi *)(scale + c / 2 * p.stored + c % 2 * 64 + s * 128);
  UNROLL for (int c = 0; c < CT; c++) UNROLL for (int r = 0; r < ST * 4; r++) {
    const i4 v = *(const gi4 *)(from + c * pitch + r * 512);
    UNROLL for (int i = 0; i < 4; i++) b[c][r / 4][r % 4 * 4 + i] = v[i];
  }
  const int real = p.real ? min(__builtin_amdgcn_readfirstlane(*p.real), hi) : hi;
  unsigned long box[4];
  UNROLL for (int d = 0; d < 4; d++) {
    const unsigned long at = (unsigned long)p.box[d];
    box[d] = (unsigned long)(unsigned)__builtin_amdgcn_readfirstlane((int)(at >> 32)) << 32 | (unsigned)__builtin_amdgcn_readfirstlane((int)at);
  }
  asm volatile("" : : "v"(from), "v"(scale));
  const char *const slice = p.x + k0, *const scales = p.x + (size_t)p.rows * K + k0 / 32;
  typedef __attribute__((address_space(1))) v2i gi2x;
  typedef __attribute__((address_space(3))) v2i li2x;
  typedef __attribute__((address_space(3))) f4 lf4;
  const int most = p.rows - 1;
  li4 *into = (li4 *)&mine[h * PITCH + q];
  li2x *scales_into = (li2x *)&mine[16 * PITCH] + q;
  li2x *scales_at = scales_into;
  li4 *codes_at = (li4 *)&mine[q * PITCH + h];
  lf4 *sums_at = (lf4 *)&mine[q * SP + h * 2];
  const int r = wv * EACH + h;
  lf4 *parts_at = (lf4 *)&room[room_of(wv % 2 * 4, 0) + r * SP + q * 2], *others_at = (lf4 *)&room[room_of(4 - wv % 2 * 4, 0) + r * SP + q * 2];
  const unsigned long low = box[(wv * EACH) & 3], high = box[(wv * EACH + 1) & 3];
  unsigned long to = (h ? high : low) + (size_t)((lo + r) / 4 * 4 + p.me) * ROWB + group * (COLUMNS * 2) + q * 16;
  unsigned first_codes = (lo + h) * K + q * 16, first_scales = (lo + q) * (K / 32);
  asm volatile("" : "+v"(to));
  Deadline wait;
  if (p.marks && real > lo) {
    if (!wv) {
      const char *line = p.x + (size_t)(lo + group % (real - lo)) * K + group / (real - lo) % (K / 512) * 512 + l * 16;
      LOOP for (;;) {
        const u4 v = __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)line, __ATOMIC_RELAXED, "agent"));
        if (!__ballot(max(max(v.x, v.y), max(v.z, v.w)) == MARK)) break;
        wait.check();
      }
    }
    lds_meet();
  }
  const auto read = [&](f4 (&s)[2][NW], int i) __attribute__((always_inline)) {
    UNROLL for (int u = 0; u < NW; u++) UNROLL for (int e = 0; e < 2; e++) s[e][u] = (u < 4 ? parts_at : others_at)[i * NEXT + u % 4 * TILE + e];
  };
  const auto finish = [&](f4 (&s)[2][NW], int row, unsigned long at) __attribute__((always_inline)) {
    UNROLL for (int m = NW / 2; m; m >>= 1) UNROLL for (int e = 0; e < 2; e++) UNROLL for (int j = 0; j < m; j++) s[e][j] = s[e][2 * j] + s[e][2 * j + 1];
    const unsigned limit = row < real ? ~1u : 0;
    const u4 v{min(pack(s[0][0].x, s[0][0].y), limit), min(pack(s[0][0].z, s[0][0].w), limit), min(pack(s[1][0].x, s[1][0].y), limit), min(pack(s[1][0].z, s[1][0].w), limit)};
    DELAY
    if (row < hi) asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(at), "v"(v) : "memory");
  };
  constexpr size_t NEXT_TILE = (size_t)16 * ROWB;
  const auto load = [&](int at, int first, unsigned codes, unsigned scale, li4 *into, li2x *scales_into) __attribute__((always_inline)) {
    if (first + 16 <= p.rows) {
      UNROLL for (int e = 0; e < 8; e++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(slice + codes + e * 2 * K), into + at * NEXT + 2 * e * PITCH, 0, 8);
    } else {
      UNROLL for (int e = 0; e < 8; e++) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(slice + min(codes + e * 2 * K, (unsigned)most * K + codes % K)), into + at * NEXT + 2 * e * PITCH, 0, 8);
      scale = min(scale, (unsigned)most * (K / 32));
    }
    if (threadIdx.x % 32 < 16) __builtin_amdgcn_global_load_async_to_lds_b64((gi2x *)(scales + scale), scales_into + at * NEXT * 2, 0, 8);
  };
  const auto load_again = [&](int at, int first) __attribute__((always_inline)) {
    int l = threadIdx.x % 32;
    asm volatile("" : "+v"(l));
    const int q = l % 16, h = l / 16;
    load(at, first, (first + h) * K + q * 16, (first + q) * (K / 32), (li4 *)&mine[h * PITCH + q], (li2x *)&mine[16 * PITCH] + q);
  };
  const auto tiles_from = [&](int r0) __attribute__((always_inline)) { return max(min(TILES, (real - r0 + 15) / 16), 0); };
  int n = tiles_from(lo);
  LOOP for (int i = 0; i < n; i++) load(i, lo + i * 16, first_codes + i * 16 * K, first_scales + i * (K / 2), into, scales_into);
  LOOP for (int r0 = lo;;) {
    LOOP for (int i = 0; i < n; i++) {
      if (n - i == 4) __builtin_amdgcn_s_wait_asynccnt(27);
      else if (n - i == 3) __builtin_amdgcn_s_wait_asynccnt(18);
      else if (n - i == 2) __builtin_amdgcn_s_wait_asynccnt(9);
      else __builtin_amdgcn_s_wait_asynccnt(0);
      const unsigned shown = p.marks && r0 + i * 16 + q < real ? MARK : 0;
      LOOP for (;;) {
        asm volatile("" : : : "memory");
        v16i a[ST];
        UNROLL for (int s = 0; s < ST; s++) UNROLL for (int k = 0; k < 4; k++) {
          const i4 v = codes_at[i * NEXT + s * 8 + k * 2];
          UNROLL for (int e = 0; e < 4; e++) a[s][k * 4 + e] = v[e];
        }
        const v2i ak = scales_at[i * NEXT * 2];
        const auto word = [&](int e) __attribute__((always_inline)) { return e < ST * 16 ? (unsigned)a[e / 16][e % 16] : (unsigned)ak[e - ST * 16]; };
        unsigned top = word(0);
        f8 acc[CT];
        const auto keep = [&](int c) __attribute__((always_inline)) {
          UNROLL for (int e = 0; e < 2; e++) {
            lf4 *const at = sums_at + i * NEXT + (c + e) * 4;
            at[0] = f4{acc[c + e][0], acc[c + e][1], acc[c + e][2], acc[c + e][3]};
            at[1] = f4{acc[c + e][4], acc[c + e][5], acc[c + e][6], acc[c + e][7]};
          }
        };
        UNROLL for (int j = 0; j < ST * CT; j++) {
          const int c = j / 4 * 2 + j % 2, s = j / 2 % 2;
          acc[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[c][s], 0, a[s], 0, s ? acc[c] : f8{}, 0, 0, wk[c][s], 0, 0, ak[s], 0, 0);
          top = max(max(top, word(2 * j + 1)), word(2 * j + 2));
          if (j >= 4 && j % 4 == 1) keep(j / 4 * 2 - 2);
          __builtin_amdgcn_sched_barrier(0);
        }
        top = min(max(top, word(ST * 16 + 1)), shown);
        keep(CT - 2);
        if (!__ballot(top == MARK)) break;
        wait.check();
        int again = i;
        asm volatile("" : "+s"(again));
        lds_to_stores(&mine[again * NEXT]);
        load_again(again, r0 + again * 16);
        __builtin_amdgcn_s_wait_asynccnt(0);
      }
      if (i) {
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" : : : "memory");
      }
      if (i) {
        f4 s[2][NW];
        read(s, i - 1);
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        finish(s, r0 + (i - 1) * 16 + r, to), to += NEXT_TILE;
      } else {
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
      }
    }
    if (n) {
      __builtin_amdgcn_s_barrier_wait(-1);
      asm volatile("" : : : "memory");
      f4 s[2][NW];
      read(s, n - 1);
      finish(s, r0 + (n - 1) * 16 + r, to), to += NEXT_TILE;
    }
    LOOP for (int i = n; i < TILES; i++) {
      if (r0 + i * 16 + r < hi) asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" : : "v"(to), "v"(u4{0, 0, 0, 0}) : "memory");
      to += NEXT_TILE;
    }
    r0 += TILES * 16;
    if (r0 >= hi) break;
    lds_meet();
    lds_to_stores(mine);
    n = tiles_from(r0);
    LOOP for (int i = 0; i < n; i++) load_again(i, r0 + i * 16);
  }
}
CODE_END
"""
)


@functools.cache
def _function(device: int, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(guarded(_SOURCE), 0, (*FLAGS, *defines))
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, b"out_send"), "out_send")
    return fn


def send(codes, scales, x: Rows, box: int, rank: int, real: torch.Tensor | None, defines: tuple[str, ...] = ()) -> None:
    rows, rest = divmod(x.codes.numel(), K + K // 32)
    assert not rest and x.codes.is_contiguous() and x.tags is None
    stored = codes.shape[1]
    skip = 0 if stored == K else rank * K
    sets = 2 if rows <= FEW_ROWS else 3
    each = -(-rows // (16 * sets)) * 16
    pointers = x.codes.data_ptr(), codes.data_ptr(), scales.data_ptr(), 0 if real is None else real.data_ptr(), box
    args = struct.pack("<5Q6i", *pointers, rows, rank, int(x.marks), stored, skip, each)
    buf, size = ctypes.create_string_buffer(args, len(args)), ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(codes.device).cuda_stream
    grid = (H // COLUMNS * sets * _THREADS, 1, 1, _THREADS, 1, 1)
    fn = _function(codes.device.index, defines)
    rc = _launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(x.marks))
    _check(rc, "output matrix that sends to the owners")


class SendsToOwners:
    """`o_proj` in place of the kernel at the slot "product", for layers whose rows have owners."""

    takes_codes = True

    def __init__(self, stages: "Stages", rows: "OwnedRows") -> None:
        self.stages, self.rows = stages, rows
        _function(rows.device.index)

    @classmethod
    def of(cls, linears: list, stages: "Stages", rows: "OwnedRows") -> "SendsToOwners | None":
        if os.environ.get("VLLM_MUSE_OWNED_SENDS") == "0" or not getattr(stages.kernels.get("attention"), "_marks", False):
            return None
        if not all(_in_mxfp8(l) and _inputs(l) == K for l in linears):
            return None
        return cls(stages, rows)

    def __call__(self, linear, x: Rows, layer: int, crossing: int) -> None:
        logger.info_once("Muse output matrix sends each row to its owner")
        real = self.stages.real
        self.stages.keep(real)
        send(linear.weight, linear.packed_weight_scale, x, self.rows.outbox(), self.rows.rank, real)
