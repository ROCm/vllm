# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Output projection and unpooler for decode steps, weights and rows in MXFP8: each rank's partial
rows go straight to the mailboxes of all ranks."""

import ctypes
import functools
import os
import struct

import torch

from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON, _launcher

from ..stages import Rows
from .overlapping_gfx1250 import FLAGS, guarded

logger = init_logger(__name__)

H = 8192
COLUMNS, WIDE_COLUMNS = 64, 128
KERNELS = [f"send_fp8_{k}_{tiles}" for k in (2048, 4096) for tiles in (1, 4)]
KERNELS += ["send_fp8_2048_1_wide", "send_fp8_2048_3_wide"]
WAVES = 8
MAX_ROWS = 64
WIDE_ROWS = range(9, 40) if os.environ.get("VLLM_MUSE_PRODUCT_WIDE") != "0" else range(0)

_SOURCE = (
    "#define CODE_WAVES 8\n" + COMMON
    + r"""
#define UNROLL _Pragma("unroll")
#define LOOP _Pragma("clang loop unroll(disable)")
typedef int v2i __attribute__((vector_size(8)));
typedef int v16i __attribute__((vector_size(64)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) int gi;
typedef __attribute__((address_space(1))) v2i gi2x;
typedef __attribute__((address_space(3))) v2i li2x;
typedef __attribute__((address_space(3))) f4 lf4;
struct Args {
  const char *x, *xs, *w, *ws;
  const unsigned *tags;
  const int *real;
  char *const *box;
  const unsigned *gate;
  int number, need;
  int rows, me, marks;
  int stored, skip;
};
__device__ inline void lds_to_stores(void *word) {
  asm volatile("s_wait_asynccnt 0x0\n\ts_wait_dscnt 0x0" : : : "memory");
  if ((threadIdx.x & 31) < 6) asm volatile("s_wait_alu depctr_va_vdst(0)\n\tds_or_b32 %0, %1\n\ts_wait_alu depctr_vm_vsrc(0)" : : "v"((unsigned)(unsigned long)(li4 *)word), "v"(0) : "memory");
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
}
__device__ __forceinline__ void lds_meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <int N> __device__ __forceinline__ void hold(bool never, const void *from, void *room) {
  if (!never) return;
  v16i held[N];
  const int l = threadIdx.x % 32;
  UNROLL for (int i = 0; i < N; i++) held[i] = ((const volatile v16i *)from)[i * 32 + l];
  UNROLL for (int i = 0; i < N; i++) ((volatile __attribute__((address_space(3))) v16i *)(li4 *)room)[(i % 4) * 32 + l] = held[N - 1 - i];
}
template <int K, int CT, int TILES, bool FROM_LDS> __device__ __forceinline__ void product(const Args &p) {
  constexpr int NW = 8, KW = K / NW, ST = KW / 128;
  constexpr int SP = CT * 4 + 1, PITCH = KW == 512 ? 33 : SP;
  constexpr int TILE = 16 * PITCH + KW / 32;
  constexpr int ROOM = TILES * TILE;
  constexpr int EACH = 16 / NW, PIECES = CT * 4;
  constexpr int AT_ONCE = 32 / PIECES < EACH ? 32 / PIECES : EACH;
  constexpr int LINE = CT * 2, OUT = FROM_LDS ? TILES * 16 * LINE : 1;
  static_assert(PITCH > KW / 16 && PIECES <= 32 && (ROOM * NW + OUT) * 16 <= 320 * 1024);
  __shared__ i4 room[NW * ROOM], out[OUT];
  if (KW == 512 && TILES == 1) hold<29>(p.rows > 1 << 20, p.x, room);
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = __builtin_amdgcn_readfirstlane(t / 32);
  const int group = blockIdx.x, rows = p.rows, k0 = wv * KW;
  i4 *const mine = &room[wv * ROOM];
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
  const int real = p.real ? min(__builtin_amdgcn_readfirstlane(*p.real), rows) : rows, n = (real + 15) / 16;
  unsigned long box[4];
  UNROLL for (int d = 0; d < 4; d++) {
    const unsigned long at = (unsigned long)p.box[(p.me + 1 + d) % 4];
    box[d] = (unsigned long)(unsigned)__builtin_amdgcn_readfirstlane((int)(at >> 32)) << 32 | (unsigned)__builtin_amdgcn_readfirstlane((int)at);
  }
  asm volatile("" : : "v"(from), "v"(scale));
  const char *const slice = p.x + k0, *const scales = p.xs + k0 / 32;
  const int most = rows - 1;
  const auto codes_of = [&](int row, int q) __attribute__((always_inline)) { return (gi4 *)(slice + (unsigned)(min(row, most) * K + q * 16)); };
  const auto scales_of = [&](int row) __attribute__((always_inline)) { return (gi2x *)(scales + (unsigned)(min(row, most) * (K / 32))); };
  constexpr int LOADS = KW == 512 ? 16 : 8;
  const auto row_of = [](int r, int h) __attribute__((always_inline)) { return KW == 512 ? r : 2 * r + h; };
  gi4 *first_codes[LOADS];
  gi2x *first_scales = scales_of(q);
  li4 *into[LOADS];
  li2x *scales_into = (li2x *)&mine[16 * PITCH] + q * (KW / 256);
  li4 *codes_at = (li4 *)&mine[q * PITCH + h];
  lf4 *sums_at = (lf4 *)&mine[q * SP + h * 2];
  UNROLL for (int r = 0; r < LOADS; r++) {
    first_codes[r] = codes_of(row_of(r, h), KW == 512 ? l : q), into[r] = (li4 *)&mine[row_of(r, h) * PITCH + (KW == 512 ? l : q)];
    if (CT == 4 && r < 8 && (KW == 256 || TILES == 1)) asm volatile("" : "+v"(first_codes[r]), "+v"(into[r]));
  }
  const int my_row = wv * EACH + l / PIECES % AT_ONCE, piece = l % PIECES;
  lf4 *parts_at = (lf4 *)&room[my_row * SP + piece];
  unsigned sent_at = (my_row * 4 + p.me) * H_BYTES + group * (CT * 32) + piece * 8;
  unsigned highest = my_row < real ? ~1u : 0;
  unsigned first_shown = p.marks && q < real ? MARK : 0;
  if (CT == 4 && KW == 512 && TILES > 1) asm volatile("" : "+v"(codes_at));
  else if (CT == 4) asm volatile("" : "+v"(first_scales), "+v"(scales_into), "+v"(codes_at), "+v"(sums_at), "+v"(parts_at), "+v"(sent_at), "+v"(highest), "+v"(first_shown));
  unsigned senders = __ballot(my_row < rows && l < AT_ONCE * PIECES);
  int tiles = n;
  asm volatile("" : "+s"(senders), "+s"(tiles));
  Deadline wait;
  if (p.gate && !t)
    while (tag_load(p.gate + group % rows * 32) != (unsigned)p.need) wait.check();
  if (p.tags && t < real)
    while (tag_load(p.tags + t * 32) != (unsigned)p.number) wait.check();
  if (p.marks && !wv && real > 0) {
    const char *line = p.x + (size_t)(group % real) * K + group / real % (K / 512) * 512 + l * 16;
    LOOP for (;;) {
      const u4 v = __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)line, __ATOMIC_RELAXED, "agent"));
      if (!__ballot(max(max(v.x, v.y), max(v.z, v.w)) == MARK)) break;
      wait.check();
    }
  }
  lds_meet();
  const auto load_scales = [&](gi2x *from, li2x *to) __attribute__((always_inline)) {
    if (KW == 512) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)from, (li4 *)to, 0, 8);
    else __builtin_amdgcn_global_load_async_to_lds_b64(from, to, 0, 8);
  };
  const auto load = [&](int at, int l) __attribute__((always_inline)) {
    const int q = l % 16, h = l / 16, part = KW == 512 ? l : q;
    UNROLL for (int r = 0; r < LOADS; r++)
      __builtin_amdgcn_global_load_async_to_lds_b128(codes_of(at * 16 + row_of(r, h), part), (li4 *)&mine[at * TILE + row_of(r, h) * PITCH + part], 0, 8);
    if (l < 16) load_scales(scales_of(at * 16 + q), (li2x *)&mine[at * TILE + 16 * PITCH] + q * (KW / 256));
  };
  if (tiles > 0) {
    UNROLL for (int r = 0; r < LOADS / 2; r++) __builtin_amdgcn_global_load_async_to_lds_b128(first_codes[r], into[r], 0, 8);
    if (l < 16) load_scales(first_scales, scales_into);
    if (TILES > 1 || rows > 8)
      UNROLL for (int r = LOADS / 2; r < LOADS; r++) __builtin_amdgcn_global_load_async_to_lds_b128(first_codes[r], into[r], 0, 8);
  }
  constexpr int LOADED = LOADS + 1, AHEAD = KW == 512 ? 3 : TILES;
  if (TILES > 1) LOOP for (int i = 1; i < min(tiles, AHEAD); i++) load(i, l);
  LOOP for (int i = 0; i < tiles; i++) {
    const int under_way = min(tiles - i, AHEAD);
    if (TILES > 1 && under_way == 4) __builtin_amdgcn_s_wait_asynccnt(LOADED * 3);
    else if (TILES > 1 && under_way == 3) __builtin_amdgcn_s_wait_asynccnt(LOADED * 2);
    else if (TILES > 1 && under_way == 2) __builtin_amdgcn_s_wait_asynccnt(LOADED);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    if (AHEAD < TILES && i + AHEAD < tiles) load(i + AHEAD, l);
    f8 acc[CT];
    const unsigned shown = TILES == 1 ? first_shown : p.marks && i * 16 + q < real ? MARK : 0;
    LOOP for (;;) {
      asm volatile("" : : : "memory");
      v16i a[ST];
      UNROLL for (int s = 0; s < ST; s++) UNROLL for (int k = 0; k < 4; k++) {
        const i4 v = codes_at[i * TILE + s * 8 + k * 2];
        UNROLL for (int e = 0; e < 4; e++) a[s][k * 4 + e] = v[e];
      }
      int ak[ST];
      UNROLL for (int e = 0; e < ST; e += 2) { const v2i v = scales_into[i * TILE * 2 + e / 2]; ak[e] = v[0], ak[e + 1] = v[1]; }
      constexpr int WORDS = ST * 17, LOOKS = WORDS / 2;
      unsigned top[WORDS + LOOKS];
      UNROLL for (int e = 0; e < ST * 16; e++) top[e] = a[e / 16][e % 16];
      UNROLL for (int e = 0; e < ST; e++) top[ST * 16 + e] = ak[e];
      UNROLL for (int j = 0; j < ST * CT; j++) {
        const int s = j / CT, c = j % CT;
        acc[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[c][s], 0, a[s], 0, s ? acc[c] : f8{}, 0, 0, wk[c][s], 0, 0, ak[s], 0, 0);
        UNROLL for (int m = j * LOOKS / (ST * CT); m < (j + 1) * LOOKS / (ST * CT); m++) {
          const unsigned two = max(top[3 * m], top[3 * m + 1]);
          top[WORDS + m] = m + 1 < LOOKS ? max(two, top[3 * m + 2]) : min(two, shown);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
      if (!__ballot(top[WORDS + LOOKS - 1] == MARK)) break;
      wait.check();
      int again = i, lane = l;
      asm volatile("" : "+s"(again), "+v"(lane));
      load(again, lane);
      __builtin_amdgcn_s_wait_asynccnt(0);
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    UNROLL for (int c = 0; c < CT; c++) {
      lf4 *const at = sums_at + i * TILE + c * 4;
      at[0] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
      at[1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
    }
    if (TILES == 1) break;
  }
  lds_meet();
  const auto store = [&](u2 v, unsigned at) __attribute__((always_inline)) {
    UNROLL for (int d = 0; d < 4; d++)
      asm volatile("global_store_b64 %0, %1, %2 scope:SCOPE_SYS" : : "v"(at), "v"(v), "s"(box[d]) : "memory");
  };
  if (FROM_LDS || senders) LOOP for (int turn = 0; turn < tiles * EACH; turn += AT_ONCE) {
    const int i = turn / EACH, row = i * 16 + turn % EACH + my_row;
    f4 v[8];
    UNROLL for (int u = 0; u < 8; u++) v[u] = parts_at[u * ROOM + i * TILE + turn % EACH * SP];
    UNROLL for (int m = 4; m; m >>= 1) UNROLL for (int j = 0; j < m; j++) v[j] = v[2 * j] + v[2 * j + 1];
    const unsigned limit = TILES == 1 && AT_ONCE == EACH ? highest : row < real ? ~1u : 0;
    const u2 sent{min(pack(v[0].x, v[0].y), limit), min(pack(v[0].z, v[0].w), limit)};
    if (FROM_LDS) {
      if (l < AT_ONCE * PIECES) ((u2 *)&out[row * LINE])[piece] = sent;
    } else if (AT_ONCE == EACH) {
      if (__builtin_amdgcn_inverse_ballot_w32(senders)) store(sent, sent_at);
    } else if (row < rows && l < AT_ONCE * PIECES) {
      store(sent, sent_at + turn % EACH * 4 * H_BYTES);
    }
    if (TILES == 1 && AT_ONCE == EACH) break;
  }
  if (FROM_LDS) {
    lds_to_stores(mine);
    lds_meet();
    const int count = min(tiles * 16, rows);
    constexpr int ROWS = 32 / LINE;
    LOOP for (int r0 = wv * ROWS; r0 < count; r0 += NW * ROWS) {
      const int row = r0 + l / LINE;
      const unsigned at = (row * 4 + p.me) * H_BYTES + group * (CT * 32) + l % LINE * 16;
      if (row < count)
        UNROLL for (int d = 0; d < 4; d++)
          __builtin_amdgcn_global_store_async_from_lds_b128((gi4 *)(box[d] + at), (li4 *)&out[row * LINE + l % LINE], 0, 24);
    }
  }
  LOOP for (int row = tiles * 16 + wv; row < rows; row += NW)
    if (l < PIECES) store(u2{0, 0}, (row * 4 + p.me) * H_BYTES + group * (CT * 32) + l * 8);
  if (FROM_LDS) __builtin_amdgcn_s_wait_asynccnt(0);
}
#define KERNEL(NAME, K, CT, TILES, FROM_LDS, REGISTERS, NEXT)                                    \
  extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(REGISTERS)))       \
  void NAME(Args p) {                                                                            \
    PREFETCH_CODE(NEXT);                                                                         \
    if (REGISTERS == 256) asm volatile("" : : : "v239");                                         \
    product<K, CT, TILES, FROM_LDS>(p);                                                          \
  }
KERNEL(send_fp8_2048_1, 2048, 4, 1, false, 256, send_fp8_2048_4)
KERNEL(send_fp8_2048_4, 2048, 4, 4, true, 256, send_fp8_4096_1)
KERNEL(send_fp8_4096_1, 4096, 4, 1, false, 480, send_fp8_4096_4)
KERNEL(send_fp8_4096_4, 4096, 4, 4, true, 480, send_fp8_2048_1_wide)
KERNEL(send_fp8_2048_1_wide, 2048, 8, 1, false, 512, send_fp8_2048_3_wide)
KERNEL(send_fp8_2048_3_wide, 2048, 8, 3, true, 512, code_end)
CODE_END
""".replace("H_BYTES", str(H * 2))
)

_DEFINES: list[str] = []


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(guarded(_SOURCE), 0, (*FLAGS, *_DEFINES))
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def send(comm, codes, scales, x: Rows, k: int, real: torch.Tensor | None) -> None:
    rows, rest = divmod(x.codes.numel(), k + k // 32)
    assert not rest and x.codes.is_contiguous()
    row_codes = x.codes.data_ptr()
    device, stored = codes.device, codes.shape[1]
    skip = 0 if stored == k else comm.rank * k
    box, gate, need = comm.outbox()
    tensors = (codes, scales, x.tags, real)
    pointers = (0 if t is None else t.data_ptr() for t in tensors)
    numbers = (x.number, need, rows, comm.rank, int(x.marks), stored, skip)
    args = struct.pack(
        "<8Q7i4x", row_codes, row_codes + rows * k, *pointers, box, gate, *numbers
    )
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    threads = WAVES * 32
    wide = k == 2048 and rows in WIDE_ROWS
    if wide:
        logger.info_once(
            "Muse output matrix serves in %d groups from %d to %d rows",
            *(H // WIDE_COLUMNS, WIDE_ROWS[0], WIDE_ROWS[-1]),
        )
    grid = (H // (WIDE_COLUMNS if wide else COLUMNS) * threads, 1, 1, threads, 1, 1)
    beside = int(x.tags is not None or x.marks)
    tiles = 1 if rows <= 16 else 3 if wide else 4
    fn = _function(f"send_fp8_{k}_{tiles}{'_wide' if wide else ''}", device.index)
    rc = _launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, beside)
    _check(rc, "product that sends its rows")
