# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two matrix products around attention: QKV up to 448 rows, cut over the inputs; output
projection up to 32 rows, cut over the columns. BF16 rows [T, K] and weights [N, K]."""

import ctypes
import functools
import struct

import torch

from .boundary_gfx1250 import _check, _hip, compile_hip
from .window_attention_gfx1250 import COMMON, PART_ROWS, _launcher

MAX_ROWS = PART_ROWS
TILES_FROM = 37
MAX_ROWS_OUTPUT = 32
PARTS = 4
_COLUMNS = 80
_WIDE = 96
FEW_ROWS = 16
_THREADS = 256

_SOURCE = COMMON + r"""
#ifndef BULK
#define BULK 8
#endif
constexpr int NT = 256, NW = NT / 32, KS = 2048, KC = KS / NW, ST = KC / 32;
constexpr int ROWS = PART_ROWS;
constexpr int BATCH = 36;
constexpr int PITCH = KC * 2 / 16 + 1;
constexpr int SLOTS = 4, ROOM = SLOTS * 16 * PITCH;
template <int CT> __device__ inline void load_weights(const char *w, long row, i4 *mine, b16 (&b)[CT][ST]) {
  const int l = threadIdx.x % 32, q = l % 16, h = l / 16;
  auto fetch = [&](int tile) {
#pragma unroll
    for (int i = 0; i < 16; i++)
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(w + (tile * 16 + i) * row + l * 16), (li4 *)&mine[(tile % SLOTS * 16 + i) * PITCH + l], 0, 0);
  };
  constexpr int AHEAD = CT < 3 ? CT : 3;
#pragma unroll
  for (int c = 0; c < AHEAD; c++) fetch(c);
#pragma unroll
  for (int c = 0; c < CT; c++) {
    if (c + 2 < CT) __builtin_amdgcn_s_wait_asynccnt(32);
    else if (c + 1 < CT) __builtin_amdgcn_s_wait_asynccnt(16);
    else __builtin_amdgcn_s_wait_asynccnt(0);
#pragma unroll
    for (int s = 0; s < ST; s++) {
      const i4 *at = &mine[(c % SLOTS * 16 + q) * PITCH + s * 4 + h * 2];
      b[c][s] = __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])});
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (c + AHEAD < CT) fetch(c + AHEAD);
  }
}
template <int CT, int SP> __device__ inline void multiply(const i4 *mine, i4 *sums, int rows, const b16 (&w)[CT][ST]) {
  const int l = threadIdx.x % 32, q = l % 16, h = l / 16;
#pragma clang loop unroll(disable)
  for (int r0 = 0; r0 < rows; r0 += 16) {
    const int row = r0 + q;
    b16 x[ST];
#pragma unroll
    for (int s = 0; s < ST; s++) {
      const i4 *at = &mine[row * PITCH + s * 4 + h * 2];
      x[s] = row < rows ? __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])}) : b16{};
    }
    f8 acc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) {
      acc[c] = f8{};
#pragma unroll
      for (int s = 0; s < ST; s++) acc[c] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, w[c][s], 0, x[s], 0, acc[c], 0, 0);
    }
    const int place = min(row, rows);
#pragma unroll
    for (int c = 0; c < CT; c++) {
      f4 *to = (f4 *)&sums[place * SP + c * 4 + h * 2];
      to[0] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
      to[1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
    }
  }
  __syncthreads();
}
__device__ inline void lds_meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <int SP> __device__ inline f4 total(const i4 *room, int at, int row) {
  f4 s[NW];
#pragma unroll
  for (int i = 0; i < NW; i++) s[i] = *(const f4 *)&room[i * ROOM + at + row * SP + threadIdx.x % 32];
#pragma unroll
  for (int n = NW / 2; n; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
  return s[0];
}
__device__ __forceinline__ void load_rows(const char *slice, long row_bytes, int first, int rows, i4 *mine) {
  const int l = threadIdx.x % 32;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = min(first + i, rows - 1);
    __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(slice + r * row_bytes + l * 16), (li4 *)&mine[r * PITCH + l], 0, BULK);
  }
}
__device__ inline void marked_rows(const char *x, int real, i4 *mine) {
  const int l = threadIdx.x % 32, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  constexpr long ROW = KS * 2;
  Deadline wait;
  if (!wv && real > 0) {
    const char *line = x + (size_t)(blockIdx.x % real) * ROW + blockIdx.x / real % NW * (KC * 2) + l * 16;
#pragma clang loop unroll(disable)
    for (;;) {
      const u4 v = __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)line, __ATOMIC_RELAXED, "agent"));
      if (!__ballot(marked(v.xy) || marked(v.zw))) break;
      wait.check();
    }
  }
  __syncthreads();
  const char *slice = x + wv * (KC * 2);
  unsigned open = (1u << (real + 7) / 8) - 1;
#pragma clang loop unroll(disable)
  while (open) {
#pragma clang loop unroll(disable)
    for (unsigned left = open; left; left &= left - 1) load_rows(slice, ROW, __builtin_ctz(left) * 8, real, mine);
    __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
#pragma clang loop unroll(disable)
    for (unsigned left = open; left; left &= left - 1) {
      const int block = __builtin_ctz(left);
      u4 v[8];
      unsigned top = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = *(const u4 *)&mine[min(block * 8 + i, real - 1) * PITCH + l];
#pragma unroll
      for (int i = 0; i < 8; i++) top = max(top, max(max(v[i].x, v[i].y), max(v[i].z, v[i].w)));
      if (!__ballot(top == MARK)) open &= ~(1u << block);
    }
    if (open) wait.check();
  }
}
struct QkvArgs {
  const char *x, *w; float *sums, *other;
  const unsigned *gate; char *out; const int *real; int rows, cols, need;
};
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
constexpr int SUMS_AT = BATCH * PITCH;

struct MarkArgs { char *first, *second; long part; int pieces, more, launched; };
extern "C" __global__ __launch_bounds__(NT) void mark_buffers(MarkArgs p) {
#pragma clang loop unroll(disable)
  for (int i = blockIdx.x * NW + threadIdx.x / 32; i < 4 * p.pieces + p.more; i += p.launched * NW) {
    const int part = i / p.pieces;
    ((u4 *)(part < 4 ? p.first + part * p.part + (size_t)(i % p.pieces) * 512 : p.second + (size_t)(i - 4 * p.pieces) * 512))[threadIdx.x % 32] = u4{MARK, MARK, MARK, MARK};
  }
}
KERNEL void qkv_product(QkvArgs p) {
  PREFETCH_CODE(output_product);
  constexpr int CT = 5, COLS = CT * 16, K = 8192, PARTS = K / KS, SP = COLS / 4 + 1;
  static_assert(SUMS_AT + (BATCH + 1) * SP <= ROOM);
  __shared__ i4 room[NW * ROOM];
  const int t = threadIdx.x, l = t % 32, wv = __builtin_amdgcn_readfirstlane(t / 32);
  int block = blockIdx.x / PARTS, part = blockIdx.x % PARTS;
  if (p.cols == 2560) {
    const int id = by_chiplet(blockIdx.x), at = id / 8, half = id >> 2 & 1;
    part = id % 4;
    block = at < 13 ? half * 13 + at : (int)((half ? 0x1f1e1bu : 0x1d1c1au) >> (at - 13) * 8 & 31);
  }
  i4 *const mine = &room[wv * ROOM];
  const size_t k0 = part * KS + wv * KC;
  const size_t place = (size_t)part * ROWS * p.cols + block * COLS;
  b16 w[CT][ST];
  load_weights<CT>(p.w + ((size_t)block * COLS * K + k0) * 2, K * 2, mine, w);
  auto mark = [&](int from, int to) {
#pragma unroll
    for (int r = from + wv; r < to; r += NW)
      *(u4 *)(p.other + place + (size_t)r * p.cols + l * 4) = u4{MARK, MARK, MARK, MARK};
  };
  if (l < COLS / 4) mark(0, 32);
  if (l < COLS / 4 && p.rows > 32) mark(32, 64);
  if (p.out)
#pragma clang loop unroll(disable)
    for (int i = *p.real * (KS * 2 / 512) + blockIdx.x * NW + wv; i < p.rows * (KS * 2 / 512); i += p.cols / COLS * PARTS * NW)
      ((u4 *)(p.out + (size_t)i * 512))[l] = u4{0, 0, 0, 0};
  __syncthreads();
  if (p.gate) {
    if (t < p.rows) {
      Deadline wait;
#pragma clang loop unroll(disable)
      while (tag_load(p.gate + t * 32) != (unsigned)p.need)
        wait.check();
    }
    __syncthreads();
  }
  // The weights stay in registers, the rows pass through the LDS.
  const int pass = p.rows <= BATCH ? BATCH : 32;
#pragma clang loop unroll(disable)
  for (int r0 = 0; r0 < p.rows; r0 += pass) {
    const int n = min(p.rows - r0, pass);
#pragma clang loop unroll(disable)
    for (int r = 0; r < n; r += 8) load_rows(p.x + (r0 * (size_t)K + k0) * 2, K * 2, r, n, mine);
    __builtin_amdgcn_s_wait_asynccnt(0);
    if (r0) lds_meet();
    multiply<CT, SP>(mine, mine + SUMS_AT, n, w);
    if (l < COLS / 4)
#pragma clang loop unroll(disable)
      for (int r = wv; r < n; r += NW) {
        const f4 s = total<SP>(room, SUMS_AT, r);
        asm volatile("global_store_b128 %0, %1, off scope:" HAND : : "v"(p.sums + place + (size_t)(r0 + r) * p.cols + l * 4), "v"(s) : "memory");
      }
  }
}

struct OutArgs { const char *x, *w; unsigned short *y; const int *real; int rows, cols, wide, me; char *const *box; const unsigned *gate; int need; };
template <int CT> __device__ inline void output(const OutArgs &p, i4 *room, int first) {
  constexpr int SP = CT * 4 + 1;
  static_assert(SUMS_AT + (BATCH + 1) * SP <= ROOM);
  const int t = threadIdx.x, l = t % 32, wv = __builtin_amdgcn_readfirstlane(t / 32);
  i4 *const mine = &room[wv * ROOM];
  b16 w[CT][ST];
  load_weights<CT>(p.w + ((size_t)first * KS + wv * KC) * 2, KS * 2, mine, w);
  const int real = __builtin_amdgcn_readfirstlane(*p.real);
  char *box[4] = {};
  if (p.box)
#pragma unroll
    for (int d = 0; d < 4; d++) box[d] = p.box[d];
  if (p.gate && !t)
    for (Deadline wait; tag_load(p.gate + blockIdx.x % p.rows * 32) != (unsigned)p.need;) wait.check();
  __syncthreads();
  marked_rows(p.x, real, mine);
  multiply<CT, SP>(mine, mine + SUMS_AT, real, w);
  if (l < CT * 4)
#pragma clang loop unroll(disable)
    for (int r = wv; r < p.rows; r += NW) {
      const f4 s = r < real ? total<SP>(room, SUMS_AT, r) : f4{0, 0, 0, 0};
      const u2 v{pack(s.x, s.y), pack(s.z, s.w)};
      if (!p.box) {
        ((u2 *)(p.y + (size_t)r * p.cols + first))[l] = v;
        continue;
      }
      const u2 sent{min(v.x, ~1u), min(v.y, ~1u)};
      const long at = ((long)r * 4 + p.me) * 2 * 16384 + first * 2 + l * 8;
#pragma unroll
      for (int d = 1; d <= 4; d++)
        asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(box[(p.me + d) % 4] + at), "v"(sent) : "memory");
    }
}
KERNEL void output_product(OutArgs p) {
  PREFETCH_CODE(code_end);
  __shared__ i4 room[NW * ROOM];
  const int b = blockIdx.x;
  if (b < p.wide) output<4>(p, room, b * 64);
  else output<2>(p, room, p.wide * 64 + (b - p.wide) * 32);
}
CODE_END
"""


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def _launch(name: str, args: bytes, groups: int, device: torch.device, beside: bool) -> None:
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (groups * _THREADS, 1, 1, _THREADS, 1, 1)
    fn = _function(name, device.index)
    rc = _launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(beside))
    _check(rc, name)


class AttentionProducts:
    """Both products and the buffers between them and attention, shared by all layers."""

    MAX_ROWS = MAX_ROWS
    MAX_ROWS_OUTPUT = MAX_ROWS_OUTPUT

    def __init__(self, columns: int, inner: int, device: torch.device) -> None:

        def pair(*shape: int) -> list[torch.Tensor]:
            return [
                torch.full(shape, -1, dtype=torch.int32, device=device) for _ in range(2)
            ]

        self.sums = pair(PARTS, MAX_ROWS, columns)
        self.outputs = pair(MAX_ROWS, inner // 2)
        self.turn, self.rows = 1, 0
        from . import row_tiles_gfx1250

        self.tiles = row_tiles_gfx1250.launch_qkv
        row_tiles_gfx1250.prepare_qkv(device)
        _function("qkv_product", device.index)
        _function("output_product", device.index)
        _function("mark_buffers", device.index)

    @staticmethod
    def takes(qkv: torch.Tensor, output: torch.Tensor) -> bool:
        return (
            all(w.dim() == 2 and w.dtype == torch.bfloat16 for w in (qkv, output))
            and all(w.is_contiguous() for w in (qkv, output))
            and qkv.shape[1] == 8192
            and qkv.shape[0] % _COLUMNS == qkv.shape[0] % 64 == 0
            and output.shape[1] == 2048
            and output.shape[0] >= _WIDE * 64
            and output.shape[0] % 32 == 0
        )

    def serves(self, x: torch.Tensor) -> bool:
        return (
            0 < x.shape[0] <= MAX_ROWS
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )

    def qkv(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        gate: tuple | None,
        first: bool,
        real: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows, columns = x.shape[0], weight.shape[0]
        args = self.qkv_args(x, weight, gate, first, real)
        if rows >= TILES_FROM:
            self.tiles(args, columns, x.device, gate is not None)
        else:
            groups = columns // _COLUMNS * PARTS
            _launch("qkv_product", args, groups, x.device, gate is not None)
        return self.sums[self.turn]

    def qkv_args(self, x, weight, gate, first, real) -> bytes:
        rows, columns = x.shape[0], weight.shape[0]
        assert x.is_contiguous() and x.dtype == torch.bfloat16 and 0 < rows <= MAX_ROWS
        if first and self.turn != 1:
            raise RuntimeError(
                "Ergo: the last step used the attention buffers an odd number of times or was "
                "aborted; restart the server"
            )
        e = self.turn = 0 if first else 1 - self.turn
        self.rows = rows
        out = None if real is None else self.outputs[e]
        tags, need = (None, 0) if gate is None else gate[:2]
        tensors = (x, weight, self.sums[e], self.sums[1 - e], tags, out, real)
        pointers = (0 if t is None else t.data_ptr() for t in tensors)
        return struct.pack("<7Q3i4x", *pointers, rows, columns, need)

    def attention_output(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = max(self.rows, MAX_ROWS_OUTPUT)
        return self.outputs[self.turn], self.outputs[1 - self.turn][:rows]

    def output(
        self,
        weight: torch.Tensor,
        rows: int,
        real: torch.Tensor,
        y: torch.Tensor | None = None,
        comm=None,
    ) -> torch.Tensor | None:
        columns = weight.shape[0]
        assert rows <= MAX_ROWS_OUTPUT
        if comm is not None:
            assert columns == 8192 and y is None
        elif y is None:
            y = torch.empty(rows, columns, dtype=torch.bfloat16, device=weight.device)
        if y is not None:
            assert y.shape == (rows, columns) and y.is_contiguous()
            assert y.dtype == torch.bfloat16
        tensors = (self.outputs[self.turn], weight, y, real)
        pointers = (0 if t is None else t.data_ptr() for t in tensors)
        me, *box = (0, 0, 0, 0) if comm is None else (comm.rank, *comm.outbox())
        wide = columns // 64 if rows <= FEW_ROWS else _WIDE
        args = struct.pack("<4Q4i2Qi4x", *pointers, rows, columns, wide, me, *box)
        groups = wide + (columns - wide * 64) // 32
        _launch("output_product", args, groups, weight.device, True)
        return y

    def close(self) -> None:
        if self.turn:
            return
        first, second = self.sums[0], self.outputs[0]
        pieces = [self.rows * x.shape[-1] * 4 // 512 for x in (first, second)]
        pointers = (first.data_ptr(), second.data_ptr(), first[0].numel() * 4)
        args = struct.pack("<3Q3i4x", *pointers, *pieces, 64)
        _launch("mark_buffers", args, 64, first.device, True)
        self.turn = 1
