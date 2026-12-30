# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate, value and down of the feed-forward half of a DFlash2 block in one launch, up to 64 rows.
Same results as `draft_half_gfx1250`."""

import ctypes
import functools
import struct

import torch

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import _launcher

from ..stages import tag_set
from .draft_half_gfx1250 import _THREADS, INNER, MAX_ROWS, STREAM

GROUPS = INNER // 32
_FORMS = (8, 16, 32, 64)

_SOURCE = STREAM + r"""
constexpr int GROUPS = INNER / 32, WIDE = 64;
constexpr int UP = H / NW / KS * 2, DOWN = INNER / NW / KS;
struct Args {
  const char *x, *up, *down; char *y; const f4 *table; const char *coefs; const unsigned *before; unsigned *tags;
  char *const *box; const unsigned *emptied; int need, number, rows, me, emptied_need;
};
__device__ inline int first_strip(int id) {
  const int q = id / 8 * 4 + id % 4, half = id / 4 % 2;
  return id < WIDE ? (q / 8 * 2 + half) * 24 + q % 8 * 3 : WIDE * 3 + (id - WIDE) * 2;
}
template <int XR> __device__ __forceinline__ b16 row_operand(const i4 *tile, int s) {
  const int l = threadIdx.x % 32;
  const i4 *at = &tile[l % (XR < 16 ? XR : 16) * PITCH + s * 4 + l / 16 * 2];
  return __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])});
}

__device__ inline unsigned *tag_of(unsigned *tags, int id) { return tags + id / 4 * 64 + id % 4; }

template <int RT, int XR, int HELD, int QU, int XS_UP, int QD, int XS_DOWN> __device__ inline void both(const Args &p) {
  static_assert(HELD + QU <= UP && HELD + QD <= DOWN);
  constexpr int XU = XR * PITCH, SP = 17, LOADS = XR / 2;
  constexpr int AT_UP = QU * WU, AT_DOWN = QD * WU;
  constexpr int ONE = AT_UP + XS_UP * XU, TWO = AT_DOWN + XS_DOWN * XU, MINE = ONE > TWO ? ONE : TWO;
  static_assert(PITCH == SP);
  __shared__ __align__(16) i4 room[NW * MINE];
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = uni(t / 32), group = uni(blockIdx.x), id = uni(by_chiplet(blockIdx.x));
  const bool wide = group < WIDE;
  const int strip = uni(first_strip(id));
  char *box[4];
#pragma unroll
  for (int d = 0; d < 4; d++) box[d] = p.box[d];
  const int packs = wide ? 12 : 8, pack_ = q % packs;
  const f4 t0 = p.table[strip * 4 + pack_], t1 = p.table[H / 4 + strip * 4 + pack_];
  i4 *const mine = room + wv * MINE;
  const int turn = group % (UP / 2), turn_down = group % DOWN;
  auto step = [&](int j) { const int k = j + turn; return (long)wv * (H / NW * 2) + (k >= UP / 2 ? k - UP / 2 : k) * (KS * 2); };
  auto step_down = [&](int j) { const int k = j + turn_down; return (long)wv * (INNER / NW * 2) + (k >= DOWN ? k - DOWN : k) * (KS * 2); };
  auto load_w = [&](int n) __attribute__((always_inline)) {
    i4 *const to = &mine[(n < UP ? n % QU : (n - UP) % QD) * WU];
    if (n < UP) {
      move_rows(p.up + (size_t)(n % 2 * INNER + id * 32) * (H * 2) + step(n / 2), to, 32, H * 2);
    } else {
      const int d = n - UP;
      const bool third = wide && d % 2;
      move_rows(p.down + (size_t)(strip * 16 + (third ? 32 : 0)) * (INNER * 2) + step_down(wide ? d / 2 : d), to, third ? 16 : 32, INNER * 2);
    }
  };
  b16 a[HELD][2][ST], b[RT][ST];
  auto take_w = [&](int n) __attribute__((always_inline)) {
    const int slot = n < UP ? n % QU : (n - UP) % QD, reg = n < UP ? n % HELD : (n - UP) % HELD;
    asm volatile("" : : : "memory");
#pragma unroll
    for (int c = 0; c < 2; c++)
#pragma unroll
      for (int s = 0; s < ST; s++) a[reg][c][s] = operand(&mine[slot * WU + c * 16 * PITCH], s);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
  };
  auto load_x = [&](const char *row, int pitch, int place, auto steps) __attribute__((always_inline)) {
    const unsigned lane = h * pitch + q * 16, at = (unsigned)(unsigned long)(li4 *)&mine[place + h * PITCH + q];
    auto eight = [&](const char *from, unsigned at) __attribute__((always_inline)) {
#pragma unroll
      for (int k = 0; k < BLOCK / 2; k++)
        __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(from + (long)k * 2 * pitch + (size_t)lane), (li4 *)(unsigned long)(at + k * 2 * PITCH * 16), 0, 8);
    };
    if constexpr (decltype(steps)::value > 1) {
#pragma unroll
      for (int r = 0; r < XR; r += BLOCK) eight(row + (long)r * pitch, at + r * PITCH * 16);
    } else {
#pragma clang loop unroll(disable)
      for (int r = 0; r < p.rows; r += BLOCK) eight(row + (long)r * pitch, at + r * PITCH * 16);
    }
  };
  auto take_x = [&](int place) __attribute__((always_inline)) {
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int s = 0; s < ST; s++) b[r][s] = row_operand<XR>(&mine[place + r * 16 * PITCH], s);
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
  };
  auto store_sums = [&](const auto &acc, int place, auto tiles) __attribute__((always_inline)) {
    if (q < XR)
#pragma unroll
      for (int r = 0; r < RT; r++)
#pragma unroll
        for (int c = 0; c < decltype(tiles)::value; c++) {
          f4 *at = (f4 *)mine + (place + (r * 16 + q) * SP + c * 4 + h * 2);
          at[0] = f4{acc[r][c][0], acc[r][c][1], acc[r][c][2], acc[r][c][3]}, at[1] = f4{acc[r][c][4], acc[r][c][5], acc[r][c][6], acc[r][c][7]};
        }
  };
  auto sum = [&](int place, int row, int four) __attribute__((always_inline)) {
    f4 s[NW];
#pragma unroll
    for (int v = 0; v < NW; v++) s[v] = ((const f4 *)room)[v * MINE + place + row * SP + four];
#pragma unroll
    for (int n = NW / 2; n; n >>= 1)
#pragma unroll
      for (int i = 0; i < n; i++) s[i] = s[2 * i] + s[2 * i + 1];
    return s[0];
  };

  auto fill = [&](auto first, auto queue) __attribute__((always_inline)) {
    constexpr int N = decltype(first)::value, Q = decltype(queue)::value;
#pragma unroll
    for (int n = 0; n < Q; n++) load_w(N + n);
    each_portion([&](auto which) __attribute__((always_inline)) {
      constexpr int P = decltype(which)::value;
      MOVES_LEFT(Q - 1);
      take_w(N + P);
      load_w(N + P + Q);
    }, std::make_integer_sequence<int, HELD>{});
  };

  auto first_rows = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int j = 0; j < XS_UP; j++) load_x(p.x + step(j), H * 2, AT_UP + j * XU, Int<XS_UP>{});
  };
  const bool there = !__ballot(l < STRIPS / NW && tag_load(p.before + (wv * (STRIPS / NW) + l) * 32) != (unsigned)p.need);
  if (there) first_rows();
  fill(Int<0>{}, Int<QU>{});
  if (!there) {
    await_tags(p.before, wv * (STRIPS / NW), STRIPS / NW, p.need);
    first_rows();
  }
  {
    f8 acc[RT][4];
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int c = 0; c < 4; c++) acc[r][c] = f8{};
    each_portion([&](auto which) __attribute__((always_inline)) {
      constexpr int P = decltype(which)::value, J = P / 2, C0 = P % 2 * 2, LAST = UP / 2 - 1, NEXT = P + HELD;
      if constexpr (P % 2 == 0) {
        landed<(XS_UP - 1 < LAST - J ? XS_UP - 1 : LAST - J) * LOADS>();
        take_x(AT_UP + J % XS_UP * XU);
        if constexpr (J + XS_UP <= LAST) load_x(p.x + step(J + XS_UP), H * 2, AT_UP + J % XS_UP * XU, Int<XS_UP>{});
      }
      APART();
#pragma unroll
      for (int s = 0; s < ST; s++)
#pragma unroll
        for (int r = 0; r < RT; r++)
#pragma unroll
          for (int c = 0; c < 2; c++) acc[r][C0 + c] = MMA(a[P % HELD][c][s], b[r][s], acc[r][C0 + c]);
      APART();
      if constexpr (NEXT < UP) {
        MOVES_LEFT((NEXT + QU < UP ? QU - 1 : UP - 1 - NEXT));
        take_w(NEXT);
        if constexpr (NEXT + QU < UP) load_w(NEXT + QU);
      }
    }, std::make_integer_sequence<int, UP>{});
    store_sums(acc, AT_UP, Int<4>{});
  }
  meet();
  unsigned out[RT];
#pragma unroll
  for (int i = 0; i < RT; i++) {
    const int r = i * 16 + wv * 2 + h;
    const f4 u = sum(AT_UP, r, q / 2), v = sum(AT_UP, r, 8 + q / 2);
    float z[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const float s = bf(q % 2 ? u[2 + e] : u[e]);
      z[e] = bf(s / (1.f + __builtin_amdgcn_exp2f(-s * 1.44269504088896341f))) * bf(q % 2 ? v[2 + e] : v[e]);
    }
    out[i] = pack(z[0], z[1]);
  }
  APART();
#pragma unroll
  for (int i = 0; i < RT; i++) {
    const int r = i * 16 + wv * 2 + h;
    if (r < p.rows) *(unsigned *)(p.y + (size_t)r * (INNER * 2) + id * 64 + q * 4) = out[i];
  }
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  meet();
  if (t == 0) tag_store(tag_of(p.tags, id), (unsigned)p.number);

  fill(Int<UP>{}, Int<QD>{});
  {
    Deadline wait;
#pragma clang loop unroll(disable)
    while (__ballot(l < GROUPS / NW && tag_load(tag_of(p.tags, wv * (GROUPS / NW) + l)) != (unsigned)p.number)) wait.check();
  }
#pragma unroll
  for (int j = 0; j < (XS_DOWN < DOWN ? XS_DOWN : DOWN); j++) load_x(p.y + step_down(j), INNER * 2, AT_DOWN + j * XU, Int<XS_DOWN>{});
  float c0[RT], c1[RT];
#pragma unroll
  for (int i = 0; i < RT; i++) {
    const int r = min(i * 16 + wv * 2 + h, p.rows - 1), at = strip + pack_ / 4;
    const unsigned short *co = (const unsigned short *)(p.coefs + ((size_t)(at / 4) * MAXR + r) * 16) + at % 4;
    c0[i] = coef(co), c1[i] = coef(co + 4);
  }
  if (p.emptied) await_tags(p.emptied, wv * 8, min(p.rows - wv * 8, 8), p.emptied_need);
  auto multiply = [&](auto strips) __attribute__((always_inline)) {
    constexpr int S = decltype(strips)::value, PORT = S == 3 ? 2 : 1, ALL = DOWN * PORT;
    f8 acc[RT][S];
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int c = 0; c < S; c++) acc[r][c] = f8{};
    each_portion([&](auto which) __attribute__((always_inline)) {
      constexpr int P = decltype(which)::value, J = P / PORT, NEXT = P + HELD, LAST = DOWN - 1;
      if constexpr (P % PORT == 0) {
        landed<(XS_DOWN - 1 < LAST - J ? XS_DOWN - 1 : LAST - J) * LOADS>();
        take_x(AT_DOWN + J % XS_DOWN * XU);
        if constexpr (J + XS_DOWN <= LAST) load_x(p.y + step_down(J + XS_DOWN), INNER * 2, AT_DOWN + J % XS_DOWN * XU, Int<XS_DOWN>{});
      }
      APART();
#pragma unroll
      for (int s = 0; s < ST; s++)
#pragma unroll
        for (int r = 0; r < RT; r++)
#pragma unroll
          for (int c = 0; c < (P % PORT ? 1 : 2); c++) acc[r][P % PORT * 2 + c] = MMA(a[P % HELD][c][s], b[r][s], acc[r][P % PORT * 2 + c]);
      APART();
      if constexpr (NEXT < ALL) {
        MOVES_LEFT((NEXT + QD < ALL ? QD - 1 : ALL - 1 - NEXT));
        take_w(UP + NEXT);
        if constexpr (NEXT + QD < ALL) load_w(UP + NEXT + QD);
      }
    }, std::make_integer_sequence<int, ALL>{});
    store_sums(acc, AT_DOWN, Int<S>{});
  };
  if (wide) multiply(Int<3>{}); else multiply(Int<2>{});
  meet();
  u2 sent[RT];
#pragma unroll
  for (int i = 0; i < RT; i++) {
    const int r = min(i * 16 + wv * 2 + h, p.rows - 1);
    const bool first = r % BLOCK == 0;
    const f4 u = sum(AT_DOWN, r, pack_), v = sum(AT_DOWN, first ? r : r - 1, pack_);
    float z[4];
#pragma unroll
    for (int e = 0; e < 4; e++) z[e] = (t0[e] + c0[i]) * u[e] + (first ? 0.f : (t1[e] + c1[i]) * v[e]);
    sent[i] = u2{min(pack(z[0], z[1]), ~1u), min(pack(z[2], z[3]), ~1u)};
  }
  APART();
  if (q < packs)
#pragma unroll
    for (int i = 0; i < RT; i++) {
      const int r = i * 16 + wv * 2 + h;
      if (r < p.rows) {
        const long to = ((long)r * 4 + p.me) * 2 * (H * 2) + strip * 32 + q * 8;
#pragma unroll
        for (int d = 1; d <= 4; d++) asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(box[(p.me + d) % 4] + to), "v"(sent[i]) : "memory");
      }
    }
}
KERNEL void half_all_8(Args p) { PREFETCH_CODE(half_all_16); both<1, 8, 4, 4, 2, 3, 6>(p); }
KERNEL void half_all_16(Args p) { PREFETCH_CODE(half_all_32); both<1, 16, 4, 4, 1, 3, 3>(p); }
KERNEL void half_all_32(Args p) { PREFETCH_CODE(half_all_64); both<2, 32, 4, 3, 1, 3, 1>(p); }
KERNEL void half_all_64(Args p) { PREFETCH_CODE(code_end); both<4, 64, 2, 2, 1, 2, 1>(p); }
CODE_END
"""


def form(rows: int) -> int:
    """The rows a kernel is made for."""
    return next(n for n in _FORMS if rows <= n)


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class OneLaunch:

    def __init__(self, comm, device: torch.device) -> None:
        self.comm, self.device = comm, device
        self.tags = tag_set(device, GROUPS // 4 * 64)
        for rows in _FORMS:
            _function(f"half_all_{rows}", device.index)

    def __call__(
        self,
        x: torch.Tensor,
        rows: int,
        gate_up: torch.Tensor,
        inner: torch.Tensor,
        down: torch.Tensor,
        behind: torch.Tensor,
        coefs: torch.Tensor,
        tags: torch.Tensor,
        numbers: tuple[int, int],
        emptied: tuple[int, int],
    ) -> None:
        assert 0 < rows <= MAX_ROWS and rows % 8 == 0
        need, number = numbers
        tensors = (x, gate_up, down, inner, behind, coefs, tags, self.tags)
        address = [*(t.data_ptr() for t in tensors), self.comm.outbox(1), emptied[0]]
        args = struct.pack(
            "<10Q5i4x", *address, need, number, rows, self.comm.rank, emptied[1]
        )
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        grid = (GROUPS * _THREADS, 1, 1, _THREADS, 1, 1)
        fn = _function(f"half_all_{form(rows)}", self.device.index)
        params = ctypes.addressof(extra)
        _check(_launcher()(fn, *grid, 0, stream, None, params, None, None, 1), "half_all")
