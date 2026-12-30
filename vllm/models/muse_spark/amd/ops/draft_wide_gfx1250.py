# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 matrices of a DFlash2 block for 65 to 128 rows: y = x @ w.T, a workgroup has all rows, 80
or 128 columns and a part of the inputs."""

import ctypes
import functools
import struct

import torch

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip

from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON

from ..stages import tag_set

MAX_ROWS = 128
MAX_GROUPS = 224
_THREADS = 128
_LINE = 32

_SOURCE = COMMON + r"""
constexpr int KS = 128, PITCH = KS * 2 / 16 + 1;
__device__ inline int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ inline float bf(float f) { return (float)(__bf16)f; }
#define MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, 0, 0)
#define APART() __builtin_amdgcn_sched_barrier(0)
__device__ inline void meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ b16 operand(const i4 *tile, int s) {
  const int l = threadIdx.x % 32;
  const i4 *at = &tile[l % 16 * PITCH + s * 4 + l / 16 * 2];
  return __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, at[0]), __builtin_bit_cast(b8, at[1])});
}
typedef int v4s __attribute__((vector_size(16)));
typedef int v8s __attribute__((vector_size(32)));
template <bool ONCE = true> __device__ __forceinline__ void move_rows(const char *from, const i4 *to, int rows, int pitch) {
  static_assert(PITCH == 17);
  const unsigned long long at = (unsigned long long)from;
  const v4s where = {1, uni((int)(unsigned long)(const li4 *)to), uni((int)at), uni((int)((unsigned)(at >> 32) | 1u << 31))};
  const v8s shape = {3 << 25 | 5 << 22 | 1 << 20, 256 << 16, rows << 16, 256 << 16, rows, pitch, 0, 0};
  if constexpr (ONCE) asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 th:TH_LOAD_NT\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
  else asm volatile("s_wait_alu depctr_va_sdst(0) depctr_sa_sdst(0)\n\ts_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(shape) : "memory");
}
template <int N> struct Int { static constexpr int value = N; };
constexpr int WAVES = 4, THREADS = 128;
struct WideArgs { const char *x, *w; char *y, *parts; unsigned *mail; int rows, columns, number, groups; };
struct BesideArgs { const unsigned *gate; unsigned *done; int need, ready; };
struct PartArgs { const float *before; int last, pad; };
template <int CT, int RT, int K, int PARTS, bool SILU, bool BESIDE, int PITCHK = K, bool PART = false> __device__ inline void wide(const WideArgs &p, const BesideArgs &q_, const PartArgs &p_ = {}) {
  constexpr int KG = K / PARTS, KWAVE = KG / WAVES, STEPS = KWAVE / KS, XU = RT * 16 * PITCH, UNITS = XU + CT * 16 * PITCH;
  constexpr int COLS = CT * 16, OUT = SILU ? COLS / 2 : COLS, PIECES = CT * 4, SP = PIECES + 1;
  static_assert(KG % (WAVES * KS) == 0 && KG * PARTS == K);
  constexpr int EACH = (RT * 16 + PARTS - 1) / PARTS, SUMS = WAVES * RT * 16 * SP + (PARTS - 1) * (EACH * PIECES + THREADS);
  constexpr int SHARED = WAVES * UNITS > SUMS ? WAVES * UNITS : SUMS;
  __shared__ __align__(16) i4 room[SHARED];
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = uni(t / 32);
  const int id = uni(eights_by_half(blockIdx.x)), part = id % PARTS, block = id / PARTS, first = block * OUT;
  if (first >= p.columns) return;
  const int mine = min(OUT, p.columns - first), rows = p.rows;
  const long k0 = ((long)part * KG + wv * KWAVE) * 2;
  i4 *const slot = room + wv * UNITS;
  const int turn = uni(block) % STEPS;
  auto place = [&](int j) __attribute__((always_inline)) { return k0 + (j + turn - (j + turn >= STEPS ? STEPS : 0)) * (KS * 2); };
  auto load = [&](int j, auto both) __attribute__((always_inline)) {
    const long at = place(j);
    if constexpr (decltype(both)::value) move_rows<false>(p.x + at, slot, rows, PITCHK * 2);
    if constexpr (SILU) {
      move_rows(p.w + (size_t)first * (PITCHK * 2) + at, slot + XU, mine, PITCHK * 2);
      move_rows(p.w + (size_t)(p.columns + first) * (PITCHK * 2) + at, slot + XU + OUT * PITCH, mine, PITCHK * 2);
    } else move_rows(p.w + (size_t)first * (PITCHK * 2) + at, slot + XU, mine, PITCHK * 2);
  };
  if constexpr (BESIDE) {
    load(0, Int<0>{});
    if (q_.gate) {
      Deadline wait;
#pragma clang loop unroll(disable)
      while (__ballot(t < rows && tag_load(q_.gate + t * 32) != (unsigned)q_.need)) wait.check();
      meet();
    }
    move_rows<false>(p.x + place(0), slot, rows, PITCHK * 2);
  } else load(0, Int<1>{});
  f8 acc[RT][CT];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int c = 0; c < CT; c++) acc[r][c] = f8{};
  constexpr int RING = (RT * CT + 4 * (RT + CT)) * 8 <= 880 ? 4 : 3;
  b16 a[RING][CT], b[RING][RT];
  auto take = [&](auto which) __attribute__((always_inline)) {
    constexpr int S = decltype(which)::value;
#pragma unroll
    for (int r = 0; r < RT; r++) b[S % RING][r] = operand(slot + r * 16 * PITCH, S);
#pragma unroll
    for (int c = 0; c < CT; c++) a[S % RING][c] = operand(slot + XU + c * 16 * PITCH, S);
  };
  auto products = [&](auto which) __attribute__((always_inline)) {
    constexpr int S = decltype(which)::value;
    APART();
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int c = 0; c < CT; c++) acc[r][c] = MMA(a[S % RING][c], b[S % RING][r], acc[r][c]);
    APART();
  };
#pragma clang loop unroll(disable)
  for (int j = 0; j < STEPS; j++) {
    asm volatile("s_wait_tensorcnt 0x0" : : : "memory");
    take(Int<0>{}), take(Int<1>{}), take(Int<2>{});
    if constexpr (RING == 3) products(Int<0>{});
    take(Int<3>{});
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (j + 1 < STEPS) load(j + 1, Int<1>{});
    if constexpr (RING == 4) products(Int<0>{});
    products(Int<1>{}), products(Int<2>{}), products(Int<3>{});
  }
  meet();
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int c = 0; c < CT; c++) {
      f4 *at = (f4 *)room + ((wv * RT * 16 + r * 16 + q) * SP + c * 4 + h * 2);
      at[0] = f4{acc[r][c][0], acc[r][c][1], acc[r][c][2], acc[r][c][3]}, at[1] = f4{acc[r][c][4], acc[r][c][5], acc[r][c][6], acc[r][c][7]};
    }
  meet();
  constexpr int LAPS = (EACH * PIECES + THREADS - 1) / THREADS;
  const int each = (rows + PARTS - 1) / PARTS;
  auto sum = [&](int row, int piece) __attribute__((always_inline)) {
    f4 s[WAVES];
#pragma unroll
    for (int v = 0; v < WAVES; v++) s[v] = ((const f4 *)room)[(v * RT * 16 + row) * SP + piece];
    return (s[0] + s[1]) + (s[2] + s[3]);
  };
  constexpr size_t REGION = ((size_t)EACH * PIECES * 16 + 255) / 256 * 256;
  auto region = [&](int from, int to) __attribute__((always_inline)) { return p.parts + ((size_t)(block * PARTS + from) * PARTS + to) * REGION; };
#pragma unroll
  for (int o = 1; o < PARTS; o++) {
    const int to = (part + o) % PARTS;
    char *const out = region(part, to);
#pragma clang loop unroll(disable)
    for (int i = 0; i < LAPS; i++) {
      const int n = i * THREADS + t, row = to * each + n / PIECES;
      if (n / PIECES < each && row < rows) *(f4 *)(out + (size_t)n * 16) = sum(row, n % PIECES);
    }
  }
  if constexpr (PARTS > 1) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    meet();
    if (t < PARTS && t != part) tag_store(p.mail + ((block * PARTS + part) * PARTS + t) * 32, p.number);
    if (t < PARTS && t != part) {
      Deadline wait;
#pragma clang loop unroll(disable)
      while (tag_load(p.mail + ((block * PARTS + t) * PARTS + part) * 32) != (unsigned)p.number) wait.check();
    }
    meet();
  }
  constexpr int GOT = WAVES * RT * 16 * SP;
  static_assert(GOT + (PARTS - 1) * (EACH * PIECES + THREADS) <= 20480);
#pragma unroll
  for (int o = 1; o < PARTS; o++)
#pragma unroll
    for (int i = 0; i < LAPS; i++)
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(region((part + o) % PARTS, part) + (size_t)(i * THREADS + t) * 16), (li4 *)&room[GOT + (o - 1) * (EACH * PIECES + THREADS) + i * THREADS + t], 0, 8);
  __builtin_amdgcn_s_wait_asynccnt(0);
  asm volatile("" : : : "memory");
  if constexpr (PARTS > 1) meet();
  auto whole = [&](int n) __attribute__((always_inline)) {
    f4 s[PARTS];
#pragma unroll
    for (int o = 0; o < PARTS; o++) s[o] = o == 0 ? sum(part * each + n / PIECES, n % PIECES) : ((const f4 *)room)[GOT + (o - 1) * (EACH * PIECES + THREADS) + n];
#pragma unroll
    for (int m = PARTS / 2; m; m >>= 1)
#pragma unroll
      for (int i = 0; i < m; i++) s[i] = s[2 * i] + s[2 * i + 1];
    return s[0];
  };
  constexpr int SHOWN = OUT / 4, TURNS = (EACH * SHOWN + THREADS - 1) / THREADS;
#pragma clang loop unroll(disable)
  for (int i = 0; i < TURNS; i++) {
    const int n = i * THREADS + t, row = n / SHOWN, piece = n % SHOWN;
    if (row >= each || part * each + row >= rows || piece * 4 >= mine) continue;
    const f4 v = whole(row * PIECES + piece);
    float f[4];
    if constexpr (SILU) {
      const f4 u = whole(row * PIECES + SHOWN + piece);
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float s = bf(v[e]);
        f[e] = bf(s / (1.f + __builtin_amdgcn_exp2f(-s * 1.44269504088896341f))) * bf(u[e]);
      }
    } else
#pragma unroll
      for (int e = 0; e < 4; e++) f[e] = v[e];
    const size_t at = (size_t)(part * each + row) * p.columns + first + piece * 4;
    if constexpr (PART) {
      if (p_.before) {
        const f4 o = *(const f4 *)(p_.before + at);
#pragma unroll
        for (int e = 0; e < 4; e++) f[e] = o[e] + f[e];
      }
      if (!p_.last) {
        *(f4 *)(p.y + at * 4) = f4{f[0], f[1], f[2], f[3]};
        continue;
      }
    }
    *(u2 *)(p.y + at * 2) = u2{pack(f[0], f[1]), pack(f[2], f[3])};
  }
  if constexpr (BESIDE) {
    asm volatile("s_wait_storecnt 0x0" : : : "memory");
    meet();
    if (t == 0) tag_store(q_.done + id * 32, q_.ready);
  }
}
#define WIDE(NAME, CT, RT, K, PARTS, SILU) \
  extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1))) \
  void NAME(WideArgs p) { wide<CT, RT, K, PARTS, SILU, false>(p, BesideArgs{}); }
#define WIDE_BESIDE(NAME, CT, RT, K, PARTS, SILU) \
  extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1))) \
  void NAME##_beside(WideArgs p, BesideArgs q) { wide<CT, RT, K, PARTS, SILU, true>(p, q); }
#define WIDE_PART(NAME, CT, RT, K, PARTS, PITCHK) \
  extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1))) \
  void NAME##_part(WideArgs p, BesideArgs q, PartArgs a) { wide<CT, RT, K, PARTS, false, true, PITCHK, true>(p, q, a); }
FORMS
CODE_END
"""
FORMS = {
    "gated": (8, 8192, 2, True),
    "down": (5, 7168, 2, False),
    "coefs": (5, 8192, 8, False),
    "qkv": (6, 8192, 8, False),
    "context": (6, 40960, 8, False),
}
_BEHIND, _BESIDE = ("gated", "down", "coefs", "qkv"), ("qkv", "context")
_TILES = (5, 6, 8)
_SOURCE = _SOURCE.replace(
    "FORMS\n",
    "".join(
        f"{macro}({name}_{r}, {c}, {r}, {k}, {p}, {str(s).lower()})\n"
        for macro, names in (("WIDE", _BEHIND), ("WIDE_BESIDE", _BESIDE))
        for name, (c, k, p, s) in ((n, FORMS[n]) for n in names)
        for r in _TILES
    )
    + "".join(f"WIDE_PART(state_{r}, 8, {r}, 8192, 4, 40960)\nWIDE_BESIDE(kv_{r}, 8, {r}, 8192, 4, false)\n" for r in _TILES),
)


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


class WideProducts:
    """The launches and the memory that they share."""

    ROWS = range(65, MAX_ROWS + 1)

    @staticmethod
    def groups(form: str, w: torch.Tensor) -> int:
        blocks, _, parts, silu = FORMS[form]
        columns, out = (w.shape[0] // 2, blocks * 8) if silu else (w.shape[0], blocks * 16)
        return -(-(-(-columns // out) * parts) // 16) * 16

    @classmethod
    def takes(cls, form: str, w: torch.Tensor) -> bool:
        inputs = FORMS[form][1]
        whole = w.dtype == torch.bfloat16 and w.is_contiguous() and w.shape[1] == inputs
        return whole and cls.groups(form, w) <= MAX_GROUPS

    def __init__(self, device: torch.device) -> None:
        self.device, self.number = device, 0
        self.parts = torch.empty(MAX_GROUPS * 2**14, dtype=torch.float32, device=device)
        self.mail = tag_set(device, MAX_GROUPS * 8 * _LINE)
        for r in _TILES:
            for name in (*(f"{x}_{r}" for x in _BEHIND), *(f"{x}_{r}_beside" for x in _BESIDE)):
                _function(name, device.index)

    def __call__(self, form: str, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        columns = w.shape[0] // (2 if FORMS[form][3] else 1)
        y = torch.empty(x.shape[0], columns, dtype=torch.bfloat16, device=x.device)
        self._start(form, x, w, y)
        return y

    def beside(self, form: str, x, w, y, gate: tuple[int, int], done: tuple[int, int]) -> None:
        more = struct.pack("<2Q2i", gate[0], done[0], gate[1], done[1])
        self._start(form, x, w, y, more, bool(gate[0]))

    def _start(self, form: str, x, w, y, more: bytes = b"", beside: bool = False) -> None:
        _, inputs, _, silu = FORMS[form]
        rows, columns = x.shape[0], w.shape[0] // (2 if silu else 1)
        assert rows <= MAX_ROWS and x.shape[1] == w.shape[1] == inputs
        assert x.is_contiguous() and w.is_contiguous()
        assert y.shape == (rows, columns) and y.is_contiguous() and y.dtype == torch.bfloat16
        self.number += 1
        groups = self.groups(form, w)
        assert groups <= MAX_GROUPS, "they would wait for workgroups that find no room"
        tensors = x, w, y, self.parts, self.mail
        args = struct.pack("<5Q4i", *(t.data_ptr() for t in tensors), rows, columns, self.number, groups)
        args += more
        tile = next(r for r in _TILES if rows <= r * 16)
        buf = ctypes.create_string_buffer(args, len(args))
        size = ctypes.c_size_t(len(args))
        extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        name = f"{form}_{tile}_beside" if more else f"{form}_{tile}"
        fn, grid = _function(name, self.device.index), (groups * _THREADS, 1, 1, _THREADS, 1, 1)
        rc = _hip().hipExtModuleLaunchKernel(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, int(beside))
        _check(rc, form)
