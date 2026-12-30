# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QKV projection with its gate, MXFP8 weights and rows, at decode sizes. Rows are taken 16 at a
time as they are complete."""

import ctypes
import functools
import os

import torch

from vllm.logger import init_logger

from ..stages import PAUSED_ROWS, Rows
from . import dense_fp8_gfx1250 as dense
from .overlapping_gfx1250 import FLAGS, guarded

logger = init_logger(__name__)

MAX_ROWS = 384
BLOCKS = 3
ONE_SET = 32
_PAUSE = 8
FEW, MANY = 64, 128

_SOURCE = (
    dense._SOURCE[: dense._SOURCE.index("// x @ w.T for up to TILES * 16 rows")]
    + r"""
#ifndef MOST
#define MOST 64
#endif
typedef __attribute__((address_space(3))) f4 lf4;
typedef __bf16 vb2 __attribute__((vector_size(4)));
typedef volatile __attribute__((address_space(3))) int counter;
template <int WIDE>
__device__ __forceinline__ void gather_rows(const char *from, int to, int rows, int stride, const int (&named)[8]) {
  const unsigned long long a = (unsigned long long)from;
  const v4i where = {(int)0x80000001, to, (int)a, (int)((unsigned)(a >> 32) | 2u << 30)};
  const v8i tile = {1 << 20 | 7 << 22 | 11 << 25, (int)0xffff0000, (int)0xffff7fff, 0x7fff | WIDE << 16, rows, stride, 0, 0};
  const v4i low = {named[0], named[1], named[2], named[3]}, high = {named[4], named[5], named[6], named[7]};
  asm volatile("s_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1, %2, %3 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(tile), "s"(low), "s"(high) : "memory");
}
__device__ __forceinline__ int word_of(const char *p) {
  int v;
  asm volatile("global_load_b32 %0, %1, off scope:SCOPE_SE\n\ts_wait_loadcnt 0x0" : "=v"(v) : "v"(p) : "memory");
  return v;
}
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
void dense_arrival(const char *x, const char *xs, const char *w, const char *ws, char *y, char *other, const int *real, int all_rows, int columns, int groups, int each, int pause) {
  PREFETCH_CODE(code_end);
  constexpr int CT = 3, HELD = 2, ROWS = 16, WAVES = 8, KW = K / WAVES, STEPS = KW / 128, AHEAD = 2;
  constexpr int CODES = KW / 16, PITCH = CODES + 3, PIECES = CT * 4, STORED = PIECES * ROWS * HELD;
  __shared__ v4i room[WAVES][HELD][ROWS][PITCH];
  __shared__ f4 sums[WAVES][HELD][ROWS][PIECES];
  __shared__ int found[32];
  __shared__ unsigned short order[MOST];
  const int t = threadIdx.x, l = t & 31, wv = __builtin_amdgcn_readfirstlane(t >> 5), q = l & 15, h = l >> 4;
  const int set = blockIdx.x / groups, in_set = blockIdx.x - set * groups, group = eights_by_half(in_set);
  if (group * CT >= columns / 16) return;
  const int live = real ? *(const gi *)real : all_rows;
  const int skip = set * each, rows = min(all_rows - skip, each), tiles = (rows + ROWS - 1) / ROWS;
  x += (size_t)skip * K, xs += (size_t)skip * (K / 32), y += (size_t)skip * (columns * 2), other += (size_t)skip * (columns * 2);
  v16i b[CT][STEPS];
  int wk[CT][STEPS];
  UNROLL for (int c = 0; c < CT; c++) {
    const int ct = min(group * CT + c, columns / 16 - 1);
    const char *const from = w + ((size_t)ct * (K * 16) + wv * (KW * 16)) + (unsigned)(l * 16);
    const char *const scale = ws + ((size_t)(ct / 2) * K + wv * KW + ct % 2 * 64) + (unsigned)(q * 4 + h * 128);
    UNROLL for (int s = 0; s < STEPS; s += 2) wk[c][s] = *(const gi *)(scale + s * 128);
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int r = 0; r < 4; r++) {
      const v4i v = *(const gi4 *)(from + s * 2048 + r * 512);
      UNROLL for (int i = 0; i < 4; i++) b[c][s][r * 4 + i] = v[i];
      if (r == 3) asm volatile("s_sleep_var %0" : : "s"(pause) : "memory");
    }
  }
  UNROLL for (int c = 0; c < CT; c++) UNROLL for (int s = 0; s < STEPS; s += 2) {
    const int both = wk[c][s], swapped = (int)__builtin_amdgcn_permlanex16(both, both, 0x76543210, 0xfedcba98, true, true);
    wk[c][s] = h ? swapped : both, wk[c][s + 1] = h ? both : swapped;
  }
  const auto in_columns = [&](int at) __attribute__((always_inline)) { return group * PIECES + at % PIECES < columns / 4; };
  UNROLL for (int i = 0; i < PIECES * MOST; i += WAVES * 32)
    if ((t + i) / PIECES < rows && in_columns(t + i)) *(gi2 *)(other + (size_t)((t + i) / PIECES) * (columns * 2) + (group * PIECES + (t + i) % PIECES) * 8) = v2i{-1, -1};
  const int there = __builtin_amdgcn_readfirstlane(max(min(rows, live - skip), 0));
  if (t < 32) found[t] = 0;
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  group_barrier();
  Deadline wait;
#if MOST == 64
  if (all_rows <= ROWS) {
    li4 *const mine = (li4 *)&room[wv][0][0][0];
    gi4 *scales_from = (gi4 *)(xs + (size_t)q * (K / 32) + wv * (KW / 32) + h * 16);
    li4 *scales_to = mine + q * PITCH + CODES + h, *codes_at = mine + q * PITCH + h;
    const __attribute__((address_space(3))) int *scales_at = (const __attribute__((address_space(3))) int *)(mine + q * PITCH + CODES);
    const char *word_at = xs + (size_t)min(l, rows - 1) * (K / 32) + group % 64 * 4;
    lf4 *sums_to = (lf4 *)&sums[wv][0][q][h * 2], *parts_at = (lf4 *)&sums[0][0][t / PIECES % ROWS][t % PIECES];
    gi2 *out = (gi2 *)(y + (size_t)(t / PIECES) * (columns * 2) + (group * PIECES + t % PIECES) * 8);
    asm volatile("" : "+v"(scales_from), "+v"(scales_to), "+v"(codes_at), "+v"(scales_at), "+v"(word_at), "+v"(sums_to), "+v"(parts_at), "+v"(out));
    unsigned loads = __builtin_amdgcn_ballot_w32(q < rows), stores = __builtin_amdgcn_ballot_w32(t / PIECES < rows && in_columns(t));
    unsigned real_rows = __builtin_amdgcn_ballot_w32(t / PIECES < there);
    const unsigned long long a = (unsigned long long)(x + wv * KW);
    v4i where = {1, (int)(__UINTPTR_TYPE__)mine, (int)a, (int)((unsigned)(a >> 32) | 2u << 30)};
    v8i tile = {1 << 20 | 7 << 22 | 11 << 25, (int)0xffff0000, (int)0xffff7fff, 0x7fff | KW << 16, rows, K, 0, 0};
    asm volatile("" : "+s"(loads), "+s"(stores), "+s"(real_rows), "+s"(where), "+s"(tile));
    if (!wv) _Pragma("clang loop unroll(disable)") while (__builtin_amdgcn_ballot_w32(word_of(word_at) == -1)) wait.check();
    group_barrier();
    _Pragma("clang loop unroll(disable)") for (;;) {
      asm volatile("s_wait_tensorcnt 10\n\ttensor_load_to_lds %0, %1 scope:SCOPE_SE\n\tv_nop_e32\n\tv_nop_e32" : : "s"(where), "s"(tile) : "memory");
      if (__builtin_amdgcn_inverse_ballot_w32(loads)) __builtin_amdgcn_global_load_async_to_lds_b128(scales_from, scales_to, 0, BULK);
      asm volatile("s_wait_tensorcnt 0x0\n\ts_wait_asynccnt 0x0" : : : "memory");
      v16i a[AHEAD];
      int ak[AHEAD];
      unsigned most = 0;
      f8 acc[CT];
      const auto take = [&](int s) __attribute__((always_inline)) {
        UNROLL for (int i = 0; i < 4; i++) {
          const v4i v = codes_at[s * 8 + i * 2];
          UNROLL for (int e = 0; e < 4; e++) a[s % AHEAD][i * 4 + e] = v[e];
        }
        ak[s % AHEAD] = scales_at[s];
      };
      UNROLL for (int s = 0; s < AHEAD; s++) take(s);
      UNROLL for (int s = 0; s < STEPS; s++) {
        UNROLL for (int c = 0; c < CT; c++)
          acc[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[c][s], 0, a[s % AHEAD], 0, s ? acc[c] : f8{}, 0, 0, wk[c][s], 0, 0, ak[s % AHEAD], 0, 0);
        most = max(most, (unsigned)ak[s % AHEAD]);
        __builtin_amdgcn_sched_barrier(0);
        if (s + AHEAD < STEPS) take(s + AHEAD);
        __builtin_amdgcn_sched_barrier(0);
      }
      UNROLL for (int c = 0; c < CT; c++) {
        sums_to[c * 4] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
        sums_to[c * 4 + 1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
      }
      const unsigned no_scale = __builtin_amdgcn_ballot_w32(most == ~0u), no_number = __builtin_amdgcn_ballot_w32(__builtin_isnan(acc[0][0]));
      if (!((no_scale | no_number) & loads)) break;
      UNROLL for (int s = 0; s < STEPS; s++) {
        take(s);
        UNROLL for (int i = 0; i < 16; i++) most = max(most, (unsigned)a[s % AHEAD][i]);
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
      }
      if (!(__builtin_amdgcn_ballot_w32(most == ~0u) & loads)) break;
      wait.check();
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    group_barrier();
    if (__builtin_amdgcn_inverse_ballot_w32(stores)) {
      f4 v[WAVES];
      UNROLL for (int i = 0; i < WAVES; i++) v[i] = parts_at[i * (HELD * ROWS * PIECES)];
      const f4 s = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
      const u16x2 most = __builtin_bit_cast(u16x2, __builtin_amdgcn_inverse_ballot_w32(real_rows) ? 0xfffefffeu : 0);
      const auto pack = [&](float a, float b) __attribute__((always_inline)) {
        unsigned both = __builtin_bit_cast(unsigned, (vb2){(__bf16)a, (__bf16)b});
        asm volatile("" : "+v"(both));
        return __builtin_bit_cast(int, __builtin_elementwise_min(__builtin_bit_cast(u16x2, both), most));
      };
      *out = v2i{pack(s[0], s[1]), pack(s[2], s[3])};
    }
    return;
  }
  unsigned long long left = rows == 64 ? ~0ull : (1ull << rows) - 1;
#else
  constexpr int LOOKS = MOST / 32;
  unsigned left[LOOKS];
  UNROLL for (int i = 0; i < LOOKS; i++) left[i] = rows >= i * 32 + 32 ? ~0u : rows > i * 32 ? (1u << (rows - i * 32)) - 1 : 0u;
#endif
  int count = 0;
  const auto look = [&]() __attribute__((always_inline)) {
#if MOST == 64
    UNROLL for (int half = 0; half < 2; half++) {
      const int row = min(half * 32 + l, rows - 1);
      const unsigned before = (unsigned)(left >> half * 32);
      if (!before) continue;
      int word = word_of(xs + (size_t)row * (K / 32) + group % 64 * 4);
      const unsigned fresh = before & __builtin_amdgcn_ballot_w32(word != -1);
      if (fresh >> l & 1) order[count + __builtin_amdgcn_mbcnt_lo(fresh, 0)] = row;
      count += __builtin_popcount(fresh);
      left &= ~((unsigned long long)fresh << half * 32);
    }
#else
    static_assert(LOOKS == 4);
    int word[LOOKS], at[LOOKS];
    UNROLL for (int i = 0; i < LOOKS; i++) at[i] = min(i * 32 + l, rows - 1) * (K / 32) + group % 64 * 4;
    asm volatile("global_load_b32 %0, %4, %8 scope:SCOPE_SE\n\tglobal_load_b32 %1, %5, %8 scope:SCOPE_SE\n\tglobal_load_b32 %2, %6, %8 scope:SCOPE_SE\n\tglobal_load_b32 %3, %7, %8 scope:SCOPE_SE\n\ts_wait_loadcnt 0x0" : "=&v"(word[0]), "=&v"(word[1]), "=&v"(word[2]), "=&v"(word[3])
        : "v"(at[0]), "v"(at[1]), "v"(at[2]), "v"(at[3]), "s"(xs) : "memory");
    UNROLL for (int i = 0; i < LOOKS; i++) {
      if (!left[i]) continue;
      const unsigned fresh = left[i] & __builtin_amdgcn_ballot_w32(word[i] != -1);
      if (fresh >> l & 1) order[count + __builtin_amdgcn_mbcnt_lo(fresh, 0)] = i * 32 + l;
      count += __builtin_popcount(fresh);
      left[i] &= ~fresh;
    }
#endif
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    *(counter *)&found[l] = count;
  };
  const auto wait_for = [&](int tile) __attribute__((always_inline)) {
    const int need = min((tile + 1) * ROWS, rows);
    _Pragma("clang loop unroll(disable)") for (;;) {
      if (wv ? !__builtin_amdgcn_ballot_w32(*(counter *)&found[l] < need) : count >= need) return;
      if (!wv) look();
      wait.check();
    }
  };
  const auto load = [&](int tile) __attribute__((always_inline)) {
    const int first = tile * ROWS, m = min(ROWS, rows - first);
    li4 *const to = (li4 *)&room[wv][tile % HELD][0][0];
    const int pair = ((const __attribute__((address_space(3))) int *)order)[tile * 8 + l % 8], row = order[first + q];
    int named[8];
    UNROLL for (int i = 0; i < 8; i++) named[i] = __builtin_amdgcn_readlane(pair, i);
    if (q < m) __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(xs + (size_t)row * (K / 32) + wv * (KW / 32) + h * 16), to + q * PITCH + CODES + h, 0, BULK);
    gather_rows<KW>(x + wv * KW, (int)(__UINTPTR_TYPE__)to, m, K, named);
  };
  int asked = 0;
  _Pragma("clang loop unroll(disable)") for (int tile = 0; tile < tiles; tile++) {
    _Pragma("clang loop unroll(disable)") while (asked < min(tile + HELD, tiles)) {
      wait_for(asked);
      load(asked++);
    }
    if (tile == 0) { }
    if (asked > tile + 1) asm volatile("s_wait_tensorcnt 0x1\n\ts_wait_asynccnt 0x1" : : : "memory");
    else asm volatile("s_wait_tensorcnt 0x0\n\ts_wait_asynccnt 0x0" : : : "memory");
    if (tile == tiles - 1) { }
    const li4 *const mine = (const li4 *)&room[wv][tile % HELD][q][0];
    f8 acc[CT];
    _Pragma("clang loop unroll(disable)") for (;;) {
      v16i a[AHEAD];
      int ak[AHEAD];
      unsigned most = 0;
      const auto take = [&](int s) __attribute__((always_inline)) {
        UNROLL for (int i = 0; i < 4; i++) {
          const v4i v = mine[s * 8 + i * 2 + h];
          UNROLL for (int e = 0; e < 4; e++) a[s % AHEAD][i * 4 + e] = v[e];
        }
        ak[s % AHEAD] = ((const __attribute__((address_space(3))) int *)(mine + CODES))[s];
      };
      UNROLL for (int s = 0; s < AHEAD; s++) take(s);
      UNROLL for (int c = 0; c < CT; c++) acc[c] = f8{};
      UNROLL for (int s = 0; s < STEPS; s++) {
        UNROLL for (int c = 0; c < CT; c++)
          acc[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[c][s], 0, a[s % AHEAD], 0, acc[c], 0, 0, wk[c][s], 0, 0, ak[s % AHEAD], 0, 0);
        most = max(most, (unsigned)ak[s % AHEAD]);
        __builtin_amdgcn_sched_barrier(0);
        if (s + AHEAD < STEPS) take(s + AHEAD);
        __builtin_amdgcn_sched_barrier(0);
      }
      asm volatile("s_wait_dscnt 0x0" : : : "memory");
      const bool counts = tile * ROWS + q < rows;
      if (!__builtin_amdgcn_ballot_w32((most == ~0u || __builtin_isnan(acc[0][0])) && counts)) break;
      UNROLL for (int s = 0; s < STEPS; s++) {
        take(s);
        UNROLL for (int i = 0; i < 16; i++) most = max(most, (unsigned)a[s % AHEAD][i]);
        asm volatile("s_wait_dscnt 0x0" : : : "memory");
      }
      if (!__builtin_amdgcn_ballot_w32(most == ~0u && counts)) break;
      load(tile);
      asm volatile("s_wait_tensorcnt 0x0\n\ts_wait_asynccnt 0x0" : : : "memory");
      wait.check();
    }
    if (tile >= HELD && tile % HELD == 0) group_barrier();
    UNROLL for (int c = 0; c < CT; c++) {
      f4 *const at = &sums[wv][tile % HELD][q][c * 4 + h * 2];
      at[0] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
      at[1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
    }
    if (tile + 1 < tiles && tile % HELD + 1 < HELD) continue;
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    group_barrier();
    const int first = tile / HELD * HELD * ROWS;
    UNROLL for (int i = 0; i < STORED; i += WAVES * 32) {
      if (i + WAVES * 32 > STORED && t >= STORED - i) break;
      int at = t + i;
      asm volatile("" : "+v"(at));
      const int place = at / PIECES;
      if (first + place >= rows || !in_columns(at)) continue;
      f4 v[WAVES];
      UNROLL for (int i = 0; i < WAVES; i++) v[i] = *(const f4 *)&sums[i][place / ROWS][place % ROWS][at % PIECES];
      const int row = order[first + place];
      const f4 all = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7])), s = row < there ? all : f4{};
      *(gi2 *)(y + (size_t)row * (columns * 2) + (group * PIECES + at % PIECES) * 8) = v2i{(int)((unsigned)rnd(s[0]) | (unsigned)rnd(s[1]) << 16), (int)((unsigned)rnd(s[2]) | (unsigned)rnd(s[3]) << 16)};
    }
  }
}
CODE_END
"""
)


_MANY_SOURCE = f"#define MOST {MANY}\n{_SOURCE}"


@functools.cache
def _function(device: int, many: bool) -> ctypes.c_void_p:
    source, flags = (_MANY_SOURCE, ()) if many else (guarded(_SOURCE), FLAGS)
    return dense.load(source, "dense_arrival", device, flags)


def serves(rows: int, columns: int) -> bool:
    most = int(os.environ.get("VLLM_MUSE_QKV_ARRIVAL_ROWS", MAX_ROWS))
    return rows <= min(most, MAX_ROWS) and columns == dense.QKVG


def arrival(codes, scales, x: Rows, real, pair) -> Rows:
    """`dense_fp8_gfx1250.whole` for rows whose codes are their own marks (`Rows.own_words`)."""
    rows, columns, device = x.x.shape[0], codes.shape[0], codes.device
    y, other = pair
    assert x.own_words and serves(rows, columns) and y.shape == other.shape == (rows, columns)
    logger.info_once("Muse dense: QKV takes rows as they arrive, up to %d", MAX_ROWS)
    sets = 1 if rows <= ONE_SET else max(2, -(-rows // MANY))
    each, groups = -(-rows // (8 * sets)) * 8, -(-columns // (256 * BLOCKS)) * 16
    first = x.codes.data_ptr()
    pointers = [dense._address(t) for t in (codes, scales, y, other, real)]
    pause = _PAUSE if rows <= PAUSED_ROWS else 0
    args = first, first + rows * dense.INPUTS, *pointers, rows, columns, groups, each, pause
    of = lambda _, device: _function(device, each > FEW)  # noqa: E731
    dense._launch("dense_arrival", "<7Q5i", args, groups * sets, 256, device, True, of)
    return Rows(y, marks=True)


class Arrival:
    serves, __call__ = staticmethod(serves), staticmethod(arrival)


def prepare(device: torch.device) -> Arrival | None:
    if os.environ.get("VLLM_MUSE_QKV_ARRIVAL") == "0":
        return None
    for many in (False, True):
        _function(device.index, many)
    return Arrival()
