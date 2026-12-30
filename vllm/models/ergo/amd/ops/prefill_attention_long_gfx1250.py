# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""`prefill_attention_gfx1250` for long contexts, 48 rows a workgroup, 96 queries (row and head) a
wave, with the loop of `prefill_loop_gfx1250`."""

import functools

import numpy as np
import torch

from . import prefill_attention_gfx1250 as general
from .prefill_loop_gfx1250 import LOCAL_BYTES, TILES, WAVES, loop_source
from .window_attention_gfx1250 import COMMON

ROWS = 2 * TILES * WAVES
MIN_KEYS = 3000

_WORK = r"""
constexpr int KEYS = 128, ROWS = 48, PIECES = 256;
constexpr int BLOCK = 2112;
#ifndef ENDS
#define ENDS 512
#endif
constexpr int EXTRA = ENDS;
struct Req {
  int n, old, full;
  __device__ Req(const Args &p, int r) {
    const int st = uni(p.start[r]);
    n = uni(p.start[r + 1]) - st;
    old = uni(p.seq[r]) - n;
    if (old < 0) n = 0;
    full = n / ROWS;
  }
  __device__ int tiles() const { return (n + ROWS - 1) / ROWS; }
  __device__ int keys(int t) const { return old + min(n, ROWS * (t + 1)); }
  __device__ int chunks(int t) const { return (keys(t) + KEYS - 1) / KEYS; }
  __device__ long before(int t) const {
    return (long)t * (old + EXTRA) + (long)(ROWS / 2) * t * (t + 1);
  }
  __device__ long cost(int t) const { return keys(t) + EXTRA; }
  __device__ long cost() const { return before(full) + (n % ROWS ? cost(full) : 0); }
  __device__ int offset(long at, int) const { return at > EXTRA ? (int)(at - EXTRA) / KEYS : 0; }
};
"""

_PIECES = r"""
struct Segment { const char *q, *kv; const int *table; float *part; int r0, r1, limit, seq, rows; float scale; int more, none; };
extern "C" __global__ __launch_bounds__(128) __attribute__((amdgpu_num_vgpr(1024), amdgpu_waves_per_eu(1, 1))) void attention_pieces(Args p) {
  __shared__ char room[LOCAL_BYTES];
  if (__builtin_expect(p.kvh < 0, 0)) {
    typedef int i32x __attribute__((ext_vector_type(32)));
    typedef int i20x __attribute__((ext_vector_type(20)));
    volatile i32x *m = (volatile i32x *)p.out;
    i32x a[31];
    for (int i = 0; i < 31; i++) a[i] = m[i];
    const i20x b = *(volatile i20x *)(m + 31);
    room[p.page] = p.shift;
    __syncthreads();
    *p.part = ((volatile char *)room)[p.stride];
    for (int i = 0; i < 31; i++) m[i] = a[i];
    *(volatile i20x *)(m + 31) = b;
  }
  unsigned long pc;
  unsigned ahead, bytes;
  asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1\n\ts_getpc_b64 %0\n.Lfetch:\n\t"
               "s_mov_b32 %1, attention_loop-.Lfetch\n\ts_mov_b32 %2, .Lside_trips-attention_loop" : "=s"(pc), "=s"(ahead), "=s"(bytes));
  for (unsigned i = uni(threadIdx.x / 32) * 4096; i < bytes; i += 16384) __builtin_amdgcn_s_prefetch_inst((const void *)(pc + ahead + i), 31);
  const int g = blockIdx.x;
  const Total s = total(p);
  Place at = locate(p, s, begin(p, s, g));
  const Place b = locate(p, s, begin(p, s, g + 1));
  const float scale = p.scale * *p.ks / 64;
  auto store = [&](const Segment &x) { if (threadIdx.x == 0) *(Segment *)(x.part + 2080) = x; };
  Segment last{};
  float *first = nullptr;
#pragma clang loop unroll(disable)
  for (;;) {
    if (at.tile > b.tile || at.kh >= p.kvh) break;
    const Req rq(p, at.r);
    if (at.t >= rq.tiles()) {
      at.t = 0, at.r++;
      if (at.r == p.reqs) at.r = 0, at.kh++;
      continue;
    }
    const int hi = at.tile == b.tile ? b.chunk : rq.chunks(at.t), row0 = at.t * ROWS;
    if (at.chunk < hi) {
      float *part = p.part + (size_t)(g + at.tile) * (ROWS / 2) * BLOCK;
      if (first) last.more = 1, store(last); else first = part;
      last = Segment{p.q + (long)(uni(p.start[at.r]) + row0) * p.qrow + at.kh * 8 * D * 2, p.kv + at.kh * p.head, p.table + (size_t)at.r * p.stride,
                     part, at.chunk, hi, rq.old + row0, rq.old + rq.n, min(rq.n - row0, ROWS), scale, 0, 0};
    }
    at.t++, at.tile++, at.chunk = 0;
  }
  const long where = (long)(first + 2080);
  const int low = uni((int)where), high = uni((int)(where >> 32));
  if (!uni(first != nullptr)) return;
  store(last);
  asm volatile("s_wait_storecnt 0" : : : "memory");
  __syncthreads();
  asm volatile("s_mov_b32 s96, %0\n\ts_mov_b32 s97, %1\n\ts_mov_b32 s2, %2\n\ts_mov_b64 s[0:1], %3\n\ts_getpc_b64 s[98:99]\n.Lhere:\n\t"
               "s_add_u32 s98, s98, attention_loop-.Lhere\n\ts_addc_u32 s99, s99, 0\n\ts_setpc_b64 s[98:99]"
               : : "s"(low), "s"(high), "s"(uni(threadIdx.x / 32)), "s"(__builtin_amdgcn_kernarg_segment_ptr()) : "memory", "scc", "s0", "s1", "s2", "s96", "s97", "s98", "s99");
}
extern "C" __device__ __attribute__((used, noinline)) void attention_loop_text() {
  asm volatile(R"ASM(
.pushsection .text.attention_loop,"ax",@progbits
.p2align 8
.type attention_loop,@function
attention_loop:
LOOP
.Lattention_loop_end:
.size attention_loop, .Lattention_loop_end-attention_loop
.p2alignl 7, 3214868480
.fill 96, 4, 3214868480
.popsection
)ASM");
}
"""


@functools.cache
def _source() -> str:
    args = {"block": 72, "token": 88, "qrow": 96, "page": 108, "shift": 112}
    pieces = _PIECES.replace("LOCAL_BYTES", str(LOCAL_BYTES))
    pieces = pieces.replace("\nLOOP\n", f"\n{loop_source(args)}\n")
    parts = (COMMON, general.ARGS, _WORK, general.WORK, pieces, general.JOIN)
    return "".join(parts)


_SOURCE = _source()


def prepare(device: torch.device) -> None:
    general.prepare(device, _SOURCE)


_choice: tuple[torch.Tensor | None, bool] = (None, False)


def serves(starts: torch.Tensor | None, lens: torch.Tensor | None) -> bool:
    global _choice
    if starts is None or lens is None:
        return False
    if _choice[0] is not lens:
        _choice = (lens, _faster(starts, lens))
    return _choice[1]


def _faster(starts: torch.Tensor, lens: torch.Tensor) -> bool:
    keys, rows = lens.numpy(), np.diff(starts.numpy())
    if keys.max(initial=0) < MIN_KEYS:
        return False
    rest = rows % 64
    general = rows // 64 * 16 + np.select(
        [rest == 0, rest <= 16, rest <= 32], [0, 7, 11], 16
    )
    return np.dot(-(-rows // ROWS) * 10, keys) < np.dot(general, keys)


prefill_attention = functools.partial(
    general.prefill_attention, source=_SOURCE, tile_rows=ROWS, threads=32 * WAVES
)
blocker = general.blocker
