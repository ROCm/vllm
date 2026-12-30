# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Output projection and unpooler for decode steps in BF16: each rank's partial rows go straight
to the mailboxes of all ranks."""

import ctypes
import functools
import struct

import torch

from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON, _launcher

from ..stages import Rows
from . import out_product_codes_gfx1250 as mxfp8_rows
from . import out_product_fp8_gfx1250 as mxfp8

logger = init_logger(__name__)

H, WORLD = 8192, 4
_THREADS = 256
MAX_ROWS = {2048: 32}

_SOURCE = (
    COMMON
    + r"""
constexpr int NT = 256, NW = NT / 32, BATCH = 16;
constexpr int PITCH = 33;
struct Args {
  const char *x, *w;
  const unsigned *tags;
  const int *real;
  char *const *box;
  const unsigned *gate;
  int number, need;
  int rows, me, marks;
};
__device__ inline void lds_meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <int K, int COLS> struct Shape {
  static constexpr int KC = K / NW, ST = KC / 32, SL = KC / 256, CT = COLS / 16;
  static constexpr int CAP = COLS == 64 || K == 4096 ? 32 : 64;
  static constexpr int SP = CT * 4 + 1, SUMS = CAP * SL * PITCH;
  static constexpr int WEIGHTS = CT * 16 * SL * PITCH, END = SUMS + 2 * BATCH * SP;
  static constexpr int ROOM = END > WEIGHTS ? END : WEIGHTS;
  static_assert(ROOM * NW * 16 <= 320 * 1024);
};
__device__ inline b16 step_of(const i4 *at, int s, int h) {
  const i4 *p = at + s / 8 * PITCH + s % 8 * 4 + h * 2;
  return __builtin_bit_cast(b16, B8{__builtin_bit_cast(b8, p[0]), __builtin_bit_cast(b8, p[1])});
}
template <int K, int COLS> __device__ inline void product(const Args &p) {
  using S = Shape<K, COLS>;
  constexpr int ST = S::ST, SL = S::SL, CT = S::CT, SP = S::SP;
  __shared__ i4 room[NW * S::ROOM];
  const int t = threadIdx.x, l = t % 32, q = l % 16, h = l / 16, wv = __builtin_amdgcn_readfirstlane(t / 32);
  const int first = blockIdx.x * COLS, rows = p.rows;
  i4 *const mine = &room[wv * S::ROOM];
  const char *const w0 = p.w + ((size_t)first * K + wv * S::KC) * 2 + l * 16;
#pragma unroll
  for (int i = 0; i < COLS; i++)
#pragma unroll
    for (int s = 0; s < SL; s++)
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(w0 + (size_t)i * K * 2 + s * 512), (li4 *)&mine[(i * SL + s) * PITCH + l], 0, 0);
  const int real = p.real ? min(__builtin_amdgcn_readfirstlane(*p.real), rows) : rows;
  char *box[4];
#pragma unroll
  for (int d = 0; d < 4; d++) box[d] = p.box[d];
  __builtin_amdgcn_s_wait_asynccnt(0);
  b16 w[CT][ST];
#pragma unroll
  for (int c = 0; c < CT; c++)
#pragma unroll
    for (int s = 0; s < ST; s++) w[c][s] = step_of(mine + (c * 16 + q) * SL * PITCH, s, h);
  lds_meet();
  Deadline wait;
  if (p.gate && !t)
    while (tag_load(p.gate + blockIdx.x % rows * 32) != (unsigned)p.need) wait.check();
  if (p.tags && t < real)
    while (tag_load(p.tags + t * 32) != (unsigned)p.number) wait.check();
  const char *const x0 = p.x + wv * S::KC * 2 + l * 16;
  if (p.marks && !wv && real > 0) {
    const char *line = p.x + (size_t)(blockIdx.x % real) * K * 2 + blockIdx.x / real % (K / 256) * 512 + l * 16;
#pragma clang loop unroll(disable)
    for (;;) {
      const u4 v = __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)line, __ATOMIC_RELAXED, "agent"));
      if (!__ballot(marked(v.xy) || marked(v.zw))) break;
      wait.check();
    }
  }
  if (p.gate || p.tags || p.marks) lds_meet();
  unsigned long long open = real > 0 ? (1ull << (real + 7) / 8) - 1 : 0;
#pragma clang loop unroll(disable)
  while (open) {
#pragma clang loop unroll(disable)
    for (unsigned left = open; left; left &= left - 1) {
      const int at = __builtin_ctz(left) * 8;
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int s = 0; s < SL; s++) {
          const int r = min(at + i, real - 1);
          __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(x0 + (size_t)r * K * 2 + s * 512), (li4 *)&mine[(r * SL + s) * PITCH + l], 0, 8);
        }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
    if (!p.marks) break;
#pragma clang loop unroll(disable)
    for (unsigned left = open; left; left &= left - 1) {
      const int block = __builtin_ctz(left);
      bool missing = false;
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int s = 0; s < SL; s++) {
          const u4 v = *(const u4 *)&mine[(min(block * 8 + i, real - 1) * SL + s) * PITCH + l];
          missing |= max(max(v.x, v.y), max(v.z, v.w)) == MARK;
        }
      if (!__ballot(missing)) open &= ~(1ull << block);
    }
    if (open) wait.check();
  }
#pragma clang loop unroll(disable)
  for (int r0 = 0; r0 < rows; r0 += BATCH) {
    const int sums = S::SUMS + (r0 / BATCH & 1) * BATCH * SP;
    if (r0 < real) {
      const int row = r0 + q;
      b16 x[ST];
#pragma unroll
      for (int s = 0; s < ST; s++) x[s] = row < real ? step_of(mine + row * SL * PITCH, s, h) : b16{};
      f8 acc[CT];
#pragma unroll
      for (int c = 0; c < CT; c++) {
        acc[c] = f8{};
#pragma unroll
        for (int s = 0; s < ST; s++) acc[c] = __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, w[c][s], 0, x[s], 0, acc[c], 0, 0);
      }
#pragma unroll
      for (int c = 0; c < CT; c++) {
        f4 *to = (f4 *)&mine[sums + q * SP + c * 4 + h * 2];
        to[0] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
        to[1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
      }
      lds_meet();
    }
    if (l < CT * 4)
#pragma unroll
      for (int k = 0; k < BATCH / NW; k++) {
        const int i = wv + k * NW, r = r0 + i;
        if (r >= rows) continue;
        f4 s[NW] = {};
        if (r < real) {
#pragma unroll
          for (int n = 0; n < NW; n++) s[n] = *(const f4 *)&room[n * S::ROOM + sums + i * SP + l];
#pragma unroll
          for (int n = NW / 2; n; n >>= 1)
#pragma unroll
            for (int j = 0; j < n; j++) s[j] = s[2 * j] + s[2 * j + 1];
        }
        const u2 v{min(pack(s[0].x, s[0].y), ~1u), min(pack(s[0].z, s[0].w), ~1u)};
        const long at = ((long)r * 4 + p.me) * H_BYTES + first * 2 + l * 8;
#pragma unroll
        for (int d = 1; d <= 4; d++)
          asm volatile("global_store_b64 %0, %1, off scope:SCOPE_SYS" : : "v"(box[(p.me + d) % 4] + at), "v"(v) : "memory");
      }
  }
}
#define KERNEL extern "C" __global__ __launch_bounds__(NT) __attribute__((amdgpu_num_vgpr(512), amdgpu_waves_per_eu(1, 2)))
KERNEL void send_2048_64(Args p) {
  PREFETCH_CODE(send_2048_32);
  product<2048, 64>(p);
}
KERNEL void send_2048_32(Args p) {
  PREFETCH_CODE(send_4096_32);
  product<2048, 32>(p);
}
KERNEL void send_4096_32(Args p) {
  PREFETCH_CODE(code_end);
  product<4096, 32>(p);
}
CODE_END
""".replace("H_BYTES", str(H * 2))
)

_DEFINES: list[str] = []


@functools.cache
def _function(name: str, device: int) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, 0, tuple(_DEFINES))
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def send(comm, weight: torch.Tensor, x: Rows, real: torch.Tensor | None) -> None:
    """Sends this rank's part of `x.x [rows, K] @ weight.T [K, 8192]` to all ranks' mailboxes."""
    rows, k = x.x.shape
    assert x.x.dtype == torch.bfloat16 and x.x.is_contiguous()
    columns = 64 if k == 2048 and rows <= 32 else 32
    fn = _function(f"send_{k}_{columns}", weight.device.index)
    box, gate, need = comm.outbox()
    tensors = (x.x, weight, x.tags, real)
    pointers = (0 if t is None else t.data_ptr() for t in tensors)
    numbers = (x.number, need, rows, comm.rank, int(x.marks))
    args = struct.pack("<6Q5i4x", *pointers, box, gate, *numbers)
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(weight.device).cuda_stream
    grid = (H // columns * _THREADS, 1, 1, _THREADS, 1, 1)
    beside = int(x.tags is not None or x.marks)
    rc = _launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, beside)
    _check(rc, "product that sends its rows")


def _inputs(linear) -> int:
    return getattr(linear, "input_size_per_partition", linear.input_size)


def _in_mxfp8(linear) -> bool:
    w, scales = linear.weight, getattr(linear, "packed_weight_scale", None)
    if w.dtype != torch.float8_e4m3fn or scales is None or w.shape[0] != H:
        return False
    k = _inputs(linear)
    return (
        k in mxfp8.WAVES
        and w.shape[1] in (k, WORLD * k)
        and scales.numel() == w.numel() // 32
        and w.is_contiguous()
        and scales.is_contiguous()
    )


class SendingProduct:
    """`o_proj` and `unpooler` for `stages.py`."""

    def __init__(self, stages, takes_codes: bool) -> None:
        self.stages, self.comm = stages, stages.kernels["boundary"].comm
        self.takes_codes = takes_codes

    def refusal(self, linear, rows: int) -> str | None:
        w, inputs = linear.weight, _inputs(linear)
        if self.takes_codes:
            if not _in_mxfp8(linear):
                return f"weights {w.dtype}, {tuple(w.shape)}, not in packed MXFP8"
            most = mxfp8_rows.MAX_ROWS
        elif w.dtype == torch.bfloat16 and w.shape == (H, inputs) and w.is_contiguous():
            most = MAX_ROWS.get(inputs, 0)
        else:
            return f"weights {w.dtype}, {tuple(w.shape)}"
        return None if rows <= most else f"more than {most} rows of {inputs} inputs"

    def part(self, linear) -> tuple[int, int, int]:
        weights, scales = linear.weight, linear.packed_weight_scale
        stored, inputs = weights.shape[1], _inputs(linear)
        skip = 0 if stored == inputs else self.comm.rank * inputs
        return weights.data_ptr() + skip * 16, scales.data_ptr() + skip, stored

    def __call__(self, linear, x: Rows, layer: int, crossing: int) -> None:
        assert x.parts == 1
        real = self.stages.real
        self.stages.keep(real)
        if not self.takes_codes:
            send(self.comm, linear.weight, x, real)
        elif x.codes is None:
            mxfp8.send(self.comm, linear.weight, linear.packed_weight_scale, x, real)
        else:
            weights = (linear.weight, linear.packed_weight_scale)
            mxfp8_rows.send(self.comm, *weights, x, _inputs(linear), real)


def prepare(model, stages) -> SendingProduct:
    device = model.norm.weight.device
    for name in ("send_2048_64", "send_2048_32", "send_4096_32"):
        _function(name, device.index)
    for inputs in mxfp8.WAVES:
        mxfp8._function(f"send_fp8_{inputs}", device.index)
    for name in mxfp8_rows.KERNELS:
        mxfp8_rows._function(name, device.index)
    linears = [x.self_attn.o_proj for x in model.layers]
    linears += [x.feed_forward.unpooler for x in model.layers]
    return SendingProduct(stages, all(map(_in_mxfp8, linears)))
