# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Output projection and unpooler for decode steps, MXFP8 weights and BF16 rows: each rank's
partial rows go straight to the mailboxes of all ranks."""

import ctypes
import functools
import struct

import torch

from vllm.logger import init_logger
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.ergo.amd.ops.window_attention_gfx1250 import COMMON, _launcher

from ..stages import Rows

logger = init_logger(__name__)

H = 8192
COLUMNS = 64
WAVES = {2048: 8, 4096: 16}

_SOURCE = (
    COMMON
    + r"""
#define UNROLL _Pragma("unroll")
#define LOOP _Pragma("clang loop unroll(disable)")
typedef int v2i __attribute__((vector_size(8)));
typedef int v16i __attribute__((vector_size(64)));
typedef unsigned short u16x2 __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) int gi;
constexpr int KW = 256, ST = KW / 128;
constexpr int CT = 4, PITCH = 33, TILE = 16 * PITCH, SP = CT * 4 + 1;
struct Args {
  const char *x, *w, *ws;
  const unsigned *tags;
  const int *real;
  char *const *box;
  const unsigned *gate;
  int number, need;
  int rows, me, marks;
  int stored, skip;
};
__device__ __forceinline__ int scale_of(float amax) {
  const unsigned r = __float_as_uint(amax) + 0x200000u;
  return r >= 0x7f800000u ? 254 : max((int)(r >> 23 & 0xff) - 8, 0);
}
__device__ __forceinline__ u16x2 pmax(u16x2 a, u16x2 b) { return __builtin_elementwise_max(a, b); }
__device__ __forceinline__ u16x2 pair_of(unsigned pair) { return __builtin_bit_cast(u16x2, pair & 0x7fff7fffu); }
__device__ __forceinline__ u16x2 top(const u4 q) { return pmax(pmax(pair_of(q.x), pair_of(q.y)), pmax(pair_of(q.z), pair_of(q.w))); }
__device__ __forceinline__ int to_fp8(const u4 a, const u4 b, int *out) {
  const u16x2 p = pmax(top(a), top(b));
  unsigned mx = max((unsigned)p.x, (unsigned)p.y);
  mx = max(mx, (unsigned)__builtin_amdgcn_permlanex16(mx, mx, 0x76543210, 0xfedcba98, true, true));
  const int sc = scale_of(__uint_as_float(mx << 16));
  const float f = __uint_as_float((unsigned)max(sc, 1) << 23);
  const v2i x = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, a), f),
            y = (v2i)__builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(b8, b), f);
  out[0] = x[0], out[1] = x[1], out[2] = y[0], out[3] = y[1];
  return sc;
}
__device__ __forceinline__ void lds_meet() {
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <int K, int AHEAD> __device__ __forceinline__ void product(const Args &p) {
  constexpr int NW = K / KW, SUMS = AHEAD * TILE, TURNS = NW == 8 ? 2 : 1, ROOM = SUMS + TURNS * 16 * SP;
  constexpr int EACH = 16 / NW, PIECES = CT * 4;
  static_assert(ROOM * NW * 16 <= 320 * 1024 && EACH * PIECES <= 32);
  __shared__ i4 room[NW * ROOM];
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
  const char *const slice = p.x + k0 * 2;
  unsigned lane = l * 16;
  int offset[16];
  UNROLL for (int r = 0; r < 16; r++) {
    offset[r] = min(r, (rows - 1) % 16) * (K * 2);
    asm volatile("" : "+s"(offset[r]));
  }
  asm volatile("" : "+v"(lane));
  Deadline wait;
  if (p.gate && !t)
    while (tag_load(p.gate + group % rows * 32) != (unsigned)p.need) wait.check();
  if (p.tags && t < real)
    while (tag_load(p.tags + t * 32) != (unsigned)p.number) wait.check();
  if (p.marks && !wv && real > 0) {
    const char *line = p.x + (size_t)(group % real) * K * 2 + group / real % (K / 256) * 512 + l * 16;
    LOOP for (;;) {
      const u4 v = __builtin_bit_cast(u4, __builtin_amdgcn_cooperative_atomic_load_8x16B((gi4 *)line, __ATOMIC_RELAXED, "agent"));
      if (!__ballot(marked(v.xy) || marked(v.zw))) break;
      wait.check();
    }
  }
  if (p.gate || p.tags || p.marks) lds_meet();
  const auto load = [&](int at) __attribute__((always_inline)) {
    li4 *const place = (li4 *)&mine[at % AHEAD * TILE + l];
    const size_t from = (size_t)at * (16 * K * 2);
    UNROLL for (int r = 0; r < 16; r++) {
      const char *a = slice + from + (at * 16 + 16 <= rows ? r * (K * 2) : offset[r]);
      __builtin_amdgcn_global_load_async_to_lds_b128((gi4 *)(a + lane), place + r * PITCH, 0, 8);
    }
  };
  const auto arrived = [&](int at) __attribute__((always_inline)) {
    if (AHEAD > 1 && at + 1 < n) __builtin_amdgcn_s_wait_asynccnt(16);
    else __builtin_amdgcn_s_wait_asynccnt(0);
    asm volatile("" : : : "memory");
  };
  const auto word = [&](int at, int s, int k, int o) __attribute__((always_inline)) {
    return *(const u4 *)&mine[at % AHEAD * TILE + q * PITCH + (s * 4 + k) * 4 + h * 2 + o];
  };
  const int sums = SUMS + (wv * EACH + l / PIECES % EACH) * SP + l % PIECES, others = NW == 16 ? h * 8 : 0;
  const auto read_sums = [&](f4 (&v)[8], int i) __attribute__((always_inline)) {
    UNROLL for (int u = 0; u < 8; u++) v[u] = *(const f4 *)&room[(others + u) * ROOM + i % TURNS * 16 * SP + sums];
  };
  const auto send = [&](u2 v, int row, int piece) __attribute__((always_inline)) {
    if (row >= rows) return;
    const u2 sent{min(v.x, ~1u), min(v.y, ~1u)};
    const unsigned at = (row * 4 + p.me) * H_BYTES + group * (CT * 32) + piece * 8;
    UNROLL for (int d = 0; d < 4; d++)
      asm volatile("global_store_b64 %0, %1, %2 scope:SCOPE_SYS" : : "v"(at), "v"(sent), "s"(box[d]) : "memory");
  };
  const auto finish = [&](f4 (&v)[8], int i) __attribute__((always_inline)) {
    UNROLL for (int m = 4; m; m >>= 1) UNROLL for (int j = 0; j < m; j++) v[j] = v[2 * j] + v[2 * j + 1];
    if (NW == 16) {
      const auto other = [](float f) { return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__float_as_uint(f), __float_as_uint(f), 0x76543210, 0xfedcba98, true, true)); };
      v[0] += f4{other(v[0].x), other(v[0].y), other(v[0].z), other(v[0].w)};
    }
    if (l < EACH * PIECES)
      send(u2{pack(v[0].x, v[0].y), pack(v[0].z, v[0].w)}, i * 16 + wv * EACH + l / PIECES, l % PIECES);
  };
  UNROLL for (int at = 0; at < AHEAD; at++) if (at < n) load(at);
  LOOP for (int i = 0; i < n; i++) {
    arrived(i);
    if (p.marks) LOOP for (;;) {
      bool missing = false;
      UNROLL for (int s = 0; s < ST; s++) UNROLL for (int k = 0; k < 4; k++) UNROLL for (int o = 0; o < 2; o++) {
        const u4 v = word(i, s, k, o);
        missing |= max(max(v.x, v.y), max(v.z, v.w)) == MARK;
      }
      if (!__ballot(missing && i * 16 + q < real)) break;
      wait.check();
      load(i);
      __builtin_amdgcn_s_wait_asynccnt(0);
      asm volatile("" : : : "memory");
    }
    v16i a[ST];
    int ak[ST] = {};
    UNROLL for (int s = 0; s < ST; s++) UNROLL for (int k = 0; k < 4; k++) {
      u4 raw[2];
      UNROLL for (int o = 0; o < 2; o++) {
        raw[o] = word(i, s, k, o);
        if (i * 16 + q >= real) raw[o] = u4{0, 0, 0, 0};
      }
      int o[4];
      ak[s] |= to_fp8(raw[0], raw[1], o) << (8 * k);
      UNROLL for (int e = 0; e < 4; e++) a[s][k * 4 + e] = o[e];
    }
    asm volatile("s_wait_dscnt 0x0" : : : "memory");
    if (i + AHEAD < n) load(i + AHEAD);
    f8 acc[CT];
    UNROLL for (int c = 0; c < CT; c++) {
      acc[c] = f8{};
      UNROLL for (int s = 0; s < ST; s++)
        acc[c] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, b[c][s], 0, a[s], 0, acc[c], 0, 0, wk[c][s], 0, 0, ak[s], 0, 0);
    }
    if (TURNS == 1 && i) lds_meet();
    UNROLL for (int c = 0; c < CT; c++) {
      f4 *at = (f4 *)&mine[SUMS + (i % TURNS * 16 + q) * SP + c * 4 + h * 2];
      at[0] = f4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
      at[1] = f4{acc[c][4], acc[c][5], acc[c][6], acc[c][7]};
    }
    lds_meet();
    f4 v[8];
    read_sums(v, i);
    finish(v, i);
  }
  LOOP for (int row = n * 16 + wv; row < rows; row += NW)
    if (l < PIECES) send(u2{0, 0}, row, l);
}
#define KERNEL(NAME, K, AHEAD, REGISTERS, NEXT)                                          \
  extern "C" __global__ __launch_bounds__(K / KW * 32) __attribute__((amdgpu_num_vgpr(REGISTERS))) \
  void NAME(Args p) {                                                                    \
    PREFETCH_CODE(NEXT);                                                                 \
    product<K, AHEAD>(p);                                                                \
  }
KERNEL(send_fp8_2048, 2048, 2, 512, send_fp8_4096)
KERNEL(send_fp8_4096, 4096, 1, 256, code_end)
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


def send(comm, codes, scales, x: Rows, real: torch.Tensor | None) -> None:
    """Sends this rank's part of `x.x [rows, K] @ weight.T [K, 8192]` to all ranks' mailboxes."""
    rows, k = x.x.shape
    assert x.x.dtype == torch.bfloat16 and x.x.is_contiguous()
    device, stored = codes.device, codes.shape[1]
    skip = 0 if stored == k else comm.rank * k
    box, gate, need = comm.outbox()
    tensors = (x.x, codes, scales, x.tags, real)
    pointers = (0 if t is None else t.data_ptr() for t in tensors)
    numbers = (x.number, need, rows, comm.rank, int(x.marks), stored, skip)
    args = struct.pack("<7Q7i4x", *pointers, box, gate, *numbers)
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(device).cuda_stream
    threads = WAVES[k] * 32
    grid = (H // COLUMNS * threads, 1, 1, threads, 1, 1)
    beside = int(x.tags is not None or x.marks)
    fn = _function(f"send_fp8_{k}", device.index)
    rc = _launcher()(fn, *grid, 0, stream, None, ctypes.addressof(extra), None, None, beside)
    _check(rc, "product that sends its rows")
