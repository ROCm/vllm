# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Norms of queries and keys and the insert of the step's keys and values into the FP8 cache, in
one launch between the QKV projection and the whole-context attention of a prompt."""

import ctypes
import functools
import struct

import torch

from .boundary_gfx1250 import _check, _hip, compile_hip
from .window_attention_gfx1250 import COMMON

GROUPS = 256
WAVES = 16
_HEAD_DIM = 128
_HEADS_PER_KV = 8
KERNELS = ("prefill_store", "prefill_store_kv")

_SOURCE = COMMON + f"#define WAVES {WAVES}\n" + r"""
constexpr int NW = WAVES, NT = NW * 32;
struct Args {
  char *qkv, *q, *kv; const __attribute__((address_space(4))) long *slots;
  const float *qw, *kw; const __attribute__((address_space(4))) float *ks, *vs;
  long block, head, token;
  int page, shift, rows; float eps;
};
__device__ inline int uni(int x) { return (int)__builtin_amdgcn_readfirstlane(x); }
template <int M> __device__ inline float add_xor(float v) {
  return v + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x160 + M, 0xf, 0xf, true));
}
__device__ inline float squares(unsigned a, unsigned b) {
  const float x = lo(a), y = hi(a), z = lo(b), w = hi(b);
  return __builtin_fmaf(w, w, __builtin_fmaf(z, z, __builtin_fmaf(y, y, x * x)));
}
__device__ inline float bf(float f) { return (float)(__bf16)f; }
__device__ inline unsigned fp8(float f) {
  const unsigned bits = __builtin_bit_cast(unsigned, f), sign = bits >> 24 & 0x80;
  const float a = fminf(__builtin_fabsf(f), 448.f);
  const unsigned b = __builtin_bit_cast(unsigned, a);
  const unsigned small = __builtin_bit_cast(unsigned, a + 16384.f) - 0x46800000u;
  const unsigned large = (b - (120u << 23) + 0x7ffffu + (b >> 20 & 1)) >> 20;
  return (a < 0x1p-6f ? small : large) | sign;
}
template <int Q> __device__ inline void run(const Args &p) {
  const int me = blockIdx.x * NW + uni(threadIdx.x / 32), waves = gridDim.x * NW;
  if (me >= p.rows) return;
  constexpr long ROW = (2 * Q + 4) * D * 2, KEYS = 2 * Q * D * 2;
  const int l = threadIdx.x % 32, d = l % 8, from = KEYS + (l / 16 + l % 16 / 8 * 2) * D * 2 + d * 32;
  const bool key = l % 16 < 8;
  float qw[8], kw[16];
#pragma unroll
  for (int i = 0; i < (Q ? 8 : 0); i++) qw[i] = p.qw[l % 16 * 8 + i];
#pragma unroll
  for (int i = 0; i < 16; i++) kw[i] = p.kw[d * 16 + i];
  const float by = 1.f / (key ? *p.ks : *p.vs);
#pragma clang loop unroll(disable)
  for (int row = me; row < p.rows; row = uni(row + waves)) {
    char *x = p.qkv + row * ROW;
    u4 q[Q ? Q : 1], kv[2];
#pragma unroll
    for (int h = 0; h < Q; h++) q[h] = *(const u4 *)(x + h * 512 + l * 16);
    kv[0] = *(const u4 *)(x + from), kv[1] = *(const u4 *)(x + from + 16);
    const long slot = p.slots[row];
#pragma unroll
    for (int h = 0; h < Q; h++) {
      const u4 v = q[h];
      const float a = add_xor<1>(add_xor<2>(add_xor<4>(add_xor<8>(squares(v.x, v.y)))));
      const float b = add_xor<1>(add_xor<2>(add_xor<4>(add_xor<8>(squares(v.z, v.w)))));
      const float r = rsqrtf((a + b) / D + p.eps);
      *(u4 *)(p.q + row * KEYS + h * 512 + l * 16) = u4{pack(lo(v.x) * (r * qw[0]), hi(v.x) * (r * qw[1])), pack(lo(v.y) * (r * qw[2]), hi(v.y) * (r * qw[3])),
                                                       pack(lo(v.z) * (r * qw[4]), hi(v.z) * (r * qw[5])), pack(lo(v.w) * (r * qw[6]), hi(v.w) * (r * qw[7]))};
    }
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const u4 v = kv[i / 2];
      s[i] = add_xor<1>(add_xor<2>(add_xor<4>(i % 2 ? squares(v.z, v.w) : squares(v.x, v.y))));
    }
    const float r = rsqrtf(((s[0] + s[2]) + (s[1] + s[3])) / D + p.eps);
    u4 o{0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const unsigned word = kv[i / 8][i % 8 / 2];
      const float v = i % 2 ? hi(word) : lo(word);
      o[i / 4] |= fp8((key ? bf(v * (r * kw[i])) : v) * by) << i % 4 * 8;
    }
    char *to = slot < 0 ? x + KEYS : p.kv + (slot >> p.shift) * p.block + (slot & (p.page - 1)) * p.token;
    *(u4 *)(to + (l / 16 * (slot < 0 ? D * 2 : p.head) + l % 16 * 16)) = o;
  }
}
extern "C" __global__ __launch_bounds__(NT) void prefill_store(Args p) { run<8>(p); }
extern "C" __global__ __launch_bounds__(NT) void prefill_store_kv(Args p) { run<0>(p); }
"""


@functools.cache
def _function(device: int, name: str) -> ctypes.c_void_p:
    hip = _hip()
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SOURCE)), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), name)
    return fn


def prepare(device: torch.device) -> None:
    """Compile and load ahead of the first step."""
    for name in KERNELS:
        _function(device.index, name)


def prefill_store(
    qkv: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> torch.Tensor:
    kv_heads, page, rows = kv_cache.shape[1], kv_cache.shape[2], qkv.shape[0]
    assert qkv.is_contiguous() and qkv.dtype == torch.bfloat16 and kv_heads == 2
    columns = qkv.shape[1] // _HEAD_DIM - 2 * kv_heads
    assert columns in (0, _HEADS_PER_KV * kv_heads)
    assert slot_mapping.dtype == torch.int64 and slot_mapping.shape[0] >= rows
    for x in (q_weight, k_weight, k_scale, v_scale):
        assert x.dtype == torch.float32
    q = qkv.new_empty(rows, columns, _HEAD_DIM)
    tensors = (qkv, q, kv_cache, slot_mapping, q_weight, k_weight, k_scale, v_scale)
    args = struct.pack(
        "<8Q3q3if",
        *(x.data_ptr() for x in tensors),
        *kv_cache.stride()[:3],
        *(page, page.bit_length() - 1, rows, eps),
    )
    buf = ctypes.create_string_buffer(args, len(args))
    size = ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    name = KERNELS[columns == 0]
    fn, grid = _function(qkv.device.index, name), (GROUPS, 1, 1, 32 * WAVES, 1, 1)
    rc = _hip().hipModuleLaunchKernel(fn, *grid, 0, stream, None, ctypes.addressof(extra))
    _check(rc, name)
    return q


def blocker(qkv: torch.Tensor, kv_cache: torch.Tensor) -> str | None:
    """Why the kernel cannot run on these tensors, or None."""
    page, kv_heads = kv_cache.shape[2], kv_cache.shape[1]
    if qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        return f"projection {qkv.dtype}, strides {qkv.stride()}"
    if kv_heads != 2 or qkv.shape[1] not in (4 * _HEAD_DIM, (_HEADS_PER_KV + 2) * 2 * _HEAD_DIM):
        return f"{qkv.shape[1]} columns on {kv_heads} KV heads"
    if kv_cache.element_size() != 1 or kv_cache.shape[3] != 2 * _HEAD_DIM:
        return f"cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    if kv_cache.stride(3) != 1:
        return f"cache strides {kv_cache.stride()}"
    if page < 32 or page & (page - 1):
        return f"block size {page}"
    return None
