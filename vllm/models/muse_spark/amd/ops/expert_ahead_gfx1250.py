# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefetch of one expert's weights of the next layer, chosen from the last step's picks. Writes
nothing that a result depends on."""

import ctypes
import functools
import struct

import torch

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip

from .expert_ring_gfx1250 import ring_defines
from .front_gfx1250 import _COMMON, _GROUPS, LOCAL_EXPERTS, RoutedRows, _launch
from .near_weights_gfx1250 import wanted

_LINE = 64
_PAUSE = 8.0

_SOURCE = (
    "#define CODE_WAVES 4\n"
    + _COMMON
    + r"""
extern "C" __global__ __launch_bounds__(128)
    void expert_ahead(const char *W, const char *S, const char *W2, const char *S2, const int *guess, int *next, const char *info, int T, int number, int pause) {
  PREFETCH_CODE(code_end);
  __shared__ __align__(16) int CNT[E];
  const int t = threadIdx.x, l = t & 31, w = RFL(t >> 5);
  const Dealt d = dealt(NG);
  constexpr int UPB = 512, DNB = 256, SU = 32, SD = 16, ALL = UPB + DNB + SU + SD;
  NOUNROLL for (int q = pause; q > 0; q -= 100) __builtin_amdgcn_s_sleep_var(q < 100 ? q : 100);
  v4i got = {-1, -1, -1, -1};
  if (guess) {
    ASK(got, guess, 0);
    ASKED;
    HERE(got);
  }
  const int e = RFL(got[0]);
  if (e >= 0 && e < E)
    NOUNROLL for (int k = d.share * 4 + w; k < ALL; k += NG * 2) {
      const char *q = k < UPB ? W + near_block(e, (k >> 1) + d.side * 256, k & 1, 9)
                    : k < UPB + DNB ? W2 + near_block(e, ((k - UPB) >> 1) + d.side * 128, (k - UPB) & 1, 8)
                    : k < UPB + DNB + SU ? S + ((size_t)e << 20) + ((size_t)d.side << 19) + (k - UPB - DNB) * 16384l
                                         : S2 + ((size_t)e << 19) + ((size_t)d.side << 18) + (k - UPB - DNB - SU) * 16384l;
      q += l * 256;
      UNROLL for (int half = 0; half < 2; half++, q += 8192) INTO_L2(q);
    }
  if (blockIdx.x || !next) return;
  if (t < E) CNT[t] = 0;
  lbar();
  if (w < 2)
    NOUNROLL for (int r = t; r < T; r += 64) {
      v4i p;
      ASK(p, info + (size_t)r * INFO, 0);
      ASKED;
      HERE(p);
      UNROLL for (int k = 0; k < TOPK; k++) {
#ifdef COPIES
        const int e = p[k >> 2] >> 8 * (k & 3) & 255, slot = p[0] != -1 && e / E == ME ? e % E : E;
#else
        const int slot = p[k >> 2] >> 8 * (k & 3) & 255;
#endif
        if (p[2] == number && slot < E) __hip_atomic_fetch_add((LD int *)&CNT[slot], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      }
    }
  asm volatile("s_wait_dscnt 0x0" : : : "memory");
  lbar();
  if (w) return;
  int best = max(CNT[l] << 8 | (E - 1 - l), CNT[l + 32] << 8 | (E - 1 - l - 32));
  UNROLL for (int k = 16; k; k >>= 1) best = max(best, __shfl_xor(best, k, 32));
  if (l == 0 && best >> 8) *next = E - 1 - (best & 255);
}
CODE_END
"""
)
_BUILDS = {"expert_ahead": (), "expert_ahead_near": ("-DNEAR=1",)}


@functools.cache
def _function(device: int, defines: tuple[str, ...]) -> ctypes.c_void_p:
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE, flags=defines)
    _check(_hip().hipModuleLoadData(ctypes.byref(module), code), "module load")
    rc = _hip().hipModuleGetFunction(ctypes.byref(fn), module, b"expert_ahead")
    _check(rc, "expert_ahead")
    return fn


class ExpertAhead:

    def __init__(self, device: torch.device, layers: int) -> None:
        for title, defines in _BUILDS.items():
            if title == "expert_ahead" or wanted():
                _function(device.index, defines)
        self.rank = 0
        self.guess = torch.full((layers, _LINE), -1, dtype=torch.int32, device=device)

    def ring(self, copies: int, rank: int) -> None:
        self.rank = rank
        for defines in _BUILDS.values():
            _function(self.guess.device.index, (*defines, *ring_defines(copies, rank)))

    def __call__(self, layer: int, picked: RoutedRows | None, experts=None) -> None:
        weights, guess, near, groups = (0, 0, 0, 0), 0, False, 1
        if experts is not None:
            assert experts.w13.shape[0] == LOCAL_EXPERTS
            tensors = experts.w13, experts.scale13, experts.w2, experts.scale2
            weights = tuple(x.data_ptr() for x in tensors)
            guess, near, groups = self.guess[layer + 1].data_ptr(), experts.near, _GROUPS
        count = 0, 0, 0, 0
        if picked is not None:
            rows = picked.picks.shape[0]
            count = self.guess[layer].data_ptr(), picked.info.data_ptr(), rows, picked.number
        args = struct.pack("<7Q3i4x", *weights, guess, *count, int(_PAUSE * 33))
        device = self.guess.device
        kind = _BUILDS["expert_ahead_near" if near else "expert_ahead"]
        if picked is not None:
            kind += ring_defines(picked.copies, self.rank)
        fn = _function(device.index, kind)
        _launch(fn, groups, 128, args, True, device)
