# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""HIP text shared by the gfx1250 kernels: PREFETCH_CODE at the start of a kernel brings its
machine code into the instruction cache."""

import os

LONG_FETCH = ""
if os.environ.get("VLLM_GFX1250_LONG_FETCH") == "0":
    LONG_FETCH = "#define NOPREFETCH\n"

CODE_FETCH = r"""
#ifndef CODE_WAVES
#define CODE_WAVES (blockDim.x / 32)
#endif
#ifdef NOPREFETCH
#define PREFETCH_CODE(NEXT)
#define FETCH_CODE(PC, SIZE)
#define CODE_FETCH_ON
#else
#define CODE_FETCH_ON do { unsigned one_; asm volatile("s_mov_b32 %0, 1\n\ts_setreg_b32 hwreg(HW_REG_MODE, 24, 1), %0" : "=&s"(one_)); } while (0)
#define FETCH_CODE(PC, SIZE) do {                                                                    \
    asm volatile("s_wait_xcnt 0x0" : : : "memory");                                                  \
    const unsigned span_ = (SIZE) < 57344u ? (SIZE) : 57344u;                                        \
    for (unsigned at_ = __builtin_amdgcn_readfirstlane(threadIdx.x / 32) * 4096u; at_ < span_; at_ += CODE_WAVES * 4096u) { \
      const unsigned lines_ = (span_ - at_ + 127) / 128;                                             \
      __builtin_amdgcn_s_prefetch_inst((const void *)((PC) + at_), (lines_ < 32 ? lines_ : 32) - 1); \
    }                                                                                                \
  } while (0)
#define PREFETCH_CODE(NEXT) do {                                                                       \
    unsigned long pc_; unsigned size_;                                                              \
    asm volatile("s_mov_b32 %1, 1\n\ts_setreg_b32 hwreg(HW_REG_MODE, 24, 1), %1\n\t"                \
                 "s_getpc_b64 %0\n.Lcode_" #NEXT ":\n\t"                                            \
                 "s_mov_b32 %1, " #NEXT "-.Lcode_" #NEXT : "=&s"(pc_), "=&s"(size_));               \
    FETCH_CODE(pc_, size_);                                                                          \
  } while (0)
#endif
#define CODE_END extern "C" __global__ void code_end(int) {}
"""
