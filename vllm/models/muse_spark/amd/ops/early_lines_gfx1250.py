# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP text: one workgroup of each L2 half asks for a tile's rows a few tiles before the others
read them."""

EARLY_LINES = r"""
__device__ __forceinline__ int early_share(int id, int groups, int lines, int thread, int threads) {
  const int rank = id / 8 * 4 + id % 4, half = groups / 2, each = (lines + half - 1) / half;
  return (rank * each + thread * each / threads) % lines * 256;
}
template <class T> __device__ __forceinline__ void ask_early(const T *p) { __builtin_prefetch((const void *)p, 0, 2); }
"""
