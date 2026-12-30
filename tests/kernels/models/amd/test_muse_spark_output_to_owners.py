# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's output matrix that stores each row's part at the rank that owns it, against the
fp64 product of the same rounded values, beside a launch that writes its rows late and in any
order."""

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale, shuffle_weight

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.models.muse_spark.amd.ops import dense_fp8_gfx1250 as dense
from vllm.models.muse_spark.amd.ops import out_product_owner_gfx1250 as output
from vllm.models.muse_spark.amd.stages import Rows

RANK, OWNERS, SOURCES = 2, 128, 4

_WRITER = r"""#include <hip/hip_runtime.h>
extern "C" __global__ __launch_bounds__(512) void late(const int *from, int *to, const int *waits, int rows) {
  const int t = threadIdx.x, row = blockIdx.x, scale = rows * 512 + row * 16 + t;
  const int v = from[row * 512 + t], s = t < 16 ? from[scale] : 0;
  if (!t) for (const long long t0 = wall_clock64(); wall_clock64() - t0 < waits[row];) __builtin_amdgcn_s_sleep(1);
  __syncthreads();
  to[row * 512 + t] = v;
  if (t < 16) to[scale] = s;
}
"""


def _mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    codes, scales = mxfp8_e4m3_quantize(x.bfloat16())
    scales = scales.contiguous().view(torch.uint8).view(x.shape[0], -1)
    values = codes.double() * torch.exp2(scales.double() - 127).repeat_interleave(32, 1)
    return codes.contiguous(), scales, values


@pytest.mark.parametrize("rows", [40, 65, 128, 200, 512])
def test_parts_reach_their_owners(rows: int):
    torch.manual_seed(rows)
    device = torch.device("cuda", 0)
    codes, scales, weight = _mxfp8(torch.randn(8192, 2048, device=device) * 0.02)
    scales = shuffle_mxfp8_bpreshuffle_scale(scales.view(torch.float8_e8m0fnu))
    packed = shuffle_weight(codes).contiguous(), scales.contiguous()
    x_codes, x_scales, x = _mxfp8(torch.randn(rows, 2048, device=device))
    x_all = torch.cat([t.view(torch.uint8).view(-1) for t in (x_codes, x_scales)])
    waits = torch.randint(0, 100_000, (rows,), dtype=torch.int32, device=device)
    real = rows - 5
    waits[real:] = 0
    x_real = x_all.clone()
    x_real[: rows * 2048].view(rows, -1)[real:] = 255
    x_real[rows * 2048 :].view(rows, -1)[real:] = 255
    arriving = torch.full_like(x_all, 255)
    boxes = torch.full((4, OWNERS, SOURCES, 8192), -1, dtype=torch.int16, device=device)
    addresses = torch.tensor([box.data_ptr() for box in boxes], device=device)
    count = torch.tensor([real], dtype=torch.int32, device=device)
    writer = lambda name, device: dense.load(_WRITER, name, device)  # noqa: E731
    output._function(device.index)
    torch.cuda.synchronize()

    args = x_real.data_ptr(), arriving.data_ptr(), waits.data_ptr(), rows
    dense._launch("late", "<3Qi4x", args, rows, 512, device, False, writer)
    rows_x = Rows(arriving, marks=True, codes=arriving)
    output.send(*packed, rows_x, addresses.data_ptr(), RANK, count)
    torch.cuda.synchronize()

    row = torch.arange(rows, device=device)
    got = boxes[row % 4, row // 4, RANK].view(torch.bfloat16).double()
    boxes[row % 4, row // 4, RANK] = -1
    assert (boxes == -1).all()
    want = x @ weight.T
    error = (got - want).view(rows, -1, output.COLUMNS)[:real].norm(dim=2)
    error /= want.view(rows, -1, output.COLUMNS)[:real].norm(dim=2)
    assert error.max().item() < 3e-3
    assert not got[real:].any()
