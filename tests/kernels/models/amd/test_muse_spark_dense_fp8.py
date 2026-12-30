# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's dense matrices with MXFP8 weights at decode sizes against the fp64 product of the
same rounded values, behind a barrier and beside the launch that writes the rows."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale, shuffle_weight

from vllm.model_executor.kernels.linear.mxfp8.aiter import AiterFlyDSLMxfp8LinearKernel
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quant_dequant,
    mxfp8_e4m3_quantize,
)
from vllm.models.ergo.amd.ops.boundary_gfx1250 import _check, _hip, compile_hip
from vllm.models.muse_spark.amd.ops import dense_fp8_gfx1250 as dense
from vllm.models.muse_spark.amd.ops import dense_many_gfx1250 as many
from vllm.models.muse_spark.amd.ops import dense_wide_gfx1250 as wide
from vllm.models.muse_spark.amd.stages import Rows, clear_tags
from vllm.utils.torch_utils import set_default_torch_dtype

_SENDER = r"""#include <hip/hip_runtime.h>
typedef int v4i __attribute__((vector_size(16)));
typedef __attribute__((address_space(1))) v4i gi4;
typedef __attribute__((address_space(1))) long long gl;
typedef __attribute__((address_space(1))) int gi;
extern "C" __global__ __launch_bounds__(1024) void sender(const char *from, char *to, const char *codes, char *codes_to, unsigned *tags, const int *waits, int number, int rows) {
  const int t = threadIdx.x, row = blockIdx.x;
  const v4i v = *(const gi4 *)(from + (size_t)row * 16384 + t * 16);
  const size_t scale = (size_t)rows * 8192 + row * 256 + t % 64 * 4;
  const long long c = *(const gl *)(codes + (size_t)row * 8192 + t * 8);
  const int s = *(const gi *)(codes + scale);
  if (!t) for (const unsigned long long t0 = wall_clock64(); wall_clock64() - t0 < waits[row];) __builtin_amdgcn_s_sleep(1);
  __syncthreads();
  *(gi4 *)(to + (size_t)row * 16384 + t * 16) = v;
  *(gl *)(codes_to + (size_t)row * 8192 + t * 8) = c;
  if (t < 64) *(gi *)(codes_to + scale) = s;
  asm volatile("s_wait_storecnt 0x0" : : : "memory");
  __syncthreads();
  if (!t) asm volatile("global_store_b32 %0, %1, off scope:SCOPE_DEV" : : "v"(tags + row * 32), "v"(number) : "memory");
}
"""

_READER = r"""#include <hip/hip_runtime.h>
extern "C" __global__ __launch_bounds__(256) void reader(const int *from, int *to, int words) {
  constexpr int N = 36;
  const int lane = blockIdx.x * 256 + threadIdx.x, lanes = gridDim.x * 256;
  bool seen[N] = {};
  const unsigned long long t0 = wall_clock64();
  for (int left = N; left && wall_clock64() - t0 < 1000000;) {
    int v[N];
#pragma unroll
    for (int i = 0; i < N; i++)
      if (const int at = lane + i * lanes; at < words)
        asm volatile("global_load_b32 %0, %1, off scope:SCOPE_DEV" : "=&v"(v[i]) : "v"(from + at) : "memory");
    asm volatile("s_wait_loadcnt 0x0" : : : "memory");
    left = 0;
#pragma unroll
    for (int i = 0; i < N; i++) {
      const int at = lane + i * lanes;
      if (at >= words || seen[i]) continue;
      asm volatile("" : "+v"(v[i]));
      if (v[i] == -1) left++;
      else to[at] = v[i], seen[i] = true;
    }
  }
}
"""


@pytest.fixture(scope="module", params=dense.COLUMNS)
def weights(request):
    gen = torch.Generator("cuda").manual_seed(request.param)
    shape = request.param, dense.INPUTS
    out = []
    for _ in range(2):
        w = torch.randn(shape, device="cuda", generator=gen).mul_(0.02).bfloat16()
        codes, scale = mxfp8_e4m3_quantize(w)
        scale = scale.contiguous().view(torch.float8_e8m0fnu)
        scale = shuffle_mxfp8_bpreshuffle_scale(scale)
        exact = mxfp8_e4m3_quant_dequant(w).double()
        out.append((shuffle_weight(codes.contiguous()), scale, exact))
    return out


def rows_of(rows, seed):
    gen = torch.Generator("cuda").manual_seed(seed)
    x = torch.randn(rows, dense.INPUTS, device="cuda", generator=gen)
    size = torch.randint(-6, 6, (rows, 1), device="cuda", generator=gen)
    return (x * torch.exp2(size.float())).bfloat16()


def check(y, x, exact, real):
    want = mxfp8_e4m3_quant_dequant(x[:real]).double() @ exact.T
    error = (y[:real].double() - want).norm(dim=1) / want.norm(dim=1)
    assert error.max().item() < 3e-3
    assert not y[real:].any()


def with_codes(x):
    codes, scales = mxfp8_e4m3_quantize(x)
    parts = [t.contiguous().view(torch.uint8).view(-1) for t in (codes, scales)]
    return Rows(x, codes=torch.cat(parts).view(len(x), -1))


@pytest.mark.parametrize("rows", [1, 8, 9, 16, 17, 32, 33, 64, 65, 95, 128])
def test_whole(weights, rows):
    codes, scales, exact = weights[0]
    x = rows_of(rows, rows)
    check(dense.whole(codes, scales, with_codes(x)).x, x, exact, rows)


@pytest.mark.parametrize("rows", [1, 16, 17, 40, 48, 64, 100, 128, 500])
def test_many(weights, rows):
    codes, scales, exact = weights[0]
    x = rows_of(rows, rows)
    with set_default_torch_dtype(torch.bfloat16):
        y = many.many(codes, scales, with_codes(x)).x
    check(y, x, exact, rows)


def add(parts, rows):
    p = parts[:, :rows]
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))


@pytest.mark.parametrize("rows", [1, 7, 8, 16, 17, 32, 33, 64, 100, 128])
def test_product(weights, rows):
    codes, scales, exact = weights[0]
    x = rows_of(rows, rows)
    with set_default_torch_dtype(torch.bfloat16):
        y = dense.product(codes, scales, Rows(x)).x
    check(y, x, exact, rows)


@pytest.mark.parametrize("coded", [False, True])
@pytest.mark.parametrize("rows", [40, 96, 128, 200, 480])
def test_one_use_in_a_recorded_step(weights, rows, coded):
    codes, scales, exact = weights[0]
    if rows > dense.OWN_ROWS and not (coded and len(codes) == dense.QKVG):
        pytest.skip("AITER's GEMM")
    linear = torch.nn.Module()
    linear.weight = torch.nn.Parameter(codes, requires_grad=False)
    linear.packed_weight_scale = scales
    held = []
    stages = SimpleNamespace(real=None, keep=lambda *t: held.append(t))
    source = with_codes(rows_of(rows, 0))
    x = Rows(source.x.clone(), codes=source.codes.clone() if coded else None)
    with set_default_torch_dtype(torch.bfloat16):
        kernel, graph = dense.Dense(stages, codes.device), torch.cuda.CUDAGraph()
        kernel(linear, x, None)
        with torch.cuda.graph(graph):
            clear_tags()
            kernel.new_step()
            x.x.copy_(source.x)
            if coded:
                x.codes.copy_(source.codes)
            y = kernel(linear, x, None).x
    for seed in range(1, 5):
        new = with_codes(rows_of(rows, seed))
        source.x.copy_(new.x)
        source.codes.copy_(new.codes)
        graph.replay()
        check(y, new.x, exact, rows)


@pytest.fixture(scope="module")
def send():
    hip, module, fn = _hip(), ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SENDER)), "load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, b"sender"), "sender")
    tags = torch.zeros(dense.MAX_ROWS * 32, dtype=torch.int32, device="cuda")
    keep = []

    def send(x, to, real, number):
        waits = torch.randint(0, 20000, (real,), device="cuda", dtype=torch.int32)
        keep.append(waits)
        coded = with_codes(x).codes
        keep.append(coded)
        tensors = x, to.x, coded, to.codes, tags, waits
        args = *(t.data_ptr() for t in tensors), number, x.shape[0]
        with pytest.MonkeyPatch.context() as m:
            m.setattr(dense, "_function", lambda *_: fn)
            dense._launch("sender", "<6Q2i", args, real, 1024, x.device, False)
        return to._replace(tags=tags, number=number)

    return send


@pytest.mark.parametrize("rows,real", [(8, 8), (24, 17), (32, 32), (40, 16), (64, 56), (95, 40), (128, 3)])
def test_beside_the_writer_of_the_rows(weights, send, rows, real):
    count = torch.tensor([real], dtype=torch.int32, device="cuda")
    to = torch.full((rows, dense.INPUTS), float("nan"), device="cuda").bfloat16()
    to = Rows(to, codes=torch.full((rows, 8448), 255, dtype=torch.uint8, device="cuda"))
    forms = [dense.product, many.many, dense.whole]
    if rows <= dense.PARTS_ROWS:
        forms.append(lambda *a: add(dense.parts(*a), rows))
    done = []
    for i in range(6 * len(forms)):
        x = rows_of(rows, 1000 * rows + i)
        codes, scales, exact = weights[i // len(forms) % 2]
        y = forms[i % len(forms)](codes, scales, send(x, to, real, i + 1), count)
        done.append((y.x if isinstance(y, Rows) else y, x, exact))
    for y, x, exact in done:
        check(y, x, exact, real)


@pytest.mark.parametrize("rows,real", [(129, 129), (200, 187), (256, 256), (480, 480), (512, 3)])
@pytest.mark.parametrize("marks", [False, True])
def test_wide(weights, send, rows, real, marks):
    if len(weights[0][0]) != dense.QKVG:
        pytest.skip("QKV only")
    count = torch.tensor([real], dtype=torch.int32, device="cuda")
    to = torch.full((rows, dense.INPUTS), float("nan"), device="cuda").bfloat16()
    to = Rows(to, codes=torch.full((rows, 8448), 255, dtype=torch.uint8, device="cuda"))
    kernel = wide.Wide(to.x.device)
    for step in range(3):
        kernel.new_step()
        for i in range(3):
            seed = 1000 * rows + 3 * step + i
            x, (codes, scales, exact) = rows_of(rows, seed), weights[i % 2]
            with set_default_torch_dtype(torch.bfloat16):
                y = kernel(codes, scales, send(x, to, real, seed), count, marks)
            check(y.x, x, exact, real)


def test_wide_marks_every_row(weights):
    codes, scales, exact = weights[0]
    if len(codes) != dense.QKVG:
        pytest.skip("QKV only")
    kernel = wide.Wide(codes.device)
    for step in ((512, 129, 257), (129,), (256, 480, 200, 480)):
        kernel.new_step()
        for rows in step:
            x = rows_of(rows, rows)
            check(kernel(codes, scales, with_codes(x), marks=True).x, x, exact, rows)
            assert (kernel.pair[kernel.uses % 2].contiguous().view(torch.int32) == -1).all()


@pytest.mark.parametrize("rows,real", [(9, 9), (64, 64), (65, 40), (128, 128), (129, 129), (137, 137), (200, 187), (256, 256)])
def test_rows_that_are_their_own_marks(weights, send, rows, real):
    if len(weights[0][0]) != dense.QKVG:
        pytest.skip("QKV only")
    count = torch.tensor([real], dtype=torch.int32, device="cuda")
    to = torch.full((rows, dense.INPUTS), float("nan"), device="cuda").bfloat16()
    to = Rows(to, codes=torch.empty((rows, 8448), dtype=torch.uint8, device="cuda"))
    linears = [SimpleNamespace(weight=SimpleNamespace(data=w), packed_weight_scale=s) for w, s, _ in weights]
    for linear in linears:
        linear.weight.shape = linear.weight.data.shape
    with set_default_torch_dtype(torch.bfloat16):
        kernel = dense.Dense(SimpleNamespace(real=count, keep=lambda *t: None), to.x.device)
        for step in range(3):
            kernel.new_step()
            for i in range(4):
                seed = 1000 * rows + 4 * step + i
                x = rows_of(rows, seed)
                to.codes.fill_(255)
                sent = send(x, to, rows, seed)
                if i:
                    sent = sent._replace(x=sent.x.to("meta"), own_words=True)
                y = kernel(linears[i % 2], sent, True)
                assert y.marks
                check(y.x, x, weights[i % 2][2], real)


@pytest.mark.parametrize("form", [dense.product, dense.whole])
def test_buffers_take_turns(weights, form):
    codes, scales, exact = weights[0]
    key = codes.device, codes.shape[0]
    turns = dense._parts_of(*key), dense._sums_of(*key)
    for t in turns:
        t.new_step()
    for rows in (90, 90, 32, 32, 8, 8):
        x = rows_of(rows, rows)
        y = form(codes, scales, with_codes(x), marks=True)
        assert y.marks
        check(y.x, x, exact, rows)
        for t in turns:
            assert (t.pair[t.turn][..., :rows, :].contiguous().view(torch.int32) == -1).all()


_SPOILER = r"""#include <hip/hip_runtime.h>
extern "C" __global__ __launch_bounds__(256) void spoiler(int *p, long n) {
  for (long i = blockIdx.x * 256l + threadIdx.x; i < n; i += gridDim.x * 256l) p[i] = -1;
}
"""


@pytest.mark.parametrize("rows", [24, 40, 64, 72, 96, 128])
@pytest.mark.parametrize("form", [dense.product, dense.whole])
def test_a_word_without_a_mark_is_final(weights, send, form, rows):
    codes, scales, exact = weights[0]
    x = rows_of(rows, rows)
    seen = torch.full((rows, len(codes) // 2), -1, dtype=torch.int32, device="cuda")
    read = dense.load(_READER, "reader", codes.device.index)
    dense._sums_of(codes.device, len(codes)).new_step()
    if form is dense.product and rows <= dense.PARTS_ROWS:
        dense._parts_of(codes.device, len(codes)).new_step()
    number = 1000 + len(codes) + rows + (form is dense.whole)
    to = send(x, with_codes(torch.zeros_like(x)), rows, number)
    y = form(codes, scales, to, marks=True).x
    args = y.data_ptr(), seen.data_ptr(), seen.numel()
    dense._launch("reader", "<2Qi", args, 32, 256, codes.device, True, of=lambda *_: read)
    assert torch.equal(seen, y.view(torch.int32))
    check(y, x, exact, rows)


@pytest.mark.parametrize("rows", [40, 128, 256])
@pytest.mark.parametrize("columns,inputs", [(4608, 8192), (8192, 4096), (8192, 2048)])
def test_next_launch_without_a_barrier(columns, inputs, rows):
    hip, module, fn = _hip(), ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), compile_hip(_SPOILER)), "load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, b"spoiler"), "spoiler")
    gen = torch.Generator("cuda").manual_seed(rows)
    w = torch.randn(columns, inputs, device="cuda", generator=gen).mul_(0.02).bfloat16()
    codes, scale = mxfp8_e4m3_quantize(w)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(codes, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    kernel = AiterFlyDSLMxfp8LinearKernel.__new__(AiterFlyDSLMxfp8LinearKernel)
    kernel.process_weights_after_loading(layer)
    x = torch.randn(rows, inputs, device="cuda", generator=gen).bfloat16()
    kernel.apply_weights(layer, x)
    torch.cuda.synchronize()
    graph, done = torch.cuda.CUDAGraph(), []
    sizes = rows * inputs, rows * inputs // 32, 2 * rows * columns * 4
    with torch.cuda.graph(graph), pytest.MonkeyPatch.context() as m:
        m.setattr(dense, "_function", lambda *_: fn)
        for _ in range(4):
            y = kernel.apply_weights(layer, x)
            for size in sizes:
                t = torch.empty(size, dtype=torch.uint8, device="cuda")
                args = t.data_ptr(), size // 4
                dense._launch("spoiler", "<Qq", args, 256, 256, x.device, True)
            done.append(y.clone())
    graph.replay()
    want = mxfp8_e4m3_quant_dequant(x).double() @ mxfp8_e4m3_quant_dequant(w).double().T
    for y in done:
        error = (y.double() - want).norm(dim=1) / want.norm(dim=1)
        assert error.max().item() < 3e-3
