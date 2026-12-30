# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What the exchange puts into its packets: a word of all ones means "not here yet"."""

import ctypes
import struct

import pytest
import torch

pytest.importorskip("aiter")

from vllm.platforms.rocm import on_gfx1250

if not (torch.cuda.is_available() and on_gfx1250()):
    pytest.skip("gfx1250 only", allow_module_level=True)

from vllm.models.ergo.amd.ops.boundary_gfx1250 import _SOURCE, _check, _hip, compile_hip

PROBE = r"""
extern "C" __global__ __launch_bounds__(256) void probe(
    const float *in, float *rounded, v4 *packet, int n) {
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const float a = in[2 * i], b = in[2 * i + 1];
    rounded[2 * i] = bf(a);
    rounded[2 * i + 1] = bf(b);
    packet[i] = sendable(v4{pack(a, b), pack(b, a), pack(a, a), pack(b, b)});
  }
}
"""


def probe(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rounded = torch.empty_like(values)
    packets = torch.empty(
        values.numel() // 2, 4, 2, dtype=torch.bfloat16, device="cuda"
    )
    hip, module, fn = _hip(), ctypes.c_void_p(), ctypes.c_void_p()
    code = compile_hip(_SOURCE + PROBE)
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "module load")
    _check(hip.hipModuleGetFunction(ctypes.byref(fn), module, b"probe"), "probe")
    pointers = (t.data_ptr() for t in (values, rounded, packets))
    args = struct.pack("<3Qi", *pointers, values.numel() // 2)
    buf, size = ctypes.create_string_buffer(args, len(args)), ctypes.c_size_t(len(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3
    )
    stream = torch.cuda.current_stream().cuda_stream
    rc = hip.hipModuleLaunchKernel(
        fn, 64, 1, 1, 256, 1, 1, 0, stream, None, ctypes.addressof(extra)
    )
    _check(rc, "probe launch")
    torch.accelerator.synchronize()
    return rounded, packets


def test_packets_round_like_bf16_and_never_read_as_empty():
    gen = torch.Generator("cuda").manual_seed(0)
    n = 1 << 20
    bits = torch.randint(-(1 << 31), 1 << 31, (n,), device="cuda", generator=gen)
    bits[: n // 4] = bits[: n // 4] & ~0xFFFF | 0x8000
    bits[n // 4 : n // 2] |= 0x7F800000
    bits[n // 2 : n // 2 + 4096] = -1
    bits[n // 2 + 4096 : n // 2 + 8192] = 0x7F800000
    values = bits.to(torch.int32).view(torch.float32)

    rounded, packets = probe(values)

    expected = values.to(torch.bfloat16)
    number = ~values.isnan()
    assert torch.equal(rounded[number], expected[number].float())
    assert rounded[~number].isnan().all()
    a, b = expected.view(-1, 2).unbind(1)
    want = torch.stack((a, b, b, a, a, a, b, b), 1).view(-1, 4, 2)
    torch.testing.assert_close(packets, want, rtol=0, atol=0, equal_nan=True)
    assert (packets.view(torch.int32) != -1).all()
