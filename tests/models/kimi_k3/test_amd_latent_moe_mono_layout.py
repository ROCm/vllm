# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config.kernel import KernelConfig
from vllm.models.kimi_k3.amd.ops import latent_moe_mono_gfx1250 as mono

pytestmark = pytest.mark.skipif(
    torch.version.hip is None,
    reason="AMD latent MoE monokernel requires ROCm",
)


def test_kernel_config_defaults():
    cfg = KernelConfig()
    assert cfg.rocm_latent_moe_monokernel is False
    assert cfg.rocm_latent_moe_monokernel_max_tokens == 64


def test_interleaved_front_weight_layout():
    w_sgu = torch.arange(2 * mono.SH_I * mono.H, dtype=torch.bfloat16).view(
        2 * mono.SH_I, mono.H
    )
    w_gate = torch.full((mono.NE, mono.H), 1.0, dtype=torch.bfloat16)
    w_down = torch.full((mono.LAT, mono.H), 2.0, dtype=torch.bfloat16)
    w_ilv = mono.make_interleaved_front_weight(w_sgu, w_gate, w_down)
    assert w_ilv.shape == (mono.FRONT_N, mono.H)
    assert w_ilv.is_contiguous()
    for blk in (0, 1, 47, 95):
        assert torch.equal(
            w_ilv[blk * 32 : blk * 32 + 16], w_sgu[blk * 16 : blk * 16 + 16]
        )
        assert torch.equal(
            w_ilv[blk * 32 + 16 : blk * 32 + 32],
            w_sgu[mono.SH_I + blk * 16 : mono.SH_I + blk * 16 + 16],
        )
    assert torch.equal(w_ilv[2 * mono.SH_I : 2 * mono.SH_I + mono.NE], w_gate)
    assert torch.equal(w_ilv[2 * mono.SH_I + mono.NE :], w_down)
    # Fallback de-interleave matches standard [gate, up] layout
    deilv = (
        w_ilv[: 2 * mono.SH_I]
        .view(mono.SH_I // 16, 2, 16, mono.H)
        .transpose(0, 1)
        .reshape(2 * mono.SH_I, mono.H)
    )
    assert torch.equal(deilv, w_sgu)


def test_folded_up_weight_accuracy():
    torch.manual_seed(0)
    w_up = torch.randn((mono.UP_N, mono.LAT), dtype=torch.bfloat16) * 0.02
    w_lnorm = torch.randn((mono.LAT,), dtype=torch.bfloat16) * 0.5 + 1.0
    lat = torch.randn((8, mono.LAT), dtype=torch.bfloat16)
    w_up_eff = mono.make_folded_up_weight(w_up, w_lnorm)
    assert w_up_eff.shape == w_up.shape and w_up_eff.is_contiguous()

    rstd = torch.rsqrt(lat.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    ref = ((lat.float() * rstd) * w_lnorm.float()).to(
        torch.bfloat16
    ).float() @ w_up.float().T
    got = (lat.float() @ w_up_eff.float().T) * rstd
    cos = torch.nn.functional.cosine_similarity(
        ref.flatten(), got.flatten(), dim=0
    ).item()
    assert cos >= 0.99999


def test_front_config_buckets():
    assert mono._front_config(1) == (16, 32, 256, 10, 4, 0)
    assert mono._front_config(16) == (16, 32, 256, 10, 4, 0)
    assert mono._front_config(32) == (32, 32, 256, 9, 8, 0)
    assert mono._front_config(64) == (64, 32, 128, 9, 8, 0)
    assert mono._front_config(128) == (128, 32, 128, 7, 8, 0)
