# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.models.kimi_k3.amd.ops import latent_moe_mono_gfx1250 as mono
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AMD latent MoE monokernel requires ROCm",
)


@pytest.mark.parametrize("max_m", [16, 32, 64, 128])
def test_lds_regions_are_disjoint_and_fit(max_m: int):
    for regions in mono.mono_lds_layout(max_m).values():
        total = regions["_total"][1]
        assert total <= mono.LDS_MAX
        spans = sorted(v for k, v in regions.items() if k != "_total")
        for (off, size), (nxt, _) in zip(spans, spans[1:]):
            assert off + size <= nxt
        assert spans[-1][0] + spans[-1][1] <= total


def test_front_reduction_fits_its_lds():
    # 8 waves x 16 rows x 36 fp32 slots.
    assert mono.mono_lds_layout(16)["front"]["red"][1] == 18432


def test_bucket_limits():
    assert [mono._bucket_m(m) for m in (1, 16, 17, 64, 65, 128)] == [
        16,
        16,
        32,
        64,
        128,
        128,
    ]
    with pytest.raises(ValueError):
        mono._bucket_m(129)
    with pytest.raises(ValueError):
        mono._bucket_m(0)
