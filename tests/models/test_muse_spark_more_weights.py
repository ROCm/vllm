# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm.models.muse_spark.amd import more_weights

PART, ALL = "VLLM_MUSE_EXPERT_COPIES", "VLLM_MUSE_MORE_WEIGHTS"


@pytest.mark.parametrize(
    "requests, env, value",
    [
        (32, {}, "32"),
        (33, {}, "0"),
        (None, {}, "0"),
        (64, {ALL: "1"}, "32"),
        (8, {ALL: "0"}, "0"),
        (64, {ALL: "0", PART: "16"}, "16"),
        (8, {ALL: "1", PART: "0"}, "0"),
    ],
)
def test_who_decides(requests, env, value, monkeypatch):
    for name in (PART, ALL):
        monkeypatch.delenv(name, raising=False)
    for name, x in env.items():
        monkeypatch.setenv(name, x)
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=requests))
    monkeypatch.setattr(more_weights, "get_current_vllm_config_or_none", lambda: requests and config)
    assert more_weights.setting(PART, "32") == value
