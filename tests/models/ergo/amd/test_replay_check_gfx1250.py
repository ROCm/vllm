# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A server of Ergo does not start on gfx1250 where memory accesses are replayed."""

import importlib
import sys

import pytest

from vllm.model_executor.layers import rocm_replay_gfx1250 as check

MODEL = "vllm.models.ergo.amd.model"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(check, "_on_gfx1250", lambda: True)
    monkeypatch.setattr(check, "_driver", lambda: "1.2.3")
    check.replay_waits_needed.cache_clear()
    yield
    check.replay_waits_needed.cache_clear()


def test_replay_ends_the_start_and_says_what_to_do(monkeypatch):
    monkeypatch.setattr(check, "_replay_enabled", lambda: True)
    with pytest.raises(RuntimeError, match=r"1\.2\.3.*XNACK replay is on.*amdgpu\.noretry=1"):
        check.refuse_replay()


@pytest.mark.parametrize("answer", [False, None])
def test_starts_without_replay_or_without_an_answer(monkeypatch, answer):
    monkeypatch.setattr(check, "_replay_enabled", lambda: answer)
    check.refuse_replay()


def test_other_gpus_are_not_asked(monkeypatch):
    monkeypatch.setattr(check, "_on_gfx1250", lambda: False)
    monkeypatch.setattr(check, "_replay_enabled", lambda: pytest.fail("asked"))
    check.refuse_replay()


def test_the_model_cannot_be_imported_under_replay(monkeypatch):
    monkeypatch.delitem(sys.modules, MODEL, raising=False)
    monkeypatch.setattr(check, "_replay_enabled", lambda: True)
    with pytest.raises(RuntimeError, match="amdgpu.noretry=1"):
        importlib.import_module(MODEL)
    assert MODEL not in sys.modules
    monkeypatch.setattr(check, "_replay_enabled", lambda: False)
    assert importlib.import_module(MODEL).ErgoForCausalLM


def test_an_unreadable_version_file_is_no_error(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setattr(check, "_DRIVER_VERSION", str(tmp_path / "none"))
    assert check._driver() == "unknown"
    (tmp_path / "version").write_text("7.2.3\n")
    monkeypatch.setattr(check, "_DRIVER_VERSION", str(tmp_path / "version"))
    assert check._driver() == "7.2.3"
