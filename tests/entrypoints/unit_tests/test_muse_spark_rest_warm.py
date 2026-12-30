# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When Muse Spark's `RestWarm` rehearses: in a rest, never beside a request."""

import asyncio
from types import SimpleNamespace

import pytest

from vllm.models.muse_spark.amd import rest_warm


class Server:

    def __init__(self) -> None:
        self.calls = 0
        self.error: Exception | None = None
        self.state = SimpleNamespace(engine_client=self)

    async def __call__(self, scope, receive, send) -> None:
        await asyncio.sleep(scope["seconds"])

    async def collective_rpc(self, method: str) -> None:
        if self.error is not None:
            raise self.error
        self.calls += 1


@pytest.fixture
def server(monkeypatch):
    async def pack(state):
        pass

    monkeypatch.setattr(rest_warm, "PERIOD", 0.05)
    monkeypatch.setattr(rest_warm, "DURATION", 0.4)
    monkeypatch.setattr(rest_warm.RestWarm, "_pack", staticmethod(pack))
    return Server()


async def request(warm: rest_warm.RestWarm, seconds: float = 0) -> None:
    scope = {"type": "http", "method": "POST", "path": "/v1/completions"}
    await warm({**scope, "app": warm.app, "seconds": seconds}, None, None)


def test_rehearses_only_in_a_rest(server):
    async def run() -> None:
        warm = rest_warm.RestWarm(server)
        await asyncio.gather(request(warm, 0.2), request(warm))
        assert not server.calls
        await asyncio.sleep(0.07)
        assert server.calls == 1
        await request(warm, 0.2)
        assert server.calls == 1
        await asyncio.sleep(0.6)
        assert 5 <= server.calls - 1 <= 8 and not warm.rests

    asyncio.run(run())


def test_a_failed_rehearsal_is_the_last(server):
    async def run() -> None:
        warm = rest_warm.RestWarm(server)
        server.error = RuntimeError("no such method")
        await request(warm)
        await asyncio.sleep(0.1)
        server.error = None
        await request(warm)
        await asyncio.sleep(0.2)
        assert not server.calls

    asyncio.run(run())
