# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Middleware for an idle server: prepares a short request and calls the workers at intervals for
a while after the last request. Off by default."""

import asyncio
import json
import os
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

PERIOD = float(os.environ.get("VLLM_MUSE_REST_WARM_PERIOD", "0.5"))
DURATION = float(os.environ.get("VLLM_MUSE_REST_WARM_DURATION", "20"))
_CHAT = [{"role": "user", "content": "river stone market window " * 100}]


class RestWarm:
    """ASGI middleware: knows when the server rests."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.running = 0
        self.requests = 0
        self.rests: set[asyncio.Task] = set()
        self.failed = False

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not scope["path"].startswith("/v1/")
        ):
            return await self.app(scope, receive, send)
        state = scope["app"].state
        self.running += 1
        self.requests += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.running -= 1
            if not self.running and not self.failed and PERIOD > 0:
                task = asyncio.create_task(self._rest(state, self.requests))
                self.rests.add(task)
                task.add_done_callback(self.rests.discard)

    async def _rest(self, state: Any, requests: int) -> None:
        end = time.monotonic() + DURATION
        try:
            while (due := time.monotonic() + PERIOD) <= end:
                while time.monotonic() < due:
                    await asyncio.sleep(0)
                    if self.requests != requests:
                        return
                await self._pack(state)
                if self.requests != requests:
                    return
                await state.engine_client.collective_rpc("check_health")
        except Exception:
            self.failed = True
            logger.warning("Muse: warming the idle server failed and is now off.", exc_info=True)

    @staticmethod
    async def _pack(state: Any) -> None:
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionRequest,
        )

        chat, client = state.openai_serving_chat, state.engine_client
        body = {"messages": _CHAT, "max_tokens": 1, "stream": True}
        request = ChatCompletionRequest.model_validate_json(json.dumps(body))
        _, inputs = await chat.render_chat_request(request)
        packed = client.input_processor.process_inputs(
            "rest",
            inputs[0],
            request.to_sampling_params(1, chat.default_sampling_params),
            supported_tasks=await client.get_supported_tasks(),
        )
        client.engine_core.encoder.encode(packed)
