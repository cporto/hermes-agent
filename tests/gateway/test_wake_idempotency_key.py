"""Tests for the Idempotency-Key carried by async-delegation wake self-posts."""
import asyncio

import pytest
from aiohttp import web

from gateway import wake as wake_mod


class _NonPushAdapter:
    supports_async_delivery = False

    def __init__(self, port: int):
        self._host = "127.0.0.1"
        self._port = port
        self._api_key = "k"
        self._model_name = "hermes"

    async def handle_message(self, event):  # pragma: no cover
        raise AssertionError("non-push adapter must not receive handle_message wakes")


async def _serve(handler):
    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, port


def test_idempotency_key_header_equals_given_key():
    seen = {}

    async def handler(request):
        seen["idempotency_key"] = request.headers.get("Idempotency-Key")
        await request.json()
        return web.json_response({"choices": [{"message": {"content": "ok"}}]})

    async def run():
        runner, port = await _serve(handler)
        try:
            await wake_mod.deliver_wake(
                _NonPushAdapter(port), text="wake text", session_id="sid-1",
                idempotency_key="wake:deleg_abc",
            )
        finally:
            await runner.cleanup()

    asyncio.run(run())
    assert seen["idempotency_key"] == "wake:deleg_abc"


def test_no_idempotency_key_header_when_no_key_passed():
    seen = {}

    async def handler(request):
        seen["idempotency_key"] = request.headers.get("Idempotency-Key")
        return web.json_response({"choices": []})

    async def run():
        runner, port = await _serve(handler)
        try:
            await wake_mod.deliver_wake(
                _NonPushAdapter(port), text="wake text", session_id="sid-2",
            )
        finally:
            await runner.cleanup()

    asyncio.run(run())
    assert seen["idempotency_key"] is None


def test_409_unknown_execution_returns_without_raising_single_request(monkeypatch):
    monkeypatch.setattr(wake_mod, "_RETRY_DELAYS_SECONDS", (0.01, 0.01, 0.01))
    hits = {"n": 0}

    async def handler(request):
        hits["n"] += 1
        return web.json_response(
            {"error": {"message": "unknown_execution", "code": "unknown_execution"}},
            status=409,
        )

    async def run():
        runner, port = await _serve(handler)
        try:
            await wake_mod.deliver_wake(
                _NonPushAdapter(port), text="wake text", session_id="sid-3",
                idempotency_key="wake:deleg_dup",
            )
        finally:
            await runner.cleanup()

    asyncio.run(run())
    assert hits["n"] == 1


def test_409_admission_conflict_raises_single_request(monkeypatch):
    monkeypatch.setattr(wake_mod, "_RETRY_DELAYS_SECONDS", (0.01, 0.01, 0.01))
    hits = {"n": 0}

    async def handler(request):
        hits["n"] += 1
        return web.json_response(
            {"error": {"message": "admission_conflict", "code": "admission_conflict"}},
            status=409,
        )

    async def run():
        runner, port = await _serve(handler)
        try:
            await wake_mod.deliver_wake(
                _NonPushAdapter(port), text="wake text", session_id="sid-4",
                idempotency_key="wake:deleg_conflict",
            )
        finally:
            await runner.cleanup()

    with pytest.raises(RuntimeError):
        asyncio.run(run())
    assert hits["n"] == 1
