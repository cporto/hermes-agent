"""api_server approvals go out as a card on the session channel, never through the send() stub.

APIServerAdapter.send() is a deliberate, always-failing stub: api_server sessions deliver
through their SSE run stream (``approval.request``) and through GET /api/sessions (the
``pending`` card row).  TurnRunner's approval renderer only knows two paths: a native card
(``send_exec_approval``) and a plain-text ``/approve`` prompt sent with ``adapter.send``.
Without a native card the prompt for a gateway-runner (queued-lane) turn on an api_server
session is sent into the stub and logged as undeliverable, and no approval.request event
reaches the session's live stream.

These tests pin the api_server adapter to the native-card path and require the card to be
published as an ``approval.request`` event on every live session-stream run for that session.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.run_turn_runner import TurnRunner

SID = "api_test_approval_session"
SESSION = f"agent:main:api_server:dm:{SID}"


class _Q:
    def __init__(self):
        self.items = []

    def enqueue(self, name, payload):
        self.items.append((name, payload))


def _adapter():
    return APIServerAdapter(PlatformConfig(enabled=True))


def _live_run(adapter, sid, run_id="run_test_approval"):
    q = _Q()
    adapter._run_statuses[run_id] = {"session_id": sid, "status": "running", "created_at": 1.0}
    adapter._run_session_event_queues[run_id] = q
    return q


def _render(adapter, command):
    loop = asyncio.new_event_loop()
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(
        _status_adapter=adapter, _status_chat_id=SID, session_key=SESSION,
        _status_thread_metadata=None, _run_still_current=lambda: True)
    turn._schedule = lambda coro, _m: SimpleNamespace(result=lambda timeout=None: loop.run_until_complete(coro))
    turn._close_native_stream_boundary = lambda *_a, **_k: True
    try:
        turn._render_approval_sync({"command": command, "description": "recursive delete", "request_id": "r1"})
    finally:
        loop.close()


def test_api_server_advertises_native_approval_cards():
    assert _adapter().supports_exec_approval_buttons() is True


def test_approval_card_pushes_approval_request_to_the_live_session_stream():
    adapter = _adapter()
    q = _live_run(adapter, SID)
    _render(adapter, "rm -rf /tmp/some-dir")
    events = [payload for name, payload in q.items if name == "approval.request"]
    assert events, f"no approval.request event pushed; got {[n for n, _ in q.items]}"
    ev = events[0]
    assert ev.get("request_id") == "r1"
    assert "rm -rf /tmp/some-dir" in (ev.get("command") or "")
    assert ev.get("choices")


def test_approval_card_without_a_live_run_does_not_use_the_send_stub(caplog):
    adapter = _adapter()

    async def forbidden_send(*_a, **_k):
        raise AssertionError("api_server approval must not go through adapter.send()")

    adapter.send = forbidden_send
    with caplog.at_level("WARNING"):
        _render(adapter, "rm -rf /tmp/some-dir")
    assert "Exec approval text prompt send (success=False" not in caplog.text
