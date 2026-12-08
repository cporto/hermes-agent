"""Reasoning on the API-server session-chat stream.

The defect these guard: the session-chat handler called ``_run_agent`` with no
``reasoning_callback`` at all, so ``_fire_reasoning_delta`` had nowhere to send
provider reasoning and no thinking frame ever reached clients — while
``reasoning_tokens`` showed the model really was reasoning.

Wire shape is the pre-existing one: ``tool.progress`` with
``tool_name == "_thinking"`` (the branch the ``reasoning.available`` path already
enqueues), which shipped clients already decode as thinking.

Gating: ``display.show_reasoning`` is the sole authority (regression #121524
keeps it independent of ``display.tool_progress``).
"""

from unittest.mock import AsyncMock, patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gateway.platforms import api_server as api_mod
from tests.gateway.test_api_server import _create_app
from tests.gateway.test_api_server import adapter as _upstream_adapter_fixture

# The upstream module's ``adapter`` fixture, re-exported under its own name so the
# parameter name below resolves (a direct ``import adapter`` reads as F811 shadowing).
adapter = _upstream_adapter_fixture


def _fire_side_effect(text: str):
    async def _side(*args, **kwargs):
        cb = kwargs.get("reasoning_callback")
        if cb is not None:
            for chunk in (text[: len(text) // 2], text[len(text) // 2 :]):
                cb(chunk)
        return (
            {"final_response": "ok", "messages": [], "api_calls": 1},
            {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        )

    return _side


def _thinking_frames(body: str):
    """Every tool.progress data line carrying tool_name "_thinking"."""
    frames = []
    for line in body.splitlines():
        if not line.startswith("event: "):
            continue
        frames.append(line[len("event: ") :].strip())
    return frames


@pytest.mark.asyncio
async def test_reasoning_streamed_when_show_reasoning_on(adapter):
    app = _create_app(adapter)
    text = "considering the bat and the ball " * 6  # > 256 chars -> deterministic flush
    async with TestClient(TestServer(app)) as cli:
        with (
            patch.object(adapter, "_get_existing_session_or_404", return_value=({"id": "s1"}, None)),
            patch.object(adapter, "_conversation_history_for_session", return_value=[]),
            patch.object(api_mod, "resolve_display_setting", return_value=True),
            patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.side_effect = _fire_side_effect(text)
            resp = await cli.post("/api/sessions/s1/chat/stream", json={"message": "hi"})
            assert resp.status == 200
            body = await resp.text()

    kwargs = mock_run.call_args.kwargs
    assert "reasoning_callback" in kwargs, "show_reasoning on must pass the callback"
    assert '"_thinking"' in body, "no _thinking frame on the wire"
    # concatenated deltas survive coalescing
    import json as _json

    seen = []
    for line in body.splitlines():
        if line.startswith("data: ") and '"_thinking"' in line:
            payload = _json.loads(line[len("data: ") :])
            seen.append(payload.get("delta") or "")
    assert "".join(seen) == text
    # ordering: reasoning before the terminal frames
    assert body.index('"_thinking"') < body.index("event: assistant.completed")
    assert body.index('"_thinking"') < body.index("event: done")


@pytest.mark.asyncio
async def test_no_reasoning_when_show_reasoning_off(adapter):
    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        with (
            patch.object(adapter, "_get_existing_session_or_404", return_value=({"id": "s1"}, None)),
            patch.object(adapter, "_conversation_history_for_session", return_value=[]),
            patch.object(api_mod, "resolve_display_setting", return_value=False),
            patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.side_effect = (lambda *a, **k: (
                {"final_response": "ok", "messages": [], "api_calls": 1},
                {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            ))
            resp = await cli.post("/api/sessions/s1/chat/stream", json={"message": "hi"})
            assert resp.status == 200
            body = await resp.text()

    kwargs = mock_run.call_args.kwargs
    assert "reasoning_callback" not in kwargs
    assert '"_thinking"' not in body


@pytest.mark.asyncio
async def test_reasoning_gate_ignores_tool_progress_setting(adapter):
    """#121524: reasoning must not be tied to display.tool_progress."""
    app = _create_app(adapter)
    text = "reasoning that must still be emitted " * 10
    calls = {"n": 0}

    def _resolver(user_config, platform_key, setting, fallback=None):
        calls["n"] += 1
        if setting == "show_reasoning":
            return True
        if setting == "tool_progress":
            return "none"
        return fallback

    async with TestClient(TestServer(app)) as cli:
        with (
            patch.object(adapter, "_get_existing_session_or_404", return_value=({"id": "s1"}, None)),
            patch.object(adapter, "_conversation_history_for_session", return_value=[]),
            patch.object(api_mod, "resolve_display_setting", side_effect=_resolver),
            patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run,
        ):
            mock_run.side_effect = _fire_side_effect(text)
            resp = await cli.post("/api/sessions/s1/chat/stream", json={"message": "hi"})
            assert resp.status == 200
            body = await resp.text()

    assert "reasoning_callback" in mock_run.call_args.kwargs
    assert '"_thinking"' in body
