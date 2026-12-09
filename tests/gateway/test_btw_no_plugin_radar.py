"""/btw must not route through the retired btw-studio plugin radar.

The btw-studio plugin was retired 2026-12-04; its local special-case for
``/btw radar`` / ``status`` / ``telemetry`` (a $0 read-only radar via
``get_plugin_commands().get("radar")``) was removed. Those words are now
plain side-question text: every ``/btw <anything>`` goes to the native
side-question path uniformly.

Offline: no model call — ``answer_side_question`` is monkeypatched at the
``agent.side_question`` seam and the plugin command lookup is poisoned so
any lookup fails the test.
"""

import asyncio

from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.gateway.test_background_command import _make_event, _make_runner


@pytest.mark.asyncio
async def test_btw_radar_goes_to_side_question_without_plugin_lookup(monkeypatch):
    runner = _make_runner()

    # Poison the seam the removed branch used to import from: any plugin
    # command lookup during /btw dispatch must fail the test.
    def _no_plugin_lookup(*_args, **_kwargs):
        raise AssertionError("get_plugin_commands() must not be called from /btw")

    import hermes_cli.plugins as plugins_module
    monkeypatch.setattr(plugins_module, "get_plugin_commands", _no_plugin_lookup)

    seen = {}

    def _fake_answer_side_question(question, *_args, **_kwargs):
        seen["question"] = question
        return "radar answer"

    import agent.side_question as side_question_module
    monkeypatch.setattr(
        side_question_module, "answer_side_question", _fake_answer_side_question)

    store = AsyncMock()
    store.get_or_create_session.return_value = MagicMock(session_id="s1")
    store.load_transcript.return_value = [
        {"role": "user", "content": "hello"},
    ]
    runner._async_session_store = store

    # Provide the runtime bits the handler needs without touching any model.
    runner._resolve_session_agent_runtime = lambda source=None: (None, {"api_key": "k"})
    runner._cached_agent_for = lambda key: None
    runner._reply_metadata = lambda event: None
    runner._delivery_adapter_for = lambda source: None

    result = await runner._handle_btw_command(_make_event(text="/btw radar what do you see"))
    assert result  # started message, not a usage/error string

    # The side-question coroutine runs as a background task; drain it.
    tasks = list(runner._background_tasks)
    assert tasks, "side question task was never scheduled"
    await asyncio.gather(*tasks)

    assert seen["question"] == "radar what do you see"
