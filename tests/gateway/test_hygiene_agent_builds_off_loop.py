"""The hygiene and manual-compression agents must be constructed OFF the gateway event loop.

Both builders used to construct ``AIAgent`` directly inside their async functions. Tool loading
inside the constructor resolves the model's context length synchronously (tools/deferral), and the
sync resolver refuses on-loop calls (``_raise_if_called_on_event_loop``) because later steps can
block on HTTPS metadata fetches. The refusal surfaced as "Session hygiene auto-compress failed:
get_model_context_length blocks and must not run on the event loop" and every compaction degraded
to the 400-message hard bound (live 2026-12-10 19:36/19:39).

The regression guard: a stand-in constructor that SUCCEEDS only when built off the loop and
raises when built on it. A re-on-loop regression fails loudly instead of degrading silently.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

import run_agent
from gateway.run import GatewayRunner


def _loop_refusing_subclass(real):
    class LoopRefusingAgent(real):
        def __new__(cls, *args, **kwargs):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                raise AssertionError(
                    "AIAgent was constructed on the event loop: the builder regressed to the "
                    "pre-42027bdb24 shape and the on-loop context resolver will refuse it.")
            return super().__new__(cls)
    return LoopRefusingAgent


@pytest.fixture()
def off_loop_agent(monkeypatch):
    monkeypatch.setattr(run_agent, "AIAgent", _loop_refusing_subclass(run_agent.AIAgent))


def _build_patches():
    return (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    )


def _runner():
    runner = object.__new__(GatewayRunner)
    runner._session_db = SimpleNamespace(get_session=AsyncMock(return_value=None))
    return runner


def test_hygiene_agent_is_built_off_loop(off_loop_agent):
    runner = _runner()
    runtime = dict(api_key="fixture-key", provider="openrouter", base_url="https://openrouter.ai/api/v1")
    p1, p2, p3 = _build_patches()
    with p1, p2, p3:
        agent, _ = asyncio.run(runner._hmwa_hygiene_build_agent(
            "fixture-model", runtime, SimpleNamespace(session_id="hygiene-off-loop")))
    try:
        assert agent.session_id == "hygiene-off-loop"
    finally:
        agent.close()


def test_manual_compression_agent_is_built_off_loop(off_loop_agent):
    runner = _runner()
    runtime = dict(api_key="fixture-key", provider="openrouter", base_url="https://openrouter.ai/api/v1")
    p1, p2, p3 = _build_patches()
    with p1, p2, p3:
        agent = asyncio.run(runner._build_manual_compression_agent(
            "manual-off-loop", "fixture-model", runtime))
    try:
        assert agent.session_id == "manual-off-loop"
    finally:
        agent.close()
