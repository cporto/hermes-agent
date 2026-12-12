"""A requested message_budget the engine cannot accept must be surfaced, not silent.

Gateway session hygiene requests ``message_budget`` on every over-count turn. When the active
context engine's ``compress()`` signature does not accept it, ``_supported_compression_kwargs``
silently drops the kwarg — the engine never enforces the bound, and hygiene repeats the same
doomed attempt every turn (the live api_1796932936 session, 2026-12-11). This pins the fix:
``_resolve_compress_call`` warns ONCE per engine (mirroring the existing ``memory_context``
unsupported-kwarg precedent) so the operator can see why the bound is unenforceable.

Invariants covered here:

* a signature WITHOUT ``message_budget``: kwarg dropped (existing behavior) AND one warning
  naming the engine and ``message_budget`` is logged;
* the warning is deduped per engine: a second call on the same agent logs nothing;
* a different engine name warns again (per-engine, not per-agent-once);
* a signature WITH ``message_budget``: kwarg forwarded, no warning (contract pin).
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent.conversation_compression import _resolve_compress_call


def _legacy_engine(messages, current_tokens=None, focus_topic=None, force=False,
                   memory_context="", bypass_cooldown=False):
    return list(messages)


def _budgeted_engine(messages, current_tokens=None, focus_topic=None, force=False,
                     memory_context="", bypass_cooldown=False, message_budget=None):
    return list(messages)


def _agent(engine_fn, name="mermaid_offload"):
    return SimpleNamespace(
        context_compressor=SimpleNamespace(compress=engine_fn, name=name),
    )


def test_unsupported_budget_warns_once_per_engine(caplog):
    agent = _agent(_legacy_engine)

    with caplog.at_level(logging.WARNING, logger="agent.conversation_compression"):
        _fn, kwargs = _resolve_compress_call(
            agent, approx_tokens=1, focus_topic=None, force=False, memory_context="",
            bypass_cooldown=False, message_budget=400,
        )
    # existing behavior: the kwarg is dropped
    assert "message_budget" not in kwargs
    # the fix: one warning naming the engine and the dropped bound
    budget_warnings = [r for r in caplog.records if "message_budget" in r.getMessage()]
    assert len(budget_warnings) == 1, [r.getMessage() for r in budget_warnings]
    assert "mermaid_offload" in budget_warnings[0].getMessage()
    assert "400" in budget_warnings[0].getMessage()

    # second call on the same agent: deduped, no new warning
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="agent.conversation_compression"):
        _fn, kwargs = _resolve_compress_call(
            agent, approx_tokens=1, focus_topic=None, force=False, memory_context="",
            bypass_cooldown=False, message_budget=400,
        )
    assert "message_budget" not in kwargs
    assert not [r for r in caplog.records if "message_budget" in r.getMessage()]


def test_unsupported_budget_warns_again_for_a_different_engine(caplog):
    agent = _agent(_legacy_engine, name="engine_a")
    with caplog.at_level(logging.WARNING, logger="agent.conversation_compression"):
        _resolve_compress_call(
            agent, approx_tokens=1, focus_topic=None, force=False, memory_context="",
            bypass_cooldown=False, message_budget=400,
        )
    caplog.clear()

    agent2 = _agent(_legacy_engine, name="engine_b")
    with caplog.at_level(logging.WARNING, logger="agent.conversation_compression"):
        _resolve_compress_call(
            agent2, approx_tokens=1, focus_topic=None, force=False, memory_context="",
            bypass_cooldown=False, message_budget=400,
        )
    budget_warnings = [r for r in caplog.records if "message_budget" in r.getMessage()]
    assert len(budget_warnings) == 1
    assert "engine_b" in budget_warnings[0].getMessage()


def test_supported_budget_never_warns(caplog):
    agent = _agent(_budgeted_engine)
    with caplog.at_level(logging.WARNING, logger="agent.conversation_compression"):
        _fn, kwargs = _resolve_compress_call(
            agent, approx_tokens=1, focus_topic=None, force=False, memory_context="",
            bypass_cooldown=False, message_budget=400,
        )
    assert kwargs.get("message_budget") == 400
    assert not [r for r in caplog.records if "message_budget" in r.getMessage()]


def test_no_warning_when_budget_not_requested(caplog):
    agent = _agent(_legacy_engine)
    with caplog.at_level(logging.WARNING, logger="agent.conversation_compression"):
        _fn, kwargs = _resolve_compress_call(
            agent, approx_tokens=1, focus_topic=None, force=False, memory_context="",
            bypass_cooldown=False, message_budget=None,
        )
    assert "message_budget" not in kwargs
    assert not [r for r in caplog.records if "message_budget" in r.getMessage()]
