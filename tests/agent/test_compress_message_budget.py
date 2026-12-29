"""Gateway session hygiene's message budget must actually compact.

When a transcript exceeds the hygiene message bound (``hygiene_hard_message_limit``), the gateway now
plumbs ``message_budget`` down to ``ContextCompressor.compress``; the compressor extends its summarized
window until the ASSEMBLED transcript fits. Before the fix the kwarg was silently dropped at the
``_supported_compression_kwargs`` candidates filter and the token-driven tail cut kept the
``protect_last_n`` floor, so the bounded payload just dropped its oldest messages instead of compacting.

Invariants covered here:

* kwarg reach: the facade forwards it and the candidates filter passes it through to the engine —
  but ONLY when set (the manual /compress route and legacy plugin engines never see ``None``);
* a transcript over budget shrinks to within it, with a summary row, when the token cut alone would
  keep too many tail rows;
* an unsatisfiable budget (smaller than head + anchored tail) returns the transcript unchanged;
* the last user/assistant anchors stay in the tail and no tool group is split;
* ``message_budget=None`` behaves exactly as before (byte-identical to an untriggered huge budget).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.turn.runtime_bridge import CompressionFacadeMixin
from agent.conversation_compression import CompressionCommitFence, _resolve_compress_call
from agent.context_compressor import ContextCompressor


@pytest.fixture()
def home(tmp_path, monkeypatch):
    # Compaction archives summarized tool results under the Hermes home; keep it in the test's tmp.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    return tmp_path


def _compressor():
    return ContextCompressor(
        model="test/model", quiet_mode=True, protect_first_n=2, protect_last_n=8,
        config_context_length=200_000, provider="test",
    )


def _tool_transcript(rounds: int = 18) -> list:
    msgs = [{"role": "system", "content": "system prompt"},
            {"role": "user", "content": "kickoff request"}]
    for i in range(rounds):
        cid = f"call_{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "f", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"result {i} " + "r" * 40})
        msgs.append({"role": "assistant", "content": f"turn {i} answer " + "a" * 40})
        msgs.append({"role": "user", "content": f"ask {i} " + "u" * 40})
    msgs.append({"role": "assistant", "content": "last visible reply"})
    msgs.append({"role": "user", "content": "final ask"})
    return msgs


def _plain_transcript(rounds: int = 20) -> list:
    msgs = [{"role": "system", "content": "system prompt"}]
    for i in range(rounds):
        msgs.append({"role": "user", "content": f"ask {i} " + "u" * 60})
        msgs.append({"role": "assistant", "content": f"reply {i} " + "a" * 60})
    msgs.append({"role": "user", "content": "final ask"})
    return msgs


def _facade_dummy() -> SimpleNamespace:
    """Minimal agent double for the facade prelude (no conversation root to publish)."""
    return SimpleNamespace(_conversation_root_id=lambda: None)


def _summary_response():
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Goal\nbudget summary body\n## Progress\ndid the work."
    return response


def _run(compressor, messages, **kwargs):
    with patch("agent.context_compressor.call_llm", return_value=_summary_response()):
        return compressor.compress(messages, current_tokens=999_999, force=True, **kwargs)


def _pairing_violations(original: list, result: list) -> list:
    """Tool groups in the kept transcript must be whole: no result without its parent, no parent
    without its results (the split ``_align_boundary_backward`` exists to prevent)."""
    parents = {}
    for msg in original:
        for tc in msg.get("tool_calls") or []:
            parents[tc["id"]] = msg
    problems = []
    for msg in result:
        for tc in msg.get("tool_calls") or []:
            if not any(m.get("tool_call_id") == tc["id"] for m in result):
                problems.append(f"assistant(tool_calls) kept, result {tc['id']} summarised")
        if msg.get("role") == "tool":
            if parents.get(msg.get("tool_call_id")) not in result:
                problems.append(f"tool result {msg.get('tool_call_id')} kept, parent summarised")
    return problems


# (a) end-to-end kwarg reach: the facade forwards the budget; the candidates filter passes it to the
# engine only when set (RED on baseline: the facade call raises TypeError before the fix).
def test_facade_forwards_message_budget(monkeypatch):
    import agent.conversation_compression as conv

    recorded = {}

    def _fake_compress_context(agent, messages, system_message, **kwargs):
        recorded["kwargs"] = kwargs
        return [list(messages), system_message]

    monkeypatch.setattr(conv, "compress_context", _fake_compress_context)
    msgs = [{"role": "user", "content": "hi"}]

    result = CompressionFacadeMixin._compress_context(
        _facade_dummy(), msgs, "sys", commit_fence=CompressionCommitFence(), message_budget=10,
    )
    assert result[0] == msgs
    assert recorded["kwargs"]["message_budget"] == 10

    recorded.clear()
    CompressionFacadeMixin._compress_context(
        _facade_dummy(), msgs, "sys", commit_fence=CompressionCommitFence(),
    )
    assert recorded["kwargs"]["message_budget"] is None


def test_candidates_filter_passes_budget_only_when_set():
    def _budgeted_engine(messages, current_tokens=None, focus_topic=None, force=False,
                         memory_context="", bypass_cooldown=False, message_budget=None):
        return list(messages)

    def _legacy_engine(messages, current_tokens=None, focus_topic=None, force=False,
                       memory_context="", bypass_cooldown=False):
        return list(messages)

    budgeted = SimpleNamespace(context_compressor=SimpleNamespace(compress=_budgeted_engine))
    legacy = SimpleNamespace(context_compressor=SimpleNamespace(compress=_legacy_engine))

    _fn, kwargs = _resolve_compress_call(
        budgeted, approx_tokens=1, focus_topic=None, force=False, memory_context="",
        bypass_cooldown=False, message_budget=7,
    )
    assert kwargs.get("message_budget") == 7

    _fn, kwargs = _resolve_compress_call(
        budgeted, approx_tokens=1, focus_topic=None, force=False, memory_context="",
        bypass_cooldown=False, message_budget=None,
    )
    assert "message_budget" not in kwargs

    _fn, kwargs = _resolve_compress_call(
        legacy, approx_tokens=1, focus_topic=None, force=False, memory_context="",
        bypass_cooldown=False, message_budget=7,
    )
    assert "message_budget" not in kwargs


# (b) + (f): the token cut alone (huge tail budget -> protect_last_n floor) would keep the tail over
# budget; with the budget the window extends until the assembled transcript fits — and it really
# shrinks (never rejected as no_progress).
def test_budget_lands_and_shrinks(home):
    compressor = _compressor()
    compressor.tail_token_budget = 10**9  # token pressure off: only the budget can shrink the tail
    messages = _tool_transcript()
    assert len(messages) > 10

    result = _run(compressor, messages, message_budget=10)

    assert len(result) <= 10
    assert len(result) < len(messages)
    assert result != messages  # _candidate_rejected's == comparison must not fire
    assert any("budget summary body" in str(m.get("content")) for m in result)
    assert compressor._last_compression_made_progress is True


# (c) unsatisfiable budget: smaller than head + anchored tail -> unchanged transcript, no exception.
def test_unsatisfiable_budget_returns_transcript_unchanged(home):
    compressor = _compressor()
    compressor.tail_token_budget = 10**9
    messages = _tool_transcript()

    result = _run(compressor, messages, message_budget=4)

    assert result == messages
    assert len(result) == len(messages)


# (d) anchors are hard: last user turn and last assistant reply survive in the tail; tool groups stay
# whole (a budget that lands right at the anchor cap too).
def test_anchors_and_tool_groups_survive(home):
    for budget in (10, 8):
        compressor = _compressor()
        compressor.tail_token_budget = 10**9
        messages = _tool_transcript()

        result = _run(compressor, messages, message_budget=budget)

        assert len(result) <= budget
        # The reply may ride the merged summary carrier; the active ask must be its own tail row.
        assert any("last visible reply" in str(m.get("content")) for m in result)
        assert any(m.get("content") == "final ask" for m in result)
        assert _pairing_violations(messages, result) == []


# (e) message_budget=None regression: identical result to an untriggered (huge) budget, and the
# un-budgeted run keeps more tail rows than the budgeted one.
def test_message_budget_none_matches_baseline(home):
    messages = _plain_transcript()

    none_compressor = _compressor()
    none_compressor.tail_token_budget = 10**9
    result_none = _run(none_compressor, messages)

    huge_compressor = _compressor()
    huge_compressor.tail_token_budget = 10**9
    result_huge = _run(huge_compressor, messages, message_budget=10**6)

    budget_compressor = _compressor()
    budget_compressor.tail_token_budget = 10**9
    result_budget = _run(budget_compressor, messages, message_budget=10)

    assert result_none == result_huge
    assert len(result_none) < len(messages)
    assert len(result_none) > len(result_budget)
    assert len(result_budget) <= 10
