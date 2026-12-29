"""The SPEC for Tier-2 repo fixes (red-first): at= on aux capture sites + spend escalation.

Root causes (astra review F4/F7, verified in source):
  F4: aux_accounting.py:144, moa_loop.py:432, empty_response_guard.py:147 (local
      import) and insights.py:42 call estimate_usage_cost WITHOUT the ``at``
      kwarg. During peak windows (UTC weekdays 01-04, 06-10) an OpenCode-Go
      model used on an auxiliary fork is booked at LIST rate - up to 2x
      undercount. The shipped turn_usage/codex_runtime/warmer sites all pass
      ``at``; these four must too, using arrival time (datetime.now(UTC) at the
      call, the same approximation codex_runtime accepted).
  F7: the spend meter re-arms every $6 forever (compaction does not rotate the
      session), and nothing escalates. Second-and-later meter fires (meter_next
      > initial limit when it fires) must emit ONE agent warning recommending
      /new rotation, latched like the $3 warn (tripwire flag on the agent).

Run: cd ~/.hermes/hermes-agent && venv/bin/python -m pytest tests/agent/test_tier2_cost.py -q
"""
from __future__ import annotations

import importlib
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch as mock_patch

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))


# --- F4: the four sites forward at= -------------------------------------------------

def _fake_cost(amount=0.01):
    return SimpleNamespace(amount_usd=amount, status="estimated", source="test")


def test_aux_accounting_passes_at():
    import agent.aux_accounting as aa

    captured = {}

    def fake(model, usage, **kw):
        captured.update(kw)
        return _fake_cost()

    resp = SimpleNamespace(model="gpt-x", usage=None)
    usage = SimpleNamespace(
        input_tokens=10, output_tokens=5, reasoning_tokens=None,
        cache_read_tokens=0, cache_write_tokens=0, total_tokens=15)
    with mock_patch.object(aa, "estimate_usage_cost", fake):
        try:
            aa._estimate_response_cost(
                resp, usage, provider="opencode-go", base_url="https://x", serving=None)
        except Exception:
            pass  # doubles may lack fields; the assert below is the contract
    assert "at" in captured, "aux_accounting must forward at="


def test_moa_loop_passes_at():
    import agent.usage_pricing as up

    captured = {}

    def fake(model, usage, **kw):
        captured.update(kw)
        return _fake_cost()

    with mock_patch.object(up, "estimate_usage_cost", fake):
        from agent.moa_loop import _estimate_slot_cost
        try:
            _estimate_slot_cost({}, SimpleNamespace(
                input_tokens=1, output_tokens=1, cache_read_tokens=0,
                cache_write_tokens=0, total_tokens=2))
        except Exception:
            pass
    assert "at" in captured, "moa_loop slot pricing must forward at="


def test_empty_response_guard_passes_at():
    import agent.usage_pricing as up

    captured = {}

    def fake(model, usage, **kw):
        captured.update(kw)
        return _fake_cost()

    with mock_patch.object(up, "estimate_usage_cost", fake):
        from agent.empty_response_guard import _estimate_canonical_cost
        try:
            _estimate_canonical_cost(
                SimpleNamespace(model="m", provider="opencode-go",
                                base_url="https://x", api_key="k"),
                SimpleNamespace(input_tokens=1, output_tokens=1,
                                cache_read_tokens=0, cache_write_tokens=0,
                                total_tokens=2))
        except Exception:
            pass
    assert "at" in captured, "empty_response_guard must forward at="


def test_insights_passes_at():
    import agent.insights as ins

    captured = {}

    def fake(model, usage, **kw):
        captured.update(kw)
        return _fake_cost()

    with mock_patch.object(ins, "estimate_usage_cost", fake):
        try:
            ins.estimate_session_cost("m", 10, 5, 0, 0,
                                      provider="opencode-go", base_url="https://x")
        except Exception:
            pass
    assert "at" in captured, "insights must forward at="


def test_at_is_tz_aware_when_forwarded():
    # The forwarded value must be a real datetime (UTC), not None/0.
    import agent.aux_accounting as aa

    seen = {}

    def fake(model, usage, **kw):
        seen.update(kw)
        return _fake_cost()

    with mock_patch.object(aa, "estimate_usage_cost", fake):
        try:
            aa._estimate_response_cost(
                SimpleNamespace(model="g", usage=None),
                SimpleNamespace(input_tokens=1, output_tokens=1, reasoning_tokens=None,
                                cache_read_tokens=0, cache_write_tokens=0, total_tokens=2),
                provider="p", base_url="https://x", serving=None)
        except Exception:
            pass
    val = seen.get("at")
    assert isinstance(val, datetime) and val.tzinfo is not None


# --- F7-lite: escalation warning on second meter fire --------------------------------

class _WarnAgent:
    def __init__(self, msg_limit=0, spend_limit=6.0):
        self._tripwire_message_limit = msg_limit
        self._tripwire_spend_limit = spend_limit
        self._tripwire_spend_meter_next = None  # lazy
        self.session_id = "s1"
        self.session_estimated_cost_usd = 0.0
        self.warnings = []

    def _emit_warning(self, message):
        self.warnings.append(message)


def _engine(threshold=10_000, blocked=False):
    eng = SimpleNamespace(
        threshold_tokens=threshold, last_prompt_tokens=0,
        protect_first_n=3, protect_last_n=20, _blocked=blocked)
    eng.should_compress = lambda pt=None: (
        False if eng._blocked else (pt if pt is not None else eng.last_prompt_tokens) >= threshold)
    eng._automatic_compression_blocked = lambda **k: eng._blocked
    return eng


def test_second_meter_fire_warns_rotation():
    tcc = importlib.import_module("agent.compaction.turn.preflight_flow")
    eng = _engine()
    agent = _WarnAgent()
    # First fire at $6: no escalation warning.
    assert tcc._should_compress_with_tripwires(eng, 5_000, 10, 6.0, agent=agent) is True
    assert agent.warnings == []
    # Second fire at $12: escalation warning, once.
    assert tcc._should_compress_with_tripwires(eng, 5_000, 10, 12.0, agent=agent) is True
    assert len(agent.warnings) == 1
    assert "/new" in agent.warnings[0]
    # Third fire at $18: still latched (one escalation per session).
    assert tcc._should_compress_with_tripwires(eng, 5_000, 10, 18.0, agent=agent) is True
    assert len(agent.warnings) == 1


def test_first_meter_fire_does_not_warn():
    tcc = importlib.import_module("agent.compaction.turn.preflight_flow")
    eng = _engine()
    agent = _WarnAgent()
    assert tcc._should_compress_with_tripwires(eng, 5_000, 10, 6.0, agent=agent) is True
    assert agent.warnings == []


def test_escalation_skipped_when_no_agent():
    tcc = importlib.import_module("agent.compaction.turn.preflight_flow")
    eng = _engine()
    # No agent kwarg at all: token-only path, must not raise.
    assert tcc._should_compress_with_tripwires(eng, 5_000) is False
