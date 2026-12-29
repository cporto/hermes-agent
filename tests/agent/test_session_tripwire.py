"""The SPEC for the E1 per-session tripwire (red-first).

E1 (cost-routing phase 2): the two worst 30d sessions were $9.03 + $6.91 with
2,900+ messages each; the compressor's token threshold (50% of a 1M-token
DeepSeek window = 500k tokens) never fired while dollars burned. This spec
pins the new trigger dimensions on ContextCompressor.should_compress_info and
the one-time spend warn at the turn preflight:

  - should_compress_info(message_count=N, session_spend_usd=S): token trigger
    unchanged when both kwargs are None/absent (byte-identical legacy contract).
  - message trigger: message_count >= message_tripwire_limit (config, default
    800; 0 disables) fires even when tokens are under threshold.
  - spend trigger: session_spend_usd >= spend_tripwire_limit (config, default
    6.0; 0 disables) fires even when tokens are under threshold, and re-arms
    only after another spend_tripwire_limit dollars accrue (a meter, not a
    once-ever latch: an in-place compaction does not zero session spend).
  - All triggers still respect _automatic_compression_blocked() (cooldown,
    structural backoff, breaker) exactly as the token trigger does.
  - Spend warn: maybe_warn_session_spend(agent) emits ONE warning per session
    at compression.tripwire_warn_cost_usd (default 3.0), latching on the agent;
    session reset (new agent) re-arms it naturally.

Run: cd ~/.hermes/hermes-agent && venv/bin/python -m pytest tests/agent/test_session_tripwire.py -q
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

cc = importlib.import_module("agent.context_compressor")
tcc = importlib.import_module("agent.compaction.turn.preflight_flow")
from agent.context_compressor_refill import RefillWatch


class _StubCompressor:
    """Minimal double: the two new knobs + the guard the triggers must respect."""

    def __init__(self, *, threshold_tokens=10_000, message_tripwire_limit=800,
                 spend_tripwire_limit=6.0, blocked=False):
        self.threshold_tokens = threshold_tokens
        self.message_tripwire_limit = message_tripwire_limit
        self.spend_tripwire_limit = spend_tripwire_limit
        self.last_prompt_tokens = 0
        self._blocked = blocked
        self._refill_watch = RefillWatch()

    def _automatic_compression_blocked(self, *, ignore_cooldown=False):
        return self._blocked

    def _compression_block_reason(self, *, ignore_cooldown=False):
        return "cooldown:60" if self._blocked else None

    # The real implementation under test is mixed in below; tests call
    # cc.ContextCompressor.should_compress_info bound onto this stub.
    should_compress_info = cc.ContextCompressor.should_compress_info


def _comp(**kw):
    return _StubCompressor(**kw)


# --- legacy contract: kwargs absent means token-only -----------------------------------

def test_absent_kwargs_keeps_token_only_contract():
    comp = _comp(threshold_tokens=10_000)
    assert comp.should_compress_info(5_000) == (False, None)
    assert comp.should_compress_info(10_000) == (True, None)
    assert comp.should_compress_info(15_000)[0] is True
    # Explicit Nones behave like absence.
    assert comp.should_compress_info(5_000, message_count=None, session_spend_usd=None) == (False, None)


def test_under_everything_is_false_with_kwargs():
    comp = _comp(threshold_tokens=10_000, message_tripwire_limit=800, spend_tripwire_limit=6.0)
    assert comp.should_compress_info(5_000, message_count=10, session_spend_usd=1.0) == (False, None)


# --- message trigger --------------------------------------------------------------------

def test_message_count_trigger_fires_under_token_threshold():
    comp = _comp(threshold_tokens=10_000)
    fired, reason = comp.should_compress_info(5_000, message_count=800)
    assert fired is True and reason is None


def test_message_trigger_disabled_at_zero():
    comp = _comp(threshold_tokens=10_000, message_tripwire_limit=0)
    assert comp.should_compress_info(5_000, message_count=100_000) == (False, None)


def test_message_trigger_respects_block():
    comp = _comp(threshold_tokens=10_000, blocked=True)
    fired, reason = comp.should_compress_info(5_000, message_count=2_000)
    assert fired is False
    assert (reason or "").startswith("cooldown:")


def test_message_trigger_after_compaction_re_arms_naturally():
    comp = _comp(threshold_tokens=10_000)
    assert comp.should_compress_info(5_000, message_count=900)[0] is True
    # Compaction shrank the list: under the limit again, no trigger.
    assert comp.should_compress_info(5_000, message_count=40)[0] is False


# --- spend trigger ----------------------------------------------------------------------

def test_spend_trigger_fires_under_token_threshold():
    comp = _comp(threshold_tokens=10_000)
    fired, reason = comp.should_compress_info(5_000, session_spend_usd=6.0)
    assert fired is True and reason is None


def test_spend_trigger_disabled_at_zero():
    comp = _comp(threshold_tokens=10_000, spend_tripwire_limit=0.0)
    assert comp.should_compress_info(5_000, session_spend_usd=500.0) == (False, None)


def test_spend_meter_re_arms_after_another_limit_worth_of_spend():
    comp = _comp(threshold_tokens=10_000, spend_tripwire_limit=6.0)
    assert comp.should_compress_info(5_000, session_spend_usd=6.0)[0] is True
    # In-place compaction does not zero session spend: right after firing, a
    # small increment must NOT re-fire (a meter, not a once-ever latch).
    assert comp.should_compress_info(5_000, session_spend_usd=6.5)[0] is False
    # Another full limit's worth re-arms it.
    assert comp.should_compress_info(5_000, session_spend_usd=12.0)[0] is True
    assert comp.should_compress_info(5_000, session_spend_usd=13.0)[0] is False


def test_spend_trigger_respects_block():
    comp = _comp(threshold_tokens=10_000, blocked=True)
    fired, reason = comp.should_compress_info(5_000, session_spend_usd=9.0)
    assert fired is False
    assert (reason or "").startswith("cooldown:")


def test_token_trigger_still_wins_when_all_fire():
    comp = _comp(threshold_tokens=10_000)
    assert comp.should_compress_info(10_000, message_count=5_000, session_spend_usd=99.0)[0] is True


# --- the one-time spend warn -------------------------------------------------------------

class _WarnAgent:
    def __init__(self, spend):
        self.session_estimated_cost_usd = spend
        self.warnings = []

    def _emit_warning(self, message):
        self.warnings.append(message)


def test_spend_warn_fires_once_at_threshold():
    agent = _WarnAgent(3.0)
    tcc.maybe_warn_session_spend(agent)
    assert len(agent.warnings) == 1
    assert "$3.00" in agent.warnings[0] or "3.0" in agent.warnings[0]
    # Latched: the next turn (same agent) stays silent.
    tcc.maybe_warn_session_spend(agent)
    assert len(agent.warnings) == 1


def test_spend_warn_silent_under_threshold():
    agent = _WarnAgent(2.99)
    tcc.maybe_warn_session_spend(agent)
    assert agent.warnings == []


def test_spend_warn_threshold_zero_disables():
    agent = _WarnAgent(99.0)
    agent._tripwire_warn_cost_usd = 0.0
    tcc.maybe_warn_session_spend(agent)
    assert agent.warnings == []


# --- host E1 message-tripwire fire suppression (count-neutral commit loop) ---------------

def _host_tripwire_agent(**kw):
    from types import SimpleNamespace
    return SimpleNamespace(**{
        "_tripwire_message_limit": 800, "_tripwire_spend_limit": 0.0,
        "_tripwire_spend_meter_next": None, "session_id": "sess-tripwire",
        "session_estimated_cost_usd": 0.0, **kw,
    })


def _host_tripwire_compressor():
    from types import SimpleNamespace
    return SimpleNamespace(protect_first_n=3, protect_last_n=20)


def test_host_tripwire_message_fire_once_per_growth_window():
    """The messages tripwire fires once, is suppressed on the very next turn at the same count
    (a count-neutral in-place commit is not progress), and re-fires only after the growth lift."""
    comp = _host_tripwire_compressor()
    agent = _host_tripwire_agent()
    assert tcc._host_tripwire_fire(agent, comp, 1102, 0.0) == "messages"
    assert tcc._host_tripwire_fire(agent, comp, 1102, 0.0) is None   # suppressed: no growth
    assert tcc._host_tripwire_fire(agent, comp, 1150, 0.0) is None   # window = +56 (5% of 1102)
    assert tcc._host_tripwire_fire(agent, comp, 1200, 0.0) == "messages"  # growth lift (>= +56)
    # A fresh agent (new session / first turn over the limit) fires immediately.
    assert tcc._host_tripwire_fire(_host_tripwire_agent(), comp, 900, 0.0) == "messages"


def test_host_tripwire_message_suppression_lifts_when_the_transcript_shrinks():
    """A real compressor shrank the transcript since the last fire -> the tripwire re-arms."""
    comp = _host_tripwire_compressor()
    agent = _host_tripwire_agent()
    assert tcc._host_tripwire_fire(agent, comp, 1200, 0.0) == "messages"
    assert tcc._host_tripwire_fire(agent, comp, 1200, 0.0) is None
    assert tcc._host_tripwire_fire(agent, comp, 1100, 0.0) == "messages"  # count dropped


def test_host_tripwire_spend_still_answers_while_messages_are_suppressed():
    """Suppression of the messages trigger never masks the spend tripwire."""
    comp = _host_tripwire_compressor()
    agent = _host_tripwire_agent(_tripwire_spend_limit=6.0)
    assert tcc._host_tripwire_fire(agent, comp, 1102, 0.0) == "messages"
    assert tcc._host_tripwire_fire(agent, comp, 1102, 6.0) == "spend"
