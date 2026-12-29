"""The SPEC for the host-side E1 tripwire enforcement (red-first).

Root cause (both reviews, F6/F1): the E1 message/spend tripwires shipped into
agent/context_compressor.py, but production runs context.engine=mermaid_offload
whose should_compress accepts only prompt_tokens. _should_compress_with_tripwires
falls back to the token-only call for such engines, so the 800-message and $6
spend triggers NEVER fire in production while the $3 warn (which rides on the
agent) does — creating a false impression E1 is live.

Fix shape (host-side, engine-agnostic):
  * agent_init._build_context_engine sets agent._tripwire_message_limit /
    agent._tripwire_spend_limit in BOTH engine branches (built-in and plugin).
  * _should_compress_with_tripwires gains optional agent= and session_id=
    params. The engine-accepts-kwargs path is UNCHANGED (built-in compressor
    self-manages, byte-identical). When the engine is token-only and an agent
    is supplied, the HOST evaluates the tripwires:
      - message trigger: message_count >= agent._tripwire_message_limit (> 0)
        AND message_count above the no-op floor (protect_first_n +
        protect_last_n + 10, read off the compressor).
      - spend trigger: session_spend_usd >= agent._tripwire_spend_meter_next
        (lazily initialized to the limit); METER semantics: on an UNBLOCKED
        spend fire, the meter advances to session_spend_usd + limit. Blocked
        consults (compressor._automatic_compression_blocked truthy) never fire
        and never advance the meter.
      - The host fires a logger.info line naming the trigger (message or
        spend) with the session id, mirroring _log_tripwire_fire.
    agent=None keeps the old behavior exactly (token-only for such engines).
  * Existing engine-signature detection is untouched.

Run: cd ~/.hermes/hermes-agent && venv/bin/python -m pytest tests/agent/test_host_tripwires.py -q
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

tcc = importlib.import_module("agent.compaction.turn.preflight_flow")


class _TokenOnlyEngine:
    """MermaidOffloadEngine-shaped double: token-only should_compress."""

    def __init__(self, threshold_tokens=10_000, blocked=False):
        self.threshold_tokens = threshold_tokens
        self.last_prompt_tokens = 0
        self.protect_first_n = 3
        self.protect_last_n = 20
        self._blocked = blocked

    def should_compress(self, prompt_tokens=None):
        if prompt_tokens is not None:
            self.last_prompt_tokens = prompt_tokens
        if self._blocked:
            return False
        return self.last_prompt_tokens >= self.threshold_tokens

    def _automatic_compression_blocked(self, *, ignore_cooldown=False):
        return self._blocked


class _Agent:
    """Host state holder (what _build_context_engine will set)."""

    def __init__(self, msg_limit=800, spend_limit=6.0, session_id="sess-1"):
        self._tripwire_message_limit = msg_limit
        self._tripwire_spend_limit = spend_limit
        self._tripwire_spend_meter_next = None  # lazy
        self.session_id = session_id
        self.session_estimated_cost_usd = 0.0


# --- the engine-accepts path is byte-identical ----------------------------------

class _AcceptingEngine:
    def __init__(self):
        self.threshold_tokens = 10_000
        self.message_tripwire_limit = 800
        self.spend_tripwire_limit = 6.0
        self.last_prompt_tokens = 0
        self.seen_kwargs = None

    def should_compress(self, prompt_tokens=None, message_count=None, session_spend_usd=None):
        self.seen_kwargs = (message_count, session_spend_usd)
        self.last_prompt_tokens = prompt_tokens
        return self.last_prompt_tokens >= self.threshold_tokens


def test_accepting_engine_path_unchanged():
    eng = _AcceptingEngine()
    agent = _Agent()
    assert tcc._should_compress_with_tripwires(
        eng, 10_000, 5_000, 9.0, agent=agent) is True
    assert eng.seen_kwargs == (5_000, 9.0), "kwargs must still be forwarded"


def test_accepting_engine_under_everything_false():
    eng = _AcceptingEngine()
    agent = _Agent()
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 10, 1.0, agent=agent) is False


# --- host-side message trigger ---------------------------------------------------

def test_host_message_tripwire_fires_on_token_only_engine():
    eng = _TokenOnlyEngine()
    agent = _Agent(msg_limit=800)
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 900, 1.0, agent=agent) is True


def test_host_message_tripwire_disabled_at_zero():
    eng = _TokenOnlyEngine()
    agent = _Agent(msg_limit=0)
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 100_000, 0.0, agent=agent) is False


def test_host_message_tripwire_respects_noop_floor():
    eng = _TokenOnlyEngine()  # protect 3 + 20 + 10 = 33
    agent = _Agent(msg_limit=30)
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 30, 0.0, agent=agent) is False, "below the no-op floor"
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 40, 0.0, agent=agent) is True


def test_host_message_tripwire_blocked_never_fires():
    eng = _TokenOnlyEngine(blocked=True)
    agent = _Agent(msg_limit=800)
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 2_000, 0.0, agent=agent) is False


# --- host-side spend meter --------------------------------------------------------

def test_host_spend_meter_fires_and_rearms():
    eng = _TokenOnlyEngine()
    agent = _Agent(spend_limit=6.0)
    agent.session_estimated_cost_usd = 6.0
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 10, 6.0, agent=agent) is True
    # Meter re-armed one limit ahead: 6.0 -> 12.0.
    assert agent._tripwire_spend_meter_next == 12.0
    # In-place compaction does not zero session spend: a small increment must
    # NOT re-fire.
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 10, 6.5, agent=agent) is False
    # Another full limit's worth re-arms it.
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 10, 12.0, agent=agent) is True
    assert agent._tripwire_spend_meter_next == 18.0


def test_host_spend_meter_blocked_never_advances():
    eng = _TokenOnlyEngine(blocked=True)
    agent = _Agent(spend_limit=6.0)
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 10, 99.0, agent=agent) is False
    assert not agent._tripwire_spend_meter_next, "blocked fire must not arm the meter"


def test_host_spend_disabled_at_zero():
    eng = _TokenOnlyEngine()
    agent = _Agent(spend_limit=0.0)
    assert tcc._should_compress_with_tripwires(
        eng, 5_000, 10, 500.0, agent=agent) is False


def test_token_over_threshold_wins_regardless():
    eng = _TokenOnlyEngine()
    agent = _Agent()
    assert tcc._should_compress_with_tripwires(
        eng, 10_000, 5_000, 99.0, agent=agent) is True


# --- agent=None keeps the old contract -------------------------------------------

def test_no_agent_keeps_token_only():
    eng = _TokenOnlyEngine()
    assert tcc._should_compress_with_tripwires(eng, 5_000) is False
    assert tcc._should_compress_with_tripwires(eng, 10_000) is True


# --- the host log names the trigger ----------------------------------------------

def test_host_fire_logs_reason(caplog):
    import logging

    eng = _TokenOnlyEngine()
    agent = _Agent(spend_limit=6.0)
    with caplog.at_level(logging.INFO, logger="agent.compaction.turn.preflight_flow"):
        tcc._should_compress_with_tripwires(
            eng, 5_000, 10, 6.0, agent=agent, session_id="sess-9")
    assert any("Tripwire" in r.message and "6.00" in r.message for r in caplog.records), (
        "the spend fire must be logged with its threshold"
    )
