"""S1 (fused 2026-12-14): the no-progress refusal surfaces the engine's OWN stamped class.

The facade's refusal branch (``_candidate_rejected``) must:

* log ``engine_class=<class>`` ONLY when the compressor's telemetry payload belongs to
  THIS attempt (``attempt_id`` matches ``attempt.seed["attempt_id"]``) and carries a
  ``failure_class`` — the same ownness predicate the telemetry emitter applies;
* keep today's exact generic line when there is no owned stamp (absent class, or a
  STALE payload from a previous attempt — a stale specific label must never label this
  attempt);
* dedup repeats on the log channel (INFO on first occurrence / class change, DEBUG on
  repeat) without touching per-attempt telemetry;
* change nothing else: fail-closed (input returned unchanged), the structural backoff
  arm still fires, the emitter still receives the generic ``no_progress`` label (its own
  defer machinery carries the engine's stamp into the attempt row).
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from agent.conversation_compression import _Attempt, _candidate_rejected

LOGGER = "agent.conversation_compression"


def _agent(compressor):
    return SimpleNamespace(context_compressor=compressor, session_id="sess-1")


def _attempt(seed_attempt_id: str) -> _Attempt:
    return _Attempt(
        snapshot={}, generation=0, started_at=time.monotonic(),
        seed={"attempt_id": seed_attempt_id, "session_id": "sess-1", "trigger_source": "gateway_hygiene"},
    )


def _msgs(n: int = 3) -> list:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(n)]


class _RecorderStub:
    """Compressor double: unchanged-return, optional owned telemetry, records the arm."""

    def __init__(self, telemetry=None):
        self._last_compress_aborted = False
        self._last_compression_telemetry = telemetry
        self.armed_reasons = []

    def _record_structural_no_op(self, reason, n_messages=0):
        self.armed_reasons.append(reason)


def _refuse(agent, attempt, msgs):
    return _candidate_rejected(
        agent, [dict(m) for m in msgs], msgs, [dict(m) for m in msgs], attempt=attempt,
    )


def test_owned_stamp_enriches_the_refusal_line(caplog):
    """RED today: the line never carries engine_class."""
    seed_id = "attempt-A"
    compressor = _RecorderStub(telemetry={
        "attempt_id": seed_id, "failure_class": "no_compressible_window", "method": "none",
    })
    agent = _agent(compressor)
    msgs = _msgs()

    # DEBUG level on the LOGGER itself: at_level(0) would be NOTSET and inherit the
    # repo's root WARNING, filtering INFO at the logger (this repo sets no log_level ini).
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        result = _refuse(agent, _attempt(seed_id), msgs)

    assert result is True  # refusal stands
    infos = [r.getMessage() for r in caplog.records if r.levelno == 20 and "made no progress" in r.getMessage()]
    assert infos, "expected the refusal line"
    assert "engine_class=no_compressible_window" in infos[0]
    # the backoff arm still fired (behavior unchanged)
    assert compressor.armed_reasons == ["compaction returned the transcript unchanged (no_progress)"]


def test_own_but_unstamped_keeps_the_generic_line(caplog):
    seed_id = "attempt-B"
    compressor = _RecorderStub(telemetry={"attempt_id": seed_id, "method": "none"})
    agent = _agent(compressor)
    msgs = _msgs()

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        result = _refuse(agent, _attempt(seed_id), msgs)

    assert result is True
    infos = [r.getMessage() for r in caplog.records if r.levelno == 20 and "made no progress" in r.getMessage()]
    assert infos and "engine_class=" not in infos[0]


def test_stale_stamp_never_labels_this_attempt(caplog):
    """The third case (present-but-wrong): attempt N's class must not label attempt N+1."""
    compressor = _RecorderStub(telemetry={
        "attempt_id": "attempt-PREVIOUS", "failure_class": "no_compressible_window", "method": "none",
    })
    agent = _agent(compressor)
    msgs = _msgs()

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        result = _refuse(agent, _attempt("attempt-CURRENT"), msgs)

    assert result is True
    infos = [r.getMessage() for r in caplog.records if r.levelno == 20 and "made no progress" in r.getMessage()]
    assert infos and "engine_class=" not in infos[0]
    assert "no_compressible_window" not in infos[0]
    # the DEBUG probe names the mismatch so the next live abort is decisive
    debugs = [r.getMessage() for r in caplog.records if r.levelno == 10 and "No-progress reason probe" in r.getMessage()]
    assert debugs and "attempt-PREVIOUS" in debugs[0] and "attempt-CURRENT" in debugs[0]


def test_repeat_same_class_downgrades_to_debug(caplog):
    seed_id = "attempt-D"
    compressor = _RecorderStub(telemetry={
        "attempt_id": seed_id, "failure_class": "no_compressible_window", "method": "none",
    })
    agent = _agent(compressor)
    msgs = _msgs()

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        _refuse(agent, _attempt(seed_id), msgs)
        _refuse(agent, _attempt(seed_id), msgs)

    infos = [r.getMessage() for r in caplog.records if r.levelno == 20 and "made no progress" in r.getMessage()]
    repeats = [r.getMessage() for r in caplog.records if r.levelno == 10 and "(repeat)" in r.getMessage()]
    assert len(infos) == 1, infos
    assert repeats and "engine_class=no_compressible_window" in repeats[0]


def test_class_change_logs_a_fresh_info_line(caplog):
    seed_id = "attempt-E"
    compressor = _RecorderStub(telemetry={
        "attempt_id": seed_id, "failure_class": "no_compressible_window", "method": "none",
    })
    agent = _agent(compressor)
    msgs = _msgs()

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        _refuse(agent, _attempt(seed_id), msgs)
        compressor._last_compression_telemetry = {
            "attempt_id": seed_id, "failure_class": "message_budget_unsatisfiable", "method": "none",
        }
        _refuse(agent, _attempt(seed_id), msgs)

    infos = [r.getMessage() for r in caplog.records if r.levelno == 20 and "made no progress" in r.getMessage()]
    assert len(infos) == 2
    assert "engine_class=no_compressible_window" in infos[0]
    assert "engine_class=message_budget_unsatisfiable" in infos[1]
