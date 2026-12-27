"""Gateway per-session in-memory no-progress backoff for hygiene compression.

A hygiene compression that neither rotates nor compacts in place and did not abort (the engine
returned the transcript unchanged — e.g. a structural no-op or a plugin engine's count-neutral
offload pass) would fail identically every turn: cheap, fail-closed, but the transcript never
shrinks and the #21301 warning re-fires per turn. The backoff arms after such a refusal, is
consulted in the plan phase (before any announce/lease/engine work), and lifts on the FIRST of
new-message growth (>= max(20, ceil(5% of the count at arm))), a 30-minute wall clock, or a
committed compaction. State is module-level and process-local by spec: a restart clears it,
costing one fresh attempt. A held skip never extends the arm and never records a cooldown.
"""

import logging
import time
from types import SimpleNamespace

import pytest

from gateway.run_turn_hygiene import (
    _NO_PROGRESS_BACKOFF_SECONDS,
    GatewayTurnHygieneMixin,
    _arm_hygiene_no_progress_backoff,
    _clear_hygiene_no_progress_backoff,
    _no_progress_backoffs,
)
from gateway.session import SessionEntry

LOGGER_NAME = "gateway.run"


def _history(n_messages: int, content_size: int = 4000) -> list:
    # Big enough content that token pressure alone trips the 85% threshold.
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * content_size}
        for i in range(n_messages)
    ]


def _make_settings():
    return SimpleNamespace(
        model="test/main-model", threshold_pct=0.85, compression_enabled=True, hard_msg_limit=5000,
        timeout_seconds=30.0, total_ceiling_seconds=600.0, max_turn_hold_seconds=10.0,
        failure_cooldown_seconds=-1.0,  # keep the failure-cooldown path out of these tests
        config_context_length=None, provider=None, base_url=None, api_key="sk-fake-test", data={},
    )


def _session_entry(session_id="sess-backoff"):
    return SessionEntry(
        session_key="key-backoff", session_id=session_id, created_at=None, updated_at=None,
        last_prompt_tokens=200_000,  # "actual" token source; no anchor/store read
    )


class _BackoffHost(GatewayTurnHygieneMixin):
    """Just the hygiene mixin plus the two collaborators _hmwa_hygiene_plan reads."""

    def __init__(self):
        self.persistence = None
        self.in_flight = False

    async def _session_has_compression_in_flight(self, session_key):
        return self.in_flight


class _RefusingAgent:
    """A detached hygiene agent whose engine refused: no rotation, no in-place commit, no abort."""

    def __init__(self, session_id):
        self.session_id = session_id
        self._last_compaction_in_place = False
        self.context_compressor = SimpleNamespace(
            _last_compress_aborted=False, _last_summary_error=None, _last_aux_model_failure_model=None,
        )


class _AbortingAgent(_RefusingAgent):
    def __init__(self, session_id):
        super().__init__(session_id)
        self.context_compressor = SimpleNamespace(
            _last_compress_aborted=True, _last_summary_error="summary model exploded",
            _last_aux_model_failure_model=None,
        )


class _InPlaceAgent(_RefusingAgent):
    def __init__(self, session_id):
        super().__init__(session_id)
        self._last_compaction_in_place = True


def _attempt(agent, history):
    return SimpleNamespace(
        agent=agent, meta=None, commit_fence=SimpleNamespace(is_cancelled=False), future=None,
        wait_started=time.monotonic(), cleanup_deferred=False, history=history,
    )


async def _apply_refused_result(host, session_entry, plan, history, agent=None):
    """Drive _hmwa_hygiene_apply_result through the refused (no rotation / no in-place) path."""
    await host._hmwa_hygiene_apply_result(
        _attempt(agent or _RefusingAgent(session_entry.session_id), history), _make_settings(),
        history, history, plan,
        session_entry=session_entry, session_key=session_entry.session_key, source=None,
        _quick_key="quick", run_generation=None,
    )


async def _plan(host, session_entry, n_messages):
    return await host._hmwa_hygiene_plan(_make_settings(), _history(n_messages), session_entry, "key-backoff")


@pytest.fixture(autouse=True)
def _isolated_backoff_state():
    """The backoff dict is module-level process state: keep tests from leaking into each other."""
    _no_progress_backoffs.clear()
    yield
    _no_progress_backoffs.clear()


@pytest.fixture(autouse=True)
def _fake_model_context(monkeypatch):
    async def _context_length(*_args, **_kwargs):
        return 200_000

    monkeypatch.setattr("agent.model_metadata.get_model_context_length_async", _context_length)


# ---------------------------------------------------------------------------
# Arm + consult
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_refused_outcome_arms_backoff_and_next_plan_skips(caplog):
    """rotated=False, in_place=False, not aborted -> the backoff arms and the NEXT plan call returns
    needs_compress=False with the skip logged (INFO naming the reason and the lift conditions)."""
    host, entry = _BackoffHost(), _session_entry()
    history = _history(60)
    plan = await _plan(host, entry, 60)
    assert plan.needs_compress is True  # sanity: over threshold before the arm

    await _apply_refused_result(host, entry, plan, history)

    assert entry.session_id in _no_progress_backoffs
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        held = await _plan(host, entry, 60)
    assert held.needs_compress is False
    skips = [r for r in caplog.records if "no-progress backoff active" in r.message]
    assert skips and skips[0].levelno == logging.INFO
    assert "no_progress" in skips[0].getMessage() and "30 minutes" in skips[0].getMessage()


@pytest.mark.asyncio
async def test_armed_skip_never_attempts_compression(monkeypatch, caplog):
    """A held skip must not spawn an attempt at all: no detached attempt (hence no announce,
    lease or engine call) runs for the session while the backoff holds."""
    host, entry = _BackoffHost(), _session_entry()

    async def _no_attempt(*_args, **_kwargs):
        raise AssertionError("hygiene attempt spawned while the no-progress backoff held")

    async def _settings(_source, _session_key):
        return _make_settings()

    monkeypatch.setattr(host, "_hmwa_hygiene_detached_attempt", _no_attempt)
    monkeypatch.setattr(host, "_hmwa_hygiene_settings", _settings)
    history = _history(60)
    plan = await _plan(host, entry, 60)
    await _apply_refused_result(host, entry, plan, history)

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        returned = await host._hmwa_run_session_hygiene(
            SimpleNamespace(), None, entry, "key-backoff", history, "quick", None,
        )
    # Fail-closed: the FULL transcript comes back (payload bounding is the caller's separate concern).
    assert returned == history


# ---------------------------------------------------------------------------
# Lifts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backoff_lifts_on_message_growth():
    """K = max(20, ceil(0.05 * active_count_at_arm)) new messages lift the arm and a fresh attempt runs."""
    host, entry = _BackoffHost(), _session_entry()
    plan = await _plan(host, entry, 60)
    await _apply_refused_result(host, entry, plan, _history(60))
    k = max(20, -(-plan.msg_count * 5 // 100))
    assert k >= 20

    under = await _plan(host, entry, plan.msg_count + k - 1)
    assert under.needs_compress is False  # one message short of the lift: still held

    lifted = await _plan(host, entry, plan.msg_count + k)
    assert lifted.needs_compress is True
    assert entry.session_id not in _no_progress_backoffs


@pytest.mark.asyncio
async def test_backoff_lifts_on_30_minute_clock(monkeypatch):
    host, entry = _BackoffHost(), _session_entry()
    plan = await _plan(host, entry, 60)
    await _apply_refused_result(host, entry, plan, _history(60))

    real_monotonic = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + _NO_PROGRESS_BACKOFF_SECONDS + 1)
    lifted = await _plan(host, entry, plan.msg_count)  # no growth: only the clock lifts
    assert lifted.needs_compress is True
    assert entry.session_id not in _no_progress_backoffs


@pytest.mark.asyncio
async def test_successful_compression_clears_the_backoff():
    """A committed compression (in place here) clears the backoff even with zero message growth."""
    host, entry = _BackoffHost(), _session_entry()
    history = _history(60)
    plan = await _plan(host, entry, 60)
    await _apply_refused_result(host, entry, plan, history)
    assert entry.session_id in _no_progress_backoffs

    await host._hmwa_hygiene_apply_result(
        _attempt(_InPlaceAgent(entry.session_id), history), _make_settings(), history, history, plan,
        session_entry=entry, session_key=entry.session_key, source=None, _quick_key="quick", run_generation=None,
    )
    assert entry.session_id not in _no_progress_backoffs
    # The in-place commit reset last_prompt_tokens; restore the token pressure so the plan check
    # exercises the backoff consult (not the under-threshold path).
    entry.last_prompt_tokens = 200_000
    assert (await _plan(host, entry, plan.msg_count)).needs_compress is True


# ---------------------------------------------------------------------------
# Held-skip neutrality + abort non-arm
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_held_skip_does_not_extend_arm_or_record_cooldown():
    """Repeated skips leave the arm EXACTLY as armed (same count, same clock) and never write a
    failure cooldown."""
    host, entry = _BackoffHost(), _session_entry()
    cooldowns: list = []

    class _Store:
        def record_compression_cooldown(self, *_args, **_kwargs):
            cooldowns.append(_args)

    plan = await _plan(host, entry, 60)
    await _apply_refused_result(host, entry, plan, _history(60))
    armed = dict(_no_progress_backoffs[entry.session_id])

    for _ in range(3):
        held = await _plan(host, entry, plan.msg_count)
        assert held.needs_compress is False

    assert _no_progress_backoffs[entry.session_id]["active_count_at_arm"] == armed["active_count_at_arm"]
    assert _no_progress_backoffs[entry.session_id]["armed_monotonic"] == armed["armed_monotonic"]
    assert cooldowns == []


@pytest.mark.asyncio
async def test_aborted_attempt_does_not_arm_the_no_progress_backoff():
    """An attempt that aborted with a summary error keeps the EXISTING failure-cooldown path; it must
    not also arm the no-progress backoff (no double arm)."""
    host, entry = _BackoffHost(), _session_entry()
    history = _history(60)
    plan = await _plan(host, entry, 60)

    await _apply_refused_result(
        host, entry, plan, history, agent=_AbortingAgent(entry.session_id),
    )

    assert entry.session_id not in _no_progress_backoffs
    assert (await _plan(host, entry, plan.msg_count)).needs_compress is True


@pytest.mark.asyncio
async def test_no_progress_backoff_state_is_isolated_per_session():
    """The dict is keyed per session id: one session's arm must not hold another's compression."""
    host, entry = _BackoffHost(), _session_entry()
    other = _session_entry("sess-other")
    plan = await _plan(host, entry, 60)
    await _apply_refused_result(host, entry, plan, _history(60))

    assert (await _plan(host, other, 60)).needs_compress is True


@pytest.mark.asyncio
async def test_first_skip_logs_info_and_repeats_log_debug(caplog):
    """Transition-level logging: INFO on the first skip after an arm, DEBUG on repeats."""
    host, entry = _BackoffHost(), _session_entry()
    plan = await _plan(host, entry, 60)
    await _apply_refused_result(host, entry, plan, _history(60))

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        await _plan(host, entry, plan.msg_count)
        await _plan(host, entry, plan.msg_count)

    skips = [r for r in caplog.records if "no-progress backoff active" in r.message]
    assert [r.levelno for r in skips] == [logging.INFO, logging.DEBUG]
    # A re-arm resets the transition: the next skip is INFO again.
    await _apply_refused_result(host, entry, plan, _history(60))
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        await _plan(host, entry, plan.msg_count)
    skips = [r for r in caplog.records if "no-progress backoff active" in r.message]
    assert [r.levelno for r in skips] == [logging.INFO]


# ---------------------------------------------------------------------------
# Count-neutral in-place commit (no headroom) arms instead of clearing
# ---------------------------------------------------------------------------


async def _apply_in_place_result(host, session_entry, plan, compressed):
    """Drive _hmwa_hygiene_apply_result through a committed in-place (same-session) path."""
    await host._hmwa_hygiene_apply_result(
        _attempt(_InPlaceAgent(session_entry.session_id), compressed), _make_settings(),
        compressed, compressed, plan,
        session_entry=session_entry, session_key=session_entry.session_key, source=None,
        _quick_key="quick", run_generation=None,
    )


@pytest.mark.asyncio
async def test_count_neutral_in_place_commit_arms_backoff_and_next_plan_skips(caplog):
    """A committed in-place pass that keeps the SAME count and cuts rough tokens by < 5% made no
    headroom (the mermaid_offload loop: 1170 -> 1170 msgs, estimate not reduced): it must ARM the
    no-progress backoff instead of clearing it, so the next plan skips the attempt."""
    host, entry = _BackoffHost(), _session_entry()
    plan = await _plan(host, entry, 60)  # approx_tokens = the actual source (200k)
    # Same count, rough estimate up (60 -> ~300k vs the 200k actual): no headroom.
    same_count = _history(60, content_size=20_000)

    await _apply_in_place_result(host, entry, plan, same_count)

    assert entry.session_id in _no_progress_backoffs
    armed = _no_progress_backoffs[entry.session_id]
    assert armed["reason"] == "count-neutral in-place commit (no headroom)"
    assert armed["active_count_at_arm"] == 60
    # The in-place commit reset last_prompt_tokens; restore the token pressure so the plan check
    # exercises the backoff consult (not the under-threshold path).
    entry.last_prompt_tokens = 200_000
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        held = await _plan(host, entry, 60)
    assert held.needs_compress is False
    assert any("no-progress backoff active" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_in_place_commit_with_headroom_clears_the_backoff():
    """An in-place commit that DID make material progress — a >= 5% token cut at the same count, or
    a count drop — clears the armed backoff (existing contract preserved)."""
    host, entry = _BackoffHost(), _session_entry()
    plan = await _plan(host, entry, 60)  # actual 200k; threshold 0.95 * 200k = 190k
    no_headroom = _history(60, content_size=20_000)  # same count, ~300k rough

    # Case 1: same count, rough tokens fall >= 5% (60.5k < 190k).
    await _apply_in_place_result(host, entry, plan, no_headroom)
    assert entry.session_id in _no_progress_backoffs
    await _apply_in_place_result(host, entry, plan, _history(60, content_size=4_000))
    assert entry.session_id not in _no_progress_backoffs
    entry.last_prompt_tokens = 200_000
    assert (await _plan(host, entry, 60)).needs_compress is True

    # Case 2: the count itself drops (a row-count win counts regardless of the token estimate).
    await _apply_in_place_result(host, entry, plan, no_headroom)
    assert entry.session_id in _no_progress_backoffs
    await _apply_in_place_result(host, entry, plan, _history(30, content_size=20_000))
    assert entry.session_id not in _no_progress_backoffs
    entry.last_prompt_tokens = 200_000
    assert (await _plan(host, entry, 60)).needs_compress is True
