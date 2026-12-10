"""POST /v1/runs/{run_id}/steer classifies typed text against a pending clarify.

When a clarify card holds the run's turn, a chat client routes the user's typed text to
the steer endpoint; steering it as-is latches the text behind the blocking clarify tool
and the card re-renders forever. The endpoint therefore consults the pending clarify the
same way ``gateway/run_inbound.py::_hm_clarify_reply`` does for messaging platforms:
answered text resolves the card, an invalid selection keeps it armed, and free prose on a
choice prompt releases the card and lets the steer through (steer FIRST, release SECOND,
like ``test_steer_releases_pending_clarify.py``).
"""

from unittest.mock import MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.api_server_runs import (
    _RunStream,
    _classify_steer_text,
)
from approval import clarify_gateway

RUN_ID = "run_123"
SESSION_ID = "sess-abc"
CLARIFY_ID = "clarify-145161"


class _Receiver:
    """The running turn's agent, as the steer endpoint sees it."""

    def __init__(self):
        self.payload = None
        self.clarify_waiting_at_steer = None

    def steer(self, text):
        self.payload = text
        # Releasing the clarify wakes the agent; a steer queued after that can miss its next prep.
        self.clarify_waiting_at_steer = clarify_gateway.get_pending(CLARIFY_ID) is not None
        return True


@pytest.fixture(autouse=True)
def _no_leaked_clarify():
    """Drop the entry this module registers, whatever the test's outcome."""
    yield
    clarify_gateway.resolve_gateway_clarify(CLARIFY_ID, clarify_gateway.CANCELLED)
    clarify_gateway.wait_for_response(CLARIFY_ID, 0.01)
    clarify_gateway.clear_session(RUN_ID)
    clarify_gateway.clear_session(SESSION_ID)
    clarify_gateway.clear_session(f"mercury:dm:{SESSION_ID}")


# ---------------------------------------------------------------------------
# _classify_steer_text — the classification seam itself
# ---------------------------------------------------------------------------


def test_open_ended_clarify_is_answered_by_free_text():
    """An open-ended (awaiting_text) prompt: the typed text IS the answer, no steer."""
    entry = clarify_gateway.register(CLARIFY_ID, RUN_ID, "Where should we deploy?", None)

    outcome, pending = _classify_steer_text(RUN_ID, SESSION_ID, "staging")

    assert outcome == clarify_gateway.TEXT_RESOLVED
    assert pending is entry
    assert clarify_gateway.wait_for_response(CLARIFY_ID, 0.05) == "staging"


def test_choice_label_answered_case_insensitive_ignoring_recommended():
    """A typed choice label matches case-insensitively, ignoring the "(Recommended)" suffix."""
    clarify_gateway.register(
        CLARIFY_ID, RUN_ID, "Which option?", ["first (Recommended)", "second option"])

    outcome, pending = _classify_steer_text(RUN_ID, SESSION_ID, "SECOND OPTION")

    assert outcome == clarify_gateway.TEXT_RESOLVED
    assert pending is not None
    assert clarify_gateway.wait_for_response(CLARIFY_ID, 0.05) == "second option"


def test_unrelated_prose_reports_fall_through_with_entry_still_pending():
    """Prose that matches no choice classifies as prose: the caller steers and releases."""
    clarify_gateway.register(CLARIFY_ID, RUN_ID, "Which option?", ["one", "two"])

    outcome, pending = _classify_steer_text(RUN_ID, SESSION_ID, "actually use kubernetes")

    assert outcome == clarify_gateway.TEXT_REJECTED_PROSE
    assert pending is not None
    assert clarify_gateway.get_pending(CLARIFY_ID) is not None


def test_invalid_selection_keeps_the_clarify_armed():
    """A selection-shaped but invalid reply ("99") must not steer and must not release."""
    clarify_gateway.register(CLARIFY_ID, RUN_ID, "Which option?", ["one", "two"])

    outcome, pending = _classify_steer_text(RUN_ID, SESSION_ID, "99")

    assert outcome == clarify_gateway.TEXT_REJECTED_SELECTION
    assert pending is not None
    assert clarify_gateway.get_pending(CLARIFY_ID) is not None


def test_no_pending_clarify_falls_through():
    """No prompt owns the turn: plain steer, unchanged."""
    outcome, pending = _classify_steer_text(RUN_ID, SESSION_ID, "tighten the ending")

    assert outcome == clarify_gateway.TEXT_NO_PENDING
    assert pending is None


def test_run_id_registration_is_found_first():
    """/v1/runs runs register under approval_session_key == run_id; that key wins."""
    clarify_gateway.register(CLARIFY_ID, RUN_ID, "Where should we deploy?", None)

    outcome, pending = _classify_steer_text(RUN_ID, "a-different-session", "staging")

    assert outcome == clarify_gateway.TEXT_RESOLVED
    assert pending is not None


def test_mercury_dm_key_is_found_for_the_session_id():
    """Mercury-session runs register under the qualified ``:dm:<session_id>`` key."""
    clarify_gateway.register(
        CLARIFY_ID, f"mercury:dm:{SESSION_ID}", "Where should we deploy?", None)

    outcome, pending = _classify_steer_text("other-run", SESSION_ID, "staging")

    assert outcome == clarify_gateway.TEXT_RESOLVED
    assert pending is not None


# ---------------------------------------------------------------------------
# POST /v1/runs/{run_id}/steer — the seam wired into the endpoint
# ---------------------------------------------------------------------------


def _make_adapter():
    """An adapter with no API key, as tests/gateway/test_api_server_runs.py builds one."""
    return APIServerAdapter(PlatformConfig(enabled=True))


def _claim_run(adapter, run_id):
    request = MagicMock()
    request.headers = {}
    adapter._run_owners[run_id] = adapter._run_idempotency_scope(request)


async def _steer(adapter, run_id, text):
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/v1/runs/{run_id}/steer", adapter._handle_steer_run)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(f"/v1/runs/{run_id}/steer", json={"input": text})
        return resp, await resp.json()


@pytest.mark.asyncio
async def test_endpoint_answers_open_ended_clarify_and_does_not_steer():
    """The typed text resolves the card; the agent never receives it as a steer."""
    adapter = _make_adapter()
    agent = MagicMock()
    adapter._active_run_agents[RUN_ID] = agent
    adapter._run_streams[RUN_ID] = _RunStream()
    adapter._set_run_status(RUN_ID, "running")
    _claim_run(adapter, RUN_ID)
    entry = clarify_gateway.register(CLARIFY_ID, RUN_ID, "Where should we deploy?", None)

    resp, payload = await _steer(adapter, RUN_ID, "staging")

    assert resp.status == 200
    assert payload == {
        "object": "hermes.run.steer",
        "run_id": RUN_ID,
        "accepted": True,
        "clarify_answered": CLARIFY_ID,
    }
    agent.steer.assert_not_called()
    assert clarify_gateway.wait_for_response(entry.clarify_id, 0.05) == "staging"


@pytest.mark.asyncio
async def test_endpoint_rejects_invalid_selection_and_retains_the_clarify():
    """A bad selection neither steers nor releases: the card stays armed for a retry."""
    adapter = _make_adapter()
    agent = MagicMock()
    adapter._active_run_agents[RUN_ID] = agent
    adapter._run_streams[RUN_ID] = _RunStream()
    adapter._set_run_status(RUN_ID, "running")
    _claim_run(adapter, RUN_ID)
    clarify_gateway.register(CLARIFY_ID, RUN_ID, "Which option?", ["one", "two"])

    resp, payload = await _steer(adapter, RUN_ID, "99")

    assert resp.status == 200
    assert payload == {
        "object": "hermes.run.steer",
        "run_id": RUN_ID,
        "accepted": False,
        "clarify_retained": True,
    }
    agent.steer.assert_not_called()
    assert clarify_gateway.get_pending(CLARIFY_ID) is not None


@pytest.mark.asyncio
async def test_endpoint_prose_steers_first_and_releases_second():
    """Unrelated prose releases the card and still delivers the steer — in that order."""
    adapter = _make_adapter()
    receiver = _Receiver()
    adapter._active_run_agents[RUN_ID] = receiver
    adapter._run_streams[RUN_ID] = _RunStream()
    adapter._set_run_status(RUN_ID, "running")
    _claim_run(adapter, RUN_ID)
    clarify_gateway.register(CLARIFY_ID, RUN_ID, "Which option?", ["one", "two"])

    resp, payload = await _steer(adapter, RUN_ID, "actually use the second option")

    assert resp.status == 200
    assert payload == {"object": "hermes.run.steer", "run_id": RUN_ID, "accepted": True}
    assert receiver.payload == "actually use the second option", "the steer must land"
    assert receiver.clarify_waiting_at_steer, "the steer is queued before the agent is woken"
    assert clarify_gateway.wait_for_response(CLARIFY_ID, 0.05) == clarify_gateway.CANCELLED


@pytest.mark.asyncio
async def test_endpoint_steer_without_pending_clarify_is_unchanged():
    """Control: no clarify pending — the legacy accept shape, byte-identical."""
    adapter = _make_adapter()
    agent = MagicMock()
    agent.steer.return_value = True
    stream = _RunStream()
    adapter._active_run_agents[RUN_ID] = agent
    adapter._run_streams[RUN_ID] = stream
    adapter._set_run_status(RUN_ID, "running")
    _claim_run(adapter, RUN_ID)

    resp, payload = await _steer(adapter, RUN_ID, "tighten the ending")

    assert resp.status == 200
    assert payload == {"object": "hermes.run.steer", "run_id": RUN_ID, "accepted": True}
    agent.steer.assert_called_once_with("tighten the ending")
