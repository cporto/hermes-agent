"""POST /api/sessions/{id}/btw: a side question answered inline on the HTTP surface.

The route rides the TUI verb's ``_spawn`` machinery (the authority's ``_side_agents`` owner-work
ledger, the ``_SideQuestionStop`` holder drain/retirement interrupts) with the result bridged back
into the response; a turn the FIFO owns is answered one-shot over the STORED transcript, never by
forking a mid-turn parent.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.platforms.api_server import (
    _CAPABILITY_ENDPOINTS,
    _STATIC_FEATURE_FLAGS,
    APIServerAdapter,
    _error_response,
)


class _StoredMessage:
    """A stored transcript row the stub persistence hands back."""

    def as_openai_message(self):
        return {"role": "user", "content": "stored"}


def _stub_authority(*, pending=(), live=False):
    """A SessionAuthority stand-in with only what the route touches: the admission gate, the FIFO's
    pending view (``_pending_rows``), the logical admission identity, the resident agent lookup and
    the store transcript (``authority.persistence``)."""
    live_session = (SimpleNamespace(source=SimpleNamespace(platform="api_server"), settling={},
                                    event_stream=SimpleNamespace(
                                        publish=lambda sid, payload, event_type: None))
                    if live else None)
    resident = SimpleNamespace(_session_messages=[{"role": "assistant", "content": "snapshot"}])
    return SimpleNamespace(
        profile_id="default",
        runner=None,
        sessions=({"known": live_session} if live else {}),
        agent=lambda ref: resident if live else None,
        logical_owner=lambda sid: sid,
        physical_target=lambda ref: ref.session_id,
        _pending_rows=lambda ref: list(pending),
        _require_admission_open=lambda: None,
        persistence=SimpleNamespace(messages=SimpleNamespace(read_conversation=lambda target: [_StoredMessage()])))


def _stub_host(authority):
    """An APIServerAdapter shell with the route's collaborators stubbed at their own seams."""
    host = APIServerAdapter.__new__(APIServerAdapter)
    host.gateway_runner = SimpleNamespace(session_authority=authority)
    host._pending_agent_requests = 0
    host._max_concurrent_runs = 0  # concurrency cap off unless a test raises it
    host._expected_api_key = lambda: None  # the real _check_auth passes with no key configured
    # Store-side existence (the chat route's semantics): 'known' is a store row; anything else 404s.
    async def _existing(session_id):
        if session_id == "known":
            return {"id": "known"}, None
        return None, _error_response(f"Session not found: {session_id}", 404, code="session_not_found")
    host._get_existing_session_or_404 = _existing
    return host


class _BtwReply:
    """Status + parsed body, read before the test server closes (the response does not
    outlive the client's session)."""

    def __init__(self, status, body):
        self.status = status
        self.body = body

    @property
    def error(self):
        return self.body["error"]


async def _post_btw(host, session_id="known", payload=None):
    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/btw", host._handle_session_btw)
    async with TestClient(TestServer(app)) as client:
        response = await client.post(f"/api/sessions/{session_id}/btw",
                                     json=payload if payload is not None else {"text": "why?"})
        return _BtwReply(response.status, await response.json())


def test_route_is_registered_and_advertised():
    assert _STATIC_FEATURE_FLAGS["session_side_question"] is True
    assert ("session_btw", ("POST", "/api/sessions/{session_id}/btw", "session_side_question")) in _CAPABILITY_ENDPOINTS


@pytest.mark.asyncio
async def test_success_answers_inline_with_the_contract_shape():
    authority = _stub_authority()
    with patch("agent.side_question.answer_side_question", return_value="BECAUSE") as core:
        response = await _post_btw(_stub_host(authority))
    assert response.status == 200
    assert response.body == {"answer": "BECAUSE", "kind": "side_question"}
    assert core.call_args.args == ("why?", [{"role": "user", "content": "stored"}])
    # No resident agent on a store-present-only session: the one-shot path, not a fork.
    assert core.call_args.kwargs["parent_agent"] is None
    assert core.call_args.kwargs["should_stop"] is not None and core.call_args.kwargs["on_fork"] is not None


@pytest.mark.asyncio
async def test_empty_text_is_400_with_the_route_code():
    authority = _stub_authority()
    for payload in ({"text": "   "}, {"text": ""}, {}, {"text": 7}):
        response = await _post_btw(_stub_host(authority), payload=payload)
        assert response.status == 400, payload
        error = response.body["error"]
        assert error["code"] == "side_question_invalid_text", payload


@pytest.mark.asyncio
async def test_unknown_session_is_404_with_the_route_code():
    authority = _stub_authority()
    response = await _post_btw(_stub_host(authority), session_id="nope")
    assert response.status == 404
    error = response.body["error"]
    assert error["code"] == "side_question_unknown_session"


@pytest.mark.asyncio
async def test_no_session_authority_is_503_unavailable():
    host = _stub_host(None)
    response = await _post_btw(host)
    assert response.status == 503
    error = response.body["error"]
    assert error["code"] == "side_question_unavailable"


@pytest.mark.asyncio
async def test_admission_closed_is_503_unavailable():
    from persistence.core.errors import AuthorityRefusal

    authority = _stub_authority()
    authority._require_admission_open = lambda: (_ for _ in ()).throw(AuthorityRefusal("runtime_draining"))
    response = await _post_btw(_stub_host(authority))
    assert response.status == 503
    error = response.body["error"]
    assert error["code"] == "side_question_unavailable"


@pytest.mark.asyncio
async def test_core_failure_is_502_failed_never_200_with_error_text():
    authority = _stub_authority()
    with patch("agent.side_question.answer_side_question", side_effect=RuntimeError("model blew up")):
        response = await _post_btw(_stub_host(authority))
    assert response.status == 502
    error = response.body["error"]
    assert error["code"] == "side_question_failed" and "model blew up" in error["message"]


@pytest.mark.asyncio
async def test_in_flight_turn_takes_the_one_shot_never_the_fork():
    """The C2 regression: a turn the FIFO owns (the authority's pending view) forces
    ``parent_agent=None`` — the answer comes from the STORED transcript, not the resident agent's
    mid-turn snapshot."""
    authority = _stub_authority(pending=[{"admission_id": "a1"}], live=True)
    with patch("agent.side_question.answer_side_question", return_value="one-shot") as core:
        response = await _post_btw(_stub_host(authority))
    assert response.status == 200
    assert core.call_args.kwargs["parent_agent"] is None
    assert core.call_args.args[1] == [{"role": "user", "content": "stored"}]


@pytest.mark.asyncio
async def test_idle_session_forks_the_resident_agent():
    authority = _stub_authority(live=True)
    resident = authority.agent(None)
    with patch("agent.side_question.answer_side_question", return_value="forked") as core:
        response = await _post_btw(_stub_host(authority))
    assert response.status == 200
    assert core.call_args.kwargs["parent_agent"] is resident
    assert core.call_args.args[1] == [{"role": "assistant", "content": "snapshot"}]


@pytest.mark.asyncio
async def test_http_work_registers_with_the_owner_work_ledger_and_cleans_up():
    """C1: the inline answer runs through ``_spawn`` — the request's thread is registered in the
    authority's ``_side_agents`` ledger and popped in the run's ``finally`` (nothing leaks after the
    response lands)."""
    authority = _stub_authority()
    with patch("agent.side_question.answer_side_question", return_value="done"):
        response = await _post_btw(_stub_host(authority))
    assert response.status == 200
    # The ledger exists (registration happened) and drained: cleanup ran.
    import asyncio
    async with asyncio.timeout(10):
        while authority._side_agents:
            await asyncio.sleep(0.01)
    assert authority._side_agents == {}


@pytest.mark.asyncio
async def test_concurrency_cap_is_checked_before_the_work():
    host = _stub_host(_stub_authority())
    host._max_concurrent_runs = 1
    host.active_agent_work_count = lambda: 2
    response = await _post_btw(host)
    assert response.status == 429
    error = response.body["error"]
    assert error["code"] == "rate_limit_exceeded"
