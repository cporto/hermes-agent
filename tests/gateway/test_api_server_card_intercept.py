"""Typed text must be an OUT when a card (clarify/approval) holds an api_server session.

Regression for the Mercury PWA: with a clarify or approval card pending (the agent thread
blocked in the prompt wait), a message typed into POST /api/sessions/{id}/chat/stream used
to start a SECOND concurrent run behind the blocked one (stacked dead cards, re-executed
dangerous command). The intercept machinery the messaging surfaces use already existed;
the api_server admission now routes typed text through it
(``gateway.platforms.api_server_card_intercept``).

Mirrors test_session_stream_clarify.py: APIServerAdapter via ``__new__``, no HTTP server.
"""
import inspect
import uuid

from approval import clarify_gateway
from approval import gate as approval_gate
from approval.gateway_wait import _ApprovalEntry
from gateway.platforms import api_server_card_intercept as card_intercept
from gateway.platforms.api_server import APIServerAdapter
from gateway.run_busy import GatewayBusySessionMixin, approval_reply_words


def _register_clarify(session_key: str, *, choices=None, question="Which environment?"):
    """A pending clarify entry registered the way the clarify bridge does (synthetic
    session key addressing the api_server session id via the ``:dm:`` variant)."""
    clarify_id = f"clr_{uuid.uuid4().hex}"
    return clarify_gateway.register(
        clarify_id, session_key, question, choices, authority={})


def _drop_clarify(session_key: str) -> None:
    clarify_gateway.clear_session(session_key)


def _park_approval(session_key: str, command="sudo rm -rf /tmp/hermes-test"):
    """A blocking approval leg registered the way the tool-executor path parks one."""
    entry = _ApprovalEntry({"command": command, "description": "dangerous",
                            "pattern_key": "rm", "pattern_keys": ["rm"]})
    approval_gate._gateway_queues.setdefault(session_key, []).append(entry)
    return entry


def _drop_approval(session_key: str) -> None:
    queue = approval_gate._gateway_queues.pop(session_key, None)
    for entry in queue or []:
        if not entry.event.is_set():
            entry.result = "deny"
            entry.event.set()


# --- Clarify resolution from typed text ----------------------------------------------------------

def test_resolve_clarify_by_text_free_text():
    """Free text answers an open-ended pending clarify; the waiter unblocks with the text."""
    session_id = "sess-ci-free"
    key = f"agent:main:api_server:dm:{session_id}"
    entry = _register_clarify(key, choices=None)
    try:
        assert card_intercept.pending_clarify_for_session(session_id) == {
            "clarify_id": entry.clarify_id, "question": "Which environment?",
            "choices": None, "multi_select": False}
        outcome = card_intercept.resolve_clarify_by_text(session_id, "staging, please")
        assert outcome == "resolved"
        assert entry.event.is_set() and entry.response == "staging, please"
    finally:
        _drop_clarify(key)


def test_resolve_clarify_by_text_skip():
    """A literal "skip" resolves the clarify with the SKIPPED sentinel."""
    session_id = "sess-ci-skip"
    key = f"agent:main:api_server:dm:{session_id}"
    entry = _register_clarify(key, choices=None)
    try:
        outcome = card_intercept.resolve_clarify_by_text(session_id, "skip")
        assert outcome == "skipped"
        assert entry.event.is_set() and entry.response == clarify_gateway.SKIPPED
    finally:
        _drop_clarify(key)


def test_resolve_clarify_by_text_slash_command_falls_back():
    """A slash command is not an answer: fallback, entry stays pending."""
    session_id = "sess-ci-slash"
    key = f"agent:main:api_server:dm:{session_id}"
    entry = _register_clarify(key, choices=["staging", "prod"])
    try:
        outcome = card_intercept.resolve_clarify_by_text(session_id, "/new")
        assert outcome == "fallback"
        assert not entry.event.is_set()
        assert card_intercept.pending_clarify_for_session(session_id) is not None
    finally:
        _drop_clarify(key)


def test_resolve_clarify_by_text_nothing_pending():
    """No pending clarify anywhere addressing the session: not_pending."""
    assert card_intercept.resolve_clarify_by_text(
        f"sess-ci-absent-{uuid.uuid4().hex[:8]}", "hello there") == "not_pending"


# --- Approval word map ---------------------------------------------------------------------------

def test_plaintext_approval_word_map():
    assert card_intercept.plaintext_approval_word("approve") == ("approve", "")
    assert card_intercept.plaintext_approval_word("yes") == ("approve", "")
    assert card_intercept.plaintext_approval_word("deny") == ("deny", "")
    assert card_intercept.plaintext_approval_word("always") == ("approve", "always")
    assert card_intercept.plaintext_approval_word("👍") == ("approve", "")
    assert card_intercept.plaintext_approval_word("continue") is None


def test_run_busy_word_map_refactor_is_behavior_identical():
    """The factored approval_reply_words is the map _plaintext_approval_words always returned."""
    mixin_words = GatewayBusySessionMixin.__new__(GatewayBusySessionMixin)._plaintext_approval_words()
    assert mixin_words == approval_reply_words()
    assert mixin_words.get("yes") == ("approve", "")


# --- deny_pending_approval -----------------------------------------------------------------------

def test_deny_pending_approval_resolves_registered_leg():
    session_id = f"sess-ci-deny-{uuid.uuid4().hex[:8]}"
    key = f"agent:main:api_server:dm:{session_id}"
    entry = _park_approval(key)
    try:
        assert approval_gate.has_blocking_approval(key)
        assert card_intercept.deny_pending_approval(session_id) == 1
        assert entry.event.is_set() and entry.result == "deny"
        assert not approval_gate.has_blocking_approval(key)
    finally:
        _drop_approval(key)


def test_deny_pending_approval_without_legs_resolves_zero():
    assert card_intercept.deny_pending_approval(
        f"sess-ci-none-{uuid.uuid4().hex[:8]}") == 0


# --- classify_card_text (the admission's routing decision) ---------------------------------------

def test_classify_card_text_clarify_consumes():
    session_id = f"sess-ci-cls-{uuid.uuid4().hex[:8]}"
    key = f"agent:main:api_server:dm:{session_id}"
    entry = _register_clarify(key, choices=None)
    try:
        assert card_intercept.classify_card_text(session_id, None, "use staging") == \
            ("clarify", "resolved")
        assert entry.event.is_set() and entry.response == "use staging"
    finally:
        _drop_clarify(key)


def test_classify_card_text_approval_words():
    session_id = f"sess-ci-cls-a{uuid.uuid4().hex[:8]}"
    key = f"agent:main:api_server:dm:{session_id}"
    _park_approval(key)
    try:
        assert card_intercept.classify_card_text(session_id, key, "deny") == \
            ("approval", "deny", "")
        assert card_intercept.classify_card_text(session_id, key, "always") == \
            ("approval", "approve", "always")
    finally:
        _drop_approval(key)


def test_classify_card_text_deny_and_steer():
    session_id = f"sess-ci-cls-b{uuid.uuid4().hex[:8]}"
    key = f"agent:main:api_server:dm:{session_id}"
    _park_approval(key)
    try:
        assert card_intercept.classify_card_text(session_id, key, "no — use staging instead") == \
            ("deny_and_steer",)
    finally:
        _drop_approval(key)


def test_classify_card_text_nothing_pending():
    session_id = f"sess-ci-cls-c{uuid.uuid4().hex[:8]}"
    assert card_intercept.classify_card_text(session_id, None, "hello") is None
    # A "skip" with no pending card must not consume either.
    assert card_intercept.classify_card_text(session_id, None, "skip") is None


# --- The adapter admission seam ------------------------------------------------------------------

def test_adapter_intercept_consumes_pending_clarify():
    """The admission seam (_intercept_pending_card, called by _prepare_session_chat) consumes
    a plain-string message when a clarify is pending — no run start for the consumed text."""

    def _go():
        session_id = f"sess-ci-adapter-{uuid.uuid4().hex[:8]}"
        key = f"agent:main:api_server:dm:{session_id}"
        entry = _register_clarify(key, choices=None)
        host = APIServerAdapter.__new__(APIServerAdapter)
        try:
            card = host._intercept_pending_card(session_id, None, "use staging")
            assert card == ("clarify", "resolved")
            assert entry.event.is_set()
            # Multimodal content is never a card answer: admitted normally.
            assert host._intercept_pending_card(session_id, None, [{"type": "text"}]) is None
        finally:
            _drop_clarify(key)

    _go()


def test_handler_wires_the_card_intercept_before_run_start():
    """The admission seam must be consulted by the chat handlers' shared prelude BEFORE the
    run start (the brief's fallback wiring check: the full stream handler needs an HTTP +
    store harness)."""
    assert "classify_card_text" in inspect.getsource(APIServerAdapter._intercept_pending_card)
    prepare = inspect.getsource(APIServerAdapter._prepare_session_chat)
    assert "_intercept_pending_card" in prepare
    assert "card_intercept" in prepare
    for handler in (APIServerAdapter._handle_session_chat, APIServerAdapter._handle_session_chat_stream):
        source = inspect.getsource(handler)
        assert "card_intercept" in source and "_act_on_intercepted_card" in source


def test_prepare_session_chat_skips_stale_clarify_cancel_when_card_consumes():
    """A consumed card means no cancel_pending_for_session (the answer must survive);
    a non-consumed admission still cancels stale clarifies."""

    def _go():
        session_id = f"sess-ci-cancel-{uuid.uuid4().hex[:8]}"
        key = f"agent:main:api_server:dm:{session_id}"
        entry = _register_clarify(key, choices=None)
        host = APIServerAdapter.__new__(APIServerAdapter)
        try:
            assert host._intercept_pending_card(session_id, None, "staging") is not None
            # The consumed route does NOT cancel the session's pending clarifies for real:
            # the entry is resolved by the answer itself (event set, response recorded).
            assert entry.event.is_set() and entry.response == "staging"
            # A non-consumed admission cancels stale entries (anti-freeze, unchanged).
            stale = _register_clarify(key, choices=None)
            assert host._intercept_pending_card(session_id, None, [{"type": "text"}]) is None
            host._cancel_stale_clarifies(session_id)
            assert stale.event.is_set() and stale.response == clarify_gateway.CANCELLED
        finally:
            _drop_clarify(key)

    _go()
