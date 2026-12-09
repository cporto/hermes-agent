"""Typed chat-text interception for api_server sessions holding a pending card.

On the messaging surfaces a typed reply to a pending clarify (``gateway/run_inbound.py``
``_hm_clarify_reply``) or a bare approval word while blocked (``gateway/run_busy.py``
``_route_plaintext_approval_while_busy``) resolves the card instead of queueing a turn.
The api_server session chat admission (``_prepare_session_chat``) bypassed all of it, so a
message typed into the Mercury PWA while a clarify/approval card held the session started
a SECOND concurrent run behind the blocked one. This module wraps the same
``approval.clarify_gateway`` / ``approval.gate`` primitives for that surface — wrappers
only; the approval/clarify semantics stay owned by those modules.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Outcomes of ``resolve_clarify_by_text``.
OUTCOME_RESOLVED = "resolved"
OUTCOME_SKIPPED = "skipped"
OUTCOME_NOT_PENDING = "not_pending"
OUTCOME_FALLBACK = "fallback"


def pending_clarify_for_session(session_id: str) -> Optional[dict[str, Any]]:
    """The first pending clarify entry across every session key addressing ``session_id``
    (bare id and ``:dm:`` variants), as a plain dict — None when none is pending."""
    from approval import clarify_gateway
    for key in clarify_gateway.find_session_keys_for_session_id(session_id):
        entry = clarify_gateway.get_pending_for_session(key, include_choice_prompts=True)
        if entry is None:
            continue
        return {"clarify_id": entry.clarify_id, "question": entry.question,
                "choices": entry.choices, "multi_select": entry.multi_select}
    return None


def resolve_clarify_by_text(session_id: str, text: str) -> str:
    """Resolve a pending clarify with typed text, mirroring ``_hm_clarify_reply``:
    free text answers open-ended/"Other" prompts, numeric picks and exact labels answer
    choice prompts, "skip" records the skipped sentinel. Returns ``resolved`` /
    ``skipped`` / ``not_pending``, or ``fallback`` when the caller must admit the message
    normally: empty text, a slash command (the user wanted a command, not an answer), or
    a non-resolving reply (prose at a native choice prompt). ``fallback`` never mutates
    the pending entry."""
    from approval import clarify_gateway
    stripped = (text or "").strip()
    if not stripped or stripped.startswith("/"):
        return OUTCOME_FALLBACK
    seen_pending = False
    for key in clarify_gateway.find_session_keys_for_session_id(session_id):
        entry = clarify_gateway.get_pending_for_session(key, include_choice_prompts=True)
        if entry is None:
            continue
        seen_pending = True
        outcome = clarify_gateway.attempt_text_response(entry.clarify_id, stripped)
        if outcome == clarify_gateway.TEXT_RESOLVED:
            logger.info(
                "Gateway intercepted clarify text response (session=%s, id=%s)",
                key, entry.clarify_id,
            )
            return OUTCOME_SKIPPED if entry.response == clarify_gateway.SKIPPED else OUTCOME_RESOLVED
    return OUTCOME_FALLBACK if seen_pending else OUTCOME_NOT_PENDING


def pending_approval_for_session(session_key: str) -> bool:
    """Thin wrapper over ``approval.gate.has_blocking_approval``."""
    from approval.gate import has_blocking_approval
    return bool(session_key) and has_blocking_approval(session_key)


def plaintext_approval_word(text: str) -> Optional[tuple[str, str]]:
    """The canonical bare-word approval map's ``(verb, args)`` for *text* ("approve"/"deny"
    verbs, "" / "session" / "always" args), None when the text is not one."""
    from gateway.run_busy import approval_reply_words
    return approval_reply_words().get((text or "").strip().lower())


def approval_resolve_legs(session_id: str, gateway_session_key: Optional[str] = None, *,
                          _adapter: Any = None) -> list[tuple[str, bool]]:
    """The ``(park_key, request_id_is_strict)`` legs a session-scoped approval resolution
    tries, in the POST /api/sessions/{session_id}/approval handler's ordering: run-scoped
    legs (newest active run first, FIFO) then session-scoped legs (the producer's actual
    queue keys for this session plus the declared key, strict request_id)."""
    legs: list[tuple[str, bool]] = []
    if _adapter is not None:
        from gateway.platforms.api_server_run_idempotency import TERMINAL_STATUSES
        run_ids = []
        for run_id, status in _adapter._run_statuses.items():
            if status.get("session_id") != session_id:
                continue
            if status.get("status") in TERMINAL_STATUSES:
                continue
            run_ids.append((status.get("created_at") or 0.0, run_id))
        run_ids.sort(reverse=True)
        legs = [(_adapter._run_approval_sessions.get(rid) or rid, False) for _, rid in run_ids]
    session_key = (gateway_session_key or "").strip() or session_id or ""
    session_legs: list[tuple[str, bool]] = []
    from approval.gate import gateway_queue_keys
    for qk in gateway_queue_keys():
        if qk == session_key or (session_id and qk.endswith(":dm:" + session_id)):
            if qk not in [k for k, _ in session_legs]:
                session_legs.append((qk, True))
    if session_key and not any(k == session_key for k, _ in session_legs):
        session_legs.append((session_key, True))
    return legs + [leg for leg in session_legs if not any(k == leg[0] for k, _ in legs)]


def resolve_pending_approval(session_id: str, gateway_session_key: Optional[str], choice: str, *,
                             _adapter: Any = None, resolve_all: bool = False,
                             reason: Optional[str] = None,
                             request_id: Optional[str] = None) -> int:
    """Resolve pending approval legs for the session via ``approval.gate.resolve_gateway_approval``
    over ``approval_resolve_legs``' ordering; run-scoped legs resolve FIFO, session-scoped ones
    strictly by *request_id*. Returns the number resolved (stops at the first resolving leg)."""
    from approval.gate import resolve_gateway_approval
    resolved = 0
    for rkey, strict_rid in approval_resolve_legs(session_id, gateway_session_key, _adapter=_adapter):
        try:
            n = resolve_gateway_approval(
                rkey, choice, resolve_all=resolve_all, reason=reason,
                request_id=(request_id if strict_rid else None))
        except Exception:
            logger.debug("approval resolve failed for key %s", rkey, exc_info=True)
            n = 0
        resolved += n
        if resolved > 0:
            break
    return resolved


def deny_pending_approval(session_id: str, gateway_session_key: Optional[str] = None, *,
                          _adapter: Any = None) -> int:
    """Deny every pending approval leg for the session (choice "deny", ``resolve_all`` within
    the resolving leg, mirroring the POST /api/sessions/{session_id}/approval handler);
    returns the number resolved. Does NOT reinvent the resolution — same primitive, same legs."""
    return resolve_pending_approval(session_id, gateway_session_key, "deny",
                                    _adapter=_adapter, resolve_all=True)


def classify_card_text(session_id: str, gateway_session_key: Optional[str], text: str, *,
                       _adapter: Any = None) -> Optional[tuple]:
    """What a typed chat message must do while a card holds the session, in the admission's
    routing order:

    - ``("clarify", outcome)`` — a pending clarify exists and *text* resolved it (the
      resolution already happened; ``outcome`` is ``resolved`` / ``skipped``).
    - ``("approval", verb, args)`` — an approval blocks a session leg and *text* is a bare
      approval word ("approve" with "" / "session" / "always" args, or "deny").
    - ``("deny_and_steer",)`` — an approval blocks the session and *text* is anything else:
      deny the pending approval, then admit the text as a steer to the still-running turn.
    - ``None`` — nothing pending (or a non-resolving clarify): admit normally.

    ``_adapter`` (the APIServerAdapter) widens the approval check to the run-scoped legs
    its run registry knows about."""
    clarify_outcome = resolve_clarify_by_text(session_id, text)
    if clarify_outcome in (OUTCOME_RESOLVED, OUTCOME_SKIPPED):
        return ("clarify", clarify_outcome)
    from approval.gate import has_blocking_approval
    pending_leg = next(
        (key for key, _ in approval_resolve_legs(session_id, gateway_session_key, _adapter=_adapter)
         if has_blocking_approval(key)), None)
    if pending_leg is None:
        return None
    word = plaintext_approval_word(text)
    if word is not None:
        return ("approval", word[0], word[1])
    return ("deny_and_steer",)
