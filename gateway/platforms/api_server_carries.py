"""Carried patches for the api_server platform adapter (fork-only, upstream-tracking branch).

Split out of ``gateway/platforms/api_server.py`` so the adapter file stays within its
code-health FILE_LINES cap while the fork keeps its patches: the client-surface binding
(X-Hermes-Surface), the native /btw side-question route, and the reasoning-delta
coalescer for the session-chat SSE. Each piece is imported back by ``api_server.py``
with minimal wiring.
"""

from __future__ import annotations

import re
import threading
import time
from contextvars import ContextVar

from aiohttp import web

# Client surface (Mercury's X-Hermes-Surface header), strictly sanitized in the middleware
# before storage; read by the api_server admission so the agent's platform hint knows where
# it is speaking. Defaults "" (unknown) when the header is absent or fails the allow-list.
_api_request_surface: ContextVar[str] = ContextVar("api_server_request_surface", default="")

# Strict allow-list for the client surface before it reaches the (client-control-adjacent)
# system prompt: machine role token only — never prose, spaces, or newlines. Mirrors the
# session_api_turn._valid_surface re-validation (defense-in-depth).
_SURFACE_ALLOW_RE = re.compile(r"^[a-z0-9|_-]{0,64}$")


def _sanitize_surface_header(raw) -> str:
    if not isinstance(raw, str):
        return ""
    value = raw.strip().lower()
    return value if _SURFACE_ALLOW_RE.fullmatch(value) else ""


def make_surface_middleware():
    """Bind the client surface (X-Hermes-Surface) for ALL routes: the profile-prefix
    middleware covers only /p/<profile>/, so plain-route callers (Mercury) would otherwise
    leave _api_request_surface unset."""

    @web.middleware
    async def surface_middleware(request: web.Request, handler):
        surface_token = _api_request_surface.set(
            _sanitize_surface_header(request.headers.get("X-Hermes-Surface", "")))
        try:
            return await handler(request)
        finally:
            _api_request_surface.reset(surface_token)
    return surface_middleware


def _side_question_error(message: str, status: int, code: str) -> web.Response:
    """``/api/sessions/{id}/btw``'s one error envelope: the OpenAI-style shape ``_error_response``
    builds, with the route's own switchable ``side_question_*`` code."""
    from gateway.platforms.api_server import _error_response

    return _error_response(message, status, err_type="invalid_request_error" if status < 500 else "server_error",
                           code=code, headers={"Retry-After": "1"} if status == 503 else None)


async def handle_session_btw(host, request: web.Request) -> web.Response:
    """POST /api/sessions/{session_id}/btw — a side question over the session's context,
    answered inline: the TUI verb's machinery on the HTTP surface (never the FIFO, never the
    transcript — ``gateway/session_tui_side.py`` ``answer_session_side_question``). One error
    envelope: the OpenAI shape with a ``side_question_*`` code. ``host`` is the APIServerAdapter."""
    from persistence import AuthorityRefusal
    from gateway.session_tui_side import answer_session_side_question
    # No session authority on this deployment is unavailability, not an unknown session.
    authority = getattr(host.gateway_runner, "session_authority", None)
    if authority is None:
        return _side_question_error("No session authority on this deployment", 503,
                                    "side_question_unavailable")
    # Same concurrency cap the chat route answers to before doing any work.
    limited = host._concurrency_limited_response()
    if limited is not None:
        return limited
    session_id = request.match_info["session_id"]
    # Existence is the STORE's truth, chat-route semantics (``_get_existing_session_or_404``):
    # a store-present session that is not live is valid and takes the one-shot path.
    _session, err = await host._get_existing_session_or_404(session_id)
    if err is not None:
        if err.status == 404:
            return _side_question_error(f"Session not found: {session_id}", 404,
                                        "side_question_unknown_session")
        return _side_question_error("Session database unavailable", 503, "side_question_unavailable")
    body, err = await host._read_json_body(request)
    text = body.get("text") if not err else None
    if err is not None or not isinstance(text, str) or not text.strip():
        return _side_question_error("text must be a non-empty string", 400, "side_question_invalid_text")
    try:
        answer = await answer_session_side_question(authority, session_id, text)
    except AuthorityRefusal as exc:  # admission closed (drain) or another pre-work refusal
        return _side_question_error(str(exc), 503, "side_question_unavailable")
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("Side question failed for session %s", session_id, exc_info=True)
        return _side_question_error(f"Side question failed: {exc}", 502, "side_question_failed")
    return web.json_response({"answer": answer, "kind": "side_question"})


class ReasoningCoalescer:
    """Buffer + coalesce reasoning deltas before they reach the wire of the session-chat SSE:
    every frame joins the replayable run stream (GET /v1/runs/{id}/events), so per-token
    emission would inflate replay in proportion to reasoning tokens (a 23k-token reasoning
    turn would otherwise become 23k frames). Flushes on 256 buffered chars or 250ms, and on
    every answer-delta (ordering barrier: reasoning precedes answer text)."""

    def __init__(self, enqueue, message_id: str):
        self._enqueue = enqueue
        self._message_id = message_id
        self._buf: list[str] = []
        self._lock = threading.Lock()
        self._t0: float | None = None

    def on_delta(self, delta: str) -> None:
        """``reasoning_callback`` for ``_run_agent`` when the surface's display gate enables reasoning."""
        if not isinstance(delta, str) or not delta:
            return
        with self._lock:
            if self._t0 is None:
                self._t0 = time.monotonic()
            self._buf.append(delta)
            buffered = sum(len(x) for x in self._buf)
            due = buffered >= 256 or (time.monotonic() - self._t0) >= 0.25
        if due:
            self.flush()

    def flush(self) -> None:
        """Emit buffered reasoning as one coalesced frame; safe to call at any barrier."""
        with self._lock:
            text = "".join(self._buf)
            self._buf.clear()
            self._t0 = None
        if text:
            self._enqueue("tool.progress", {"message_id": self._message_id,
                                            "tool_name": "_thinking",
                                            "delta": text})


async def reasoning_display_kw(coalescer: ReasoningCoalescer) -> dict:
    """``_run_agent`` kwargs enabling reasoning streaming only when this surface's display
    gate says so. display.show_reasoning is the sole authority (regression #121524 keeps it
    independent of display.tool_progress); the fallback is {} so an unconfigured gateway is
    unchanged. Config I/O runs off-loop; an unreadable config is logged with its traceback
    and the gate stays off (deliberate fail-open boundary: never break the SSE turn)."""
    import asyncio
    import logging

    # Resolve through api_server's module attribute so tests patch the same seam
    # (patch.object(api_mod, "resolve_display_setting", ...)) the inline block used.
    from gateway.platforms.api_server import resolve_display_setting
    from hermes_cli.config import load_config

    try:
        show = resolve_display_setting(
            await asyncio.to_thread(load_config), "api_server", "show_reasoning", False)
    except Exception as err:
        logging.getLogger(__name__).warning("show_reasoning display gate unreadable: %s", err, exc_info=True)
        show = False
    return {"reasoning_callback": coalescer.on_delta} if show else {}
