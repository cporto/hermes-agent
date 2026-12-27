"""Derived facts for GET /api/sessions rows: pending card and edit change stats.

These are read-only projections over in-memory card registries and the recorded tool
results, used by the Mercury sidebar row (approval strip and diff stats). They never
mutate or resolve approval/clarify state.
"""

from __future__ import annotations

import json
from typing import Any, Iterable


def pending_card(session_id: str, *, _adapter: Any = None) -> dict | None:
    """The interactive card the session is blocked on, or None."""
    if not session_id:
        return None
    from gateway.platforms import api_server_card_intercept as _card
    from approval.gate import get_pending_gateway_approval

    for rkey, _strict in _card.approval_resolve_legs(session_id, None, _adapter=_adapter):
        data = get_pending_gateway_approval(rkey)
        if not data:
            continue
        from gateway.run import _redact_approval_command

        raw_text = data.get("command") or data.get("description") or "approval requested"
        row: dict[str, Any] = {
            "kind": "approval",
            "text": _redact_approval_command(str(raw_text)),
        }
        if data.get("request_id"):
            row["request_id"] = str(data["request_id"])
        return row

    clarify = _card.pending_clarify_for_session(session_id)
    if clarify:
        return {
            "kind": "clarify",
            "text": str(clarify.get("question") or ""),
            "clarify_id": clarify.get("clarify_id"),
        }
    return None


def change_stats(store: Any, session_ids: Iterable[str]) -> dict[str, dict[str, int]]:
    """Per-session edit tally from recorded patch/write_file tool results, absent when no files touched."""
    from persistence.conversation.messages import TranscriptRead, TranscriptView

    request = TranscriptRead(
        view=TranscriptView.ACTIVE,
        tool_preview_chars=120,
        extra_whole_tool_names=frozenset({"patch", "write_file"}),
    )
    stats: dict[str, dict[str, int]] = {}
    for sid in session_ids:
        if not sid:
            continue
        try:
            rows = store.messages.read_transcript(sid, request)
        except Exception:
            continue
        seen_uids: set[str] = set()
        files: set[str] = set()
        added = 0
        removed = 0
        for row in rows:
            if row.role != "tool" or row.tool_name not in ("patch", "write_file"):
                continue
            if row.message_uid:
                if row.message_uid in seen_uids:
                    continue
                seen_uids.add(row.message_uid)
            content = row.content
            if not isinstance(content, str) or not content.strip().startswith("{"):
                continue
            try:
                payload = json.loads(content, strict=False)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get("success") is False:
                continue
            modified = payload.get("files_modified")
            if isinstance(modified, (list, tuple)):
                files.update(item for item in modified if isinstance(item, str))
            diff = payload.get("diff")
            if isinstance(diff, str):
                for line in diff.splitlines():
                    if line.startswith("+++") or line.startswith("---"):
                        continue
                    if line.startswith("+"):
                        added += 1
                    elif line.startswith("-"):
                        removed += 1
        if files:
            stats[sid] = {"files": len(files), "added": added, "removed": removed}
    return stats
