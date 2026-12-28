"""GET /api/sessions rows carry derived pending-card and change-stats facts."""

import json
import uuid

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from approval import clarify_gateway
from approval import gate as approval_gate
from approval.gateway_wait import _ApprovalEntry
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def session_db(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path))
    api_store(db)
    try:
        yield db
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()


@pytest.fixture
def adapter(session_db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._home_stores[str(get_hermes_home())] = session_db
    return adapter


def _create_session_app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app.router.add_get("/api/sessions", adapter._handle_list_sessions)
    return app


def _session_key(session_id: str) -> str:
    return f"agent:main:api_server:dm:{session_id}"


def _park_approval(session_key: str, data: dict):
    entry = _ApprovalEntry(data)
    approval_gate._gateway_queues.setdefault(session_key, []).append(entry)
    return entry


def _drop_approval(session_key: str) -> None:
    queue = approval_gate._gateway_queues.pop(session_key, None)
    for entry in queue or []:
        if not entry.event.is_set():
            entry.result = "deny"
            entry.event.set()


def _drop_clarify(session_key: str) -> None:
    clarify_gateway.clear_session(session_key)


def _rows_by_id(payload: dict) -> dict:
    return {row["id"]: row for row in payload["data"]}


@pytest.mark.asyncio
async def test_list_sessions_reports_change_stats(adapter, session_db):
    sid = seed_session(session_db, "edit-session", "api_server")
    patch_result = {
        "success": True,
        "files_modified": ["/tmp/a.txt"],
        "diff": "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-old\n+new1\n+new2\n+new3\n",
    }
    write_result = {
        "success": True,
        "files_modified": ["/tmp/b.txt"],
    }
    seed_messages(
        session_db,
        sid,
        {"role": "user", "content": "please edit files"},
        {"role": "tool", "tool_name": "patch", "content": json.dumps(patch_result)},
        {"role": "tool", "tool_name": "write_file", "content": json.dumps(write_result)},
        {"role": "assistant", "content": "done"},
    )
    plain_id = seed_session(session_db, "plain-session", "api_server")
    seed_messages(
        session_db,
        plain_id,
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    )

    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.get("/api/sessions")
        assert resp.status == 200
        rows = _rows_by_id(await resp.json())

    assert rows[sid]["changes"] == {"files": 2, "added": 3, "removed": 1}
    assert "changes" not in rows[plain_id]


@pytest.mark.asyncio
async def test_list_sessions_ignores_unreadable_or_failed_edits(adapter, session_db):
    sid = seed_session(session_db, "bad-edits-session", "api_server")
    seed_messages(
        session_db,
        sid,
        {"role": "user", "content": "edit things"},
        {"role": "tool", "tool_name": "patch", "content": "not valid json at all"},
        {
            "role": "tool",
            "tool_name": "patch",
            "content": json.dumps(
                {"success": False, "files_modified": ["/tmp/c.txt"], "diff": "+new\n"}
            ),
        },
        {"role": "assistant", "content": "failed"},
    )

    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.get("/api/sessions")
        assert resp.status == 200
        rows = _rows_by_id(await resp.json())

    assert rows[sid].get("changes") is None


@pytest.mark.asyncio
async def test_list_sessions_reports_pending_approval(adapter, session_db):
    sid = seed_session(session_db, "approval-session", "api_server")
    key = _session_key(sid)
    _park_approval(key, {"command": "echo hi", "request_id": "req-1"})
    try:
        app = _create_session_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/api/sessions")
            assert resp.status == 200
            rows = _rows_by_id(await resp.json())
            assert rows[sid]["pending"] == {
                "kind": "approval",
                "text": "echo hi",
                "request_id": "req-1",
            }
            _drop_approval(key)
            resp2 = await cli.get("/api/sessions")
            assert resp2.status == 200
            rows2 = _rows_by_id(await resp2.json())
            assert rows2[sid].get("pending") is None
    finally:
        _drop_approval(key)


@pytest.mark.asyncio
async def test_list_sessions_reports_pending_clarify(adapter, session_db):
    sid = seed_session(session_db, "clarify-session", "api_server")
    key = _session_key(sid)
    clarify_id = f"clr_{uuid.uuid4().hex}"
    clarify_gateway.register(
        clarify_id, key, "Which environment?", None, authority={}
    )
    try:
        app = _create_session_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/api/sessions")
            assert resp.status == 200
            rows = _rows_by_id(await resp.json())
            pending = rows[sid]["pending"]
            assert pending["kind"] == "clarify"
            assert pending["text"] == "Which environment?"
            assert pending["clarify_id"] == clarify_id
    finally:
        _drop_clarify(key)


@pytest.mark.asyncio
async def test_list_sessions_reports_pending_approval_under_run_id(adapter, session_db):
    """A live session chat/stream parks its approval under the RUN id, not the session key."""
    import time
    sid = seed_session(session_db, "approval-run-id-session", "api_server")
    run_id = f"run_{uuid.uuid4().hex}"
    adapter._run_approval_sessions[run_id] = run_id
    adapter._run_statuses[run_id] = {
        "session_id": sid, "status": "waiting_for_approval", "created_at": time.time(),
    }
    _park_approval(run_id, {"command": "pkill -9 -f nothing", "request_id": "req-run-1"})
    try:
        app = _create_session_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/api/sessions")
            assert resp.status == 200
            rows = _rows_by_id(await resp.json())
            assert rows[sid]["pending"] == {
                "kind": "approval", "text": "pkill -9 -f nothing", "request_id": "req-run-1",
            }
            _drop_approval(run_id)
            resp2 = await cli.get("/api/sessions")
            assert resp2.status == 200
            rows2 = _rows_by_id(await resp2.json())
            assert rows2[sid].get("pending") is None
    finally:
        _drop_approval(run_id)
        adapter._run_approval_sessions.pop(run_id, None)
        adapter._run_statuses.pop(run_id, None)
