"""Parent/child session nesting: create-with-parent, root-window listings, probe lineage, delete rules."""

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence.conversation.sessions import SessionLineageKind
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session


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
    app.router.add_post("/api/sessions", adapter._handle_create_session)
    app.router.add_get("/api/sessions/{session_id}", adapter._handle_get_session)
    app.router.add_delete("/api/sessions/{session_id}", adapter._handle_delete_session)
    return app


def _model_config(row: dict) -> dict:
    config = row.get("model_config")
    if isinstance(config, str):
        return json.loads(config) if config else {}
    return dict(config or {})


def _rows_by_id(payload: dict) -> dict:
    return {row["id"]: row for row in payload["data"]}


@pytest.mark.asyncio
async def test_create_with_parent_writes_nested_marker_and_response_fields(adapter, session_db):
    seed_session(session_db, "parent", "api_server")
    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions",
            json={"id": "child", "parent_session_id": "parent", "lineage_kind": "nested"},
        )
        assert resp.status == 201, await resp.text()
        payload = await resp.json()

    session = payload["session"]
    assert session["parent_session_id"] == "parent"
    assert session["lineage_kind"] == "nested"
    assert session["hidden"] is False
    row = session_row(session_db, "child")
    assert row["parent_session_id"] == "parent"
    assert _model_config(row) == {"_nested_from": "parent"}


@pytest.mark.asyncio
async def test_create_with_probe_parent_defaults_and_hidden_persist(adapter, session_db):
    seed_session(session_db, "parent", "api_server")
    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        defaulted = await cli.post(
            "/api/sessions",
            json={"id": "nested-default", "parent_session_id": "parent"},
        )
        assert defaulted.status == 201, await defaulted.text()
        probe = await cli.post(
            "/api/sessions",
            json={"id": "probe-child", "parent_session_id": "parent",
                  "lineage_kind": "probe", "hidden": True},
        )
        assert probe.status == 201, await probe.text()
        defaulted_session = (await defaulted.json())["session"]
        probe_session = (await probe.json())["session"]

    assert defaulted_session["lineage_kind"] == "nested"
    assert probe_session["lineage_kind"] == "probe"
    assert probe_session["hidden"] is True
    assert _model_config(session_row(session_db, "probe-child")) == {"_probe_from": "parent"}
    assert session_row(session_db, "probe-child")["hidden"] in (1, True)


@pytest.mark.asyncio
async def test_create_with_unknown_parent_is_rejected_and_creates_nothing(adapter, session_db):
    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(
            "/api/sessions",
            json={"id": "orphan", "parent_session_id": "missing"},
        )
        assert resp.status == 400
        payload = await resp.json()

    assert payload["error"]["code"] == "invalid_parent"
    assert session_row(session_db, "orphan") is None


@pytest.mark.asyncio
async def test_create_without_parent_is_unchanged(adapter, session_db):
    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/api/sessions", json={"id": "solo"})
        assert resp.status == 201, await resp.text()
        payload = await resp.json()

    session = payload["session"]
    assert session["parent_session_id"] is None
    assert session.get("lineage_kind") is None
    assert session["hidden"] is False
    row = session_row(session_db, "solo")
    assert row["parent_session_id"] is None
    assert _model_config(row) == {}


@pytest.mark.asyncio
async def test_default_list_hides_nested_and_probe_children_but_keeps_branch(adapter, session_db):
    seed_session(session_db, "root", "api_server")
    seed_session(
        session_db, "branch-child", "api_server",
        parent_session_id="root", lineage_kind=SessionLineageKind.BRANCH,
    )
    seed_session(
        session_db, "nested-child", "api_server",
        parent_session_id="root", lineage_kind=SessionLineageKind.NESTED,
    )
    seed_session(
        session_db, "probe-child", "api_server",
        parent_session_id="root", lineage_kind=SessionLineageKind.PROBE,
    )
    seed_session(
        session_db, "delegate-child", "api_server",
        parent_session_id="root", lineage_kind=SessionLineageKind.DELEGATE,
    )

    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.get("/api/sessions")
        assert resp.status == 200
        rows = _rows_by_id(await resp.json())

    assert {"root", "branch-child"} <= set(rows)
    assert not {"nested-child", "probe-child", "delegate-child"} & set(rows)


@pytest.mark.asyncio
async def test_include_children_window_selects_roots_and_attaches_children(adapter, session_db):
    for index in range(3):
        seed_session(session_db, f"root-{index}", "api_server")
        seed_session(
            session_db, f"child-{index}-a", "api_server",
            parent_session_id=f"root-{index}", lineage_kind=SessionLineageKind.NESTED,
        )
        seed_session(
            session_db, f"child-{index}-b", "api_server",
            parent_session_id=f"root-{index}", lineage_kind=SessionLineageKind.NESTED,
        )

    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.get("/api/sessions?include_children=true&limit=2")
        assert resp.status == 200, await resp.text()
        payload = await resp.json()
        more_resp = await cli.get("/api/sessions?include_children=true&limit=4")
        assert more_resp.status == 200
        more_payload = await more_resp.json()

    rows = payload["data"]
    roots = [row for row in rows if row["parent_session_id"] is None]
    assert len(roots) == 2
    assert payload["has_more"] is True
    # Each returned root's children ride after the window without counting against the limit.
    assert len(rows) == 2 + 4
    returned_ids = {row["id"] for row in rows}
    for root in roots:
        index = root["id"].split("-")[1]
        assert root["child_count"] == 2
        assert f"child-{index}-a" in returned_ids
        assert f"child-{index}-b" in returned_ids
    assert more_payload["has_more"] is False
    assert {row["id"] for row in more_payload["data"]} == {
        *(f"root-{i}" for i in range(3)),
        *(f"child-{i}-{suffix}" for i in range(3) for suffix in ("a", "b")),
    }


@pytest.mark.asyncio
async def test_child_count_counts_direct_children_regardless_of_hidden(adapter, session_db):
    seed_session(session_db, "root", "api_server")
    seed_session(
        session_db, "visible-child", "api_server",
        parent_session_id="root", lineage_kind=SessionLineageKind.NESTED,
    )
    seed_session(
        session_db, "hidden-child", "api_server",
        parent_session_id="root", lineage_kind=SessionLineageKind.PROBE, hidden=True,
    )

    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.get("/api/sessions")
        assert resp.status == 200
        rows = _rows_by_id(await resp.json())
        with_children = await cli.get("/api/sessions?include_children=true")
        assert with_children.status == 200
        with_children_rows = _rows_by_id(await with_children.json())

    assert rows["root"]["child_count"] == 2
    assert with_children_rows["root"]["child_count"] == 2


@pytest.mark.asyncio
async def test_delete_parent_keeps_durable_nested_child_and_deletes_probe_child(adapter, session_db):
    seed_session(session_db, "parent", "api_server")
    seed_session(
        session_db, "nested-child", "api_server",
        parent_session_id="parent", lineage_kind=SessionLineageKind.NESTED,
    )
    seed_session(
        session_db, "probe-child", "api_server",
        parent_session_id="parent", lineage_kind=SessionLineageKind.PROBE,
    )
    seed_session(
        session_db, "hidden-nested-child", "api_server",
        parent_session_id="parent", lineage_kind=SessionLineageKind.NESTED, hidden=True,
    )
    app = _create_session_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.delete("/api/sessions/parent")
        assert resp.status == 200, await resp.text()
        payload = await resp.json()

    assert payload["deleted"] is True
    assert session_row(session_db, "parent") is None
    durable = session_row(session_db, "nested-child")
    assert durable is not None
    assert durable["parent_session_id"] is None
    assert session_row(session_db, "probe-child") is None
    assert session_row(session_db, "hidden-nested-child") is None
