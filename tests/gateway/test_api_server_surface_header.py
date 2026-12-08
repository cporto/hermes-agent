"""The X-Hermes-Surface middleware binds the client surface for ALL api_server routes.

The profile-prefix middleware only covers /p/<profile>/ paths; Mercury talks to the plain
routes, so surface binding must happen on every request.
"""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.platforms.api_server_carries import (
    _api_request_surface,
    _sanitize_surface_header,
)


async def _probe_app():
    """A bare app with only the surface middleware and a handler that echoes the ContextVar."""
    from gateway.platforms.api_server import APIServerAdapter
    middleware = APIServerAdapter._make_surface_middleware(object.__new__(APIServerAdapter))

    async def probe(request: web.Request) -> web.Response:
        return web.json_response({"surface": _api_request_surface.get()})

    app = web.Application(middlewares=[middleware])
    app.router.add_get("/probe", probe)
    return app


@pytest.mark.asyncio
async def test_surface_header_bound_inside_request_and_reset_after():
    app = await _probe_app()
    async with TestClient(TestServer(app)) as client:
        resp = await client.get(
            "/probe", headers={"X-Hermes-Surface": "webkit|mac-pwa|browser|mouse|gfm"})
        assert resp.status == 200
        assert (await resp.json())["surface"] == "webkit|mac-pwa|browser|mouse|gfm"
    # Outside the request the ContextVar is back to its unset default.
    assert _api_request_surface.get() == ""


@pytest.mark.asyncio
async def test_missing_surface_header_defaults_to_empty():
    app = await _probe_app()
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/probe")
        assert resp.status == 200
        assert (await resp.json())["surface"] == ""


@pytest.mark.asyncio
async def test_junk_surface_header_is_sanitized():
    app = await _probe_app()
    async with TestClient(TestServer(app)) as client:
        # Newline-bearing values cannot ride an aiohttp client request (the client
        # rejects control characters before they reach the middleware), so the junk
        # cases here are over-long and space/prose-bearing values.
        for raw in ("evil header with spaces", "x" * 100, "Webkit|MAC-PWA"):
            resp = await client.get("/probe", headers={"X-Hermes-Surface": raw})
            assert resp.status == 200
            assert (await resp.json())["surface"] == _sanitize_surface_header(raw)
