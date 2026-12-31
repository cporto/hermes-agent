"""Recovery when the shared cua-driver daemon dies mid-session and the `mcp` proxy's hard-coded
/Applications/CuaDriver.app relaunch fails (that path is intentionally absent on this host)."""

import threading
from typing import Any, cast

import pytest

from tools.computer_use import cua_backend_daemon, cua_backend_driver
from tools.computer_use.cua_backend_session import _CuaDriverSession

RELAUNCH_MSG = (
    "reconnecting to daemon: launching `/Applications/CuaDriver.app` exited Some(1). "
    "Check that CuaDriver is installed at that path, then run `cua-driver permissions grant`."
)
PINNED_BIN = "/opt/pinned/cua-driver"


def _make_session(bridge):
    session = cast(Any, _CuaDriverSession.__new__(_CuaDriverSession))
    session._bridge = bridge
    session._session = object()
    session._lock = threading.Lock()
    session._started = True
    session._capabilities = {}
    session._ready_event = None
    session._shutdown_event = None
    session._lifecycle_future = None
    session._setup_error = None
    session._declared_session_id = None
    session._call_tool_async = lambda name, args: ("call", name, args)
    session._stop_lifecycle_locked = lambda: None
    session._start_lifecycle_locked = lambda: None
    session._timeout_suspect = False
    session._daemon_restarts = 0
    return session


class FakeBridge:
    def __init__(self, effects):
        self.calls = []
        self.effects = list(effects)

    def run(self, value, timeout=None):
        self.calls.append((value, timeout))
        effect = self.effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


def _patch_daemon(monkeypatch, restart_result=""):
    starts = []
    monkeypatch.setattr(cua_backend_driver, "resolve_cua_driver_cmd", lambda *a, **kw: PINNED_BIN)
    monkeypatch.setattr(
        cua_backend_daemon,
        "start_standard_daemon",
        lambda driver_cmd: starts.append(driver_cmd) or restart_result,
    )
    return starts


def test_daemon_relaunch_error_on_read_restarts_and_retries_once(monkeypatch):
    starts = _patch_daemon(monkeypatch)
    bridge = FakeBridge([RuntimeError(RELAUNCH_MSG), {"isError": False, "data": "ok"}])
    session = _make_session(bridge)

    result = session.call_tool("list_windows", {})

    assert result == {"isError": False, "data": "ok"}
    assert starts == [PINNED_BIN]
    assert len(bridge.calls) == 2
    assert session._daemon_restarts == 1


def test_daemon_relaunch_error_on_mutation_restarts_without_replay(monkeypatch):
    starts = _patch_daemon(monkeypatch)
    bridge = FakeBridge([RuntimeError(RELAUNCH_MSG)])
    session = _make_session(bridge)

    result = session.call_tool("click", {"x": 1, "y": 2})

    assert len(bridge.calls) == 1
    assert starts == [PINNED_BIN]
    assert result["isError"] is True
    assert result["structuredContent"]["code"] == "daemon_restarted"
    assert "NOT dispatched" in result["data"]
    assert result["structuredContent"]["next_step"] == "reissue_action"


def test_daemon_relaunch_unrelated_error_is_not_treated_as_daemon_death(monkeypatch):
    starts = _patch_daemon(monkeypatch)
    bridge = FakeBridge([RuntimeError("boom")])
    session = _make_session(bridge)

    with pytest.raises(RuntimeError, match="boom"):
        session.call_tool("list_windows", {})

    assert starts == []
    assert len(bridge.calls) == 1


def test_daemon_relaunch_restart_failure_surfaces_without_retry(monkeypatch):
    starts = _patch_daemon(monkeypatch, restart_result="daemon binary exited 1")
    bridge = FakeBridge([RuntimeError(RELAUNCH_MSG)])
    session = _make_session(bridge)

    result = session.call_tool("list_windows", {})

    assert starts == [PINNED_BIN]
    assert len(bridge.calls) == 1
    assert result["isError"] is True
    assert result["structuredContent"]["code"] == "daemon_restart_failed"
    assert "daemon binary exited 1" in result["data"]
    assert session._daemon_restarts == 0


def test_daemon_relaunch_restart_cap_surfaces_daemon_unavailable(monkeypatch):
    starts = _patch_daemon(monkeypatch)
    bridge = FakeBridge([RuntimeError(RELAUNCH_MSG)])
    session = _make_session(bridge)
    session._daemon_restarts = 3

    result = session.call_tool("list_windows", {})

    assert starts == []
    assert len(bridge.calls) == 1
    assert result["isError"] is True
    assert result["structuredContent"]["code"] == "daemon_unavailable"
    assert session._daemon_restarts == 3


def test_daemon_relaunch_result_form_error_recovers_read(monkeypatch):
    starts = _patch_daemon(monkeypatch)
    error_result = {
        "isError": True,
        "structuredContent": {
            "message": "reconnecting to daemon: launching `/Applications/CuaDriver.app` exited Some(1)"
        },
    }
    bridge = FakeBridge([error_result, {"isError": False, "data": "ok"}])
    session = _make_session(bridge)

    result = session.call_tool("list_windows", {})

    assert result == {"isError": False, "data": "ok"}
    assert starts == [PINNED_BIN]
    assert len(bridge.calls) == 2
    assert session._daemon_restarts == 1
