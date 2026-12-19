"""Regression tests for the `settle` parameter on input actions.

`settle` lets one computer_use call do "act, wait N seconds" instead of burning a
model round trip on `computer_use(action="wait", seconds=N)`. The wait is a
Hermes-side sleep after the driver call: the live cua-driver's `post_action_wait`
is an enum ("default" | "none"), not seconds, so nothing may be sent to the
driver. Omitted or 0 means no sleep and no driver-arg change. Invalid values are
refused before any driver call.

Stdlib + pytest only. No live cua-driver, no network.
"""

from __future__ import annotations

from typing import Any, Optional


class _FakeSession:
    """Minimal cua-driver session stub recording every tool call."""

    def __init__(self):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.last_args: dict[str, Any] = {}

    def call_tool(self, name: str, args: dict[str, Any], timeout: float = 30.0):
        self.last_args = dict(args)
        self.calls.append((name, dict(args)))
        return {"isError": False, "data": {"message": "ok"}, "structuredContent": None}

    def supports_capability(self, capability: str, tool: Optional[str] = None) -> bool:
        return False

    def supports_input_property(self, tool: str, property_name: str) -> bool:
        return False

    def _has_tool(self, name: str) -> bool:
        return name == "bring_to_front"


def _make_backend(session: _FakeSession):
    from tools.computer_use.cua_backend import CuaDriverBackend
    be = CuaDriverBackend.__new__(CuaDriverBackend)
    be._session = session               # type: ignore[attr-defined]
    be._session_id = "test-run"          # type: ignore[attr-defined]
    be._snapshot_tokens = {}             # type: ignore[attr-defined]
    be._active_pid = 4242                # type: ignore[attr-defined]
    be._active_window_id = 7             # type: ignore[attr-defined]
    return be


def _spy_sleep(monkeypatch):
    """Record every sleep the input mixin performs, without waiting."""
    import tools.computer_use.cua_backend_input as mod
    slept: list[float] = []
    monkeypatch.setattr(mod.time, "sleep", lambda s: slept.append(s))
    return slept


def test_click_settle_sleeps_after_the_driver_call(monkeypatch):
    slept = _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=0.5)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["click"]
    assert slept == [0.5]


def test_settle_is_never_sent_to_the_driver(monkeypatch):
    """post_action_wait is an enum on the live driver — seconds must never be forwarded."""
    _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    be.click(element=3, settle=0.5)
    assert "post_action_wait" not in sess.calls[0][1]


def test_click_without_settle_does_not_sleep(monkeypatch):
    slept = _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3)
    assert res.ok is True
    assert slept == []
    assert "post_action_wait" not in sess.calls[0][1]


def test_click_settle_zero_does_not_sleep(monkeypatch):
    slept = _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=0)
    assert res.ok is True
    assert slept == []


def test_click_negative_settle_refused_without_driver_call(monkeypatch):
    slept = _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=-1)
    assert res.ok is False
    assert res.code == "bad_settle"
    assert sess.calls == []
    assert slept == []


def test_click_nan_settle_refused_without_driver_call(monkeypatch):
    _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=float("nan"))
    assert res.ok is False
    assert res.code == "bad_settle"
    assert sess.calls == []


def test_click_inf_settle_refused_without_driver_call(monkeypatch):
    _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=float("inf"))
    assert res.ok is False
    assert res.code == "bad_settle"
    assert sess.calls == []


def test_click_settle_over_max_refused_without_driver_call(monkeypatch):
    _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=10.5)
    assert res.ok is False
    assert res.code == "bad_settle"
    assert sess.calls == []


def test_scroll_settle_sleeps(monkeypatch):
    slept = _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.scroll(direction="down", element=3, settle=1.0)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["scroll"]
    assert slept == [1.0]


def test_type_text_settle_sleeps(monkeypatch):
    slept = _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.type_text("hello", settle=0.25)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["type_text"]
    assert slept == [0.25]


def test_key_settle_sleeps(monkeypatch):
    slept = _spy_sleep(monkeypatch)
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.key("escape", settle=0.25)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["press_key"]
    assert slept == [0.25]
