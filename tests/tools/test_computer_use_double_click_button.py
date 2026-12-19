"""Regression tests for the click → double_click button-argument split.

The cua-driver's ``double_click`` tool accepts only delivery_mode, element_token,
pid, post_action_wait, window_id, x, y — it rejects an unknown ``button`` argument.
The input mixin therefore must set ``args["button"]`` only on the single-click
path; the double-click path sends no button at all (a double click is
conventionally a left click). Unknown button strings must still be refused
before any driver call.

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


def test_double_click_sends_no_button_arg():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, click_count=2)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["double_click"]
    assert "button" not in sess.calls[0][1]


def test_single_click_sends_button_left():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, click_count=1)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["click"]
    assert sess.calls[0][1]["button"] == "left"


def test_single_click_right_sends_button_right():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, button="right", click_count=1)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["click"]
    assert sess.calls[0][1]["button"] == "right"


def test_unknown_button_refused_without_driver_call():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, button="side")
    assert res.ok is False
    assert "unknown button" in res.message
    assert sess.calls == []
