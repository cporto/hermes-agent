"""Regression tests for the `settle` → `post_action_wait` pass-through on input actions.

`settle` lets one computer_use call do "act, wait N seconds" instead of burning a
model round trip on `computer_use(action="wait", seconds=N)`. It must reach the
driver as `post_action_wait` on the tool-call args, only when supplied and
non-zero: omitted and 0 keep the driver args byte-identical to the default
behaviour. Invalid values are refused before any driver call.

Stdlib + pytest only. No live cua-driver, no network.
"""

from __future__ import annotations

from typing import Any, Optional


class _FakeSession:
    """Minimal cua-driver session stub recording every tool call."""

    def __init__(self):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.last_args: dict[str, Any] = {}
        # the live driver advertises post_action_wait on every input tool; flip this off to
        # exercise the fail-closed path against an older driver
        self.post_action_wait_supported = True

    def call_tool(self, name: str, args: dict[str, Any], timeout: float = 30.0):
        self.last_args = dict(args)
        self.calls.append((name, dict(args)))
        return {"isError": False, "data": {"message": "ok"}, "structuredContent": None}

    def supports_capability(self, capability: str, tool: Optional[str] = None) -> bool:
        return False

    def supports_input_property(self, tool: str, property_name: str) -> bool:
        if property_name == "post_action_wait":
            return self.post_action_wait_supported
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


def test_click_settle_sends_post_action_wait():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=0.5)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["click"]
    assert sess.calls[0][1]["post_action_wait"] == 0.5


def test_click_without_settle_sends_no_post_action_wait_key():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["click"]
    assert "post_action_wait" not in sess.calls[0][1]


def test_click_settle_zero_sends_no_post_action_wait_key():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=0)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["click"]
    assert "post_action_wait" not in sess.calls[0][1]


def test_click_negative_settle_refused_without_driver_call():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=-1)
    assert res.ok is False
    assert res.code == "bad_settle"
    assert sess.calls == []


def test_click_nan_settle_refused_without_driver_call():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=float("nan"))
    assert res.ok is False
    assert res.code == "bad_settle"
    assert sess.calls == []


def test_click_inf_settle_refused_without_driver_call():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=float("inf"))
    assert res.ok is False
    assert res.code == "bad_settle"
    assert sess.calls == []


def test_click_settle_over_max_refused_without_driver_call():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.click(element=3, settle=10.5)
    assert res.ok is False
    assert res.code == "bad_settle"
    assert sess.calls == []


def test_scroll_settle_sends_post_action_wait():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.scroll(direction="down", element=3, settle=1.0)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["scroll"]
    assert sess.calls[0][1]["post_action_wait"] == 1.0


def test_type_text_settle_sends_post_action_wait():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.type_text("hello", settle=0.25)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["type_text"]
    assert sess.calls[0][1]["post_action_wait"] == 0.25


def test_key_settle_sends_post_action_wait():
    sess = _FakeSession()
    be = _make_backend(sess)
    res = be.key("escape", settle=0.25)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["press_key"]
    assert sess.calls[0][1]["post_action_wait"] == 0.25


def test_settle_refused_when_driver_does_not_advertise_post_action_wait():
    """Fails closed: an older driver that would reject the unknown argument gets a clear refusal,
    not a dropped wait and not a broken tool call."""
    sess = _FakeSession()
    sess.post_action_wait_supported = False
    be = _make_backend(sess)
    res = be.click(element=3, settle=0.5)
    assert res.ok is False
    assert res.code == "settle_unsupported"
    assert sess.calls == []


def test_no_settle_still_works_when_driver_lacks_post_action_wait():
    """Omitting settle must not consult the property at all — default behaviour is unchanged."""
    sess = _FakeSession()
    sess.post_action_wait_supported = False
    be = _make_backend(sess)
    res = be.click(element=3)
    assert res.ok is True
    assert [name for name, _ in sess.calls] == ["click"]
    assert "post_action_wait" not in sess.calls[0][1]
