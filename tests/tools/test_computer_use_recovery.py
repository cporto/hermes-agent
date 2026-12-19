"""Behavioural contract for the computer_use stale-click recovery in `tool._dispatch`.

A refusal the driver raised BEFORE delivering any event costs a full model round trip when it is handed back
unrecovered. Recovery is split by delivery state: `no_active_window` (nothing delivered) gets one recapture +
retry of the same action; `stale_element` (nothing delivered, but an index is not an identity) gets a fresh
capture and NO replay. A delivered (`ok`) action never recovers.
"""

from __future__ import annotations

import json

import pytest

from tools.computer_use import tool
from tools.computer_use.backend import ActionResult, CaptureResult, UIElement
from tools.computer_use.cua_backend import CuaDriverBackend

_RETRY = {"attempted": True, "kind": "recapture-retry", "attempts": 1}
_RETARGET = {"attempted": True, "kind": "recapture-retarget", "attempts": 1}
_NO_WIN = ActionResult(ok=False, action="click", code="no_active_window",
                       message="No active window — call capture() first.")
_STALE = ActionResult(ok=False, action="click", code="stale_element",
                      message="element 3 has no token from the latest capture — call capture first")


def _fresh_element() -> UIElement:
    return UIElement(index=1, role="AXButton", label="Send", bounds=(10, 20, 30, 40),
                     app="Finder", pid=4242, window_id=7)


class FakeBackend:
    """Minimal input+capture surface of the real backend; nothing touches a driver."""

    def __init__(self, results, last_app="Finder", last_target=None):
        self._results = list(results)
        self.click_calls: list[dict] = []
        self.capture_calls: list[dict] = []
        self._last_app = last_app
        self._last_target = {"pid": None, "window_id": None} if last_target is None else last_target

    def click(self, **kw):
        self.click_calls.append(dict(kw))
        return self._results.pop(0) if self._results else ActionResult(ok=True, action="click")

    def capture(self, mode="som", app=None, pid=None, window_id=None):
        self.capture_calls.append({"mode": mode, "app": app, "pid": pid, "window_id": window_id})
        return CaptureResult(mode=mode, width=800, height=600, elements=[_fresh_element()],
                             app=app or "Finder", window_title="Finder")


def _run(backend, args):
    out = tool._dispatch(backend, "click", args)
    return json.loads(out) if isinstance(out, str) else out


def test_no_active_window_recovers_with_one_capture_and_one_retry():
    fb = FakeBackend([_NO_WIN, ActionResult(ok=True, action="click")])
    p = _run(fb, {"element": 3})
    assert len(fb.capture_calls) == 1
    assert len(fb.click_calls) == 2
    assert p["ok"] is True
    assert p["recovery"] == _RETRY
    assert p["verdict"]["decision"] != "escalate"


def test_no_active_window_fails_twice_keeps_original_refusal_and_never_loops():
    fb = FakeBackend([_NO_WIN, _NO_WIN])
    p = _run(fb, {"element": 3})
    assert len(fb.capture_calls) == 1
    assert len(fb.click_calls) == 2
    assert p["ok"] is False
    assert p["code"] == "no_active_window"
    assert p["recovery"] == _RETRY
    assert p["recovery"]["attempts"] == 1


def test_stale_element_returns_a_fresh_capture_and_never_replays_the_index():
    fb = FakeBackend([_STALE])
    p = _run(fb, {"element": 3})
    assert len(fb.capture_calls) == 1
    assert len(fb.click_calls) == 1  # the refused index is NOT re-issued
    assert p["ok"] is False
    assert p["code"] == "stale_target"
    assert p["recovery"] == _RETARGET
    assert "capture" in p["message"]
    elements = p["elements"]
    assert isinstance(elements, list) and elements
    assert elements[0]["index"] == 1 and elements[0]["label"] == "Send"
    assert p["mode"] == "ax" and p["total_elements"] == 1


def test_delivered_action_never_triggers_recovery():
    fb = FakeBackend([ActionResult(ok=True, action="click")])
    p = _run(fb, {"element": 3})
    assert len(fb.capture_calls) == 0
    assert len(fb.click_calls) == 1
    assert "recovery" not in p


def test_recovery_false_disables_the_retry():
    fb = FakeBackend([_NO_WIN, ActionResult(ok=True, action="click")])
    p = _run(fb, {"element": 3, "recovery": False})
    assert len(fb.capture_calls) == 0
    assert len(fb.click_calls) == 1
    assert p["code"] == "no_active_window"
    assert "recovery" not in p


def test_unknown_refusal_code_never_recovers():
    fb = FakeBackend([ActionResult(ok=False, action="click", code="background_unavailable", message="nope")])
    p = _run(fb, {"element": 3})
    assert len(fb.capture_calls) == 0
    assert len(fb.click_calls) == 1
    assert p["code"] == "background_unavailable"
    assert "recovery" not in p


def test_recovery_capture_targets_the_exact_window_when_known():
    fb = FakeBackend([_NO_WIN, ActionResult(ok=True, action="click")],
                     last_target={"pid": 4242, "window_id": 7})
    _run(fb, {"element": 3})
    assert fb.capture_calls == [{"mode": "ax", "app": None, "pid": 4242, "window_id": 7}]


def test_recovery_capture_falls_back_to_the_last_app_and_does_not_retry():
    class FailingCapture(FakeBackend):
        def capture(self, mode="som", app=None, pid=None, window_id=None):
            self.capture_calls.append({"mode": mode, "app": app})
            raise RuntimeError("driver is gone")

    fb = FailingCapture([_NO_WIN, ActionResult(ok=True, action="click")])
    p = _run(fb, {"element": 3})
    assert len(fb.capture_calls) == 1 and fb.capture_calls[0]["mode"] == "ax"
    assert len(fb.click_calls) == 1  # no retry when the recapture itself failed
    assert p["code"] == "no_active_window"
    assert p["recovery"] == {"attempted": True, "kind": "recapture-retry", "attempts": 0}


def test_recovered_code_is_not_escalated():
    res = ActionResult(ok=True, action="click", code="recovered",
                       recovery=dict(_RETRY))
    assert tool._classify_action_result(res)["decision"] == "verify_fresh_state"


def test_action_payload_carries_recovery_only_when_present():
    assert "recovery" not in tool._action_payload(ActionResult(ok=True, action="click"))
    assert tool._action_payload(ActionResult(ok=True, action="click", recovery=dict(_RETRY)))["recovery"] == _RETRY


# ── the real backend's two target-refusal sites carry the code recovery keys on ─────────────
class _NullSession:
    """Bare session stub: a target refusal happens before any driver call."""

    def call_tool(self, *a, **k):
        raise AssertionError("no driver call expected for a target refusal")

    def supports_input_property(self, *a, **k):
        return False

    def supports_capability(self, *a, **k):
        return False


def _bare_backend():
    be = CuaDriverBackend.__new__(CuaDriverBackend)
    be._session = _NullSession()
    be._session_id = "test"
    be._snapshot_tokens = {}
    be._active_pid = None
    be._active_window_id = None
    return be


def test_backend_target_refusal_reports_no_active_window():
    be = _bare_backend()
    assert be.click(element=3).code == "no_active_window"
    be._active_pid = 4242
    assert be.click(element=3).code == "no_active_window"


@pytest.mark.parametrize("action", ["type_text", "key", "scroll", "set_value"])
def test_other_input_actions_share_the_no_active_window_code(action):
    be = _bare_backend()
    call = {
        "type_text": lambda: be.type_text("hi"),
        "key": lambda: be.key("return"),
        "scroll": lambda: be.scroll(direction="down", x=1, y=1),
        "set_value": lambda: be.set_value("v", element=1),
    }[action]
    assert call().code == "no_active_window"
