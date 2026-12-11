"""Orphan self-exit: a serving gateway whose supervisor chain died exits 75 so launchd respawns.

`launchctl kickstart -k` kills only the tracked osascript+wrapper chain; the Popen'd gateway
grandchild keeps serving the port as an orphan while the job's respawn cannot attach (the
non-convergent split). The gateway must detect `getppid()` collapsing to 1 in steady serving
and leave through the SAME channel the SIGUSR1 restart path uses — ``request_restart(via_service=True)``
— so the full graceful teardown runs and the process exits ``GATEWAY_SERVICE_RESTART_EXIT_CODE``.

Exemptions: a launch that STARTED with parent 1 (nohup/detached) never arms; nothing fires
outside steady serving (startup, drain, in-flight stop, already-requested restart).
"""
from __future__ import annotations

import asyncio
import os
import threading
import time

import pytest

from gateway import restart as restart_mod
from gateway.restart import GATEWAY_SERVICE_RESTART_EXIT_CODE, orphaned_now


@pytest.mark.parametrize(("original_ppid", "current_ppid", "expected"), [
    (1, 472, False),    # detached/nohup launch: parent was ALREADY 1 — never an orphan event
    (472, 1, True),     # supervisor chain died under the gateway: the only fire condition
    (472, 472, False),  # parent unchanged: still supervised
    (472, 99, False),   # re-parented to another live supervisor: not an orphan
    (1, 1, False),      # detached launch that stays detached
])
def test_orphaned_now_pure_seam(original_ppid: int, current_ppid: int, expected: bool) -> None:
    assert orphaned_now(original_ppid, current_ppid) is expected


class _FakeRunner:
    """Duck-typed runner: records the restart request, emulates the single-restart guard."""

    def __init__(self, *, original_ppid: int | None, running: bool = True, draining: bool = False,
                 stop_task: object = None, restart_task_started: bool = False) -> None:
        self._original_ppid = original_ppid
        self._running = running
        self._draining = draining
        self._stop_task = stop_task
        self._restart_task_started = restart_task_started
        self.requests: list[tuple[bool, bool]] = []

    def request_restart(self, *, detached: bool = False, via_service: bool = False) -> bool:
        self.requests.append((detached, via_service))
        self._restart_task_started = True
        return True


def _schedule_inline(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace safe_schedule_threadsafe with an immediate executor; return the call log."""
    scheduled: list = []

    def fake_schedule(coro, loop):
        scheduled.append(loop)
        asyncio.run(coro)

    monkeypatch.setattr(restart_mod, "safe_schedule_threadsafe", fake_schedule)
    return scheduled


def test_orphan_fire_requests_service_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    """getppid()==1 while serving schedules the exit-75 service restart via the SIGUSR1 channel."""
    _schedule_inline(monkeypatch)
    monkeypatch.setattr(os, "getppid", lambda: 1)
    runner = _FakeRunner(original_ppid=472)
    assert restart_mod.check_orphan_self_exit(runner, None) is True
    assert runner.requests == [(False, True)]


def test_orphan_exit_channel_yields_exit_75() -> None:
    """The via_service restart route raises SystemExit(75) at the shutdown-tail verdict."""
    class _VerdictRunner:
        should_exit_with_failure = False
        exit_code = None
        exit_reason = ""
        _restart_requested = True
        _restart_via_service = True

    from gateway.run_shutdown import _resolve_gateway_exit_verdict

    with pytest.raises(SystemExit) as verdict:
        _resolve_gateway_exit_verdict(_VerdictRunner(), False)
    assert verdict.value.code == GATEWAY_SERVICE_RESTART_EXIT_CODE == 75


def test_no_fire_while_ppid_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "getppid", lambda: 472)
    runner = _FakeRunner(original_ppid=472)
    assert restart_mod.check_orphan_self_exit(runner, None) is False
    assert runner.requests == []


def test_never_arms_when_original_parent_was_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Original ppid 1 (nohup/detached) leaves the checker unarmed even against ppid 1."""
    monkeypatch.setattr(os, "getppid", lambda: 1)
    runner = _FakeRunner(original_ppid=None)
    assert restart_mod.check_orphan_self_exit(runner, None) is False
    assert runner.requests == []


@pytest.mark.parametrize("runner_kwargs", [
    {"running": False},          # startup: not yet serving
    {"draining": True},          # a drain/restart already owns the exit
    {"stop_task": object()},     # an in-flight stop owns the exit
    {"restart_task_started": True},
])
def test_no_fire_outside_steady_serving(monkeypatch: pytest.MonkeyPatch, runner_kwargs: dict) -> None:
    monkeypatch.setattr(os, "getppid", lambda: 1)
    runner = _FakeRunner(original_ppid=472, **runner_kwargs)
    assert restart_mod.check_orphan_self_exit(runner, None) is False
    assert runner.requests == []


def test_checker_thread_fires_then_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    """The armed daemon thread fires on the collapsed ppid and stops with the stop event."""
    _schedule_inline(monkeypatch)
    monkeypatch.setattr(os, "getppid", lambda: 1)
    runner = _FakeRunner(original_ppid=472)
    stop_event = threading.Event()
    thread = restart_mod.start_orphan_self_exit_checker(stop_event, runner, None, tick_s=0.01)
    for _ in range(500):  # wait for the first tick to fire, then stop the checker
        if runner.requests:
            break
        time.sleep(0.01)
    stop_event.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert runner.requests == [(False, True)]
