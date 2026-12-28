"""The memory-pressure clamp only announces itself when there is work to spawn.

A nightly local-model load on the 32 GB host pushes memory into "elevated" for
~45 minutes. The dispatcher ticks every 60 s, so with no work on the board the
same warning was repeated each tick (44 identical lines a night), burying the
signal. The clamp itself stays unconditional (critical = no spawn, elevated =
at most one); only the log line is gated on spawnable work existing.
"""

from __future__ import annotations

import logging

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    kb.init_db()
    return home


def _elevated(monkeypatch):
    monkeypatch.setattr(
        kbd, "_system_memory_sample",
        lambda: {"mem_available_kib": 100 * 1024, "mem_total_kib": 1024 * 1024},
    )


def _critical(monkeypatch):
    monkeypatch.setattr(
        kbd, "_system_memory_sample",
        lambda: {"mem_available_kib": 32 * 1024, "mem_total_kib": 1024 * 1024},
    )


def test_empty_board_under_elevated_pressure_logs_no_warning(
    kanban_home, all_assignees_spawnable, monkeypatch, caplog,
):
    _elevated(monkeypatch)
    with kbc.connect() as conn, caplog.at_level(logging.WARNING):
        res = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 42)
    assert res.memory_pressure == "elevated"
    assert "memory pressure" not in caplog.text


def test_empty_board_under_critical_pressure_logs_no_warning(
    kanban_home, all_assignees_spawnable, monkeypatch, caplog,
):
    _critical(monkeypatch)
    with kbc.connect() as conn, caplog.at_level(logging.WARNING):
        res = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 42)
    assert res.memory_pressure == "critical"
    assert "memory pressure" not in caplog.text


def test_ready_work_under_elevated_pressure_still_warns_and_caps(
    kanban_home, all_assignees_spawnable, monkeypatch, caplog,
):
    _elevated(monkeypatch)
    spawns = []

    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42

    with kbc.connect() as conn, caplog.at_level(logging.WARNING):
        for title in ("a", "b"):
            kb.create_task(conn, title=title, assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=fake_spawn)
    assert res.memory_pressure == "elevated"
    assert "memory pressure is elevated" in caplog.text
    assert len(spawns) == 1


def test_ready_work_under_critical_pressure_still_warns(
    kanban_home, all_assignees_spawnable, monkeypatch, caplog,
):
    _critical(monkeypatch)
    with kbc.connect() as conn, caplog.at_level(logging.WARNING):
        kb.create_task(conn, title="a", assignee="alice")
        res = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 42)
    assert res.memory_pressure == "critical"
    assert "memory pressure is critical" in caplog.text
