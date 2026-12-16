"""The SPEC for the E2 Pro-tier allowlist (red-first).

The fused decision: Pro reserved for a short named allowlist (architecture
debugging, business/legal formation), decided BEFORE generation; every Pro call
logs a reason. Data (30d): deepseek-ai/DeepSeek-V4-Pro-0813 = $27.69 mostly on
main api_server sessions (menu default was Pro); deepseek-v4-pro = $11.22 mostly
subagent-sourced (delegation role). Biggest leak: auxiliary forks (background
review) inheriting a Pro parent's runtime, and any future Pro menu default.

Mechanism (enforcement at the auxiliary-routing seam, not a classifier):
  - pro_class(provider, model): True for the Pro-tier id family
    (deepseek-v4-pro*, deepseek-ai/DeepSeek-V4-Pro*, plus claude-opus-*) —
    pure function, table-driven from agent/pro_allowlist.py.
  - pro_allowed_for_task(task, model, provider): True when the (provider, model)
    is Pro-class AND task in the allowlist table (background_review is NOT in
    it); also True when not Pro-class (everything else passes untouched).
  - enforce_pro_allowlist(runtime, task): returns a possibly-downgraded runtime
    and a (downgraded, reason) tuple; downgraded = Pro swapped to the
    flash-tier equivalent chain (opencode-go deepseek-v4.1-flash) when the task
    is not allowlisted; every downgrade and every ALLOWED Pro call logs one
    reason line (task, model, decision).
  - maybe_apply_pro_allowlist(agent, task): apply to an auxiliary fork runtime
    dict (the _resolve_review_runtime output shape); no-op on invalid input,
    fail-open (never raises, never blocks a turn).

Run: cd ~/.hermes/hermes-agent && venv/bin/python -m pytest tests/agent/test_pro_allowlist.py -q
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

pa = importlib.import_module("agent.pro_allowlist")


# --- classification ------------------------------------------------------------------

def test_pro_class_matches_deepseek_pro_family():
    assert pa.pro_class("opencode-go", "deepseek-v4-pro") is True
    assert pa.pro_class("deepinfra", "deepseek-ai/DeepSeek-V4-Pro-0813") is True
    assert pa.pro_class("opencode-go", "deepseek-v4.1-flash") is False
    assert pa.pro_class("deepinfra", "deepseek-ai/DeepSeek-V4.1-Flash-1017") is False
    assert pa.pro_class("anthropic", "claude-opus-5-5") is True
    assert pa.pro_class("anthropic", "claude-sonnet-5") is False
    assert pa.pro_class(None, None) is False
    assert pa.pro_class("opencode-go", "") is False


def test_pro_class_case_and_whitespace_tolerant():
    assert pa.pro_class("opencode-go", " DeepSeek-V4-Pro ") is True
    assert pa.pro_class("deepinfra", "DEEPSEEK-AI/DeepSeek-V4-Pro-0813") is True


# --- the allowlist table --------------------------------------------------------------

def test_allowlist_named_classes_only():
    # Architecture debugging and business/legal are the fused decision's two classes.
    assert pa.pro_allowed_for_task("architecture-debugging", "opencode-go", "deepseek-v4-pro") is True
    assert pa.pro_allowed_for_task("business-legal", "opencode-go", "deepseek-v4-pro") is True
    # background_review is explicitly NOT allowlisted (the $1.96/mo leak).
    assert pa.pro_allowed_for_task("background_review", "opencode-go", "deepseek-v4-pro") is False
    assert pa.pro_allowed_for_task("", "opencode-go", "deepseek-v4-pro") is False
    assert pa.pro_allowed_for_task(None, "opencode-go", "deepseek-v4-pro") is False


def test_non_pro_always_allowed():
    assert pa.pro_allowed_for_task("background_review", "opencode-go", "glm-5.3-flash") is True
    assert pa.pro_allowed_for_task("", "deepinfra", "deepseek-ai/DeepSeek-V4.1-Flash-1017") is True


# --- the enforcement seam ------------------------------------------------------------

def _runtime(model="deepseek-v4-pro", provider="opencode-go", routed=False):
    return {"provider": provider, "model": model, "routed": routed, "api_key": "k",
            "base_url": "https://opencode.ai/zen/go/v1", "api_mode": None}


def test_allowlisted_task_keeps_pro():
    runtime, downgraded, reason = pa.enforce_pro_allowlist(
        _runtime(), "architecture-debugging")
    assert downgraded is False
    assert runtime["model"] == "deepseek-v4-pro"
    assert reason and "allowlist" in reason.lower()


def test_unlisted_task_downgrades_to_flash():
    runtime, downgraded, reason = pa.enforce_pro_allowlist(_runtime(), "background_review")
    assert downgraded is True
    assert runtime["model"] == "deepseek-v4.1-flash"
    assert runtime["provider"] == "opencode-go"
    assert reason and "not allowlisted" in reason.lower()


def test_non_pro_task_is_noop_pass():
    runtime, downgraded, reason = pa.enforce_pro_allowlist(
        _runtime(model="glm-5.3-flash"), "background_review")
    assert downgraded is False
    assert runtime["model"] == "glm-5.3-flash"
    assert reason is None


def test_routed_runtime_is_respected_not_clobbered():
    # A deliberately routed fork (auxiliary.background_review.{provider,model}) is a
    # user decision: enforce returns it unchanged with the decision logged.
    runtime, downgraded, reason = pa.enforce_pro_allowlist(
        _runtime(model="deepseek-v4-pro", routed=True), "background_review")
    assert downgraded is False
    assert runtime["model"] == "deepseek-v4-pro"
    assert reason and "routed" in reason.lower()


def test_deepinfra_pro_downgrades_to_deepinfra_flash_equivalent():
    runtime, downgraded, _reason = pa.enforce_pro_allowlist(
        _runtime(model="deepseek-ai/DeepSeek-V4-Pro-0813", provider="deepinfra"), "")
    assert downgraded is True
    assert runtime["model"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert runtime["provider"] == "deepinfra"


def test_maybe_apply_failopen_on_garbage():
    assert pa.maybe_apply_pro_allowlist(None, "background_review") is None
    assert pa.maybe_apply_pro_allowlist({}, "background_review") == {}
    agent = type("A", (), {})()  # attribute-less double
    assert pa.maybe_apply_pro_allowlist(_runtime(), "background_review", agent=agent) is not None


def test_maybe_apply_logs_reasons(caplog):
    import logging

    class _LogAgent:
        def _emit_warning(self, message):
            pass

    with caplog.at_level(logging.INFO, logger="agent.pro_allowlist"):
        _runtime2, _downgraded, _ = pa.enforce_pro_allowlist(_runtime(), "background_review")
        pa.log_pro_decision("background_review", _runtime(), _downgraded, "downgraded: not allowlisted")
    assert any("pro_allowlist" in r.name for r in caplog.records)
    assert any("not allowlisted" in r.message for r in caplog.records)
