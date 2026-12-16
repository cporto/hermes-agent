"""The SPEC for the peak-multiplier fail-safe (red-first).

Root cause (astra review): agent/usage_pricing.py:_peak_multiplier_factor treats
a PRESENT but unparseable restriction as ABSENT, so a vendor rate-card format
change (utc_days as a string, utc_hours as a string, when as a non-dict) makes
the multiplier apply UNCONDITIONALLY — a silent 2x surcharge on every call.
Opposite direction (first review F5): semantic day tokens ('weekday') truncate
to 'wee' and never match mon..sun (silent under-bill), and wrap-around windows
('22:00'-'02:00') can never be true.

Fix shape:
  * _peak_multiplier_factor (usage_pricing.py): a restriction that is PRESENT
    but unparseable skips the whole entry (never applies its factor), with a
    logger.debug line. Present-empty day/hour collections also skip (never
    unconditional). Missing keys stay no-restriction (matches).
  * _parse_opencode_multipliers (model_metadata.py): semantic day tokens expand
    at parse time: weekday(s) -> mon..fri, weekend(s) -> sat/sun,
    daily/everyday/all -> the restriction is dropped (applies every day).
    Unknown non-day tokens drop the ENTRY (an unknown day can never match:
    keep list price rather than silently under-bill a shaped entry).
  * _opencode_hour_windows / _hour_in_window handle wrap-around: gte > lt is
    evaluated as two windows [gte,24:00) and [00:00,lt). Parse emits the pair.
  * Byte-compat: the live deepseek-v4-pro rate card (in/mon-fri windows
    01:00-04:00, 06:00-10:00) still parses to exactly the same normalized
    multipliers as today.

Run: cd ~/.hermes/hermes-agent && venv/bin/python -m pytest tests/agent/test_peak_mult_failsafe.py -q
"""
from __future__ import annotations

import importlib
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

up = importlib.import_module("agent.usage_pricing")
mm = importlib.import_module("agent.model_metadata")


def _dt(y, mo, d, h, mi):
    return datetime(y, mo, d, h, mi, tzinfo=UTC)


def _mult(factor=2, days=None, hours=None):
    when = {}
    if days is not None:
        when["utc_days"] = days
    if hours is not None:
        when["utc_hours"] = hours
    entry = {"factor": factor}
    if when:
        entry["when"] = when
    return [entry]


WED_07 = _dt(2026, 12, 16, 7, 0)   # Wednesday 07:00 UTC (inside 06-10)
SAT_07 = _dt(2026, 12, 19, 7, 0)   # Saturday 07:00 UTC

# --- present-but-unparseable restrictions SKIP the entry (never surcharge) ------

def test_days_as_string_is_skipped_not_unconditional():
    pricing = {"multipliers": _mult(days="weekday", hours=[[{"gte": "00:00", "lt": "24:00"}]])}
    assert up._peak_multiplier_factor(pricing, WED_07) == Decimal(1), (
        "a string utc_days must skip the entry, not apply 2x every day"
    )


def test_when_as_non_dict_is_skipped():
    pricing = {"multipliers": [{"factor": 2, "when": "weekdays 06-10"}]}
    assert up._peak_multiplier_factor(pricing, WED_07) == Decimal(1)


def test_hours_as_string_is_skipped():
    pricing = {"multipliers": _mult(days=["mon", "tue", "wed", "thu", "fri", "sat", "sun"], hours="06:00-10:00")}
    assert up._peak_multiplier_factor(pricing, WED_07) == Decimal(1)


def test_present_empty_days_is_skipped():
    pricing = {"multipliers": _mult(days=[])}
    assert up._peak_multiplier_factor(pricing, WED_07) == Decimal(1)


def test_present_empty_hours_is_skipped():
    pricing = {"multipliers": _mult(days=["wed"], hours=[])}
    assert up._peak_multiplier_factor(pricing, WED_07) == Decimal(1)


# --- semantic day tokens parse and match -----------------------------------------

def test_parse_weekday_expands_to_mon_fri():
    cost = {"multipliers": [{"factor": 2, "when": {"utc_days": {"in": ["weekday"]},
                                                   "utc_hours": {"gte": "06:00", "lt": "10:00"}}}]}
    out = mm._parse_opencode_multipliers(cost)
    assert out and out[0]["when"]["utc_days"] == ["fri", "mon", "thu", "tue", "wed"]
    pricing = {"multipliers": out}
    assert up._peak_multiplier_factor(pricing, WED_07) == Decimal(2)
    assert up._peak_multiplier_factor(pricing, SAT_07) == Decimal(1)


def test_parse_weekend_expands_to_sat_sun():
    out = mm._parse_opencode_multipliers({"multipliers": [
        {"factor": 3, "when": {"utc_days": {"in": ["weekend"]}}}]})
    assert out and out[0]["when"]["utc_days"] == ["sat", "sun"]
    pricing = {"multipliers": out}
    assert up._peak_multiplier_factor(pricing, SAT_07) == Decimal(3)
    assert up._peak_multiplier_factor(pricing, WED_07) == Decimal(1)


def test_parse_daily_drops_the_restriction():
    out = mm._parse_opencode_multipliers({"multipliers": [
        {"factor": 2, "when": {"utc_days": {"in": ["daily"]}}}]})
    assert out and "utc_days" not in out[0]["when"]
    pricing = {"multipliers": out}
    assert up._peak_multiplier_factor(pricing, SAT_07) == Decimal(2)


def test_parse_unknown_day_token_drops_the_entry():
    out = mm._parse_opencode_multipliers({"multipliers": [
        {"factor": 2, "when": {"utc_days": {"in": ["bankholiday"]}}}]})
    assert out == [], "an unknowable day token must not ship an always-skip entry"


def test_parse_real_day_names_still_work():
    out = mm._parse_opencode_multipliers({"multipliers": [
        {"factor": 2, "when": {"utc_days": {"in": ["Monday", "WEDNESDAY"]}}}]})
    assert out and out[0]["when"]["utc_days"] == ["mon", "wed"]


# --- wrap-around windows ----------------------------------------------------------

def test_parse_wrap_around_window_splits_in_two():
    out = mm._parse_opencode_multipliers({"multipliers": [
        {"factor": 2, "when": {"utc_hours": {"gte": "22:00", "lt": "02:00"}}}]})
    assert out and out[0]["when"]["utc_hours"] == [["22:00", "24:00"], ["00:00", "02:00"]]
    pricing = {"multipliers": out}
    assert up._peak_multiplier_factor(pricing, _dt(2026, 12, 16, 23, 30)) == Decimal(2)
    assert up._peak_multiplier_factor(pricing, _dt(2026, 12, 17, 1, 0)) == Decimal(2)
    assert up._peak_multiplier_factor(pricing, _dt(2026, 12, 16, 12, 0)) == Decimal(1)


def test_normal_windows_unchanged():
    out = mm._parse_opencode_multipliers({"multipliers": [
        {"factor": 2, "when": {"utc_hours": {"gte": "06:00", "lt": "10:00"}}}]})
    assert out and out[0]["when"]["utc_hours"] == [["06:00", "10:00"]]


# --- the live card stays byte-compatible ------------------------------------------

def test_live_shaped_card_still_applies():
    cost = {"multipliers": [
        {"factor": 2, "when": {
            "any": [{"all": [
                {"utc_days": {"in": ["mon", "tue", "wed", "thu", "fri"]}},
                {"utc_hours": {"gte": "01:00", "lt": "04:00"}},
            ]}, {"all": [
                {"utc_days": {"in": ["mon", "tue", "wed", "thu", "fri"]}},
                {"utc_hours": {"gte": "06:00", "lt": "10:00"}},
            ]}],
        }}]}
    out = mm._parse_opencode_multipliers(cost)
    assert len(out) == 1 and out[0]["factor"] == 2
    assert out[0]["when"]["utc_days"] == ["fri", "mon", "thu", "tue", "wed"]
    assert out[0]["when"]["utc_hours"] == [["01:00", "04:00"], ["06:00", "10:00"]]
    pricing = {"multipliers": out}
    # 07:00 UTC Wednesday is inside the second window.
    assert up._peak_multiplier_factor(pricing, WED_07) == Decimal(2)
    # 05:00 UTC Wednesday is between the windows.
    assert up._peak_multiplier_factor(pricing, _dt(2026, 12, 16, 5, 0)) == Decimal(1)
