"""The SPEC for the OpenCode peak-hour multiplier (red-first).

The /models entry for the DeepSeek family on opencode.ai carries
cost.multipliers = [{when: {utc_days: {in: [mon..fri]},
                            any: [{all: [{utc_hours: {gte: "01:00"}}, {utc_hours: {lt: "04:00"}}]},
                                  {all: [{utc_hours: {gte: "06:00"}}, {utc_hours: {lt: "10:00"}}]}]},
                     factor: 2}].
The multiplier applies to ALL usage (input, output, cache read) per OpenCode's
rate card, Mon-Fri only, UTC windows 01:00-04:00 and 06:00-10:00.

Design (fused decision, opencode pricing path only):
  - _extract_pricing PARSES multipliers off the cost.text shape into a
    normalized pricing["multipliers"] list; it must NOT evaluate them.
  - _pricing_entry_from_metadata applies matching factors at capture time when
    given an `at` datetime, scaling every rate and suffixing pricing_version.
  - The generic alias-walk path and other providers are untouched.
Run: cd ~/.hermes/hermes-agent && venv/bin/python -m pytest tests/agent/test_opencode_peak_multiplier.py -q
"""
from __future__ import annotations

import importlib
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

mm = importlib.import_module("agent.model_metadata")
up = importlib.import_module("agent.usage_pricing")


def _opencode_payload(price_in=0.15, price_out=0.6, cache_read=0.003):
    multipliers = [{
        "when": {
            "utc_days": {"in": ["mon", "tue", "wed", "thu", "fri"]},
            "any": [
                {"all": [{"utc_hours": {"gte": "01:00"}}, {"utc_hours": {"lt": "04:00"}}]},
                {"all": [{"utc_hours": {"gte": "06:00"}}, {"utc_hours": {"lt": "10:00"}}]},
            ],
        },
        "factor": 2,
    }]
    return {"id": "deepseek-v4.1-flash",
            "cost": {"text": {"input": {"price": price_in, "cache": {"read": cache_read}},
                              "output": {"price": price_out}},
                     "multipliers": multipliers}}


def _metadata_entry(payload):
    pricing = mm._extract_pricing(payload)
    assert pricing, "opencode cost.text shape must parse"
    return {"deepseek-v4.1-flash": {"name": "DeepSeek V4.1 Flash", "pricing": pricing}}


# --- extraction: parse, never evaluate -------------------------------------------------

def test_extract_pricing_parses_multipliers_unevaluated():
    pricing = mm._extract_pricing(_opencode_payload())
    muls = pricing.get("multipliers")
    assert isinstance(muls, list) and len(muls) == 1
    assert muls[0]["factor"] == 2
    # List rates stay the LIST rates: extraction must not pre-apply the factor.
    assert float(pricing["prompt"]) == 0.15 / 1_000_000
    assert float(pricing["completion"]) == 0.6 / 1_000_000
    assert float(pricing["cache_read"]) == 0.003 / 1_000_000


def test_extract_pricing_without_multipliers_has_no_key():
    payload = _opencode_payload()
    del payload["cost"]["multipliers"]
    pricing = mm._extract_pricing(payload)
    assert "multipliers" not in pricing


def test_extract_pricing_tolerates_malformed_multipliers():
    for bad in (None, "x", 3, {"factor": "2"}, [{"when": {"utc_days": None}}, {"factor": 0}]):
        payload = _opencode_payload()
        payload["cost"]["multipliers"] = bad
        pricing = mm._extract_pricing(payload)
        assert float(pricing["prompt"]) == 0.15 / 1_000_000, f"rates must survive bad multipliers {bad!r}"


# --- application: capture-time, whole-request, windows ---------------------------------

def _entry(payload, at):
    return up._pricing_entry_from_metadata(
        _metadata_entry(payload), "deepseek-v4.1-flash",
        source_url="https://opencode.ai/zen/go/v1/models",
        pricing_version="openai-compatible-models-api", at=at,
    )


def test_no_at_keeps_list_rates():
    entry = _entry(_opencode_payload(), None)
    assert entry.input_cost_per_million is not None
    assert entry.input_cost_per_million == up._to_decimal("0.15")
    assert entry.output_cost_per_million == up._to_decimal("0.6")
    assert entry.cache_read_cost_per_million == up._to_decimal("0.003")
    assert "-peak-" not in (entry.pricing_version or "")


def test_peak_window_doubles_every_rate():
    # Wednesday 07:00 UTC: inside the 06:00-10:00 window.
    entry = _entry(_opencode_payload(), datetime(2026, 12, 16, 7, 0, tzinfo=UTC))
    assert entry.input_cost_per_million == up._to_decimal("0.30")
    assert entry.output_cost_per_million == up._to_decimal("1.20")
    assert entry.cache_read_cost_per_million == up._to_decimal("0.006")
    assert (entry.pricing_version or "").endswith("-peak-2x")


def test_off_peak_wednesday_noon_untouched():
    entry = _entry(_opencode_payload(), datetime(2026, 12, 16, 12, 0, tzinfo=UTC))
    assert entry.input_cost_per_million == up._to_decimal("0.15")


def test_weekend_never_peaks():
    # Saturday 07:00 UTC: same clock time as the peak test above.
    entry = _entry(_opencode_payload(), datetime(2026, 12, 19, 7, 0, tzinfo=UTC))
    assert entry.input_cost_per_million == up._to_decimal("0.15")
    assert "-peak-" not in (entry.pricing_version or "")


def test_boundaries_exact():
    # 01:00 inclusive-peak start; 04:00 is OFF (lt); 06:00 inclusive; 10:00 OFF.
    assert _entry(_opencode_payload(), datetime(2026, 12, 16, 1, 0, tzinfo=UTC)).input_cost_per_million == up._to_decimal("0.30")
    assert _entry(_opencode_payload(), datetime(2026, 12, 16, 4, 0, tzinfo=UTC)).input_cost_per_million == up._to_decimal("0.15")
    assert _entry(_opencode_payload(), datetime(2026, 12, 16, 6, 0, tzinfo=UTC)).input_cost_per_million == up._to_decimal("0.30")
    assert _entry(_opencode_payload(), datetime(2026, 12, 16, 10, 0, tzinfo=UTC)).input_cost_per_million == up._to_decimal("0.15")
    # 03:59:59 and 09:59:59 still peak.
    assert _entry(_opencode_payload(), datetime(2026, 12, 16, 3, 59, 59, tzinfo=UTC)).input_cost_per_million == up._to_decimal("0.30")


def test_local_time_equivalent_stays_list_when_not_utc_peak():
    # 07:00 America/New_York == 12:00 UTC: the LOCAL wall clock reads inside the
    # 06:00-10:00 window, but the window is UTC-based and 12:00 UTC is off-peak.
    # A naive local-wallclock reading would misprice; UTC must win.
    at = datetime(2026, 12, 16, 7, 0, tzinfo=timezone(timedelta(hours=-5)))
    entry = _entry(_opencode_payload(), at)
    assert entry.input_cost_per_million == up._to_decimal("0.15")


def test_multiple_matching_factors_multiply():
    payload = _opencode_payload()
    payload["cost"]["multipliers"].append({"factor": 3})  # no `when`: always applies
    entry = _entry(payload, datetime(2026, 12, 16, 7, 0, tzinfo=UTC))
    assert entry.input_cost_per_million == up._to_decimal("0.90")
    assert (entry.pricing_version or "").endswith("-peak-6x")


def test_nonmatching_extra_factor_is_inert():
    payload = _opencode_payload()
    # Only applies to a day that never matches (sunday-only), 12:00 Wednesday.
    payload["cost"]["multipliers"].append({"when": {"utc_days": {"in": ["sun"]}}, "factor": 5})
    entry = _entry(payload, datetime(2026, 12, 16, 12, 0, tzinfo=UTC))
    assert entry.input_cost_per_million == up._to_decimal("0.15")


def test_kill_switch_env_disables_evaluation(monkeypatch):
    monkeypatch.setenv("HERMES_NO_PEAK_PRICING", "1")
    entry = _entry(_opencode_payload(), datetime(2026, 12, 16, 7, 0, tzinfo=UTC))
    assert entry.input_cost_per_million == up._to_decimal("0.15")
    assert "-peak-" not in (entry.pricing_version or "")


# --- isolation -------------------------------------------------------------------------

def test_openrouter_and_generic_paths_have_no_multiplier_semantics():
    # A metadata entry WITHOUT the multipliers key prices identically with and
    # without `at` even at peak: the evaluation only reacts to a parsed list.
    # Rates here are OpenRouter-shaped per-token strings, so the absolute value is
    # per-token * 1e6; the ISOLATION property is what this asserts.
    plain = {"m": {"name": "m", "pricing": {"prompt": "0.15", "completion": "0.6"}}}
    baseline = up._pricing_entry_from_metadata(
        plain, "m", source_url="u", pricing_version="v")
    for at in (None, datetime(2026, 12, 16, 7, 0, tzinfo=UTC)):
        entry = up._pricing_entry_from_metadata(
            plain, "m", source_url="u", pricing_version="v", at=at)
        assert entry.input_cost_per_million == baseline.input_cost_per_million
        assert entry.output_cost_per_million == baseline.output_cost_per_million
        assert entry.pricing_version == baseline.pricing_version


def test_existing_shapes_still_parse_with_multipliers_present():
    # Novita / DeepInfra shapes: no cost.text, no multipliers key, unchanged.
    pricing = mm._extract_pricing({"input_token_price_per_m": 20, "output_token_price_per_m": 50})
    assert float(pricing["prompt"]) == 20 / 10_000 / 1_000_000
    assert "multipliers" not in pricing
