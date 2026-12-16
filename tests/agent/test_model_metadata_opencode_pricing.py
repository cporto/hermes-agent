"""The SPEC for the OpenCode-pricing extraction (red-first).

Asserts _extract_pricing parses OpenCode's /models cost shape:
  payload["cost"]["text"] = {"input": {"price": P, "cache": {"read": R}},
                             "output": {"price": O}}   (all $/MTok)
into per-token strings: prompt=P/1e6, completion=O/1e6, cache_read=R/1e6.
Run: cd ~/.hermes/hermes-agent && venv/bin/python -m pytest tests/agent/test_model_metadata_opencode_pricing.py -q
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

mm = importlib.import_module("agent.model_metadata")


def _opencode_payload(price_in, price_out, cache_read, unit=None):
    cost = {"text": {"input": {"price": price_in, "cache": {"read": cache_read}},
                     "output": {"price": price_out}}}
    if unit:
        cost["text"]["unit"] = unit
    return {"id": "glm-5.3-flash", "cost": cost}


def test_opencode_cost_shape_extracts_per_token_rates():
    pricing = mm._extract_pricing(_opencode_payload(0.15, 0.5, 0.03))
    assert float(pricing["prompt"]) == 0.15 / 1_000_000
    assert float(pricing["completion"]) == 0.5 / 1_000_000
    assert float(pricing["cache_read"]) == 0.03 / 1_000_000


def test_opencode_deepseek_peak_multiplier_documented_not_applied():
    # The /models entry for deepseek-v4.1-flash carries multipliers; _extract_pricing
    # prices the LIST rate only (peak handling stays out of extraction).
    pricing = mm._extract_pricing(_opencode_payload(0.15, 0.6, 0.003))
    assert float(pricing["prompt"]) == 0.15 / 1_000_000
    assert float(pricing["completion"]) == 0.6 / 1_000_000


def test_opencode_shape_without_cache_read_still_extracts():
    payload = {"id": "x", "cost": {"text": {"input": {"price": 0.2}, "output": {"price": 1.0}}}}
    pricing = mm._extract_pricing(payload)
    assert float(pricing["prompt"]) == 0.2 / 1_000_000
    assert float(pricing["completion"]) == 1.0 / 1_000_000
    assert "cache_read" not in pricing


def test_existing_shapes_still_parse():
    # Novita shape unchanged.
    pricing = mm._extract_pricing({"input_token_price_per_m": 20, "output_token_price_per_m": 50})
    assert float(pricing["prompt"]) == 20 / 10_000 / 1_000_000
    assert float(pricing["completion"]) == 50 / 10_000 / 1_000_000
    # DeepInfra metadata.pricing shape unchanged.
    pricing = mm._extract_pricing({"metadata": {"pricing": {"input_tokens": 0.5, "output_tokens": 2.0, "cache_read_tokens": 0.05}}})
    assert float(pricing["prompt"]) == 0.5 / 1_000_000
    assert float(pricing["completion"]) == 2.0 / 1_000_000


def test_missing_cost_shape_returns_empty_not_error():
    assert mm._extract_pricing({"id": "x"}) == {}
    assert mm._extract_pricing({"cost": None}) == {}
    assert mm._extract_pricing({"cost": {"text": {"input": {"price": 0.1}}}}) == {}
