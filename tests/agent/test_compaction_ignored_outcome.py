"""The "ignored" outcome for freshly-stamped structural no-op classes (``hermes.compaction`` v1).

The engine stamps a closed set of structural classes via ``_structural_no_op_result`` when there is
nothing eligible to compress: no LLM call, transcript returned unchanged by design. An aborted
attempt carrying one of those classes is "ignored" — neither a failure (no strike, no cooldown) nor
a skipped attempt — and the attempt mark survives the closed set. ``insufficient_messages`` is
deliberately EXCLUDED from the set: on a large session it is a bug signal and stays failure-classed.
"""

import json

import pytest

from agent.compaction import compaction_events
from agent.compaction.compaction_events import (
    ATTEMPT_MARK,
    _OUTCOMES,
    _STRUCTURAL_NO_OP_CLASSES,
    _attempt_outcome,
    attempt_payload,
    event_name,
    failure_class,
)
from hermes_cli.observability import shared_metrics_contract as contract
from hermes_cli.observability import shared_metrics_events as events

STRUCTURAL_CLASSES = {"no_compressible_window", "message_budget_unsatisfiable", "empty_post_handoff_window"}


# ---------------------------------------------------------------------------
# The pinned inventory
# ---------------------------------------------------------------------------


def test_structural_no_op_class_inventory_is_exact():
    """Pins the build-time inventory of the engine's structural stamp sites
    (agent/context_compressor.py::_structural_no_op_result exits)."""
    assert _STRUCTURAL_NO_OP_CLASSES == STRUCTURAL_CLASSES


def test_insufficient_messages_is_excluded_from_the_structural_set():
    assert "insufficient_messages" not in _STRUCTURAL_NO_OP_CLASSES


def test_insufficient_messages_left_the_skip_classes_for_the_failure_set():
    """A bug signal on a 1500-message session is a failure, not a pre-LLM skip."""
    assert "insufficient_messages" not in contract.COMPRESSION_SKIP_CLASSES
    assert "insufficient_messages" in contract.COMPRESSION_FAILURE_CLASSES


def test_message_budget_unsatisfiable_closes_via_the_extra_attempt_classes():
    """``failure_class()`` must not collapse the class to "other": the shared-metrics closed set
    deliberately does not grow (the v4 schema mirrors it), so the class lives in the attempt-level
    ``_EXTRA_FAILURE_CLASSES`` beyond it."""
    assert "message_budget_unsatisfiable" in compaction_events._EXTRA_FAILURE_CLASSES
    assert failure_class("message_budget_unsatisfiable") == "message_budget_unsatisfiable"


def test_ignored_outcome_is_in_the_closed_outcome_set():
    assert "ignored" in _OUTCOMES


# ---------------------------------------------------------------------------
# _attempt_outcome classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("structural_class", sorted(STRUCTURAL_CLASSES))
def test_stamped_structural_classes_map_to_ignored(structural_class):
    assert _attempt_outcome("aborted", failure_class(structural_class), False) == "ignored"


def test_insufficient_messages_stays_failed():
    """A bug signal on a 1500-message session: never reclassified as ignored."""
    assert _attempt_outcome("aborted", failure_class("insufficient_messages"), False) == "failed"


def test_unstamped_no_progress_still_maps_to_aborted():
    assert _attempt_outcome("aborted", failure_class("no_progress"), False) == "aborted"


def test_would_grow_and_fence_cancelled_outcomes_unchanged():
    assert _attempt_outcome("aborted", failure_class("would_grow"), False) == "aborted"
    assert _attempt_outcome("aborted", failure_class("commit_fence_cancelled"), False) == "aborted"


def test_genuine_summary_failure_keeps_the_failed_verdict():
    assert _attempt_outcome("aborted", failure_class("summary_auth_failure"), False) == "failed"


def test_history_rewritten_still_wins_over_ignored():
    assert _attempt_outcome("aborted", failure_class("no_compressible_window"), True) == "committed"


# ---------------------------------------------------------------------------
# Payload survival: closed set, mark name, not committed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("structural_class", sorted(STRUCTURAL_CLASSES))
def test_ignored_outcome_survives_the_payload_closed_set(structural_class):
    payload = attempt_payload({"commit_status": "aborted", "failure_class": structural_class})
    assert payload["outcome"] == "ignored"  # not collapsed to "other"


def test_ignored_payload_stays_on_the_attempt_mark_and_is_not_committed():
    payload = attempt_payload({"commit_status": "aborted", "failure_class": "no_compressible_window"})
    assert event_name(payload) == ATTEMPT_MARK
    assert payload["outcome"] != "committed"
    # Content-free record: full v1 field set, JSON-serializable.
    assert set(payload) == set(compaction_events._FIELDS)
    json.dumps(payload)


# ---------------------------------------------------------------------------
# Shared metrics: "ignored" is NEITHER failed NOR skipped
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("structural_class", sorted(STRUCTURAL_CLASSES))
def test_finish_compression_attempt_records_nothing_for_ignored(monkeypatch, structural_class):
    recorded: list = []
    monkeypatch.setattr(events, "record_compression", lambda **kw: recorded.append(kw))
    events.begin_compression_attempt("auto", 80_000)
    events.finish_compression_attempt("aborted", structural_class, 100_000)
    assert recorded == []  # explicit exclusion: no compression row, so neither failed nor skipped


def test_finish_compression_attempt_keeps_failed_and_skipped_verdicts(monkeypatch):
    """The exclusion must not swallow genuine verdicts: skips stay skipped, failures stay failed."""
    recorded: list = []
    monkeypatch.setattr(events, "record_compression", lambda **kw: recorded.append(kw))
    events.begin_compression_attempt("auto", 80_000)
    events.finish_compression_attempt("aborted", "lock_contended", 100_000)
    events.begin_compression_attempt("auto", 80_000)
    events.finish_compression_attempt("aborted", "summary_auth_failure", 100_000)
    assert [(row["outcome"], row["failure_class"]) for row in recorded] == [
        ("skipped", "lock_contended"), ("failed", "summary_auth_failure"),
    ]
