"""Unit tests for the verification-loop policy (agent/verify_hooks.py).

The `pre_verify` user-hook aggregation lives in `hermes_cli.plugins`
(`get_pre_verify_continue_message`) and is tested in
`tests/hermes_cli/test_plugins.py`, alongside `get_pre_tool_call_block_message`.
"""

from __future__ import annotations

from agent import verify_hooks


class TestMaxVerifyNudges:

    def test_reads_and_coerces(self):
        assert verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": 5}}) == 5
        assert verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": "2"}}) == 2
        assert verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": -1}}) == 0

    def test_bad_value_falls_back(self):
        assert (
            verify_hooks.max_verify_nudges({"agent": {"max_verify_nudges": "x"}})
            == verify_hooks.DEFAULT_MAX_VERIFY_NUDGES
        )


class TestCodingVerifyGuidance:
    def test_enabled_by_default(self):
        assert (
            verify_hooks.coding_verify_guidance({})
            == verify_hooks.CODING_VERIFY_GUIDANCE
        )
        assert (
            verify_hooks.coding_verify_guidance({"agent": {}})
            == verify_hooks.CODING_VERIFY_GUIDANCE
        )

    def test_opt_out_via_config(self):
        off = {"agent": {"verify_guidance": False}}
        assert verify_hooks.coding_verify_guidance(off) is None


class TestPreVerifyEveryTurn:
    """The pre_verify hook is consulted on a turn that edited no files (carry: preverify-every-turn)."""

    def test_hook_consulted_without_file_edits(self):
        from unittest.mock import patch

        from agent import turn_stop_gates

        class _Agent:
            _turn_file_mutation_paths = set()

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch("hermes_cli.plugins.get_pre_verify_continue_message", return_value="NUDGE"),
            patch("agent.verify_hooks.max_verify_nudges", return_value=3),
        ):
            assert turn_stop_gates._pre_verify_nudge(_Agent(), "want me to build it?", 0) == "NUDGE"
            # the nudge budget still bounds the loop
            assert turn_stop_gates._pre_verify_nudge(_Agent(), "want me to build it?", 3) is None
