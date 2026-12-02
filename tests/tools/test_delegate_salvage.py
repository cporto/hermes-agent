#!/usr/bin/env python3
"""
Regression tests for the delegate_task weak-model salvage.

A weak model (glm-5.3-flash) emitted the steer shape
{action:'spawn', subagent_id, message} on 31/31 delegate_task calls
with no tasks field, and every call died with 'No tasks provided'.
With no tasks and no goal, a non-empty `message` IS the prompt the
model meant to hand a fresh child, so delegate_task must wrap it as a
one-entry batch. Genuine steer/stop/continue are untouched.
"""

import threading
import unittest
from unittest.mock import MagicMock, patch

from tools.delegate_tool import delegate_task


def _make_mock_parent(depth=0):
    """Mock parent agent with the fields delegate_task expects (pattern
    from tests/tools/test_delegate.py)."""
    parent = MagicMock()
    parent.base_url = "https://openrouter.ai/api/v1"
    parent.api_key = "***"
    parent.provider = "openrouter"
    parent.api_mode = "chat_completions"
    parent.model = "anthropic/claude-sonnet-4"
    parent.platform = "cli"
    parent._session_db = None
    parent._delegate_depth = depth
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    parent._print_fn = None
    return parent


class TestWeakModelSalvage(unittest.TestCase):
    """Steer-shaped spawn args with no tasks salvage `message` -> goal."""

    def _run_capturing_batch(self, **kwargs):
        """Call delegate_task with _run_batch patched to capture the batch.

        Returns (result, batch) where batch is the _Batch passed to
        _run_batch (or None when delegate_task errored before dispatch).
        """
        captured = {}
        sentinel = "SALVAGE_SENTINEL"

        def fake_run_batch(batch, background):
            captured["batch"] = batch
            return sentinel

        parent = kwargs.pop("parent", None) or _make_mock_parent()
        with patch("tools.delegate_tool_config._load_config",
                   return_value={"max_spawn_depth": 2}), \
             patch("tools.delegate_tool_routes._resolve_delegation_credentials") as mock_creds, \
             patch("tools.delegate_tool._run_batch", side_effect=fake_run_batch):
            mock_creds.return_value = {
                "provider": None, "base_url": None,
                "api_key": None, "api_mode": None, "model": None,
            }
            result = delegate_task(parent_agent=parent, **kwargs)
        return result, captured.get("batch")

    def test_steer_shaped_spawn_salvages_message_as_goal(self):
        """{action:'spawn', subagent_id, message} with no tasks becomes a
        one-entry batch whose goal is the message (was 'No tasks provided')."""
        result, batch = self._run_capturing_batch(
            action="spawn",
            subagent_id="glm-peer-research",
            message="Research task, no side effects, web only.",
        )
        self.assertNotIn("No tasks provided", result)
        self.assertIsNotNone(batch, f"expected dispatch, got: {result!r}")
        self.assertEqual(len(batch.task_list), 1)
        self.assertEqual(batch.task_list[0]["goal"], "Research task, no side effects, web only.")

    def test_top_level_message_without_action_salvages(self):
        """A bare top-level `message` (no action) also salvages into a batch."""
        result, batch = self._run_capturing_batch(message="Summarize the repo README.")
        self.assertNotIn("No tasks provided", result)
        self.assertIsNotNone(batch)
        self.assertEqual(len(batch.task_list), 1)
        self.assertEqual(batch.task_list[0]["goal"], "Summarize the repo README.")

    def test_genuine_steer_unknown_subagent_not_salvaged(self):
        """action='steer' with an unknown subagent_id still returns the
        control-path error, never a salvaged spawn."""
        result = delegate_task(
            action="steer", subagent_id="no-such-child", message="hi",
            parent_agent=_make_mock_parent(),
        )
        self.assertIn("No live subagent", result)
        self.assertNotIn("SALVAGE_SENTINEL", result)

    def test_empty_args_still_teach(self):
        """No tasks, no goal, no message: the teaching error stays."""
        result = delegate_task(parent_agent=_make_mock_parent())
        self.assertIn("No tasks provided", result)

    def test_tasks_present_message_not_promoted(self):
        """tasks=[...] present: `message` must NOT override the batch goal."""
        result, batch = self._run_capturing_batch(
            tasks=[{"goal": "Real batch goal"}],
            message="Should be ignored",
        )
        self.assertNotIn("No tasks provided", result)
        self.assertIsNotNone(batch)
        self.assertEqual(len(batch.task_list), 1)
        self.assertEqual(batch.task_list[0]["goal"], "Real batch goal")


if __name__ == "__main__":
    unittest.main()
