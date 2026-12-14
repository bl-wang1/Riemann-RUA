"""Check which history reaches the model and which evidence stays archived."""

import copy
import unittest

from riemann_rua.core.agent.context import ContextProjector


class ContextCompactionTest(unittest.TestCase):
    def test_proactive_projection_keeps_complete_recent_turns_and_uses_cell_ids(self):
        messages = [{"role": "system", "content": "rules"},
                    {"role": "user", "content": "task"}]
        cell_receipts = {}
        for turn in range(8):
            call_id = f"call-{turn}"
            messages.append({"role": "assistant", "content": "",
                             "tool_calls": [{"id": call_id, "type": "function",
                                             "function": {"name": "python", "arguments": "{}"}}]})
            cell_receipts[len(messages)] = (call_id, {
                "cell_id": f"cell-{turn:06d}", "status": "ok", "calls": ("look",),
                "step_before": turn, "step_after": turn, "exception": None,
            })
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "content": f"Full turn {turn} output " + "old output detail " * 60})
        body = {"messages": messages, "max_tokens": 1024}
        original = copy.deepcopy(body)
        projector = ContextProjector(proactive_recent_turns=6)
        projector.cell_receipts = cell_receipts

        projected, receipt = projector.project(body)

        self.assertEqual((receipt["archived_turns"], receipt["retained_turns"]), (2, 6))
        self.assertEqual(projected["messages"][:2], messages[:2])
        ledger = projected["messages"][2]["content"]
        self.assertIn('"cell": "cell-000000"', ledger)
        self.assertIn('"cell": "cell-000001"', ledger)
        self.assertNotIn("Full turn 0 output", ledger)
        self.assertEqual(projected["messages"][3:], messages[6:])
        self.assertEqual(body, original)
        self.assertEqual(ContextProjector().project(body)[0], original)

    def test_progress_projection_strips_only_older_harness_suffixes(self):
        from riemann_rua.core.agent.conversation import Conversation, ToolResult

        full = Conversation("rules")
        compact = Conversation("rules", compact_progress_history=True)
        for conversation in (full, compact):
            conversation.tool("first", ToolResult("Printed Progress check: preserve this",
                                                  "Old host progress\nOld host geometry"))
            conversation.tool("second", ToolResult("New cell output", "Latest host progress"))
            conversation.tool("third", "Plain tool output")

        self.assertEqual(compact.for_record(), full.for_record())
        self.assertEqual(compact.wire()[1]["content"], "Printed Progress check: preserve this")
        self.assertIn("Old host geometry", full.wire()[1]["content"])
        self.assertEqual(compact.wire()[2:], full.wire()[2:])


if __name__ == "__main__":
    unittest.main()
