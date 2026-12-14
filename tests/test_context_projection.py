"""Complete call/result units survive projection; evidence never changes."""
import copy
import json
import unittest

from riemann_rua.core.agent.context import ContextBudgetError, ContextProjector


class ContextProjectionTest(unittest.TestCase):
    def test_large_transcript_projects_atomic_turns_and_preserves_original(self):
        messages = [{"role": "system", "content": "contract"}, {"role": "user", "content": "task"}]
        for i in range(12):
            messages += [{"role": "assistant", "tool_calls": [{"id": str(i), "function": {
                "name": "python", "arguments": json.dumps({"code": "print(robot.state())"})}}]},
                {"role": "tool", "tool_call_id": str(i), "content": "public-feedback-" * 500}]
        body = {"messages": messages, "max_tokens": 1000}
        original = copy.deepcopy(body)
        sent, receipt = ContextProjector(16000).project(body)
        self.assertEqual(body, original)
        self.assertTrue(receipt["compacted"])
        self.assertLessEqual(receipt["estimated_input_tokens"] + 1000 + 1024, 16000)
        calls = {c["id"] for m in sent["messages"] for c in m.get("tool_calls", [])}
        results = {m["tool_call_id"] for m in sent["messages"] if m["role"] == "tool"}
        self.assertEqual(calls, results)
        self.assertIn("11", calls)
        self.assertEqual(sent["messages"][-1], original["messages"][-1])

    def test_oversized_protected_task_fails_before_network(self):
        with self.assertRaises(ContextBudgetError):
            ContextProjector(4096).project({"messages": [{"role": "system", "content": "x" * 10000}], "max_tokens": 1000})

    def test_rejection_limits_remove_complete_turns_without_changing_healthy_projection(self):
        body = {'messages': [{'role': 'system', 'content': 'protected contract'},
                            {'role': 'user', 'content': 'protected task'}], 'max_tokens': 2048}
        for index in range(6):
            body['messages'] += [{'role': 'assistant', 'tool_calls': [{'id': str(index),
                'function': {'name': 'python', 'arguments': json.dumps({'code': f'print({index})'})}}]},
                {'role': 'tool', 'tool_call_id': str(index), 'content': 'public feedback ' * 200}]
        original = copy.deepcopy(body)
        projector = ContextProjector()
        healthy, first = projector.project(body)
        self.assertEqual(healthy, original)
        limits = {'retained_turn_limit': first['retained_turns'] - 1,
                  'input_token_limit': int(first['estimated_input_tokens'] * .75)}
        smaller, receipt = projector.project(body, **limits)
        self.assertLess(receipt['retained_turns'], first['retained_turns'])
        self.assertLessEqual(receipt['estimated_input_tokens'], limits['input_token_limit'])
        self.assertEqual(smaller['messages'][:2], body['messages'][:2])
        self.assertEqual(smaller['messages'][-2:], body['messages'][-2:])
        self.assertEqual(smaller['max_tokens'], 2048)
        self.assertEqual(body, original)
        self.assertEqual({call['id'] for message in smaller['messages']
                          for call in message.get('tool_calls', [])},
                         {message['tool_call_id'] for message in smaller['messages'] if message['role'] == 'tool'})

    def test_rejection_limit_cannot_drop_the_newest_turn_or_task_anchors(self):
        body = {'messages': [{'role': 'system', 'content': 'contract' * 300},
                            {'role': 'assistant', 'content': 'newest' * 300},
                            {'role': 'user', 'content': 'actual feedback'}], 'max_tokens': 2048}
        with self.assertRaises(ContextBudgetError):
            ContextProjector().project(body, input_token_limit=1000, retained_turn_limit=1)

    def test_images_are_counted_without_treating_base64_as_text(self):
        body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x" * 100000}}]}]}
        projector = ContextProjector()
        self.assertLess(projector.estimate(body), 2000)
        projector.last_raw = 5000
        projector.last_image_tokens = 1536
        projector.calibrate(8000)
        high = projector.scale
        self.assertGreater(high, 1.)
        projector.calibrate(3000)
        self.assertLess(projector.scale, high)
        self.assertGreaterEqual(projector.scale, .5)

    def test_optional_limits_leave_default_body_and_receipt_unchanged(self):
        body = {"messages": [{"role": "system", "content": "protected contract"},
                             {"role": "user", "content": "protected task"}], "max_tokens": 2048}
        default, receipt = ContextProjector().project(body)
        explicit, explicit_receipt = ContextProjector().project(
            body, input_token_limit=None, retained_turn_limit=None)
        self.assertEqual(default, body)
        self.assertEqual(explicit, default)
        self.assertEqual(explicit_receipt, receipt)
        self.assertNotIn("input_token_limit", receipt)
        self.assertNotIn("retained_turn_limit", receipt)

    def test_only_explicit_positive_integer_limits_are_allowed(self):
        body = {"messages": [{"role": "user", "content": "task"}], "max_tokens": 2048}
        for key in ("input_token_limit", "retained_turn_limit"):
            for invalid in (0, -1, True, False, "1", 1.0):
                with self.subTest(key=key, invalid=invalid), self.assertRaises(ContextBudgetError):
                    ContextProjector().project(body, **{key: invalid})
