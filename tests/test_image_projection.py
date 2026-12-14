"""Exact duplicate images use references only in the selected outbound request."""

import copy
import unittest

from riemann_rua.core.agent.context import ContextProjector
from riemann_rua.core.agent.image_projection import deduplicate_image_messages


def picture_message(number, caption, jpeg, **image_options):
    return {"role": "user", "content": [
        {"type": "text", "text": f"[picture {number}: {caption}]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg, **image_options}},
    ]}


def images(messages):
    return [part for message in messages if isinstance(message.get("content"), list)
            for part in message["content"] if part["type"] == "image_url"]


class ImageProjectionTest(unittest.TestCase):
    def test_keeps_captions_distinct_pixels_and_provider_image_detail(self):
        messages = [picture_message(1, "pinned head at start", "AAAA"),
                    picture_message(2, "current wrist", "AAAA"),
                    picture_message(3, "a marked crop", "AAAB"),
                    picture_message(4, "current wrist at high detail", "AAAA", detail="high")]
        original = copy.deepcopy(messages)
        selected, duplicates = deduplicate_image_messages(messages)
        self.assertEqual(duplicates, 1)
        self.assertEqual(len(images(selected)), 3)
        self.assertEqual(selected[1]["content"][0], original[1]["content"][0])
        self.assertIn("picture 1, attached earlier in this request", selected[1]["content"][1]["text"])
        self.assertEqual(messages, original)

    def test_compaction_reselects_image_from_newest_retained_turn(self):
        body = {"messages": [picture_message(1, "task anchor", "AAAA"),
            {"role": "assistant", "content": "older turn"}, picture_message(2, "older wrist", "AAAB"),
            {"role": "assistant", "content": "newest turn"}, picture_message(3, "latest wrist", "AAAB"),
            picture_message(4, "latest head", "AAAA")], "max_tokens": 500}
        original = copy.deepcopy(body)
        projector = ContextProjector(deduplicate_images=True)
        full, receipt = projector.project(body)
        self.assertEqual(receipt["duplicate_images_replaced"], 2)
        self.assertEqual(len(images(full["messages"])), 2)
        compacted, receipt = projector.project(body, retained_turn_limit=1)
        self.assertEqual(receipt["duplicate_images_replaced"], 1)
        self.assertEqual(receipt["retained_turns"], 1)
        self.assertEqual(compacted["messages"][-2], body["messages"][-2])
        self.assertIn("picture 1, attached earlier in this request", compacted["messages"][-1]["content"][1]["text"])
        self.assertEqual(len(images(compacted["messages"])), 2)
        self.assertEqual(body, original)

    def test_token_estimate_and_default_count_actual_payloads(self):
        body = {"messages": [picture_message(i, "head", "AAAA") for i in range(1, 4)], "max_tokens": 500}
        before, baseline = ContextProjector().project(body)
        self.assertEqual(before, body)
        self.assertNotIn("duplicate_images_replaced", baseline)
        projector = ContextProjector(deduplicate_images=True)
        after, receipt = projector.project(body)
        self.assertEqual(len(images(after["messages"])), 1)
        self.assertEqual(receipt["image_budget_tokens"], projector.image_tokens)
        self.assertEqual(projector.estimate(body), projector.estimate(after))
        self.assertLess(receipt["estimated_input_tokens"], baseline["estimated_input_tokens"])

if __name__ == "__main__":
    unittest.main()
