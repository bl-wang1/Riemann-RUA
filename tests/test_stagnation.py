"""Exercise the same public evidence detector used by live and offline turns."""

import unittest

from riemann_rua.harness.stagnation import StagnationTracker


class StagnationTest(unittest.TestCase):
    def setUp(self):
        self.tracker = StagnationTracker()

    def observe(self, turn, seconds=None, **evidence):
        row = {"step_before": 0, "step_after": 0, "images": ["jpeg-a"],
               "calls": [{"name": "look", "args": "'head'"}],
               "outputs": ["[picture attached: head]"]}
        row.update(evidence)
        return self.tracker.observe(turn=turn, seconds=turn * 20 if seconds is None else seconds, **row)

    def test_warn_once_then_stop_after_recovery_and_minimum_time(self):
        events = [event for turn in range(1, 9) if (event := self.observe(turn))]
        self.assertEqual([(e["decision"], e["turn"], e["stalled_seconds"]) for e in events],
                         [("warn", 3, 40), ("stop", 6, 100)])
        self.setUp()
        self.assertEqual([e["decision"] for i in range(1, 9) if (e := self.observe(i, seconds=i * 5))],
                         ["warn"])

    def test_same_jpeg_ignores_marks_outside_crop_but_changed_pixels_reset(self):
        for turn in (1, 2, 3):
            event = self.observe(turn, calls=[{"name": "look", "args": f"marks=['T{turn}', ...]"}],
                                 outputs=[f"[picture attached: head]\n  note: mark T{turn} at (202, 213) "
                                          "is outside the head picture region"])
        self.assertEqual(event["decision"], "warn")
        self.assertIsNone(self.observe(4, images=["jpeg-with-new-pixels"]))
        self.assertIsNone(self.observe(5, images=["jpeg-with-new-pixels"], outputs=["A new target was found"]))

    def test_motion_progress_and_turn_gap_reset_the_window(self):
        self.observe(1)
        self.observe(2)
        self.assertIsNone(self.observe(4))
        self.assertIsNone(self.observe(5, step_after=1))
        self.assertIsNone(self.observe(6))
        self.assertIsNone(self.observe(7))
        self.assertEqual(self.observe(8)["first_turn"], 6)

    def test_repeated_failed_motion_needs_identical_public_pose_and_frames(self):
        failure = [{"name": "goto", "args": "'left', (0.1, 0.2, 0.3)", "error": "Blocked: no progress"}]
        for turn in (1, 2, 3):
            self.assertIsNone(self.observe(turn, step_before=turn, step_after=turn + 1, calls=failure))
        for turn in (4, 5, 6):
            event = self.observe(turn, step_before=turn, step_after=turn + 1, calls=failure,
                                 before_state="pose+frames", after_state="pose+frames")
        self.assertEqual(event["reason"], "repeated_failed_motion")
        self.assertIsNone(self.observe(7, step_before=7, step_after=8, calls=failure,
                                       before_state="pose+frames", after_state="new scene"))


if __name__ == "__main__":
    unittest.main()
