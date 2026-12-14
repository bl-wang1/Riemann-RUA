"""Behavioral transcript checks for the independent Riemann-RUA loop.

No model server, simulator, private grader or native success is exercised here.
"""
import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from riemann_rua.core.agent.loop import AgentLoop, LoopLimits, TOOLS, normalize_call, parse_arguments


def call(name="python", arguments=None, id="call"):
    return {"id": id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments or {"code": "print(robot.state())"})}}


def reply(calls=(), *, reasoning="private fixture reasoning", usage=None, blocks=None):
    return SimpleNamespace(text="reply text", calls=list(calls), reasoning=reasoning,
        usage=usage or {}, raw_message={"_blocks": blocks} if blocks else {},
        finish_reason="tool_calls" if calls else "stop", seconds=.25, attempts=1)


class Conversation:
    def __init__(self):
        self.messages = [{"role": "system", "content": "public fixture contract"},
                         {"role": "user", "content": "public task"}]
        self.dropped = self.thinking_cleared = 0
        self.pending_drop = []

    def trim(self):
        dropped, self.pending_drop = self.pending_drop, []
        return dropped

    def wire(self):
        return copy.deepcopy(self.messages)

    def assistant(self, text, calls, blocks, reasoning):
        self.messages.append({"role": "assistant", "content": text, "tool_calls": calls,
                              "blocks": blocks, "reasoning": reasoning})

    def tool(self, id, text):
        self.messages.append({"role": "tool", "tool_call_id": id, "content": text})

    def user(self, text):
        self.messages.append({"role": "user", "content": text})


class Model:
    def __init__(self, replies):
        self.replies, self.requests = iter(replies), []

    def ask(self, messages, tools, *, deadline, stop):
        self.requests.append({"messages": messages, "tools": tools, "deadline": deadline, "stop": stop()})
        answer = next(self.replies)
        if isinstance(answer, Exception):
            raise answer
        return answer


class ModelError(Exception):
    def __init__(self, kind):
        super().__init__("fixture model error " + kind)
        self.kind = kind


class AgentLoopTest(unittest.TestCase):
    def loop(self, replies, execute=lambda _: "public result", **kwargs):
        conv = kwargs.pop("conversation", Conversation())
        model = Model(replies)
        limits = kwargs.pop("limits", LoopLimits(8, 1000.))
        events = []
        loop = AgentLoop(conv, model, TOOLS, execute, limits,
                         event=lambda kind, data: events.append((kind, data)), **kwargs)
        return loop, conv, model, events

    def test_ordered_tools_pictures_and_finish_skip_preserve_turn_protocol(self):
        state = {"finish": None, "pictures": [], "actions": []}
        trace = []
        def execute(tool):
            name = tool["function"]["name"]
            trace.append("execute:" + name)
            if state["finish"] is not None:
                return "Not run: finish was called earlier in this reply."
            if name == "finish":
                state["finish"] = {"status": "keep_partial", "summary": "fixture"}
                return "Finishing"
            state["actions"].append(tool["id"])
            state["pictures"].append("image:" + tool["id"])
            return "public result:" + tool["id"]
        def before_turn():
            trace.append("before")
            state["pictures"] = []
        def after_turn():
            trace.append("after")
            if state["pictures"]:
                conv.user("Pictures:" + ",".join(state["pictures"]))
        turns = [reply([call(id="a"), call(id="b")]),
                 reply([call("finish", {"status": "keep_partial"}, "f"), call(id="must-not-execute")])]
        loop, conv, model, _ = self.loop(turns, execute, before_turn=before_turn, after_turn=after_turn,
                                        finish_result=lambda: state["finish"])
        with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.):
            result = loop.run()
        self.assertEqual(result.end, "finish")
        self.assertEqual(result.turns, 2)
        self.assertEqual(result.tool_calls, 4)
        self.assertEqual(state["actions"], ["a", "b"])
        self.assertEqual(trace, ["before", "execute:python", "execute:python", "after",
                                 "before", "execute:finish", "execute:python", "after"])
        self.assertEqual([m["role"] for m in conv.messages],
                         ["system", "user", "assistant", "tool", "tool", "user", "assistant", "tool", "tool"])
        self.assertEqual(conv.messages[5]["content"], "Pictures:image:a,image:b")
        self.assertIn("Not run", conv.messages[-1]["content"])
        self.assertEqual(model.requests[1]["messages"][5], conv.messages[5])

    def test_native_terminal_stops_next_request_but_preserves_skipped_call_feedback(self):
        state = {"over": False, "actions": 0}
        def execute(tool):
            if state["over"]:
                return "Not run: native episode over"
            state["actions"] += 1
            state["over"] = True
            return "last native ACK"
        loop, conv, model, _ = self.loop([reply([call(id="a"), call(id="b")])], execute,
            stop_reason=lambda: "episode_over" if state["over"] else None)
        with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.):
            result = loop.run()
        self.assertEqual(result.end, "episode_over")
        self.assertEqual(state["actions"], 1)
        self.assertEqual(len(model.requests), 1)
        self.assertIn("Not run", conv.messages[-1]["content"])

    def test_nudges_are_bounded_and_do_not_run_turn_image_callbacks(self):
        callbacks = []
        loop, conv, _, events = self.loop([reply(), reply(), reply()],
            limits=LoopLimits(8, 1000., nudges=2), nudge_text="fixture continue",
            before_turn=lambda: callbacks.append("before"), after_turn=lambda: callbacks.append("after"))
        with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.):
            result = loop.run()
        self.assertEqual(result.end, "no_tool_call")
        self.assertEqual(result.turns, 3)
        self.assertEqual(callbacks, [])
        self.assertEqual(sum(m.get("content") == "fixture continue" for m in conv.messages), 2)
        self.assertEqual([payload["left"] for kind, payload in events if kind == "nudge"], [1, 0])

    def test_usage_reasoning_and_signed_blocks_reach_recording_before_tools(self):
        blocks = [{"type": "thinking", "thinking": "fixture", "signature": "signature-fixture"}]
        usage = {"prompt": 10, "completion": 6, "cached": 2, "reasoning": 4}
        loop, conv, _, events = self.loop([reply([call()], usage=usage, blocks=blocks)],
                                        limits=LoopLimits(1, 1000., history_reasoning=True))
        with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.):
            result = loop.run()
        self.assertEqual(result.usage, usage)
        self.assertEqual(conv.messages[2]["reasoning"], "private fixture reasoning")
        self.assertEqual(conv.messages[2]["blocks"], blocks)
        self.assertEqual(events[0][1]["reasoning"], "private fixture reasoning")
        self.assertEqual(result.end, "turn_limit")

    def test_reasoning_can_be_omitted_from_wire_history_without_losing_event_evidence(self):
        loop, conv, _, events = self.loop([reply([call()])], limits=LoopLimits(1, 1000.))
        with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.):
            loop.run()
        self.assertIsNone(conv.messages[2]["reasoning"])
        self.assertEqual(events[0][1]["reasoning"], "private fixture reasoning")

    def test_picture_trim_event_keeps_drop_and_thinking_counts(self):
        conv = Conversation()
        conv.pending_drop, conv.dropped, conv.thinking_cleared = [3, 4], 2, 1
        loop, _, _, events = self.loop([reply([call()])], conversation=conv, limits=LoopLimits(1, 1000.))
        with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.):
            loop.run()
        self.assertEqual(events[0], ("pictures_dropped", {"numbers": [3, 4], "total": 2, "thinking_cleared": 1}))

    def test_preexisting_turn_time_and_native_limits_make_no_model_request(self):
        for limits, stop, expected in ((LoopLimits(0, 1000.), lambda: None, "turn_limit"),
                (LoopLimits(1, 99.), lambda: None, "time_limit"),
                (LoopLimits(1, 1000.), lambda: "episode_over", "episode_over")):
            loop, _, model, _ = self.loop([], limits=limits, stop_reason=stop)
            with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.):
                self.assertEqual(loop.run().end, expected)
            self.assertEqual(model.requests, [])

    def test_classified_model_errors_preserve_termination_and_failure_semantics(self):
        for kind, end in (("time", "time_limit"), ("stopped", "episode_over"),
                          ("refused", "gateway_error"), ("failing", "gateway_error")):
            loop, _, _, events = self.loop([ModelError(kind)], model_error_types=(ModelError,))
            with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.):
                result = loop.run()
            self.assertEqual(result.end, end)
            self.assertEqual(bool(result.errors), kind in {"refused", "failing"})
            self.assertEqual(events[-1][0], "model_error")

    def test_unclassified_exception_is_not_hidden_as_a_policy_result(self):
        loop, _, _, _ = self.loop([RuntimeError("fixture bug")], model_error_types=(ModelError,))
        with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.), self.assertRaises(RuntimeError):
            loop.run()

    def test_late_reply_is_recorded_without_executing_any_tool(self):
        clock, executed, callbacks = [100.], [], []
        class LateModel(Model):
            def ask(self, *args, **kwargs):
                value = super().ask(*args, **kwargs)
                clock[0] = 1001.
                return value
        loop, conv, model, events = self.loop([reply([call()])],
            execute=lambda tool: executed.append(tool), after_turn=lambda: callbacks.append("after"))
        loop.model = LateModel([reply([call()])])
        with patch("riemann_rua.core.agent.loop.time.monotonic", side_effect=lambda: clock[0]):
            result = loop.run()
        self.assertEqual(result.end, "time_limit")
        self.assertEqual(executed, [])
        self.assertEqual(callbacks, ["after"])
        self.assertEqual(events[0][0], "reply")
        self.assertIn("Not run", conv.messages[-1]["content"])

    def test_deadline_during_first_tool_does_not_replay_or_start_second(self):
        clock, executed = [100.], []
        def execute(tool):
            executed.append(tool["id"])
            clock[0] = 1001.
            return "first ACK"
        loop, conv, _, _ = self.loop([reply([call(id="first"), call(id="second")])], execute)
        with patch("riemann_rua.core.agent.loop.time.monotonic", side_effect=lambda: clock[0]):
            result = loop.run()
        self.assertEqual(result.end, "time_limit")
        self.assertEqual(executed, ["first"])
        self.assertEqual(conv.messages[-2]["content"], "first ACK")
        self.assertIn("Not run", conv.messages[-1]["content"])

    def test_run_is_one_shot_and_invalid_limits_are_rejected(self):
        loop, _, model, _ = self.loop([], limits=LoopLimits(0, 1000.))
        with patch("riemann_rua.core.agent.loop.time.monotonic", return_value=100.):
            loop.run()
            with self.assertRaises(RuntimeError):
                loop.run()
        self.assertEqual(model.requests, [])
        for values in ((True, 100.), (-1, 100.), (1, float("inf")), (1, 100., -1)):
            with self.assertRaises(ValueError):
                LoopLimits(*values)


class ToolContractTest(unittest.TestCase):
    def test_normalization_preserves_original_arguments_and_unique_fallback_id(self):
        original = {"function": {"name": "python", "arguments": {"code": "1+1"}}}
        saved = copy.deepcopy(original)
        normalized = normalize_call(original, 2, 3)
        self.assertEqual(normalized["id"], "call_2_3")
        self.assertEqual(parse_arguments(normalized), {"code": "1+1"})
        self.assertEqual(original, saved)

    def test_bad_tool_arguments_remain_correctable_errors(self):
        for value in ("[1, 2]", "invalid json", "null"):
            with self.assertRaises(ValueError):
                parse_arguments({"function": {"name": "python", "arguments": value}})


if __name__ == "__main__":
    unittest.main()
