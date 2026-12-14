"""Late answers are archived but never forwarded as executable tool calls."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from riemann_rua.core.models.protocol import GatewayError
from riemann_rua.core.runtime import PythonRuntime as Kernel
from riemann_rua.harness.episode import HarnessEpisode
from tests.helpers import gateway_for


class ActorBudgetTest(unittest.TestCase):
    def test_real_kernel_stops_next_sdk_call_after_deadline_without_replay(self):
        clock, calls = [100.], []
        def dispatch(name, args, kwargs):
            calls.append(name)
            clock[0] = 101.
            return {"acknowledged": True}
        episode = HarnessEpisode.__new__(HarnessEpisode)
        episode.deadline = 100.5
        episode.session = SimpleNamespace(dispatch=dispatch)
        with tempfile.TemporaryDirectory() as folder:
            kernel = Kernel(Path(folder)/"workspace", episode._dispatch_before_deadline,
                            cpu_s=5, idle_s=15, total_s=30)
            try:
                kernel.start()
                with patch("riemann_rua.harness.episode.time", SimpleNamespace(monotonic=lambda: clock[0])):
                    result = kernel.run("print(robot.wait(1)); robot.wait(1)")
                self.assertTrue(result.stopped)
                self.assertEqual(calls, ["wait"])
            finally:
                kernel.close()

    def test_late_success_is_archived_and_preserved_as_reply(self):
        with tempfile.TemporaryDirectory() as folder:
            gateway = gateway_for(folder, {})("http://localhost/v1", "local", "fixture", request_timeout_s=600)
            gateway._http.close()
            clock = [100.]
            seen = []
            def handler(request):
                clock[0] = 111.
                seen.append(request)
                return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{
                    "id": "completed-reply", "function": {"name": "python", "arguments": "{}"}}]}}]})
            gateway._http = httpx.Client(transport=httpx.MockTransport(handler))
            with patch("riemann_rua.core.models.client.time.monotonic", lambda: clock[0]):
                reply = gateway.ask([{"role": "user", "content": "fixture"}], [], deadline=110.)
            self.assertEqual(reply.calls[0]["id"], "completed-reply")
            self.assertEqual(len(seen), 1)
            attempt = Path(folder)/"model/attempt-000001"
            self.assertTrue((attempt/"response.raw.json").exists())
            gateway.close()

    def test_actor_timeout_differs_from_early_transport_failure(self):
        for actor_timeout in (False, True):
            with self.subTest(actor_timeout=actor_timeout), tempfile.TemporaryDirectory() as folder:
                gateway = gateway_for(folder, {"retries": 0})("http://localhost/v1", "local", "fixture", request_timeout_s=600)
                gateway._http.close()
                clock = [100.]
                def handler(request):
                    # The timeout is clipped to the actor's remaining 10 s.
                    self.assertLessEqual(request.extensions["timeout"]["read"], 10.)
                    clock[0] = 111. if actor_timeout else 105.
                    raise httpx.ReadTimeout("fixture", request=request)
                gateway._http = httpx.Client(transport=httpx.MockTransport(handler))
                with patch("riemann_rua.core.models.client.time.monotonic", lambda: clock[0]):
                    with self.assertRaises(GatewayError if actor_timeout else httpx.ReadTimeout):
                        gateway.ask([{"role": "user", "content": "fixture"}], [], deadline=110.)
                record = json.loads((Path(folder)/"model/attempt-000001/transport-error.json").read_text())
                self.assertEqual(record["classification"], "actor_wall_time_limit" if actor_timeout else "infrastructure_transport")
                self.assertTrue(record["response_unknown"])
                self.assertFalse(record["retry"])
                gateway.close()
