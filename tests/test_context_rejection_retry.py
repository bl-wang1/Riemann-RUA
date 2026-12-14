"""Only a complete pre-generation context rejection permits one smaller request.

The small error fixture preserves the real refusal's lower-bound wording, not
its raw scene images or a claim to reproduce the provider's exact tokenizer.
"""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx

from riemann_rua.core.agent.loop import AgentLoop, LoopLimits, TOOLS
from riemann_rua.core.models.client import ModelClient
from riemann_rua.core.models.protocol import GatewayError
from tests.test_agent_loop import Conversation, call


CONTEXT_ERROR = {'error': {'message':
    "This model's maximum context length is 32768 tokens. However, you requested 2048 output "
    "tokens and your prompt contains at least 30721 input tokens, for a total of at least "
    "32769 tokens. Please reduce the length of the input prompt or the number of requested "
    "output tokens. (parameter=input_tokens, value=30721)",
    'type': 'BadRequestError', 'param': 'input_tokens', 'code': 400}}


def transcript():
    messages = [{'role': 'system', 'content': 'protected public contract'},
                {'role': 'user', 'content': 'protected public task'}]
    for index in range(6):
        messages += [{'role': 'assistant', 'tool_calls': [call(id=f'old-{index}')]},
                     {'role': 'tool', 'tool_call_id': f'old-{index}',
                      'content': 'actual public feedback ' * 200}]
    return messages


def answer(*, length=False):
    message = {'role': 'assistant', 'content': 'bounded response' if length else '',
               'tool_calls': [] if length else [call(id='new-action')]}
    return {'choices': [{'message': message, 'finish_reason': 'length' if length else 'tool_calls'}],
            'usage': {'prompt_tokens': 2000, 'completion_tokens': 40}}


class ContextRejectionRetryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.requests, self.events = [], []
        self.client = ModelClient('http://localhost/v1', 'synthetic-local-key', 'fixture',
            artifacts=self.root, max_tokens=2048, reasoning_effort='', log=self.events.append,
            model_config={'context_window_tokens': 32768, 'tool_choice': 'required', 'context_reprojection_retries': 1})
        self.client._http.close()
        self.addCleanup(self.client.close)

    def transport(self, handler):
        def observed(request):
            number = len(self.requests) + 1
            raw = self.root / 'model' / f'attempt-{number:06d}' / 'request.raw.json'
            self.assertEqual(raw.read_bytes(), request.content)
            self.requests.append(json.loads(request.content))
            return handler(request, number)
        self.client._http = httpx.Client(transport=httpx.MockTransport(observed))

    def ask(self, messages=None, **kwargs):
        return self.client.ask(messages if messages is not None else transcript(), TOOLS,
                               deadline=kwargs.pop('deadline', time.monotonic() + 30), **kwargs)

    def test_context_rejection_gets_smaller_attempt_and_only_one_executable_reply(self):
        self.transport(lambda request, number: httpx.Response(
            400 if number == 1 else 200, json=CONTEXT_ERROR if number == 1 else answer()))
        conversation = Conversation()
        conversation.messages = transcript()
        original = copy.deepcopy(conversation.messages)
        executed, replies = [], []
        loop = AgentLoop(conversation, self.client, TOOLS,
            lambda item: executed.append(item) or 'Actual command executed once',
            LoopLimits(3, time.monotonic() + 30),
            stop_reason=lambda: 'episode_over' if executed else None,
            event=lambda kind, data: replies.append(data) if kind == 'reply' else None,
            model_error_types=(GatewayError,))
        result = loop.run()
        self.assertEqual((result.turns, result.tool_calls, len(executed)), (1, 1, 1))
        self.assertEqual(replies[0]['attempts'], 2)
        first, second = self.requests
        self.assertNotIn('context_reprojection_retries', first)
        self.assertEqual(first['messages'], original)
        self.assertEqual(second['messages'][:2], original[:2])
        self.assertEqual(second['messages'][-2:], original[-2:])
        self.assertLess(len(second['messages']), len(first['messages']))
        self.assertEqual(second['max_tokens'], first['max_tokens'])
        self.assertEqual(second['max_tokens'], 2048)
        self.assertEqual(second['tools'], first['tools'])
        self.assertEqual(conversation.messages[:len(original)], original)
        for number, status in ((1, 400), (2, 200)):
            folder = self.root / 'model' / f'attempt-{number:06d}'
            self.assertEqual(json.loads((folder / 'http.json').read_text())['status'], status)
            self.assertTrue((folder / 'response.raw.json').is_file())
        decision = json.loads((self.root / 'model/attempt-000001/context-reprojection.json').read_text())
        self.assertEqual(decision['rejection']['reported_input_tokens_lower_bound'], 30721)
        self.assertTrue(decision['rejection']['input_count_is_lower_bound'])
        self.assertFalse(decision['physical_actions_replayed'])
        receipts = [json.loads((self.root / 'model' / f'attempt-{n:06d}/context.json').read_text())
                    for n in (1, 2)]
        self.assertLess(receipts[1]['retained_turns'], receipts[0]['retained_turns'])
        self.assertLessEqual(receipts[1]['estimated_input_tokens'],
                             int(receipts[0]['estimated_input_tokens'] * .75))

    def test_a_second_context_rejection_is_not_retried(self):
        self.transport(lambda *_: httpx.Response(400, json=CONTEXT_ERROR))
        with self.assertRaises(GatewayError) as failed:
            self.ask()
        self.assertEqual(failed.exception.kind, 'refused')
        self.assertEqual(len(self.requests), 2)
        self.assertFalse((self.root / 'model/attempt-000003').exists())

    def test_unrelated_refusal_server_error_timeout_and_success_are_not_reprojected(self):
        cases = ('other400', 'server500', 'timeout', 'length200', 'rate429', 'sampled400')
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                client = ModelClient('http://localhost/v1', 'synthetic', 'fixture', artifacts=folder,
                                     max_tokens=2048, reasoning_effort='', model_config={'context_reprojection_retries': 1})
                client._http.close()
                seen = []
                def handler(request):
                    seen.append(request)
                    if case == 'timeout':
                        raise httpx.ReadTimeout('fixture timeout', request=request)
                    if case == 'length200':
                        return httpx.Response(200, json=answer(length=True))
                    if case == 'sampled400':
                        return httpx.Response(400, json={**CONTEXT_ERROR, 'usage': {'completion_tokens': 1}})
                    return httpx.Response({'other400': 400, 'server500': 500, 'rate429': 429}[case],
                        json=({'error': {'message': 'invalid image_url', 'param': 'image_url'}}
                              if case == 'other400' else CONTEXT_ERROR))
                client._http = httpx.Client(transport=httpx.MockTransport(handler))
                try:
                    with patch.object(client, '_sleep', side_effect=GatewayError('fixture deadline', 'time')):
                        if case == 'length200':
                            self.assertEqual(client.ask(transcript(), TOOLS,
                                deadline=time.monotonic() + 30).finish_reason, 'length')
                        else:
                            with self.assertRaises((GatewayError, httpx.ReadTimeout)):
                                client.ask(transcript(), TOOLS, deadline=time.monotonic() + 30)
                    self.assertEqual(len(seen), 1)
                    self.assertFalse((Path(folder) / 'model/attempt-000001/context-reprojection.json').exists())
                finally:
                    client.close()

    def test_protected_anchors_prevent_retry_when_no_smaller_legal_projection_fits(self):
        messages = transcript()[:2] + transcript()[-4:]
        messages[0]['content'] = 'protected' * 2000
        self.transport(lambda *_: httpx.Response(400, json=CONTEXT_ERROR))
        with self.assertRaises(GatewayError) as failed:
            self.ask(messages)
        self.assertEqual(failed.exception.kind, 'refused')
        self.assertEqual(len(self.requests), 1)
        self.assertTrue((self.root / 'model/attempt-000001/context-reprojection-not-sent.json').is_file())

    def test_a_single_protected_turn_cannot_be_removed_to_retry(self):
        self.transport(lambda *_: httpx.Response(400, json=CONTEXT_ERROR))
        with self.assertRaises(GatewayError):
            self.ask(transcript()[:2] + transcript()[-2:])
        self.assertEqual(len(self.requests), 1)
        decision = json.loads((self.root / 'model/attempt-000001/context-reprojection.json').read_text())
        self.assertFalse(decision['retry_planned'])

    def test_stop_prevents_second_network_attempt(self):
        stopped = [False]
        def handler(*_):
            stopped[0] = True
            return httpx.Response(400, json=CONTEXT_ERROR)
        self.transport(handler)
        with self.assertRaises(GatewayError) as failed:
            self.ask(stop=lambda: stopped[0])
        self.assertEqual(failed.exception.kind, 'stopped')
        self.assertEqual(len(self.requests), 1)

    def test_expired_deadline_prevents_second_network_attempt(self):
        clock = [100.]
        def handler(*_):
            clock[0] = 111.
            return httpx.Response(400, json=CONTEXT_ERROR)
        self.transport(handler)
        with patch('riemann_rua.core.models.client.time.monotonic', lambda: clock[0]):
            with self.assertRaises(GatewayError) as failed:
                self.ask(deadline=110.)
        self.assertEqual(failed.exception.kind, 'time')
        self.assertEqual(len(self.requests), 1)

    def test_default_and_explicit_zero_preserve_request_bytes_settings_and_refusal(self):
        expected = {'model': 'fixture', 'messages': transcript(), 'tools': TOOLS,
                    'tool_choice': 'required', 'max_tokens': 2048,
                    'temperature': 0., 'parallel_tool_calls': False}
        expected_bytes = json.dumps(expected, ensure_ascii=False).encode('utf-8')
        expected_settings = {'model': 'fixture', 'reasoning_effort': '', 'max_tokens': 2048,
            'tool_choice': 'required', 'request_timeout_s': 900., 'stream': False,
            'temperature': 0., 'extra_body': {}, 'context_window_tokens': 32768,
            'context_policy': 'riemann-rua-complete-turns-v2'}
        for flag in (None, 0):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as folder:
                config = {'tool_choice': 'required'}
                if flag is not None:
                    config['context_reprojection_retries'] = flag
                client = ModelClient('http://localhost/v1', 'synthetic', 'fixture', artifacts=folder,
                                     max_tokens=2048, reasoning_effort='', model_config=config)
                client._http.close()
                seen = []
                def handler(request):
                    seen.append(request.content)
                    return httpx.Response(400, json=CONTEXT_ERROR)
                client._http = httpx.Client(transport=httpx.MockTransport(handler))
                try:
                    with self.assertRaises(GatewayError) as error:
                        client.ask(transcript(), TOOLS, deadline=time.monotonic() + 30)
                    self.assertEqual((error.exception.kind, error.exception.status), ('refused', 400))
                    self.assertEqual(seen, [expected_bytes])
                    self.assertEqual(client.settings(), expected_settings)
                    self.assertNotIn('input_token_limit', client.context_receipt)
                    self.assertNotIn('retained_turn_limit', client.context_receipt)
                    self.assertFalse(list(Path(folder).rglob('context-reprojection*.json')))
                finally:
                    client.close()

    def test_flag_is_strictly_zero_or_one_and_never_a_model_body_parameter(self):
        for invalid in (True, False, 1.0, '1', 2, -1, None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'integer 0 or 1'):
                ModelClient('http://localhost/v1', 'synthetic', 'fixture', artifacts=self.root,
                            model_config={'context_reprojection_retries': invalid})
        self.assertEqual(self.client.settings()['context_reprojection_retries'], 1)
        self.client.model_config['extra_body'] = {'context_reprojection_retries': 1, 'top_p': .9}
        body = self.client.body(transcript(), TOOLS)
        self.assertNotIn('context_reprojection_retries', body)
        self.assertEqual(body['top_p'], .9)

    def test_enabled_normal_success_keeps_original_reply_statistics(self):
        clock = [100.]
        original_project = self.client.context.project
        def projection(*args, **kwargs):
            clock[0] += 2.
            return original_project(*args, **kwargs)
        def handler(*_):
            clock[0] = 107.
            return httpx.Response(200, json=answer())
        self.transport(handler)
        with patch('riemann_rua.core.models.client.time.monotonic', lambda: clock[0]), \
             patch.object(self.client.context, 'project', side_effect=projection):
            reply = self.ask(deadline=130.)
        self.assertEqual(reply.attempts, 1)
        # Gateway measures after request construction; don't replace its five seconds with seven.
        self.assertEqual(reply.seconds, 5.)
        self.assertEqual(len(self.requests), 1)
        self.assertFalse(list(self.root.rglob('context-reprojection*.json')))

    def test_choices_usage_and_malformed_refusals_never_enter_reprojection(self):
        cases = ({**CONTEXT_ERROR, 'choices': []}, {**CONTEXT_ERROR, 'choices': answer()['choices']},
                 {**CONTEXT_ERROR, 'usage': {}}, {**CONTEXT_ERROR, 'usage': {'completion_tokens': 1}},
                 {'error': 'maximum context length'}, ['not an error object'], None)
        for payload in cases:
            with self.subTest(payload_type=type(payload).__name__), tempfile.TemporaryDirectory() as folder:
                client = ModelClient('http://localhost/v1', 'synthetic', 'fixture', artifacts=folder,
                    max_tokens=2048, model_config={'context_reprojection_retries': 1})
                client._http.close()
                seen = []
                def handler(request):
                    seen.append(request)
                    return (httpx.Response(400, content=b'{"error":') if payload is None else
                            httpx.Response(400, json=payload))
                client._http = httpx.Client(transport=httpx.MockTransport(handler))
                try:
                    with self.assertRaises(GatewayError):
                        client.ask(transcript(), TOOLS, deadline=time.monotonic() + 30)
                    self.assertEqual(len(seen), 1)
                    self.assertFalse(list(Path(folder).rglob('context-reprojection*.json')))
                finally:
                    client.close()

    def test_explicit_context_code_is_eligible_and_limits_do_not_leak_into_next_ask(self):
        coded = {'error': {'message': 'Input too long', 'code': 'context_length_exceeded'}}
        self.transport(lambda request, number: httpx.Response(
            400 if number <= 2 else 200, json=coded if number <= 2 else answer()))
        with self.assertRaises(GatewayError):
            self.ask()
        self.assertEqual(len(self.requests), 2)
        self.assertIsNone(self.client._retry_projection)
        self.assertFalse(self.client._context_refusal)
        reply = self.ask()
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(reply.attempts, 1)
        self.assertEqual(self.requests[-1]['messages'], transcript())
        receipt = json.loads((self.root / 'model/attempt-000003/context.json').read_text())
        self.assertNotIn('input_token_limit', receipt)


if __name__ == '__main__':
    unittest.main()
