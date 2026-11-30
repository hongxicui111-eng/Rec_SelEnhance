"""Monotonic LLM retry deadlines with fake SDK requests and a virtual clock."""

import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.llm_client import LLMClient


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def response(content="verified response"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class LLMDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.create = Mock(return_value=response())
        self.api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))
        self.api.with_options = Mock(return_value=self.api)
        self.client = LLMClient("http://example.invalid/v1")
        self.client._client = self.api
        self.messages = [{"role": "user", "content": "task"}]

    def chat(self, **kwargs):
        with patch("agent.llm_client.time.monotonic", self.clock.monotonic), \
                patch("agent.llm_client.time.sleep", self.clock.sleep), \
                contextlib.redirect_stdout(io.StringIO()):
            return self.client.chat(self.messages, **kwargs)

    def test_remaining_deadline_reaches_sdk_and_internal_retries_are_disabled(self):
        def call(**kwargs):
            self.clock.now += 2
            if self.create.call_count == 1:
                raise TimeoutError("backend timed out")
            return response()
        self.create.side_effect = call
        result = self.chat(request_timeout=10)
        self.assertEqual(result, "verified response")
        self.assertEqual([item.kwargs["timeout"] for item in self.create.call_args_list], [10, 6])
        self.assertEqual(self.clock.sleeps, [2])
        self.assertEqual(self.api.with_options.call_count, 2)
        self.api.with_options.assert_called_with(max_retries=0)
        self.assertIsNone(self.client.last_error)

    def test_large_total_budget_does_not_extend_the_per_request_timeout(self):
        self.client.timeout = 7
        def call(**kwargs):
            self.clock.now += kwargs["timeout"]
            if self.create.call_count == 1:
                raise TimeoutError("backend timed out")
            return response()
        self.create.side_effect = call
        self.assertEqual(self.chat(request_timeout=100), "verified response")
        self.assertEqual([item.kwargs["timeout"] for item in self.create.call_args_list], [7, 7])
        self.assertLessEqual(self.clock.now - 100, 100)

    def test_rate_limit_backoff_is_capped_and_preserves_original_failure(self):
        def call(**kwargs):
            self.clock.now += 2
            raise RuntimeError("429 rate limit")
        self.create.side_effect = call
        self.assertIsNone(self.chat(request_timeout=5))
        self.assertEqual(self.clock.sleeps, [3])
        self.assertEqual(self.create.call_count, 1)
        self.assertEqual(self.client.last_error["stop_reason"], "time_budget_exhausted")
        self.assertEqual(self.client.last_error["cause"]["message"], "429 rate limit")

    def test_late_success_is_not_returned_as_an_authorized_action(self):
        def call(**kwargs):
            self.clock.now += 4
            return response('{"action":"apply_patch","arguments":{}}')
        self.create.side_effect = call
        self.assertIsNone(self.chat(request_timeout=1))
        self.assertEqual(self.create.call_args.kwargs["timeout"], 1)
        self.assertEqual(self.client.last_error["stop_reason"], "time_budget_exhausted")

    def test_zero_budget_and_preprocessing_expiration_never_call_sdk(self):
        self.assertIsNone(self.chat(request_timeout=0))
        self.create.assert_not_called()
        original = self.client._fit_messages_to_context
        def fit(*args, **kwargs):
            self.clock.now += 2
            return original(*args, **kwargs)
        self.client._fit_messages_to_context = fit
        self.assertIsNone(self.chat(request_timeout=1))
        self.create.assert_not_called()

    def test_final_attempt_does_not_sleep_and_error_details_survive(self):
        self.client.max_retries = 1
        self.create.side_effect = RuntimeError("503 service unavailable")
        self.assertIsNone(self.chat(request_timeout=100))
        self.assertEqual(self.clock.sleeps, [])
        self.assertEqual(self.client.last_error["message"], "503 service unavailable")

    def test_ordinary_chat_keeps_the_existing_request_shape(self):
        self.assertEqual(self.chat(), "verified response")
        self.assertNotIn("timeout", self.create.call_args.kwargs)
        self.api.with_options.assert_not_called()

    def test_sdk_constructor_has_no_nested_retry_budget(self):
        constructor = Mock(return_value=self.api)
        client = LLMClient("http://example.invalid/v1", timeout=60)
        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=constructor)}):
            self.assertIs(client.client, self.api)
        self.assertEqual(constructor.call_args.kwargs["max_retries"], 0)
        self.assertEqual(constructor.call_args.kwargs["timeout"], 60)

    def test_invalid_timeout_is_rejected_without_sdk_access(self):
        for value in (float("nan"), float("inf"), True, "5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.chat(request_timeout=value)
        self.create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
