"""Offline checks for durable tool loops; no model, subprocess or network access."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.autonomous_loop import AutonomousLoop
from agent.runtime_session import RuntimeSession
from agent.llm_client import LLMClient


def action(name, **arguments):
    return {"action": name, "arguments": arguments}


class FakeLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return json.dumps(response) if isinstance(response, dict) else response


class FakeTools:
    def __init__(self, handler=None):
        self.calls = []
        self.revision = 0
        self.notes = {}
        self.exports = 0
        self.imports = []
        self.handler = handler

    def describe(self):
        return [
            {"name": "read_file", "description": "Read exact source", "mutating": False,
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                            "required": ["path"], "additionalProperties": False}},
            {"name": "apply_patch", "description": "Apply a checked change", "mutating": True,
             "parameters": {"type": "object", "properties": {"value": {"type": "integer"}},
                            "required": ["value"], "additionalProperties": False}},
            {"name": "update_notes", "description": "Persist working notes", "mutating": True,
             "parameters": {"type": "object", "properties": {"notes": {"type": "object"}},
                            "required": ["notes"], "additionalProperties": False}},
            {"name": "finish", "description": "Verify completion", "mutating": False,
             "parameters": {"type": "object", "additionalProperties": False}},
            {"name": "request_input", "description": "Verify a blocking input request", "mutating": False,
             "parameters": {"type": "object", "additionalProperties": False}},
        ]

    def execute(self, name, arguments):
        self.calls.append((name, copy.deepcopy(arguments)))
        if self.handler:
            return self.handler(name, arguments)
        if name == "update_notes":
            self.notes = arguments["notes"]
            return {"status": "SUCCESS", "notes": self.notes}
        if name == "apply_patch":
            self.revision += 1
            return {"status": "SUCCESS", "revision": self.revision}
        if name == "finish":
            return {"status": "SUCCESS", "terminal": True,
                    "run_result": {"metrics": {"NDCG@5": 0.4}}, "effective_config": {"lr": 0.001}}
        if name == "request_input":
            return {"status": "BLOCKED", "terminal": True, "stop_reason": "missing_data"}
        return {"status": "SUCCESS", "content": "def model():\n    return 1\n"}

    def export_state(self):
        self.exports += 1
        return {"revision": self.revision, "notes": self.notes, "workspace_checkpoint": "initial"}

    def import_state(self, state):
        self.imports.append(copy.deepcopy(state))
        if state.get("revision") != self.revision:
            return {"ok": False, "error": "revision mismatch"}
        self.notes = state.get("notes", {})
        return {"ok": True}


class AutonomousLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.session = RuntimeSession(self.root)
        self.context = {"session_identity": {"project_root": str(self.root)},
                        "facts": {"error": "ORIGINAL_ERROR", "goal": "FIX_MODEL"}}

    def run_loop(self, llm, tools, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return AutonomousLoop(llm, self.session, tools, **kwargs).run("fix model", self.context, mode="repair")

    def resume(self, llm, tools, context=None, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return AutonomousLoop(llm, self.session, tools, **kwargs).run(
                "fix model", context or self.context, mode="repair", resume=True)

    def test_only_tools_can_finish_and_terminal_payload_is_preserved(self):
        calls = {"finish": 0}
        def handler(name, arguments):
            if name == "finish":
                calls["finish"] += 1
                if calls["finish"] == 1:
                    return {"status": "FAILED", "terminal": False, "error": "No verified execution"}
                return {"status": "SUCCESS", "terminal": True, "run_result": {"run_id": "verified-run"}}
            return {"status": "SUCCESS", "content": "complete source"}
        llm = FakeLLM([{"status": "SUCCESS"}, action("finish"), action("read_file", path="model.py"), action("finish")])
        result = self.run_loop(llm, FakeTools(handler))
        self.assertTrue(result["verified_terminal"])
        self.assertFalse(result["blocking"])
        self.assertEqual(result["run_result"], {"run_id": "verified-run"})
        self.assertIn("No verified execution", llm.calls[2]["messages"][1]["content"])
        self.assertEqual(result["session_id"], self.session.session_id)

    def test_strict_arguments_reject_bool_and_allow_corrected_parameters(self):
        tools = FakeTools()
        llm = FakeLLM([action("apply_patch", value=True), action("apply_patch", value=1), action("finish")])
        result = self.run_loop(llm, tools)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(tools.calls[0], ("apply_patch", {"value": 1}))
        self.assertIn("expected integer", llm.calls[1]["messages"][1]["content"])

    def test_bad_json_is_observed_without_eval_and_exhausts_format_budget(self):
        tools = FakeTools()
        llm = FakeLLM(["__import__('os').system('false')",
                       '{"action":"finish","action":"read_file","arguments":{}}',
                       '{"action":"apply_patch","arguments":{"value":NaN}}'])
        result = self.run_loop(llm, tools)
        self.assertEqual(result["stop_reason"], "invalid_response_budget_exhausted")
        self.assertEqual(tools.calls, [])
        self.assertEqual(len([e for e in self.session.events() if e["kind"] == "observation"]), 3)

    def test_complete_large_result_is_externalized_not_sliced_into_prompt(self):
        content = "SOURCE_START\n" + "x = 123\n" * 4000 + "SOURCE_END"
        tools = FakeTools(lambda name, args: {"status": "SUCCESS", "content": content}
                          if name == "read_file" else {"status": "SUCCESS", "terminal": True})
        llm = FakeLLM([action("read_file", path="large.py"), action("finish")])
        self.run_loop(llm, tools, max_prompt_chars=5000)
        prompt = llm.calls[1]["messages"][1]["content"]
        self.assertNotIn("SOURCE_START", prompt)
        self.assertNotIn("SOURCE_END", prompt)
        self.assertIn("Full result exceeds", prompt)
        self.assertIn("large.py", prompt)
        self.assertIn("ORIGINAL_ERROR", prompt)
        observation = next(e["payload"] for e in self.session.events() if e["kind"] == "observation")
        self.assertEqual(self.session.read_observation(observation)["content"], content)
        self.assertNotIn("SOURCE_START", self.session.event_path.read_text())
        self.assertNotIn("SOURCE_START", self.session.state_path.read_text())
        self.assertLessEqual(sum(len(m["content"]) for m in llm.calls[1]["messages"]), 5000)

    def test_chinese_source_fits_transport_token_budget_without_silent_truncation(self):
        code = "def 模型():\n    return '" + "中文" * 1500 + "'\n"
        tools = FakeTools(lambda name, args: {"status": "SUCCESS", "content": code}
                          if name == "read_file" else {"status": "SUCCESS", "terminal": True})
        client = LLMClient("http://example.invalid/v1", max_context_tokens=4096, max_output_tokens=128)
        responses = [action("read_file", path="model.py"), action("finish")]
        create = Mock(side_effect=[SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(value)))]) for value in responses])
        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        original_fit = client._fit_messages_to_context
        fitted_messages = []
        def assert_fit(messages, max_tokens):
            self.assertLessEqual(client._estimate_messages_tokens(messages), 3072 - 128)
            fitted = original_fit(messages, max_tokens)
            self.assertEqual(fitted, messages, "Transport must not rewrite the loop's source evidence")
            fitted_messages.append(copy.deepcopy(messages))
            return fitted
        client._fit_messages_to_context = assert_fit
        result = self.run_loop(client, tools, max_prompt_chars=10000, max_output_tokens=128)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(len(fitted_messages), 2)
        second = fitted_messages[1][1]["content"]
        self.assertNotIn("def 模型", second)
        self.assertIn("Full result exceeds", second)
        self.assertIn("model.py", second)
        self.assertNotIn("[TRUNCATED]", second)
        observation = self.session.load_state()["observations"][0]
        self.assertEqual(self.session.read_observation(observation)["content"], code)

    def test_initial_state_export_and_updated_notes_persist(self):
        tools = FakeTools()
        llm = FakeLLM([action("update_notes", notes={"hypothesis": "NOTES_MARKER"}), action("finish")])
        result = self.run_loop(llm, tools)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(tools.exports, 3)
        self.assertIn("NOTES_MARKER", llm.calls[1]["messages"][1]["content"])
        self.assertEqual(self.session.load_state()["tool_state"]["workspace_checkpoint"], "initial")

    def test_repeated_observation_and_no_progress_are_bounded(self):
        result = self.run_loop(FakeLLM([action("read_file", path=str(i)) for i in range(4)]), FakeTools())
        self.assertEqual(result["stop_reason"], "repeated_observation")
        self.assertTrue(result["blocking"])
        self.assertEqual(result["steps"], 3)
        other = RuntimeSession(self.root)
        self.session = other
        tools = FakeTools(lambda name, args: {"status": "FAILED", "error": "Missing " + args["path"]})
        result = self.run_loop(FakeLLM([action("read_file", path=str(i)) for i in range(4)]), tools,
                               max_no_progress=2)
        self.assertEqual(result["stop_reason"], "no_progress")

    def test_same_action_cannot_repeat_indefinitely_with_changing_observations(self):
        tools = FakeTools(lambda name, args: {"status": "SUCCESS", "value": len(tools.calls)})
        result = self.run_loop(FakeLLM([action("read_file", path="model.py")] * 5), tools)
        self.assertEqual(result["stop_reason"], "repeated_action")
        self.assertEqual(len(tools.calls), 3)

    def test_no_response_and_fixed_prompt_overflow_report_real_stop_reason(self):
        result = self.run_loop(FakeLLM([None]), FakeTools())
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["stop_reason"], "no_response")
        self.session = RuntimeSession(self.root)
        llm = FakeLLM([])
        result = self.run_loop(llm, FakeTools(), max_prompt_chars=100)
        self.assertEqual(result["stop_reason"], "prompt_budget_exceeded")
        self.assertEqual(llm.calls, [])

    def test_blocked_session_resumes_without_resetting_total_step_budget(self):
        tools = FakeTools()
        first = self.run_loop(FakeLLM([action("request_input")]), tools, max_steps=2)
        self.assertEqual(first["status"], "BLOCKED")
        resumed = self.resume(FakeLLM([action("read_file", path="now_exists.py")]), tools, max_steps=100)
        self.assertEqual(resumed["stop_reason"], "step_budget_exhausted")
        self.assertTrue(resumed["blocking"])
        self.assertEqual(resumed["steps"], 2)
        self.assertEqual(self.session.load_state()["budget"]["max_steps"], 2)

    def test_successful_proposal_resume_returns_same_verified_payload_without_actions(self):
        tools = FakeTools(lambda name, args: {"status": "PROPOSAL_READY", "terminal": True,
                                             "proposal": {"prepared_candidate": "snapshot-1"}})
        original = self.run_loop(FakeLLM([action("finish")]), tools)
        llm = FakeLLM([])
        resumed = self.resume(llm, tools)
        self.assertEqual(resumed, original)
        self.assertEqual(len(tools.calls), 1)
        self.assertEqual(llm.calls, [])

    def test_resume_rejects_different_project_task_or_mode(self):
        tools = FakeTools()
        self.run_loop(FakeLLM([action("request_input")]), tools)
        different = copy.deepcopy(self.context)
        different["session_identity"]["project_root"] = str(self.root / "other")
        result = self.resume(FakeLLM([]), tools, context=different)
        self.assertEqual(result["stop_reason"], "session_identity_mismatch")
        self.assertEqual(tools.imports, [])
        for task, mode in [("different task", "repair"), ("fix model", "bootstrap")]:
            result = AutonomousLoop(FakeLLM([]), self.session, tools).run(
                task, self.context, mode=mode, resume=True)
            self.assertEqual(result["stop_reason"], "session_identity_mismatch")

    def test_pending_mutation_is_not_replayed_after_interruption(self):
        def interrupted(name, args):
            raise KeyboardInterrupt()
        tools = FakeTools(interrupted)
        with self.assertRaises(KeyboardInterrupt):
            self.run_loop(FakeLLM([action("apply_patch", value=1)]), tools)
        self.assertTrue(self.session.load_state()["pending_action"]["mutating"])
        result = self.resume(FakeLLM([]), tools)
        self.assertEqual(result["status"], "INTERRUPTED")
        self.assertEqual(result["stop_reason"], "pending_mutation_unverified")
        self.assertTrue(result["blocking"])
        self.assertEqual(len(tools.calls), 1)

    def test_resume_import_rejects_workspace_revision_changes(self):
        tools = FakeTools()
        self.run_loop(FakeLLM([action("request_input")]), tools)
        tools.revision += 1
        result = self.resume(FakeLLM([]), tools)
        self.assertEqual(result["status"], "INTERRUPTED")
        self.assertEqual(result["stop_reason"], "tool_state_mismatch")

    def test_completed_mutation_survives_state_checkpoint_interruption_without_replay(self):
        tools = FakeTools()
        save = self.session.save_state
        interrupted = [False]
        def interrupted_save(state):
            if state.get("observations") and state.get("pending_action") is None and not interrupted[0]:
                interrupted[0] = True
                raise KeyboardInterrupt()
            save(state)
        self.session.save_state = interrupted_save
        with self.assertRaises(KeyboardInterrupt):
            self.run_loop(FakeLLM([action("apply_patch", value=1)]), tools)
        self.assertEqual(tools.revision, 1)
        self.assertIsNotNone(self.session.load_state()["pending_action"])
        result = self.resume(FakeLLM([action("finish")]), tools)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual([name for name, _ in tools.calls], ["apply_patch", "finish"])
        self.assertEqual(tools.imports[-1]["revision"], 1)

    def test_read_tool_exception_is_preserved_and_changed_arguments_can_retry(self):
        def handler(name, args):
            if name == "read_file" and args["path"] == "missing.py":
                raise FileNotFoundError("file not found at selected path")
            return {"status": "SUCCESS", "terminal": name == "finish"}
        tools = FakeTools(handler)
        llm = FakeLLM([action("read_file", path="missing.py"),
                       action("read_file", path="correct.py"), action("finish")])
        result = self.run_loop(llm, tools)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertIn("FileNotFoundError", llm.calls[1]["messages"][1]["content"])
        self.assertEqual(len(tools.calls), 3)

    def test_verified_result_is_not_lost_after_rejected_resume(self):
        tools = FakeTools()
        original = self.run_loop(FakeLLM([action("finish")]), tools)
        tools.revision = 1
        self.assertEqual(self.resume(FakeLLM([]), tools)["status"], "INTERRUPTED")
        tools.revision = 0
        self.assertEqual(self.resume(FakeLLM([]), tools), original)

    def test_nonfinite_failed_metrics_remain_explicit_failure_evidence(self):
        self.context["facts"]["baseline_loss"] = float("nan")
        tools = FakeTools(lambda name, args: {
            "status": "FAILED", "terminal": True, "metrics": {"loss": float("nan"), "score": float("inf")}})
        result = self.run_loop(FakeLLM([action("finish")]), tools)
        self.assertEqual(result["status"], "FAILED")
        observation = self.session.load_state()["observations"][-1]
        saved = self.session.read_observation(observation)
        self.assertEqual(saved["metrics"], {"loss": "NaN", "score": "Infinity"})
        self.assertEqual(self.session.load_state()["context"]["facts"]["baseline_loss"], "NaN")

    def test_remaining_budget_is_forwarded_and_late_model_action_is_not_executed(self):
        clock = [0.0]
        tools = FakeTools()
        tools.remaining_seconds = lambda: 3 - clock[0]
        class SlowLLM(FakeLLM):
            def chat(self, **kwargs):
                reply = super().chat(**kwargs)
                clock[0] = 4
                return reply
        llm = SlowLLM([action("apply_patch", value=1)])
        result = self.run_loop(llm, tools)
        self.assertEqual(llm.calls[0]["request_timeout"], 3)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["stop_reason"], "time_budget_exhausted")
        self.assertEqual(result["phase"], "after_model")
        self.assertEqual(tools.calls, [])

    def test_expired_budget_prevents_model_access(self):
        tools = FakeTools()
        tools.remaining_seconds = lambda: 0
        llm = FakeLLM([])
        result = self.run_loop(llm, tools)
        self.assertEqual(result["stop_reason"], "time_budget_exhausted")
        self.assertEqual(llm.calls, [])
        self.assertEqual(tools.calls, [])

    def test_late_model_exception_retains_its_cause(self):
        clock = [0.0]
        tools = FakeTools()
        tools.remaining_seconds = lambda: 1 - clock[0]
        class LateFailure:
            def chat(self, **kwargs):
                clock[0] = 2
                raise TimeoutError("backend read timed out")
        result = self.run_loop(LateFailure(), tools)
        self.assertEqual(result["stop_reason"], "time_budget_exhausted")
        self.assertEqual(result["cause"]["message"], "backend read timed out")
        self.assertEqual(tools.calls, [])

    def test_strict_fake_chat_signature_remains_compatible_with_budget_hook(self):
        tools = FakeTools()
        tools.remaining_seconds = lambda: 10
        class StrictLLM:
            def chat(self, messages, temperature, max_tokens):
                return json.dumps(action("finish"))
        result = self.run_loop(StrictLLM(), tools)
        self.assertEqual(result["status"], "SUCCESS")

    def test_budget_expiring_while_action_is_journaled_prevents_execution(self):
        clock = [0.0]
        tools = FakeTools()
        tools.remaining_seconds = lambda: 1 - clock[0]
        original = self.session.save_state
        def delayed_save(state):
            original(state)
            if state.get("pending_action"):
                clock[0] = 2
        self.session.save_state = delayed_save
        result = self.run_loop(FakeLLM([action("apply_patch", value=1)]), tools)
        self.assertEqual(result["phase"], "before_execute")
        self.assertEqual(tools.calls, [])
        self.assertIsNone(self.session.load_state()["pending_action"])

    def test_slow_tool_records_its_result_then_stops_before_any_further_action(self):
        clock = [0.0]
        def slow_tool(name, arguments):
            clock[0] = 2
            return {"status": "SUCCESS", "revision": 1}
        tools = FakeTools(slow_tool)
        tools.remaining_seconds = lambda: 1 - clock[0]
        llm = FakeLLM([action("apply_patch", value=1), action("finish")])
        result = self.run_loop(llm, tools)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["phase"], "after_execute")
        self.assertEqual(len(tools.calls), 1)
        self.assertEqual(len(llm.calls), 1)
        state = self.session.load_state()
        self.assertIsNone(state["pending_action"])
        self.assertEqual(self.session.read_observation(state["observations"][0])["revision"], 1)


class RuntimeSessionTests(unittest.TestCase):
    def test_torn_event_tail_is_preserved_without_inventing_completed_action(self):
        with tempfile.TemporaryDirectory() as directory:
            session = RuntimeSession(directory)
            session.append("first", {"ok": True})
            with session.event_path.open("ab") as handle:
                handle.write(b'{"kind":"unfinished"')
            self.assertEqual(len(session.events()), 1)
            session.append("second", {})
            self.assertEqual([e["kind"] for e in session.events()], ["first", "second"])
            self.assertEqual(len(list(session.artifact_dir.glob("interrupted_event_*.bin"))), 1)

    def test_observation_tampering_and_session_traversal_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                RuntimeSession(directory, "../another")
            session = RuntimeSession(directory)
            observation = session.observe({"status": "SUCCESS", "content": "original"})
            Path(observation["artifact_path"]).write_text('{"status":"SUCCESS","content":"changed"}')
            with self.assertRaisesRegex(ValueError, "checksum"):
                session.read_observation(observation)


if __name__ == "__main__":
    unittest.main()
