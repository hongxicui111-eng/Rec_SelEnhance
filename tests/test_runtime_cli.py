"""CLI-only regressions for runtime options and single-task resume."""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.config import AgentConfig
from agent.runtime_options import add_runtime_arguments, apply_runtime_arguments, resume_engineering_cli
import run_evolve
import run_evolve_v2


class RuntimeCLITests(unittest.TestCase):
    def test_both_entrypoints_map_runtime_budgets_and_absolute_data_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ["--agent-runtime", "legacy", "--agent-max-steps", "12",
                    "--agent-training-budget", "0", "--agent-time-budget", "120",
                    "--agent-context-chars", "9000", "--diagnostic-timeout", "7",
                    "--data-root", "processed data", "--data-root", "other", "--data-root", "other",
                    "--agent-input", "The data is in the selected directory",
                    "--llm-context-tokens", "16384", "--llm-max-tokens", "4096"]
            for entrypoint in (run_evolve, run_evolve_v2):
                with self.subTest(entrypoint=entrypoint.__name__), patch("os.getcwd", return_value=directory):
                    config = entrypoint.build_config(entrypoint.parse_args(argv))
                self.assertEqual(config.agent_runtime, "legacy")
                self.assertEqual(config.agent_max_steps, 12)
                self.assertEqual(config.agent_training_budget, 0)
                self.assertEqual(config.agent_time_budget_seconds, 120)
                self.assertEqual(config.agent_context_chars, 9000)
                self.assertEqual(config.agent_diagnostic_timeout, 7)
                self.assertEqual(config.agent_data_roots,
                                 [str(Path(directory) / "processed data"), str(Path(directory) / "other")])
                self.assertEqual(config.llm_max_context_tokens, 16384)
                self.assertEqual(config.llm_max_tokens, 4096)
                self.assertEqual(config.agent_user_input, "The data is in the selected directory")

    def test_autonomous_defaults_and_unspecified_flags_preserve_config_values(self):
        for entrypoint in (run_evolve, run_evolve_v2):
            config = entrypoint.build_config(entrypoint.parse_args([]))
            self.assertEqual(config.agent_runtime, "autonomous")
            self.assertEqual(config.agent_max_steps, 24)
        parser = argparse.ArgumentParser()
        add_runtime_arguments(parser)
        config = AgentConfig(agent_max_steps=9, agent_data_roots=["existing"],
                             llm_max_context_tokens=16384, llm_max_tokens=4096)
        apply_runtime_arguments(config, parser.parse_args([]))
        self.assertEqual(config.agent_max_steps, 9)
        self.assertEqual(config.agent_data_roots, ["existing"])
        self.assertEqual(config.llm_max_tokens, 4096)

    def test_output_budget_cannot_consume_the_safe_context_window(self):
        for entrypoint in (run_evolve, run_evolve_v2):
            with self.subTest(entrypoint=entrypoint.__name__), self.assertRaisesRegex(ValueError, "leave room"):
                entrypoint.build_config(entrypoint.parse_args(
                    ["--llm-context-tokens", "10000", "--llm-max-tokens", "7500"]))

    def test_invalid_budget_rejected_before_agent_construction(self):
        for entrypoint in (run_evolve, run_evolve_v2):
            with self.subTest(entrypoint=entrypoint.__name__), \
                    patch.object(sys, "argv", [entrypoint.__name__, "--llm-context-tokens", "10000", "--llm-max-tokens", "7500"]), \
                    patch("agent.core.RecSelfEvolveAgent") as agent, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_info:
                entrypoint.main()
            self.assertEqual(exit_info.exception.code, 2)
            agent.assert_not_called()

    def test_population_resume_and_engineering_resume_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_info:
            run_evolve_v2.parse_args(["--resume-from", "population", "--resume-agent-session", "session_1"])
        self.assertEqual(exit_info.exception.code, 2)

    def test_resume_result_is_saved_and_status_controls_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "agent_sessions" / "session_test"
            session.mkdir(parents=True)
            config = AgentConfig(log_dir=directory, agent_resume_session="session_test")
            agent = SimpleNamespace(config=config)
            for status in ("SUCCESS", "PROPOSAL_READY", "NO_CHANGES", "BLOCKED", "INTERRUPTED", "FAILED"):
                result = {"status": status, "stop_reason": "observed", "proposal": {"prepared_candidate": "snap"}}
                with self.subTest(status=status), \
                        patch("agent.engineering_agent.run_engineering_task", return_value=result) as resume, \
                        contextlib.redirect_stdout(io.StringIO()):
                    if status in {"SUCCESS", "PROPOSAL_READY", "NO_CHANGES"}:
                        self.assertEqual(resume_engineering_cli(agent), result)
                    else:
                        with self.assertRaises(SystemExit) as exit_info:
                            resume_engineering_cli(agent)
                        self.assertEqual(exit_info.exception.code, 2 if status != "FAILED" else 1)
                resume.assert_called_once_with(agent, "repair", "resume", resume_path="session_test")
                self.assertEqual(json.loads((session / "resume_result.json").read_text()), result)

    def test_resume_exception_is_saved_as_interrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            config = AgentConfig(agent_resume_session=directory)
            with patch("agent.engineering_agent.run_engineering_task", side_effect=ValueError("source changed")), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exit_info:
                resume_engineering_cli(SimpleNamespace(config=config))
            self.assertEqual(exit_info.exception.code, 2)
            result = json.loads((Path(directory) / "resume_result.json").read_text())
            self.assertEqual(result["status"], "INTERRUPTED")
            self.assertIn("source changed", result["error"])

    def test_v1_resume_does_not_start_evolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_finetune_full.py").write_text("pass\n")
            session = root / "agent_sessions" / "session_test"
            session.mkdir(parents=True)
            agent = SimpleNamespace(evolve=Mock(side_effect=AssertionError("No evolution on resume")))
            def construct(config):
                agent.config = config
                return agent
            with patch.object(sys, "argv", ["run_evolve.py", "--project", directory,
                                             "--resume-agent-session", str(session)]), \
                    patch.object(run_evolve, "RecSelfEvolveAgent", side_effect=construct), \
                    patch("agent.engineering_agent.run_engineering_task", return_value={
                        "status": "PROPOSAL_READY", "session_path": str(session)}), \
                    contextlib.redirect_stdout(io.StringIO()):
                run_evolve.main()
            agent.evolve.assert_not_called()
            self.assertTrue((session / "resume_result.json").is_file())

    def test_v2_resume_does_not_construct_population_or_train_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_finetune_full.py").write_text("pass\n")
            session = root / "agent_sessions" / "session_test"
            session.mkdir(parents=True)
            def construct(config):
                return SimpleNamespace(config=config)
            with patch.object(sys, "argv", ["run_evolve_v2.py", "--project", directory,
                                             "--resume-agent-session", str(session)]), \
                    patch("agent.core.RecSelfEvolveAgent", side_effect=construct), \
                    patch.object(run_evolve_v2, "EvolutionEngine", side_effect=AssertionError("No population on resume")) as engine, \
                    patch("agent.v2_workflow.V2CandidateEvaluator", side_effect=AssertionError("No evaluation on resume")) as evaluator, \
                    patch("agent.engineering_agent.run_engineering_task", return_value={
                        "status": "PROPOSAL_READY", "session_path": str(session)}), \
                    contextlib.redirect_stdout(io.StringIO()):
                run_evolve_v2.main()
            engine.assert_not_called()
            evaluator.assert_not_called()
            self.assertTrue((session / "resume_result.json").is_file())


if __name__ == "__main__":
    unittest.main()
