"""Exercise CLI completion without a model service or training process."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_evolve
import run_evolve_v2
from agent.config import AgentConfig
from agent.project_adapter import SeqRecAdapter


class EntrypointTests(unittest.TestCase):
    def test_data_dir_is_passed_to_both_training_commands_relative_to_launch_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            launch = Path(directory)
            project = launch / "separate model project"
            project.mkdir()
            (project / "run_finetune_full.py").write_text("pass\n")
            expected = str(launch / "processed data")
            for entrypoint in (run_evolve, run_evolve_v2):
                with self.subTest(entrypoint=entrypoint.__name__), \
                        patch("os.getcwd", return_value=str(launch)):
                    args = entrypoint.parse_args(["--project", str(project),
                                                  "--data", "Beauty", "--data-dir", "processed data"])
                    config = entrypoint.build_config(args)
                    adapter = SeqRecAdapter(project_root=config.project_root,
                                            data_name=config.data_name, extra_args=config.extra_args)
                    invocation = adapter.build_train_invocation()
                self.assertEqual(config.data_dir, expected)
                self.assertEqual(config.extra_args["data_dir"], expected)
                self.assertEqual(invocation["effective_config"]["data_dir"], expected)
                self.assertIn("--data_dir=" + expected, invocation["argv"])
                self.assertEqual(invocation["cwd"], str(project))

    def test_omitting_data_dir_does_not_override_training_defaults(self):
        self.assertIsNone(AgentConfig().data_dir)
        for entrypoint in (run_evolve, run_evolve_v2):
            with self.subTest(entrypoint=entrypoint.__name__):
                config = entrypoint.build_config(entrypoint.parse_args([]))
                self.assertIsNone(config.data_dir)
                self.assertNotIn("data_dir", config.extra_args)

    def test_both_data_dir_flags_expand_home_and_keep_absolute_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            for entrypoint in (run_evolve, run_evolve_v2):
                with self.subTest(entrypoint=entrypoint.__name__):
                    config = entrypoint.build_config(entrypoint.parse_args(["--data-dir", "~/processeddata"]))
                    self.assertEqual(config.data_dir, str(Path(os.path.expanduser("~")) / "processeddata"))
                    absolute = str(Path(directory) / "actual dataset")
                    config = entrypoint.build_config(entrypoint.parse_args(["--data-dir", absolute]))
                    self.assertEqual(config.data_dir, absolute)

    def test_data_dir_dry_run_prints_resolved_path_without_running_an_agent(self):
        with tempfile.TemporaryDirectory() as directory:
            for entrypoint in (run_evolve, run_evolve_v2):
                output = io.StringIO()
                with self.subTest(entrypoint=entrypoint.__name__), \
                        patch.object(sys, "argv", [entrypoint.__name__, "--data-dir", directory, "--dry-run"]), \
                        patch("agent.core.RecSelfEvolveAgent", side_effect=AssertionError("No agent during dry run")), \
                        patch.object(run_evolve, "RecSelfEvolveAgent", side_effect=AssertionError("No agent during dry run")), \
                        contextlib.redirect_stdout(output):
                    entrypoint.main()
                self.assertIn(directory, output.getvalue())
                self.assertIn("尚未校验数据文件", output.getvalue())

    def test_v1_success_writes_readable_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_finetune_full.py").write_text("pass\n")
            log_dir = root / "logs"
            result = {
                "best_metrics": {"NDCG@5": 0.25},
                "best_iteration": 1,
                "total_iterations": 2,
                "termination_reason": "max_iterations_reached",
            }
            argv = ["run_evolve.py", "--project", str(root), "--log-dir", str(log_dir)]
            with patch.object(sys, "argv", argv), \
                    patch.object(run_evolve, "RecSelfEvolveAgent") as agent, \
                    contextlib.redirect_stdout(io.StringIO()):
                agent.return_value.evolve.return_value = result
                run_evolve.main()
            summary = json.loads((log_dir / "evolution_summary.json").read_text())
            self.assertEqual(summary["best_metrics"], result["best_metrics"])
            self.assertEqual(summary["best_iteration"], 1)
            self.assertEqual(summary["total_iterations"], 2)

    def test_direct_config_data_dir_takes_precedence_without_mutating_extra_args(self):
        from agent.core import RecSelfEvolveAgent
        with tempfile.TemporaryDirectory() as directory:
            agent = RecSelfEvolveAgent.__new__(RecSelfEvolveAgent)
            agent.config = AgentConfig(project_root=directory, data_dir=directory,
                                       extra_args={"data_dir": "older-location"})
            self.assertEqual(agent._create_adapter().base_args["data_dir"], directory)
            self.assertEqual(agent.config.extra_args["data_dir"], "older-location")
            agent.config.data_dir = None
            self.assertEqual(agent._create_adapter().base_args["data_dir"], "older-location")

    def test_v1_blocked_run_writes_evidence_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_finetune_full.py").write_text("pass\n")
            log_dir = root / "logs"
            result = {"best_metrics": {}, "best_iteration": -1, "total_iterations": 0,
                      "termination_reason": "blocked", "failure": {
                          "error": "Missing Beauty_train.txt", "stop_reason": "missing_input_data",
                          "required_action": "Provide --data-dir", "log_path": "/run/output.log"}}
            argv = ["run_evolve.py", "--project", str(root), "--log-dir", str(log_dir)]
            output = io.StringIO()
            with patch.object(sys, "argv", argv), \
                    patch.object(run_evolve, "RecSelfEvolveAgent") as agent, \
                    contextlib.redirect_stdout(output):
                agent.return_value.evolve.return_value = result
                with self.assertRaises(SystemExit) as stopped:
                    run_evolve.main()
            self.assertEqual(stopped.exception.code, 2)
            summary = json.loads((log_dir / "evolution_summary.json").read_text())
            self.assertEqual(summary["termination_reason"], "blocked")
            self.assertEqual(summary["failure"]["stop_reason"], "missing_input_data")
            self.assertIn("Provide --data-dir", output.getvalue())


if __name__ == "__main__":
    unittest.main()
