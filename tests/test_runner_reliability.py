"""Offline regressions for process execution, evaluation evidence and diagnostics."""
import contextlib
import io
import json
from pathlib import Path
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.project_adapter import SeqRecAdapter
from agent.train_runner import FaultTolerantTrainRunner


class RunnerReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="agent execution ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = self.root / "train script.py"
        self.adapter = SeqRecAdapter(str(self.root), script_name=self.script.name)
        self.runner = FaultTolerantTrainRunner(self.adapter, timeout=5)

    def run_script(self, source, **kwargs):
        self.script.write_text(source, encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            return self.runner.run(**kwargs)

    def assert_failed(self, result):
        self.assertNotEqual(result["status"], "SUCCESS", result)
        self.assertTrue(Path(result["log_path"]).is_file())
        self.assertEqual(Path(result["log_path"]).read_text(), result["log"])
        self.assertTrue(result["run_id"])

    def test_empty_output_is_not_success(self):
        result = self.run_script("pass\n")
        self.assert_failed(result)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("No recommendation", result["error"])

    def test_health_and_loss_are_not_evaluation(self):
        result = self.run_script("print(\"{'epoch': 1, 'loss': '0.2'}\")\n")
        self.assert_failed(result)

    def test_nonzero_exit_cannot_reuse_previous_metrics(self):
        result = self.run_script("import sys\nprint(\"{'NDCG@5': '0.3'}\")\nsys.exit(137)\n")
        self.assert_failed(result)
        self.assertEqual(result["returncode"], 137)

    def test_legacy_metrics_complete_config_and_logs(self):
        baseline = dict(self.adapter.base_args)
        result = self.run_script(
            "print(\"{'NDCG@5': '0.3', 'HIT@5': '0.5'}\")\n",
            param_overrides={"lr": 0.0001},
        )
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(result["result_source"], "legacy_log")
        self.assertEqual(result["effective_config"]["lr"], 0.0001)
        self.assertEqual(result["effective_config"]["hidden_size"], baseline["hidden_size"])
        self.assertEqual(result["applied_overrides"], {"lr": 0.0001})
        self.assertEqual(self.adapter.base_args, baseline)
        self.assertEqual(result["log"], Path(result["log_path"]).read_text())
        self.assertTrue(Path(result["log_path"]).with_name("result.json").is_file())

    def test_nonfinite_metrics_are_rejected(self):
        for value in ("nan", "inf", "-inf", "NaN", "1e999"):
            with self.subTest(value=value):
                metric_line = "NDCG@5: " + value
                result = self.run_script(f"print({metric_line!r})\n")
                self.assert_failed(result)
                self.assertIn("non-finite", result["error"])

    def test_nan_loss_cannot_be_hidden_by_good_evaluation(self):
        result = self.run_script(
            "print(\"{'loss': 'nan'}\")\nprint(\"{'NDCG@5': '0.3'}\")\n"
        )
        self.assert_failed(result)
        self.assertIn("diverged", result["error"])

    def test_parser_uses_last_metric_and_loss(self):
        metrics = self.adapter.parse_metrics_from_log(
            "{'NDCG_5': '0.1', 'loss': '0.5'}\n"
            "{'NDCG_5': '0.4', 'loss': '0.2'}\n"
        )
        self.assertEqual(metrics["NDCG@5"], 0.4)
        self.assertEqual(metrics["loss"], 0.2)

    def test_timeout_applies_to_silent_process_and_keeps_output(self):
        self.runner.timeout = 1.5
        started = time.monotonic()
        result = self.run_script("import time\nprint('before hang', flush=True)\ntime.sleep(10)\n")
        self.assertEqual(result["status"], "TIMEOUT", result)
        self.assertLess(time.monotonic() - started, 5)
        self.assertIn("before hang", result["log"])
        self.assert_failed(result)

    def test_timeout_is_total_budget_even_with_output(self):
        self.runner.timeout = 1.5
        result = self.run_script(
            "import time\nwhile True:\n print('still working', flush=True)\n time.sleep(0.02)\n"
        )
        self.assertEqual(result["status"], "TIMEOUT", result)
        self.assertIn("still working", result["log"])

    @unittest.skipUnless(os.name == "posix", "process groups are POSIX")
    def test_timeout_terminates_descendants(self):
        self.runner.timeout = 1.5
        marker = self.root / "escaped_child"
        child = f"import time; from pathlib import Path; time.sleep(3); Path({str(marker)!r}).write_text('bad')"
        result = self.run_script(
            "import subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
            "print('child spawned', flush=True)\n"
            "time.sleep(10)\n"
        )
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertIn("child spawned", result["log"])
        time.sleep(2)
        self.assertFalse(marker.exists(), "child survived timeout")

    def test_shell_metacharacters_remain_literal_arguments(self):
        payload = "$(touch injected); a b 'quoted'"
        result = self.run_script(
            "import sys, os, json\nprint(json.dumps(sys.argv))\n"
            "print('NDCG@5: 0.3')\n",
            param_overrides={"backbone": payload},
        )
        self.assertEqual(result["status"], "SUCCESS", result)
        argv = json.loads(result["log"].splitlines()[0])
        self.assertIn("--backbone=" + payload, argv)
        self.assertFalse((self.root / "injected").exists())
        self.assertEqual(result["cwd"], str(self.root))

    def test_recmodel_fallback_uses_matching_cwd(self):
        subdir = self.root / "Recmodel"
        subdir.mkdir()
        (subdir / self.script.name).write_text(
            "from pathlib import Path\nPath('cwd_marker').touch()\nprint('NDCG@5: 0.3')\n"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.runner.run()
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(result["cwd"], str(subdir))
        self.assertTrue((subdir / "cwd_marker").exists())

    def structured_source(self, record, prefix=""):
        return prefix + f"print({'AGENT_RESULT: ' + json.dumps(record)!r})\n"

    def valid_record(self):
        checkpoint = self.root / "model.pt"
        checkpoint.write_bytes(b"test checkpoint")
        return {"completed": True, "split": "validation", "checkpoint_path": "model.pt",
                "metrics": {"NDCG@5": 0.4}}

    def test_structured_result_exposes_checkpoint_and_split(self):
        result = self.run_script(self.structured_source(self.valid_record(),
                                "print('NDCG@5: 0.1')\n"))
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(result["metrics"]["NDCG@5"], 0.4)
        self.assertEqual(result["result_source"], "structured")
        self.assertEqual(result["evaluation_split"], "validation")
        self.assertEqual(result["source_checkpoint_path"], str((self.root / "model.pt").resolve()))
        self.assertEqual(Path(result["checkpoint_path"]).parent, Path(result["log_path"]).parent)

    def test_successful_checkpoint_survives_later_training_overwrites(self):
        result = self.run_script(self.structured_source(self.valid_record()))
        self.assertEqual(result["status"], "SUCCESS", result)
        (self.root / "model.pt").write_bytes(b"different model")
        self.assertEqual(Path(result["checkpoint_path"]).read_bytes(), b"test checkpoint")

    def test_malformed_structured_result_never_falls_back(self):
        result = self.run_script("print('NDCG@5: 0.3')\nprint('AGENT_RESULT: invalid json')\n")
        self.assert_failed(result)
        self.assertEqual(result["result_source"], "structured")

    def test_builtin_script_requires_completion_record(self):
        self.script = self.root / "run_finetune_full.py"
        # This synthetic script tests the completion protocol, not dataset I/O.
        self.adapter = SeqRecAdapter(str(self.root), script_name=self.script.name,
                                     data_input_protocol=None)
        self.runner = FaultTolerantTrainRunner(self.adapter, timeout=5)
        result = self.run_script("print('NDCG@5: 0.3')\n")
        self.assert_failed(result)
        self.assertIn("Missing required AGENT_RESULT", result["error"])

    def test_explicit_legacy_compatibility_is_supported(self):
        self.script = self.root / "run_finetune_full.py"
        self.adapter = SeqRecAdapter(str(self.root), script_name=self.script.name,
                                     require_structured_result=False, data_input_protocol=None)
        self.runner = FaultTolerantTrainRunner(self.adapter, timeout=5)
        result = self.run_script("print('NDCG@5: 0.3')\n")
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(result["result_source"], "legacy_log")

    def test_split_aliases_are_normalized_for_structured_and_legacy_results(self):
        for split in ("val", "valid", "VALIDATION"):
            with self.subTest(split=split):
                record = self.valid_record()
                record["split"] = split
                structured = self.run_script(self.structured_source(record))
                self.assertEqual(structured["evaluation_split"], "validation")
                legacy = self.run_script("print('NDCG@5: 0.3')\n",
                                         param_overrides={"eval_split": split})
                self.assertEqual(legacy["evaluation_split"], "validation")

    def test_run_records_only_required_execution_environment(self):
        result = self.run_script("print('NDCG@5: 0.3')\n", param_overrides={"gpu_id": "3"})
        self.assertEqual(result["execution_env"]["CUDA_VISIBLE_DEVICES"], "3")
        self.assertNotIn("HOME", result["execution_env"])

    def test_incomplete_structured_result_never_falls_back(self):
        record = self.valid_record()
        record["completed"] = False
        result = self.run_script(self.structured_source(record, "print('NDCG@5: 0.3')\n"))
        self.assert_failed(result)
        self.assertIn("completed", result["error"])

    def test_missing_or_empty_checkpoint_fails(self):
        for content in (None, b""):
            record = self.valid_record()
            checkpoint = self.root / "model.pt"
            if content is None:
                checkpoint.unlink()
            else:
                checkpoint.write_bytes(content)
            result = self.run_script(self.structured_source(record))
            self.assert_failed(result)
            self.assertIn("checkpoint", result["error"])

    def test_invalid_structured_metrics_fail(self):
        for metrics in ({}, {"NDCG@5": float("nan")}, {"NDCG@5": "bad"}, {"loss": 0.1}):
            with self.subTest(metrics=metrics):
                record = self.valid_record()
                record["metrics"] = metrics
                result = self.run_script(self.structured_source(record))
                self.assert_failed(result)

    def test_eval_only_does_not_leak_into_effective_config(self):
        result = self.run_script("print('NDCG@5: 0.3')\n", eval_only=True)
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertIn("--do_eval", result["command"])
        self.assertNotIn("do_eval", result["effective_config"])
        self.assertNotIn("do_eval", self.adapter.base_args)

    def test_long_exception_chain_retains_final_root_cause_and_source(self):
        output = "Traceback (most recent call last):\n"
        output += '  File "model.py", line 1, in call\n    x = foo(x)\n' * 100
        output += "ValueError: first error\n\nDuring handling of the above exception:\n"
        output += 'Traceback (most recent call last):\n  File "model.py", line 1, in call\n'
        output += "RuntimeError: decisive_root_cause\n"
        (self.root / "model.py").write_text("raise RuntimeError('decisive_root_cause')\n")
        details = self.runner._extract_traceback_details(output, cwd=str(self.root))
        self.assertEqual(details["error_type"], "RuntimeError")
        self.assertEqual(details["error_message"], "decisive_root_cause")
        self.assertEqual(details["traceback_text"], output)
        self.assertIn(str(self.root / "model.py"), details["files"])
        self.assertTrue(details["offending_code_snippets"])

    def test_long_actual_error_log_is_persisted_in_full(self):
        result = self.run_script("print('x' * 8000)\nraise RuntimeError('final cause')\n")
        self.assert_failed(result)
        self.assertGreater(len(result["log"]), 8000)
        self.assertEqual(result["traceback_details"]["error_type"], "RuntimeError")
        self.assertIn("final cause", result["error"])

    def test_preflight_imports_exact_module_and_reports_missing_dependency(self):
        (self.root / "custom.py").write_text("import missing_package_for_offline_reliability_test\n")
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.runner.preflight_check(["custom.py"])
        self.assertEqual(result["status"], "FAIL", result)
        self.assertEqual(result["errors"][0]["error_type"], "ModuleNotFoundError")

    def test_preflight_never_starts_entrypoint_or_unguarded_main(self):
        marker = self.root / "started_training"
        content = f"from pathlib import Path\ndef main():\n Path({str(marker)!r}).touch()\nmain()\n"
        self.script.write_text(content)
        (self.root / "unsafe.py").write_text(content)
        result = self.runner.preflight_check([self.script.name, "unsafe.py"])
        self.assertEqual(result["status"], "PASS", result)
        self.assertEqual(len(result["skipped_checks"]), 2)
        self.assertFalse(marker.exists())

    def test_preflight_compiles_instead_of_merely_parsing_ast(self):
        (self.root / "invalid.py").write_text("return 1\n")
        result = self.runner.preflight_check(["invalid.py"])
        self.assertEqual(result["status"], "FAIL", result)
        self.assertEqual(result["errors"][0]["error_type"], "SyntaxError")

    def test_preflight_does_not_execute_top_level_assignment_calls(self):
        marker = self.root / "started_training"
        (self.root / "unsafe.py").write_text(
            f"from pathlib import Path\nresult = Path({str(marker)!r}).touch()\n"
        )
        result = self.runner.preflight_check(["unsafe.py"])
        self.assertEqual(result["status"], "PASS", result)
        self.assertEqual(len(result["skipped_checks"]), 1)
        self.assertFalse(marker.exists())

    def test_preflight_resolves_source_mapping(self):
        (self.root / "data").mkdir()
        (self.root / "data" / "data_process.py").write_text("value = 1\n")
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.runner.preflight_check(["data_process.py"])
        self.assertEqual(result["status"], "PASS", result)
        self.assertEqual(result["files_checked"], [str((self.root / "data" / "data_process.py").resolve())])

    def test_run_ids_and_log_paths_are_unique(self):
        first = self.run_script("print('NDCG@5: 0.3')\n")
        second = self.run_script("print('NDCG@5: 0.3')\n")
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertNotEqual(first["log_path"], second["log_path"])


if __name__ == "__main__":
    unittest.main()
