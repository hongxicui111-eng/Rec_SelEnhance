"""Missing declared datasets block execution without a model/code repair attempt."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.project_adapter import SeqRecAdapter
from agent.train_runner import FaultTolerantTrainRunner


class DataPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="declared data ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = self.root / "run_finetune_full.py"
        self.script.write_text("pass\n")
        self.adapter = SeqRecAdapter(str(self.root))
        self.runner = FaultTolerantTrainRunner(self.adapter, timeout=5)

    def create_inputs(self, directory=None, dataset="Beauty", splits=("train", "val")):
        directory = Path(directory or self.root / "data")
        directory.mkdir(parents=True, exist_ok=True)
        for split in splits:
            (directory / f"{dataset}_{split}.txt").write_text("1 2 3 1700000000\n")
        return directory

    def check(self, **overrides):
        invocation = self.adapter.build_train_invocation(overrides)
        return self.adapter.check_data_inputs(invocation)

    def assert_blocked(self, result):
        self.assertEqual(result["status"], "BLOCKED", result)
        self.assertEqual(result["error_category"], "DATA_ERROR")
        self.assertIs(result["fixable"], False)
        self.assertIs(result["blocking"], True)
        self.assertEqual(result["action"], "provide_data")
        self.assertEqual(result["stop_reason"], "missing_input_data")
        self.assertIn("--data-dir", result["required_action"])
        self.assertIsNone(result["returncode"])
        self.assertTrue(result["run_id"])
        log = Path(result["log_path"])
        self.assertTrue(log.is_file())
        self.assertEqual(log.read_text(), result["log"])
        metadata = json.loads(log.with_name("result.json").read_text())
        self.assertEqual(metadata["status"], "BLOCKED")
        self.assertEqual(metadata["diagnostics"], result["diagnostics"])

    def test_missing_data_blocks_before_any_process_and_preserves_paths(self):
        original_config = dict(self.adapter.base_args)
        with patch("agent.train_runner.subprocess.Popen", side_effect=AssertionError("must not execute")):
            result = self.runner.run()
        self.assert_blocked(result)
        expected = {
            "train": str(self.root / "data" / "Beauty_train.txt"),
            "validation": str(self.root / "data" / "Beauty_val.txt"),
        }
        self.assertEqual(result["diagnostics"]["expected_paths"], expected)
        self.assertEqual(self.adapter.base_args, original_config)
        self.assertFalse((self.root / "data").exists(), "preflight must not create a dataset directory")
        for filename in expected.values():
            self.assertIn(filename, result["log"])

    def test_missing_validation_file_is_reported_even_when_training_exists(self):
        self.create_inputs(splits=("train",))
        self.runner._run_with_streaming = Mock(side_effect=AssertionError("must not execute"))
        result = self.runner.run()
        self.assert_blocked(result)
        issues = result["diagnostics"]["issues"]
        self.assertEqual(issues, [{
            "split": "validation", "path": str(self.root / "data" / "Beauty_val.txt"),
            "issue": "missing_file",
        }])
        self.runner._run_with_streaming.assert_not_called()

    def test_empty_required_file_blocks_training(self):
        directory = self.create_inputs()
        (directory / "Beauty_train.txt").write_bytes(b"")
        with patch("agent.train_runner.subprocess.Popen", side_effect=AssertionError("must not execute")):
            result = self.runner.run()
        self.assert_blocked(result)
        train = result["diagnostics"]["inputs"][0]
        self.assertEqual(train["issue"], "empty_file")
        self.assertTrue(train["exists"])
        self.assertTrue(train["is_file"])
        self.assertEqual(train["size_bytes"], 0)

    def test_directory_instead_of_dataset_file_is_rejected(self):
        directory = self.create_inputs(splits=("val",))
        (directory / "Beauty_train.txt").mkdir()
        result = self.check()
        self.assertFalse(result["ok"])
        self.assertEqual(result["inputs"][0]["issue"], "not_a_file")

    def test_data_dir_that_is_a_file_is_reported(self):
        invalid_directory = self.root / "not a directory"
        invalid_directory.write_bytes(b"file")
        result = self.check(data_dir=str(invalid_directory))
        self.assertFalse(result["ok"])
        self.assertIn({"issue": "data_directory_not_directory", "path": str(invalid_directory)},
                      result["issues"])

    def test_absolute_directory_and_overridden_dataset_are_used_exactly(self):
        external = self.create_inputs(self.root / "external dataset", dataset="Yelp")
        result = self.check(data_dir=str(external), data_name="Yelp")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["data_dir"], str(external))
        self.assertEqual(result["data_name"], "Yelp")
        self.assertEqual(result["expected_paths"]["train"], str(external / "Yelp_train.txt"))
        self.assertFalse((self.root / "data").exists())

    def test_relative_data_directory_is_resolved_against_actual_training_cwd(self):
        self.script.unlink()
        recmodel = self.root / "Recmodel"
        recmodel.mkdir()
        (recmodel / self.script.name).write_text("pass\n")
        external = self.create_inputs(self.root / "shared inputs")
        invocation = self.adapter.build_train_invocation({"data_dir": "../shared inputs"})
        result = self.adapter.check_data_inputs(invocation)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["cwd"], str(recmodel))
        self.assertEqual(result["expected_paths"]["validation"], str(external / "Beauty_val.txt"))

    def test_preflight_does_not_search_alternative_directories(self):
        self.script.unlink()
        recmodel = self.root / "Recmodel"
        recmodel.mkdir()
        (recmodel / self.script.name).write_text("pass\n")
        self.create_inputs(self.root / "data")  # Wrong cwd: these must not be guessed.
        result = self.check()
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["data_dir"], str(recmodel / "data"))
        self.assertEqual(result["expected_paths"]["train"],
                         str(recmodel / "data" / "Beauty_train.txt"))

    def test_validation_requires_only_train_and_validation(self):
        self.create_inputs()
        result = self.check()
        self.assertTrue(result["ok"], result)
        self.assertEqual(set(result["expected_paths"]), {"train", "validation"})
        self.assertFalse((self.root / "data" / "Beauty_test.txt").exists())

    def test_test_split_requires_test_file_only_when_explicit(self):
        self.create_inputs()
        result = self.check(eval_split="test")
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["issues"], [{
            "split": "test", "path": str(self.root / "data" / "Beauty_test.txt"),
            "issue": "missing_file",
        }])
        self.create_inputs(splits=("test",))
        self.assertTrue(self.check(eval_split="test")["ok"])

    def test_empty_string_data_dir_matches_script_cwd_semantics(self):
        self.create_inputs(self.root)
        result = self.check(data_dir="")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["data_dir"], str(self.root))

    def test_custom_script_defaults_to_no_dataset_protocol(self):
        adapter = SeqRecAdapter(str(self.root), script_name="external.py")
        result = adapter.check_data_inputs(adapter.build_train_invocation())
        self.assertTrue(result["ok"])
        self.assertFalse(result["applicable"])
        self.assertIsNone(result["protocol"])
        self.assertEqual(result["expected_paths"], {})

    def test_builtin_protocol_can_be_explicitly_disabled_for_external_compatibility(self):
        adapter = SeqRecAdapter(str(self.root), data_input_protocol=None)
        result = adapter.check_data_inputs(adapter.build_train_invocation())
        self.assertTrue(result["ok"])
        self.assertFalse(result["applicable"])

    def test_valid_input_check_allows_normal_result_validation(self):
        self.create_inputs()
        checkpoint = self.root / "checkpoint.pt"
        checkpoint.write_bytes(b"fixture")
        output = "AGENT_RESULT: " + json.dumps({
            "completed": True, "split": "validation", "checkpoint_path": str(checkpoint),
            "metrics": {"NDCG@5": 0.4},
        }) + "\n"
        self.runner._run_with_streaming = Mock(return_value=(output, 0))
        result = self.runner.run()
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertFalse(result["blocking"])
        self.assertTrue(result["data_preflight"]["ok"])
        self.runner._run_with_streaming.assert_called_once()

    def test_unrelated_runtime_file_not_found_remains_repairable(self):
        self.create_inputs()
        output = (
            "Traceback (most recent call last):\n"
            '  File "run_finetune_full.py", line 1, in <module>\n'
            "FileNotFoundError: [Errno 2] No such file or directory: 'generated_config.json'\n"
        )
        self.runner._run_with_streaming = Mock(return_value=(output, 1))
        result = self.runner.run()
        self.assertEqual(result["status"], "FAILED", result)
        self.assertTrue(result["fixable"])
        self.assertFalse(result["blocking"])
        self.assertEqual(result["traceback_details"]["error_type"], "FileNotFoundError")


if __name__ == "__main__":
    unittest.main()
