"""Offline controller contracts: real files, mock single-shot training, no model/GPU."""
import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent.experiment_controller import ExperimentController
from agent.project_adapter import SeqRecAdapter
from agent.quality_guard import EvolutionQualityGuard, SafetyGuardrails
from agent.structure_applier import StructureApplier


class ExperimentControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name)
        self.project = self.workspace / "project"
        self.project.mkdir()
        (self.project / "run_finetune_full.py").write_text("pass\n")
        (self.project / "model.py").write_text("value = 1\n")
        self.data = self.make_data(self.project / "data")
        self.agent = self.make_agent()
        self.controller = self.make_controller()

    def make_data(self, directory, train="1 2 opaque-time\n3 another-time\n", validation="2 3 any-token\n"):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "Beauty_train.txt").write_text(train)
        (directory / "Beauty_val.txt").write_text(validation)
        return directory

    def make_agent(self):
        adapter = SeqRecAdapter(str(self.project), extra_args={"epochs": 10, "batch_size": 64})
        trainer = Mock()
        trainer.timeout = 300
        trainer.run.side_effect = lambda param_overrides: self.good_result(param_overrides)
        return SimpleNamespace(
            adapter=adapter, trainer=trainer, llm=Mock(),
            config=SimpleNamespace(agent_training_budget=3, agent_time_budget_seconds=18000,
                                   smoke_epochs=1, primary_metric="NDCG@5"),
            guard=EvolutionQualityGuard(primary_metric="NDCG@5"),
            safety=SafetyGuardrails({"NDCG@5": {"min": 0, "max": 1}}),
            struct_applier=StructureApplier(str(self.project), log_dir=str(self.workspace / "patches")),
            _phase_preflight_check=Mock(return_value={"status": "PASS", "files_checked": ["model.py"]}),
        )

    def make_controller(self, agent=None, session="session", **kwargs):
        return ExperimentController(agent or self.agent, self.workspace / session, "bootstrap", **kwargs)

    def good_result(self, config):
        directory = self.workspace / "runs"
        directory.mkdir(exist_ok=True)
        identifier = "run-" + str(len(list(directory.iterdir())))
        checkpoint = directory / (identifier + ".pt")
        checkpoint.write_bytes(b"verified checkpoint")
        return {
            "status": "SUCCESS", "returncode": 0, "evaluation_split": "validation",
            "result_source": "structured", "run_id": identifier,
            "metrics": {"NDCG@5": 0.4, "NDCG@10": 0.5},
            "checkpoint_path": str(checkpoint), "effective_config": copy.deepcopy(config),
            "applied_overrides": copy.deepcopy(config), "cwd": str(self.project),
        }

    def test_inspection_returns_real_path_hash_schema_without_mutating_config(self):
        original = copy.deepcopy(self.controller.config)
        evidence = self.controller.inspect_data()
        self.assertTrue(evidence["ok"], evidence)
        self.assertEqual(evidence["status"], "VERIFIED")
        self.assertEqual(set(evidence["identity"]["splits"]), {"train", "validation"})
        training = next(item for item in evidence["verified_inputs"] if item["split"] == "train")
        self.assertEqual(training["rows"], 2)
        self.assertEqual(training["min_items"], 1, "One item with padded input is legal in SRDataset")
        self.assertEqual(len(training["sha256"]), 64)
        self.assertEqual(Path(training["path"]).read_bytes(), (self.data / "Beauty_train.txt").read_bytes())
        self.assertEqual(self.controller.config, original)
        self.agent.trainer.run.assert_not_called()
        self.agent.llm.assert_not_called()

    def test_schema_rejects_known_invalid_rows_but_not_opaque_timestamps(self):
        for index, row in enumerate(("\n", "timestamp\n", "1  2 time\n", "-1 2 time\n", "x 2 time\n")):
            with self.subTest(row=row):
                directory = self.make_data(self.workspace / f"invalid-{index}", train=row)
                result = self.controller.inspect_data(str(directory))
                self.assertEqual(result["status"], "BLOCKED")
                self.assertTrue(result["blocking"])
                self.assertIn("required_action", result)
        self.assertTrue(self.controller.inspect_data()["ok"])

    def test_missing_inputs_block_without_training_or_python_preflight(self):
        (self.data / "Beauty_val.txt").unlink()
        result = self.controller.evaluate("full")
        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse(result["fixable"])
        self.assertEqual(self.controller.training_count, 0)
        self.agent.trainer.run.assert_not_called()
        self.agent._phase_preflight_check.assert_not_called()

    def test_undeclared_external_data_protocol_allows_preflight_but_blocks_training(self):
        self.agent.adapter.data_input_protocol = None
        self.assertEqual(self.controller.evaluate("preflight")["status"], "PASS")
        for stage in ("smoke", "full"):
            self.assertEqual(self.controller.evaluate(stage)["stop_reason"], "undeclared_data_protocol")
        result = self.controller.update_config({"data_dir": str(self.data)})
        self.assertEqual(result["stop_reason"], "undeclared_data_protocol")
        self.agent.trainer.run.assert_not_called()
        self.assertEqual(self.controller.training_count, 0)

    def test_bootstrap_may_select_a_verified_directory_before_freezing(self):
        other = self.make_data(self.workspace / "real inputs", train="8 9 timestamp\n")
        (self.data / "Beauty_train.txt").unlink()
        evidence = self.controller.inspect_data(str(other))
        result = self.controller.update_config({"data_dir": str(other)}, evidence_refs=[evidence["evidence_id"]])
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.controller.config["data_dir"], str(other))
        self.assertTrue(self.controller.evaluate("full")["ok"])

    def test_invalid_data_directory_and_catalog_do_not_mutate_configuration(self):
        before = copy.deepcopy(self.controller.config)
        result = self.controller.update_config({"data_dir": str(self.workspace / "absent")})
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(self.controller.config, before)
        self.assertFalse(self.controller.update_config({"item_size": 3})["ok"])

    def test_identity_and_numeric_configuration_are_validated(self):
        original = copy.deepcopy(self.controller.config)
        invalid = ({"seed": 43}, {"data_name": "Yelp"}, {"eval_split": "test"}, {"do_eval": True},
                   {"epochs": 0}, {"epochs": 1.5}, {"batch_size": -1}, {"batch_size": True},
                   {"lr": 0}, {"lr": float("nan")}, {"lr": "0.01"}, {"epochs": None},
                   {"batch_size": None}, {"lr": None}, {"seed": 42.0}, {"do_eval": 0})
        for changes in invalid:
            with self.subTest(changes=changes):
                self.assertFalse(self.controller.update_config(changes)["ok"])
                self.assertEqual(self.controller.config, original)
        self.assertTrue(self.controller.update_config({"lr": 0.002}, evidence_refs=["bridge-observation-1"])["ok"])

    def test_preflight_preserves_status_and_does_not_consume_training_budget(self):
        result = self.controller.evaluate("preflight")
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["ok"])
        self.assertEqual(result["files_checked"], ["model.py"])
        self.assertEqual(self.controller.training_count, 0)
        self.assertIsNone(self.controller.last_verified_revision)
        self.agent.trainer.run.assert_not_called()

    def test_smoke_restores_full_epochs_and_keeps_other_effective_parameters(self):
        def run(config=None, param_overrides=None):
            result = self.good_result(param_overrides)
            result["effective_config"].update(lr=0.0005, batch_size=32)
            return result
        self.agent.trainer.run.side_effect = run
        result = self.controller.evaluate("smoke")
        self.assertEqual(self.agent.trainer.run.call_count, 1)
        self.assertEqual(self.agent.trainer.run.call_args.kwargs["param_overrides"]["epochs"], 1)
        self.assertEqual(result["effective_config"]["epochs"], 1)
        self.assertEqual(self.controller.config["epochs"], 10)
        self.assertEqual(self.agent.adapter.base_args["epochs"], 10)
        self.assertEqual(self.controller.config["lr"], 0.0005)
        self.assertEqual(self.controller.config["batch_size"], 32)
        self.assertIsNone(self.controller.last_verified_revision)

    def test_full_verification_survives_nonmutating_smoke_and_preflight(self):
        result = self.controller.evaluate("full")
        revision = self.controller.last_verified_revision
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["controller"]["revision"], revision)
        self.assertEqual(result["data_identity"]["data_name"], "Beauty")
        self.controller.evaluate("preflight")
        self.controller.evaluate("smoke")
        self.assertEqual(self.controller.last_verified_revision, revision)
        self.assertEqual(self.controller.last_verified_result["stage"], "full")
        self.assertTrue(self.controller.verification_status()["ok"])

    def test_patch_config_and_checkpoint_changes_cannot_claim_old_success(self):
        self.controller.evaluate("full")
        model = self.project / "model.py"
        model.write_text("value = 2\n")
        self.assertFalse(self.controller.verification_status()["ok"])
        model.write_text("value = 1\n")
        self.assertTrue(self.controller.verification_status()["ok"])
        Path(self.controller.last_verified_result["checkpoint_path"]).write_bytes(b"other artifact")
        self.assertFalse(self.controller.verification_status()["ok"])
        self.controller.update_config({"lr": 0.002})
        self.assertIsNone(self.controller.last_verified_revision)

    def test_data_identity_freezes_and_unchanged_copy_is_allowed(self):
        self.controller.evaluate("full")
        other = self.make_data(self.workspace / "different", train="8 9 time\n")
        self.assertEqual(self.controller.update_config({"data_dir": str(other)})["stop_reason"], "dataset_identity_changed")
        mirror = self.make_data(self.workspace / "mirror")
        self.assertTrue(self.controller.update_config({"data_dir": str(mirror)})["ok"])

    def test_data_content_change_with_same_size_and_mtime_is_detected(self):
        self.controller.evaluate("full")
        path = self.data / "Beauty_train.txt"
        before = path.stat()
        path.write_text(path.read_text().replace("1 2", "1 4"))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        result = self.controller.evaluate("full")
        self.assertEqual(result["stop_reason"], "dataset_identity_changed")
        self.assertEqual(self.agent.trainer.run.call_count, 1)
        self.assertFalse(self.controller.verification_status()["ok"])

    def test_parent_identity_is_enforced_in_a_new_session_before_first_training(self):
        result = self.controller.evaluate("full")
        other = self.make_data(self.workspace / "different", train="8 9 timestamp\n")
        fresh = self.make_controller(self.make_agent(), session="child",
                                     initial_config={"data_dir": str(other)},
                                     expected_data_identity=result["data_identity"])
        blocked = fresh.evaluate("full")
        self.assertEqual(blocked["stop_reason"], "dataset_identity_changed")
        self.assertEqual(fresh.training_count, 0)

    def test_source_or_data_modification_during_training_rejects_success(self):
        for name in ("source", "data"):
            with self.subTest(name=name):
                controller = self.make_controller(session="mutation-" + name)
                target = self.project / "model.py" if name == "source" else self.data / "Beauty_train.txt"
                original = target.read_text()
                def run(param_overrides):
                    target.write_text(original.replace("1", "8", 1))
                    return self.good_result(param_overrides)
                self.agent.trainer.run.side_effect = run
                result = controller.evaluate("full")
                self.assertEqual(result["status"], "INVALID_RESULT")
                self.assertIsNone(controller.last_verified_revision)
                target.write_text(original)

    def test_bad_result_protocol_never_verifies_full_run(self):
        cases = [{"returncode": 1}, {"evaluation_split": "test"}, {"result_source": "legacy_log"},
                 {"run_id": ""}, {"checkpoint_path": "absent.pt"},
                 {"metrics": {"NDCG@5": float("nan")}}, {"metrics": {"NDCG@10": 0.5}}]
        controller = self.make_controller(session="protocol", training_budget=len(cases))
        for override in cases:
            with self.subTest(override=override):
                self.agent.trainer.run.side_effect = lambda param_overrides: {**self.good_result(param_overrides), **override}
                result = controller.evaluate("full")
                self.assertEqual(result["status"], "INVALID_RESULT", result)
                self.assertIsNone(controller.last_verified_revision)

    def test_training_budget_counts_smoke_full_and_failed_runs_once(self):
        controller = self.make_controller(session="budget", training_budget=2)
        controller.evaluate("smoke")
        self.agent.trainer.run.side_effect = lambda param_overrides: {"status": "FAILED", "error": "runtime failure"}
        controller.evaluate("full")
        result = controller.evaluate("full")
        self.assertEqual(result["stop_reason"], "training_budget_exhausted")
        self.assertEqual(self.agent.trainer.run.call_count, 2)
        self.assertEqual(controller.training_count, 2)

    def test_unexpected_runner_exception_still_consumes_durable_budget(self):
        self.agent.trainer.run.side_effect = RuntimeError("executor unavailable")
        result = self.controller.evaluate("full")
        self.assertEqual(result["stop_reason"], "runner_exception")
        self.assertEqual(self.controller.training_count, 1)
        self.assertEqual(json.loads(self.controller.state_path.read_text())["training_count"], 1)
        self.assertEqual(self.agent.trainer.timeout, 300)

    def test_resume_preserves_budget_deadline_and_verification(self):
        with patch("agent.experiment_controller.time.time", return_value=1000):
            controller = self.make_controller(session="resume", training_budget=2, time_budget_seconds=10)
            controller.evaluate("full")
            old_deadline = controller.deadline
        with patch("agent.experiment_controller.time.time", return_value=1005):
            resumed = self.make_controller(self.make_agent(), session="resume", training_budget=100, time_budget_seconds=1000)
            self.assertEqual(resumed.training_count, 1)
            self.assertEqual(resumed.training_budget, 2)
            self.assertEqual(resumed.deadline, old_deadline)
            self.assertTrue(resumed.verification_status()["ok"])
            self.assertLessEqual(resumed.budget_state()["seconds_remaining"], 5)
        with patch("agent.experiment_controller.time.time", return_value=1011):
            result = resumed.evaluate("full")
            self.assertEqual(result["stop_reason"], "time_budget_exhausted")
            resumed.agent.trainer.run.assert_not_called()

    def test_import_cannot_reset_existing_usage_or_extend_deadline(self):
        self.controller.evaluate("full")
        state = self.controller.export_state()
        state.update(training_count=0, training_budget=100, deadline=self.controller.deadline + 1000)
        old_deadline = self.controller.deadline
        self.assertTrue(self.controller.import_state(state)["ok"])
        self.assertEqual(self.controller.training_count, 1)
        self.assertEqual(self.controller.training_budget, 3)
        self.assertEqual(self.controller.deadline, old_deadline)

    def test_resume_invalidates_verification_after_source_change(self):
        self.controller.evaluate("full")
        (self.project / "model.py").write_text("value = 2\n")
        resumed = self.make_controller(self.make_agent())
        self.assertIsNone(resumed.last_verified_revision)
        self.assertEqual(resumed.training_count, 1)

    def test_deadline_is_forwarded_to_runner_without_permanently_changing_timeout(self):
        observed = []
        controller = self.make_controller(session="timeout", time_budget_seconds=2)
        def run(param_overrides):
            observed.append(self.agent.trainer.timeout)
            return self.good_result(param_overrides)
        self.agent.trainer.run.side_effect = run
        controller.evaluate("full")
        self.assertGreater(observed[0], 0)
        self.assertLessEqual(observed[0], 2)
        self.assertEqual(self.agent.trainer.timeout, 300)


if __name__ == "__main__":
    unittest.main()
