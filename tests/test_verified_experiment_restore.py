"""Restoring measured V2 programs must revalidate their evidence atomically."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import unittest

import test_engineering_integration as engineering_fixtures
from agent.experiment_controller import validate_restored_experiment
from agent.v2_workflow import V2CandidateEvaluator


class VerifiedExperimentRestoreTests(unittest.TestCase):
    def setUp(self):
        self.fixture = engineering_fixtures.EngineeringIntegrationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.agent = self.fixture.agent
        self.evaluator = V2CandidateEvaluator(self.agent)
        self.program = self.fixture.quiet(self.evaluator.baseline)
        self.record = self.program.metadata["experiment_state"]
        self.checkpoint = Path(self.record["run"]["checkpoint_path"])
        self.fixture.source.write_text("value = 7\n")
        self.agent.adapter.base_args["lr"] = 0.9
        self.agent._current_train_result = {"status": "UNRELATED_CURRENT_STATE"}
        self.previous_config = copy.deepcopy(self.agent.adapter.base_args)
        self.previous_run = copy.deepcopy(self.agent._current_train_result)
        self.previous_store = self.agent.struct_applier._snapshot_dir
        self.previous_log_dir = self.agent.struct_applier._log_dir

    def assert_workspace_unchanged(self):
        self.assertEqual(self.fixture.source.read_text(), "value = 7\n")
        self.assertEqual(self.agent.adapter.base_args, self.previous_config)
        self.assertEqual(self.agent._current_train_result, self.previous_run)
        self.assertEqual(self.agent.struct_applier._snapshot_dir, self.previous_store)
        self.assertEqual(self.agent.struct_applier._log_dir, self.previous_log_dir)

    def test_new_autonomous_run_records_weight_hash_and_restores_verified_state(self):
        expected = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.assertEqual(self.record["run"]["checkpoint_sha256"], expected)
        state = self.fixture.quiet(self.evaluator.restore, self.program)
        self.assertEqual(self.fixture.source.read_text(), "value = 0\n")
        self.assertEqual(self.agent.adapter.base_args, state.config)
        self.assertEqual(self.agent._current_train_result, state.run)
        verified = validate_restored_experiment(self.agent, state.config, state.run, state.metrics)
        self.assertTrue(verified["ok"], verified)
        self.assertEqual(verified["verification_scope"], "content_bound")

    def test_missing_checkpoint_rejects_restore_without_switching_workspace(self):
        self.checkpoint.unlink()
        with self.assertRaisesRegex(ValueError, "checkpoint is missing"):
            self.fixture.quiet(self.evaluator.restore, self.program)
        self.assert_workspace_unchanged()

    def test_changed_checkpoint_bytes_with_same_size_and_time_are_rejected(self):
        before = self.checkpoint.stat()
        self.checkpoint.write_bytes(b"x" * before.st_size)
        os.utime(self.checkpoint, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.fixture.quiet(self.evaluator.restore, self.program)
        self.assert_workspace_unchanged()

    def test_missing_input_data_rejects_restore_and_rolls_back_workspace(self):
        (self.fixture.root / "data" / "Beauty_val.txt").unlink()
        with self.assertRaisesRegex(ValueError, "input data is unavailable"):
            self.fixture.quiet(self.evaluator.restore, self.program)
        self.assert_workspace_unchanged()

    def test_changed_input_content_rejects_original_metrics(self):
        data = self.fixture.root / "data" / "Beauty_train.txt"
        before = data.stat()
        data.write_text(data.read_text().replace("1 2", "1 4"))
        os.utime(data, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "data identity"):
            self.fixture.quiet(self.evaluator.restore, self.program)
        self.assert_workspace_unchanged()

    def test_config_cannot_be_detached_from_the_actual_run(self):
        tampered = copy.deepcopy(self.program)
        tampered.metadata["experiment_state"]["config"]["lr"] = 0.002
        with self.assertRaisesRegex(ValueError, "actual effective configuration"):
            self.fixture.quiet(self.evaluator.restore, tampered)
        self.assert_workspace_unchanged()

    def test_self_consistent_snapshot_still_must_match_verified_source_revision(self):
        snapshot = self.previous_store / self.record["snapshot_id"]
        source = snapshot / "files" / "models.py"
        source.write_text("value = 6\n")
        manifest_path = snapshot / "_meta.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["file_hashes"]["models.py"] = hashlib.sha256(source.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "verified revision"):
            self.fixture.quiet(self.evaluator.restore, self.program)
        self.assert_workspace_unchanged()

    def test_failed_restore_from_another_store_restores_previous_store_and_state(self):
        other_store = Path(self.fixture.temp.name) / "other_store" / "rollback_snapshots"
        shutil.copytree(self.previous_store, other_store)
        program = copy.deepcopy(self.program)
        program.metadata["snapshot_store"] = str(other_store)
        self.checkpoint.unlink()
        with self.assertRaisesRegex(ValueError, "checkpoint is missing"):
            self.fixture.quiet(self.evaluator.restore, program)
        self.assert_workspace_unchanged()

    def test_legacy_without_hashes_requires_checkpoint_and_reports_weaker_binding(self):
        legacy = copy.deepcopy(self.program)
        run = legacy.metadata["experiment_state"]["run"]
        for key in ("checkpoint_sha256", "verified_revision", "controller", "data_identity", "stage"):
            run.pop(key, None)
        state = self.fixture.quiet(self.evaluator.restore, legacy)
        evidence = validate_restored_experiment(self.agent, state.config, state.run, state.metrics)
        self.assertTrue(evidence["ok"], evidence)
        self.assertEqual(evidence["verification_scope"], "legacy_compatibility")
        self.assertFalse(evidence["bindings"]["checkpoint_hash"])
        self.checkpoint.unlink()
        with self.assertRaisesRegex(ValueError, "checkpoint is missing"):
            self.fixture.quiet(self.evaluator.restore, legacy)

    def test_restore_validation_does_not_create_engineering_sessions_or_reset_budgets(self):
        sessions = Path(self.fixture.config.log_dir) / "agent_sessions"
        existing = {str(path): path.read_bytes() for path in sessions.glob("*/experiment_state.json")}
        self.fixture.quiet(self.evaluator.restore, self.program)
        current = {str(path): path.read_bytes() for path in sessions.glob("*/experiment_state.json")}
        self.assertEqual(current, existing)


if __name__ == "__main__":
    unittest.main()
