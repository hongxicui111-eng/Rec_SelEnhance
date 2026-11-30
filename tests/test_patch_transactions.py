"""Offline regressions for exact patch transactions and experiment quality."""
import tempfile
import unittest
import os
import py_compile
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from agent.quality_guard import EvolutionQualityGuard, SafetyGuardrails
from agent.structure_applier import StructureApplier
from agent.iterative_memory import IterativeMemory


class PatchTransactionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "project"
        self.root.mkdir()
        self.applier = StructureApplier(str(self.root), log_dir=str(self.root / "logs"))

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    @staticmethod
    def edit(name, search, replacement):
        return {"target_file": name, "edits": [{"search": search, "replace": replacement}]}

    def test_failed_second_file_restores_first_file(self):
        first = self.write("first.py", "value = 1\n")
        second = self.write("second.py", "other = 2\n")
        result = self.applier.apply_structural_changes([
            self.edit("first.py", "value = 1", "value = 3"),
            self.edit("second.py", "missing = 2", "other = 4"),
        ])
        self.assertEqual(result["status"], "ROLLBACK")
        self.assertTrue(result["rollback_result"]["ok"])
        self.assertEqual(result["applied_changes"], [])
        self.assertEqual(first.read_text(), "value = 1\n")
        self.assertEqual(second.read_text(), "other = 2\n")

    def test_failed_required_edit_does_not_write_partial_file(self):
        path = self.write("sample.py", "first = 1\nsecond = 2\n")
        result = self.applier.apply_structural_changes([{
            "target_file": "sample.py", "edits": [
                {"search": "first = 1", "replace": "first = 3"},
                {"search": "missing = 2", "replace": "second = 4"},
            ],
        }])
        self.assertEqual(result["status"], "ALL_FAILED")
        self.assertEqual(path.read_text(), "first = 1\nsecond = 2\n")
        self.assertEqual(result["detailed_failure_info"][0]["failed_edit_details"][0]["edit_idx"], 1)

    def test_ambiguous_exact_match_is_rejected(self):
        path = self.write("sample.py", "def first():\n    return 1\n\ndef second():\n    return 1\n")
        original = path.read_text()
        result = self.applier.apply_structural_changes([self.edit("sample.py", "return 1", "return 2")])
        diagnostic = result["failed_changes"][0]["result"]["failed_edit_details"][0]["match_diagnostic"]
        self.assertEqual(diagnostic["exact_match_count"], 2)
        self.assertEqual(path.read_text(), original)

    def test_fuzzy_and_whitespace_matches_are_diagnostic_only(self):
        content = "first = 1\nsecond = 2\nthird = 3\nfourth = 4\nfifth = 5\n"
        for search in (content.replace("third = 3", "third = 30"), "first  = 1"):
            replacement, _ = self.applier._str_replace(content, search, "replacement = 1")
            self.assertIsNone(replacement)
            self.assertEqual(self.applier._last_match_diagnostic["failure_reason"], "no_exact_match")
            self.assertIn("best_fuzzy_ratio", self.applier._last_match_diagnostic)

    def test_failed_search_does_not_fall_back_to_inserting_definition(self):
        path = self.write("sample.py", "value = 1\n")
        result = self.applier.apply_structural_changes([
            self.edit("sample.py", "missing = 1", "def new_function():\n    return 3\n")
        ])
        self.assertEqual(result["status"], "ALL_FAILED")
        self.assertEqual(path.read_text(), "value = 1\n")

    def test_legacy_wrapper_cleaning_preserves_assignments_calls_and_indentation(self):
        code = '    parser.add_argument("--temperature", default=0.1)\n    value = 1'
        self.assertEqual(self.applier.clean_new_code(code), code)
        self.assertEqual(self.applier.clean_new_code("```python\n" + code + "\n```"), code)

    def test_checkpoints_are_unique_immutable_and_independent_of_last_patch(self):
        path = self.write("nested/sample.py", "value = 1\n")
        first = self.applier.create_checkpoint()
        path.write_text("value = 2\n")
        second = self.applier.create_checkpoint()
        self.assertNotEqual(first, second)
        self.assertIsNone(self.applier._current_snapshot_id)
        self.assertTrue(self.applier.restore_checkpoint(first)["ok"])
        self.assertEqual(path.read_text(), "value = 1\n")
        self.assertTrue(self.applier.restore_checkpoint(second)["ok"])
        self.assertEqual(path.read_text(), "value = 2\n")

    def test_restore_recreates_deleted_nested_sources_and_removes_added_sources(self):
        original = self.write("package/model.py", "value = 1\n")
        same_basename = self.write("another/model.py", "value = 2\n")
        ignored = [self.write(f"{directory}/untouched.py", "value = 3\n")
                   for directory in ("logs", ".venv", ".git", "__pycache__", "custom_python_env")]
        self.write("custom_python_env/pyvenv.cfg", "home = /python\n")
        checkpoint = self.applier.create_checkpoint()
        original.unlink()
        same_basename.write_text("value = 99\n")
        added = self.write("new_package/new.py", "value = 4\n")
        for path in ignored:
            path.write_text("value = 5\n")
        result = self.applier.restore_checkpoint(checkpoint)
        self.assertTrue(result["ok"])
        self.assertEqual(original.read_text(), "value = 1\n")
        self.assertEqual(same_basename.read_text(), "value = 2\n")
        self.assertFalse(added.exists())
        self.assertIn("new_package/new.py", result["removed_files"])
        self.assertTrue(all(path.read_text() == "value = 5\n" for path in ignored))

    def test_corrupt_checkpoint_is_rejected_before_any_restore(self):
        path = self.write("sample.py", "value = 1\n")
        checkpoint = self.applier.create_checkpoint()
        (self.applier._snapshot_dir / checkpoint / "files" / "sample.py").write_text("value = 2\n")
        path.write_text("value = 3\n")
        result = self.applier.restore_checkpoint(checkpoint)
        self.assertFalse(result["ok"])
        self.assertEqual(path.read_text(), "value = 3\n")

    def test_outside_absolute_relative_and_symlink_targets_are_rejected(self):
        outside = Path(self.temp.name) / "outside.py"
        outside.write_text("value = 1\n")
        (self.root / "link.py").symlink_to(outside)
        for target in (str(outside), "../outside.py", "link.py"):
            self.assertIsNone(self.applier._resolve_file_path(target))
            result = self.applier.apply_structural_changes([self.edit(target, "value = 1", "value = 2")])
            self.assertNotEqual(result["status"], "SUCCESS")
        self.assertEqual(outside.read_text(), "value = 1\n")
        self.assertFalse(self.applier.restore_checkpoint("../outside")["ok"])

    def test_exception_restores_source_and_removes_new_managed_files(self):
        path = self.write("sample.py", "value = 1\n")
        def failing_validation(_):
            self.write("generated/new.py", "value = 2\n")
            raise RuntimeError("validator failed")
        with patch.object(self.applier, "_validate_all_modified_files", side_effect=failing_validation):
            result = self.applier.apply_structural_changes([self.edit("sample.py", "value = 1", "value = 3")])
        self.assertEqual(result["status"], "ROLLBACK")
        self.assertEqual(path.read_text(), "value = 1\n")
        self.assertFalse((self.root / "generated/new.py").exists())

    def test_failed_restore_is_reported_as_error(self):
        self.write("sample.py", "value = 1\n")
        with patch.object(self.applier, "restore_checkpoint", return_value={"ok": False, "error": "disk error"}):
            result = self.applier.apply_structural_changes([self.edit("sample.py", "missing", "value = 2")])
        self.assertEqual(result["status"], "ERROR")
        self.assertIn("rollback failed", result["error"])

    def test_failed_patch_keeps_previous_successful_patch_undo_pointer(self):
        path = self.write("sample.py", "value = 1\n")
        result = self.applier.apply_structural_changes([self.edit("sample.py", "value = 1", "value = 2")])
        self.assertEqual(result["status"], "SUCCESS")
        pointer = self.applier._current_snapshot_id
        self.applier.apply_structural_changes([self.edit("sample.py", "missing", "value = 3")])
        self.assertEqual(self.applier._current_snapshot_id, pointer)
        self.assertTrue(self.applier.rollback_last_changes()["ok"])
        self.assertEqual(path.read_text(), "value = 1\n")

    def test_missing_legacy_method_never_replaces_entire_class(self):
        path = self.write("sample.py", "class Model:\n    def existing(self):\n        return 1\n")
        original = path.read_text()
        result = self.applier.apply_structural_changes([{
            "target_file": "sample.py", "target_class_or_function": "Model.missing",
            "insert_position": "replace_function", "new_code": "def missing(self):\n    return 2\n",
        }])
        self.assertEqual(result["status"], "ALL_FAILED")
        self.assertEqual(path.read_text(), original)

    def test_nested_module_is_validated_by_exact_path(self):
        self.write("sample.py", "raise RuntimeError('wrong module')\n")
        self.write("package/__init__.py", "")
        self.write("package/helper.py", "value = 1\n")
        nested = self.write("package/sample.py", "from .helper import value\nother = value\n")
        result = self.applier.apply_structural_changes([
            self.edit("package/sample.py", "other = value", "other = value + 1")
        ])
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertIn("other = value + 1", nested.read_text())

    def test_missing_preexisting_hardcoded_symbols_do_not_block_valid_patch(self):
        path = self.write("trainers.py", "class Trainer:\n    value = 1\n")
        result = self.applier.apply_structural_changes([
            self.edit("trainers.py", "value = 1", "value = 2")
        ])
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertIn("value = 2", path.read_text())

    def test_removing_existing_protected_symbol_rolls_back(self):
        path = self.write("models.py", "class SASRec:\n    pass\n")
        original = path.read_text()
        result = self.applier.apply_structural_changes([
            self.edit("models.py", "class SASRec:", "class Other:")
        ])
        self.assertEqual(result["status"], "ROLLBACK", result)
        self.assertEqual(path.read_text(), original)

    def test_same_timestamp_same_size_edit_and_restore_invalidate_real_import_cache(self):
        path = self.write("sample.py", "value = 1\n")
        timestamp = 1700000000
        os.utime(path, (timestamp, timestamp))
        py_compile.compile(str(path), doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
        checkpoint = self.applier.create_checkpoint()
        original_write = Path.write_text

        def write_with_same_timestamp(target, *args, **kwargs):
            result = original_write(target, *args, **kwargs)
            if target.resolve() == path.resolve():
                os.utime(target, (timestamp, timestamp))
            return result

        def imported_value():
            return subprocess.check_output(
                [sys.executable, "-c", "import sample; print(sample.value)"],
                cwd=str(self.root), text=True,
            ).strip()

        with patch.object(Path, "write_text", new=write_with_same_timestamp):
            result = self.applier.apply_structural_changes([
                self.edit("sample.py", "value = 1", "value = 2")
            ])
        self.assertEqual(result["status"], "SUCCESS", result)
        self.assertEqual(imported_value(), "2")
        self.assertTrue(self.applier.restore_checkpoint(checkpoint)["ok"])
        self.assertEqual(imported_value(), "1")


class TransactionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "sample.py").write_text("value = 1\n")
        self.memory = self.load_memory()

    def load_memory(self):
        return IterativeMemory(str(self.root), log_dir=str(self.root / "logs"),
                               source_files=["sample.py"])

    def record(self, iteration, transaction_id=None):
        return self.memory.record_modification(
            iteration, [], {"status": "SUCCESS"}, {"ndcg@5": 0.4},
            metrics_after={"ndcg@5": 0.5}, transaction_id=transaction_id,
        )

    def test_rollback_only_marks_named_transaction_and_persists_identity(self):
        baseline = self.record(3, "baseline-transaction")
        candidate = self.record(3, "candidate-transaction")
        other_candidate = self.record(3, "other-candidate")
        legacy = self.record(3)
        self.memory.record_rollback(3, "candidate failed", transaction_id="candidate-transaction")
        self.assertFalse(baseline["rolled_back"])
        self.assertTrue(candidate["rolled_back"])
        self.assertFalse(other_candidate["rolled_back"])
        self.assertFalse(legacy["rolled_back"])
        loaded = self.load_memory().modification_records
        self.assertEqual([record["transaction_id"] for record in loaded],
                         ["baseline-transaction", "candidate-transaction", "other-candidate", None])
        self.assertEqual([record["rolled_back"] for record in loaded], [False, True, False, False])

    def test_rollback_without_transaction_preserves_legacy_iteration_behavior(self):
        baseline = self.record(3, "baseline")
        candidate = self.record(3, "candidate")
        legacy = self.record(3)
        other_iteration = self.record(4, "other")
        self.memory.record_rollback(3, "legacy rollback")
        self.assertTrue(all(record["rolled_back"] for record in (baseline, candidate, legacy)))
        self.assertFalse(other_iteration["rolled_back"])


class QualityGuardRegressionTests(unittest.TestCase):
    def test_metric_case_and_cutoff_separator_are_normalized(self):
        guard = EvolutionQualityGuard(primary_metric="ndcg@5")
        guard.update(-1, {"NDCG_5": 0.4}, {"lr": 0.01})
        self.assertEqual(guard.best_index, -1)
        self.assertEqual(guard._get_primary_value(guard.best_metrics), 0.4)

    def test_missing_wrong_cutoff_nonfinite_and_boolean_metrics_are_rejected(self):
        guard = EvolutionQualityGuard(primary_metric="ndcg@5")
        invalid = [{}, {"loss": 0.1}, {"NDCG@10": 0.5}, {"NDCG@5": True}]
        invalid.extend({"NDCG@5": value} for value in (float("nan"), float("inf"), "nan", "bad", None))
        for metrics in invalid:
            self.assertEqual(guard.update(0, metrics)["action"], "INVALID_METRICS")
        self.assertEqual(guard.history, [])
        self.assertEqual(guard.best_metrics, {})

    def test_best_baseline_and_full_config_are_immutable(self):
        guard = EvolutionQualityGuard(primary_metric="NDCG@5")
        baseline, config = {"ndcg@5": 0.8}, {"lr": 0.01, "nested": {"seed": 4}}
        guard.update(-1, baseline, config)
        baseline["ndcg@5"] = 0.1
        config["nested"]["seed"] = 99
        guard.update(0, {"NDCG@5": 0.2}, {"lr": 0.001})
        self.assertEqual(guard.best_index, -1)
        self.assertEqual(guard.best_metrics["ndcg@5"], 0.8)
        self.assertEqual(guard.best_config["nested"]["seed"], 4)
        self.assertEqual(guard.get_summary()["total_iterations"], 1)

    def test_plateau_rotates_strategies_including_zero_metrics(self):
        guard = EvolutionQualityGuard(primary_metric="NDCG@5", window_size=3)
        decisions = [guard.update(i, {"NDCG@5": 0.0}) for i in range(7)]
        self.assertEqual([decision.get("strategy") for decision in decisions[2:]],
                         ["aggressive", "explorative", "conservative", "focused", "aggressive"])

    def test_safety_rules_reject_nonfinite_and_missing_required_metric(self):
        guard = SafetyGuardrails({"ndcg@5": {"min": 0.0, "max": 1.0}})
        self.assertEqual(guard.check_metrics({"NDCG_5": 0.4}), [])
        self.assertTrue(guard.check_metrics({"NDCG@5": float("nan")}))
        self.assertTrue(guard.check_metrics({"loss": 0.4}))


if __name__ == "__main__":
    unittest.main()
