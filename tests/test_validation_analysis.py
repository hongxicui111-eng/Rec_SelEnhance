"""Offline contract tests for the isolated train/validation inference worker."""
import builtins
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.core import RecSelfEvolveAgent
from agent.project_adapter import SeqRecAdapter
from agent.train_runner import FaultTolerantTrainRunner


class ValidationAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="validation worker ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / "project"
        self.cwd = self.project / "Recmodel"
        self.cwd.mkdir(parents=True)
        self.data = self.root / "external data"
        self.data.mkdir()
        self.run_dir = self.root / "runs" / "run1"
        self.run_dir.mkdir(parents=True)
        self.checkpoint = self.run_dir / "checkpoint.pt"
        self.checkpoint.write_text(json.dumps({"vocabulary_size": 32}))
        self.log = self.run_dir / "output.log"
        self.log.touch()
        self.agent = object.__new__(RecSelfEvolveAgent)
        self.agent.config = SimpleNamespace(
            project_root=str(self.project), log_dir=str(self.root / "logs"),
            num_train_subset=4, surprise_eval_topk=10, num_wrong_case_samples=3,
        )
        self.agent.adapter = SeqRecAdapter(str(self.project), data_name="WrongDataset", gpu_id="0")
        self.agent.adapter.build_source_code_context = Mock(return_value="current source")
        self.agent.trainer = FaultTolerantTrainRunner(self.agent.adapter, timeout=5)
        effective = dict(self.agent.adapter.base_args)
        effective.update(data_name="RunDataset", data_dir=str(self.data), gpu_id="3", hidden_size=4)
        self.agent._current_train_result = {
            "status": "SUCCESS", "run_id": "run1", "log_path": str(self.log),
            "checkpoint_path": str(self.checkpoint), "cwd": str(self.cwd),
            "effective_config": effective, "evaluation_split": "validation",
            "command": [sys.executable, "-u", str(self.cwd / "run_finetune_full.py")],
            "execution_env": {"CUDA_VISIBLE_DEVICES": "5", "PYTHONUNBUFFERED": "1"},
        }
        self.agent.item_text_map = {"1": "item one"}
        self.agent.case_analyzer = Mock()
        self.agent.case_analyzer.analyze_wrong_cases.return_value = {"parse_success": True, "summary": "ok"}
        self.agent.case_analyzer.analyze_surprise_optimization.return_value = {"summary": "ok"}
        self.agent.case_analyzer.generate_combined_report.return_value = {"summary": "combined"}

    def invoke(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return self.agent._phase_surprise_analysis({"NDCG@5": 0.4})

    @staticmethod
    def write_inference(argv, **kwargs):
        payload = json.loads(Path(argv[-2]).read_text())
        output = {
            "status": "SUCCESS", "run_id": payload["run_id"],
            "checkpoint_path": payload["checkpoint_path"], "evaluation_split": "validation",
            "evaluation_report": {"val_full": {"NDCG@5": 0.4}, "diagnosis": {}},
            "wrong_text_cases": [{"split": "validation"}],
        }
        Path(argv[-1]).write_text(json.dumps(output))
        return "", 0

    def test_parent_uses_run_context_without_importing_model_modules(self):
        self.agent.trainer._run_with_streaming = Mock(side_effect=self.write_inference)
        original_import = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "models", "modules", "datasets", "utils"}:
                raise AssertionError("Control process imported project/model code")
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=guarded_import):
            result = self.invoke()
        self.assertIsNotNone(result)
        call = self.agent.trainer._run_with_streaming.call_args
        argv = call.args[0]
        payload = json.loads(Path(argv[-2]).read_text())
        self.assertEqual(call.kwargs["cwd"], str(self.cwd.resolve()))
        self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "5")
        self.assertEqual(payload["effective_config"]["data_dir"], str(self.data))
        self.assertEqual(payload["effective_config"]["data_name"], "RunDataset")
        self.assertEqual(payload["checkpoint_path"], str(self.checkpoint.resolve()))
        self.assertEqual(Path(argv[-2]).parent.parent, self.run_dir.resolve())
        self.assertEqual(self.agent.case_analyzer.analyze_wrong_cases.call_args.kwargs["model_config"],
                         self.agent._current_train_result["effective_config"])
        self.assertEqual(self.agent.adapter.base_args["data_name"], "WrongDataset")

    def test_missing_verified_checkpoint_skips_execution_and_llm(self):
        self.agent.trainer._run_with_streaming = Mock()
        self.checkpoint.unlink()
        self.assertIsNone(self.invoke())
        self.agent.trainer._run_with_streaming.assert_not_called()
        self.agent.case_analyzer.analyze_wrong_cases.assert_not_called()

    def test_inference_results_are_not_reused_across_runs(self):
        self.agent.trainer._run_with_streaming = Mock(side_effect=self.write_inference)
        first = self.invoke()
        next_dir = self.root / "runs" / "run2"
        next_dir.mkdir()
        checkpoint = next_dir / "checkpoint.pt"
        checkpoint.write_bytes(b"other checkpoint")
        self.agent._current_train_result.update(
            run_id="run2", log_path=str(next_dir / "output.log"), checkpoint_path=str(checkpoint))
        second = self.invoke()
        self.assertEqual(self.agent.trainer._run_with_streaming.call_count, 2)
        self.assertNotEqual(first["analysis_path"], second["analysis_path"])
        self.assertEqual(first["analysis_run_id"], "run1")
        self.assertEqual(second["analysis_run_id"], "run2")

    def test_worker_result_from_wrong_run_is_rejected(self):
        def incorrect(argv, **kwargs):
            self.write_inference(argv, **kwargs)
            path = Path(argv[-1])
            result = json.loads(path.read_text())
            result["run_id"] = "old experiment"
            path.write_text(json.dumps(result))
            return "", 0
        self.agent.trainer._run_with_streaming = Mock(side_effect=incorrect)
        self.assertIsNone(self.invoke())
        self.agent.case_analyzer.analyze_wrong_cases.assert_not_called()

    def test_heldout_run_and_test_metrics_are_rejected(self):
        self.agent.trainer._run_with_streaming = Mock(side_effect=self.write_inference)
        self.agent._current_train_result["evaluation_split"] = "test"
        self.assertIsNone(self.invoke())
        self.agent.trainer._run_with_streaming.assert_not_called()

    def test_analysis_timeout_does_not_call_llm(self):
        self.agent.trainer._run_with_streaming = Mock(
            side_effect=subprocess.TimeoutExpired(["worker"], 5, output="partial"))
        self.assertIsNone(self.invoke())
        self.agent.case_analyzer.analyze_wrong_cases.assert_not_called()
        self.assertEqual(len(list(self.run_dir.glob("analysis_*/request.json"))), 1)

    def install_fake_project(self):
        files = {
            "torch.py": """
                import json, os
                from types import SimpleNamespace
                cuda = SimpleNamespace(is_available=lambda: True)
                def load(path, map_location):
                    assert map_location == 'cpu'
                    with open(path) as handle:
                        size = json.load(handle)['vocabulary_size']
                    return {'item_embeddings.weight': SimpleNamespace(shape=(size, 4))}
            """,
            "utils.py": """
                from pathlib import Path
                def set_seed(seed): pass
                def get_user_seqs(filename):
                    assert not filename.endswith('_test.txt'), 'held-out data was opened'
                    path = Path(filename)
                    assert path.is_file(), filename
                    values = [int(v) for v in path.read_text().split()]
                    return [values], max(values), {}
                def generate_rating_matrix(sequences, item_size):
                    return {'sequences': sequences, 'item_size': item_size}
            """,
            "models.py": """
                class SASRec:
                    def __init__(self, args):
                        assert args.item_size == 32
                        self.args = args
                    def load_state_dict(self, state):
                        assert state['item_embeddings.weight'].shape[0] == self.args.item_size
                    def cuda(self): return self
            """,
            "surprise_eval.py": """
                import os
                class SurpriseEvaluator:
                    def __init__(self, args, model): self.args = args
                    def full_evaluation(self, train, valid, test, train_matrix, valid_matrix, test_matrix, **kw):
                        assert test is None and test_matrix is None
                        assert kw['validation_only'] is True
                        assert self.args.data_name == 'RunDataset'
                        return {'evaluation_split': 'validation', 'val_full': {'NDCG@5': 0.4},
                                'train_subset': {'NDCG@5': 0.5}, 'diagnosis': {},
                                'worker_gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                                'worker_pid': os.getpid()}
            """,
            "error_case_extractor.py": """
                class ErrorCaseExtractor:
                    def __init__(self, args, model, mapping): pass
                    def extract_wrong_cases(self, data, matrix, topk):
                        return [{'user_id': 0, 'history': data[0][:-1], 'target': data[0][-1]}]
                    def convert_to_text(self, cases, num_samples):
                        return [{'user_id': c['user_id'], 'history_ids': c['history'],
                                 'target_id': c['target']} for c in cases[:num_samples]]
            """,
        }
        for name, source in files.items():
            (self.cwd / name).write_text(textwrap.dedent(source))
        (self.data / "RunDataset_train.txt").write_text("1 2 3")
        (self.data / "RunDataset_val.txt").write_text("1 2 4")
        # A test file with an invalid ID makes any accidental held-out read visible.
        (self.data / "RunDataset_test.txt").write_text("99999")

    def test_real_worker_uses_exact_checkpoint_external_data_and_gpu_without_test_split(self):
        self.install_fake_project()
        before = {name: sys.modules.get(name) for name in ("torch", "utils", "models", "datasets")}
        result = self.invoke()
        self.assertIsNotNone(result)
        inference = json.loads(Path(result["analysis_path"]).read_text())
        self.assertEqual(inference["checkpoint_path"], str(self.checkpoint.resolve()))
        self.assertEqual(inference["item_size"], 32)
        self.assertEqual(inference["input_files"], [
            str(self.data.resolve() / "RunDataset_train.txt"),
            str(self.data.resolve() / "RunDataset_val.txt"),
        ])
        self.assertEqual(inference["evaluation_report"]["worker_gpu"], "5")
        self.assertNotEqual(inference["evaluation_report"]["worker_pid"], os.getpid())
        self.assertEqual({case["split"] for case in inference["wrong_text_cases"]}, {"train", "validation"})
        for name, module in before.items():
            self.assertIs(sys.modules.get(name), module)

    def test_worker_resolves_relative_data_dir_against_recorded_cwd(self):
        self.install_fake_project()
        self.agent._current_train_result["effective_config"]["data_dir"] = os.path.relpath(self.data, self.cwd)
        self.assertIsNotNone(self.invoke())

    def test_worker_rejects_checkpoint_vocabulary_mismatch(self):
        self.install_fake_project()
        (self.data / "RunDataset_val.txt").write_text("1 2 99")
        self.assertIsNone(self.invoke())
        self.agent.case_analyzer.analyze_wrong_cases.assert_not_called()
        result_path = next(self.run_dir.glob("analysis_*/inference.json"))
        failure = json.loads(result_path.read_text())
        self.assertEqual(failure["status"], "FAILED")
        self.assertIn("outside the checkpoint vocabulary", failure["error"])


if __name__ == "__main__":
    unittest.main()
