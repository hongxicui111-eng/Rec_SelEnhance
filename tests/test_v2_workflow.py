"""V2 executes harmless subprocesses and real source transactions, with fake LLMs."""
import asyncio
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.config import AgentConfig
from agent.core import RecSelfEvolveAgent
from agent.database import Program, ProgramDatabase
from agent.evolve_engine import EvolutionEngine
from agent.researcher import IdeaData, ResearchReport
from agent.v2_workflow import V2CandidateEvaluator
from run_evolve_v2 import parse_args, build_config, build_engine_config, run_evolution


TRAIN_SCRIPT = '''import json, os, sys
from pathlib import Path
value = int(Path("models.py").read_text().split("=")[1].strip())
if value == 9:
    print("intentional candidate failure")
    sys.exit(2)
checkpoint = Path(os.environ["AGENT_RUN_ID"] + ".pth")
checkpoint.write_text("harmless test checkpoint")
score = 0.4 + value * 0.1
print("AGENT_RESULT: " + json.dumps({
    "completed": True, "split": "validation", "checkpoint_path": str(checkpoint),
    "metrics": {"NDCG@5": score, "NDCG@10": score},
}))
'''


def proposal(before, after, lr=None):
    return {"phase": "proposal", "param_changes": {"lr": lr} if lr else {},
            "structural_changes": [{"target_file": "models.py", "description": "test patch",
                                     "edits": [{"search": f"value = {before}",
                                                "replace": f"value = {after}"}]}]}


READ_MODEL = {"phase": "query", "queries": [{"action": "read_file", "args": {"file_key": "models.py"}}]}
IDEA = IdeaData("Improve model", "A small measured change", "Implement the proposed change")


class V2WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "project"
        self.root.mkdir()
        self.source = self.root / "models.py"
        self.source.write_text("value = 0\n")
        (self.root / "run_finetune_full.py").write_text(TRAIN_SCRIPT)
        # Valid synthetic fixtures satisfy the built-in dataset prerequisite;
        # the harmless training subprocess still does not import a model backend.
        (self.root / "data").mkdir()
        for split in ("train", "val"):
            (self.root / "data" / f"Beauty_{split}.txt").write_text("1 2 3 1700000000\n")
        self.logs = Path(self.temp.name) / "logs"
        self.config = AgentConfig(project_root=str(self.root), log_dir=str(self.logs),
                                  train_timeout=5, llm_enable_semantic_compression=False,
                                  smoke_epochs=0, agent_runtime='legacy')
        self.agent = RecSelfEvolveAgent(self.config)
        self.agent._max_code_fix_rounds = 0
        self.agent.llm.chat = Mock(side_effect=AssertionError("Unexpected LLM call"))
        self.evaluator = V2CandidateEvaluator(self.agent)

    def quiet(self, function, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return function(*args, **kwargs)

    def llm_responses(self, *items):
        self.agent.llm.chat = Mock(side_effect=[json.dumps(item) for item in items])

    def engine(self, iterations=2, evaluator=None):
        engine = EvolutionEngine(
            {"disable_search": True, "primary_metric": "NDCG@5",
             "checkpoint_dir": str(self.logs / "checkpoints")},
            str(self.root), max_iterations=iterations, num_islands=2, population_size=4,
            checkpoint_interval=1, candidate_evaluator=evaluator or self.evaluator,
        )
        engine.researcher.run = AsyncMock(return_value=([], [], [ResearchReport(IDEA, "report")]))
        return engine

    def test_candidate_is_trained_from_parent_and_bound_to_its_own_source_config_run(self):
        parent = self.quiet(self.evaluator.baseline)
        self.llm_responses(READ_MODEL, proposal(0, 1, 0.0002))
        child = self.quiet(self.evaluator, parent, IDEA, [], 1)
        self.assertIsNotNone(child)
        self.assertEqual(self.source.read_text(), "value = 0\n", "candidate must restore its parent")
        state = child.metadata["experiment_state"]
        self.assertEqual(state["config"]["lr"], 0.0002)
        self.assertIn("hidden_size", state["config"])
        self.assertEqual(child.metrics["NDCG@5"], 0.5)
        self.assertIn("value = 1", child.code)
        self.assertNotEqual(state["snapshot_id"], parent.metadata["experiment_state"]["snapshot_id"])
        self.assertNotEqual(state["run"]["run_id"], parent.metadata["experiment_state"]["run"]["run_id"])
        self.assertTrue(Path(state["run"]["log_path"]).is_file())
        self.evaluator.restore(child)
        self.assertEqual(self.source.read_text(), "value = 1\n")
        self.assertEqual(self.agent.adapter.base_args["lr"], 0.0002)

    def test_failed_candidate_is_not_added_or_assigned_parent_metrics_and_islands_advance(self):
        parent = self.quiet(self.evaluator.baseline)
        self.llm_responses(READ_MODEL, proposal(0, 1), READ_MODEL, proposal(1, 9))
        engine = self.engine()
        best = self.quiet(asyncio.run, engine.run(initial_program=parent))
        self.assertEqual(len(engine.database.programs), 2)
        self.assertEqual(best.metrics["NDCG@5"], 0.5)
        self.assertEqual(engine.database.last_iteration, 2)
        self.assertEqual(engine.database.island_generation, {0: 1, 1: 1})
        self.assertEqual(engine.database.current_island, 0)
        self.assertEqual(self.source.read_text(), "value = 1\n")
        self.assertTrue((self.logs / "checkpoints/checkpoint_2/programs.json").is_file())

    def test_resume_restores_full_state_skips_root_and_continues_iteration_numbers(self):
        parent = self.quiet(self.evaluator.baseline)
        self.llm_responses(READ_MODEL, proposal(0, 1, 0.0002))
        first = self.engine(iterations=1)
        child = self.quiet(asyncio.run, first.run(initial_program=parent))
        checkpoint = self.logs / "checkpoints/checkpoint_1"
        self.source.write_text("value = 100\n")
        self.agent.adapter.base_args["lr"] = 0.9
        self.llm_responses(READ_MODEL, proposal(1, 2))
        resumed = self.engine(iterations=2)
        resumed.database.load(str(checkpoint))
        root_run_id = resumed.database.get("root").metadata["experiment_state"]["run"]["run_id"]
        best = self.quiet(asyncio.run, resumed.run())
        self.assertEqual(len(resumed.database.programs), 3)
        self.assertEqual(resumed.database.last_iteration, 2)
        self.assertEqual(best.iteration_found, 2)
        self.assertEqual(best.metadata["experiment_state"]["config"]["lr"], 0.0002)
        self.assertEqual(root_run_id, parent.metadata["experiment_state"]["run"]["run_id"])
        self.assertTrue(all(isinstance(key, int) for key in resumed.database.islands))
        self.assertEqual(len(resumed.database.get(child.id).evolution_history), 1)
        self.evaluator.restore(best)
        self.assertEqual(self.source.read_text(), "value = 2\n")

    def test_unconfigured_engine_fails_before_research_or_unevaluated_root(self):
        engine = EvolutionEngine({}, str(self.root), max_iterations=1)
        engine.researcher.run = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, "candidate_evaluator"):
            asyncio.run(engine.run("value = 0", initial_metrics={"NDCG@5": 0.8}))
        self.assertEqual(engine.database.programs, {})
        engine.researcher.run.assert_not_called()

    def test_cli_uses_shared_baseline_query_evaluation_and_restores_best(self):
        args = parse_args(["--project", str(self.root), "--log-dir", str(self.logs),
                           "--iterations", "1", "--num-islands", "2", "--population-size", "4",
                           "--disable-search", "--coder-temp", "0.21", "--researcher-temp", "0.61",
                           "--agent-runtime", "legacy"])
        replies = [json.dumps(READ_MODEL), json.dumps(proposal(0, 1, 0.0002))]
        with patch("agent.llm_client.LLMClient.chat", side_effect=replies) as llm, \
                patch("agent.researcher.ResearcherAgent.run", new_callable=AsyncMock) as research:
            research.return_value = ([], [], [ResearchReport(IDEA, "report")])
            best = self.quiet(asyncio.run, run_evolution(args, build_config(args)))
        self.assertEqual(best.metrics["NDCG@5"], 0.5)
        self.assertEqual(self.source.read_text(), "value = 1\n")
        self.assertEqual(llm.call_args.kwargs["temperature"], 0.21)
        summary = json.loads((self.logs / "evolution_summary_v2.json").read_text())
        self.assertEqual(summary["primary_metric"], "NDCG@5")
        self.assertEqual(summary["best_experiment"]["experiment_state"]["config"]["lr"], 0.0002)

    def test_failed_baseline_never_creates_root(self):
        self.source.write_text("value = 9\n")
        with self.assertRaisesRegex(RuntimeError, "baseline failed"):
            self.quiet(self.evaluator.baseline)
        self.assertEqual(self.source.read_text(), "value = 9\n")


class V2ConfigurationTests(unittest.TestCase):
    def test_explicit_metric_cutoff_and_finite_scores(self):
        database = ProgramDatabase(primary_metric="NDCG@5")
        for name, metrics in [("wrong-cutoff", {"NDCG@10": 0.99}),
                              ("nan", {"NDCG@5": float("nan")}),
                              ("first", {"NDCG@5": 0.3}),
                              ("best", {"ndcg@5": 0.4})]:
            database.add(Program(name, "", {}, "root", metrics=metrics))
        self.assertEqual(database.get_best_program().id, "best")
        self.assertEqual(database.best_program_id, "best")
        self.assertEqual(database.score(database.get("wrong-cutoff")), float("-inf"))

    def test_cli_credentials_temperatures_and_disable_search_are_connected(self):
        args = parse_args(["--llm-url", "http://example.invalid/v1", "--llm-key", "test-token",
                           "--researcher-temp", "0.61", "--coder-temp", "0.21", "--disable-search"])
        engine = EvolutionEngine(build_engine_config(args), "/unused")
        self.assertEqual(engine.researcher.llm_client.api_url, "http://example.invalid/v1")
        self.assertEqual(engine.researcher.llm_client.api_key, "test-token")
        self.assertEqual(engine.researcher.temperature, 0.61)
        self.assertEqual(engine.coder.temperature, 0.21)
        engine.researcher._do_search = AsyncMock(side_effect=AssertionError("Search must be disabled"))
        self.assertEqual(asyncio.run(engine.researcher._search_research()), [])
        engine.researcher._do_search.assert_not_called()

    def test_unsupported_legacy_flags_warn_instead_of_silently_doing_nothing(self):
        with self.assertWarnsRegex(UserWarning, "search-time-bias"):
            parse_args(["--search-time-bias", "1"])


if __name__ == "__main__":
    unittest.main()
