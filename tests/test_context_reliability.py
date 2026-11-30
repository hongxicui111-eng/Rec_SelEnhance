"""Offline regressions for context retention, diagnosis, and compression failure."""

import ast
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.code_query_tool import CodeQueryTool
from agent.config import AgentConfig
from agent.context_compressor import LLMContextCompressor
from agent.core import RecSelfEvolveAgent
from agent.prompts import (QUERY_BASED_FIX_PHASE1_PROMPT,
                           QUERY_BASED_FIX_PHASE2_PROMPT,
                           QUERY_BASED_FIX_FINAL_PROMPT)
from agent.query_context import QueryContext


def query(file_name):
    return {"phase": "query", "queries": [
        {"action": "read_file", "args": {"file_key": file_name}},
    ]}


class ContextReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "a.py").write_text("def source_a():\n    return 'EVIDENCE_A'\n")
        (self.root / "b.py").write_text("def source_b():\n    return 'EVIDENCE_B'\n")
        self.agent = RecSelfEvolveAgent.__new__(RecSelfEvolveAgent)
        self.agent.config = AgentConfig(llm_enable_semantic_compression=False)
        self.agent.adapter = SimpleNamespace(
            base_args={"hidden_size": 64, "lr": 0.012345},
            build_llm_context=lambda: "PROJECT_GOAL_MARKER",
            TUNABLE_PARAMS={},
        )
        self.agent._code_query_tool = CodeQueryTool(
            str(self.root), {"a.py": "a.py", "b.py": "b.py"},
        )
        self.agent.iter_memory = SimpleNamespace(
            build_history_context_for_llm=lambda **_: "HISTORY_MARKER",
            build_rollback_aware_context=lambda: "ROLLBACK_MARKER",
        )
        self.agent.journal = SimpleNamespace(summarize=lambda **_: "JOURNAL_MARKER")
        self.agent._last_case_analysis = None
        self.agent._last_surprise_report = None
        self.agent.current_iteration = 1
        self.agent._get_strategy_instruction = lambda: "STRATEGY_MARKER"
        self.agent._get_temperature = lambda: 0.1
        self.agent._validate_structural_changes = lambda changes: changes
        self.agent._extract_structural_from_case_analysis = Mock(
            side_effect=AssertionError("Parser must not inject historical edits")
        )

    def responses(self, *responses):
        self.agent.llm = Mock()
        self.agent.llm.chat.side_effect = [json.dumps(r) for r in responses]

    def prompt(self, index):
        return self.agent.llm.chat.call_args_list[index].kwargs["messages"][1]["content"]

    def fix(self, rounds=3):
        return self.agent._fix_with_query_mode(
            QUERY_BASED_FIX_PHASE1_PROMPT,
            QUERY_BASED_FIX_PHASE2_PROMPT,
            QUERY_BASED_FIX_FINAL_PROMPT,
            {"_error_type": "ValueError", "_error_category": "CODE_ERROR",
             "_error_message": "ERROR_MARKER", "_traceback_details": "FULL_TRACE_MARKER",
             "code_index": self.agent._code_query_tool.build_code_index(),
             "rollback_warning": "ROLLBACK_MARKER", "current_hidden_size": 64},
            phase2_extra_kwargs={"_error_type": "ValueError", "_error_message": "ERROR_MARKER"},
            final_extra_kwargs={"_error_type": "ValueError", "_error_message": "ERROR_MARKER"},
            max_query_rounds=rounds,
        )

    def test_analysis_retains_prior_source_and_task_constraints(self):
        self.responses(query("a.py"), query("b.py"),
                       {"phase": "proposal", "param_changes": {"lr": 0.001}})
        result = self.agent._phase_query_based_analyze_and_propose({"NDCG@10": 0.2})
        third = self.prompt(2)
        for marker in ["EVIDENCE_A", "EVIDENCE_B", "PROJECT_GOAL_MARKER",
                       "HISTORY_MARKER", "ROLLBACK_MARKER", "STRATEGY_MARKER", "0.012345"]:
            self.assertIn(marker, third)
        self.assertEqual(third.count("return 'EVIDENCE_A'"), 1)
        self.assertEqual(result["param_changes"], {"lr": 0.001})

    def test_empty_query_is_feedback_not_unbound_local_error(self):
        self.responses({"phase": "query", "queries": []}, query("a.py"),
                       {"phase": "proposal", "param_changes": {"lr": 0.001}})
        self.agent._phase_query_based_analyze_and_propose({})
        self.assertIn("queries 必须是非空对象数组", self.prompt(1))
        self.assertIn("EVIDENCE_A", self.prompt(2))

    def test_repair_retains_full_trace_and_diagnostic_metadata(self):
        self.responses(query("a.py"), query("b.py"), {
            "phase": "proposal", "not_fixable": True,
            "diagnosis_tags": ["system_env"], "explanation": "Missing dependency",
        })
        result = self.fix()
        for marker in ["EVIDENCE_A", "EVIDENCE_B", "FULL_TRACE_MARKER", "ERROR_MARKER", "0.012345"]:
            self.assertIn(marker, self.prompt(2))
        self.assertTrue(result["not_fixable"])
        self.assertEqual(result["diagnosis_tags"], ["system_env"])

    def test_final_round_keeps_metadata_and_original_error(self):
        self.responses(query("a.py"), {"phase": "proposal", "not_fixable": True,
                                      "diagnosis_tags": ["needs_data"], "explanation": "Need data"})
        result = self.fix(rounds=1)
        self.assertIn("FULL_TRACE_MARKER", self.prompt(1))
        self.assertIn("EVIDENCE_A", self.prompt(1))
        self.assertEqual(result["diagnosis_tags"], ["needs_data"])
        self.assertTrue(result["not_fixable"])

    def test_exhausted_queries_returns_explicit_no_fix(self):
        self.responses({"phase": "query", "queries": []}, {"phase": "query", "queries": []})
        result = self.fix(rounds=1)
        self.assertTrue(result["not_fixable"])
        self.assertEqual(result["structural_changes"], [])

    def test_parser_does_not_inject_case_edits_and_preserves_tags(self):
        self.agent._last_case_analysis = {"structural_changes": [{"target_file": "old.py"}]}
        result = self.agent._parse_proposal_response(json.dumps({
            "param_changes": {"lr": 0.002}, "diagnosis_tags": ["param_issue"],
            "not_fixable": False,
        }))
        self.assertEqual(result["structural_changes"], [])
        self.assertEqual(result["diagnosis_tags"], ["param_issue"])
        self.agent._extract_structural_from_case_analysis.assert_not_called()

    def test_parser_rejects_string_not_fixable(self):
        self.assertIsNone(self.agent._parse_proposal_response('{"not_fixable": "false"}'))

    def test_diagnosis_preserves_explicit_tags_and_configuration(self):
        self.responses({"phase": "proposal", "not_fixable": True,
                        "diagnosis_tags": ["dependency_missing"], "explanation": "Cannot fix locally"})
        result = self.agent._diagnose_with_query_mode(
            {"error": "ModuleNotFoundError", "traceback_details": {}},
            "TRACE_FROM_CALLER", "HEALTH_FROM_CALLER", "CONFIG_FROM_CALLER",
        )
        self.assertIn("CONFIG_FROM_CALLER", self.prompt(0))
        self.assertIn("dependency_missing", result["diagnosis_tags"])
        self.assertIn("system_env", result["diagnosis_tags"])
        self.assertTrue(result["not_fixable"])
        self.assertEqual(self.agent.llm.chat.call_count, 1)

    def test_oversized_fixed_request_is_not_sent_for_transport_truncation(self):
        self.responses()
        self.agent.adapter.base_args["constraint"] = "MUST_PRESERVE" * 10000
        result = self.fix()
        self.assertTrue(result["not_fixable"])
        self.agent.llm.chat.assert_not_called()

    def test_query_evidence_is_deduplicated_and_bounded_without_slicing(self):
        config = AgentConfig(code_query_context_chars=450, code_query_max_chars_per_result=300)
        context = QueryContext(config)
        tool = Mock()
        a = {"action": "read_file", "args": {"file_key": "a.py"}}
        b = {"action": "read_file", "args": {"file_key": "b.py"}}
        tool.execute_query.side_effect = ["A" * 200, "A" * 200, "B" * 200, "LARGE" * 100]
        context.execute(tool, [a])
        context.execute(tool, [a])
        self.assertEqual(len(context.evidence), 1)
        context.execute(tool, [b])
        self.assertNotIn("A" * 200, context.render())
        self.assertIn("B" * 200, context.render())
        self.assertIn("必须重新查询", context.render())
        self.assertLessEqual(context._evidence_chars(), config.code_query_context_chars)
        context.execute(tool, [a])
        self.assertNotIn("LARGE", context.render())
        self.assertIn("未展示任何源码", context.render())


class CompressionReliabilityTests(unittest.TestCase):
    def test_partial_failure_preserves_all_raw_evidence_and_is_not_cached(self):
        with tempfile.TemporaryDirectory() as temp:
            llm = Mock()
            llm.chat.side_effect = ["successful summary", None]
            compressor = LLMContextCompressor(llm, cache_path=str(Path(temp) / "cache.json"))
            source = "A" * 100 + "CRITICAL_SECOND_BLOCK" + "B" * 79
            self.assertEqual(compressor.compress_text(source, chunk_chars=100, target_chars=40), source)
            self.assertEqual(compressor._cache, {})

    def test_merge_failure_or_oversize_never_clips_evidence(self):
        source = "FIRST" * 20 + "SECOND" * 20
        for final in [None, "X" * 100, RuntimeError("transport failed")]:
            with self.subTest(final=type(final).__name__):
                compressor = LLMContextCompressor(Mock(), enable_cache=False)
                compressor._compress_chunk = Mock(return_value="chunk summary")
                compressor._summarize_merged = Mock(
                    side_effect=final if isinstance(final, Exception) else None,
                    return_value=final,
                )
                self.assertEqual(compressor.compress_text(source, chunk_chars=100, target_chars=40), source)


class ConfigurationReliabilityTests(unittest.TestCase):
    def test_all_entrypoint_config_accesses_are_declared(self):
        root = Path(__file__).resolve().parents[1]
        required = set()
        for filename in ["agent/core.py", "run_evolve.py", "run_evolve_v2.py"]:
            for node in ast.walk(ast.parse((root / filename).read_text())):
                if not isinstance(node, ast.Attribute):
                    continue
                owner = node.value
                if ((isinstance(owner, ast.Name) and owner.id == "config")
                        or (isinstance(owner, ast.Attribute) and owner.attr == "config")):
                    required.add(node.attr)
        self.assertEqual(required - set(AgentConfig.__dataclass_fields__), set())
        self.assertTrue(AgentConfig().enable_code_query)


if __name__ == "__main__":
    unittest.main()
