"""Offline boundary and execution tests for autonomous inspection tools."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.runtime_tools import RuntimeInspectionTools


class RuntimeToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="runtime tools ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "project"
        self.root.mkdir()
        self.data_root = Path(self.temp.name) / "external data"
        self.data_root.mkdir()
        self.log_root = Path(self.temp.name) / "external logs"
        self.log_root.mkdir()
        self.tools = RuntimeInspectionTools(
            str(self.root), data_roots=[str(self.data_root)], log_roots=[str(self.log_root)],
            command_timeout=2,
        )
        self.artifacts = set()
        self.addCleanup(self.clean_artifacts)

    def clean_artifacts(self):
        for directory in self.artifacts:
            shutil.rmtree(directory, ignore_errors=True)

    def write(self, name, content):
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return target

    def execute(self, action, **arguments):
        result = self.tools.execute(action, arguments)
        log_path = result.get("data", {}).get("log_path")
        if log_path:
            self.artifacts.add(Path(log_path).parent)
        return result

    def assert_ok(self, result):
        self.assertEqual(result["status"], "OK", result)
        self.assertIn("data", result)
        self.assertIn("evidence_refs", result)
        self.assertIn("retryable", result)

    def test_describe_declares_only_supported_inspection_actions(self):
        schemas = {entry["name"]: entry for entry in self.tools.describe()}
        self.assertEqual(set(schemas), {
            "list_files", "find_files", "read_file", "read_json", "read_log", "search_code", "get_outline",
            "inspect_environment", "inspect_data", "run_diagnostic",
        })
        self.assertTrue(schemas["run_diagnostic"]["mutating"])
        self.assertTrue(all(not item["mutating"] for name, item in schemas.items() if name != "run_diagnostic"))
        self.assertIn("NOT an OS sandbox", schemas["run_diagnostic"]["description"])
        self.assertFalse(schemas["read_file"]["parameters"]["additionalProperties"])

    def test_unknown_actions_and_invalid_arguments_are_structured_errors(self):
        for name, arguments in (("apply_patch", {}), ("read_file", ["bad"]), ("read_file", {})):
            result = self.tools.execute(name, arguments)
            self.assertEqual(result["status"], "ERROR")
            self.assertTrue(result["retryable"])

    def test_listing_has_real_pagination(self):
        for name in ("b.py", "c.py", "a.py"):
            self.write(name, "x = 1\n")
        first = self.execute("list_files", limit=2)
        second = self.execute("list_files", limit=2, cursor=first["data"]["next_cursor"])
        self.assert_ok(first)
        self.assertEqual([entry["name"] for entry in first["data"]["entries"]], ["a.py", "b.py"])
        self.assertEqual([entry["name"] for entry in second["data"]["entries"]], ["c.py"])
        self.assertIsNone(second["data"]["next_cursor"])

    def test_default_scan_excludes_noise_but_explicit_log_path_is_allowed(self):
        self.write("logs/run.log", "diagnostic\n")
        self.write(".venv/library.py", "secret = 1\n")
        self.write(".git/config", "private\n")
        self.write("src/model.py", "model = 1\n")
        found = self.execute("find_files", pattern="*")
        self.assertEqual([entry["name"] for entry in found["data"]["entries"]], ["model.py"])
        explicit = self.execute("list_files", path="logs")
        self.assertEqual(explicit["data"]["entries"][0]["name"], "run.log")

    def test_find_discovers_data_filenames_and_external_roots(self):
        self.write("data/Beauty_train.txt", "1 2 3 0\n")
        self.write("data/nested/Beauty_val.txt", "1 2 4 0\n")
        (self.data_root / "Yelp_train.txt").write_text("1 2 3 0\n")
        first = self.execute("find_files", pattern="**/*.txt", limit=1)
        second = self.execute("find_files", pattern="**/*.txt", limit=1,
                              cursor=first["data"]["next_cursor"])
        self.assertEqual(len(first["data"]["entries"]) + len(second["data"]["entries"]), 2)
        external = self.execute("find_files", pattern="*.txt", root=str(self.data_root))
        self.assertEqual(external["data"]["entries"][0]["name"], "Yelp_train.txt")

    def test_scan_depth_and_entry_budget_are_enforced(self):
        self.write("a/b/c/deep.txt", "needle\n")
        self.tools.MAX_SCAN_DEPTH = 1
        deep = self.execute("find_files", pattern="*.txt")
        self.assertEqual(deep["data"]["entries"], [])
        self.assertTrue(deep["data"]["scan_truncated"])
        for index in range(10):
            self.write(f"{index}.txt", "x\n")
        self.tools.MAX_SCAN_ENTRIES = 3
        bounded = self.execute("find_files", pattern="*.txt")
        self.assertTrue(bounded["data"]["scan_truncated"])
        self.assertLessEqual(len(bounded["data"]["entries"]), 3)

    def test_paths_outside_allowlist_are_blocked(self):
        outside = Path(self.temp.name) / "outside.txt"
        outside.write_text("private")
        for action, arguments in (
            ("read_file", {"path": str(outside)}),
            ("find_files", {"pattern": "*", "root": str(outside.parent)}),
            ("list_files", {"path": ".."}),
            ("search_code", {"pattern": "private", "path": str(outside)}),
        ):
            with self.subTest(action=action):
                result = self.tools.execute(action, arguments)
                self.assertEqual(result["status"], "BLOCKED")
                self.assertFalse(result["retryable"])
                self.assertNotIn("private", json.dumps(result))

    def test_symlink_cannot_escape_read_or_recursive_search(self):
        outside = Path(self.temp.name) / "outside.txt"
        outside.write_text("externalneedle")
        (self.root / "linked.txt").symlink_to(outside)
        read = self.execute("read_file", path="linked.txt")
        self.assertEqual(read["status"], "BLOCKED")
        search = self.execute("search_code", pattern="externalneedle")
        self.assertEqual(search["data"]["matches"], [])
        found = self.execute("find_files", pattern="linked.txt")
        self.assertEqual(found["data"]["entries"], [])

    def test_protected_heldout_files_are_discoverable_but_not_readable(self):
        protected = self.write("data/Beauty_test.txt", "heldout_secret")
        self.write("data/Beauty_val.txt", "visible_validation")
        self.tools = RuntimeInspectionTools(self.root, blocked_read_paths=[protected])
        self.assertEqual(self.execute("read_file", path=str(protected))["status"], "BLOCKED")
        self.assertEqual(self.execute("search_code", pattern="heldout_secret")["data"]["matches"], [])
        names = [entry["name"] for entry in self.execute("find_files", pattern="*_test.txt")["data"]["entries"]]
        self.assertEqual(names, ["Beauty_test.txt"])

    def test_protected_glob_blocks_indirect_search_and_explicit_reads(self):
        heldout = self.write("data/Beauty_test.txt", "heldoutneedle")
        self.write("data/Beauty_val.txt", "validationneedle")
        self.tools = RuntimeInspectionTools(self.root, blocked_read_globs=("*_test.txt",))
        self.assertEqual(self.execute("read_file", path=str(heldout))["status"], "BLOCKED")
        for literal in (True, False):
            result = self.execute("search_code", path=".", pattern="heldoutneedle", literal=literal)
            self.assert_ok(result)
            self.assertEqual(result["data"]["matches"], [])
        discovered = self.execute("find_files", pattern="*_test.txt")
        self.assertEqual(discovered["data"]["entries"][0]["name"], "Beauty_test.txt")

    def test_protected_glob_is_preserved_through_symlink_aliases(self):
        actual = self.write("data/blob.txt", "heldoutneedle")
        alias = self.root / "data" / "Beauty_test.txt"
        alias.symlink_to(actual)
        self.tools = RuntimeInspectionTools(self.root, blocked_read_globs=("*_test.txt",))
        self.assertEqual(self.execute("read_file", path=str(alias))["status"], "BLOCKED")
        for literal in (True, False):
            result = self.execute("search_code", pattern="heldoutneedle", literal=literal)
            self.assertEqual(result["data"]["matches"], [])
        found = self.execute("find_files", pattern="*_test.txt")
        self.assertEqual(found["data"]["entries"][0]["name"], "Beauty_test.txt")
        self.assertFalse(found["data"]["entries"][0]["readable"])

    def test_read_preserves_complete_lines_hash_scope_and_continuation(self):
        target = self.write("model.py", "first\nsecond\nthird\nfourth\n")
        result = self.execute("read_file", path="model.py", start_line=2, end_line=3)
        self.assert_ok(result)
        data = result["data"]
        self.assertEqual(data["content"], "second\nthird\n")
        self.assertEqual(data["start_line"], 2)
        self.assertEqual(data["end_line"], 3)
        self.assertEqual(data["next_line"], 4)
        self.assertTrue(data["truncated"])
        self.assertEqual(data["sha256"], hashlib.sha256(b"second\nthird\n").hexdigest())
        self.assertEqual(data["file_sha256"], hashlib.sha256(target.read_bytes()).hexdigest())
        self.assertEqual(data["hash_scope"], "returned_range")

    def test_data_reads_are_small_and_do_not_hash_entire_dataset(self):
        target = self.data_root / "records.txt"
        target.write_text("1 2 3 1700000000\n" * 10000)
        result = self.execute("read_file", path=str(target), limit=10000)
        self.assert_ok(result)
        self.assertLessEqual(result["data"]["end_line"], 50)
        self.assertNotIn("file_sha256", result["data"])
        self.assertTrue(result["data"]["scan_truncated"])
        far = self.execute("read_file", path=str(target), start_line=9000)
        self.assertEqual(far["status"], "ERROR")
        self.assertEqual(far["data"]["code"], "range_scan_limit")

    def test_output_budget_does_not_slice_source_lines_or_invalid_json(self):
        self.write("model.py", "".join(f"value_{i} = 123456789\n" for i in range(200)))
        self.tools.max_output_chars = 1200
        result = self.execute("read_file", path="model.py", limit=100)
        self.assert_ok(result)
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 1200)
        self.assertTrue(result["data"]["truncated"])
        self.assertTrue(result["data"]["content"].endswith("\n"))
        self.assertEqual(len(result["data"]["content"].splitlines()), result["data"]["end_line"])

    def test_binary_missing_and_invalid_ranges_are_errors(self):
        (self.root / "blob.txt").write_bytes(b"a\x00b")
        for kwargs in ({"path": "blob.txt"}, {"path": "missing.py"},
                       {"path": "blob.txt", "start_line": 0},
                       {"path": "blob.txt", "start_line": 5, "end_line": 1}):
            self.assertEqual(self.tools.execute("read_file", kwargs)["status"], "ERROR")

    def test_search_includes_non_python_text_and_real_line_numbers(self):
        self.write("settings.yaml", "first: 1\nlearning_rate: 0.1\n")
        self.write("data/rows.txt", "learning_rate observation\n")
        result = self.execute("search_code", pattern="learning_rate")
        self.assert_ok(result)
        matches = result["data"]["matches"]
        self.assertEqual({Path(item["path"]).suffix for item in matches}, {".yaml", ".txt"})
        self.assertEqual(next(item["line"] for item in matches if item["path"].endswith(".yaml")), 2)

    def test_regex_search_and_invalid_regex_are_bounded(self):
        self.write("model.py", "def forward(x):\n    return x\n")
        match = self.execute("search_code", pattern=r"def\s+\w+", literal=False)
        self.assert_ok(match)
        self.assertEqual(match["data"]["matches"][0]["line"], 1)
        invalid = self.execute("search_code", pattern="[", literal=False)
        self.assertEqual(invalid["status"], "ERROR")
        self.assertEqual(invalid["data"]["code"], "invalid_pattern")

    def test_pathological_regex_cannot_block_controller(self):
        self.write("model.py", "a" * 30000 + "!\n")
        self.tools.command_timeout = 0.2
        result = self.execute("search_code", pattern=r"(a+)+$", literal=False)
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["data"]["code"], "regex_timeout")

    def test_outline_reports_nested_symbols(self):
        self.write("model.py", "class Model:\n    def forward(self):\n        return 1\n")
        result = self.execute("get_outline", path="model.py")
        self.assert_ok(result)
        self.assertEqual([symbol["name"] for symbol in result["data"]["symbols"]], ["Model", "Model.forward"])
        self.assertEqual(result["data"]["symbols"][1]["start_line"], 2)

    def test_environment_does_not_expose_keys_or_proxy_credentials(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret_api_value", "PASSWORD": "secret_password",
                                     "HTTPS_PROXY": "http://user:secret_proxy@example.invalid",
                                     "CUDA_VISIBLE_DEVICES": "4"}):
            result = self.execute("inspect_environment", modules=["json", "missing_runtime_test_package"])
        self.assert_ok(result)
        encoded = json.dumps(result)
        self.assertNotIn("secret_", encoded)
        self.assertTrue(result["data"]["modules"]["json"]["available"])
        self.assertFalse(result["data"]["modules"]["missing_runtime_test_package"]["available"])
        self.assertEqual(result["data"]["device_environment"]["CUDA_VISIBLE_DEVICES"], "4")
        self.assertTrue(result["data"]["proxy_configured"])

    def test_environment_spec_check_never_executes_project_module(self):
        self.write("never_import_me.py", "raise RuntimeError('module code executed')\n")
        with patch.object(sys, "path", [str(self.root), *sys.path]):
            importlib.invalidate_caches()
            result = self.execute("inspect_environment", modules=["never_import_me"])
        self.assert_ok(result)
        self.assertTrue(result["data"]["modules"]["never_import_me"]["available"])
        self.assertNotIn("never_import_me", sys.modules)

    def test_inspect_data_missing_is_evidence_not_final_human_block(self):
        result = self.execute("inspect_data", data_dir=str(self.data_root), data_name="Beauty")
        self.assert_ok(result)
        self.assertFalse(result["data"]["ok"])
        self.assertEqual(set(result["data"]["expected_paths"]), {"train", "validation"})
        self.assertFalse(any(self.data_root.iterdir()))

    def test_inspect_data_callback_receives_resolved_invocation(self):
        callback = Mock(return_value={"ok": True, "applicable": True})
        self.tools.data_inspector = callback
        result = self.execute("inspect_data", data_dir="data", data_name="Beauty", eval_split="val")
        self.assert_ok(result)
        invocation = callback.call_args.args[0]
        self.assertEqual(invocation["effective_config"]["data_dir"], str((self.root / "data").resolve()))
        self.assertEqual(invocation["effective_config"]["eval_split"], "validation")

    def test_inspect_data_can_stat_protected_test_file_only_when_requested(self):
        target = self.data_root / "Beauty_test.txt"
        target.write_text("heldout")
        self.tools.blocked_read_paths = (target.resolve(),)
        result = self.execute("inspect_data", data_dir=str(self.data_root), data_name="Beauty", eval_split="test")
        self.assert_ok(result)
        self.assertIn("test", result["data"]["expected_paths"])
        self.assertEqual(result["data"]["inputs"][-1]["size_bytes"], len("heldout"))

    def test_compile_is_real_and_does_not_write_original_project(self):
        self.write("model.py", "value = 1\n")
        before = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        result = self.execute("run_diagnostic", kind="compile", path="model.py")
        self.assert_ok(result)
        self.assertEqual(result["data"]["returncode"], 0)
        self.assertIn("Compile passed", result["data"]["stdout"])
        self.assertFalse(result["data"]["is_os_sandbox"])
        self.assertTrue(Path(result["data"]["log_path"]).is_file())
        after = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(Path(result["data"]["log_path"]).parent.joinpath("workspace").exists())

    def test_compile_and_import_failures_report_actual_exit_and_log(self):
        self.write("invalid.py", "def broken(:\n")
        for kind in ("compile", "import"):
            with self.subTest(kind=kind):
                result = self.execute("run_diagnostic", kind=kind, path="invalid.py")
                self.assertEqual(result["status"], "ERROR", result)
                self.assertNotEqual(result["data"]["returncode"], 0)
                self.assertIn("SyntaxError", Path(result["data"]["log_path"]).read_text())

    def test_import_copies_local_dependencies_and_supports_relative_packages(self):
        self.write("pkg/__init__.py", "")
        self.write("pkg/helper.py", "VALUE = 42\n")
        self.write("pkg/model.py", "from .helper import VALUE\nassert VALUE == 42\n")
        result = self.execute("run_diagnostic", kind="import", path="pkg/model.py")
        self.assert_ok(result)
        self.assertIn("Import passed", result["data"]["stdout"])

    def test_import_reports_missing_dependency_without_installing_packages(self):
        self.write("model.py", "import nonexistent_runtime_dependency_123\n")
        result = self.execute("run_diagnostic", kind="import", path="model.py")
        self.assertEqual(result["status"], "ERROR", result)
        self.assertIn("ModuleNotFoundError", result["data"]["stdout"])

    def test_import_blocks_obvious_top_level_training_calls(self):
        self.write("train.py", "def main():\n    raise RuntimeError('must not run')\nmain()\n")
        with patch("agent.runtime_tools.subprocess.Popen", side_effect=AssertionError("must not execute")):
            result = self.execute("run_diagnostic", kind="import", path="train.py")
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["data"]["code"], "unsafe_import_entrypoint")

    def test_test_script_runs_in_copy_with_no_gpu_or_api_keys_and_without_data(self):
        self.write("data/large.txt", "large_dataset\n" * 10000)
        self.write("test_local.py",
                   "import os\nfrom pathlib import Path\n"
                   "assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
                   "assert 'OPENAI_API_KEY' not in os.environ\n"
                   "assert not Path('data/large.txt').exists()\n"
                   "Path('diagnostic_artifact.txt').write_text('only in copy')\n"
                   "print('test reached completion')\n")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret_value", "CUDA_VISIBLE_DEVICES": "4"}):
            result = self.execute("run_diagnostic", kind="test", path="test_local.py")
        self.assert_ok(result)
        self.assertIn("test reached completion", result["data"]["stdout"])
        self.assertFalse((self.root / "diagnostic_artifact.txt").exists())
        self.assertLess(result["data"]["copied_source_bytes"], 10000)

    def test_diagnostic_cannot_run_arbitrary_command_or_external_script(self):
        self.write("train.py", "pass\n")
        self.write("test_local.py", "pass\n")
        external = self.data_root / "test_external.py"
        external.write_text("pass\n")
        for arguments in (
            {"kind": "shell", "path": "test_local.py"},
            {"kind": "test", "path": "train.py"},
            {"kind": "test", "path": str(external)},
            {"kind": "test", "path": "test_local.py", "argv": ["-c", "print('no')"]},
            {"kind": "test", "path": "test_local.py", "argv": ["-k", "/outside/original/data"]},
            {"kind": "compile", "path": "test_local.py", "argv": ["x"]},
        ):
            with self.subTest(arguments=arguments):
                result = self.tools.execute("run_diagnostic", arguments)
                self.assertEqual(result["status"], "BLOCKED")

    def test_test_timeout_has_real_returncode_and_partial_log(self):
        self.write("test_hang.py", "import time\nprint('starting', flush=True)\ntime.sleep(30)\n")
        self.tools.command_timeout = 0.5
        result = self.execute("run_diagnostic", kind="test", path="test_hang.py")
        self.assertEqual(result["status"], "ERROR", result)
        self.assertTrue(result["data"]["timed_out"])
        self.assertNotEqual(result["data"]["returncode"], 0)
        self.assertTrue(Path(result["data"]["log_path"]).is_file())

    def test_stdout_is_bounded_but_log_remains_available_for_followup(self):
        self.write("test_output.py", "print('x' * 20000)\n")
        self.tools.max_output_chars = 1400
        result = self.execute("run_diagnostic", kind="test", path="test_output.py")
        self.assert_ok(result)
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 1400)
        self.assertTrue(result["data"]["stdout_truncated"])
        self.assertEqual(len(Path(result["data"]["log_path"]).read_text()), 20001)
        followup = self.execute("list_files", path=str(Path(result["data"]["log_path"]).parent))
        self.assert_ok(followup)
        self.assertIn("output.log", [entry["name"] for entry in followup["data"]["entries"]])

    def test_test_script_failure_is_not_reported_as_success(self):
        self.write("test_failure.py", "raise AssertionError('real failure')\n")
        result = self.execute("run_diagnostic", kind="test", path="test_failure.py")
        self.assertEqual(result["status"], "ERROR", result)
        self.assertIn("real failure", result["data"]["stdout"])
        self.assertTrue(result["retryable"])

    def test_minimal_output_budget_keeps_diagnostic_exit_and_log_contract(self):
        self.write("model.py", "value = 1\n")
        self.tools.max_output_chars = 512
        result = self.execute("run_diagnostic", kind="compile", path="model.py")
        self.assert_ok(result)
        self.assertEqual(result["data"]["returncode"], 0)
        self.assertFalse(result["data"]["timed_out"])
        self.assertTrue(Path(result["data"]["log_path"]).is_file())
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 512)

    def test_diagnostic_artifacts_remain_readable_after_tool_recreation(self):
        self.write("model.py", "value = 1\n")
        diagnostic_root = self.log_root / "session" / "diagnostics"
        self.tools = RuntimeInspectionTools(self.root, artifact_dir=diagnostic_root)
        result = self.execute("run_diagnostic", kind="compile", path="model.py")
        self.assert_ok(result)
        log = Path(result["data"]["log_path"])
        self.assertTrue(log.is_relative_to(diagnostic_root.resolve()))
        resumed = RuntimeInspectionTools(self.root, artifact_dir=diagnostic_root)
        observation = resumed.execute("read_file", {"path": str(log)})
        self.assert_ok(observation)
        self.assertIn("Compile passed", observation["data"]["content"])

    def test_read_json_pages_full_compact_observation_without_losing_characters(self):
        from agent.runtime_session import RuntimeSession
        session = RuntimeSession(self.log_root)
        text = '精确日志 "quoted" ' * 2000
        record = session.observe({"status": "ERROR", "data": {"content": text}})
        self.tools.max_output_chars = 1800
        original = self.execute("read_file", path=record["artifact_path"])
        self.assertEqual(original["data"]["code"], "line_too_long")
        first = self.execute("read_json", path=record["artifact_path"])
        self.assert_ok(first)
        self.assertIn("/data", [entry["pointer"] for entry in first["data"]["entries"]])
        chunks, offset = [], 0
        while True:
            result = self.execute("read_json", path=record["artifact_path"], pointer="/data/content", offset=offset)
            self.assert_ok(result)
            self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 1800)
            data = result["data"]
            self.assertFalse(data["patch_evidence"])
            self.assertEqual(data["offset"], offset)
            self.assertEqual(data["sha256"], hashlib.sha256(data["content"].encode()).hexdigest())
            chunks.append(data["content"])
            if data["next_offset"] is None:
                break
            self.assertTrue(data["partial_line"])
            self.assertGreater(data["next_offset"], offset)
            offset = data["next_offset"]
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), text)

    def test_read_json_strings_use_whole_line_pages_when_possible(self):
        target = self.write("observation.json", json.dumps({"data": {"content": "a\nb\nc\nd\n"}}))
        result = self.execute("read_json", path=str(target), pointer="/data/content", start_line=2, limit=2)
        self.assert_ok(result)
        self.assertEqual(result["data"]["content"], "b\nc\n")
        self.assertEqual(result["data"]["offset"], 2)
        self.assertEqual(result["data"]["next_offset"], 6)
        self.assertFalse(result["data"]["partial_line"])
        continued = self.execute("read_json", path=str(target), pointer="/data/content", offset=6)
        self.assertEqual(continued["data"]["content"], "d\n")
        self.assertIsNone(continued["data"]["next_offset"])

    def test_read_json_rfc6901_pointer_escapes_and_errors(self):
        target = self.write("observation.json", json.dumps({"a/b": {"~key": ["exact", 4]}}))
        text = self.execute("read_json", path=str(target), pointer="/a~1b/~0key/0")
        self.assert_ok(text)
        self.assertEqual(text["data"]["content"], "exact")
        scalar = self.execute("read_json", path=str(target), pointer="/a~1b/~0key/1")
        self.assertEqual(scalar["data"]["value"], 4)
        for pointer in ("invalid", "/a~2b", "/a~1b/~0key/8", "/missing"):
            self.assertEqual(self.execute("read_json", path=str(target), pointer=pointer)["status"], "ERROR")

    def test_read_json_object_and_array_indexes_are_paginated(self):
        target = self.write("observation.json", json.dumps({"array": ["x" * 10000, {"nested": 1}, 3, 4]}))
        page = self.execute("read_json", path=str(target), pointer="/array", limit=2)
        self.assert_ok(page)
        self.assertEqual(page["data"]["next_offset"], 2)
        self.assertNotIn("value", page["data"]["entries"][0])
        self.assertEqual(page["data"]["entries"][0]["length"], 10000)
        rest = self.execute("read_json", path=str(target), pointer="/array", offset=2, limit=2)
        self.assertEqual([entry["value"] for entry in rest["data"]["entries"]], [3, 4])
        self.assertIsNone(rest["data"]["next_offset"])

    def test_read_json_honors_protected_paths_and_dataset_read_budget(self):
        protected = self.data_root / "Beauty_test.txt"
        protected.write_text(json.dumps({"heldout": "secret"}))
        self.tools.blocked_read_globs = ("*_test.txt",)
        self.assertEqual(self.execute("read_json", path=str(protected))["status"], "BLOCKED")
        large = self.data_root / "metadata.json"
        large.write_text(json.dumps({"records": "x" * (self.tools.MAX_DATA_BYTES + 1)}))
        result = self.execute("read_json", path=str(large), pointer="/records")
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["data"]["code"], "json_size_limit")

    def test_read_log_defaults_to_traceback_tail_beyond_prefix_budget(self):
        target = self.log_root / "training.log"
        content = ("epoch completed: loss=0.2\n" * 10000
                   + 'Traceback (most recent call last):\n  File "models.py", line 42\n'
                   + 'RuntimeError: final_tensor_failure\n')
        target.write_text(content)
        result = self.execute("read_log", path=str(target))
        self.assert_ok(result)
        data = result["data"]
        self.assertIn('RuntimeError: final_tensor_failure', data["content"])
        self.assertGreater(data["start_byte"], self.tools.MAX_DATA_BYTES)
        self.assertEqual(data["end_byte"], target.stat().st_size)
        self.assertEqual(data["next_offset"], data["start_byte"])
        self.assertEqual(data["direction"], "backward")
        self.assertFalse(data["patch_evidence"])
        chunk = target.read_bytes()[data["start_byte"]:data["end_byte"]]
        self.assertEqual(data["sha256"], hashlib.sha256(chunk).hexdigest())

    def test_read_log_backward_pages_have_no_gaps_under_output_budget(self):
        target = self.log_root / "training.log"
        content = ''.join(f'epoch {index:03d}: complete\n' for index in range(200))
        target.write_text(content)
        self.tools.max_output_chars = 1500
        offset, chunks, previous_start = None, [], target.stat().st_size
        while True:
            arguments = {"path": str(target), "limit": 4096}
            if offset is not None:
                arguments["offset"] = offset
            result = self.tools.execute("read_log", arguments)
            self.assert_ok(result)
            self.assertLessEqual(len(json.dumps(result, ensure_ascii=False)), 1500)
            data = result["data"]
            self.assertEqual(data["end_byte"], previous_start)
            self.assertGreater(data["end_byte"], data["start_byte"])
            chunks.append(data["content"])
            previous_start = data["start_byte"]
            offset = data["next_offset"]
            if offset is None:
                break
        self.assertGreater(len(chunks), 1)
        self.assertEqual(''.join(reversed(chunks)), content)

    def test_read_log_forward_offset_reports_partial_line_and_next_cursor(self):
        target = self.log_root / "events.jsonl"
        raw = b'{"event":"first"}\n{"event":"second"}\n'
        target.write_bytes(raw)
        result = self.execute("read_log", path=str(target), direction="forward", offset=3, limit=9)
        self.assert_ok(result)
        data = result["data"]
        self.assertEqual(data["content"], raw[3:12].decode())
        self.assertEqual((data["start_byte"], data["end_byte"]), (3, 12))
        self.assertEqual(data["next_offset"], 12)
        self.assertTrue(data["partial_line"])
        self.assertTrue(data["start_partial_line"])
        self.assertTrue(data["end_partial_line"])

    def test_read_log_honors_protected_absolute_paths_and_file_types(self):
        protected = self.data_root / "Beauty_test.txt"
        protected.write_text("heldout")
        self.tools.blocked_read_globs = ("*_test.txt",)
        self.assertEqual(self.execute("read_log", path=str(protected))["status"], "BLOCKED")
        private_log = self.log_root / "heldout.log"
        private_log.write_text("heldout")
        self.tools.blocked_read_paths = (private_log.resolve(),)
        self.assertEqual(self.execute("read_log", path=str(private_log))["status"], "BLOCKED")
        outside = Path(self.temp.name) / "outside.log"
        outside.write_text("outside")
        self.assertEqual(self.execute("read_log", path=str(outside))["status"], "BLOCKED")
        self.write("model.py", "value = 1\n")
        self.assertEqual(self.execute("read_log", path="model.py")["data"]["code"], "unsupported_log")

    def test_read_log_empty_file_invalid_cursors_and_utf8_boundary_are_explicit(self):
        target = self.log_root / "output.log"
        target.write_bytes(b"")
        empty = self.execute("read_log", path=str(target))
        self.assert_ok(empty)
        self.assertEqual(empty["data"]["content"], "")
        self.assertIsNone(empty["data"]["next_offset"])
        self.assertEqual((empty["data"]["start_byte"], empty["data"]["end_byte"]), (0, 0))
        target.write_text("训练日志" * 100)
        raw = target.read_bytes()
        tail = self.execute("read_log", path=str(target), limit=31)
        self.assert_ok(tail)
        self.assertEqual(tail["data"]["content"], raw[-31:].decode("utf-8", errors="replace"))
        self.assertEqual(tail["data"]["decode_errors"], "replace")
        self.assertTrue(tail["data"]["partial_line"])
        for arguments in ({"offset": -1}, {"offset": len(raw) + 1}, {"limit": 0}, {"direction": "shell"}):
            self.assertEqual(self.execute("read_log", path=str(target), **arguments)["status"], "ERROR")


if __name__ == "__main__":
    unittest.main()
