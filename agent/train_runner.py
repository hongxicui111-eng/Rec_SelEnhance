"""Run isolated training processes and preserve evidence for the repair loop."""
import ast
import codecs
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Optional
import uuid

from .project_adapter import SeqRecAdapter

logger = logging.getLogger("rec_self_evolve.train_runner")


class FaultTolerantTrainRunner:
    """Execution succeeds only after a clean exit and usable evaluation metrics."""

    def __init__(self, adapter: SeqRecAdapter, timeout: int = 7200,
                 oom_reduce_factor: float = 0.5, nan_reduce_factor: float = 0.5,
                 log_dir: Optional[str] = None):
        self.adapter = adapter
        self.project_root = adapter.project_root
        self.timeout = timeout
        self.oom_reduce_factor = oom_reduce_factor
        self.nan_reduce_factor = nan_reduce_factor
        self.log_dir = Path(log_dir or os.path.join(self.project_root, ".agent_runs"))

    def run(self, param_overrides: Optional[dict] = None,
            eval_only: bool = False) -> dict:
        """Return run identity, complete logs and effective configuration on every outcome."""
        overrides = dict(param_overrides or {})
        run_id = uuid.uuid4().hex
        run_dir = self.log_dir.resolve() / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        log_path = run_dir / "output.log"
        log_path.touch()
        effective_config = dict(getattr(self.adapter, "base_args", {}))
        effective_config.update(overrides)
        result = {
            "status": "FAILED", "metrics": {}, "log": "", "raw_output": "",
            "error": "", "error_category": None, "fixable": False,
            "traceback_details": {}, "applied_overrides": overrides,
            "effective_config": effective_config, "run_id": run_id,
            "log_path": str(log_path), "returncode": None,
            "action": "skip_iteration", "result_source": None,
            "eval_only": eval_only, "blocking": False,
        }
        started = time.monotonic()
        try:
            invocation = self.adapter.build_train_invocation(overrides, eval_only)
            result["effective_config"] = dict(invocation["effective_config"])
            result["command"] = invocation["argv"]
            result["cwd"] = invocation["cwd"]
            check = self.adapter.validate_train_command(invocation)
            if not check.get("ok", False):
                result.update(
                    error="Train command validation failed: " + " | ".join(check.get("issues", [])),
                    error_category="CONFIG_ERROR", fixable=True, action="fix_and_retry",
                    diagnostics=check,
                )
                return result

            data_checker = getattr(self.adapter, "check_data_inputs", None)
            data_check = data_checker(invocation) if callable(data_checker) else None
            if data_check is not None:
                result["data_preflight"] = data_check
            if data_check is not None and not data_check.get("ok", False):
                error = "Required input data is unavailable: " + "; ".join(
                    f"{issue['path']} ({issue['issue']})" for issue in data_check.get("issues", []))
                required_action = data_check.get("required_action", "请通过 --data-dir 指定已有数据目录")
                evidence = error + "\n" + required_action + "\n" + json.dumps(
                    data_check, ensure_ascii=False, indent=2) + "\n"
                log_path.write_text(evidence, encoding="utf-8")
                result.update(
                    status="BLOCKED", error=error, error_category="DATA_ERROR",
                    fixable=False, action="provide_data", stop_reason="missing_input_data",
                    blocking=True, required_action=required_action, diagnostics=data_check,
                    log=evidence,
                )
                return result

            env = self._build_env()
            env.update(invocation.get("env", {}))
            env["AGENT_RUN_ID"] = run_id
            result["execution_env"] = {
                key: env[key] for key in (
                    "CUDA_VISIBLE_DEVICES", "PYTHONUNBUFFERED",
                    "TOKENIZERS_PARALLELISM", "CUDA_LAUNCH_BLOCKING",
                ) if key in env
            }
            output, returncode = self._run_with_streaming(
                invocation["argv"], self.timeout, cwd=invocation["cwd"],
                env=env, log_path=log_path,
            )
            result.update(log=output, raw_output=output, returncode=returncode)
            details = self._extract_traceback_details(output, cwd=invocation["cwd"])
            result["traceback_details"] = details
            if returncode != 0 or details["traceback_text"]:
                result.update(
                    error=details["error_line"] or f"Training exited with code {returncode}.\n{output[-3000:]}",
                    error_category="UNKNOWN",
                    fixable=self._is_fixable("UNKNOWN", details, returncode),
                )
            else:
                metrics, metadata, protocol_error = self._parse_result(
                    output, invocation["cwd"], result["effective_config"])
                result.update(metadata)
                result["metrics"] = metrics
                metric_error = self._validate_metrics(metrics)
                error = protocol_error or metric_error
                if error:
                    result.update(error=error, error_category="EVALUATION_ERROR", fixable=True)
                else:
                    if result.get("checkpoint_path"):
                        source = Path(result["checkpoint_path"]).resolve()
                        result["source_checkpoint_path"] = str(source)
                        if run_dir not in source.parents:
                            checkpoint = run_dir / ("checkpoint" + source.suffix)
                            shutil.copy2(source, checkpoint)
                            result["checkpoint_path"] = str(checkpoint)
                    result.update(status="SUCCESS", action="proceed")
            if result["status"] != "SUCCESS" and result["fixable"]:
                result["action"] = "fix_and_retry"
            return result
        except subprocess.TimeoutExpired as exc:
            output = exc.output or ""
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            result.update(
                status="TIMEOUT", error=f"Training exceeded total timeout of {self.timeout}s",
                error_category="SYSTEM_ERROR", log=output, raw_output=output,
                returncode=getattr(exc, "returncode", None),
                traceback_details=self._extract_traceback_details(output, cwd=result.get("cwd")),
            )
            return result
        except Exception as exc:
            # Do not install dependencies or retry in a changed global environment.
            output = log_path.read_text(encoding="utf-8", errors="replace")
            result.update(status="CRASHED", error=f"{type(exc).__name__}: {exc}",
                          error_category="SYSTEM_ERROR", log=output, raw_output=output)
            return result
        finally:
            result["duration_seconds"] = time.monotonic() - started
            # Environment secrets are intentionally excluded from persistent metadata.
            metadata = {key: value for key, value in result.items()
                        if key not in ("log", "raw_output", "traceback_details")}
            (run_dir / "result.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )

    def _parse_result(self, output: str, cwd: str, effective_config=None) -> tuple:
        """A declared structured result must validate; malformed records never fall back."""
        records = [line.strip()[len("AGENT_RESULT:"):].strip()
                   for line in output.splitlines() if line.strip().startswith("AGENT_RESULT:")]
        if not records:
            if getattr(self.adapter, "require_structured_result", False):
                return {}, {"result_source": "structured"}, "Missing required AGENT_RESULT completion record"
            split = (effective_config or {}).get("eval_split")
            return (self.adapter.parse_metrics_from_log(output),
                    {"result_source": "legacy_log", "evaluation_split": self._normalize_split(split)}, None)
        metadata = {"result_source": "structured"}
        try:
            if len(records) != 1:
                raise ValueError("Expected exactly one AGENT_RESULT completion record")
            record = json.loads(records[0])
            if not isinstance(record, dict) or record.get("completed") is not True:
                raise ValueError("AGENT_RESULT must declare completed=true")
            metrics = record.get("metrics")
            if not isinstance(metrics, dict):
                raise ValueError("AGENT_RESULT.metrics must be an object")
            split = self._normalize_split(record.get("split"))
            if split not in ("validation", "test"):
                raise ValueError("AGENT_RESULT must declare its evaluation split")
            checkpoint = record.get("checkpoint_path")
            if not isinstance(checkpoint, str) or not checkpoint.strip():
                raise ValueError("AGENT_RESULT must declare checkpoint_path")
            checkpoint_path = Path(checkpoint)
            if not checkpoint_path.is_absolute():
                checkpoint_path = Path(cwd) / checkpoint_path
            if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
                raise ValueError(f"Declared checkpoint is missing or empty: {checkpoint_path}")
            metadata.update(checkpoint_path=str(checkpoint_path.resolve()),
                            evaluation_split=split)
            # Preserve training-health evidence even if final metrics look plausible.
            health = self.adapter.parse_metrics_from_log(output).get("training_health", {})
            metrics = dict(metrics)
            metrics["training_health"] = health
            return metrics, metadata, None
        except (TypeError, ValueError, OSError) as exc:
            return {}, metadata, f"Invalid AGENT_RESULT: {exc}"

    @staticmethod
    def _normalize_split(split):
        if isinstance(split, str):
            split = split.strip().lower()
        return "validation" if split in ("val", "valid", "validation") else split

    @staticmethod
    def _validate_metrics(metrics: dict) -> Optional[str]:
        metric_names = re.compile(r"^(?:ndcg|hit|hr|mrr|r|recall|precision)(?:[@_]\d+)?$|^auc$",
                                  re.IGNORECASE)
        evaluation = {key: value for key, value in metrics.items()
                      if metric_names.fullmatch(key)}
        if not evaluation:
            return "No recommendation evaluation metrics found; training health alone is not a result"
        for name, value in evaluation.items():
            try:
                if isinstance(value, bool) or not math.isfinite(float(value)):
                    raise ValueError()
            except (ValueError, TypeError, OverflowError):
                return f"Invalid or non-finite evaluation metric: {name}={value!r}"
        health = metrics.get("training_health", {})
        if health.get("status") in ("fully_diverged", "partially_diverged"):
            return "Training loss diverged (NaN/Inf)"
        return None

    def _run_with_streaming(self, cmd, timeout: float, *, cwd: Optional[str] = None,
                            env: Optional[dict] = None, log_path=None) -> tuple:
        """Drain stdout independently of a monotonic wall-clock deadline."""
        if isinstance(cmd, str):
            raise TypeError("Training requires an argv list, not a shell command")
        process = subprocess.Popen(
            list(cmd), cwd=cwd or self.project_root, env=env or self._build_env(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
            start_new_session=(os.name == "posix"),
        )
        chunks = queue.Queue()

        def drain():
            try:
                while True:
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    chunks.put(chunk)
            finally:
                chunks.put(None)

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        output = []
        deadline = time.monotonic() + timeout
        timed_out = False
        eof = False
        log_file = open(log_path, "w", encoding="utf-8") if log_path else None

        def append(chunk):
            text = decoder.decode(chunk)
            output.append(text)
            if log_file:
                log_file.write(text)
                log_file.flush()
            if text:
                print(text, end="", flush=True)

        try:
            while not (eof and process.poll() is not None):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    self._terminate_process_group(process)
                    break
                try:
                    chunk = chunks.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    continue
                if chunk is None:
                    eof = True
                else:
                    append(chunk)

            if timed_out:
                # Group termination closes inherited stdout handles in descendants too.
                reader.join(timeout=1)
            else:
                process.wait()
                reader.join(timeout=1)
            while True:
                try:
                    chunk = chunks.get_nowait()
                except queue.Empty:
                    break
                if chunk is not None:
                    append(chunk)
            tail = decoder.decode(b"", final=True)
            output.append(tail)
            if log_file:
                log_file.write(tail)
            combined = "".join(output)
            if timed_out:
                error = subprocess.TimeoutExpired(cmd, timeout, output=combined)
                error.returncode = process.returncode
                raise error
            return combined, process.returncode
        finally:
            if process.poll() is None:
                self._terminate_process_group(process)
            process.stdout.close()
            if log_file:
                log_file.close()

    @staticmethod
    def _terminate_process_group(process):
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            # The group may still contain children after its leader has exited.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.kill()
        process.wait(timeout=5)

    def _extract_traceback_details(self, combined_output: str, cwd: Optional[str] = None) -> dict:
        details = {
            "traceback_text": "", "error_line": "", "error_type": "",
            "error_message": "", "files": [], "line_numbers": [],
            "offending_code_snippets": [], "frames": [],
        }
        marker = "Traceback (most recent call last):"
        start = combined_output.find(marker)
        # SyntaxError output can omit a Traceback header.
        if start < 0 and re.search(r'^\s*File "[^"]+", line \d+', combined_output, re.MULTILINE):
            start = re.search(r'^\s*File "[^"]+", line \d+', combined_output, re.MULTILINE).start()
        if start >= 0:
            details["traceback_text"] = combined_output[start:]
        text = details["traceback_text"] or combined_output
        exceptions = list(re.finditer(
            r"^(?P<type>(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception)|"
            r"Exception|KeyboardInterrupt|SystemExit|StopIteration|GeneratorExit)"
            r"(?::\s*(?P<message>.*))?$", text, re.MULTILINE))
        if exceptions:
            final = exceptions[-1]
            details.update(error_line=final.group(0), error_type=final.group("type"),
                           error_message=final.group("message") or "")
        for match in re.finditer(r'File "([^"]+)", line (\d+)(?:, in ([^\n]+))?', text):
            file_path, line_num, function = match.groups()
            resolved = file_path
            if not os.path.isabs(file_path) and not file_path.startswith("<"):
                resolved = os.path.join(cwd or self.project_root, file_path)
            line_num = int(line_num)
            details["files"].append(resolved)
            details["line_numbers"].append(line_num)
            details["frames"].append({"file": resolved, "line": line_num, "function": function})
            snippet = self._read_error_line_from_file(resolved, line_num)
            if snippet:
                details["offending_code_snippets"].append(snippet)
        return details

    def _read_error_line_from_file(self, file_path: str, line_num: int) -> Optional[str]:
        try:
            lines = Path(file_path).read_text(encoding="utf-8", errors="replace").splitlines()
            start, end = max(0, line_num - 4), min(len(lines), line_num + 3)
            return "\n".join(
                f"{'>>> ' if i + 1 == line_num else '    '}{i + 1}: {lines[i]}"
                for i in range(start, end)
            )
        except (OSError, ValueError):
            return None

    def evaluate(self, param_overrides: Optional[dict] = None) -> dict:
        return self.run(param_overrides=param_overrides, eval_only=True)

    def preflight_check(self, source_files: list = None) -> dict:
        """Compile exact sources; import library modules in disposable subprocesses.

        Entrypoints and files with unguarded calls are explicitly compile-only:
        loading them could start a training job. Skipped import checks are reported.
        """
        source_map = getattr(self.adapter, "SOURCE_FILE_MAP", {})
        if source_files is None:
            source_files = list(source_map)
        errors, checked, skipped = [], [], []
        root = Path(self.project_root).resolve()
        for name in source_files:
            relative = source_map.get(name, name)
            candidates = [root / relative, root / "Recmodel" / relative]
            path = next((p for p in candidates if p.is_file()), None)
            if path is None:
                skipped.append({"file": name, "reason": "source file not present"})
                continue
            checked.append(str(path))
            try:
                content = path.read_text(encoding="utf-8")
                tree = ast.parse(content, filename=str(path))
                compile(tree, str(path), "exec")
            except (SyntaxError, OSError) as exc:
                errors.append({
                    "file": str(path), "error_type": type(exc).__name__,
                    "error_message": str(exc), "line": getattr(exc, "lineno", None),
                    "text": getattr(exc, "text", None), "fixable": True,
                })
                continue
            if (path.name == Path(getattr(self.adapter, "script_name", "")).name
                    or self._has_unguarded_execution(tree)):
                skipped.append({"file": str(path), "reason": "entrypoint/top-level execution; compile only"})
                continue
            import_code = (
                "import importlib.util, sys; "
                "path, root, recmodel = sys.argv[1:]; "
                "sys.path[:0] = [str(__import__('pathlib').Path(path).parent), root, recmodel]; "
                "spec = importlib.util.spec_from_file_location('_agent_preflight_', path); "
                "module = importlib.util.module_from_spec(spec); "
                "sys.modules[spec.name] = module; spec.loader.exec_module(module)"
            )
            try:
                import_env = self._build_env()
                import_env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
                import_output, import_returncode = self._run_with_streaming(
                    [getattr(self.adapter, "python_executable", sys.executable), "-c", import_code,
                     str(path), str(root), str(root / "Recmodel")],
                    min(10, self.timeout), cwd=str(path.parent), env=import_env,
                )
                if import_returncode != 0:
                    details = self._extract_traceback_details(import_output, cwd=str(path.parent))
                    errors.append({
                        "file": str(path), "error_type": details["error_type"] or "ImportError",
                        "error_message": details["error_line"] or import_output,
                        "traceback_details": details, "fixable": True,
                    })
            except subprocess.TimeoutExpired as exc:
                errors.append({"file": str(path), "error_type": "ImportTimeout",
                               "error_message": str(exc), "fixable": True})
            except OSError as exc:
                errors.append({"file": str(path), "error_type": type(exc).__name__,
                               "error_message": str(exc), "fixable": True})
        return {"status": "FAIL" if errors else "PASS", "errors": errors,
                "files_checked": checked, "skipped_checks": skipped}

    @staticmethod
    def _has_unguarded_execution(tree) -> bool:
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                return True
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                if node.value and any(isinstance(n, ast.Call) for n in ast.walk(node.value)):
                    return True
            if isinstance(node, (ast.For, ast.While, ast.With, ast.AsyncWith, ast.Try)):
                return True
            if isinstance(node, ast.If):
                test = node.test
                is_main_guard = (
                    isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                    and test.left.id == "__name__" and len(test.ops) == 1
                    and isinstance(test.ops[0], ast.Eq)
                    and len(test.comparators) == 1
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value == "__main__"
                    and not node.orelse
                )
                if not is_main_guard and any(isinstance(n, ast.Call) for n in ast.walk(node)):
                    return True
        return False

    def _build_env(self) -> dict:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        return env

    @staticmethod
    def _classify_error(error_msg: str, traceback_details: dict) -> str:
        return "UNKNOWN"

    @staticmethod
    def _is_fixable(error_category: str, traceback_details: dict,
                    returncode: Optional[int] = None) -> bool:
        return returncode not in (134, 137, 139, -signal.SIGKILL, -signal.SIGSEGV, -signal.SIGABRT)

    @staticmethod
    def _extract_missing_package(error_msg: str) -> Optional[str]:
        match = re.search(r"(?:ModuleNotFoundError|ImportError): No module named ['\"]([^'\"]+)", error_msg)
        return match.group(1).split(".")[0] if match else None
