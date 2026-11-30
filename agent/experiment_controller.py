"""Domain constraints and durable budgets for the autonomous engineering loop.

This module never asks a model to repair a failure. It verifies observations,
executes at most one training run per request, and binds results to source,
configuration, and declared input-data identities.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid

from .quality_guard import EvolutionQualityGuard
from .train_runner import FaultTolerantTrainRunner
from .workflow import changed_experiment_identity


class _ExperimentEvidence:
    """Read experiment identity without creating sessions or spending budgets."""

    def __init__(self, agent, config, file_cache=None):
        self.agent = agent
        self.config = copy.deepcopy(config)
        self._file_cache = file_cache if file_cache is not None else {}

    @staticmethod
    def _digest(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()


    @staticmethod
    def _safe_json(value):
        if isinstance(value, dict):
            return {str(key): _ExperimentEvidence._safe_json(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_ExperimentEvidence._safe_json(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        return str(value)


    @staticmethod
    def _stat_key(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


    def _inspect_input_file(self, path):
        path = Path(path).resolve()
        before = path.stat()
        key = self._stat_key(before)
        cached = self._file_cache.get(str(path))
        if cached and cached[0] == key:
            return copy.deepcopy(cached[1])
        digest = hashlib.sha256()
        rows, minimum, maximum, max_item = 0, None, 0, 0
        # Match utils.get_user_seqs exactly: the final token is opaque metadata,
        # all preceding tokens are item IDs. One item is legal (a padded input).
        with path.open("rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                digest.update(raw)
                tokens = raw.decode("utf-8").strip().split(" ")
                if len(tokens) < 2:
                    raise ValueError(f"{path}:{line_number}: expected at least one item ID and a trailing timestamp token")
                try:
                    items = [int(token) for token in tokens[:-1]]
                except ValueError:
                    raise ValueError(f"{path}:{line_number}: item IDs must be integers separated by single spaces") from None
                if any(item < 0 for item in items):
                    raise ValueError(f"{path}:{line_number}: negative item IDs are invalid")
                rows += 1
                minimum = len(items) if minimum is None else min(minimum, len(items))
                maximum = max(maximum, len(items))
                max_item = max(max_item, max(items))
        if not rows:
            raise ValueError(f"{path}: dataset has no records")
        if self._stat_key(path.stat()) != key:
            raise ValueError(f"{path}: dataset changed while it was being inspected")
        result = {
            "path": str(path), "sha256": digest.hexdigest(), "size_bytes": before.st_size,
            "mtime_ns": before.st_mtime_ns, "ctime_ns": before.st_ctime_ns,
            "schema": "seqrec_items_with_trailing_timestamp_v1", "rows": rows,
            "min_items": minimum, "max_items": maximum, "max_item_id": max_item,
        }
        self._file_cache[str(path)] = (key, result)
        return copy.deepcopy(result)


    def _inspect_configuration(self, config):
        invocation = self.agent.adapter.build_train_invocation(copy.deepcopy(config))
        check = self.agent.adapter.check_data_inputs(invocation)
        result = copy.deepcopy(check)
        result["invocation"] = {key: copy.deepcopy(invocation.get(key)) for key in ("argv", "cwd", "effective_config")}
        result["verified_inputs"] = []
        if not check.get("ok"):
            return result
        expected = check.get("expected_paths", {})
        if check.get("applicable", True) and not {"train", "validation"}.issubset(expected):
            result.update(ok=False, error="The adapter must declare both train and validation input paths")
            return result
        try:
            for split, path in sorted(expected.items()):
                details = self._inspect_input_file(path)
                result["verified_inputs"].append({"split": split, **details})
            catalog = config.get("item_size")
            if catalog is not None:
                largest = max((item["max_item_id"] for item in result["verified_inputs"]), default=-1)
                if isinstance(catalog, bool) or not isinstance(catalog, int) or catalog < largest + 2:
                    raise ValueError("item_size does not cover the declared train/validation item IDs")
            identity = {
                "protocol": check.get("protocol"), "data_name": check.get("data_name", config.get("data_name")),
                "splits": {item["split"]: {"sha256": item["sha256"], "schema": item["schema"]}
                           for item in result["verified_inputs"]},
            }
            result.update(identity=identity, fingerprint=self._digest(identity), ok=True)
        except (OSError, ValueError, UnicodeError) as exc:
            result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        return result


    def _source_manifest(self):
        return {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for name, path in sorted(self.agent.struct_applier._managed_files().items())}


    def revision(self):
        data = self._inspect_configuration(self.config)
        data_revision = data.get("fingerprint") or self._digest(self._safe_json({
            "error": data.get("error"), "issues": data.get("issues"), "expected_paths": data.get("expected_paths")}))
        return self._digest({"source": self._source_manifest(), "config": self.config, "data": data_revision})



def checkpoint_sha256(path):
    """Hash model weights without loading a potentially large checkpoint into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_restored_experiment(agent, config, run, metrics=None, file_cache=None):
    """Verify an already-restored experiment without changing state or spending budget.

    Historical legacy records can lack content hashes. They still require a
    nonempty checkpoint, available declared inputs, and consistent metrics and
    configuration; the result explicitly distinguishes that weaker guarantee.
    """
    try:
        if not isinstance(run, dict) or run.get("status") != "SUCCESS":
            raise ValueError("The stored experiment is not a successful run")
        ExperimentController._validate_configuration(config)
        if config.get("eval_split", "validation") != "validation" or config.get("do_eval", False):
            raise ValueError("Stored configuration changes the validation/training contract")
        if run.get("evaluation_split") not in (None, "validation"):
            raise ValueError("Stored run does not evaluate the validation split")
        if run.get("stage") not in (None, "full"):
            raise ValueError("A smoke/preflight result is not a fully evaluated experiment")
        measured = run.get("metrics")
        if not isinstance(measured, dict) or (metrics is not None and measured != metrics):
            raise ValueError("Stored metrics do not match their run")
        metric_error = FaultTolerantTrainRunner._validate_metrics(measured)
        if metric_error or agent.guard._get_primary_value(measured) is None:
            raise ValueError(metric_error or "Stored run has no finite primary metric")
        effective = run.get("effective_config")
        if isinstance(effective, dict) and effective != config:
            raise ValueError("Stored configuration differs from the run's actual effective configuration")
        path_value = run.get("checkpoint_path")
        if not isinstance(path_value, str) or not path_value:
            raise ValueError("Stored experiment has no checkpoint path")
        path = Path(path_value)
        if not path.is_absolute():
            cwd = run.get("cwd") or agent.adapter.build_train_invocation(config)["cwd"]
            path = Path(cwd) / path
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("Stored checkpoint is missing or empty")
        actual_checkpoint_hash = checkpoint_sha256(path)
        expected_checkpoint_hash = run.get("checkpoint_sha256")
        if expected_checkpoint_hash is not None and expected_checkpoint_hash != actual_checkpoint_hash:
            raise ValueError("Stored checkpoint content no longer matches its recorded SHA256")
        evidence = _ExperimentEvidence(agent, config, file_cache)
        data = evidence._inspect_configuration(config)
        if not data.get("ok"):
            raise ValueError("Stored experiment input data is unavailable or invalid: " + str(
                data.get("error") or data.get("issues")))
        expected_data = run.get("data_identity")
        if expected_data is not None:
            expected_fingerprint = evidence._digest(expected_data) if isinstance(expected_data, dict) else expected_data
            if data.get("fingerprint") != expected_fingerprint:
                raise ValueError("Stored experiment data identity no longer matches the actual input files")
        actual_revision = evidence.revision()
        revisions = [value for value in (run.get("verified_revision"),
                                        (run.get("controller") or {}).get("revision")) if value is not None]
        if any(value != actual_revision for value in revisions):
            raise ValueError("Restored source/configuration/data does not match the verified revision")
        if revisions and (run.get("returncode") != 0 or run.get("result_source") != "structured"
                          or run.get("evaluation_split") != "validation"):
            raise ValueError("Verified runtime state has an invalid evaluation protocol")
        return {"ok": True, "status": "VERIFIED", "revision": actual_revision,
                "checkpoint_path": str(path.resolve()), "checkpoint_sha256": actual_checkpoint_hash,
                "data_identity": data.get("identity"),
                "verification_scope": "content_bound" if expected_checkpoint_hash and expected_data and revisions
                                      else "legacy_compatibility",
                "bindings": {"checkpoint_hash": bool(expected_checkpoint_hash),
                             "data_identity": expected_data is not None, "verified_revision": bool(revisions)}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return {"ok": False, "status": "INVALID_EXPERIMENT", "error": str(exc)}


class ExperimentController(_ExperimentEvidence):
    STATE_VERSION = 1

    def __init__(self, agent, session_dir, mode, initial_config=None,
                 training_budget=None, time_budget_seconds=None, expected_data_identity=None):
        if mode not in {"repair", "bootstrap", "proposal"}:
            raise ValueError("mode must be repair, bootstrap, or proposal")
        self.agent = agent
        self.session_dir = Path(session_dir).resolve()
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.session_dir / "experiment_state.json"
        self.mode = mode
        self.config = copy.deepcopy(agent.adapter.base_args)
        self.config.update(copy.deepcopy(initial_config or {}))
        self._validate_configuration(self.config)
        if self.config.get("eval_split", "validation") != "validation" or self.config.get("do_eval", False):
            raise ValueError("Autonomous experiments require validation split and training mode")
        self._identity_config = copy.deepcopy(self.config)
        settings = agent.config
        self.training_budget = self._nonnegative_integer(
            training_budget if training_budget is not None else getattr(settings, "agent_training_budget", 3),
            "training_budget")
        seconds = (time_budget_seconds if time_budget_seconds is not None
                   else getattr(settings, "agent_time_budget_seconds", 18000))
        if isinstance(seconds, bool) or not math.isfinite(float(seconds)) or float(seconds) < 0:
            raise ValueError("time_budget_seconds must be finite and non-negative")
        self.deadline = time.time() + float(seconds)
        self.training_count = 0
        self.last_result = None
        self.last_verified_revision = None
        self.last_verified_result = None
        self._frozen_data_identity = (self._digest(expected_data_identity)
                                      if isinstance(expected_data_identity, dict) else expected_data_identity)
        self._frozen_data_manifest = copy.deepcopy(expected_data_identity) if isinstance(expected_data_identity, dict) else None
        self._file_cache = {}
        self._observations = {}
        self._verified_checkpoint_hash = None
        self.agent.adapter.base_args = copy.deepcopy(self.config)
        if self.state_path.is_file():
            outcome = self.import_state(json.loads(self.state_path.read_text(encoding="utf-8")))
            if not outcome.get("ok"):
                raise ValueError("Cannot resume experiment controller: " + outcome.get("error", "invalid state"))
        else:
            self._persist()

    @staticmethod
    def _nonnegative_integer(value, name):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return value

    @staticmethod
    def _validate_configuration(config):
        json.dumps(config, allow_nan=False, sort_keys=True)
        for key in ("epochs", "batch_size"):
            value = config.get(key)
            if key in config and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{key} must be a positive integer")
        value = config.get("lr")
        if "lr" in config and (isinstance(value, bool) or not isinstance(value, (int, float))
                               or not math.isfinite(value) or value <= 0):
            raise ValueError("lr must be a finite positive number")
        seed = config.get("seed")
        if "seed" in config and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
            raise ValueError("seed must be a non-negative integer")
        if "do_eval" in config and not isinstance(config["do_eval"], bool):
            raise ValueError("do_eval must be a boolean")






    @staticmethod
    def _blocked(reason, error, action, category="DATA_ERROR"):
        return {"ok": False, "status": "BLOCKED", "blocking": True, "fixable": False,
                "stop_reason": reason, "error": error, "error_category": category,
                "required_action": action, "retryability": "requires_external_change"}

    def inspect_data(self, directory=None):
        config = copy.deepcopy(self.config)
        if directory is not None:
            config["data_dir"] = os.fspath(directory)
        try:
            evidence = self._inspect_configuration(config)
        except (OSError, ValueError, TypeError) as exc:
            evidence = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        evidence_id = "data_" + uuid.uuid4().hex
        evidence["evidence_id"] = evidence_id
        self._observations[evidence_id] = copy.deepcopy(evidence)
        if not evidence.get("ok"):
            return {**evidence, **self._blocked(
                "invalid_input_data", evidence.get("error") or "Required input data is missing or invalid",
                evidence.get("required_action") or "Provide real, readable train and validation files matching the declared sequence-data format.")}
        if self._frozen_data_identity and evidence["fingerprint"] != self._frozen_data_identity:
            return {**evidence, **self._blocked(
                "dataset_identity_changed", "The inspected data differs from the frozen experiment dataset",
                "Restore the original dataset; comparisons cannot silently change data contents.")}
        return {**evidence, "status": "VERIFIED" if evidence.get("applicable", True) else "NOT_APPLICABLE",
                "blocking": False}

    def update_config(self, changes, evidence_refs=None):
        if not isinstance(changes, dict):
            return {"ok": False, "status": "INVALID_CONFIG", "error": "changes must be an object"}
        candidate = {**self.config, **copy.deepcopy(changes)}
        try:
            self._validate_configuration(candidate)
            changed = changed_experiment_identity(candidate, self._identity_config)
            if changed:
                raise ValueError("Cannot change experiment identity: " + ", ".join(changed))
            if evidence_refs is not None:
                if not isinstance(evidence_refs, list) or any(not isinstance(ref, str) or not ref for ref in evidence_refs):
                    raise ValueError("evidence_refs must contain non-empty observation IDs")
            if "data_dir" in changes or "item_size" in changes:
                inspection = self._inspect_configuration(candidate)
                if not inspection.get("applicable", True):
                    return self._blocked("undeclared_data_protocol", "The adapter has no verifiable data input contract",
                                         "Declare the dataset files and schema in the adapter before changing data configuration.")
                if not inspection.get("ok"):
                    return {**self._blocked("invalid_input_data", inspection.get("error") or "Declared input files are unavailable",
                                           "Inspect an existing directory with complete, valid dataset files."),
                            "diagnostics": inspection}
                if self._frozen_data_identity and inspection["fingerprint"] != self._frozen_data_identity:
                    return self._blocked("dataset_identity_changed", "Cannot change the frozen dataset contents",
                                         "Restore the original experiment dataset.")
        except (ValueError, TypeError, OSError) as exc:
            return {"ok": False, "status": "INVALID_CONFIG", "error": str(exc)}
        if candidate != self.config:
            self.invalidate()
        self.config = candidate
        self.agent.adapter.base_args = copy.deepcopy(candidate)
        self._persist()
        return {"ok": True, "status": "UPDATED", "config": copy.deepcopy(candidate),
                "evidence_refs": copy.deepcopy(evidence_refs or []), "revision": self.revision()}



    def invalidate(self):
        self.last_verified_revision = None
        self.last_verified_result = None
        self._verified_checkpoint_hash = None

    def verification_status(self):
        """A finish gate: a current full evaluation and its artifact must both survive."""
        try:
            revision = self.revision()
            if not self.last_verified_revision or not self.last_verified_result:
                return {"ok": False, "revision": revision, "reason": "no_verified_full_evaluation"}
            if revision != self.last_verified_revision:
                return {"ok": False, "revision": revision, "reason": "revision_changed_after_evaluation"}
            checkpoint = Path(self.last_verified_result["checkpoint_path"])
            if not checkpoint.is_file() or checkpoint_sha256(checkpoint) != self._verified_checkpoint_hash:
                return {"ok": False, "revision": revision, "reason": "checkpoint_changed_after_evaluation"}
            return {"ok": True, "revision": revision, "result": copy.deepcopy(self.last_verified_result)}
        except (OSError, ValueError, KeyError) as exc:
            return {"ok": False, "reason": "verification_unavailable", "error": str(exc)}

    def budget_state(self):
        return {"training_budget": self.training_budget, "training_count": self.training_count,
                "training_remaining": max(0, self.training_budget - self.training_count),
                "deadline": self.deadline, "seconds_remaining": max(0.0, self.deadline - time.time())}

    def _remember(self, result, stage):
        result["stage"] = stage
        result["controller"] = {"revision": self.revision(), "budget": self.budget_state(),
                                "data_fingerprint": self._frozen_data_identity}
        self.last_result = copy.deepcopy(result)
        self._persist()
        return result

    def evaluate(self, stage="preflight"):
        if stage not in {"preflight", "smoke", "full"}:
            return {"ok": False, "status": "INVALID_STAGE", "error": "Expected preflight, smoke, or full"}
        if time.time() >= self.deadline:
            return self._remember(self._blocked("time_budget_exhausted", "Experiment deadline has passed",
                                               "An explicit new budget is required to continue.", "BUDGET_ERROR"), stage)
        data = self.inspect_data()
        if not data["ok"]:
            return self._remember({**data, "data_preflight": data}, stage)
        self.agent.adapter.base_args = copy.deepcopy(self.config)
        if stage == "preflight":
            try:
                result = copy.deepcopy(self.agent._phase_preflight_check())
            except Exception as exc:
                result = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}",
                          "stop_reason": "preflight_exception"}
            result["ok"] = result.get("status") == "PASS"
            result["data_preflight"] = data
            if time.time() >= self.deadline:
                result = {**self._blocked("time_budget_exhausted", "Preflight exceeded the experiment deadline",
                                         "An explicit new time budget is required.", "BUDGET_ERROR"), "preflight": result}
            return self._remember(result, stage)
        if not data.get("applicable", True):
            return self._remember(self._blocked(
                "undeclared_data_protocol", "Autonomous training requires declared, fingerprinted data inputs",
                "Declare the dataset files and schema in the adapter before training."), stage)
        if self.training_count >= self.training_budget:
            return self._remember(self._blocked("training_budget_exhausted", "No training executions remain",
                                               "An explicit new training budget is required.", "BUDGET_ERROR"), stage)
        if stage == "full":
            self.invalidate()
        self._frozen_data_identity = self._frozen_data_identity or data["fingerprint"]
        self._frozen_data_manifest = copy.deepcopy(data["identity"])
        requested = copy.deepcopy(self.config)
        full_epochs = requested.get("epochs", 500)
        if stage == "smoke":
            smoke_epochs = getattr(self.agent.config, "smoke_epochs", 1)
            if isinstance(smoke_epochs, bool) or not isinstance(smoke_epochs, int) or smoke_epochs < 1:
                return self._remember({"ok": False, "status": "INVALID_CONFIG", "error": "smoke_epochs must be positive"}, stage)
            requested["epochs"] = min(smoke_epochs, full_epochs)
        source_before = self._source_manifest()
        if time.time() >= self.deadline:
            return self._remember(self._blocked("time_budget_exhausted", "Experiment deadline has passed",
                                               "An explicit new time budget is required.", "BUDGET_ERROR"), stage)
        self.training_count += 1
        self._persist()  # Reserve the run before execution, including crashes/interruption.
        trainer = self.agent.trainer
        original_timeout = getattr(trainer, "timeout", None)
        if isinstance(original_timeout, (int, float)):
            trainer.timeout = min(original_timeout, max(0.001, self.deadline - time.time()))
        try:
            result = copy.deepcopy(trainer.run(param_overrides=requested))
        except Exception as exc:
            result = {"status": "ERROR", "ok": False, "error": f"{type(exc).__name__}: {exc}",
                      "stop_reason": "runner_exception", "fixable": False}
        finally:
            if isinstance(original_timeout, (int, float)):
                trainer.timeout = original_timeout
            self.agent.adapter.base_args = copy.deepcopy(self.config)
        result["data_identity"] = copy.deepcopy(data["identity"])
        actual = {**requested, **result.get("applied_overrides", {}), **result.get("effective_config", {})}
        result.setdefault("effective_config", copy.deepcopy(actual))
        error = None
        try:
            self._validate_configuration(actual)
            if changed_experiment_identity(actual, self._identity_config):
                raise ValueError("Runner changed the protected experiment identity")
            if actual.get("epochs") != requested.get("epochs"):
                raise ValueError("Runner changed the requested training epoch budget")
            actual_data = self._inspect_configuration(actual)
            if not actual_data.get("ok") or actual_data.get("fingerprint") != self._frozen_data_identity:
                raise ValueError("Data changed during evaluation or the runner changed the dataset")
            if source_before != self._source_manifest():
                raise ValueError("Source changed while evaluation was running")
        except (ValueError, TypeError, OSError) as exc:
            error = str(exc)
        if error:
            result.update(status="INVALID_RESULT", ok=False, error=error, stop_reason="experiment_identity_changed")
        else:
            next_config = copy.deepcopy(actual)
            if stage == "smoke":
                next_config["epochs"] = full_epochs
            if next_config != self.config:
                self.invalidate()
            self.config = next_config
            self.agent.adapter.base_args = copy.deepcopy(self.config)
        if time.time() > self.deadline:
            result.update(self._blocked("time_budget_exhausted", "Evaluation exceeded the experiment deadline",
                                        "An explicit new time budget is required.", "BUDGET_ERROR"))
        if result.get("status") == "SUCCESS":
            protocol_error = self._check_success(result)
            if protocol_error:
                result.update(status="INVALID_RESULT", ok=False, error=protocol_error, stop_reason="invalid_evaluation_protocol")
            else:
                result["ok"] = True
                if stage == "full":
                    self.last_verified_revision = self.revision()
                    result["stage"] = stage
                    result["verified_revision"] = self.last_verified_revision
                    self.last_verified_result = copy.deepcopy(result)
                    self._verified_checkpoint_hash = result["checkpoint_sha256"]
        return self._remember(result, stage)

    def _check_success(self, result):
        if result.get("returncode") != 0:
            return "A verified evaluation requires a clean process exit"
        if result.get("evaluation_split") != "validation":
            return "Only explicitly declared validation results may verify an experiment"
        if result.get("result_source") != "structured" or not result.get("run_id"):
            return "A structured completion record and run ID are required"
        metrics = result.get("metrics")
        if not isinstance(metrics, dict):
            return "Missing evaluation metrics"
        error = FaultTolerantTrainRunner._validate_metrics(metrics)
        guard = getattr(self.agent, "guard", None) or EvolutionQualityGuard(
            primary_metric=getattr(self.agent.config, "primary_metric", "NDCG@5"))
        if error or guard._get_primary_value(metrics) is None:
            return error or "Missing or non-finite required primary metric"
        safety = getattr(self.agent, "safety", None)
        if safety:
            violations = safety.check_metrics(metrics)
            if violations:
                return "; ".join(violations)
        checkpoint = result.get("checkpoint_path")
        if not isinstance(checkpoint, str) or not checkpoint:
            return "Missing checkpoint path"
        path = Path(checkpoint)
        if not path.is_absolute():
            path = Path(result.get("cwd") or self.agent.adapter.build_train_invocation(self.config)["cwd"]) / path
        if not path.is_file() or not path.stat().st_size:
            return "Evaluation checkpoint is missing or empty"
        result["checkpoint_path"] = str(path.resolve())
        result["checkpoint_sha256"] = checkpoint_sha256(path)
        return None

    def export_state(self):
        def compact(result):
            return ({key: copy.deepcopy(value) for key, value in result.items()
                     if key not in {"log", "raw_output", "repair_history"}} if result else None)
        return self._safe_json({
            "version": self.STATE_VERSION, "project_root": str(Path(self.agent.adapter.project_root).resolve()),
            "mode": self.mode, "config": self.config, "identity_config": self._identity_config,
            "training_budget": self.training_budget, "training_count": self.training_count,
            "deadline": self.deadline, "frozen_data_identity": self._frozen_data_identity,
            "frozen_data_manifest": self._frozen_data_manifest,
            "last_result": compact(self.last_result), "last_verified_revision": self.last_verified_revision,
            "last_verified_result": compact(self.last_verified_result),
            "verified_checkpoint_hash": self._verified_checkpoint_hash,
        })

    def import_state(self, state):
        try:
            if not isinstance(state, dict):
                raise ValueError("Controller state must be an object")
            if state.get("version") != self.STATE_VERSION:
                raise ValueError("Unsupported controller state version")
            if state.get("project_root") != str(Path(self.agent.adapter.project_root).resolve()):
                raise ValueError("Controller state belongs to another project")
            saved_config = copy.deepcopy(state["config"])
            self._validate_configuration(saved_config)
            if changed_experiment_identity(saved_config, self._identity_config):
                raise ValueError("Resumed state changes the protected experiment identity")
            used = self._nonnegative_integer(state["training_count"], "training_count")
            limit = self._nonnegative_integer(state["training_budget"], "training_budget")
            deadline = float(state["deadline"])
            if not math.isfinite(deadline):
                raise ValueError("Invalid persisted deadline")
            saved_identity = state.get("frozen_data_identity")
            if self._frozen_data_identity and saved_identity != self._frozen_data_identity:
                raise ValueError("Persisted state changes the already frozen dataset identity")
            if used and not saved_identity:
                raise ValueError("A previously executed experiment must retain its dataset identity")
            self.training_count = max(self.training_count, used)
            self.training_budget = min(self.training_budget, limit)
            self.deadline = min(self.deadline, deadline)
            self.config = saved_config
            self.agent.adapter.base_args = copy.deepcopy(saved_config)
            self._frozen_data_identity = saved_identity
            self._frozen_data_manifest = copy.deepcopy(state.get("frozen_data_manifest"))
            self.last_result = copy.deepcopy(state.get("last_result"))
            self.last_verified_revision = state.get("last_verified_revision")
            self.last_verified_result = copy.deepcopy(state.get("last_verified_result"))
            self._verified_checkpoint_hash = state.get("verified_checkpoint_hash")
            if self.last_verified_revision:
                checkpoint = (self.last_verified_result or {}).get("checkpoint_path")
                valid_checkpoint = (checkpoint and Path(checkpoint).is_file() and
                                    checkpoint_sha256(checkpoint) == self._verified_checkpoint_hash)
                if (self.last_verified_revision != self.revision() or not valid_checkpoint
                        or not self.last_verified_result or self._check_success(self.last_verified_result)):
                    self.invalidate()
            self._persist()
            return {"ok": True, "status": "RESTORED", "budget": self.budget_state(),
                    "last_verified_revision": self.last_verified_revision}
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return {"ok": False, "status": "INVALID_STATE", "error": str(exc)}

    def _persist(self):
        temporary = self.state_path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.export_state(), handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.state_path)
