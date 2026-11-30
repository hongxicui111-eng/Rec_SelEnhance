"""Bounded repair loop: preserve effective configuration and rollback on failure."""
import copy
import hashlib
import json
from .workflow import changed_experiment_identity, run_evidence


def run_repair_loop(agent, iteration, param_overrides=None, phase_name="baseline",
                    structural_changes=None, struct_result=None, metrics_before=None):
    original_config = copy.deepcopy(agent.adapter.base_args)
    checkpoint = agent.struct_applier.create_checkpoint()
    transaction_id = getattr(agent, '_active_transaction_id', None) or checkpoint
    effective = {**original_config, **(param_overrides or {})}
    succeeded = False
    seen = set()
    history = []
    result = {"status": "FAILED", "fixable": True, "error": "No training attempt"}
    try:
        for attempt in range(agent._max_code_fix_rounds + 1):
            # The same effective configuration is visible to preflight,
            # diagnosis and the actual training subprocess.
            agent.adapter.base_args = copy.deepcopy(effective)
            preflight = agent._phase_preflight_check()
            if preflight.get("status") == "FAIL":
                errors = preflight.get("errors", [])
                result = {
                    "status": "FAILED", "fixable": True, "error_category": "CODE_ERROR",
                    "error": "Preflight failed: " + json.dumps(errors, ensure_ascii=False),
                    "traceback_details": {"files": [e.get("file", "") for e in errors],
                                          "line_numbers": [e.get("line", 0) for e in errors]},
                    "preflight": preflight,
                }
            else:
                result = agent.trainer.run(param_overrides=copy.deepcopy(effective))
            effective.update(result.get("effective_config", {}))
            effective.update(result.get("applied_overrides", {}))
            result["effective_config"] = copy.deepcopy(effective)
            result["transaction_id"] = transaction_id
            result["fix_attempts"] = attempt
            result["repair_history"] = copy.deepcopy(history)
            agent.journal.record({"iteration": iteration, "status": "RUN_RESULT",
                                  "phase": phase_name, "attempt": attempt,
                                  **run_evidence(result)})
            if result.get("status") == "SUCCESS":
                agent.adapter.base_args = copy.deepcopy(effective)
                succeeded = True
                return result
            if not result.get("fixable", True) or attempt == agent._max_code_fix_rounds:
                result.setdefault("stop_reason", "not_fixable" if not result.get("fixable", True)
                                  else "repair_budget_exhausted")
                break
            # The diagnosis sees the exact configuration that failed, including
            # changes made by previous repair attempts or the runner itself.
            agent.adapter.base_args = copy.deepcopy(effective)
            proposal = agent._diagnose_and_propose_fix_with_llm(result)
            agent.journal.record({"iteration": iteration, "status": "REPAIR_DECISION",
                                  "phase": phase_name, "attempt": attempt + 1,
                                  "run_id": result.get("run_id"), "log_path": result.get("log_path"),
                                  "transaction_id": transaction_id,
                                  "decision": {key: proposal.get(key) for key in (
                                      "not_fixable", "diagnosis_tags", "explanation",
                                      "param_changes", "structural_changes")} if proposal else None})
            if not proposal or proposal.get("not_fixable"):
                result["stop_reason"] = "not_fixable" if proposal else "no_diagnosis"
                break
            params = agent._validate_param_changes(proposal.get("param_changes", {}))
            if changed_experiment_identity(params, effective):
                result["stop_reason"] = "experiment_identity_change"
                break
            changes = proposal.get("structural_changes", [])
            signature = hashlib.sha256(json.dumps({
                "error": result.get("error"), "config": effective,
                "params": params, "changes": changes,
            }, sort_keys=True, default=str).encode()).hexdigest()
            if signature in seen:
                result["stop_reason"] = "repeated_error_and_patch"
                break
            seen.add(signature)
            if not changes and (not params or all(effective.get(k) == v for k, v in params.items())):
                result["stop_reason"] = "no_effective_fix"
                break
            entry = {"attempt": attempt + 1, "explanation": proposal.get("explanation", ""),
                     "error": result.get("error"), "param_changes": params,
                     "structural_changes": changes, "run_id": result.get("run_id"),
                     "log_path": result.get("log_path"), "transaction_id": transaction_id}
            if changes:
                applied = agent.struct_applier.apply_structural_changes(changes)
                entry["patch_result"] = applied
                if applied.get("status") != "SUCCESS":
                    result["stop_reason"] = "repair_patch_failed"
                    history.append(entry)
                    break
                agent.iter_memory.record_modification(
                    iteration, changes, applied, metrics_before, None,
                    note=f"{phase_name} repair attempt {attempt + 1}",
                    transaction_id=transaction_id,
                )
            effective.update(params)
            history.append(entry)
            agent.journal.record({"iteration": iteration, "status": "REPAIR_APPLIED",
                                  "phase": phase_name, **entry})
        result["repair_history"] = history
        return result
    finally:
        if not succeeded:
            restored = agent.struct_applier.restore_checkpoint(checkpoint)
            agent.adapter.base_args = original_config
            if not restored.get("ok"):
                raise RuntimeError(f"Repair rollback failed: {restored}")
            agent.iter_memory.record_rollback(iteration, f"{phase_name} repair did not succeed",
                                               transaction_id=transaction_id)
