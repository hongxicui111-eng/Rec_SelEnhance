"""Transactional experiment orchestration shared by the agent entry points.

Only evaluated states can become incumbents. A state binds source, resolved
configuration and a particular training run; restoring it never retrains it or
borrows metrics from a different version.
"""
import copy
import uuid
from dataclasses import dataclass
from typing import Any, Dict


def changed_experiment_identity(parameters, config):
    """Keep candidate comparisons on the same data split, seed and training mode."""
    defaults = {"eval_split": "validation", "do_eval": False}
    return [key for key in ("eval_split", "do_eval", "seed", "data_name")
            if key in parameters and parameters[key] != config.get(key, defaults.get(key))]


def run_evidence(result):
    """Retain operational facts; full stdout and stderr stay at log_path."""
    fields = ("run_id", "log_path", "cwd", "command", "effective_config", "transaction_id",
              "error", "error_category", "returncode", "fixable", "blocking", "stop_reason",
              "required_action", "action", "diagnostics", "data_preflight", "violations",
              "fix_attempts", "failed_phase", "repair_history", "session_id", "session_path", "steps",
              "llm_error", "last_observation_id", "diagnostic_artifact")
    return {"run_status": result.get("status"),
            **{key: copy.deepcopy(result[key]) for key in fields if key in result}}


@dataclass
class ExperimentState:
    snapshot_id: str
    config: Dict[str, Any]
    metrics: Dict[str, Any]
    run: Dict[str, Any]
    iteration: int

    @classmethod
    def capture(cls, agent, result, iteration):
        config = dict(result.get("effective_config") or agent.adapter.base_args)
        config.update(result.get("applied_overrides", {}))
        # Raw logs remain in the run directory, not duplicated into every state
        # and every population checkpoint.
        run = {key: value for key, value in result.items()
               if key not in ("log", "raw_output", "repair_history")}
        return cls(agent.struct_applier.create_checkpoint(), copy.deepcopy(config),
                   copy.deepcopy(result["metrics"]), copy.deepcopy(run), iteration)

    def restore(self, agent):
        restored = agent.struct_applier.restore_checkpoint(self.snapshot_id)
        if not restored.get("ok"):
            raise RuntimeError(f"Cannot restore experiment {self.snapshot_id}: {restored}")
        agent.adapter.base_args = copy.deepcopy(self.config)
        agent._current_train_result = copy.deepcopy(self.run)

    def metadata(self):
        return {
            "source_snapshot": self.snapshot_id, "effective_config": self.config,
            "metrics": self.metrics, "iteration": self.iteration,
            **{key: self.run.get(key) for key in (
                "run_id", "log_path", "checkpoint_path", "evaluation_split", "result_source", "transaction_id",
                "session_id", "session_path")},
        }


class EvolutionWorkflow:
    def __init__(self, agent):
        self.agent = agent

    def inspect_data_inputs(self):
        """Resolve cheap external prerequisites before model calls or imports."""
        a = self.agent
        invocation = a.adapter.build_train_invocation()
        check = a.adapter.check_data_inputs(invocation)
        if check.get("ok", False):
            return None
        # The runner persists the same check as a structured BLOCKED run, with
        # its actual cwd, absolute input paths and a reusable evidence log.
        blocked = a.trainer.run()
        if a.config.agent_runtime == 'autonomous' and a.config.agent_data_roots:
            from .engineering_agent import recover_data_configuration
            return recover_data_configuration(a, blocked)
        return blocked

    def evaluate_baseline(self, iteration=-1):
        """A baseline repair is provisional until its metrics also pass checks."""
        a = self.agent
        prerequisite_failure = self.inspect_data_inputs()
        if prerequisite_failure is not None:
            return prerequisite_failure
        original = ExperimentState(a.struct_applier.create_checkpoint(),
                                   copy.deepcopy(a.adapter.base_args), {},
                                   copy.deepcopy(getattr(a, '_current_train_result', {})), -1)
        committed = False
        previous_transaction = getattr(a, '_active_transaction_id', None)
        a._active_transaction_id = original.snapshot_id
        try:
            result = a._phase_run_verify_fix_retry(iteration, phase_name="baseline")
            if result.get("status") != "SUCCESS":
                # Missing metrics are expected after an execution failure; do not
                # hide its root cause behind a second list of metric violations.
                return result
            violations = a.safety.check_metrics(result.get("metrics", {}))
            if a.guard._get_primary_value(result.get("metrics", {})) is None:
                violations.append("Required primary metric is missing or non-finite")
            if result.get("evaluation_split") not in (None, "validation"):
                violations.append("Only validation results may guide evolution")
            if violations:
                return {**result, "status": "BASELINE_FAILED", "violations": violations}
            state = ExperimentState.capture(a, result, -1)
            committed = True
            return {**result, "state": state}
        finally:
            if not committed:
                original.restore(a)
                a.iter_memory.record_rollback(iteration, "Baseline failed validation",
                                              transaction_id=a._active_transaction_id)
            a._active_transaction_id = previous_transaction

    def evaluate_candidate(self, proposal, parent, iteration):
        """Evaluate a candidate and always restore its parent, even on exceptions."""
        a = self.agent
        parent.restore(a)
        changed = changed_experiment_identity(proposal.get("param_changes", {}), parent.config)
        if changed:
            return {"status": "INVALID_PROPOSAL",
                    "error": "Cannot change experiment identity: " + ", ".join(changed)}
        changes = proposal.get("structural_changes", [])
        params = a._validate_param_changes(proposal.get("param_changes", {}))
        applied = None
        accepted_patch = False
        evaluated = False
        previous_transaction = getattr(a, '_active_transaction_id', None)
        a._active_transaction_id = uuid.uuid4().hex
        try:
            prepared = proposal.get('prepared_candidate')
            if prepared:
                if prepared.get('parent_snapshot_id') != parent.snapshot_id:
                    return {'status': 'INVALID_PROPOSAL', 'error': 'Prepared candidate belongs to another parent'}
                restored = a.struct_applier.restore_checkpoint(prepared.get('snapshot_id'))
                if not restored.get('ok'):
                    return {'status': 'INVALID_PROPOSAL', 'error': 'Prepared candidate snapshot could not be restored'}
                from .engineering_agent import source_digest
                if source_digest(a) != prepared.get('source_hash'):
                    return {'status': 'INVALID_PROPOSAL', 'error': 'Prepared source does not match its verified snapshot'}
                params = copy.deepcopy(prepared['effective_config'])
                if changed_experiment_identity(params, parent.config):
                    return {'status': 'INVALID_PROPOSAL', 'error': 'Prepared configuration changes experiment identity'}
                accepted_patch = bool(changes)
                applied = {'status': 'SUCCESS', 'applied_changes': changes,
                           'files_modified': [change.get('target_file') for change in changes],
                           'engineering_session': prepared.get('session_id')}
            elif changes:
                applied = a.struct_applier.apply_structural_changes(changes)
                if applied.get("status") != "SUCCESS":
                    # Repair patch matching using fresh source, without running
                    # an incomplete proposal as a different experiment.
                    details = applied.get("detailed_failure_info", [])
                    if details:
                        applied = a._phase_search_replace_retry(iteration, changes, details)
                    if not applied or applied.get("status") != "SUCCESS":
                        return {"status": "PATCH_FAILED", "patch_result": applied}
                accepted_patch = True
            if not changes and not params:
                return {"status": "NO_CHANGES"}
            smoke = None
            full_epochs = params.get("epochs", parent.config.get("epochs", 500))
            smoke_epochs = a.config.smoke_epochs
            if smoke_epochs > 0 and full_epochs > smoke_epochs:
                smoke = a._phase_run_verify_fix_retry(
                    iteration=iteration, param_overrides={**params, "epochs": smoke_epochs},
                    phase_name="smoke", structural_changes=changes,
                    struct_result=applied, metrics_before=parent.metrics,
                )
                if smoke.get("status") != "SUCCESS":
                    return {**smoke, "failed_phase": "smoke"}
                # Retain useful repairs, but never let a short smoke run become
                # the measured full-budget experiment.
                params = {**smoke["effective_config"], "epochs": full_epochs}
            result = a._phase_run_verify_fix_retry(
                iteration=iteration, param_overrides=params, phase_name="retrain",
                structural_changes=changes, struct_result=applied,
                metrics_before=parent.metrics,
            )
            if result.get("status") != "SUCCESS":
                return result
            if smoke:
                result["smoke_run_id"] = smoke.get("run_id")
            if result.get("evaluation_split") not in (None, "validation"):
                return {**result, "status": "METRIC_REJECTED",
                        "violations": ["Only validation results may guide evolution"]}
            violations = a.safety.check_metrics(result.get("metrics", {}), parent.metrics)
            if a.guard._get_primary_value(result.get("metrics", {})) is None:
                violations.append("Required primary metric is missing or non-finite")
            if violations:
                return {**result, "status": "METRIC_REJECTED", "violations": violations}
            state = ExperimentState.capture(a, result, iteration)
            if accepted_patch:
                a.iter_memory.record_modification(
                    iteration, changes, applied, parent.metrics, state.metrics,
                    note=f"Evaluated candidate {state.snapshot_id}",
                    transaction_id=a._active_transaction_id,
                )
            evaluated = True
            return {**result, "state": state, "patch_result": applied}
        finally:
            parent.restore(a)
            if not evaluated:
                a.iter_memory.record_rollback(iteration, "Candidate was not validated",
                                              transaction_id=a._active_transaction_id)
            a._active_transaction_id = previous_transaction

    def evolve(self, max_iterations=None):
        a = self.agent
        count = a.config.max_iterations if max_iterations is None else max_iterations
        if count < 0:
            raise ValueError("max_iterations must be non-negative")
        prerequisite_failure = self.inspect_data_inputs() if count else None
        if prerequisite_failure is None:
            a._check_llm_health()
        incumbent = None
        attempts = 0
        terminal_failure = None
        stopping_reason = None
        for iteration in range(count):
            a.current_iteration = iteration
            if incumbent is None:
                baseline = prerequisite_failure or self.evaluate_baseline(iteration)
                if baseline.get("status") != "SUCCESS":
                    terminal_failure = run_evidence(baseline)
                    a.journal.record({"iteration": iteration,
                                      "status": "BASELINE_BLOCKED" if baseline.get("blocking") else "BASELINE_FAILED",
                                      **terminal_failure})
                    a._consecutive_fail_count += 1
                    # The bounded repair loop has already finished. Candidate
                    # budget must not restart that loop with the same baseline.
                    break
                incumbent = baseline["state"]
                incumbent.restore(a)
                # The original baseline is a real candidate for best, including
                # when every subsequent proposal fails or regresses.
                a.guard.update(-1, incumbent.metrics, incumbent.config)
                a.journal.record({"status": "BASELINE_SUCCESS", **incumbent.metadata()})
            attempts += 1
            incumbent.restore(a)
            a.iter_memory.save_source_snapshot(iteration)
            analysis = a._phase_surprise_analysis(incumbent.metrics)
            a._last_surprise_report = analysis.get("evaluation_report") if analysis else None
            a._last_case_analysis = analysis.get("case_analysis") if analysis else None
            a._last_wrong_text_cases = analysis.get("wrong_text_cases") if analysis else None
            if a.config.agent_runtime == 'autonomous':
                from .engineering_agent import propose_with_tools
                engineering = propose_with_tools(a, incumbent)
                proposal = engineering.get('proposal')
                if engineering.get('status') == 'NO_CHANGES':
                    stopping_reason = 'no_supported_improvement'
                    break
                if engineering.get('status') in ('BLOCKED', 'INTERRUPTED', 'FAILED', 'ERROR'):
                    is_blocked = engineering.get('status') in ('BLOCKED', 'INTERRUPTED')
                    stopping_reason = 'blocked' if is_blocked else 'engineering_failed'
                    terminal_failure = {**run_evidence(engineering), 'blocking': is_blocked,
                                        'session_path': engineering.get('session_path')}
                    a.journal.record({'iteration': iteration, 'status': 'ENGINEERING_STOPPED', **terminal_failure})
                    break
            elif a._multi_role_enabled:
                proposal = a._phase_multi_role_analyze_and_propose(incumbent.metrics)
            elif a._code_query_enabled:
                proposal = a._phase_query_based_analyze_and_propose(incumbent.metrics)
            else:
                proposal = a._phase_analyze_and_propose(incumbent.metrics)
            if not proposal or proposal.get("not_fixable"):
                a.journal.record({"iteration": iteration, "status": "NO_PROPOSAL"})
                continue
            result = self.evaluate_candidate(proposal, incumbent, iteration)
            state = result.pop("state", None)
            if state is None:
                a._consecutive_fail_count += 1
                a.journal.record({"iteration": iteration, "status": result.get("status"),
                                  **run_evidence(result),
                                  "proposal": proposal})
                if result.get("blocking"):
                    terminal_failure = run_evidence(result)
                    break
                continue
            a._consecutive_fail_count = 0
            decision = a.guard.update(iteration, state.metrics, state.config)
            improved = a.guard._get_primary_value(state.metrics) > a.guard._get_primary_value(incumbent.metrics)
            a.journal.record({"status": "SUCCESS" if improved else "REJECTED_REGRESSION",
                              **state.metadata(), "parent_snapshot": incumbent.snapshot_id,
                              "proposal": proposal, "guard_decision": decision})
            if improved:
                incumbent = state
            else:
                a.iter_memory.record_rollback(iteration, "Candidate did not improve the incumbent",
                                              transaction_id=state.run.get("transaction_id"))
            incumbent.restore(a)
            if decision.get("action") == "SWITCH_STRATEGY":
                a.current_strategy = decision["strategy"]
        result = {
            "journal": a.journal.records,
            "best_metrics": incumbent.metrics if incumbent else {},
            "best_iteration": incumbent.iteration if incumbent else -1,
            "best_experiment": incumbent.metadata() if incumbent else None,
            "total_iterations": attempts,
            "termination_reason": (stopping_reason or ("blocked" if terminal_failure and terminal_failure.get("blocking")
                                   else "baseline_failed" if terminal_failure and incumbent is None
                                   else "max_iterations_reached")),
            "failure": terminal_failure,
            "structural_change_summary": a.iter_memory.get_summary_stats(),
            "consecutive_fail_count": a._consecutive_fail_count,
        }
        a._print_final_report(result)
        return result
