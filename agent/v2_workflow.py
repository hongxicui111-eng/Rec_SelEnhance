"""Connect island research to the same executable experiments used by V1."""

import copy
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import uuid

from .database import Program
from .prompts import (QUERY_BASED_PHASE1_PROMPT, QUERY_BASED_PHASE2_PROMPT,
                      QUERY_BASED_FINAL_PROMPT)
from .researcher import IdeaData
from .workflow import EvolutionWorkflow, ExperimentState, run_evidence
from .experiment_controller import validate_restored_experiment


def idea_dict(idea):
    if is_dataclass(idea):
        return asdict(idea)
    return idea if isinstance(idea, dict) else {"description": str(idea or "")}


class V2CandidateEvaluator:
    """The program's state, not a generated code string, identifies an experiment."""

    def __init__(self, agent, primary_metric="NDCG@5", query_rounds=None):
        self.agent = agent
        self.workflow = EvolutionWorkflow(agent)
        self.agent.guard.primary_metric = primary_metric
        self.query_rounds = query_rounds or agent.config.max_query_rounds
        self._restore_file_cache = {}

    def _state(self, program):
        data = program.metadata.get("experiment_state")
        if not isinstance(data, dict):
            raise ValueError(f"Program {program.id} has no restorable experiment state")
        state = ExperimentState(**copy.deepcopy(data))
        if (state.metrics != program.metrics or state.run.get("metrics") != program.metrics
                or state.run.get("status") != "SUCCESS"
                or self.agent.guard._get_primary_value(state.metrics) is None):
            raise ValueError(f"Program {program.id} has inconsistent/unverified metrics")
        store = program.metadata.get("snapshot_store")
        if not isinstance(store, str) or not Path(store).is_dir():
            raise ValueError(f"Program {program.id} source checkpoint store is unavailable")
        return state

    def restore(self, program):
        state = self._state(program)
        agent = self.agent
        applier = agent.struct_applier
        original_store = applier._snapshot_dir
        original_log_dir = applier._log_dir
        original_config = copy.deepcopy(agent.adapter.base_args)
        original_run = copy.deepcopy(getattr(agent, "_current_train_result", {}))
        original_pointer = applier._current_snapshot_id
        original_backup = applier._backup_branch
        original_applied = copy.deepcopy(applier._applied_changes)
        original_snapshot = applier.create_checkpoint()
        try:
            applier._snapshot_dir = Path(program.metadata["snapshot_store"]).resolve()
            applier._log_dir = applier._snapshot_dir.parent
            state.restore(agent)
            verification = validate_restored_experiment(
                agent, state.config, state.run, state.metrics, self._restore_file_cache)
            if not verification["ok"]:
                raise ValueError(f"Program {program.id} cannot be restored as a verified experiment: "
                                 + verification["error"])
            applier._current_snapshot_id = None
            applier._backup_branch = None
            applier._applied_changes = []
            agent._code_query_tool.refresh_cache()
            return state
        except Exception:
            applier._snapshot_dir = original_store
            applier._log_dir = original_log_dir
            restored = applier.restore_checkpoint(original_snapshot)
            agent.adapter.base_args = original_config
            agent._current_train_result = original_run
            applier._current_snapshot_id = original_pointer
            applier._backup_branch = original_backup
            applier._applied_changes = original_applied
            agent._code_query_tool.refresh_cache()
            if not restored.get("ok"):
                raise RuntimeError("Failed experiment restoration also failed to restore the original workspace: "
                                   + str(restored))
            raise

    def _source_view(self, state):
        snapshot = self.agent.struct_applier._snapshot_dir / state.snapshot_id
        manifest = json.loads((snapshot / "_meta.json").read_text(encoding="utf-8"))
        root = (snapshot / "files").resolve()
        sections = []
        for relative in manifest["saved_files"]:
            source = (root / relative).resolve()
            if not source.is_relative_to(root):
                raise ValueError("Unsafe source checkpoint path")
            sections.append(f"# FILE: {relative}\n" + source.read_text(encoding="utf-8"))
        return "\n\n".join(sections)

    def _program(self, state, idea, parent=None, proposal=None):
        metadata = {
            "experiment_state": asdict(state),
            "snapshot_store": str(self.agent.struct_applier._snapshot_dir.resolve()),
            "primary_metric": self.agent.guard.primary_metric,
            "parent_metrics": copy.deepcopy(parent.metrics) if parent else None,
            "proposal": proposal,
        }
        return Program(
            id=str(uuid.uuid4()) if parent else "root",
            code=self._source_view(state), idea=idea,
            parent_id=parent.id if parent else "root", metrics=copy.deepcopy(state.metrics),
            iteration_found=state.iteration,
            evolution_history=parent.evolution_history + [idea] if parent else [],
            metadata=metadata,
        )

    def baseline(self, idea=None):
        self.agent.current_iteration = 0
        result = self.workflow.evaluate_baseline(iteration=0)
        state = result.get("state")
        if state is None:
            self.agent.journal.record({"iteration": 0,
                "status": "BASELINE_BLOCKED" if result.get("blocking") else "BASELINE_FAILED",
                **run_evidence(result)})
            raise RuntimeError(f"V2 baseline failed verification: {result.get('error') or result.get('violations')}. "
                               f"{result.get('required_action', '')} Evidence: {result.get('log_path', '')}")
        state.restore(self.agent)
        self.agent.journal.record({"status": "BASELINE_SUCCESS", **state.metadata()})
        return self._program(state, idea or IdeaData("初始模型", "真实评估的初始模型", "Baseline"))

    def __call__(self, parent, new_idea, inspirations, iteration):
        state = self.restore(parent)
        agent = self.agent
        agent.current_iteration = iteration
        agent.iter_memory.save_source_snapshot(iteration)
        idea = new_idea or IdeaData("模型改进", "基于真实指标分析改进方向", "Analyze the evaluated parent")
        try:
            research = {
                "research_idea": idea_dict(idea),
                "parent_program": parent.id,
                "parent_snapshot": state.snapshot_id,
                "primary_metric": agent.guard.primary_metric,
                "inspirations": [{"id": p.id, "idea": idea_dict(p.idea), "metrics": p.metrics}
                                 for p in inspirations],
            }
            if agent.config.agent_runtime == "autonomous":
                from .engineering_agent import propose_with_tools
                engineering = propose_with_tools(agent, state, research)
                if engineering.get("status") in ("BLOCKED", "INTERRUPTED", "FAILED", "ERROR"):
                    raise RuntimeError("Engineering task needs input: " + str(
                        engineering.get("required_action") or engineering.get("stop_reason"))
                        + "; session=" + str(engineering.get("session_path")))
                proposal = engineering.get("proposal")
            else:
                metrics = json.dumps(state.metrics, ensure_ascii=False)
                proposal = agent._fix_with_query_mode(
                    phase1_prompt_template=QUERY_BASED_PHASE1_PROMPT,
                    phase2_prompt_template=QUERY_BASED_PHASE2_PROMPT,
                    final_prompt_template=QUERY_BASED_FINAL_PROMPT,
                    phase1_prompt_kwargs={
                        "project_context": agent.adapter.build_llm_context(),
                        "current_metrics": metrics,
                        "experiment_journal": agent.journal.summarize(n=8),
                        "code_index": agent._code_query_tool.build_code_index(),
                        "structural_history": agent.iter_memory.build_history_context_for_llm(
                            current_iteration=iteration, current_metrics=state.metrics),
                        "rollback_warning": agent.iter_memory.build_rollback_aware_context(),
                        "surprise_info": ("## 研究计划\n" + json.dumps(research, ensure_ascii=False)
                                          + "\n## 探索策略\n" + agent._get_strategy_instruction()),
                        "current_hidden_size": state.config.get("hidden_size", 64),
                    },
                    phase2_extra_kwargs={"current_metrics": metrics},
                    final_extra_kwargs={"current_metrics": metrics},
                    system_prompt=("你是推荐模型实现工程师。将研究计划转为可验证的参数修改和精确源码补丁；"
                                   "必须查询真实项目代码及调用方，不要输出独立的替代模型文件。"),
                    temperature=agent.config.coder_temperature,
                    max_query_rounds=self.query_rounds,
                )
            if not proposal or proposal.get("not_fixable"):
                agent.journal.record({"iteration": iteration, "status": "NO_PROPOSAL",
                                      "parent_program": parent.id})
                return None
            result = self.workflow.evaluate_candidate(proposal, state, iteration)
            child_state = result.get("state")
            if child_state is None:
                agent.journal.record({"iteration": iteration, "status": result.get("status", "FAILED"),
                                      "parent_program": parent.id, **run_evidence(result),
                                      "proposal": proposal})
                if result.get("blocking"):
                    raise RuntimeError(f"Experiment blocked: {result.get('error')}. "
                                       f"{result.get('required_action', '')} Evidence: {result.get('log_path', '')}")
                return None
            agent.journal.record({"status": "SUCCESS", "parent_program": parent.id,
                                  **child_state.metadata(), "proposal": proposal})
            return self._program(child_state, idea, parent, proposal)
        finally:
            state.restore(agent)
            agent._code_query_tool.refresh_cache()
