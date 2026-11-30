"""
Evolution Engine - 整合所有改进的主循环

特点：
1. 分离 Researcher 和 Coder Agent
2. Island-based Evolution
3. Deep Research 支持
4. Reflection 机制
5. 完整的版本管理
"""

import asyncio
import logging
import os
import time
import uuid
import json
import inspect
import math
from pathlib import Path
from typing import Optional, Dict, Any

from agent.researcher import ResearcherAgent, IdeaData
from agent.coder import CoderAgent
from agent.database import Program, ProgramDatabase
from agent.llm_client import LLMClient

logger = logging.getLogger("rec_self_evolve.evolve_engine")


class OfflineResearcherAgent(ResearcherAgent):
    async def _search_research(self):
        """Honor --disable-search without changing the research/planning stages."""
        return []


class EvolutionEngine:
    """
    进化引擎 - 整合所有改进的主循环
    
    流程：
    1. 采样父程序和灵感
    2. Deep Research（搜索网络 + 生成研究计划）
    3. Coder（代码生成 + 自动调试）
    4. 评估并添加到数据库
    5. 定期迁移
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        project_root: str,
        max_iterations: int = 10,
        # 研究配置
        max_research_reflect: int = 3,
        search_time_bias: float = 0.5,
        # 编码配置
        max_coding_reflect: int = 3,
        # Island 配置
        population_size: int = 20,
        num_islands: int = 4,
        migration_interval: int = 5,
        migration_rate: float = 0.1,
        # Checkpoint 配置
        checkpoint_interval: int = 5,
        candidate_evaluator=None,
    ):
        if max_iterations < 0 or checkpoint_interval < 1:
            raise ValueError("iterations must be non-negative and checkpoint interval positive")
        self.config = config
        self.project_root = project_root
        self.max_iterations = max_iterations
        self.candidate_evaluator = candidate_evaluator
        
        # 初始化 Agents
        researcher_class = OfflineResearcherAgent if config.get("disable_search") else ResearcherAgent
        self.researcher = researcher_class(
            api_url=config.get("api_url", config.get("llm_url", "http://localhost:8000/v1")),
            api_key=config.get("api_key", config.get("llm_key", "EMPTY")),
            model=config.get("model", "gpt-4o"),
            temperature=config.get("researcher_temperature", 0.7),
            max_reflection_times=max_research_reflect,
            search_time_bias=search_time_bias,
            max_context_tokens=config.get("llm_max_context_tokens", 32768),
            prompt_safety_ratio=config.get("llm_prompt_safety_ratio", 0.75),
            max_output_tokens=config.get("llm_max_tokens"),
        )
        
        self.coder = CoderAgent(
            api_url=config.get("api_url", config.get("llm_url", "http://localhost:8000/v1")),
            api_key=config.get("api_key", config.get("llm_key", "EMPTY")),
            model=config.get("model", "gpt-4o"),
            temperature=config.get("coder_temperature", 0.4),
            max_reflection_times=max_coding_reflect,
            max_context_tokens=config.get("llm_max_context_tokens", 32768),
            prompt_safety_ratio=config.get("llm_prompt_safety_ratio", 0.75),
            max_output_tokens=config.get("llm_max_tokens"),
        )
        
        # 初始化数据库
        self.database = ProgramDatabase(
            population_size=population_size,
            num_islands=num_islands,
            migration_interval=migration_interval,
            migration_rate=migration_rate,
            primary_metric=config.get("primary_metric", "NDCG@5"),
        )
        
        self.checkpoint_interval = checkpoint_interval
        
        # 项目信息
        self.problem_name = config.get("problem_name", "recommendation")
        self.problem_description = config.get(
            "problem_description", 
            "序列推荐系统优化"
        )
        
        # 训练相关
        self.train_command = config.get("train_command", "")
        self.eval_command = config.get("eval_command", "")
        
    def update_topic(self, query: str):
        """更新研究主题"""
        self.researcher.update_topic(
            query=query,
            problem_name=self.problem_name,
            problem_description=self.problem_description,
        )
        
        self.coder.update_topic(
            query=query,
            problem_name=self.problem_name,
            problem_description=self.problem_description,
        )
        
    async def run(
        self,
        initial_code: str = "",
        initial_idea: Optional[IdeaData] = None,
        initial_metrics: Optional[Dict[str, float]] = None,
        initial_program: Optional[Program] = None,
    ) -> Optional[Program]:
        """Run verified candidates; max_iterations is the total target on resume."""
        if self.candidate_evaluator is None:
            raise RuntimeError("V2 requires a candidate_evaluator that executes and validates real experiments")
        if not self.database.programs:
            if initial_program is None:
                raise ValueError("V2 requires an evaluated initial_program with complete experiment state")
            self._validate_program(initial_program)
            self.database.add(initial_program, iteration=0)
        else:
            for program in self.database.programs.values():
                self._validate_program(program)
        for iteration in range(self.database.last_iteration + 1, self.max_iterations + 1):
            parent, inspirations = self.database.sample()
            if parent is None:
                raise RuntimeError("No evaluated parent is available")
            logger.info("Iteration %s, island %s, parent %s", iteration,
                        self.database.current_island, parent.id)
            try:
                _, _, reports = await self.researcher.run(parent=parent, inspirations=inspirations)
                idea = reports[-1].idea if reports else None
                candidate = self.candidate_evaluator(parent, idea, inspirations, iteration)
                if inspect.isawaitable(candidate):
                    candidate = await candidate
                if candidate is None:
                    logger.warning("Candidate %s failed validation; no program/metrics were added", iteration)
                else:
                    self._validate_program(candidate)
                    if candidate.parent_id != parent.id or candidate.iteration_found != iteration:
                        raise ValueError("Evaluator returned a candidate for another parent/iteration")
                    if reports:
                        candidate.report = reports[-1].markdown_report
                    self.database.add(candidate, iteration=iteration)
                    logger.info("Candidate %s: delta %s=%+.6f", candidate.id,
                                self.database.best_metric,
                                self.database.score(candidate) - self.database.score(parent))
            finally:
                # Attempts, including failures, advance the scheduler and resume cursor.
                self.database.last_iteration = iteration
                self.database.increment_island_generation()
                if self.database.should_migrate():
                    self.database.migrate_programs()
                self.database.next_island()
                if iteration % self.checkpoint_interval == 0:
                    self._save_checkpoint(iteration)
        self._save_checkpoint(self.database.last_iteration)
        best = self.database.get_best_program()
        if best:
            self._save_best_program(best)
        return best

    def _validate_program(self, program):
        if not isinstance(program, Program) or not math.isfinite(self.database.score(program)):
            raise ValueError("Program has no finite primary metric")
        state = program.metadata.get("experiment_state", {})
        if (not isinstance(state, dict) or not state.get("snapshot_id")
                or not isinstance(state.get("config"), dict)
                or state.get("iteration") != program.iteration_found
                or state.get("metrics") != program.metrics
                or not isinstance(state.get("run"), dict)
                or state.get("run", {}).get("status") != "SUCCESS"
                or not state.get("run", {}).get("run_id")
                or not state.get("run", {}).get("log_path")
                or state.get("run", {}).get("metrics") != program.metrics):
            raise ValueError("Program is not bound to a successful experiment state")

    async def _add_initial_program(self, initial_code, initial_idea, initial_metrics):
        raise RuntimeError("Use an evaluated initial_program from V2CandidateEvaluator.baseline()")
        
    async def _evaluate(self, code: str) -> Optional[Dict[str, float]]:
        raise RuntimeError("No evaluator configured; unevaluated code must not inherit parent metrics")
        
    def _save_checkpoint(self, iteration: int) -> None:
        checkpoint_dir = os.path.join(
            self.config.get("checkpoint_dir", os.path.join(self.project_root, "checkpoints")),
            f"checkpoint_{iteration}",
        )
        self.database.save(checkpoint_dir, iteration)
        
    def _save_best_program(self, program: Program) -> None:
        best_dir = os.path.join(
            self.config.get("checkpoint_dir", os.path.join(self.project_root, "checkpoints")), "best",
        )
        os.makedirs(best_dir, exist_ok=True)
        # This concatenation is a research view, not an executable single-file model.
        Path(best_dir, "best_source_view.txt").write_text(program.code, encoding="utf-8")
        info = {
            "id": program.id, "parent_id": program.parent_id,
            "iteration_found": program.iteration_found, "metrics": program.metrics,
            "timestamp": program.timestamp, "metadata": program.metadata,
        }
        Path(best_dir, "best_program_info.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8",
        )


# 导出
__all__ = [
    'EvolutionEngine',
]
