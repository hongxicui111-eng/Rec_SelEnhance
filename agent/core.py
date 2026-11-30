"""
RecSelfEvolveAgent — 推荐系统自增强 Agent 主循环

整合:
- Google 论文: 双循环架构 + 专业化 Persona + Think-Code-Verify
- Self-EvolveRec: 方向性反馈 + 诊断-模型协同进化
- **你的项目适配**: 通过 ProjectAdapter 理解具体运行方式
"""
import ast
import json
import re
import logging
import sys
import os
import shutil
from typing import Optional

from .config import AgentConfig
from .llm_client import LLMClient
from .error_handler import ProposalParser, LLMFixer
from .train_runner import FaultTolerantTrainRunner
from .code_applier import CodeApplier
from .quality_guard import EvolutionQualityGuard, SafetyGuardrails
from .journal import ExperimentJournal
from .project_adapter import create_adapter, SeqRecAdapter
from .prompts import (
    MLE_ANALYSIS_PROMPT, STRUCTURE_OPTIMIZATION_PROMPT,
    ERROR_FEEDBACK_PROMPT, STRUCTURE_FIX_PROMPT,
    TRAIN_DIAGNOSIS_PROMPT, CODE_FIX_PROMPT, PREFLIGHT_FIX_PROMPT,
    # 多角色工作流 prompt 模板
    PLANNER_INSTRUCTIONS, RESEARCHER_INSTRUCTIONS,
    REFLECTION_INSTRUCTIONS, SEARCH_INSTRUCTIONS,
    CODER_INSTRUCTIONS, DEBUGGER_INSTRUCTIONS,
    # 代码查询模式 prompt 模板 (核心新增!)
    QUERY_BASED_PHASE1_PROMPT, QUERY_BASED_PHASE2_PROMPT, QUERY_BASED_FINAL_PROMPT,
    # 纠错查询模式 prompt 模板 (核心新增!)
    QUERY_BASED_FIX_PHASE1_PROMPT, QUERY_BASED_FIX_PHASE2_PROMPT,
    QUERY_BASED_FIX_FINAL_PROMPT, QUERY_BASED_PREFLIGHT_FIX_PROMPT,
    # SEARCH/REPLACE 匹配失败重试 prompt
    SEARCH_REPLACE_FIX_PROMPT,
)
from .llm_analyzer import LLMCaseAnalyzer
from .structure_applier import StructureApplier
from .iterative_memory import IterativeMemory
from .context_compressor import LLMContextCompressor
from .code_query_tool import CodeQueryTool

logger = logging.getLogger("rec_self_evolve.core")


class RecSelfEvolveAgent:
    """
    推荐系统自增强 Agent
    
    如何工作:
    1. 通过 ProjectAdapter 理解你的项目(训练命令、参数格式、评估指标、模型源码)
    2. 循环: 训练 → 评估 → LLM 分析瓶颈 → LLM 提出改进 (参数+结构) → 应用变更 → 重训练验证
    3. **核心升级**: LLM 不仅调参数，还可以修改模型结构 (如改attention机制、加新模块等)
    4. 自动处理 OOM、NaN、语法错误、指标退化等异常
    """

    def __init__(self, config: Optional[AgentConfig] = None,
                 adapter: Optional[SeqRecAdapter] = None):
        self.config = config or AgentConfig()
        self._setup_logging()

        # ---- 创建或使用适配器 ----
        self.adapter = adapter or self._create_adapter()
        logger.info(f"Using adapter for: {self.adapter.backbone} @ {self.adapter.data_name}")

        # ---- 初始化各模块 ----
        logger.info("Initializing RecSelfEvolveAgent...")
        self.llm = LLMClient(
            api_url=self.config.llm_api_url,
            api_key=self.config.llm_api_key,
            model=self.config.llm_model,
            timeout=self.config.llm_timeout,
            max_retries=self.config.llm_max_retries,
            max_context_tokens=self.config.llm_max_context_tokens,
            prompt_safety_ratio=self.config.llm_prompt_safety_ratio,
            max_output_tokens=self.config.llm_max_tokens,
        )
        self.trainer = FaultTolerantTrainRunner(
            adapter=self.adapter,
            timeout=self.config.train_timeout,
            oom_reduce_factor=self.config.oom_reduce_factor,
            nan_reduce_factor=self.config.nan_reduce_factor,
        )
        self.applier = CodeApplier(project_root=self.config.project_root)
        # ---- 结构修改应用器 (核心新增!) ----
        self.struct_applier = StructureApplier(
            project_root=self.config.project_root,
            adapter=self.adapter,
            log_dir=self.config.log_dir,
        )
        # ---- 迭代修改记忆系统 (让LLM感知历史修改!) ----
        self.iter_memory = IterativeMemory(
            project_root=self.config.project_root,
            log_dir=self.config.log_dir,
            source_files=dict(self.adapter.SOURCE_FILE_MAP),
        )
        self.guard = EvolutionQualityGuard(
            primary_metric=self.config.primary_metric,
            window_size=self.config.quality_window,
            degrade_threshold=self.config.degrade_threshold,
            plateau_threshold=self.config.plateau_threshold,
        )
        self.safety = SafetyGuardrails(self.config.metric_guardrails)
        self.journal = ExperimentJournal(
            file_path=os.path.join(self.config.log_dir, self.config.journal_file)
        )
        self.parser = ProposalParser()
        self.fixer = LLMFixer(self.llm)
        self.context_compressor = LLMContextCompressor(
            self.llm,
            enable_cache=self.config.llm_compression_enable_cache,
            cache_ttl_seconds=self.config.llm_compression_cache_ttl_seconds,
            cache_path=self.config.llm_compression_cache_path,
        )

        # ---- 惊喜评估与案例分析 ----
        self.item_text_map = self._load_item_text_map()
        self.case_analyzer = LLMCaseAnalyzer(self.llm, self.item_text_map)

        # ---- 代码查询工具 (核心新增!) ----
        self._code_query_enabled = self.config.enable_code_query
        if self._code_query_enabled:
            self._code_query_tool = CodeQueryTool(
                project_root=self.config.project_root,
                source_file_map=dict(self.adapter.SOURCE_FILE_MAP),
                adapter=self.adapter,
            )
            logger.info("Code query tool enabled — LLM will query code on-demand instead of receiving all source code upfront")

        self.current_iteration = 0
        self.current_strategy = "balanced"
        self.llm_health_ok = False
        self._last_surprise_report = None  # 上次惊喜评估报告
        self._last_case_analysis = None     # 上次案例分析结果
        self._last_wrong_text_cases = None  # 上次提取的错误文本案例
        self._last_structural_changes = None   # 上次结构修改提案
        # _structural_change_history 已迁移到 IterativeMemory — 不再使用 list
        self._max_self_correction_rounds = 5  # 自纠错最大轮数 (从3增加到5!)
        self._max_code_fix_rounds = 10        # 源码bug修复最大轮数 (核心新增!)
        self._consecutive_fail_count = 0      # 连续失败计数 (用于判断是否需要强制修复)

        # ---- 多角色工作流 (Planner→Researcher→Coder→Debugger) ----
        self._multi_role_enabled = self.config.enable_multi_role_workflow
        if self._multi_role_enabled:
            from .researcher import ResearcherAgent
            from .coder import CoderAgent
            
            self._researcher_agent = ResearcherAgent(
                api_url=self.config.llm_api_url,
                api_key=self.config.llm_api_key,
                model=self.config.researcher_model or self.config.llm_model,
                temperature=self.config.researcher_temperature,
                max_reflection_times=self.config.max_reflection_rounds,
                timeout=self.config.llm_timeout,
                max_retries=self.config.llm_max_retries,
                max_context_tokens=self.config.llm_max_context_tokens,
                prompt_safety_ratio=self.config.llm_prompt_safety_ratio,
                max_output_tokens=self.config.llm_max_tokens,
            )
            self._coder_agent = CoderAgent(
                api_url=self.config.llm_api_url,
                api_key=self.config.llm_api_key,
                model=self.config.coder_model or self.config.llm_model,
                temperature=self.config.coder_temperature,
                max_reflection_times=self.config.max_reflection_rounds,
                timeout=self.config.llm_timeout,
                max_retries=self.config.llm_max_retries,
                max_context_tokens=self.config.llm_max_context_tokens,
                prompt_safety_ratio=self.config.llm_prompt_safety_ratio,
                max_output_tokens=self.config.llm_max_tokens,
            )
            # Debugger 使用独立 LLM 调用 (温度更低, 更精确)
            self._debugger_llm = LLMClient(
                api_url=self.config.llm_api_url,
                api_key=self.config.llm_api_key,
                model=self.config.debugger_model or self.config.llm_model,
                timeout=self.config.llm_timeout,
                max_retries=self.config.llm_max_retries,
                max_context_tokens=self.config.llm_max_context_tokens,
                prompt_safety_ratio=self.config.llm_prompt_safety_ratio,
                max_output_tokens=self.config.llm_max_tokens,
            )
            logger.info("Multi-role workflow enabled: Planner→Researcher→Coder→Debugger")

        logger.info("RecSelfEvolveAgent initialized")

    def _create_adapter(self) -> SeqRecAdapter:
        """根据配置创建项目适配器"""
        extra_args = dict(self.config.extra_args)
        if self.config.data_dir is not None:
            extra_args["data_dir"] = os.path.abspath(os.path.expanduser(self.config.data_dir))
        return create_adapter(
            project_root=self.config.project_root,
            script_name=self.config.script_name,
            data_name=self.config.data_name,
            backbone=self.config.backbone,
            gpu_id=self.config.gpu_id,
            output_dir=self.config.output_dir,
            extra_args=extra_args,
            require_structured_result=self.config.require_structured_result,
        )

    def _load_item_text_map(self) -> dict:
        """加载物品 ID → 元数据映射 (id_meta_data.json 格式: nested dict with title/categories/description)"""
        # 优先使用用户指定的路径
        map_path = self.config.item_text_map_path
        if map_path and os.path.exists(map_path):
            with open(map_path, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
            logger.info(f"Loaded item text map: {len(mapping)} items from {map_path}")
            return mapping
        # 查找默认路径: Recmodel/data/id_meta_data.json
        default_paths = [
            os.path.join(self.config.project_root, 'data', 'id_meta_data.json'),
            os.path.join(self.config.project_root, 'Recmodel', 'data', 'id_meta_data.json'),
        ]
        for path in default_paths:
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    mapping = json.load(f)
                logger.info(f"Loaded item text map: {len(mapping)} items from {path}")
                return mapping
        logger.info("No id_meta_data.json found, will use item IDs as fallback")
        return {}

    # ════════════════════════════════════════
    # 主入口
    # ════════════════════════════════════════

    def evolve(self, max_iterations: Optional[int] = None) -> dict:
        """Run experiments with immutable parent states and measured acceptance."""
        from .workflow import EvolutionWorkflow
        return EvolutionWorkflow(self).evolve(max_iterations)

    def _phase_preflight_check(self) -> dict:
        """
        预检: 在训练前检查源码文件是否语法正确
        
        这是最关键的改进之一 — 在每次训练前先检查源码是否有语法错误,
        如果有就先修复, 避免浪费训练时间在明知有 bug 的代码上!
        
        Returns:
            {
                "status": "PASS" | "FAIL",
                "errors": [dict],  # 发现的语法错误
                "files_checked": [str],
            }
        """
        logger.info("Running preflight check...")
        print(f"  🔍 Preflight check: validating source code...")
        
        source_files = list(self.adapter.SOURCE_FILE_MAP.keys())
        result = self.trainer.preflight_check(source_files)
        
        if result["status"] == "PASS":
            print(f"  ✓ Preflight check passed — source code OK")
        else:
            print(f"  ✗ Preflight check FAILED — {len(result['errors'])} issues found")
        
        return result

    # ════════════════════════════════════════════════════════
    # 通用: 纠错阶段的查询模式 (核心新增!)
    # ════════════════════════════════════════════════════════
    #
    # 让纠错过程也用 query 模式, 不再塞全部源码+截断!
    # 所有纠错方法 (_preflight_fix, _fix_code_error, etc.) 共用此方法
    #

    def _fix_with_query_mode(
        self,
        phase1_prompt_template: str,
        phase2_prompt_template: str,
        final_prompt_template: str,
        phase1_prompt_kwargs: dict,
        phase2_extra_kwargs: dict = None,
        final_extra_kwargs: dict = None,
        system_prompt: str = None,
        temperature: float = 0.2,
        max_query_rounds: int = 3,
    ) -> Optional[dict]:
        """Run a query task with stable instructions and bounded exact evidence."""
        from .query_context import QueryContext

        system_prompt = system_prompt or (
            "你是一位 Python 代码调试专家。依据真实错误和精确源码提出修复；"
            "SEARCH/REPLACE 的 search 必须来自当前保留的源码证据。"
        )
        phase2_extra_kwargs = phase2_extra_kwargs or {}
        final_extra_kwargs = final_extra_kwargs or {}
        context = QueryContext(self.config)
        kwargs = dict(phase1_prompt_kwargs)
        kwargs["queried_code"] = "精确源码见本次请求下方的已保留证据。"
        fixed_request = phase1_prompt_template.format(**kwargs)
        fixed_request += "\n\n## 当前实际配置\n" + json.dumps(
            self.adapter.base_args, ensure_ascii=False, default=str
        )
        rollback = self.iter_memory.build_rollback_aware_context()
        if rollback and rollback not in fixed_request:
            fixed_request += "\n" + rollback
        fixed_request += (
            "\n\n## 提案边界\n如果证据不足或问题无法在当前任务修复，"
            "返回 phase=proposal、not_fixable=true、diagnosis_tags 和具体 explanation；"
            "不要猜测代码或强行提出修改。not_fixable 是布尔值，diagnosis_tags 是字符串数组。"
        )
        observation = reasoning = direction = ""
        max_query_rounds = max(1, int(max_query_rounds))
        for round_idx in range(max_query_rounds + 1):
            final_round = round_idx == max_query_rounds

            def build_prompt(evidence):
                if final_round:
                    values = dict(final_extra_kwargs)
                    values.update(
                        all_queried_code=evidence, observation_summary=observation,
                        reasoning_summary=reasoning,
                        current_hidden_size=self.adapter.base_args.get("hidden_size", 64),
                    )
                    stage = final_prompt_template.format(**values)
                elif round_idx:
                    values = dict(phase2_extra_kwargs)
                    values.update(query_results=evidence, previous_observation=observation,
                                  previous_analysis_direction=direction or "待确认")
                    stage = phase2_prompt_template.format(**values)
                else:
                    stage = "## 已保留的查询证据\n" + evidence
                return fixed_request + "\n\n" + stage

            prompt = context.fit_prompt(system_prompt, build_prompt)
            if prompt is None:
                return context.unavailable("任务说明、错误和配置已超过上下文预算，请缩小任务或增加上下文窗口。")
            response = self.llm.chat(
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": prompt}],
                temperature=temperature, max_tokens=self.config.llm_max_tokens,
            )
            if not response:
                return None
            try:
                parsed = self._parse_query_response(response)
            except (TypeError, ValueError, AttributeError):
                parsed = None
            if not isinstance(parsed, dict):
                context.feedback = "响应不是有效 JSON 对象，请按完整查询或提案结构重新输出。"
                continue
            observation = str(parsed.get("observation", observation))[:1500]
            reasoning = str(parsed.get("reasoning", reasoning))[:1500]
            direction = str(parsed.get("analysis_direction", direction))[:1000]
            if parsed.get("phase") == "proposal":
                # Use one parser so validation and diagnostic metadata survive every path.
                proposal = self._parse_proposal_response(json.dumps(parsed, ensure_ascii=False))
                if proposal is not None:
                    proposal.update(
                        _query_mode_used=True, _query_rounds=round_idx + 1,
                        _queried_code_chars=context._evidence_chars(), _raw_response=response,
                    )
                    return proposal
                context.feedback = "提案字段无效，请修正类型后重新输出。"
            elif parsed.get("phase") == "query" and not final_round:
                context.execute(self._code_query_tool, parsed.get("queries"))
            else:
                context.feedback = "请输出 phase=query 或 phase=proposal 的有效对象。"
        return context.unavailable("查询轮数已耗尽，未收到可验证的提案；保留当前代码和配置。")

    def _preflight_fix_and_retry(self, preflight_result: dict, iteration: int) -> Optional[dict]:
        """
        预检修复: 当源码有语法错误时, 让 LLM 修复并验证
        
        Args:
            preflight_result: 预检结果 (包含语法错误详情)
            iteration: 当前迭代轮次
            
        Returns:
            Dict: 修复后的训练结果 (如果修复成功且训练通过)
            None: 修复失败
        """
        errors = preflight_result.get("errors", [])
        if not errors:
            return None
        
        max_fix_rounds = self._max_self_correction_rounds
        
        for round_idx in range(1, max_fix_rounds + 1):
            print(f"\n  🔁 预检修复第 {round_idx}/{max_fix_rounds} 轮")
            
            # ── 构建错误详情 ──
            errors_detail = ""
            for err in errors:
                errors_detail += f"\n### 错误: {err.get('file', '?')}\n"
                errors_detail += f"- **错误类型**: {err.get('error_type', 'SyntaxError')}\n"
                errors_detail += f"- **行号**: {err.get('line', '?')}\n"
                errors_detail += f"- **错误消息**: {err.get('error_message', '')[:300]}\n"
                if err.get('text'):
                    errors_detail += f"- **出错行代码**: {err.get('text', '')[:100]}\n"
            
            # ── 根据 query 模式选择不同的修复流程 ──
            if self._code_query_enabled:
                fix_proposal = self._fix_with_query_mode(
                    phase1_prompt_template=QUERY_BASED_PREFLIGHT_FIX_PROMPT,
                    phase2_prompt_template=QUERY_BASED_FIX_PHASE2_PROMPT,
                    final_prompt_template=QUERY_BASED_FIX_FINAL_PROMPT,
                    phase1_prompt_kwargs={
                        "_preflight_errors": errors_detail,
                        "code_index": self._code_query_tool.build_code_index(),
                        "queried_code": "(暂无 — 这是第一轮, 请提出你想查询的代码)",
                        "rollback_warning": "",
                    },
                    phase2_extra_kwargs={
                        "_error_type": "SyntaxError",
                        "_error_message": errors_detail[:500],
                    },
                    final_extra_kwargs={
                        "_error_type": "SyntaxError",
                        "_error_message": errors_detail[:500],
                    },
                    system_prompt="你是一位 Python 语法修复专家。你可以通过代码查询工具按需获取源码详情, 然后基于精确的代码提出修复方案。修复后的代码必须语法正确, 不能有省略号或占位符。⚠ 重要: 如果你想修改代码, 请先查询要修改的代码, 确保 SEARCH/REPLACE 的 search 文本与源码完全匹配!",
                    temperature=0.2,
                    max_query_rounds=3,  # 语法修复通常简单, 只允许3轮查询
                )
            else:
                # ── 传统模式: 塞全部源码 ──
                source_code_ctx = self.adapter.build_source_code_context(
                    include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
                    max_total_chars=15000,
                )
                
                prompt = PREFLIGHT_FIX_PROMPT.format(
                    _preflight_errors=errors_detail,
                    _current_source_code=source_code_ctx,
                )
                
                response = self.llm.chat(
                    messages=[
                        {"role": "system", "content": (
                            "你是一位 Python 语法修复专家。"
                            "你需要修复模型源码中的语法错误, 确保代码可以正常运行。"
                            "修复后的代码必须语法正确, 不能有省略号或占位符。"
                        )},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                    max_tokens=self.config.llm_max_tokens,
                )
                
                if response is None:
                    print(f"     ✗ LLM 调用失败")
                    continue
                
                fix_proposal = self._parse_proposal_response(response)
            
            if fix_proposal is None:
                print(f"     ✗ 无法解析 LLM 修复方案")
                continue
            
            structural_fixes = fix_proposal.get("structural_changes", [])
            if not structural_fixes:
                print(f"     ⚠ LLM 没有给出结构修改方案")
                continue
            
            # ── 应用修复 ──
            fix_result = self.struct_applier.apply_structural_changes(structural_fixes)
            
            if fix_result["status"] in ("SUCCESS", "PARTIAL_SUCCESS"):
                print(f"     ✓ 语法修复已应用!")
                
                # ── 重新预检 ──
                new_preflight = self.trainer.preflight_check(
                    list(self.adapter.SOURCE_FILE_MAP.keys())
                )
                
                if new_preflight["status"] == "PASS":
                    print(f"     ✓ 修复后预检通过! 可以开始训练")
                    
                    # ── 尝试训练验证 ──
                    train_result = self.trainer.run()
                    if train_result["status"] == "SUCCESS":
                        print(f"     ✓ 修复后训练成功!")
                        self.journal.record({
                            "iteration": iteration,
                            "status": "PREFLIGHT_FIX_SUCCESS",
                            "self_correction_round": round_idx,
                            "errors_fixed": errors,
                        })
                        return train_result
                    else:
                        # 修复语法后训练仍然失败 → 可能还有其他错误
                        # 交给后续的 run-verify-fix-retry 处理
                        print(f"     ✓ 语法修复成功, 但训练仍失败: {train_result.get('error', '')[:80]}")
                        print(f"     (将在训练阶段继续自纠错)")
                        self.journal.record({
                            "iteration": iteration,
                            "status": "PREFLIGHT_FIX_BUT_TRAIN_FAILED",
                            "self_correction_round": round_idx,
                            "errors_fixed": errors,
                            "train_error": train_result.get("error", "")[:200],
                        })
                        return train_result  # 返回训练结果, 让后续 run-verify-fix-retry 处理
                
                else:
                    # 修复后还有语法错误 → 继续下一轮修复
                    print(f"     ✗ 修复后仍有语法错误: {len(new_preflight['errors'])} issues")
                    errors = new_preflight["errors"]
                    # 回滚这次修复
                    self.struct_applier.rollback_last_changes()
                    # 刷新 query 缓存 (源码已回滚)
                    if self._code_query_enabled:
                        self._code_query_tool.refresh_cache()
                    continue
            
            elif fix_result["status"] == "ROLLBACK":
                print(f"     ↩ 语法修复被回滚: {fix_result.get('rollback_reason', '')[:80]}")
                if self._code_query_enabled:
                    self._code_query_tool.refresh_cache()
                continue
            
            else:
                print(f"     ✗ 语法修复全部失败")
                continue
        
        print(f"\n  ✗ 预检修复: 所有 {max_fix_rounds} 轮均失败")
        return None

    def _phase_run_verify_fix_retry(
        self, iteration: int, param_overrides: Optional[dict] = None,
        phase_name: str = "baseline", structural_changes: list = None,
        struct_result: dict = None, metrics_before: dict = None,
    ) -> dict:
        """Repair a failed run transactionally, preserving effective parameters."""
        if self.config.agent_runtime == "autonomous":
            from .engineering_agent import run_autonomous_training
            return run_autonomous_training(self, iteration, param_overrides, phase_name,
                                           structural_changes=structural_changes,
                                           struct_result=struct_result, metrics_before=metrics_before)
        from .repair import run_repair_loop
        return run_repair_loop(self, iteration, param_overrides, phase_name,
                               structural_changes, struct_result, metrics_before)

    def _fix_code_error(self, iteration: int, train_error: dict, 
                        phase_name: str, round_idx: int,
                        param_overrides: Optional[dict] = None) -> dict:
        """
        修复 CODE_ERROR: 源码中有 bug (语法错误、运行时错误、维度不匹配等)
        
        让 LLM 根据 traceback 信息直接修改源码文件, 然后重新训练验证。
        当 enable_code_query=True 时, 使用查询模式让 LLM 按需获取出错代码。
        
        Returns:
            {
                "action": "code_fixed_and_retrained" | "code_fixed_but_retrain_failed" | "code_fix_failed" | "skip",
                ...其他字段同 train_result 格式
            }
        """
        # ── 构建 traceback 详情 ──
        tb_details = train_error.get("traceback_details", {})
        traceback_text = tb_details.get("traceback_text", "")
        error_type = tb_details.get("error_type", train_error.get("error_category", "UNKNOWN"))
        error_message = tb_details.get("error_message", train_error.get("error", ""))
        files = tb_details.get("files", [])
        line_numbers = tb_details.get("line_numbers", [])
        offending_snippets = tb_details.get("offending_code_snippets", [])
        
        # 构建结构化的 traceback 展示
        tb_display = ""
        if traceback_text:
            tb_display += f"\n### 完整 Traceback:\n```\n{traceback_text[:2000]}\n```"
        if files:
            tb_display += f"\n### 出错文件和行号:"
            for f, l in zip(files, line_numbers):
                tb_display += f"\n- **文件**: `{f}` @ **行 {l}**"
        if offending_snippets:
            tb_display += f"\n### 出错代码片段:"
            for snippet in offending_snippets:
                tb_display += f"\n```python\n{snippet}\n```"
        if not tb_display:
            tb_display = f"\n### 错误信息:\n```\n{train_error.get('error', '')[:1500]}\n```"
        
        # ── 根据 query 模式选择不同的修复流程 ──
        if self._code_query_enabled:
            # ── 查询模式: LLM 按需获取出错代码 (核心新增!) ──
            fix_proposal = self._fix_with_query_mode(
                phase1_prompt_template=QUERY_BASED_FIX_PHASE1_PROMPT,
                phase2_prompt_template=QUERY_BASED_FIX_PHASE2_PROMPT,
                final_prompt_template=QUERY_BASED_FIX_FINAL_PROMPT,
                phase1_prompt_kwargs={
                    "_error_type": error_type,
                    "_error_category": train_error.get("error_category", "CODE_ERROR"),
                    "_error_message": error_message[:2000],
                    "_traceback_details": tb_display,
                    "code_index": self._code_query_tool.build_code_index(),
                    "queried_code": "(暂无 — 这是第一轮, 请提出你想查询的代码)",
                    "rollback_warning": self.iter_memory.build_rollback_aware_context(),
                    "current_hidden_size": self.adapter.base_args.get("hidden_size", 64),
                },
                phase2_extra_kwargs={
                    "_error_type": error_type,
                    "_error_message": error_message[:500],
                },
                final_extra_kwargs={
                    "_error_type": error_type,
                    "_error_message": error_message[:500],
                },
                system_prompt=(
                    "你是一位 Python 代码调试专家，擅长从 traceback 信息中精准定位 bug 并修复。"
                    "你可以通过代码查询工具按需获取源码详情, 然后基于精确的代码提出修复方案。"
                    "修正后的代码必须: 1)语法正确 2)维度与 hidden_size 对齐 "
                    "3)import完整 4)与现有代码兼容 5)是可执行的完整代码，无省略号。"
                    "⚠ 重要: 你必须根据 traceback 信息精准定位, 不要猜测! "
                    "如果你想修改代码, 请先查询要修改的代码, 确保 SEARCH/REPLACE 的 search 文本与源码完全匹配!"
                ),
                temperature=0.2,
                max_query_rounds=3,
            )
            
            if fix_proposal is None:
                return {"action": "code_fix_failed", "error": "Query mode LLM call failed or unparseable"}
            
            # 尝试用 LLMFixer 修复格式 (如果 query 模式返回的不标准)
            if not fix_proposal.get("structural_changes") and not fix_proposal.get("param_changes"):
                # 可能 query 模式的输出格式有小问题
                # 检查是否有原始的顶层 "edits" 被 _parse_query_response 遗漏
                print(f"     ⚠ Query mode returned no fixes, trying format fix...")
                print(f"       Available keys in fix_proposal: {list(fix_proposal.keys())}")
                # 尝试直接把整个 proposal 当作 _parse_proposal_response 解析
                raw_response = fix_proposal.get("_raw_response", "")
                if raw_response:
                    print(f"       Trying _parse_proposal_response on raw response...")
                    fallback_proposal = self._parse_proposal_response(raw_response)
                    if fallback_proposal and (fallback_proposal.get("structural_changes") or fallback_proposal.get("param_changes")):
                        print(f"       ✓ Fallback parse succeeded!")
                        fix_proposal = fallback_proposal
        
        else:
            # ── 传统模式: 塞全部源码 ──
            source_code_ctx = self.adapter.build_source_code_context(
                include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
                max_total_chars=15000,
                iterative_memory=self.iter_memory,
            )
            
            # ── 构建 CODE_FIX_PROMPT ──
            prompt = CODE_FIX_PROMPT.format(
                _error_type=error_type,
                _error_category=train_error.get("error_category", "CODE_ERROR"),
                _error_message=error_message[:2000],
                _traceback_details=tb_display,
                _offending_code_snippets="\n".join(offending_snippets) if offending_snippets else "(未提取到出错代码片段)",
                _current_source_code=source_code_ctx,
                current_hidden_size=self.adapter.base_args.get("hidden_size", 64),
            )
            
            # ── 添加回滚黑名单 ──
            rollback_warning = self.iter_memory.build_rollback_aware_context()
            if rollback_warning:
                prompt += rollback_warning
            
            # ── 调用 LLM ──
            logger.info(f"Code fix round {round_idx}: sending traceback to LLM")
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "你是一位 Python 代码调试专家，擅长从 traceback 信息中精准定位 bug 并修复。"
                        "你需要根据 traceback 的文件名和行号定位出错的代码，然后给出修正后的完整代码。"
                        "修正后的代码必须: 1)语法正确 2)维度与 hidden_size 对齐 "
                        "3)import完整 4)与现有代码兼容 5)是可执行的完整代码，无省略号。"
                        "特别注意: 你必须根据 traceback 信息精准定位, 不要猜测!"
                    )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,  # 代码修复用极低温度
                max_tokens=self.config.llm_max_tokens,
            )
            
            if response is None:
                return {"action": "code_fix_failed", "error": "LLM call failed"}
            
            # ── 解析修复方案 ──
            fix_proposal = self._parse_proposal_response(response)
            if fix_proposal is None:
                print(f"     ✗ 无法解析 LLM 代码修复方案")
                # 尝试用 LLMFixer 修复格式
                fixed_response = self.fixer.fix_format(response, "无法从回复中提取有效JSON")
                fix_proposal = self._parse_proposal_response(fixed_response)
                if fix_proposal is None:
                    return {"action": "code_fix_failed", "error": "Cannot parse fix proposal"}
        
        structural_fixes = fix_proposal.get("structural_changes", [])
        param_fixes = fix_proposal.get("param_changes", {})
        fix_explanation = fix_proposal.get("explanation", "")
        
        print(f"     💡 修复诊断: {fix_explanation}")
        if structural_fixes:
            print(f"     🏗️ 源码修复: {len(structural_fixes)} 处修改")
            for sc in structural_fixes:
                print(f"       → [{sc.get('target_file', '?')}] "
                      f"{sc.get('target_class_or_function', '?')}: "
                      f"{sc.get('description', '?')}")
        if param_fixes:
            print(f"     🔧 参数修复: {json.dumps(param_fixes, ensure_ascii=False)}")
        
        if not structural_fixes and not param_fixes:
            print(f"     ⚠ LLM 没有给出任何修复方案")
            return {"action": "code_fix_failed", "error": "No fixes proposed"}
        
        # ── 应用源码修复 ──
        # ── BUG FIX #4: 收集结构应用器的内部诊断信息 ──
        apply_diagnostics = []  # 收集每个 change 的诊断信息
        if structural_fixes:
            apply_result = self.struct_applier.apply_structural_changes(structural_fixes)
           
            # ── 收集诊断信息 ──
            for applied_entry in apply_result.get("applied_changes", []):
                diag = applied_entry.get("result", {}).get("diagnostics", {})
                if diag:
                    apply_diagnostics.append(diag)
            for failed_entry in apply_result.get("failed_changes", []):
                diag = failed_entry.get("error", "")
                apply_diagnostics.append({"failure": diag})

            if apply_result["status"] == "ROLLBACK":
                rollback_reason = apply_result.get("rollback_reason", "")
                validation_errors = apply_result.get("validation_results", {}).get("errors", [])
                
                # ── BUG FIX #4: 回滚原因中包含结构应用器的内部诊断 ──
                detailed_reason = f"Code fix round {round_idx} rolled back: {rollback_reason}"
                if apply_diagnostics:
                    diag_summary = " | ".join([
                        f"{d.get('target_name', '?')}: method={d.get('replacement_method', '?')}, "
                        f"reason={d.get('failure_reason', d.get('failure', '?'))}"
                        for d in apply_diagnostics[:3]
                    ])
                    detailed_reason += f" | Diagnostics: {diag_summary}"
                if validation_errors:
                    detailed_reason += f" | Validation errors: {'; '.join(validation_errors)}"
                
                print(f"     ↩ 代码修复被回滚: {rollback_reason}")
                # 记录到 IterativeMemory — 包含详细诊断!
                self.iter_memory.record_rollback(
                    iteration=iteration,
                    reason=detailed_reason,
                )
                return {"action": "code_fix_failed",
                        "error": apply_result.get("rollback_reason", "validation failed"),
                        "apply_diagnostics": apply_diagnostics}
            
            elif apply_result["status"] in ("SUCCESS", "PARTIAL_SUCCESS"):
                print(f"     ✓ 源码修复已应用!")
                # 记录修改到 IterativeMemory
                self.iter_memory.record_modification(
                    iteration=iteration,
                    structural_changes=structural_fixes,
                    apply_result=apply_result,
                    metrics_before=None,
                    metrics_after=None,  # 还没训练, 不知道效果
                    note=f"Code fix round {round_idx} for {phase_name}",
                )
            
            elif apply_result["status"] == "ALL_FAILED":
                print(f"     ✗ 所有源码修复都失败")
                return {"action": "code_fix_failed", "error": "All structural fixes failed"}
        
        # ── 重新训练验证 ──
        print(f"     🔄 修复后重新训练验证...")
        
        # 合并参数修复
        combined_params = {}
        if param_overrides:
            combined_params.update(param_overrides)
        if param_fixes:
            validated_fixes = self._validate_param_changes(param_fixes)
            if validated_fixes:
                combined_params.update(validated_fixes)
        
        retrain_result = self.trainer.run(
            param_overrides=combined_params if combined_params else None,
        )
        
        if retrain_result["status"] == "SUCCESS":
            # 修复成功! 返回训练结果
            retrain_result["action"] = "code_fixed_and_retrained"
            retrain_result["fix_explanation"] = fix_explanation
            retrain_result["structural_fixes"] = structural_fixes
            retrain_result["param_fixes"] = param_fixes
            
            self.journal.record({
                "iteration": iteration,
                "status": f"CODE_FIX_SUCCESS_{phase_name}",
                "self_correction_round": round_idx,
                "fix_explanation": fix_explanation,
                "structural_fixes_summary": json.dumps(structural_fixes, ensure_ascii=False),
                "retrain_metrics": retrain_result.get("metrics", {}),
            })
            
            return retrain_result
        
        else:
            # 修复后训练仍然失败 → 用新错误信息继续自纠错
            print(f"     ✗ 修复后重训仍失败: {retrain_result.get('error', '')}")
            print(f"     新错误分类: {retrain_result.get('error_category', 'UNKNOWN')}")
            
            # 如果新错误也是 CODE_ERROR → 可能需要修复不同的 bug
            # 如果新错误是 CONFIG_ERROR → 切换到参数修复策略
            
            retrain_result["action"] = "code_fixed_but_retrain_failed"
            retrain_result["fix_explanation"] = fix_explanation
            
            self.journal.record({
                "iteration": iteration,
                "status": f"CODE_FIX_BUT_RETRAIN_FAILED_{phase_name}",
                "self_correction_round": round_idx,
                "fix_explanation": fix_explanation,
                "retrain_error": retrain_result.get("error", ""),
                "retrain_error_category": retrain_result.get("error_category", ""),
            })
            
            return retrain_result

    def _fix_code_error_with_class_replacement(
        self, iteration: int, train_error: dict,
        phase_name: str, round_idx: int,
        param_overrides: Optional[dict] = None) -> dict:
        """
        BUG FIX #6: 策略适应 — 用 replace_class 代替 replace_function
        
        当连续多轮 replace_function 失败时 (通常是因为 structure_applier
        无法找到目标方法), 切换到 replace_class 策略, 直接替换整个类定义。
        这绕过了方法级定位的困难。
        """
        print(f"  🏗️ 策略切换: 用 replace_class 替代 replace_function")
        
        tb_details = train_error.get("traceback_details", {})
        error_message = tb_details.get("error_message", train_error.get("error", ""))
        traceback_text = tb_details.get("traceback_text", "")
        error_type = tb_details.get("error_type", "CODE_ERROR")
        
        # ── 根据 query 模式选择不同的修复流程 ──
        if self._code_query_enabled:
            fix_proposal = self._fix_with_query_mode(
                phase1_prompt_template=QUERY_BASED_FIX_PHASE1_PROMPT,
                phase2_prompt_template=QUERY_BASED_FIX_PHASE2_PROMPT,
                final_prompt_template=QUERY_BASED_FIX_FINAL_PROMPT,
                phase1_prompt_kwargs={
                    "_error_type": error_type,
                    "_error_category": "CODE_ERROR",
                    "_error_message": error_message[:2000],
                    "_traceback_details": f"\n### Traceback:\n```\n{traceback_text[:2000]}\n```",
                    "code_index": self._code_query_tool.build_code_index(),
                    "queried_code": "(暂无 — 这是第一轮, 请提出你想查询的代码)",
                    "rollback_warning": self.iter_memory.build_rollback_aware_context(),
                    "current_hidden_size": self.adapter.base_args.get("hidden_size", 64),
                },
                phase2_extra_kwargs={
                    "_error_type": error_type,
                    "_error_message": error_message[:500],
                },
                final_extra_kwargs={
                    "_error_type": error_type,
                    "_error_message": error_message[:500],
                },
                system_prompt=(
                    "你是一位 Python 代码调试专家。"
                    "连续多轮尝试替换单个方法失败, 现在需要你输出完整的类定义代码。"
                    "你可以通过代码查询工具按需获取源码详情, 然后基于精确的代码提出修复方案。"
                    "你必须输出包含类头 (class XXX(nn.Module):) 和所有方法的完整代码。"
                    "代码必须语法正确、维度对齐、import完整、与现有代码兼容。"
                    "⚠ 重要: 先查询你要修改的类代码, 确保 SEARCH/REPLACE 的 search 文本与源码完全匹配!"
                ),
                temperature=0.2,
                max_query_rounds=3,
            )
            
            if fix_proposal is None:
                return {"action": "code_fix_failed", "error": "Query mode LLM call failed or unparseable"}
        else:
            # ── 传统模式: 塞全部源码 ──
            source_code_ctx = self.adapter.build_source_code_context(
                include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
                max_total_chars=15000,
                iterative_memory=self.iter_memory,
            )
            
            # 构建 prompt — 明确告知 LLM 输出完整的 class 定义
            prompt = CODE_FIX_PROMPT.format(
                _error_type=error_type,
                _error_category="CODE_ERROR",
                _error_message=error_message[:2000],
                _traceback_details=f"\n### Traceback:\n```\n{traceback_text[:2000]}\n```",
                _offending_code_snippets="\n".join(tb_details.get("offending_code_snippets", [])) or "(未提取到)",
                _current_source_code=source_code_ctx,
                current_hidden_size=self.adapter.base_args.get("hidden_size", 64),
            )
            
            rollback_warning = self.iter_memory.build_rollback_aware_context()
            if rollback_warning:
                prompt += rollback_warning
            
            # 明确告知 LLM: 使用 SEARCH/REPLACE 格式, 输出完整的类定义
            prompt += (
                "\n\n### ⚠ 重要修改: 请使用 SEARCH/REPLACE 格式, 输出完整类定义!"
                "\n之前的修改策略连续失败, 因为代码定位困难。"
                "\n这次请**使用 SEARCH/REPLACE 格式**, search 部分写出原始的完整类定义代码, "
                "\nreplace 部分写出修改后的完整类定义代码。"
                "\n确保类定义中的所有方法都完整、语法正确、无省略号。"
            )
            
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "你是一位 Python 代码调试专家。"
                        "连续多轮尝试替换单个方法失败, 现在需要你输出完整的类定义代码。"
                        "你必须输出包含类头 (class XXX(nn.Module):) 和所有方法的完整代码。"
                        "代码必须语法正确、维度对齐、import完整、与现有代码兼容。"
                    )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=self.config.llm_max_tokens,
            )
            
            if response is None:
                return {"action": "code_fix_failed", "error": "LLM call failed"}
            
            fix_proposal = self._parse_proposal_response(response)
            if fix_proposal is None:
                return {"action": "code_fix_failed", "error": "Cannot parse fix proposal"}
        
        structural_fixes = fix_proposal.get("structural_changes", [])
        fix_explanation = fix_proposal.get("explanation", "")
        
        # 强制将所有 fix 的 insert_position 设置为 replace_class
        for sc in structural_fixes:
            target_name = sc.get("target_class_or_function", "")
            if "." in target_name:
                # "SelfAttention.__init__" → 只取类名部分用于 replace_class
                sc["target_class_or_function"] = target_name.split(".", 1)[0]
            sc["insert_position"] = "replace_class"
        
        print(f"     💡 策略切换修复: {fix_explanation[:150]}")
        print(f"     🏗️ 使用 replace_class 策略: {len(structural_fixes)} 处修改")
        for sc in structural_fixes:
            print(f"       → [{sc.get('target_file', '?')}] "
                  f"{sc.get('target_class_or_function', '?')}: "
                  f"{sc.get('description', '?')[:60]}...")
        
        if not structural_fixes:
            return {"action": "code_fix_failed", "error": "No fixes proposed"}
        
        apply_result = self.struct_applier.apply_structural_changes(structural_fixes)
        
        if apply_result["status"] == "ROLLBACK":
            print(f"     ↩ replace_class 策略也被回滚: {apply_result.get('rollback_reason', '')[:100]}")
            self.iter_memory.record_rollback(
                iteration=iteration,
                reason=f"replace_class strategy round {round_idx} rolled back: {apply_result.get('rollback_reason', '')[:200]}",
            )
            return {"action": "code_fix_failed", "error": apply_result.get("rollback_reason", "")}
        
        elif apply_result["status"] in ("SUCCESS", "PARTIAL_SUCCESS"):
            print(f"     ✓ replace_class 策略修复已应用!")
        
        elif apply_result["status"] == "ALL_FAILED":
            return {"action": "code_fix_failed", "error": "replace_class: All fixes failed"}
        
        # 重新训练验证
        retrain_result = self.trainer.run(param_overrides=param_overrides)
        
        if retrain_result["status"] == "SUCCESS":
            retrain_result["action"] = "code_fixed_and_retrained"
            retrain_result["fix_explanation"] = f"[replace_class策略] {fix_explanation}"
            return retrain_result
        
        retrain_result["action"] = "code_fixed_but_retrain_failed"
        retrain_result["fix_explanation"] = f"[replace_class策略] {fix_explanation}"
        return retrain_result

    def _fix_code_error_whole_file(
        self, iteration: int, train_error: dict,
        phase_name: str, round_idx: int,
        param_overrides: Optional[dict] = None) -> dict:
        """
        BUG FIX #6: 策略适应 — 整文件重写
        
        当所有其他策略都失败时, 让 LLM 输出整个文件的完整代码,
        直接替换整个文件。这是最激进但也是最可靠的方式。
        
        当 enable_code_query=True 时, 不塞截断的全部源码, 
        而是通过 read_file 查询获取出错文件的完整内容,
        并允许 LLM 查询其他相关文件来辅助理解。
        """
        print(f"  📝 策略切换: 整文件重写")
        
        tb_details = train_error.get("traceback_details", {})
        error_message = tb_details.get("error_message", train_error.get("error", ""))
        traceback_text = tb_details.get("traceback_text", "")
        
        # 从 traceback 中确定出错的是哪个文件
        error_files = tb_details.get("files", [])
        # 默认取 SOURCE_FILE_MAP 中的第一个文件
        source_keys = list(self.adapter.SOURCE_FILE_MAP.keys())
        target_file = source_keys[0] if source_keys else "modules.py"
        if error_files:
            for ef in error_files:
                # 遍历所有可修改的源码文件，匹配 traceback 中出现的文件名
                for src_key in source_keys:
                    if src_key.replace(".py", "") in ef:
                        target_file = src_key
                        break
        
        # ── 读取当前文件内容 ──
        file_path = self.struct_applier._resolve_file_path(target_file)
        if not file_path:
            return {"action": "code_fix_failed", "error": f"Cannot find {target_file}"}
        
        if self._code_query_enabled:
            # 查询模式: 通过 query 工具获取完整文件内容 (不受截断!)
            # 同时自动查询其他相关文件来辅助 LLM 理解上下文
            current_file_content = self._code_query_tool.read_file(target_file)
            if not current_file_content:
                # fallback: 直接文件读取
                with open(file_path, 'r', encoding='utf-8') as f:
                    current_file_content = f.read()
            
            # 构建轻量索引, 供 LLM 查看其他文件的结构
            code_index = self._code_query_tool.build_code_index()
            # 在 prompt 中包含索引, 让 LLM 可以决定是否需要查询其他文件
            other_files_hint = f"\n## 其他源码文件索引 (你可以查询任何文件来理解上下文)\n{code_index}\n"
        else:
            # 传统模式: 直接读取 + 塞截断的全部源码 (虽然有 current_file_content 但还塞了截断版本)
            with open(file_path, 'r', encoding='utf-8') as f:
                current_file_content = f.read()
            other_files_hint = ""
            # 传统模式塞全部源码作额外上下文 (虽然主要用 current_file_content)
            source_code_ctx = self.adapter.build_source_code_context(
                include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
                max_total_chars=15000,
                iterative_memory=self.iter_memory,
            )
        
        prompt = (
            f"训练运行失败, 错误来自**{target_file}**中的代码 bug。\n"
            f"所有之前的修复策略 (replace_function, replace_class) 都连续失败。\n"
            f"现在需要你**输出 {target_file} 的完整修复后的代码**。\n\n"
            f"## 错误信息\n```\n{error_message[:1500]}\n```\n\n"
            f"## Traceback\n```\n{traceback_text[:2000]}\n```\n\n"
            f"## 当前 {target_file} 的内容\n```python\n{current_file_content}\n```\n\n"
            f"{other_files_hint}"
            f"## 修复要求\n"
            f"输出 {target_file} 的**完整代码** (不能有任何省略号)。\n"
            f"修复上述错误, 但保持所有其他类/函数不变。\n"
            f"确保: 1)语法正确 2)import完整 3)维度与 hidden_size={self.adapter.base_args.get('hidden_size', 64)} 对齐\n"
            f"4)所有关键类仍然存在\n\n"
            f"### 输出格式\n"
            f"输出完整的 Python 代码, 不要用 JSON 包裹, 不要有省略号:\n"
            f"```python\n完整的代码...\n```\n"
        )
        
        rollback_warning = self.iter_memory.build_rollback_aware_context()
        if rollback_warning:
            prompt += rollback_warning
        
        response = self.llm.chat(
            messages=[
                {"role": "system", "content": (
                    "你是一位 Python 代码修复专家。"
                    "请输出修复后的完整文件代码, 不能有省略号。"
                    "保持所有没有 bug 的类/函数不变, 只修复出错的部分。"
                )},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=self.config.llm_max_tokens,
        )
        
        if response is None:
            return {"action": "code_fix_failed", "error": "LLM call failed"}
        
        # 提取代码 (从 ```python ... ``` 或直接提取)
        new_file_content = StructureApplier.clean_new_code(response)
        
        # 语法检查
        try:
            ast.parse(new_file_content)
        except SyntaxError as e:
            logger.warning(f"Whole-file rewrite has syntax error: line {e.lineno}: {e.msg}")
            return {"action": "code_fix_failed", "error": f"Syntax error in rewritten file: line {e.lineno}: {e.msg}"}
        
        # 关键符号检查
        missing = []
        for sym in ["class SelfAttention", "class Intermediate", "class EncoderLayer"]:
            if target_file == "modules.py" and sym not in new_file_content:
                missing.append(sym)
        if missing:
            return {"action": "code_fix_failed", "error": f"Missing critical symbols: {missing}"}
        
        # 创建快照 + 写入
        snapshot = self.struct_applier._create_local_snapshot()
        if not snapshot["ok"]:
            return {"action": "code_fix_failed", "error": "Snapshot creation failed"}
        self.struct_applier._current_snapshot_id = snapshot["snapshot_id"]
        
        # 写入文件
        shutil_copy = shutil.copy2  # 先备份
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(new_file_content)
            logger.info(f"Whole-file rewrite applied to {file_path}")
        except Exception as e:
            self.struct_applier._local_rollback(snapshot["snapshot_id"])
            return {"action": "code_fix_failed", "error": f"Cannot write file: {e}"}
        
        # 验证 (语法 + 关键符号)
        validation = self.struct_applier._validate_all_modified_files([file_path])
        if not validation["all_passed"]:
            logger.warning(f"Whole-file rewrite validation failed: {validation['errors']}")
            self.struct_applier._local_rollback(snapshot["snapshot_id"])
            return {"action": "code_fix_failed", "error": f"Validation failed: {validation['errors']}"}
        
        print(f"     ✓ 整文件重写已应用并通过验证!")
        
        # 重新训练验证
        retrain_result = self.trainer.run(param_overrides=param_overrides)
        
        if retrain_result["status"] == "SUCCESS":
            retrain_result["action"] = "code_fixed_and_retrained"
            retrain_result["fix_explanation"] = f"[整文件重写策略] Fixed {target_file}"
            return retrain_result
        
        # 重训失败 → 回滚文件
        self.struct_applier._local_rollback(snapshot["snapshot_id"])
        retrain_result["action"] = "code_fixed_but_retrain_failed"
        retrain_result["fix_explanation"] = f"[整文件重写策略] Fixed {target_file} but retrain failed"
        return retrain_result

    def _fix_config_error(self, iteration: int, train_error: dict,
                          phase_name: str, param_overrides: Optional[dict],
                          round_idx: int) -> dict:
        """
        修复 CONFIG_ERROR: 参数配置有问题 (OOM、NaN等)
        
        使用现有的 _phase_train_diagnosis_and_retry 机制, 但增加了轮数。
        """
        diagnosis_result = self._phase_train_diagnosis_and_retry(
            iteration=iteration,
            train_error=train_error,
            max_rounds=2,  # 每轮 config fix 内部最多 2 次尝试
        )
        
        if diagnosis_result and diagnosis_result["status"] == "SUCCESS":
            diagnosis_result["action"] = "config_fixed_and_retrained"
            return diagnosis_result
        
        # 诊断也失败 → 返回失败结果
        return {
            "action": "config_fix_failed",
            "status": "FAILED",
            "error": train_error.get("error", ""),
            "error_category": "CONFIG_ERROR",
        }

    def _fix_data_error(self, iteration: int, train_error: dict,
                        phase_name: str, round_idx: int) -> dict:
        """
        修复 DATA_ERROR: 数据路径或格式有问题
        
        让 LLM 诊断数据路径问题并给出修复建议。
        """
        # ── 使用 train diagnosis prompt, 但着重数据路径问题 ──
        error_msg = train_error.get("error", "")
        
        # 构建项目配置
        project_config = json.dumps(train_result.get("effective_config", self.adapter.base_args), indent=2, ensure_ascii=False)
        train_cmd = self.adapter.build_train_command()
        
        prompt = TRAIN_DIAGNOSIS_PROMPT.format(
            _error_type=f"DATA_ERROR — {train_error.get('error_category', 'DATA_ERROR')}",
            _error_message=error_msg[:2000],
            _project_config=project_config,
            _train_command=train_cmd,
        )
        
        # ── 调用 LLM ──
        response = self.llm.chat(
            messages=[
                {"role": "system", "content": (
                    "你是一位数据工程师，擅长诊断数据路径和格式问题。"
                    "请分析错误信息，判断是数据文件路径错误、文件格式错误还是配置参数错误。"
                )},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=2048,
        )
        
        if response is None:
            return {"action": "data_fix_failed", "error": "LLM call failed"}
        
        # ── 解析诊断结果 ──
        try:
            json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, re.DOTALL)
            if json_match:
                diagnosis = json.loads(json_match.group(1))
            else:
                start = response.find('{')
                end = response.rfind('}')
                if start >= 0 and end > start:
                    diagnosis = json.loads(response[start:end + 1])
                else:
                    return {"action": "data_fix_failed", "error": "Cannot parse diagnosis"}
        except json.JSONDecodeError:
            return {"action": "data_fix_failed", "error": "JSON parse error"}
        
        param_fixes = diagnosis.get("param_changes", {})
        
        if param_fixes:
            validated_fixes = self._validate_param_changes(param_fixes)
            if validated_fixes:
                print(f"     🔧 数据路径参数修复: {json.dumps(validated_fixes, ensure_ascii=False)[:200]}")
                retry_result = self.trainer.run(param_overrides=validated_fixes)
                
                if retry_result["status"] == "SUCCESS":
                    retry_result["action"] = "data_fixed_and_retrained"
                    return retry_result
                else:
                    retry_result["action"] = "data_fixed_but_retrain_failed"
                    return retry_result
        
        return {"action": "data_fix_failed", "error": "No data path fixes proposed"}

    def _rollback_all_source_changes(self):
        """
        回滚所有源码修改 — 当连续失败次数过多时, 回滚到初始状态
        
        从 IterativeMemory 的快照目录恢复第 0 轮的源码文件。
        """
        print(f"  ↩↩↩ 回滚所有源码修改到初始状态!")
        
        # 从 IterativeMemory 的快照目录恢复 iter_000 的源码
        snapshot_dir = self.iter_memory.snapshot_dir / "iter_000"
        if snapshot_dir.exists():
            for file_key in self.iter_memory.source_files:
                snapshot_path = snapshot_dir / file_key
                if snapshot_path.exists():
                    # 找到当前源码文件的实际路径
                    actual_path = self.iter_memory._find_source_file(file_key)
                    if actual_path and os.path.exists(actual_path):
                        try:
                            shutil.copy2(str(snapshot_path), actual_path)
                            logger.info(f"Restored {file_key} to initial state: {snapshot_path} → {actual_path}")
                            print(f"    ✓ {file_key} restored")
                        except Exception as e:
                            logger.warning(f"Failed to restore {file_key}: {e}")
                    else:
                        logger.warning(f"Source file not found for {file_key}")
        else:
            logger.warning("No iter_000 snapshot found for rollback")
            # 也使用 StructureApplier 的回滚作为后备
            self.struct_applier.rollback_last_changes()

    # ════════════════════════════════════════
    # 原有阶段实现 (保留)
    # ════════════════════════════════════════

    def _phase_train(self) -> dict:
        """训练阶段"""
        return self.trainer.run()

    def _phase_surprise_analysis(self, metrics: dict) -> Optional[dict]:
        """Infer on this run's train/validation data in a disposable subprocess."""
        from pathlib import Path
        import uuid

        run = getattr(self, "_current_train_result", {})
        checkpoint = run.get("checkpoint_path")
        if (run.get("status") != "SUCCESS" or not checkpoint
                or not os.path.isfile(checkpoint) or os.path.getsize(checkpoint) == 0
                or not run.get("run_id") or not run.get("log_path") or not run.get("cwd")):
            logger.info("Skipping case analysis: no verified current-run checkpoint/metadata")
            return None
        if run.get("evaluation_split") not in (None, "validation", "val", "valid"):
            logger.info("Skipping case analysis: held-out results cannot guide evolution")
            return None

        analysis_dir = Path(run["log_path"]).resolve().parent / ("analysis_" + uuid.uuid4().hex)
        try:
            analysis_dir.mkdir(parents=True, exist_ok=False)
            cwd = Path(run["cwd"]).resolve()
            effective = dict(run["effective_config"])
            request_path = analysis_dir / "request.json"
            result_path = analysis_dir / "inference.json"
            log_path = analysis_dir / "output.log"
            subset_candidates = [
                Path(self.config.log_dir) / f"surprise_validation_subset_{effective['data_name']}.json",
                cwd / "analysis_output" / f"surprise_validation_subset_{effective['data_name']}.json",
            ]
            subset = next((str(path.resolve()) for path in subset_candidates if path.is_file()), None)
            payload = {
                "run_id": run["run_id"], "cwd": str(cwd),
                "effective_config": effective,
                "execution_env": run.get("execution_env", {}),
                "checkpoint_path": str(Path(checkpoint).resolve()),
                "item_text_map": self.item_text_map, "surprise_subset_path": subset,
                "options": {
                    "num_train_subset": self.config.num_train_subset,
                    "surprise_eval_topk": self.config.surprise_eval_topk,
                    "num_wrong_case_samples": self.config.num_wrong_case_samples,
                },
            }
            request_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            env = self.trainer._build_env()
            env.update(run.get("execution_env", {}))
            env["CUDA_VISIBLE_DEVICES"] = str(
                run.get("execution_env", {}).get("CUDA_VISIBLE_DEVICES", effective.get("gpu_id", "0")))
            env["AGENT_RUN_ID"] = run["run_id"]
            command = run.get("command") or []
            interpreter = command[0] if command else getattr(self.adapter, "python_executable", sys.executable)
            worker = Path(__file__).resolve().with_name("validation_analysis.py")
            _, returncode = self.trainer._run_with_streaming(
                [interpreter, "-u", str(worker), str(request_path), str(result_path)],
                timeout=min(self.trainer.timeout, 600),
                cwd=str(cwd), env=env, log_path=log_path,
            )
            if returncode != 0 or not result_path.is_file():
                logger.warning("Validation analysis failed; evidence: %s", analysis_dir)
                return None
            inference = json.loads(result_path.read_text(encoding="utf-8"))
            if (inference.get("status") != "SUCCESS" or inference.get("run_id") != run["run_id"]
                    or inference.get("evaluation_split") != "validation"
                    or inference.get("checkpoint_path") != payload["checkpoint_path"]):
                raise ValueError("Validation analysis does not belong to the current run")
            eval_report = inference["evaluation_report"]
            wrong_text_cases = inference["wrong_text_cases"]
            if eval_report.get("test_full") is not None:
                raise ValueError("Validation analysis returned held-out test metrics")

            # Only LLM analysis remains in the control process. Model frameworks,
            # project imports and GPU state live entirely in the worker above.
            source_summary = self.adapter.build_source_code_context(
                include_files=list(self.adapter.SOURCE_FILE_MAP.keys()), max_total_chars=15000)
            case_analysis = self.case_analyzer.analyze_wrong_cases(
                text_cases=wrong_text_cases, model_config=effective,
                overall_metrics=metrics, surprise_metrics=eval_report.get("surprise_subset"),
                diagnosis=eval_report.get("diagnosis"), max_cases=30,
                source_code_summary=source_summary)
            if case_analysis:
                self.case_analyzer.save_analysis_report(
                    case_analysis, str(analysis_dir / "case_analysis.json"))
            surprise_analysis = self.case_analyzer.analyze_surprise_optimization(
                overall_metrics=metrics, surprise_metrics=eval_report.get("surprise_subset"),
                model_config=effective, diagnosis=eval_report.get("diagnosis"),
                source_code_summary=source_summary)
            combined_report = self.case_analyzer.generate_combined_report(
                case_analysis or {}, surprise_analysis or {}, eval_report)
            self.case_analyzer.save_analysis_report(
                combined_report, str(analysis_dir / "combined_analysis.json"))
            return {
                "evaluation_report": eval_report,
                "evaluation_report_summary": {
                    key: eval_report.get(key) for key in
                    ("val_full", "train_subset", "surprise_subset", "diagnosis")
                },
                "wrong_text_cases": wrong_text_cases,
                "case_analysis": case_analysis,
                "case_analysis_summary": case_analysis.get("summary", "")
                    if case_analysis and case_analysis.get("parse_success") else "",
                "surprise_analysis": surprise_analysis, "combined_report": combined_report,
                "analysis_run_id": run["run_id"], "analysis_path": str(result_path),
            }
        except Exception:
            logger.exception("Validation analysis failed; evidence: %s", analysis_dir)
            return None

    def _find_latest_checkpoint(self, project_root: str) -> Optional[str]:
        """
        查找最新的模型 checkpoint
        
        搜索策略:
        1. project_root/output/  (训练脚本默认的输出目录)
        2. project_root/         (也可能在根目录)
        3. project_root/Recmodel/output/  (如果 project_root 不是 Recmodel 本身)
        4. config.output_dir 相对路径
        
        checkpoint 文件名格式: {backbone}-{data_name}-{ckp}{timestamp}.pt
        """
        # 可能的搜索目录
        search_dirs = [
            os.path.join(project_root, self.config.output_dir),
            project_root,
            os.path.join(project_root, "output"),
            os.path.join(project_root, "output/"),
        ]
        # 如果 project_root 不是 Recmodel, 也搜索 Recmodel 子目录
        if not project_root.endswith("Recmodel"):
            search_dirs.extend([
                os.path.join(project_root, "Recmodel", self.config.output_dir),
                os.path.join(project_root, "Recmodel", "output"),
                os.path.join(project_root, "Recmodel", "output/"),
            ])
        
        # 查找 .pt 文件
        pt_files = []
        for search_dir in search_dirs:
            if not os.path.isdir(search_dir):
                continue
            for f in os.listdir(search_dir):
                if f.endswith('.pt'):
                    fpath = os.path.join(search_dir, f)
                    pt_files.append((fpath, os.path.getmtime(fpath)))
        
        if not pt_files:
            logger.warning(f"No checkpoint (.pt) found in: {search_dirs}")
            return None
        
        # 按修改时间排序，选最新的
        pt_files.sort(key=lambda x: x[1], reverse=True)
        latest = pt_files[0][0]
        logger.info(f"Found latest checkpoint: {latest}")
        return latest

    def _phase_analyze_and_propose(self, metrics: dict) -> Optional[dict]:
        """
        LLM 分析 + 提案阶段 (参数 + 结构修改)
        
        向 LLM 提供:
        - 项目上下文 (包含可修改的源码结构)
        - 模型源码 (让 LLM 看到当前代码)
        - 当前指标 + 历史日志
        - 惊喜评估结果 + 错误案例分析
        
        LLM 输出包含两类改进:
        - param_changes: 超参数修改
        - structural_changes: 模型结构修改 (代码级别的改动)
        
        Returns:
            Dict: {
                "param_changes": {...},
                "structural_changes": [...],
                "explanation": "...",
            }
            或 None (LLM 调用失败)
        """
        # 构建项目上下文 (包含结构修改信息)
        project_ctx = self.adapter.build_llm_context()

        # ── 构建模型源码上下文 (使用 IterativeMemory 的智能截断!) ──
        # 不再使用旧的截断方式，而是让 IterativeMemory 优先展示修改区域
        source_code_ctx = self.adapter.build_source_code_context(
            include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
            max_total_chars=15000,
            iterative_memory=self.iter_memory,  # 传入 IterativeMemory → 智能截断!
        )

        # 构建历史摘要（先取再限长，避免历史日志无限膨胀）
        journal_summary = self.journal.summarize(n=8)
        if self.config.llm_enable_semantic_compression:
            journal_summary = self.context_compressor.compress_text(
                journal_summary,
                chunk_chars=self.config.llm_compression_chunk_chars,
                target_chars=self.config.llm_compression_target_chars,
                section_name="journal_summary",
                profile="journal",
            )
        journal_summary = self._clip_text_by_chars(journal_summary, max_chars=4500)

        # ── 构建结构修改历史 (使用 IterativeMemory 的完整因果链!) ──
        # 不再是旧的简短 60 字描述，而是完整的修改→效果→是否回滚 的因果链
        structural_history = self.iter_memory.build_history_context_for_llm(
            current_iteration=self.current_iteration,
            current_metrics=metrics,
        )
        if self.config.llm_enable_semantic_compression:
            structural_history = self.context_compressor.compress_text(
                structural_history,
                chunk_chars=self.config.llm_compression_chunk_chars,
                target_chars=max(4200, self.config.llm_compression_target_chars),
                section_name="structural_history",
                profile="history",
            )
        structural_history = self._clip_text_by_chars(structural_history, max_chars=6000)

        # ── 构建回滚黑名单 (如果有的话，这是让 LLM 不再踩坑的关键!) ──
        rollback_warning = self.iter_memory.build_rollback_aware_context()

        # 构建惊喜评估信息 (如果有)
        surprise_info = ""
        if self._last_surprise_report:
            surprise_info = f"""
## 惊喜评估结果
```json
{json.dumps(self._last_surprise_report.get("evaluation_report_summary", {}), indent=2, ensure_ascii=False)}
```

## 诊断信息
```json
{json.dumps(self._last_surprise_report.get("evaluation_report_summary", {}).get("diagnosis", {}), indent=2, ensure_ascii=False)}
```
"""

        # 构建案例分析信息 (如果有)
        case_info = ""
        if self._last_case_analysis:
            ca = self._last_case_analysis
            if ca.get("parse_success"):
                case_info = f"""
## LLM 对错误案例的分析结论
- **错误模式**: {json.dumps(ca.get("error_patterns", {}), ensure_ascii=False)}
- **模型瓶颈**: {json.dumps(ca.get("model_bottleneck", {}), ensure_ascii=False)}
- **惊喜失败原因**: {json.dumps(ca.get("surprise_failure_reasons", {}), ensure_ascii=False)}
- **改进建议**: {json.dumps(ca.get("improvement_suggestions", []), ensure_ascii=False)[:800]}
- **总结**: {ca.get("summary", "")}
"""

        # 构建 Prompt
        prompt = MLE_ANALYSIS_PROMPT.format(
            training_log=project_ctx,
            current_metrics=json.dumps(metrics, indent=2, ensure_ascii=False),
            experiment_journal=journal_summary,
            source_code_context=source_code_ctx,
            current_hidden_size=self.adapter.base_args.get("hidden_size", 64),
        )

        # 添加源码上下文 (如果没有在 MLE_ANALYSIS_PROMPT 中包含)
        if "{source_code_context}" not in MLE_ANALYSIS_PROMPT and source_code_ctx:
            prompt += f"\n\n## 当前模型源码 (你可以直接修改)\n{source_code_ctx}"

        # 添加惊喜评估信息
        if surprise_info:
            prompt += surprise_info

        # 添加案例分析信息
        if case_info:
            prompt += case_info

        # 添加结构修改历史 (由 IterativeMemory 生成 — 完整因果链!)
        if structural_history:
            prompt += structural_history

        # 添加回滚黑名单警告 (让 LLM 不再踩坑!)
        if rollback_warning:
            prompt += rollback_warning

        strategy_instruction = self._get_strategy_instruction()
        if strategy_instruction:
            prompt += f"\n\n## 当前探索策略\n{strategy_instruction}"

        # 调用 LLM
        response = self.llm.chat(
            messages=[
                {"role": "system", "content": (
                    "你是一位推荐系统算法研究员，擅长从实验现象中观察、推理并提出改进方案。"
                    "你可以自由选择改进方式 — 调参、改代码、或两者结合 — 只要有充分的实验依据。"
                    "如果你提出代码修改，必须是可执行的完整 Python 代码，不能有省略号或占位符。"
                )},
                {"role": "user", "content": prompt},
            ],
            temperature=self._get_temperature(),
            max_tokens=self.config.llm_max_tokens,
        )

        if response is None:
            logger.error("LLM analysis failed - no response")
            return None

        # 解析 LLM 的回复为结构化数据
        return self._parse_proposal_response(response)

    # ════════════════════════════════════════
    # 代码查询模式: LLM 按需获取代码, 而不是塞全部源码
    # ════════════════════════════════════════

    def _phase_query_based_analyze_and_propose(self, metrics: dict) -> Optional[dict]:
        """Analyze with the same persistent, bounded query context as repairs."""
        journal_summary = self.journal.summarize(n=8)
        history = self.iter_memory.build_history_context_for_llm(
            current_iteration=self.current_iteration, current_metrics=metrics,
        )
        if self.config.llm_enable_semantic_compression:
            journal_summary = self.context_compressor.compress_text(
                journal_summary, chunk_chars=self.config.llm_compression_chunk_chars,
                target_chars=self.config.llm_compression_target_chars,
                section_name="journal_summary", profile="journal",
            )
            history = self.context_compressor.compress_text(
                history, chunk_chars=self.config.llm_compression_chunk_chars,
                target_chars=max(4200, self.config.llm_compression_target_chars),
                section_name="structural_history", profile="history",
            )
        # Compression failure retains raw facts. Do not silently slice the fallback.
        # The shared loop detects an oversized fixed task before making an LLM call.
        additional_context = ""
        if self._last_surprise_report:
            additional_context += "\n## 惊喜评估\n" + json.dumps(
                self._last_surprise_report.get("evaluation_report_summary", {}),
                ensure_ascii=False, default=str,
            )
        if self._last_case_analysis and self._last_case_analysis.get("parse_success"):
            additional_context += "\n## 案例分析（仅作分析证据，不自动应用其中修改）\n" + json.dumps(
                self._last_case_analysis, ensure_ascii=False, default=str,
            )
        strategy = self._get_strategy_instruction()
        if strategy:
            additional_context += "\n## 当前探索策略\n" + strategy
        metrics_text = json.dumps(metrics, indent=2, ensure_ascii=False)
        return self._fix_with_query_mode(
            phase1_prompt_template=QUERY_BASED_PHASE1_PROMPT,
            phase2_prompt_template=QUERY_BASED_PHASE2_PROMPT,
            final_prompt_template=QUERY_BASED_FINAL_PROMPT,
            phase1_prompt_kwargs={
                "project_context": self.adapter.build_llm_context(),
                "current_metrics": metrics_text,
                "experiment_journal": journal_summary,
                "code_index": self._code_query_tool.build_code_index(),
                "structural_history": history,
                "rollback_warning": self.iter_memory.build_rollback_aware_context(),
                "surprise_info": additional_context,
                "current_hidden_size": self.adapter.base_args.get("hidden_size", 64),
            },
            phase2_extra_kwargs={"current_metrics": metrics_text},
            final_extra_kwargs={"current_metrics": metrics_text},
            system_prompt=(
                "你是一位推荐系统算法研究员。基于真实指标和查询源码提出改进。"
                "修改必须引用当前保留的精确源码；证据不足时明确说明，不能猜测 search。"
            ),
            temperature=self._get_temperature(), max_query_rounds=self.config.max_query_rounds,
        )

    def _parse_query_response(self, response: str) -> Optional[dict]:
        """解析 LLM 在查询模式中的回复 (可能是查询请求或提案)
        
        兼容 LLM 输出的多种 proposal 格式:
        1. 标准格式: {"phase": "proposal", "structural_changes": [...], "param_changes": {...}}
        2. 扁平格式: {"phase": "proposal", "edits": [{"filename": "...", "action": "modify", "search": "...", "replace": "..."}]}
           (LLM 直接把 edits 放在顶层, 而不是嵌套在 structural_changes 里)
        3. 混合格式: {"phase": "proposal", "edits": [...], "structural_changes": [...]}
        
        统一转换为标准格式 (structural_changes + param_changes)
        """
        # 提取 JSON
        import re as regex_module
        json_match = regex_module.search(
            r'```(?:json)?\s*\n?(.*?)\n?```', response, regex_module.DOTALL
        )
        if json_match:
            json_str = json_match.group(1)
        else:
            start = response.find('{')
            end = response.rfind('}')
            if start >= 0 and end > start:
                json_str = response[start:end + 1]
            else:
                return None
        
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            try:
                data = ast.literal_eval(json_str)
                if not isinstance(data, dict):
                    return None
            except Exception:
                return None
        
        # ── 格式转换: 顶层 "edits" → "structural_changes" ──
        # LLM 有时会输出 {"phase": "proposal", "edits": [...]},
        # 但下游代码期望 {"structural_changes": [{"edits": [...]}]} 格式
        if "edits" in data and "structural_changes" not in data:
            top_level_edits = data.pop("edits")
            if isinstance(top_level_edits, list) and top_level_edits:
                # 将每个 edit 转换为 structural_changes 条目
                # LLM 扁平格式的 edit 通常包含 "file"/"instruction" + "search"/"replace"
                structural_entries = []
                for edit in top_level_edits:
                    if isinstance(edit, dict):
                        # 提取 target_file (可能是 "file" 或 "filename" 或 "target_file")
                        target_file = edit.get("file", edit.get("filename", edit.get("target_file", "")))
                        instruction = edit.get("instruction", edit.get("description", ""))
                        search_text = edit.get("search", "")
                        replace_text = edit.get("replace", "")
                        action = edit.get("action", edit.get("action_type", "modify"))
                        
                        if search_text or replace_text:
                            entry = {
                                "target_file": target_file,
                                "description": instruction,
                                "edits": [{"search": search_text, "replace": replace_text}],
                            }
                            # 保留其他有用字段
                            for key in ["expected_effect", "confidence"]:
                                if key in edit:
                                    entry[key] = edit[key]
                            # action / action_type → action_type
                            entry["action_type"] = action
                            structural_entries.append(entry)
                
                if structural_entries:
                    data["structural_changes"] = structural_entries
                    logger.info(f"Normalized top-level 'edits' ({len(top_level_edits)} items) "
                                f"→ 'structural_changes' ({len(structural_entries)} entries)")
        
        # 检查是否包含 "phase" 字段
        if "phase" not in data:
            # 可能是直接提案格式 (没有 phase 字段)
            # 如果有 structural_changes 或 param_changes → 视为提案
            if "structural_changes" in data or "param_changes" in data:
                data["phase"] = "proposal"
            elif "queries" in data:
                data["phase"] = "query"
            else:
                # 无法判断 → 假设是提案
                data["phase"] = "proposal"
        
        return data

    # ════════════════════════════════════════
    # 多角色工作流: Planner → Researcher → Coder → Debugger
    # ════════════════════════════════════════

    def _phase_multi_role_analyze_and_propose(self, metrics: dict) -> Optional[dict]:
        """
        多角色工作流的分析与提案阶段
        
        工作流:
        1. Planner: 规划研究方向 (使用 PLANNER_INSTRUCTIONS)
        2. Researcher: 深度研究提出方案 (使用 RESEARCHER_INSTRUCTIONS)
        3. Coder: 代码修改 (使用 CODER_INSTRUCTIONS)
        4. Debugger: 代码验证 (使用 DEBUGGER_INSTRUCTIONS) — 可选
        
        同时在每轮迭代后执行 Reflection (使用 REFLECTION_INSTRUCTIONS)
        
        Returns:
            与 _phase_analyze_and_propose 相同格式的 dict
        """
        import asyncio
        
        # ── 构建公共上下文 ──
        journal_summary = self.journal.summarize(n=8)
        if self.config.llm_enable_semantic_compression:
            journal_summary = self.context_compressor.compress_text(
                journal_summary,
                chunk_chars=self.config.llm_compression_chunk_chars,
                target_chars=self.config.llm_compression_target_chars,
                section_name="journal_summary",
                profile="journal",
            )
        journal_summary = self._clip_text_by_chars(journal_summary, max_chars=4500)
        # 使用与 _phase_analyze_and_propose 一致的源码上下文构建方式
        source_code_ctx = self.adapter.build_source_code_context(
            include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
            max_total_chars=15000,
            iterative_memory=self.iter_memory,
        )
        project_ctx = self.adapter.format_metrics_for_llm(metrics)
        
        metrics_str = json.dumps(metrics, indent=2, ensure_ascii=False)
        hidden_size = self.adapter.base_args.get("hidden_size", 64)
        research_topic = f"{self.adapter.backbone} on {self.adapter.data_name}"
        
        # ── Step 1: Planner 规划研究方向 ──
        print(f"  🎯 [Planner] 规划研究方向...")
        planner_prompt = PLANNER_INSTRUCTIONS.format(
            research_topic=research_topic,
            current_metrics=metrics_str,
            experiment_journal=journal_summary,
        )
        
        # 添加额外上下文
        planner_prompt += f"\n\n## 当前模型源码\n{source_code_ctx}"
        
        # 添加惊喜评估信息
        if self._last_surprise_report:
            surprise_info = f"""
## 惊喜评估结果
```json
{json.dumps(self._last_surprise_report.get("evaluation_report_summary", {}), indent=2, ensure_ascii=False)}
```

## 诊断信息
```json
{json.dumps(self._last_surprise_report.get("evaluation_report_summary", {}).get("diagnosis", {}), indent=2, ensure_ascii=False)}
```
"""
            planner_prompt += surprise_info
        
        strategy_instruction = self._get_strategy_instruction()
        if strategy_instruction:
            planner_prompt += f"\n\n## 当前探索策略\n{strategy_instruction}"
        
        planner_response = self.llm.chat(
            messages=[
                {"role": "system", "content": "你是一位资深推荐系统研究规划师，擅长从实验数据中识别瓶颈并规划研究方向。"},
                {"role": "user", "content": planner_prompt},
            ],
            temperature=self.config.planner_temperature,
            max_tokens=self.config.llm_max_tokens,
        )
        
        if planner_response is None:
            logger.error("Planner step failed - no response")
            return self._phase_analyze_and_propose(metrics)  # 降级回传统流程
        
        # 解析 Planner 的规划结果
        planner_result = self._parse_json_response(planner_response)
        if planner_result is None:
            logger.warning("Planner output not valid JSON, falling back to traditional workflow")
            return self._phase_analyze_and_propose(metrics)
        
        research_plan = planner_result.get("research_plan", {})
        primary_direction = research_plan.get("primary_direction", "")
        hypothesis = research_plan.get("hypothesis", "")
        
        print(f"  📋 [Planner] 方向: {primary_direction[:80]}")
        print(f"  📋 [Planner] 假设: {hypothesis[:80]}")
        
        # ── Step 2: Researcher 深度研究 ──
        print(f"  🔍 [Researcher] 深度研究...")
        
        # 更新研究 Agent 的主题
        self._researcher_agent.update_topic(
            query=primary_direction,
            problem_name=research_topic,
            problem_description=hypothesis,
        )
        
        researcher_prompt = RESEARCHER_INSTRUCTIONS.format(
            research_direction=primary_direction,
            current_metrics=metrics_str,
            experiment_journal=journal_summary,
            source_code_context=source_code_ctx[:4000],  # 限制长度
        )
        
        researcher_response = self.llm.chat(
            messages=[
                {"role": "system", "content": "你是一位专业的推荐系统研究员，擅长分析问题并提出创新性改进方案。"},
                {"role": "user", "content": researcher_prompt},
            ],
            temperature=self.config.researcher_temperature,
            max_tokens=self.config.llm_max_tokens,
        )
        
        if researcher_response is None:
            logger.error("Researcher step failed - no response")
            return self._phase_analyze_and_propose(metrics)
        
        researcher_result = self._parse_json_response(researcher_response)
        if researcher_result is None:
            logger.warning("Researcher output not valid JSON, falling back to traditional workflow")
            return self._phase_analyze_and_propose(metrics)
        
        # 提取推荐方案
        recommended = researcher_result.get("recommended_solution", {})
        chosen_solution = recommended.get("choice", primary_direction)
        proposed_solutions = researcher_result.get("proposed_solutions", [])
        
        # 选择推荐方案或第一个方案
        best_solution = None
        for sol in proposed_solutions:
            if sol.get("solution_name") == chosen_solution:
                best_solution = sol
                break
        if best_solution is None and proposed_solutions:
            best_solution = proposed_solutions[0]
        
        if best_solution is None:
            logger.warning("No valid solution from Researcher, falling back")
            return self._phase_analyze_and_propose(metrics)
        
        print(f"  📝 [Researcher] 方案: {best_solution.get('solution_name', '?')[:80]}")
        print(f"  📝 [Researcher] 理论: {best_solution.get('theoretical_basis', '?')[:80]}")
        
        # ── Step 2.5: Reflection (可选) ──
        if self.current_iteration > 0 and self._last_surprise_report:
            print(f"  🔄 [Reflection] 反思研究进展...")
            reflection_prompt = REFLECTION_INSTRUCTIONS.format(
                iteration_count=self.current_iteration,
                previous_direction=primary_direction,
                previous_results=metrics_str,
                current_metrics=metrics_str,
            )
            
            reflection_response = self.llm.chat(
                messages=[
                    {"role": "system", "content": "你是一位经验丰富的AI研究顾问，擅长反思和评估研究进展。"},
                    {"role": "user", "content": reflection_prompt},
                ],
                temperature=self.config.planner_temperature,
                max_tokens=self.config.llm_max_tokens,
            )
            
            if reflection_response:
                reflection_result = self._parse_json_response(reflection_response)
                if reflection_result:
                    recommendations = reflection_result.get("recommendations", {})
                    if not recommendations.get("continue_current_direction", True):
                        # 反思建议转向 — 重新规划
                        pivot = recommendations.get("suggested_pivot", "")
                        print(f"  🔀 [Reflection] 建议转向: {pivot[:80]}")
                        # 用转向方向覆盖当前方案的理论依据
                        if pivot:
                            best_solution["theoretical_basis"] = f"Reflection pivot: {pivot}"
        
        # ── Step 3: Coder 代码修改 ──
        print(f"  💻 [Coder] 代码修改...")
        research_idea = (
            f"{best_solution.get('solution_name', chosen_solution)}: "
            f"{best_solution.get('theoretical_basis', '')}"
        )
        
        coder_prompt = CODER_INSTRUCTIONS.format(
            research_idea=research_idea,
            target_metrics=metrics_str,
            source_code_context=source_code_ctx,
        )
        
        coder_response = self.llm.chat(
            messages=[
                {"role": "system", "content": (
                    "你是一位具有强大软件工程能力的研究者，擅长使用SEARCH/REPLACE格式精确修改代码。"
                    "所有修改必须使用 Self_EvolveRec-BLOCK-START/END 标记追踪。"
                )},
                {"role": "user", "content": coder_prompt},
            ],
            temperature=self.config.coder_temperature,
            max_tokens=self.config.llm_max_tokens,
        )
        
        if coder_response is None:
            logger.error("Coder step failed - no response")
            return self._phase_analyze_and_propose(metrics)
        
        # ── Step 3.5: 解析 Coder 输出 (支持 SEARCH/REPLACE 格式和 JSON 格式) ──
        coder_result = self._parse_multi_role_coder_output(coder_response, research_idea)
        
        if coder_result is None:
            logger.warning("Coder output could not be parsed, falling back to traditional workflow")
            return self._phase_analyze_and_propose(metrics)
        
        # ── Step 4: Debugger 代码验证 (可选) ──
        if coder_result.get("structural_changes"):
            print(f"  🔧 [Debugger] 验证代码修改...")
            
            # 构建当前修改后的代码用于验证
            current_code = source_code_ctx[:6000]  # 限制长度
            
            debugger_prompt = DEBUGGER_INSTRUCTIONS.format(
                current_code=current_code,
                error_info="请在提交前验证代码正确性",  # 预检模式
            )
            
            debugger_response = self._debugger_llm.chat(
                messages=[
                    {"role": "system", "content": "你是一位专家开发者，负责验证代码修改的正确性和一致性。"},
                    {"role": "user", "content": debugger_prompt},
                ],
                temperature=self.config.debugger_temperature,
                max_tokens=self.config.llm_max_tokens,
            )
            
            if debugger_response:
                debug_result = self._parse_json_response(debugger_response)
                if debug_result and debug_result.get("issues_found"):
                    # Debugger 发现问题 → 标记低信心
                    for sc in coder_result.get("structural_changes", []):
                        sc["confidence"] = "低"
                    print(f"  ⚠ [Debugger] 发现潜在问题: {debug_result.get('issues_found', [])}")
        
        # ── 合并结果为统一格式 ──
        result = {
            "param_changes": coder_result.get("param_changes", {}),
            "structural_changes": coder_result.get("structural_changes", []),
            "explanation": (
                f"[Multi-Role] Planner方向={primary_direction}, "
                f"Researcher方案={chosen_solution}, "
                f"Coder修改={len(coder_result.get('structural_changes', []))}处"
            ),
            "observation": planner_result.get("analysis", {}).get("current_bottlenecks", []),
            "reasoning": best_solution.get("theoretical_basis", ""),
            "rationale": planner_result.get("rationale", ""),
            "workflow_trace": {
                "planner": planner_result,
                "researcher": researcher_result,
                "coder": coder_result,
            },
        }
        
        self.journal.record({
            "iteration": self.current_iteration,
            "phase": "multi_role_analyze_and_propose",
            "status": "MULTI_ROLE_PROPOSAL",
            "planner_direction": primary_direction,
            "researcher_solution": chosen_solution,
            "num_structural_changes": len(result["structural_changes"]),
        })
        
        return result

    def _parse_json_response(self, response: str) -> Optional[dict]:
        """
        尝试从 LLM 输出中解析 JSON
        
        适用于 Planner/Researcher/Reflection/Debugger 等角色的输出
        """
        if not response:
            return None
        
        # 提取 JSON 块
        json_patterns = [
            r'```json\s*\n(.*?)```',  # ```json ... ```
            r'```(.*?)```',            # ``` ... ```
            r'\{.*\}',                  # 裸 JSON 对象
        ]
        
        for pattern in json_patterns:
            match = re.search(pattern, response, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1) if '```' in pattern else match.group(0))
                except json.JSONDecodeError:
                    continue
        
        logger.warning(f"Could not parse JSON from response (first 200 chars): {response[:200]}")
        return None

    def _parse_multi_role_coder_output(self, response: str, research_idea: str) -> Optional[dict]:
        """
        解析 Coder 的输出 — 支持 SEARCH/REPLACE 格式和传统 JSON 格式
        
        SEARCH/REPLACE 格式:
          <<<<<<< SEARCH
          # original code
          =======
          ### >>> Self_EvolveRec-BLOCK-START: <idea>
          # new code
          ### <<< Self_EvolveRec-BLOCK-END
          >>>>>>> REPLACE
        
        传统 JSON 格式:
          { "structural_changes": [...], "param_changes": {...} }
        """
        if not response:
            return None
        
        # ── 尝试解析 SEARCH/REPLACE 格式 ──
        sr_result = self._parse_search_replace_diff(response, research_idea)
        if sr_result:
            # SEARCH/REPLACE 格式也需要验证 (与 _parse_proposal_response 保持一致)
            sc = sr_result.get("structural_changes", [])
            if sc:
                validated = self._validate_structural_changes(sc)
                sr_result["structural_changes"] = validated
                if validated:
                    logger.info(f"[_parse_multi_role_coder_output] SEARCH/REPLACE: "
                                f"{len(sc)} changes → {len(validated)} validated")
                else:
                    logger.warning(f"[_parse_multi_role_coder_output] SEARCH/REPLACE: "
                                   f"{len(sc)} changes → 0 after validation")
            return sr_result
        
        # ── 降级: 尝试解析 JSON 格式 ──
        json_result = self._parse_json_response(response)
        if json_result:
            # JSON 格式可能直接包含 structural_changes 和 param_changes
            sc = json_result.get("structural_changes", [])
            if sc:
                validated = self._validate_structural_changes(sc)
                json_result["structural_changes"] = validated
                if not validated:
                    logger.warning(f"[_parse_multi_role_coder_output] JSON: "
                                   f"{len(sc)} structural_changes → 0 after validation")
            return {
                "structural_changes": json_result.get("structural_changes", []),
                "param_changes": json_result.get("param_changes", {}),
            }
        
        # ── 最后降级: 使用传统 _parse_proposal_response ──
        # (已经包含 _validate_structural_changes 调用)
        traditional_result = self._parse_proposal_response(response)
        if traditional_result:
            return traditional_result
        
        return None

    def _parse_search_replace_diff(self, response: str, research_idea: str) -> Optional[dict]:
        """
        从 LLM 输出中提取 SEARCH/REPLACE diff 块并转换为 structural_changes
        
        每个 SEARCH/REPLACE 块转换为新格式:
        {
            "target_file": "...",
            "description": "...",
            "edits": [{"search": "...", "replace": "..."}],
            "expected_effect": "...",
            "confidence": "中",
        }
        """
        # 提取所有 SEARCH/REPLACE 块
        diff_pattern = r'<<<<<<< SEARCH\s*\n(.*?)=======\s*\n(.*?)>>>>>>> REPLACE'
        matches = re.findall(diff_pattern, response, re.DOTALL)
        
        if not matches:
            return None
        
        # 按目标文件分组 edits
        file_edits = {}  # target_file -> list of (search, replace, description)
        
        for search_code, replace_code in matches:
            search_code = search_code.strip()
            replace_code = replace_code.strip()
            
            # 提取 Self_EvolveRec 块描述 (如果有)
            block_idea = research_idea
            idea_match = re.search(
                r'Self_EvolveRec-BLOCK-START:\s*(.*?)(?:\n|$)',
                replace_code,
            )
            if idea_match:
                block_idea = idea_match.group(1).strip()
            
            # 尝试确定目标文件
            target_file, _ = self._identify_target_from_code(search_code)
            
            # 提取实际新代码 (去掉 Self_EvolveRec 标记行)
            clean_replace = self._strip_evolve_markers(replace_code)
            clean_search = self._strip_evolve_markers(search_code)
            
            if target_file not in file_edits:
                file_edits[target_file] = []
            file_edits[target_file].append({
                "search": clean_search,
                "replace": clean_replace,
                "description": f"[Self_EvolveRec] {block_idea}",
            })
        
        # 构建新格式的 structural_changes
        structural_changes = []
        for target_file, edits_list in file_edits.items():
            change = {
                "target_file": target_file,
                "description": edits_list[0]["description"],
                "edits": [{"search": e["search"], "replace": e["replace"]} for e in edits_list],
                "expected_effect": f"Implement: {research_idea}",
                "confidence": "中",
            }
            structural_changes.append(change)
        
        if not structural_changes:
            return None
        
        return {
            "structural_changes": structural_changes,
            "param_changes": {},  # SEARCH/REPLACE 格式不含参数变更
        }

    def _identify_target_from_code(self, code_snippet: str) -> tuple:
        """
        从代码片段中推断目标文件和函数/类名
        
        Returns:
            (target_file, target_class_or_function)
        """
        # 尝试匹配类定义
        class_match = re.search(r'class\s+(\w+)', code_snippet)
        if class_match:
            class_name = class_match.group(1)
            # 查找该类在哪个源码文件中
            target_file = self._find_file_containing_class(class_name)
            return (target_file, class_name)
        
        # 尝试匹配函数定义
        func_match = re.search(r'def\s+(\w+)', code_snippet)
        if func_match:
            func_name = func_match.group(1)
            target_file = self._find_file_containing_function(func_name)
            return (target_file, func_name)
        
        # 默认: 使用主要模型文件
        default_file = list(self.adapter.SOURCE_FILE_MAP.keys())[0] if self.adapter.SOURCE_FILE_MAP else "unknown"
        return (default_file, "unknown")

    def _find_file_containing_class(self, class_name: str) -> str:
        """查找包含指定类名的源码文件"""
        for file_path in self.adapter.SOURCE_FILE_MAP.keys():
            full_path = os.path.join(self.config.project_root, file_path)
            if os.path.exists(full_path):
                try:
                    content = open(full_path).read()
                    if f"class {class_name}" in content:
                        return file_path
                except Exception:
                    continue
        return list(self.adapter.SOURCE_FILE_MAP.keys())[0] if self.adapter.SOURCE_FILE_MAP else "unknown"

    def _find_file_containing_function(self, func_name: str) -> str:
        """查找包含指定函数名的源码文件"""
        for file_path in self.adapter.SOURCE_FILE_MAP.keys():
            full_path = os.path.join(self.config.project_root, file_path)
            if os.path.exists(full_path):
                try:
                    content = open(full_path).read()
                    if f"def {func_name}" in content:
                        return file_path
                except Exception:
                    continue
        return list(self.adapter.SOURCE_FILE_MAP.keys())[0] if self.adapter.SOURCE_FILE_MAP else "unknown"

    def _strip_evolve_markers(self, code: str) -> str:
        """从代码中移除 Self_EvolveRec-BLOCK-START/END 标记行"""
        lines = code.split('\n')
        clean_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith('### >>> Self_EvolveRec-BLOCK-START:'):
                # 保留注释内容但去掉标记格式
                idea = stripped.replace('### >>> Self_EvolveRec-BLOCK-START:', '').strip()
                clean_lines.append(f"# [Self_EvolveRec] {idea}")
            elif stripped == '### <<< Self_EvolveRec-BLOCK-END':
                continue  # 移除结束标记
            else:
                clean_lines.append(line)
        return '\n'.join(clean_lines)

    def _parse_proposal_response(self, response: str) -> Optional[dict]:
        """
        解析 LLM 的提案回复
        
        支持多种格式:
        1. 完整 JSON (包含 param_changes + structural_changes)
        2. 旧格式 (只有 param_changes，没有 structural_changes)
        3. 自然语言 + JSON 混合
        
        Returns:
            Dict: {
                "param_changes": {...},
                "structural_changes": [...],
                "explanation": "...",
                "analysis": "...",
            }
        """
        import re as regex_module
        
        # 提取 JSON
        json_match = regex_module.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, regex_module.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            start = response.find('{')
            end = response.rfind('}')
            if start >= 0 and end > start:
                json_str = response[start:end + 1]
            else:
                print(f"\n  ⚠ [PARSE DIAGNOSIS] Cannot extract JSON from LLM proposal response")
                print(f"     LLM response: {response}")
                logger.warning("Cannot extract JSON from LLM proposal response")
                # 尝试用旧格式解析
                parsed_old = self.parser.parse(response)
                if parsed_old["valid"]:
                    param_changes = self._parse_diff_to_params(parsed_old)
                    return {
                        "param_changes": param_changes or {},
                        "structural_changes": [],
                        "explanation": parsed_old.get("explanation", ""),
                        "analysis": "",
                    }
                return None

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"\n  ⚠ [PARSE DIAGNOSIS] JSON decode failed: {e}")
            print(f"     Extracted JSON string first 200 chars: {json_str[:200]}")
            logger.warning(f"JSON parse error: {e}")
            # 尝试宽松解析
            try:
                import ast
                data = ast.literal_eval(json_str)
                if not isinstance(data, dict):
                    return None
            except Exception:
                return None

        if not isinstance(data, dict):
            return None
        if not isinstance(data.get("param_changes", {}), dict):
            return None
        if not isinstance(data.get("structural_changes", []), list):
            return None
        if "not_fixable" in data and not isinstance(data["not_fixable"], bool):
            return None
        tags = data.get("diagnosis_tags", [])
        if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
            return None

        # ── 格式转换: 顶层 "edits" → "structural_changes" ──
        # LLM 有时会输出 {"phase": "proposal", "edits": [...]},
        # 但下游代码期望 {"structural_changes": [{"edits": [...]}]} 格式
        # 这与 _parse_query_response 中同一问题的修复一致 (Bug I)
        if "edits" in data and "structural_changes" not in data:
            top_level_edits = data.pop("edits")
            if isinstance(top_level_edits, list) and top_level_edits:
                structural_entries = []
                for edit in top_level_edits:
                    if isinstance(edit, dict):
                        target_file = edit.get("file", edit.get("filename", edit.get("target_file", "")))
                        instruction = edit.get("instruction", edit.get("description", ""))
                        search_text = edit.get("search", "")
                        replace_text = edit.get("replace", "")
                        action = edit.get("action", edit.get("action_type", "modify"))
                        
                        if search_text or replace_text:
                            entry = {
                                "target_file": target_file,
                                "description": instruction,
                                "edits": [{"search": search_text, "replace": replace_text}],
                            }
                            for key in ["expected_effect", "confidence"]:
                                if key in edit:
                                    entry[key] = edit[key]
                            entry["action_type"] = action
                            structural_entries.append(entry)
                
                if structural_entries:
                    data["structural_changes"] = structural_entries
                    logger.info(f"[_parse_proposal_response] Normalized top-level 'edits' "
                                f"({len(top_level_edits)} items) → 'structural_changes' ({len(structural_entries)} entries)")

        # 提取各部分 — 兼容新旧字段名
        # 新prompt使用: observation/reasoning/rationale, 旧prompt使用: analysis/explanation
        param_changes = data.get("param_changes", {})
        structural_changes = data.get("structural_changes", [])
        # 兼容: 新版 "rationale" 或旧版 "explanation"
        explanation = data.get("rationale", "") or data.get("explanation", "") or data.get("message", "")
        # 兼容: 新版 "observation"+"reasoning" 或旧版 "analysis"
        analysis = data.get("observation", "") + "\n" + data.get("reasoning", "") if data.get("observation") else data.get("analysis", "")


        # 验证参数变更
        if param_changes:
            param_changes = self._validate_param_changes(param_changes)

        # 验证结构修改
        if structural_changes:
            structural_changes = self._validate_structural_changes(structural_changes)

        # Parsing is side-effect free: a parameter-only/no-fix proposal must never
        # inherit unrelated edits from an earlier case analysis.

        return {
            "param_changes": param_changes or {},
            "structural_changes": structural_changes or [],
            "explanation": explanation,
            "analysis": analysis,
            "not_fixable": data.get("not_fixable", False),
            "diagnosis_tags": list(dict.fromkeys(tags)),
        }

    def _validate_param_changes(self, param_changes: dict) -> dict:
        """验证参数变更 — 完全开放模式: 默认 soft_limit=True，超出范围仅警告不拒绝"""
        valid_changes = {}
        for key, value in param_changes.items():
            if key in self.adapter.TUNABLE_PARAMS:
                param_info = self.adapter.TUNABLE_PARAMS[key]
                # 默认 soft_limit=True: 完全开放模式，不拒绝任何参数值
                soft_limit = param_info.get("soft_limit", True)
                try:
                    if param_info["type"] == "float":
                        value = float(value)
                    elif param_info["type"] == "int":
                        value = int(value)
                    if "range" in param_info and param_info["range"] is not None:
                        lo, hi = param_info["range"]
                        if lo <= value <= hi:
                            valid_changes[key] = value
                        elif soft_limit:
                            # soft_limit: 仍然接受，只给温和提示
                            logger.info(f"{key}={value} outside suggested range [{lo},{hi}], but accepted (soft limit)")
                            valid_changes[key] = value
                        else:
                            logger.warning(f"{key}={value} out of range [{lo},{hi}], rejected")
                    elif "choices" in param_info and param_info["choices"] is not None:
                        if value in param_info["choices"]:
                            valid_changes[key] = value
                        elif soft_limit:
                            # soft_limit: 接受任意值，LLM 可以自由命名
                            logger.info(f"{key}={value} not in suggested choices {param_info['choices']}, but accepted (soft limit)")
                            valid_changes[key] = value
                        else:
                            logger.warning(f"{key}={value} not in {param_info['choices']}, rejected")
                    else:
                        valid_changes[key] = value
                except (ValueError, TypeError):
                    logger.warning(f"Cannot convert {key}={value} to {param_info['type']}")
            else:
                # 不在可调参列表 — LLM 可能提出新参数，接受
                valid_changes[key] = value
        return valid_changes

    @staticmethod
    def _clean_markdown_wrapper(text: str) -> str:
        """
        只清理 markdown 代码块标记 (```python ... ```) 和多余空白,
        不做"移除解释性前缀"处理 — 这是 SEARCH/REPLACE 格式的安全清理.

        与 clean_new_code 的区别:
        - clean_new_code 会删除不以 def/class/import 开头的行 (如 parser.add_argument)
        - _clean_markdown_wrapper 只去掉 markdown 包裹, 保留所有代码内容
        """
        if not text:
            return text
        # 移除 markdown 代码块标记
        text = re.sub(r'^```(?:python)?\s*\n?', '', text)
        text = re.sub(r'\n?```\s*$', '', text)
        # 去除首尾多余空行 (但保留代码内部的空行!)
        lines = text.split('\n')
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        return '\n'.join(lines)

    def _normalize_change_format(self, change: dict) -> Optional[dict]:
        """
        修复 Bug C: 格式兼容性 — 自动检测并转换 LLM 输出的多种格式
        
        支持的输入格式:
        1. 标准格式: {"target_file": "x.py", "edits": [{"search": "...", "replace": "..."}]}
        2. 扁平格式: {"filename": "x.py", "action": "modify", "search": "...", "replace": "..."}
           (缺少 edits 包裹, search/replace 在顶层)
        3. 混合格式: {"target_file": "x.py", "search": "...", "replace": "..."}
           (有 target_file 但缺少 edits 包裹)
        
        输出统一为标准格式.
        """
        # 格式1: 标准格式 (已有 target_file + edits) → 直接返回
        if change.get("target_file") and change.get("edits"):
            return change
        
        # 格式2: 扁平格式 (filename + action + search/replace)
        if not change.get("target_file") and change.get("filename"):
            change["target_file"] = change.pop("filename")
            # 扁平 search/replace → 转为 edits 数组
            if "search" in change or "replace" in change:
                search_text = change.pop("search", "")
                replace_text = change.pop("replace", "")
                action = change.pop("action", "modify")
                change["edits"] = [{"search": search_text, "replace": replace_text}]
                change["action_type"] = action
                # 删除不属于标准格式的多余字段
                for key in ["action"]:
                    change.pop(key, None)
            logger.info(f"Format normalized: filename→target_file, flat→edits for {change.get('target_file')}")
            return change
        
        # 格式3: 有 target_file 但 search/replace 在顶层 (缺少 edits 包裹)
        if change.get("target_file") and ("search" in change or "replace" in change):
            search_text = change.pop("search", "")
            replace_text = change.pop("replace", "")
            change["edits"] = [{"search": search_text, "replace": replace_text}]
            logger.info(f"Format normalized: flat search/replace→edits for {change.get('target_file')}")
            return change
        
        # 无法识别的格式
        if not change.get("target_file") and not change.get("filename"):
            logger.warning(f"Cannot normalize change format: missing both target_file and filename. "
                          f"Available keys: {list(change.keys())}")
            return None
        
        return change

    def _validate_structural_changes(self, structural_changes: list) -> list:
        """验证结构修改列表 — 支持 edits (SEARCH/REPLACE) 和 new_code (旧格式) 两种输入"""
        valid_changes = []
        for change in structural_changes:
            # ── 修复 Bug C: 格式兼容 — 支持 filename/action 扁平格式 ──
            # LLM 可能输出多种格式:
            #   标准: {"target_file": "x.py", "edits": [{"search": "...", "replace": "..."}]}
            #   扁平: {"filename": "x.py", "action": "modify", "search": "...", "replace": "..."}
            #   混合: {"target_file": "x.py", "search": "...", "replace": "..."} (缺少 edits 包裹)
            change = self._normalize_change_format(change)
            if not change:
                continue
            
            target_file = change.get("target_file", "")
            if not target_file:
                logger.warning(f"Structural change missing target_file: {change.get('description', '?')}")
                continue
            
            # 如果在 SOURCE_FILE_MAP 中，直接允许
            # 否则检查文件是否存在于项目目录中
            if target_file not in self.adapter.SOURCE_FILE_MAP:
                file_path = os.path.join(self.config.project_root, target_file)
                if not os.path.exists(file_path):
                    logger.warning(f"target_file {target_file} not found in project, skipping")
                    continue
            
            # ── 新格式: edits (SEARCH/REPLACE) ──
            edits = change.get("edits", [])
            if edits:
                # 验证每个 edit 都有 search 和 replace
                valid_edits = []
                for edit in edits:
                    search = edit.get("search", "")
                    replace = edit.get("replace", "")
                    # search 可以为空 (纯追加), 但 replace 必须有内容
                    if not replace:
                        logger.warning(f"Edit missing replace text, skipping")
                        continue
                    # ── 修复 Bug A: 不再使用 clean_new_code 处理 search/replace ──
                    # clean_new_code 的"移除解释性前缀"逻辑会删除不以 def/class/import 开头的行,
                    # 导致 parser.add_argument 等代码被清空 → 所有匹配必然失败!
                    # SEARCH/REPLACE 格式本身就是纯代码, 只需清理 markdown 包裹即可.
                    search = self._clean_markdown_wrapper(search)
                    replace = self._clean_markdown_wrapper(replace)
                    valid_edits.append({"search": search, "replace": replace})
                
                if valid_edits:
                    change["edits"] = valid_edits
                    change["action_type"] = change.get("action_type", "modify")
                    valid_changes.append(change)
                else:
                    logger.warning(f"All edits invalid for {target_file}, skipping")
                continue
            
            # ── 旧格式兼容: new_code + insert_position ──
            new_code = change.get("new_code", "")
            if not new_code:
                logger.warning(f"Structural change missing both edits and new_code: {change.get('description', '?')}")
                continue
            
            # 清理 new_code (移除 markdown 标记等)
            new_code = StructureApplier.clean_new_code(new_code)
            change["new_code"] = new_code
            
            # action_type: 不强制要求，自动推断
            if not change.get("action_type"):
                if "class " in new_code and "def " not in change.get("target_class_or_function", ""):
                    change["action_type"] = "add_module"
                else:
                    change["action_type"] = "modify"
            
            valid_changes.append(change)
        
        return valid_changes

    def _extract_structural_from_case_analysis(self) -> list:
        """
        从案例分析的 improvement_suggestions 中提取结构修改
        
        如果案例分析中有 action_type == "structure_change" 的建议，
        但 LLM 主分析没有生成 structural_changes，则从案例分析中提取
        """
        ca = self._last_case_analysis
        if not ca or not ca.get("parse_success"):
            return []
        
        suggestions = ca.get("improvement_suggestions", [])
        structural = []
        for s in suggestions:
            if s.get("action_type") == "structure_change":
                # 案例分析的结构修改建议通常是描述性的，需要让 LLM 进一步细化
                source_keys = list(self.adapter.SOURCE_FILE_MAP.keys())
                structural.append({
                    "action_type": s.get("action_type", "add_module"),
                    "target_file": source_keys[0] if source_keys else "modules.py",
                    "target_class_or_function": "",
                    "description": s.get("description", ""),
                    "new_code": "",  # 空的 — 需要后续让 LLM 生成具体代码
                    "expected_effect": s.get("expected_effect", ""),
                    "risk_level": s.get("risk", "中"),
                })
        
        if structural:
            logger.info(f"Extracted {len(structural)} structural suggestions from case analysis")
            # 如果有结构修改建议但没有具体代码，需要额外调用 LLM 生成代码
            # 这里暂时返回，让 _phase_analyze_and_propose 的 prompt 更有针对性
        
        return []  # 暂时不自动提取，让 LLM 主分析自己生成

    def _parse_diff_to_params(self, parsed: dict) -> Optional[dict]:
        """
        将 LLM 的提案解析为具体的参数变更
        支持两种格式:
        1. JSON 格式: {"param_changes": {"lr": 0.0005, ...}}
        2. 自然语言描述: "将学习率改为 0.0005"
        """
        diff = parsed.get("diff", "")
        explanation = parsed.get("explanation", "")

        param_changes = {}

        # 格式 1: 完整的 JSON
        if parsed["diff_type"] == "json":
            try:
                data = json.loads(diff)
                # 可能嵌套在 param_changes 下
                if "param_changes" in data:
                    param_changes = data["param_changes"]
                else:
                    # 直接就是参数字典
                    param_changes = data
            except json.JSONDecodeError:
                pass

        # 格式 2: Python dict 字符串
        if not param_changes and "{" in diff:
            try:
                # 尝试解析 {...} 中的内容
                import ast
                # 找第一个 { 到最后一个 }
                start = diff.find("{")
                end = diff.rfind("}")
                if start >= 0 and end > start:
                    dict_str = diff[start:end + 1]
                    param_changes = ast.literal_eval(dict_str)
            except (ValueError, SyntaxError, Exception):
                pass

        # 格式 3: 从自然语言中提取参数变更
        if not param_changes:
            param_changes = self._extract_params_from_text(diff + "\n" + explanation)

        # 验证参数是否合法
        if param_changes:
            valid_changes = {}
            for key, value in param_changes.items():
                if key in self.adapter.TUNABLE_PARAMS:
                    param_info = self.adapter.TUNABLE_PARAMS[key]
                    # 类型转换
                    try:
                        if param_info["type"] == "float":
                            value = float(value)
                        elif param_info["type"] == "int":
                            value = int(value)
                        # 检查范围
                        if "range" in param_info:
                            lo, hi = param_info["range"]
                            if lo <= value <= hi:
                                valid_changes[key] = value
                            else:
                                logger.warning(f"{key}={value} out of range [{lo},{hi}]")
                        elif "choices" in param_info:
                            if value in param_info["choices"]:
                                valid_changes[key] = value
                            else:
                                logger.warning(f"{key}={value} not in {param_info['choices']}")
                        else:
                            valid_changes[key] = value
                    except (ValueError, TypeError):
                        logger.warning(f"Cannot convert {key}={value} to {param_info['type']}")
                else:
                    # 不在可调参列表但可能合法（如新的 backbone 名）
                    if key != "param_changes" and key != "analysis" and key != "explanation":
                        valid_changes[key] = value

            return valid_changes if valid_changes else None

        return None

    @staticmethod
    def _extract_params_from_text(text: str) -> dict:
        """从自然语言中提取参数 = 值的对"""
        params = {}
        # 模式: "将学习率(learning rate/lr)改为0.0005" 或 "lr=0.0005"
        patterns = [
            r"(?:将|把)\s*(?:学习率|learning_rate|lr)\s*(?:改为|设为|设置为|调为)\s*([\d.e+\-]+)",
            r"(?:lr|learning_rate|batch_size|hidden_size|dropout|epochs|N|M|K)\s*[=:]\s*([\d.e+\-]+)",
            r"(?:loss_type|neg_sampler|CL_type|hidden_act|backbone|temperature)\s*[=:]\s*['\"]?(\w+)['\"]?",
        ]

        # 提取键值对
        kv_pattern = r"['\"]?(\w+)['\"]?\s*[=:]\s*['\"]?([\d.e+\-\w]+)['\"]?"
        matches = re.findall(kv_pattern, text)
        for k, v in matches:
            if k in ["lr", "loss_type", "neg_sampler", "hidden_size", "batch_size",
                     "epochs", "N", "M", "K", "backbone", "CL_type", "hidden_act",
                     "hidden_dropout_prob", "num_hidden_layers", "weight_decay",
                     "dropout", "seed", "start_epoch", "gpu_id", "max_seq_length",
                     "num_attention_heads", "d_state", "d_conv", "expand", "temperature",
                     "tau", "margin"]:
                try:
                    if "." in v:
                        params[k] = float(v)
                    else:
                        params[k] = int(v) if v.isdigit() else v
                except ValueError:
                    params[k] = v
        return params

    # ════════════════════════════════════════
    # 自纠错闭环 (核心新增!)
    # ════════════════════════════════════════

    def _phase_error_feedback_and_retry(
        self,
        iteration: int,
        original_proposal: dict,
        train_error: dict,
        metrics_before: dict,
        max_rounds: int = None,
    ) -> Optional[dict]:
        """
        自纠错闭环: 训练失败 → 把错误信息反馈给LLM → LLM修正方案 → 重新训练验证
        
        这是让 Agent 具备"Think-Code-Verify → Refinement"能力的关键环节!
        对应 Self-EvolveRec 论文中的诊断-模型协同进化机制。
        
        工作流程:
        1. 将原始提案 + 错误信息 + 当前源码发送给 LLM
        2. LLM 分析错误根因, 提出修正方案
        3. 解析修正方案 → 应用 → 重新训练验证
        4. 如果修正后仍然失败, 最多重试 max_rounds 次
        5. 全部失败则回滚所有修改
        
        Args:
            iteration: 当前迭代轮次
            original_proposal: 原始的 LLM 提案 (param_changes + structural_changes)
            train_error: 训练失败的详细信息 (status, error, log, action)
            metrics_before: 修改前的基线指标
            max_rounds: 最大自纠错轮数 (默认使用 self._max_self_correction_rounds)
            
        Returns:
            Dict: 修正后的最终结果 (与正常训练成功的返回格式一致)
            或 None: 自纠错全部失败
        """
        max_r = max_rounds or self._max_self_correction_rounds
        
        print(f"\n  🔁 自纠错闭环启动: 最多 {max_r} 轮修正")
        print(f"     错误类型: {train_error.get('status', 'UNKNOWN')}")
        print(f"     错误摘要: {train_error.get('error', '')}")
        
        for round_idx in range(1, max_r + 1):
            print(f"\n  🔁 自纠错第 {round_idx}/{max_r} 轮")
            
            # ── 1. 构建当前源码上下文 ──
            source_code_ctx = self.adapter.build_source_code_context(
                include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
                max_total_chars=15000,
                iterative_memory=self.iter_memory,
            )
            
            # ── 2. 构建历史摘要 ──
            journal_summary = self.journal.summarize(n=5)
            if self.config.llm_enable_semantic_compression:
                journal_summary = self.context_compressor.compress_text(
                    journal_summary,
                    chunk_chars=self.config.llm_compression_chunk_chars,
                    target_chars=3000,
                    section_name="self_correction_journal",
                    profile="journal",
                )
            journal_summary = self._clip_text_by_chars(journal_summary, max_chars=3000)

            # ── 3. 构建回滚黑名单 ──
            rollback_warning = self.iter_memory.build_rollback_aware_context()
            if self.config.llm_enable_semantic_compression:
                rollback_warning = self.context_compressor.compress_text(
                    rollback_warning,
                    chunk_chars=self.config.llm_compression_chunk_chars,
                    target_chars=2200,
                    section_name="rollback_warning",
                    profile="rollback",
                )
            rollback_warning = self._clip_text_by_chars(rollback_warning, max_chars=3000)
            structural_history = self.iter_memory.build_history_context_for_llm(
                current_iteration=iteration,
                current_metrics=metrics_before,
            )
            if self.config.llm_enable_semantic_compression:
                structural_history = self.context_compressor.compress_text(
                    structural_history,
                    chunk_chars=self.config.llm_compression_chunk_chars,
                    target_chars=3600,
                    section_name="self_correction_struct_history",
                    profile="history",
                )
            structural_history = self._clip_text_by_chars(structural_history, max_chars=4500)
            
            # ── 4. 构建 ERROR_FEEDBACK_PROMPT ──
            # 直接将完整错误信息交给 LLM 分析，不做人工分类
            error_msg = train_error.get("error", "")
            
            prompt = ERROR_FEEDBACK_PROMPT.format(
                _original_proposal=json.dumps(original_proposal, indent=2, ensure_ascii=False),
                _error_message=error_msg[:1500],
                _error_log=train_error.get("log", "")[:2000],
                _current_source_code=source_code_ctx,
                _experiment_journal=journal_summary,
                current_hidden_size=self.adapter.base_args.get("hidden_size", 64),
            )
            
            # 添加回滚黑名单警告
            if rollback_warning:
                prompt += rollback_warning
            if structural_history:
                prompt += structural_history
            
            # ── 5. 调用 LLM ──
            logger.info(f"Self-correction round {round_idx}: sending error feedback to LLM")
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "你是一位严谨的推荐系统算法专家，擅长诊断和修复代码错误。"
                        "你现在需要根据训练/运行错误信息，修正你之前提出的改进方案。"
                        "修正后的代码必须是可执行的完整 Python 代码，不能有省略号或占位符。"
                        "特别注意维度对齐、import完整性、变量名一致性。"
                    )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,  # 自纠错时使用低温度，确保精确性
                max_tokens=self.config.llm_max_tokens,
            )
            
            if response is None:
                logger.error(f"Self-correction round {round_idx}: LLM call failed")
                print(f"     ✗ LLM 调用失败")
                continue
            
            # ── 6. 解析修正后的提案 ──
            revised_proposal = self._parse_proposal_response(response)
            if revised_proposal is None:
                logger.warning(f"Self-correction round {round_idx}: failed to parse LLM response")
                print(f"     ✗ 无法解析 LLM 修正方案")
                # 尝试用 LLMFixer 修复格式
                fixed_response = self.fixer.fix_format(response, "无法从回复中提取有效JSON")
                revised_proposal = self._parse_proposal_response(fixed_response)
                if revised_proposal is None:
                    continue
            
            revised_param_changes = revised_proposal.get("param_changes", {})
            revised_structural_changes = revised_proposal.get("structural_changes", [])
            
            print(f"     💡 修正方案:")
            print(f"       参数修改: {json.dumps(revised_param_changes, ensure_ascii=False)[:200]}")
            if revised_structural_changes:
                print(f"       结构修改: {len(revised_structural_changes)} 项")
            print(f"       诊断: {revised_proposal.get('explanation', '')[:150]}")
            
            # ── 7. 应用修正后的结构修改 ──
            revised_struct_result = None
            if revised_structural_changes:
                # 先回滚之前可能有残留的结构修改
                self.struct_applier.rollback_last_changes()
                
                print(f"     🏗️ 应用修正后的结构修改...")
                revised_struct_result = self.struct_applier.apply_structural_changes(revised_structural_changes)
                
                if revised_struct_result["status"] == "ROLLBACK":
                    print(f"     ↩ 修正后的结构修改也被回滚: {revised_struct_result.get('rollback_reason', '')[:100]}")
                    # 结构修改全部失败，但可以尝试纯参数修改
                    revised_structural_changes = []
                    revised_struct_result = None
                elif revised_struct_result["status"] in ("SUCCESS", "PARTIAL_SUCCESS"):
                    print(f"     ✓ 修正后的结构修改已应用")
                elif revised_struct_result["status"] == "ALL_FAILED":
                    print(f"     ✗ 修正后的结构修改全部失败")
                    revised_structural_changes = []
                    revised_struct_result = None
            
            # ── 8. 用修正后的参数重新训练 ──
            has_any_change = bool(revised_param_changes) or bool(revised_structural_changes)
            if not has_any_change:
                print(f"     ⚠ 修正方案也没有有效变更，放弃本轮自纠错")
                continue
            
            print(f"     🔄 用修正后的方案重新训练...")
            revised_train = self.trainer.run(
                param_overrides=revised_param_changes if revised_param_changes else None,
            )
            
            # ── 9. 检查训练结果 ──
            if revised_train["status"] == "SUCCESS":
                revised_metrics = revised_train.get("metrics", {})
                print(f"     ✓ 自纠错成功! 修正后的训练通过")
                print(f"     → 修正后: {self.adapter.format_metrics_for_llm(revised_metrics)}")
                
                # 记录修改因果链到 IterativeMemory
                if revised_structural_changes and revised_struct_result:
                    self.iter_memory.record_modification(
                        iteration=iteration,
                        structural_changes=revised_structural_changes,
                        apply_result=revised_struct_result,
                        metrics_before=metrics_before,
                        metrics_after=revised_metrics,
                    )
                
                # 记录自纠错成功到 journal
                self.journal.record({
                    "iteration": iteration,
                    "status": "SELF_CORRECTION_SUCCESS",
                    "self_correction_round": round_idx,
                    "original_proposal": original_proposal,
                    "revised_proposal": revised_proposal,
                    "error_type": error_msg[:200] or train_error.get("status", "UNKNOWN"),
                    "revised_metrics": revised_metrics,
                    "param_changes": revised_param_changes,
                    "structural_changes": revised_structural_changes,
                    "explanation": f"自纠错第{round_idx}轮修正成功 (原错误: {error_msg[:80]})",
                })
                
                # 返回修正后的成功结果
                return {
                    "status": "SELF_CORRECTION_SUCCESS",
                    "metrics": revised_metrics,
                    "param_changes": revised_param_changes,
                    "structural_changes": revised_structural_changes,
                    "struct_result": revised_struct_result,
                    "explanation": revised_proposal.get("explanation", ""),
                    "self_correction_round": round_idx,
                }
            
            else:
                # 修正后仍然失败 → 更新 error 信息用于下一轮自纠错
                train_error = revised_train  # 用新的错误信息继续自纠错
                print(f"     ✗ 修正后仍然失败: {revised_train.get('error', '')}")
                
                # 如果有结构修改导致失败，回滚
                if revised_structural_changes and revised_struct_result and \
                   revised_struct_result["status"] in ("SUCCESS", "PARTIAL_SUCCESS"):
                    self.struct_applier.rollback_last_changes()
                    print(f"     ↩ 回滚修正后的结构修改")
                    self.iter_memory.record_rollback(
                        iteration=iteration,
                        reason=f"Self-correction round {round_idx} failed: {revised_train.get('error', 'unknown')[:200]}",
                    )
                
                # 记录自纠错失败到 journal
                self.journal.record({
                    "iteration": iteration,
                    "status": "SELF_CORRECTION_FAILED",
                    "self_correction_round": round_idx,
                    "revised_error": revised_train.get("error", "")[:500],
                    "revised_proposal_summary": json.dumps(revised_proposal, ensure_ascii=False)[:300],
                })
                
                # 更新 original_proposal 为修正后的方案 (下一轮基于修正版继续修正)
                original_proposal = revised_proposal
        
        # ── 所有自纠错轮次都失败了 ──
        print(f"\n  ✗ 自纠错闭环: 所有 {max_r} 轮修正均失败")
        logger.error(f"Self-correction loop exhausted {max_r} rounds, all failed")
        
        # 回滚所有残留的结构修改
        self.struct_applier.rollback_last_changes()
        
        # 回退参数到 best_config
        if self.guard.best_config:
            print(f"  ↩ 回退到最佳参数配置")
            self.trainer.run(param_overrides=self.guard.best_config)
        
        self.journal.record({
            "iteration": iteration,
            "status": "SELF_CORRECTION_ALL_FAILED",
            "max_rounds": max_r,
            "original_error_type": error_msg or train_error.get("status", "UNKNOWN"),
        })
        
        return None

    def _phase_structure_validation_retry(
        self,
        iteration: int,
        original_structural_changes: list,
        validation_failures: list,
        max_rounds: int = None,
    ) -> Optional[dict]:
        """
        自纠错闭环: 结构修改代码校验失败 → 让LLM修正代码 → 重新校验
        
        当 StructureApplier 检测到语法错误、维度不匹配等问题时，
        不是直接回滚跳过，而是把问题反馈给 LLM 让它修正代码。
        
        Args:
            iteration: 当前迭代轮次
            original_structural_changes: 原始的结构修改列表
            validation_failures: 校验失败的详细信息列表
            max_rounds: 最大自纠错轮数
            
        Returns:
            Dict: StructureApplier.apply_structural_changes 的返回格式
            或 None: 自纠错全部失败
        """
        max_r = max_rounds or self._max_self_correction_rounds
        
        print(f"\n  🔁 结构修改自纠错启动: 最多 {max_r} 轮修正")
        for vf in validation_failures:
            print(f"     问题: {vf.get('description', '?')} — {vf.get('error', '')[:100]}")
        
        for round_idx in range(1, max_r + 1):
            print(f"\n  🔁 结构修改自纠错第 {round_idx}/{max_r} 轮")
            
            # ── 1. 构建当前源码上下文 ──
            source_code_ctx = self.adapter.build_source_code_context(
                include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
                max_total_chars=15000,
                iterative_memory=self.iter_memory,
            )
            
            # ── 2. 构建校验失败详情 ──
            failures_detail = ""
            for vf in validation_failures:
                failures_detail += f"\n### 失败项: {vf.get('description', '?')}\n"
                failures_detail += f"- **错误类型**: {vf.get('error_type', 'unknown')}\n"
                failures_detail += f"- **错误信息**: {vf.get('error', '')[:500]}\n"
                failures_detail += f"- **目标**: {vf.get('target_class_or_function', '?')}\n"
                if vf.get('original_code'):
                    failures_detail += f"- **原始代码片段**:\n```python\n{vf.get('original_code', '')[:300]}\n```\n"
            
            # ── 3. 构建 STRUCTURE_FIX_PROMPT ──
            prompt = STRUCTURE_FIX_PROMPT.format(
                _original_structural_changes=json.dumps(original_structural_changes, indent=2, ensure_ascii=False),
                _validation_failures=failures_detail,
                _current_source_code=source_code_ctx,
                current_hidden_size=self.adapter.base_args.get("hidden_size", 64),
            )
            
            # ── 4. 调用 LLM ──
            logger.info(f"Structure validation retry round {round_idx}: sending to LLM")
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "你是一位严谨的 Python 代码修复专家。"
                        "你需要根据代码校验失败的具体错误信息，修正之前提出的模型结构修改代码。"
                        "修正后的代码必须: 1) 语法正确 2) 维度与 hidden_size 对齐 "
                        "3) import 完整 4) 与现有代码兼容 5) 是可执行的完整代码，无省略号"
                    )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,  # 代码修正使用极低温度，确保精确性
                max_tokens=self.config.llm_max_tokens,
            )
            
            if response is None:
                logger.error(f"Structure fix round {round_idx}: LLM call failed")
                print(f"     ✗ LLM 调用失败")
                continue
            
            # ── 5. 解析修正后的结构修改 ──
            revised_proposal = self._parse_proposal_response(response)
            if revised_proposal is None:
                print(f"     ✗ 无法解析 LLM 修正方案")
                fixed_response = self.fixer.fix_format(response, "无法从回复中提取有效JSON")
                revised_proposal = self._parse_proposal_response(fixed_response)
                if revised_proposal is None:
                    continue
            
            revised_structural_changes = revised_proposal.get("structural_changes", [])
            if not revised_structural_changes:
                print(f"     ⚠ LLM 修正方案中没有结构修改")
                continue
            
            print(f"     💡 修正后的结构修改: {len(revised_structural_changes)} 项")
            for sc in revised_structural_changes:
                print(f"       → [{sc.get('target_file', '?')}] "
                      f"{sc.get('target_class_or_function', '?')}: "
                      f"{sc.get('description', '?')[:60]}...")
            
            # ── 6. 重新应用修正后的结构修改 ──
            revised_struct_result = self.struct_applier.apply_structural_changes(revised_structural_changes)
            
            if revised_struct_result["status"] in ("SUCCESS", "PARTIAL_SUCCESS"):
                print(f"     ✓ 修正后的结构修改校验通过!")
                print(f"       状态: {revised_struct_result['status']}")
                print(f"       修改文件: {revised_struct_result.get('files_modified', [])}")
                
                # 记录自纠错成功到 journal
                self.journal.record({
                    "iteration": iteration,
                    "status": "STRUCTURE_FIX_SUCCESS",
                    "self_correction_round": round_idx,
                    "original_failures": validation_failures,
                    "revised_structural_changes_summary": json.dumps(revised_structural_changes, ensure_ascii=False)[:500],
                })
                
                return revised_struct_result
            
            elif revised_struct_result["status"] == "ROLLBACK":
                # 修正后的代码仍然有校验问题，继续下一轮
                print(f"     ↩ 修正后的结构修改仍被回滚: {revised_struct_result.get('rollback_reason', '')[:100]}")
                # 更新 validation_failures 为新的失败信息
                validation_failures = revised_struct_result.get("failed_changes", validation_failures)
                # 更新 original_structural_changes 为修正后的版本
                original_structural_changes = revised_structural_changes
                continue
            
            else:
                print(f"     ✗ 修正后的结构修改全部失败")
                continue
        
        # ── 所有自纠错轮次都失败了 ──
        print(f"\n  ✗ 结构修改自纠错: 所有 {max_r} 轮修正均失败")
        logger.error(f"Structure fix loop exhausted {max_r} rounds, all failed")
        
        self.journal.record({
            "iteration": iteration,
            "status": "STRUCTURE_FIX_ALL_FAILED",
            "max_rounds": max_r,
        })
        
        return None

    def _phase_search_replace_retry(
        self,
        iteration: int,
        original_structural_changes: list,
        detailed_failure_info: list,
        max_rounds: int = None,
    ) -> Optional[dict]:
        """
        SEARCH/REPLACE 匹配失败重试机制
        
        当 StructureApplier 的 SEARCH/REPLACE 三级匹配全部失败时,
        不是直接放弃, 而是将详细的匹配失败诊断 + 实际文件源码
        反馈给 LLM, 让它根据真实源码重新编写 search 文本。
        
        这是确保每轮修改都成功应用的关键机制 — 修改失败不能
        直接跳过, 因为用原代码训练没有意义。
        
        Args:
            iteration: 当前迭代轮次
            original_structural_changes: 原始的结构修改列表 (LLM 第一次提出的)
            detailed_failure_info: StructureApplier 返回的详细失败诊断
            max_rounds: 最大重试轮数
            
        Returns:
            Dict: StructureApplier.apply_structural_changes 的返回格式
            或 None: 重试全部失败
        """
        max_r = max_rounds or self._max_self_correction_rounds
        
        print(f"\n  🔁 SEARCH/REPLACE 重试启动: 最多 {max_r} 轮修正")
        
        # ── 构建失败诊断文本 ──
        failure_diagnostic_text = self._format_match_failure_diagnostic(detailed_failure_info)
        
        # ── 计算最佳模糊匹配比率 (用于 prompt) ──
        best_fuzzy_ratio = 0.0
        fuzzy_threshold = 0.80
        for df in detailed_failure_info:
            for ed in df.get("failed_edit_details", []):
                diag = ed.get("match_diagnostic", {})
                ratio = diag.get("best_fuzzy_ratio", 0.0)
                if ratio > best_fuzzy_ratio:
                    best_fuzzy_ratio = ratio
                fuzzy_threshold = diag.get("threshold", 0.80)
        
        for round_idx in range(1, max_r + 1):
            print(f"\n  🔁 SEARCH/REPLACE 重试第 {round_idx}/{max_r} 轮")
            
            # ── 1. 构建当前源码上下文 ──
            # 对于匹配失败, 最重要的是让 LLM 看到 实际的源码
            source_code_ctx = self.adapter.build_source_code_context(
                include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
                max_total_chars=20000,  # 给更多空间让 LLM 看到真实源码
                iterative_memory=self.iter_memory,
            )
            
            # ── 2. 构建 SEARCH_REPLACE_FIX_PROMPT ──
            prompt = SEARCH_REPLACE_FIX_PROMPT.format(
                _original_structural_changes=json.dumps(
                    original_structural_changes, indent=2, ensure_ascii=False
                ),
                _match_failure_diagnostic=failure_diagnostic_text,
                _current_source_code=source_code_ctx,
                _best_fuzzy_ratio=best_fuzzy_ratio,
                _fuzzy_threshold=fuzzy_threshold,
            )
            
            # ── 3. 调用 LLM ──
            logger.info(f"SEARCH/REPLACE retry round {round_idx}: sending to LLM")
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "你是一位严谨的 Python 代码修改专家。"
                        "你之前的 SEARCH/REPLACE 修改无法在目标文件中找到匹配。"
                        "这说明你对源码内容的记忆与实际文件不一致。"
                        "请仔细阅读下面提供的 实际源码, 从中精确复制你想修改的代码片段作为 search 文本, "
                        "然后编写修改后的代码作为 replace 文本。"
                        "search 文本必须与实际源码 逐行完全一致 (包括缩进、空行、注释), "
                        "不能凭记忆编写或省略任何字符。"
                    )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,  # 极低温度, 确保精确复制源码
                max_tokens=self.config.llm_max_tokens,
            )
            
            if response is None:
                logger.error(f"SEARCH/REPLACE retry round {round_idx}: LLM call failed")
                print(f"     ✗ LLM 调用失败")
                continue
            
            # ── 4. 解析修正后的结构修改 ──
            revised_proposal = self._parse_proposal_response(response)
            if revised_proposal is None:
                print(f"     ✗ 无法解析 LLM 修正方案")
                fixed_response = self.fixer.fix_format(response, "无法从回复中提取有效JSON")
                revised_proposal = self._parse_proposal_response(fixed_response)
                if revised_proposal is None:
                    continue
            
            revised_structural_changes = revised_proposal.get("structural_changes", [])
            if not revised_structural_changes:
                print(f"     ⚠ LLM 修正方案中没有结构修改")
                continue
            
            print(f"     💡 修正后的结构修改: {len(revised_structural_changes)} 项")
            for sc in revised_structural_changes:
                print(f"       → [{sc.get('target_file', '?')}] "
                      f"{sc.get('target_class_or_function', '?')}: "
                      f"{sc.get('description', '?')[:60]}...")
            
            # ── 5. 重新应用修正后的结构修改 ──
            revised_struct_result = self.struct_applier.apply_structural_changes(revised_structural_changes)
            
            if revised_struct_result["status"] in ("SUCCESS", "PARTIAL_SUCCESS"):
                print(f"     ✓ 修正后的结构修改成功!")
                print(f"       状态: {revised_struct_result['status']}")
                print(f"       修改文件: {revised_struct_result.get('files_modified', [])}")
                
                self.journal.record({
                    "iteration": iteration,
                    "status": "SEARCH_REPLACE_RETRY_SUCCESS",
                    "self_correction_round": round_idx,
                    "original_structural_changes_summary": json.dumps(
                        original_structural_changes, ensure_ascii=False
                    )[:500],
                    "revised_structural_changes_summary": json.dumps(
                        revised_structural_changes, ensure_ascii=False
                    )[:500],
                    "detailed_failure_info": detailed_failure_info,
                })
                
                return revised_struct_result
            
            elif revised_struct_result["status"] == "ALL_FAILED":
                # 修正后仍然 ALL_FAILED → 更新诊断, 继续下一轮
                print(f"     ✗ 修正后仍然 ALL_FAILED — 继续下一轮重试")
                new_detailed_failure = revised_struct_result.get("detailed_failure_info", [])
                if new_detailed_failure:
                    detailed_failure_info = new_detailed_failure
                    failure_diagnostic_text = self._format_match_failure_diagnostic(detailed_failure_info)
                # 更新 original_structural_changes 为修正后的版本
                original_structural_changes = revised_structural_changes
                # 更新最佳模糊比率
                for df in detailed_failure_info:
                    for ed in df.get("failed_edit_details", []):
                        diag = ed.get("match_diagnostic", {})
                        ratio = diag.get("best_fuzzy_ratio", 0.0)
                        if ratio > best_fuzzy_ratio:
                            best_fuzzy_ratio = ratio
                continue
            
            elif revised_struct_result["status"] == "ROLLBACK":
                # 修正后的代码有校验问题 → 转交给 validation retry 处理
                print(f"     ↩ 修正后的结构修改被回滚: {revised_struct_result.get('rollback_reason', '')[:100]}")
                # 先尝试 validation retry
                validation_failures = revised_struct_result.get("failed_changes", [])
                if not validation_failures:
                    validation_failures = [{
                        "description": sc.get("description", "unknown"),
                        "error_type": "validation_error",
                        "error": revised_struct_result.get("rollback_reason", "validation failed"),
                        "target_class_or_function": sc.get("target_class_or_function", "?"),
                    } for sc in revised_structural_changes]
                
                val_fix_result = self._phase_structure_validation_retry(
                    iteration=iteration,
                    original_structural_changes=revised_structural_changes,
                    validation_failures=validation_failures,
                )
                if val_fix_result and val_fix_result["status"] in ("SUCCESS", "PARTIAL_SUCCESS"):
                    print(f"     ✓ Validation retry 成功!")
                    return val_fix_result
                else:
                    print(f"     ✗ Validation retry 也失败 — 继续下一轮 SEARCH/REPLACE 重试")
                    continue
            
            else:
                print(f"     ✗ 修正后的结构修改状态未知: {revised_struct_result['status']}")
                continue
        
        # ── 所有重试轮次都失败了 ──
        print(f"\n  ✗ SEARCH/REPLACE 重试: 所有 {max_r} 轮修正均失败")
        logger.error(f"SEARCH/REPLACE retry loop exhausted {max_r} rounds, all failed")
        
        self.journal.record({
            "iteration": iteration,
            "status": "SEARCH_REPLACE_RETRY_ALL_FAILED",
            "max_rounds": max_r,
            "detailed_failure_info": detailed_failure_info,
        })
        
        return None

    @staticmethod
    def _format_match_failure_diagnostic(detailed_failure_info: list) -> str:
        """
        将 detailed_failure_info 格式化为人类可读的文本, 用于发送给 LLM
        
        包含:
        - 每个失败项的目标文件和描述
        - 每个 edit 的 search 文本全文 (不截断!)
        - 模糊匹配的详细诊断 (相似度、最相似片段、不匹配行)
        - 实际文件中与 search 最相似的代码片段及上下文
        """
        text = ""
        for idx, df in enumerate(detailed_failure_info, 1):
            text += f"\n### 失败项 {idx}: [{df.get('target_file', '?')}] {df.get('description', '?')[:80]}\n"
            text += f"- **错误**: {df.get('error', 'unknown')[:200]}\n\n"
            
            for ed in df.get("failed_edit_details", []):
                edit_idx = ed.get("edit_idx", "?")
                text += f"\n#### Edit {edit_idx} 匹配失败详情\n"
                
                # ── 展示 LLM 提供的 search 文本全文 ──
                search_full = ed.get("search_text_full", "")
                if search_full:
                    text += f"- **LLM 提供的 search 文本** (全文):\n```\n{search_full}\n```\n"
                else:
                    search_preview = ed.get("search_text_preview", "")
                    text += f"- **LLM 提供的 search 文本** (截断): `{search_preview}`\n"
                
                # ── 展示匹配诊断 ──
                diag = ed.get("match_diagnostic", {})
                if diag:
                    text += f"- **Level 1 精确匹配**: ❌ 失败\n"
                    text += f"  - search 中与文件内容匹配的行数: {diag.get('level1_matching_lines', 'N/A')}\n"
                    text += f"  - search 中与文件内容不匹配的行数: {diag.get('level1_non_matching_lines', 'N/A')}\n"
                    non_match_samples = diag.get('level1_non_matching_samples', [])
                    if non_match_samples:
                        text += f"  - 不匹配行示例:\n"
                        for sample in non_match_samples[:3]:
                            text += f"    `{sample}`\n"
                    text += f"- **Level 2 去空白匹配**: {'✅ 成功' if diag.get('level2_whitespace_match') else '❌ 失败'}\n"
                    text += f"- **Level 3 模糊匹配**: ❌ 失败 (best_ratio={diag.get('best_fuzzy_ratio', 'N/A')}, "
                    text += f"threshold={diag.get('level3_fuzzy_threshold', 'N/A')})\n"
                    
                    # ── 展示文件中与 search 最相似的代码片段 ──
                    closest_context = diag.get("closest_match_segment_with_context")
                    if closest_context:
                        text += f"\n- **文件中与 search 最相似的代码片段** (上下文 ±3 行):\n```\n{closest_context}\n```\n"
                
                text += "\n"
        
        return text

    def _diagnose_and_propose_fix_with_llm(self, train_result: dict) -> dict:
        """
        让 LLM 直接诊断错误根因并提出修复方案 (替代先分类再分支的模式)
        
        返回: 修复提案字典, 格式与 _parse_proposal_response 一致:
            {
                "structural_changes": [...],  # 源码修改 (可选)
                "param_changes": {...},       # 参数修改 (可选)
                "explanation": "...",          # 诊断说明
                "diagnosis_tags": ["code_bug", "param_issue", "data_path", "system_env"],  # 根因标签 (可选)
                "_error_category_hint": "...", # 给上层日志用的分类标签 (可选, 仅用于记录)
            }
            如果 LLM 认为不可修复: {"structural_changes": [], "param_changes": {}, "explanation": "...", "not_fixable": True}
        
        关键改进:
        - 不再强制把错误归入单一分类, LLM 可以同时建议修代码+调参数
        - NaN Loss 不再硬性归为 CONFIG_ERROR, LLM 可以判断是代码 bug (如 log(0)) 还是参数问题 (如 lr 过大)
        - 修复方案由 LLM 根据完整 traceback 上下文自由给出, 不受分类约束
        """
        error_msg = train_result.get("error", "")
        traceback_details = train_result.get("traceback_details", {})
        tb_text = traceback_details.get("traceback_text", "")
        returncode = train_result.get("returncode")
        metrics = train_result.get("metrics", {})
        training_health = metrics.get("training_health", {})
        
        # 构建 traceback 展示
        tb_display = ""
        if tb_text:
            tb_display += f"\n### 完整 Traceback:\n```\n{tb_text}\n```"
        files = traceback_details.get("files", [])
        line_numbers = traceback_details.get("line_numbers", [])
        offending_snippets = traceback_details.get("offending_code_snippets", [])
        if files:
            tb_display += f"\n### 出错文件和行号:"
            for f, l in zip(files, line_numbers):
                tb_display += f"\n- **文件**: `{f}` @ **行 {l}**"
        if offending_snippets:
            tb_display += f"\n### 出错代码片段:"
            for snippet in offending_snippets[:3]:
                tb_display += f"\n```python\n{snippet[:500]}\n```"
        if not tb_display:
            tb_display = f"\n### 错误信息:\n```\n{error_msg[:1500]}\n```"
        
        # 构建训练健康状态信息 (NaN/Inf 等)
        health_display = ""
        if training_health and training_health.get("status") != "healthy":
            health_display = (
                f"\n### 训练健康状态\n"
                f"- 状态: {training_health.get('status', 'unknown')}\n"
                f"- NaN loss 次数: {training_health.get('nan_loss_count', 0)}\n"
                f"- Inf loss 次数: {training_health.get('inf_loss_count', 0)}\n"
                f"- 近期 loss 值: {training_health.get('loss_values', [])}\n"
            )
        
        # 构建当前配置信息
        project_config = json.dumps(train_result.get("effective_config", self.adapter.base_args), indent=2, ensure_ascii=False)
        
        # 构建源码上下文 (供 LLM 判断是否需要修源码)
        source_code_ctx = self.adapter.build_source_code_context(
            include_files=list(self.adapter.SOURCE_FILE_MAP.keys()),
            max_total_chars=8000,  # 诊断阶段用较少源码, 留空间给修复阶段
        )
        
        # ── 根据是否启用查询模式, 选择不同的诊断流程 ──
        if self._code_query_enabled:
            return self._diagnose_with_query_mode(
                train_result=train_result,
                tb_display=tb_display,
                health_display=health_display,
                project_config=project_config,
            )
        
        # ── 传统模式: 一次性给出诊断 + 修复方案 ──
        prompt = f"""训练运行失败, 需要你诊断根因并提出修复方案。

## 错误信息
```
{error_msg[:2000]}
```

{tb_display}

{health_display}

## 进程退出码: {returncode}

## 当前训练配置
```json
{project_config}
```

## 模型源码摘要
{source_code_ctx[:6000]}

## 诊断要求

请根据完整的错误信息 (包括 traceback 上下文), 判断错误的**真正根因**并提出修复方案。

⚠️ **重要**: 不要把错误强行归入单一分类! 同一个错误可能需要同时修代码和调参数。例如:
- NaN Loss 可能是代码 bug (如 log(0)、除零、缺少 eps 保护) → 需要修源码
- NaN Loss 也可能是参数问题 (如 lr 过大) → 需要调参数  
- NaN Loss 甚至可能两者都需要 → 同时修源码 + 调参数

### 诊断思路

1. 先看 traceback: 出错的是项目内部代码还是系统/环境问题?
2. 如果是项目代码出错: 是语法/逻辑/维度 bug, 还是参数配置导致运行异常?
3. 如果是参数/资源问题: 需要调哪些参数? 是否需要同时修代码来增加数值保护?
4. 如果是数据路径问题: 需要改哪个路径参数?
5. 如果是系统环境问题: 是否可以通过自纠错修复?

### 输出格式

输出一个 JSON, 格式如下:
```json
{{{{
  "explanation": "诊断说明: 为什么出错, 根因是什么",
  "structural_changes": [
    {{{{
      "target_file": "modules.py",
      "target_class_or_function": "SelfAttention.forward",
      "description": "在 log 操作前加 clamp 保护防止 log(0)",
      "insert_position": "replace_function",
      "new_code": "修复后的完整函数代码..."
    }}}}
  ],
  "param_changes": {{{{
    "lr": 0.0005,
    "batch_size": 256
  }}}},
  "diagnosis_tags": ["code_bug", "param_issue"],
  "not_fixable": false
}}}}
```

字段说明:
- `structural_changes`: 需要修改的源码 (如果不需要修源码则为空列表 [])
- `param_changes`: 需要调整的参数 (如果不需要调参数则为空字典 {{{{}}}})
- `diagnosis_tags`: 根因标签列表, 可选值: "code_bug", "param_issue", "data_path", "system_env"
  (可以同时有多个标签, 表示复合根因)
- `not_fixable`: 如果认为是无法自动修复的系统问题, 设为 true
- 两者可以同时给出! 比如 NaN Loss 可能同时需要修代码(加数值保护)和调参数(降lr)

注意: 只输出这一个 JSON, 不要输出其他内容。"""

        try:
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "你是一位深度学习训练诊断与修复专家。"
                        "你需要根据完整的 traceback 上下文诊断错误根因, 并提出修复方案。"
                        "⚠ 关键原则: 不要把错误强行归入单一分类! "
                        "同一个错误可能同时需要修源码和调参数。"
                        "例如 NaN Loss: 如果 traceback 指向项目代码中的数值计算错误 "
                        "(如 log(0)、除零、维度不匹配导致溢出), 应建议修源码; "
                        "如果只是 lr 过大导致梯度爆炸, 应建议调参数; "
                        "如果两者都有问题, 同时给出源码修复和参数调整。"
                    )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=self.config.llm_max_tokens,
            )
            
            if response is None:
                logger.warning("LLM diagnosis call failed, falling back to minimal fix proposal")
                return self._build_minimal_fix_proposal(train_result)
            
            # ── 解析 LLM 回复 ──
            # 尝试 _parse_proposal_response (支持多种格式)
            fix_proposal = self._parse_proposal_response(response)
            
            if fix_proposal and (fix_proposal.get("structural_changes") or fix_proposal.get("param_changes") or fix_proposal.get("not_fixable")):
                # 补充诊断标签 (从原始回复中提取)
                diagnosis_tags = self._extract_diagnosis_tags(response)
                if diagnosis_tags:
                    fix_proposal["diagnosis_tags"] = diagnosis_tags
                logger.info(f"LLM diagnosis: {fix_proposal.get('explanation', '')[:150]}")
                if fix_proposal.get("structural_changes"):
                    logger.info(f"  → 源码修复: {len(fix_proposal['structural_changes'])} 处")
                if fix_proposal.get("param_changes"):
                    logger.info(f"  → 参数修复: {list(fix_proposal['param_changes'].keys())}")
                return fix_proposal
            
            # ── _parse_proposal_response 解析失败 → 尝试直接从文本提取 ──
            logger.warning(f"_parse_proposal_response failed, trying direct JSON extraction")
            
            # 尝试提取 JSON
            json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
            if not json_match:
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
            
            if json_match:
                try:
                    result = json.loads(json_match.group())
                    structural_changes = result.get("structural_changes", [])
                    param_changes = result.get("param_changes", {})
                    explanation = result.get("explanation", "")
                    diagnosis_tags = result.get("diagnosis_tags", [])
                    not_fixable = result.get("not_fixable", False)
                    
                    if structural_changes or param_changes or not_fixable:
                        logger.info(f"LLM diagnosis (direct JSON): {explanation[:150]}")
                        return {
                            "structural_changes": structural_changes,
                            "param_changes": param_changes,
                            "explanation": explanation,
                            "diagnosis_tags": diagnosis_tags,
                            "not_fixable": not_fixable,
                        }
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse diagnosis JSON: {response[:200]}")
            
            # 所有尝试都失败 → 回退到最小修复提案
            logger.warning("Could not extract diagnosis from LLM response, falling back to minimal fix proposal")
            return self._build_minimal_fix_proposal(train_result)
            
        except Exception as e:
            logger.error(f"Error during LLM diagnosis: {e}")
            return self._build_minimal_fix_proposal(train_result)

    def _diagnose_with_query_mode(self, train_result: dict, 
                                   tb_display: str, health_display: str,
                                   project_config: str) -> dict:
        """
        查询模式下的诊断: LLM 先诊断根因, 然后按需查询代码后给出修复方案
        
        使用已有的 _fix_with_query_mode 机制, 但 prompt 侧重于诊断+复合修复
        """
        error_msg = train_result.get("error", "")
        tb_details = train_result.get("traceback_details", {})
        error_type = tb_details.get("error_type", "UNKNOWN")
        error_message = tb_details.get("error_message", error_msg)
        
        fix_proposal = self._fix_with_query_mode(
            phase1_prompt_template=QUERY_BASED_FIX_PHASE1_PROMPT,
            phase2_prompt_template=QUERY_BASED_FIX_PHASE2_PROMPT,
            final_prompt_template=QUERY_BASED_FIX_FINAL_PROMPT,
            phase1_prompt_kwargs={
                "_error_type": error_type,
                "_error_category": train_result.get("error_category", "UNKNOWN"),
                "_error_message": error_message,
                "_traceback_details": tb_display + health_display + "\n## 当前配置\n" + project_config,
                "code_index": self._code_query_tool.build_code_index(),
                "queried_code": "(暂无 — 这是第一轮, 请提出你想查询的代码)",
                "rollback_warning": self.iter_memory.build_rollback_aware_context(),
                "current_hidden_size": self.adapter.base_args.get("hidden_size", 64),
            },
            phase2_extra_kwargs={
                "_error_type": error_type,
                "_error_message": error_message[:500],
            },
            final_extra_kwargs={
                "_error_type": error_type,
                "_error_message": error_message[:500],
            },
            system_prompt=(
                "你是一位深度学习训练诊断与修复专家。"
                "你需要根据 traceback 诊断错误根因, 并按需查询代码来提出修复方案。"
                "⚠ 关键原则: 不要把错误强行归入单一分类! "
                "同一个错误可能同时需要修源码和调参数。"
                "例如 NaN Loss: 如果是代码中的数值计算错误 (log(0)、除零等), 需要修源码; "
                "如果只是 lr 过大导致梯度爆炸, 需要调参数; "
                "如果两者都有问题, 同时给出源码修复和参数调整。"
                "你可以通过代码查询工具按需获取源码详情, 然后基于精确的代码提出修复方案。"
            ),
            temperature=0.2,
            max_query_rounds=3,
        )
        
        if fix_proposal is None:
            logger.warning("Query mode diagnosis failed, falling back to minimal fix proposal")
            return self._build_minimal_fix_proposal(train_result)
        
        # Explicit diagnostic decisions survive inference and format fallbacks.
        diagnosis_tags = list(fix_proposal.get("diagnosis_tags", []))
        diagnosis_tags.extend(self._extract_diagnosis_tags_from_proposal(fix_proposal, train_result))
        fix_proposal["diagnosis_tags"] = list(dict.fromkeys(diagnosis_tags))
        if fix_proposal.get("not_fixable"):
            return fix_proposal
        
        # 检查是否有有效修复
        if not fix_proposal.get("structural_changes") and not fix_proposal.get("param_changes"):
            logger.warning("Query mode returned no fixes")
            # 尝试格式修复回退
            raw_response = fix_proposal.get("_raw_response", "")
            if raw_response:
                fallback_proposal = self._parse_proposal_response(raw_response)
                if fallback_proposal and (fallback_proposal.get("structural_changes") or fallback_proposal.get("param_changes")):
                    preserved_tags = fix_proposal.get("diagnosis_tags", [])
                    fix_proposal = fallback_proposal
                    diagnosis_tags = preserved_tags + fix_proposal.get("diagnosis_tags", [])
                    diagnosis_tags.extend(self._extract_diagnosis_tags_from_proposal(fix_proposal, train_result))
                    fix_proposal["diagnosis_tags"] = list(dict.fromkeys(diagnosis_tags))
        
        return fix_proposal

    @staticmethod
    def _extract_diagnosis_tags(response: str) -> list:
        """从 LLM 回复文本中提取诊断标签"""
        tags = []
        tag_keywords = {
            "code_bug": ["code_bug", "代码错误", "源码bug", "CODE_ERROR", "维度不匹配", "log(0)", "除零"],
            "param_issue": ["param_issue", "参数问题", "CONFIG_ERROR", "lr过大", "显存不足", "OOM", "梯度爆炸"],
            "data_path": ["data_path", "数据路径", "DATA_ERROR", "FileNotFoundError", "找不到数据"],
            "system_env": ["system_env", "环境问题", "SYSTEM_ERROR", "ModuleNotFoundError", "GPU不可用"],
        }
        for tag, keywords in tag_keywords.items():
            for kw in keywords:
                if kw in response:
                    tags.append(tag)
                    break
        return tags

    @staticmethod
    def _extract_diagnosis_tags_from_proposal(fix_proposal: dict, train_result: dict) -> list:
        """从修复提案和错误信息中推断诊断标签"""
        tags = []
        if fix_proposal.get("structural_changes"):
            tags.append("code_bug")
        if fix_proposal.get("param_changes"):
            tags.append("param_issue")
        # 从错误信息推断
        error_msg = train_result.get("error", "")
        if "FileNotFoundError" in error_msg or "/data/" in error_msg:
            tags.append("data_path")
        if "ModuleNotFoundError" in error_msg or "ImportError" in error_msg:
            tags.append("system_env")
        return tags

    @staticmethod
    def _build_minimal_fix_proposal(train_result: dict) -> dict:
        """
        最小回退: 当 LLM 诊断失败时的简单兜底
        
        根据是否有 traceback 来决定默认修复方向:
        - 有 traceback → 假设是代码问题, 让后续 _fix_code_error 处理
        - 无 traceback → 假设不可修复
        """
        traceback_details = train_result.get("traceback_details", {})
        if traceback_details.get("traceback_text"):
            # 有 traceback → 标记为需要代码修复, 让后续流程用 _fix_code_error 处理
            return {
                "structural_changes": [],  # 空列表 → 后续流程会用 _fix_code_error 重新让 LLM 修复
                "param_changes": {},
                "explanation": "Fallback: 有 traceback, 默认为代码问题",
                "diagnosis_tags": ["code_bug"],
                "not_fixable": False,
                "_fallback_to_code_fix": True,  # 标记: 需要用 _fix_code_error 重新修复
            }
        return {
            "structural_changes": [],
            "param_changes": {},
            "explanation": "Fallback: 无 traceback, 默认为不可修复的系统问题",
            "diagnosis_tags": ["system_env"],
            "not_fixable": True,
        }

    def _phase_train_diagnosis_and_retry(
        self,
        iteration: int,
        train_error: dict,
        max_rounds: int = None,
    ) -> Optional[dict]:
        """
        自纠错闭环: 基线训练失败 → 让LLM诊断 → 修复配置 → 重新训练
        
        当 Phase 1 的基线训练本身就失败时 (如配置参数有误、数据路径错误等),
        不是直接跳过迭代，而是让 LLM 诊断问题并修复。
        
        Args:
            iteration: 当前迭代轮次
            train_error: 训练失败的详细信息
            max_rounds: 最大自纠错轮数
            
        Returns:
            Dict: 训练成功的结果 (与 trainer.run() 的返回格式一致)
            或 None: 自纠错全部失败
        """
        max_r = max_rounds or 5  # 基线训练诊断增加到 5 轮!
        
        print(f"\n  🔁 基线训练诊断自纠错启动: 最多 {max_r} 轮")
        print(f"     错误: {train_error.get('status', 'UNKNOWN')} — {train_error.get('error', '')[:100]}")
        
        for round_idx in range(1, max_r + 1):
            print(f"\n  🔁 基线训练诊断第 {round_idx}/{max_r} 轮")
            
            # ── 构建诊断 Prompt ──
            error_msg = train_error.get("error", "")
            error_type = train_error.get("status", "UNKNOWN")
            
            # 构建当前训练命令
            train_cmd = self.adapter.build_train_command()
            
            # 构建项目配置
            project_config = json.dumps(train_result.get("effective_config", self.adapter.base_args), indent=2, ensure_ascii=False)
            
            prompt = TRAIN_DIAGNOSIS_PROMPT.format(
                _error_type=error_type,
                _error_message=error_msg[:2000],
                _project_config=project_config,
                _train_command=train_cmd,
            )
            
            # ── 调用 LLM ──
            logger.info(f"Train diagnosis round {round_idx}: sending to LLM")
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "你是一位经验丰富的深度学习训练工程师，擅长诊断训练失败的根因。"
                        "你需要根据错误信息判断是配置问题、数据问题还是代码问题，并给出修复建议。"
                    )},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=2048,
            )
            
            if response is None:
                print(f"     ✗ LLM 调用失败")
                continue
            
            # ── 解析诊断结果 ──
            try:
                # 尝试提取 JSON
                json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, re.DOTALL)
                if json_match:
                    diagnosis = json.loads(json_match.group(1))
                else:
                    start = response.find('{')
                    end = response.rfind('}')
                    if start >= 0 and end > start:
                        diagnosis = json.loads(response[start:end + 1])
                    else:
                        logger.warning("Cannot parse train diagnosis response")
                        continue
            except json.JSONDecodeError:
                logger.warning("Train diagnosis JSON parse error")
                continue
            
            param_fixes = diagnosis.get("param_changes", {})
            explanation = diagnosis.get("explanation", "")
            
            print(f"     💡 诊断: {explanation[:150]}")
            if param_fixes:
                print(f"       参数修复: {json.dumps(param_fixes, ensure_ascii=False)[:200]}")
            
            # ── 应用参数修复 ──
            if param_fixes:
                validated_fixes = self._validate_param_changes(param_fixes)
                if validated_fixes:
                    print(f"     🔄 用诊断修复的参数重新训练...")
                    retry_result = self.trainer.run(param_overrides=validated_fixes)
                    
                    if retry_result["status"] == "SUCCESS":
                        print(f"     ✓ 基线训练诊断修复成功!")
                        print(f"       指标: {self.adapter.format_metrics_for_llm(retry_result.get('metrics', {}))}")
                        
                        self.journal.record({
                            "iteration": iteration,
                            "status": "TRAIN_DIAGNOSIS_SUCCESS",
                            "self_correction_round": round_idx,
                            "diagnosis": diagnosis,
                            "param_fixes": validated_fixes,
                        })
                        
                        return retry_result
                    
                    else:
                        # 诊断修复后仍然失败
                        train_error = retry_result
                        print(f"     ✗ 诊断修复后仍然失败: {retry_result.get('error', '')[:100]}")
                        continue
            
            # LLM 只给了建议但没有参数修复 → 尝试直接重试 (可能是临时错误)
            print(f"     ⚠ 诊断只有建议，没有具体参数修复")
            continue
        
        # ── 所有诊断轮次都失败了 ──
        print(f"\n  ✗ 基线训练诊断: 所有 {max_r} 轮均失败")
        return None

    # ════════════════════════════════════════
    # 辅助方法
    # ════════════════════════════════════════

    def _check_llm_health(self):
        ok = self.llm.check_health()
        self.llm_health_ok = ok
        print(f"  {'✓' if ok else '✗'} LLM health: {self.config.llm_api_url} [{self.config.llm_model}]")

    def _get_strategy_instruction(self) -> str:
        instructions = {
            "balanced": "当前策略: 自由探索 — 你可以观察现象后自由决定改进方向",
            "aggressive": "当前策略: 大胆探索 — 不受约束地尝试你认为最有潜力的方案",
            "conservative": "当前策略: 稳健优化 — 在已验证的基础上谨慎改进",
            "explorative": "当前策略: 探索驱动 — 从实验现象出发发现新的优化思路",
            "focused": "当前策略: 问题驱动 — 仔细观察实验数据中的短板并针对性地改进",
        }
        return instructions.get(self.current_strategy, "")

    def _get_temperature(self) -> float:
        temps = {"balanced": 0.7, "aggressive": 0.9,
                 "explorative": 0.85, "conservative": 0.4, "focused": 0.6}
        return temps.get(self.current_strategy, 0.7)

    @staticmethod
    def _clip_text_by_chars(text: str, max_chars: int) -> str:
        """按字符裁剪上下文，保留头尾，避免单段文本无限增长。"""
        if not text:
            return ""
        if len(text) <= max_chars:
            return text
        if max_chars < 120:
            return text[:max_chars]
        head = int(max_chars * 0.7)
        tail = max_chars - head - 30
        return text[:head] + "\n\n... [CLIPPED] ...\n\n" + text[-max(0, tail):]

    @staticmethod
    def _print_final_report(result: dict):
        print(f"\n{'='*60}")
        print(f"  进化完成 (参数优化 + 结构优化)")
        print(f"{'='*60}")
        print(f"  总迭代: {result['total_iterations']}")
        print(f"  最优轮次: {result['best_iteration']}")
        if result['best_metrics']:
            print(f"  最优指标:")
            for k, v in result['best_metrics'].items():
                print(f"    {k} = {v:.4f}" if isinstance(v, float) else f"    {k} = {v}")
        # 显示结构修改历史 (来自 IterativeMemory)
        struct_summary = result.get("structural_change_summary", {})
        if struct_summary and struct_summary.get("total_modifications", 0) > 0:
            print(f"\n  结构修改历史:")
            print(f"    总修改轮次: {struct_summary.get('total_modifications', 0)}")
            print(f"    成功修改: {struct_summary.get('successful_modifications', 0)}")
            print(f"    被回滚的修改: {struct_summary.get('rolled_back_modifications', 0)}")
            print(f"    源码快照数: {struct_summary.get('snapshots_available', 0)}")
        else:
            print(f"\n  (未执行任何结构修改)")
        print(f"{'='*60}")

    @staticmethod
    def _setup_logging():
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%H:%M:%S"
        ))
        root = logging.getLogger("rec_self_evolve")
        root.setLevel(logging.INFO)
        if not root.handlers:
            root.addHandler(handler)
