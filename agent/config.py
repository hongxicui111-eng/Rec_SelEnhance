"""
Agent 配置管理
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AgentConfig:
    """自增强 Agent 的全部配置"""

    # ---- LLM 配置 ----
    llm_api_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "Qwen2.5-72B-Instruct"
    llm_timeout: int = 120
    llm_max_retries: int = 3
    llm_temperature: float = 0.7
    llm_max_tokens: int = 8192
    llm_max_context_tokens: int = 32768
    llm_prompt_safety_ratio: float = 0.75

    # ---- 自主工程运行时 ----
    agent_runtime: str = "autonomous"  # autonomous / legacy
    agent_max_steps: int = 24
    agent_training_budget: int = 3
    agent_time_budget_seconds: int = 18000
    agent_context_chars: int = 36000
    agent_diagnostic_timeout: int = 30
    agent_data_roots: list = field(default_factory=list)
    agent_resume_session: Optional[str] = None
    agent_user_input: str = ""

    # 原始代码始终通过有界查询提供；语义摘要仅用于实验记录。
    enable_code_query: bool = True
    max_query_rounds: int = 4
    code_query_max_chars_per_result: int = 12000
    code_query_context_chars: int = 24000
    code_query_max_queries_per_round: int = 8
    llm_enable_semantic_compression: bool = True
    llm_compression_chunk_chars: int = 5000
    llm_compression_target_chars: int = 3500
    llm_compression_enable_cache: bool = True
    llm_compression_cache_ttl_seconds: int = 86400
    llm_compression_cache_path: str = "logs/context_compression_cache.json"

    # ---- 项目路径 ----
    project_root: str = "/path/to/your/rec_project"
    train_script: str = "train.py"
    eval_script: str = "eval.py"
    script_name: str = "run_finetune_full.py"
    data_name: str = "Beauty"
    data_dir: Optional[str] = None  # 包含 <data_name>_train.txt / _val.txt 的已处理数据目录
    backbone: str = "SASRec"
    gpu_id: str = "0"
    output_dir: str = "output"
    extra_args: dict = field(default_factory=dict)
    require_structured_result: Optional[bool] = None  # None: 内置脚本强制协议，自定义脚本兼容旧日志

    # ---- 训练容错 ----
    train_timeout: int = 7200  # 秒
    smoke_epochs: int = 1  # 候选先短训；0 可关闭。正式评估仍使用完整训练预算。
    oom_reduce_factor: float = 0.5  # OOM 时 batch_size 缩小比例
    nan_reduce_factor: float = 0.5  # NaN 时 lr 缩小比例

    # ---- 进化控制 ----
    max_iterations: int = 20
    primary_metric: str = "NDCG@5"
    quality_window: int = 5  # 质量监控窗口
    degrade_threshold: float = 0.95  # 连续退化触发回滚的阈值
    plateau_threshold: float = 0.001  # 收敛停滞检测阈值
    exploration_modes: list = field(default_factory=lambda: [
        "balanced", "aggressive", "conservative"
    ])

    # ---- 安全护栏 ----
    metric_guardrails: dict = field(default_factory=lambda: {
        "NDCG@5": {"min": 0.0, "max": 1.0, "regression_limit": 0.05},
        "NDCG@10": {"min": 0.0, "max": 1.0, "regression_limit": 0.05},
    })

    # ---- 日志 ----
    log_dir: str = "logs"
    journal_file: str = "experiment_journal.jsonl"

    # ---- 多角色工作流 ----
    enable_multi_role_workflow: bool = False  # 启用 Planner→Researcher→Coder→Debugger 多角色工作流
    planner_temperature: float = 0.7
    researcher_temperature: float = 0.7
    coder_temperature: float = 0.3
    debugger_temperature: float = 0.2
    researcher_model: Optional[str] = None
    coder_model: Optional[str] = None
    debugger_model: Optional[str] = None
    max_reflection_rounds: int = 3

    # ---- 惊喜评估配置 ----
    item_text_map_path: str = ""  # 物品 ID → 文本描述映射文件路径
    surprise_eval_topk: int = 20  # 惊喜评估的 Top-K 阈值
    num_wrong_case_samples: int = 500  # 提取的错误案例数量
    num_train_subset: int = 500  # 训练子集评估的用户数量
    surprise_threshold: float = 0.5  # 惊喜度阈值 (≥ 此值为"惊喜"交互)
