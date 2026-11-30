"""Shared CLI configuration and single-task resume for both entry points."""

import argparse
import os
from pathlib import Path

from .runtime_session import RuntimeSession


def _positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def add_runtime_arguments(parser):
    group = parser.add_argument_group("自主工程运行时")
    group.add_argument("--agent-runtime", choices=["autonomous", "legacy"], default=None,
                       help="默认 autonomous 使用持久工具循环；legacy 回退旧流程")
    group.add_argument("--agent-max-steps", type=_positive, default=None,
                       help="每个工程任务的累计动作步数上限 (默认: 24)")
    group.add_argument("--agent-training-budget", type=_nonnegative, default=None,
                       help="每个工程任务的训练次数预算，0禁用训练 (默认: 3)")
    group.add_argument("--agent-time-budget", type=_positive, default=None,
                       help="每个工程任务的总时间预算秒数 (默认: 18000)")
    group.add_argument("--agent-context-chars", type=_positive, default=None,
                       help="工程任务输入上下文字符预算 (默认: 36000)")
    group.add_argument("--diagnostic-timeout", type=_positive, default=None,
                       help="单次 CPU 诊断超时秒数 (默认: 30)")
    group.add_argument("--data-root", action="append", default=None,
                       help="允许搜索的额外数据根目录，可重复；相对路径按启动目录解析")
    group.add_argument("--resume-agent-session", default=None,
                       help="恢复一个工程任务的 session 路径或 ID，不启动整轮进化")
    group.add_argument("--agent-input", default=None,
                       help="恢复任务时补充的事实或用户输入")
    group.add_argument("--llm-context-tokens", type=_positive, default=None,
                       help="实际模型上下文窗口 tokens；应与服务端配置一致")
    group.add_argument("--llm-max-tokens", type=_positive, default=None,
                       help="单次输出 tokens 上限，必须小于上下文窗口的安全预算")


def apply_runtime_arguments(config, args):
    fields = {
        "agent_runtime": "agent_runtime", "agent_max_steps": "agent_max_steps",
        "agent_training_budget": "agent_training_budget",
        "agent_time_budget": "agent_time_budget_seconds",
        "agent_context_chars": "agent_context_chars",
        "diagnostic_timeout": "agent_diagnostic_timeout",
        "resume_agent_session": "agent_resume_session", "agent_input": "agent_user_input",
        "llm_context_tokens": "llm_max_context_tokens", "llm_max_tokens": "llm_max_tokens",
    }
    for argument, field in fields.items():
        value = getattr(args, argument, None)
        if value is not None:
            setattr(config, field, value)
    roots = getattr(args, "data_root", None)
    if roots is not None:
        if any(not root.strip() for root in roots):
            raise ValueError("--data-root must name a non-empty directory")
        config.agent_data_roots = list(dict.fromkeys(
            os.path.abspath(os.path.expanduser(root)) for root in roots))
    if config.agent_resume_session and getattr(args, "resume_from", None):
        raise ValueError("--resume-agent-session cannot be combined with --resume-from")
    if config.agent_resume_session and config.agent_runtime == "legacy":
        raise ValueError("--resume-agent-session requires --agent-runtime autonomous")
    if config.llm_max_tokens >= config.llm_max_context_tokens * config.llm_prompt_safety_ratio:
        raise ValueError(
            "--llm-max-tokens must be smaller than --llm-context-tokens * "
            f"{config.llm_prompt_safety_ratio:g}; leave room for task and tool observations")
    return config


def _session_directory(config):
    requested = Path(config.agent_resume_session).expanduser()
    if requested.is_absolute() or requested.parent != Path("."):
        return requested.resolve()
    return (Path(config.log_dir).expanduser() / "agent_sessions" / requested).resolve()


def resume_engineering_cli(agent):
    """Resume exactly one engineering task, persist its result, and enforce exit status."""
    from .engineering_agent import run_engineering_task

    if not agent.config.agent_resume_session:
        raise ValueError("No engineering session was selected for resume")
    directory = _session_directory(agent.config)
    try:
        # The existing task.json owns task/mode/project identity. This call does
        # not invoke evolution or evaluate a returned prepared candidate again.
        result = run_engineering_task(agent, "repair", "resume",
                                      resume_path=agent.config.agent_resume_session)
        if not isinstance(result, dict):
            raise ValueError("Engineering task returned no structured result")
    except Exception as exc:
        result = {"status": "INTERRUPTED", "stop_reason": "resume_failed",
                  "error": f"{type(exc).__name__}: {exc}", "session_path": str(directory)}
    if result.get("session_path"):
        directory = Path(result["session_path"]).expanduser().resolve()
    print(f"工程任务恢复: {result.get('status', 'FAILED')} — {result.get('stop_reason', 'unknown')}")
    print(f"Session: {directory}")
    if result.get("required_action"):
        print(f"需要处理: {result['required_action']}")
    if result.get("error"):
        print(f"错误: {result['error']}")
    if directory.is_dir():
        destination = directory / "resume_result.json"
        RuntimeSession._atomic_write(destination, result)
        print(f"恢复结果: {destination}")
    if result.get("status") not in {"SUCCESS", "PROPOSAL_READY", "NO_CHANGES"}:
        raise SystemExit(2 if result.get("status") in {"BLOCKED", "INTERRUPTED"} else 1)
    return result
