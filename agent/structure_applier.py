#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StructureApplier — 模型结构修改应用器 (v2)

基于开源 Agent 项目的最佳实践重写:
- Aider 的 SEARCH/REPLACE diff 格式 — LLM 输出结构化编辑指令, 而非自由代码
- SWE-Agent 的 lint + 执行验证 — 不仅检查语法, 还验证代码能否 import/运行
- OpenHands 的 post-edit 反馈 — 编辑后展示上下文, 让 LLM 检查结果

核心变更 (vs v1):
1. 删除 7 种替换策略 + 多层回退, 只保留 SEARCH/REPLACE + whole_file 两种
2. 删除 _strip_class_wrapper 等预处理, LLM 必须输出精确的 search/replace 块
3. 精确且唯一的 SEARCH 匹配，模糊相似度仅用于失败诊断
4. 新增执行验证 (subprocess import check)
5. 新增 post-edit 上下文展示 (供 LLM 自纠错)

兼容性:
- 新格式: {"edits": [{"search": "...", "replace": "..."}]} — 推荐
- 旧格式: {"new_code": "...", "insert_position": "..."} — 自动转换为新格式后处理
"""

import os
import ast
import re
import json
import shutil
import hashlib
import importlib.util
import logging
import subprocess
import difflib
import time
import uuid
import sys
from pathlib import Path
from typing import Optional, List, Dict, Tuple

logger = logging.getLogger("rec_self_evolve.structure_applier")


class StructureApplier:
    """
    模型结构修改应用器 (v2 — SEARCH/REPLACE 方案)

    工作流程:
    1. 本地文件快照 (创建备份目录)
    2. 逐个应用 SEARCH/REPLACE 编辑块
    3. 语法校验 (ast.parse) + 执行验证 (subprocess import check)
    4. 校验失败 → 从本地快照回滚
    5. 校验成功 → 保留修改 + 生成 post-edit 反馈
    """

    def __init__(self, project_root: str, adapter=None,
                 log_dir: str = "evolve_logs",
                 source_files: List[str] = None):
        """
        Args:
            project_root: 项目根目录路径
            adapter: SeqRecAdapter 实例 (用于获取文件路径映射)
            log_dir: 快照保存目录
            source_files: 需要跟踪的源码文件列表
        """
        self.project_root = str(project_root)
        self._project_root_path = Path(project_root).resolve()
        self.adapter = adapter
        self._applied_changes = []
        # ── 本地快照系统 ──
        self._snapshot_dir = (Path(log_dir) / "rollback_snapshots").resolve()
        self._log_dir = Path(log_dir).resolve()
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._current_snapshot_id = None
        self._source_files = source_files or [
            "models.py", "modules.py", "trainers.py", "datasets.py",
            "utils.py", "error_case_extractor.py", "surprise_eval.py",
            "run_finetune_full.py",
        ]
        self._pre_snapshot_hashes = {}
        # 保留字段兼容旧代码引用
        self._backup_branch = None
        # ── 模糊匹配参数 ──
        self.fuzzy_min_similarity = 0.80  # 模糊匹配最低相似度阈值
        # ── 匹配失败诊断 ──
        self._last_match_diagnostic = None  # 最近一次 SEARCH/REPLACE 失败的详细诊断

    # ════════════════════════════════════════
    # 主入口 — 应用一组结构修改
    # ════════════════════════════════════════

    def apply_structural_changes(self, structural_changes: List[Dict], *,
                                 execute_validation: bool = True) -> Dict:
        """Apply edits atomically; autonomous callers run execution separately."""
        empty_result = {
            "applied_changes": [], "failed_changes": [],
            "files_modified": [], "post_edit_context": {},
        }
        if not structural_changes:
            return {**empty_result, "status": "SUCCESS", "validation_results": {}}
        if not isinstance(structural_changes, list):
            return {**empty_result, "status": "ALL_FAILED", "error": "Changes must be a list"}

        snapshot = self._create_local_snapshot()
        if not snapshot["ok"]:
            return {**empty_result, "status": "ALL_FAILED", "error": snapshot["error"]}
        snapshot_id = snapshot["snapshot_id"]
        applied, failed, files_modified = [], [], set()
        post_edit_context = {}
        validation = {"all_passed": False, "errors": [], "results": {}}
        try:
            for change in structural_changes:
                if not isinstance(change, dict):
                    raise ValueError("Each change must be an object")
                result = self._apply_single_change(change)
                if result["status"] != "APPLIED":
                    failed.append({"change": change, "error": result.get("error", "unknown"),
                                   "result": result})
                    break
                applied.append({"change": change, "result": result})
                files_modified.add(result["file_path"])
                if result.get("post_edit_window"):
                    post_edit_context[result["file_path"]] = result["post_edit_window"]
            if not failed:
                self._validation_checkpoint_id = snapshot_id
                try:
                    if execute_validation:
                        validation = self._validate_all_modified_files(sorted(files_modified))
                    else:
                        validation = self._validate_all_modified_files(
                            sorted(files_modified), execute_validation=False)
                finally:
                    self._validation_checkpoint_id = None
                if not validation["all_passed"]:
                    failed.append({"change": {}, "error": "; ".join(validation.get("errors", []))})
        except Exception as exc:
            logger.exception("Patch transaction failed")
            failed.append({"change": {}, "error": str(exc)})

        if failed:
            rollback = self.restore_checkpoint(snapshot_id)
            reason = "; ".join(entry["error"] for entry in failed)
            details = []
            for entry in failed:
                change = entry.get("change", {})
                result = entry.get("result", {})
                details.append({
                    "target_file": change.get("target_file", "?"),
                    "description": change.get("description", "?"),
                    "edits": change.get("edits", []),
                    "error": entry["error"],
                    "failed_edit_details": result.get("failed_edit_details", []),
                    "original_content_preview": result.get("original_content", "")[:2000],
                })
            validation.update(all_passed=False)
            validation["errors"] = validation.get("errors", []) or [reason]
            validation["summary"] = reason
            return {
                **empty_result,
                "status": ("ROLLBACK" if applied else "ALL_FAILED") if rollback["ok"] else "ERROR",
                "failed_changes": failed,
                "attempted_changes": applied,
                "validation_results": validation,
                "rollback_reason": reason,
                "rollback_result": rollback,
                "snapshot_id": snapshot_id,
                "detailed_failure_info": details,
                "error": reason if rollback["ok"] else f"{reason}; rollback failed: {rollback.get('error')}",
            }

        self._current_snapshot_id = snapshot_id
        self._backup_branch = snapshot_id
        self._applied_changes.extend(applied)
        return {
            "status": "SUCCESS", "applied_changes": applied, "failed_changes": [],
            "validation_results": validation, "files_modified": sorted(files_modified),
            "post_edit_context": post_edit_context, "snapshot_id": snapshot_id,
        }

    # ════════════════════════════════════════
    # 应用单个修改 — 核心逻辑
    # ════════════════════════════════════════

    def _apply_single_change(self, change: Dict) -> Dict:
        """Build a complete file edit in memory before writing it."""
        target_file = change.get("target_file", "")
        if not target_file:
            return {"status": "FAILED", "error": "Missing target_file"}
        file_path = self._resolve_file_path(target_file)
        if not file_path:
            return {"status": "FAILED", "error": f"Invalid or missing project Python file: {target_file}"}
        original_content = Path(file_path).read_text(encoding="utf-8")
        edits = change.get("edits") or self._convert_legacy_format(change, original_content, file_path)
        if not isinstance(edits, list) or not edits:
            return {"status": "FAILED", "error": f"No valid edits for {target_file}"}

        content, edit_results = original_content, []
        for edit_idx, edit in enumerate(edits):
            if not isinstance(edit, dict) or not isinstance(edit.get("search"), str) or not isinstance(edit.get("replace"), str):
                return {"status": "FAILED", "error": f"Invalid edit {edit_idx}: search and replace must be strings"}
            search_text, replace_text = edit["search"], edit["replace"]
            if not search_text:
                if not replace_text:
                    return {"status": "FAILED", "error": f"Edit {edit_idx} has empty search and replacement"}
                # An explicit empty SEARCH remains compatible with append operations.
                result_content, method = content + "\n\n" + replace_text, "append"
            else:
                result_content, method = self._str_replace(content, search_text, replace_text)
            edit_result = {"edit_idx": edit_idx, "method": method, "success": result_content is not None}
            if result_content is None:
                edit_result.update(search_text_preview=search_text[:80], search_text_full=search_text,
                                   match_diagnostic=self._last_match_diagnostic or {})
                edit_results.append(edit_result)
                return {
                    "status": "FAILED", "error": f"Required edit {edit_idx} did not uniquely match {target_file}",
                    "edit_results": edit_results, "failed_edit_details": [edit_result],
                    "original_content": original_content,
                }
            content = result_content
            edit_results.append(edit_result)

        if content == original_content:
            return {"status": "FAILED", "error": f"Edits made no change to {target_file}"}
        syntax_check = self._check_syntax(content, file_path)
        if not syntax_check["passed"]:
            return {"status": "FAILED", "error": f"Generated code has syntax error: {syntax_check.get('error', '')}",
                    "edit_results": edit_results}
        Path(file_path).write_text(content, encoding="utf-8")
        self._clear_bytecode_cache([file_path])
        return {
            "status": "APPLIED", "file_path": file_path, "edit_results": edit_results,
            "post_edit_window": self._generate_post_edit_context(original_content, content, file_path, context_lines=5),
        }

    # ════════════════════════════════════════
    # SEARCH/REPLACE 核心方法 (受 Aider 启发)
    # ════════════════════════════════════════

    def _str_replace(self, content: str, search_text: str, replace_text: str) -> Tuple[Optional[str], str]:
        """Only an exact, unique SEARCH is executable; similarity is diagnostic."""
        matches = [match.start() for match in re.finditer(f"(?={re.escape(search_text)})", content)] if search_text else []
        if len(matches) == 1:
            self._last_match_diagnostic = None
            start = matches[0]
            return content[:start] + replace_text + content[start + len(search_text):], "exact_match"
        _, fuzzy_diagnostic = self._fuzzy_match_with_diagnostic(content, search_text, replace_text)
        diagnostic = self._build_match_failure_diagnostic(content, search_text, fuzzy_diagnostic)
        diagnostic.update(exact_match_count=len(matches),
                          failure_reason="ambiguous_match" if matches else "no_exact_match")
        diagnostic.update(fuzzy_diagnostic or {})
        self._last_match_diagnostic = diagnostic
        return None, "ambiguous_match" if matches else "no_exact_match"

    def _fuzzy_match_with_diagnostic(self, content: str, search_text: str,
                                      replace_text: str) -> Tuple[Optional[str], Optional[Dict]]:
        """
        Level 3: 模糊匹配 — 在 content 中找与 search_text 最相似的代码片段

        返回 (result_content, diagnostic_dict):
        - result_content: 匹配成功时返回替换后的内容, 失败时返回 None
        - diagnostic_dict: 总是返回诊断信息 (best_ratio, closest_start, closest_end, closest_segment)
        """
        content_lines = content.split('\n')
        search_lines = search_text.split('\n')

        if not search_lines or not content_lines:
            return None, {"best_fuzzy_ratio": 0.0, "closest_match_start": None, "closest_match_end": None}

        # 去除 search_lines 中的纯空行 (LLM 经常多写空行)
        search_lines_stripped = [l for l in search_lines if l.strip()]
        if not search_lines_stripped:
            return None, {"best_fuzzy_ratio": 0.0, "closest_match_start": None, "closest_match_end": None}

        n_search = len(search_lines_stripped)
        n_content = len(content_lines)

        # 滑动窗口大小: 从 n_search 向上下浮动 ±30%
        min_window = max(1, n_search - max(1, int(n_search * 0.3)))
        max_window = min(n_content, n_search + max(1, int(n_search * 0.3)))

        best_ratio = 0.0
        best_start = None
        best_end = None

        for window_size in range(min_window, max_window + 1):
            for start in range(n_content - window_size + 1):
                segment = content_lines[start:start + window_size]
                # 去除 segment 中的纯空行用于比较
                segment_stripped = [l for l in segment if l.strip()]
                if not segment_stripped:
                    continue

                # 计算行级相似度
                matcher = difflib.SequenceMatcher(None, segment_stripped, search_lines_stripped)
                ratio = matcher.ratio()

                if ratio > best_ratio:
                    best_ratio = ratio
                    best_start = start
                    best_end = start + window_size

        diagnostic = {
            "best_fuzzy_ratio": round(best_ratio, 4),
            "closest_match_start": best_start,
            "closest_match_end": best_end,
            "closest_match_segment": ('\n'.join(content_lines[best_start:best_end])
                                      if best_start is not None else None),
            "search_text_lines": len(search_lines_stripped),
            "content_total_lines": n_content,
            "threshold": self.fuzzy_min_similarity,
        }

        return None, diagnostic

    def _build_match_failure_diagnostic(self, content: str, search_text: str,
                                          fuzzy_diagnostic: Optional[Dict]) -> Dict:
        """
        构建 SEARCH/REPLACE 匹配失败的详细诊断信息

        包含:
        1. LLM 提供的 search_text 全文 (不截断)
        2. 文件中与 search_text 最相似的代码片段
        3. 各级别匹配的详细结果 (精确、去空白、模糊)
        4. 最相似片段的行号范围和相似度
        5. 文件总行数和 search_text 行数对比

        这些信息将反馈给 LLM, 让它修正 search_text 使之与实际文件内容匹配。
        """
        content_lines = content.split('\n')
        search_lines = search_text.split('\n')

        # ── Level 1 精确匹配失败诊断 ──
        # 找出 search_text 中在 content 中存在的行 vs 不存在的行
        search_lines_in_content = []
        search_lines_not_in_content = []
        for line in search_lines:
            stripped = line.strip()
            if stripped and stripped in content:
                search_lines_in_content.append(line)
            elif stripped:
                search_lines_not_in_content.append(line)

        # ── Level 2 去空白匹配失败诊断 ──
        norm_search = self._normalize_whitespace(search_text)
        norm_content = self._normalize_whitespace(content)
        whitespace_match_found = norm_search in norm_content

        # ── Level 3 模糊匹配失败诊断 ──
        if fuzzy_diagnostic is None:
            fuzzy_diagnostic = {"best_fuzzy_ratio": 0.0}

        # ── 构建最相似片段的上下文 ──
        closest_segment_with_context = None
        if fuzzy_diagnostic.get("closest_match_start") is not None:
            start = fuzzy_diagnostic["closest_match_start"]
            end = fuzzy_diagnostic["closest_match_end"]
            # 扩展上下文: ±3行
            ctx_start = max(0, start - 3)
            ctx_end = min(len(content_lines), end + 3)
            context_lines = []
            for idx in range(ctx_start, ctx_end):
                marker = "►" if start <= idx < end else " "
                context_lines.append(f"{idx + 1:4d}{marker}| {content_lines[idx]}")
            closest_segment_with_context = '\n'.join(context_lines)

        diagnostic = {
            "search_text_full": search_text,  # LLM 提供的完整 search 文本 (不截断)
            "search_text_line_count": len(search_lines),
            "content_total_lines": len(content_lines),
            "level1_exact_match": False,
            "level1_matching_lines": len(search_lines_in_content),
            "level1_non_matching_lines": len(search_lines_not_in_content),
            "level1_non_matching_samples": search_lines_not_in_content[:5],  # 前5个不匹配行
            "level2_whitespace_match": whitespace_match_found,
            "level3_fuzzy_ratio": fuzzy_diagnostic.get("best_fuzzy_ratio", 0.0),
            "level3_fuzzy_threshold": self.fuzzy_min_similarity,
            "closest_match_start_line": fuzzy_diagnostic.get("closest_match_start"),
            "closest_match_end_line": fuzzy_diagnostic.get("closest_match_end"),
            "closest_match_segment_with_context": closest_segment_with_context,
        }

        return diagnostic

    def _smart_insert_fallback(self, content: str, search_text: str,
                                replace_text: str, original_content: str) -> Tuple[Optional[str], str]:
        """
        Level 4: 智能插入回退 — 当 SEARCH/REPLACE 三级匹配全部失败时
        
        针对特定类型的修改, 使用结构化插入策略:
        1. argparse 参数插入: 在最后一个 parser.add_argument 后插入新参数
        2. 类/函数定义追加: 在文件适当位置追加新定义
        
        这是 LLM 看不到精确源码时的关键安全网 — 确保"方向正确但文本不匹配"
        的修改仍能被应用, 而不是直接失败。
        
        Args:
            content: 当前文件内容 (可能已被前面的 edit 修改)
            search_text: LLM 提出的 search 文本 (未能匹配)
            replace_text: LLM 提出的 replace 文本
            original_content: 原始文件内容 (未修改版)
        
        Returns:
            (new_content, method_used) 或 (None, "failed")
        """
        # ── Strategy 1: argparse 参数插入 ──
        # 检测: replace_text 中是否包含 parser.add_argument 行
        new_argparse_lines = self._extract_new_argparse_lines(replace_text)
        if new_argparse_lines:
            result = self._insert_argparse_lines(content, new_argparse_lines)
            if result is not None:
                logger.info(f"Smart insert: added {len(new_argparse_lines)} argparse arguments "
                            f"after last parser.add_argument")
                return result, "smart_argparse_insert"
        
        # ── Strategy 2: 类/函数定义追加 ──
        # 检测: replace_text 中是否包含新的 class 或 def 定义 (不在原文件中)
        new_definitions = self._extract_new_definitions(replace_text, original_content)
        if new_definitions:
            result = self._insert_definitions(content, new_definitions)
            if result is not None:
                logger.info(f"Smart insert: added {len(new_definitions)} new definitions")
                return result, "smart_definition_insert"
        
        logger.info("Smart insert: no applicable strategy found")
        return None, "failed"

    @staticmethod
    def _extract_new_argparse_lines(replace_text: str) -> List[str]:
        """
        从 replace_text 中提取新增的 parser.add_argument 行
        
        只提取那些看起来是新增参数的行 (不含 search_text 中可能已有的参数).
        """
        lines = replace_text.split('\n')
        argparse_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("parser.add_argument(") or \
               stripped.startswith("args_parser.add_argument(") or \
               stripped.startswith("add_argument("):
                argparse_lines.append(line)
        return argparse_lines

    @staticmethod
    def _insert_argparse_lines(content: str, new_lines: List[str]) -> Optional[str]:
        """
        在文件中找到最后一个 parser.add_argument 行, 在其后插入新参数
        
        算法:
        1. 找到 content 中最后一个 parser.add_argument 的行号
        2. 检查新参数是否已经存在 (避免重复插入)
        3. 在最后一个 add_argument 后插入新行
        """
        lines = content.split('\n')
        
        # 找到最后一个 parser.add_argument 的行号
        last_add_arg_idx = -1
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("parser.add_argument(") or \
               stripped.startswith("args_parser.add_argument(") or \
               stripped.startswith("add_argument("):
                last_add_arg_idx = idx
        
        if last_add_arg_idx == -1:
            # 文件中没有 parser.add_argument — 无法智能插入
            return None
        
        # 检查新参数是否已经存在 (避免重复插入)
        for new_line in new_lines:
            # 提取参数名 (--xxx)
            arg_name_match = re.search(r"add_argument\s*\(\s*['\"]--(\w+)['\"]", new_line)
            if arg_name_match:
                arg_name = arg_name_match.group(1)
                # 检查 content 中是否已有这个参数
                if f"--{arg_name}" in content:
                    logger.info(f"Smart insert: --{arg_name} already exists, skipping")
                    new_lines = [l for l in new_lines if f"--{arg_name}" not in l]
        
        if not new_lines:
            # 所有参数都已存在
            return None
        
        # 获取最后一个 add_argument 的缩进
        last_line = lines[last_add_arg_idx]
        indent = len(last_line) - len(last_line.lstrip())
        indent_str = last_line[:indent] if indent > 0 else "    "
        
        # 规范化新行的缩进 (与最后一行一致)
        normalized_lines = []
        for line in new_lines:
            stripped = line.strip()
            if stripped:
                normalized_lines.append(indent_str + stripped)
        
        # 在最后一个 add_argument 后插入 (保持空行风格一致)
        # 查找 last_add_arg_idx 后的空行区域
        insert_idx = last_add_arg_idx + 1
        
        # 插入新行
        result_lines = lines[:insert_idx] + normalized_lines + lines[insert_idx:]
        return '\n'.join(result_lines)

    @staticmethod
    def _extract_new_definitions(replace_text: str, original_content: str) -> List[str]:
        """
        从 replace_text 中提取不在原文件中的新类/函数定义
        
        只提取那些是"新增定义"的行块 (原文件中不存在该名称的 class/def).
        """
        # 找出 replace_text 中的所有定义名称
        new_names = set()
        for match in re.finditer(r'(?:class|def)\s+(\w+)\s*\(', replace_text):
            new_names.add(match.group(1))
        
        # 找出原文件中已有的定义名称
        existing_names = set()
        for match in re.finditer(r'(?:class|def)\s+(\w+)\s*\(', original_content):
            existing_names.add(match.group(1))
        
        # 只保留真正新增的定义
        truly_new = new_names - existing_names
        
        if not truly_new:
            return []
        
        # 提取新增定义的完整代码块
        new_blocks = []
        for name in truly_new:
            # 在 replace_text 中找到这个定义的代码块
            pattern = rf'(?:class|def)\s+{name}\s*\('
            match = re.search(pattern, replace_text)
            if match:
                # 从匹配位置开始, 找到定义的结束
                start_idx = match.start()
                # 查找定义结束位置 (缩进回退到同级或更低)
                lines = replace_text[start_idx:].split('\n')
                if lines:
                    first_indent = len(lines[0]) - len(lines[0].lstrip())
                    end_idx = 1
                    for i in range(1, len(lines)):
                        stripped = lines[i].strip()
                        if not stripped:
                            end_idx = i + 1
                            continue
                        line_indent = len(lines[i]) - len(lines[i].lstrip())
                        if line_indent <= first_indent and stripped:
                            break
                        end_idx = i + 1
                    block = '\n'.join(lines[:end_idx])
                    new_blocks.append(block)
        
        return new_blocks

    @staticmethod
    def _insert_definitions(content: str, new_blocks: List[str]) -> Optional[str]:
        """
        在文件末尾 (或适当位置) 插入新定义
        
        简化策略: 在文件末尾追加, 但避免破坏文件结构.
        """
        if not new_blocks:
            return None
        
        # 在文件末尾追加, 确保不会在函数内部插入
        lines = content.split('\n')
        
        # 找到文件最后一个非空行
        last_non_empty = len(lines) - 1
        while last_non_empty >= 0 and not lines[last_non_empty].strip():
            last_non_empty -= 1
        
        # 在最后非空行后插入新定义
        insert_position = last_non_empty + 1
        
        # 添加分隔空行
        new_content_lines = lines[:insert_position] + [''] + new_blocks + ['']
        result = '\n'.join(new_content_lines)
        
        return result

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """
        规范化空白: 去除连续空行, 去除行尾空格, 去除首尾空行
        用于 Level 2 去空白匹配
        
        修复 Bug B: 原来这段代码被嵌在 _insert_definitions 的 return 之后成为不可达死代码,
        导致 _strip_whitespace_match 调用 self._normalize_whitespace 时触发 AttributeError.
        现在将其提取为独立的 staticmethod.
        """
        lines = text.split('\n')
        # 去除行尾空格
        lines = [line.rstrip() for line in lines]
        # 去除首尾空行
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        # 压缩连续空行为单个空行
        result = []
        prev_empty = False
        for line in lines:
            if not line.strip():
                if not prev_empty:
                    result.append('')
                prev_empty = True
            else:
                result.append(line)
                prev_empty = False
        return '\n'.join(result)

    def _strip_whitespace_match(self, content: str, search_text: str, replace_text: str) -> Optional[str]:
        """
        Level 2: 去空白后匹配

        将 content 和 search_text 都做空白规范化, 然后在规范化后的 content 中查找.
        找到后, 映射回原始 content 中的位置, 执行替换.
        """
        norm_search = self._normalize_whitespace(search_text)
        norm_content = self._normalize_whitespace(content)

        if norm_search not in norm_content:
            return None

        # 找到匹配位置 — 需要映射回原始 content
        # 策略: 用行号映射. 规范化后的行号 → 原始行号
        norm_content_lines = norm_content.split('\n')
        norm_search_lines = norm_search.split('\n')

        # 找到 norm_search 在 norm_content 中开始的行号
        match_start_line = None
        for i in range(len(norm_content_lines) - len(norm_search_lines) + 1):
            segment = '\n'.join(norm_content_lines[i:i + len(norm_search_lines)])
            if segment == norm_search:
                match_start_line = i
                break

        if match_start_line is None:
            return None

        # 映射回原始行号
        # 构建 norm_line_idx → original_line_idx 映射
        original_lines = content.split('\n')
        norm_to_orig = self._build_line_mapping(original_lines)

        orig_start = norm_to_orig.get(match_start_line)
        # end: match_start_line + len(norm_search_lines) - 1 在 norm 中的行号
        norm_end_line = match_start_line + len(norm_search_lines) - 1
        orig_end = norm_to_orig.get(norm_end_line)

        if orig_start is None or orig_end is None:
            return None

        # 执行替换: 替换 original_lines[orig_start:orig_end+1] 为 replace_text
        new_lines = original_lines[:orig_start] + replace_text.split('\n') + original_lines[orig_end + 1:]
        return '\n'.join(new_lines)

    @staticmethod
    def _build_line_mapping(original_lines: List[str]) -> Dict[int, int]:
        """
        构建规范化行号 → 原始行号的映射

        规范化会压缩连续空行和去除首尾空行, 所以行号会偏移.
        """
        mapping = {}
        norm_idx = 0
        prev_empty = False
        leading_empty_done = False

        for orig_idx, line in enumerate(original_lines):
            stripped = line.rstrip().strip()
            if not stripped:
                # 空行
                if not leading_empty_done:
                    # 首部空行 → 跳过, 不映射
                    continue
                if prev_empty:
                    # 连续空行 → 跳过, 不映射
                    continue
                # 单个空行 → 映射
                mapping[norm_idx] = orig_idx
                norm_idx += 1
                prev_empty = True
            else:
                leading_empty_done = True
                mapping[norm_idx] = orig_idx
                norm_idx += 1
                prev_empty = False

        return mapping

    def _fuzzy_match(self, content: str, search_text: str, replace_text: str) -> Optional[str]:
        """Compatibility entry point: approximate matches only produce diagnostics."""
        _, diagnostic = self._fuzzy_match_with_diagnostic(content, search_text, replace_text)
        self._last_match_diagnostic = self._build_match_failure_diagnostic(content, search_text, diagnostic)
        return None

    # ════════════════════════════════════════
    # 旧格式转换 (兼容性)
    # ════════════════════════════════════════

    def _convert_legacy_format(self, change: Dict, original_content: str,
                                file_path: str) -> List[Dict]:
        """
        将旧格式 (new_code + insert_position) 转换为 SEARCH/REPLACE 格式

        旧格式:
          {"new_code": "...", "insert_position": "replace_function",
           "target_class_or_function": "SelfAttention.forward"}

        转换策略:
        1. 用 AST 在 original_content 中找到目标代码片段
        2. 将找到的代码片段作为 search_text, new_code 作为 replace_text
        3. 如果找不到 → 尝试 whole_file 替换 (如果 new_code 是完整文件)

        注意: 这是一种降级策略 — 旧格式的可靠性远低于 SEARCH/REPLACE.
        建议所有 prompt 都迁移到新格式后, 删除此方法.
        """
        new_code = change.get("new_code", "")
        insert_position = change.get("insert_position", "replace_function")
        target_name = change.get("target_class_or_function", "")

        if not new_code:
            return []

        # 清理 new_code
        new_code = self.clean_new_code(new_code)

        if insert_position in {"whole_file", "replace_file"}:
            return [{"search": original_content, "replace": new_code}]
        if insert_position in {"append", "append_to_file"}:
            return [{"search": "", "replace": new_code}]

        # ── 尝试在文件中找到目标代码片段 ──
        search_text = self._find_target_code(original_content, target_name, insert_position)

        if search_text:
            # 成功找到 → 构建 SEARCH/REPLACE
            return [{"search": search_text, "replace": new_code}]

        return []

    def _find_target_code(self, content: str, target_name: str,
                          insert_position: str) -> Optional[str]:
        """
        在文件内容中查找 target_name 对应的代码片段

        用于旧格式转换时, 构建 SEARCH/REPLACE 的 search 部分.
        """
        if not target_name:
            return None

        try:
            tree = ast.parse(content)
        except SyntaxError:
            return None if "." in target_name else self._find_target_regex(content, target_name)

        if "." in target_name:
            class_name, method_name = target_name.split(".", 1)
            method_name = method_name.split("(")[0]  # 剥离参数签名

            # 查找类中的方法
            for node in ast.iter_child_nodes(tree):
                if isinstance(node, ast.ClassDef) and node.name == class_name:
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if item.name == method_name:
                                lines = content.split('\n')
                                return '\n'.join(lines[item.lineno - 1:item.end_lineno])
            return None
        else:
            # 查找顶层函数/类
            for node in ast.iter_child_nodes(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name == target_name:
                        lines = content.split('\n')
                        return '\n'.join(lines[node.lineno - 1:node.end_lineno])
                if isinstance(node, ast.ClassDef):
                    if node.name == target_name:
                        lines = content.split('\n')
                        return '\n'.join(lines[node.lineno - 1:node.end_lineno])

        # AST 查找失败 → regex 后备
        return self._find_target_regex(content, target_name)

    @staticmethod
    def _find_target_regex(content: str, target_name: str) -> Optional[str]:
        """
        用 regex 在文件内容中查找目标定义的代码片段

        简化版 regex — 只处理顶层 def/class, 不处理嵌套.
        """
        if "." in target_name:
            # "ClassName.method_name" → 查找类定义
            class_name = target_name.split(".", 1)[0]
            pattern = rf'^class\s+{class_name}\s*\([^)]*\)\s*:'
            match = re.search(pattern, content, re.MULTILINE)
            if not match:
                return None
            # 找到类定义头 → 用缩进确定范围
            lines = content.split('\n')
            start_idx = content[:match.start()].count('\n')
            # 找到类的结束
            class_indent = len(lines[start_idx]) - len(lines[start_idx].lstrip())
            end_idx = len(lines)
            for idx in range(start_idx + 1, len(lines)):
                stripped = lines[idx].strip()
                if not stripped:
                    continue
                line_indent = len(lines[idx]) - len(lines[idx].lstrip())
                if line_indent <= class_indent:
                    end_idx = idx
                    break
            return '\n'.join(lines[start_idx:end_idx])
        else:
            # 顶层函数
            pattern = rf'^def\s+{target_name}\s*\('
            match = re.search(pattern, content, re.MULTILINE)
            if not match:
                return None
            lines = content.split('\n')
            start_idx = content[:match.start()].count('\n')
            func_indent = len(lines[start_idx]) - len(lines[start_idx].lstrip())
            end_idx = len(lines)
            for idx in range(start_idx + 1, len(lines)):
                stripped = lines[idx].strip()
                if not stripped:
                    continue
                line_indent = len(lines[idx]) - len(lines[idx].lstrip())
                if line_indent <= func_indent:
                    end_idx = idx
                    break
            return '\n'.join(lines[start_idx:end_idx])

    # ════════════════════════════════════════
    # Post-Edit 反馈 (受 SWE-Agent/OpenHands 启发)
    # ════════════════════════════════════════

    def _generate_post_edit_context(self, original_content: str, new_content: str,
                                      file_path: str, context_lines: int = 5) -> Optional[str]:
        """
        生成 post-edit 反馈 — 展示修改区域前后 N 行的上下文

        让 LLM 检查修改是否正确, 发现重复代码/缩进错误等问题.
        这是 SWE-Agent 和 OpenHands 证明有效的关键机制.

        Args:
            original_content: 修改前的文件内容
            new_content: 修改后的文件内容
            file_path: 文件路径
            context_lines: 上下文行数

        Returns:
            str: 包含行号的修改区域上下文, 或 None
        """
        # 用 diff 找到修改的行范围
        orig_lines = original_content.split('\n')
        new_lines = new_content.split('\n')

        diff = difflib.SequenceMatcher(None, orig_lines, new_lines)
        changes = diff.get_opcodes()

        # 找到所有修改行的范围
        modified_ranges = []
        for tag, i1, i2, j1, j2 in changes:
            if tag != 'equal':
                modified_ranges.append((j1, j2))

        if not modified_ranges:
            return None

        # 合合连续的修改范围, 加上上下文
        min_line = max(0, modified_ranges[0][0] - context_lines)
        max_line = min(len(new_lines), modified_ranges[-1][1] + context_lines)

        # 展示带行号的上下文
        window_lines = []
        for idx in range(min_line, max_line):
            marker = "►" if any(j1 <= idx < j2 for j1, j2 in modified_ranges) else " "
            window_lines.append(f"{idx + 1:4d}{marker}| {new_lines[idx]}")

        filename = os.path.basename(file_path)
        context_str = f"=== Post-edit context for {filename} ===\n"
        context_str += '\n'.join(window_lines)
        context_str += f"\n=== End of context (total {len(new_lines)} lines) ==="

        return context_str

    # ════════════════════════════════════════
    # 校验 — 语法 + 执行验证
    # ════════════════════════════════════════

    def _validate_all_modified_files(self, file_paths: List[str], *,
                                     execute_validation: bool = True) -> Dict:
        """
        校验所有修改后的文件

        三级验证:
        1. Python 语法 (ast.parse)
        2. Import 完整性 (subprocess import check)
        3. 关键符号存在性 (class/function 定义检查)
        """
        results = {}
        all_passed = True
        errors = []
        self._clear_bytecode_cache(file_paths)

        for file_path in file_paths:
            if not os.path.exists(file_path):
                results[file_path] = {"passed": False, "error": "File not found"}
                all_passed = False
                errors.append(f"{file_path}: not found")
                continue

            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # 检查 1: Python 语法
            syntax_result = self._check_syntax(content, file_path)
            if not syntax_result["passed"]:
                results[file_path] = syntax_result
                all_passed = False
                errors.append(f"{file_path}: syntax error — {syntax_result.get('error', '')}")
                continue

            # 检查 2: 执行验证 (import check)
            exec_result = (self._validate_by_execution(file_path) if execute_validation else
                           {"passed": True, "detail": "Execution deferred to explicit diagnostic/training tools"})
            if not exec_result["passed"]:
                results[file_path] = exec_result
                all_passed = False
                errors.append(f"{file_path}: import error — {exec_result.get('error', '')}")
                continue

            # 检查 3: 关键符号存在性
            symbol_result = self._check_critical_symbols(content, file_path)
            if not symbol_result["passed"]:
                results[file_path] = symbol_result
                all_passed = False
                errors.append(f"{file_path}: missing critical symbols — {symbol_result.get('missing', [])}")
                continue

            results[file_path] = {
                "passed": True,
                "syntax_check": syntax_result,
                "exec_check": exec_result,
                "symbol_check": symbol_result,
            }

        summary = " | ".join([
            f"{os.path.basename(k)}: {'✓' if v['passed'] else '✗'}"
            for k, v in results.items()
        ]) if results else "No files to validate"

        return {
            "all_passed": all_passed,
            "results": results,
            "errors": errors,
            "summary": summary,
        }

    @staticmethod
    def _check_syntax(content: str, file_path: str) -> Dict:
        """Python 语法检查 (ast.parse)"""
        try:
            ast.parse(content)
            return {"passed": True, "detail": "AST parse OK"}
        except SyntaxError as e:
            return {
                "passed": False,
                "error": f"SyntaxError at line {e.lineno}: {e.msg}",
                "line": e.lineno,
            }

    def _validate_by_execution(self, file_path: str) -> Dict:
        """
        执行验证: 尝试 import 修改后的模块

        在 subprocess 中运行 python -c "import module",
        检查模块能否被成功加载 (不抛 ImportError/NameError 等).

        **重要**: 如果文件包含不在 if __name__ == '__main__' 保护下的
        top-level main() / 函数调用, 则跳过 import 验证。
        这类 "script-style" 文件 (如 run_finetune_full.py) 在 import 时
        会执行 main() 导致无关的运行时错误, 从而误判为验证失败。

        三级策略:
        1. 检测 top-level 可执行调用 → 跳过 import, 只做语法检查
        2. 安全文件 → 正常 import 验证
        3. import 失败 → 报告错误
        """
        filename = os.path.basename(file_path)
        module_name = filename.replace('.py', '')

        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # ── Step 1: 检测 "script-style" 文件 ──
        # 如果文件有不在 if __name__ == '__main__' 下的 top-level
        # 函数调用 (如 main()), import 时会执行这些调用, 导致误判。
        if self._has_unprotected_top_level_calls(content):
            logger.info(
                f"Validation: skipping import for script-style file {filename} "
                f"(has unprotected top-level calls). AST syntax check is sufficient."
            )
            return {
                "passed": True,
                "detail": f"Skipped import for script-style file {filename} "
                          f"(unprotected top-level calls detected). "
                          f"Syntax check passed instead."
            }

        # ── Step 2: 正常 import 验证 ──
        normalized_root = str(self._project_root_path)
        recmodel_dir = os.path.join(normalized_root, "Recmodel")
        python_path = os.pathsep.join([normalized_root, recmodel_dir, os.path.dirname(file_path)])

        # 尝试 import
        relative = Path(file_path).relative_to(self._project_root_path).with_suffix("")
        module_name = ".".join(relative.parts)
        import_cmd = (
            "import importlib.util, sys; "
            "name, path = sys.argv[1:]; "
            "spec = importlib.util.spec_from_file_location(name, path); "
            "module = importlib.util.module_from_spec(spec); "
            "sys.modules[name] = module; "
            "spec.loader.exec_module(module); print('OK')"
        )

        try:
            result = subprocess.run(
                [sys.executable, "-c", import_cmd, module_name, str(Path(file_path).resolve())],
                capture_output=True, text=True, timeout=10,
                cwd=self.project_root,
                env={**os.environ, "PYTHONPATH": python_path},
            )
            if result.returncode == 0 and "OK" in result.stdout:
                return {"passed": True, "detail": f"import {module_name} OK"}
            else:
                error_msg = result.stderr.strip() or result.stdout.strip()
                # 只报告前 500 字符的错误
                error_msg = error_msg[:500]
                return {"passed": False, "error": f"import {module_name} failed: {error_msg}"}
        except subprocess.TimeoutExpired:
            return {"passed": False, "error": f"import {module_name} timed out (10s)"}
        except Exception as e:
            return {"passed": False, "error": f"import check exception: {e}"}

    @staticmethod
    def _has_unprotected_top_level_calls(content: str) -> bool:
        """
        检测文件是否包含不在 if __name__ == '__main__' 保护下的
        top-level 函数/方法调用。

        "script-style" 文件 (如 run_finetune_full.py) 的典型特征:
        - 文件末尾有裸露的 main() 或其他函数调用
        - 这些调用不在 if __name__ == '__main__' 块内

        如果 import 这样的文件, 会立即执行这些 top-level 调用,
        导致数据加载、参数解析等运行时错误, 误判为验证失败。

        算法:
        1. 用 AST 解析文件, 找出所有 top-level Expr 节点 (即非赋值、非定义的语句)
        2. 检查这些 Expr 是否是函数调用 (Call)
        3. 过滤掉在 if __name__ == '__main__' 块内的调用
        4. 如果剩余任何函数调用 → 返回 True
        """
        try:
            tree = ast.parse(content)
        except SyntaxError:
            # 语法错误时无法检测, 保守返回 True (跳过 import)
            return True

        # 找出 if __name__ == '__main__' 块保护的行范围
        protected_ranges = []  # [(start_line, end_line)]
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.If):
                # 检查是否是 if __name__ == '__main__' 或 if __name__ == "__main__"
                test = node.test
                if isinstance(test, ast.Compare):
                    if isinstance(test.left, ast.Name) and test.left.id == '__name__':
                        for comp in test.comparators:
                            if isinstance(comp, ast.Constant) and comp.value == '__main__':
                                protected_ranges.append(
                                    (node.lineno, node.end_lineno or node.lineno + 100)
                                )

        # 检查 top-level Expr 中的函数调用
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                # 检查是否在 protected_ranges 内
                line = node.lineno
                is_protected = any(
                    start <= line <= end for start, end in protected_ranges
                )
                if not is_protected:
                    # 发现不在 __main__ 保护下的 top-level 函数调用
                    call_name = ""
                    if isinstance(node.value.func, ast.Name):
                        call_name = node.value.func.id
                    elif isinstance(node.value.func, ast.Attribute):
                        call_name = node.value.func.attr
                    logger.info(
                        f"Detected unprotected top-level call: {call_name}() "
                        f"at line {line}"
                    )
                    return True

        return False

    def _check_critical_symbols(self, content: str, file_path: str) -> Dict:
        """Preserve protected symbols that actually existed before this patch."""
        filename = os.path.basename(file_path)
        critical_symbols = {
            "models.py": ["class SASRec", "class SRModel", "def finetune", "def add_position_embedding"],
            "modules.py": ["class SelfAttention", "class Intermediate", "class EncoderLayer",
                           "class Encoder", "class LayerNorm"],
            "trainers.py": ["def _get_loss", "def acc_metric"],
        }
        required = critical_symbols.get(filename, [])
        checkpoint_id = getattr(self, "_validation_checkpoint_id", None) or self._current_snapshot_id
        if checkpoint_id:
            relative = Path(file_path).relative_to(self._project_root_path)
            original_path = self._snapshot_dir / checkpoint_id / "files" / relative
            if original_path.is_file():
                original = original_path.read_text(encoding="utf-8")
                required = [symbol for symbol in required if symbol in original]
            else:
                required = []
        else:
            # Standalone validation has no pre-edit contract to compare against.
            required = []
        missing = [sym for sym in required if sym not in content]
        if missing:
            return {"passed": False, "missing": missing}
        return {"passed": True, "found": required}

    # ════════════════════════════════════════
    # 文件路径解析
    # ════════════════════════════════════════

    _EXCLUDED_DIRS = {
        ".git", ".hg", ".svn", ".venv", "venv", "env", ".env", ".tox",
        "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "site-packages",
        "node_modules", "logs", "logs_v2", "evolve_logs", "rollback_snapshots",
    }

    def _managed_path(self, path: Path) -> Optional[Path]:
        """Return a safe project Python path, rejecting traversal and symlinks."""
        root = self._project_root_path
        if not path.is_absolute():
            path = root / path
        try:
            try:
                lexical_relative = path.relative_to(root)
            except ValueError:
                lexical_relative = path.relative_to(Path(os.path.abspath(self.project_root)))
                path = root / lexical_relative
            if ".." in lexical_relative.parts:
                return None
            if any(part in self._EXCLUDED_DIRS for part in lexical_relative.parts[:-1]):
                return None
            current = root
            for part in lexical_relative.parts:
                current = current / part
                if current.is_symlink() or (current.is_dir() and (current / "pyvenv.cfg").is_file()):
                    return None
            resolved = path.resolve()
            resolved.relative_to(root)
            if resolved.suffix != ".py":
                return None
            for excluded in (self._snapshot_dir, self._log_dir):
                if excluded != root and resolved.is_relative_to(excluded):
                    return None
            return resolved
        except (ValueError, OSError, RuntimeError):
            return None

    def _managed_files(self) -> Dict[str, Path]:
        """Inventory all project Python files, retaining relative subdirectories."""
        root = self._project_root_path
        files = {}
        for directory, dirnames, filenames in os.walk(root, followlinks=False):
            base = Path(directory)
            dirnames[:] = sorted(name for name in dirnames
                                 if name not in self._EXCLUDED_DIRS
                                 and not (base / name).is_symlink()
                                 and not (base / name / "pyvenv.cfg").is_file()
                                 and (base / name).resolve() != self._snapshot_dir
                                 and ((base / name).resolve() != self._log_dir or self._log_dir == root))
            for name in sorted(filenames):
                candidate = self._managed_path(base / name)
                if candidate and candidate.is_file():
                    files[candidate.relative_to(root).as_posix()] = candidate
        return files

    def _resolve_file_path(self, target_file: str) -> Optional[str]:
        """Resolve an existing source alias only within the managed project tree."""
        if not isinstance(target_file, str) or not target_file:
            return None
        target = Path(target_file)
        # Do not allow traversal to become valid through an adapter alias.
        if ".." in target.parts:
            return None
        root = self._project_root_path
        candidates = [target if target.is_absolute() else root / target]
        if candidates[0].exists() or candidates[0].is_symlink():
            direct_path = self._managed_path(candidates[0])
            return str(direct_path) if direct_path and direct_path.is_file() else None
        if not target.is_absolute():
            candidates.append(root / "Recmodel" / target)
            source_map = getattr(self.adapter, "SOURCE_FILE_MAP", {})
            if target_file in source_map:
                candidates.extend([root / source_map[target_file], root / "Recmodel" / source_map[target_file]])
        for candidate in candidates:
            safe_path = self._managed_path(candidate)
            if safe_path and safe_path.is_file():
                return str(safe_path)
        return None

    def create_checkpoint(self) -> str:
        """Save an immutable complete Python-source checkpoint; raise on failure.

        This does not change the last-patch rollback pointer. Callers can retain
        this ID for an experiment baseline or historical best independently.
        """
        if not self._project_root_path.is_dir():
            raise FileNotFoundError(f"Project root does not exist: {self.project_root}")
        snapshot_id = f"snap_{uuid.uuid4().hex}"
        snapshot_subdir = self._snapshot_dir / snapshot_id
        snapshot_subdir.mkdir(exist_ok=False)
        hashes = {}
        try:
            for relative, source in self._managed_files().items():
                destination = snapshot_subdir / "files" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                hashes[relative] = hashlib.sha256(destination.read_bytes()).hexdigest()
            meta = {
                "version": 2, "snapshot_id": snapshot_id,
                "project_root": str(self._project_root_path),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "saved_files": sorted(hashes), "file_hashes": hashes,
            }
            (snapshot_subdir / "_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception:
            shutil.rmtree(snapshot_subdir, ignore_errors=True)
            raise
        self._pre_snapshot_hashes = hashes
        return snapshot_id

    def restore_checkpoint(self, snapshot_id: str) -> Dict:
        """Restore an exact checkpoint, also removing subsequently added Python files.

        Validate every manifest path and checksum before touching project files.
        A failed restore is reported as ok=False and must not be called a rollback.
        """
        restored, removed = [], []
        try:
            if not isinstance(snapshot_id, str) or not re.fullmatch(r"snap_[A-Za-z0-9_-]+", snapshot_id):
                raise ValueError("Invalid checkpoint ID")
            snapshot_subdir = self._snapshot_dir / snapshot_id
            if snapshot_subdir.is_symlink():
                raise ValueError("Checkpoint may not be a symlink")
            meta = json.loads((snapshot_subdir / "_meta.json").read_text(encoding="utf-8"))
            if meta.get("version") != 2 or meta.get("project_root") != str(self._project_root_path):
                raise ValueError("Checkpoint does not belong to this project or has an unsupported format")
            saved_files = meta.get("saved_files")
            if not isinstance(saved_files, list) or len(set(saved_files)) != len(saved_files):
                raise ValueError("Invalid checkpoint manifest")
            sources = {}
            for relative in saved_files:
                if not isinstance(relative, str) or Path(relative).is_absolute():
                    raise ValueError("Invalid checkpoint file path")
                target = self._managed_path(Path(relative))
                source = snapshot_subdir / "files" / relative
                if target is None or not source.resolve().is_relative_to(snapshot_subdir.resolve()):
                    raise ValueError(f"Unsafe checkpoint path: {relative}")
                expected_hash = meta.get("file_hashes", {}).get(relative)
                if not expected_hash or hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash:
                    raise ValueError(f"Checkpoint checksum mismatch: {relative}")
                sources[relative] = (source, target)
            current_files = self._managed_files()
            for relative, (source, target) in sources.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                restored.append(relative)
            for relative, target in current_files.items():
                if relative not in sources:
                    target.unlink()
                    removed.append(relative)
            self._clear_bytecode_cache([target for _, target in sources.values()] + list(current_files.values()))
            verification_ok = all(
                hashlib.sha256(target.read_bytes()).hexdigest() == meta["file_hashes"][relative]
                for relative, (_, target) in sources.items()
            )
            if not verification_ok:
                raise OSError("Checkpoint restoration verification failed")
            return {"ok": True, "restored_files": restored, "removed_files": removed,
                    "verification_ok": True, "snapshot_id": snapshot_id}
        except Exception as exc:
            logger.error("Checkpoint restore failed: %s", exc)
            return {"ok": False, "restored_files": restored, "removed_files": removed,
                    "verification_ok": False, "snapshot_id": snapshot_id, "error": str(exc)}

    def _create_local_snapshot(self) -> Dict:
        """Compatibility wrapper for legacy callers."""
        try:
            snapshot_id = self.create_checkpoint()
            return {"ok": True, "snapshot_id": snapshot_id,
                    "saved_files": sorted(self._pre_snapshot_hashes)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _clear_bytecode_cache(self, file_paths) -> None:
        """Invalidate timestamp/size-based pycs after edits and metadata-preserving restores."""
        for file_path in file_paths:
            source = self._managed_path(Path(file_path))
            if source is None:
                continue
            relative = source.relative_to(self._project_root_path)
            aliases = {source, Path(os.path.abspath(self.project_root)) / relative}
            cache_dirs = {source.parent / "__pycache__"}
            for alias in aliases:
                # Honor PYTHONPYCACHEPREFIX (including macOS's system default).
                cache_dirs.add(Path(importlib.util.cache_from_source(str(alias))).parent)
            for cache_dir in cache_dirs:
                if cache_dir.is_dir() and not cache_dir.is_symlink():
                    for cached in cache_dir.glob(source.stem + ".*.pyc"):
                        if cached.is_file() or cached.is_symlink():
                            cached.unlink()
            legacy_cache = source.with_suffix(".pyc")
            if legacy_cache.is_file() or legacy_cache.is_symlink():
                legacy_cache.unlink()

    def _local_rollback(self, snapshot_id: str) -> Dict:
        return self.restore_checkpoint(snapshot_id)

    def rollback_last_changes(self) -> Dict:
        """Undo the last successful patch; preserve the pointer if restoration fails."""
        if not self._current_snapshot_id:
            return {"ok": False, "error": "No snapshot available for rollback"}
        result = self.restore_checkpoint(self._current_snapshot_id)
        if result["ok"]:
            self._current_snapshot_id = None
            self._backup_branch = None
            self._applied_changes = []
        return result

    # ════════════════════════════════════════
    # 工具方法
    # ════════════════════════════════════════

    def get_applied_changes_summary(self) -> str:
        """获取已应用的修改摘要"""
        if not self._applied_changes:
            return "No structural changes applied yet"
        parts = []
        for entry in self._applied_changes:
            change = entry.get("change", {})
            desc = change.get("description", "?")[:80]
            target = change.get("target_class_or_function", "?")
            file = change.get("target_file", "?")
            parts.append(f"  [{file}] {target}: {desc}")
        return "\n".join(parts)

    @staticmethod
    def clean_new_code(raw_code: str) -> str:
        """
        清理 markdown 包裹，不猜测或删除任何 Python 源码行。

        注意: 此方法仅用于旧格式兼容. 新格式 (SEARCH/REPLACE) 不需要此处理.
        """
        code = raw_code.strip('\n')
        # 移除 markdown 代码块标记
        code = re.sub(r'^```(?:python|py)?[ \t]*\r?\n', '', code)
        code = re.sub(r'\r?\n?```[ \t]*$', '', code)

        return code
