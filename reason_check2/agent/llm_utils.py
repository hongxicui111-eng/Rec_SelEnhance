#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM 交互共享工具 — 供 core.py 和 hypothesis_verification_agent.py 共用的 LLM 交互基础设施

提取的共享功能:
  1. 健壮 JSON 解析 (多策略: 标准→literal_eval→修复→模糊匹配)
  2. JSON block 提取 (markdown code block / 裸 JSON)
  3. JSON 错误诊断 (定位错误位置 + 人类可读描述)
  4. LLM 调用 + 解析 + 自动重试 (带错误反馈的闭环)
  5. 代码响应清理 (去掉 markdown 标记、行号前缀、解释文字)
  6. Markdown wrapper 清理 (只去包裹, 保留内容)

设计原则:
  - 所有函数为纯函数或独立类方法, 不依赖 self (可被任何模块直接导入使用)
  - LLMRetryHelper 提供 call_and_parse_with_retry 方法, 需要 llm_client 实例
  - 不包含任何预定义 prompt 内容 (prompt 由各模块自行管理)
"""

import json
import re
import logging
import ast
from typing import Dict, Optional, Callable

logger = logging.getLogger("rec_self_evolve.llm_utils")


# ════════════════════════════════════════
# 思考模式前缀清理
# ════════════════════════════════════════

def _strip_thinking_prefix(response: str) -> str:
    """
    截断 thinking 模型的思考过程，只保留实际回复部分
    
    Thinking 模型（如 Qwen3/Qwen3.5）在思考模式下会首先输出一段思考内容，
    以 </think> 标记结束思考块，之后才是实际回复。思考过程中可能包含 JSON
    代码块等干扰内容，需要在 JSON 提取之前先截断。
    
    示例:
        输入:
            <think>
            [思考过程...]
            ```json
            { "key": "value" }  ← 思考中的示例 JSON，非实际输出
            ```
            </think>
            { "real_key": "real_value" }  ← 实际输出
            
        输出:
            { "real_key": "real_value" }
    
    Args:
        response: LLM 原始响应文本
        
    Returns:
        如果检测到 </think> 标记，返回标记之后的内容；
        否则返回原始响应（非 thinking 模式或没有 thinking 内容）
    """
    if not response:
        return response
    
    # 匹配思考模型结束标记 </think>
    # 思考模型的输出格式: <think>...思考内容...</think>\n实际回复
    # 我们只需要找到 </think> 标记，截断之前的一切思考内容
    match = re.search(r'</think>\s*', response)
    if match:
        end_pos = match.end()
        result = response[end_pos:].strip()
        if result:
            logger.debug(
                f"Stripped thinking prefix: {len(response)} chars → "
                f"{len(result)} chars (</think> at pos {match.start()})"
            )
            return result
    
    return response


# ════════════════════════════════════════
# JSON 解析工具 (多策略健壮解析)
# ════════════════════════════════════════


def _fix_literal_newlines_in_json_strings(json_str: str) -> str:
    """
    Bug Q 修复: 将 JSON 字符串值中的换行符替换为 \n 转义序列
    
    LLM 在输出包含多行代码的 search/replace 字段时，经常直接使用换行符
    (ASCII 10) 而非 JSON 规范要求的 \n 转义序列。这导致 json.loads 失败。
    
    此函数通过简单的状态机追踪双引号字符串边界，仅将字符串值内的
    换行符替换为 \n，保留键值对之间的结构性换行 (合法的 JSON 空白)。
    
    同时处理:
    - 换行符 (\n, ASCII 10) → 替换为 \n (两个字符: 反斜杠 + n)
    - 回车符 (\r, ASCII 13) → 替换为 \r
    - 制表符在字符串内是合法的，不处理
    
    Args:
        json_str: 可能包含非法换行符的 JSON 字符串
        
    Returns:
        修复后的 JSON 字符串
    """
    result = []
    in_string = False
    escape_next = False
    
    for ch in json_str:
        if escape_next:
            result.append(ch)
            escape_next = False
            continue
        
        if ch == '\\' and in_string:
            result.append(ch)
            escape_next = True
            continue
        
        if ch == '"' and not escape_next:
            in_string = not in_string
            result.append(ch)
            continue
        
        if in_string:
            # 在字符串值内 → 非法字符需要转义
            if ch == '\n':
                result.append('\\n')
                continue
            elif ch == '\r':
                result.append('\\r')
                continue
        
        result.append(ch)
    
    return ''.join(result)


def _try_parse_candidate(candidate: str) -> Optional[Dict]:
    """
    尝试解析 JSON 候选字符串 (含 Bug Q 换行修复)
    
    先尝试直接 json.loads，如果失败则尝试修复换行符后再解析。
    用于 _extract_balanced_json 中的候选验证，确保含换行符的
    提案 JSON 也能通过验证而非被跳过。
    
    Args:
        candidate: JSON 候选字符串
        
    Returns:
        解析后的 dict/list，或 None
    """
    # 先尝试直接解析 (多数情况无需修复)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    
    # Bug Q: 尝试修复字符串值中的换行符后再解析
    fixed = _fix_literal_newlines_in_json_strings(candidate)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass
    
    return None


def _extract_balanced_json(response: str, expected_keys: Optional[set] = None) -> Optional[str]:
    """
    Bug O+P 修复: 用平衡括号算法从 LLM 回复中提取提案 JSON
    
    Bug O: 原来的 first{...last} 策略过于贪婪，会从第一个 { 到最后一个 }
    提取，中间夹杂大量非 JSON 内容。
    
    Bug P: 原来的从后向前 (reversed) 策略会在嵌套 JSON 中返回内层小块。
    例如 {"observation": "...", "param_changes": {"hidden_size": 128}, ...}
    从后向前先找到 {"hidden_size": 128}，它通过 json.loads 但不含
    param_changes/structural_changes 等提案关键字 → 导致提案解析为空。
    
    Bug S (新增): 当 expected_keys 指定了每个 prompt 特定的顶层键时，
    算法应优先返回包含这些顶层键的最大 JSON 块，而非第一个包含
    任意 expected_key 的嵌套内层对象。
    
    算法 (Bug P+S 修复):
    1. 找到所有 { 的位置 (按出现顺序排列)
    2. 从前向后迭代每个 {，用括号平衡法找匹配的 }
    3. 用 json.loads 验证候选，并检查是否包含期望关键字
    4. 含期望关键字的候选 → 收集，最终返回最大的
    5. 其他有效候选 → 收集，最终返回最大的
    
    Args:
        response: 已截断 thinking 前缀的 LLM 响应文本
        expected_keys: 每个 prompt 特定的顶层期望键集合。
            None = 使用默认提案键 (param_changes, structural_changes, observation 等)
            传入集合 = 精确匹配该 prompt 的 JSON 结构
    
    Returns:
        有效的 JSON 字符串，或 None
    """
    # ── 期望关键字集合 ──
    # 当 LLM 输出包含多个有效 JSON 块时 (如 reasoning 中的配置示例)，
    # 含这些关键字的块才是目标 JSON
    # Bug S: 允许调用方指定自己的 expected_keys，精确匹配每种 prompt 的 JSON 结构
    if expected_keys is not None:
        EXPECTED_KEYS = expected_keys
    else:
        # 默认: 提案 JSON 的关键字 (用于 core.py 的 _parse_proposal_response)
        EXPECTED_KEYS = {
            "param_changes", "structural_changes",
            "observation", "reasoning", "rationale", "explanation",
        }
    
    # 收集所有 { 的位置
    brace_positions = []
    for i, ch in enumerate(response):
        if ch == '{':
            brace_positions.append(i)
    
    if not brace_positions:
        return None
    
    # ── Bug P 修复: 从前向后迭代 + 优先匹配含提案关键字的候选 ──
    # 前面的 { 更可能是提案 JSON 的起始 (提案通常在回复的开头或中间位置)
    # 含提案关键字 (param_changes/structural_changes 等) 的候选优先级最高
    
    candidates = []  # (json_str, parsed_dict) — 不含提案关键字的有效候选
    
    for start_pos in brace_positions:
        # 从 start_pos 开始，计算括号平衡
        depth = 0
        in_string = False
        escape_next = False
        
        for i in range(start_pos, len(response)):
            ch = response[i]
            
            if escape_next:
                escape_next = False
                continue
            
            if ch == '\\' and in_string:
                escape_next = True
                continue
            
            if ch == '"' and not escape_next:
                in_string = not in_string
                continue
            
            if in_string:
                continue
            
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    # 找到平衡的闭合 }
                    candidate = response[start_pos:i + 1]
                    # 验证候选 (含 Bug Q 换行修复)
                    parsed = _try_parse_candidate(candidate)
                    if parsed is not None:
                        if isinstance(parsed, dict):
                            # ── Bug P+S 关键检查: 是否含期望关键字? ──
                            has_keys = any(k in parsed for k in EXPECTED_KEYS)
                            if has_keys:
                                logger.debug(
                                    f"[Bug P+S] Found candidate with expected keys "
                                    f"{set(parsed.keys()) & EXPECTED_KEYS} "
                                    f"at pos {start_pos} ({len(candidate)} chars)"
                                )
                            candidates.append((candidate, parsed, has_keys))
                        elif isinstance(parsed, list) and len(parsed) > 0:
                            # 列表格式也可能是有效数据 → 收集为备选
                            candidates.append((candidate, parsed, False))
                    else:
                        # 不是有效 JSON → 继续尝试下一个起始位置
                        break
    
    # ── Bug P+S: 优先返回含期望关键字的最大候选 ──
    # 含期望关键字且最大的候选 = 最完整的顶层 JSON 结构
    key_candidates = [(c, p) for c, p, has_keys in candidates if has_keys]
    if key_candidates:
        largest_key = max(key_candidates, key=lambda c: len(c[0]))
        candidate_str, parsed_dict = largest_key
        logger.debug(
            f"[Bug P+S] Returning largest candidate with expected keys "
            f"({len(candidate_str)} chars, top-level keys: {set(parsed_dict.keys()) & EXPECTED_KEYS})"
        )
        # Bug Q: 如果候选经过换行修复才能解析,
        # 需返回修复后的版本 (供 robust_json_parse 直接解析)
        fixed_candidate = _fix_literal_newlines_in_json_strings(candidate_str)
        if _try_parse_candidate(fixed_candidate) is not None:
            return fixed_candidate
        return candidate_str
    
    # ── 没有含期望关键字的候选 → 返回最大的有效 JSON ──
    # 最大的有效 JSON 可能就是目标 (只是用了不同的字段名)
    all_candidates = [(c, p) for c, p, _ in candidates]
    if all_candidates:
        largest = max(all_candidates, key=lambda c: len(c[0]))
        logger.debug(
            f"[Bug P+S] No expected-key candidate found, "
            f"falling back to largest valid JSON ({len(largest[0])} chars)"
        )
        return largest[0]
    
    # ── 所有平衡括号候选都失败了 → 回退到 first{...last} 作为兜底 ──
    start = response.find('{')
    end = response.rfind('}')
    if start >= 0 and end > start:
        logger.debug(f"[Bug P] All balanced candidates failed, "
                     f"falling back to first{{...last}} ({end - start} chars)")
        return response[start:end + 1]
    
    return None


def extract_json_block(response: str, expected_keys: Optional[set] = None) -> Optional[str]:
    """
    从 LLM 回复中提取 JSON block
    
    策略:
    0. 先截断 thinking 前缀 (思考模型的 </think> 标记之前的内容)
    1. 优先提取 markdown code block (```json ... ```)
       * Bug M+O 修复: 检查提取内容是否以 { 或 [ 开头且括号平衡，
         若不是则说明 regex 截断在了嵌套 ``` 上，降级到策略 2
    2. 回退: 平衡括号提取 (Bug O: 替代 first{...last} 的贪婪策略)
    3. Bug P+R 修复: 若步骤 1-2 从截断后文本提取的 JSON 不含期望关键字，
       尝试从原始 (未截断) 文本提取 — thinking 段可能含完整提案
    
    Args:
        response: LLM 响应文本
        expected_keys: 每个 prompt 特定的顶层期望键集合。
            None = 使用默认提案键 (param_changes, structural_changes, observation 等)
            传入集合 = 精确匹配该 prompt 的 JSON 结构
    
    Returns:
        JSON 字符串, 或 None
    """
    # Bug S: 允许调用方指定自己的 expected_keys
    if expected_keys is not None:
        EXPECTED_KEYS = expected_keys
    else:
        EXPECTED_KEYS = {
            "param_changes", "structural_changes",
            "observation", "reasoning", "rationale", "explanation",
        }
    
    original_response = response  # 保存原始文本，用于 Bug P+R 回退
    # 截断思考模型前缀
    response = _strip_thinking_prefix(response)
    was_stripped = len(response) < len(original_response)
    
    # ── 策略 1: 优先提取 markdown code block ──
    json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, re.DOTALL)
    if json_match:
        extracted = json_match.group(1)
        stripped_text = extracted.strip()
        # Bug M: 如果提取内容不以 { 或 [ 开头，说明被嵌套 ``` 截断了
        # 例如提取到 "python\n    def foo(...)" — 这是嵌套代码块而非 JSON
        if stripped_text and stripped_text[0] in ('{', '['):
            # Bug O: 进一步检查括号是否平衡 (防止截断的 JSON 被误认)
            open_count = stripped_text.count('{') + stripped_text.count('[')
            close_count = stripped_text.count('}') + stripped_text.count(']')
            if open_count == close_count:
                # Bug P+R+S: 检查 code block 是否含期望关键字
                try:
                    parsed = json.loads(extracted)
                    if isinstance(parsed, dict) and \
                       any(k in parsed for k in EXPECTED_KEYS):
                        return extracted  # 含期望关键字 → 直接返回
                except json.JSONDecodeError:
                    pass  # 解析失败 → 也可能含期望关键字但格式有误，继续检查
                return extracted  # code block 有效但无期望关键字 → 仍返回 (可能用于其他场景)
            else:
                logger.debug(f"[Bug M+O] extract_json_block: regex content starts "
                             f"with {{/[ but brackets unbalanced "
                             f"(open={open_count}, close={close_count}), "
                             f"likely truncated by nested ```, falling back")
        # 否则降级到 balanced brace extraction，不要返回非 JSON 内容
        logger.debug(f"[Bug M] extract_json_block: regex content doesn't start "
                     f"with {{ or [, first 80 chars: {stripped_text[:80]}, falling back")
    
    # ── 策略 2: 平衡括号提取 ──
    result = _extract_balanced_json(response, expected_keys=expected_keys)
    
    # Bug P+R+S: 检查提取结果是否含期望关键字
    if result is not None:
        has_expected_keys = False
        try:
            parsed = json.loads(result)
            if isinstance(parsed, dict):
                found_keys = set(parsed.keys()) & EXPECTED_KEYS
                has_expected_keys = len(found_keys) > 0
        except json.JSONDecodeError:
            # 提取的 JSON 格式有误 → 尝试 Bug Q 修复后解析
            fixed = _fix_literal_newlines_in_json_strings(result)
            try:
                parsed = json.loads(fixed)
                if isinstance(parsed, dict):
                    found_keys = set(parsed.keys()) & EXPECTED_KEYS
                    has_expected_keys = len(found_keys) > 0
            except json.JSONDecodeError:
                pass
        
        if has_expected_keys:
            return result  # 含期望关键字 → 直接返回
    
    # ── 策略 3 (Bug P+R+S): 回退到原始文本 ──
    # 如果截断后文本提取的 JSON 不含期望关键字，
    # 且截断确实发生了 (thinking 前缀被移除)，则尝试从原始文本提取。
    # 原始文本包含 thinking 内容，其中可能有完整 JSON。
    if was_stripped and (result is None or not has_expected_keys):
        logger.debug(
            f"[Bug P+R] Stripped text extraction lacks proposal keys "
            f"(result={len(result) if result else 0} chars), "
            f"trying original text ({len(original_response)} chars)"
        )
        original_result = _extract_balanced_json(original_response, expected_keys=expected_keys)
        if original_result is not None:
            # 检查原始文本提取是否含期望关键字
            try:
                parsed = json.loads(original_result)
                if isinstance(parsed, dict):
                    found_keys = set(parsed.keys()) & EXPECTED_KEYS
                    if len(found_keys) > 0:
                        logger.debug(
                            f"[Bug P+R+S] Original text extraction found expected "
                            f"with keys {found_keys} ({len(original_result)} chars) "
                            f"— using this instead"
                        )
                        return original_result
            except json.JSONDecodeError:
                pass
        
        # 原始文本也没有期望关键字 → 返回截断文本的结果 (如果有的话)
        # 或者如果原始文本的结果更大，返回它
        if original_result and result and len(original_result) > len(result):
            logger.debug(
                f"[Bug P+R+S] No expected keys found anywhere, "
                f"but original text result ({len(original_result)} chars) "
                f"is larger than stripped result ({len(result)} chars)"
            )
            return original_result
    
    return result


def _normalize_ast_result(obj):
    """
    将 ast.literal_eval 的结果中的非 JSON 类型规范化:
    - set → list (排序以保持稳定顺序)
    - tuple → list
    - 递归处理嵌套的 dict / list
    
    如果规范化后发现顶层是 set/tuple 而非 dict/list, 返回 None
    """
    if isinstance(obj, set):
        return sorted(obj, key=str)
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, dict):
        return {k: _normalize_ast_result(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_ast_result(item) for item in obj]
    # 基本类型 (str, int, float, bool, None) — 直接返回
    return obj


def robust_json_parse(json_str: str) -> Optional[Dict]:
    """
    多策略 JSON 解析, 带模糊修复
    
    Strategy 0: Bug Q 修复 — 字符串值中的换行符 (优先级最高，在原始结构上修复)
    Strategy 1: 标准 json.loads
    Strategy 2: ast.literal_eval (Python 字面量)
    Strategy 3: 修复常见格式问题后重试 (注释、尾随逗号、Python bool)
    Strategy 4: 修复缺失引号的键
    Strategy 5: 单引号→双引号
    Strategy 6: 修复冒号后缺失引号的字符串值
    Strategy 7: Bug Q 修复 (在修改后的字符串上，作为兜底)
    
    Args:
        json_str: 待解析的 JSON 字符串
        
    Returns:
        解析后的 dict/list, 或 None
    """
    # --- Strategy 0 (Priority): Bug Q 修复 — 在原始结构上修复换行符 ---
    # 必须在 Strategy 5 (单引号→双引号) 之前应用，因为 Strategy 5 会将
    # 字符串值内的 ' 替换为 "，破坏字符串边界检测，导致 _fix_literal_newlines
    # 无法正确识别哪些换行符在字符串值内。
    fixed0 = _fix_literal_newlines_in_json_strings(json_str)
    if fixed0 != json_str:  # 只在有换行符修复时才尝试
        try:
            return json.loads(fixed0)
        except json.JSONDecodeError:
            pass
    
    # --- Strategy 1: 标准解析 ---
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass
    
    # --- Strategy 2: Python literal ---
    try:
        parsed = ast.literal_eval(json_str)
        if isinstance(parsed, (dict, list)):
            parsed = _normalize_ast_result(parsed)
            if parsed is not None:
                return parsed
    except Exception:
        pass
    
    # --- Strategy 3: 修复常见 JSON 格式问题 ---
    fixed = json_str
    
    # 3a: 移除注释 (// 和 /* */)
    fixed = re.sub(r'//[^\n]*', '', fixed)
    fixed = re.sub(r'/\*.*?\*/', '', fixed, flags=re.DOTALL)
    
    # 3b: 移除尾随逗号 (在 } 和 ] 之前)
    fixed = re.sub(r',\s*([}\]])', r'\1', fixed)
    
    # 3c: 将 Python None/True/False 转为 JSON null/true/false
    fixed = fixed.replace(': None', ': null')
    fixed = fixed.replace(': True', ': true')
    fixed = fixed.replace(': False', ': false')
    
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass
    
    # --- Strategy 4: 修复缺失引号的键 ---
    fixed2 = re.sub(
        r'(?<![:"\w])([a-zA-Z_][a-zA-Z0-9_]*)\s*:',
        r'"\1":',
        fixed
    )
    try:
        return json.loads(fixed2)
    except json.JSONDecodeError:
        pass
    
    # --- Strategy 5: 单引号→双引号 ---
    fixed3 = fixed2.replace("'", '"')
    try:
        return json.loads(fixed3)
    except json.JSONDecodeError:
        pass
    
    # --- Strategy 6: 修复冒号后缺失引号的字符串值 ---
    # 常见 LLM 输出错误: "description":修改损失函数... (值缺少开头双引号)
    fixed4 = _fix_unquoted_string_values(fixed3)
    try:
        return json.loads(fixed4)
    except json.JSONDecodeError:
        pass
    
    # --- Strategy 7: 修复 JSON 字符串值中的换行符 ---
    # Bug Q 修复: LLM 在 search/replace 字段中输出多行 Python 代码时，
    # 经常直接使用换行符而非 \n 转义序列。JSON 规范不允许字符串值中有
    # 换行符，导致 json.loads 失败。
    # 此策略通过状态机追踪字符串边界，仅将字符串值内的换行符替换为 \n，
    # 保留结构性的换行 (键值对之间的换行是合法的 JSON 空白)
    fixed5 = _fix_literal_newlines_in_json_strings(fixed4)
    try:
        return json.loads(fixed5)
    except json.JSONDecodeError:
        pass
    
    return None


def _fix_literal_newlines_in_json_strings(json_str: str) -> str:
    """
    Bug Q 修复: 将 JSON 字符串值中的换行符替换为 \\n 转义序列
    
    LLM 在输出包含多行代码的 search/replace 字段时，经常直接使用换行符
    (ASCII 10) 而非 JSON 规范要求的 \\n 转义序列。这导致 json.loads 失败。
    
    此函数通过简单的状态机追踪双引号字符串边界，仅将字符串值内的
    换行符替换为 \\n，保留键值对之间的结构性换行 (合法的 JSON 空白)。
    
    同时处理:
    - 换行符 (\\n, ASCII 10) → 替换为 \\n (两个字符: 反斜杠 + n)
    - 回车符 (\\r, ASCII 13) → 替换为 \\r
    - 制表符在字符串内是合法的，不处理
    
    Args:
        json_str: 可能包含非法换行符的 JSON 字符串
        
    Returns:
        修复后的 JSON 字符串
    """
    result = []
    in_string = False
    escape_next = False
    
    for ch in json_str:
        if escape_next:
            result.append(ch)
            escape_next = False
            continue
        
        if ch == '\\' and in_string:
            result.append(ch)
            escape_next = True
            continue
        
        if ch == '"' and not escape_next:
            in_string = not in_string
            result.append(ch)
            continue
        
        if in_string:
            # 在字符串值内 → 非法字符需要转义
            if ch == '\n':
                result.append('\\n')
                continue
            elif ch == '\r':
                result.append('\\r')
                continue
        
        result.append(ch)
    
    return ''.join(result)


def _fix_unquoted_string_values(text: str) -> str:
    """
    修复 JSON 字符串值缺少双引号的问题
    
    常见 LLM 输出错误模式:
        "description":修改损失函数结构，从纯 InfoNCE 改为...
    期望修复为:
        "description": "修改损失函数结构，从纯 InfoNCE 改为..."
    
    算法:逐行扫描，当发现 "key": <裸值> 模式时，将裸值用双引号包裹。
    裸值判定:冒号后的值不以合法 JSON 值起始字符开始。
    合法 JSON 值起始字符: " { [ 数字 - t/f/n
    
    Args:
        text: 待修复的 JSON 文本
        
    Returns:
        修复后的文本
    """
    valid_value_starts = '"{[-tfnN'
    
    lines = text.split('\n')
    fixed_lines = []
    
    for line in lines:
        m = re.match(
            r'^(\s*"[^"]+"\s*:\s*)'
            r'([^\s' + valid_value_starts + r'][^,\n]*?)'
            r'(\s*,?\s*)$',
            line
        )
        if m:
            prefix = m.group(1)
            value = m.group(2).rstrip()
            suffix = m.group(3)
            has_comma = value.endswith(',') or suffix.strip() == ','
            value = value.rstrip(',').rstrip()
            value = value.replace('"', '\\"')
            if has_comma:
                fixed_lines.append(f'{prefix}"{value}",')
            else:
                fixed_lines.append(f'{prefix}"{value}"')
        else:
            fixed_lines.append(line)
    
    return '\n'.join(fixed_lines)


def diagnose_json_error(response: str) -> str:
    """
    诊断 JSON 解析错误的具体原因
    
    Args:
        response: LLM 响应文本
        
    Returns:
        人类可读的错误描述
    """
    if not response:
        return "空响应"
    
    # 提取 JSON block
    json_str = extract_json_block(response)
    if json_str is None:
        return "无法从响应中提取 JSON block (缺少 { 或 ```json 标记)"
    
    # 尝试加载并报告具体错误
    try:
        json.loads(json_str)
        return "标准解析看似正常 (可能 validation 阶段失败)"
    except json.JSONDecodeError as e:
        pos = e.pos
        context_start = max(0, pos - 40)
        context_end = min(len(json_str), pos + 40)
        context = json_str[context_start:context_end]
        
        diagnosis_parts = [f"JSON 解析错误 (位置 {pos}): {e.msg}"]
        diagnosis_parts.append(f"附近上下文: ...{context}...")
        
        # 常见问题诊断
        snippet = json_str[max(0, pos - 5):min(len(json_str), pos + 5)]
        
        if "Expecting ',' delimiter" in str(e):
            diagnosis_parts.append("诊断: 可能在对象/数组内缺少逗号分隔符")
        elif "Expecting property name" in str(e) or "Expecting ':' delimiter" in str(e):
            if pos > 0 and json_str[pos-1] == "'":
                diagnosis_parts.append("诊断: 有单引号未转为双引号")
            else:
                diagnosis_parts.append("诊断: 键名缺少双引号或冒号")
        elif "Extra data" in str(e):
            diagnosis_parts.append("诊断: JSON 后有额外内容 (多个 JSON 对象)")
        elif "Unterminated string" in str(e):
            diagnosis_parts.append("诊断: 字符串未正确结束 (包含未转义的控制字符)")
        elif "Expecting value" in str(e):
            diagnosis_parts.append("诊断: 预期值位置出现意外字符")
        
        diagnosis_parts.append(f"错误附近字符: ...{snippet}...")
        
        return "\n".join(diagnosis_parts)


def parse_json_from_response(response: str, expected_keys: Optional[set] = None) -> Optional[Dict]:
    """
    从 LLM 回复中解析 JSON (多策略健壮解析)
    
    组合: _strip_thinking_prefix → extract_json_block → robust_json_parse
    
    Args:
        response: LLM 响应文本
        expected_keys: 每个 prompt 特定的顶层期望键集合。
            None = 使用默认提案键
            传入集合 = 精确匹配该 prompt 的 JSON结构
        
    Returns:
        解析后的 dict, 或 None
    """
    json_str = extract_json_block(response, expected_keys=expected_keys)
    if json_str is None:
        logger.warning("Cannot extract JSON from response")
        return None
    
    return robust_json_parse(json_str)


# ════════════════════════════════════════
# 代码响应清理
# ════════════════════════════════════════

def _strip_leading_non_code_blocks(code: str) -> str:
    """
    Strip leading non-code content (JSON metadata blocks, markdown, etc.)
    that LLMs often prepend to Python scripts despite being told not to.
    
    Handles patterns like:
    - {"phase": "edit", "observation": "..."} followed by actual code
    - Markdown headings or explanations before the code
    
    Strategy: find the first line that looks like real Python code, strip everything before it.
    But also handle JSON blocks explicitly (brace counting) to avoid false positives.
    
    Args:
        code: Raw response text
        
    Returns:
        Text with leading non-code blocks stripped
    """
    lines = code.split("\n")
    if not lines:
        return code
    
    # Step 1: Skip leading blank lines
    start_idx = 0
    while start_idx < len(lines) and lines[start_idx].strip() == "":
        start_idx += 1
    
    if start_idx >= len(lines):
        return code
    
    # Step 2: If first non-blank line starts with "{", try to skip the JSON block
    first_stripped = lines[start_idx].strip()
    if first_stripped.startswith("{"):
        brace_count = 0
        json_end_idx = -1
        for i in range(start_idx, len(lines)):
            line = lines[i]
            brace_count += line.count("{") - line.count("}")
            if brace_count <= 0:
                json_end_idx = i + 1  # skip this line too (the closing brace)
                break
        
        if json_end_idx > 0 and json_end_idx < len(lines):
            # Skip the JSON block
            # Also skip any blank lines between JSON block and actual code
            while json_end_idx < len(lines) and lines[json_end_idx].strip() == "":
                json_end_idx += 1
            return "\n".join(lines[json_end_idx:])
    
    # Step 3: If first non-blank line starts with "[", skip the JSON array block
    if first_stripped.startswith("["):
        bracket_count = 0
        json_end_idx = -1
        for i in range(start_idx, len(lines)):
            line = lines[i]
            bracket_count += line.count("[") - line.count("]")
            if bracket_count <= 0:
                json_end_idx = i + 1
                break
        
        if json_end_idx > 0 and json_end_idx < len(lines):
            while json_end_idx < len(lines) and lines[json_end_idx].strip() == "":
                json_end_idx += 1
            return "\n".join(lines[json_end_idx:])
    
    return code


def _normalize_script_syntax(code: str) -> str:
    """
    Normalize LLM-generated Python code to fix common syntax errors
    
    Fixes:
    1. Full-width punctuation -> half-width (Chinese colon, comma, etc.)
    2. os.join() -> os.path.join() (common LLM mistake)
    3. Other common LLM syntax errors
    
    This is a defensive layer — prompt constraints are the primary defense,
    but normalization catches what slips through.
    
    Args:
        code: Python code string
        
    Returns:
        Normalized code string
    """
    # ── Full-width punctuation -> half-width ──
    # These are the most common LLM mistakes when writing Python code in Chinese context
    fullwidth_map = {
        '\uff1a': ':',   # ： -> :  (full-width colon — the #1 SyntaxError cause)
        '\uff0c': ',',   # ， -> ,  (full-width comma)
        '\uff08': '(' ,  # （ -> (  (full-width left paren)
        '\uff09': ')',   # ） -> )  (full-width right paren)
        '\uff01': '!',   # ！ -> !  (full-width exclamation)
        '\uff1b': ';',   # ； -> ;  (full-width semicolon)
        '\uff1f': '?',   # ？ -> ?  (full-width question mark)
        '\u3001': ',',   # 、 -> ,  (CJK comma — often used instead of , in lists)
        '\u201c': '"',   # " -> "  (CJK left double quote)
        '\u201d': '"',   # " -> "  (CJK right double quote)
        '\u2018': "'",   # ' -> '  (CJK left single quote)
        '\u2019': "'",   # ' -> '  (CJK right single quote)
    }
    for fw, hw in fullwidth_map.items():
        code = code.replace(fw, hw)
    
    # ── Fix common LLM API mistakes ──
    # os.join() -> os.path.join()  (LLM often forgets the .path)
    code = re.sub(r'os\.join\(', 'os.path.join(', code)
    
    # ── Fix common Python syntax patterns that LLMs produce ──
    # "print xxx" -> "print(xxx)" (Python 2 style print in Python 3)
    code = re.sub(r'^(\s*)print\s+([^(].*?)$', r'\1print(\2)', code, flags=re.MULTILINE)
    
    return code


def clean_code_response(response: str) -> str:
    """
    Clean LLM-generated code response
    
    Processing order:
    0. **Strip thinking prefix** — cut off `thinking...response` before any extraction
    1. Extract markdown code block (```python ... ```)
    2. Strip line number prefixes (123→ or 123|)
    3. Strip leading JSON metadata blocks ({"phase": "edit", ...})
    4. Strip leading explanatory text (find first code line)
    5. **Normalize syntax** — fix full-width punctuation, os.join(), etc.
    
    Args:
        response: LLM-generated code response
        
    Returns:
        Cleaned and normalized pure code string
    """
    # ── Step 0: 截断 thinking 模型思考前缀 ──
    # 先于所有提取逻辑执行: 确保 thinking 中的代码块不会干扰提取
    response = _strip_thinking_prefix(response)
    
    # 提取 markdown code block
    code_match = re.search(
        r'```(?:python[3]?)?\s*\n(.*?)\n?```', response, re.DOTALL
    )
    if code_match:
        code = code_match.group(1)
    else:
        code = response
    
    # 去掉行号前缀 (如 "  123→" 或 "123|")
    lines = code.split("\n")
    cleaned = []
    for line in lines:
        line = re.sub(r'^\s*\d+[→|]\s*', '', line)
        cleaned.append(line)
    code = "\n".join(cleaned)
    
    # 去掉开头的 JSON 元数据块 — LLM 经常输出 {"phase": "edit", ...} 在代码前面
    code = _strip_leading_non_code_blocks(code)
    
    # 去掉开头的解释文字 — 找到第一个代码行
    code_lines = []
    found_start = False
    for line in code.split("\n"):
        stripped = line.strip()
        if not found_start:
            if stripped.startswith("import ") or \
               stripped.startswith("from ") or \
               stripped.startswith("def ") or \
               stripped.startswith("class ") or \
               stripped.startswith("#") or \
               stripped == "" or \
               "=" in stripped or \
               stripped.startswith("if ") or \
               stripped.startswith("for ") or \
               stripped.startswith("while ") or \
               stripped.startswith("try:") or \
               stripped.startswith("with ") or \
               stripped.startswith("@"):
                found_start = True
                code_lines.append(line)
        else:
            code_lines.append(line)
    
    code = "\n".join(code_lines) if code_lines else code
    
    # ── Normalize syntax (fix full-width punctuation, os.join, etc.) ──
    code = _normalize_script_syntax(code)
    
    return code


def clean_markdown_wrapper(text: str) -> str:
    """
    只清理 markdown 代码块标记和多余空白, 不做"移除解释性前缀"处理
    
    这是 SEARCH/REPLACE 格式的安全清理 — 保留所有代码内容
    
    Args:
        text: 可能包含 markdown 包裹的文本
        
    Returns:
        清理后的文本
    """
    if not text:
        return text
    # 移除 markdown 代码块标记
    text = re.sub(r'^```(?:python)?\s*\n?', '', text)
    text = re.sub(r'\n?```\s*$', '', text)
    # 去除首尾多余空行 (但保留代码内部的空行)
    lines = text.split('\n')
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return '\n'.join(lines)


# ════════════════════════════════════════
# LLM 调用 + 解析 + 自动重试
# ════════════════════════════════════════

# 通用 JSON 修正 Prompt (不包含任何领域特定内容)
JSON_FIX_PROMPT_TEMPLATE = """你之前输出的 JSON 格式有误, 请根据以下**原始输出**和**解析错误**信息, 重新输出**正确的 JSON**。

## 你之前的原始输出 (完整内容, 未截断)
```
{raw_response_full}
```

## 解析错误
{parse_error}

## 修正要求
1. 保持内容不变, 只修复 JSON 格式
2. 确保是**严格合法的 JSON** (双引号, 无结尾逗号, 无注释)
3. **只输出 JSON**, 不要解释文字, 不要 markdown 标记
{additional_instructions}"""


class LLMRetryHelper:
    """
    LLM 调用 + 解析 + 自动重试工具
    
    模式: LLM 调用 → 健壮 JSON 解析 → 结构验证
          ↓ 解析/验证失败
          错误诊断 + 重试 (带 JSON_FIX_PROMPT_TEMPLATE)
          ↓ 重试耗尽
          None
    
    使用方式:
    ```python
    helper = LLMRetryHelper(llm_client)
    result = helper.call_and_parse_with_retry(
        prompt="...",
        system_content="...",
        temperature=0.3,
        max_tokens=None,   # None = 使用 llm_client.default_max_tokens (统一配置)
        max_retries=2,
        additional_instructions="...",
        validate_func=my_validate_func,
    )
    ```
    """
    
    def __init__(self, llm_client):
        """
        Args:
            llm_client: LLMClient 实例 (必须有 .chat() 方法)
        """
        self.llm = llm_client
    
    def call_and_parse_with_retry(
        self,
        prompt: str,
        system_content: str,
        temperature: float = 0.3,
        max_tokens: int = None,
        max_retries: int = 2,
        additional_instructions: str = "",
        validate_func: Optional[Callable[[Dict], bool]] = None,
        suppress_response_log: bool = False,
        expected_keys: Optional[set] = None,
    ) -> Optional[Dict]:
        """
        通用 JSON 调用 + 解析 + 自动重试
        
        Args:
            prompt: 调用的 prompt
            system_content: system message 内容
            temperature: LLM temperature
            max_tokens: 最大 token 数 (None=使用 llm_client 的 default_max_tokens)
            max_retries: 最大重试次数
            additional_instructions: JSON_FIX_PROMPT 额外说明
            validate_func: 可选验证函数, 接收 parsed dict, 返回 bool
            suppress_response_log: 如果为 True, 不输出响应日志 (用于代码生成等场景)
            expected_keys: Bug S+T: 每个 prompt 特定的顶层期望键集合。
                None = 使用默认提案键 (param_changes, structural_changes, observation 等)
                传入集合 = 精确匹配该 prompt 的 JSON 结构。
                Bug S: 解决 _extract_balanced_json 在嵌套 JSON 中错误匹配内层对象的问题。
                Bug T: 解析成功后检查 expected_keys 是否全集存在于 parsed 中;
                    若有缺失键, 不直接返回, 而是触发重试并在 prompt 中告知 LLM 补充缺失键。
                
        Returns:
            Parsed JSON dict, 或 None
        """
        if max_tokens is None:
            max_tokens = getattr(self.llm, 'default_max_tokens', 4096)
        response = self.llm.chat(
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            suppress_response_log=suppress_response_log,
        )
        
        if response is None:
            logger.error("LLM call returned None")
            return None
        
        for attempt in range(max_retries + 1):  # 首次 + retries
            parsed = parse_json_from_response(response, expected_keys=expected_keys)
            missing_keys_info = None
            
            if parsed is not None:
                # Bug T: 检查 expected_keys 完整性 (不全 → 触发重试补充缺失键)
                if expected_keys is not None:
                    missing_keys = expected_keys - set(parsed.keys())
                    if missing_keys:
                        missing_keys_info = f"缺失顶层键: {missing_keys}"
                        logger.warning(
                            f"JSON parsed but missing expected keys: {missing_keys}"
                        )
                
                if missing_keys_info is None:
                    # keys 完整 → 进入语义验证
                    if validate_func is None or validate_func(parsed):
                        if attempt > 0:
                            logger.info(f"JSON parsed successfully on retry #{attempt}")
                        return parsed
                    else:
                        logger.warning("JSON parsed but validation failed")
                        if attempt >= max_retries:
                            return None
            
            if attempt >= max_retries:
                logger.warning(
                    f"All {max_retries + 1} attempts exhausted. "
                    f"Response preview: {(response if response else 'None')}..."
                )
                return None
            
            # 准备重试 — 传递完整原始响应, 不截断 (截断会导致 LLM 无法重建完整 JSON)
            # 先剔除 thinking 模型的思考前缀, 避免干扰 LLM 修正 JSON
            raw_response_full = _strip_thinking_prefix(response) or "None"
            parse_error = missing_keys_info or diagnose_json_error(response)
            
            # Bug T: 将缺失键信息追加到重试 prompt
            retry_additional = additional_instructions
            if missing_keys_info:
                retry_additional += f" 你的JSON缺少以下顶层键，请务必补充: {missing_keys_info}。"
            
            retry_prompt = JSON_FIX_PROMPT_TEMPLATE.format(
                raw_response_full=raw_response_full,
                parse_error=parse_error,
                additional_instructions=retry_additional,
            )
            
            logger.info(
                f"JSON retry #{attempt + 1}/{max_retries} "
                f"(error: {parse_error[:80]}...)"
            )
            
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "你是一位严谨的数据专家。你之前输出的 JSON 格式有误，"
                        "请重新输出，确保是严格合法的 JSON 格式且内容正确。"
                    )},
                    {"role": "user", "content": retry_prompt},
                ],
                temperature=0.2,
                max_tokens=max_tokens,
            )
            
            if response is None:
                logger.error("No response from LLM during JSON retry")
                return None
        
        return None
    
    def call_llm(self, prompt: str, system_content: str,
                 temperature: float = 0.3, max_tokens: int = None,
                 suppress_response_log: bool = False) -> Optional[str]:
        """
        简单 LLM 调用 (不带解析/重试)
        
        Args:
            prompt: 用户 prompt
            system_content: system message
            temperature: 温度
            max_tokens: 最大 token (None=使用 llm_client 的 default_max_tokens)
            suppress_response_log: 如果为 True, 不输出响应日志 (用于代码生成等场景)
            
        Returns:
            LLM 响应字符串, 或 None
        """
        if max_tokens is None:
            max_tokens = getattr(self.llm, 'default_max_tokens', 4096)
        return self.llm.chat(
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            suppress_response_log=suppress_response_log,
        )