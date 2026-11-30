"""Bounded, exact source evidence for a single analysis or repair task."""

from collections import OrderedDict
import hashlib
import json
import re


class QueryContext:
    """Keep complete query results and make omissions explicit, never slice code."""

    def __init__(self, config):
        self.max_chars = max(1, config.code_query_context_chars)
        self.max_result_chars = max(1, config.code_query_max_chars_per_result)
        self.max_queries = max(1, config.code_query_max_queries_per_round)
        self.prompt_chars = max(
            1024, int(config.llm_max_context_tokens * config.llm_prompt_safety_ratio)
            - config.llm_max_tokens,
        ) * 3 - 192  # Match LLMClient's conservative estimate plus message overhead.
        self.evidence = OrderedDict()
        self.feedback = ""
        self.evicted = 0

    @staticmethod
    def unavailable(reason):
        return {
            "param_changes": {}, "structural_changes": [],
            "not_fixable": True, "diagnosis_tags": ["insufficient_context"],
            "explanation": reason, "analysis": "", "_query_mode_used": True,
        }

    def execute(self, tool, queries):
        if not isinstance(queries, list) or not queries:
            self.feedback = "查询无效：queries 必须是非空对象数组。请修正查询，或明确说明无法修复。"
            return
        notes = []
        tool.refresh_cache()
        for query in queries[:self.max_queries]:
            if isinstance(query, str):
                name = re.sub(r'^\s*(SEARCH|REPLACE)\s*:\s*(class\s+|def\s+)?',
                              '', query, flags=re.IGNORECASE).strip().strip('\"\'`<>')
                query = {"action": "search_function", "args": {"name": name}}
            if (not isinstance(query, dict) or not isinstance(query.get("action"), str)
                    or not isinstance(query.get("args", {}), dict)):
                notes.append("查询无效：每项必须含字符串 action 和对象 args。")
                continue
            key = json.dumps(query, ensure_ascii=False, sort_keys=True)
            # Bound metadata as well as source. The caller can issue a shorter query.
            if len(key) > 2000:
                notes.append("查询参数过长，请缩小检索条件。")
                continue
            try:
                result = tool.execute_query(query)
            except Exception as exc:
                notes.append(f"查询执行失败：{type(exc).__name__}。请修正查询。")
                continue
            self.evidence.pop(key, None)
            if not isinstance(result, str) or not result:
                notes.append("查询没有返回有效文本，请更换查询。")
                continue
            evidence_id = hashlib.sha256((key + result).encode()).hexdigest()[:12]
            block = f"### Evidence {evidence_id}\n查询: {key}\n{result}"
            if len(result) > self.max_result_chars or len(block) > self.max_chars:
                notes.append(
                    f"查询 {key} 返回 {len(result)} 字符，超过证据预算，未展示任何源码。"
                    "请先 get_outline，再 get_region 获取较小的完整范围。"
                )
                continue
            self.evidence[key] = block
            while self._evidence_chars() > self.max_chars:
                self.evidence.popitem(last=False)
                self.evicted += 1
        if len(queries) > self.max_queries:
            notes.append(f"本轮仅执行前 {self.max_queries} 项查询，请分批获取其余结果。")
        self.feedback = "\n".join(notes)

    def _evidence_chars(self):
        return sum(len(value) + 2 for value in self.evidence.values())

    def render(self):
        text = "\n\n".join(self.evidence.values()) or "(暂无可引用的源码证据)"
        if self.evicted:
            text += (f"\n已移出 {self.evicted} 个旧证据块以遵守预算；"
                     "修改其代码前必须重新查询，不要凭记忆编写 search。")
        if self.feedback:
            text += "\n\n## 查询反馈\n" + self.feedback
        return text

    def fit_prompt(self, system_prompt, build_prompt):
        """Evict whole results before the transport could truncate raw code."""
        while True:
            prompt = build_prompt(self.render())
            if len(system_prompt) + len(prompt) <= self.prompt_chars:
                return prompt
            if not self.evidence:
                return None  # Keep the error/config intact; do not send a partial task.
            self.evidence.popitem(last=False)
            self.evicted += 1
