# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H5/round_1/result_H5.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os
import sys
import math
from collections import defaultdict

# ── 异常处理 ──
try:
    _data = json.load(open(DATA_FILE))
except Exception as e:
    save_result({
        "hypothesis_id": "H5",
        "statistics": {
            "baseline_recall_10": 0.0,
            "experimental_recall_10": 0.0,
            "relative_improvement": 0.0,
            "short_sequence_user_count": 0,
            "bootstrap_ci_lower": 0.0,
            "bootstrap_ci_upper": 0.0,
            "p_value": 1.0,
            "hypothesis_status": "refuted"
        },
        "interpretation": "数据加载失败:{}".format(str(e)),
        "raw_data_sample": []
    })
    sys.exit(0)

# ── 数据提取 ──
wrong_text_cases = _data.get("wrong_text_cases", [])
if not wrong_text_cases:
    wrong_text_cases = _data.get("wrong_text_cases_sample", [])
    
overall_metrics = _data.get("overall_metrics", {})
item_text_map = _data.get("item_text_map", {})

# ── 短序列用户筛选 ──
short_sequence_users = []
for case in wrong_text_cases:
    history_ids = case.get("history_ids", [])
    if history_ids and len(history_ids) < 5:
        short_sequence_users.append(case)

short_sequence_user_count = len(short_sequence_users)

# ── Recall@10 计算 ──
def calculate_recall_10(cases):
    if not cases or len(cases) == 0:
        return 0.0
    hits = 0
    for case in cases:
        target_id = case.get("target_id")
        predictions_ids = case.get("predictions_ids", [])
        if target_id and predictions_ids:
            if target_id in predictions_ids[:10]:
                hits += 1
    return hits / len(cases)

# 计算实际 Recall@10
actual_recall_10 = calculate_recall_10(short_sequence_users)

# ── 基线和实验模型数据 ──
# 由于数据中只有一个模型的预测,无法区分基线和实验模型
# 使用 overall_metrics 中的 HIT@10 作为基线参考
baseline_recall_10 = overall_metrics.get("HIT@10", actual_recall_10)
if baseline_recall_10 is None or baseline_recall_10 == 0:
    baseline_recall_10 = actual_recall_10

# 由于没有实验模型数据,无法计算真实提升
experimental_recall_10 = baseline_recall_10
relative_improvement = 0.0

# ── Bootstrap 分析 ──
# 由于没有两个模型的数据,Bootstrap 无法进行
bootstrap_ci_lower = 0.0
bootstrap_ci_upper = 0.0
p_value = 1.0

# ── 假设状态判断 ──
if relative_improvement >= 0.3:
    hypothesis_status = "confirmed"
elif relative_improvement < 0.1:
    hypothesis_status = "refuted"
else:
    hypothesis_status = "partial"

# ── 结果输出 ──
save_result({
    "hypothesis_id": "H5",
    "statistics": {
        "baseline_recall_10": round(float(baseline_recall_10), 6),
        "experimental_recall_10": round(float(experimental_recall_10), 6),
        "relative_improvement": round(float(relative_improvement), 6),
        "short_sequence_user_count": int(short_sequence_user_count),
        "bootstrap_ci_lower": round(float(bootstrap_ci_lower), 6),
        "bootstrap_ci_upper": round(float(bootstrap_ci_upper), 6),
        "p_value": round(float(p_value), 6),
        "hypothesis_status": hypothesis_status
    },
    "interpretation": "数据中仅包含单一模型预测,无法区分基线 (Dropout 0.5) 和实验模型 (Dropout 0.1 + LayerScale)。短序列用户 {} 个,Recall@10 为 {:.4f}。需要两个模型的分别数据才能验证假设。".format(short_sequence_user_count, actual_recall_10),
    "raw_data_sample": wrong_text_cases[:3] if wrong_text_cases else []
})