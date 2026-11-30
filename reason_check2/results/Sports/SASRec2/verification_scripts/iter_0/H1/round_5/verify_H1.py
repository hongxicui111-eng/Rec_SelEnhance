# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_5/result_H1.json"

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
import numpy as np
from scipy import stats
from collections import defaultdict

# Load data from DATA_FILE
try:
    _data = json.load(open(DATA_FILE, 'r', encoding='utf-8'))
except Exception as e:
    _data = {}

# Extract available data
wrong_text_cases = _data.get("wrong_text_cases_sample", _data.get("wrong_text_cases", []))
overall_metrics = _data.get("overall_metrics", {})

# Initialize result structure
result = {
    "hypothesis_id": "H1",
    "statistics": {},
    "interpretation": "",
    "raw_data_sample": [],
    "success": True
}

# Process wrong_text_cases to calculate Recall@10 by sequence length
short_seq_recalls = []  # sequence length < 5
long_seq_recalls = []   # sequence length >= 5

short_seq_count = 0
long_seq_count = 0

fallback_used = 1  # 1 = wrong_text_cases fallback (since full test file not available in DATA_FILE)

for case in wrong_text_cases:
    try:
        user_id = case.get("user_id")
        history_ids = case.get("history_ids", [])
        target_id = case.get("target_id")
        predictions_ids = case.get("predictions_ids", [])
        target_rank = case.get("target_rank", 999)
        
        if history_ids is None or len(history_ids) == 0:
            continue
            
        seq_len = len(history_ids)
        
        # Calculate recall for this user (1 if target in top 10, 0 otherwise)
        # Use target_rank if available, otherwise check if target_id in predictions_ids[:10]
        if target_rank is not None and target_rank != 999:
            recall = 1 if target_rank <= 10 else 0
        else:
            recall = 1 if target_id in predictions_ids[:10] else 0
        
        if seq_len < 5:
            short_seq_count += 1
            short_seq_recalls.append(recall)
        else:
            long_seq_count += 1
            long_seq_recalls.append(recall)
            
    except Exception as e:
        continue

# Calculate statistics
if len(short_seq_recalls) > 0 and len(long_seq_recalls) > 0:
    short_seq_recall_mean = np.mean(short_seq_recalls)
    long_seq_recall_mean = np.mean(long_seq_recalls)
    short_seq_recall_std = np.std(short_seq_recalls, ddof=1) if len(short_seq_recalls) > 1 else 0.0
    long_seq_recall_std = np.std(long_seq_recalls, ddof=1) if len(long_seq_recalls) > 1 else 0.0
    
    # Calculate relative gap
    if long_seq_recall_mean > 0:
        relative_gap_percent = (long_seq_recall_mean - short_seq_recall_mean) / long_seq_recall_mean * 100
    else:
        relative_gap_percent = 0.0
    
    # Statistical tests
    try:
        t_stat, p_value_t = stats.ttest_ind(short_seq_recalls, long_seq_recalls)
        u_stat, p_value_u = stats.mannwhitneyu(short_seq_recalls, long_seq_recalls, alternative='two-sided')
        t_statistic = float(t_stat)
        p_value = float(p_value_t)  # Use t-test p-value as primary
    except Exception as e:
        t_statistic = 0.0
        p_value = 1.0
    
    # Determine hypothesis confirmation
    # Confirm criteria: short_seq_recall_mean < long_seq_recall_mean AND p_value < 0.05 AND relative_gap_percent > 20%
    # Refute criteria: p_value >= 0.05 OR short_seq_recall_mean >= long_seq_recall_mean
    # Partial criteria: p_value < 0.05 but relative_gap_percent <= 20% OR p_value < 0.1 and relative_gap_percent > 20%
    
    hypothesis_confirmed = 0  # 0 = refute, 1 = confirm, -1 = partial
    
    if short_seq_recall_mean < long_seq_recall_mean and p_value < 0.05 and relative_gap_percent > 20:
        hypothesis_confirmed = 1
    elif p_value >= 0.05 or short_seq_recall_mean >= long_seq_recall_mean:
        hypothesis_confirmed = 0
    elif p_value < 0.05 and relative_gap_percent <= 20:
        hypothesis_confirmed = -1
    elif p_value < 0.1 and relative_gap_percent > 20:
        hypothesis_confirmed = -1
    else:
        hypothesis_confirmed = 0
    
    # Build statistics
    result["statistics"] = {
        "short_seq_count": int(short_seq_count),
        "long_seq_count": int(long_seq_count),
        "short_seq_recall_mean": float(short_seq_recall_mean),
        "long_seq_recall_mean": float(long_seq_recall_mean),
        "short_seq_recall_std": float(short_seq_recall_std),
        "long_seq_recall_std": float(long_seq_recall_std),
        "relative_gap_percent": float(relative_gap_percent),
        "t_statistic": float(t_statistic),
        "p_value": float(p_value),
        "hypothesis_confirmed": int(hypothesis_confirmed),
        "fallback_used": int(fallback_used)
    }
    
    # Interpretation
    if hypothesis_confirmed == 1:
        interpretation = f"假设确认:短序列用户 (<5) 的 Recall@10 ({short_seq_recall_mean:.4f}) 显著低于长序列用户 (>=5) ({long_seq_recall_mean:.4f}), p={p_value:.4f}, 相对差距 {relative_gap_percent:.2f}%。"
    elif hypothesis_confirmed == 0:
        interpretation = f"假设反驳:未发现显著差异或短序列表现更好。短序列 Recall@10={short_seq_recall_mean:.4f}, 长序列 Recall@10={long_seq_recall_mean:.4f}, p={p_value:.4f}。"
    else:
        interpretation = f"部分确认:统计显著但差距不足或边缘显著。短序列 Recall@10={short_seq_recall_mean:.4f}, 长序列 Recall@10={long_seq_recall_mean:.4f}, p={p_value:.4f}, 差距 {relative_gap_percent:.2f}%。"
    
    result["interpretation"] = interpretation
    
    # Raw data sample
    result["raw_data_sample"] = wrong_text_cases[:5] if len(wrong_text_cases) >= 5 else wrong_text_cases

else:
    # Not enough data
    result["success"] = False
    result["statistics"] = {
        "short_seq_count": int(short_seq_count),
        "long_seq_count": int(long_seq_count),
        "short_seq_recall_mean": 0.0,
        "long_seq_recall_mean": 0.0,
        "short_seq_recall_std": 0.0,
        "long_seq_recall_std": 0.0,
        "relative_gap_percent": 0.0,
        "t_statistic": 0.0,
        "p_value": 1.0,
        "hypothesis_confirmed": 0,
        "fallback_used": int(fallback_used)
    }
    result["interpretation"] = "数据不足,无法进行有效统计检验。"
    result["raw_data_sample"] = wrong_text_cases[:5] if len(wrong_text_cases) >= 5 else wrong_text_cases

# Save result
save_result(result)