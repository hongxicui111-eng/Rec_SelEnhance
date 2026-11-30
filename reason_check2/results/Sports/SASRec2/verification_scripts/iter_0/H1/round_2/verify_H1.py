# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_2/result_H1.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import math
import sys
from scipy.stats import norm

# Load data from DATA_FILE (automatically injected)
try:
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
except Exception as e:
    save_result({
        "hypothesis_id": "H1",
        "statistics": {},
        "interpretation": f"Failed to load data: {str(e)}",
        "raw_data_sample": [],
        "success": False
    })
    sys.exit(0)

# Extract wrong_text_cases_sample
wrong_text_cases = data.get("wrong_text_cases_sample", [])

if not wrong_text_cases or len(wrong_text_cases) == 0:
    save_result({
        "hypothesis_id": "H1",
        "statistics": {},
        "interpretation": "No data available for analysis",
        "raw_data_sample": [],
        "success": False
    })
    sys.exit(0)

# Initialize counters
short_hits = 0
short_total = 0
long_hits = 0
long_total = 0

# Process each sample
valid_samples = []
for case in wrong_text_cases:
    try:
        history_ids = case.get("history_ids", [])
        target_rank = case.get("target_rank", -1)
        
        # Filter out invalid samples (target_rank = -1 or missing)
        if target_rank is None or target_rank == -1:
            continue
        
        seq_len = len(history_ids)
        
        # Store valid sample for raw_data_sample
        valid_samples.append({
            "user_id": case.get("user_id"),
            "seq_len": seq_len,
            "target_rank": target_rank
        })
        
        # Group by sequence length
        if seq_len < 5:
            short_total += 1
            if target_rank <= 10:
                short_hits += 1
        else:
            long_total += 1
            if target_rank <= 10:
                long_hits += 1
    except Exception as e:
        continue

# Calculate Recall@10
if short_total > 0:
    short_recall = short_hits / short_total
else:
    short_recall = 0.0

if long_total > 0:
    long_recall = long_hits / long_total
else:
    long_recall = 0.0

# Calculate relative gap
if long_recall > 0:
    relative_gap = (long_recall - short_recall) / long_recall * 100
else:
    relative_gap = 0.0

# Two-proportion Z-test
if short_total > 0 and long_total > 0:
    pooled_p = (short_hits + long_hits) / (short_total + long_total)
    se = math.sqrt(pooled_p * (1 - pooled_p) * (1/short_total + 1/long_total))
    if se > 0:
        z_statistic = (long_recall - short_recall) / se
        p_value = 2 * (1 - norm.cdf(abs(z_statistic)))
    else:
        z_statistic = 0.0
        p_value = 1.0
else:
    z_statistic = 0.0
    p_value = 1.0

# Determine hypothesis confirmation
hypothesis_confirmed = (
    p_value < 0.05 and
    long_recall > short_recall and
    relative_gap >= 20 and
    short_total >= 50 and
    long_total >= 50
)

# Determine confidence level
if hypothesis_confirmed:
    confidence_level = "高置信度确认"
elif p_value < 0.05 and relative_gap >= 20:
    confidence_level = "统计显著但样本不足"
elif p_value < 0.05:
    confidence_level = "显著但差距不足"
elif relative_gap >= 20:
    confidence_level = "差距大但不显著"
elif 0.05 <= p_value < 0.1:
    confidence_level = "边缘显著"
else:
    confidence_level = "未确认"

# Prepare raw data sample (first 5 valid samples)
raw_data_sample = valid_samples[:5] if valid_samples else []

# Prepare statistics
statistics = {
    "short_seq_count": short_total,
    "long_seq_count": long_total,
    "short_seq_recall": round(short_recall, 4),
    "long_seq_recall": round(long_recall, 4),
    "relative_gap_percent": round(relative_gap, 2),
    "z_statistic": round(z_statistic, 4),
    "p_value": round(p_value, 6),
    "hypothesis_confirmed": hypothesis_confirmed,
    "confidence_level": confidence_level
}

# Prepare interpretation
interpretation = f"短序列组({short_total}样本) Recall@10={short_recall:.4f}, 长序列组({long_total}样本) Recall@10={long_recall:.4f}. "
interpretation += f"相对差距{relative_gap:.2f}%, p-value={p_value:.6f}. "
if hypothesis_confirmed:
    interpretation += "假设得到确认:短序列用户表现显著较差。"
else:
    interpretation += "假设未得到充分确认。"

# Save result
result = {
    "hypothesis_id": "H1",
    "statistics": statistics,
    "interpretation": interpretation,
    "raw_data_sample": raw_data_sample,
    "success": True
}

save_result(result)