# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_1/result_H1.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import math
from collections import defaultdict

# Load data from DATA_FILE (automatically provided)
try:
    _data = json.load(open(DATA_FILE, 'r', encoding='utf-8'))
except Exception as e:
    error_result = {
        "hypothesis_id": "H1",
        "statistics": {
            "short_seq_recall": 0.0,
            "long_seq_recall": 0.0,
            "short_seq_count": 0,
            "long_seq_count": 0,
            "short_seq_hits": 0,
            "long_seq_hits": 0,
            "relative_gap_percent": 0.0,
            "z_statistic": 0.0,
            "p_value": 1.0,
            "hypothesis_status": "refuted"
        },
        "interpretation": f"Data loading failed: {str(e)}",
        "raw_data_sample": [],
        "success": False
    }
    save_result(error_result)
    exit(0)

# Extract wrong_text_cases from data
wrong_text_cases = _data.get("wrong_text_cases_sample", _data.get("wrong_text_cases", []))

if not wrong_text_cases or len(wrong_text_cases) == 0:
    error_result = {
        "hypothesis_id": "H1",
        "statistics": {
            "short_seq_recall": 0.0,
            "long_seq_recall": 0.0,
            "short_seq_count": 0,
            "long_seq_count": 0,
            "short_seq_hits": 0,
            "long_seq_hits": 0,
            "relative_gap_percent": 0.0,
            "z_statistic": 0.0,
            "p_value": 1.0,
            "hypothesis_status": "refuted"
        },
        "interpretation": "No wrong_text_cases data available",
        "raw_data_sample": [],
        "success": False
    }
    save_result(error_result)
    exit(0)

# Initialize counters for both groups
short_seq_users = 0
short_seq_hits = 0
long_seq_users = 0
long_seq_hits = 0

# Process each user case
for case in wrong_text_cases:
    try:
        history_ids = case.get("history_ids", [])
        target_rank = case.get("target_rank", -1)
        
        # Calculate sequence length
        seq_length = len(history_ids) if history_ids else 0
        
        # Determine if Recall@10 hit (target_rank <= 10 and target_rank != -1)
        is_hit = (target_rank != -1 and target_rank <= 10)
        
        # Group by sequence length
        if seq_length < 5:
            short_seq_users += 1
            if is_hit:
                short_seq_hits += 1
        else:
            long_seq_users += 1
            if is_hit:
                long_seq_hits += 1
    except Exception as e:
        continue

# Calculate recall rates
short_seq_recall = short_seq_hits / short_seq_users if short_seq_users > 0 else 0.0
long_seq_recall = long_seq_hits / long_seq_users if long_seq_users > 0 else 0.0

# Calculate relative gap percentage
if long_seq_recall > 0:
    relative_gap_percent = (long_seq_recall - short_seq_recall) / long_seq_recall * 100
else:
    relative_gap_percent = 0.0

# Perform two-proportion Z-test
def norm_cdf(x):
    """Approximation of standard normal CDF using error function"""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

# Try to use scipy if available
try:
    from scipy import stats
    use_scipy = True
except ImportError:
    use_scipy = False

if short_seq_users > 0 and long_seq_users > 0:
    # Calculate pooled proportion
    pooled_prop = (short_seq_hits + long_seq_hits) / (short_seq_users + long_seq_users)
    
    # Calculate standard error
    if pooled_prop > 0 and pooled_prop < 1:
        se = math.sqrt(pooled_prop * (1 - pooled_prop) * (1/short_seq_users + 1/long_seq_users))
        if se > 0:
            z_statistic = (short_seq_recall - long_seq_recall) / se
        else:
            z_statistic = 0.0
    else:
        z_statistic = 0.0
    
    # Calculate p-value (two-tailed test)
    if use_scipy:
        p_value = 2 * (1 - stats.norm.cdf(abs(z_statistic)))
    else:
        p_value = 2 * (1 - norm_cdf(abs(z_statistic)))
else:
    z_statistic = 0.0
    p_value = 1.0

# Determine hypothesis status
# Confirm criteria: p-value < 0.05 AND short_seq recall relative gap >= 20% (recall1/recall2 <= 0.8)
# Refute criteria: p-value >= 0.05 OR short_seq recall >= long_seq recall
# Partial criteria: p-value < 0.05 but gap < 20%, or p-value in 0.05-0.1 but gap >= 20%

hypothesis_status = "refuted"

if short_seq_recall < long_seq_recall:
    if p_value < 0.05:
        recall_ratio = short_seq_recall / long_seq_recall if long_seq_recall > 0 else 1.0
        if recall_ratio <= 0.8:  # gap >= 20%
            hypothesis_status = "confirmed"
        else:
            hypothesis_status = "partial"
    elif p_value < 0.1:
        recall_ratio = short_seq_recall / long_seq_recall if long_seq_recall > 0 else 1.0
        if recall_ratio <= 0.8:
            hypothesis_status = "partial"
        else:
            hypothesis_status = "refuted"

# Prepare raw data sample
raw_data_sample = wrong_text_cases[:5] if wrong_text_cases else []

# Create result dictionary
result = {
    "hypothesis_id": "H1",
    "statistics": {
        "short_seq_recall": round(short_seq_recall, 6),
        "long_seq_recall": round(long_seq_recall, 6),
        "short_seq_count": short_seq_users,
        "long_seq_count": long_seq_users,
        "short_seq_hits": short_seq_hits,
        "long_seq_hits": long_seq_hits,
        "relative_gap_percent": round(relative_gap_percent, 2),
        "z_statistic": round(z_statistic, 4),
        "p_value": round(p_value, 6),
        "hypothesis_status": hypothesis_status
    },
    "interpretation": f"Short sequence users (len<5) have Recall@10 of {short_seq_recall:.4f} vs long sequence users (len>=5) with {long_seq_recall:.4f}. " +
                      f"Relative gap is {relative_gap_percent:.2f}%. " +
                      f"Z-statistic: {z_statistic:.4f}, p-value: {p_value:.6f}. " +
                      f"Hypothesis status: {hypothesis_status}",
    "raw_data_sample": raw_data_sample,
    "success": True
}

# Save result
save_result(result)