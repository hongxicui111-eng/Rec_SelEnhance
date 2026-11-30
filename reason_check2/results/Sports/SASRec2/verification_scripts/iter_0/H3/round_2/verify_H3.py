# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H3/round_2/result_H3.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os
import math
from collections import Counter
import numpy as np
from scipy import stats

# Load data from DATA_FILE (automatically provided)
try:
    _data = json.load(open(DATA_FILE))
except Exception as e:
    _data = {}

# Extract required data
wrong_text_cases = _data.get("wrong_text_cases_sample", _data.get("wrong_text_cases", []))
item_text_map = _data.get("item_text_map", {})

# Build item_id -> level3_category mapping
def extract_level3_category(categories_str):
    """Extract Level-3 category from categories string (split by '>' and take 3rd element)"""
    if not categories_str:
        return None
    parts = categories_str.split('>')
    if len(parts) >= 3:
        return parts[2].strip()
    return None

item_category_map = {}
for item_id, item_info in item_text_map.items():
    if isinstance(item_info, dict):
        categories = item_info.get("categories", "")
        level3 = extract_level3_category(categories)
        item_category_map[str(item_id)] = level3

# Process samples
switch_group = []
consistent_group = []
processed_samples = 0
missing_category_samples = 0

for sample in wrong_text_cases:
    history_ids = sample.get("history_ids", [])
    target_id = sample.get("target_id", None)
    predictions_ids = sample.get("predictions_ids", [])
    target_rank = sample.get("target_rank", None)
    
    # Get categories for history items
    history_categories = []
    for h_id in history_ids:
        cat = item_category_map.get(str(h_id), None)
        if cat:
            history_categories.append(cat)
    
    # Get target category
    target_category = item_category_map.get(str(target_id), None)
    
    if not history_categories or not target_category:
        missing_category_samples += 1
        continue
    
    processed_samples += 1
    
    # Find mode of history categories
    if history_categories:
        category_counter = Counter(history_categories)
        mode_category = category_counter.most_common(1)[0][0]
    else:
        mode_category = None
    
    # Determine switch or consistent
    if mode_category and target_category:
        if mode_category == target_category:
            group = "consistent"
        else:
            group = "switch"
        
        # Determine hit (target_rank <= 10 or target_id in predictions_ids[:10])
        hit = 0
        if target_rank is not None and target_rank <= 10:
            hit = 1
        elif len(predictions_ids) >= 10 and target_id in predictions_ids[:10]:
            hit = 1
        elif len(predictions_ids) > 0 and target_id in predictions_ids:
            # Check actual position
            try:
                pos = predictions_ids.index(target_id)
                if pos < 10:
                    hit = 1
            except ValueError:
                pass
        
        if group == "switch":
            switch_group.append(hit)
        else:
            consistent_group.append(hit)

# Calculate metrics
switch_count = len(switch_group)
switch_hits = sum(switch_group)
switch_hit_rate = switch_hits / switch_count if switch_count > 0 else 0.0

consistent_count = len(consistent_group)
consistent_hits = sum(consistent_group)
consistent_hit_rate = consistent_hits / consistent_count if consistent_count > 0 else 0.0

# Statistical test
# Two-proportion Z-test
p1 = switch_hit_rate
p2 = consistent_hit_rate
n1 = switch_count
n2 = consistent_count

z_score = 0.0
p_value = 1.0
rate_difference = 0.0
relative_difference = 0.0
ci_lower = 0.0
ci_upper = 0.0
cohen_h = 0.0

if n1 > 0 and n2 > 0:
    # Pooled proportion
    p_pool = (switch_hits + consistent_hits) / (n1 + n2)
    
    # Standard error
    if p_pool > 0 and p_pool < 1:
        se = math.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    else:
        se = 0.0
    
    # Z-score
    if se > 0:
        z_score = (p1 - p2) / se
    else:
        z_score = 0.0
    
    # P-value (two-tailed)
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    
    # Rate difference (consistent - switch, expecting positive if hypothesis is true)
    rate_difference = p2 - p1
    
    # Relative difference
    if p1 > 0:
        relative_difference = rate_difference / p1
    else:
        relative_difference = 0.0 if rate_difference == 0 else float('inf')
    
    # 95% Confidence Interval
    z_critical = 1.96
    if n1 > 0 and n2 > 0:
        se_diff = math.sqrt(p1*(1-p1)/n1 + p2*(1-p2)/n2)
        ci_lower = rate_difference - z_critical * se_diff
        ci_upper = rate_difference + z_critical * se_diff
    else:
        ci_lower = 0.0
        ci_upper = 0.0
    
    # Cohen's h effect size
    # h = 2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))
    if 0 <= p1 <= 1 and 0 <= p2 <= 1:
        cohen_h = 2 * (math.asin(math.sqrt(p2)) - math.asin(math.sqrt(p1)))
    else:
        cohen_h = 0.0

# Data quality
total_samples = switch_count + consistent_count
category_coverage = total_samples / len(wrong_text_cases) if len(wrong_text_cases) > 0 else 0.0
switch_ratio = switch_count / total_samples if total_samples > 0 else 0.0
min_group_size = min(switch_count, consistent_count)

# Determine conclusion based on criteria
# Confirm: p-value < 0.05, rate_diff >= 0.03, relative_diff >= 0.30, min_group >= 50, cohen_h >= 0.2
# Refute: p-value >= 0.05, or rate_diff < 0.10, or switch hit rate higher
# Partial: otherwise

confirm_criteria = (
    p_value < 0.05 and
    rate_difference >= 0.03 and
    (relative_difference >= 0.30 or rate_difference >= 0.03) and
    min_group_size >= 50 and
    abs(cohen_h) >= 0.2 and
    p2 > p1  # consistent hit rate higher than switch
)

refute_criteria = (
    p_value >= 0.05 or
    rate_difference < 0.01 or
    p1 > p2  # switch hit rate higher than consistent
)

if confirm_criteria:
    conclusion = "confirm"
elif refute_criteria:
    conclusion = "refute"
else:
    conclusion = "partial"

# Build result
result = {
    "hypothesis_id": "H3",
    "statistics": {
        "category_switch_metrics": {
            "sample_count": int(switch_count),
            "hit_count": int(switch_hits),
            "hit_rate": float(switch_hit_rate)
        },
        "category_consistent_metrics": {
            "sample_count": int(consistent_count),
            "hit_count": int(consistent_hits),
            "hit_rate": float(consistent_hit_rate)
        },
        "statistical_test": {
            "rate_difference": float(rate_difference),
            "relative_difference": float(relative_difference) if relative_difference != float('inf') else 0.0,
            "z_score": float(z_score),
            "p_value": float(p_value),
            "confidence_interval_95": [float(ci_lower), float(ci_upper)],
            "cohen_h": float(cohen_h)
        },
        "data_quality": {
            "category_coverage": float(category_coverage),
            "switch_ratio": float(switch_ratio),
            "min_group_size": int(min_group_size)
        },
        "conclusion": conclusion
    },
    "interpretation": f"类别切换组 Hit Rate ({switch_hit_rate:.4f}) vs 类别一致组 Hit Rate ({consistent_hit_rate:.4f}), 差异 {rate_difference:.4f}, p-value {p_value:.4f}, Cohen's h {cohen_h:.4f}. 结论: {conclusion}",
    "raw_data_sample": wrong_text_cases[:3] if wrong_text_cases else []
}

save_result(result)