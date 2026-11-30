# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H3/round_5/result_H3.json"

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

# Load data from DATA_FILE
_data = json.load(open(DATA_FILE, 'r', encoding='utf-8'))

# Extract available data
wrong_text_cases = _data.get("wrong_text_cases", [])
item_text_map = _data.get("item_text_map", {})

# If wrong_text_cases is empty, try sample
if not wrong_text_cases:
    wrong_text_cases = _data.get("wrong_text_cases_sample", [])

# Function to extract Level-3 category from item_text_map
def get_item_category(item_id, item_text_map):
    """
    Extract Level-3 category from item_text_map
    Categories are stored in 'categories' field, split by '>'
    Level-3 means the 4th level (index 3)
    """
    item_id_str = str(item_id)
    if item_id_str not in item_text_map:
        return None
    
    item_info = item_text_map[item_id_str]
    if isinstance(item_info, dict):
        categories = item_info.get("categories", "")
        if categories and ">" in categories:
            parts = categories.split(">")
            if len(parts) >= 4:
                return parts[3].strip()
            elif len(parts) >= 1:
                return parts[-1].strip()
        else:
            return categories
    return None

# Function to calculate mode category from history
def get_mode_category(history_ids, item_text_map):
    """
    Calculate the mode (most frequent) category from history items
    """
    categories = []
    for item_id in history_ids:
        cat = get_item_category(item_id, item_text_map)
        if cat:
            categories.append(cat)
    
    if not categories:
        return None
    
    counter = Counter(categories)
    mode_category = counter.most_common(1)[0][0]
    return mode_category

# Function to check Hit@10
def check_hit_at_10(target_id, predictions_ids, target_rank):
    """
    Check if target is in top 10 predictions
    """
    if target_rank is not None:
        return target_rank <= 10
    elif predictions_ids:
        return target_id in predictions_ids[:10]
    return False

# Process samples
category_switch_hits = 0
category_switch_total = 0
category_consistent_hits = 0
category_consistent_total = 0
missing_category_items = 0
total_items_checked = 0

processed_samples = []

for sample in wrong_text_cases:
    try:
        if not isinstance(sample, dict):
            continue
        
        history_ids = sample.get("history_ids", [])
        target_id = sample.get("target_id", None)
        predictions_ids = sample.get("predictions_ids", [])
        target_rank = sample.get("target_rank", None)
        
        if not history_ids or not target_id:
            continue
        
        # Get target category
        target_category = get_item_category(target_id, item_text_map)
        total_items_checked += 1
        if not target_category:
            missing_category_items += 1
        
        # Get mode category from history
        mode_category = get_mode_category(history_ids, item_text_map)
        
        if not target_category or not mode_category:
            continue
        
        # Determine switch flag
        switch_flag = (target_category != mode_category)
        
        # Check Hit@10
        hit = check_hit_at_10(target_id, predictions_ids, target_rank)
        
        if switch_flag:
            category_switch_total += 1
            if hit:
                category_switch_hits += 1
        else:
            category_consistent_total += 1
            if hit:
                category_consistent_hits += 1
        
        processed_samples.append({
            "user_id": sample.get("user_id"),
            "switch_flag": switch_flag,
            "hit": hit,
            "target_category": target_category,
            "mode_category": mode_category
        })
    except Exception as e:
        continue

# Calculate hit rates
hit_rate_switch = category_switch_hits / category_switch_total if category_switch_total > 0 else 0.0
hit_rate_consistent = category_consistent_hits / category_consistent_total if category_consistent_total > 0 else 0.0

# Calculate relative difference
if hit_rate_consistent > 0:
    relative_diff = (hit_rate_consistent - hit_rate_switch) / hit_rate_consistent
else:
    relative_diff = 0.0

# Two-proportion z-test
z_statistic = None
p_value = 1.0
confidence_interval = [0.0, 0.0]

if category_switch_total > 0 and category_consistent_total > 0:
    # Using scipy.stats for two-proportion z-test
    # Convert to counts for proportions test
    count_switch = category_switch_hits
    n_switch = category_switch_total
    count_consistent = category_consistent_hits
    n_consistent = category_consistent_total
    
    # Calculate pooled proportion
    p_pool = (count_switch + count_consistent) / (n_switch + n_consistent)
    
    # Calculate standard error
    se = math.sqrt(p_pool * (1 - p_pool) * (1/n_switch + 1/n_consistent))
    
    if se > 0:
        # Calculate z-statistic
        p1 = count_switch / n_switch
        p2 = count_consistent / n_consistent
        z_statistic = (p1 - p2) / se
        
        # Calculate p-value (two-tailed)
        p_value = 2 * (1 - stats.norm.cdf(abs(z_statistic)))
        
        # Calculate 95% confidence interval for difference
        diff = p2 - p1
        se_diff = math.sqrt(p1*(1-p1)/n_switch + p2*(1-p2)/n_consistent)
        margin = 1.96 * se_diff
        confidence_interval = [diff - margin, diff + margin]

# Determine conclusion
conclusion = "partial"
if p_value < 0.05 and relative_diff > 0.20 and category_switch_total >= 100 and category_consistent_total >= 100:
    conclusion = "confirmed"
elif p_value > 0.05 or relative_diff < 0.10:
    conclusion = "refute"

# Calculate data coverage
item_text_map_coverage = 1.0 - (missing_category_items / total_items_checked) if total_items_checked > 0 else 0.0

# Prepare result
result = {
    "hypothesis_id": "H3",
    "sample_counts": {
        "category_switch": category_switch_total,
        "category_consistent": category_consistent_total
    },
    "hit_rates": {
        "category_switch": hit_rate_switch,
        "category_consistent": hit_rate_consistent
    },
    "hit_counts": {
        "category_switch": category_switch_hits,
        "category_consistent": category_consistent_hits
    },
    "statistical_test": {
        "method": "two_proportion_z_test",
        "z_statistic": z_statistic,
        "p_value": p_value,
        "relative_difference": relative_diff,
        "confidence_interval_95": confidence_interval,
        "significance_level": 0.05
    },
    "conclusion": conclusion,
    "data_coverage": {
        "item_text_map_coverage": item_text_map_coverage,
        "missing_category_items": missing_category_items
    },
    "interpretation": f"Category switching analysis shows {'significant' if p_value < 0.05 else 'no significant'} impact on hit rate. Switch group hit rate: {hit_rate_switch:.4f}, Consistent group hit rate: {hit_rate_consistent:.4f}. Relative difference: {relative_diff:.4f}. Conclusion: {conclusion}.",
    "raw_data_sample": processed_samples[:5] if processed_samples else [],
    "success": True
}

# Save result
save_result(result)