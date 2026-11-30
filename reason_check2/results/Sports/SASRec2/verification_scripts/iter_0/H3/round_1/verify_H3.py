# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H3/round_1/result_H3.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import numpy as np
from collections import Counter
from scipy import stats
import sys

# Load data from DATA_FILE
with open(DATA_FILE, 'r', encoding='utf-8') as f:
    _data = json.load(f)

# Extract available data - use correct key names from data schema
wrong_text_cases = _data.get("wrong_text_cases_sample", [])
item_text_map = _data.get("item_text_map", {})

# Check if we have enough data
if len(wrong_text_cases) == 0:
    save_result({
        "hypothesis_id": "H3",
        "success": False,
        "error": "No test cases available",
        "statistics": {},
        "interpretation": "No test data found",
        "raw_data_sample": [],
        "conclusion": "refuted"
    })
    sys.exit(0)

# Build item-to-category mapping
# From item_text_map, extract Level-3 category from categories field
category_map = {}
parse_failures = 0

for item_id, item_info in item_text_map.items():
    try:
        if isinstance(item_info, dict) and 'categories' in item_info:
            categories_str = item_info['categories']
            if isinstance(categories_str, str) and ' > ' in categories_str:
                parts = categories_str.split(' > ')
                if len(parts) >= 3:
                    level_3_cat = parts[2].strip()
                    category_map[str(item_id)] = level_3_cat
                else:
                    parse_failures += 1
            else:
                parse_failures += 1
        else:
            parse_failures += 1
    except Exception:
        parse_failures += 1

# Process each test case
switch_hits = 0
switch_total = 0
consistent_hits = 0
consistent_total = 0
valid_samples = 0
invalid_samples = 0

raw_data_sample = []

for case in wrong_text_cases:
    try:
        history_ids = case.get('history_ids', [])
        target_id = case.get('target_id', None)
        predictions_ids = case.get('predictions_ids', [])
        
        if target_id is None or len(history_ids) == 0:
            invalid_samples += 1
            continue
        
        target_id_str = str(target_id)
        
        # Get target category
        target_cat = category_map.get(target_id_str, None)
        if target_cat is None:
            invalid_samples += 1
            continue
        
        # Get history categories
        history_cats = []
        for hist_id in history_ids:
            hist_id_str = str(hist_id)
            hist_cat = category_map.get(hist_id_str, None)
            if hist_cat is not None:
                history_cats.append(hist_cat)
        
        if len(history_cats) == 0:
            invalid_samples += 1
            continue
        
        # Find mode of history categories
        counter = Counter(history_cats)
        history_mode = counter.most_common(1)[0][0]
        
        # Determine if switch or consistent
        is_switch = (target_cat != history_mode)
        
        # Determine hit (target in top 10 predictions)
        top_10_preds = predictions_ids[:10] if isinstance(predictions_ids, list) else []
        is_hit = (target_id_str in [str(x) for x in top_10_preds])
        
        if is_switch:
            switch_total += 1
            if is_hit:
                switch_hits += 1
        else:
            consistent_total += 1
            if is_hit:
                consistent_hits += 1
        
        valid_samples += 1
        
        # Collect sample for raw_data_sample
        if len(raw_data_sample) < 5:
            raw_data_sample.append({
                "user_id": case.get('user_id'),
                "target_id": target_id,
                "target_cat": target_cat,
                "history_mode": history_mode,
                "is_switch": is_switch,
                "is_hit": is_hit
            })
    
    except Exception as e:
        invalid_samples += 1
        continue

# Check failure rate
total_cases = len(wrong_text_cases)
failure_rate = invalid_samples / total_cases if total_cases > 0 else 1

# Calculate hit rates
switch_rate = switch_hits / switch_total if switch_total > 0 else 0
consistent_rate = consistent_hits / consistent_total if consistent_total > 0 else 0

# Perform Z-test
if switch_total > 0 and consistent_total > 0:
    # One-tailed test: H0: p_switch >= p_consistent, H1: p_switch < p_consistent
    # Manual Z-test for two proportions
    p_pool = (switch_hits + consistent_hits) / (switch_total + consistent_total)
    se = np.sqrt(p_pool * (1 - p_pool) * (1/switch_total + 1/consistent_total))
    
    if se > 0:
        z_score = (switch_rate - consistent_rate) / se
        # One-tailed p-value (left tail)
        p_value = stats.norm.cdf(z_score)
    else:
        z_score = 0
        p_value = 1.0
else:
    z_score = 0
    p_value = 1.0

# Determine conclusion
rate_difference = switch_rate - consistent_rate

if failure_rate > 0.2:
    conclusion = "partial"
elif p_value < 0.05 and rate_difference < 0:
    conclusion = "confirmed"
elif p_value >= 0.05:
    if 0.05 <= p_value < 0.1 and rate_difference < 0:
        conclusion = "partial"
    else:
        conclusion = "refuted"
else:
    conclusion = "refuted"

# Build result
result = {
    "hypothesis_id": "H3",
    "success": True,
    "switch_group": {
        "total_samples": int(switch_total),
        "hits": int(switch_hits),
        "hit_rate": float(round(switch_rate, 4))
    },
    "consistent_group": {
        "total_samples": int(consistent_total),
        "hits": int(consistent_hits),
        "hit_rate": float(round(consistent_rate, 4))
    },
    "statistics": {
        "rate_difference": float(round(rate_difference, 4)),
        "z_score": float(round(z_score, 4)),
        "p_value": float(round(p_value, 4)),
        "failure_rate": float(round(failure_rate, 4))
    },
    "interpretation": f"Switch group hit rate ({switch_rate:.4f}) vs Consistent group ({consistent_rate:.4f}). Difference: {rate_difference:.4f}. Z-score: {z_score:.4f}, p-value: {p_value:.4f}. Category parsing failure rate: {failure_rate:.4f}. Conclusion: {conclusion}",
    "raw_data_sample": raw_data_sample[:5],
    "conclusion": conclusion
}

save_result(result)