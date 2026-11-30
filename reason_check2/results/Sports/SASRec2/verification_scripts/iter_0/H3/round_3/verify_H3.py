# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H3/round_3/result_H3.json"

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
from collections import Counter
import numpy as np
from scipy import stats

# Load data from DATA_FILE (automatically provided)
try:
    _data = json.load(open(DATA_FILE))
except Exception as e:
    error_result = {
        "hypothesis_id": "H3",
        "statistics": {"success": False, "error_message": f"Failed to load data: {str(e)}"},
        "interpretation": "数据加载失败",
        "raw_data_sample": []
    }
    save_result(error_result)
    sys.exit(0)

# Extract available data
wrong_text_cases = _data.get("wrong_text_cases", [])
item_text_map = _data.get("item_text_map", {})
overall_metrics = _data.get("overall_metrics", {})

# If wrong_text_cases is truncated, use sample
if len(wrong_text_cases) == 0:
    wrong_text_cases = _data.get("wrong_text_cases_sample", [])

def parse_category(categories_str):
    """Parse category string to extract Level-2 and Level-3 categories"""
    if not categories_str or not isinstance(categories_str, str):
        return None, None
    
    try:
        # Clean and split by '>'
        parts = [p.strip() for p in categories_str.split('>')]
        
        # Level-2 is index 1, Level-3 is index 2
        level2 = parts[1] if len(parts) > 1 else None
        level3 = parts[2] if len(parts) > 2 else None
        
        return level2, level3
    except Exception:
        return None, None

def get_item_category(item_id, item_text_map):
    """Get category information for an item"""
    item_id_str = str(item_id)
    if item_id_str not in item_text_map:
        return None, None
    
    item_info = item_text_map[item_id_str]
    if isinstance(item_info, dict):
        categories_str = item_info.get('categories', '')
        return parse_category(categories_str)
    return None, None

def calculate_mode_category(history_ids, item_text_map):
    """Calculate the mode category from history items (Level-2 preferred)"""
    level2_categories = []
    level3_categories = []
    
    for item_id in history_ids:
        level2, level3 = get_item_category(item_id, item_text_map)
        if level2:
            level2_categories.append(level2)
        if level3:
            level3_categories.append(level3)
    
    # Prefer Level-2 mode
    if level2_categories:
        counter = Counter(level2_categories)
        mode = counter.most_common(1)[0][0]
        return mode, 'level2'
    elif level3_categories:
        counter = Counter(level3_categories)
        mode = counter.most_common(1)[0][0]
        return mode, 'level3'
    else:
        return None, None

def two_proportion_z_test(n1, x1, n2, x2):
    """Perform two-proportion Z-test"""
    if n1 == 0 or n2 == 0:
        return None, None, None
    
    p1 = x1 / n1
    p2 = x2 / n2
    
    # pooled proportion
    p_pool = (x1 + x2) / (n1 + n2)
    
    # standard error
    if p_pool == 0 or p_pool == 1:
        return None, None, None
    
    se = math.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    
    if se == 0:
        return None, None, None
    
    z_stat = (p1 - p2) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    
    # 95% confidence interval for difference
    diff = p1 - p2
    ci_lower = diff - 1.96 * se
    ci_upper = diff + 1.96 * se
    
    return z_stat, p_value, (ci_lower, ci_upper)

# Main analysis
try:
    consistent_samples = 0
    consistent_hits = 0
    switch_samples = 0
    switch_hits = 0
    total_parseable = 0
    
    raw_data_sample = []
    
    for sample in wrong_text_cases[:500]:  # Process up to 500 samples
        user_id = sample.get('user_id')
        history_ids = sample.get('history_ids', [])
        target_id = sample.get('target_id')
        predictions_ids = sample.get('predictions_ids', [])
        target_rank = sample.get('target_rank', -1)
        
        # Get target category
        target_level2, target_level3 = get_item_category(target_id, item_text_map)
        
        # Get history mode category
        mode_category, mode_level = calculate_mode_category(history_ids, item_text_map)
        
        # Check if category is parseable
        if mode_category is None or target_level2 is None:
            continue
        
        total_parseable += 1
        
        # Determine consistency (using Level-2 as primary)
        is_consistent = (mode_category == target_level2)
        
        # Check hit (target in top-10 predictions)
        is_hit = target_id in predictions_ids[:10] or (target_rank is not None and target_rank <= 10)
        
        if is_consistent:
            consistent_samples += 1
            if is_hit:
                consistent_hits += 1
        else:
            switch_samples += 1
            if is_hit:
                switch_hits += 1
        
        # Collect sample for raw_data_sample
        if len(raw_data_sample) < 5:
            raw_data_sample.append({
                'user_id': user_id,
                'consistent': is_consistent,
                'hit': is_hit,
                'mode_category': mode_category,
                'target_category': target_level2
            })
    
    # Calculate hit rates
    hit_rate_consistent = consistent_hits / consistent_samples if consistent_samples > 0 else 0.0
    hit_rate_switch = switch_hits / switch_samples if switch_samples > 0 else 0.0
    
    # Statistical test
    z_stat, p_value, ci = two_proportion_z_test(
        consistent_samples, consistent_hits,
        switch_samples, switch_hits
    )
    
    # Effect size
    if hit_rate_consistent > 0:
        relative_diff = (hit_rate_switch / hit_rate_consistent - 1) * 100
    else:
        relative_diff = 0.0
    
    absolute_diff = hit_rate_switch - hit_rate_consistent
    
    # Category coverage
    category_coverage = total_parseable / len(wrong_text_cases) if len(wrong_text_cases) > 0 else 0.0
    
    # Determine conclusion
    significant = p_value < 0.05 if p_value is not None else False
    sample_adequate = consistent_samples >= 100 and switch_samples >= 100
    coverage_adequate = category_coverage >= 0.5
    
    if significant and relative_diff <= -30 and sample_adequate and coverage_adequate:
        conclusion = "confirm"
    elif not significant or relative_diff > -10 or category_coverage < 0.3:
        conclusion = "refute"
    else:
        conclusion = "partial"
    
    # Build result
    result = {
        "hypothesis_id": "H3",
        "statistics": {
            "category_coverage": round(category_coverage, 4),
            "sample_counts": {
                "consistent": consistent_samples,
                "switch": switch_samples
            },
            "hit_rates": {
                "consistent": round(hit_rate_consistent, 4),
                "switch": round(hit_rate_switch, 4)
            },
            "statistical_test": {
                "z_statistic": round(z_stat, 4) if z_stat is not None else None,
                "p_value": round(p_value, 4) if p_value is not None else None,
                "confidence_interval": [round(ci[0], 4), round(ci[1], 4)] if ci is not None else None,
                "significant": significant
            },
            "effect_size": {
                "relative_difference_percent": round(relative_diff, 2),
                "absolute_difference": round(absolute_diff, 4)
            },
            "conclusion": conclusion
        },
        "interpretation": f"类别切换组 Hit Rate@10 ({hit_rate_switch:.4f}) {'显著低于' if significant else '未显著低于'} 类别一致组 ({hit_rate_consistent:.4f}), 相对差异 {relative_diff:.2f}%, p-value={p_value:.4f if p_value is not None else 'N/A'}。结论:{conclusion}",
        "raw_data_sample": raw_data_sample
    }
    
    save_result(result)
    
except Exception as e:
    # Handle errors
    error_result = {
        "hypothesis_id": "H3",
        "statistics": {
            "success": False,
            "error_message": str(e)
        },
        "interpretation": f"验证失败:{str(e)}",
        "raw_data_sample": []
    }
    save_result(error_result)