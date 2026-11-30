# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H3/round_4/result_H3.json"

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
from scipy import stats
import numpy as np

# Load data from DATA_FILE (automatically injected)
try:
    _data = json.load(open(DATA_FILE))
except Exception as e:
    _data = {}

# Extract required data
wrong_text_cases = _data.get("wrong_text_cases_sample", _data.get("wrong_text_cases", []))
item_text_map = _data.get("item_text_map", {})

# Initialize result structure
result = {
    "hypothesis_id": "H3",
    "statistics": {},
    "interpretation": "",
    "raw_data_sample": []
}

try:
    # Step 1: Data loading and preprocessing
    # Build item_id to categories mapping
    item_category_map = {}
    for item_id, item_info in item_text_map.items():
        if isinstance(item_info, dict):
            # Check for categories field
            categories = item_info.get('categories', None)
            if categories:
                item_category_map[str(item_id)] = categories
    
    # Step 2: Define function to extract Level-3 Category
    def extract_level3_category(categories_string):
        if not categories_string or not isinstance(categories_string, str):
            return None
        parts = categories_string.split('>')
        if len(parts) >= 3:
            return parts[2].strip()  # Index 2 (0-based) for Level-3
        elif len(parts) >= 1:
            return parts[-1].strip()  # Return last available level
        return None
    
    # Step 3: Process each sample
    consistent_group = []
    switch_group = []
    valid_samples = 0
    total_samples = len(wrong_text_cases)
    
    for sample in wrong_text_cases:
        history_ids = sample.get('history_ids', [])
        target_id = sample.get('target_id', None)
        target_rank = sample.get('target_rank', None)
        
        # Get categories for history items
        history_categories = []
        for hist_id in history_ids:
            cat_str = item_category_map.get(str(hist_id), None)
            if cat_str:
                level3_cat = extract_level3_category(cat_str)
                if level3_cat:
                    history_categories.append(level3_cat)
        
        # Get category for target item
        target_cat_str = item_category_map.get(str(target_id), None)
        target_category = None
        if target_cat_str:
            target_category = extract_level3_category(target_cat_str)
        
        # Check if we have valid category information
        if not history_categories or not target_category:
            continue
        
        valid_samples += 1
        
        # Calculate mode category for history
        if history_categories:
            mode_category = Counter(history_categories).most_common(1)[0][0]
        else:
            mode_category = None
        
        # Mark as switch or consistent
        if mode_category and target_category:
            if target_category != mode_category:
                switch_group.append(sample)
            else:
                consistent_group.append(sample)
    
    # Step 4: Calculate Hit Rate@10 for both groups
    def calculate_hit_rate(group):
        hits = 0
        for sample in group:
            target_rank = sample.get('target_rank', None)
            if target_rank is not None and target_rank <= 10:
                hits += 1
        count = len(group)
        hit_rate = hits / count if count > 0 else 0
        return hits, count, hit_rate
    
    consistent_hits, consistent_count, consistent_hit_rate = calculate_hit_rate(consistent_group)
    switch_hits, switch_count, switch_hit_rate = calculate_hit_rate(switch_group)
    
    # Step 5: Two-Proportion Z-Test
    z_stat = 0
    p_value = 1.0
    if consistent_count > 0 and switch_count > 0:
        count = np.array([consistent_hits, switch_hits])
        nobs = np.array([consistent_count, switch_count])
        # Test if consistent group has higher hit rate than switch group
        z_stat, p_value = stats.proportions_ztest(count, nobs, alternative='larger')
    
    # Step 6: Calculate relative difference
    if consistent_hit_rate > 0:
        relative_difference = (consistent_hit_rate - switch_hit_rate) / consistent_hit_rate
    else:
        relative_difference = 0
    
    # Calculate sample coverage
    sample_coverage = valid_samples / total_samples if total_samples > 0 else 0
    
    # Determine verification status based on criteria
    if sample_coverage >= 0.8 and p_value < 0.05 and relative_difference >= 0.3:
        verification_status = "confirmed"
    elif sample_coverage >= 0.5 and (p_value < 0.1 or (relative_difference >= 0.1 and relative_difference < 0.3)):
        verification_status = "partial"
    elif switch_hit_rate > consistent_hit_rate or relative_difference < 0.1 or p_value >= 0.05:
        verification_status = "refuted"
    else:
        verification_status = "failed"
    
    # Build statistics
    result["statistics"] = {
        "verification_status": verification_status,
        "sample_coverage": round(sample_coverage, 4),
        "consistent_group": {
            "count": consistent_count,
            "hits": consistent_hits,
            "hit_rate": round(consistent_hit_rate, 4)
        },
        "switch_group": {
            "count": switch_count,
            "hits": switch_hits,
            "hit_rate": round(switch_hit_rate, 4)
        },
        "relative_difference": round(relative_difference, 4),
        "z_test_p_value": round(p_value, 6),
        "confidence_level": round(1 - p_value, 4),
        "z_statistic": round(z_stat, 4) if consistent_count > 0 and switch_count > 0 else None
    }
    
    # Interpretation
    if verification_status == "confirmed":
        interpretation = "假设验证成功:类别切换组的 Hit Rate@10 显著低于类别一致组 (相对差异 {:.1f}%, p-value={:.4f}),支持'类别不一致时模型命中概率降低'的假设。".format(relative_difference * 100, p_value)
    elif verification_status == "partial":
        interpretation = "假设部分验证:类别切换组 Hit Rate 低于一致组,但差异显著性或效应量未达到确认标准 (相对差异 {:.1f}%, p-value={:.4f})。".format(relative_difference * 100, p_value)
    elif verification_status == "refuted":
        interpretation = "假设被 refute:类别切换组 Hit Rate 未显著低于一致组,或差异不显著 (相对差异 {:.1f}%, p-value={:.4f})。".format(relative_difference * 100, p_value)
    else:
        interpretation = "验证失败:样本覆盖率不足或数据无法有效分析。"
    
    result["interpretation"] = interpretation
    
    # Raw data sample (first 3 valid samples)
    result["raw_data_sample"] = wrong_text_cases[:3] if wrong_text_cases else []
    
    # Save result
    save_result(result)
    
except Exception as e:
    result["statistics"] = {
        "verification_status": "failed",
        "error_message": str(e)
    }
    result["interpretation"] = "验证脚本执行出错:{}".format(str(e))
    result["raw_data_sample"] = []
    save_result(result)