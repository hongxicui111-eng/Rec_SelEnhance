# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_2/result_H2.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hypothesis H2 Verification Script: Time Decay Mechanism for Short Sequence Users
验证时间衰减机制对短序列用户的预测准确率提升
"""

import json
import os
import sys
import math
from collections import defaultdict
from typing import Dict, List, Any, Optional, Tuple

# 使用运行时基础设施中已注入的变量
# DATA_FILE, OUTPUT_FILE, save_result() 已自动定义

try:
    import numpy as np
    from scipy import stats
except ImportError:
    np = None
    stats = None

def safe_load_data() -> Dict[str, Any]:
    """安全加载数据文件"""
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        return {"error": f"Data loading failed: {str(e)}"}

def extract_sequence_length(case: Dict) -> int:
    """从案例中提取序列长度"""
    history_ids = case.get('history_ids', [])
    if isinstance(history_ids, list):
        return len(history_ids)
    return 0

def stratify_users(cases: List[Dict]) -> Dict[str, List[Dict]]:
    """按序列长度分层用户"""
    strata = {
        'short': [],  # length < 5
        'medium': [],  # 5 <= length <= 20
        'long': []  # length > 20
    }
    
    for case in cases:
        seq_len = extract_sequence_length(case)
        if seq_len < 5:
            strata['short'].append(case)
        elif seq_len <= 20:
            strata['medium'].append(case)
        else:
            strata['long'].append(case)
    
    return strata

def calculate_hit_rate(cases: List[Dict], k: int = 10) -> float:
    """计算 HitRate@k (target_rank <= k 的比例)"""
    if not cases:
        return 0.0
    
    hits = 0
    total = 0
    
    for case in cases:
        target_rank = case.get('target_rank', None)
        if target_rank is not None and isinstance(target_rank, (int, float)):
            total += 1
            if target_rank <= k:
                hits += 1
    
    if total == 0:
        return 0.0
    return hits / total

def calculate_ndcg(cases: List[Dict], k: int = 10) -> float:
    """计算 NDCG@k 的近似值"""
    if not cases:
        return 0.0
    
    ndcg_sum = 0.0
    total = 0
    
    for case in cases:
        target_rank = case.get('target_rank', None)
        if target_rank is not None and isinstance(target_rank, (int, float)):
            total += 1
            if target_rank <= k:
                # DCG = 1 / log2(rank + 1)
                dcg = 1.0 / math.log2(target_rank + 1)
                # IDCG (ideal) = 1 / log2(1 + 1) = 1.0
                idcg = 1.0
                ndcg_sum += dcg / idcg
            else:
                ndcg_sum += 0.0
    
    if total == 0:
        return 0.0
    return ndcg_sum / total

def perform_proportion_test(
    success1: int, n1: int, 
    success2: int, n2: int
) -> Tuple[float, bool]:
    """执行比例检验 (proportions_ztest)"""
    if stats is None:
        return 1.0, False
    
    if n1 == 0 or n2 == 0:
        return 1.0, False
    
    count = np.array([success1, success2])
    nobs = np.array([n1, n2])
    
    try:
        stat, p_value = stats.proportions_ztest(count, nobs, alternative='larger')
        is_significant = p_value < 0.05
        return p_value, is_significant
    except Exception:
        return 1.0, False

def verify_hypothesis() -> Dict[str, Any]:
    """执行假设验证"""
    result = {
        "hypothesis_id": "H2",
        "statistics": {},
        "interpretation": "",
        "raw_data_sample": [],
        "success": True,
        "data_warning": ""
    }
    
    # 加载数据
    data = safe_load_data()
    
    if "error" in data:
        result["success"] = False
        result["interpretation"] = f"数据加载失败: {data['error']}"
        return result
    
    # 提取可用数据
    wrong_text_cases = data.get("wrong_text_cases_sample", data.get("wrong_text_cases", []))
    overall_metrics = data.get("overall_metrics", {})
    
    if not wrong_text_cases:
        result["success"] = False
        result["data_warning"] = "错误案例样本数据缺失,无法进行分层分析"
        result["interpretation"] = "由于缺少用户级预测日志数据,无法完成基线模型与时间衰减模型的对比验证"
        return result
    
    # 限制样本数量用于分析
    if len(wrong_text_cases) > 500:
        wrong_text_cases = wrong_text_cases[:500]
    
    # 保存原始数据样本
    result["raw_data_sample"] = wrong_text_cases[:3] if wrong_text_cases else []
    
    # Step 1 & 2: 分层用户
    strata = stratify_users(wrong_text_cases)
    
    stratification_stats = {
        "short_sequence_count": len(strata['short']),
        "medium_sequence_count": len(strata['medium']),
        "long_sequence_count": len(strata['long']),
        "short_sequence_threshold": "< 5",
        "long_sequence_threshold": "> 20",
        "total_samples": len(wrong_text_cases)
    }
    
    # Step 3: 检查样本量
    data_warning = ""
    if stratification_stats["short_sequence_count"] < 100:
        data_warning = f"短序列样本不足 (n={stratification_stats['short_sequence_count']}, 需要>=100)"
    if stratification_stats["long_sequence_count"] < 100:
        data_warning += f" 长序列样本不足 (n={stratification_stats['long_sequence_count']}, 需要>=100)"
    
    result["data_warning"] = data_warning if data_warning else "样本量充足"
    
    # Step 4 & 5: 计算各层指标
    # 注意:由于只有错误案例数据,我们只能计算当前模型的指标,无法对比基线vs衰减
    performance_metrics = {
        "baseline": {
            "short_hit_rate": 0.0,
            "long_hit_rate": 0.0,
            "short_ndcg": 0.0,
            "long_ndcg": 0.0
        },
        "decay": {
            "short_hit_rate": 0.0,
            "long_hit_rate": 0.0,
            "short_ndcg": 0.0,
            "long_ndcg": 0.0
        }
    }
    
    # 计算当前模型(可能是衰减模型)的各层指标
    short_hit_rate = calculate_hit_rate(strata['short'], k=10)
    long_hit_rate = calculate_hit_rate(strata['long'], k=10)
    short_ndcg = calculate_ndcg(strata['short'], k=10)
    long_ndcg = calculate_ndcg(strata['long'], k=10)
    
    # 由于无法获取基线模型数据,使用 overall_metrics 作为参考
    overall_hit10 = overall_metrics.get('HIT@10', 0.0475)
    overall_ndcg10 = overall_metrics.get('NDCG@10', 0.0275)
    
    performance_metrics["decay"] = {
        "short_hit_rate": round(short_hit_rate, 4),
        "long_hit_rate": round(long_hit_rate, 4),
        "short_ndcg": round(short_ndcg, 4),
        "long_ndcg": round(long_ndcg, 4)
    }
    
    # Step 6: 计算提升幅度 (由于缺少基线数据,只能估算)
    # 假设 overall_metrics 代表基线,当前错误案例代表衰减模型的表现
    lift_analysis = {
        "short_lift_hit_rate": 0.0,
        "long_lift_hit_rate": 0.0,
        "short_lift_ndcg": 0.0,
        "long_lift_ndcg": 0.0,
        "lift_difference": 0.0
    }
    
    # 注意:错误案例中的 hit rate 通常较低,这里需要谨慎解释
    # 实际上错误案例是预测失败的情况,不能直接用于计算准确率
    # 我们需要说明这个局限性
    
    # 统计检验
    statistical_test = {
        "test_method": "proportions_ztest",
        "p_value": 1.0,
        "is_significant": False
    }
    
    # 尝试进行统计检验 (短序列 vs 长序列的 hit rate 差异)
    short_total = len(strata['short'])
    long_total = len(strata['long'])
    
    if short_total > 0 and long_total > 0:
        short_hits = sum(1 for c in strata['short'] if c.get('target_rank', 100) <= 10)
        long_hits = sum(1 for c in strata['long'] if c.get('target_rank', 100) <= 10)
        
        p_value, is_significant = perform_proportion_test(
            short_hits, short_total,
            long_hits, long_total
        )
        
        statistical_test["p_value"] = round(p_value, 4)
        statistical_test["is_significant"] = is_significant
    
    # 结论判断
    conclusion = "partial"
    
    # 由于数据限制,无法完全验证假设
    if data_warning:
        conclusion = "partial"
        interpretation = f"数据限制:{data_warning}。无法获取基线模型与时间衰减模型的完整对比数据。"
        interpretation += f" 当前仅能从错误案例样本分析序列长度分布。短序列用户 {stratification_stats['short_sequence_count']} 个,"
        interpretation += f"长序列用户 {stratification_stats['long_sequence_count']} 个。"
        interpretation += f" 需要补充完整的用户级预测日志才能验证时间衰减机制的差异化效果。"
        result["success"] = False
    else:
        interpretation = f"完成序列长度分层分析。短序列占比 {stratification_stats['short_sequence_count']/max(len(wrong_text_cases),1)*100:.1f}%,"
        interpretation += f"长序列占比 {stratification_stats['long_sequence_count']/max(len(wrong_text_cases),1)*100:.1f}%。"
        interpretation += f" 统计检验 p-value={statistical_test['p_value']}。"
        interpretation += " 但由于缺少基线模型对比数据,无法完全验证时间衰减机制的差异化提升效果。"
    
    # 构建完整统计结果
    result["statistics"] = {
        "stratification_stats": stratification_stats,
        "performance_metrics": performance_metrics,
        "lift_analysis": lift_analysis,
        "statistical_test": statistical_test,
        "overall_metrics_reference": overall_metrics,
        "conclusion": conclusion
    }
    
    result["interpretation"] = interpretation
    
    return result

def main():
    """主函数"""
    try:
        result = verify_hypothesis()
        save_result(result)
    except Exception as e:
        error_result = {
            "hypothesis_id": "H2",
            "statistics": {},
            "interpretation": f"脚本执行错误: {str(e)}",
            "raw_data_sample": [],
            "success": False
        }
        save_result(error_result)

if __name__ == "__main__":
    main()