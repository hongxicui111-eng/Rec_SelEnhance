# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_1/result_H2.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


# -*- coding: utf-8 -*-
"""
假设验证脚本 H2: 时间衰减机制对短序列用户的预测准确率提升验证
"""

import json
import os
import sys
import math
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

# 尝试导入 numpy 和 scipy
try:
    import numpy as np
    from scipy import stats
except ImportError:
    np = None
    stats = None

# ── 运行时基础设施 (自动注入, 不要重复定义!) ──
# DATA_FILE, OUTPUT_FILE, save_result() 已自动提供

def load_data():
    """加载数据文件"""
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def calculate_sequence_length(history_ids: List[int]) -> int:
    """计算用户序列长度"""
    if not history_ids:
        return 0
    return len(history_ids)

def stratify_users(user_data: List[Dict]) -> Tuple[List[int], List[int], Dict[int, int]]:
    """
    将用户按序列长度分层
    返回: (short_user_ids, long_user_ids, user_id -> sequence_length mapping)
    """
    short_users = []
    long_users = []
    user_seq_length = {}
    
    for user_record in user_data:
        user_id = user_record.get('user_id')
        history_ids = user_record.get('history_ids', [])
        seq_length = calculate_sequence_length(history_ids)
        
        if user_id is not None:
            user_seq_length[user_id] = seq_length
            
            if seq_length < 5:
                short_users.append(user_id)
            elif seq_length > 20:
                long_users.append(user_id)
    
    return short_users, long_users, user_seq_length

def extract_rank_logs(baseline_data: Dict, decay_data: Dict) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    提取基线模型和衰减模型的预测排名日志
    返回: (baseline_ranks, decay_ranks) 格式为 user_id -> target_rank
    """
    baseline_ranks = {}
    decay_ranks = {}
    
    # 处理基线模型排名日志
    if baseline_data:
        rank_logs = baseline_data.get('rank_logs', [])
        for log in rank_logs:
            user_id = log.get('user_id')
            target_rank = log.get('target_rank')
            if user_id is not None and target_rank is not None:
                baseline_ranks[user_id] = target_rank
    
    # 处理时间衰减模型排名日志
    if decay_data:
        # 尝试从用户序列长度信息中提取
        implementation = decay_data.get('implementation 方案', {})
        rank_logs = decay_data.get('rank_logs', [])
        
        for log in rank_logs:
            user_id = log.get('user_id')
            target_rank = log.get('target_rank')
            if user_id is not None and target_rank is not None:
                decay_ranks[user_id] = target_rank
    
    return baseline_ranks, decay_ranks

def calculate_hit_rate(user_ids: List[int], ranks: Dict[int, int], k: int = 10) -> float:
    """
    计算 HitRate@k
    目标物品排名 <= k 视为命中
    """
    if not user_ids:
        return 0.0
    
    hits = 0
    total = 0
    
    for user_id in user_ids:
        if user_id in ranks:
            total += 1
            if ranks[user_id] <= k:
                hits += 1
    
    if total == 0:
        return 0.0
    
    return hits / total

def bootstrap_lift_confidence_interval(
    user_ids: List[int], 
    baseline_ranks: Dict[int, int], 
    decay_ranks: Dict[int, int], 
    n_iterations: int = 1000,
    k: int = 10
) -> Tuple[float, List[float]]:
    """
    使用 Bootstrap 重采样计算 Lift 的 95% 置信区间
    返回: (point_estimate_lift, ci_95)
    """
    if np is None:
        # 如果没有 numpy,返回简单估计
        base_hr = calculate_hit_rate(user_ids, baseline_ranks, k)
        decay_hr = calculate_hit_rate(user_ids, decay_ranks, k)
        if base_hr > 0:
            lift = (decay_hr - base_hr) / base_hr
        else:
            lift = 0.0
        return lift, [lift, lift]
    
    lifts = []
    
    for _ in range(n_iterations):
        # 有放回采样
        sampled_users = np.random.choice(user_ids, size=len(user_ids), replace=True)
        
        base_hr = calculate_hit_rate(sampled_users.tolist(), baseline_ranks, k)
        decay_hr = calculate_hit_rate(sampled_users.tolist(), decay_ranks, k)
        
        if base_hr > 0:
            lift = (decay_hr - base_hr) / base_hr
        else:
            lift = 0.0
        
        lifts.append(lift)
    
    lifts = np.array(lifts)
    point_estimate = np.mean(lifts)
    ci_lower = np.percentile(lifts, 2.5)
    ci_upper = np.percentile(lifts, 97.5)
    
    return point_estimate, [float(ci_lower), float(ci_upper)]

def calculate_lift_diff_pvalue(
    short_user_ids: List[int], 
    long_user_ids: List[int],
    baseline_ranks: Dict[int, int], 
    decay_ranks: Dict[int, int],
    n_iterations: int = 1000,
    k: int = 10
) -> float:
    """
    计算短序列和长序列 Lift 差异的显著性 (p-value)
    """
    if np is None:
        return 0.5  # 默认值
    
    short_lifts = []
    long_lifts = []
    
    for _ in range(n_iterations):
        # 短序列采样
        sampled_short = np.random.choice(short_user_ids, size=len(short_user_ids), replace=True)
        base_hr_short = calculate_hit_rate(sampled_short.tolist(), baseline_ranks, k)
        decay_hr_short = calculate_hit_rate(sampled_short.tolist(), decay_ranks, k)
        lift_short = (decay_hr_short - base_hr_short) / base_hr_short if base_hr_short > 0 else 0.0
        short_lifts.append(lift_short)
        
        # 长序列采样
        sampled_long = np.random.choice(long_user_ids, size=len(long_user_ids), replace=True)
        base_hr_long = calculate_hit_rate(sampled_long.tolist(), baseline_ranks, k)
        decay_hr_long = calculate_hit_rate(sampled_long.tolist(), decay_ranks, k)
        lift_long = (decay_hr_long - base_hr_long) / base_hr_long if base_hr_long > 0 else 0.0
        long_lifts.append(lift_long)
    
    # 计算差异的 p-value
    short_lifts = np.array(short_lifts)
    long_lifts = np.array(long_lifts)
    
    diff = short_lifts - long_lifts
    pvalue = np.mean(diff <= 0) * 2  # 双侧检验
    
    return float(min(pvalue, 1.0))

def determine_conclusion(
    lift_short: float,
    lift_short_ci: List[float],
    lift_long: float,
    pvalue_diff: float
) -> str:
    """
    根据验证标准确定结论
    """
    # Confirm criteria: 
    # - lift_short CI 下限 > 15% 且上限 < 35%
    # - lift_short 显著大于 lift_long (p-value < 0.05)
    
    ci_lower, ci_upper = lift_short_ci
    
    if ci_lower > 0.15 and ci_upper < 0.35 and pvalue_diff < 0.05:
        return "confirm"
    
    # Refute criteria:
    # - lift_short CI 包含 0 或负值
    # - lift_long 显著大于 lift_short
    # - 无显著差异 (p-value > 0.1)
    # - 短序列提升幅度远低于 10%
    
    if ci_lower <= 0 or lift_short < 0.1 or pvalue_diff > 0.1 or lift_long > lift_short:
        return "refute"
    
    # Partial criteria
    return "partial"

def main():
    """主验证函数"""
    result = {
        "hypothesis_id": "H2",
        "statistics": {},
        "interpretation": "",
        "raw_data_sample": [],
        "success": True
    }
    
    try:
        # 加载数据
        data = load_data()
        if data is None:
            result["success"] = False
            result["interpretation"] = "无法加载数据文件"
            save_result(result)
            return
        
        # 提取可用数据
        wrong_text_cases = data.get("wrong_text_cases", [])
        if not wrong_text_cases:
            wrong_text_cases = data.get("wrong_text_cases_sample", [])
        
        baseline_data = data.get("基线模型预测排名日志 (Baseline Prediction Ranks)", None)
        decay_data = data.get("用户序列长度信息", None)
        
        # Step 1 & 2: 计算序列长度并分层
        short_users, long_users, user_seq_length = stratify_users(wrong_text_cases)
        
        # Step 3: 提取预测排名日志
        baseline_ranks, decay_ranks = extract_rank_logs(baseline_data, decay_data)
        
        # 检查是否有足够的排名数据
        if not baseline_ranks or not decay_ranks:
            result["success"] = False
            result["interpretation"] = "预测排名日志数据不完整"
            save_result(result)
            return
        
        # Step 4: 计算分层 HitRate
        base_hr_short = calculate_hit_rate(short_users, baseline_ranks, k=10)
        decay_hr_short = calculate_hit_rate(short_users, decay_ranks, k=10)
        base_hr_long = calculate_hit_rate(long_users, baseline_ranks, k=10)
        decay_hr_long = calculate_hit_rate(long_users, decay_ranks, k=10)
        
        # Step 5: 计算提升幅度
        lift_short = (decay_hr_short - base_hr_short) / base_hr_short if base_hr_short > 0 else 0.0
        lift_long = (decay_hr_long - base_hr_long) / base_hr_long if base_hr_long > 0 else 0.0
        
        # Bootstrap 置信区间
        lift_short_ci = [0.0, 0.0]
        pvalue_diff = 0.5
        
        if short_users and long_users:
            lift_short_point, lift_short_ci = bootstrap_lift_confidence_interval(
                short_users, baseline_ranks, decay_ranks, n_iterations=1000
            )
            lift_short = lift_short_point
            
            pvalue_diff = calculate_lift_diff_pvalue(
                short_users, long_users, baseline_ranks, decay_ranks, n_iterations=1000
            )
        
        # 确定结论
        conclusion = determine_conclusion(lift_short, lift_short_ci, lift_long, pvalue_diff)
        
        # 构建统计结果
        result["statistics"] = {
            "short_seq_users_count": len(short_users),
            "long_seq_users_count": len(long_users),
            "baseline_hit_rate_short": round(base_hr_short, 4),
            "decay_hit_rate_short": round(decay_hr_short, 4),
            "lift_short": round(lift_short, 4),
            "lift_short_ci_95": [round(lift_short_ci[0], 4), round(lift_short_ci[1], 4)],
            "baseline_hit_rate_long": round(base_hr_long, 4),
            "decay_hit_rate_long": round(decay_hr_long, 4),
            "lift_long": round(lift_long, 4),
            "lift_diff_significance": round(pvalue_diff, 4),
            "conclusion": conclusion
        }
        
        # 解读
        if conclusion == "confirm":
            interpretation = f"验证支持假设:短序列用户提升率 {lift_short:.2%} (95% CI: {lift_short_ci[0]:.2%}-{lift_short_ci[1]:.2%}),显著高于长序列用户 (p={pvalue_diff:.4f})"
        elif conclusion == "refute":
            interpretation = f"验证反驳假设:短序列用户提升率 {lift_short:.2%} 未达到预期,或与长序列无显著差异"
        else:
            interpretation = f"验证部分支持:短序列用户提升率 {lift_short:.2%},但未完全符合预期标准"
        
        result["interpretation"] = interpretation
        
        # 原始数据样本
        result["raw_data_sample"] = wrong_text_cases[:5] if wrong_text_cases else []
        
        # 保存结果
        save_result(result)
        
    except Exception as e:
        result["success"] = False
        result["interpretation"] = f"验证过程发生错误:{str(e)}"
        result["statistics"] = {
            "short_seq_users_count": 0,
            "long_seq_users_count": 0,
            "baseline_hit_rate_short": 0.0,
            "decay_hit_rate_short": 0.0,
            "lift_short": 0.0,
            "lift_short_ci_95": [0.0, 0.0],
            "baseline_hit_rate_long": 0.0,
            "decay_hit_rate_long": 0.0,
            "lift_long": 0.0,
            "lift_diff_significance": 0.0,
            "conclusion": "refute"
        }
        save_result(result)

if __name__ == "__main__":
    main()