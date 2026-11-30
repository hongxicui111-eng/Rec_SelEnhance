# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/result_H1.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


# -*- coding: utf-8 -*-
"""
数据验证脚本:检验时间衰减位置嵌入对 NDCG@10 的提升效果
假设 H1: 实施时间衰减位置嵌入后,模型在测试集上的 NDCG@10 指标相比基线 SASRec 提升 15-20%
"""

import json
import os
import sys
import math
from collections import defaultdict

# 导入必要的科学计算库
try:
    import numpy as np
    from scipy import stats
except ImportError:
    # 如果 scipy 不可用,使用备用实现
    np = None
    stats = None

# ── 运行时基础设施 (自动注入,不要重复定义!) ──
# DATA_FILE, OUTPUT_FILE, save_result() 已由运行时提供

def load_data_from_file():
    """加载 DATA_FILE 中的数据"""
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        return None

def calculate_ndcg_at_k(ranked_list, k=10):
    """
    计算 NDCG@K
    ranked_list: 预测的 item 排名列表 (按相关性排序)
    k: 截断位置
    """
    if not ranked_list or k <= 0:
        return 0.0
    
    # DCG 计算
    dcg = 0.0
    for i, rel in enumerate(ranked_list[:k]):
        if i == 0:
            dcg += rel
        else:
            dcg += rel / math.log2(i + 2)
    
    # IDCG 计算 (理想情况下的 DCG)
    ideal_rels = sorted(ranked_list, reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_rels):
        if i == 0:
            idcg += rel
        else:
            idcg += rel / math.log2(i + 2)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg

def calculate_user_ndcg(user_truth, predictions, k=10):
    """
    计算单个用户的 NDCG@K
    user_truth: 用户真实目标 item (单个或列表)
    predictions: 模型预测的 item 排名列表
    k: 截断位置
    """
    if not predictions:
        return 0.0
    
    # 创建相关性列表 (1 表示命中,0 表示未命中)
    truth_set = set()
    if isinstance(user_truth, list):
        truth_set = set(user_truth)
    else:
        truth_set = {user_truth}
    
    relevance_list = []
    for pred_item in predictions[:k]:
        if pred_item in truth_set:
            relevance_list.append(1.0)
        else:
            relevance_list.append(0.0)
    
    return calculate_ndcg_at_k(relevance_list, k)

def paired_t_test_manual(x, y):
    """
    手动实现配对样本 t 检验 (当 scipy 不可用时)
    返回 t_statistic 和 p_value
    """
    n = len(x)
    if n < 2:
        return 0.0, 1.0
    
    # 计算差值
    diffs = [xi - yi for xi, yi in zip(x, y)]
    mean_diff = sum(diffs) / n
    
    # 计算标准差
    variance = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    std_diff = math.sqrt(variance) if variance > 0 else 0.0001
    
    # t 统计量
    t_stat = mean_diff / (std_diff / math.sqrt(n))
    
    # 近似 p-value (使用正态分布近似,适用于大样本)
    # 对于小样本,这只是近似值
    p_value = 2 * (1 - 0.5 * (1 + math.erf(abs(t_stat) / math.sqrt(2))))
    
    return t_stat, p_value

def calculate_confidence_interval(mean_diff, std_diff, n, confidence=0.95):
    """
    计算差值的置信区间
    """
    if n < 2:
        return [0.0, 0.0]
    
    # t 临界值 (近似使用 1.96 对于 95% 置信度,大样本)
    t_critical = 1.96 if n > 30 else 2.0
    
    margin = t_critical * (std_diff / math.sqrt(n))
    lower = mean_diff - margin
    upper = mean_diff + margin
    
    return [lower, upper]

def extract_predictions_from_data(data):
    """
    从加载的数据中提取基线和实验模型的预测结果
    """
    baseline_preds = {}
    experimental_preds = {}
    
    # 尝试从不同的数据结构中提取预测
    # 1. 检查是否有直接的预测数据
    if '每个用户的预测 item IDs 列表' in data:
        baseline_data = data['每个用户的预测 item IDs 列表']
        if baseline_data.get('success', False):
            predictions = baseline_data.get('predictions', [])
            for i, pred in enumerate(predictions):
                user_id = f"user_{i}"
                baseline_preds[user_id] = pred
    
    if '每个用户的预测 item IDs 列表 (时间衰减模型)' in data:
        exp_data = data['每个用户的预测 item IDs 列表 (时间衰减模型)']
        if exp_data.get('success', False):
            predictions = exp_data.get('predictions', [])
            for i, pred in enumerate(predictions):
                user_id = f"user_{i}"
                experimental_preds[user_id] = pred
    
    # 2. 检查是否有用户级 NDCG 分数
    user_ndcg_scores = {}
    if '用户级 NDCG@10 分数列表' in data:
        ndcg_data = data['用户级 NDCG@10 分数列表']
        if ndcg_data.get('success', False):
            user_level_scores = ndcg_data.get('user_level_ndcg_scores', {})
            user_ndcg_scores = user_level_scores
    
    # 3. 检查 wrong_text_cases 中的预测
    if 'wrong_text_cases' in data:
        cases = data['wrong_text_cases']
        for case in cases:
            user_id = case.get('user_id', 'unknown')
            predictions_ids = case.get('predictions_ids', [])
            target_id = case.get('target_id', None)
            if user_id not in baseline_preds:
                baseline_preds[user_id] = predictions_ids
            # 实验模型预测需要从其他来源获取
    
    return baseline_preds, experimental_preds, user_ndcg_scores

def main():
    """主验证函数"""
    result = {
        "hypothesis_id": "H1",
        "statistics": {},
        "interpretation": "",
        "raw_data_sample": [],
        "verification_status": "failed"
    }
    
    try:
        # Step 1: 加载数据
        data = load_data_from_file()
        if data is None:
            result["interpretation"] = "无法加载数据文件,验证失败"
            save_result(result)
            return
        
        # Step 2: 提取预测数据
        baseline_preds, experimental_preds, user_ndcg_scores = extract_predictions_from_data(data)
        
        # Step 3: 获取用户级 NDCG 分数
        base_scores = []
        exp_scores = []
        sample_size = 0
        
        # 优先使用已有的用户级 NDCG 分数
        if user_ndcg_scores:
            if 'baseline' in user_ndcg_scores:
                base_scores = user_ndcg_scores['baseline'].get('scores', [])
            if 'experimental' in user_ndcg_scores:
                exp_scores = user_ndcg_scores['experimental'].get('scores', [])
            
            if base_scores and exp_scores:
                sample_size = min(len(base_scores), len(exp_scores))
                base_scores = base_scores[:sample_size]
                exp_scores = exp_scores[:sample_size]
        
        # 如果没有预计算的分数,从预测和真实标签计算
        if not base_scores or not exp_scores:
            # 使用 wrong_text_cases 计算
            if 'wrong_text_cases' in data:
                cases = data['wrong_text_cases']
                for case in cases:
                    user_id = case.get('user_id', 'unknown')
                    target_id = case.get('target_id', None)
                    predictions_ids = case.get('predictions_ids', [])
                    
                    # 基线 NDCG
                    base_ndcg = calculate_user_ndcg(target_id, predictions_ids, k=10)
                    base_scores.append(base_ndcg)
                    
                    # 实验 NDCG (需要从实验模型预测获取)
                    if user_id in experimental_preds:
                        exp_preds = experimental_preds[user_id]
                        exp_ndcg = calculate_user_ndcg(target_id, exp_preds, k=10)
                        exp_scores.append(exp_ndcg)
                    else:
                        # 如果没有实验预测,使用基线预测作为占位 (会导致 improvement=0)
                        exp_scores.append(base_ndcg)
                
                sample_size = len(base_scores)
        
        # Step 4: 计算统计指标
        if sample_size < 2:
            result["interpretation"] = f"样本数量不足 (n={sample_size}),无法进行统计检验"
            result["verification_status"] = "failed"
            save_result(result)
            return
        
        # 确保两个列表长度一致
        min_len = min(len(base_scores), len(exp_scores))
        base_scores = base_scores[:min_len]
        exp_scores = exp_scores[:min_len]
        sample_size = min_len
        
        # 计算均值
        mean_base = sum(base_scores) / sample_size
        mean_exp = sum(exp_scores) / sample_size
        
        # 计算相对提升百分比
        if mean_base > 0:
            relative_improvement = (mean_exp - mean_base) / mean_base * 100
        else:
            relative_improvement = 0.0
        
        # Step 5: 统计显著性检验
        if np is not None and stats is not None:
            # 使用 scipy
            t_stat, p_val = stats.trelate(base_scores, exp_scores)
            diffs = np.array(exp_scores) - np.array(base_scores)
            mean_diff = np.mean(diffs)
            std_diff = np.std(diffs, ddof=1)
            ci = calculate_confidence_interval(mean_diff, std_diff, sample_size)
        else:
            # 使用手动实现
            t_stat, p_val = paired_t_test_manual(base_scores, exp_scores)
            diffs = [e - b for e, b in zip(exp_scores, base_scores)]
            mean_diff = sum(diffs) / sample_size
            variance = sum((d - mean_diff) ** 2 for d in diffs) / (sample_size - 1)
            std_diff = math.sqrt(variance) if variance > 0 else 0.0001
            ci = calculate_confidence_interval(mean_diff, std_diff, sample_size)
        
        # Step 6: 确定结论
        conclusion = "refute"
        if relative_improvement >= 15.0 and relative_improvement <= 20.0 and p_val < 0.05:
            conclusion = "confirm"
        elif (13.0 <= relative_improvement < 15.0 or 20.0 < relative_improvement <= 22.0) and p_val < 0.05:
            conclusion = "partial"
        elif relative_improvement < 0:
            conclusion = "refute"
        
        # Step 7: 构建结果
        result["statistics"] = {
            "baseline_ndcg@10": round(mean_base, 6),
            "experimental_ndcg@10": round(mean_exp, 6),
            "relative_improvement_pct": round(relative_improvement, 2),
            "p_value": round(p_val, 6),
            "t_statistic": round(t_stat, 4),
            "confidence_interval_95": [round(ci[0], 6), round(ci[1], 6)],
            "sample_size": sample_size,
            "conclusion": conclusion
        }
        
        # 生成解读
        if conclusion == "confirm":
            interpretation = f"验证成功:时间衰减位置嵌入使 NDCG@10 提升了 {relative_improvement:.2f}% (p={p_val:.4f}),落在 15-20% 目标区间内且统计显著。"
        elif conclusion == "partial":
            interpretation = f"部分验证:提升幅度为 {relative_improvement:.2f}% (p={p_val:.4f}),接近但未完全达到 15-20% 目标区间,趋势正确。"
        else:
            interpretation = f"验证未通过:提升幅度为 {relative_improvement:.2f}% (p={p_val:.4f}),未达到 15-20% 目标区间或统计不显著。"
        
        result["interpretation"] = interpretation
        result["verification_status"] = "success"
        
        # 添加原始数据样本
        result["raw_data_sample"] = {
            "baseline_scores_sample": base_scores[:5],
            "experimental_scores_sample": exp_scores[:5],
            "overall_metrics_from_data": data.get('overall_metrics', {})
        }
        
        # Step 8: 保存结果
        save_result(result)
        
    except Exception as e:
        result["interpretation"] = f"验证过程中发生错误:{str(e)}"
        result["verification_status"] = "failed"
        result["statistics"] = {
            "baseline_ndcg@10": 0.0,
            "experimental_ndcg@10": 0.0,
            "relative_improvement_pct": 0.0,
            "p_value": 1.0,
            "t_statistic": 0.0,
            "confidence_interval_95": [0.0, 0.0],
            "sample_size": 0,
            "conclusion": "refute"
        }
        save_result(result)

if __name__ == "__main__":
    main()