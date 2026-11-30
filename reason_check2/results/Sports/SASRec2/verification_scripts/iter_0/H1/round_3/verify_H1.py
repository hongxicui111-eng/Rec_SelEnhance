# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_3/result_H1.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


# -*- coding: utf-8 -*-
"""
数据验证脚本:检验用户历史交互序列长度对 Recall@10 的影响
假设 H1: 序列长度<5 的用户 Recall@10 显著低于序列长度>=5 的用户
"""

import json
import os
import sys
import numpy as np
from scipy import stats
from collections import defaultdict

# ── 运行时基础设施已自动注入 ──
# DATA_FILE, OUTPUT_FILE, save_result() 可直接使用

def main():
    result = {
        "hypothesis_id": "H1",
        "statistics": {},
        "interpretation": "",
        "raw_data_sample": [],
        "success": True
    }
    
    try:
        # Step 1: 加载数据
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取 wrong_text_cases (可能被截断为 sample)
        wrong_text_cases = data.get("wrong_text_cases", data.get("wrong_text_cases_sample", []))
        
        if not wrong_text_cases or len(wrong_text_cases) == 0:
            result["success"] = False
            result["interpretation"] = "无法加载测试数据,wrong_text_cases 为空"
            save_result(result)
            return
        
        # Step 2: 解析每个样本,计算 Recall@10 和序列长度
        short_recalls = []  # 序列长度 < 5
        long_recalls = []   # 序列长度 >= 5
        short_count = 0
        long_count = 0
        
        raw_samples = []
        
        for sample in wrong_text_cases:
            user_id = sample.get("user_id", 0)
            history_ids = sample.get("history_ids", [])
            target_id = sample.get("target_id", 0)
            predictions_ids = sample.get("predictions_ids", [])
            
            # 计算序列长度
            seq_len = len(history_ids)
            
            # 计算 Recall@10: target 是否在前 10 个预测中
            top_10_predictions = predictions_ids[:10] if predictions_ids else []
            recall_10 = 1 if target_id in top_10_predictions else 0
            
            # 分组
            if seq_len < 5:
                short_recalls.append(recall_10)
                short_count += 1
            else:
                long_recalls.append(recall_10)
                long_count += 1
            
            # 保存少量原始样本用于输出
            if len(raw_samples) < 5:
                raw_samples.append({
                    "user_id": user_id,
                    "seq_len": seq_len,
                    "target_id": target_id,
                    "recall_10": recall_10,
                    "group": "short" if seq_len < 5 else "long"
                })
        
        # Step 3: 检查是否有足够的数据
        if short_count == 0 or long_count == 0:
            result["success"] = False
            result["interpretation"] = f"数据分组不平衡:short={short_count}, long={long_count}, 无法进行统计检验"
            result["statistics"] = {
                "short_seq_count": short_count,
                "long_seq_count": long_count
            }
            save_result(result)
            return
        
        # Step 4: 计算统计量
        short_recalls = np.array(short_recalls)
        long_recalls = np.array(long_recalls)
        
        short_mean = float(np.mean(short_recalls))
        long_mean = float(np.mean(long_recalls))
        short_std = float(np.std(short_recalls, ddof=1)) if short_count > 1 else 0.0
        long_std = float(np.std(long_recalls, ddof=1)) if long_count > 1 else 0.0
        
        # Step 5: 计算相对差距百分比
        if long_mean > 0:
            relative_gap_percent = (long_mean - short_mean) / long_mean * 100
        else:
            relative_gap_percent = 0.0
        
        # Step 6: 独立样本 t 检验
        t_statistic, p_value = stats.ttest_ind(short_recalls, long_recalls, equal_var=False)
        t_statistic = float(t_statistic)
        p_value = float(p_value)
        
        # Step 7: 判断假设是否确认
        # confirm_criteria: p_value < 0.05 且 short_mean < long_mean 且 relative_gap_percent > 20%
        # refute_criteria: p_value >= 0.05 或 short_mean >= long_mean 或 relative_gap_percent <= 0%
        # partial_criteria: 其他情况
        
        hypothesis_confirmed = 0  # 0=反驳,1=确认,2=部分确认
        
        if p_value < 0.05 and short_mean < long_mean and relative_gap_percent > 20:
            hypothesis_confirmed = 1
        elif p_value >= 0.05 or short_mean >= long_mean or relative_gap_percent <= 0:
            hypothesis_confirmed = 0
        else:
            hypothesis_confirmed = 2
        
        # Step 8: 构建结果
        result["statistics"] = {
            "short_seq_count": int(short_count),
            "long_seq_count": int(long_count),
            "short_seq_recall_mean": round(short_mean, 6),
            "long_seq_recall_mean": round(long_mean, 6),
            "short_seq_recall_std": round(short_std, 6),
            "long_seq_recall_std": round(long_std, 6),
            "relative_gap_percent": round(relative_gap_percent, 2),
            "t_statistic": round(t_statistic, 6),
            "p_value": round(p_value, 6),
            "hypothesis_confirmed": hypothesis_confirmed
        }
        
        # Step 9: 生成解读
        if hypothesis_confirmed == 1:
            interpretation = f"假设确认:短序列组 (n={short_count}) Recall@10 均值 ({short_mean:.4f}) 显著低于长序列组 (n={long_count}, {long_mean:.4f}), p={p_value:.6f}, 相对差距 {relative_gap_percent:.2f}%"
        elif hypothesis_confirmed == 0:
            interpretation = f"假设反驳:统计检验不显著 (p={p_value:.6f}) 或短序列表现不低于长序列 (差距 {relative_gap_percent:.2f}%)"
        else:
            interpretation = f"部分确认:p={p_value:.6f}, 相对差距 {relative_gap_percent:.2f}%, 但未达到 20% 阈值或 p 值在边界范围"
        
        result["interpretation"] = interpretation
        result["raw_data_sample"] = raw_samples
        
        # Step 10: 保存结果
        save_result(result)
        
    except Exception as e:
        result["success"] = False
        result["interpretation"] = f"执行错误:{str(e)}"
        result["statistics"] = {}
        save_result(result)

if __name__ == "__main__":
    main()