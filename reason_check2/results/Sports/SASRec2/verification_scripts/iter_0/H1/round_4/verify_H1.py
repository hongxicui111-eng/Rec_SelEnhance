# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_4/result_H1.json"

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
from collections import defaultdict

# numpy and scipy for statistical calculations
import numpy as np
from scipy import stats

# ── 运行时基础设施 (自动注入,不要重复定义!) ──
# DATA_FILE, OUTPUT_FILE, save_result() are already defined

def load_data():
    """加载数据文件"""
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        return None

def main():
    result = {
        "hypothesis_id": "H1",
        "statistics": {},
        "interpretation": "",
        "raw_data_sample": []
    }
    
    try:
        # 1. 加载数据
        data = load_data()
        if data is None:
            result["interpretation"] = "数据加载失败"
            result["statistics"] = {"success": False}
            save_result(result)
            return
        
        # 2. 提取 wrong_text_cases (优先使用 sample)
        wrong_text_cases = data.get("wrong_text_cases_sample", data.get("wrong_text_cases", []))
        
        if not wrong_text_cases or len(wrong_text_cases) == 0:
            result["interpretation"] = "未找到有效的 wrong_text_cases 数据"
            result["statistics"] = {"success": False}
            save_result(result)
            return
        
        # 3. 数据质量检查 - 验证 target_rank 有效性
        valid_target_ranks = [case for case in wrong_text_cases if case.get("target_rank", -1) != -1]
        target_rank_valid_ratio = len(valid_target_ranks) / len(wrong_text_cases) if wrong_text_cases else 0.0
        
        # 4. 序列长度分组和 Recall@10 计算
        short_seq_recalls = []  # history_ids length < 5
        long_seq_recalls = []   # history_ids length >= 5
        
        for case in wrong_text_cases:
            history_ids = case.get("history_ids", [])
            target_rank = case.get("target_rank", -1)
            
            seq_length = len(history_ids)
            # Recall@10: target_rank in [0, 9] means hit (top-10)
            recall_hit = 1 if (0 <= target_rank < 10) else 0
            
            if seq_length < 5:
                short_seq_recalls.append(recall_hit)
            else:
                long_seq_recalls.append(recall_hit)
        
        # 5. 检查样本量
        short_seq_samples = len(short_seq_recalls)
        long_seq_samples = len(long_seq_recalls)
        
        # 6. 计算统计量
        fallback_used = False
        
        if short_seq_samples >= 10 and long_seq_samples >= 10:
            short_seq_recall_mean = float(np.mean(short_seq_recalls))
            long_seq_recall_mean = float(np.mean(long_seq_recalls))
            short_seq_recall_std = float(np.std(short_seq_recalls, ddof=1)) if short_seq_samples > 1 else 0.0
            long_seq_recall_std = float(np.std(long_seq_recalls, ddof=1)) if long_seq_samples > 1 else 0.0
            
            # 7. 统计检验 (独立样本 t-test)
            t_statistic, p_value = stats.ttest_ind(short_seq_recalls, long_seq_recalls)
            t_statistic = float(t_statistic)
            p_value = float(p_value)
            
            # 8. 相对差距计算
            if long_seq_recall_mean > 0:
                relative_gap_percent = (long_seq_recall_mean - short_seq_recall_mean) / long_seq_recall_mean * 100
            else:
                relative_gap_percent = 0.0
            
            # 9. 假设验证确认标准
            hypothesis_confirmed = 0
            if (p_value < 0.05 and 
                short_seq_recall_mean < long_seq_recall_mean and 
                relative_gap_percent > 20.0 and
                short_seq_samples >= 10 and 
                long_seq_samples >= 10 and
                not (short_seq_recall_mean == 0 and long_seq_recall_mean == 0)):
                hypothesis_confirmed = 1
            
            result["statistics"] = {
                "short_seq_samples": int(short_seq_samples),
                "long_seq_samples": int(long_seq_samples),
                "short_seq_recall_mean": short_seq_recall_mean,
                "long_seq_recall_mean": long_seq_recall_mean,
                "short_seq_recall_std": short_seq_recall_std,
                "long_seq_recall_std": long_seq_recall_std,
                "relative_gap_percent": float(relative_gap_percent),
                "t_statistic": t_statistic,
                "p_value": p_value,
                "hypothesis_confirmed": int(hypothesis_confirmed),
                "data_quality_check": {
                    "target_rank_valid_ratio": float(target_rank_valid_ratio),
                    "short_seq_distribution": int(short_seq_samples),
                    "long_seq_distribution": int(long_seq_samples),
                    "valid_target_rank_count": len(valid_target_ranks),
                    "total_samples": len(wrong_text_cases)
                },
                "fallback_used": fallback_used,
                "success": True
            }
            
            # 10. 生成解读
            if hypothesis_confirmed == 1:
                result["interpretation"] = f"假设验证成功:序列长度<5 的用户 Recall@10 ({short_seq_recall_mean:.4f}) 显著低于序列长度>=5 的用户 ({long_seq_recall_mean:.4f}), 相对差距 {relative_gap_percent:.2f}%, p-value={p_value:.6f}"
            else:
                result["interpretation"] = f"假设未验证:p-value={p_value:.6f}, 相对差距 {relative_gap_percent:.2f}%, short_recall={short_seq_recall_mean:.4f}, long_recall={long_seq_recall_mean:.4f}, 不满足确认标准 (需 p<0.05, gap>20%, short<long)"
        
        else:
            # 样本量不足
            result["statistics"] = {
                "short_seq_samples": int(short_seq_samples),
                "long_seq_samples": int(long_seq_samples),
                "short_seq_recall_mean": 0.0,
                "long_seq_recall_mean": 0.0,
                "short_seq_recall_std": 0.0,
                "long_seq_recall_std": 0.0,
                "relative_gap_percent": 0.0,
                "t_statistic": 0.0,
                "p_value": 1.0,
                "hypothesis_confirmed": 0,
                "data_quality_check": {
                    "target_rank_valid_ratio": float(target_rank_valid_ratio),
                    "short_seq_distribution": int(short_seq_samples),
                    "long_seq_distribution": int(long_seq_samples),
                    "valid_target_rank_count": len(valid_target_ranks),
                    "total_samples": len(wrong_text_cases)
                },
                "fallback_used": fallback_used,
                "success": False
            }
            result["interpretation"] = f"样本量不足无法进行统计检验:short={short_seq_samples}, long={long_seq_samples}, 需要每组>=10 样本"
        
        # 11. 原始数据样本 (取前 5 个)
        result["raw_data_sample"] = wrong_text_cases[:5] if wrong_text_cases else []
        
        # 12. 保存结果
        save_result(result)
        
    except Exception as e:
        result["interpretation"] = f"执行错误:{str(e)}"
        result["statistics"] = {"success": False, "error": str(e)}
        save_result(result)

if __name__ == "__main__":
    main()