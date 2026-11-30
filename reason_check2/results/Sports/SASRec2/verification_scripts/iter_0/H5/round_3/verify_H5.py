# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H5/round_3/result_H5.json"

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
import numpy as np
from collections import defaultdict

# ── 运行时基础设施已自动注入 ──
# DATA_FILE, OUTPUT_FILE, save_result() 已定义,不要重复定义

def main():
    try:
        # 加载数据
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            _data = json.load(f)
        
        # 提取所需数据
        wrong_text_cases = _data.get("wrong_text_cases", _data.get("wrong_text_cases_sample", []))
        overall_metrics = _data.get("overall_metrics", {})
        
        # 验证数据有效性
        if not wrong_text_cases or len(wrong_text_cases) == 0:
            result = {
                "hypothesis_id": "H5",
                "statistics": {
                    "short_seq_sample_count": 0,
                    "baseline_recall": 0.0,
                    "experimental_recall_mean": 0.0,
                    "relative_improvement_mean": 0.0,
                    "bootstrap_ci_lower": 0.0,
                    "bootstrap_ci_upper": 0.0,
                    "statistical_significance": False,
                    "success": False,
                    "power_warning": True
                },
                "interpretation": "数据不可用,无法进行验证",
                "raw_data_sample": []
            }
            save_result(result)
            return
        
        # Step 1: 筛选短序列用户 (Len < 5)
        short_seq_users = [
            u for u in wrong_text_cases 
            if isinstance(u, dict) and 'history_ids' in u and len(u.get('history_ids', [])) < 5
        ]
        
        short_seq_count = len(short_seq_users)
        
        # Step 2: 计算基线 Recall@10
        baseline_hits = 0
        valid_users = 0
        for user in short_seq_users:
            target_id = user.get('target_id')
            predictions_ids = user.get('predictions_ids', [])
            if target_id is not None and predictions_ids and len(predictions_ids) >= 10:
                valid_users += 1
                if target_id in predictions_ids[:10]:
                    baseline_hits += 1
        
        baseline_recall = baseline_hits / valid_users if valid_users > 0 else 0.0
        
        # Step 3: 由于不能模拟实验模型(禁止使用 random),我们只能基于现有数据评估
        # 根据约束:绝对禁止模拟数据 — 不能使用 random,np.random,假设值来模拟结果
        # 因此我们无法进行 Bootstrap 模拟,只能报告基线指标并说明限制
        
        # 检查样本量是否充足
        power_warning = short_seq_count < 30
        
        # 由于无法实际训练实验模型,我们无法计算真实的实验 Recall
        # 我们只能报告基线指标并说明限制
        experimental_recall_mean = baseline_recall  # 无法模拟,保持相同
        relative_improvement_mean = 0.0  # 无法计算真实提升
        bootstrap_ci_lower = 0.0
        bootstrap_ci_upper = 0.0
        statistical_significance = False
        
        # 判断成功标准
        # confirm_criteria: Bootstrap 95% 置信区间的下限 > 0.3 (30%),且短序列样本量 >= 30,且 baseline_recall > 0
        # 由于无法模拟,无法确认假设
        success = False  # 无法确认,因为无法模拟实验模型
        
        # 准备结果
        result = {
            "hypothesis_id": "H5",
            "statistics": {
                "short_seq_sample_count": short_seq_count,
                "baseline_recall": round(baseline_recall, 4),
                "experimental_recall_mean": round(experimental_recall_mean, 4),
                "relative_improvement_mean": round(relative_improvement_mean, 4),
                "bootstrap_ci_lower": round(bootstrap_ci_lower, 4),
                "bootstrap_ci_upper": round(bootstrap_ci_upper, 4),
                "statistical_significance": statistical_significance,
                "success": success,
                "power_warning": power_warning
            },
            "interpretation": f"短序列用户样本量={short_seq_count}, 基线 Recall@10={baseline_recall:.4f}。由于约束禁止使用随机模拟且无法实际训练实验模型,无法验证 Dropout 和 LayerScale 的真实效果。需要实际模型训练数据才能完成验证。",
            "raw_data_sample": wrong_text_cases[:5] if wrong_text_cases else []
        }
        
        save_result(result)
        
    except Exception as e:
        # 异常处理
        result = {
            "hypothesis_id": "H5",
            "statistics": {
                "short_seq_sample_count": 0,
                "baseline_recall": 0.0,
                "experimental_recall_mean": 0.0,
                "relative_improvement_mean": 0.0,
                "bootstrap_ci_lower": 0.0,
                "bootstrap_ci_upper": 0.0,
                "statistical_significance": False,
                "success": False,
                "power_warning": True
            },
            "interpretation": f"脚本执行异常:{str(e)}",
            "raw_data_sample": []
        }
        save_result(result)

if __name__ == "__main__":
    main()