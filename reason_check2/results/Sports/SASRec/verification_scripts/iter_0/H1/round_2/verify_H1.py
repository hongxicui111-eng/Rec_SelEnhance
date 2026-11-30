# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_2/result_H1.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


# -*- coding: utf-8 -*-
"""
验证脚本:检验时间衰减位置嵌入对 NDCG@10 指标的提升效果
假设 H1: 实施时间衰减位置嵌入后,模型在测试集上的 NDCG@10 指标相比基线 SASRec 提升 15-20%
"""

import json
import os
import sys
import numpy as np
from scipy import stats

# ── 运行时基础设施 (自动注入,不要重复定义!) ──
# DATA_FILE, OUTPUT_FILE, save_result() 已自动可用

def main():
    result = {
        "hypothesis_id": "H1",
        "statistics": {},
        "interpretation": "",
        "raw_data_sample": [],
        "success": True,
        "error_log": None
    }
    
    error_log = []
    
    try:
        # Step 1: 加载数据
        _data = json.load(open(DATA_FILE, 'r', encoding='utf-8'))
        
        # Step 2: 尝试从 overall_metrics (baseline/modified 区分) 提取指标
        baseline_ndcg = None
        modified_ndcg = None
        data_source_used = "unknown"
        
        # 优先使用 overall_metrics (baseline/modified 区分)
        if "overall_metrics (baseline/modified 区分)" in _data:
            metrics_diff = _data["overall_metrics (baseline/modified 区分)"]
            if metrics_diff.get("success") == True:
                baseline_metrics = metrics_diff.get("overall_metrics_baseline", {})
                modified_metrics = metrics_diff.get("overall_metrics_modified", {})
                
                # 尝试提取 NDCG@10
                if "NDCG@10" in baseline_metrics:
                    baseline_ndcg = baseline_metrics["NDCG@10"]
                if "NDCG@10" in modified_metrics:
                    modified_ndcg = modified_metrics["NDCG@10"]
                
                if baseline_ndcg is not None and modified_ndcg is not None:
                    data_source_used = "overall_metrics_baseline/modified"
                    error_log.append(f"成功从 overall_metrics (baseline/modified 区分) 提取指标")
        
        # 备用:从 overall_metrics 提取 (如果只有单一模型指标)
        if baseline_ndcg is None and "overall_metrics" in _data:
            overall = _data["overall_metrics"]
            if "NDCG@10" in overall:
                # 这可能是基线或修改后的,需要判断
                if baseline_ndcg is None:
                    baseline_ndcg = overall["NDCG@10"]
                    data_source_used = "overall_metrics"
                    error_log.append(f"从 overall_metrics 提取基线 NDCG@10: {baseline_ndcg}")
        
        # 备用:从个案级别配对排名数据计算
        if baseline_ndcg is None or modified_ndcg is None:
            if "个案级别配对排名数据 (user_id, target_id, baseline_rank, modified_rank, rank_improvement)" in _data:
                paired_data = _data["个案级别配对排名数据 (user_id, target_id, baseline_rank, modified_rank, rank_improvement)"]
                if paired_data.get("success") == True and "paired_rankings" in paired_data:
                    rankings = paired_data["paired_rankings"]
                    if len(rankings) > 0:
                        # 从配对排名计算 NDCG 近似值
                        # NDCG 计算需要 rank 位置,这里使用平均排名改善来估算
                        baseline_ranks = [item.get("baseline_rank", 0) for item in rankings if item.get("baseline_rank")]
                        modified_ranks = [item.get("modified_rank", 0) for item in rankings if item.get("modified_rank")]
                        
                        if baseline_ranks and modified_ranks:
                            # 使用排名计算 NDCG 近似 (NDCG = 1/log2(rank+1))
                            baseline_ndcg_approx = np.mean([1.0 / np.log2(r + 2) for r in baseline_ranks if r > 0])
                            modified_ndcg_approx = np.mean([1.0 / np.log2(r + 2) for r in modified_ranks if r > 0])
                            
                            if baseline_ndcg is None:
                                baseline_ndcg = baseline_ndcg_approx
                            if modified_ndcg is None:
                                modified_ndcg = modified_ndcg_approx
                            
                            data_source_used = "paired_rankings_computed"
                            error_log.append(f"从配对排名数据计算 NDCG 近似值")
        
        # Step 3: 验证指标有效性
        if baseline_ndcg is None or modified_ndcg is None:
            result["success"] = False
            error_log.append("无法提取基线或修改后模型的 NDCG@10 指标")
            result["error_log"] = " | ".join(error_log)
            result["interpretation"] = "数据不足,无法完成验证"
            save_result(result)
            return
        
        if baseline_ndcg <= 0:
            result["success"] = False
            error_log.append(f"基线 NDCG@10 值无效: {baseline_ndcg}")
            result["error_log"] = " | ".join(error_log)
            save_result(result)
            return
        
        # Step 4: 计算提升百分比
        improvement_pct = (modified_ndcg - baseline_ndcg) / baseline_ndcg * 100
        
        # Step 5: 统计显著性检验 (如果有配对数据)
        p_value = None
        t_statistic = None
        
        if "个案级别配对排名数据 (user_id, target_id, baseline_rank, modified_rank, rank_improvement)" in _data:
            paired_data = _data["个案级别配对排名数据 (user_id, target_id, baseline_rank, modified_rank, rank_improvement)"]
            if paired_data.get("success") == True and "paired_rankings" in paired_data:
                rankings = paired_data["paired_rankings"]
                if len(rankings) >= 2:
                    baseline_ranks = [item.get("baseline_rank", 0) for item in rankings if item.get("baseline_rank") and item.get("baseline_rank") > 0]
                    modified_ranks = [item.get("modified_rank", 0) for item in rankings if item.get("modified_rank") and item.get("modified_rank") > 0]
                    
                    if len(baseline_ranks) == len(modified_ranks) and len(baseline_ranks) >= 2:
                        # 配对 t 检验
                        t_statistic, p_value = stats.ttest_rel(baseline_ranks, modified_ranks)
                        p_value = float(p_value)
                        t_statistic = float(t_statistic)
                        error_log.append(f"配对 t 检验完成: t={t_statistic:.4f}, p={p_value:.4f}")
        
        # Step 6: 判定结果
        verdict = "refuted"
        confirm_criteria = 15.0 <= improvement_pct <= 20.0
        partial_criteria = (10.0 <= improvement_pct < 15.0) or (20.0 < improvement_pct <= 25.0)
        
        if confirm_criteria:
            if p_value is None or p_value < 0.05:
                verdict = "confirmed"
            else:
                verdict = "partial"  # 提升幅度符合但统计不显著
        elif partial_criteria:
            verdict = "partial"
        else:
            verdict = "refuted"
        
        # Step 7: 准备输出
        result["statistics"] = {
            "baseline_ndcg": float(baseline_ndcg),
            "modified_ndcg": float(modified_ndcg),
            "improvement_pct": float(improvement_pct),
            "p_value": p_value,
            "t_statistic": t_statistic,
            "verdict": verdict,
            "data_source_used": data_source_used,
            "confirm_criteria_met": confirm_criteria,
            "statistical_significance": p_value is not None and p_value < 0.05
        }
        
        # 生成解读
        if verdict == "confirmed":
            interpretation = f"验证确认:时间衰减位置嵌入使 NDCG@10 提升了 {improvement_pct:.2f}%,落在目标区间 [15%, 20%] 内"
            if p_value is not None:
                interpretation += f",且统计显著 (p={p_value:.4f} < 0.05)"
        elif verdict == "partial":
            interpretation = f"部分确认:NDCG@10 提升了 {improvement_pct:.2f}%,接近但未完全落在目标区间 [15%, 20%]"
            if p_value is not None:
                interpretation += f",统计显著性 p={p_value:.4f}"
        else:
            interpretation = f"反驳:NDCG@10 提升了 {improvement_pct:.2f}%,未落在目标区间 [15%, 20%] 内"
            if improvement_pct < 0:
                interpretation += ",且性能相比基线有所下降"
        
        result["interpretation"] = interpretation
        
        # 原始数据样本
        raw_sample = []
        if "overall_metrics (baseline/modified 区分)" in _data:
            metrics_diff = _data["overall_metrics (baseline/modified 区分)"]
            raw_sample.append({
                "data_type": "overall_metrics_comparison",
                "baseline_ndcg": metrics_diff.get("overall_metrics_baseline", {}).get("NDCG@10"),
                "modified_ndcg": metrics_diff.get("overall_metrics_modified", {}).get("NDCG@10"),
                "improvement_percentage": metrics_diff.get("improvement_percentage")
            })
        
        if "个案级别配对排名数据 (user_id, target_id, baseline_rank, modified_rank, rank_improvement)" in _data:
            paired_data = _data["个案级别配对排名数据 (user_id, target_id, baseline_rank, modified_rank, rank_improvement)"]
            if "paired_rankings" in paired_data and len(paired_data["paired_rankings"]) > 0:
                raw_sample.append({
                    "data_type": "paired_rankings_sample",
                    "sample_size": len(paired_data["paired_rankings"]),
                    "first_3_cases": paired_data["paired_rankings"][:3]
                })
        
        result["raw_data_sample"] = raw_sample[:2]  # 限制样本大小
        
        if error_log:
            result["error_log"] = " | ".join(error_log)
        
        # 保存结果
        save_result(result)
        
    except FileNotFoundError as e:
        result["success"] = False
        result["error_log"] = f"文件未找到: {str(e)}"
        result["interpretation"] = "数据文件无法访问,验证失败"
        save_result(result)
        
    except json.JSONDecodeError as e:
        result["success"] = False
        result["error_log"] = f"JSON 解析错误: {str(e)}"
        result["interpretation"] = "数据文件格式错误,验证失败"
        save_result(result)
        
    except Exception as e:
        result["success"] = False
        result["error_log"] = f"未知错误: {str(e)}"
        result["interpretation"] = "验证过程中发生异常"
        save_result(result)

if __name__ == "__main__":
    main()