# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_2/data_acquisition/acquired_overall_metrics (baseline_modified 区分)_replan.json"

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

# 步骤 1: 加载预测文件
# 从 DATA_FILE 加载 baseline 和 modified 预测数据
data = json.load(open(DATA_FILE))

# baseline_predictions.json (超过 100 项,使用 sample + count)
baseline_predictions_sample = data['baseline_predictions.json_sample']
baseline_predictions_count = data['baseline_predictions.json_count']

# modified_predictions.json (直接访问 predictions 列表)
modified_predictions_data = data['modified_predictions.json']
modified_predictions = modified_predictions_data['predictions']

# 步骤 2: 实现 NDCG@10 计算函数
def calculate_ndcg_at_10(predictions_list):
    """
    计算 NDCG@10 指标
    需要 target_id 和 predictions_ids 列表
    """
    ndcg_scores = []
    
    for case in predictions_list:
        target_id = case['target_id']
        predictions_ids = case['predictions_ids']
        
        # 查找 target_id 在 predictions_ids 中的位置
        try:
            rank = predictions_ids.index(target_id)
        except ValueError:
            # target_id 不在 predictions 中
            rank = -1
        
        if rank >= 0 and rank < 10:
            # 计算 DCG@10
            # DCG = sum(rel_i / log2(i+2)) for i in 0 to k-1
            # 这里 rel_i = 1 如果位置 i 是 target,否则 0
            # 所以 DCG = 1 / log2(rank+2)
            dcg = 1.0 / math.log2(rank + 2)
            
            # IDCG (理想 DCG) = target 在位置 0 时的 DCG
            idcg = 1.0 / math.log2(0 + 2)  # = 1.0 / 1.0 = 1.0
            
            ndcg = dcg / idcg
            ndcg_scores.append(ndcg)
        else:
            # target 不在 top 10 中,NDCG = 0
            ndcg_scores.append(0.0)
    
    # 返回平均 NDCG@10
    if len(ndcg_scores) > 0:
        return sum(ndcg_scores) / len(ndcg_scores)
    else:
        return 0.0

# 步骤 3: 计算并对比指标
# 计算 baseline 的 NDCG@10
ndcg_baseline = calculate_ndcg_at_10(baseline_predictions_sample)

# 计算 modified 的 NDCG@10
ndcg_modified = calculate_ndcg_at_10(modified_predictions)

# 计算提升百分比
if ndcg_baseline > 0:
    improvement_percentage = (ndcg_modified - ndcg_baseline) / ndcg_baseline * 100
else:
    improvement_percentage = 0.0

# 构建结果字典
result = {
    "success": True,
    "data_name": "overall_metrics (baseline/modified 区分)",
    "data_type": "computed",
    "overall_metrics_baseline": {
        "NDCG@10": ndcg_baseline,
        "sample_size": baseline_predictions_count
    },
    "overall_metrics_modified": {
        "NDCG@10": ndcg_modified,
        "sample_size": len(modified_predictions)
    },
    "improvement_percentage": improvement_percentage,
    "note": "baseline 使用样本数据计算 (前 50 项),modified 使用完整数据"
}

# 保存结果
save_result(result)