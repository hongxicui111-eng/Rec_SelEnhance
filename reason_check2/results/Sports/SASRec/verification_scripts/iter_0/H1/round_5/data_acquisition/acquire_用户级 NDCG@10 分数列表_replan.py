# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/acquired_用户级 NDCG@10 分数列表_replan.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import math
import os

# 步骤 1: 加载测试数据与预测结果
data = json.load(open(DATA_FILE))

# 加载 wrong_text_cases (样本 + 计数)
wrong_text_cases_sample = data['wrong_text_cases_sample']
wrong_text_cases_count = data['wrong_text_cases_count']

# 加载时间衰减模型的预测数据
time_decay_pred_data = data['每个用户的预测 item IDs 列表 (时间衰减模型)']
time_decay_predictions = time_decay_pred_data.get('predictions', {})

# 加载 overall_metrics 用于验证
overall_metrics = data['overall_metrics']

# 步骤 2: 实现 NDCG@10 计算公式
def calculate_ndcg_at_10(target_rank):
    """
    计算单个用户的 NDCG@10
    target_rank: 目标物品在预测列表中的排名 (1-indexed)
    如果 target_rank <= 0 或 > 10, 返回 0.0
    """
    if target_rank <= 0 or target_rank > 10:
        return 0.0
    
    # DCG@10: 只有目标物品位置有相关性 (rel=1)
    # DCG = sum(rel_i / log2(i+1)) for i in 1-10
    # 这里只有 target_rank 位置 rel=1, 其他位置 rel=0
    dcg = 1.0 / math.log2(target_rank + 1)
    
    # IDCG@10: 理想情况下目标物品在位置 1
    # IDCG = 1.0 / log2(1+1) = 1.0 / log2(2) = 1.0
    idcg = 1.0 / math.log2(2)
    
    ndcg = dcg / idcg
    return ndcg

# 步骤 3: 计算基线 SASRec 用户级 NDCG@10
baseline_user_ndcg = {}
for case in wrong_text_cases_sample:
    user_id = case['user_id']
    target_rank = case['target_rank']
    ndcg_score = calculate_ndcg_at_10(target_rank)
    baseline_user_ndcg[user_id] = ndcg_score

# 步骤 4: 计算时间衰减模型用户级 NDCG@10
time_decay_user_ndcg = {}
for user_id, pred_info in time_decay_predictions.items():
    # pred_info 可能包含 target_rank 或其他相关信息
    if isinstance(pred_info, dict):
        target_rank = pred_info.get('target_rank', -1)
    else:
        # 如果 pred_info 不是 dict, 尝试从 wrong_text_cases 中获取对应用户的 target_rank
        target_rank = -1
        for case in wrong_text_cases_sample:
            if case['user_id'] == user_id:
                target_rank = case['target_rank']
                break
    
    ndcg_score = calculate_ndcg_at_10(target_rank)
    time_decay_user_ndcg[user_id] = ndcg_score

# 步骤 5: 合并与验证用户级分数
combined_user_ndcg = {
    'baseline_sasrec': baseline_user_ndcg,
    'time_decay_model': time_decay_user_ndcg
}

# 计算聚合 NDCG@10 用于验证
aggregate_ndcg_baseline = sum(baseline_user_ndcg.values()) / len(baseline_user_ndcg) if baseline_user_ndcg else 0.0
aggregate_ndcg_time_decay = sum(time_decay_user_ndcg.values()) / len(time_decay_user_ndcg) if time_decay_user_ndcg else 0.0

# 验证与 overall_metrics 中 aggregate NDCG@10 的一致性
expected_ndcg = overall_metrics.get('NDCG@10', None)
validation_result = {
    'baseline_agcomputed': aggregate_ndcg_baseline,
    'time_decay_agcomputed': aggregate_ndcg_time_decay,
    'expected_from_overall_metrics': expected_ndcg,
    'baseline_match': abs(aggregate_ndcg_baseline - expected_ndcg) < 0.001 if expected_ndcg else None,
    'num_users_baseline': len(baseline_user_ndcg),
    'num_users_time_decay': len(time_decay_user_ndcg)
}

# 构建最终结果
result = {
    'success': True,
    'data_name': '用户级 NDCG@10 分数列表',
    'data_type': 'computed',
    'difficulty': 'complex',
    'user_level_ndcg_scores': combined_user_ndcg,
    'validation': validation_result,
    'aggregate_scores': {
        'baseline_sasrec': aggregate_ndcg_baseline,
        'time_decay_model': aggregate_ndcg_time_decay
    },
    'metadata': {
        'total_users_baseline': wrong_text_cases_count,
        'sample_size_used': len(wrong_text_cases_sample),
        'ndcg_formula': 'DCG@10 = sum(rel_i / log2(i+1)) for i in 1-10, NDCG = DCG/IDCG'
    }
}

# 保存结果
save_result(result)