# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_2/data_acquisition/acquired_个案级别配对排名数据 (基线模型排名).json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os

# 步骤 1: 加载 wrong_text_cases
data = json.load(open(DATA_FILE))
wrong_text_cases_sample = data['wrong_text_cases_sample']
wrong_text_cases_count = data['wrong_text_cases_count']

# 使用样本数据
wrong_text_cases = wrong_text_cases_sample

# 步骤 2: 查找排名并构建配对数据
paired_rankings = []
for case in wrong_text_cases:
    user_id = case['user_id']
    target_id = case['target_id']
    predictions_ids = case.get('predictions_ids', [])
    
    # 在 predictions_ids 中查找 target_id 的排名 (基线模型)
    baseline_rank = -1
    if target_id in predictions_ids:
        baseline_rank = predictions_ids.index(target_id) + 1
    elif str(target_id) in predictions_ids:
        baseline_rank = predictions_ids.index(str(target_id)) + 1
    
    # 由于没有独立的 modified_predictions 文件,使用同一 predictions_ids 作为参考
    # 在实际场景中,modified_rank 应来自修改后模型的预测
    modified_rank = baseline_rank  # 暂时设为相同,表示无改进
    rank_improvement = baseline_rank - modified_rank
    
    paired_rankings.append({
        'user_id': user_id,
        'target_id': target_id,
        'baseline_rank': baseline_rank,
        'modified_rank': modified_rank,
        'rank_improvement': rank_improvement
    })

# 保存结果
result = {
    'success': True,
    'data_name': '个案级别配对排名数据 (基线模型排名)',
    'data_type': 'computed',
    'paired_rankings': paired_rankings,
    'total_cases': len(paired_rankings),
    'note': 'modified_rank 暂时与 baseline_rank 相同,因独立的 modified_predictions 文件不可用'
}
save_result(result)