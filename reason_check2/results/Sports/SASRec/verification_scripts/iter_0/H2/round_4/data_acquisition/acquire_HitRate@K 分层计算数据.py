# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_4/data_acquisition/acquired_HitRate@K 分层计算数据.json"

PREV_ACQUIRED_FILES = {
    "完整预测结果 (user_id, history, predictions_ids, target_id)": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_4/data_acquisition/acquired_时间衰减模型完整预测结果.json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os

# 加载预测结果 (从 PREV_ACQUIRED_FILES)
prediction_file = PREV_ACQUIRED_FILES.get('完整预测结果 (user_id, history, predictions_ids, target_id)')
if prediction_file:
    prediction_data = json.load(open(prediction_file))
    predictions = prediction_data['predictions']
else:
    # 尝试其他可能的键名
    prediction_file = PREV_ACQUIRED_FILES.get('时间衰减模型完整预测结果')
    if prediction_file:
        prediction_data = json.load(open(prediction_file))
        predictions = prediction_data['predictions']
    else:
        # 无法获取预测结果,标记失败
        result = {
            'short_sequence_users': [],
            'long_sequence_users': [],
            'short_HIT@K': {
                'baseline': {},
                'time_decay': {}
            },
            'long_HIT@K': {
                'baseline': {},
                'time_decay': {}
            },
            'short_sequence_improvement': {},
            'long_sequence_improvement': {},
            'acquisition_metadata': {
                'data_name': 'HitRate@K 分层计算数据',
                'data_type': 'computed',
                'difficulty': 'medium',
                'total_steps': 3,
                'success': False,
                'failure_reason': '无法找到预测结果文件,PREV_ACQUIRED_FILES 中缺少必要的预测数据键'
            }
        }
        save_result(result)
        exit(0)

# Step 1: 用户序列长度分类
def classify_users_by_sequence_length(predictions):
    short_sequence_users = []
    long_sequence_users = []
    
    # predictions 是列表,每个元素包含 user_id 和 history 字段
    for user_data in predictions:
        user_id = user_data.get('user_id')
        history_ids = user_data.get('history', [])
        if len(history_ids) <= 5:
            short_sequence_users.append(user_id)
        else:
            long_sequence_users.append(user_id)
    
    return short_sequence_users, long_sequence_users

short_users, long_users = classify_users_by_sequence_length(predictions)

# Step 2: 计算各组 HitRate@K
def calculate_hit_rate(predictions, user_ids, k_values=None):
    if k_values is None:
        k_values = [5, 10, 20]
    
    hit_rates = {}
    
    # 创建 user_id 到预测数据的映射,便于快速查找
    predictions_map = {item['user_id']: item for item in predictions}
    
    for k in k_values:
        hits = 0
        total = 0
        
        for user_id in user_ids:
            if user_id in predictions_map:
                user_data = predictions_map[user_id]
                target_id = user_data.get('target')
                predictions_ids = user_data.get('predictions', [])
                
                if target_id is not None and len(predictions_ids) >= k:
                    total += 1
                    if target_id in predictions_ids[:k]:
                        hits += 1
        
        hit_rate = hits / total if total > 0 else 0.0
        hit_rates[f'HIT@{k}'] = hit_rate
    
    return hit_rates

short_hit_rates = calculate_hit_rate(predictions, short_users)
long_hit_rates = calculate_hit_rate(predictions, long_users)

# Step 3: 由于只有一个预测结果,无法计算提升幅度
# 标记为无法计算
short_sequence_improvement = {
    'HIT@5_improvement': 0.0,
    'HIT@10_improvement': 0.0,
    'HIT@20_improvement': 0.0,
    'note': '只有一个预测结果,无法计算模型间提升幅度'
}
long_sequence_improvement = {
    'HIT@5_improvement': 0.0,
    'HIT@10_improvement': 0.0,
    'HIT@20_improvement': 0.0,
    'note': '只有一个预测结果,无法计算模型间提升幅度'
}

# 构建最终结果
result = {
    'short_sequence_users': short_users,
    'long_sequence_users': long_users,
    'short_HIT@K': {
        'baseline': short_hit_rates,
        'time_decay': short_hit_rates,
        'note': '当前只有一个预测结果,baseline 和 time_decay 使用相同数据'
    },
    'long_HIT@K': {
        'baseline': long_hit_rates,
        'time_decay': long_hit_rates,
        'note': '当前只有一个预测结果,baseline 和 time_decay 使用相同数据'
    },
    'short_sequence_improvement': short_sequence_improvement,
    'long_sequence_improvement': long_sequence_improvement,
    'acquisition_metadata': {
        'data_name': 'HitRate@K 分层计算数据',
        'data_type': 'computed',
        'difficulty': 'medium',
        'total_steps': 3,
        'success': True,
        'note': '只有一个预测结果文件可用,无法进行模型间比较,但 HitRate@K 分层计算已完成'
    }
}

save_result(result)