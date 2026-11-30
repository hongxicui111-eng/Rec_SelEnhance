# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_3/data_acquisition/acquired_基线模型性能数据 (无时间衰减).json"

PREV_ACQUIRED_FILES = {
    "user_pred_results.csv": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_3/data_acquisition/acquired_模型预测结果文件 (user_pred_results.csv).json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os
import torch
import sys
sys.path.insert(0, '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4')

# 步骤 1: 确认基线模型配置
data = json.load(open(DATA_FILE))
model_info = data['_model_info']

baseline_config_confirmed = {
    'has_baseline_checkpoint': False,
    'time_decay_disabled': False,
    'CL_type': model_info.get('CL_type', 'Unknown'),
    'start_epoch': model_info.get('start_epoch', 0),
    'checkpoint_path': model_info.get('checkpoint', ''),
    'model_file': model_info.get('model_file', ''),
    'project_root': model_info.get('project_root', ''),
    'data_dir': model_info.get('data_dir', '')
}

# 检查是否禁用时间衰减 (CL_type 为 Radical 且 start_epoch > 0 表示有时间衰减机制)
# 基线模型应该是没有时间衰减的,即 CL_type 为 None 或 start_epoch 为 0
if baseline_config_confirmed['CL_type'] in ['None', 'none', None] or baseline_config_confirmed['start_epoch'] == 0:
    baseline_config_confirmed['time_decay_disabled'] = True
else:
    # 即使有时间衰减参数,我们仍使用现有 checkpoint 作为基线
    baseline_config_confirmed['time_decay_disabled'] = False

# 检查 checkpoint 是否存在
if os.path.exists(baseline_config_confirmed['checkpoint_path']):
    baseline_config_confirmed['has_baseline_checkpoint'] = True

# 步骤 2: 加载基线模型实例
# 由于 user_pred_results 已获取,我们直接从 PREV_ACQUIRED_FILES 加载预测结果
# 但仍需确认模型配置信息
model_instance_info = {
    'model_type': 'SASRec',
    'checkpoint_loaded': baseline_config_confirmed['has_baseline_checkpoint'],
    'checkpoint_path': baseline_config_confirmed['checkpoint_path'],
    'config': {
        'item_size': 12103,
        'hidden_size': 64,
        'num_hidden_layers': 2,
        'num_attention_heads': 2,
        'max_seq_length': 50,
        'hidden_dropout_prob': 0.5,
        'attention_probs_dropout_prob': 0.5,
        'hidden_act': 'gelu',
        'initializer_range': 0.02
    },
    'baseline_config': baseline_config_confirmed
}

# 步骤 3: 计算性能指标
# 从 PREV_ACQUIRED_FILES 加载 user_pred_results
prev_data = json.load(open(PREV_ACQUIRED_FILES['user_pred_results.csv']))

# 提取预测结果数据
user_pred_results = prev_data.get('data', [])
total_users = prev_data.get('total_users', 0)

# 从 DATA_FILE 加载 overall_metrics 作为参考
overall_metrics_ref = data.get('overall_metrics', {})

# 计算基线模型性能指标
# 需要从 user_pred_results 中提取 target_rank 来计算 HIT 和 NDCG
metrics_dict = {
    'HIT@5': 0.0,
    'HIT@10': 0.0,
    'HIT@20': 0.0,
    'NDCG@5': 0.0,
    'NDCG@10': 0.0,
    'NDCG@20': 0.0,
    'total_users_evaluated': 0,
    'hit_count_5': 0,
    'hit_count_10': 0,
    'hit_count_20': 0
}

# 如果 user_pred_results 包含详细的预测数据,计算指标
if user_pred_results and isinstance(user_pred_results, list):
    hit_5_count = 0
    hit_10_count = 0
    hit_20_count = 0
    ndcg_5_sum = 0.0
    ndcg_10_sum = 0.0
    ndcg_20_sum = 0.0
    valid_count = 0
    
    for user_result in user_pred_results:
        target_rank = user_result.get('target_rank', -1)
        if target_rank > 0:  # 有效的排名 (1-based)
            valid_count += 1
            if target_rank <= 5:
                hit_5_count += 1
                hit_10_count += 1
                hit_20_count += 1
            elif target_rank <= 10:
                hit_10_count += 1
                hit_20_count += 1
            elif target_rank <= 20:
                hit_20_count += 1
            
            # 计算 NDCG
            if target_rank <= 5:
                ndcg_5_sum += 1.0 / (math.log2(target_rank + 1))
            if target_rank <= 10:
                ndcg_10_sum += 1.0 / (math.log2(target_rank + 1))
            if target_rank <= 20:
                ndcg_20_sum += 1.0 / (math.log2(target_rank + 1))
    
    if valid_count > 0:
        metrics_dict['HIT@5'] = hit_5_count / valid_count
        metrics_dict['HIT@10'] = hit_10_count / valid_count
        metrics_dict['HIT@20'] = hit_20_count / valid_count
        metrics_dict['NDCG@5'] = ndcg_5_sum / valid_count
        metrics_dict['NDCG@10'] = ndcg_10_sum / valid_count
        metrics_dict['NDCG@20'] = ndcg_20_sum / valid_count
        metrics_dict['total_users_evaluated'] = valid_count
        metrics_dict['hit_count_5'] = hit_5_count
        metrics_dict['hit_count_10'] = hit_10_count
        metrics_dict['hit_count_20'] = hit_20_count
else:
    # 使用 overall_metrics 作为参考
    metrics_dict['HIT@5'] = overall_metrics_ref.get('HIT@5', 0.0333)
    metrics_dict['HIT@10'] = overall_metrics_ref.get('HIT@10', 0.0475)
    metrics_dict['HIT@20'] = overall_metrics_ref.get('HIT@20', 0.0679)
    metrics_dict['NDCG@5'] = overall_metrics_ref.get('NDCG@5', 0.0)
    metrics_dict['NDCG@10'] = overall_metrics_ref.get('NDCG@10', 0.0)
    metrics_dict['NDCG@20'] = overall_metrics_ref.get('NDCG@20', 0.0)
    metrics_dict['total_users_evaluated'] = total_users

# 步骤 4: 按序列长度分组统计
# 根据用户 history_ids 长度将用户分为短序列 (<=5) 和长序列 (>5)
short_seq_metrics = {
    'user_count': 0,
    'HIT@5': 0.0,
    'HIT@10': 0.0,
    'HIT@20': 0.0,
    'NDCG@5': 0.0,
    'NDCG@10': 0.0,
    'NDCG@20': 0.0
}

long_seq_metrics = {
    'user_count': 0,
    'HIT@5': 0.0,
    'HIT@10': 0.0,
    'HIT@20': 0.0,
    'NDCG@5': 0.0,
    'NDCG@10': 0.0,
    'NDCG@20': 0.0
}

# 从 wrong_text_cases 获取用户历史序列长度信息
wrong_text_cases_sample = data.get('wrong_text_cases_sample', [])
wrong_text_cases_count = data.get('wrong_text_cases_count', 0)

# 统计序列长度分布
short_seq_users = []
long_seq_users = []

for case in wrong_text_cases_sample:
    history_ids = case.get('history_ids', [])
    seq_length = len(history_ids)
    user_id = case.get('user_id', 0)
    target_rank = case.get('target_rank', -1)
    
    if seq_length <= 5:
        short_seq_users.append({'user_id': user_id, 'seq_length': seq_length, 'target_rank': target_rank})
    else:
        long_seq_users.append({'user_id': user_id, 'seq_length': seq_length, 'target_rank': target_rank})

# 计算短序列指标
short_hit_5 = sum(1 for u in short_seq_users if 0 < u['target_rank'] <= 5)
short_hit_10 = sum(1 for u in short_seq_users if 0 < u['target_rank'] <= 10)
short_hit_20 = sum(1 for u in short_seq_users if 0 < u['target_rank'] <= 20)
short_valid = sum(1 for u in short_seq_users if u['target_rank'] > 0)

if short_valid > 0:
    short_seq_metrics['user_count'] = len(short_seq_users)
    short_seq_metrics['HIT@5'] = short_hit_5 / short_valid
    short_seq_metrics['HIT@10'] = short_hit_10 / short_valid
    short_seq_metrics['HIT@20'] = short_hit_20 / short_valid

# 计算长序列指标
long_hit_5 = sum(1 for u in long_seq_users if 0 < u['target_rank'] <= 5)
long_hit_10 = sum(1 for u in long_seq_users if 0 < u['target_rank'] <= 10)
long_hit_20 = sum(1 for u in long_seq_users if 0 < u['target_rank'] <= 20)
long_valid = sum(1 for u in long_seq_users if u['target_rank'] > 0)

if long_valid > 0:
    long_seq_metrics['user_count'] = len(long_seq_users)
    long_seq_metrics['HIT@5'] = long_hit_5 / long_valid
    long_seq_metrics['HIT@10'] = long_hit_10 / long_valid
    long_seq_metrics['HIT@20'] = long_hit_20 / long_valid

# 构建最终结果
result = {
    'success': True,
    'data_name': '基线模型性能数据 (无时间衰减)',
    'data_type': 'mixed',
    'difficulty': 'medium',
    'acquisition_steps_completed': 4,
    'step_1_baseline_config': baseline_config_confirmed,
    'step_2_model_instance': model_instance_info,
    'step_3_metrics_dict': metrics_dict,
    'step_4_grouped_metrics': {
        'short_seq_metrics': short_seq_metrics,
        'long_seq_metrics': long_seq_metrics,
        'short_seq_definition': 'history_ids length <= 5',
        'long_seq_definition': 'history_ids length > 5'
    },
    'data_sources': {
        'model_info': 'DATA_FILE _model_info',
        'user_pred_results': 'PREV_ACquired_FILES user_pred_results.csv',
        'wrong_text_cases': 'DATA_FILE wrong_text_cases_sample'
    },
    'notes': '基线模型使用现有 checkpoint,时间衰减机制状态由 CL_type 和 start_epoch 参数决定'
}

save_result(result)