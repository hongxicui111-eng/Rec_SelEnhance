# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_1/data_acquisition/acquired_基线模型预测排名日志 (Baseline Prediction Ranks)_replan.json"

PREV_ACQUIRED_FILES = {
    "用户序列长度信息": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_1/data_acquisition/acquired_时间衰减模型预测排名日志 (Time-Decay Prediction Ranks).json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import torch
import torch.nn as nn
import json
import os
import sys
import argparse

# 添加模型路径
sys.path.insert(0, '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4')

from models import SASRec

# 配置模型参数
args = argparse.Namespace(
    item_size=12103,
    hidden_size=64,
    max_seq_length=50,
    hidden_dropout_prob=0.5,
    attention_probs_dropout_prob=0.5,
    num_hidden_layers=2,
    num_attention_heads=2,
    hidden_act='gelu',
    initializer_range=0.02,
    intermediate_size=256
)

# 加载前一步数据
prev_data = json.load(open(PREV_ACQUIRED_FILES['用户序列长度信息']))

# 初始化模型
model = SASRec(args)

# 加载 checkpoint
checkpoint_path = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780486681.5060356.pt'
checkpoint = torch.load(checkpoint_path, map_location='cpu')
model.load_state_dict(checkpoint)
model.eval()

# 准备输出结果
result_dict = {
    'data_name': 'Sports_and_Outdoors',
    'model_type': 'SASRec',
    'total_users_processed': 0,
    'rank_logs': [],
    'success': True,
    'failure_reason': None
}

try:
    # 从 DATA_FILE 加载测试数据
    data = json.load(open(DATA_FILE))
    
    # 获取 wrong_text_cases 样本
    wrong_cases = data.get('wrong_text_cases_sample', [])
    
    # 获取 item_text_map 用于 ID 到文本的映射
    item_text_map = data.get('item_text_map', {})
    
    # 处理每个用户序列
    for case in wrong_cases:
        user_id = case.get('user_id')
        history_ids = case.get('history_ids', [])
        target_id = case.get('target_id')
        
        # 准备输入序列 (添加 padding_idx=0 的前缀)
        input_ids = [0] + history_ids[-args.max_seq_length:]
        input_tensor = torch.tensor([input_ids], dtype=torch.long)
        
        # 使用模型 finetune 方法获取序列编码
        with torch.no_grad():
            sequence_output = model.finetune(input_tensor)
        
        # 获取最后一个物品的编码作为用户表示
        user_embedding = sequence_output[:, -1, :]
        
        # 获取所有物品嵌入
        all_item_embeddings = model.item_embeddings.weight
        
        # 计算分数 (点积)
        scores = torch.matmul(user_embedding, all_item_embeddings.t())
        
        # 获取 Top-N 预测
        topk_scores, topk_indices = torch.topk(scores, k=20, dim=-1)
        
        # 计算目标物品的排名
        target_score = scores[0, target_id]
        rank = (scores[0] > target_score).sum().item() + 1
        
        # 记录结果
        rank_log = {
            'user_id': user_id,
            'history_ids': history_ids,
            'target_id': target_id,
            'target_rank': rank,
            'predictions_ids': topk_indices[0].tolist(),
            'target_score': target_score.item(),
            'topk_scores': topk_scores[0].tolist()
        }
        result_dict['rank_logs'].append(rank_log)
        result_dict['total_users_processed'] += 1
    
    # 保存结果
    save_result(result_dict)
    
except Exception as e:
    result_dict['success'] = False
    result_dict['failure_reason'] = str(e)
    save_result(result_dict)