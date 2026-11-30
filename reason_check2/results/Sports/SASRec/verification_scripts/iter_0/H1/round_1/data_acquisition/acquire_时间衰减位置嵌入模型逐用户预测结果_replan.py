# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_1/data_acquisition/acquired_时间衰减位置嵌入模型逐用户预测结果_replan.json"

PREV_ACQUIRED_FILES = {
    "逐用户 NDCG@10 列表及平均值": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_1/data_acquisition/acquired_基线 SASRec 模型逐用户预测结果.json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import json
import os
import sys
from collections import defaultdict

# 模型路径
MODEL_PATH = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/models.py"
MODULES_PATH = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/modules.py"
CKPT_PATH = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780486681.5060356.pt"
TEST_DATA_PATH = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data/Sports_and_Outdoors_test.txt"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_1/data_acquisition/acquired_时间衰减位置嵌入模型逐用户预测结果.json"
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_1/data_acquisition/case_analysis_Sports_and_Outdoors_iter0.json"

# 模型参数
class Args:
    def __init__(self):
        self.item_size = 12103
        self.hidden_size = 64
        self.max_seq_length = 50
        self.hidden_dropout_prob = 0.5
        self.attention_probs_dropout_prob = 0.5
        self.num_hidden_layers = 2
        self.num_attention_heads = 2
        self.hidden_act = "gelu"
        self.initializer_range = 0.02
        self.device = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")

args = Args()

# 动态导入模型模块
sys.path.insert(0, os.path.dirname(MODEL_PATH))
from models import SASRec

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)

def load_model():
    """加载 SASRec 模型和 checkpoint"""
    model = SASRec(args)
    checkpoint = torch.load(CKPT_PATH, map_location=args.device)
    
    # 处理 checkpoint 键名匹配
    state_dict = checkpoint.get('state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if isinstance(state_dict, dict):
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict, strict=False)
    
    model.to(args.device)
    model.eval()
    return model

def parse_test_data():
    """解析测试数据文件"""
    users_data = []
    with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            user_id = int(parts[0])
            # 最后一个字段是时间戳,倒数第二个是 target_id,前面的是 history_ids
            history_ids = [int(x) for x in parts[1:-2]]
            target_id = int(parts[-2]) if len(parts) > 2 else 0
            users_data.append({
                'user_id': user_id,
                'history_ids': history_ids,
                'target_id': target_id
            })
    return users_data

def prepare_input_sequence(history_ids, max_seq_length=50):
    """准备输入序列,填充到 max_seq_length"""
    if len(history_ids) > max_seq_length:
        history_ids = history_ids[-max_seq_length:]
    seq_length = len(history_ids)
    input_ids = history_ids + [0] * (max_seq_length - seq_length)
    return torch.tensor([input_ids], dtype=torch.long, device=args.device)

def get_predictions(model, input_ids):
    """使用修正后的 finetune 方法获取预测"""
    # 调用 finetune 方法获取序列输出
    sequence_output = model.finetune(input_ids)
    
    # 获取最后一个位置的输出用于预测
    # 找到每个序列的实际长度
    attention_mask = (input_ids > 0).long()
    seq_lengths = attention_mask.sum(dim=1)
    
    # 获取每个序列最后一个有效位置的输出
    batch_size = input_ids.size(0)
    last_outputs = []
    for i in range(batch_size):
        last_pos = seq_lengths[i] - 1
        if last_pos >= 0:
            last_outputs.append(sequence_output[i, last_pos, :])
        else:
            last_outputs.append(sequence_output[i, 0, :])
    
    last_output = torch.stack(last_outputs) if last_outputs else sequence_output[:, -1, :]
    
    # 计算所有物品的分数
    item_embeddings = model.item_embeddings.weight
    scores = torch.matmul(last_output, item_embeddings.transpose(0, 1))
    
    # 获取 top-20 预测
    topk_scores, topk_indices = torch.topk(scores, 20, dim=-1)
    
    return topk_indices[0].cpu().tolist(), topk_scores[0].cpu().tolist()

def main():
    result_dict = {
        'success': True,
        'data_name': 'Sports_and_Outdoors',
        'data_type': 'user_predictions',
        'model_info': {
            'backbone': 'SASRec',
            'checkpoint': CKPT_PATH,
            'hidden_size': args.hidden_size,
            'num_layers': args.num_hidden_layers,
            'num_heads': args.num_attention_heads
        },
        'predictions': [],
        'total_users': 0,
        'processed_users': 0
    }
    
    try:
        # 加载 item_text_map 从 DATA_FILE
        item_text_map = {}
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if 'item_text_map' in data:
                    item_text_map = data['item_text_map']
        
        # 加载模型
        model = load_model()
        
        # 解析测试数据
        users_data = parse_test_data()
        result_dict['total_users'] = len(users_data)
        
        # 逐用户预测
        for user_data in users_data:
            user_id = user_data['user_id']
            history_ids = user_data['history_ids']
            target_id = user_data['target_id']
            
            # 准备输入
            input_ids = prepare_input_sequence(history_ids, args.max_seq_length)
            
            # 获取预测
            pred_ids, pred_scores = get_predictions(model, input_ids)
            
            # 获取文本
            pred_texts = [item_text_map.get(str(pid), f'Item_{pid}') for pid in pred_ids]
            
            result_dict['predictions'].append({
                'user_id': user_id,
                'history_ids': history_ids,
                'target_id': target_id,
                'predictions_ids': pred_ids,
                'predictions_scores': pred_scores,
                'predictions_text': pred_texts
            })
            
            result_dict['processed_users'] += 1
        
        # 保存结果
        save_result(result_dict)
        
    except Exception as e:
        result_dict['success'] = False
        result_dict['error'] = str(e)
        result_dict['error_type'] = type(e).__name__
        save_result(result_dict)

if __name__ == '__main__':
    main()