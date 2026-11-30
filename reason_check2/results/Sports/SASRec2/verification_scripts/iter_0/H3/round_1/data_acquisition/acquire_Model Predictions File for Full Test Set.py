# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H3/round_1/data_acquisition/acquired_Model Predictions File for Full Test Set.json"

PREV_ACQUIRED_FILES = {
    "Complete and validated item_id_to_category mapping variable": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H3/round_1/data_acquisition/acquired_Valid Item ID to Category Mapping Variable.json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


# -*- coding: utf-8 -*-
import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy

# 添加模型源码路径到 sys.path
project_root = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4"
sys.path.insert(0, project_root)

# 导入 modules.py 中的类
from modules import LayerNorm, gelu, ACT2FN, SelfAttention

# 定义 Intermediate 类 (从 modules.py 提取)
class Intermediate(nn.Module):
    def __init__(self, args):
        super(Intermediate, self).__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.hidden_size * 4)
        self.intermediate_act_fn = ACT2FN.get(args.hidden_act, gelu)
        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
    
    def forward(self, input_tensor):
        intermediate_output = self.dense_1(input_tensor)
        intermediate_output = self.intermediate_act_fn(intermediate_output)
        intermediate_output = self.dense_2(intermediate_output)
        output = self.LayerNorm(intermediate_output + input_tensor)
        output = self.dropout(output)
        return output

# 定义 SASRecLayer 类 (从 modules.py 提取) - 修正: SelfAttention.forward 只接受 2 个参数
class SASRecLayer(nn.Module):
    def __init__(self, args):
        super(SASRecLayer, self).__init__()
        self.attention = SelfAttention(args)
        self.intermediate = Intermediate(args)
    
    def forward(self, sequence_emb, attention_mask):
        attention_output = self.attention(sequence_emb, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output

# 定义 Encoder 类 (从 models.py 提取) - 修正: 传递 2 个参数给 layer_module
class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = SASRecLayer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])
    
    def forward(self, sequence_emb, extended_attention_mask, output_all_encoded_layers=False):
        all_encoded_layers = []
        for layer_module in self.layer:
            sequence_emb = layer_module(sequence_emb, extended_attention_mask)
            if output_all_encoded_layers:
                all_encoded_layers.append(sequence_emb)
        if not output_all_encoded_layers:
            all_encoded_layers.append(sequence_emb)
        return all_encoded_layers

# 定义 SASRec 模型类 (基于 models.py 修正)
class SASRec(nn.Module):
    def __init__(self, args):
        super(SASRec, self).__init__()
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.args = args
    
    def add_position_embedding(self, sequence):
        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        item_embeddings = self.item_embeddings(sequence)
        position_embeddings = self.position_embeddings(position_ids)
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)
        return sequence_emb
    
    def finetune(self, input_ids):
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # torch.int64
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1)  # torch.uint8
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long()
        subsequent_mask = subsequent_mask.to(input_ids.device)
        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)  # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        sequence_emb = self.add_position_embedding(input_ids)
        item_encoded_layers = self.item_encoder(sequence_emb,
                                                extended_attention_mask,
                                                output_all_encoded_layers=True)
        sequence_output = item_encoded_layers[-1]
        return sequence_output

# 定义参数类 (修正语法错误)
class Args:
    def __init__(self):
        self.item_size = 12103
        self.hidden_size = 64
        self.num_hidden_layers = 2
        self.num_attention_heads = 2
        self.max_seq_length = 50
        self.hidden_dropout_prob = 0.5
        self.attention_probs_dropout_prob = 0.5
        self.hidden_act = "gelu"
        self.initializer_range = 0.02
        self.no_cuda = False
        self.gpu_id = 5

# Step 1: 加载模型架构
args = Args()
model = SASRec(args)

# Step 2: 加载 checkpoint 权重
checkpoint_path = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780494018.0274806.pt"
try:
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
except Exception as e:
    result = {
        'data_name': 'Model Predictions File for Full Test Set',
        'data_type': 'model_internal',
        'success': False,
        'error': f'Failed to load checkpoint: {str(e)}',
        'checkpoint_path': checkpoint_path
    }
    save_result(result)
    sys.exit(0)

# Step 3: 加载测试数据序列
test_data_path = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data/Sports_and_Outdoors_test.txt"
test_sequences = []
try:
    with open(test_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            user_id = int(parts[0])
            history_ids = [int(x) for x in parts[1:-1]]  # 排除最后一个 timestamp
            test_sequences.append({
                'user_id': user_id,
                'history_ids': history_ids
            })
except Exception as e:
    result = {
        'data_name': 'Model Predictions File for Full Test Set',
        'data_type': 'model_internal',
        'success': False,
        'error': f'Failed to load test data: {str(e)}',
        'test_data_path': test_data_path
    }
    save_result(result)
    sys.exit(0)

# Step 4: 运行批量推理
device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
model.to(device)

all_predictions = []
batch_size = 1024

for i in range(0, len(test_sequences), batch_size):
    batch = test_sequences[i:i+batch_size]
    max_seq_len = max(len(seq['history_ids']) for seq in batch)
    max_seq_len = min(max_seq_len, args.max_seq_length)
    
    input_ids = []
    for seq in batch:
        history = seq['history_ids'][-max_seq_len:]  # 取最后 max_seq_len 个
        padding = [0] * (max_seq_len - len(history))
        input_ids.append(padding + history)
    
    input_ids = torch.tensor(input_ids, dtype=torch.long).to(device)
    output = model.finetune(input_ids)  # 使用 finetune 方法而不是 forward
    
    # 取每个序列最后一个位置的输出
    last_output = output[:, -1, :]  # [batch_size, hidden_size]
    
    # 计算所有 item 的分数 (item_embeddings 作为输出权重)
    item_embeddings = model.item_embeddings.weight  # [item_size, hidden_size]
    scores = torch.matmul(last_output, item_embeddings.T)  # [batch_size, item_size]
    
    # 获取 top-20 预测
    topk_scores, topk_indices = torch.topk(scores, 20, dim=1)
    
    for j, seq in enumerate(batch):
        pred_ids = topk_indices[j].cpu().numpy().tolist()
        all_predictions.append({
            'user_id': seq['user_id'],
            'history_ids': seq['history_ids'],
            'predictions_ids': pred_ids
        })

# Step 5: 提取并保存预测结果
result = {
    'data_name': 'Model Predictions File for Full Test Set',
    'data_type': 'model_internal',
    'success': True,
    'predictions': all_predictions,
    'total_users': len(all_predictions),
    'item_size': args.item_size,
    'hidden_size': args.hidden_size,
    'checkpoint_path': checkpoint_path,
    'test_data_path': test_data_path
}

save_result(result)