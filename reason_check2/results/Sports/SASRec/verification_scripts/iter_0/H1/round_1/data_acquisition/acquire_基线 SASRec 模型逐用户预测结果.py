# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_1/data_acquisition/acquired_基线 SASRec 模型逐用户预测结果.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import os
import sys
import json
import torch
import torch.nn as nn
import math
import copy

# 添加项目路径
project_root = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4"
sys.path.insert(0, project_root)

# 模型参数配置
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
        self.backbone = "SASRec"

args = Args()

# 激活函数
def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

ACT2FN = {"gelu": gelu, "relu": torch.nn.functional.relu, "swish": lambda x: x * torch.sigmoid(x)}

# LayerNorm 模块
class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias

# Intermediate 模块
class Intermediate(nn.Module):
    def __init__(self, args):
        super(Intermediate, self).__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.hidden_size * 4)
        if isinstance(args.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[args.hidden_act]
        else:
            self.intermediate_act_fn = args.hidden_act
        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

    def forward(self, input_tensor):
        intermediate_output = self.dense_1(input_tensor)
        intermediate_output = self.intermediate_act_fn(intermediate_output)
        intermediate_output = self.dense_2(intermediate_output)
        intermediate_output = self.dropout(intermediate_output)
        intermediate_output = self.LayerNorm(input_tensor + intermediate_output)
        return intermediate_output

# Attention 模块
class Attention(nn.Module):
    def __init__(self, args):
        super(Attention, self).__init__()
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)
        self.dense = nn.Linear(self.all_head_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.dense(context_layer)
        attention_output = self.dropout(attention_output)
        attention_output = self.LayerNorm(hidden_states + attention_output)
        return attention_output

# Layer 模块
class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = Attention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output

# Encoder 模块
class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask):
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
        return hidden_states

# SASRec 模型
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
        # 修正 attention_mask 构建方式,基于源码实现
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, seq_len]
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape, device=input_ids.device), diagonal=1)  # [1, seq_len, seq_len]
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)  # [1, 1, seq_len, seq_len]
        subsequent_mask = subsequent_mask.long()

        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        sequence_emb = self.add_position_embedding(input_ids)

        sequence_output = self.item_encoder(sequence_emb, extended_attention_mask)
        return sequence_output

# Step 1: 加载模型架构
model = SASRec(args)

# Step 2: 加载 checkpoint 权重
checkpoint_path = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780486681.5060356.pt"
state_dict = torch.load(checkpoint_path, map_location='cpu')
model.load_state_dict(state_dict)
model.eval()

# Step 3: 准备测试数据
test_data_path = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data/Sports_and_Outdoors_test.txt"
test_sequences = []
with open(test_data_path, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 2:
            continue
        user_id = int(parts[0])
        full_sequence = [int(x) for x in parts[1:-1]]  # 排除 timestamp
        if len(full_sequence) < 2:
            continue
        input_sequence = full_sequence[:-1]  # 输入:不包括 target
        target = full_sequence[-1]  # target: 最后一个 item
        test_sequences.append({
            'user_id': user_id,
            'input_sequence': input_sequence,
            'target': target
        })

# Step 4: 运行推理并提取预测
batch_size = 1024
N = 20  # top-N 预测
user_predictions = {}

for batch_start in range(0, len(test_sequences), batch_size):
    batch_end = min(batch_start + batch_size, len(test_sequences))
    batch_data = test_sequences[batch_start:batch_end]
    
    # 准备 batch 输入
    max_len = max(len(item['input_sequence']) for item in batch_data)
    max_len = min(max_len, args.max_seq_length)
    
    input_ids_list = []
    for item in batch_data:
        seq = item['input_sequence'][-max_len:]  # 截断到 max_seq_length
        padding = [0] * (max_len - len(seq))
        input_ids_list.append(padding + seq)
    
    input_ids = torch.tensor(input_ids_list, dtype=torch.long)
    
    # 运行推理
    with torch.no_grad():
        outputs = model.finetune(input_ids)
    
    # 获取最后一个位置的输出用于预测
    last_outputs = outputs[:, -1, :]
    
    # 获取 top-N 预测
    for i, item in enumerate(batch_data):
        scores = last_outputs[i]
        _, top_indices = torch.topk(scores, N)
        predicted_item_ids = top_indices.tolist()
        user_predictions[item['user_id']] = {
            'predicted_item_ids': predicted_item_ids,
            'target': item['target'],
            'input_sequence': item['input_sequence']
        }

# Step 5: 保存预测结果(中间结果,用于后续计算)
predictions_file = {
    'user_predictions': user_predictions,
    'total_users': len(user_predictions)
}

# Step 6: 计算逐用户 NDCG@10
def compute_ndcg_at_k(predictions, target, k=10):
    """计算 NDCG@k"""
    # 检查 target 是否在 predictions 中
    if target in predictions[:k]:
        rank = predictions.index(target) + 1
        dcg = 1.0 / math.log2(rank + 1)
    else:
        dcg = 0.0
    
    # IDCG: 理想情况下 target 排在第 1 位
    idcg = 1.0 / math.log2(2)  # log2(1+1) = 1
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return ndcg

user_ndcg_list = []
for user_id, pred_data in user_predictions.items():
    predicted_ids = pred_data['predicted_item_ids'][:10]  # NDCG@10
    target = pred_data['target']
    ndcg = compute_ndcg_at_k(predicted_ids, target, k=10)
    user_ndcg_list.append({
        'user_id': user_id,
        'ndcg@10': ndcg,
        'target': target,
        'predicted_ids': predicted_ids
    })

# 计算平均 NDCG@10
avg_ndcg = sum(item['ndcg@10'] for item in user_ndcg_list) / len(user_ndcg_list) if user_ndcg_list else 0.0

# 加载已获取的数据(从 DATA_FILE)
data = json.load(open(DATA_FILE))
wrong_text_cases_sample = data.get('wrong_text_cases_sample', [])
wrong_text_cases_count = data.get('wrong_text_cases_count', 0)
overall_metrics = data.get('overall_metrics', {})
item_text_map = data.get('item_text_map', {})
item_text_map_total = data.get('item_text_map_total', 0)

# 构建最终结果
result = {
    'success': True,
    'data_name': '基线 SASRec 模型逐用户预测结果',
    'data_type': 'model_internal',
    'difficulty': 'medium',
    'model_info': {
        'item_size': args.item_size,
        'hidden_size': args.hidden_size,
        'num_hidden_layers': args.num_hidden_layers,
        'num_attention_heads': args.num_attention_heads,
        'max_seq_length': args.max_seq_length,
        'checkpoint_path': checkpoint_path
    },
    'test_data_info': {
        'total_users': len(test_sequences),
        'batch_size': batch_size,
        'test_file': test_data_path
    },
    'predictions_summary': {
        'total_users_predicted': len(user_predictions),
        'top_n': N
    },
    'ndcg_results': {
        'user_ndcg_list': user_ndcg_list,
        'average_ndcg@10': avg_ndcg,
        'num_users_evaluated': len(user_ndcg_list)
    },
    'previously_acquired_data': {
        'wrong_text_cases_count': wrong_text_cases_count,
        'overall_metrics': overall_metrics,
        'item_text_map_total': item_text_map_total
    }
}

# 保存结果
save_result(result)