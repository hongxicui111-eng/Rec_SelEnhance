# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H3/round_3/data_acquisition/acquired_predictions_top10.json"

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
import torch.nn.functional as F
import math
import copy
from typing import List, Dict, Tuple

# 常量已注入:DATA_FILE, OUTPUT_FILE, PREV_ACQUIRED_FILES, save_result()

# ============ 模块源码 (modules.py) - 修正以匹配 checkpoint 架构 ============

def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

def swish(x):
    return x * torch.sigmoid(x)

ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": swish}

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

class SelfAttention(nn.Module):
    def __init__(self, args):
        super(SelfAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads))
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)

        # 做完 self-attention 做一个前馈全连接 LayerNorm 输出
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states

class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = SelfAttention(args)
        self.intermediate = Intermediate(args)

    def forward(self, input_tensor, attention_mask):
        attention_output = self.attention(input_tensor, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output

class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, input_tensor, attention_mask):
        all_layer_outputs = []
        for layer_module in self.layer:
            layer_output = layer_module(input_tensor, attention_mask)
            input_tensor = layer_output
            all_layer_outputs.append(layer_output)
        return all_layer_outputs

# ============ 模型源码 (models.py) ============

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

class SRModel(nn.Module):
    def __init__(self, args):
        super(SRModel, self).__init__()
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.args = args
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def finetune(self, input_ids):
        pass

class SASRec(SRModel):
    def __init__(self, args):
        super().__init__(args)
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.args = args
        self.criterion = nn.BCELoss(reduction='none')
        self.apply(self.init_weights)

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
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=torch.float32)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        sequence_emb = self.add_position_embedding(input_ids)
        all_layer_outputs = self.item_encoder(sequence_emb, extended_attention_mask)
        output = all_layer_outputs[-1]
        output = self.dropout(output)
        return output

    def predict(self, input_ids, item_embeddings):
        seq_output = self.finetune(input_ids)
        pred_scores = torch.matmul(seq_output, item_embeddings.transpose(0, 1))
        return pred_scores

# ============ 主脚本 ============

# 步骤 1: 加载 _model_info
data = json.load(open(DATA_FILE))
_model_info = data['_model_info']

# 提取模型参数
args = Args()
args.item_size = _model_info.get('item_size', 12103)
args.hidden_size = _model_info.get('hidden_size', 64)
args.num_hidden_layers = _model_info.get('num_hidden_layers', 2)
args.num_attention_heads = _model_info.get('num_attention_heads', 2)
args.max_seq_length = _model_info.get('max_seq_length', 50)
args.hidden_dropout_prob = _model_info.get('hidden_dropout_prob', 0.5)
args.attention_probs_dropout_prob = _model_info.get('attention_probs_dropout_prob', 0.5)
args.hidden_act = _model_info.get('hidden_act', 'gelu')
args.initializer_range = _model_info.get('initializer_range', 0.02)

# 步骤 2: 初始化模型
model = SASRec(args)

# 步骤 3: 加载 checkpoint 权重
checkpoint_path = _model_info.get('checkpoint', '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780494018.0274806.pt')
state_dict = torch.load(checkpoint_path, map_location='cpu')

# 清理 state_dict 键(移除 module. 前缀如果存在)
new_state_dict = {}
for k, v in state_dict.items():
    name = k[7:] if k.startswith('module.') else k
    new_state_dict[name] = v

model.load_state_dict(new_state_dict)
model.eval()

# 步骤 4: 加载测试数据
data_dir = _model_info.get('data_dir', '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data')
test_file_path = os.path.join(data_dir, 'Sports_and_Outdoors_test.txt')

test_data = []
with open(test_file_path, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            user_id = int(parts[0])
            # 根据样本分析:parts[1:-2] 是 history_ids, parts[-2] 是 target_id, parts[-1] 是时间戳
            history_ids = [int(x) for x in parts[1:-2]]
            target_id = int(parts[-2])
            test_data.append({
                'user_id': user_id,
                'history_ids': history_ids,
                'target_id': target_id
            })

# 步骤 5: 批量推理
batch_size = 1024
gpu_id = _model_info.get('gpu_id', 5)
device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
model.to(device)

all_predictions = []
item_embeddings = model.item_embeddings.weight

for i in range(0, len(test_data), batch_size):
    batch = test_data[i:i+batch_size]
    max_seq_len = max(len(item['history_ids']) for item in batch)
    max_seq_len = min(max_seq_len, args.max_seq_length)

    input_ids = []
    for item in batch:
        history = item['history_ids'][-max_seq_len:]
        padding = [0] * (max_seq_len - len(history))
        input_ids.append(padding + history)

    input_ids = torch.LongTensor(input_ids).to(device)
    with torch.no_grad():
        seq_output = model.finetune(input_ids)
        last_output = seq_output[:, -1, :]
        pred_scores = torch.matmul(last_output, item_embeddings.transpose(0, 1))

    for j, item in enumerate(batch):
        scores = pred_scores[j].cpu().numpy()
        history_set = set(item['history_ids'])
        scores[list(history_set)] = -float('inf')
        topk_indices = scores.argsort()[::-1][:10]
        all_predictions.append({
            'user_id': item['user_id'],
            'predictions_ids': topk_indices.tolist()
        })

# 步骤 6: 关联物品元数据
item_text_map = data.get('item_text_map', {})
item_text_map_total = data.get('item_text_map_total', len(item_text_map))

# 如果 item_text_map 是截断的,需要加载完整数据
if item_text_map_total > len(item_text_map):
    meta_file_path = os.path.join(data_dir, 'id_meta_data.json')
    with open(meta_file_path, 'r', encoding='utf-8') as f:
        full_item_text_map = json.load(f)
else:
    full_item_text_map = item_text_map

# 为每个预测添加物品类别信息
for pred in all_predictions:
    pred['predictions_categories'] = []
    for item_id in pred['predictions_ids']:
        item_id_str = str(item_id)
        if item_id_str in full_item_text_map:
            categories = full_item_text_map[item_id_str].get('categories', 'Unknown')
            pred['predictions_categories'].append(categories)
        else:
            pred['predictions_categories'].append('Unknown')

# 保存结果
result = {
    'predictions_top10': all_predictions,
    'total_users': len(all_predictions),
    'model_info': {
        'item_size': args.item_size,
        'hidden_size': args.hidden_size,
        'num_hidden_layers': args.num_hidden_layers
    }
}

save_result(result)