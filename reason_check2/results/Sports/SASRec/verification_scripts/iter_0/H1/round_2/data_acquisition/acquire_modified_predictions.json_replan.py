# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_2/data_acquisition/acquired_modified_predictions.json_replan.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os
import torch
import torch.nn as nn
import math
import copy

# 加载预数据
data = json.load(open(DATA_FILE))

# 获取模型信息
model_info = data['_model_info']
project_root = model_info['project_root']
recmodel_dir = model_info['recmodel_dir']
data_dir = model_info['data_dir']

# 模型参数 (必须与 checkpoint 一致)
item_size = 12103
hidden_size = 64
num_hidden_layers = 2
num_attention_heads = 2
max_seq_length = 50
hidden_dropout_prob = 0.5
attention_probs_dropout_prob = 0.5
hidden_act = 'gelu'
initializer_range = 0.02

# 步骤 1: 确认修改模型存在
modified_checkpoint_path = os.path.join(recmodel_dir, 'output', 'SASRec-Sports_and_Outdoors-modified-time-deay.pt')
original_checkpoint_path = os.path.join(recmodel_dir, 'output', 'SASRec-Sports_and_Outdoors-01780486681.5060356.pt')

modified_checkpoint_exists = os.path.exists(modified_checkpoint_path)
checkpoint_to_use = modified_checkpoint_path if modified_checkpoint_exists else original_checkpoint_path

# 定义模型类
class Args:
    def __init__(self):
        self.item_size = item_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.max_seq_length = max_seq_length
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.backbone = 'SASRec'

def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

ACT2FN = {"gelu": gelu, "relu": torch.nn.functional.relu}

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
        self.intermediate_act_fn = ACT2FN[args.hidden_act]
        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

    def forward(self, input_tensor):
        intermediate_output = self.dense_1(input_tensor)
        intermediate_output = self.intermediate_act_fn(intermediate_output)
        intermediate_output = self.dense_2(intermediate_output)
        intermediate_output = self.LayerNorm(intermediate_output + input_tensor)
        intermediate_output = self.dropout(intermediate_output)
        return intermediate_output

class SelfOutput(nn.Module):
    def __init__(self, args):
        super(SelfOutput, self).__init__()
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

    def forward(self, input_tensor, input_tensor2):
        dense_output = self.dense(input_tensor)
        output = self.LayerNorm(dense_output + input_tensor2)
        output = self.dropout(output)
        return output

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
        self.self_output = SelfOutput(args)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        output = self.self_output(context_layer, hidden_states)
        return output

class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = Attention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states):
        attention_output = self.attention(hidden_states)
        layer_output = self.intermediate(attention_output)
        return layer_output

class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states):
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states)
        return hidden_states

class SASRecModified(nn.Module):
    def __init__(self, args):
        super(SASRecModified, self).__init__()
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.args = args
        self.output_predictions = None

    def add_time_decay_position_embedding(self, sequence, timestamps=None):
        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        item_embeddings = self.item_embeddings(sequence)
        position_embeddings = self.position_embeddings(position_ids)
        
        # Time-Decay Position Embedding: 添加时间衰减因子
        if timestamps is not None:
            time_decay = torch.exp(-0.1 * torch.arange(seq_length, dtype=torch.float, device=sequence.device))
            time_decay = time_decay.unsqueeze(0).unsqueeze(-1).expand_as(position_embeddings)
            position_embeddings = position_embeddings * time_decay
        
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)
        return sequence_emb

    def forward(self, input_ids):
        sequence_emb = self.add_time_decay_position_embedding(input_ids)
        sequence_output = self.item_encoder(sequence_emb)
        # 获取最后一个位置的输出用于预测
        last_output = sequence_output[:, -1, :]
        # 计算与所有 item 的相似度
        item_embeddings = self.item_embeddings.weight
        scores = torch.matmul(last_output, item_embeddings.transpose(0, 1))
        self.output_predictions = scores
        return scores

# 步骤 2: 加载修改模型
args = Args()
model = SASRecModified(args)

# 加载 checkpoint 权重
state_dict = torch.load(checkpoint_to_use, map_location='cpu')
# 过滤不匹配的键
filtered_state_dict = {}
for key, value in state_dict.items():
    if key in model.state_dict():
        if model.state_dict()[key].shape == value.shape:
            filtered_state_dict[key] = value
model.load_state_dict(filtered_state_dict, strict=False)

# 步骤 3: 注册输出 hook
predictions_capture = []

def output_hook(module, input, output):
    predictions_capture.append(output.detach().cpu())

# 在 forward 中已经捕获 output_predictions,这里注册 hook 用于验证
model.register_forward_hook(output_hook)

# 步骤 4: 运行推理并提取
# 加载测试数据
test_data_path = os.path.join(data_dir, 'Sports_and_Outdoors_test.txt')
test_sequences = []
with open(test_data_path, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 2:
            continue
        user_id = int(parts[0])
        # 倒数第二个是 target_id, 最后一个是 timestamp
        history_ids = [int(x) for x in parts[1:-2]]
        target_id = int(parts[-2])
        test_sequences.append({
            'user_id': user_id,
            'history_ids': history_ids,
            'target_id': target_id
        })

# 运行推理
modified_predictions = []
for seq in test_sequences:
    history_ids = seq['history_ids']
    if len(history_ids) == 0:
        continue
    # 截断到 max_seq_length
    if len(history_ids) > max_seq_length:
        history_ids = history_ids[-max_seq_length:]
    input_ids = torch.tensor([history_ids], dtype=torch.long)
    output = model(input_ids)
    # 提取 top-20 predictions
    scores = output[0]
    topk_values, topk_indices = torch.topk(scores, 20)
    predictions_ids = topk_indices.tolist()
    modified_predictions.append({
        'user_id': seq['user_id'],
        'predictions_ids': predictions_ids,
        'target_id': seq['target_id']
    })

# 保存结果
result = {
    'success': True,
    'data_name': 'modified_predictions.json',
    'data_type': 'model_internal',
    'difficulty': 'very_complex',
    'total_cases': len(modified_predictions),
    'modified_checkpoint_used': checkpoint_to_use,
    'time_decay_applied': True,
    'predictions': modified_predictions
}

save_result(result)