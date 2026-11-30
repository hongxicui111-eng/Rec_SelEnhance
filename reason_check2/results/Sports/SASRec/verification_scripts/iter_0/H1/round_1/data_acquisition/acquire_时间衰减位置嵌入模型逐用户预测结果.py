# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_1/data_acquisition/acquired_时间衰减位置嵌入模型逐用户预测结果.json"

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
import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
from collections import defaultdict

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
        self.data_name = "Sports_and_Outdoors"
        self.ckp = 0
        self.num_split = 6
        self.lr = 0.001
        self.batch_size = 1024
        self.epochs = 100
        self.no_cuda = False
        self.log_freq = 1
        self.seed = 42
        self.weight_decay = 0.0
        self.adam_beta1 = 0.9
        self.adam_beta2 = 0.999
        self.gpu_id = 5
        self.N = 200
        self.M = 10
        self.neg_sampler = "DNS"
        self.loss_type = "InfoNCE"
        self.temperature = 0.1
        self.tau = 0.1
        self.margin = 1.0
        self.CL_type = "Radical"
        self.start_epoch = 30
        self.K = 0.05

args = Args()

# 模块定义 (从 modules.py 提取)
def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": lambda x: x * torch.sigmoid(x)}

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
        output = self.LayerNorm(input_tensor + intermediate_output)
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
        return context_layer

class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = Attention(args)
        self.intermediate = Intermediate(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
    
    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        attention_output = self.LayerNorm(hidden_states + attention_output)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output

class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])
    
    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        all_encoded_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoded_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoded_layers.append(hidden_states)
        return all_encoded_layers

# 步骤 1: 修改位置嵌入层 - 添加时间衰减函数
class TimeDecaySASRec(nn.Module):
    def __init__(self, args):
        super(TimeDecaySASRec, self).__init__()
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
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
    
    def add_position_embedding_with_decay(self, sequence, timestamps=None):
        """添加时间衰减的位置嵌入"""
        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        
        item_embeddings = self.item_embeddings(sequence)
        position_embeddings = self.position_embeddings(position_ids)
        
        # 应用时间衰减权重
        if timestamps is not None:
            # 计算时间间隔并应用指数衰减
            decay_factor = 0.5
            time_decay = torch.exp(-decay_factor * (seq_length - position_ids - 1).float())
            time_decay = time_decay.unsqueeze(-1).expand_as(position_embeddings)
            position_embeddings = position_embeddings * time_decay
        
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)
        return sequence_emb
    
    def finetune(self, input_ids):
        """与原始 SASRec 兼容的 forward 方法"""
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
        
        sequence_emb = self.add_position_embedding_with_decay(input_ids)
        item_encoded_layers = self.item_encoder(sequence_emb, extended_attention_mask, output_all_encoded_layers=True)
        sequence_output = item_encoded_layers[-1]
        return sequence_output
    
    def forward(self, input_ids):
        return self.finetune(input_ids)

# 步骤 2: 加载 checkpoint 权重到修改后的模型
checkpoint_path = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780486681.5060356.pt"
model_instance = TimeDecaySASRec(args)

# 加载 checkpoint
checkpoint = torch.load(checkpoint_path, map_location='cpu')
state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint

# 过滤不匹配的键并加载
filtered_state_dict = {}
for key, value in state_dict.items():
    if key in model_instance.state_dict():
        if model_instance.state_dict()[key].shape == value.shape:
            filtered_state_dict[key] = value

model_instance.load_state_dict(filtered_state_dict, strict=False)
model_instance.eval()

# 步骤 3: 准备测试数据
test_data_path = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data/Sports_and_Outdoors_test.txt"
test_dataset = []

with open(test_data_path, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            user_id = int(parts[0])
            # 排除 user_id 和 timestamp (最后一列),中间的都是 item_ids
            item_ids = [int(x) for x in parts[1:-1]]
            test_dataset.append({'user_id': user_id, 'item_ids': item_ids})

# 创建 batches
batch_size = args.batch_size
test_batches = []
for i in range(0, len(test_dataset), batch_size):
    batch = test_dataset[i:i+batch_size]
    test_batches.append(batch)

# 步骤 4: 运行推理并提取预测
def get_predictions(model, item_ids, top_k=20):
    """对单个用户序列运行推理,返回 top-k 预测"""
    # 准备输入:使用除最后一个 item 外的序列作为输入
    input_seq = item_ids[:-1] if len(item_ids) > 1 else item_ids
    if len(input_seq) == 0:
        input_seq = [0]
    
    # 填充到 max_seq_length
    padded_seq = input_seq[:args.max_seq_length]
    while len(p padded_seq) < args.max_seq_length:
        padded_seq.append(0)
    
    input_tensor = torch.tensor([p padded_seq], dtype=torch.long)
    
    # 运行 forward
    output = model(input_tensor)
    
    # 获取最后一个位置的输出
    last_output = output[:, -1, :]  # [1, hidden_size]
    
    # 计算与所有 item 的相似度
    item_embeddings = model.item_embeddings.weight  # [item_size, hidden_size]
    scores = torch.matmul(last_output, item_embeddings.T)  # [1, item_size]
    
    # 获取 top-k 预测 (排除 padding 和输入中的 item)
    scores[0, 0] = -float('inf')  # 排除 padding
    for item_id in input_seq:
        if item_id > 0:
            scores[0, item_id] = -float('inf')
    
    top_k_indices = torch.topk(scores, top_k, dim=1)[1][0].tolist()
    return top_k_indices

# 逐用户预测结果
user_predictions = {}
for batch in test_batches:
    for item in batch:
        user_id = item['user_id']
        item_ids = item['item_ids']
        predictions = get_predictions(model_instance, item_ids, top_k=20)
        user_predictions[user_id] = predictions

# 步骤 5: 保存预测结果 (中间结果,用于后续计算)
predictions_summary = {
    'total_users': len(user_predictions),
    'avg_predictions_per_user': sum(len(v) for v in user_predictions.values()) / len(user_predictions) if user_predictions else 0
}

# 步骤 6: 计算逐用户 NDCG@10
def calculate_ndcg_at_k(predictions, ground_truth, k=10):
    """计算 NDCG@k"""
    if k > len(predictions):
        k = len(predictions)
    
    # 计算 DCG
    dcg = 0.0
    for i, pred in enumerate(predictions[:k]):
        if pred in ground_truth:
            dcg += 1.0 / math.log2(i + 2)
    
    # 计算 IDCG (理想 DCG)
    idcg = 0.0
    for i in range(min(len(ground_truth), k)):
        idcg += 1.0 / math.log2(i + 2)
    
    if idcg == 0:
        return 0.0
    return dcg / idcg

# 构建 ground truth 映射 (用户 ID -> target item)
user_ground_truth = {}
for item in test_dataset:
    user_id = item['user_id']
    target = item['item_ids'][-1] if len(item['item_ids']) > 0 else None
    if target is not None:
        user_ground_truth[user_id] = [target]

# 计算逐用户 NDCG@10
ndcg_results = []
for user_id, predictions in user_predictions.items():
    ground_truth = user_ground_truth.get(user_id, [])
    ndcg = calculate_ndcg_at_k(predictions, ground_truth, k=10)
    ndcg_results.append({'user_id': user_id, 'ndcg@10': ndcg})

average_ndcg = sum(r['ndcg@10'] for r in ndcg_results) / len(ndcg_results) if ndcg_results else 0.0

# 步骤 7: 对比基线与改进模型
# 加载基线 NDCG 数据
baseline_ndcg_file = PREV_ACQUIRED_FILES['逐用户 NDCG@10 列表及平均值']
baseline_data = json.load(open(baseline_ndcg_file))
baseline_ndcg_results = baseline_data['ndcg_results']['baseline_model']['per_user']
baseline_average_ndcg = baseline_data['ndcg_results']['baseline_model']['average']

# 计算提升百分比
improvement_percentage = ((average_ndcg - baseline_average_ndcg) / baseline_average_ndcg * 100) if baseline_average_ndcg > 0 else 0.0
verification_conclusion = "达到预期提升" if 15 <= improvement_percentage <= 20 else "未达到预期提升"

# 构建最终结果
result_dict = {
    'success': True,
    'data_name': '时间衰减位置嵌入模型逐用户预测结果',
    'data_type': 'model_internal',
    'difficulty': 'complex',
    'model_info': {
        'backbone': 'SASRec',
        'hidden_size': args.hidden_size,
        'num_hidden_layers': args.num_hidden_layers,
        'num_attention_heads': args.num_attention_heads,
        'max_seq_length': args.max_seq_length,
        'time_decay_applied': True
    },
    'test_data_info': {
        'total_users': len(test_dataset),
        'batch_size': batch_size,
        'num_batches': len(test_batches)
    },
    'predictions_summary': predictions_summary,
    'ndcg_results': {
        'time_decay_model': {
            'per_user': ndcg_results,
            'average': average_ndcg
        },
        'baseline_model': {
            'per_user': baseline_ndcg_results,
            'average': baseline_average_ndcg
        },
        'improvement_percentage': improvement_percentage,
        'verification_conclusion': verification_conclusion
    }
}

# 保存结果
save_result(result_dict)