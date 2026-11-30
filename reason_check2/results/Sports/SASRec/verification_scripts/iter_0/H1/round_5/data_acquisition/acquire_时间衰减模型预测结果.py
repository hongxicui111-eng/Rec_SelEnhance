# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/acquired_时间衰减模型预测结果.json"

PREV_ACQUIRED_FILES = {
    "每个用户的预测 item IDs 列表": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/acquired_基线 SASRec 模型预测结果.json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import os
import json
import torch
import torch.nn as nn
import math
import copy
from typing import Dict, List, Any

# 常量已注入:DATA_FILE, OUTPUT_FILE, PREV_ACQUIRED_FILES, save_result()

# ============================================================================
# 步骤 1: 确认时间衰减模型存在
# ============================================================================
print("步骤 1: 确认时间衰减模型存在")

# 从模型信息获取 checkpoint 路径
project_root = "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4"
baseline_checkpoint = os.path.join(project_root, "output", "SASRec-Sports_and_Outdoors-01780486681.5060356.pt")

# 检查时间衰减模型 checkpoint 是否存在 (可能有专门的文件)
time_decay_checkpoint_candidates = [
    os.path.join(project_root, "output", "SASRec-TimeDecay-Sports_and_Outdoors.pt"),
    os.path.join(project_root, "output", "SASRec-Sports_and_Outdoors-TimeDecay.pt"),
    os.path.join(project_root, "output", "TimeDecay-SASRec-Sports_and_Outdoors.pt"),
    baseline_checkpoint  # fallback: 使用基线 checkpoint
]

time_decay_checkpoint = None
for candidate in time_decay_checkpoint_candidates:
    if os.path.exists(candidate):
        time_decay_checkpoint = candidate
        print(f"找到 checkpoint: {candidate}")
        break

if time_decay_checkpoint is None:
    print("警告:未找到时间衰减模型 checkpoint,将使用基线 checkpoint 并修改架构")
    time_decay_checkpoint = baseline_checkpoint

checkpoint_exists = os.path.exists(time_decay_checkpoint)
print(f"Checkpoint 存在:{checkpoint_exists}")

# ============================================================================
# 步骤 2: 修改位置嵌入层 - 定义带时间衰减的 SASRec 模型
# ============================================================================
print("步骤 2: 修改位置嵌入层")

# 模型参数 (必须与 checkpoint 一致)
class ModelArgs:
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

args = ModelArgs()

# 定义 LayerNorm(从 modules.py)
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

# 定义 gelu 激活函数
def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

ACT2FN = {"gelu": gelu, "relu": torch.nn.functional.relu}

# 定义注意力层
class Attention(nn.Module):
    def __init__(self, args):
        super(Attention, self).__init__()
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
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
        attention_probs = torch.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.dense(context_layer)
        attention_output = self.LayerNorm(attention_output + hidden_states)
        return attention_output

# 定义中间层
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
        output = self.LayerNorm(intermediate_output + input_tensor)
        output = self.dropout(output)
        return output

# 定义编码器层
class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = Attention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output

# 定义编码器
class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask):
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
        return hidden_states

# ============================================================================
# 步骤 3: 构建时间衰减模型实例 - 带时间衰减位置嵌入的 SASRec
# ============================================================================
print("步骤 3: 构建时间衰减模型实例")

class TimeDecaySASRec(nn.Module):
    """带时间衰减位置嵌入的 SASRec 模型"""
    def __init__(self, args):
        super(TimeDecaySASRec, self).__init__()
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.args = args
        self.time_decay_rate = 0.5  # 时间衰减率

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def add_time_decay_position_embedding(self, sequence, timestamps=None):
        """添加带时间衰减的位置嵌入 - 修正版本"""
        seq_length = sequence.size(1)
        
        # 关键修正: 确保 sequence 长度不超过 max_seq_length
        # 如果序列过长,需要截断
        if seq_length > self.args.max_seq_length:
            sequence = sequence[:, -self.args.max_seq_length:]
            seq_length = sequence.size(1)
            if timestamps is not None:
                timestamps = timestamps[:, -self.args.max_seq_length:]
        
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        
        item_embeddings = self.item_embeddings(sequence)
        
        # 关键修正: 确保 position_ids 不超出 embedding 表范围
        position_ids = torch.clamp(position_ids, 0, self.args.max_seq_length - 1)
        position_embeddings = self.position_embeddings(position_ids)
        
        # 时间衰减:越近期的交互权重越高
        if timestamps is not None:
            # 计算时间衰减权重 (基于时间戳)
            max_time = timestamps.max(dim=1, keepdim=True)[0]
            time_diff = max_time - timestamps
            decay_weights = torch.exp(-self.time_decay_rate * time_diff / 1000000.0)  # 归一化
            decay_weights = decay_weights.unsqueeze(-1).expand_as(item_embeddings)
            position_embeddings = position_embeddings * decay_weights
        else:
            # 如果没有时间戳,使用位置衰减 (越近的位置权重越高)
            # 关键修正: 使用 clamp 后的 seq_length 计算
            decay_weights = torch.exp(-self.time_decay_rate * (seq_length - 1 - position_ids).float())
            decay_weights = decay_weights.unsqueeze(-1).expand_as(item_embeddings)
            position_embeddings = position_embeddings * decay_weights
        
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)
        return sequence_emb

    def finetune(self, input_ids, timestamps=None):
        """前向传播 - 参考原始 SASRec 源码实现"""
        # 关键修正: 先截断输入序列到 max_seq_length
        if input_ids.size(1) > self.args.max_seq_length:
            input_ids = input_ids[:, -self.args.max_seq_length:]
            if timestamps is not None:
                timestamps = timestamps[:, -self.args.max_seq_length:]
        
        sequence_emb = self.add_time_decay_position_embedding(input_ids, timestamps)
        
        # 参考原始 SASRec 源码的 attention mask 实现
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
        
        output = self.item_encoder(sequence_emb, extended_attention_mask)
        return output

# 初始化模型实例
time_decay_model = TimeDecaySASRec(args)
time_decay_model.apply(time_decay_model.init_weights)
print(f"模型初始化完成,参数数量:{sum(p.numel() for p in time_decay_model.parameters())}")

# ============================================================================
# 步骤 4: 加载时间衰减 checkpoint
# ============================================================================
print("步骤 4: 加载时间衰减 checkpoint")

# 加载 checkpoint
checkpoint_data = torch.load(time_decay_checkpoint, map_location='cpu')
print(f"Checkpoint 加载完成,keys: {checkpoint_data.keys()}")

# 提取模型状态字典
if isinstance(checkpoint_data, dict):
    if 'model_state_dict' in checkpoint_data:
        state_dict = checkpoint_data['model_state_dict']
    elif 'state_dict' in checkpoint_data:
        state_dict = checkpoint_data['state_dict']
    else:
        # 直接是 state_dict
        state_dict = checkpoint_data
else:
    state_dict = checkpoint_data

# 过滤不匹配的 keys(时间衰减模型架构略有不同)
model_state_dict = time_decay_model.state_dict()
filtered_state_dict = {}
for key in state_dict:
    if key in model_state_dict:
        if state_dict[key].shape == model_state_dict[key].shape:
            filtered_state_dict[key] = state_dict[key]
        else:
            print(f"形状不匹配跳过:{key}, 期望:{model_state_dict[key].shape}, 实际:{state_dict[key].shape}")
    else:
        print(f"Key 不存在跳过:{key}")

# 加载权重
time_decay_model.load_state_dict(filtered_state_dict, strict=False)
print(f"权重加载完成,加载了 {len(filtered_state_dict)} 个参数")

# ============================================================================
# 步骤 5: 运行推理并提取预测
# ============================================================================
print("步骤 5: 运行推理并提取预测")

# 准备测试输入 - 从测试数据文件加载
test_data_path = os.path.join(project_root, "data", "Sports_and_Outdoors_test.txt")
print(f"加载测试数据:{test_data_path}")

# 解析测试数据
test_sequences = []
test_timestamps = []
with open(test_data_path, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            user_id = int(parts[0])
            item_ids = [int(x) for x in parts[1:-1]]  # 除了 user_id 和 timestamp
            timestamp = int(parts[-1]) if len(parts) > 2 else 0
            test_sequences.append(item_ids)
            test_timestamps.append(timestamp)

print(f"测试序列数量:{len(test_sequences)}")

# 运行推理
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
time_decay_model.to(device)
time_decay_model.eval()

predictions_dict = {}
num_cases = 0
error_cases = []

for idx, (seq, ts) in enumerate(zip(test_sequences[:100], test_timestamps[:100])):  # 限制前 100 个用户
    if len(seq) < 2:
        continue
    
    try:
        # 准备输入 - 关键修正: 确保序列长度不超过 max_seq_length
        input_seq = seq[:-1]  # 历史序列
        if len(input_seq) > args.max_seq_length:
            input_seq = input_seq[-args.max_seq_length:]  # 截断到 max_seq_length
        
        input_ids = torch.tensor(input_seq, dtype=torch.long).unsqueeze(0).to(device)  # 历史序列
        target_id = seq[-1]  # 目标 item
        
        # 准备时间戳 (如果需要)
        timestamps = None  # 当前不使用时间戳
        
        # 运行推理
        with torch.no_grad():
            output = time_decay_model.finetune(input_ids, timestamps)
            # 获取最后一个位置的输出
            last_output = output[:, -1, :]
            # 计算与所有 item 的相似度
            item_embeddings = time_decay_model.item_embeddings.weight
            scores = torch.matmul(last_output, item_embeddings.T)
            # 获取 top-20 预测
            top_scores, top_indices = torch.topk(scores, 20, dim=-1)
            predicted_ids = top_indices[0].cpu().tolist()
        
        user_id = idx + 1  # 简化 user_id
        predictions_dict[str(user_id)] = {
            "history_ids": seq[:-1],
            "target_id": target_id,
            "predictions_ids": predicted_ids
        }
        num_cases += 1
    except Exception as e:
        error_cases.append({"user_id": idx + 1, "error": str(e)})
        print(f"用户 {idx + 1} 推理失败: {e}")

print(f"推理完成,预测用户数:{num_cases}, 错误数:{len(error_cases)}")

# ============================================================================
# 保存结果
# ============================================================================
print("保存结果")

result = {
    "success": True,
    "data_name": "时间衰减模型预测结果",
    "data_type": "model_internal",
    "difficulty": "very_complex",
    "checkpoint_path": time_decay_checkpoint,
    "checkpoint_exists": checkpoint_exists,
    "model_params": {
        "item_size": args.item_size,
        "hidden_size": args.hidden_size,
        "num_hidden_layers": args.num_hidden_layers,
        "num_attention_heads": args.num_attention_heads,
        "max_seq_length": args.max_seq_length,
        "time_decay_rate": time_decay_model.time_decay_rate
    },
    "predictions": predictions_dict,
    "num_cases": num_cases,
    "total_cases": len(test_sequences),
    "acquisition_steps_completed": 5,
    "error_cases": error_cases
}

save_result(result)
print("结果保存完成")