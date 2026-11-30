# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H4/round_1/data_acquisition/acquired_SASRec Model Checkpoint (Item Embedding Weights).json"

PREV_ACQUIRED_FILES = {}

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
import torch.nn.functional as F
import numpy as np
import math
import sys
import copy

# 添加模型源码路径到 sys.path
sys.path.insert(0, '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4')

# ============================================
# 定义 modules.py 中的必要类 (基于提供的源码)
# ============================================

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
        output = self.LayerNorm(input_tensor + intermediate_output)
        output = self.dropout(output)
        return output

class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = SelfAttention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        output = self.intermediate(attention_output)
        return output

class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask):
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
        return hidden_states

# ============================================
# 定义 SASRec 模型类 (基于提供的 models.py 源码)
# ============================================

class SASRec(nn.Module):
    def __init__(self, args):
        super(SASRec, self).__init__()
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

    def get_attention_mask(self, sequence):
        attention_mask = (sequence > 0).float()
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        attention_mask = attention_mask.repeat(1, sequence.size(1), 1, 1)
        attention_mask = (1.0 - attention_mask) * -10000.0
        return attention_mask

    def finetune(self, input_ids):
        sequence_emb = self.add_position_embedding(input_ids)
        attention_mask = self.get_attention_mask(input_ids)
        sequence_output = self.item_encoder(sequence_emb, attention_mask)
        return sequence_output

# ============================================
# Step 1: Verify Checkpoint File Integrity
# ============================================

checkpoint_path = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780494018.0274806.pt'

file_exists = os.path.exists(checkpoint_path)
if not file_exists:
    raise FileNotFoundError(f"Checkpoint file not found at {checkpoint_path}")

checkpoint_data = torch.load(checkpoint_path, map_location='cpu')
is_valid_state_dict = isinstance(checkpoint_data, dict)
if not is_valid_state_dict:
    raise ValueError("Checkpoint is not a valid state_dict")

file_integrity_confirmed = file_exists and is_valid_state_dict

# ============================================
# Step 2: Reconstruct Model Architecture
# ============================================

class Args:
    pass

args = Args()
args.item_size = 12103
args.hidden_size = 64
args.num_hidden_layers = 2
args.num_attention_heads = 2
args.max_seq_length = 50
args.hidden_dropout_prob = 0.5
args.attention_probs_dropout_prob = 0.5
args.hidden_act = 'gelu'
args.initializer_range = 0.02

model_instance = SASRec(args)

# ============================================
# Step 3: Load Checkpoint State Dict
# ============================================

if isinstance(checkpoint_data, dict):
    if 'model_state_dict' in checkpoint_data:
        state_dict = checkpoint_data['model_state_dict']
    else:
        state_dict = checkpoint_data
else:
    state_dict = checkpoint_data

model_instance.load_state_dict(state_dict)
model_with_weights = model_instance

# ============================================
# Step 4: Extract Item Embedding Tensor
# ============================================

item_embeddings_weight = model_with_weights.item_embeddings.weight
item_embeddings_tensor = item_embeddings_weight.detach().cpu()

expected_shape = (12103, 64)
actual_shape = tuple(item_embeddings_tensor.shape)
if actual_shape != expected_shape:
    raise ValueError(f"Embedding shape mismatch: expected {expected_shape}, got {actual_shape}")

# ============================================
# Step 5: Serialize Embeddings for Analysis
# ============================================

embeddings_numpy = item_embeddings_tensor.numpy()

embedding_file_path = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/item_embeddings.npy'
np.save(embedding_file_path, embeddings_numpy)

# ============================================
# 保存最终结果
# ============================================

result = {
    "success": True,
    "step_results": {
        "verify_checkpoint_integrity": {
            "file_exists": file_exists,
            "is_valid_state_dict": is_valid_state_dict,
            "file_integrity_confirmed": file_integrity_confirmed
        },
        "reconstruct_model_architecture": {
            "model_type": "SASRec",
            "item_size": args.item_size,
            "hidden_size": args.hidden_size,
            "num_hidden_layers": args.num_hidden_layers,
            "num_attention_heads": args.num_attention_heads,
            "max_seq_length": args.max_seq_length
        },
        "load_checkpoint_state_dict": {
            "state_dict_loaded": True,
            "checkpoint_path": checkpoint_path
        },
        "extract_item_embedding_tensor": {
            "tensor_shape": actual_shape,
            "device": "cpu",
            "detached": True
        },
        "serialize_embeddings": {
            "file_path": embedding_file_path,
            "format": "numpy.npy",
            "array_shape": embeddings_numpy.shape,
            "dtype": str(embeddings_numpy.dtype)
        }
    },
    "embedding_info": {
        "num_items": 12103,
        "embedding_dim": 64,
        "total_parameters": 12103 * 64,
        "file_saved": embedding_file_path
    },
    "data_name": "SASRec Model Checkpoint (Item Embedding Weights)",
    "data_type": "mixed",
    "acquisition_complete": True
}

save_result(result)