# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_2/data_acquisition/acquired_时间衰减模型完整用户级预测日志.json"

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
import importlib.util
from collections import OrderedDict

# 加载已序列化数据
data = json.load(open(DATA_FILE))

# 从 _model_info 获取路径信息
model_info = data['_model_info']
project_root = model_info['project_root']
recmodel_dir = model_info['recmodel_dir']
data_dir = model_info['data_dir']
checkpoint_path = model_info['checkpoint']
model_file_path = model_info['model_file']
modules_file_path = model_info['modules_file']

# 加载 item_text_map (已截断)
item_text_map = data['item_text_map']

# Step 1: 确认时间衰减模型存在
# 检查 checkpoint 文件是否存在
checkpoint_exists = os.path.exists(checkpoint_path)
print(f"Checkpoint exists: {checkpoint_exists}")
print(f"Checkpoint path: {checkpoint_path}")

if not checkpoint_exists:
    result = {
        "success": False,
        "error": "Checkpoint file not found",
        "checkpoint_path": checkpoint_path
    }
    save_result(result)
    sys.exit(0)

# Step 2: 加载时间衰减模型
# 动态加载 modules.py 和 models.py - 必须先加载 modules 并注册到 sys.modules
def load_module_from_file(file_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    # 将模块注册到 sys.modules,以便其他模块可以导入它
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

# 先加载 modules,再加载 models (models 依赖 modules)
modules = load_module_from_file(modules_file_path, "modules")
models = load_module_from_file(model_file_path, "models")

# 定义模型参数 (必须与 checkpoint 一致)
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

# 创建 SASRec 模型实例
model = models.SASRec(args)

# 加载 checkpoint
checkpoint = torch.load(checkpoint_path, map_location='cpu')
print(f"Checkpoint keys: {checkpoint.keys()}")

# 提取 model_state_dict
if 'model_state_dict' in checkpoint:
    state_dict = checkpoint['model_state_dict']
elif 'state_dict' in checkpoint:
    state_dict = checkpoint['state_dict']
else:
    # 尝试直接作为 state_dict
    state_dict = checkpoint

# 清理 state_dict (移除可能的 module. 前缀)
new_state_dict = OrderedDict()
for k, v in state_dict.items():
    name = k.replace('module.', '')
    new_state_dict[name] = v

# 加载权重
model.load_state_dict(new_state_dict, strict=False)
print(f"Model loaded successfully")

# 设置模型为评估模式
model.eval()

# Step 3: 加载测试数据
# 解析 Sports_and_Outdoors_test.txt
test_data_path = os.path.join(data_dir, "Sports_and_Outdoors_test.txt")
print(f"Loading test data from: {test_data_path}")

test_sequences = []
with open(test_data_path, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 2:
            continue
        user_id = int(parts[0])
        # 历史序列: 从索引 1 到倒数第二个 (最后一个通常是时间戳)
        history_ids = [int(x) for x in parts[1:-1]]
        # 目标物品是历史序列的最后一个
        target_id = history_ids[-1] if history_ids else 0
        # 历史序列去掉最后一个作为输入
        input_ids = history_ids[:-1] if len(history_ids) > 1 else history_ids
        test_sequences.append({
            "user_id": user_id,
            "input_ids": input_ids,
            "target_id": target_id,
            "full_history": history_ids
        })

print(f"Loaded {len(test_sequences)} test sequences")

# Step 4: 运行推理
# 运行推理
all_predictions = []
device = torch.device('cpu')
model.to(device)

for seq_data in test_sequences:
    input_ids = seq_data['input_ids']
    if len(input_ids) == 0:
        continue
    
    # 填充到 max_seq_length
    seq_length = min(len(input_ids), args.max_seq_length)
    input_tensor = torch.tensor(input_ids[-seq_length:], dtype=torch.long).unsqueeze(0).to(device)
    
    # 运行 forward
    with torch.no_grad():
        # 使用 finetune 方法
        output = model.finetune(input_tensor)
    
    # 获取 logits (通过 item_embeddings 投影)
    if output.dim() == 3:
        last_pos_output = output[:, -1, :]
    else:
        last_pos_output = output
    # 计算所有物品的分数
    scores = torch.matmul(last_pos_output, model.item_embeddings.weight.T)
    
    # 获取 Top-N 预测
    topk_scores, topk_indices = torch.topk(scores, 20, dim=-1)
    predictions_ids = topk_indices[0].tolist()
    
    all_predictions.append({
        "user_id": seq_data['user_id'],
        "input_ids": seq_data['input_ids'],
        "target_id": seq_data['target_id'],
        "predictions_ids": predictions_ids,
        "scores": topk_scores[0].tolist()
    })

print(f"Generated predictions for {len(all_predictions)} users")

# Step 5: 提取并格式化预测日志
# 结合 item_text_map 生成完整日志
prediction_logs = []

for pred in all_predictions:
    user_id = pred['user_id']
    history_ids = pred['input_ids']
    target_id = pred['target_id']
    predictions_ids = pred['predictions_ids']
    
    # 计算 target_rank
    try:
        if target_id in predictions_ids:
            target_rank = predictions_ids.index(target_id) + 1
        else:
            target_rank = -1
    except:
        target_rank = -1
    
    # 获取文本信息
    history_text = [item_text_map.get(str(id), {}).get('title', '') for id in history_ids]
    target_text = item_text_map.get(str(target_id), {}).get('title', '')
    predictions_text = [item_text_map.get(str(id), {}).get('title', '') for id in predictions_ids]
    
    log_entry = {
        "user_id": user_id,
        "history_ids": history_ids,
        "history_text": history_text,
        "target_id": target_id,
        "target_text": target_text,
        "predictions_ids": predictions_ids,
        "predictions_text": predictions_text,
        "target_rank": target_rank
    }
    prediction_logs.append(log_entry)

print(f"Formatted {len(prediction_logs)} prediction logs")

# Step 6: 保存预测日志
result = {
    "success": True,
    "data_name": "时间衰减模型完整用户级预测日志",
    "data_type": "model_internal",
    "total_users": len(prediction_logs),
    "prediction_logs": prediction_logs,
    "model_info": {
        "checkpoint_path": checkpoint_path,
        "item_size": args.item_size,
        "hidden_size": args.hidden_size,
        "num_hidden_layers": args.num_hidden_layers
    },
    "acquisition_steps_completed": 6
}

save_result(result)
print("Prediction logs saved successfully")