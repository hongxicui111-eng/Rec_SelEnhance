# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_2/data_acquisition/acquired_modified_predictions.json.json"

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
import sys
import importlib.util

# 添加模型目录到路径
project_root = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4'
sys.path.insert(0, project_root)

# 加载已获取的数据
data = json.load(open(DATA_FILE))
model_info = data.get('_model_info', {})

def save_result(result):
    OUTPUT_FILE = 'modified_predictions.json'
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

# 步骤 1: 确认修改模型 checkpoint 存在
modified_checkpoint_path = PREV_ACQUIRED_FILES.get('modified_model_checkpoint')
if modified_checkpoint_path is None:
    # 使用模型信息中的 checkpoint 路径作为备选
    modified_checkpoint_path = model_info.get('checkpoint_path', '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780486681.5060356.pt')

# 验证 checkpoint 文件存在
if not os.path.exists(modified_checkpoint_path):
    result = {
        "success": False,
        "reason": f"修改模型 checkpoint 文件不存在:{modified_checkpoint_path}"
    }
    save_result(result)
    exit()

# 步骤 2: 加载修改模型
# 动态导入模型模块
models_path = os.path.join(project_root, 'models.py')
modules_path = os.path.join(project_root, 'modules.py')

spec_models = importlib.util.spec_from_file_location("models", models_path)
models_module = importlib.util.module_from_spec(spec_models)
spec_models.loader.exec_module(models_module)

spec_modules = importlib.util.spec_from_file_location("modules", modules_path)
modules_module = importlib.util.module_from_spec(spec_modules)
spec_modules.loader.exec_module(modules_module)

# 创建模型参数类 (必须与 checkpoint 一致)
class Args:
    item_size = 12103
    hidden_size = 64
    num_hidden_layers = 2
    num_attention_heads = 2
    max_seq_length = 50
    hidden_dropout_prob = 0.5
    attention_probs_dropout_prob = 0.5
    hidden_act = 'gelu'
    initializer_range = 0.02

args = Args()

# 实例化模型
model = models_module.SASRec(args)

# 加载 checkpoint
checkpoint = torch.load(modified_checkpoint_path, map_location='cpu')
if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
    state_dict = checkpoint['model_state_dict']
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.eval()

# 步骤 3: 运行模型推理
# 确定数据目录
data_dir = model_info.get('data_dir', '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data')
test_data_path = os.path.join(data_dir, 'Sports_and_Outdoors_test.txt')

# 检查测试数据文件是否存在
if not os.path.exists(test_data_path):
    result = {
        "success": False,
        "reason": f"测试数据文件不存在:{test_data_path}"
    }
    save_result(result)
    exit()

test_sequences = []
with open(test_data_path, 'r') as f:
    for line in f:
        items = line.strip().split('\t')
        # 根据样本分析:第一列是 user_id, 中间是历史物品序列,最后是时间戳
        # 跳过 user_id (items[0]), 排除时间戳 (items[-1])
        if len(items) < 3:
            continue
        sequence = [int(x) for x in items[1:-1]]
        test_sequences.append(sequence)

# 运行推理
predictions = []
device = next(model.parameters()).device

for sequence in test_sequences:
    # 准备输入 - 需要填充到 max_seq_length
    if len(sequence) > args.max_seq_length:
        sequence = sequence[-args.max_seq_length:]
    input_ids = torch.tensor([sequence], dtype=torch.long, device=device)
    
    # 运行模型 - finetune 返回 [batch_size, seq_length, hidden_size]
    output = model.finetune(input_ids)
    
    # 获取最后一个位置的输出 (预测下一个物品)
    last_output = output[:, -1, :]  # [1, hidden_size]
    
    # 与 item embeddings 做点积得到 scores [1, item_size]
    scores = torch.matmul(last_output, model.item_embeddings.weight.t())
    
    # 获取 Top-N 预测 (N=20)
    _, topk_indices = torch.topk(scores[0], 20)
    pred_ids = topk_indices.tolist()
    predictions.append(pred_ids)

# 步骤 4: 保存预测结果
result = {
    "success": True,
    "predictions": predictions,
    "num_users": len(predictions),
    "checkpoint_path": modified_checkpoint_path
}
save_result(result)