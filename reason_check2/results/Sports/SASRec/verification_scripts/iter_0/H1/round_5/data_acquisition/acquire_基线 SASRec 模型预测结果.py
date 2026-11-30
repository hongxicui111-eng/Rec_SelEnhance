# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/acquired_基线 SASRec 模型预测结果.json"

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
import importlib.util

# 加载已获取的数据
data = json.load(open(DATA_FILE))

# 从 wrong_text_cases_sample 加载测试用例
wrong_text_cases_sample = data['wrong_text_cases_sample']
wrong_text_cases_count = data['wrong_text_cases_count']

# 获取模型信息
model_info = data['_model_info']
recmodel_dir = model_info['recmodel_dir']

# 模型源码路径
models_file = os.path.join(recmodel_dir, 'models.py')
modules_file = os.path.join(recmodel_dir, 'modules.py')

# 架构参数 (必须与 checkpoint 一致)
item_size = 12103
hidden_size = 64
num_hidden_layers = 2
num_attention_heads = 2
max_seq_length = 50
hidden_dropout_prob = 0.5
attention_probs_dropout_prob = 0.5
hidden_act = 'gelu'
initializer_range = 0.02

# 动态加载模块
# 先加载 modules.py
spec_modules = importlib.util.spec_from_file_location("modules", modules_file)
modules = importlib.util.module_from_spec(spec_modules)
sys.modules['modules'] = modules
spec_modules.loader.exec_module(modules)

# 再加载 models.py (依赖 modules)
spec_models = importlib.util.spec_from_file_location("models", models_file)
models_module = importlib.util.module_from_spec(spec_models)
spec_models.loader.exec_module(models_module)

# 获取 SASRec 类
SASRec = models_module.SASRec

# 创建参数对象
class Args:
    pass

args = Args()
args.item_size = item_size
args.hidden_size = hidden_size
args.num_hidden_layers = num_hidden_layers
args.num_attention_heads = num_attention_heads
args.max_seq_length = max_seq_length
args.hidden_dropout_prob = hidden_dropout_prob
args.attention_probs_dropout_prob = attention_probs_dropout_prob
args.hidden_act = hidden_act
args.initializer_range = initializer_range
args.backbone = 'SASRec'

# 步骤 1 & 2: 加载模型源码并构建模型实例
model = SASRec(args)

# 步骤 3: 加载 checkpoint
checkpoint_path = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780486681.5060356.pt'
checkpoint = torch.load(checkpoint_path, map_location='cpu')
model.load_state_dict(checkpoint)
model.eval()

# 步骤 4: 准备测试输入
# 从 wrong_text_cases_sample 提取 history_ids
test_inputs = []
for case in wrong_text_cases_sample:
    history_ids = case['history_ids']
    test_inputs.append(history_ids)

# 转换为张量 (padding 到相同长度)
max_len = max(len(seq) for seq in test_inputs)
max_len = min(max_len, max_seq_length)  # 不超过模型最大序列长度

input_tensor = torch.zeros(len(test_inputs), max_len, dtype=torch.long)
for i, seq in enumerate(test_inputs):
    seq_truncated = seq[:max_len]
    for j, item_id in enumerate(seq_truncated):
        input_tensor[i, j] = item_id

# 步骤 5: 运行推理并提取预测
with torch.no_grad():
    output = model.finetune(input_tensor)
    
    # 处理输出
    if len(output.shape) == 3:
        last_logits = output[:, -1, :]  # 取最后一个位置的 logits
    else:
        last_logits = output
    
    # Top-K 预测 (K=20, 与 wrong_text_cases 中的 predictions_ids 长度一致)
    K = 20
    top_k_values, top_k_indices = torch.topk(last_logits, K, dim=-1)
    predictions = top_k_indices.tolist()

# 构建结果
result = {
    'success': True,
    'data_name': '基线 SASRec 模型预测结果',
    'data_type': 'model_internal',
    'predictions': predictions,
    'num_cases': len(wrong_text_cases_sample),
    'total_cases': wrong_text_cases_count,
    'model_params': {
        'item_size': item_size,
        'hidden_size': hidden_size,
        'num_hidden_layers': num_hidden_layers,
        'num_attention_heads': num_attention_heads,
        'max_seq_length': max_seq_length,
        'hidden_dropout_prob': hidden_dropout_prob,
        'attention_probs_dropout_prob': attention_probs_dropout_prob,
        'hidden_act': hidden_act,
        'initializer_range': initializer_range
    },
    'checkpoint_path': checkpoint_path,
    'input_tensor_shape': list(input_tensor.shape),
    'output_shape': list(output.shape)
}

# 保存结果
save_result(result)