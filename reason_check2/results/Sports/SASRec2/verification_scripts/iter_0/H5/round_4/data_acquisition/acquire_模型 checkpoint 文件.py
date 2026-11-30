# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H5/round_4/data_acquisition/acquired_模型 checkpoint 文件.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import torch
import os

# 加载 DATA_FILE 获取 _model_info
data = json.load(open(DATA_FILE))
model_info = data['_model_info']

# 步骤 1: 确认 checkpoint 路径
# 从 _model_info 中提取 checkpoint 文件路径
checkpoint_path = model_info['checkpoint']

# 步骤 2: 加载 checkpoint 文件
# 使用 torch.load 加载 .pt 文件,获取 state_dict
state_dict = torch.load(checkpoint_path)

# 构建结果字典
result = {
    "checkpoint_path": checkpoint_path,
    "state_dict_loaded": True,
    "state_dict_keys": list(state_dict.keys()),
    "num_parameters": sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor)),
    "success": True
}

# 保存结果
save_result(result)