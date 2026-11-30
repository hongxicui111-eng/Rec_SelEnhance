# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_2/data_acquisition/acquired_baseline_predictions.json_replan.json"

PREV_ACQUIRED_FILES = {
    "个案级别配对排名数据 (user_id, target_id, baseline_rank, modified_rank, rank_improvement)": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_2/data_acquisition/acquired_个案级别配对排名数据 (基线模型排名).json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json, os, sys
import torch
import torch.nn as nn
import importlib.util

# 加载已获取的模型信息
data = json.load(open(DATA_FILE))
model_info = data['_model_info']

# 提取关键路径
checkpoint_path = model_info['checkpoint']
data_dir = model_info['data_dir']
modules_file = model_info['modules_file']
models_file = model_info['model_file']
test_data_path = os.path.join(data_dir, 'Sports_and_Outdoors_test.txt')

# 动态加载模型模块 - 关键修正:先将 modules 注册到 sys.modules
spec_modules = importlib.util.spec_from_file_location("modules", modules_file)
modules = importlib.util.module_from_spec(spec_modules)
sys.modules["modules"] = modules  # 注册到 sys.modules,这样 models.py 中的 from modules import * 才能找到
spec_modules.loader.exec_module(modules)

spec_models = importlib.util.spec_from_file_location("models", models_file)
models = importlib.util.module_from_spec(spec_models)
sys.modules["models"] = modules  # 也注册 models
spec_models.loader.exec_module(models)

SASRec = models.SASRec

# 初始化模型参数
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
    backbone = 'SASRec'

args = Args()
model = SASRec(args)

# 加载 checkpoint
checkpoint = torch.load(checkpoint_path, map_location='cpu')
model.load_state_dict(checkpoint)
model.eval()

# 解析测试数据
test_data = []
with open(test_data_path, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if not parts:
            continue
        user_id = int(parts[0])
        # 最后一列是时间戳,倒数第二列是 target_id,前面的是 history_ids
        target_id = int(parts[-2])
        history_ids = [int(x) for x in parts[1:-2]]
        
        # 处理序列长度
        if len(history_ids) > args.max_seq_length:
            history_ids = history_ids[-args.max_seq_length:]
        else:
            padding = [0] * (args.max_seq_length - len(history_ids))
            history_ids = padding + history_ids
        
        test_data.append({
            'user_id': user_id,
            'history_ids': history_ids,
            'target_id': target_id
        })

# 运行推理并获取预测结果
predictions_results = []

for user_data in test_data:
    input_ids = torch.tensor([user_data['history_ids']], dtype=torch.long)
    with torch.no_grad():
        # finetune 返回 sequence_output: [batch, seq_len, hidden_size]
        sequence_output = model.finetune(input_ids)
        
        # 取最后一个位置的隐藏状态
        last_hidden = sequence_output[:, -1, :]
        
        # 计算 logits: last_hidden @ item_embeddings.weight.T
        logits = last_hidden @ model.item_embeddings.weight.t()
        
        # 取 topk
        topk = torch.topk(logits, k=20, dim=-1)
        predictions_ids = topk.indices.squeeze(0).tolist()
        
        predictions_results.append({
            'user_id': user_data['user_id'],
            'predictions_ids': predictions_ids,
            'target_id': user_data['target_id']
        })

# 保存结果
save_result({
    'success': True,
    'data': predictions_results
})