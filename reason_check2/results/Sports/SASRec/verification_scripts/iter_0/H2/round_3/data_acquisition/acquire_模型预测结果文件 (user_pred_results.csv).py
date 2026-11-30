# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_3/data_acquisition/acquired_模型预测结果文件 (user_pred_results.csv).json"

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
import csv
import importlib.util

# 加载预序列化数据
data = json.load(open(DATA_FILE))
_model_info = data['_model_info']

# 提取路径信息
project_root = _model_info['project_root']
recmodel_dir = _model_info['recmodel_dir']
data_dir = _model_info['data_dir']
checkpoint_path = _model_info['checkpoint']
model_file_path = _model_info['model_file']
modules_file_path = _model_info['modules_file']

# 模型架构参数 (必须与 checkpoint 一致)
class ModelArgs:
    def __init__(self):
        self.item_size = 12103
        self.hidden_size = 64
        self.num_hidden_layers = 2
        self.num_attention_heads = 2
        self.max_seq_length = 50
        self.hidden_dropout_prob = 0.5
        self.attention_probs_dropout_prob = 0.5
        self.hidden_act = 'gelu'
        self.initializer_range = 0.02
        self.backbone = 'SASRec'
        self.data_name = 'Sports_and_Outdoors'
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
        self.neg_sampler = 'DNS'
        self.loss_type = 'InfoNCE'
        self.temperature = 0.1
        self.tau = 0.1
        self.margin = 1.0
        self.CL_type = 'Radical'
        self.start_epoch = 30
        self.K = 0.05

args = ModelArgs()

# 动态加载 modules.py
spec_modules = importlib.util.spec_from_file_location("modules", modules_file_path)
modules = importlib.util.module_from_spec(spec_modules)
spec_modules.loader.exec_module(modules)

# 动态加载 models.py
spec_models = importlib.util.spec_from_file_location("models", model_file_path)
models = importlib.util.module_from_spec(spec_models)
sys.modules['modules'] = modules  # 确保 models.py 能导入 modules
spec_models.loader.exec_module(models)

# 步骤 1: 加载模型架构 - 初始化 SASRec 模型实例
SASRecModel = models.SASRec
model_instance = SASRecModel(args)

# 步骤 2: 加载 checkpoint 权重
checkpoint = torch.load(checkpoint_path, map_location='cpu')
state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint

# 加载权重到模型
model_instance.load_state_dict(state_dict)
model_instance.eval()
loaded_model = model_instance

# 步骤 3: 加载测试数据 - 解析 Sports_and_Outdoors_test.txt
test_data_path = os.path.join(data_dir, 'Sports_and_Outdoors_test.txt')
test_data = []

with open(test_data_path, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            # 最后一列是 timestamp, 倒数第二列是 target, 前面是 history
            user_id = int(parts[0])
            history_ids = [int(x) for x in parts[1:-2]]
            target_id = int(parts[-2])
            timestamp = int(parts[-1])
            test_data.append({
                'user_id': user_id,
                'history_ids': history_ids,
                'target_id': target_id,
                'timestamp': timestamp
            })

# 步骤 4: 运行推理并提取预测
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
loaded_model.to(device)

prediction_results = []

for user_record in test_data:
    user_id = user_record['user_id']
    history_ids = user_record['history_ids']
    target_id = user_record['target_id']
    
    # 准备输入序列 (修正: 确保总长度不超过 max_seq_length)
    # position_embeddings 维度为 [50, 64], 索引范围 0-49
    # 因此 input_ids 长度不能超过 50
    if len(history_ids) >= args.max_seq_length:
        # 截断 history_ids 到 max_seq_length-1, 留出 1 个位置给 [0]
        input_ids = history_ids[-(args.max_seq_length-1):]
        input_ids = [0] + input_ids
    else:
        input_ids = [0] + history_ids
    
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    
    # 运行前向传播获取预测 - 使用 finetune 方法
    with torch.no_grad():
        # 使用 finetune 方法获取 sequence_output
        sequence_output = loaded_model.finetune(input_tensor)
        
        # 获取最后一个位置的表示用于预测
        last_emb = sequence_output[:, -1, :]
        
        # 计算所有物品的分数
        item_embeddings = loaded_model.item_embeddings.weight
        scores = torch.matmul(last_emb, item_embeddings.t())
        
        # 获取 top-K 预测 (K=20)
        topk_scores, topk_indices = torch.topk(scores, 20, dim=-1)
        
        predictions_ids = topk_indices[0].cpu().tolist()
        scores_list = topk_scores[0].cpu().tolist()
        
        # 计算 target 的 rank
        all_scores = scores[0].cpu().tolist()
        # 边界检查: target_id 可能超出 item_size 范围
        if target_id < len(all_scores):
            target_score = all_scores[target_id]
            sorted_scores = sorted(all_scores, reverse=True)
            target_rank = sorted_scores.index(target_score) + 1 if target_score in sorted_scores else -1
        else:
            target_rank = -1
    
    prediction_results.append({
        'user_id': user_id,
        'history_length': len(history_ids),
        'predictions_ids': predictions_ids,
        'target_id': target_id,
        'target_rank': target_rank,
        'scores': scores_list
    })

# 步骤 5: 保存预测结果为 CSV
output_csv_path = OUTPUT_FILE.replace('.json', '.csv')

with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
    fieldnames = ['user_id', 'history_length', 'predictions_ids', 'target_id', 'target_rank', 'scores']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    
    for record in prediction_results:
        row = {
            'user_id': record['user_id'],
            'history_length': record['history_length'],
            'predictions_ids': str(record['predictions_ids']),
            'target_id': record['target_id'],
            'target_rank': record['target_rank'],
            'scores': str(record['scores'])
        }
        writer.writerow(row)

# 保存结果元数据
result_dict = {
    'success': True,
    'data_name': '模型预测结果文件 (user_pred_results.csv)',
    'data_type': 'model_internal',
    'output_file': output_csv_path,
    'total_users': len(prediction_results),
    'model_params': {
        'item_size': args.item_size,
        'hidden_size': args.hidden_size,
        'num_hidden_layers': args.num_hidden_layers,
        'max_seq_length': args.max_seq_length
    },
    'checkpoint_path': checkpoint_path,
    'test_data_path': test_data_path
}

save_result(result_dict)