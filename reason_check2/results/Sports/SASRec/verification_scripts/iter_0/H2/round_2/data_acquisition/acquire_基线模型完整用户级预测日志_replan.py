# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_2/data_acquisition/acquired_基线模型完整用户级预测日志_replan.json"

PREV_ACQUIRED_FILES = {
    "时间衰减模型预测日志文件": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_2/data_acquisition/acquired_时间衰减模型完整用户级预测日志.json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os
import sys
import copy
import torch
import numpy as np
from torch.utils.data import DataLoader, SequentialSampler

# 模型相关导入
sys.path.append('/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4')
from models import SASRec
from modules import Encoder
from datasets import SRDataset
from utils import get_user_seqs, generate_rating_matrix_test

# 配置参数
args = type('Args', (), {
    'data_name': 'Sports_and_Outdoors',
    'backbone': 'SASRec',
    'ckp': 0,
    'num_split': 6,
    'hidden_size': 64,
    'lr': 0.001,
    'batch_size': 1024,
    'epochs': 100,
    'no_cuda': False,
    'log_freq': 1,
    'seed': 42,
    'weight_decay': 0.0,
    'adam_beta1': 0.9,
    'adam_beta2': 0.999,
    'gpu_id': 5,
    'N': 200,
    'M': 10,
    'neg_sampler': 'DNS',
    'loss_type': 'InfoNCE',
    'temperature': 0.1,
    'tau': 0.1,
    'margin': 1.0,
    'CL_type': 'Radical',
    'start_epoch': 30,
    'K': 0.05,
    'hidden_dropout_prob': 0.5,
    'attention_probs_dropout_prob': 0.5,
    'num_hidden_layers': 2,
    'num_attention_heads': 2,
    'max_seq_length': 50,
    'hidden_act': 'gelu',
    'initializer_range': 0.02,
    'item_size': 12103,
    'data_dir': '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data',
    'checkpoint_path': '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780486681.5060356.pt'
})()

# 输出文件路径
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_2/data_acquisition/acquired_基线模型完整用户级预测日志.json"

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


def load_model(args):
    """加载 SASRec 模型"""
    model = SASRec(args)
    model.to('cuda' if not args.no_cuda else 'cpu')
    
    # 加载 checkpoint
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint)
    
    model.eval()
    return model

def get_user_predictions(model, user_seq, args):
    """获取所有用户的完整预测日志"""
    device = 'cuda' if not args.no_cuda else 'cpu'
    prediction_logs = []
    
    # 生成测试 rating 矩阵
    num_users = len(user_seq)
    num_items = args.item_size
    rating_matrix = generate_rating_matrix_test(user_seq, num_users, num_items)
    
    for user_id, seq in enumerate(user_seq):
        if len(seq) < 2:
            continue
            
        # 准备输入序列
        input_ids = seq[:-1]  # 历史序列
        target_id = seq[-1]   # 目标物品
        
        # 填充到 max_seq_length
        padded_history = input_ids[-args.max_seq_length:]
        padding_length = args.max_seq_length - len(p padded_history)
        padded_history = [0] * padding_length + padded_history
        
        # 转换为 tensor
        input_tensor = torch.tensor([p padded_history], dtype=torch.long, device=device)
        
        # 模型预测
        with torch.no_grad():
            sequence_output = model.finetune(input_tensor)
            # 获取最后一个位置的隐藏状态
            last_hidden_state = sequence_output[0, -1, :]  # [hidden_size]
            # 与 item embeddings 做点积获取分数
            item_embeddings = model.item_embeddings.weight  # [item_size, hidden_size]
            scores = torch.matmul(last_hidden_state, item_embeddings.T)  # [item_size]
            scores = scores.cpu().numpy()
        
        # 获取 top-20 预测
        scores[target_id] = -np.inf  # 排除目标物品
        top_indices = np.argsort(scores)[::-1][:20]
        
        prediction_logs.append({
            'user_id': user_id + 1,  # 1-based indexing
            'history_ids': input_ids,
            'target_id': target_id,
            'predictions_ids': top_indices.tolist(),
            'target_rank': np.where(np.argsort(scores)[::-1] == target_id)[0][0] + 1 if target_id in np.argsort(scores)[::-1] else -1
        })
    
    return prediction_logs

def main():
    result_dict = {
        'success': True,
        'data_name': '基线模型完整用户级预测日志',
        'data_type': 'prediction_logs',
        'total_users': 0,
        'prediction_logs': [],
        'model_info': {
            'backbone': args.backbone,
            'hidden_size': args.hidden_size,
            'num_hidden_layers': args.num_hidden_layers,
            'max_seq_length': args.max_seq_length,
            'item_size': args.item_size
        },
        'acquisition_steps_completed': []
    }
    
    try:
        # 步骤 1: 加载用户序列
        user_seq_file = os.path.join(args.data_dir, f'{args.data_name}_test.txt')
        user_seq = get_user_seqs(user_seq_file)
        result_dict['total_users'] = len(user_seq)
        result_dict['acquisition_steps_completed'].append('用户序列加载完成')
        
        # 步骤 2: 加载模型
        model = load_model(args)
        result_dict['acquisition_steps_completed'].append('模型加载完成')
        
        # 步骤 3: 获取预测日志
        prediction_logs = get_user_predictions(model, user_seq, args)
        result_dict['prediction_logs'] = prediction_logs
        result_dict['acquisition_steps_completed'].append('预测日志获取完成')
        
        # 保存结果
        save_result(result_dict)
        
    except Exception as e:
        result_dict['success'] = False
        result_dict['error_message'] = str(e)
        result_dict['acquisition_steps_completed'].append(f'错误: {str(e)}')
        save_result(result_dict)

if __name__ == '__main__':
    main()