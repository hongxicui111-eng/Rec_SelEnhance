# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_1/data_acquisition/acquired_Full Test Set Prediction Results (including hits).json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os
import sys
import torch
import torch.nn as nn

# 添加模型源码路径
sys.path.insert(0, '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4')
from models import SASRec

def create_args():
    """创建模型参数"""
    class Args:
        def __init__(self):
            self.item_size = 12103
            self.hidden_size = 64
            self.max_seq_length = 50
            self.hidden_dropout_prob = 0.5
            self.attention_probs_dropout_prob = 0.5
            self.num_hidden_layers = 2
            self.num_attention_heads = 2
            self.hidden_act = 'gelu'
            self.initializer_range = 0.02
            self.type_vocab_size = 2
            self.vocab_size = 12103
    return Args()

def load_model(args, checkpoint_path):
    """加载 SASRec 模型"""
    model = SASRec(args)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    # 处理 checkpoint 可能包含的额外键
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            checkpoint = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            checkpoint = checkpoint['state_dict']
    model.load_state_dict(checkpoint)
    model.eval()
    return model

def prepare_input(history_ids, max_seq_length):
    """准备输入序列"""
    # 截取最大序列长度
    if len(history_ids) > max_seq_length:
        history_ids = history_ids[-max_seq_length:]
    # 转换为 tensor
    input_ids = torch.tensor([history_ids], dtype=torch.long)
    return input_ids

def get_predictions(model, input_ids, topk=20):
    """获取模型预测"""
    # 使用 finetune 方法获取序列编码
    sequence_output = model.finetune(input_ids)
    # 获取最后一个位置的表示 (用户表示)
    user_emb = sequence_output[:, -1, :]
    # 与所有物品嵌入计算相似度
    item_embeddings = model.item_embeddings.weight
    scores = torch.matmul(user_emb, item_embeddings.t())
    # 获取 topk 预测
    _, indices = torch.topk(scores, topk, dim=-1)
    predictions = indices[0].tolist()
    return predictions

def main():
    # 加载数据
    DATA_FILE = '/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_1/data_acquisition/data.json'
    OUTPUT_FILE = '/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_1/data_acquisition/p prediction_results.json'
    CHECKPOINT_PATH = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780494018.0274806.pt'
    
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        result = {
            "success": False,
            "error": f"Failed to load data: {str(e)}",
            "results": []
        }
        save_result(OUTPUT_FILE, result)
        return
    
    # 获取必要的数据
    wrong_text_cases = data.get('wrong_text_cases_sample', [])
    item_text_map = data.get('item_text_map', {})
    
    # 创建参数并加载模型
    args = create_args()
    try:
        model = load_model(args, CHECKPOINT_PATH)
    except Exception as e:
        result = {
            "success": False,
            "error": f"Failed to load model: {str(e)}",
            "results": []
        }
        save_result(OUTPUT_FILE, result)
        return
    
    # 处理每个错误案例
    results = []
    for case in wrong_text_cases:
        user_id = case.get('user_id', 0)
        history_ids = case.get('history_ids', [])
        target_id = case.get('target_id', 0)
        target_text = case.get('target_text', '')
        
        # 准备输入
        input_ids = prepare_input(history_ids, args.max_seq_length)
        
        # 获取预测
        try:
            predictions_ids = get_predictions(model, input_ids, topk=20)
        except Exception as e:
            predictions_ids = []
        
        # 映射到文本
        predictions_text = [item_text_map.get(str(pid), f"Item {pid}") for pid in predictions_ids]
        
        results.append({
            "user_id": user_id,
            "history_ids": history_ids,
            "history_text": case.get('history_text', []),
            "target_id": target_id,
            "target_text": target_text,
            "predictions_ids": predictions_ids,
            "predictions_text": predictions_text,
            "target_rank": case.get('target_rank', -1)
        })
    
    # 保存结果
    result = {
        "success": True,
        "total_cases": len(results),
        "results": results
    }
    save_result(OUTPUT_FILE, result)

if __name__ == '__main__':
    main()