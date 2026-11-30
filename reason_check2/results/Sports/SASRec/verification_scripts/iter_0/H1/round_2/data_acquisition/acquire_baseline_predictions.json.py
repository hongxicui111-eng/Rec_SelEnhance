# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_2/data_acquisition/acquired_baseline_predictions.json.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json, os, sys, torch, torch.nn as nn
sys.path.insert(0, '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4')
from modules import LayerNorm, SelfAttention, Intermediate, Encoder, Attention
from models import SASRec

class Args:
    def __init__(self):
        self.item_size = 12103
        self.hidden_size = 64
        self.max_seq_length = 50
        hidden_dropout_prob = 0.5
        attention_probs_dropout_prob = 0.5
        num_hidden_layers = 2
        num_attention_heads = 2
        hidden_act = 'gelu'
        initializer_range = 0.02
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range

def load_model(ckpt_path, args):
    model = SASRec(args)
    state_dict = torch.load(ckpt_path, map_location='cpu')
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model

def prepare_sequence(history_ids, max_seq_length=50):
    if len(history_ids) > max_seq_length:
        history_ids = history_ids[-max_seq_length:]
    seq = [0] + history_ids
    while len(seq) <= max_seq_length:
        seq.append(0)
    return torch.tensor([seq], dtype=torch.long)

def generate_predictions(model, input_ids, item_size, topk=20):
    sequence_output = model.finetune(input_ids)
    last_item_emb = sequence_output[:, -1, :]
    item_embeddings = model.item_embeddings.weight
    scores = torch.matmul(last_item_emb, item_embeddings.T)
    scores[0, 0] = -float('inf')
    _, indices = torch.topk(scores, topk, dim=1)
    return indices[0].tolist()

def main():
    success = True
    error_msg = ""
    result_dict = {}
    
    try:
        data = json.load(open(DATA_FILE))
        wrong_text_cases = data.get('wrong_text_cases_sample', [])
        item_text_map = data.get('item_text_map', {})
        
        args = Args()
        ckpt_path = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780486681.5060356.pt'
        model = load_model(ckpt_path, args)
        
        predictions_results = []
        for case in wrong_text_cases[:50]:
            user_id = case.get('user_id', 0)
            history_ids = case.get('history_ids', [])
            target_id = case.get('target_id', 0)
            target_text = case.get('target_text', '')
            
            input_ids = prepare_sequence(history_ids, args.max_seq_length)
            pred_ids = generate_predictions(model, input_ids, args.item_size, topk=20)
            
            pred_texts = [item_text_map.get(str(pid), f'Item_{pid}') for pid in pred_ids]
            
            predictions_results.append({
                'user_id': user_id,
                'history_ids': history_ids,
                'target_id': target_id,
                'target_text': target_text,
                'predictions_ids': pred_ids,
                'predictions_text': pred_texts,
                'target_rank': pred_ids.index(target_id) if target_id in pred_ids else -1
            })
        
        result_dict = {
            'phase': 'baseline_predictions',
            'model': 'SASRec',
            'data_name': 'Sports_and_Outdoors',
            'predictions': predictions_results,
            'total_cases': len(wrong_text_cases),
            'processed_cases': len(predictions_results),
            'success': success
        }
        
    except Exception as e:
        success = False
        error_msg = str(e)
        result_dict = {
            'phase': 'baseline_predictions',
            'model': 'SASRec',
            'data_name': 'Sports_and_Outdoors',
            'predictions': [],
            'total_cases': 0,
            'processed_cases': 0,
            'success': success,
            'error': error_msg
        }
    
    save_result(result_dict, OUTPUT_FILE)