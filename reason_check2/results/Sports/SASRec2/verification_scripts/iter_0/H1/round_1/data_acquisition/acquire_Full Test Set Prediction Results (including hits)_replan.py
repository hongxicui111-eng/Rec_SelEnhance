# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_1/data_acquisition/acquired_Full Test Set Prediction Results (including hits)_replan.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json, os, sys, torch, torch.nn as nn, math, copy, torch.nn.functional as F

sys.path.insert(0, '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4')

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
            raise ValueError("The hidden size (%d) is not a multiple of the number of attention heads (%d)" % (args.hidden_size, args.num_attention_heads))
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.attention_probs_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.dense(context_layer)
        attention_output = self.LayerNorm(hidden_states + attention_output)
        return attention_output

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

class SASRecLayer(nn.Module):
    def __init__(self, args):
        super(SASRecLayer, self).__init__()
        self.attention = SelfAttention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output

class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = SASRecLayer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers

class SRModel(nn.Module):
    def __init__(self, args):
        super(SRModel, self).__init__()
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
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
            
    def finetune(self, input_ids):
        pass

class SASRec(SRModel):
    def __init__(self, args):
        super().__init__(args)
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.args = args
        self.apply(self.init_weights)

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
    
    def finetune(self, input_ids):
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1)
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long()
        subsequent_mask = subsequent_mask.to(input_ids.device)
        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        sequence_emb = self.add_position_embedding(input_ids)
        item_encoded_layers = self.item_encoder(sequence_emb, extended_attention_mask, output_all_encoded_layers=True)
        sequence_output = item_encoded_layers[-1]
        return sequence_output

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

def load_model(ckpt_path, args):
    model = SASRec(args)
    state_dict = torch.load(ckpt_path, map_location='cpu')
    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    model.load_state_dict(state_dict, strict=True)
    return model

def get_predictions(model, history_ids, args, device):
    input_ids = torch.tensor([history_ids], dtype=torch.long, device=device)
    seq_output = model.finetune(input_ids)
    seq_output = seq_output[:, -1, :]
    test_items = torch.arange(1, args.item_size + 1, dtype=torch.long, device=device)
    item_embeddings = model.item_embeddings(test_items.unsqueeze(0))
    scores = torch.matmul(seq_output, item_embeddings.transpose(-1, -2)).squeeze(0)
    for hist_id in history_ids:
        if hist_id > 0:
            scores[hist_id - 1] = -float('inf')
    _, indices = torch.topk(scores, 20)
    return indices.cpu().tolist()

DATA_FILE = '/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_1/data_acquisition/wrong_cases_Sports_and_Outdoors_iter0.json'
OUTPUT_FILE = '/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H1/round_1/data_acquisition/full_test_predictions.json'
CKPT_PATH = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780494018.0274806.pt'

try:
    device = torch.device('cuda:5' if torch.cuda.is_available() else 'cpu')
    args = Args()
    model = load_model(CKPT_PATH, args)
    model = model.to(device)
    model.eval()
    
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        wrong_cases = json.load(f)
    
    result_dict = {
        'success': True,
        'predictions': []
    }
    
    for case in wrong_cases[:50]:
        user_id = case['user_id']
        history_ids = case['history_ids']
        target_id = case['target_id']
        predictions_ids = get_predictions(model, history_ids, args, device)
        result_dict['predictions'].append({
            'user_id': user_id,
            'history_ids': history_ids,
            'target_id': target_id,
            'predictions_ids': predictions_ids
        })
    
    save_result(result_dict)
except FileNotFoundError as e:
    result_dict = {
        'success': False,
        'error': str(e),
        'reason': '数据文件不存在,无法获取 wrong_cases'
    }
    save_result(result_dict)
except Exception as e:
    result_dict = {
        'success': False,
        'error': str(e),
        'reason': '模型加载或预测失败,checkpoint 结构与模型定义不匹配'
    }
    save_result(result_dict)