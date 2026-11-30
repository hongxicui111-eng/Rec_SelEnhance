# -*- coding: utf-8 -*-
# @Time    : 2020/3/30 10:57
# @Author  : Hui Wang

import torch
import torch.nn as nn
from modules import *
from torch.nn.init import xavier_uniform_, xavier_normal_


class SRModel(nn.Module):
    def __init__(self, args):
        super(SRModel, self).__init__()
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.args = args
        self.apply(self.init_weights)
    def init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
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
        self.n_interests = args.n_interests if hasattr(args, 'n_interests') else 4
        # 采用标准 Memory Network 多兴趣提取
        self.memory_size = self.n_interests
        self.memory_dimension = args.hidden_size
        self.interest_query = nn.Parameter(torch.randn(self.n_interests, self.memory_dimension))
        nn.init.xavier_normal_(self.interest_query)
        self.multi_interest_layernorm = LayerNorm(args.hidden_size)
        self.args = args
        self.criterion = nn.BCELoss(reduction='none')
        self.hidden_size = args.hidden_size  # 修复：显式保存 hidden_size 为实例属性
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
    
    # Fine tune
    def finetune(self, input_ids):

        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        seq_length = attention_mask.size(-1)
        subsequent_mask = torch.triu(torch.ones((1, seq_length, seq_length), device=input_ids.device), diagonal=1).bool()
        extended_attention_mask = extended_attention_mask & (~subsequent_mask)
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        sequence_emb = self.add_position_embedding(input_ids)

        sequence_output = self.item_encoder(sequence_emb, extended_attention_mask, output_all_encoded_layers=False)[-1]

        batch_size = sequence_output.size(0)
        seq_length = sequence_output.size(1)
        hidden_size = sequence_output.size(2)

        # 标准 Memory Read Process: memory 作为 query [n_int, H]
        # 使用可学习的兴趣查询向量
        assert self.interest_query.size(-1) == hidden_size, f'Interest query size {self.interest_query.size(-1)} does not match hidden_size {hidden_size}'
        query = self.interest_query.unsqueeze(0).expand(batch_size, -1, -1)  # [B, n_int, H]
        key = sequence_output
        value = sequence_output

        # Attention: Q@K^T
        attention_scores = torch.bmm(query, key.transpose(-1, -2))  # [B, n_int, L]
        attention_scores = attention_scores / torch.sqrt(torch.tensor(float(self.hidden_size), device=input_ids.device))

        # Mask out padding tokens
        # Properly expand 4D attention mask to match attention_scores [B, n_int, L]
        # Use original attention mask to identify padding positions
        attention_mask_expanded = (input_ids == 0).unsqueeze(1)  # [B, 1, L], padding positions are True
        attention_scores = attention_scores.masked_fill(attention_mask_expanded, -1e9)

        attention_probs = torch.softmax(attention_scores, dim=-1)

        # 正交正则化约束：鼓励不同兴趣查询关注不同部分
        attn_reg = torch.matmul(query, query.transpose(-1, -2))
        identity = torch.eye(self.n_interests, device=query.device)
        ortho_loss = torch.norm(attn_reg - identity, p='fro') / (self.n_interests ** 2)

        self.ortho_loss = ortho_loss  # 供 loss 回传

        multi_interest_output = torch.bmm(attention_probs, value)  # [B, n_int, H]
        multi_interest_output = self.multi_interest_layernorm(multi_interest_output)

        return multi_interest_output