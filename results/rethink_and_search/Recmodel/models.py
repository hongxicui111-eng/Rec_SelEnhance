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
        
        # 多兴趣头参数
        self.num_interests = 4
        
        # 使用可学习查询向量替代Q/K投影
        self.query_embeddings = nn.Embedding(self.num_interests, args.hidden_size)
        
        # 输出层适配
        self.output_layer = nn.Linear(args.hidden_size, args.hidden_size)
        
        self.args = args
        self.criterion = nn.BCELoss(reduction='none')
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
    
    def extract_interests_via_dynamic_routing(self, seq_output, attention_mask):
        # seq_output: [B, L, D]
        B, L, D = seq_output.shape
        H = self.num_interests
        
        # 投影Q和K
        queries = self.query_projection(seq_output)  # [B,L,D]
        keys = self.key_projection(seq_output)       # [B,L,D]
        
        # 初始化路由权重 (logits)
        route_logits = torch.zeros(B, L, H, device=seq_output.device)  # [B,L,H]
        
        for _ in range(self.routing_layers):
            # Softmax over interests
            route_weights = torch.softmax(route_logits, dim=-1)  # [B,L,H]
            
            # 加权聚合得到兴趣向量
            interests = torch.matmul(route_weights.transpose(1,2), seq_output)  # [B,H,D]
            
            # 对齐：计算每个item对每个interest的匹配度
            alignment = torch.matmul(
                queries.unsqueeze(2),  # [B,L,1,D]
                interests.unsqueeze(1).transpose(-1, -2)  # [B,H,D] -> [B,1,H,D] -> [B,1,D,H]
            ).squeeze(-2) / (D ** 0.5)  # [B,L,H]
            
            # 更新路由logits
            route_logits = alignment
        
        # Final routing weights
        final_route_weights = torch.softmax(route_logits, dim=-1)  # [B,L,H]
        final_interests = torch.matmul(final_route_weights.transpose(1,2), seq_output)  # [B,H,D]
        
        return final_interests, final_route_weights

    def finetune(self, input_ids):
            attention_mask = (input_ids > 0).long()
            extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            max_len = attention_mask.size(-1)
            attn_shape = (1, max_len, max_len)
            subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1)
            subsequent_mask = (subsequent_mask == 0).unsqueeze(1).long().to(input_ids.device)
            extended_attention_mask = extended_attention_mask * subsequent_mask
            extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

            sequence_emb = self.add_position_embedding(input_ids)
            item_encoded_layers = self.item_encoder(sequence_emb, extended_attention_mask, output_all_encoded_layers=True)
            sequence_output = item_encoded_layers[-1]

            # 直接使用序列最后一项作为输出
            user_rep = sequence_output[:, -1, :]

            return user_rep