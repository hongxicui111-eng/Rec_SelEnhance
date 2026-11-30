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
        self.time_interval_embeddings = nn.Embedding(getattr(args, 'max_time_interval', 64) + 1, args.hidden_size)  # Time interval embedding with default
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.interest_num = args.interest_num if hasattr(args, 'interest_num') else 4
        self.multi_interest_attention = nn.MultiheadAttention(args.hidden_size, args.num_attention_heads, dropout=args.attention_probs_dropout_prob, batch_first=True)
        self.interest_query = nn.Parameter(torch.randn(self.interest_num, args.hidden_size))
        self.args = args
        self.criterion = nn.BCELoss(reduction='none')
        self.apply(self.init_weights)


    def add_position_embedding(self, sequence, time_intervals=None):

        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        item_embeddings = self.item_embeddings(sequence)
        position_embeddings = self.position_embeddings(position_ids)
        
        # Add time interval-aware embeddings if provided
        if time_intervals is not None:
            time_interval_embeddings = self.time_interval_embeddings(time_intervals)
            sequence_emb = item_embeddings + position_embeddings + time_interval_embeddings
        else:
            sequence_emb = item_embeddings + position_embeddings
            
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)

        return sequence_emb
    
    # Fine tune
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

        # Pass time_intervals if available in input_ids or args; for now assume it's passed as part of input or set to None
        sequence_emb = self.add_position_embedding(input_ids, time_intervals=None)  # Modify data loader later to provide time_intervals

        item_encoded_layers = self.item_encoder(sequence_emb,
                                                extended_attention_mask,
                                                output_all_encoded_layers=True)

        sequence_output = item_encoded_layers[-1]

        batch_size, seq_len, hidden_size = sequence_output.shape
        # Initialize learnable interest query vectors: [interest_num, hidden_size]
        if not hasattr(self, 'interest_query'):
            self.interest_query = nn.Parameter(torch.randn(self.interest_num, hidden_size))
        query = self.interest_query.unsqueeze(0).expand(batch_size, -1, -1)
        # Apply multi-head attention to extract multiple interests
        multi_interest, _ = self.multi_interest_attention(
            query, sequence_output, sequence_output,
            attn_mask=None,
            key_padding_mask=(input_ids == 0)
        )
        # Output shape: [batch_size, interest_num, hidden_size]
        return multi_interest