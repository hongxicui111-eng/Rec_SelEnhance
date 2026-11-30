# -*- coding: utf-8 -*-
# @Time    : 2020/4/25 22:59
# @Author  : Hui Wang

import os
import numpy as np
import random
import torch
import argparse
import ast
import json

from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from datasets import SRDataset, DNSDataset
from trainers import FinetuneTrainer
from models import SASRec
from utils import *
import time
time_stmp = time.time()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_dir', default='./data/', type=str)
    parser.add_argument('--output_dir', default='output/', type=str)
    parser.add_argument('--data_name', default='Beauty', type=str)
    parser.add_argument('--do_eval', action='store_true')
    parser.add_argument('--eval_split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--checkpoint_path', default=None,
                        help='Existing checkpoint required with --do_eval')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--item_size', type=int, default=None,
                        help='Fixed catalog size including padding/reserved IDs')
    parser.add_argument('--ckp', default=0, type=int, help="pretrain epochs 10, 20, 30...")
    parser.add_argument('--num_split', type=int, help='number of split', default=6)


    # model args
    parser.add_argument("--hidden_size", type=int, default=64, help="hidden size of transformer model")
    parser.add_argument("--num_hidden_layers", type=int, default=2, help="number of layers")
    parser.add_argument('--hidden_act', default="gelu", type=str) # gelu relu
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5, help="hidden dropout p")
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument('--max_seq_length', default=50, type=int)
    parser.add_argument('--backbone', type=str, default="SASRec", help="backbone model name")
    # Hyperparameters for Attention block
    parser.add_argument('--num_attention_heads', default=2, type=int) 
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.5, help="attention dropout p")

    # train args
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate of adam")
    parser.add_argument("--batch_size", type=int, default=1024, help="number of batch_size")
    parser.add_argument("--epochs", type=int, default=500, help="number of epochs")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--log_freq", type=int, default=1, help="per epoch print res")
    parser.add_argument("--seed", default=42, type=int)


    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight_decay of adam")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="adam first beta value")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="adam second beta value")
    parser.add_argument("--gpu_id", type=str, default="0", help="gpu_id")


    # Neg sample
    parser.add_argument("--N", type=int, default=200, help="sample_size")
    parser.add_argument("--M", type=int, default=10, help="pool_size")
    parser.add_argument("--neg_sampler", type=str, default="DNS", help="neg_sampler")
    parser.add_argument("--loss_type", type=str, default="BCE", help="BCE,BPR,InfoNCE")
    parser.add_argument("--temperature", type=float, default=0.1, help="temperature for InfoNCE loss (0.05~0.5 recommended)")
    parser.add_argument("--CL_type", type=str, default="Radical", help="Radical, Gentle")
    parser.add_argument("--start_epoch", default=30, type=int)
    parser.add_argument("--K", default=0.05, type=float)
    parser.add_argument("--tau", type=float, default=0.1, help="Temperature coefficient for contrastive loss")
    parser.add_argument("--margin", type=float, default=1.0, help="Margin for triplet or hinge-based loss")
    args = parser.parse_args()
    if args.do_eval and not args.checkpoint_path:
        parser.error('--do_eval requires --checkpoint_path')

    set_seed(args.seed)
    check_path(args.output_dir)


    # os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    args.no_cuda = not args.cuda_condition

    args.data_file = os.path.join(args.data_dir, args.data_name)

    item_size = 0
    args.data_file = os.path.join(args.data_dir, args.data_name)
    train_data, max_item, _ = get_user_seqs(args.data_file + "_train.txt")
    item_size = max(item_size, max_item)
    valid_data, max_item, _ = get_user_seqs(args.data_file + "_val.txt")
    item_size = max(item_size, max_item)
    test_data = None
    if args.eval_split == 'test':
        test_data, max_item, _ = get_user_seqs(args.data_file + "_test.txt")
        item_size = max(item_size, max_item)
    checkpoint_state = None
    if args.do_eval:
        checkpoint_state = torch.load(args.checkpoint_path, map_location='cpu')
        embedding = checkpoint_state.get('item_embeddings.weight')
        if embedding is None:
            raise ValueError('Checkpoint has no item_embeddings.weight; cannot determine its catalog')
        args.item_size = int(embedding.shape[0])
        if item_size >= args.item_size - 1:
            raise ValueError('Evaluation data contains IDs outside the checkpoint catalog; '
                             'use a fixed catalog mapping or explicit unknown-item preprocessing')
    else:
        args.item_size = args.item_size or item_size + 2
        if args.item_size < item_size + 2:
            raise ValueError('--item_size is smaller than the training/validation catalog')
    valid_matrix = generate_rating_matrix(valid_data, args.item_size)
    test_matrix = generate_rating_matrix(test_data, args.item_size) if test_data is not None else None

    # save model args
    args_str = f'{args.backbone}-{args.data_name}-{args.ckp}'
    args.log_file = os.path.join(args.output_dir, args_str + '.txt')
    print(str(args))
    with open(args.log_file, 'a') as f:
        f.write(str(args) + '\n')

    # set item score in train set to `0` in validation
    args.train_matrix = valid_matrix

    # save model
    checkpoint = args_str + str(time_stmp) + '.pt'
    args.checkpoint_path = args.checkpoint_path or os.path.join(args.output_dir, checkpoint)

    neg_sampler_dict = {
        'Uniform': SRDataset,
        "DNS": DNSDataset
    }

    print("neg_sampler: ", args.neg_sampler)
    train_dataset = neg_sampler_dict[args.neg_sampler](args, train_data)
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, num_workers=args.num_workers)

    eval_dataset = neg_sampler_dict[args.neg_sampler](args, valid_data)
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.batch_size, num_workers=args.num_workers)

    test_dataloader = None
    if test_data is not None:
        test_dataset = neg_sampler_dict[args.neg_sampler](args, test_data)
        test_sampler = SequentialSampler(test_dataset)
        test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size)

    model = SASRec(args=args)

    trainer = FinetuneTrainer(model, train_dataloader, eval_dataloader,
                              test_dataloader, args)


    Epoch = 0
    if args.do_eval:
        trainer.model.load_state_dict(checkpoint_state)

    else:
        Epoch = 0
        early_stopping = EarlyStopping(args.checkpoint_path, patience=30, verbose=True)
        for epoch in range(args.epochs):
            trainer.train(epoch)
            # evaluate on NDCG@20
            scores, _ = trainer.valid(epoch, full_sort=True)
            early_stopping(np.array(scores[-1:]), trainer.model)
            if early_stopping.early_stop:
                print("Early stopping")
                Epoch = epoch
                break
            Epoch = epoch
            
        # load the best model
        trainer.model.load_state_dict(torch.load(args.checkpoint_path, map_location='cpu'))

    if args.eval_split == 'test':
        trainer.args.train_matrix = test_matrix
        scores, result_info = trainer.test(0, full_sort=True)
    else:
        trainer.args.train_matrix = valid_matrix
        scores, result_info = trainer.valid(Epoch, full_sort=True)

    print(args_str)
    print(result_info)
    to_excel(result_info, args, args.start_epoch, Epoch, training_time=0, inference_time=0)
    with open(args.log_file, 'a') as f:
        f.write(args_str + '\n')
        f.write(result_info + '\n')
    raw_metrics = ast.literal_eval(result_info)
    metrics = {key: float(value) for key, value in raw_metrics.items()
               if '@' in key or key.startswith(('NDCG_', 'HR_', 'MRR_'))}
    print('AGENT_RESULT: ' + json.dumps({
        'completed': True, 'split': args.eval_split, 'metrics': metrics,
        'checkpoint_path': os.path.abspath(args.checkpoint_path),
    }, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
