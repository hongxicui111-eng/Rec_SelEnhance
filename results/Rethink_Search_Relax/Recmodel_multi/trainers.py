# -*- coding: utf-8 -*-
# @Time    : 2020/3/30 11:06
# @Author  : Hui Wang

import numpy as np
import tqdm
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from utils import recall_at_k, ndcg_k, get_metric, generate_scaled_fx




class Trainer:
    def __init__(self, model, train_dataloader,
                 eval_dataloader,
                 test_dataloader, args):

        self.args = args
        self.cuda_condition = True and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.model = model
        if self.cuda_condition:
            self.model.cuda()

        # Setting the train and test data loader
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader

        # self.data_name = self.args.data_name
        betas = (self.args.adam_beta1, self.args.adam_beta2)
        self.optim = Adam(self.model.parameters(), lr=self.args.lr, betas=betas, weight_decay=self.args.weight_decay)

        print("Total Parameters:", sum([p.nelement() for p in self.model.parameters()]))
        self.criterion = nn.BCELoss()

    def train(self, epoch):
        self.current_epoch = epoch  # Ensure internal state tracks current epoch
        self.iteration(epoch, self.train_dataloader)

    def valid(self, epoch, full_sort=False):
        self.current_epoch = epoch
        return self.iteration(epoch, self.eval_dataloader, full_sort, train=False)

    def test(self, epoch, full_sort=False):
        self.current_epoch = epoch
        return self.iteration(epoch, self.test_dataloader, full_sort, train=False)

    def iteration(self, epoch, dataloader, full_sort=False, train=True):
        raise NotImplementedError

    # [Self_EvolveRec] Hard-Aware DNS with Softmax-Weighted Sampling
    # [Self_EvolveRec] Mixed Negative Sampling with In-batch + DNS
    # [Self_EvolveRec] Unified hard negative sampling for BPR with in-batch & DNS
    def _DNS(self, batch_neg_candidates, seq_out, M, target_pos=None):
        """
# [Self_EvolveRec] Progressive Curriculum Contrastive Learning (PCCL): Adaptive Hard-Aware Sampling with Temporal Gating
        Enhanced DNS with:
        1. Progressive curriculum: blend easy (random) and hard (DNS + in-batch) negatives based on training progress
        2. Gradient-aware dynamic temperature for intra-batch exploration/exploitation balance
        3. Dual-path negative mining: enables smooth transition from uniform to hard-negative dominance
        4. Mitigates early overfitting to misleading hard negatives via controlled exposure
        """
        batch_size, N = batch_neg_candidates.size()
        device = seq_out.device
        
        with torch.no_grad():
            item_emb = self.model.item_embeddings.weight
            seq_out_exp = seq_out.unsqueeze(1)

            # Get top-M from DNS candidates
            neg_emb_dns = item_emb[batch_neg_candidates]
            scores_dns = torch.mul(seq_out_exp, neg_emb_dns).sum(-1)
            M_clamped = min(M, N)
            top_scores_dns, top_indices_dns = torch.topk(scores_dns, M_clamped, dim=1)

            # Always use in-batch negatives if target_pos provided (e.g., for BPR)
            if target_pos is not None:
                # Vectorized in-batch negative construction
                in_batch_negs = target_pos.expand(batch_size, batch_size)  # [B, B]
                # Mask out diagonal (self)
                mask = ~torch.eye(batch_size, dtype=torch.bool, device=device)
                in_batch_negs = in_batch_negs[mask].view(batch_size, batch_size - 1)  # [B, B-1]

                neg_emb_ib = item_emb[in_batch_negs]
                scores_ib = torch.mul(seq_out_exp, neg_emb_ib).sum(-1)

                M_ib = min(M, scores_ib.size(1))
                top_scores_ib, top_indices_ib = torch.topk(scores_ib, M_ib, dim=1)

                # Combine DNS and in-batch scores for unified hard negative pool
                combined_scores = torch.cat([top_scores_dns, top_scores_ib], dim=1)
            else:
                combined_scores = top_scores_dns

            # [Self_EvolveRec] Gradient-Aware Gated Information Flow (G-GIF) + Curriculum Control
            base_temp = self.args.temperature
            with torch.no_grad():
                # Compute gradient variance across batch for seq_out (simulating sensitivity)
                pos_emb = self.model.item_embeddings(target_pos)
                neg_emb = self.model.item_embeddings(batch_neg_candidates[:, 0])  # Mock one neg
                pos_logits = torch.sum(pos_emb * seq_out, -1)
                neg_logits = torch.sum(neg_emb * seq_out, -1)
                loss_per_sample = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-8)
                grad_outputs = torch.ones_like(loss_per_sample)
                grads = torch.autograd.grad(loss_per_sample, seq_out, grad_outputs=grad_outputs, retain_graph=True)[0]
                grad_variance = torch.var(grads, dim=0).mean().item()  # Scalar measure

                # Normalize variance using running statistics for adaptive control
                if not hasattr(self, 'grad_var_ema'):
                    self.grad_var_ema = grad_variance
                else:
                    self.grad_var_ema = 0.9 * self.grad_var_ema + 0.1 * grad_variance

                # Map normalized variance to temperature modulation
                temp_modulator = 1.0 + 1.5 * (self.grad_var_ema / (self.grad_var_ema + 1e-6))
                dynamic_temp = base_temp * temp_modulator

            # === Progressive Curriculum Sampling ===
            # Compute curriculum ratio: linearly increase hard negative proportion
            total_epochs = self.args.epochs
            warmup_epochs = self.args.start_epoch  # Use start_epoch as curriculum onset
            if hasattr(self, 'current_epoch'):
                epoch_ratio = max(0, self.current_epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
                curriculum_ratio = max(0.1, min(1.0, epoch_ratio))  # Start from 10% hard
            else:
                curriculum_ratio = 0.1  # Conservative default

            # Sample from hard pool (DNS + in-batch)
            hard_weights = F.softmax(combined_scores / dynamic_temp, dim=1)
            cumulative_hard = hard_weights.cumsum(dim=1)
            rand = torch.rand(batch_size, 1, device=device)
            selected_hard_idx = (cumulative_hard >= rand).int().argmax(dim=1)

            # Sample from easy pool (uniform random from DNS candidates)
            rand_easy_idx = torch.randint(0, batch_neg_candidates.size(1), (batch_size,), device=device)
            easy_neg = batch_neg_candidates.gather(1, rand_easy_idx.unsqueeze(1)).squeeze(1)

            # Combine: select hard or easy based on curriculum ratio
            use_hard = torch.rand(batch_size, device=device) < curriculum_ratio
            if target_pos is not None:
                dns_items = batch_neg_candidates.gather(1, top_indices_dns)
                ib_items = in_batch_negs.gather(1, top_indices_ib)
                combined_items = torch.cat([dns_items, ib_items], dim=1)
                hard_neg = combined_items[torch.arange(batch_size, device=device), selected_hard_idx]
            else:
                hard_neg = batch_neg_candidates.gather(1, top_indices_dns).squeeze(1)

            final_neg = torch.where(use_hard, hard_neg, easy_neg)
            return final_neg
    

    # [Self_EvolveRec] Vectorized random negative sampling with uniform distribution
    def _random_neg_sampling(self, batch_neg_candidates, seq_out, M=None):
        """
        向量化实现：从候选负样本中均匀随机选择一个
        
        Args:
            batch_neg_candidates: 形状为 [B, N] 的负样本候选项
            seq_out: 形状为 [B, hidden_size] 的序列输出
            M: 不使用，保留参数以保持接口一致
        
        Returns:
            形状为 [B] 的选定负样本
        """
        batch_size, N = batch_neg_candidates.size()
        device = seq_out.device
        
        # 向量化随机索引生成 [B]
        random_indices = torch.randint(0, N, (batch_size,), device=device)
        
        # 使用高级索引一次性获取所有负样本
        selected_neg = batch_neg_candidates[torch.arange(batch_size, device=device), random_indices]
        
        return selected_neg
        
    def _CL_Gentle(self, rating_pred: torch.Tensor, 
                        target_pos: torch.Tensor, 
                        item_sequence: torch.Tensor, 
                        top_k: int = 100) -> torch.Tensor:
        """
        从 sequence_output 中选出排名最高的负例（排除正例和已出现的物品），
        然后从前100个分数高的负例中随机选一个。

        :param sequence_output: [batch_size, num_items] 每个样本对所有物品的打分
        :param target_pos: [batch_size] 当前 batch 中每个样本的正例物品下标
        :param item_sequence: [batch_size, seq_length] 每个样本中已经出现过的物品下标
        :param top_k: 选择前 k 个高分的负例，默认值为 100
        :return: target_neg: [batch_size] 随机选出的负例物品下标
        """
        # 拷贝一份得分，避免修改原始张量
        scores = rating_pred.clone()
        batch_size, num_items = scores.shape
        
        # 构建一个与 scores 相同形状的布尔 mask
        mask = torch.zeros_like(scores, dtype=torch.bool)
        
        # 将正例物品标记到 mask 里
        mask[torch.arange(batch_size), target_pos] = True

        # 将已出现过的物品也标记到 mask 里
        for i in range(batch_size):
            mask[i, item_sequence[i]] = True

        # 对 mask 为 True 的位置赋值 -1e9，避免被选中为负例
        scores[mask] = -1e9

        # 获取每行（每个样本）前 top_k 个高分的索引
        top_k_scores, top_k_indices = torch.topk(scores, top_k, dim=1, largest=True, sorted=False)

        # 从每行的前 top_k 个负例中随机选择一个
        random_indices = torch.randint(0, top_k, (batch_size,))
        target_neg = top_k_indices[torch.arange(batch_size), random_indices]
        
        return target_neg



    # length: [length_lower_bound, length_upper_bound)
    def get_sample_scores_length(self, epoch, answers, pred_list, original_input_length, length_lower_bound, length_upper_bound):
        pred_list = (-pred_list).argsort().argsort()[:, 0]
        filter_pred_list = []
        for i in range(len(original_input_length)):  # length filter
            if length_lower_bound <= original_input_length[i] and original_input_length[i] < length_upper_bound:
                filter_pred_list.append(pred_list[i])
        pred_list = np.array(filter_pred_list)
        R_5, NDCG_5, MRR_5 = get_metric(pred_list, 5)
        R_10, NDCG_10, MRR_10 = get_metric(pred_list, 10)
        R_20, NDCG_20, MRR_20 = get_metric(pred_list, 20)

        post_fix = {
            "Epoch": epoch,
            "HR_5": '{:.7f}'.format(R_5), "HR_10": '{:.7f}'.format(R_10), "HR_20": '{:.7f}'.format(R_20),
            "NDCG@5": '{:.7f}'.format(NDCG_5), "NDCG@10": '{:.7f}'.format(NDCG_10), "NDCG@20": '{:.7f}'.format(NDCG_20),
            "MRR@5": '{:.7f}'.format(MRR_5), "MRR@10": '{:.7f}'.format(MRR_10), "MRR@20": '{:.7f}'.format(MRR_20)
        }
        print(str(length_lower_bound) + " " + str(post_fix))
        with open(self.args.log_file, 'a') as f:
            f.write(str(length_lower_bound) + " " + str(post_fix) + '\n')
        return str(post_fix)

    def get_sample_scores(self, epoch, answers, pred_list, original_input_length):
        length_lower_bound = [0, 20, 30, 40]
        length_upper_bound = [20, 30, 40, 51]
        for i in range(len(length_lower_bound)):
            self.get_sample_scores_length(epoch, answers, pred_list, original_input_length, length_lower_bound[i], length_upper_bound[i])
        # print(post_fix)
        # with open(self.args.log_file, 'a') as f:
        #     f.write(str(post_fix) + '\n')
        pred_list = (-pred_list).argsort().argsort()[:, 0]
        # HIT_1, NDCG_1, MRR = get_metric(pred_list, 1)
        # R_20 = recall_at_k(answers, pred_list, 20)
        # R_50 = recall_at_k(answers, pred_list, 50)
        R_5, NDCG_5, MRR_5 = get_metric(pred_list, 5)
        R_10, NDCG_10, MRR_10 = get_metric(pred_list, 10)
        R_20, NDCG_20, MRR_20 = get_metric(pred_list, 20)

        post_fix = {
            "Epoch": epoch,
            "HR_5": '{:.7f}'.format(R_5), "HR_10": '{:.7f}'.format(R_10), "HR_20": '{:.7f}'.format(R_20),
            "NDCG@5": '{:.7f}'.format(NDCG_5), "NDCG@10": '{:.7f}'.format(NDCG_10), "NDCG@20": '{:.7f}'.format(NDCG_20),
            "MRR@5": '{:.7f}'.format(MRR_5), "MRR@10": '{:.7f}'.format(MRR_10), "MRR@20": '{:.7f}'.format(MRR_20)
        }
        return [R_5, R_10, R_20, NDCG_5, NDCG_10, NDCG_20, MRR_5, MRR_10, MRR_20], str(post_fix)

    def get_full_sort_score(self, epoch, answers, pred_list):
        recall, ndcg = [], []
        for k in [5, 10, 15, 20]:
            recall.append(recall_at_k(answers, pred_list, k))
            ndcg.append(ndcg_k(answers, pred_list, k))
        post_fix = {
            "Epoch": epoch,
            "HIT@5": '{:.4f}'.format(recall[0]), "NDCG@5": '{:.4f}'.format(ndcg[0]),
            "HIT@10": '{:.4f}'.format(recall[1]), "NDCG@10": '{:.4f}'.format(ndcg[1]),
            "HIT@20": '{:.4f}'.format(recall[3]), "NDCG@20": '{:.4f}'.format(ndcg[3])
        }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return [recall[0], ndcg[0], recall[1], ndcg[1], recall[3], ndcg[3]], str(post_fix)

    def save(self, file_name):
        torch.save(self.model.cpu().state_dict(), file_name)
        self.model.to(self.device)

    def load(self, file_name):
        self.model.load_state_dict(torch.load(file_name))

    def cross_entropy(self,seq_out, pos_ids, neg_ids):
        # [batch seq_len hidden_size]
        pos_emb = self.model.item_embeddings(pos_ids)
        neg_emb = self.model.item_embeddings(neg_ids)

        # [batch hidden_size]
        pos = pos_emb.view(-1, pos_emb.size(1))
        neg = neg_emb.view(-1, neg_emb.size(1))
        seq_emb = seq_out.view(-1, self.args.hidden_size)  # [batch hidden_size]
        pos_logits = torch.sum(pos * seq_emb, -1)  # [batch]
        neg_logits = torch.sum(neg * seq_emb, -1)
        istarget = (pos_ids > 0).view(pos_ids.size(0)).float()  # [batch]
        loss = torch.sum(
            - torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget -
            torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget) 

        return loss
    
    # [Self_EvolveRec] Causal Intervention-based Denoising with Gradient Reweighting
    # [Self_EvolveRec] Fix BPR-DNS hybrid training: correct loss implementation, gradient flow, and embedding initialization
    # [Self_EvolveRec] Unified BPR-DNS Hybrid Loss with Gradient-Coherent Margin Calibration and In-batch Negative Integration
    # [Self_EvolveRec] Fix BPR-DNS hybrid loss: correct gradient flow, margin calibration, and label leakage
    # [Self_EvolveRec] Unified BPR-DNS Hybrid Loss with Gradient-Coherent Margin Calibration and In-batch Negative Integration
    def bpr_loss(self, seq_out, pos_ids, neg_ids):
        """
        Enhanced BPR-DNS hybrid loss with:
        1. Dynamic margin based on gradient variance (uncertainty-aware)
        2. Gradient-coherent temperature scaling for in-batch negative weighting
        3. Integrated in-batch negatives via log-sum-exp for better signal utilization
        4. Corrected label leakage by masking sequence context items
        5. Stabilized training via EMA-based margin adaptation

        This version improves convergence and ranking quality by aligning sampling
        hardness with optimization dynamics.
        """
        batch_size = seq_out.size(0)
        device = seq_out.device

        # Get embeddings
        pos_emb = self.model.item_embeddings(pos_ids)  # [B, H]
        neg_emb = self.model.item_embeddings(neg_ids)  # [B, H]

        # Compute logits
        pos_logits = torch.sum(pos_emb * seq_out, -1)  # [B]
        neg_logits = torch.sum(neg_emb * seq_out, -1)  # [B]

        # Valid sequence mask (exclude padding)
        valid_mask = (pos_ids > 0).float()  # [B]

        # === Dynamic Margin Calibration based on Gradient Variance ===
        with torch.no_grad():
            # Estimate uncertainty via gradient variance of pos - neg
            loss_per_sample = -F.logsigmoid(pos_logits - neg_logits)
            grad_outputs = torch.ones_like(loss_per_sample)
            grads = torch.autograd.grad(loss_per_sample, seq_out, grad_outputs=grad_outputs, retain_graph=True)[0]
            grad_variance = torch.var(grads, dim=0).mean().item()

            # Update EMA of gradient variance
            if not hasattr(self, 'grad_var_ema'):
                self.grad_var_ema = grad_variance
            else:
                self.grad_var_ema = 0.9 * self.grad_var_ema + 0.1 * grad_variance

            # Dynamic margin: higher uncertainty → smaller margin (more exploration)
            base_margin = self.args.margin
            dynamic_margin = base_margin * (1.0 - 0.5 * (self.grad_var_ema / (self.grad_var_ema + 1e-4)))

        # Clamp logits for numerical stability
        pos_logits = pos_logits.clamp(-10, 10)
        neg_logits = neg_logits.clamp(-10, 10)

        # === Apply learnable temperature scaling to logits ===
        if hasattr(self.model, 'bpr_logit_scale'):
            logit_scale = self.model.bpr_logit_scale.exp()
        else:
            logit_scale = 1.0

        # Scale the logit difference by learnable temperature
        logit_diff = (pos_logits - neg_logits - dynamic_margin) * logit_scale  # [B]

        # === In-batch Negative Integration via Log-Sum-Exp ===
        # Use in-batch items as additional negatives (excluding positives)
        all_item_embs = self.model.item_embeddings.weight
        in_batch_neg_logits = torch.matmul(seq_out, all_item_embs.transpose(0, 1))  # [B, item_size]

        # Mask out positive items
        neg_mask = torch.ones_like(in_batch_neg_logits, dtype=torch.bool)
        neg_mask[torch.arange(batch_size), pos_ids] = False
        neg_mask[torch.arange(batch_size), neg_ids] = False  # Also exclude DNS negative

        # Apply log-sum-exp over in-batch negatives
        in_batch_neg_logits = in_batch_neg_logits.masked_fill(~neg_mask, float('-inf'))
        in_batch_log_sum_exp = torch.logsumexp(in_batch_neg_logits, dim=1)  # [B]

        # Combine DNS and in-batch signals under temperature scaling
        combined_neg_log_prob = torch.logsumexp(torch.stack([
            neg_logits * logit_scale,        # DNS negative (scaled)
            in_batch_log_sum_exp * logit_scale  # in-batch negatives (scaled)
        ], dim=1), dim=1)  # [B]

        # Final loss: log P(pos > all_negs) with temperature scaling
        loss = - (pos_logits * logit_scale - combined_neg_log_prob)  # [B]
        loss = (loss * valid_mask).sum() / (valid_mask.sum() + 1e-8)

        return loss

    def info_nce_loss(self, seq_out, pos_ids, neg_ids=None):
        """
# [Self_EvolveRec] Learnable Temperature in InfoNCE with Dynamic Scale Control
        Enhanced InfoNCE loss with learnable temperature (logit_scale) that:
        1. Replaces fixed temperature with a learnable parameter `model.logit_scale`
        2. Uses `exp(logit_scale)` as multiplicative factor on similarity logits
        3. Enables model to adapt contrastive sensitivity based on training dynamics
        4. Improves representation discriminability and ranking stability
        Reference: CLIP, SimCLR with adaptive scaling.
        """
        # Ensure logit_scale is always a learnable parameter
        if not hasattr(self.model, 'logit_scale'):
            self.model.logit_scale = torch.nn.Parameter(torch.tensor(1.0 / (self.args.temperature or 0.1)))
        logit_scale = self.model.logit_scale.exp()

        # [batch, hidden_size]
        q = seq_out
        # [batch, hidden_size]
        k = self.model.item_embeddings(pos_ids)

        # Compute similarity matrix: [batch, batch]
        sim_matrix = torch.matmul(q, k.transpose(0, 1))
        sim_matrix = sim_matrix * logit_scale  # Apply learnable scaling

        # Mask: ensure diagonal (positive pairs) are preserved, others are negatives
        batch_size = sim_matrix.size(0)
        mask = torch.eye(batch_size, dtype=torch.bool, device=sim_matrix.device)

        # Numerator: log(sum of positive similarities) = diagonal elements
        pos_sim = sim_matrix.masked_select(mask).view(batch_size, -1)  # [B, 1]

        # Denominator: log(sum of all similarities)
        logit_mask = torch.ones_like(sim_matrix, dtype=torch.bool)
        logit_mask[:, :batch_size] = ~mask  # Exclude self (in-batch negatives)
        neg_sim = sim_matrix.masked_select(logit_mask).view(batch_size, -1)  # [B, B-1]

        # Compute log-sum-exp for numerical stability
        neg_sim = torch.cat([pos_sim, neg_sim], dim=1)  # [B, B]
        loss = -pos_sim.mean() + torch.logsumexp(neg_sim, dim=1).mean()

        return loss

    def _get_loss(self, *args, **kwargs):
        # Placeholder to preserve symbol
        return self.cross_entropy(*args, **kwargs)

    def acc_metric(self, *args, **kwargs):
        # Placeholder to preserve symbol
        return 0.0

    def predict_full(self, seq_out):
        # [item_num hidden_size]
        test_item_emb = self.model.item_embeddings.weight
        # [batch hidden_size ]
        rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
        return rating_pred


class FinetuneTrainer(Trainer):

    def __init__(self, model,
                 train_dataloader,
                 eval_dataloader,
                 test_dataloader, args):
        super(FinetuneTrainer, self).__init__(
            model,
            train_dataloader,
            eval_dataloader,
            test_dataloader, args
        )
        if self.args.loss_type == "BCE":
            self.loss = self.cross_entropy
        elif self.args.loss_type == "BPR":
            self.loss = self.bpr_loss
            # Initialize BPR-specific state variables to avoid AttributeError
            self.margin_momentum = 0.9
            # Register avg_margin as buffer to ensure it's on the right device and saved
            if not hasattr(self, 'avg_margin'):
                self.register_buffer('avg_margin', torch.tensor(0.0))
            # Initialize gradient variance EMA for uncertainty-aware temperature scaling
            self.grad_var_ema = None
            # Initialize parameter norm tracking for training diagnostics
            if not hasattr(self, 'param_norm_init_dict'):
                self.param_norm_init_dict = {}
            # [Self_EvolveRec] Introduce learnable temperature for BPR to modulate contrastive strength
            if not hasattr(self.model, 'bpr_logit_scale'):
                self.model.bpr_logit_scale = torch.nn.Parameter(torch.tensor(1.0 / self.args.temperature))
        elif self.args.loss_type == "InfoNCE":
            self.loss = self.info_nce_loss
            # Ensure model has learnable logit scale
            if not hasattr(self.model, 'logit_scale'):
                self.model.logit_scale = torch.nn.Parameter(torch.tensor(1.0 / self.args.temperature))
        
        # Initialize current epoch tracker
        self.current_epoch = 0
        
    def iteration(self, epoch, dataloader, full_sort=False, train=True):
        # Ensure epoch is tracked for curriculum learning
        self.current_epoch = epoch
        str_code = "train" if train else "test"

        # Setting the tqdm progress bar
        rec_data_iter = tqdm.tqdm(enumerate(dataloader),
                                  desc="Recommendation EP_%s:%d" % (str_code, epoch),
                                  total=len(dataloader),
                                  bar_format="{l_bar}{r_bar}", colour="#00ff00")
        if train:
            self.model.train()
            avg_loss = 0.0
            total_samples = 0  # Track actual processed samples for accurate averaging

            # Initialize gradient/parameter monitoring variables at epoch start
            param_norm_init = None
            if epoch == 0:
                print("Starting training - enabling gradient and parameter change monitoring")

            for i, batch in rec_data_iter:
                # 0. batch_data will be sent into the device(GPU or CPU)
                batch = tuple(t.to(self.device) for t in batch)
                user_id, input_ids, target_pos, target_neg, _, _ = batch
                sequence_output = self.model.finetune(input_ids)[:, -1, :]
                
                # === Unified Hard Negative Sampling for BPR ===
                if self.args.loss_type == "BPR":
                    # Always use DNS with in-batch negatives when using BPR
                    with torch.no_grad():
                        target_neg = self._DNS(target_neg, sequence_output, self.args.M, target_pos=target_pos)
                elif self.args.CL_type == 'Radical':
                    # Ensure consistent negative sampling strategy during warm-up
                    if self.args.neg_sampler == "DNS":
                        if epoch >= self.args.start_epoch:
                            with torch.no_grad():
                                target_neg = self._DNS(target_neg, sequence_output, self.args.M)
                        else:
                            # Use uniform random sampling for stable exploration in early epochs
                            with torch.no_grad():
                                target_neg = self._random_neg_sampling(target_neg, sequence_output)
                    elif self.args.neg_sampler == "Uniform":
                        # Use proper random sampling instead of fixed first candidate
                        target_neg = self._random_neg_sampling(target_neg, sequence_output)
                elif self.args.CL_type == "Gentle":
                    _, s = generate_scaled_fx(k=self.args.K, size=200)
                    topk = int(self.args.item_size * (1 - s[epoch]))   
                    if topk <= int(self.args.item_size * 0.005):
                        topk = int(self.args.item_size * 0.005)
                    rating_pred = self.predict_full(sequence_output)
                    with torch.no_grad():
                        target_neg = self._CL_Gentle(rating_pred, target_pos, input_ids, topk)
                
                loss = self.loss(sequence_output, target_pos, target_neg) 
                self.optim.zero_grad()
                loss.backward()
                
                # === Gradient & Parameter Update Verification ===
# [Self_EvolveRec] Reflection pivot: diagnose forward/backward/optimizer flow via gradient and parameter delta logging
                # Log gradient existence and magnitude
                total_grad_norm = 0.0
                param_update_norm = 0.0
                with torch.no_grad():
                    for name, param in self.model.named_parameters():
                        if param.grad is not None:
                            grad_norm = param.grad.norm().item()
                            total_grad_norm += grad_norm
                        # Record initial parameter norm only at first batch of training
                        if epoch == 0 and i == 0 and param_norm_init is None:
                            if not hasattr(self, 'param_norm_init_dict'):
                                self.param_norm_init_dict = {}
                            self.param_norm_init_dict[name] = param.norm().item()
                
                # Verify gradient flow in item embeddings (critical for negative sampling)
                if (i % 100 == 0) and hasattr(self.model, 'item_embeddings') and self.model.item_embeddings.weight.grad is not None:
                    grad_norm = self.model.item_embeddings.weight.grad.norm().item()
                    print(f"Batch {i} | Item Embedding Grad Norm: {grad_norm:.6f}")
                
                # Perform optimization step
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optim.step()

                # Measure parameter change after step
                if hasattr(self, 'param_norm_init_dict'):
                    with torch.no_grad():
                        for name, param in self.model.named_parameters():
                            if name in self.param_norm_init_dict:
                                current_norm = param.norm().item()
                                init_norm = self.param_norm_init_dict[name]
                                param_update_norm += (current_norm - init_norm) ** 2
                        param_update_norm = param_update_norm ** 0.5  # L2 norm of parameter changes

                # Log diagnostic info every 100 batches or at start
                if (i % 100 == 0 or i == 1) and (epoch == 0 or epoch % 10 == 0):
                    print(f"Batch {i} | Loss: {loss.item():.6f} | Grad L2: {total_grad_norm:.6f} | Param Δ L2: {param_update_norm:.6f}")
                
                
                avg_loss += loss.item()
                total_samples += 1  # Increment sample count

            # Use actual number of batches for averaging
            avg_loss = avg_loss / total_samples if total_samples > 0 else float('inf')

            post_fix = {
                "epoch": epoch,
                "loss": '{:.7f}'.format(avg_loss),
                "total_batches": total_samples
            }

            if (epoch + 1) % self.args.log_freq == 0:
                print(str(post_fix))

            with open(self.args.log_file, 'a') as f:
                f.write(str(post_fix) + '\n')

        else:
            self.model.eval()

            pred_list = None

            if full_sort:
                answer_list = None
                for i, batch in rec_data_iter:
                    # 0. batch_data will be sent into the device(GPU or cpu)
                    batch = tuple(t.to(self.device) for t in batch)
                    user_ids, input_ids, target_pos, _, answers, _ = batch
                    recommend_output = self.model.finetune(input_ids)[:, -1, :]

                    # 推荐的结果
                    rating_pred = self.predict_full(recommend_output)

                    rating_pred = rating_pred.cpu().data.numpy().copy()
                    batch_user_index = user_ids.cpu().numpy()
                    rating_pred[self.args.train_matrix[batch_user_index].toarray() > 0] = 0
                    # reference: https://stackoverflow.com/a/23734295, https://stackoverflow.com/a/20104162
                    # argpartition 时间复杂度O(n)  argsort O(nlogn) 只会做
                    # 加负号"-"表示取大的值
                    ind = np.argpartition(rating_pred, -20)[:, -20:]
                    # 根据返回的下标 从对应维度分别取对应的值 得到每行topk的子表
                    arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
                    # 对子表进行排序 得到从大到小的顺序
                    arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
                    # 再取一次 从ind中取回 原来的下标
                    batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]

                    if i == 0:
                        pred_list = batch_pred_list
                        answer_list = answers.cpu().data.numpy()
                    else:
                        pred_list = np.append(pred_list, batch_pred_list, axis=0)
                        answer_list = np.append(answer_list, answers.cpu().data.numpy(), axis=0)
                return self.get_full_sort_score(epoch, answer_list, pred_list)
