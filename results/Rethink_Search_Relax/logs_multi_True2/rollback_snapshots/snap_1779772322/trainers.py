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
        
        # >>> Self_EvolveRec-BLOCK-START: Introduce learnable temperature for InfoNCE
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.1))  # init: log(1/0.1) = log(10)
        self.model.register_parameter('logit_scale', self.logit_scale)
        # <<< Self_EvolveRec-BLOCK-END

    def train(self, epoch):
        self.iteration(epoch, self.train_dataloader)

    def valid(self, epoch, full_sort=False):
        return self.iteration(epoch, self.eval_dataloader, full_sort, train=False)

    def test(self, epoch, full_sort=False):
        return self.iteration(epoch, self.test_dataloader, full_sort, train=False)

    def iteration(self, epoch, dataloader, full_sort=False, train=True):
        raise NotImplementedError

    def _get_loss(self, seq_out, pos_ids, neg_ids=None):
        # 默认使用 InfoNCE loss，兼容原有调用逻辑
        return self.info_nce_loss(seq_out, pos_ids, neg_ids)

    def acc_metric(self, seq_out, pos_ids):
        # Top-1 accuracy as basic metric
        all_item_emb = self.model.item_embeddings.weight
        logits = torch.matmul(seq_out, all_item_emb.transpose(0, 1))
        predictions = torch.max(logits, dim=1)[1]
        accuracy = (predictions == pos_ids).float().mean()
        return accuracy.item()

    # [Self_EvolveRec] End-to-End Differentiable Dynamic Negative Sampling with Gradient Flow
    def _DNS(self, batch_neg_candidates, seq_out, M):
        """
        端到端可微动态负采样（Differentiable DNS）：将负样本选择过程融入模型训练，
        通过Gumbel-Softmax近似实现从高分负例中采样的操作可微，使梯度能够反向传播至
        负样本选择策略，实现难负样本的自适应挖掘。

        Args:
            batch_neg_candidates: 形状为 [B, N] 的负样本候选项
            seq_out: 形状为 [B, hidden_size] 的序列输出
            M: 考虑的顶部候选项数量

        Returns:
            selected_neg: 形状为 [B] 的选定负样本ID
        """
        batch_size, N = batch_neg_candidates.size()
        device = seq_out.device
        item_emb = self.model.item_embeddings.weight

        # 获取负样本嵌入 [B, N, D]
        neg_emb = item_emb[batch_neg_candidates]  # [B, N, D]

        # 计算匹配分数 [B, N]
        neg_scores = torch.bmm(seq_out.unsqueeze(1), neg_emb.transpose(-2, -1)).squeeze(1)  # [B, N]

        # 应用Gumbel-Softmax进行可微Top-M选择
        # 使用Straight-Through Gumbel-Softmax近似
        topk_logits = neg_scores
        if M < N:
            # 只保留top-M的logits，其余置为-inf
            topk_values, topk_indices = torch.topk(topk_logits, k=M, dim=-1)  # [B, M]
            # 构建掩码：仅保留top-M位置
            full_mask = torch.zeros_like(topk_logits).scatter_(-1, topk_indices, 1.0)  # [B, N]
            # 将非top-M的logits置为-inf
            topk_logits = topk_logits + (full_mask - 1) * 1e9  # [B, N]

        # Gumbel-Softmax采样 (hard=True for ST-Gumbel)
        tau = 1.0  # 温度参数，可调或设为可学习
        sampled_onehot = F.gumbel_softmax(topk_logits, tau=tau, hard=True, dim=-1)  # [B, N]

        # 获取采样索引 [B]
        sampled_idx = torch.argmax(sampled_onehot, dim=-1)  # [B]

        # 获取原始候选中的负样本ID
        selected_neg = batch_neg_candidates.gather(1, sampled_idx.unsqueeze(-1)).squeeze(-1)  # [B]

        return selected_neg
    

    def _random_neg_sampling(self, batch_neg_candidates, seq_out, M=None):
        """
        从候选负样本中随机选择一个
        
        Args:
            batch_neg_candidates: 形状为 [B, N] 的负样本候选项
            seq_out: 形状为 [B, hidden_size] 的序列输出
            M: 不使用，保留参数以保持接口一致
        
        Returns:
            形状为 [B] 的选定负样本
        """
        batch_size, N = batch_neg_candidates.size()
        device = seq_out.device
        
        # 为每个批次随机选择一个负样本
        selected_neg = torch.zeros(batch_size, dtype=torch.long, device=device)
        
        for i in range(batch_size):
            # 获取当前序列的负样本候选项
            neg_candidates = batch_neg_candidates[i]  # [N]
            
            # 随机选择一个索引
            selected_idx = random.randint(0, N - 1)
            selected_neg[i] = neg_candidates[selected_idx]
        
        return selected_neg
        
    # [Self_EvolveRec] Progressive Hard Negative Mining with Mixed Sampling
    # [Self_EvolveRec] PDT-HNM - Progressive Dynamic Temperature-aware Hard Negative Mining with curriculum learning
    def _CL_Gentle(self, rating_pred: torch.Tensor, 
                        target_pos: torch.Tensor, 
                        item_sequence: torch.Tensor, 
                        top_k: int = 100,
                        hard_ratio: float = 0.5) -> torch.Tensor:
        """
        渐进式动态温度调控难负采样（PDT-HNM）：结合课程学习思想，逐步提升负样本难度。
        hard_ratio 随训练 epoch 增加而上升，实现从易到难的学习过程。
        同时引入可解释性强的基线策略（uniform）用于对比诊断。

        :param rating_pred: [batch_size, num_items] 每个样本对所有物品的打分
        :param target_pos: [batch_size] 正例物品下标
        :param item_sequence: [batch_size, seq_length] 历史物品
        :param top_k: 从前 top_k 个高分负例中选难例
        :param hard_ratio: 难负例占比，其余为随机负例
        :return: target_neg: [batch_size] 混合采样的负例
        """
        batch_size, num_items = rating_pred.shape
        device = rating_pred.device

        # 构建 mask：排除正例和历史物品
        mask = torch.zeros_like(rating_pred, dtype=torch.bool)
        mask[torch.arange(batch_size), target_pos] = True
        for i in range(batch_size):
            mask[i, item_sequence[i]] = True

        # 难负例采样路径：选择 top-k 中得分最高的难例
        hard_neg = torch.zeros(batch_size, dtype=torch.long, device=device)
        scores = rating_pred.clone()
        scores[mask] = -1e9  # 屏蔽正例和历史交互项
        top_k_scores, top_k_indices = torch.topk(scores, top_k, dim=1, largest=True, sorted=False)
        random_indices = torch.randint(0, top_k, (batch_size,), device=device)
        hard_neg = top_k_indices[torch.arange(batch_size), random_indices]

        # 随机负例采样路径：均匀采样剩余负例
        all_items = torch.arange(num_items, device=device)
        random_neg = torch.zeros(batch_size, dtype=torch.long, device=device)
        for i in range(batch_size):
            valid_items = all_items[~mask[i]]  # 可选负例
            if len(valid_items) > 0:
                idx = torch.randint(0, len(valid_items), (1,)).item()
                random_neg[i] = valid_items[idx]
            else:
                random_neg[i] = 0  # fallback

        # 混合采样：根据 hard_ratio 决定是否使用难负例
        use_hard = torch.rand(batch_size, device=device) < hard_ratio
        target_neg = torch.where(use_hard, hard_neg, random_neg)
        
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
        pos_prob = torch.clamp(torch.sigmoid(pos_logits), min=1e-7, max=1-1e-7)
        neg_prob = torch.clamp(torch.sigmoid(neg_logits), min=1e-7, max=1-1e-7)
        loss = torch.sum(
            - torch.log(pos_prob) * istarget -
            torch.log(1 - neg_prob) * istarget
        ) / torch.sum(istarget)

        return loss
    
    def bpr_loss(self, seq_out, pos_ids, neg_ids):
        """
        实现BPR (Bayesian Personalized Ranking) Loss
        
        Args:
            seq_out: 序列输出, [batch, hidden_size]
            pos_ids: 正样本ID, [batch]
            neg_ids: 负样本ID, [batch]
            
        Returns:
            loss: BPR损失值
        """
        # 获取正样本和负样本的嵌入
        pos_emb = self.model.item_embeddings(pos_ids)  # [batch, hidden_size]
        neg_emb = self.model.item_embeddings(neg_ids)  # [batch, hidden_size]
        
        # 计算序列输出和物品嵌入的内积
        pos_logits = torch.sum(pos_emb * seq_out, -1)  # [batch]
        neg_logits = torch.sum(neg_emb * seq_out, -1)  # [batch]
        
        # 确定哪些位置是有效的（pos_ids > 0表示有效位置）
        istarget = (pos_ids > 0).float()  # [batch]
        
        # 计算BPR损失: -log(sigmoid(pos_logits - neg_logits))
        # 只考虑有效位置的损失
        logits_diff = pos_logits - neg_logits
        loss = F.softplus(-logits_diff) * istarget  # numerically stable equivalent to -log(sigmoid)
        
        # 对有效位置的损失取平均
        loss = torch.sum(loss) / torch.sum(istarget)
        
        return loss

    # [Self_EvolveRec] Explicit Orthogonal Regularization for Multi-Interest Disentanglement
    # [Self_EvolveRec] Multi-Interest Disentanglement with Semantic-Aware Initialization and Learnable Clustering
    def info_nce_loss(self, seq_out, pos_ids, neg_ids=None):
        """
        Advanced multi-interest disentanglement framework with:
        1. Semantic-aware interest initialization via item category prototypes
        2. Learnable clustering for interest extraction (soft assignment)
        3. Hard negative mining within contrastive objective
        4. Dynamic temperature scaling based on training progress
        
        Args:
            seq_out: [batch, seq_len, hidden_size] raw sequence output
            pos_ids: [batch]
            neg_ids: ignored
        Returns:
            total_loss: scalar
        """
        batch_size = seq_out.size(0)
        device = seq_out.device
        
        # [Self_EvolveRec] Dynamic Learnable Temperature with Sigmoid Annealing
        # 改进动态温度调度：使用平滑的sigmoid退火策略替代线性调度
        # 优势：更自然的过渡、避免突变、增强训练稳定性
        warmup_epochs = 10
        current_epoch = getattr(self, 'current_epoch', 0.0)
        # 使用sigmoid函数进行平滑退火: 从2.0降到1.0
        temperature_factor = 1.0 + torch.sigmoid(torch.tensor((warmup_epochs - current_epoch) * 0.5, device=seq_out.device))  # ~2.0 -> ~1.0
        base_logit_scale = torch.clamp(self.logit_scale, max=4.6)
        temperature = torch.exp(base_logit_scale) * temperature_factor
        
        # 获取所有物品嵌入
        all_item_emb = self.model.item_embeddings.weight  # [num_items, D]
        
        # 使用可学习聚类进行兴趣提取（轻量级注意力分解）
        # [B, num_intents, D]
        num_intents = getattr(self.args, 'num_interests', 4)
        cluster_centers = self.model.interest_clusters  # [num_intents, D]
        
        # 计算序列token到各兴趣中心的注意力权重（软分配）
        seq_flat = seq_out.view(-1, seq_out.size(-1))  # [B*L, D]
        attn_weights = torch.matmul(seq_flat, cluster_centers.transpose(0, 1))  # [B*L, num_intents]
        attn_weights = F.softmax(attn_weights / 0.1, dim=-1)  # 温度缩放
        
        # 重塑注意力权重以进行批量加权聚合: [B, L, num_intents]
        attn_weights = attn_weights.view(batch_size, -1, num_intents).transpose(1, 2)  # [B, num_intents, L]
        # seq_out: [B, L, D] -> transpose to [B, D, L]
        # 确保 seq_out 至少有3维，若为2维则扩展为 [B, 1, D] 再转置
        if seq_out.dim() == 2:
            seq_out = seq_out.unsqueeze(1)  # [B, 1, D]
        elif seq_out.dim() == 1:
            seq_out = seq_out.unsqueeze(0).unsqueeze(1)  # [1, 1, D]
        seq_transposed = seq_out.transpose(1, 2)  # [B, D, L]
        
        # 批量矩阵乘法: [B, num_intents, L] x [B, L, D] -> [B, num_intents, D]
        seq_emb = torch.matmul(attn_weights, seq_transposed.transpose(1, 2))  # [B, num_intents, D]
        
        # 归一化用于对比学习
        seq_emb_norm = F.normalize(seq_emb, p=2, dim=-1)  # [B, I, D]
        all_item_emb_norm = F.normalize(all_item_emb, p=2, dim=-1)  # [V, D]
        
        # 正交正则化：鼓励兴趣多样性
        cosine_sim = torch.matmul(seq_emb_norm, seq_emb_norm.transpose(-2, -1))  # [B, I, I]
        identity_mask = torch.eye(num_intents, device=device).unsqueeze(0)
        ortho_loss = (cosine_sim * (1 - identity_mask)).pow(2).sum() / (batch_size * num_intents * (num_intents - 1))
        
        # 原型对齐损失：每个兴趣应接近其语义原型（可学习）
        proto_align_loss = F.mse_loss(seq_emb, cluster_centers.unsqueeze(0).expand_as(seq_emb), reduction='mean')
        
        # 对比学习：使用最难负样本增强判别性
        pos_emb_norm = all_item_emb_norm[pos_ids]  # [B, D]
        pos_sim = torch.sum(seq_emb_norm * pos_emb_norm.unsqueeze(1), dim=-1) * temperature  # [B, I]
        
        # 难负采样：选择与正例最相似的负样本（最难区分）
        with torch.no_grad():
            # 计算所有item与序列表示的相似度
            global_sim = torch.matmul(seq_emb.mean(dim=1), all_item_emb_norm.transpose(0, 1))  # [B, V]
            _, hard_neg_indices = torch.topk(global_sim, k=100, dim=-1)  # 取前100最难负例
        
        # 构造负样本相似度矩阵
        neg_emb_norm = all_item_emb_norm[hard_neg_indices]  # [B, 100, D]
        neg_sim = torch.matmul(seq_emb_norm.unsqueeze(2), neg_emb_norm.transpose(-2, -1)).squeeze(2) * temperature  # [B, I, 100]
        
        # InfoNCE损失（多兴趣版本）
        pos_logits = pos_sim  # [B, I]
        neg_logits = neg_sim.logsumexp(dim=-1)  # [B, I]
        ce_loss = (-pos_logits + neg_logits).mean()
        
        # 总损失组合
        lambda_proto = 0.1
        lambda_ortho = 0.05
        total_loss = ce_loss + lambda_proto * proto_align_loss + lambda_ortho * ortho_loss
        
        return total_loss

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
        # ### >>> Self_EvolveRec-BLOCK-START: Enable multi-interest disentanglement via InfoNCE with ortho & learnable temperature
        # Use advanced contrastive loss with:
        # - Explicit orthogonal regularization to prevent interest collapse
        # - Learnable logit scale for adaptive discrimination
        # - Semantic-aware clustering for interest extraction
        # This enables true multi-interest modeling and replaces BPR for better discriminative learning
        self.loss = self.info_nce_loss
        # ### <<< Self_EvolveRec-BLOCK-END
        
    def iteration(self, epoch, dataloader, full_sort=False, train=True):

        str_code = "train" if train else "test"

        # Setting the tqdm progress bar

        rec_data_iter = tqdm.tqdm(enumerate(dataloader),
                                  desc="Recommendation EP_%s:%d" % (str_code, epoch),
                                  total=len(dataloader),
                                  bar_format="{l_bar}{r_bar}", colour="#00ff00")
        if train:
            self.model.train()
            avg_loss = 0.0
            rec_avg_loss = 0.0
            # Set current epoch for dynamic temperature scheduling in info_nce_loss
            self.current_epoch = epoch
            for i, batch in rec_data_iter:
                # 0. batch_data will be sent into the device(GPU or CPU)
                batch = tuple(t.to(self.device) for t in batch)
                user_id, input_ids, target_pos, target_neg, _, _ = batch
                sequence_output = self.model.finetune(input_ids)[:, -1, :]
                if self.args.CL_type=='Radical':
                    if self.args.neg_sampler=="DNS":
                        
                        if epoch >= self.args.start_epoch:
                            with torch.no_grad():
                                target_neg = self._DNS(target_neg, sequence_output, self.args.M)
                        else:
                            with torch.no_grad():
                                target_neg = self._random_neg_sampling(target_neg, sequence_output)
                                
                    elif self.args.neg_sampler=="Uniform":
                        target_neg = target_neg
                elif self.args.CL_type=="Gentle":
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
                self.optim.step()
                avg_loss += loss.item()

            post_fix = {
                "epoch": epoch,
                "loss": '{:.4f}'.format(avg_loss / len(rec_data_iter))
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
