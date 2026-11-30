# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H4/round_1/result_H4.json"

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
import numpy as np
from scipy import stats
import torch
import torch.nn as nn

def main():
    result = {
        "hypothesis_id": "H4",
        "statistics": {},
        "interpretation": "",
        "raw_data_sample": [],
        "success": False
    }
    
    try:
        _data = json.load(open(DATA_FILE, 'r', encoding='utf-8'))
        
        item_text_map = _data.get("item_text_map", {})
        model_info = _data.get("_model_info", {})
        
        checkpoint_path = model_info.get("checkpoint", "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/output/SASRec-Sports_and_Outdoors-01780494018.0274806.pt")
        data_dir = model_info.get("data_dir", "/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data")
        meta_path = os.path.join(data_dir, "id_meta_data.json")
        
        embeddings = None
        embedding_ids = None
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                state_dict = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint.state_dict() if hasattr(checkpoint, 'state_dict') else checkpoint
                
                for key in state_dict:
                    if 'item_embeddings' in key and 'weight' in key:
                        emb_tensor = state_dict[key]
                        if isinstance(emb_tensor, torch.Tensor):
                            embeddings = emb_tensor.cpu().numpy()
                        else:
                            embeddings = np.array(emb_tensor)
                        embedding_ids = list(range(embeddings.shape[0]))
                        break
                
                if embeddings is None:
                    for key in state_dict:
                        if 'item_embeddings' in key:
                            emb_tensor = state_dict[key]
                            if hasattr(emb_tensor, 'weight'):
                                embeddings = emb_tensor.weight.cpu().numpy()
                                embedding_ids = list(range(embeddings.shape[0]))
                                break
            except Exception as e:
                pass
        
        item_to_cat_map = {}
        meta_loaded = False
        if meta_path and os.path.exists(meta_path):
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta_data = json.load(f)
                    for item_id, item_info in meta_data.items():
                        if isinstance(item_info, dict) and 'categories' in item_info:
                            cats = item_info['categories'].split(' > ')
                            if len(cats) >= 3:
                                level3_cat = cats[2].strip()
                                item_to_cat_map[str(item_id)] = level3_cat
                meta_loaded = True
            except Exception as e:
                pass
        
        if embeddings is None:
            result["interpretation"] = "无法加载 Item Embedding 矩阵,checkpoint 文件不可访问或格式不匹配"
            result["raw_data_sample"] = {"checkpoint_exists": os.path.exists(checkpoint_path), "meta_exists": meta_loaded}
            save_result(result)
            return
        
        if len(item_to_cat_map) == 0:
            result["interpretation"] = "无法加载 category mapping,id_meta_data.json 不可访问或格式不匹配"
            result["raw_data_sample"] = {"checkpoint_exists": os.path.exists(checkpoint_path), "meta_exists": meta_loaded, "embedding_shape": embeddings.shape if embeddings is not None else None}
            save_result(result)
            return
        
        valid_items = []
        for item_id in embedding_ids:
            item_id_str = str(item_id)
            if item_id_str in item_to_cat_map:
                valid_items.append(item_id_str)
        
        if len(valid_items) < 10:
            result["interpretation"] = "有效物品数量太少,无法进行统计分析"
            result["raw_data_sample"] = {"valid_items_count": len(valid_items), "total_embeddings": embeddings.shape[0], "total_categories": len(item_to_cat_map)}
            save_result(result)
            return
        
        cat_to_items = {}
        for item_id in valid_items:
            cat = item_to_cat_map[item_id]
            if cat not in cat_to_items:
                cat_to_items[cat] = []
            cat_to_items[cat].append(item_id)
        
        intra_sims = []
        inter_sims = []
        
        max_pairs_per_cat = 50
        for cat, items in cat_to_items.items():
            if len(items) >= 2:
                pairs_sampled = 0
                for i in range(min(len(items), 20)):
                    for j in range(i+1, min(len(items), 20)):
                        if pairs_sampled >= max_pairs_per_cat:
                            break
                        idx_i = int(items[i])
                        idx_j = int(items[j])
                        if idx_i < embeddings.shape[0] and idx_j < embeddings.shape[0]:
                            emb_i = embeddings[idx_i]
                            emb_j = embeddings[idx_j]
                            norm_i = np.linalg.norm(emb_i)
                            norm_j = np.linalg.norm(emb_j)
                            if norm_i > 0 and norm_j > 0:
                                sim = np.dot(emb_i, emb_j) / (norm_i * norm_j)
                                intra_sims.append(float(sim))
                        pairs_sampled += 1
        
        all_items = valid_items
        max_inter_samples = min(len(intra_sims), 500)
        inter_pairs_sampled = 0
        
        np.random.seed(42)
        sampled_indices = np.random.choice(len(all_items), min(len(all_items), 100), replace=False)
        
        for i_idx in sampled_indices:
            for j_idx in sampled_indices:
                if inter_pairs_sampled >= max_inter_samples:
                    break
                if i_idx >= j_idx:
                    continue
                item_i = all_items[i_idx]
                item_j = all_items[j_idx]
                cat_i = item_to_cat_map[item_i]
                cat_j = item_to_cat_map[item_j]
                if cat_i != cat_j:
                    idx_i = int(item_i)
                    idx_j = int(item_j)
                    if idx_i < embeddings.shape[0] and idx_j < embeddings.shape[0]:
                        emb_i = embeddings[idx_i]
                        emb_j = embeddings[idx_j]
                        norm_i = np.linalg.norm(emb_i)
                        norm_j = np.linalg.norm(emb_j)
                        if norm_i > 0 and norm_j > 0:
                            sim = np.dot(emb_i, emb_j) / (norm_i * norm_j)
                            inter_sims.append(float(sim))
                    inter_pairs_sampled += 1
        
        if len(intra_sims) < 10 or len(inter_sims) < 10:
            result["interpretation"] = "样本数量太少,无法进行统计检验"
            result["raw_data_sample"] = {"intra_count": len(intra_sims), "inter_count": len(inter_sims), "category_count": len(cat_to_items)}
            save_result(result)
            return
        
        mean_intra = float(np.mean(intra_sims))
        mean_inter = float(np.mean(inter_sims))
        std_intra = float(np.std(intra_sims))
        std_inter = float(np.std(inter_sims))
        diff = mean_intra - mean_inter
        
        t_stat, p_val = stats.ttest_ind(intra_sims, inter_sims)
        p_val = float(p_val)
        
        conclusion = "partial"
        if mean_intra > 0.85 and mean_inter > 0.80 and p_val > 0.05:
            conclusion = "confirmed"
        elif mean_intra < 0.85 or (diff > 0.1 and p_val < 0.01):
            conclusion = "refute"
        
        result["statistics"] = {
            "mean_intra_similarity": round(mean_intra, 4),
            "mean_inter_similarity": round(mean_inter, 4),
            "similarity_difference": round(diff, 4),
            "t_test_p_value": round(p_val, 6),
            "t_test_statistic": round(float(t_stat), 4),
            "std_intra": round(std_intra, 4),
            "std_inter": round(std_inter, 4),
            "sample_count_intra": len(intra_sims),
            "sample_count_inter": len(inter_sims),
            "conclusion": conclusion
        }
        
        if conclusion == "confirmed":
            result["interpretation"] = f"组内平均相似度 ({mean_intra:.4f}) > 0.85 且组间平均相似度 ({mean_inter:.4f}) > 0.80,P 值 ({p_val:.4f}) > 0.05,表明 Embedding 空间存在坍缩,同类与不同类物品区分度不足。"
        elif conclusion == "refute":
            result["interpretation"] = f"组内平均相似度 ({mean_intra:.4f}) {'< 0.85' if mean_intra < 0.85 else '>= 0.85'},组间差异 ({diff:.4f}) {'> 0.1' if diff > 0.1 else '<= 0.1'},P 值 ({p_val:.4f}) {'< 0.01' if p_val < 0.01 else '>= 0.01'},表明 Embedding 空间语义区分度良好。"
        else:
            result["interpretation"] = f"组内平均相似度 ({mean_intra:.4f}) > 0.85 但组间平均相似度 ({mean_inter:.4f}) 显著较低,模型仍能区分不同类别,未完全坍缩。"
        
        result["raw_data_sample"] = {
            "intra_sims_sample": [round(s, 4) for s in intra_sims[:10]],
            "inter_sims_sample": [round(s, 4) for s in inter_sims[:10]],
            "category_distribution": {cat: len(items) for cat, items in list(cat_to_items.items())[:5]},
            "embedding_shape": list(embeddings.shape),
            "valid_items_count": len(valid_items)
        }
        
        result["success"] = True
        save_result(result)
        
    except Exception as e:
        result["interpretation"] = f"执行过程中发生错误:{str(e)}"
        result["success"] = False
        save_result(result)

if __name__ == "__main__":
    main()