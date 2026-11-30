# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/acquired_用户级 NDCG@10 分数列表.json"

PREV_ACQUIRED_FILES = {
    "每个用户的预测 item IDs 列表": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/acquired_基线 SASRec 模型预测结果.json",
    "每个用户的预测 item IDs 列表 (时间衰减模型)": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/acquired_时间衰减模型预测结果.json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os

# 数据文件路径
PREV_ACQUIRED_FILES = {
    "每个用户的预测 item IDs 列表": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/acquired_基线 SASRec 模型预测结果.json",
    "每个用户的预测 item IDs 列表 (时间衰减模型)": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/acquired_时间衰减模型预测结果.json",
}

OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_5/data_acquisition/用户级 NDCG@10 分数列表.json"

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)

def compute_ndcg_at_10(rank):
    """计算单个目标的 NDCG@10"""
    if rank <= 0 or rank > 10:
        return 0.0
    return 1.0 / (2 ** rank - 1)

def main():
    result = {
        "success": True,
        "data_name": "Sports_and_Outdoors",
        "data_type": "user_level_ndcg_at_10",
        "baseline_scores": [],
        "time_decay_scores": [],
        "comparison": []
    }
    
    try:
        # 加载基线模型预测数据
        with open(PREV_ACQUIRED_FILES["每个用户的预测 item IDs 列表"], 'r', encoding='utf-8') as f:
            baseline_pred_data = json.load(f)
        
        # 加载时间衰减模型预测数据
        with open(PREV_ACQUIRED_FILES["每个用户的预测 item IDs 列表 (时间衰减模型)"], 'r', encoding='utf-8') as f:
            time_decay_pred_data = json.load(f)
        
        # 检查数据是否成功加载
        if not baseline_pred_data.get("success", False):
            result["success"] = False
            result["error"] = "基线模型预测数据加载失败"
            save_result(result)
            return
        
        if not time_decay_pred_data.get("success", False):
            result["success"] = False
            result["error"] = "时间衰减模型预测数据加载失败"
            save_result(result)
            return
        
        # 获取 predictions 字段 (注意:这是 list 而不是 dict)
        baseline_predictions = baseline_pred_data.get("predictions", [])
        time_decay_predictions = time_decay_pred_data.get("predictions", [])
        
        # 确保 predictions 是 list
        if not isinstance(baseline_predictions, list):
            result["success"] = False
            result["error"] = "基线 predictions 应该是 list 类型"
            save_result(result)
            return
        
        if not isinstance(time_decay_predictions, list):
            result["success"] = False
            result["error"] = "时间衰减 predictions 应该是 list 类型"
            save_result(result)
            return
        
        # 计算每个用户的 NDCG@10
        for i in range(min(len(baseline_predictions), len(time_decay_predictions))):
            baseline_case = baseline_predictions[i]
            time_decay_case = time_decay_predictions[i]
            
            # 获取 target_rank (目标物品的排名)
            baseline_rank = baseline_case.get("target_rank", -1)
            time_decay_rank = time_decay_case.get("target_rank", -1)
            
            # 计算 NDCG@10
            baseline_ndcg = compute_ndcg_at_10(baseline_rank)
            time_decay_ndcg = compute_ndcg_at_10(time_decay_rank)
            
            result["baseline_scores"].append({
                "user_id": baseline_case.get("user_id"),
                "ndcg_at_10": baseline_ndcg
            })
            
            result["time_decay_scores"].append({
                "user_id": time_decay_case.get("user_id"),
                "ndcg_at_10": time_decay_ndcg
            })
            
            result["comparison"].append({
                "user_id": baseline_case.get("user_id"),
                "baseline_ndcg": baseline_ndcg,
                "time_decay_ndcg": time_decay_ndcg,
                "improvement": time_decay_ndcg - baseline_ndcg
            })
        
        # 保存结果
        save_result(result)
        
    except Exception as e:
        result["success"] = False
        result["error"] = str(e)
        save_result(result)

if __name__ == "__main__":
    main()