# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_4/result_H1.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json, os

# 加载数据
data = json.load(open(DATA_FILE))

# 构建结果字典
result_dict = {
    "wrong_text_cases_sample": data.get("wrong_text_cases_sample", []),
    "wrong_text_cases_count": data.get("wrong_text_cases_count", 0),
    "overall_metrics": data.get("overall_metrics", {}),
    "item_text_map": data.get("item_text_map", {}),
    "item_text_map_total": data.get("item_text_map_total", 0)
}

# 保存结果
save_result(result_dict)