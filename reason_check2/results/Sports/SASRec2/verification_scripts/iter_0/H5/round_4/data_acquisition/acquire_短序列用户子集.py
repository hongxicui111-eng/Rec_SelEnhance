# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H5/round_4/data_acquisition/acquired_短序列用户子集.json"

PREV_ACQUIRED_FILES = {
    "模型权重 state_dict": "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H5/round_4/data_acquisition/acquired_模型 checkpoint 文件.json",
}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import os
import json

# 步骤 1: 加载测试数据文件
# 读取 Sports_and_Outdoors_test.txt 文件,解析用户 - 物品序列
test_data_file = os.path.join('/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data', 'Sports_and_Outdoors_test.txt')

test_data_list = []

with open(test_data_file, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            user_id = int(parts[0])
            # 中间字段是 history_ids,最后一个字段是 timestamp
            history_ids = [int(x) for x in parts[1:-1]]
            test_data_list.append({
                'user_id': user_id,
                'history_ids': history_ids
            })

# 步骤 2: 计算序列长度
# 对每个用户的历史物品序列计算长度 (len(history_ids))
user_seq_length_map = {}

for item in test_data_list:
    user_id = item['user_id']
    seq_length = len(item['history_ids'])
    user_seq_length_map[user_id] = seq_length

# 步骤 3: 过滤短序列用户
# 筛选序列长度 < 5 的用户,提取 user_id 列表
short_seq_user_ids = []

for user_id, seq_length in user_seq_length_map.items():
    if seq_length < 5:
        short_seq_user_ids.append(user_id)

# 准备最终结果
result = {
    'data_name': '短序列用户子集',
    'data_type': 'computed',
    'short_seq_user_ids': short_seq_user_ids,
    'total_users': len(test_data_list),
    'short_seq_count': len(short_seq_user_ids),
    'user_seq_length_map': user_seq_length_map,
    'success': True
}

# 保存结果
save_result(result)