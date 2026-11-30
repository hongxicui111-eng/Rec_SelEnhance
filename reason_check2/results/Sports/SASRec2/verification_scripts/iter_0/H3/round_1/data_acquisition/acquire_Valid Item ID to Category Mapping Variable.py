# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H3/round_1/data_acquisition/acquired_Valid Item ID to Category Mapping Variable.json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os
from collections import defaultdict

# Step 1: 加载已获取的数据和元数据文件
# 从 DATA_FILE 加载 item_text_map (已有序列化数据)
data = json.load(open(DATA_FILE))
item_text_map = data['item_text_map']
item_text_map_total = data.get('item_text_map_total', len(item_text_map))

# 从 DATA_FILE 加载 wrong_text_cases
wrong_text_cases_sample = data['wrong_text_cases_sample']
wrong_text_cases_count = data['wrong_text_cases_count']

# 读取 id_meta_data.json 元数据文件
id_meta_data_path = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data/id_meta_data.json'
with open(id_meta_data_path, 'r', encoding='utf-8') as f:
    id_meta_data = json.load(f)

# 读取 _snapshot_meta.json 元数据文件
snapshot_meta_path = '/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/source_snapshots/iter_000/_snapshot_meta.json'
with open(snapshot_meta_path, 'r', encoding='utf-8') as f:
    snapshot_meta = json.load(f)

# Step 1 输出:元数据结构理解
metadata_structure = {
    'id_meta_data_keys': list(id_meta_data.keys())[:10],  # 样本键
    'id_meta_data_total': len(id_meta_data),
    'snapshot_meta_keys': list(snapshot_meta.keys()),
    'category_field_example': id_meta_data.get('1', {}).get('categories', '')
}

# Step 2: 解析测试数据文件,提取所有 unique item IDs
test_data_path = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data/Sports_and_Outdoors_test.txt'
test_item_ids = set()

with open(test_data_path, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        # 每行包含多个 item ID (history + target),最后一个字段是时间戳
        # 排除最后一个时间戳字段,其余都是 item IDs
        for part in parts[:-1]:
            item_id = part.strip()
            if item_id and item_id.isdigit():
                test_item_ids.add(item_id)

# Step 2 输出:测试集 item IDs 统计
test_ids_stats = {
    'total_unique_ids': len(test_item_ids),
    'sample_ids': list(test_item_ids)[:20]
}

# Step 3: 构建 ID-to-Category 映射
# 从 categories 字符串提取 Level-3 Category (第三级)
def extract_level3_category(categories_str):
    """
    从 categories 字符串提取 Level-3 Category
    格式: 'Sports & Outdoors > Outdoor Gear > Camping & Hiking > Camp Kitchen > Campfire Cookware'
    Level-3 是第三级: 'Camping & Hiking'
    """
    if not categories_str:
        return None
    parts = categories_str.split(' > ')
    if len(parts) >= 3:
        return parts[2].strip()
    elif len(parts) >= 1:
        return parts[-1].strip()
    return None

# 构建 item_id 到 Level-3 Category 的映射
item_id_to_category = {}
missing_ids = []

for item_id in test_item_ids:
    # 优先从 id_meta_data 查找
    if item_id in id_meta_data:
        categories_str = id_meta_data[item_id].get('categories', '')
        level3_category = extract_level3_category(categories_str)
        item_id_to_category[item_id] = level3_category
    # 备选:从 item_text_map 查找
    elif item_id in item_text_map:
        categories_str = item_text_map[item_id].get('categories', '')
        level3_category = extract_level3_category(categories_str)
        item_id_to_category[item_id] = level3_category
    else:
        missing_ids.append(item_id)

# Step 3 输出:映射构建统计
mapping_stats = {
    'total_test_ids': len(test_item_ids),
    'mapped_ids': len(item_id_to_category),
    'missing_ids': len(missing_ids),
    'coverage_rate': len(item_id_to_category) / len(test_item_ids) if test_item_ids else 0
}

# Step 4: 验证映射覆盖 - 检查 wrong_text_cases 中的 item IDs
wrong_cases_ids = set()
for case in wrong_text_cases_sample:
    # 收集 history_ids
    for hist_id in case.get('history_ids', []):
        wrong_cases_ids.add(str(hist_id))
    # 收集 target_id
    target_id = case.get('target_id')
    if target_id is not None:
        wrong_cases_ids.add(str(target_id))
    # 收集 predictions_ids
    for pred_id in case.get('predictions_ids', []):
        wrong_cases_ids.add(str(pred_id))

# 检查 wrong_cases_ids 的覆盖情况
wrong_cases_missing = []
for item_id in wrong_cases_ids:
    if item_id not in item_id_to_category:
        # 尝试从元数据补充
        if item_id in id_meta_data:
            categories_str = id_meta_data[item_id].get('categories', '')
            level3_category = extract_level3_category(categories_str)
            item_id_to_category[item_id] = level3_category
        elif item_id in item_text_map:
            categories_str = item_text_map[item_id].get('categories', '')
            level3_category = extract_level3_category(categories_str)
            item_id_to_category[item_id] = level3_category
        else:
            wrong_cases_missing.append(item_id)

# 最终验证统计
final_validation = {
    'wrong_cases_total_ids': len(wrong_cases_ids),
    'wrong_cases_mapped': len(wrong_cases_ids) - len(wrong_cases_missing),
    'wrong_cases_missing': len(wrong_cases_missing),
    'wrong_cases_coverage_rate': (len(wrong_cases_ids) - len(wrong_cases_missing)) / len(wrong_cases_ids) if wrong_cases_ids else 0
}

# 构建最终结果
result = {
    'data_name': 'Valid Item ID to Category Mapping Variable',
    'data_type': 'file_data',
    'success': True,
    'item_id_to_category': item_id_to_category,
    'metadata_info': metadata_structure,
    'test_ids_stats': test_ids_stats,
    'mapping_stats': mapping_stats,
    'final_validation': final_validation,
    'missing_ids_sample': missing_ids[:50] if missing_ids else [],
    'wrong_cases_missing_sample': wrong_cases_missing[:50] if wrong_cases_missing else []
}

# 保存结果
save_result(result)