# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H1/round_2/data_acquisition/acquired_overall_metrics (baseline_modified 区分).json"

PREV_ACQUIRED_FILES = {}

def save_result(result_dict):
    # 保存验证结果到 JSON 文件
    import json, os, sys
    os.makedirs(os.path.dirname(OUTPUT_FILE) or '.', exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)


import json
import os

# 加载主数据文件
data = json.load(open(DATA_FILE))

# 步骤1: 提取基线模型 NDCG@10
# 首先尝试从 DATA_FILE 的 overall_metrics 中获取
baseline_ndcg10 = None
if 'overall_metrics' in data and 'NDCG@10' in data['overall_metrics']:
    baseline_ndcg10 = data['overall_metrics']['NDCG@10']

# 如果 DATA_FILE 中没有,尝试从 PREV_ACQUIRED_FILES 中的 surprise_eval 文件获取
if baseline_ndcg10 is None and 'surprise_eval_Sports_and_Outdoors_iter0.json' in PREV_ACQUIRED_FILES:
    surprise_eval_path = PREV_ACQUIRED_FILES['surprise_eval_Sports_and_Outdoors_iter0.json']
    try:
        with open(surprise_eval_path, 'r') as f:
            surprise_data = json.load(f)
        if 'test_full' in surprise_data and 'NDCG@10' in surprise_data['test_full']:
            baseline_ndcg10 = surprise_data['test_full']['NDCG@10']
    except (FileNotFoundError, json.JSONDecodeError):
        pass

# 步骤2: 提取修改模型 NDCG@10
# 尝试从 PREV_ACQUIRED_FILES 中的 combined_analysis 文件获取
modified_ndcg10 = None
if 'combined_analysis_Sports_and_Outdoors_iter0.json' in PREV_ACQUIRED_FILES:
    combined_path = PREV_ACQUIRED_FILES['combined_analysis_Sports_and_Outdoors_iter0.json']
    try:
        with open(combined_path, 'r') as f:
            combined_data = json.load(f)
        # 尝试从 evaluation_report 中提取
        if 'evaluation_report' in combined_data and 'overall_metrics' in combined_data['evaluation_report']:
            eval_metrics = combined_data['evaluation_report']['overall_metrics']
            if 'NDCG@10' in eval_metrics:
                modified_ndcg10 = eval_metrics['NDCG@10']
    except (FileNotFoundError, json.JSONDecodeError):
        pass

# 步骤3: 构建结果
metrics = {
    'baseline_NDCG@10': baseline_ndcg10,
    'modified_NDCG@10': modified_ndcg10,
    'success': True,
    'failure_reason': None
}

# 检查是否成功获取至少一个指标
if baseline_ndcg10 is None:
    metrics['failure_reason'] = '未找到基线模型 NDCG@10 指标'
    metrics['success'] = False

if modified_ndcg10 is None:
    if metrics['success']:
        metrics['failure_reason'] = '未找到修改模型 NDCG@10 指标'
        metrics['success'] = False
    else:
        metrics['failure_reason'] = '未找到基线和修改模型 NDCG@10 指标'

# 添加元信息
metrics['extraction_method'] = '从 DATA_FILE overall_metrics 和 PREV_ACQUIRED_FILES 中提取'

# 保存结果
save_result(metrics)