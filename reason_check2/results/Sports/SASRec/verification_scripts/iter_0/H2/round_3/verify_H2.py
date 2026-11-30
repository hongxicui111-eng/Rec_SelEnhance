# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec/verification_scripts/iter_0/H2/round_3/result_H2.json"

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
import math
from collections import defaultdict

try:
    import numpy as np
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    np = None

try:
    _data = json.load(open(DATA_FILE, 'r', encoding='utf-8'))
except Exception as e:
    result = {
        "hypothesis_id": "H2",
        "success": False,
        "statistics": {},
        "interpretation": f"Failed to load data: {str(e)}",
        "raw_data_sample": []
    }
    save_result(result)
    sys.exit(0)

wrong_text_cases = _data.get("wrong_text_cases_sample", _data.get("wrong_text_cases", []))
overall_metrics = _data.get("overall_metrics", {})
_model_info = _data.get("_model_info", {})

if not isinstance(wrong_text_cases, list) or len(wrong_text_cases) == 0:
    result = {
        "hypothesis_id": "H2",
        "success": False,
        "statistics": {},
        "interpretation": "No valid wrong_text_cases data available",
        "raw_data_sample": []
    }
    save_result(result)
    sys.exit(0)

result = {
    "hypothesis_id": "H2",
    "success": True,
    "statistics": {},
    "interpretation": "",
    "raw_data_sample": [],
    "sequence_length_distribution": {
        "short_seq_count": 0,
        "long_seq_count": 0,
        "medium_seq_count": 0,
        "total_samples": 0
    },
    "layer_metrics": {
        "short_seq": {
            "sample_count": 0,
            "hit_rate": 0.0,
            "avg_target_rank": 0.0
        },
        "long_seq": {
            "sample_count": 0,
            "hit_rate": 0.0,
            "avg_target_rank": 0.0
        },
        "medium_seq": {
            "sample_count": 0,
            "hit_rate": 0.0,
            "avg_target_rank": 0.0
        }
    },
    "improvement_comparison": {
        "short_seq_improvement": None,
        "long_seq_improvement": None,
        "difference_significant": False
    },
    "conclusion": "insufficient_data",
    "data_limitation_note": ""
}

seq_lengths = []
for case in wrong_text_cases:
    if isinstance(case, dict) and 'history_ids' in case:
        hist_ids = case.get('history_ids', [])
        if isinstance(hist_ids, list):
            seq_len = len(hist_ids)
            seq_lengths.append(seq_len)

total_samples = len(seq_lengths)
result["sequence_length_distribution"]["total_samples"] = total_samples

short_seq_count = sum(1 for l in seq_lengths if l < 5)
long_seq_count = sum(1 for l in seq_lengths if l > 20)
medium_seq_count = sum(1 for l in seq_lengths if 5 <= l <= 20)

result["sequence_length_distribution"]["short_seq_count"] = short_seq_count
result["sequence_length_distribution"]["long_seq_count"] = long_seq_count
result["sequence_length_distribution"]["medium_seq_count"] = medium_seq_count

short_seq_samples = []
long_seq_samples = []
medium_seq_samples = []

for case in wrong_text_cases:
    if isinstance(case, dict) and 'history_ids' in case:
        hist_ids = case.get('history_ids', [])
        if isinstance(hist_ids, list):
            seq_len = len(hist_ids)
            target_rank = case.get('target_rank', 0)
            
            sample_data = {
                'seq_len': seq_len,
                'target_rank': target_rank,
                'user_id': case.get('user_id', 0)
            }
            
            if seq_len < 5:
                short_seq_samples.append(sample_data)
            elif seq_len > 20:
                long_seq_samples.append(sample_data)
            else:
                medium_seq_samples.append(sample_data)

def calculate_hit_rate(samples):
    if len(samples) == 0:
        return 0.0
    hits = sum(1 for s in samples if s['target_rank'] is not None and 0 < s['target_rank'] <= 10)
    return hits / len(samples)

def calculate_avg_rank(samples):
    if len(samples) == 0:
        return 0.0
    valid_ranks = [s['target_rank'] for s in samples if s['target_rank'] is not None and s['target_rank'] > 0]
    if len(valid_ranks) == 0:
        return 0.0
    return sum(valid_ranks) / len(valid_ranks)

short_hit_rate = calculate_hit_rate(short_seq_samples)
long_hit_rate = calculate_hit_rate(long_seq_samples)
medium_hit_rate = calculate_hit_rate(medium_seq_samples)

short_avg_rank = calculate_avg_rank(short_seq_samples)
long_avg_rank = calculate_avg_rank(long_seq_samples)
medium_avg_rank = calculate_avg_rank(medium_seq_samples)

result["layer_metrics"]["short_seq"]["sample_count"] = len(short_seq_samples)
result["layer_metrics"]["short_seq"]["hit_rate"] = round(short_hit_rate, 4)
result["layer_metrics"]["short_seq"]["avg_target_rank"] = round(short_avg_rank, 4)

result["layer_metrics"]["long_seq"]["sample_count"] = len(long_seq_samples)
result["layer_metrics"]["long_seq"]["hit_rate"] = round(long_hit_rate, 4)
result["layer_metrics"]["long_seq"]["avg_target_rank"] = round(long_avg_rank, 4)

result["layer_metrics"]["medium_seq"]["sample_count"] = len(medium_seq_samples)
result["layer_metrics"]["medium_seq"]["hit_rate"] = round(medium_hit_rate, 4)
result["layer_metrics"]["medium_seq"]["avg_target_rank"] = round(medium_avg_rank, 4)

overall_hit10 = overall_metrics.get('HIT@10', 0.0475)
overall_hit5 = overall_metrics.get('HIT@5', 0.0333)

short_improvement = None
long_improvement = None

if overall_hit10 > 0:
    if short_hit_rate > 0:
        short_improvement = (short_hit_rate - overall_hit10) / overall_hit10
    if long_hit_rate > 0:
        long_improvement = (long_hit_rate - overall_hit10) / overall_hit10

result["improvement_comparison"]["short_seq_improvement"] = round(short_improvement, 4) if short_improvement is not None else None
result["improvement_comparison"]["long_seq_improvement"] = round(long_improvement, 4) if long_improvement is not None else None

difference_significant = False
p_value = None

if HAS_SCIPY and len(short_seq_samples) > 0 and len(long_seq_samples) > 0:
    short_ranks = [s['target_rank'] for s in short_seq_samples if s['target_rank'] is not None and s['target_rank'] > 0]
    long_ranks = [s['target_rank'] for s in long_seq_samples if s['target_rank'] is not None and s['target_rank'] > 0]
    
    if len(short_ranks) > 1 and len(long_ranks) > 1:
        try:
            stat, p_value = stats.mannwhitneyu(short_ranks, long_ranks, alternative='two-sided')
            difference_significant = p_value < 0.05
        except Exception:
            difference_significant = False
            p_value = None

result["improvement_comparison"]["difference_significant"] = difference_significant

result["statistics"]["short_seq_hit_rate"] = round(short_hit_rate, 4)
result["statistics"]["long_seq_hit_rate"] = round(long_hit_rate, 4)
result["statistics"]["overall_hit10"] = overall_hit10
result["statistics"]["p_value"] = round(p_value, 4) if p_value is not None else None
result["statistics"]["short_seq_count"] = short_seq_count
result["statistics"]["long_seq_count"] = long_seq_count

conclusion = "insufficient_data"
data_limitation = "缺少基线模型对比数据,只能使用 overall_metrics 作为参考基准。wrong_text_cases 为预测错误样本,HitRate 可能偏低。"

if short_improvement is not None and long_improvement is not None:
    if short_improvement >= 0.20 and long_improvement < 0.10 and difference_significant:
        conclusion = "confirmed"
    elif long_improvement >= short_improvement or short_improvement < 0.05:
        conclusion = "refute"
    elif 0.10 <= short_improvement < 0.20 or (0.05 <= long_improvement < 0.10 and short_improvement > long_improvement):
        conclusion = "partial"
    else:
        conclusion = "partial"

result["conclusion"] = conclusion
result["data_limitation_note"] = data_limitation

if conclusion == "confirmed":
    result["interpretation"] = "短序列用户预测准确率提升显著 (>=20%), 长序列用户提升不明显 (<10%), 差异统计显著,假设得到验证"
elif conclusion == "refute":
    result["interpretation"] = "短序列用户提升不明显或长序列用户提升更大,假设未被验证"
elif conclusion == "partial":
    result["interpretation"] = "短序列用户有一定提升但未达到 20%, 或长序列也有一定提升,假设部分验证"
else:
    result["interpretation"] = "数据不足以做出明确结论,缺少基线模型对比数据"

result["raw_data_sample"] = wrong_text_cases[:5] if len(wrong_text_cases) >= 5 else wrong_text_cases

save_result(result)