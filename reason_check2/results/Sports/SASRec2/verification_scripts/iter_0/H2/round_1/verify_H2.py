# ── 运行时基础设施 (最小注入) ──
DATA_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/data/preloaded_data.json"
OUTPUT_FILE = "/home/cuihongxi/Rec_SelEnhance/reason_check2/results/Sports/SASRec2/verification_scripts/iter_0/H2/round_1/result_H2.json"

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
from collections import Counter

# Attempt to import scipy for statistical functions, fallback to math if unavailable
try:
    from scipy.stats import norm
except ImportError:
    # Fallback to standard library math for normal distribution CDF
    def norm_cdf(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))
    class norm:
        @staticmethod
        def cdf(x):
            return norm_cdf(x)

def main():
    result = {
        "hypothesis_id": "H2",
        "statistics": {},
        "interpretation": "",
        "raw_data_sample": ""
    }
    
    try:
        # Access injected variables
        # Fallback to DATA_FILE if direct variable injection is not present in this specific runtime
        try:
            cases = wrong_text_cases
        except NameError:
            # Load from DATA_FILE if variable not found
            if 'DATA_FILE' in globals():
                with open(DATA_FILE, 'r', encoding='utf-8') as f:
                    _data = json.load(f)
                    cases = _data.get("wrong_text_cases", _data.get("wrong_text_cases_sample", []))
            else:
                raise Exception("Neither wrong_text_cases variable nor DATA_FILE available.")
        
        if not cases:
            result['statistics'] = {"success": False, "error": "No cases data available"}
            result['interpretation'] = "Failed to load test cases data."
            save_result(result)
            return

        # Get data_dir from _model_info to construct train file path
        try:
            data_dir = _model_info.get('data_dir', '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data')
        except NameError:
            data_dir = '/home/cuihongxi/Rec_SelEnhance/reason_check2/Recmodel4/data'
            
        train_file_path = os.path.join(data_dir, 'Sports_and_Outdoors_train.txt')
        
        # 1. Parse Train File for Global Popularity
        item_counts = Counter()
        try:
            with open(train_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    # Assuming format: user_id item1 item2 ...
                    # Skip user_id (first element), count rest
                    if len(parts) > 1:
                        for item in parts[1:]:
                            try:
                                item_id = int(item)
                                item_counts[item_id] += 1
                            except ValueError:
                                continue
            # Get Top 100
            top_100_items = set([item for item, count in item_counts.most_common(100)])
        except FileNotFoundError:
            result['statistics'] = {"success": False, "error": "Train file not found"}
            result['interpretation'] = f"Train file not found at {train_file_path}. Cannot calculate global popularity."
            save_result(result)
            return
        except Exception as e:
            result['statistics'] = {"success": False, "error": str(e)}
            result['interpretation'] = f"Error reading train file: {str(e)}"
            save_result(result)
            return

        # 2. Process wrong_text_cases
        short_pop_counts = 0
        short_total_counts = 0
        long_pop_counts = 0
        long_total_counts = 0
        short_sequence_count = 0
        long_sequence_count = 0
        
        # Sample for raw_data_sample
        sample_cases = cases[:3] if cases else []
        
        for case in cases:
            # Ensure case is a dict
            if not isinstance(case, dict):
                continue
                
            history_ids = case.get('history_ids', [])
            predictions_ids = case.get('predictions_ids', [])
            
            # Calculate sequence length
            seq_len = len(history_ids)
            is_short = seq_len < 5
            
            # Count predictions in popular set
            pop_count = 0
            for pred_id in predictions_ids:
                if pred_id in top_100_items:
                    pop_count += 1
            
            total_preds = len(predictions_ids)
            
            if is_short:
                short_sequence_count += 1
                short_pop_counts += pop_count
                short_total_counts += total_preds
            else:
                long_sequence_count += 1
                long_pop_counts += pop_count
                long_total_counts += total_preds
        
        # 3. Calculate Ratios
        short_ratio = short_pop_counts / short_total_counts if short_total_counts > 0 else 0.0
        long_ratio = long_pop_counts / long_total_counts if long_total_counts > 0 else 0.0
        
        # 4. Two-Proportion Z-Test
        z_stat = 0.0
        p_value = 1.0
        
        if short_total_counts > 0 and long_total_counts > 0:
            p1 = short_ratio
            p2 = long_ratio
            p_pool = (short_pop_counts + long_pop_counts) / (short_total_counts + long_total_counts)
            
            # SE calculation
            # Avoid division by zero if p_pool is 0 or 1
            if 0 < p_pool < 1:
                se = math.sqrt(p_pool * (1 - p_pool) * (1/short_total_counts + 1/long_total_counts))
                if se > 0:
                    z_stat = (p1 - p2) / se
                    # One-tailed test for "significantly higher" (Claim: Short > Long)
                    p_value = 1 - norm.cdf(z_stat)
            else:
                # Edge case where all or none are popular
                if p1 > p2:
                    p_value = 0.0 # Significant
                else:
                    p_value = 1.0 # Not significant

        # 5. Determine Conclusion based on Criteria
        # Confirm: Short Ratio > 0.5 AND p-value < 0.05 AND Short > Long
        # Refute: p >= 0.05 OR Short <= 0.5 OR Long >= Short
        # Partial: Otherwise
        
        conclusion = "Partial"
        if short_ratio > 0.5 and p_value < 0.05 and short_ratio > long_ratio:
            conclusion = "Confirm"
        elif p_value >= 0.05 or short_ratio <= 0.5 or long_ratio >= short_ratio:
            conclusion = "Refute"
            
        # 6. Populate Result
        result['statistics'] = {
            "short_sequence_count": short_sequence_count,
            "long_sequence_count": long_sequence_count,
            "short_popularity_ratio": round(short_ratio, 4),
            "long_popularity_ratio": round(long_ratio, 4),
            "short_pop_counts": short_pop_counts,
            "short_total_counts": short_total_counts,
            "long_pop_counts": long_pop_counts,
            "long_total_counts": long_total_counts,
            "z_statistic": round(z_stat, 4),
            "p_value": round(p_value, 4),
            "conclusion": conclusion,
            "top_100_items_count": len(top_100_items),
            "success": True
        }
        
        interpretation = (
            f"Short sequence users (len<5, n={short_sequence_count}) have a popularity ratio of {short_ratio:.2f}, "
            f"while long sequence users (len>=5, n={long_sequence_count}) have {long_ratio:.2f}. "
            f"The difference is {'statistically significant' if p_value < 0.05 else 'NOT statistically significant'} (p={p_value:.4f}, z={z_stat:.2f}). "
            f"Conclusion: {conclusion}."
        )
        
        result['interpretation'] = interpretation
        result['raw_data_sample'] = json.dumps(sample_cases, ensure_ascii=False)[:500] + "..."
        
        save_result(result)
        
    except Exception as e:
        result['statistics'] = {"success": False, "error": str(e)}
        result['interpretation'] = f"Script execution error: {str(e)}"
        result['raw_data_sample'] = ""
        save_result(result)

if __name__ == "__main__":
    main()