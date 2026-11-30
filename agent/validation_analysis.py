"""Disposable inference worker for one evaluated run.

This module intentionally imports no model framework until the worker starts.
Only train/validation inputs are opened; held-out data is never passed to an
evaluator. The parent consumes the JSON result and performs LLM analysis itself.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import traceback


def analyze_run(payload):
    cwd = Path(payload["cwd"]).resolve()
    config = dict(payload["effective_config"])
    checkpoint_path = Path(payload["checkpoint_path"]).resolve()
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
        raise ValueError("The current run checkpoint is missing or empty")
    if not cwd.is_dir():
        raise ValueError(f"Run working directory does not exist: {cwd}")
    os.chdir(cwd)
    sys.path.insert(0, str(cwd))
    # A fresh worker has no cached project modules from another experiment.
    torch = importlib.import_module("torch")
    utils = importlib.import_module("utils")
    models = importlib.import_module("models")
    evaluator_module = importlib.import_module("surprise_eval")
    extractor_module = importlib.import_module("error_case_extractor")

    args = argparse.Namespace(**config)
    data_dir = Path(config.get("data_dir") or "./data/")
    if not data_dir.is_absolute():
        data_dir = cwd / data_dir
    data_dir = data_dir.resolve()
    args.data_dir = str(data_dir) + os.sep
    args.no_cuda = bool(config.get("no_cuda", False)) or not torch.cuda.is_available()
    args.cuda_condition = not args.no_cuda
    args.eval_split = "validation"
    if hasattr(utils, "set_seed"):
        utils.set_seed(config.get("seed", 42))

    train_path = data_dir / (args.data_name + "_train.txt")
    validation_path = data_dir / (args.data_name + "_val.txt")
    train_data, max_train, _ = utils.get_user_seqs(str(train_path))
    valid_data, max_valid, _ = utils.get_user_seqs(str(validation_path))

    state = torch.load(str(checkpoint_path), map_location="cpu")
    embedding = state.get("item_embeddings.weight")
    if embedding is None or len(embedding.shape) != 2:
        raise ValueError("Checkpoint has no item_embeddings.weight vocabulary")
    args.item_size = int(embedding.shape[0])
    if max(max_train, max_valid) >= args.item_size:
        raise ValueError("Train/validation data contains item IDs outside the checkpoint vocabulary")
    train_matrix = utils.generate_rating_matrix(train_data, args.item_size)
    valid_matrix = utils.generate_rating_matrix(valid_data, args.item_size)
    args.train_matrix = valid_matrix
    model = models.SASRec(args=args)
    model.load_state_dict(state)
    if args.cuda_condition:
        model.cuda()

    options = payload.get("options", {})
    item_text_map = payload.get("item_text_map", {})
    evaluator = evaluator_module.SurpriseEvaluator(args, model)
    report = evaluator.full_evaluation(
        train_data, valid_data, None, train_matrix, valid_matrix, None,
        surprise_subset_path=payload.get("surprise_subset_path"),
        item_text_map=item_text_map,
        num_train_subset=options.get("num_train_subset", 500),
        validation_only=True,
    )
    if report.get("test_full") is not None:
        raise ValueError("Validation analysis unexpectedly returned held-out test metrics")
    report["evaluation_split"] = "validation"
    extractor = extractor_module.ErrorCaseExtractor(args, model, item_text_map)
    train_wrong = extractor.extract_wrong_cases(train_data, train_matrix, topk=20)
    valid_wrong = extractor.extract_wrong_cases(
        valid_data, valid_matrix, topk=options.get("surprise_eval_topk", 20))
    # Retain split provenance before sampling mixed train/validation examples.
    for case in train_wrong:
        case["split"] = "train"
    for case in valid_wrong:
        case["split"] = "validation"
    cases = extractor.convert_to_text(
        train_wrong + valid_wrong, num_samples=options.get("num_wrong_case_samples", 500))
    provenance = {}
    for case in train_wrong + valid_wrong:
        key = (case.get("user_id"), tuple(case.get("history", [])), case.get("target"))
        provenance.setdefault(key, set()).add(case["split"])
    # The project's text converter discards extra fields, so reattach provenance
    # using the raw IDs it carries through conversion, not positional ordering.
    for case in cases:
        key = (case.get("user_id"), tuple(case.get("history_ids", case.get("history", []))),
               case.get("target_id", case.get("target")))
        splits = sorted(provenance.get(key, []))
        if splits:
            case["source_splits"] = splits
            if len(splits) == 1:
                case["split"] = splits[0]
    return {
        "status": "SUCCESS", "run_id": payload["run_id"],
        "checkpoint_path": str(checkpoint_path), "cwd": str(cwd),
        "evaluation_split": "validation", "effective_config": config,
        "input_files": [str(train_path), str(validation_path)],
        "item_size": args.item_size, "no_cuda": args.no_cuda,
        "evaluation_report": report, "wrong_text_cases": cases,
    }


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Analysis output is not JSON serializable: {type(value).__name__}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request_path")
    parser.add_argument("result_path")
    args = parser.parse_args()
    payload = json.loads(Path(args.request_path).read_text(encoding="utf-8"))
    exit_code = 0
    try:
        result = analyze_run(payload)
        encoded = json.dumps(result, ensure_ascii=False, indent=2,
                             allow_nan=False, default=_json_default)
    except Exception as exc:
        exit_code = 1
        error = traceback.format_exc()
        print(error, file=sys.stderr)
        encoded = json.dumps({
            "status": "FAILED", "run_id": payload.get("run_id"),
            "error": f"{type(exc).__name__}: {exc}", "traceback": error,
        }, ensure_ascii=False, indent=2)
    Path(args.result_path).write_text(encoded, encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
