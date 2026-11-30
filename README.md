# Rec_SelEnhance

**Self-Evolving Recommendation System with Selective Enhancement**

An LLM-driven agent that iteratively improves SASRec recommendation models through selective enhancement — automatically identifying model weaknesses, proposing improvements, and validating results in a continuous self-evolution loop.

## Architecture

The system consists of three core components:

- **Recmodel/** — SASRec recommendation model with fine-tuning, error case extraction, and surprise evaluation
- **agent/** — Self-evolving agent with bounded code queries, transactional experiments, and a shared training/repair loop
- **run_evolve.py** — Main entry point for running the evolution process

## Quick Start

```bash
# Set up LLM service (e.g., vLLM with Qwen2.5-72B-Instruct)
python3 run_evolve.py --project ./Recmodel --data Beauty --backbone SASRec --iterations 30
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `LLM_API_URL` | LLM service URL |
| `LLM_API_KEY` | API Key |
| `LLM_MODEL` | Model name |
| `PROJECT_ROOT` | Recommendation model project root directory |

## Reliable evolution workflow

1. Train and validate the baseline, then register it as the initial best version.
2. Read relevant source with bounded, persistent query evidence. Analyze training/validation cases from the exact checkpoint of that run.
3. Apply the candidate patch atomically. Every required edit must match exactly once; ambiguous or partial patches are rejected.
4. Compile/check imports, then run a short training check (`--smoke-epochs 1` by default). Retain successful repairs and restore the full epoch budget for the measured run.
5. Train and evaluate on validation data. Require clean process exit, finite recommendation metrics, and the built-in script's completion record with a verified checkpoint.
6. Accept an improving candidate. Otherwise restore the parent source, full configuration and run identity together. Restoring a version does not retrain it or reuse another version's metrics.

[workflow.py](./agent/workflow.py) owns experiments; [repair.py](./agent/repair.py) owns bounded repair attempts. Repairs accumulate effective parameters, stop on an explicit unfixable/no-progress result, and restore their transaction on failure or exception. Failed repairs do not automatically escalate into rewriting an entire file.

Each successful state binds a source snapshot, effective configuration, metrics and archived checkpoint. Training stdout/stderr and run metadata are stored under `<project>/.agent_runs/<run_id>/`; source snapshots and experiment journals are stored under `--log-dir`. Keep both directories to restore recorded versions. These snapshots isolate sequential experiments; they are not a security sandbox, and concurrent agents should use separate project checkouts.

Code evidence is preserved as complete query results with content identifiers. When it exceeds the budget, the agent must query a smaller region; source used for patch matching is not summarized. Historical prose can be compressed, with explicit fallback to the original text on compression failure.

V2 retains research and island selection while using the same query, patch, training and rollback implementation:

```bash
python3 run_evolve_v2.py --project ./Recmodel --data Beauty --iterations 10 --disable-search
```

Failed candidates are excluded from the population. `--resume-from` loads recorded versions without creating a new root; `--iterations` is the total target iteration count. Keep the original project and snapshot/run directories when resuming. Options retained only for CLI compatibility emit a warning when they have no implemented effect.

## Validation and held-out testing

Automatic evolution uses **validation** metrics and training/validation error cases. The seed, data name and evaluation mode cannot be changed by a candidate parameter proposal. The default primary metric is `NDCG@5`; metric guards also check `NDCG@10`.

The built-in training entry point emits exactly one `AGENT_RESULT` record on completion. This record includes metrics, the evaluation split, and a checkpoint path. The runner archives the checkpoint so later runs cannot overwrite a recorded version. Custom legacy training scripts can explicitly use log parsing, but their results have weaker provenance and case analysis requires a verified checkpoint.

After freezing the selected model, evaluate the held-out test split explicitly:

```bash
cd Recmodel
python3 run_finetune_full.py --do_eval --eval_split test --checkpoint_path /absolute/path/to/checkpoint.pt
```

Supply the winning model's saved architecture/configuration arguments as well. Evaluation uses the checkpoint's item vocabulary instead of resizing embeddings from test data. If the dataset has unseen item IDs, use a fixed catalog mapping (`--item_size` at training time) or explicit unknown-item preprocessing.

## Offline regression tests

```bash
python3 -B tests/run_offline.py
```

This command excludes live LLM/search tests, blocks network access in the test process, and puts incidental logs in a temporary directory. It covers process timeouts, invalid results, traceback preservation, query evidence, atomic patches, restoration, accumulated repairs, validation/test separation, and V2 resume. Model/LLM backends are mocked where needed; passing it does not measure recommendation quality or replace a real GPU/data integration run.

For a small real integration run after configuring data, model dependencies and the LLM endpoint:

```bash
python3 run_evolve.py --project ./Recmodel --data Beauty --iterations 2 --epochs 3 --batch-size 64 --smoke-epochs 1
```

## Supported Datasets

- Amazon Beauty
- Amazon Toys and Games
- Amazon Yelp
- Amazon Video Games
- Amazon Sports and Outdoors

## License

MIT
