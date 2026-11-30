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
# Set up the LLM service and point to your existing processed dataset directory.
python3 run_evolve.py --project ./Recmodel --data Beauty --data-dir /absolute/path/to/processeddata --backbone SASRec --iterations 30
```

### Point to existing processed data

Both entry points accept `--data-dir`. It is the directory containing the processed split files, not the raw dataset file or the model source directory. For `--data Beauty`, ordinary training and validation require `Beauty_train.txt` and `Beauty_val.txt`; explicit held-out testing additionally requires `Beauty_test.txt`. Keep the user/item ID mapping consistent across these files.

An explicit `--data-dir ./processeddata` is resolved relative to the directory where you launch the command, then passed to the training script as an absolute `--data_dir` argument. It is not resolved relative to `--project`. Omitting the flag preserves the training script's default (`./data/` relative to its execution directory).

Use an existing processed dataset in place, or copy its existing splits into a dedicated directory. Replace the source path below with the actual directory on your machine; these commands do not generate or download data:

```bash
mkdir -p ./processeddata
cp /absolute/path/to/existing/processeddata/Beauty_train.txt ./processeddata/
cp /absolute/path/to/existing/processeddata/Beauty_val.txt ./processeddata/
# Also copy Beauty_test.txt from the same dataset before explicit held-out testing.
python3 run_evolve.py --project ./Recmodel --data Beauty --data-dir ./processeddata --iterations 2
```

If a run reports a missing `Beauty_train.txt`, it establishes that the expected file is missing at the selected path. Check that path and the dataset prefix, then set `--data-dir` to the directory that actually contains the splits. `--dry-run` displays the resolved configuration only; it does not validate file contents, contact the LLM, or run training.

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
python3 run_evolve_v2.py --project ./Recmodel --data Beauty --data-dir /absolute/path/to/processeddata --iterations 10 --disable-search
```

Failed candidates are excluded from the population. `--resume-from` loads recorded versions without creating a new root; `--iterations` is the total target iteration count. Keep the original project and snapshot/run directories when resuming. Options retained only for CLI compatibility emit a warning when they have no implemented effect.

## Validation and held-out testing

Automatic evolution uses **validation** metrics and training/validation error cases. The seed, data name and evaluation mode cannot be changed by a candidate parameter proposal. The default primary metric is `NDCG@5`; metric guards also check `NDCG@10`.

The built-in training entry point emits exactly one `AGENT_RESULT` record on completion. This record includes metrics, the evaluation split, and a checkpoint path. The runner archives the checkpoint so later runs cannot overwrite a recorded version. Custom legacy training scripts can explicitly use log parsing, but their results have weaker provenance and case analysis requires a verified checkpoint.

After freezing the selected model, evaluate the held-out test split explicitly:

```bash
cd Recmodel
python3 run_finetune_full.py --data_dir /absolute/path/to/processeddata --do_eval --eval_split test --checkpoint_path /absolute/path/to/checkpoint.pt
```

Supply the winning model's saved architecture/configuration arguments as well. Evaluation uses the checkpoint's item vocabulary instead of resizing embeddings from test data. If the dataset has unseen item IDs, use a fixed catalog mapping (`--item_size` at training time) or explicit unknown-item preprocessing.

## Offline regression tests

```bash
python3 -B tests/run_offline.py
```

This command excludes live LLM/search tests, blocks network access in the test process, and puts incidental logs in a temporary directory. It covers process timeouts, invalid results, traceback preservation, query evidence, atomic patches, restoration, accumulated repairs, validation/test separation, and V2 resume. Model/LLM backends are mocked where needed; passing it does not measure recommendation quality or replace a real GPU/data integration run.

For a small real integration run after configuring data, model dependencies and the LLM endpoint:

```bash
python3 run_evolve.py --project ./Recmodel --data Beauty --data-dir /absolute/path/to/processeddata --iterations 2 --epochs 3 --batch-size 64 --smoke-epochs 1
```

## Agent runtime redesign (target architecture)

The missing-data incident exposed a gap between applying valid patches and
solving a task: the agent repeatedly changed path strings without any evidence
that a dataset existed at those paths. More prompt roles do not supply that
missing evidence. The proposed next runtime separates three responsibilities:

```mermaid
flowchart LR
    S[Durable session: goal, facts, attempts] <--> A[One engineering agent: choose next action]
    A <--> T[Tools: inspect, search, diagnose, patch, check]
    T <--> X[Isolated execution environment]
    A --> E[Experiment controller: data, budget, evaluation]
    E --> X
    X --> S
    A --> B[Blocked: report missing prerequisite]
```

**Engineering agent.** Decide the next operation from current observations.
Its tool surface should include `list_files`, `find_files`, `read_file`,
`search_code`, `inspect_data`, `run_diagnostic`, `apply_patch`, `run_checks`,
`submit_candidate`, `request_input`, and `finish`. It may inspect several times
before editing, or choose a configuration fix without editing source. Research
and independent hypothesis checks can be delegated when useful; they are not
mandatory stages of every repair.

**Execution runtime and session.** Keep an append-only event history independent
of the model's context window. Every tool result should expose an observation ID,
status, verified facts, evidence references, source revision, run ID and retry
conditions. Keep facts separate from hypotheses: "this file exists" requires a
filesystem observation; "the dataset may live in a subdirectory" is only a
hypothesis. Store raw logs outside context, retrieve relevant portions on demand,
and invalidate source evidence after edits. Persist the problem fingerprint and
attempt history across candidate iterations. A changed error message is not
evidence of progress.

**Experiment controller.** Own the fixed dataset manifest, split identities,
seeds, objective metric, evaluator and GPU/time budgets. Expose a measured
`evaluate(candidate_id, budget)` operation. Each result binds source revision,
complete configuration, data identity, archived weights and metrics. Keep raw
data and the evaluator outside the candidate's writable workspace. V1's best-only
selection and V2's population selection should be policies of this controller,
not separate implementations of diagnosis or tool execution.

The lifecycle should distinguish `INSPECTING`, `READY`, `ACTING`, `VERIFYING`,
`SUCCEEDED`, `FAILED`, and `BLOCKED`. `PATCH_APPLIED` is an action outcome, not a
task outcome. Repair completion requires the original failing check to pass.
An unavailable external input produces `BLOCKED` with exact evidence and a
requested input; it must not silently restart under the next evolution iteration.

For the observed incident, the intended behavior is:

1. Resolve the real training cwd and configured dataset directory.
2. Inspect required train/validation files. If a caller has explicitly provided
   other data roots, search those bounded roots and report real matches.
3. If one complete dataset is verified, change configuration and check it again.
   If no dataset is found, request its actual location; do not synthesize splits
   or change filename conventions merely to make execution pass.
4. Run a small check before GPU training, then proceed to measured experiments.

**Implemented incident fixes:** deterministic data-input inspection before LLM
calls/training, `--data-dir`, a structured blocked result, terminal baseline
failure, and journal records retaining run identity and stop reason. Existing
transactional patches, archived checkpoints and persistent query evidence remain
in use. The general autonomous tool loop, bounded alternative-data discovery,
durable cross-session agent resume, and evaluator sandbox separation above are
design targets, not completed features.

Evaluate this redesign with task trajectories, not only unit-test counts. Cases
must include absent data (zero patches/zero training), data in a verified alternate
directory (configuration fix only), a tensor-shape bug (same reproducer fails
then passes), ambiguous patches, OOM, a disconnected LLM, and a metric regression
(exact state restoration). Compare old/new model backends against old/new runtimes
under identical tool access and budgets. Measure resolution rate, unsupported
claims, wasted patches, tool calls, tokens and GPU time. These experiments can
separate model limitations from orchestration limitations; parameter count or
passing mocked tests alone cannot establish Codex-equivalent capability.

Public design references, consulted November 2026:

- [OpenAI: Codex as a platform](https://developers.openai.com/blog/codex-as-a-platform)
  — reusable agent loop and application-owned context/tools.
- [OpenAI: Long-horizon tasks](https://developers.openai.com/blog/run-long-horizon-tasks-with-codex)
  — real execution feedback, durable state and explicit acceptance checks.
- [Anthropic: Context engineering](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)
  — just-in-time retrieval and bounded working context.
- [Anthropic: Managed Agents](https://www.anthropic.com/research/managed-agents)
  — separate session, harness and execution environment.
- [OpenAI: Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals)
  — inspect tool/decision traces before building repeatable evaluation sets.

## Supported Datasets

- Amazon Beauty
- Amazon Toys and Games
- Amazon Yelp
- Amazon Video Games
- Amazon Sports and Outdoors

## License

MIT
