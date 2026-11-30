# Rec_SelEnhance

**Self-Evolving Recommendation System with Selective Enhancement**

An LLM-driven agent that iteratively improves SASRec recommendation models through selective enhancement — automatically identifying model weaknesses, proposing improvements, and validating results in a continuous self-evolution loop.

## Architecture

The system consists of three core components:

- **Recmodel/** — SASRec recommendation model with fine-tuning, error case extraction, and surprise evaluation
- **agent/** — Autonomous engineering loop, persistent tool sessions, and a shared experiment controller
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
4. Use CPU diagnostics for imports/tests as needed, pass syntax preflight, then run a short training check (`--smoke-epochs 1` by default). Retain successful repairs and restore the full epoch budget for the measured run.
5. Train and evaluate on validation data. Require clean process exit, finite recommendation metrics, and the built-in script's completion record with a verified checkpoint.
6. Accept an improving candidate. Otherwise restore the parent source, full configuration and run identity together. Restoring a version does not retrain it or reuse another version's metrics.

[workflow.py](./agent/workflow.py) owns candidate selection and rollback; [engineering_agent.py](./agent/engineering_agent.py) connects the autonomous tool loop to measured experiments. [repair.py](./agent/repair.py) remains available with `--agent-runtime legacy`. Repairs accumulate effective parameters, stop on missing prerequisites or exhausted budgets, and restore their transaction on failure or exception.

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

## Autonomous agent runtime

Both entry points now use `--agent-runtime autonomous` by default. The engineering
agent repeatedly chooses one tool action from the current evidence, receives its
observed result, and chooses the next action. It can inspect several files before
editing, repair configuration without touching source, run a diagnostic, or
request a missing external input. Use `--agent-runtime legacy` to select the older
query/repair flow explicitly.

The loop uses ordinary `llm.chat` calls with a single-action JSON protocol, so
Qwen/vLLM and other OpenAI-compatible chat services do not need native tool-calling
support. For example:

```json
{"action": "read_file", "arguments": {"path": "models.py", "start_line": 1, "end_line": 80}}
```

Action names and argument types are validated against the advertised schemas.
`finish` and `submit_candidate` are checked by tools/controller code; an LLM's
statement that it succeeded is not accepted as execution evidence. A prepared
proposal returns `PROPOSAL_READY`; a repair succeeds only after the required
full evaluation has been verified. `BLOCKED` identifies a missing prerequisite
or exhausted budget with a stop reason and evidence.

```mermaid
flowchart LR
    S[Durable task, facts, notes, observations] <--> A[Engineering agent chooses one action]
    A <--> T[Inspect, search, diagnose, configure, patch]
    T <--> E[Experiment controller: data identity and budgets]
    E <--> X[Checks and measured training subprocesses]
    X --> S
    A --> B[Verified finish or request input]
```

[autonomous_loop.py](./agent/autonomous_loop.py) owns the bounded loop;
[runtime_session.py](./agent/runtime_session.py) owns durable records;
[engineering_agent.py](./agent/engineering_agent.py) connects the tool surface to
[experiment_controller.py](./agent/experiment_controller.py). Inspection tools
include `list_files`, `find_files`, `read_file`, `read_json`, `read_log`, `search_code`, `get_outline`,
`inspect_environment`, and `inspect_data`. The agent can also use
`run_diagnostic`, `update_config`, `apply_patch`, `run_checks`, and `update_notes`.
Available operations depend on whether the task is preparing a proposal,
repairing a failed run, or locating required inputs.

Proposal tasks use CPU diagnostics and preflight, then submit a source/config
snapshot for the outer controller to evaluate. Repair tasks can request smoke or
full training within their own budget. Applying a patch never implicitly imports
the edited module; execution is an explicit diagnostic or training action.

Data discovery is bounded to the project and explicitly allowed roots. For
example, `--data-root /mnt/datasets --data-root /shared/processeddata` permits
inspection of those directories; it does not assert that a usable dataset exists
there. The agent must observe the required split files before selecting a path.
When initial data is missing, supplying `--data-root` enables this recovery task;
without a search root the prerequisite check stops with the actual missing paths.
The task instructs the agent to request input when evidence is missing or
ambiguous. Tools verify selected inputs and do not permit rewriting split files
or synthesizing training data.

### Runtime and model budgets

The following options are shared by both entry points:

| Option | Default | Purpose |
|--------|---------|---------|
| `--agent-runtime` | `autonomous` | Select the new loop or `legacy` fallback |
| `--agent-max-steps` | `24` | Cumulative model/action steps per engineering task |
| `--agent-training-budget` | `3` | Training attempts per task; `0` disables training |
| `--agent-time-budget` | `18000` | Task time budget in seconds |
| `--agent-context-chars` | `36000` | Prompt character limit, additionally bounded by model capacity |
| `--diagnostic-timeout` | `30` | CPU diagnostic timeout in seconds |
| `--data-root` | None | Additional allowed data root; may be repeated |
| `--llm-context-tokens` | `32768` | Actual context window supported by the serving backend |
| `--llm-max-tokens` | `8192` | Maximum generated tokens per call |

Set the token limits to match the actual model service. Output tokens must be
strictly below 75% of the context window under the default safety ratio, leaving
room for the task and observations. The CLI rejects incompatible values before
constructing an agent. For example, a service with a 16,384-token window can use
`--llm-context-tokens 16384 --llm-max-tokens 4096`.

[start_evolve.sh](./start_evolve.sh) and [start_evolve_v2.sh](./start_evolve_v2.sh)
select the autonomous runtime and default to a 16,384-token window with 4,096
output tokens. `LLM_CONTEXT_TOKENS`, `LLM_MAX_TOKENS`, and `ENGINEERING_RUNTIME`
environment variables override these script defaults. Additional arguments are
forwarded to the Python entry point, so a small first run can use:

```bash
bash start_evolve.sh --iterations 1 --epochs 3 --batch-size 64 --smoke-epochs 1
```

Each task's time, step, and training budgets are independent. An evolution run
creates separate proposal, smoke/repair, and full/repair tasks; the per-task
training limit is not a limit on all GPU runs across the entire evolution.

The loop retains complete observations that fit, with artifact references for
larger results. It does not cut a source block in half to make it fit. Repeated
identical actions/observations, lack of progress, malformed responses, missing
model responses and exhausted budgets have explicit stopping conditions.
`read_json` selects individual fields from saved observations; `read_log` reads
the tail of long training logs and paginates by byte offset, so a late traceback
does not require loading all previous epochs into the context.

### Session records and resuming one task

Each engineering task reports its session ID/path and observation IDs. Records
are stored under `<log-dir>/agent_sessions/<session_id>/`: `events.jsonl` contains
action/observation events, `artifacts/` contains complete tool results and model
responses, and `state.json` retains notes, unresolved errors, tool/controller
state and remaining budgets. Training logs and archived weights remain in the
run directories referenced by those observations.

After supplying a requested input, resume that engineering task with either entry
point:

```bash
python3 run_evolve.py --project ./Recmodel \
  --resume-agent-session ./logs/agent_sessions/session_REPLACE_WITH_ACTUAL_ID \
  --data-root /mnt/datasets \
  --agent-input "The processed Beauty splits are in /mnt/datasets/beauty; inspect that directory."
```

A session ID alone is resolved under the selected `--log-dir`. Resume validates
the original project/task/mode identity and the saved source/controller state.
It does not reset step, training or time budgets, and an unresolved mutating
action is not replayed automatically. Already verified terminal results can be
returned after checking that their evidence still holds. V2 also checks archived
weight hashes, input data identity and source/configuration revisions before
restoring a new runtime's evaluated program; older records without hashes retain
weaker compatibility checks. The command writes `resume_result.json` inside
the session and exits nonzero for `BLOCKED`, `INTERRUPTED`, or failure.

`--resume-agent-session` resumes one engineering task only. It does not restart
the entire evolution loop or automatically train a returned prepared candidate.
V2's `--resume-from` instead resumes the population/evolution checkpoint; the two
resume options cannot be combined.

### Execution and protection boundaries

CPU diagnostics run in a temporary source copy with GPU visibility disabled and
a timeout. Training runs use a separate subprocess and verified run records.
These mechanisms are **not an operating-system security sandbox**: Python code
can still access resources available to its process. Use trusted project code
and separate checkouts for concurrent tasks; stronger host/container isolation
is needed for untrusted code.

Patch tools protect dataset/evaluator paths and evaluation symbols. The
experiment controller freezes dataset identity, split rules and the measured
configuration so a candidate cannot improve its score by silently switching the
comparison through the configuration tools. Direct file-reading/search tools
reject held-out `*_test.txt` content. Arbitrary Python diagnostics can still read
host files by absolute path; hiding test data from such code requires container
or operating-system permissions. These guards catch workflow mistakes and do
not isolate malicious Python code from the host.

Offline regressions cover tool-error recovery, absent/alternate data, exact
patches, verified completion, session recovery and budget enforcement. Resolution
rates and GPU cost with a real model service still require measured task runs;
passing mocked tests alone does not establish recommendation-quality gains.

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
