# SuperAgent: Autonomous Machine Learning

AIAA3102 Final Project

Team: Xiaoyu Li, Qingfeng Li, Jun Yan

> **Complete submission:** download both [submission and experiment records](https://github.com/Xiaoyu-Li0912/superagent-workspace/releases/download/final-submission-20261202/superagent-submission-final.zip)
> and [pretrained encoders](https://github.com/Xiaoyu-Li0912/superagent-workspace/releases/download/final-submission-20261202/pretrained-encoders.zip),
> or open the [release page](https://github.com/Xiaoyu-Li0912/superagent-workspace/releases/tag/final-submission-20261202).
> Extract both ZIP files into the same parent directory to obtain the complete
> `superagent-submission-final/` folder. Together they include all source, the
> report, both complete selected runs, frozen models, HPC logs, pretrained
> encoders, and result files. Two attachments are used because GitHub limits
> individual release assets to 2 GiB. Git clone and GitHub's automatic source
> archives contain the source snapshot only, not these large artifacts.

This system develops classification programs autonomously from a task description and training/validation data. It generates, executes, debugs and improves candidates, selects a model using validation results, freezes the selected solution, and performs an independent final test.

This submission includes the source code, records of the two selected experiments, frozen solutions and predictions, required pretrained encoders, and [the project report](report.pdf). For a new experiment, follow Sections 2-5. To reproduce predictions without LLM calls, follow Section 6. Section 7 indexes execution and resource records.

## 1. Results and Directory Layout

| Task | Selected run | Final test accuracy |
| --- | --- | --- |
| Coupon acceptance prediction | `coupon-hpc15h-20261201-132934` | 77.4931% |
| Headline click-through comparison | `headlines-hpc15h-20261130-173819` | 75.5260% |

The coupon run correctly predicts 1,966 of 2,537 test examples; its validation accuracy is 75.7143%. The headline run correctly predicts 2,441 of 3,232 test examples; its validation accuracy is 76.5957%. Validation accuracy is the search criterion, not the final test score.

```text
.
|-- README.md                       Setup, execution and reproduction
|-- report.pdf                      Project report
|-- AI_USAGE.md                     AI tool usage statement
|-- pyproject.toml                  Package and superagent CLI entry point
|-- requirements.txt                Development dependency ranges
|-- requirements-hpc.lock.txt       Versions from the formal HPC environment
|-- configs/
|   |-- tasks/{coupon,headlines}.yaml  Data formats, columns and metrics
|   |-- runtime.yaml                Development defaults
|   |-- runtime.submission.yaml     The selected runs' 15-hour configuration
|   |-- model_policy.json           API model and token pricing
|   `-- pricing-evidence/           Historical model/pricing evidence
|-- src/superagent/                 Data, API, sandbox, scoring and delivery
|-- third_party/MLEvolve/           Search, generation, refinement and memory
|-- scripts/prepare_models.py       Verify or download fixed encoder revisions
|-- tests/                         Offline regression tests
|-- docs/changes-vs-paper.md        Upstream attribution and modifications
|-- runs/                          Candidates, logs, ledgers and frozen models
|-- logs/                          HPC job records and deployment scripts
|-- pretrained/huggingface/         BGE and Mixedbread offline model cache
`-- results/                       Result summary and reproduction checks
```

Original course data downloads are not duplicated as a separate dataset bundle. Supply the course data directory to start a new experiment. The runs retain their normalized execution data and prediction features; reproducing frozen predictions uses the included `final_features/` directories and requires neither an API key nor test labels.

## 2. Environment Setup

Use Linux or WSL2 with Python 3.12. Run the following Bash commands from this directory. Candidate programs execute in a sandbox, so installing Python packages alone is not sufficient for a complete experiment.

### Linux / WSL2 with bubblewrap

The bubblewrap backend requires an isolated Python environment under `/opt/`:

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv bubblewrap util-linux
sudo python3.12 -m venv --copies /opt/course-superagent
sudo chown -R "$(id -u):$(id -g)" /opt/course-superagent
source /opt/course-superagent/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pip install 'transformers>=4.41,<5' 'sentencepiece>=0.2,<1'
export SUPERAGENT_SANDBOX=bubblewrap
superagent --help
```

For reproducing frozen models, prefer the recorded HPC package versions, especially scikit-learn, NumPy, PyTorch and Transformers. In the activated environment:

```bash
python -m pip install -r requirements-hpc.lock.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
```

The lock file is derived from the formal runs' `environment.txt`, excluding the editable remote-repository installation so it cannot replace this submission's source. Development version ranges do not guarantee identical behavior across future package releases. If local policy prohibits the namespaces needed by bubblewrap, use an approved container backend rather than running generated code without isolation.

### HPC with Singularity

In a dedicated Python environment with dependencies installed, enable the institution-approved Singularity runtime:

```bash
module load singularity-ce-4.1.3
export SUPERAGENT_SANDBOX=singularity
export SUPERAGENT_SINGULARITY="$(command -v singularity)"
export SUPERAGENT_ROOTFS="$PWD/.runtime/rootfs"
mkdir -p "$SUPERAGENT_ROOTFS"/{bin,usr,lib,lib64,etc,dev,proc,tmp,sys,opt,home,var/tmp}
```

This backend uses a minimal root filesystem with explicit mounts for system libraries, the dedicated Python environment and inputs. Candidate networking and home-directory mounts remain disabled. Do not use the system Python or expose an entire user home directory. Obtain compute resources through Slurm; do not train on an HPC login node. Module names and server paths may require local adjustment.

## 3. Hugging Face Models: Required and Optional

### Required for autonomous search: BGE

`BAAI/bge-base-en-v1.5` is a required dependency of the enabled Global Memory component. It encodes and retrieves experience produced during search. Missing weights or dependencies cause initialization to fail; the system does not silently disable memory.

Set a shared cache root for the supervisor and candidate sandbox. The root must contain `hub/`; do not point it directly at a weight file or a `snapshots/` directory:

```bash
export DSH_HF_CACHE="$PWD/pretrained/huggingface"
export HF_HOME="$DSH_HF_CACHE"
python scripts/prepare_models.py --cache "$HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

The included cache contains complete usable BGE and Mixedbread snapshots, including tokenizers, configurations, SentenceTransformer components and model cards. The command above verifies local files without network access or paid API calls. The cache may be relocated; update both variables accordingly. Candidates see a read-only cache at `/hf-cache`.

If the cache is missing or must be restored elsewhere, enable network downloads temporarily:

```bash
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
python scripts/prepare_models.py --cache "$HF_HOME" --download
# Also restore the remaining optional tools used in the formal environment:
python scripts/prepare_models.py --cache "$HF_HOME" --download --optional
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

The script pins model revisions and writes offline `refs/main` entries. By default it prepares the two encoders needed by the frozen headline solution; `--optional` adds the other three tools. Downloads use network bandwidth and disk space, not the LLM API budget.

### Encoders available to candidate programs

The formal HPC environment offered the following tools. The system scans the cache and tells the agent which encoders are actually available. The agent decides whether to use them; it is not required to try every model.

| Model | Modality | Requirement |
| --- | --- | --- |
| `BAAI/bge-base-en-v1.5` | Text | Required for search memory; optional as a candidate feature extractor |
| `mixedbread-ai/mxbai-embed-large-v1` | Text | Optional for new search; required by the frozen headline solution |
| `intfloat/e5-large-v2` | Text | Optional |
| `google/siglip-base-patch16-224` | Vision | Optional |
| `facebook/dinov2-large` | Vision | Optional |

Fixed revisions used by the preparation script:

```text
BGE        a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
Mixedbread b33106f585b9ce46904ad7443a3b52b7a63e231c
E5         f169b11e22de13617baa190a028a32f3493550b6
SigLIP     7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed
DINOv2     47b73eefe95e8d44ec3623f8890bd894b6ea2d6c
```

A new search can run without the optional encoders, but its outcome may change. Frozen coupon prediction needs no external encoder. Frozen headline prediction requires both BGE and Mixedbread, which are included. An encoder that was optional during search becomes mandatory if the selected solution uses it. Pretrained weights are not Python packages and must be prepared separately from `requirements.txt`.

## 4. Cold-Start Knowledge and Search Memory

The repository retains a cold-start knowledge base in `third_party/MLEvolve/engine/coldstart/`. It maps known task identifiers to task categories in `competition_tag_classified.json`, and stores modeling guidance and code templates in `models_guidance_classified.json`. When a task matches, the draft generator can include this guidance in its initial prompt.

Neither selected experiment received guidance from this prebuilt knowledge base. The adapter sets:

```python
cfg.exp_id = "course_classification"
cfg.exp_name = "course_classification_task"
```

Lookup is an exact match on `exp_id`, not semantic retrieval. `course_classification` is absent from the mapping, so lookup produces an empty model list and the string `"None model"`; the draft generator skips the guidance block. Both runs record `coldstart_guidance_found: false` in `integration.json`, and their `mlevolve-effective.yaml` files preserve the lookup key and `description: None model`.

Relevant implementations are `load_search_config()` in `src/superagent/mlevolve_adapter.py`, `collect_models_for_task()` in `third_party/MLEvolve/engine/coldstart/knowledge.py`, and the guidance condition in `third_party/MLEvolve/agents/draft_agent.py`.

Two distinct mechanisms remain active: the LLM proposes initial method families for the current task, with generic family labels as a fallback; Global Memory stores and retrieves plans, code and feedback generated within the current run, using BGE. Neither is the injection of a prebuilt task-specific solution.

## 5. Run a New Experiment

### Data and API credentials

Supply the original course dataset directory. Coupon data requires `C_train.npy`, `y_train.npy`, `C_val.npy`, `y_val.npy`, `C_test.npy`, and `y_test.npy`. Headline data requires `train.csv`, `val.csv`, and `test.csv`; column definitions are in the task YAML. Test labels must not be used during autonomous search.

```bash
export SUPERAGENT_BASE_URL="https://aigc-api.hkust-gz.edu.cn/v1"
read -r -s -p 'API key: ' SUPERAGENT_API_KEY
echo
export SUPERAGENT_API_KEY
```

Only the trusted supervisor receives the key. Do not write it into submitted configurations or documents. The program does not load credentials automatically from `.env.example`. After opening a new terminal, reactivate the environment and reset the cache, sandbox and API variables.

### Time and resource limits

`configs/runtime.submission.yaml` matches the selected runs' `runtime.json`:

| Parameter | Value | Meaning |
| --- | --- | --- |
| `time_limit_seconds` | 54000 | 15-hour search limit; use 36000 for 10 hours |
| `steps` / `max_calls` | 1000 / 2000 | Search-step / API-dispatch caps |
| `budget_rmb` | 20 | Independent budget per task |
| `candidate_timeout_seconds` | 14400 | Limit for one candidate training or prediction process |
| `candidate_memory_mb` / `candidate_cpus` | 12288 / 2 | Candidate address-space / CPU limits |
| `request_timeout_seconds` / `max_output_tokens` | 7200 / 65536 | Per-request timeout / maximum output tokens |

For a different time limit, copy the runtime YAML to a new filename, edit `time_limit_seconds`, and pass that file with `--runtime`. Limits are not guaranteed durations or iteration counts: budget exhaustion or execution errors can stop a run earlier. In-flight work, freezing and testing may continue after dispatch stops, so total wall time can exceed the search limit.

The candidate address-space limit is not the total physical memory requested from Slurm. The selected jobs requested 8 CPUs and no GPU, with 12 GiB for coupon and 48 GiB for headlines. Each job had a 24-hour wall-time limit.

### Complete experiment: search, freeze and final test

Run this Bash block after completing environment, cache and credential setup. If search succeeds and freezes a solution, `&&` automatically starts the final test. If search fails, testing does not start.

```bash
DATA_ROOT="/absolute/path/to/in_vehicle_coupon_recommendation"
RUN_DIR="runs/coupon-$(date +%Y%m%d-%H%M%S)"
superagent run \
  --task configs/tasks/coupon.yaml \
  --runtime configs/runtime.submission.yaml \
  --policy configs/model_policy.json \
  --data-root "$DATA_ROOT" \
  --run-dir "$RUN_DIR" \
  --budget-rmb 20 && \
superagent evaluate \
  --run-dir "$RUN_DIR" \
  --data-root "$DATA_ROOT"
```

For the headline task, use `configs/tasks/headlines.yaml`, the headline data directory and a new `RUN_DIR`. The run directory must not already exist. Never overwrite a completed experiment.

The complete workflow is data normalization, candidate generation, sandboxed training and persistence, fresh-process validation prediction, independent scoring, feedback-driven refinement, freezing, and one final test. `summary.json:validation_accuracy` is the search metric; `final_result.json:test_accuracy` is the final result.

The CLI deliberately separates `run` from `evaluate`: `superagent run` alone searches and freezes but does not read test labels. The block above chains both phases automatically. For deliberately staged execution, after confirming `summary.json` has `status: frozen` and the run has not been tested, use:

```bash
superagent evaluate --run-dir "$RUN_DIR" --data-root "$DATA_ROOT"
```

The formal HPC launcher, `logs/deployment/experiment-15h.py`, performs the same sequence in `worker()`, checking search success and the frozen state before testing. Both formal job logs contain `FINAL_TEST_START` and `EXPERIMENT_COMPLETE`; their status files record `stage: completed` and `test_exit_code: 0`. Its server-specific paths must be adjusted for a new deployment.

Final scores are written to `final_result.json` and predictions to `final_output/predictions.csv`. A one-time `final_evaluation.lock` is created before test access. Do not call `evaluate` again on submitted runs or remove their locks to repeat final evaluation.

### A new or unseen task

Create a task YAML using the same schema as `configs/tasks/`, specifying the available modality, data layout, feature and label columns, and metric. Keep the agent implementation unchanged. Use the new task file, a new data directory and a fresh run directory with the same command sequence. This is not a loader for arbitrary data formats: a newly announced format must be compatible with the submitted data adapter. Follow the course's unseen-task instructions for available splits and final prediction submission.

## 6. Reproduce Frozen Predictions

Each run contains `best/solution.py`, `best/model/`, and a `freeze.json` integrity manifest. Prediction loads these files without autonomous search or an API key, but still requires the Python environment, sandbox and any encoders used by that solution.

After environment and cache setup:

```bash
superagent predict \
  --run-dir runs/coupon-hpc15h-20261201-132934 \
  --features runs/coupon-hpc15h-20261201-132934/final_features \
  --output results/coupon-reproduced-001

superagent predict \
  --run-dir runs/headlines-hpc15h-20261130-173819 \
  --features runs/headlines-hpc15h-20261130-173819/final_features \
  --output results/headlines-reproduced-001
```

`--features` takes a normalized directory containing `features.csv` and `schema.json`, not an arbitrary CSV or a single `.npy` file. `--output` must be a new directory. Outputs include `predictions.csv` and the prediction log. The task adapter normalizes original data when starting an experiment; do not pass raw files directly to `predict`. Read existing final scores from `final_result.json` without reopening test labels.

## 7. Execution Logs and Resource Records

The selected experiments are under `runs/coupon-hpc15h-20261201-132934/` and `runs/headlines-hpc15h-20261130-173819/`. Paths below are relative to each run.

| Path | Contents |
| --- | --- |
| `task.json`, `runtime.json`, `model_policy.json`, `environment.txt` | Task, limits, API pricing and dependency snapshot |
| `profile.json`, `integration.json`, `mlevolve-effective.yaml` | Data profile, integration state and cold-start lookup |
| `decisions.json`, `mlevolve.log`, `mlevolve/`, `events.jsonl` | Parent links, plans, analyses, search journal and supervisor events |
| `candidates/<id>/solution.py` | Executed candidate program |
| `candidates/<id>/{train.log,predict.log,result.json}` | Training, reload prediction, scores, errors and execution duration |
| `calls/`, `cost.sqlite`, `cost_summary.json` | API requests/responses, token ledger and cost summary |
| `summary.json`, `freeze.json`, `best/` | Search outcome, integrity manifest, selected code and model |
| `final_result.json`, `final_output/` | Final test score, predictions and inference log |

HPC job records are under `logs/experiment-15h-20261201-132934/` and `logs/experiment-15h-20261130-173819/`. `submission.json` records job identifiers, requested resources, wall-time limits and source version. `runtime.yaml` records execution settings. Status JSON files record stages, timestamps and exit codes; `.log` files preserve job output. Source status and deployment patches are also retained.

| Resource | Coupon | Headlines |
| --- | --- | --- |
| Slurm CPUs / requested memory / GPUs | 8 / 12 GiB / 0 | 8 / 48 GiB / 0 |
| Job wall-time limit / search limit | 24 h / 15 h | 24 h / 15 h |
| Worker start to final test completion | About 12.385 h | About 12.823 h |
| Candidate CPUs / address-space limit | 2 / 12288 MB | 2 / 12288 MB |

Durations are calculated from status timestamps and include search, API waiting, freezing and testing, not queueing. Requested memory and address-space limits are not measured peak memory; Slurm `MaxRSS` is not included. Candidate execution times appear in `result.json`; concurrent durations must not be added and reported as job wall time.

### API costs

Settled costs are RMB 10.069008 for coupon and RMB 10.899719 for headlines, calculated independently per task. Following the instructor's clarification that unknown calls are not charged, internal unknown-use reserves of RMB 6.30 and RMB 4.86 are not counted as actual course costs. Both categories remain in the original ledgers. Model/pricing evidence is in `configs/pricing-evidence/`.

### Offline tests and prediction checks

```bash
python -m unittest discover -s tests -v
```

These use synthetic data and mock APIs to check protocols, budget boundaries, sandbox commands, search integration and freezing. They do not launch paid experiments or replace course test evaluation.

During submission preparation, all 84 offline regression tests passed. Frozen-model predictions reproduced all 2,537 coupon rows and 3,232 headline rows identically, without paid API calls or reading test labels again. Logs and summary checks are in `results/`; these checks do not change reported scores. A clean-machine dependency installation has not been independently tested.

## 8. Attribution and AI Use

Based on [InternScience/MLEvolve](https://github.com/InternScience/MLEvolve), upstream commit `f4a37b96c948bfed6564e62f3229e0b38e908d33`. The [Apache-2.0 license](third_party/MLEvolve/LICENSE), copyright notices and [upstream README](third_party/MLEvolve/README.md) are retained.

The course implementation adapts the execution protocol, API and accounting, independent scoring, scheduling, sandboxing, offline encoder tools, initial method-family assignment, and fusion/aggregation triggers. See [the modification notes](docs/changes-vs-paper.md). Search and scoring logic is unchanged by this final English documentation pass.

Citation: Du et al., *MLEvolve: A Self-Evolving Framework for Automated Machine Learning Algorithm Discovery*, arXiv:2606.06473, 2026. [Paper](https://arxiv.org/abs/2606.06473).

Development-stage AI assistance and runtime LLM use are described in [AI_USAGE.md](AI_USAGE.md).
