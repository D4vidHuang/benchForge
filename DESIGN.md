# benchForge — Design

This document is the architecture reference for benchForge. It mirrors `preCal`'s
`DESIGN.md` in structure and honesty: state the locked decisions as concrete values,
show the data flow, pin the published schema, and be explicit about what is still
**DAIC-unverified** and must be probed on the cluster.

benchForge is a sibling of `preCal`. It opportunistically soaks **idle TU Delft DAIC
RTX Pro 6000 GPUs** (96 GB, NVIDIA Blackwell, `sm_120`) to run a small, airtight,
reproducible suite of code/LLM benchmarks via a **strict GPU-generate / CPU-score
decouple**, and publishes a per-sample results dataset plus a deterministically
recomputed leaderboard to the Hugging Face Hub under the `D4vidHuang` namespace.

---

## Contents

- [1. Architecture and data flow](#1-architecture-and-data-flow)
- [2. Locked decisions](#2-locked-decisions)
- [3. Published data schema](#3-published-data-schema)
- [4. Sharding scheme](#4-sharding-scheme)
- [5. Requeue, idempotency, boundary integrity](#5-requeue-idempotency-boundary-integrity)
- [6. Staging strategy](#6-staging-strategy)
- [7. Licensing and contamination policy](#7-licensing-and-contamination-policy)
- [8. Open questions to probe on DAIC](#8-open-questions-to-probe-on-daic)
- [9. Smoke vs. full](#9-smoke-vs-full)

---

## 1. Architecture and data flow

benchForge has exactly two heavy steps, separated by a marker on disk:

- **GPU generate** is expensive and **not** bitwise-deterministic. It runs vLLM behind
  one OpenAI-compatible endpoint and lets a thin harness prompt it.
- **CPU score** is cheap and deterministic. It executes/grades generated code in a
  two-layer sandbox.

The manifest is the single source of truth; everything else is derived and re-runnable.

```
            LOGIN / STAGING (online)                 COMPUTE (offline, HF_HUB_OFFLINE=1)
  ┌───────────────────────────────────┐
  │ stage     weights+datasets ->      │
  │           $BENCHFORGE_HF_HOME      │
  │ pull-image vLLM SIF + scoring SIFs │
  │           -> $BENCHFORGE_SIF_DIR   │
  │ plan      manifest.jsonl  ◄────────┼── SINGLE SOURCE OF TRUTH
  └───────────────┬───────────────────┘
                  │
                  ▼
        ┌──────────────────────────────────────────────────────────┐
        │  GPU array (one GPU/task, backfill, --nice, short --time)  │
        │    serve.start_vllm_server(SIF) -> ONE /v1 endpoint        │
        │      harness (OpenAI client) -> gen/<id>/samples.jsonl     │
        │      append + fsync + atomic rename; append committed cursor│
        │    reconcile_rowcount(samples, n) == True                  │
        │      -> write manifests/generate-<id>.done                 │
        └──────────────────────────┬─────────────────────────────────┘
                                   │  (.done marker is the contract)
                                   ▼
        ┌──────────────────────────────────────────────────────────┐
        │  CPU array (distinct cpu_partition / cpu_qos)              │
        │    REFUSE if generate-<id>.done absent                     │
        │    OUTER: apptainer exec --net --network none, ro binds    │
        │      INNER: multiprocessing.Process per sample             │
        │             + resource.setrlimit(AS/DATA/STACK/CPU/        │
        │               NOFILE/NPROC) + HARD parent wall-clock kill  │
        │    -> score/<id>/results.jsonl (per-sample idempotent)     │
        └──────────────────────────┬─────────────────────────────────┘
                                   │
  ┌───────────────────────────────▼───────────────────────────────┐
  │ LOGIN / STAGING (online)                                       │
  │ aggregate  pass@1 / pass@k (Chen et al.) + bootstrap CI        │
  │            RECOMPUTED from raw results.jsonl (never a tally)    │
  │ publish    assemble publish/ -> upload_large_folder to 3 repos │
  └────────────────────────────────────────────────────────────────┘
```

Module map (signatures pinned in the build contract; other bundles implement them):

| Module | Responsibility |
|--------|----------------|
| `benchforge/utils.py` | atomic IO: `atomic_write_text/bytes`, `append_jsonl` (flush + fsync), `read_jsonl`, `sha256_*`, `ensure_dir`, `now_iso`, `fsync_path`. |
| `benchforge/config.py` | `load_config` (env-interpolated, deep-merged onto `default.yaml`), `cfg_get`, `apply_env_overrides` (folds `~/.benchforge.env` `compute.*`). |
| `benchforge/manifest.py` | `ShardEntry`, `plan`, manifest read/write, run-dir + marker + committed paths, done markers, `reconcile_rowcount`. |
| `benchforge/metrics.py` | `pass_at_k`, `estimate_pass_at_k`, `bootstrap_ci`. |
| `benchforge/provenance.py` | `collect_provenance` -> the `prov.*` fields. |
| `benchforge/sandbox.py` | `run_guarded` (process + setrlimit + hard wall-clock kill), `reliability_guard` (soft). |
| `benchforge/harness/` | `Adapter` protocol, `ADAPTERS`, `get_adapter`. |
| `benchforge/serve.py` | `start_vllm_server`, `wait_healthy`, `stop_server`, `openai_client` (lazy `import openai`). |
| `benchforge/cli.py` | dispatch for `stage, pull-image, plan, generate, score, aggregate, publish, status, verify, smoke`. |

---

## 2. Locked decisions

These are concrete and must not be contradicted by code, config, or docs.

| Area | Decision | Concrete values / notes |
|------|----------|--------------------------|
| Model serving image (probe-then-pin) | vLLM, one OpenAI `/v1` endpoint per gen shard, from an apptainer SIF | Primary `nvcr.io/nvidia/vllm:25.09-py3` (`sm_120`, vLLM 0.10.1.1 / CUDA 13, **DAIC-UNVERIFIED until smoke**, stamp digest per row); fallback `vllm/vllm-openai:latest` (>= 0.13.x cu129/130). |
| Engine pins | per-shard, deterministic seed | `dtype=bfloat16`, `quantization=none`, `--max-model-len 16384`, `--gpu-memory-utilization 0.90`, `--max-num-seqs 64`, `--seed run.seed`, `engine.port 8000`. |
| Harness backbone | official harnesses pinned to git SHA, frozen in CPU-only scoring SIF, wrapped behind `benchforge.harness.*` adapters | `generate -> samples`, `score -> results`. `lm-eval-harness` **dropped**. |
| Benchmark suite — v1 default (airtight) | 4 benchmarks | `humanevalplus` (evalplus/humanevalplus, Apache-2.0), `mbppplus` (evalplus/mbppplus, Apache-2.0), `livecodebench` (livecodebench/code_generation_lite, pinned `release_v6`, per-model date window + contamination flag), `cruxeval` (cruxeval-org/cruxeval, MIT, scenarios `cruxeval_i` & `cruxeval_o`). |
| Benchmark suite — Tier-A-extended (opt-in) | only after a smoke offline-toolchain readiness gate | `bigcodebench` (generation hard-pinned vllm/openai backend, scoring hard-pinned `--execution local`; gradio/e2b remote backends **disabled**), `multipl-e` (nuprl/MultiPL-E), `ds1000` (xlangai/DS-1000). |
| Benchmark suite — deferred | out of v1 | SWE-bench Verified (Docker-per-instance; v2 spike). |
| Model set — core | Apache-2.0, pinned by HF revision SHA, all fit 96 GB bf16 | `Qwen/Qwen2.5-Coder-7B-Instruct`, `Qwen/Qwen2.5-Coder-14B-Instruct`, `Qwen/Qwen2.5-Coder-32B-Instruct`, `Qwen/Qwen3-Coder-30B-A3B-Instruct`. |
| Model set — optional (license-segregated) | opt-in, `hub_license`-tagged, output-segregated | `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct`, `bigcode/starcoder2-15b`, `meta-llama/Llama-3.1-8B-Instruct` (gated -> stage on login node). |
| Model set — excluded | | `mistralai/Codestral-22B-v0.1` (MNPL), `meta-llama/Llama-3.3-70B` (bf16 > 96 GB). |
| Two-layer sandbox | all generated code is hostile | OUTER = one CPU-only apptainer SIF per benchmark family (pinned python + harness@SHA), `apptainer exec --net --network none`, read-only binds, scratch-only writable tmp. INNER = per-sample `multiprocessing.Process` + `resource.setrlimit(RLIMIT_AS/DATA/STACK/CPU/NOFILE/NPROC)` + **hard parent-side wall-clock kill** (not `signal.alarm`). Python blacklist is a documented **soft** layer; apptainer + rlimits + `--net none` are the real boundary. `sandbox_probe.sh` decides `apptainer-setuid | userns | rlimit-only`. |
| Idle backfill + monitor floor | pure backfill citizenship | GPU array one GPU/task, `--qos=$BENCHFORGE_GPU_QOS` (`long`), `--nice=$BENCHFORGE_NICE` (`1000000`), `--time=$BENCHFORGE_GPU_TIME` (`04:00:00`), `--requeue`, `--signal=B:USR1@120`, `--open-mode=append`, `--array=0-(N-1)%FREE` (FREE = live idle Pro 6000 count − `compute.headroom_gpus` 2). DAIC **live preemption disabled** -> short `--time` + backfill ordering are the only yield levers. CPU score array on a **distinct** `cpu_partition`/`cpu_qos`. `monitor_backfill.sh` measures a GPU-second floor and recommends QOS/nice fallback. |
| dtype / quant | | `dtype=bfloat16`, `quantization=none`. |
| Determinism reframing | vLLM batched inference not bitwise-deterministic even at temp 0 | Guarantee = reproducible PROTOCOL + auditable artifacts; **scores** (not tokens) are the reproducible quantity; CIs quantify variance. Enforce EXACTLY-ONE chat template (`templating_mode` `chat|completions`; smoke prompt-diff; `chat_template_sha` per row). |
| Stats | | greedy `temperature=0.0` pass@1 headline; pass@k (k in {5,10}) only when `n_samples >= k` via unbiased Chen et al. (2021) estimator (**refuse when n < k**); bootstrap-over-problems 95% CI on every aggregate. |
| Artifact — 3-repo layout | under `D4vidHuang` | `benchforge-results` (per-sample Parquet, Hive `data/benchmark=<b>/model=<org__model>/part-*.parquet`, one README YAML config per benchmark), `benchforge-leaderboard` (aggregate Parquet, one row per model x benchmark, RECOMPUTED from raw at publish), `benchforge-leaderboard-space` (Gradio Space using `gradio_leaderboard`, `load_dataset()` at startup). Upload via `HfApi().upload_large_folder(repo_type='dataset', num_workers=16)` from login node only. |
| Leaderboard rendering | never a tally | The leaderboard Parquet is **recomputed from the raw per-sample dataset at publish time**; the Space loads it read-only. |
| Budget stop | | `run.max_requeue_per_shard` (5) + `run.gpu_hour_budget` (2000) ceiling; chronically-failing shard marked `failed`, surfaced by `resubmit_pending.sh`. |
| Offline / online split | | All internet I/O (download, SIF pulls, gated fetch, upload) ONLY on login/staging nodes; compute runs `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` reading staged scratch. |

---

## 3. Published data schema

Three artifact surfaces. Column lists below are the **minimum committed schema**;
publishers may add columns but must not rename or repurpose these.

### 3.1 Per-sample (`benchforge-results`)

One row per generated sample, Hive-partitioned
`data/benchmark=<b>/model=<org__model>/part-*.parquet`.

| Column | Type | Meaning |
|--------|------|---------|
| `sample_key` | str | Stable idempotency key (shard_id + problem_id + sample_index). |
| `benchmark` | str | `humanevalplus | mbppplus | livecodebench | cruxeval | ...` (also Hive key). |
| `benchmark_version` | str | Harness/dataset version tag. |
| `dataset_revision` | str | Pinned dataset revision SHA. |
| `model_id` | str | HF model id. |
| `model_revision` | str | Pinned model revision SHA. |
| `model_part` | str | `org__model` (Hive key, slash-safe). |
| `scenario` | str | e.g. `cruxeval_i`, `cruxeval_o`, or benchmark-default. |
| `problem_id` | str | Benchmark problem identifier. |
| `sample_index` | int | 0-based index within `n` samples for this problem. |
| `prompt` | str | Exact rendered prompt sent to `/v1`. |
| `completion` | str | Raw model completion. |
| `stop_reason` | str | `eos | length | empty | refused | error` — empty/refused/EOS-only recorded explicitly, **distinct from missing**. |
| `sampling_profile` | str | `greedy | sampled`. |
| `temperature` | float | 0.0 (greedy) or 0.2 (sampled). |
| `passed` | bool | Per-sample correctness from scoring. |
| `exec_status` | str | `pass | fail | timeout | oom | exec_error`. |
| `exec_time_s` | float | Wall time inside the sandbox. |
| `chat_template_sha` | str | SHA of the exact chat template used. |
| `prov_*` | (nested) | Provenance fields, see 3.3. |

### 3.2 Aggregate (`benchforge-leaderboard`)

**One row per model x benchmark**, recomputed from raw at publish.

| Column | Type | Meaning |
|--------|------|---------|
| `model_id` | str | HF model id. |
| `model_revision` | str | Pinned revision SHA. |
| `benchmark` | str | Benchmark name. |
| `benchmark_version` | str | Version tag. |
| `scenario` | str | Scenario (or `all`). |
| `n_problems` | int | Problems aggregated. |
| `n_samples_per_problem` | int | Samples per problem. |
| `pass_at_1` | float | Greedy headline (temp 0.0). |
| `pass_at_1_ci_low` / `pass_at_1_ci_high` | float | Bootstrap-over-problems 95% CI. |
| `pass_at_5` | float | null if `n_samples < 5`. |
| `pass_at_10` | float | null if `n_samples < 10`. |
| `pass_at_k_ci_low` / `pass_at_k_ci_high` | float | CI for the reported k. |
| `hub_license` | str | License tag (segregates non-OSI models). |
| `contamination_flag` | bool | LiveCodeBench per-model date-window contamination flag. |
| `recomputed_at` | str | ISO timestamp of the publish-time recompute. |

### 3.3 Provenance manifest (`prov.*`, from `collect_provenance`)

Stamped per row so every score is auditable.

| Field | Meaning |
|-------|---------|
| `prov.run_name` | `run.name`. |
| `prov.run_seed` | `run.seed`. |
| `prov.engine_image` | Image ref actually used (primary or fallback). |
| `prov.engine_image_digest` | Resolved image digest (stamped per row). |
| `prov.vllm_version` | Engine version reported at serve time. |
| `prov.harness_name` | Adapter name. |
| `prov.harness_commit` | Pinned harness git SHA. |
| `prov.scoring_sif_digest` | Digest of the CPU scoring SIF. |
| `prov.sandbox_mode` | `apptainer-setuid | apptainer-userns | rlimit-only`. |
| `prov.templating_mode` | `chat | completions`. |
| `prov.chat_template_sha` | SHA of the chat template. |
| `prov.max_model_len` / `prov.gpu_memory_utilization` / `prov.max_num_seqs` | Engine pins. |
| `prov.generated_at` / `prov.scored_at` | ISO timestamps. |
| `prov.host` / `prov.slurm_job_id` / `prov.slurm_array_task_id` | Execution identity. |

---

## 4. Sharding scheme

`manifest.plan(cfg)` deterministically enumerates the cross product
**model x benchmark x scenario x sample-window** into `ShardEntry` rows written to
`shards/manifest.jsonl`. Sample windows are sized so that one shard targets
`shard.target_minutes` (10) of GPU work.

`ShardEntry` fields (exact):
`shard_id, model_id, model_revision, benchmark, benchmark_version, dataset_revision,
scenario, sample_start, sample_end, n_samples, sampling_profile, max_model_len,
gpu_memory_utilization, max_num_seqs, seed, templating_mode, family,
resume_granularity, shard_class ("gen"|"score"), gen_out, score_out, status
("pending"|"running"|"done"|"failed")` plus `to_json()` / `from_json()`.

- A shard is `shard_class="gen"` (consumed by the GPU array) or `shard_class="score"`
  (consumed by the CPU array). The two arrays run on distinct partitions.
- Enumeration is **stable**: the same config yields the same `shard_id`s, so resume and
  status are deterministic.
- `sampling_profile` selects `greedy` (temp 0.0, n=1) vs `sampled` (temp 0.2,
  top_p 0.95, n=10). pass@k shards only exist where `n_samples >= k`.

---

## 5. Requeue, idempotency, boundary integrity

The design assumes tasks can be killed at any instant (backfill) and must resume
cleanly.

- **Boundary integrity (the contract between stages).** `generate` writes
  `manifests/generate-<id>.done` **only after** `reconcile_rowcount(samples_path,
  expected_n)` returns True. `score` **refuses** any shard lacking that marker. Empty /
  refused / EOS-only samples are recorded explicitly via `stop_reason`, distinct from
  *missing* — a short file is a failure, not a pass.
- **Idempotency.** Each output is append-only with an idempotency `sample_key`.
  `append_committed(cfg, stage, shard_id, key)` appends to a per-shard `.committed`
  cursor; on resume the worker reads `read_committed` and skips already-committed keys.
  `score` is per-sample idempotent: re-running a partially-scored shard is safe.
- **Atomic writes.** All writers use `append_jsonl` (open, write one JSON line, flush +
  fsync) and atomic rename for whole-file writes, so a kill never leaves a torn line.
- **Requeue.** sbatch sets `--requeue`, `--signal=B:USR1@120`, `--open-mode=append`.
  The `trap USR1` handler flushes the committed cursor + checkpoints, exits **142**, and
  Slurm requeues. If requeue is admin-gated, `resubmit_pending.sh` resubmits the
  still-`pending` shards.
- **Budget stop.** A shard requeued more than `run.max_requeue_per_shard` (5) times is
  marked `failed` and surfaced by `resubmit_pending.sh`; the run also halts at the
  `run.gpu_hour_budget` (2000) ceiling.

---

## 6. Staging strategy

All internet I/O happens on login/staging nodes; compute is fully offline.

- **Weights + datasets.** `stage` downloads each **pinned model revision SHA** and
  **pinned dataset revision** into `$BENCHFORGE_HF_HOME` (= `$BENCHFORGE_SCRATCH/hf`,
  used as `HF_HOME`). Gated models (e.g. `meta-llama/Llama-3.1-8B-Instruct`) are fetched
  here with the login-node token.
- **Images.** `pull-image` pulls the vLLM SIF (primary `nvcr.io/nvidia/vllm:25.09-py3`,
  then fallback `vllm/vllm-openai:latest`) and the per-family CPU scoring SIFs into
  `$BENCHFORGE_SIF_DIR` (= `$BENCHFORGE_SCRATCH/sif`), recording digests for provenance.
- **Compute reads only scratch.** Generate/score export `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` and resolve everything from staged scratch — a compute node
  that needs the network is a bug, not a fallback.

---

## 7. Licensing and contamination policy

- **License segregation.** Core models are Apache-2.0. Optional non-OSI models are
  **opt-in**, carry a `hub_license` tag on every published row, and their outputs are
  **segregated** in the artifact so an OSI-only consumer can filter them out.
  `Codestral-22B-v0.1` (MNPL) and `Llama-3.3-70B` (bf16 > 96 GB) are excluded outright.
- **Benchmark licenses.** humanevalplus / mbppplus Apache-2.0, cruxeval MIT,
  livecodebench per its release; harness code is pinned to a git SHA and frozen in the
  scoring SIF.
- **Contamination.** LiveCodeBench is pinned to `release_v6` with a **per-model date
  window** so each model is scored only on problems after its training cutoff where
  known, and every row carries a `contamination_flag`. No benchmark is
  contamination-proof; consumers should read the flag before comparing models.

---

## 8. Open questions to probe on DAIC

These are **DAIC-UNVERIFIED**. Each is a `PLACEHOLDER_*` in `configs/default.yaml`
pointing at the probe that resolves it. Do **not** guess values.

| Unknown | Placeholder | Resolved by | Risk if wrong |
|---------|-------------|-------------|---------------|
| GPU partition | `compute.gpu_partition=PLACEHOLDER_gpu` | `scripts/daic_autodetect.sh` | jobs never schedule. |
| CPU partition | `compute.cpu_partition=PLACEHOLDER_cpu` | `scripts/daic_autodetect.sh` | score array never schedules. |
| Pro 6000 gres string | `compute.gres=gpu:PLACEHOLDER_pro6000:1` | `scripts/daic_autodetect.sh` | wrong/no GPU bound. |
| `sm_120` constraint | `compute.constraint=PLACEHOLDER_sm120` | `scripts/daic_autodetect.sh` | lands on wrong arch. |
| Slurm account | `compute.account=PLACEHOLDER_account` | `scripts/daic_autodetect.sh` | rejected at submit. |
| Sandbox mode | `BENCHFORGE_SANDBOX_MODE` | `scripts/sandbox_probe.sh` | weaker isolation than assumed. |
| vLLM `sm_120` image boots | `engine.image=nvcr.io/nvidia/vllm:25.09-py3` | `smoke` (then fallback) | no generation; fall back to stock image. |
| Offline toolchain ready (Tier-A-extended gate) | n/a | `smoke` | opt-in benchmarks blocked. |
| Realized backfill floor | n/a | `monitor_backfill.sh` | run never finishes within budget; tune QOS/nice. |
| NGC auth available | n/a | `pull-image` | primary image unpullable -> fallback. |

---

## 9. Smoke vs. full

`smoke` is a tiny, fast gate; the full run is the real soak. The full run inherits
nothing from smoke except confidence.

| Aspect | `smoke` | full run |
|--------|---------|----------|
| Purpose | prove the image boots, one chat template, prompt-diff, offline toolchain ready | produce the published artifact |
| GPU | one tiny GPU job | backfill array, one GPU/task |
| Models | 1 small core model | all core (+ opt-in optional) |
| Benchmarks | 1, a handful of problems | all v1 default (+ opt-in Tier-A-extended after gate) |
| Samples | a few | full `n` per sampling profile |
| Determinism check | chat-template prompt-diff, `chat_template_sha` | same template enforced per row |
| Gates | image boot + offline-toolchain readiness (also gates Tier-A-extended) | budget stop, requeue ceiling |
| Output | pass/fail readiness report | `benchforge-results` + recomputed `benchforge-leaderboard` |

See [`RUN_ON_DAIC.md`](./RUN_ON_DAIC.md) for the operational runbook and
[`README.md`](./README.md) for the overview.
