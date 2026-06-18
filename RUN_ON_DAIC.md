# Running benchForge on DAIC

A one-page operational runbook for soaking idle **TU Delft DAIC RTX Pro 6000** GPUs
(96 GB, NVIDIA Blackwell, `sm_120`) with benchForge. Read [`README.md`](./README.md)
for the overview and [`DESIGN.md`](./DESIGN.md) for the architecture before your first
run.

> benchForge runs on **Linux + CUDA + SLURM on DAIC**. It is a polite **backfill**
> citizen: high `--nice`, short `--time`, one GPU per task, scaled to *idle* Pro 6000s
> only. It will never preempt anyone.

---

## TL;DR — bootstrap under tmux

Everything below runs from a DAIC **login / staging node**. Use `tmux` so a dropped SSH
connection does not kill staging or your monitor.

```bash
tmux new -s benchforge                              # survive disconnects

git clone <benchforge repo>  &&  cd benchforge      # (repo lives in your home/scratch)
cp scripts/benchforge.env.example ~/.benchforge.env # then edit: scratch path, etc.
source scripts/activate_env.sh                       # exports BENCHFORGE_*, folds in ~/.benchforge.env

# 1) PROBE the genuinely-unknown cluster facts into ~/.benchforge.env
bash scripts/daic_autodetect.sh                      # gpu/cpu partition, gres, sm_120 constraint, account
bash scripts/sandbox_probe.sh                        # BENCHFORGE_SANDBOX_MODE

# 2) STAGE + IMAGES   (ONLINE, login node only)
make stage                                           # pinned model revs + dataset revs -> $BENCHFORGE_HF_HOME
make pull-image                                      # vLLM SIF (primary->fallback) + scoring SIFs -> $BENCHFORGE_SIF_DIR

# 3) PLAN + SMOKE
make plan                                            # shards/manifest.jsonl (single source of truth)
make smoke                                           # image boots? one chat template? offline toolchain ready?

# 4) THE SOAK  (backfill arrays; leave them in tmux)
make generate                                        # GPU array: vLLM /v1 -> gen/<id>/samples.jsonl
make score                                           # CPU array: sandboxed exec -> score/<id>/results.jsonl

# 5) RECOMPUTE + PUBLISH  (ONLINE, login node only)
make aggregate                                       # pass@1 / pass@k (Chen et al.) + bootstrap CI, recomputed
make publish                                         # upload_large_folder -> 3 HF repos under D4vidHuang

# watch it
make status                                          # per-shard pending/running/done/failed
bash scripts/monitor_backfill.sh                     # realized GPU-second floor + QOS/nice advice
```

---

## What is genuinely unknown, and how each is probed

benchForge ships these as `PLACEHOLDER_*` in `configs/default.yaml` and **refuses to
guess**. Each is resolved into `~/.benchforge.env`, which `scripts/submit.sh` folds into
the sbatch `#SBATCH PLACEHOLDER` lines at submit time.

| Unknown (DAIC-UNVERIFIED) | Placeholder / env var | How it is probed |
|---------------------------|------------------------|------------------|
| **Pro 6000 gres string** | `compute.gres=gpu:PLACEHOLDER_pro6000:1` -> `BENCHFORGE_GRES` | `scripts/daic_autodetect.sh` reads `sinfo`/`scontrol` to find the exact `gpu:<name>:1` gres for the Pro 6000 nodes. |
| **GPU / CPU partitions** | `compute.gpu_partition=PLACEHOLDER_gpu`, `compute.cpu_partition=PLACEHOLDER_cpu` -> `BENCHFORGE_GPU_PARTITION`, `BENCHFORGE_CPU_PARTITION` | `daic_autodetect.sh` enumerates partitions and picks the GPU partition holding Pro 6000s and a distinct CPU partition for scoring. |
| **`sm_120` constraint** | `compute.constraint=PLACEHOLDER_sm120` -> `BENCHFORGE_CONSTRAINT` | `daic_autodetect.sh` finds the node feature/constraint that pins Blackwell `sm_120`. |
| **Slurm account** | `compute.account=PLACEHOLDER_account` -> `BENCHFORGE_ACCOUNT` | `daic_autodetect.sh` reads your default account (`sacctmgr`). |
| **Sandbox mode** | `BENCHFORGE_SANDBOX_MODE` (`apptainer-setuid \| apptainer-userns \| rlimit-only`) | `scripts/sandbox_probe.sh` tries setuid-apptainer, then userns-apptainer, then falls back to rlimit-only, and records which actually works. |
| **vLLM `sm_120` image boots** | `engine.image=nvcr.io/nvidia/vllm:25.09-py3` (primary), `engine.fallback_image=vllm/vllm-openai:latest` | `make smoke` boots the primary image on a Pro 6000; if it fails on Blackwell, fall back to the stock image. The resolved **image digest is stamped per row**. |
| **Offline-toolchain readiness (Tier-A-extended gate)** | n/a | `make smoke` checks the scoring SIFs can execute offline; opt-in `bigcodebench`/`multipl-e`/`ds1000` stay disabled until this passes. |
| **NGC auth** | n/a | `make pull-image`; if `nvcr.io` needs auth and you have none, it falls back to `vllm/vllm-openai:latest`. |
| **Realized backfill floor** | n/a | `scripts/monitor_backfill.sh` measures GPU-seconds actually granted and recommends QOS/nice fallbacks (DAIC has **live preemption disabled**, so short `--time` + backfill ordering are the only yield levers). |

---

## Full run, step by step

1. **Activate + probe.** `source scripts/activate_env.sh`, then
   `daic_autodetect.sh` and `sandbox_probe.sh`. Confirm `~/.benchforge.env` now has real
   values for `BENCHFORGE_GPU_PARTITION`, `BENCHFORGE_CPU_PARTITION`, `BENCHFORGE_GRES`,
   `BENCHFORGE_CONSTRAINT`, `BENCHFORGE_ACCOUNT`, and `BENCHFORGE_SANDBOX_MODE`.
2. **stage** (`make stage`, ONLINE) — pull pinned model revision SHAs + dataset
   revisions into `$BENCHFORGE_HF_HOME`. Gated models (e.g. Llama-3.1-8B) are staged here
   with your login-node token.
3. **pull-image** (`make pull-image`, ONLINE) — pull the vLLM SIF (primary
   `nvcr.io/nvidia/vllm:25.09-py3`, then fallback `vllm/vllm-openai:latest`) and the
   per-family CPU scoring SIFs into `$BENCHFORGE_SIF_DIR`; digests recorded for
   provenance.
4. **plan** (`make plan`, offline) — write `shards/manifest.jsonl`, the single source of
   truth (model x benchmark x scenario x sample-window, ~`shard.target_minutes`=10 of GPU
   work per shard). `make status` shows everything `pending`.
5. **smoke** (`make smoke`) — tiny end-to-end gate: image boots on a Pro 6000,
   exactly-one chat template, prompt-diff, offline-toolchain readiness (also the gate for
   opt-in Tier-A-extended). Do not proceed if this fails.
6. **generate** (`make generate`) — submit the GPU backfill array:
   `--array=0-(N-1)%FREE` (FREE = live idle Pro 6000 count − `compute.headroom_gpus`=2),
   one GPU/task, `--qos=long`, `--nice=1000000`, `--time=04:00:00`, `--requeue`,
   `--signal=B:USR1@120`, `--open-mode=append`. Each task starts one vLLM `/v1` endpoint
   and writes `gen/<id>/samples.jsonl`; on row-count reconcile it writes
   `manifests/generate-<id>.done`.
7. **score** (`make score`) — submit the CPU array on the **distinct** cpu partition
   (`--qos=short`). It **refuses** any shard lacking `generate-<id>.done`, executes code
   in the two-layer sandbox (apptainer `--net none` + per-sample `setrlimit` + hard
   wall-clock kill), and writes `score/<id>/results.jsonl` idempotently.
8. **aggregate** (`make aggregate`, offline) — recompute greedy pass@1 + pass@k
   (k in {5,10}, only where `n>=k`, Chen et al. estimator) + bootstrap-over-problems 95%
   CI from raw `results.jsonl`. Never a tally.
9. **publish** (`make publish`, ONLINE) — assemble the `publish/` layout and
   `upload_large_folder(num_workers=16)` to the three repos under `D4vidHuang`:
   [results](https://huggingface.co/datasets/D4vidHuang/benchforge-results),
   [leaderboard](https://huggingface.co/datasets/D4vidHuang/benchforge-leaderboard),
   [space](https://huggingface.co/spaces/D4vidHuang/benchforge-leaderboard-space).

Throughout: `make status` for per-shard state and `scripts/monitor_backfill.sh` for the
GPU-second floor. If requeue is admin-gated, `scripts/resubmit_pending.sh` resubmits
still-`pending` shards and marks chronically-failing ones `failed`.

---

## Where things live

| Thing | Path | Notes |
|-------|------|-------|
| Per-user overrides | `~/.benchforge.env` | probed `BENCHFORGE_*` (partitions, gres, constraint, account, QOS, nice, time, sandbox mode); folded into sbatch by `scripts/submit.sh`. |
| Scratch parent | `$BENCHFORGE_SCRATCH` | parent of the run dir. |
| Run dir | `$BENCHFORGE_SCRATCH/<run.name>/` | everything for `benchforge_v1`. |
| Manifest (truth) | `$BENCHFORGE_SCRATCH/<run.name>/shards/manifest.jsonl` | one JSON line per shard. |
| Done markers | `.../manifests/<stage>-<shard_id>.done` | `<stage>` in `{generate, score}`; raw id, no zero-pad. |
| Resume cursor | `.../manifests/<stage>-<shard_id>.committed` | append-only committed sample keys. |
| GEN output | `.../gen/<shard_id>/samples.jsonl` | append + fsync + atomic rename. |
| SCORE output | `.../score/<shard_id>/results.jsonl` | per-sample idempotent. |
| Publish layout | `.../publish/{benchforge-results,benchforge-leaderboard}/` | assembled HF upload layout. |
| Staged weights/datasets | `$BENCHFORGE_HF_HOME` (`=$BENCHFORGE_SCRATCH/hf`) | `HF_HOME`; compute reads this offline. |
| SIFs | `$BENCHFORGE_SIF_DIR` (`=$BENCHFORGE_SCRATCH/sif`) | vLLM SIF + per-family scoring SIFs. |

---

## Morning troubleshooting

You left `make generate` / `make score` in tmux overnight. Run `make status` and
`scripts/monitor_backfill.sh` first, then:

- **Array stuck `PENDING`, nothing ran.** Re-check the probed values in
  `~/.benchforge.env` — a wrong `BENCHFORGE_GRES`, partition, constraint, or account
  means the scheduler can never place the job. Re-run `scripts/daic_autodetect.sh`.
  Remember DAIC has **live preemption disabled**: if there were simply no idle Pro 6000s,
  backfill made no progress — that is expected, not a bug.
- **Few GPU-seconds granted.** `scripts/monitor_backfill.sh` reports the realized floor
  and recommends QOS/nice fallbacks. There is no reservation — throughput tracks idle
  capacity.
- **`generate` tasks exited 142.** That is the **intended** preempt/requeue path
  (`trap USR1` flushed the committed cursor + checkpointed, then exited 142 for Slurm to
  requeue). On resume the worker skips committed keys. If requeue is admin-gated, run
  `scripts/resubmit_pending.sh`.
- **`score` refuses a shard.** By design: `generate-<id>.done` is missing, so the gen
  shard did not row-count-reconcile. Re-run that gen shard; do not hand-create the marker.
- **vLLM image won't boot on Blackwell.** The `sm_120` primary image
  (`nvcr.io/nvidia/vllm:25.09-py3`) is **DAIC-unverified**; `make smoke` should have
  caught it. Fall back to `engine.fallback_image=vllm/vllm-openai:latest` (the digest
  difference is stamped per row).
- **NGC pull failed.** `nvcr.io` may need auth; `make pull-image` falls back to the
  stock `vllm/vllm-openai:latest`. Confirm the fallback image is in `$BENCHFORGE_SIF_DIR`.
- **A shard is marked `failed`.** It exceeded `run.max_requeue_per_shard` (5).
  `scripts/resubmit_pending.sh` surfaces it; inspect its `gen/`/`score/` output before
  forcing a retry with `--force`.
- **Approaching the budget ceiling.** `run.gpu_hour_budget` (2000) halts the run.
  Aggregate/publish whatever reconciled rather than burning more idle time.
- **Sandbox weaker than expected.** Check `BENCHFORGE_SANDBOX_MODE`. If it is
  `rlimit-only`, the apptainer outer layer is unavailable on this node — all generated
  code is hostile, so confirm `sandbox_probe.sh` could not do better before trusting the
  results.
- **Publish/staging stalled.** `stage`/`pull-image`/`publish` are **login-node only**
  and need internet; a compute node cannot do them. Re-run from the login-node tmux
  session.
