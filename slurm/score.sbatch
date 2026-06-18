#!/bin/bash
# benchforge :: score.sbatch
# CPU ARRAY job on a DISTINCT cpu_partition/cpu_qos from the GPU generate array.
# One score shard per array task, indexed by $SLURM_ARRAY_TASK_ID into
# shards/manifest.jsonl. Scoring of HOSTILE generated code runs through the TWO-LAYER
# sandbox: the CLI execs the per-family CPU-only apptainer SIF with
# 'apptainer exec --net --network none' (read-only binds, scratch-only writable tmp),
# and INSIDE that the harness runs each sample in a multiprocessing.Process with
# resource.setrlimit(...) + a HARD parent-side wall-clock kill. score REFUSES any
# shard lacking manifests/generate-<id>.done (boundary integrity); results.jsonl is
# append-only and per-sample idempotent.
#
# REQUEUE-SAFE PREEMPTION PATTERN: IDENTICAL to generate.sbatch (mirrors preCal).
#   --signal=B:USR1@120 + --requeue + --open-mode=append; python CLI runs in the
#   BACKGROUND (&) with its PID recorded, the shell `wait`s on it, and on USR1 we
#   forward TERM to the python pid for a graceful flush+checkpoint, then exit 142 so
#   Slurm requeues (or resubmit_pending.sh resubmits if requeue is admin-gated).
#
#SBATCH --job-name=bf-score
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
# --- PLACEHOLDER #SBATCH lines (resolved from ~/.benchforge.env by scripts/submit.sh) ---
# DISTINCT cpu partition/qos from the GPU array. No --gres / --constraint: scoring is
# CPU-only. partition/qos/account/time/array overridden by submit.sh from ~/.benchforge.env.
#SBATCH --partition=PLACEHOLDER_cpu          # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_CPU_PARTITION)
#SBATCH --qos=PLACEHOLDER_cpu_qos            # PLACEHOLDER short (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_CPU_QOS)
#SBATCH --account=PLACEHOLDER_account        # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_ACCOUNT)
#SBATCH --nice=PLACEHOLDER_nice              # PLACEHOLDER 1000000 (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_NICE)
#SBATCH --time=PLACEHOLDER_gpu_time          # PLACEHOLDER 04:00:00 (resolved from ~/.benchforge.env by scripts/submit.sh; reuse -> BENCHFORGE_GPU_TIME ceiling)
#SBATCH --array=PLACEHOLDER_array            # PLACEHOLDER 0-(N-1)%FREE (sized at submit by scripts/submit.sh; cpu concurrency cap, not GPU-bound)

set -euo pipefail

BENCHFORGE_SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
BENCHFORGE_REPO_ROOT="$(cd "${BENCHFORGE_SLURM_DIR}/.." && pwd)"
cd "${BENCHFORGE_REPO_ROOT}"

# shellcheck source=/dev/null
source "${BENCHFORGE_REPO_ROOT}/scripts/activate_env.sh"

CONFIG="${BENCHFORGE_CONFIG:-configs/default.yaml}"

# Compute job: pin offline. The scoring SIF + datasets were staged by stage.sbatch.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${BENCHFORGE_HF_HOME:?BENCHFORGE_HF_HOME must be set by activate_env.sh}"

# Each array task drives exactly one shard. Outside an array (manual run) default to 0.
SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"

echo "[bf-score] $(date -Is) host=$(hostname) shard=${SHARD_ID} config=${CONFIG}"

# --- requeue-safe USR1 trap (IDENTICAL pattern to generate.sbatch) ----------------
BENCHFORGE_PY_PID=""
_on_usr1() {
  echo "[bf-score] $(date -Is) USR1 received (preemption/time-limit warning); checkpointing shard=${SHARD_ID}"
  if [[ -n "${BENCHFORGE_PY_PID}" ]] && kill -0 "${BENCHFORGE_PY_PID}" 2>/dev/null; then
    # SIGTERM -> CLI's graceful flush+checkpoint handler.
    kill -TERM "${BENCHFORGE_PY_PID}" 2>/dev/null || true
    # Give the flush a bounded grace window (well inside the 120s USR1 lead time).
    wait "${BENCHFORGE_PY_PID}" 2>/dev/null || true
  fi
  echo "[bf-score] $(date -Is) checkpoint flushed; exit 142 -> Slurm requeue"
  exit 142
}
trap '_on_usr1' USR1

# The 'score' subcommand performs the apptainer '--net --network none' exec of the
# family SIF internally and refuses shards lacking the generate done-marker.
#
# Run the CLI in the BACKGROUND so the shell stays responsive to USR1, then wait.
# --resume reads the committed cursor and skips already-committed sample keys.
python -m benchforge.cli score --config "${CONFIG}" --shard-id "${SHARD_ID}" --resume "${@}" &
BENCHFORGE_PY_PID=$!

# `wait` returns when python exits OR is interrupted by the trapped USR1.
wait "${BENCHFORGE_PY_PID}"
BENCHFORGE_RC=$?

echo "[bf-score] $(date -Is) shard=${SHARD_ID} python exited rc=${BENCHFORGE_RC}"
exit "${BENCHFORGE_RC}"
