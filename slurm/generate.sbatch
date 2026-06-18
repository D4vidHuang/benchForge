#!/bin/bash
# benchforge :: generate.sbatch
# GPU ARRAY job, pure backfill citizenship. One GPU per array task; each task owns
# exactly one gen shard, indexed by $SLURM_ARRAY_TASK_ID into shards/manifest.jsonl.
# A task starts ONE vLLM OpenAI-compatible /v1 endpoint from the staged SIF and runs
# the benchmark's adapter as a thin client, appending samples with fsync + atomic
# rename, and only writes manifests/generate-<id>.done after the sample row-count
# reconciles vs the manifest's n.
#
# REQUEUE-SAFE PREEMPTION PATTERN (identical to score.sbatch; mirrors preCal):
#   --signal=B:USR1@120 -> Slurm sends USR1 to THIS batch shell ~120s before the
#   wall-clock/preemption kill. We run the python CLI in the BACKGROUND (&), record
#   its PID, and `wait` on it. On USR1 we forward TERM to the python pid so it flushes
#   the append-only committed cursor + checkpoints, then we exit 142 -> Slurm requeues
#   the task (or resubmit_pending.sh resubmits if requeue is admin-gated on DAIC).
#   --open-mode=append keeps the requeued task's log contiguous; --requeue arms it.
#
# NOTE on DAIC: live preemption is DISABLED there, so in practice USR1 fires from the
# short --time hitting its ceiling, not from a higher-priority job bumping us. The
# trap is correct in both cases. backfill ordering + short --time are the only yield
# levers; monitor_backfill.sh watches the GPU-second floor.
#
#SBATCH --job-name=bf-generate
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
# --- PLACEHOLDER #SBATCH lines (resolved from ~/.benchforge.env by scripts/submit.sh) ---
# One GPU per task. partition/gres/constraint/account/qos/nice/time/array are all
# overridden by submit.sh from ~/.benchforge.env; the --array %FREE cap is sized at
# submit from the live idle Pro 6000 count minus compute.headroom_gpus(2).
#SBATCH --partition=PLACEHOLDER_gpu          # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_GPU_PARTITION)
#SBATCH --gres=gpu:PLACEHOLDER_pro6000:1     # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_GRES)
#SBATCH --constraint=PLACEHOLDER_sm120       # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_CONSTRAINT)
#SBATCH --account=PLACEHOLDER_account        # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_ACCOUNT)
#SBATCH --qos=PLACEHOLDER_gpu_qos            # PLACEHOLDER long (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_GPU_QOS)
#SBATCH --nice=PLACEHOLDER_nice              # PLACEHOLDER 1000000 (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_NICE)
#SBATCH --time=PLACEHOLDER_gpu_time          # PLACEHOLDER 04:00:00 (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_GPU_TIME)
#SBATCH --array=PLACEHOLDER_array            # PLACEHOLDER 0-(N-1)%FREE (sized at submit by scripts/submit.sh from live idle Pro 6000 count - compute.headroom_gpus)

set -euo pipefail

BENCHFORGE_SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
BENCHFORGE_REPO_ROOT="$(cd "${BENCHFORGE_SLURM_DIR}/.." && pwd)"
cd "${BENCHFORGE_REPO_ROOT}"

# shellcheck source=/dev/null
source "${BENCHFORGE_REPO_ROOT}/scripts/activate_env.sh"

CONFIG="${BENCHFORGE_CONFIG:-configs/default.yaml}"

# Compute job: pin offline. Weights/datasets/SIFs were staged by stage.sbatch.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${BENCHFORGE_HF_HOME:?BENCHFORGE_HF_HOME must be set by activate_env.sh}"

# Each array task drives exactly one shard. Outside an array (manual run) default to 0.
SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"

echo "[bf-generate] $(date -Is) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-<unset>} shard=${SHARD_ID} config=${CONFIG}"

# --- requeue-safe USR1 trap -------------------------------------------------------
# Forward a graceful TERM to the python pid so the CLI flushes the committed cursor
# and writes a checkpoint, then exit 142 to trigger Slurm requeue. We do NOT use
# signal.alarm()-style handling here; the hard wall-clock kill of hostile child
# samples is the sandbox's job, this trap is only the job-level preemption handshake.
BENCHFORGE_PY_PID=""
_on_usr1() {
  echo "[bf-generate] $(date -Is) USR1 received (preemption/time-limit warning); checkpointing shard=${SHARD_ID}"
  if [[ -n "${BENCHFORGE_PY_PID}" ]] && kill -0 "${BENCHFORGE_PY_PID}" 2>/dev/null; then
    # SIGTERM -> CLI's graceful flush+checkpoint handler.
    kill -TERM "${BENCHFORGE_PY_PID}" 2>/dev/null || true
    # Give the flush a bounded grace window (well inside the 120s USR1 lead time).
    wait "${BENCHFORGE_PY_PID}" 2>/dev/null || true
  fi
  echo "[bf-generate] $(date -Is) checkpoint flushed; exit 142 -> Slurm requeue"
  exit 142
}
trap '_on_usr1' USR1

# Run the CLI in the BACKGROUND so the shell stays responsive to USR1, then wait.
# --resume reads the committed cursor and skips already-committed sample keys.
python -m benchforge.cli generate --config "${CONFIG}" --shard-id "${SHARD_ID}" --resume "${@}" &
BENCHFORGE_PY_PID=$!

# `wait` returns when python exits OR is interrupted by the trapped USR1.
wait "${BENCHFORGE_PY_PID}"
BENCHFORGE_RC=$?

echo "[bf-generate] $(date -Is) shard=${SHARD_ID} python exited rc=${BENCHFORGE_RC}"
exit "${BENCHFORGE_RC}"
