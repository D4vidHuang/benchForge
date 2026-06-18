#!/bin/bash
# benchforge :: plan.sbatch
# CPU job (OFFLINE-safe). Deterministically enumerates the
# model x benchmark x scenario x sample-window matrix and writes the single source
# of truth, $BENCHFORGE_SCRATCH/<run.name>/shards/manifest.jsonl, plus the empty
# manifests/ resume scaffolding. Cheap and fast; no GPU. Must run AFTER stage.sbatch
# (it reads staged dataset revisions to size sample windows) and BEFORE the
# generate/score arrays (which index into the manifest by --shard-id).
#
#SBATCH --job-name=bf-plan
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
# --- PLACEHOLDER #SBATCH lines (resolved from ~/.benchforge.env by scripts/submit.sh) ---
#SBATCH --partition=PLACEHOLDER_cpu          # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_CPU_PARTITION)
#SBATCH --qos=PLACEHOLDER_cpu_qos            # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_CPU_QOS)
#SBATCH --account=PLACEHOLDER_account        # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_ACCOUNT)

set -euo pipefail

BENCHFORGE_SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
BENCHFORGE_REPO_ROOT="$(cd "${BENCHFORGE_SLURM_DIR}/.." && pwd)"
cd "${BENCHFORGE_REPO_ROOT}"

# shellcheck source=/dev/null
source "${BENCHFORGE_REPO_ROOT}/scripts/activate_env.sh"

CONFIG="${BENCHFORGE_CONFIG:-configs/default.yaml}"

# Planning reads only staged scratch files; pin offline to keep behaviour identical
# to the compute path and to fail loudly if something tries to hit the network.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "[bf-plan] $(date -Is) host=$(hostname) config=${CONFIG}"

# --force re-plans (overwrites the manifest atomically); default refuses to clobber
# a manifest that already has committed progress. scripts/submit.sh passes flags through.
python -m benchforge.cli plan --config "${CONFIG}" "${@}"

echo "[bf-plan] $(date -Is) manifest written under \$BENCHFORGE_SCRATCH/<run.name>/shards/"
