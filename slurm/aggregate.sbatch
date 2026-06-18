#!/bin/bash
# benchforge :: aggregate.sbatch
# CPU job (OFFLINE-safe). Deterministically RECOMPUTES the leaderboard from the raw
# per-sample score/<shard_id>/results.jsonl files -- it is never a running tally.
# Produces one aggregate row per model x benchmark: greedy temp=0.0 pass@1 headline,
# pass@k (k in {5,10}) where n_samples>=k via the unbiased Chen et al. estimator
# (REFUSED when n<k), and a bootstrap-over-problems 95% CI on every aggregate.
# Reads the manifest to know which (model,benchmark) cells are expected and which
# shards reconciled. Must run AFTER the score array drains. No GPU, no network.
#
#SBATCH --job-name=bf-aggregate
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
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

# Recompute reads only staged scratch files; pin offline for parity with compute.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Make the bootstrap RNG path deterministic regardless of any inherited PYTHONHASHSEED.
export PYTHONHASHSEED=0

echo "[bf-aggregate] $(date -Is) host=$(hostname) config=${CONFIG}"

# Deterministic recompute -> publish/benchforge-leaderboard/ Parquet layout.
python -m benchforge.cli aggregate --config "${CONFIG}" "${@}"

echo "[bf-aggregate] $(date -Is) leaderboard recomputed from raw under \$BENCHFORGE_SCRATCH/<run.name>/publish/"
