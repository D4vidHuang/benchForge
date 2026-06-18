#!/bin/bash
# benchforge :: publish.sbatch
# LOGIN/STAGING node job (ONLINE). The second and final internet-touching step.
# Assembles the HF upload layout and uploads via HfApi().upload_large_folder(
# repo_type='dataset', num_workers=publish.num_workers) from the login node only:
#   - D4vidHuang/benchforge-results      (per-sample Parquet, Hive-partitioned)
#   - D4vidHuang/benchforge-leaderboard  (aggregate Parquet, recomputed-from-raw)
#   - D4vidHuang/benchforge-leaderboard-space (Gradio Space; load_dataset() at startup)
# Must run AFTER aggregate.sbatch. Requires a valid HF write token in the login-node
# environment (e.g. HF_TOKEN). Never runs on a compute node.
#
#SBATCH --job-name=bf-publish
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
# --- PLACEHOLDER #SBATCH lines (resolved from ~/.benchforge.env by scripts/submit.sh) ---
# Publishing runs on a network-capable partition (login/staging), NOT a GPU partition.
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

# ONLINE: uploads need the network. Assert offline flags are OFF so a stale export
# from a compute shell does not silently disable the Hub.
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export HF_HOME="${BENCHFORGE_HF_HOME:?BENCHFORGE_HF_HOME must be set by activate_env.sh}"

echo "[bf-publish] $(date -Is) host=$(hostname) config=${CONFIG}"
echo "[bf-publish] namespace=$(python scripts/cfg.py "${CONFIG}" publish.namespace D4vidHuang)"

# Assemble publish/ layout from raw + recomputed leaderboard, then upload_large_folder.
# --dry-run (passed via "${@}") assembles and validates without uploading.
python -m benchforge.cli publish --config "${CONFIG}" "${@}"

echo "[bf-publish] $(date -Is) publish complete."
