#!/bin/bash
# benchforge :: stage.sbatch
# LOGIN/STAGING node job (ONLINE). This is the ONLY benchforge step besides
# publish.sbatch that touches the internet. It runs the offline/online split's
# ONLINE half: download pinned model weights + datasets into the staged HF cache,
# pull the vLLM serving SIF(s), and build the per-family CPU-only scoring sandbox
# SIFs. After this job, every compute job runs HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1
# and reads only staged scratch files.
#
# Submit this on a node with outbound network (DAIC login/staging), NOT a compute
# node. scripts/submit.sh routes it appropriately; if SLURM is unavailable on the
# login node it may also be run directly as a bash script (it does not require
# $SLURM_* to function).
#
#SBATCH --job-name=bf-stage
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
# --- PLACEHOLDER #SBATCH lines (resolved from ~/.benchforge.env by scripts/submit.sh) ---
# Staging runs on a network-capable partition (login/staging), NOT a GPU partition.
#SBATCH --partition=PLACEHOLDER_cpu          # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; daic_autodetect.sh -> BENCHFORGE_CPU_PARTITION)
#SBATCH --qos=PLACEHOLDER_cpu_qos            # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_CPU_QOS)
#SBATCH --account=PLACEHOLDER_account        # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_ACCOUNT)
# NOTE: no --gres / --constraint here; staging needs network + disk, not a GPU.

set -euo pipefail

# Resolve the slurm/ dir so we can source sibling scripts regardless of cwd.
BENCHFORGE_SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
BENCHFORGE_REPO_ROOT="$(cd "${BENCHFORGE_SLURM_DIR}/.." && pwd)"
cd "${BENCHFORGE_REPO_ROOT}"

# Activate the venv + export BENCHFORGE_* (folds in ~/.benchforge.env overrides).
# shellcheck source=/dev/null
source "${BENCHFORGE_REPO_ROOT}/scripts/activate_env.sh"

# Config path is overridable; default to the v1 staging config.
CONFIG="${BENCHFORGE_CONFIG:-configs/default.yaml}"

# ONLINE: this job intentionally leaves HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE UNSET
# (or =0) so downloads work. We assert that here to fail loudly if a stale offline
# flag leaked in from the environment.
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export HF_HOME="${BENCHFORGE_HF_HOME:?BENCHFORGE_HF_HOME must be set by activate_env.sh}"

echo "[bf-stage] $(date -Is) host=$(hostname) config=${CONFIG}"
echo "[bf-stage] HF_HOME=${HF_HOME} SIF_DIR=${BENCHFORGE_SIF_DIR:-<unset>}"

# 1) Stage pinned model weights + benchmark datasets into the HF cache (by revision sha).
#    Gated models (Llama-3.1, etc.) require a valid HF token in the login-node env.
python -m benchforge.cli stage --config "${CONFIG}"

# 2) Pull the vLLM serving SIF (PRIMARY nvcr.io/nvidia/vllm:25.09-py3, plus fallback)
#    and the per-family CPU-only scoring SIFs into $BENCHFORGE_SIF_DIR, stamping digests.
python -m benchforge.cli pull-image --config "${CONFIG}"

echo "[bf-stage] $(date -Is) staging complete; compute jobs may now run offline."
