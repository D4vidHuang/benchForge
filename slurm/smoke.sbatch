#!/bin/bash
# benchforge :: smoke.sbatch
# SINGLE-GPU end-to-end readiness GATE. This is the one job that proves an RTX Pro
# 6000 (Blackwell, sm_120) node can actually run the protocol before we burn a full
# array on it. It is intentionally heavier than a unit test and lighter than a real
# shard. It does, in order:
#   1. ARCH PROBE: launch BOTH vLLM SIFs (PRIMARY nvcr.io/nvidia/vllm:25.09-py3 and
#      engine.fallback_image) on this GPU and grep their startup for the fatal
#      "no kernel image is available for execution on the device" sm_120 mismatch.
#      The PRIMARY image is DAIC-UNVERIFIED for sm_120 until this passes; the gate
#      records which image(s) are usable and stamps the engine digest per row.
#   2. TEMPLATE PROBE: assert EXACTLY-ONE chat template (templating_mode chat|completions),
#      prompt-diff against the frozen golden, and record chat_template_sha.
#   3. TOOLCHAIN PROBE: exec each CPU-only family scoring SIF with --net --network none
#      and confirm the offline harness toolchain imports + a trivial unit scores.
#   4. TINY SLICE: generate -> score -> aggregate over a handful of samples, end to end,
#      using the real CLI path (so the gate exercises manifest/marker/commit logic too).
# Exits non-zero on the FIRST failed probe so submit.sh can refuse to launch the arrays.
#
#SBATCH --job-name=bf-smoke
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
# --- PLACEHOLDER #SBATCH lines (resolved from ~/.benchforge.env by scripts/submit.sh) ---
# The gate needs exactly one Pro 6000 to prove the sm_120 image works.
#SBATCH --partition=PLACEHOLDER_gpu          # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_GPU_PARTITION)
#SBATCH --gres=gpu:PLACEHOLDER_pro6000:1     # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_GRES)
#SBATCH --constraint=PLACEHOLDER_sm120       # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_CONSTRAINT)
#SBATCH --qos=PLACEHOLDER_gpu_qos            # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_GPU_QOS)
#SBATCH --account=PLACEHOLDER_account        # PLACEHOLDER (resolved from ~/.benchforge.env by scripts/submit.sh; -> BENCHFORGE_ACCOUNT)
# Smoke is a one-off gate, not backfill citizenship: a short --time with no punitive
# --nice gets it scheduled promptly. The arrays (generate.sbatch) carry the nice/requeue.

set -euo pipefail

BENCHFORGE_SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
BENCHFORGE_REPO_ROOT="$(cd "${BENCHFORGE_SLURM_DIR}/.." && pwd)"
cd "${BENCHFORGE_REPO_ROOT}"

# shellcheck source=/dev/null
source "${BENCHFORGE_REPO_ROOT}/scripts/activate_env.sh"

CONFIG="${BENCHFORGE_CONFIG:-configs/default.yaml}"

# Compute job: pin offline. Weights, datasets and SIFs were staged by stage.sbatch.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${BENCHFORGE_HF_HOME:?BENCHFORGE_HF_HOME must be set by activate_env.sh}"

echo "[bf-smoke] $(date -Is) host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-<unset>} config=${CONFIG}"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader || \
  echo "[bf-smoke] WARN: nvidia-smi unavailable; arch probe relies on vLLM startup logs"

# All four probes live behind the CLI's 'smoke' subcommand so the gate logic is unit
# testable on CPU and the sm_120 arch grep, template prompt-diff, offline toolchain
# check and tiny gen->score->aggregate slice stay in one auditable place. The
# subcommand returns non-zero on the first failed probe; -e propagates that out.
python -m benchforge.cli smoke --config "${CONFIG}" "${@}"

echo "[bf-smoke] $(date -Is) GATE PASSED; safe to submit generate/score arrays."
