#!/bin/bash
# ---------------------------------------------------------------------------
# benchForge :: env activation (sourced by every sbatch and helper script)
# ---------------------------------------------------------------------------
# Sets BENCHFORGE_* path vars, loads DAIC modules (CUDA + apptainer), and
# activates the uv venv created by setup_env.sh. Source this — do NOT execute it
# (it is sourced, so it must NOT `set -e`: that would kill the caller's shell).
#
#   source scripts/activate_env.sh
#
# Override any of these by exporting before sourcing, or in ~/.benchforge.env.
# Mirrors preCal/scripts/activate_env.sh with the BENCHFORGE_* prefix.
# ---------------------------------------------------------------------------

# ------------------------------ USER OVERRIDES -----------------------------
# Per-user overrides (probed partitions/gres/account/qos/sandbox-mode, scratch
# path) live here so nothing DAIC-specific is hardcoded in version control. This
# is the file scripts/daic_autodetect.sh + scripts/sandbox_probe.sh write into,
# and scripts/submit.sh reads back to override the sbatch #SBATCH PLACEHOLDER lines.
if [[ -f "${HOME}/.benchforge.env" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/.benchforge.env"
fi

# ------------------------------ PATHS + CACHES -----------------------------
# Resolve BENCHFORGE_SCRATCH (off the tiny $HOME quota) and redirect every
# uv/pip/HF/apptainer cache onto the big shared disk. Single source of truth:
# scripts/_paths.sh.
_BENCHFORGE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "${_BENCHFORGE_REPO}/scripts/_paths.sh"

mkdir -p "${BENCHFORGE_SCRATCH}" "${BENCHFORGE_HF_HOME}" "${BENCHFORGE_SIF_DIR}" 2>/dev/null || true

# ------------------------------ MODULES ------------------------------------
# DAIC uses Lmod/environment-modules. Names are PLACEHOLDERS — confirm with
# `module avail` (scripts/daic_probe.sh). Failures are non-fatal so local/dev
# (macOS, no module system) still works. The Python env is uv (no conda), and the
# vLLM generate + per-family score steps run inside apptainer SIFs (which bring
# their own CUDA/python), so we only try CUDA + container modules here.
if command -v module >/dev/null 2>&1; then
  module purge 2>/dev/null || true
  # CUDA toolkit for any non-container GPU diagnostic (vLLM brings its own runtime).
  module load 2>/dev/null cuda/13.0 || module load 2>/dev/null cuda || true
  # Container runtime for the vLLM + scoring SIFs.
  module load 2>/dev/null apptainer || module load 2>/dev/null singularity || true
fi

# ------------------------- PYTHON ENV (uv venv) ----------------------------
# BENCHFORGE_VENV (default <repo>/${BENCHFORGE_ENV_NAME:-.venv} on the shared FS)
# is set by scripts/_paths.sh. The venv covers the CPU-side orchestration:
# config/manifest/plan, metrics (pass@k + bootstrap CI), provenance, aggregate,
# publish, and the thin OpenAI clients. Heavy GPU/harness internals run in SIFs.
if [[ -f "${BENCHFORGE_VENV}/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${BENCHFORGE_VENV}/bin/activate"
  echo "[activate_env] uv venv active: ${BENCHFORGE_VENV} (python: $(command -v python))"
else
  echo "[activate_env] WARN: no uv venv at ${BENCHFORGE_VENV} — run scripts/setup_env.sh (python: $(command -v python || echo none))"
fi

# ------------------------------ HF / RUNTIME -------------------------------
# Egress policy differs per node. ALL internet I/O (model+dataset download, SIF
# pulls, gated fetch, upload) happens ONLY on login/staging nodes; compute nodes
# run offline. We do NOT force HF_HUB_OFFLINE here — the online callers (stage,
# pull-image, publish) clear it explicitly, and the offline sbatch bodies set it.
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"

echo "[activate_env] BENCHFORGE_SCRATCH=${BENCHFORGE_SCRATCH}"
echo "[activate_env] HF_HOME=${HF_HOME}"
echo "[activate_env] BENCHFORGE_SIF_DIR=${BENCHFORGE_SIF_DIR}"
echo "[activate_env] sandbox mode=${BENCHFORGE_SANDBOX_MODE:-<unprobed: run scripts/sandbox_probe.sh>}"
