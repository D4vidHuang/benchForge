#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: create the Python environment  (uv-first; conda fallback)
# ---------------------------------------------------------------------------
#   bash scripts/setup_env.sh             # uv venv (.venv) + install requirements.txt
#   bash scripts/setup_env.sh --update    # re-sync deps into the existing env
#   bash scripts/setup_env.sh --python 3.11
#   bash scripts/setup_env.sh --conda     # force the legacy conda path (env/environment.yml)
#
# DAIC has no conda -> uv is the default. uv manages its own Python, so NO module
# system is required. This venv covers the CPU-side orchestration ONLY: config /
# manifest / plan logic, metrics (Chen et al. pass@k + bootstrap CI), atomic IO,
# provenance, aggregate, publish, and the thin OpenAI clients. The GPU GENERATE
# step runs inside the vLLM sm_120 SIF and the SCORE step inside the per-family
# CPU scoring SIF (scripts/pull_image.sh) — NOT this venv. The venv lives at
# $BENCHFORGE_VENV (default <repo>/${BENCHFORGE_ENV_NAME:-.venv}) on the shared
# filesystem, so compute nodes can activate it too.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REQ="${REPO_ROOT}/requirements.txt"
PYVER="3.11"
DO_UPDATE=0
FORCE_CONDA=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --update)  DO_UPDATE=1; shift ;;
    --conda)   FORCE_CONDA=1; shift ;;
    --python)  PYVER="$2"; shift 2 ;;
    --name)    BENCHFORGE_ENV_NAME="$2"; shift 2 ;;   # conda path only
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "setup_env.sh: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

# Honor user overrides, then resolve BENCHFORGE_SCRATCH + redirect ALL uv/pip/HF
# caches onto the big shared disk (DAIC $HOME has a tiny quota). _paths.sh sets
# BENCHFORGE_SCRATCH, BENCHFORGE_VENV, UV_INSTALL_DIR, UV_CACHE_DIR, … .
[[ -f "${HOME}/.benchforge.env" ]] && source "${HOME}/.benchforge.env"
_BENCHFORGE_REPO="${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/_paths.sh"

# --------------------------------------------------------------------------- uv
ensure_uv() {
  command -v uv >/dev/null 2>&1 && return 0
  echo "[setup_env] uv not found — installing to ${UV_INSTALL_DIR} (needs internet; login node)…"
  # UV_INSTALL_DIR (scratch) + UV_NO_MODIFY_PATH keep the install OFF the $HOME quota.
  curl -LsSf https://astral.sh/uv/install.sh | sh || return 1
  command -v uv >/dev/null 2>&1
}

if [[ "${FORCE_CONDA}" -eq 0 ]] && ensure_uv; then
  echo "[setup_env] uv $(uv --version 2>/dev/null | awk '{print $2}')  venv=${BENCHFORGE_VENV}  python=${PYVER}"
  mkdir -p "$(dirname "${BENCHFORGE_VENV}")"
  if [[ ! -d "${BENCHFORGE_VENV}" ]]; then
    uv venv "${BENCHFORGE_VENV}" --python "${PYVER}"
  else
    echo "[setup_env] venv exists (use --update to re-sync deps)."
  fi
  [[ -d "${BENCHFORGE_VENV}" ]] || { echo "[setup_env] FATAL: venv create failed"; exit 3; }

  STAMP="${BENCHFORGE_VENV}/.benchforge-deps-ok"
  if [[ ! -f "${STAMP}" || "${DO_UPDATE}" -eq 1 ]]; then
    if [[ -f "${REQ}" ]]; then
      echo "[setup_env] installing requirements via uv (CPU-only core; ~1-2 min)…"
      # hf_transfer accelerates staged download/upload on login nodes.
      # Explicit --cache-dir is bulletproof even if the shell pre-exports UV_CACHE_DIR to $HOME.
      uv pip install --cache-dir "${UV_CACHE_DIR}" --python "${BENCHFORGE_VENV}/bin/python" -r "${REQ}" hf_transfer
      touch "${STAMP}"
    else
      echo "[setup_env] WARN: ${REQ} not found — created an empty venv only."
      echo "[setup_env]       (the requirements bundle authors requirements.txt; re-run with --update once it exists)."
    fi
  else
    echo "[setup_env] deps already installed (stamp ${STAMP}); pass --update to refresh."
  fi
  echo "[setup_env] done."
  echo "[setup_env] activate with:  source scripts/activate_env.sh   (sources ${BENCHFORGE_VENV})"
  echo "[setup_env] CONTAINER note: the GPU generate engine + CPU scoring harnesses run from SIFs, not this venv:"
  echo "[setup_env]   bash scripts/pull_image.sh"
  exit 0
fi

# ------------------------------------------------------------------ conda fallback
echo "[setup_env] uv unavailable or --conda forced → legacy conda/mamba path."
ENV_FILE="${REPO_ROOT}/env/environment.yml"
ENV_NAME="${BENCHFORGE_ENV_NAME:-benchforge}"
if command -v module >/dev/null 2>&1; then
  module load 2>/dev/null miniconda3 || module load 2>/dev/null anaconda3 || true
fi
CONDA_BIN=""
if command -v mamba >/dev/null 2>&1; then CONDA_BIN=mamba
elif command -v conda >/dev/null 2>&1; then CONDA_BIN=conda
else
  echo "setup_env.sh: neither uv nor conda/mamba available." >&2
  echo "  Install uv:  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 3
fi
echo "[setup_env] using ${CONDA_BIN}; env='${ENV_NAME}'; file=${ENV_FILE}"
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "setup_env.sh: ${ENV_FILE} not found (the conda path expects env/environment.yml)." >&2
  exit 3
fi
if "${CONDA_BIN}" env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  if [[ "${DO_UPDATE}" -eq 1 ]]; then
    "${CONDA_BIN}" env update -n "${ENV_NAME}" -f "${ENV_FILE}" --prune
  else
    echo "[setup_env] env '${ENV_NAME}' exists (use --update to refresh)."
  fi
else
  "${CONDA_BIN}" env create -n "${ENV_NAME}" -f "${ENV_FILE}"
fi
echo "[setup_env] done. Activate: source scripts/activate_env.sh"
