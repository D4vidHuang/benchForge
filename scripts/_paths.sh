# ---------------------------------------------------------------------------
# benchForge :: shared path + cache resolution   (sourced, not executed)
# ---------------------------------------------------------------------------
# DAIC home dirs have a TINY quota. This file pins BENCHFORGE_SCRATCH off $HOME
# and redirects EVERY package / Python / build cache onto that big shared disk,
# so `uv`, pip, HF, and apptainer never write to $HOME. Sourced by setup_env.sh
# and activate_env.sh. The caller may set _BENCHFORGE_REPO first; otherwise we
# derive it. Mirrors preCal/scripts/_paths.sh, with the BENCHFORGE_* prefix and
# the GPU-generate / CPU-score SIF layout.
# ---------------------------------------------------------------------------

# Repo root (abs).
if [[ -z "${_BENCHFORGE_REPO:-}" ]]; then
  _BENCHFORGE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

# --- BENCHFORGE_SCRATCH: default to a sibling of the repo when the repo lives on
#     a big shared disk (/tudelft.net/... or /scratch/...); never default to $HOME.
if [[ -z "${BENCHFORGE_SCRATCH:-}" ]]; then
  _benchforge_parent="$(dirname "${_BENCHFORGE_REPO}")"
  case "${_BENCHFORGE_REPO}" in
    /tudelft.net/*|/scratch/*|/projects/*) BENCHFORGE_SCRATCH="${_benchforge_parent}/benchforge-scratch" ;;
    *)                                     BENCHFORGE_SCRATCH="${HOME}/benchforge-scratch" ;;   # local/dev
  esac
fi
export BENCHFORGE_SCRATCH

# HF home (staged weights/datasets) + the two SIF homes.
export BENCHFORGE_HF_HOME="${BENCHFORGE_HF_HOME:-${BENCHFORGE_SCRATCH}/hf}"
export HF_HOME="${BENCHFORGE_HF_HOME}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export BENCHFORGE_SIF_DIR="${BENCHFORGE_SIF_DIR:-${BENCHFORGE_SCRATCH}/sif}"
export BENCHFORGE_ENV_NAME="${BENCHFORGE_ENV_NAME:-.venv}"

# --- FORCE all caches/installs onto scratch (NOT ${VAR:-default}) -------------
# DAIC's default profile pre-exports some of these to $HOME (confirmed on the
# sibling preCal run: XDG_CACHE_HOME=$HOME/.cache, UV_CACHE_DIR=$HOME/.cache/uv),
# so a :-default would INHERIT the $HOME value and re-hit the tiny home quota.
# Override unconditionally.
export XDG_DATA_HOME="${BENCHFORGE_SCRATCH}/share"          # uv managed CPython -> $XDG_DATA_HOME/uv/python
export XDG_CACHE_HOME="${BENCHFORGE_SCRATCH}/cache/xdg"
export XDG_CONFIG_HOME="${BENCHFORGE_SCRATCH}/config"
export UV_INSTALL_DIR="${BENCHFORGE_SCRATCH}/bin"           # the uv binary
export UV_CACHE_DIR="${BENCHFORGE_SCRATCH}/cache/uv"        # wheels/build cache
export UV_PYTHON_INSTALL_DIR="${BENCHFORGE_SCRATCH}/share/uv/python"
export PIP_CACHE_DIR="${BENCHFORGE_SCRATCH}/cache/pip"
export UV_NO_MODIFY_PATH=1                                  # don't touch ~/.bashrc
# apptainer needs chmod, which the staff-umbrella network FS FORBIDS, and its
# default cache is ~/.cache/apptainer ($HOME quota). Use a node-local, chmod-capable
# disk (/tmp) for its cache + build tmp; the finished SIF is copied to $BENCHFORGE_SIF_DIR
# separately (a plain file). Node-local on EVERY node (login + compute).
_BENCHFORGE_LOCAL_TMP="${TMPDIR:-/tmp}/${USER:-benchforge}"
export APPTAINER_CACHEDIR="${_BENCHFORGE_LOCAL_TMP}/apptainer-cache"
export APPTAINER_TMPDIR="${_BENCHFORGE_LOCAL_TMP}/apptainer-tmp"
export SINGULARITY_CACHEDIR="${APPTAINER_CACHEDIR}"
export SINGULARITY_TMPDIR="${APPTAINER_TMPDIR}"
# Repo-local venv (repo is on the big disk too); override with BENCHFORGE_VENV
# or BENCHFORGE_ENV_NAME (the venv dir name, default ".venv").
export BENCHFORGE_VENV="${BENCHFORGE_VENV:-${_BENCHFORGE_REPO}/${BENCHFORGE_ENV_NAME}}"

# Make a scratch-installed uv (and any ~/.local/.cargo uv) reachable.
export PATH="${BENCHFORGE_SCRATCH}/bin:${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

mkdir -p "${BENCHFORGE_SCRATCH}" "${BENCHFORGE_HF_HOME}" "${BENCHFORGE_SIF_DIR}" \
         "${UV_INSTALL_DIR}" "${UV_CACHE_DIR}" "${UV_PYTHON_INSTALL_DIR}" \
         "${XDG_DATA_HOME}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" \
         "${PIP_CACHE_DIR}" 2>/dev/null || true
mkdir -p "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}" 2>/dev/null || true   # node-local
