#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: pre-flight environment validation
# ---------------------------------------------------------------------------
#   bash scripts/check_env.sh                       # full report (exit 0 iff all hard checks pass)
#   bash scripts/check_env.sh --quick               # fast subset for inside sbatch (GPU+offline+scratch)
#   bash scripts/check_env.sh --config configs/smoke.yaml   # read SIF names/ports from a config
#
# Validates the things that silently break a Blackwell GPU-generate / CPU-score run:
#   * a GPU is visible (CUDA_VISIBLE_DEVICES / nvidia-smi) and is sm_120 (compute_cap 12.0)
#   * a TINY vLLM /v1 generation actually returns text (proves the sm_120 image's kernels
#     load — the #1 risk for the nvcr.io/nvidia/vllm:25.09-py3 PRIMARY image)
#   * HF offline flags are set on compute nodes (offline.hf_hub_offline=1)
#   * scratch exists and is writable; reports free space / quota
#   * the vLLM SIF (gen) + per-family scoring SIFs (score) are present
#   * the INNER sandbox layer (resource.setrlimit RLIMIT_AS) is actually enforced
# Hard failures -> non-zero exit; advisories -> warnings only.
# ---------------------------------------------------------------------------
set -euo pipefail
# PRE-FLIGHT script: it must run EVERY check and tally failures/warnings, then exit
# non-zero ONLY if a HARD check failed (see the summary). Aborting on the first
# failed check would hide the rest, so we relax errexit right after declaring it;
# -u and pipefail stay on. (Mirrors the sibling preCal check_env.sh.)
set +e

QUICK=0
CONFIG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)  QUICK=1; shift ;;
    --config) CONFIG="$2"; shift 2 ;;
    *) echo "check_env.sh: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[[ -f "${HOME}/.benchforge.env" ]] && source "${HOME}/.benchforge.env"
# Resolve paths/caches (also sets BENCHFORGE_SCRATCH/SIF_DIR if unset).
_BENCHFORGE_REPO="${REPO_ROOT}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/_paths.sh"
: "${BENCHFORGE_SCRATCH:=${HOME}/benchforge-scratch}"
: "${BENCHFORGE_HF_HOME:=${BENCHFORGE_SCRATCH}/hf}"
: "${BENCHFORGE_SIF_DIR:=${BENCHFORGE_SCRATCH}/sif}"

# Resolve the vLLM image basename for the expected SIF filename (default = locked PRIMARY).
VLLM_IMAGE="nvcr.io/nvidia/vllm:25.09-py3"
if [[ -n "${CONFIG}" && -f "${CONFIG}" ]]; then
  VLLM_IMAGE="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" engine.image "${VLLM_IMAGE}" 2>/dev/null || echo "${VLLM_IMAGE}")"
fi
VLLM_SIF="${BENCHFORGE_SIF_DIR}/$(echo "${VLLM_IMAGE}" | sed -E 's#[/:]#_#g').sif"

fail=0
warn=0
ok()   { echo "  [OK]   $*"; }
note() { echo "  [..]   $*"; }
wrn()  { echo "  [WARN] $*"; warn=$((warn+1)); }
err()  { echo "  [FAIL] $*"; fail=$((fail+1)); }

echo "== benchForge check_env ($([[ $QUICK -eq 1 ]] && echo quick || echo full)) on $(hostname) =="

# --------------------------- GPU visibility --------------------------------
echo "-- GPU --"
if command -v nvidia-smi >/dev/null 2>&1; then
  if nvidia-smi -L >/dev/null 2>&1; then
    nvidia-smi -L | sed 's/^/  /'
    ok "nvidia-smi sees $(nvidia-smi -L | wc -l | tr -d ' ') GPU(s)"
  else
    err "nvidia-smi present but lists no GPUs (no allocation / driver issue)"
  fi
  # sm_120 / compute capability 12.0 check (Blackwell RTX Pro 6000).
  CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ')"
  if [[ -n "${CC}" ]]; then
    note "compute capability: ${CC}"
    if [[ "${CC}" == "12.0" ]]; then ok "Blackwell sm_120 confirmed"
    else wrn "compute_cap=${CC} (expected 12.0 for RTX Pro 6000); ensure the vLLM image ships sm_120 kernels"; fi
  else
    wrn "could not read compute_cap (old nvidia-smi?); verify sm_120 manually"
  fi
  # 96 GB VRAM sanity (RTX Pro 6000 = 96 GB).
  MEM="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ')"
  [[ -n "${MEM}" ]] && note "VRAM total: ${MEM} MiB (expect ~98000 for the 96 GB Pro 6000)"
else
  err "nvidia-smi not found — not on a GPU node, or no CUDA driver"
fi

# --------------------------- HF offline flags ------------------------------
echo "-- HF offline --"
if [[ "${HF_HUB_OFFLINE:-0}" == "1" && "${TRANSFORMERS_OFFLINE:-0}" == "1" ]]; then
  ok "HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 (compute-node offline mode)"
else
  wrn "HF offline flags not both set (HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-unset}, TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-unset}) — fine on stage/publish login nodes, REQUIRED on compute"
fi
if [[ -d "${BENCHFORGE_HF_HOME}" ]]; then ok "HF_HOME exists: ${BENCHFORGE_HF_HOME}"
else wrn "HF_HOME missing: ${BENCHFORGE_HF_HOME} (run 'python -m benchforge.cli stage' on a login node first)"; fi

# --------------------------- scratch ---------------------------------------
echo "-- scratch --"
if [[ -d "${BENCHFORGE_SCRATCH}" ]]; then
  if [[ -w "${BENCHFORGE_SCRATCH}" ]]; then ok "scratch writable: ${BENCHFORGE_SCRATCH}"
  else err "scratch NOT writable: ${BENCHFORGE_SCRATCH}"; fi
  df -h "${BENCHFORGE_SCRATCH}" 2>/dev/null | sed 's/^/  /' || true
else
  err "scratch dir missing: ${BENCHFORGE_SCRATCH} (source scripts/activate_env.sh or set BENCHFORGE_SCRATCH)"
fi

# --------------------------- SIFs ------------------------------------------
echo "-- SIFs --"
if [[ -d "${BENCHFORGE_SIF_DIR}" ]]; then
  if [[ -f "${VLLM_SIF}" ]]; then ok "vLLM gen SIF present: ${VLLM_SIF}"
  else wrn "vLLM gen SIF missing: ${VLLM_SIF} (run scripts/pull_image.sh on a login node)"; fi
  # Per-family CPU scoring SIFs (one per benchmark family). Names are *-score.sif by convention.
  SCORE_SIFS="$(ls "${BENCHFORGE_SIF_DIR}"/*score*.sif 2>/dev/null | wc -l | tr -d ' ')"
  if [[ "${SCORE_SIFS}" -gt 0 ]]; then ok "found ${SCORE_SIFS} per-family scoring SIF(s) under ${BENCHFORGE_SIF_DIR}"
  else wrn "no *score*.sif under ${BENCHFORGE_SIF_DIR} (run scripts/pull_image.sh to build the per-family scoring SIFs; needed for the score stage)"; fi
else
  wrn "SIF dir missing: ${BENCHFORGE_SIF_DIR} (run scripts/pull_image.sh)"
fi

# --------------------------- sandbox mode ----------------------------------
echo "-- sandbox mode --"
case "${BENCHFORGE_SANDBOX_MODE:-}" in
  apptainer-setuid|apptainer-userns) ok "BENCHFORGE_SANDBOX_MODE=${BENCHFORGE_SANDBOX_MODE} (apptainer outer isolation)";;
  rlimit-only) wrn "BENCHFORGE_SANDBOX_MODE=rlimit-only — NO apptainer boundary; HOSTILE code runs with only the inner rlimit+wall-clock layer";;
  "") wrn "BENCHFORGE_SANDBOX_MODE unset — run scripts/sandbox_probe.sh on a COMPUTE node";;
  *) wrn "BENCHFORGE_SANDBOX_MODE='${BENCHFORGE_SANDBOX_MODE}' is not a recognized mode";;
esac

# --------------------------- inner rlimit layer ----------------------------
if [[ $QUICK -eq 0 ]] && command -v python >/dev/null 2>&1; then
  echo "-- inner sandbox (RLIMIT_AS) --"
  if python - <<'PY'
import resource, sys
soft = 256 * 1024 * 1024
try:
    resource.setrlimit(resource.RLIMIT_AS, (soft, soft))
    _ = bytearray(512 * 1024 * 1024)
except MemoryError:
    sys.exit(0)   # enforced
except (ValueError, OSError):
    sys.exit(3)   # refused to set
sys.exit(4)       # over-cap alloc succeeded -> NOT enforced
PY
  then ok "resource.setrlimit(RLIMIT_AS) enforced (inner sandbox layer works)"
  else wrn "RLIMIT_AS enforcement UNCONFIRMED (exit $?) — verify sandbox.rlimit_* before trusting the inner layer"; fi
fi

# --------------------------- tiny vLLM sm_120 gen probe --------------------
# Confirms the sm_120 image's kernels load AND a /v1 completion returns text, using
# benchforge.serve (start_vllm_server -> wait_healthy -> openai_client -> stop_server)
# with the EXACT engine flags the run uses. benchforge.serve is a lazy GPU stub that
# raises NotImplementedError off-cluster, so a failure/NotImplemented here is ADVISORY
# (the binding gate is scripts/smoke.sh on a real GPU node). Skipped in --quick and
# when no SIF / no GPU is present.
if [[ $QUICK -eq 0 ]]; then
  echo "-- vLLM sm_120 gen probe --"
  if [[ ! -f "${VLLM_SIF}" ]]; then
    note "skip: vLLM SIF not present (${VLLM_SIF}); run scripts/pull_image.sh"
  elif ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    note "skip: no GPU visible (this probe needs a real RTX Pro 6000 allocation)"
  elif ! command -v python >/dev/null 2>&1; then
    note "skip: python not on PATH (source scripts/activate_env.sh)"
  else
    note "booting ONE vLLM /v1 endpoint from the SIF for a single greedy completion…"
    if python - "${CONFIG:-configs/default.yaml}" "${VLLM_SIF}" <<'PY'
import sys
cfg_path, sif = sys.argv[1], sys.argv[2]
try:
    from benchforge.config import load_config, apply_env_overrides, cfg_get
    from benchforge.serve import start_vllm_server, wait_healthy, openai_client, stop_server
except Exception as e:
    print(f"  [..]   benchforge not importable ({e}); skipping probe"); sys.exit(0)
cfg = apply_env_overrides(load_config(cfg_path))
models = cfg_get(cfg, "models", []) or ["Qwen/Qwen2.5-Coder-7B-Instruct"]
model_id = models[0] if isinstance(models, list) else models
port = int(cfg_get(cfg, "engine.port", 8000))
handle = None
try:
    handle = start_vllm_server(cfg, model_id=model_id, sif=sif, port=port)
    if not wait_healthy(port, timeout=int(cfg_get(cfg, "engine.health_timeout_s", 600))):
        print("  [WARN] vLLM did not become healthy in time"); sys.exit(2)
    client = openai_client(port)
    r = client.completions.create(model=model_id, prompt="def add(a, b):\n    return", max_tokens=8, temperature=0.0)
    txt = (r.choices[0].text or "").strip()
    print(f"  [OK]   sm_120 kernels load; /v1 returned: {txt!r}")
    sys.exit(0 if txt else 3)
except NotImplementedError as e:
    print(f"  [..]   benchforge.serve is a lazy stub here (off-cluster): {str(e)[:120]}"); sys.exit(0)
except Exception as e:
    print(f"  [WARN] gen probe failed: {type(e).__name__}: {str(e)[:160]}"); sys.exit(4)
finally:
    try: stop_server(handle)
    except Exception: pass
PY
    then ok "vLLM sm_120 gen probe passed (or correctly skipped as a stub off-cluster)"
    else wrn "vLLM sm_120 gen probe did not pass (exit $?); if the PRIMARY nvcr.io image lacks sm_120 kernels, retry with engine.fallback_image. The binding gate is scripts/smoke.sh."; fi
  fi
fi

# --------------------------- summary ---------------------------------------
echo "== summary: ${fail} failure(s), ${warn} warning(s) =="
[[ ${fail} -eq 0 ]] || { echo "check_env: HARD FAILURES present"; exit 1; }
exit 0
