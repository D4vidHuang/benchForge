#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: SMOKE gate  (tiny end-to-end GPU-generate / CPU-score decouple)
# ---------------------------------------------------------------------------
#   bash scripts/smoke.sh                 # submit slurm/smoke.sbatch via submit.sh --gpu
#   bash scripts/smoke.sh --local [GPU=0] # run the gate INLINE on this node (interactive GPU)
#   bash scripts/smoke.sh --config configs/smoke.yaml
#
# The smoke gate is the readiness contract before any real run. It exercises the
# WHOLE decouple on ONE GPU with configs/smoke.yaml (one small model, a few
# samples per benchmark):
#   1) plan      -> shards/manifest.jsonl (gen + score rows)
#   2) generate  -> boots ONE vLLM /v1 endpoint from the SIF; proves the sm_120
#                   kernels load and ONE chat template is used (chat_template_sha,
#                   prompt-diff); writes gen/<id>/samples.jsonl (+ a kill/resume
#                   idempotency check on shard 0).
#   3) score     -> runs the per-family scoring SIF under the resolved sandbox mode;
#                   writes score/<id>/results.jsonl.
#   4) aggregate -> recomputes pass@1 (+ bootstrap CI) from raw results.
#   5) verify    -> boundary-integrity checks (done markers, row-count reconcile,
#                   empty/refused vs missing distinct).
#
# PASS/FAIL: this wrapper reports the exit status of the gate. The GPU portion is
# the #1 risk (the nvcr.io/nvidia/vllm:25.09-py3 sm_120 image is DAIC-UNVERIFIED
# until this passes; if it fails, retry with engine.fallback_image).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="configs/smoke.yaml"
LOCAL=0
GPU_ID="0"
PASS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --local)  LOCAL=1; shift; if [[ "${1:-}" =~ ^[0-9]+$ ]]; then GPU_ID="$1"; shift; fi ;;
    --config) CONFIG="$2"; shift 2 ;;
    *) PASS+=("$1"); shift ;;
  esac
done

# --------------------------- submit flavor (default) -----------------------
if [[ "${LOCAL}" -eq 0 ]]; then
  echo "[smoke] submitting slurm/smoke.sbatch (GPU flavor) with config=${CONFIG}"
  echo "[smoke] (the sbatch body runs: stage already done on login -> generate -> score -> aggregate -> verify)"
  bash "${REPO_ROOT}/scripts/submit.sh" --gpu "${PASS[@]+"${PASS[@]}"}" slurm/smoke.sbatch "${CONFIG}"
  cat <<EOF
[smoke] submitted. Watch it:
  queue:    squeue --me
  live log: tail -f benchforge-smoke-*.out
  verdict:  python -m benchforge.cli status --config ${CONFIG}   # PASS iff all smoke shards done + verify clean
EOF
  exit 0
fi

# --------------------------- local inline run ------------------------------
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/activate_env.sh"
echo "############ benchForge smoke (LOCAL, GPU ${GPU_ID}, config ${CONFIG}) ############"

# 1) STAGE (needs internet). Skip with BENCHFORGE_SKIP_STAGE=1 if already staged.
if [[ "${BENCHFORGE_SKIP_STAGE:-0}" != "1" ]]; then
  echo "## [stage] model + datasets + SIFs (online; login node)"
  unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true
  python -m benchforge.cli stage --config "${CONFIG}"
  bash "${REPO_ROOT}/scripts/pull_image.sh" --config "${CONFIG}"
else
  echo "## [stage] SKIPPED (BENCHFORGE_SKIP_STAGE=1)"
fi

# From here on: offline + single GPU (mirrors the compute-node contract).
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
bash "${REPO_ROOT}/scripts/check_env.sh" --quick || echo "## WARN: check_env --quick reported issues"

RC=0
echo "## [plan]";      python -m benchforge.cli plan      --config "${CONFIG}" || RC=$?

# generate shard 0, kill mid-run, resume -> committed cursor must dedupe.
echo "## [generate] shard 0 (+ kill/resume idempotency check)"
( python -m benchforge.cli generate --config "${CONFIG}" --shard-id 0 --resume ) & GPID=$!
sleep "${BENCHFORGE_SMOKE_KILL_AFTER:-20}"
if kill -0 "${GPID}" 2>/dev/null; then
  echo "## resume-test: killing generate pid=${GPID} mid-shard"
  kill -TERM "${GPID}" 2>/dev/null || true; wait "${GPID}" 2>/dev/null || true
fi
echo "## resume-test: re-running shard 0 (should skip committed sample keys)"
python -m benchforge.cli generate --config "${CONFIG}" --shard-id 0 --resume || RC=$?

# remaining gen shards, then score, aggregate, verify.
echo "## [generate] remaining shards"; python -m benchforge.cli generate --config "${CONFIG}" --resume || RC=$?
echo "## [score]";     python -m benchforge.cli score     --config "${CONFIG}" --resume || RC=$?
echo "## [aggregate]"; python -m benchforge.cli aggregate --config "${CONFIG}" || RC=$?
echo "## [verify]";    python -m benchforge.cli verify    --config "${CONFIG}" || RC=$?

echo "############ smoke complete (exit ${RC}) ############"
if [[ "${RC}" -eq 0 ]]; then
  echo "SMOKE: PASS — sm_120 generate + sandboxed score + recomputed aggregate all clean."
  echo "       Proceed to the full run (RUN_ON_DAIC.md)."
else
  echo "SMOKE: FAIL (exit ${RC}). If the GPU/generate step failed, retry with the FALLBACK image:"
  echo "       set engine.image=\$(cfg engine.fallback_image) in a config override and re-run."
  exit "${RC}"
fi
