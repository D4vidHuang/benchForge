#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: resubmit only NOT-done array tasks  (generate | score)
# ---------------------------------------------------------------------------
#   bash scripts/resubmit_pending.sh generate configs/default.yaml [%CONC]
#   bash scripts/resubmit_pending.sh score    configs/default.yaml [%16]
#
# The shard manifest ($BENCHFORGE_SCRATCH/<run.name>/shards/manifest.jsonl) is the
# single source of truth. Each shard transitions pending->running->done; the done
# marker is stamped at $RUN/manifests/<stage>-<rawid>.done only after the per-shard
# row count reconciles vs manifest n (generate) / per-sample results are written
# (score). This controller reads the manifest, computes the shard_ids whose
# <stage>-<id>.done is MISSING, and submits a job array restricted to EXACTLY those
# ids (Slurm accepts a comma list in --array), so the pipeline is re-runnable until
# all shards are done. A stray re-run of a done shard is a no-op (idempotent), but
# skipping them saves scheduler slots.
#
# Backfill citizenship: if no explicit %CONC is given, the array concurrency is
# RE-SIZED from the LIVE idle GPU (generate) / idle CPU-node (score) count minus
# compute.headroom_gpus, so benchForge only ever soaks what is genuinely idle.
#
# Budget guards (LOCKED): a shard that has been requeued more than
# run.max_requeue_per_shard times is marked FAILED (chronic) and excluded; if the
# cumulative GPU-hours exceed run.gpu_hour_budget the controller refuses to submit.
# ---------------------------------------------------------------------------
set -euo pipefail

STAGE="${1:?usage: resubmit_pending.sh <generate|score> <config> [%CONCURRENCY]}"
CONFIG="${2:?config required}"
CONC_ARG="${3:-}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/activate_env.sh"

case "${STAGE}" in
  generate) SBATCH="slurm/generate.sbatch"; DONE_PREFIX="generate"; FLAVOR="--gpu" ;;
  score)    SBATCH="slurm/score.sbatch";    DONE_PREFIX="score";    FLAVOR="--cpu" ;;
  *) echo "resubmit_pending.sh: stage must be generate|score" >&2; exit 2 ;;
esac

RUN_NAME="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" run.name benchforge_v1)"
MAX_REQUEUE="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" run.max_requeue_per_shard 5)"
GPU_BUDGET="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" run.gpu_hour_budget 2000)"
HEADROOM="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" compute.headroom_gpus 2)"

RUN_DIR="${BENCHFORGE_SCRATCH}/${RUN_NAME}"
MANIFEST="${RUN_DIR}/shards/manifest.jsonl"
STATUS_DIR="${RUN_DIR}/manifests"
mkdir -p "${STATUS_DIR}"

[[ -f "${MANIFEST}" ]] || { echo "resubmit_pending.sh: manifest not found: ${MANIFEST} (run 'python -m benchforge.cli plan' first)" >&2; exit 3; }

# --- 0. GPU-hour budget guard ------------------------------------------------
# Best-effort cumulative GPU-hours for this run's gen jobs (sacct ElapsedRaw*allocated GPUs).
# If sacct is unavailable (off-cluster), skip the guard with a warning.
if command -v sacct >/dev/null 2>&1; then
  USED_GPU_H="$(sacct -X -n --units=M -o ElapsedRaw,AllocTRES -S now-90days 2>/dev/null \
    | awk -v jn="${RUN_NAME}" '
        {
          el=$1; tres=$2; g=0;
          if (match(tres, /gres\/gpu=([0-9]+)/, m)) g=m[1];
          if (g>0 && el ~ /^[0-9]+$/) sum += (el*g);
        }
        END { printf "%.2f", sum/3600.0 }' 2>/dev/null || echo 0)"
  echo "resubmit_pending.sh: cumulative GPU-hours so far ~= ${USED_GPU_H} (budget ${GPU_BUDGET})"
  if awk -v u="${USED_GPU_H:-0}" -v b="${GPU_BUDGET}" 'BEGIN{exit !(u+0 >= b+0)}'; then
    echo "resubmit_pending.sh: STOP — GPU-hour budget (${GPU_BUDGET}) reached; not submitting. Bump run.gpu_hour_budget to continue." >&2
    exit 4
  fi
else
  echo "resubmit_pending.sh: sacct unavailable — skipping GPU-hour budget guard (off-cluster?)."
fi

# --- 1. all shard_ids from the manifest (filtered to this stage's shard_class) -
# generate consumes shard_class=="gen"; score consumes shard_class=="score".
WANT_CLASS="$([[ "${STAGE}" == "generate" ]] && echo gen || echo score)"
ALL_IDS="$(python - "$MANIFEST" "$WANT_CLASS" <<'PY'
import json, sys
path, want = sys.argv[1], sys.argv[2]
ids = []
with open(path) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        # shard_class filters which array a row belongs to; tolerate older manifests
        # without the field by accepting everything.
        if rec.get("shard_class", want) == want:
            ids.append(int(rec["shard_id"]))
print(",".join(str(i) for i in sorted(set(ids))))
PY
)"
[[ -n "${ALL_IDS}" ]] || { echo "resubmit_pending.sh: no ${WANT_CLASS} shards in manifest — nothing to do."; exit 0; }

# --- 2. filter to ids missing a <stage>-<id>.done marker; drop chronic failures
PENDING=()
CHRONIC=()
IFS=',' read -r -a IDS <<< "${ALL_IDS}"
for id in "${IDS[@]}"; do
  [[ -f "${STATUS_DIR}/${DONE_PREFIX}-${id}.done" ]] && continue   # already done
  if [[ -f "${STATUS_DIR}/${DONE_PREFIX}-${id}.failed" ]]; then CHRONIC+=("${id}"); continue; fi
  # Requeue accounting: a per-shard counter file the sbatch USR1 trap bumps on each
  # requeue. If it exceeds MAX_REQUEUE, mark the shard failed (chronic) and surface it.
  CNT_FILE="${STATUS_DIR}/${DONE_PREFIX}-${id}.requeues"
  CNT="$( [[ -f "${CNT_FILE}" ]] && cat "${CNT_FILE}" 2>/dev/null || echo 0 )"
  CNT="${CNT:-0}"
  if [[ "${CNT}" =~ ^[0-9]+$ ]] && (( CNT > MAX_REQUEUE )); then
    echo "resubmit_pending.sh: shard ${id} exceeded max_requeue_per_shard (${CNT} > ${MAX_REQUEUE}) -> marking FAILED (chronic)"
    : > "${STATUS_DIR}/${DONE_PREFIX}-${id}.failed"
    CHRONIC+=("${id}")
    continue
  fi
  PENDING+=("${id}")
done

if [[ ${#CHRONIC[@]} -gt 0 ]]; then
  echo "resubmit_pending.sh: ${#CHRONIC[@]} CHRONIC ${STAGE} shard(s) excluded (see ${STATUS_DIR}/${DONE_PREFIX}-*.failed): ${CHRONIC[*]}"
fi
if [[ ${#PENDING[@]} -eq 0 ]]; then
  echo "resubmit_pending.sh: all $(( ${#IDS[@]} - ${#CHRONIC[@]} )) submittable ${STAGE} shards already done — nothing to submit."
  exit 0
fi

# --- 3. size the array %concurrency from live idle capacity minus headroom ----
resize_conc() {
  # Explicit user %CONC wins.
  if [[ -n "${CONC_ARG}" ]]; then echo "${CONC_ARG#%}"; return; fi
  local idle=0
  if command -v sinfo >/dev/null 2>&1; then
    if [[ "${STAGE}" == "generate" ]]; then
      # Count IDLE GPUs (sum the trailing count of gpu:<type>:N on idle nodes).
      idle="$(sinfo --all -h -o '%t %G' 2>/dev/null \
        | awk 'tolower($1) ~ /idle/ && tolower($2) ~ /gpu:/ {
                 n=split($2,a,",");
                 for(i=1;i<=n;i++){ if(a[i] ~ /^gpu:/){ m=split(a[i],b,":"); cnt=(m>=3?b[3]:1); sum+=cnt } }
               } END{ print sum+0 }')"
    else
      # Count IDLE non-GPU nodes for the score array.
      idle="$(sinfo --all -h -o '%t %G %D' 2>/dev/null \
        | awk 'tolower($1) ~ /idle/ && tolower($2) !~ /gpu:/ { sum += $3 } END{ print sum+0 }')"
    fi
  fi
  local conc=$(( idle - HEADROOM ))
  (( conc < 1 )) && conc=1
  echo "${conc}"
}
CONC="$(resize_conc)"
echo "resubmit_pending.sh: live-idle-sized concurrency = %${CONC} (headroom_gpus=${HEADROOM}; override by passing %N)"

# --- 4. submit the restricted array via submit.sh (flavor-correct) -----------
ARRAY_SPEC="$(IFS=,; echo "${PENDING[*]}")%${CONC}"
echo "resubmit_pending.sh: submitting ${#PENDING[@]}/${#IDS[@]} pending ${STAGE} shards"
echo "  submit.sh ${FLAVOR} --array=${ARRAY_SPEC} ${SBATCH} ${CONFIG}"
bash "${REPO_ROOT}/scripts/submit.sh" "${FLAVOR}" --array="${ARRAY_SPEC}" "${SBATCH}" "${CONFIG}"
