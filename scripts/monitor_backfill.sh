#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: backfill yield monitor  (READ-ONLY)
# ---------------------------------------------------------------------------
# DAIC has live PREEMPTION DISABLED, so benchForge cannot force a yield — it is a
# pure backfill citizen and the ONLY levers are a SHORT --time and a HIGH --nice.
# This monitor measures how many GPU-SECONDS the gen array actually backfilled in a
# rolling window and compares it to a floor. If the yield is below the floor (i.e.
# we are starving), it ALERTS and RECOMMENDS a qos/nice fallback you can apply by
# editing ~/.benchforge.env (it never writes anything itself).
#
#   bash scripts/monitor_backfill.sh [--config configs/default.yaml]
#                                    [--window 3600] [--floor 7200]
#                                    [--watch] [--interval 600]
#
#   --window  : look-back window in seconds (default 3600 = last hour)
#   --floor   : minimum acceptable backfilled GPU-seconds in that window
#               (default = idle-GPU-count * window * 0.25, i.e. we expect to soak
#                at least a quarter of idle capacity; printed as it is computed)
#   --watch   : loop forever, emitting a heartbeat every --interval seconds
#
# READ-ONLY: only sacct/sinfo/squeue queries. Emits a heartbeat line each pass so a
# wrapping `tail -f` / tmux pane shows liveness.
# ---------------------------------------------------------------------------
set -euo pipefail
# READ-ONLY MONITOR: it polls sacct/sinfo/squeue and must keep emitting heartbeats
# even when a query fails or returns nothing (off-cluster, transient sacct errors).
# So we relax errexit right after declaring it; -u and pipefail stay on.
set +e

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[[ -f "${HOME}/.benchforge.env" ]] && source "${HOME}/.benchforge.env"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/_paths.sh" 2>/dev/null || true

CONFIG="configs/default.yaml"
WINDOW=3600
FLOOR=""
WATCH=0
INTERVAL=600
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)   CONFIG="$2"; shift 2 ;;
    --window)   WINDOW="$2"; shift 2 ;;
    --floor)    FLOOR="$2"; shift 2 ;;
    --watch)    WATCH=1; shift ;;
    --interval) INTERVAL="$2"; shift 2 ;;
    -h|--help)  sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "monitor_backfill.sh: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

RUN_NAME="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" run.name benchforge_v1 2>/dev/null || echo benchforge_v1)"
HEADROOM="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" compute.headroom_gpus 2 2>/dev/null || echo 2)"
NICE_CUR="${BENCHFORGE_NICE:-1000000}"
QOS_CUR="${BENCHFORGE_GPU_QOS:-long}"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

idle_gpu_count() {
  command -v sinfo >/dev/null 2>&1 || { echo 0; return; }
  sinfo --all -h -o '%t %G' 2>/dev/null \
    | awk 'tolower($1) ~ /idle/ && tolower($2) ~ /gpu:/ {
             n=split($2,a,",");
             for(i=1;i<=n;i++){ if(a[i] ~ /^gpu:/){ m=split(a[i],b,":"); cnt=(m>=3?b[3]:1); sum+=cnt } }
           } END{ print sum+0 }'
}

# Backfilled GPU-seconds for OUR jobs in the look-back window: sum ElapsedRaw*allocated-GPUs
# over jobs that started within the window (CompletedAt or running).
backfilled_gpu_seconds() {
  command -v sacct >/dev/null 2>&1 || { echo ""; return; }
  local since; since="now-$(( WINDOW / 60 ))minutes"
  sacct -X -n --units=M -S "${since}" -o ElapsedRaw,AllocTRES,State 2>/dev/null \
    | awk -v w="${WINDOW}" '
        {
          el=$1; tres=$2; g=0;
          if (match(tres, /gres\/gpu=([0-9]+)/, m)) g=m[1];
          if (el !~ /^[0-9]+$/) el=0;
          if (el>w) el=w;                 # clamp to the window
          if (g>0) sum += el*g;
        }
        END { print sum+0 }'
}

one_pass() {
  local idle floor used
  idle="$(idle_gpu_count)"
  if [[ -z "${FLOOR}" ]]; then
    # default floor = soak >=25% of idle capacity across the window
    floor="$(awk -v i="${idle}" -v w="${WINDOW}" 'BEGIN{printf "%d", i*w*0.25}')"
  else
    floor="${FLOOR}"
  fi
  used="$(backfilled_gpu_seconds)"
  if [[ -z "${used}" ]]; then
    echo "[$(ts)] HEARTBEAT run=${RUN_NAME} sacct unavailable (off-cluster?) — cannot measure backfill yield."
    return 0
  fi
  echo "[$(ts)] HEARTBEAT run=${RUN_NAME} window=${WINDOW}s idle_gpus=${idle} headroom=${HEADROOM} backfilled_gpu_s=${used} floor=${floor} qos=${QOS_CUR} nice=${NICE_CUR}"
  if awk -v u="${used}" -v f="${floor}" 'BEGIN{exit !(u+0 < f+0)}'; then
    cat <<EOF
[$(ts)] ALERT: backfill yield ${used} GPU-s < floor ${floor} GPU-s over the last ${WINDOW}s.
        benchForge is STARVING on this backfill. DAIC has live preemption disabled, so consider:
          1) LOWER --time further (shorter jobs backfill into more gaps):
               edit ~/.benchforge.env -> BENCHFORGE_GPU_TIME (currently ${BENCHFORGE_GPU_TIME:-04:00:00}); try 02:00:00 or 01:30:00
          2) RAISE priority slightly by LOWERING --nice (you are at ${NICE_CUR}):
               edit ~/.benchforge.env -> BENCHFORGE_NICE; e.g. 500000 (still a courteous citizen)
          3) Try a higher-priority QOS if your association allows it:
               edit ~/.benchforge.env -> BENCHFORGE_GPU_QOS (currently ${QOS_CUR})
        Then re-submit pending shards:  bash scripts/resubmit_pending.sh generate ${CONFIG}
        (These are RECOMMENDATIONS — this monitor never edits ~/.benchforge.env.)
EOF
  else
    echo "[$(ts)] OK: backfill yield above floor."
  fi
  # Queue snapshot for context.
  if command -v squeue >/dev/null 2>&1; then
    echo "  -- my queued/running (squeue --me) --"
    squeue --me -o '%.10i %.9P %.8j %.2t %.10M %.6D %R' 2>/dev/null | sed 's/^/  /' | head -20 || true
  fi
}

if [[ "${WATCH}" -eq 1 ]]; then
  echo "[$(ts)] monitor_backfill: watch mode, interval=${INTERVAL}s (Ctrl-C to stop)"
  while true; do
    one_pass
    # foreground sleep is fine here: this is an interactive/tmux monitor, not an sbatch body.
    sleep "${INTERVAL}" || break
  done
else
  one_pass
fi
