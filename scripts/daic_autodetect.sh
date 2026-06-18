#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: DAIC GPU auto-detect  ->  ~/.benchforge.env
# ---------------------------------------------------------------------------
# Run on a DAIC LOGIN node. Greps live sinfo/scontrol/sacctmgr for the RTX Pro
# 6000 (Blackwell, sm_120) gres + constraint feature + a GPU partition + a
# DISTINCT CPU partition + your account + a low-prio (long) GPU qos + a short CPU
# qos, and writes them to ~/.benchforge.env so scripts/submit.sh injects them as
# sbatch overrides on the #SBATCH PLACEHOLDER lines. Best-effort: it PREFERS a
# Pro 6000 / Blackwell card but prints every candidate so you can sanity-check
# (or override) in the morning if it guessed. Leaves a field BLANK + warns when
# it is not confident, rather than inventing a gres/partition.
#
#   bash scripts/daic_autodetect.sh              # detect + write ~/.benchforge.env
#   bash scripts/daic_autodetect.sh --print-only # just show what it would write
#
# Override anything by editing ~/.benchforge.env afterwards. Re-running re-detects
# and backs up the previous file to ~/.benchforge.env.bak.
# ---------------------------------------------------------------------------
set -euo pipefail
# DETECTION script: best-effort. It must keep probing and emit a complete env
# block even when a single query fails (so it can leave a field BLANK + warn rather
# than abort). We relax errexit right after declaring it; -u and pipefail stay on.
set +e

PRINT_ONLY=0
[[ "${1:-}" == "--print-only" ]] && PRINT_ONLY=1
ENVFILE="${HOME}/.benchforge.env"

note() { printf '\033[1;36m[autodetect]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[autodetect] WARN:\033[0m %s\n' "$*"; }

if ! command -v sinfo >/dev/null 2>&1; then
  warn "sinfo not found — are you on a DAIC login node? Nothing detected."
  warn "Set values by hand in ${ENVFILE} (see RUN_ON_DAIC.md / scripts/daic_probe.sh)."
  exit 1
fi

# --- 1. all GPU gres TYPES on the cluster (gpu:<type>) -----------------------
mapfile -t GPU_TYPES < <(sinfo --all -h -o '%G' 2>/dev/null \
  | tr ',' '\n' | grep -oiE 'gpu:[a-z0-9_.]+' | sed -E 's/^gpu://I' | sort -u)
note "GPU types seen on cluster: ${GPU_TYPES[*]:-<none>}"

# Prefer a Pro 6000 / Blackwell card; else leave gres unset (fall back to in-file).
GPU_TYPE=""
for pat in 'pro.?6000' 'rtx_?pro' 'blackwell' 'b200' 'gb200' '6000'; do
  for t in "${GPU_TYPES[@]:-}"; do
    if [[ "$t" =~ $pat ]]; then GPU_TYPE="$t"; break 2; fi
  done
done
GRES=""
if [[ -n "$GPU_TYPE" ]]; then
  GRES="gpu:${GPU_TYPE}:1"   # one GPU per gen task (backfill citizenship)
  note "selected GPU gres: ${GRES} (matched Pro6000/Blackwell)"
else
  warn "no Pro6000/Blackwell gres token found among [${GPU_TYPES[*]:-}]; leaving BENCHFORGE_GRES empty (will use the sbatch in-file PLACEHOLDER --gres). If a card above IS the Pro 6000, set BENCHFORGE_GRES=gpu:<type>:1 in ${ENVFILE}."
fi

# --- 2. GPU partition (nodes that actually carry the chosen card) ------------
mapfile -t GPU_PARTS < <(sinfo --all -h -o '%P %G' 2>/dev/null \
  | awk 'tolower($2) ~ /gpu:/{gsub(/\*/,"",$1); print $1}' | sort -u)
note "GPU partitions: ${GPU_PARTS[*]:-<none>}"
GPU_PARTITION=""
if [[ -n "$GPU_TYPE" ]]; then
  GPU_PARTITION="$(sinfo --all -h -o '%P %G' 2>/dev/null \
    | awk -v t="gpu:${GPU_TYPE}" 'tolower($2) ~ tolower(t){gsub(/\*/,"",$1); print $1; exit}')"
fi
[[ -z "$GPU_PARTITION" && ${#GPU_PARTS[@]} -eq 1 ]] && GPU_PARTITION="${GPU_PARTS[0]}"
if [[ -n "$GPU_PARTITION" ]]; then note "selected GPU partition: ${GPU_PARTITION}"
else warn "could not pick a single GPU partition (candidates: ${GPU_PARTS[*]:-none}); leaving BENCHFORGE_GPU_PARTITION empty (sbatch in-file PLACEHOLDER stays). Set it in ${ENVFILE} if gen jobs pend forever."; fi

# --- 3. CPU partition (distinct: hosts NO gpu gres) — for the score array -----
mapfile -t CPU_PARTS < <(sinfo --all -h -o '%P %G' 2>/dev/null \
  | awk 'tolower($2) !~ /gpu:/{gsub(/\*/,"",$1); print $1}' | sort -u)
CPU_PARTITION=""
# Prefer a partition that is NOT the chosen GPU partition; a 'general'/'cpu' name wins.
for p in "${CPU_PARTS[@]:-}"; do
  [[ "$p" == "$GPU_PARTITION" ]] && continue
  if [[ "$p" =~ (general|cpu|compute) ]]; then CPU_PARTITION="$p"; break; fi
done
if [[ -z "$CPU_PARTITION" ]]; then
  for p in "${CPU_PARTS[@]:-}"; do [[ "$p" != "$GPU_PARTITION" ]] && { CPU_PARTITION="$p"; break; }; done
fi
if [[ -n "$CPU_PARTITION" ]]; then note "selected CPU score partition: ${CPU_PARTITION}"
else warn "no distinct CPU-only partition found (candidates: ${CPU_PARTS[*]:-none}); leaving BENCHFORGE_CPU_PARTITION empty. The score array can also run on the GPU partition with no gres, but a separate cpu partition is cleaner — set it in ${ENVFILE}."; fi

# --- 4. constraint feature matching the card (sm_120 / blackwell / gpumem) ----
CONSTRAINT=""
FEATS=""
if command -v scontrol >/dev/null 2>&1; then
  FEATS="$(scontrol show node 2>/dev/null | grep -ioE '(Active|Available)Features=[^ ]*' | sed -E 's/.*=//' | tr ',' '\n' | sort -u)"
  for pat in 'sm_?120' 'blackwell' 'gpumem9[0-9]' 'gpumem96' '96g'; do
    m="$(echo "$FEATS" | grep -iE "$pat" | head -1 || true)"
    [[ -n "$m" ]] && { CONSTRAINT="$m"; break; }
  done
fi
[[ -n "$CONSTRAINT" ]] && note "selected constraint: ${CONSTRAINT}" \
  || warn "no sm_120/blackwell/gpumem feature found; leaving BENCHFORGE_CONSTRAINT empty (drop --constraint if gen jobs never start). Features seen: $(echo "${FEATS:-}" | tr '\n' ' ')"

# --- 5. account (if associations require -A) ---------------------------------
ACCOUNT=""
if command -v sacctmgr >/dev/null 2>&1; then
  ACCOUNT="$(sacctmgr -nP show assoc user="${USER}" format=Account 2>/dev/null | sed '/^$/d' | sort -u | head -1)"
  [[ -n "$ACCOUNT" ]] && note "account: ${ACCOUNT}" || note "no explicit account association (likely not required)"
fi

# --- 6. QOS: a long-ish GPU qos for backfill soak + a short cpu qos -----------
GPU_QOS=""
CPU_QOS=""
if command -v sacctmgr >/dev/null 2>&1; then
  mapfile -t QOSES < <(sacctmgr -nP show qos format=Name 2>/dev/null | sed '/^$/d' | sort -u)
  note "QOS names: ${QOSES[*]:-<none>}"
  # GPU: prefer a literal 'long' (the locked default), else anything long-lived.
  for want in 'long' 'gpu-?long' 'normal' 'default'; do
    for q in "${QOSES[@]:-}"; do [[ "$q" =~ ^${want}$ || "$q" =~ $want ]] && { GPU_QOS="$q"; break 2; }; done
  done
  # CPU: prefer a literal 'short'.
  for want in 'short' 'cpu-?short' 'normal' 'default'; do
    for q in "${QOSES[@]:-}"; do [[ "$q" =~ ^${want}$ || "$q" =~ $want ]] && { CPU_QOS="$q"; break 2; }; done
  done
fi
[[ -n "$GPU_QOS" ]] && note "GPU qos: ${GPU_QOS}" || { GPU_QOS="long"; warn "no GPU qos detected; defaulting BENCHFORGE_GPU_QOS=long (the locked default). Confirm it exists in the QOS table or edit ${ENVFILE}."; }
[[ -n "$CPU_QOS" ]] && note "CPU qos: ${CPU_QOS}" || { CPU_QOS="short"; warn "no CPU qos detected; defaulting BENCHFORGE_CPU_QOS=short (the locked default). Confirm it exists or edit ${ENVFILE}."; }

# --- 7. scratch root (derived off the repo location, never $HOME) -------------
_BENCHFORGE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "${_BENCHFORGE_REPO}/scripts/_paths.sh"
SCRATCH="${BENCHFORGE_SCRATCH}"
note "scratch root: ${SCRATCH}  (on the shared disk, off the \$HOME quota; override in ${ENVFILE})"

# --- 8. emit ------------------------------------------------------------------
# NOTE: nice / gpu_time / sandbox_mode are NOT detected here. --nice + --time are
# the locked backfill yield levers (defaults compute.nice=1000000,
# compute.gpu_time=04:00:00), and BENCHFORGE_SANDBOX_MODE is written separately by
# scripts/sandbox_probe.sh on a COMPUTE node. We seed nice/time with the locked
# defaults so submit.sh has a value, but leave SANDBOX_MODE for the probe.
BLOCK="$(cat <<EOF
# ~/.benchforge.env  — written by scripts/daic_autodetect.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ)
# Edit freely; scripts/submit.sh sources this to override the sbatch #SBATCH PLACEHOLDER headers,
# and benchforge.config.apply_env_overrides folds the compute.* equivalents into the config.
export BENCHFORGE_SCRATCH="${SCRATCH}"
export BENCHFORGE_GPU_PARTITION="${GPU_PARTITION}"
export BENCHFORGE_CPU_PARTITION="${CPU_PARTITION}"
export BENCHFORGE_GRES="${GRES}"                 # full --gres string, e.g. gpu:rtx_pro_6000:1 (gen array)
export BENCHFORGE_CONSTRAINT="${CONSTRAINT}"     # --constraint feature, e.g. sm_120 (gen array)
export BENCHFORGE_ACCOUNT="${ACCOUNT}"
export BENCHFORGE_GPU_QOS="${GPU_QOS}"           # low-prio, long-lived backfill qos
export BENCHFORGE_CPU_QOS="${CPU_QOS}"           # short qos for the CPU score array
export BENCHFORGE_NICE="1000000"                 # high nice = backfill citizen (locked default)
export BENCHFORGE_GPU_TIME="04:00:00"            # short --time = better backfill ordering (locked default)
# Set by scripts/sandbox_probe.sh on a COMPUTE node (apptainer-setuid|apptainer-userns|rlimit-only):
export BENCHFORGE_SANDBOX_MODE="${BENCHFORGE_SANDBOX_MODE:-}"
EOF
)"

echo "-------------------------------------------------------------------"
echo "$BLOCK"
echo "-------------------------------------------------------------------"

if [[ "$PRINT_ONLY" -eq 1 ]]; then
  note "--print-only: not writing. Re-run without it to save to ${ENVFILE}."
  exit 0
fi
[[ -f "$ENVFILE" ]] && { cp -f "$ENVFILE" "${ENVFILE}.bak"; note "backed up existing -> ${ENVFILE}.bak"; }
printf '%s\n' "$BLOCK" > "$ENVFILE"
note "wrote ${ENVFILE}. Sanity-check it, then run scripts/sandbox_probe.sh on a COMPUTE node, then: bash scripts/bootstrap_daic.sh"
