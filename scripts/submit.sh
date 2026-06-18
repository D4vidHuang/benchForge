#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: sbatch submit wrapper  (--gpu = generate flavor | --cpu = score flavor)
# ---------------------------------------------------------------------------
# Injects the DAIC partition / account / gres / constraint / qos / nice / time as
# sbatch CLI options (which OVERRIDE the in-file #SBATCH PLACEHOLDER lines) from
# values in ~/.benchforge.env, so you NEVER hand-edit the sbatch headers. Populate
# ~/.benchforge.env once with scripts/daic_autodetect.sh (+ scripts/sandbox_probe.sh).
#
#   bash scripts/submit.sh --gpu [sbatch opts...] <script> [args]   # GENERATE array (1 GPU/task)
#   bash scripts/submit.sh --cpu [sbatch opts...] <script> [args]   # SCORE array (distinct cpu partition)
#
# Examples:
#   bash scripts/submit.sh --gpu slurm/smoke.sbatch configs/smoke.yaml
#   bash scripts/submit.sh --gpu --array=0-31%6 slurm/generate.sbatch configs/default.yaml
#   bash scripts/submit.sh --cpu --array=0-31%16 slurm/score.sbatch configs/default.yaml
#
# Env it reads (set by daic_autodetect.sh / sandbox_probe.sh, or by hand):
#   GPU flavor (--gpu):
#     BENCHFORGE_GPU_PARTITION -> --partition=...
#     BENCHFORGE_GRES          -> --gres=...        (full string, e.g. gpu:rtx_pro_6000:1)
#     BENCHFORGE_CONSTRAINT    -> --constraint=...
#     BENCHFORGE_GPU_QOS       -> --qos=...         (low-prio, long-lived backfill qos)
#     BENCHFORGE_GPU_TIME      -> --time=...        (short time = better backfill ordering)
#   CPU flavor (--cpu):
#     BENCHFORGE_CPU_PARTITION -> --partition=...   (DISTINCT from the GPU partition)
#     BENCHFORGE_CPU_QOS       -> --qos=...         (short qos)
#   Both:
#     BENCHFORGE_ACCOUNT       -> --account=...
#     BENCHFORGE_NICE          -> --nice=...        (high nice = backfill citizen)
# Anything left unset falls back to the script's in-file #SBATCH PLACEHOLDER directive.
# ---------------------------------------------------------------------------
set -euo pipefail

[[ -f "${HOME}/.benchforge.env" ]] && source "${HOME}/.benchforge.env"

FLAVOR=""        # gpu | cpu (default cpu/login if neither given)
PASS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) FLAVOR="gpu"; shift ;;
    --cpu) FLAVOR="cpu"; shift ;;
    *)     PASS+=("$1"); shift ;;
  esac
done

if [[ ${#PASS[@]} -eq 0 ]]; then
  echo "submit.sh: no sbatch script given. Usage: submit.sh --gpu|--cpu [sbatch opts] <script> [args]" >&2
  exit 2
fi

OVR=()
# --account applies to every flavor when set.
[[ -n "${BENCHFORGE_ACCOUNT:-}" ]] && OVR+=("--account=${BENCHFORGE_ACCOUNT}")
# --nice applies to every flavor: benchForge is a backfill citizen everywhere.
[[ -n "${BENCHFORGE_NICE:-}" ]] && OVR+=("--nice=${BENCHFORGE_NICE}")

case "${FLAVOR}" in
  gpu)
    [[ -n "${BENCHFORGE_GPU_PARTITION:-}" ]] && OVR+=("--partition=${BENCHFORGE_GPU_PARTITION}")
    [[ -n "${BENCHFORGE_GRES:-}"          ]] && OVR+=("--gres=${BENCHFORGE_GRES}")
    [[ -n "${BENCHFORGE_CONSTRAINT:-}"    ]] && OVR+=("--constraint=${BENCHFORGE_CONSTRAINT}")
    [[ -n "${BENCHFORGE_GPU_QOS:-}"       ]] && OVR+=("--qos=${BENCHFORGE_GPU_QOS}")
    [[ -n "${BENCHFORGE_GPU_TIME:-}"      ]] && OVR+=("--time=${BENCHFORGE_GPU_TIME}")
    ;;
  cpu)
    [[ -n "${BENCHFORGE_CPU_PARTITION:-}" ]] && OVR+=("--partition=${BENCHFORGE_CPU_PARTITION}")
    [[ -n "${BENCHFORGE_CPU_QOS:-}"       ]] && OVR+=("--qos=${BENCHFORGE_CPU_QOS}")
    # No gres/constraint/gpu_time on the CPU score flavor by design.
    ;;
  "")
    echo "[submit] no --gpu/--cpu flavor given — treating as a plain CPU/login job (account+nice only)." >&2
    ;;
  *)
    echo "submit.sh: unknown flavor '${FLAVOR}'" >&2; exit 2 ;;
esac

if [[ ${#OVR[@]} -gt 0 ]]; then
  echo "[submit] flavor=${FLAVOR:-login} overrides: ${OVR[*]}" >&2
else
  echo "[submit] flavor=${FLAVOR:-login} no ~/.benchforge.env overrides set — using in-file #SBATCH PLACEHOLDERs (run scripts/daic_autodetect.sh)" >&2
fi

if ! command -v sbatch >/dev/null 2>&1; then
  echo "[submit] FATAL: sbatch not found (not on a SLURM submit host)." >&2
  echo "[submit] would run: sbatch ${OVR[*]-} ${PASS[*]}" >&2
  exit 3
fi

echo "[submit] sbatch ${OVR[*]-} ${PASS[*]}" >&2
exec sbatch ${OVR[@]+"${OVR[@]}"} "${PASS[@]}"
