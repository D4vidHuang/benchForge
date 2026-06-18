#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: DAIC discovery probe  (READ-ONLY)
# ---------------------------------------------------------------------------
# Run on a DAIC LOGIN node to confirm the UNVERIFIED assumptions baked into the
# sbatch #SBATCH PLACEHOLDER headers (GPU + CPU partition names, the RTX Pro 6000
# gres/constraint, account, the low-prio GPU QOS + short CPU QOS, scratch
# path/quota, container runtime, modules) AND the scheduler's backfill/preemption
# posture (benchForge is a pure backfill citizen — short --time + high --nice are
# the only yield levers because DAIC has live preemption DISABLED).
#
#   bash scripts/daic_probe.sh                 # human-readable report
#   bash scripts/daic_probe.sh > daic.txt      # capture for sharing
#
# CONTEXT (carried over from the sibling preCal probe, June 2026):
#   * DAIC requests GPUs via --gres=gpu:<type>:<count> (e.g. gpu:a40:1).
#   * Large-VRAM nodes carry a memory FEATURE (e.g. gpumem48) used with --constraint.
#   * Partitions are research-group named (ewi-insy, st-dsai, ...) plus a 'general'
#     partition; there is NO documented default partition.
#   * The PUBLIC DAIC docs list ONLY L40/A40/RTX2080Ti(turing)/V100 — NO Blackwell /
#     RTX Pro 6000 (96 GB, sm_120). So the Pro 6000 gres name + sm_120 constraint are
#     UNKNOWN until this probe runs on the live cluster.
#   Docs: https://daic.tudelft.nl/docs/system/compute-nodes/
#         https://daic.tudelft.nl/docs/manual/job-submission/slurm-basics/
#
# This is READ-ONLY: it never writes ~/.benchforge.env (that is daic_autodetect.sh /
# sandbox_probe.sh). It only SURFACES strings so you can copy the exact gres /
# constraint / partition / qos into the config + sbatch.
# ---------------------------------------------------------------------------
set -euo pipefail
# DIAGNOSTIC script: it must run EVERY probe and report ALL findings even when an
# individual command fails (a missing sinfo must not abort the rest). So we relax
# errexit immediately after declaring it; -u and pipefail stay on. (Mirrors the
# sibling preCal daic_probe.sh, which is READ-ONLY by design.)
set +e

hr() { printf '\n========== %s ==========\n' "$*"; }

hr "host / user / date"
echo "host=$(hostname)  user=${USER}  date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

hr "PARTITIONS (sinfo)  — need ONE gpu partition + ONE distinct cpu partition"
if command -v sinfo >/dev/null 2>&1; then
  echo "-- partitions, avail, timelimit, cpus, mem, gres per node --"
  sinfo --all -o '%P %a %l %c %m %G %D %N' | column -t 2>/dev/null || \
    sinfo --all -o '%P %a %l %c %m %G %D %N'
  echo
  echo "-- distinct GRES strings on the cluster (look for the RTX Pro 6000 / 96G entry) --"
  sinfo --all -h -o '%G' | tr ',' '\n' | sort -u
  echo
  echo "-- partitions that host GPUs (gen array target) --"
  sinfo --all -h -o '%P %G' | awk 'tolower($2) ~ /gpu:/{gsub(/\*/,"",$1); print $1}' | sort -u
  echo "-- partitions WITHOUT GPUs (candidate cpu score partition) --"
  sinfo --all -h -o '%P %G' | awk 'tolower($2) !~ /gpu:/{gsub(/\*/,"",$1); print $1}' | sort -u
else
  echo "sinfo not found (are you on a login node?)"
fi

hr "NODE FEATURES / CONSTRAINTS (look for blackwell / sm_120 / gpumem* / 96)"
if command -v scontrol >/dev/null 2>&1; then
  scontrol show node 2>/dev/null \
    | grep -iE 'NodeName|Gres=|ActiveFeatures|AvailableFeatures' \
    | sed 's/^[[:space:]]*//'
  echo
  echo "-- grep for Blackwell / Pro 6000 / sm120 / 96G hints --"
  scontrol show node 2>/dev/null | grep -iEo '[a-z0-9_]*(blackwell|pro6000|pro_6000|6000|sm_?120|96g|gpumem[0-9]+)[a-z0-9_]*' | sort -u \
    || echo "(no obvious Blackwell/Pro6000 token found — confirm gres name manually)"
else
  echo "scontrol not found"
fi

hr "GPU TYPES + IDLE COUNT (the array %CONCURRENCY is sized off live idle Pro 6000s)"
if command -v scontrol >/dev/null 2>&1; then
  echo "-- gpu gres types seen --"
  scontrol show node 2>/dev/null | grep -oiE 'gpu:[a-z0-9_]+(:[0-9]+)?' | sort | uniq -c | sort -rn
fi
if command -v sinfo >/dev/null 2>&1; then
  echo "-- idle GPU nodes (state=idle and carrying a gpu: gres) --"
  sinfo --all -h -o '%P %t %G %D %N' | awk 'tolower($3) ~ /gpu:/ && $2 ~ /idle/' || echo "(none idle right now)"
fi

hr "ACCOUNT / ASSOCIATIONS (do you need -A / --account ?)"
if command -v sacctmgr >/dev/null 2>&1; then
  sacctmgr -nP show assoc user="${USER}" format=Account,Partition,QOS 2>/dev/null \
    || echo "sacctmgr show assoc returned nothing"
else
  echo "sacctmgr not found"
fi

hr "QOS limits (need a LONG-ish GPU qos for backfill + a SHORT cpu qos for scoring)"
if command -v sacctmgr >/dev/null 2>&1; then
  sacctmgr -nP show qos format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU,Priority 2>/dev/null | head -60
else
  echo "sacctmgr not found"
fi

hr "FAIR-SHARE (sshare — how much you can soak before priority drops)"
if command -v sshare >/dev/null 2>&1; then
  sshare -U -u "${USER}" 2>/dev/null | sed 's/^/  /' || echo "  sshare returned nothing"
else
  echo "sshare not found"
fi

hr "SCHEDULER PARAMETERS (backfill + preemption posture)"
# benchForge is a backfill citizen: it relies on bf_* tuning and assumes live
# PreemptMode is OFF (so short --time + --nice are the only yield levers). Confirm.
if command -v scontrol >/dev/null 2>&1; then
  echo "-- preempt / backfill / priority knobs --"
  scontrol show config 2>/dev/null | grep -iE 'preempt|bf_|SchedulerParameters|PriorityType|PriorityWeight|DefMemPer|MaxArraySize' \
    | sed 's/^/  /' || echo "  (scontrol show config returned nothing)"
else
  echo "scontrol not found"
fi

hr "MODULES (look for cuda / apptainer|singularity)"
if command -v module >/dev/null 2>&1; then
  echo "-- module avail (filtered) --"
  ( module avail 2>&1 || true ) | grep -iE 'cuda|cudnn|apptainer|singularity|nccl' | sort -u
  echo
else
  echo "no 'module' command; checking PATH directly"
fi
echo "-- key tools on PATH --"
for t in apptainer singularity nvidia-smi python uv git-lfs curl rsync hf huggingface-cli unshare; do
  if command -v "$t" >/dev/null 2>&1; then printf "  found: %-16s -> %s\n" "$t" "$(command -v "$t")"
  else printf "  MISSING: %s\n" "$t"; fi
done

hr "CONTAINER RUNTIME version (vLLM SIF + per-family scoring SIFs run here)"
if command -v apptainer >/dev/null 2>&1; then apptainer --version
elif command -v singularity >/dev/null 2>&1; then singularity --version
else echo "no apptainer/singularity"; fi

hr "SCRATCH / STORAGE & QUOTA"
echo "HOME=${HOME}"
echo "TMPDIR=${TMPDIR:-<unset>}"
echo "BENCHFORGE_SCRATCH=${BENCHFORGE_SCRATCH:-<unset>}"
echo "-- candidate shared scratch roots --"
for p in "/tudelft.net/staff-umbrella" "/scratch" "/scratch/${USER}" "${TMPDIR:-/tmp}" "${BENCHFORGE_SCRATCH:-}"; do
  [[ -n "$p" && -e "$p" ]] && { echo "  exists: $p"; df -h "$p" 2>/dev/null | sed 's/^/    /'; }
done
echo "-- quota (if available) --"
quota -s 2>/dev/null | sed 's/^/  /' || echo "  'quota' not available"

hr "EGRESS POLICY (can THIS node reach the internet / HF / NGC?)"
echo "-- DNS + HTTPS reachability (expect OK on login, FAIL on compute) --"
if command -v curl >/dev/null 2>&1; then
  for url in https://huggingface.co https://nvcr.io; do
    if curl -fsS --max-time 8 -o /dev/null -w "  ${url} HTTP %{http_code}\n" "${url}"; then :; else
      echo "  ${url}: BLOCKED/unreachable here"
    fi
  done
  echo "  (login/stage node should reach BOTH: huggingface.co for weights/datasets, nvcr.io for the vLLM SIF)"
else
  echo "  curl missing; cannot test egress"
fi

hr "NEXT STEPS"
cat <<'EOF'
  1) Copy the real GPU gres line (e.g. gpu:rtx_pro_6000:1 or gpu:blackwell:1) into:
       configs/default.yaml compute.gres   (replaces PLACEHOLDER_pro6000)
  2) Copy the matching --constraint feature (sm_120 / blackwell / gpumem96) into:
       configs/default.yaml compute.constraint   (replaces PLACEHOLDER_sm120)
  3) Set compute.gpu_partition + compute.cpu_partition (DISTINCT) and, if required,
       compute.account   (replaces PLACEHOLDER_gpu / PLACEHOLDER_cpu / PLACEHOLDER_account).
  4) Confirm a long-ish GPU qos (compute.gpu_qos, default 'long') and a short CPU
       qos (compute.cpu_qos, default 'short') exist in the QOS table above.
  5) Set BENCHFORGE_SCRATCH in ~/.benchforge.env to the confirmed shared scratch root.
  6) Let scripts/daic_autodetect.sh WRITE the resolved BENCHFORGE_* into ~/.benchforge.env,
     then scripts/sandbox_probe.sh on a COMPUTE node to set BENCHFORGE_SANDBOX_MODE,
     then scripts/check_env.sh on a GPU node to confirm sm_120 + offline + scratch.
EOF
