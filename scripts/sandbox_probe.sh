#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: code-execution sandbox capability probe  ->  ~/.benchforge.env
# ---------------------------------------------------------------------------
# Run this ON A COMPUTE NODE (e.g. inside an interactive `srun --pty` on the CPU
# score partition, or via scripts/submit.sh wrapping a tiny job). It decides which
# OUTER isolation layer benchForge can actually use for the HOSTILE generated code
# and writes BENCHFORGE_SANDBOX_MODE to ~/.benchforge.env. The locked design is a
# TWO-LAYER sandbox:
#   OUTER = one CPU-only apptainer SIF per benchmark family, run as
#           `apptainer exec --net --network none` with read-only binds + scratch-only
#           writable tmp. This is the REAL boundary.
#   INNER = harness-native multiprocessing.Process per sample + resource.setrlimit
#           (RLIMIT_AS/DATA/STACK/CPU/NOFILE/NPROC) + HARD parent-side wall-clock kill.
# The python blacklist (benchforge.sandbox.reliability_guard) is a SOFT layer ONLY.
#
# BENCHFORGE_SANDBOX_MODE is one of:
#   apptainer-setuid : apptainer is installed setuid-root -> strongest, no userns needed.
#   apptainer-userns : apptainer present but rootless -> needs unprivileged user namespaces.
#   rlimit-only      : NO usable apptainer namespace isolation -> fall back to INNER layer
#                      only (rlimits + wall-clock kill + soft guard). HONESTLY WEAKER:
#                      no fs/network isolation; the run MUST set --network none unavailable
#                      and rely on the host firewall + offline env. Surface loudly.
#
#   bash scripts/sandbox_probe.sh                 # probe + write ~/.benchforge.env
#   bash scripts/sandbox_probe.sh --print-only    # just report, do not write
# ---------------------------------------------------------------------------
set -euo pipefail
# CAPABILITY-PROBE script: each test (userns, apptainer, seccomp, cgroup, rlimit)
# may legitimately fail on a given node, and a failure is itself a finding that
# steers BENCHFORGE_SANDBOX_MODE. So we relax errexit right after declaring it; -u
# and pipefail stay on.
set +e

PRINT_ONLY=0
[[ "${1:-}" == "--print-only" ]] && PRINT_ONLY=1
ENVFILE="${HOME}/.benchforge.env"

note() { printf '\033[1;36m[sandbox]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[sandbox] WARN:\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m[sandbox] OK:\033[0m %s\n' "$*"; }

echo "== benchForge sandbox_probe on $(hostname) (date $(date -u +%Y-%m-%dT%H:%M:%SZ)) =="
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  warn "no SLURM_JOB_ID — you appear to be on a LOGIN node. The kernel/cgroup posture of"
  warn "compute nodes can differ; re-run this inside an srun on the cpu_partition for a true reading."
fi

# --- 1. unprivileged user namespaces (the rootless-apptainer prerequisite) ----
USERNS_OK=0
echo "-- unprivileged user namespaces --"
if command -v sysctl >/dev/null 2>&1; then
  for key in kernel.unprivileged_userns_clone user.max_user_namespaces; do
    v="$(sysctl -n "$key" 2>/dev/null || echo '<unset>')"
    note "${key} = ${v}"
  done
fi
if command -v unshare >/dev/null 2>&1; then
  if unshare -Ur true 2>/dev/null; then USERNS_OK=1; ok "'unshare -Ur true' succeeded -> unprivileged userns AVAILABLE"
  else warn "'unshare -Ur true' FAILED -> unprivileged userns NOT available (rootless apptainer will not work)"; fi
else
  warn "unshare not found; cannot directly test userns"
fi

# --- 2. apptainer presence, version, and install mode (setuid vs rootless) ----
APPTAINER_BIN=""
APPTAINER_SETUID=0
echo "-- apptainer --"
if command -v apptainer >/dev/null 2>&1; then APPTAINER_BIN=apptainer
elif command -v singularity >/dev/null 2>&1; then APPTAINER_BIN=singularity; fi
if [[ -n "${APPTAINER_BIN}" ]]; then
  note "$("${APPTAINER_BIN}" --version 2>/dev/null || echo "${APPTAINER_BIN} (version unknown)")"
  # `apptainer config` is not always present; probe the binary suid bit + config.
  AB_PATH="$(command -v "${APPTAINER_BIN}")"
  # The real worker is usually starter-suid alongside the launcher.
  for cand in \
      "$(dirname "$(readlink -f "${AB_PATH}")")/../libexec/apptainer/bin/starter-suid" \
      "$(dirname "$(readlink -f "${AB_PATH}")")/../lib/apptainer/bin/starter-suid" \
      "/usr/libexec/apptainer/bin/starter-suid" \
      "/usr/lib/apptainer/bin/starter-suid"; do
    if [[ -u "${cand}" ]]; then APPTAINER_SETUID=1; note "found setuid starter: ${cand}"; break; fi
  done
  if [[ "${APPTAINER_SETUID}" -eq 1 ]]; then ok "apptainer is SETUID-root (strongest outer isolation)"
  else note "no setuid starter found -> apptainer is rootless (needs unprivileged userns)"; fi
  # Smoke an actual exec with --network none against a trivial image IF one is staged.
  PROBE_SIF="${BENCHFORGE_SIF_DIR:-}/$(ls "${BENCHFORGE_SIF_DIR:-/nonexistent}" 2>/dev/null | grep -iE '\.sif$' | head -1)"
  if [[ -n "${BENCHFORGE_SIF_DIR:-}" && -f "${PROBE_SIF}" ]]; then
    if "${APPTAINER_BIN}" exec --net --network none "${PROBE_SIF}" true 2>/dev/null; then
      ok "'apptainer exec --net --network none <sif> true' succeeded -> outer isolation usable"
    else
      warn "'apptainer exec --net --network none' FAILED on ${PROBE_SIF} (the --net/none combo may need setuid or fakeroot)"
    fi
  else
    note "no staged SIF under BENCHFORGE_SIF_DIR=${BENCHFORGE_SIF_DIR:-<unset>} to exec-test (run scripts/pull_image.sh first for a full test)"
  fi
else
  warn "no apptainer/singularity on PATH (load a container module; see scripts/daic_probe.sh)"
fi

# --- 3. seccomp availability (apptainer applies a seccomp profile by default) -
echo "-- seccomp --"
if [[ -r /proc/sys/kernel/seccomp/actions_avail ]]; then
  ok "seccomp available: $(cat /proc/sys/kernel/seccomp/actions_avail 2>/dev/null)"
elif grep -qi seccomp /proc/self/status 2>/dev/null; then
  note "seccomp referenced in /proc/self/status: $(grep -i seccomp /proc/self/status 2>/dev/null | tr -s ' ')"
else
  warn "could not confirm seccomp support (apptainer may run without a seccomp profile)"
fi

# --- 4. cgroup v2 (needed for apptainer to enforce memory/pids cgroup limits) -
echo "-- cgroup v2 --"
if [[ -f /sys/fs/cgroup/cgroup.controllers ]]; then
  ok "cgroup v2 unified hierarchy present; controllers: $(cat /sys/fs/cgroup/cgroup.controllers 2>/dev/null)"
else
  warn "no cgroup v2 unified hierarchy at /sys/fs/cgroup/cgroup.controllers -> apptainer cgroup limits may be unavailable; the INNER resource.setrlimit layer becomes the only memory/pids cap"
fi

# --- 5. rlimit enforcement (the INNER layer — must work regardless of OUTER) --
echo "-- rlimit (RLIMIT_AS) enforcement --"
RLIMIT_OK=0
if command -v python >/dev/null 2>&1; then
  if python - <<'PY'
import resource, sys
# Set a 256 MiB address-space cap, then try to allocate ~512 MiB. A correct
# kernel raises MemoryError; if the allocation SUCCEEDS, rlimit is NOT enforced.
soft = 256 * 1024 * 1024
try:
    resource.setrlimit(resource.RLIMIT_AS, (soft, soft))
except (ValueError, OSError) as e:
    print(f"  setrlimit(RLIMIT_AS) refused: {e}"); sys.exit(3)
try:
    _ = bytearray(512 * 1024 * 1024)
except MemoryError:
    print("  RLIMIT_AS enforced (allocation past cap raised MemoryError)"); sys.exit(0)
print("  RLIMIT_AS NOT enforced (over-cap allocation succeeded!)"); sys.exit(4)
PY
  then RLIMIT_OK=1; ok "resource.setrlimit(RLIMIT_AS) is enforced (inner layer works)"
  else warn "RLIMIT_AS probe did not confirm enforcement (exit $?). The inner setrlimit cap may be ineffective on this kernel — wall-clock kill + cgroup are then the only memory backstop."; fi
else
  warn "python not on PATH; cannot probe rlimit enforcement (source scripts/activate_env.sh)"
fi

# --- 6. decide BENCHFORGE_SANDBOX_MODE ---------------------------------------
MODE=""
if [[ -n "${APPTAINER_BIN}" && "${APPTAINER_SETUID}" -eq 1 ]]; then
  MODE="apptainer-setuid"
elif [[ -n "${APPTAINER_BIN}" && "${USERNS_OK}" -eq 1 ]]; then
  MODE="apptainer-userns"
else
  MODE="rlimit-only"
fi
echo
if [[ "${MODE}" == "rlimit-only" ]]; then
  warn "RESOLVED BENCHFORGE_SANDBOX_MODE=rlimit-only — NO apptainer namespace isolation."
  warn "This is HONESTLY WEAKER: generated code is HOSTILE and there is no fs/network"
  warn "container boundary. The run MUST stay on the offline compute node (HF_HUB_OFFLINE=1)"
  warn "with the host firewall as the only network barrier, and rely on the INNER layer"
  warn "(rlimits + parent-side wall-clock kill + soft reliability_guard). Prefer fixing"
  warn "apptainer (setuid or unprivileged userns) before a real run."
else
  ok "RESOLVED BENCHFORGE_SANDBOX_MODE=${MODE}"
fi
[[ "${RLIMIT_OK}" -eq 1 ]] || warn "inner rlimit layer UNCONFIRMED — verify before trusting any mode."

if [[ "${PRINT_ONLY}" -eq 1 ]]; then
  note "--print-only: not writing ${ENVFILE}."
  exit 0
fi

# --- 7. patch BENCHFORGE_SANDBOX_MODE into ~/.benchforge.env (preserve the rest) -
touch "${ENVFILE}"
cp -f "${ENVFILE}" "${ENVFILE}.bak"
TMP="$(mktemp "${ENVFILE}.XXXXXX")"
grep -v '^export BENCHFORGE_SANDBOX_MODE=' "${ENVFILE}" > "${TMP}" || true
{
  echo "export BENCHFORGE_SANDBOX_MODE=\"${MODE}\"   # set by scripts/sandbox_probe.sh on $(hostname) @ $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >> "${TMP}"
mv -f "${TMP}" "${ENVFILE}"
note "wrote BENCHFORGE_SANDBOX_MODE=${MODE} into ${ENVFILE} (backup ${ENVFILE}.bak)."
