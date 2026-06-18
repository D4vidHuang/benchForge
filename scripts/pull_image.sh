#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: pull/build the serving + scoring SIFs into $BENCHFORGE_SIF_DIR
# ---------------------------------------------------------------------------
# Run on an INTERNET-CAPABLE login/stage node (compute nodes are offline).
#
#   bash scripts/pull_image.sh [--config configs/X.yaml] [--force]
#                              [--gen-only] [--score-only]
#                              [--families "humanevalplus mbppplus livecodebench cruxeval"]
#
# Pulls TWO vLLM serving images:
#   PRIMARY : engine.image          (default nvcr.io/nvidia/vllm:25.09-py3 — sm_120,
#             vLLM 0.10.1.1/CUDA13; DAIC-UNVERIFIED until smoke; needs NGC auth).
#   FALLBACK: engine.fallback_image (default vllm/vllm-openai:latest — stock cu129/130).
# and BUILDS one CPU-only scoring SIF per benchmark FAMILY from a recipe under
# containers/<family>-score.def (each pins python + the OFFICIAL harness @ a git SHA).
#
# NGC auth for nvcr.io: export NGC_API_KEY=... (user '$oauthtoken'), or pass
# --docker-login to be prompted. The fallback image (Docker Hub) needs no auth.
#
# Idempotent: skips an artifact that already exists unless --force. Every artifact
# is BUILT on a node-local chmod-capable disk (APPTAINER_TMPDIR) then ATOMICALLY
# renamed into $BENCHFORGE_SIF_DIR (the staff-umbrella network FS forbids chmod,
# which breaks in-place apptainer builds). Records the resolved digest of each
# image into $BENCHFORGE_SIF_DIR/<sif>.digest so provenance.collect_provenance can
# stamp engine.image_digest per shard row.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/activate_env.sh"

CONFIG="configs/default.yaml"
FORCE=0
DO_GEN=1
DO_SCORE=1
DOCKER_LOGIN=0
FAMILIES_OVERRIDE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)       CONFIG="$2"; shift 2 ;;
    --force)        FORCE=1; shift ;;
    --gen-only)     DO_SCORE=0; shift ;;
    --score-only)   DO_GEN=0; shift ;;
    --docker-login) DOCKER_LOGIN=1; shift ;;
    --families)     FAMILIES_OVERRIDE="$2"; shift 2 ;;
    -h|--help)      sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "pull_image.sh: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

mkdir -p "${BENCHFORGE_SIF_DIR}" "${APPTAINER_TMPDIR}"

# Prefer apptainer; fall back to singularity (DAIC availability confirmed by daic_probe.sh).
RUNTIME=""
if command -v apptainer >/dev/null 2>&1; then RUNTIME=apptainer
elif command -v singularity >/dev/null 2>&1; then RUNTIME=singularity
else
  echo "[pull_image] FATAL: neither apptainer nor singularity found. Load a container module (scripts/daic_probe.sh)." >&2
  exit 3
fi
echo "[pull_image] runtime=${RUNTIME} ($("${RUNTIME}" --version 2>/dev/null))"
echo "[pull_image] sif_dir=${BENCHFORGE_SIF_DIR}"

# image -> deterministic SIF filename (digest stamping uses <sif>.digest alongside).
sif_name() { echo "${BENCHFORGE_SIF_DIR}/$(echo "$1" | sed -E 's#[/:]#_#g').sif"; }

# Build a docker:// image into a node-local SIF, atomically rename onto scratch,
# and record its digest. Idempotent on the FINAL path.
pull_docker_sif() {
  local image="$1" sif; sif="$(sif_name "${image}")"
  if [[ -f "${sif}" && "${FORCE}" -ne 1 ]]; then
    echo "[pull_image] gen SIF present -> skip: ${sif} (use --force)"; return 0
  fi
  local local_sif="${APPTAINER_TMPDIR}/$(basename "${sif}").build.$$"
  echo "[pull_image] pulling docker://${image}"
  echo "[pull_image]   -> node-local build: ${local_sif}"
  # --disable-cache avoids a persistent OCI cache on the chmod-forbidding FS.
  "${RUNTIME}" pull --disable-cache --force "${local_sif}" "docker://${image}"
  echo "[pull_image]   -> atomic rename onto scratch: ${sif}"
  cp -f "${local_sif}" "${sif}.tmp.$$" && mv -f "${sif}.tmp.$$" "${sif}"   # rename = no chmod
  rm -f "${local_sif}"
  # Record the digest for provenance (inspect the finished SIF; fall back to a sha256 of the file).
  local digest
  digest="$("${RUNTIME}" inspect --json "${sif}" 2>/dev/null \
            | python -c 'import sys,json
try:
    d=json.load(sys.stdin)
    a=(d.get("data") or d).get("attributes",{})
    lbls=a.get("labels",{}) if isinstance(a,dict) else {}
    print(lbls.get("org.opencontainers.image.digest") or lbls.get("org.label-schema.image.digest") or "")
except Exception:
    print("")' 2>/dev/null || true)"
  if [[ -z "${digest}" ]]; then
    digest="sha256:$(sha256sum "${sif}" 2>/dev/null | awk '{print $1}')"
    echo "[pull_image]   (no OCI digest label; recording SIF file sha256 instead)"
  fi
  printf '%s\n' "${digest}" > "${sif}.digest"
  echo "[pull_image]   digest -> ${sif}.digest : ${digest}"
}

# --------------------------- GEN: vLLM serving SIFs ------------------------
if [[ "${DO_GEN}" -eq 1 ]]; then
  IMAGE="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" engine.image nvcr.io/nvidia/vllm:25.09-py3)"
  FALLBACK="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" engine.fallback_image vllm/vllm-openai:latest)"

  # NGC auth for nvcr.io (PRIMARY). user is the literal '$oauthtoken'; key = $NGC_API_KEY.
  if [[ "${IMAGE}" == nvcr.io/* ]]; then
    if [[ -n "${NGC_API_KEY:-}" ]]; then
      echo "[pull_image] NGC auth: using NGC_API_KEY for nvcr.io"
      export APPTAINER_DOCKER_USERNAME='$oauthtoken'
      export APPTAINER_DOCKER_PASSWORD="${NGC_API_KEY}"
      export SINGULARITY_DOCKER_USERNAME='$oauthtoken'
      export SINGULARITY_DOCKER_PASSWORD="${NGC_API_KEY}"
    elif [[ "${DOCKER_LOGIN}" -eq 1 ]]; then
      echo "[pull_image] --docker-login: prompting apptainer for nvcr.io credentials"
      "${RUNTIME}" remote login --username '$oauthtoken' docker://nvcr.io || \
        echo "[pull_image] WARN: 'remote login' unsupported; set NGC_API_KEY instead"
    else
      echo "[pull_image] WARN: nvcr.io image but no NGC_API_KEY/--docker-login. The PRIMARY pull may"
      echo "[pull_image]       fail with auth; falling through to the FALLBACK is then your only option."
      echo "[pull_image]       Get a key at https://org.ngc.nvidia.com/setup/api-key , then:"
      echo "[pull_image]         export NGC_API_KEY=nvapi-...   (user is the literal \$oauthtoken)"
    fi
  fi

  echo "== [pull_image] PRIMARY serving image (sm_120; DAIC-UNVERIFIED until smoke) =="
  if ! pull_docker_sif "${IMAGE}"; then
    echo "[pull_image] WARN: PRIMARY pull failed; the FALLBACK image is the documented stock path."
  fi
  echo "== [pull_image] FALLBACK serving image (stock; no auth) =="
  pull_docker_sif "${FALLBACK}" || echo "[pull_image] WARN: FALLBACK pull failed too — check egress (scripts/daic_probe.sh)."
fi

# --------------------------- SCORE: per-family CPU SIFs --------------------
# One CPU-only apptainer SIF per benchmark FAMILY, each built from a pinned recipe
# at containers/<family>-score.def (python + the OFFICIAL harness @ a git SHA,
# frozen). These are the OUTER sandbox boundary for HOSTILE generated code.
if [[ "${DO_SCORE}" -eq 1 ]]; then
  if [[ -n "${FAMILIES_OVERRIDE}" ]]; then
    FAMILIES="${FAMILIES_OVERRIDE}"
  else
    # The locked v1 families; benchmarks_config families collapse to these recipe names.
    FAMILIES="$(python "${REPO_ROOT}/scripts/cfg.py" "${CONFIG}" benchmarks humanevalplus,mbppplus,livecodebench,cruxeval | tr ',' ' ')"
  fi
  echo "== [pull_image] per-family CPU scoring SIFs: ${FAMILIES} =="
  for fam in ${FAMILIES}; do
    DEF="${REPO_ROOT}/containers/${fam}-score.def"
    SIF="${BENCHFORGE_SIF_DIR}/${fam}-score.sif"
    if [[ -f "${SIF}" && "${FORCE}" -ne 1 ]]; then
      echo "[pull_image] score SIF present -> skip: ${SIF} (use --force)"; continue
    fi
    if [[ ! -f "${DEF}" ]]; then
      echo "[pull_image] WARN: no recipe ${DEF} — the harness/containers bundle owns it. Skipping ${fam} score SIF."
      echo "[pull_image]       (each <family>-score.def must pin python + the official harness @ a git SHA, --net none ready.)"
      continue
    fi
    LOCAL_SIF="${APPTAINER_TMPDIR}/${fam}-score.sif.build.$$"
    echo "[pull_image] building ${fam} scoring SIF from ${DEF}"
    echo "[pull_image]   -> node-local build: ${LOCAL_SIF}"
    # fakeroot build keeps it rootless on DAIC; falls back to plain build if unsupported.
    if ! "${RUNTIME}" build --fakeroot --force "${LOCAL_SIF}" "${DEF}" 2>/dev/null; then
      echo "[pull_image]   (fakeroot build unsupported; retrying plain build)"
      "${RUNTIME}" build --force "${LOCAL_SIF}" "${DEF}"
    fi
    echo "[pull_image]   -> atomic rename onto scratch: ${SIF}"
    cp -f "${LOCAL_SIF}" "${SIF}.tmp.$$" && mv -f "${SIF}.tmp.$$" "${SIF}"
    rm -f "${LOCAL_SIF}"
    # The recipe SHA is the provenance anchor; record the def file's sha256 + SIF sha256.
    {
      echo "def_sha256:$(sha256sum "${DEF}" 2>/dev/null | awk '{print $1}')"
      echo "sif_sha256:$(sha256sum "${SIF}" 2>/dev/null | awk '{print $1}')"
    } > "${SIF}.digest"
    echo "[pull_image]   digest -> ${SIF}.digest"
  done
fi

echo "[pull_image] done. Artifacts + digests under ${BENCHFORGE_SIF_DIR}"
