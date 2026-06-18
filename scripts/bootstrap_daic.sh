#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchForge :: DAIC one-command bootstrap  (run on an INTERNET-CAPABLE login node)
# ---------------------------------------------------------------------------
# Does the whole login-node side, then submits the smoke gate so you can sleep:
#   1) create the uv venv                       (online)
#   2) DAIC discovery probe (READ-ONLY report)
#   3) auto-detect GPU/CPU partition/gres/qos -> ~/.benchforge.env
#   4) sandbox probe -> BENCHFORGE_SANDBOX_MODE (best-effort on the login node;
#      re-run on a COMPUTE node for a true reading)
#   5) HF auth + gated-model access check
#   6) pull the vLLM SIFs + build per-family scoring SIFs   (online)
#   7) stage smoke model + datasets             (online)
#   8) pre-flight check_env, then submit the smoke GPU gate (runs offline on a GPU node)
#
# Run it so it survives an SSH disconnect:
#   tmux new -s benchforge 'bash scripts/bootstrap_daic.sh 2>&1 | tee bootstrap.log; bash'
#
# Re-runnable: every step is idempotent (venv exists / SIF exists / staged files skip).
# ---------------------------------------------------------------------------
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO_ROOT"
SMOKE_CFG="configs/smoke.yaml"
say() { printf '\n\033[1;35m== %s ==\033[0m\n' "$*"; }

say "1/8  Python env (uv venv)"
bash scripts/setup_env.sh

say "2/8  DAIC discovery probe (read-only; review the gres/partition/qos it surfaces)"
bash scripts/daic_probe.sh || echo "[bootstrap] WARN: probe incomplete (not on a login node?) — continuing"

say "3/8  auto-detect DAIC GPU/CPU partition/gres/constraint/qos -> ~/.benchforge.env"
bash scripts/daic_autodetect.sh || echo "[bootstrap] WARN: autodetect incomplete — review ~/.benchforge.env before the full run"

say "4/8  sandbox capability probe -> BENCHFORGE_SANDBOX_MODE"
echo "[bootstrap] NOTE: kernel/cgroup posture can differ on compute nodes; re-run scripts/sandbox_probe.sh"
echo "[bootstrap]       inside an srun on the cpu_partition for a definitive BENCHFORGE_SANDBOX_MODE."
bash scripts/sandbox_probe.sh || echo "[bootstrap] WARN: sandbox probe incomplete — set BENCHFORGE_SANDBOX_MODE by hand"

# shellcheck source=/dev/null
source scripts/activate_env.sh

say "5/8  HF auth + gated-model access"
if ! python - <<'PY'
import sys
try:
    from huggingface_hub import HfApi, whoami
    print("[bootstrap] HF user:", whoami().get("name"))
    # The 4 core models are Apache-2.0 (ungated). Llama-3.1-8B is an OPTIONAL gated
    # model staged on the login node; only check it if it is opted in.
    HfApi().model_info("Qwen/Qwen2.5-Coder-7B-Instruct")
    print("[bootstrap] core model access (Qwen2.5-Coder-7B-Instruct): OK")
except Exception as e:
    print("[bootstrap] BLOCKED:", type(e).__name__, str(e)[:200]); sys.exit(7)
PY
then
  cat <<'EOF'

[bootstrap] STOP: cannot reach the Hugging Face Hub / core model. Do ONE of these, then re-run:
   a) no token on this node?   ->  source scripts/activate_env.sh && huggingface-cli login
                                    (sourcing first puts the token on scratch, not the tiny $HOME)
   b) egress blocked here?     ->  you are on a compute node; run bootstrap on a LOGIN/STAGE node
   NOTE: the 4 core models are Apache-2.0 (ungated). If you opted in the OPTIONAL gated
         Llama-3.1-8B, accept its terms at https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct first.
   re-run:  bash scripts/bootstrap_daic.sh
EOF
  exit 7
fi

say "6/8  pull vLLM SIFs (gen) + build per-family scoring SIFs (score)"
bash scripts/pull_image.sh --config "${SMOKE_CFG}"

say "7/8  stage smoke model + datasets (online)"
python -m benchforge.cli stage --config "${SMOKE_CFG}"

say "8/8  pre-flight + submit smoke GPU gate (offline compute node)"
bash scripts/check_env.sh --config "${SMOKE_CFG}" || echo "[bootstrap] WARN: check_env reported issues (advisory on a login node with no GPU)"
bash scripts/smoke.sh --config "${SMOKE_CFG}"

printf '\n\033[1;32m== bootstrap done — you can sleep now ==\033[0m\n'
cat <<EOF
  queue:    squeue --me
  live log: tail -f benchforge-smoke-*.out
  verdict:  python -m benchforge.cli status --config ${SMOKE_CFG}    # in the morning
            (PASS iff every smoke shard is done, verify is clean, and the recomputed
             pass@1 + bootstrap CI look sane for the small smoke model)
  monitor:  bash scripts/monitor_backfill.sh --watch                 # backfill yield heartbeat

  Full run on the core matrix (after smoke passes): see RUN_ON_DAIC.md -> "Full run".
EOF
