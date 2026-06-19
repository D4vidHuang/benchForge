#!/bin/bash
#SBATCH --job-name=bf-eval
#SBATCH --account=testusers
#SBATCH --partition=all
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=03:00:00
#SBATCH --output=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch/runs/eval-%x-%j.out
# Usage: sbatch --export=ALL,MODEL=...,BENCHES=...,LIMIT=...,RUNTAG=... eval_model.sbatch
set -x
BF=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch
LOCAL=/tmp/$USER/bf-${SLURM_JOB_ID:-$$}   # per-job node-local dir (avoid co-located-job collisions)
PORT=$(( 8000 + ${SLURM_JOB_ID:-0} % 1500 ))  # per-job port (two jobs/node must not share 8000)
trap 'rm -rf "$LOCAL"' EXIT
CHOME=$LOCAL/chome
mkdir -p "$LOCAL/hf" "$CHOME/.cache/flashinfer" "$CHOME/.triton" "$CHOME/.cache/vllm"
SIF="$LOCAL/vllm.sif"
MODEL="${MODEL:?set MODEL}"; BENCHES="${BENCHES:-humanevalplus,mbppplus}"; LIMIT="${LIMIT:-0}"; RUNTAG="${RUNTAG:-v1}"
SLUG=$(echo "$MODEL" | tr '/' '_')
OUT="$BF/runs/$RUNTAG/$SLUG"; mkdir -p "$OUT"
echo "NODE=$(hostname) MODEL=$MODEL BENCHES=$BENCHES LIMIT=$LIMIT START=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Redirect HOME via apptainer --home (the only reliable way; apptainer manages $HOME
# specially and ignores --env HOME). The host ~/.cache is a symlink into an unmounted
# student-home and $HOME has a 5MB quota, so flashinfer/triton/vllm/HF caches must live
# on node-local /tmp. --home rebinds ~ to $CHOME so ~/.cache/flashinfer resolves there.
AENV=(--home "$CHOME" --bind "$LOCAL" --bind "$BF" --env HF_HOME=$LOCAL/hf --env XDG_CACHE_HOME=$CHOME/.cache
      --env FLASHINFER_WORKSPACE_DIR=$CHOME/.cache/flashinfer --env TRITON_CACHE_DIR=$CHOME/.triton
      --env VLLM_CACHE_ROOT=$CHOME/.cache/vllm --env HF_HUB_DISABLE_TELEMETRY=1)

# 1) SIF -> node-local.
[ -s "$SIF" ] || cp "$BF/sif/vllm.sif" "$SIF"
ls -lh "$SIF"

# 2) evalplus venv from the container python.
if [ ! -x "$LOCAL/ev/bin/python" ]; then
  apptainer exec "${AENV[@]}" "$SIF" python3 -m venv --system-site-packages "$LOCAL/ev"
  apptainer exec "${AENV[@]}" "$SIF" "$LOCAL/ev/bin/pip" install -q --no-cache-dir "evalplus==0.3.1" || \
  apptainer exec "${AENV[@]}" "$SIF" "$LOCAL/ev/bin/pip" install -q --no-cache-dir evalplus
fi
apptainer exec "${AENV[@]}" "$SIF" "$LOCAL/ev/bin/python" -c "import evalplus;print('evalplus',evalplus.__version__)"

# 3) serve vLLM on the sm_120 card.
echo "=== serve $(date -Is) ==="
apptainer exec --nv "${AENV[@]}" "$SIF" \
  vllm serve "$MODEL" --port "$PORT" --max-model-len 8192 --trust-remote-code \
    --gpu-memory-utilization 0.90 --max-num-seqs 64 --seed 1234 > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
UP=0
for i in $(seq 1 300); do
  if curl -sf "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then UP=1; echo "SERVER UP ~$((i*5))s port=$PORT"; break; fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "SERVER DIED; tail:"; tail -50 "$OUT/server.log"; exit 12; }
  sleep 5
done
[ "$UP" = 1 ] || { echo "SERVER TIMEOUT; tail:"; tail -60 "$OUT/server.log"; kill "$SERVER_PID"; exit 13; }

# 4) per-benchmark: generate then score.
IFS=':,' read -ra BARR <<< "$BENCHES"  # ':' delimiter avoids sbatch --export comma clash
for b in "${BARR[@]}"; do
  case "$b" in humanevalplus) ds=humaneval;; mbppplus) ds=mbpp;; *) echo "skip unknown $b"; continue;; esac
  echo "=== GENERATE $b $(date -Is) ==="
  mkdir -p "$OUT/$b"
  apptainer exec "${AENV[@]}" "$SIF" "$LOCAL/ev/bin/python" "$BF/bin/bf_eval.py" \
    --model "$MODEL" --benchmark "$b" --base-url "http://localhost:$PORT/v1" \
    --out-dir "$OUT/$b" --limit "$LIMIT" --max-tokens 1024 --temperature 0.0 --seed 1234
  echo "=== SCORE $b (evalplus.evaluate --dataset $ds) $(date -Is) ==="
  rm -f "$OUT/$b/"*_eval_results.json   # evalplus reuses a stale cache otherwise
  apptainer exec "${AENV[@]}" "$SIF" "$LOCAL/ev/bin/python" -m evalplus.evaluate \
    --dataset "$ds" --samples "$OUT/$b/samples.jsonl" > "$OUT/$b/evaluate.out" 2>&1
  echo "--- evaluate.out tail ---"; tail -15 "$OUT/$b/evaluate.out"
done

kill "$SERVER_PID" 2>/dev/null
echo "DONE=$(date -Is)"
