#!/bin/bash
#SBATCH --job-name=bf-crux
#SBATCH --account=testusers
#SBATCH --partition=all
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch/runs/crux-%x-%j.out
# Usage: sbatch --export=ALL,MODEL=...,LIMIT=...,RUNTAG=... eval_crux.sbatch
set -x
BF=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch
LOCAL=/tmp/$USER/bf-${SLURM_JOB_ID:-$$}
CHOME=$LOCAL/chome
PORT=$(( 8000 + ${SLURM_JOB_ID:-0} % 1500 ))
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$CHOME/.cache/flashinfer" "$CHOME/.triton" "$CHOME/.cache/vllm" "$LOCAL/hf"
SIF=$LOCAL/vllm.sif
MODEL="${MODEL:?set MODEL}"; LIMIT="${LIMIT:-0}"; RUNTAG="${RUNTAG:-v1}"
SLUG=$(echo "$MODEL" | tr '/' '_')
OUT="$BF/runs/$RUNTAG/$SLUG"; mkdir -p "$OUT"
echo "NODE=$(hostname) MODEL=$MODEL LIMIT=$LIMIT PORT=$PORT START=$(date -Is)"
cp "$BF/sif/vllm.sif" "$SIF"
AENV=(--home "$CHOME" --bind "$LOCAL" --bind "$BF" --env HF_HOME=$LOCAL/hf
      --env XDG_CACHE_HOME=$CHOME/.cache --env FLASHINFER_WORKSPACE_DIR=$CHOME/.cache/flashinfer
      --env TRITON_CACHE_DIR=$CHOME/.triton --env HF_HUB_DISABLE_TELEMETRY=1)

echo "=== serve $(date -Is) ==="
apptainer exec --nv "${AENV[@]}" "$SIF" \
  vllm serve "$MODEL" --port "$PORT" --max-model-len 8192 --trust-remote-code \
    --gpu-memory-utilization 0.90 --max-num-seqs 64 --seed 1234 > "$OUT/server-crux.log" 2>&1 &
SERVER_PID=$!
UP=0
for i in $(seq 1 300); do
  if curl -sf "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then UP=1; echo "SERVER UP ~$((i*5))s"; break; fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "SERVER DIED"; tail -40 "$OUT/server-crux.log"; exit 12; }
  sleep 5
done
[ "$UP" = 1 ] || { echo "SERVER TIMEOUT"; tail -60 "$OUT/server-crux.log"; kill "$SERVER_PID"; exit 13; }

echo "=== CRUXEval generate+score $(date -Is) ==="
apptainer exec "${AENV[@]}" "$SIF" python3 "$BF/bin/bf_crux.py" \
  --model "$MODEL" --base-url "http://localhost:$PORT/v1" \
  --data "$BF/data/cruxeval_test.jsonl" --out-dir "$OUT/cruxeval" --limit "$LIMIT" --max-tokens 512 --seed 1234

kill "$SERVER_PID" 2>/dev/null
echo "DONE=$(date -Is)"
