#!/bin/bash
#SBATCH --job-name=bf-lcbgen
#SBATCH --account=testusers
#SBATCH --partition=all
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch/runs/lcbgen-%x-%j.out
# Usage: sbatch --export=ALL,MODEL=...,LIMIT=...,RUNTAG=... eval_lcb_gen.sbatch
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
  vllm serve "$MODEL" --port "$PORT" --max-model-len 16384 --trust-remote-code \
    --gpu-memory-utilization 0.90 --max-num-seqs 64 --seed 1234 > "$OUT/server-lcb.log" 2>&1 &
SERVER_PID=$!
UP=0
for i in $(seq 1 300); do
  if curl -sf "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then UP=1; echo "SERVER UP ~$((i*5))s"; break; fi
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "SERVER DIED"; tail -40 "$OUT/server-lcb.log"; exit 12; }
  sleep 5
done
[ "$UP" = 1 ] || { echo "SERVER TIMEOUT"; tail -60 "$OUT/server-lcb.log"; kill "$SERVER_PID"; exit 13; }

echo "=== LiveCodeBench generate $(date -Is) ==="
apptainer exec "${AENV[@]}" "$SIF" python3 "$BF/bin/bf_lcb_gen.py" \
  --model "$MODEL" --base-url "http://localhost:$PORT/v1" \
  --data-dir "$BF/data/lcb_v6" --out-dir "$OUT/livecodebench" --limit "$LIMIT" --max-tokens 4096 --seed 1234

kill "$SERVER_PID" 2>/dev/null
echo "DONE=$(date -Is)"
