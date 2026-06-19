#!/bin/bash
#SBATCH --job-name=bf-rescore
#SBATCH --account=testusers
#SBATCH --partition=all
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch/runs/rescore-%j.out
set -x
BF=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch
LOCAL=/tmp/$USER/bf-rescore-${SLURM_JOB_ID}
CHOME=$LOCAL/chome
mkdir -p "$CHOME/.cache/flashinfer" "$CHOME/.triton" "$CHOME/.cache/vllm" "$LOCAL/hf"
trap 'rm -rf "$LOCAL"' EXIT
SIF=$LOCAL/vllm.sif
cp "$BF/sif/vllm.sif" "$SIF"
AENV=(--home "$CHOME" --bind "$LOCAL" --bind "$BF" --env HF_HOME=$LOCAL/hf
      --env XDG_CACHE_HOME=$CHOME/.cache --env FLASHINFER_WORKSPACE_DIR=$CHOME/.cache/flashinfer
      --env TRITON_CACHE_DIR=$CHOME/.triton --env HF_HUB_DISABLE_TELEMETRY=1)
apptainer exec "${AENV[@]}" "$SIF" python3 -m venv --system-site-packages "$LOCAL/ev"
apptainer exec "${AENV[@]}" "$SIF" "$LOCAL/ev/bin/pip" install -q --no-cache-dir "evalplus==0.3.1"
for cell in "Qwen_Qwen2.5-Coder-14B-Instruct|humaneval|humanevalplus" \
            "Qwen_Qwen2.5-Coder-14B-Instruct|mbpp|mbppplus" \
            "Qwen_Qwen2.5-Coder-32B-Instruct|mbpp|mbppplus"; do
  IFS='|' read -r slug ds bench <<< "$cell"
  D=$BF/runs/v1/$slug/$bench
  echo "=== RESCORE $slug $bench (ds=$ds) $(date -Is) ==="
  rm -f "$D"/*_eval_results.json
  apptainer exec "${AENV[@]}" "$SIF" "$LOCAL/ev/bin/python" -m evalplus.evaluate \
    --dataset "$ds" --samples "$D/samples.jsonl" > "$D/evaluate.out" 2>&1
  echo "$slug $bench ->"; grep -iE 'base tests|extra tests|pass@1' "$D/evaluate.out" | tail -4
done
echo "DONE=$(date -Is)"
