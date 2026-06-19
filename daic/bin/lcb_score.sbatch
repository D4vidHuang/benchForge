#!/bin/bash
#SBATCH --job-name=bf-lcbscore
#SBATCH --account=testusers
#SBATCH --partition=all
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch/runs/lcbscore-%x-%j.out
set -x
BF=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch
LOCAL=/tmp/$USER/bf-${SLURM_JOB_ID}; CHOME=$LOCAL/chome
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$CHOME/.cache"
SIF=$LOCAL/vllm.sif; cp "$BF/sif/vllm.sif" "$SIF"
MODEL="${MODEL:?}"; RUNTAG="${RUNTAG:-v1}"; SLUG=$(echo "$MODEL" | tr '/' '_')
GENDIR="$BF/runs/$RUNTAG/$SLUG/livecodebench"
AENV=(--home "$CHOME" --bind "$BF" --bind "$LOCAL" --env XDG_CACHE_HOME=$CHOME/.cache
      --env PYTHONPATH=$BF/vendor --env HF_HUB_DISABLE_TELEMETRY=1)
apptainer exec "${AENV[@]}" "$SIF" python3 -c "from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics; import numpy,tqdm; print('import OK')"
echo "=== SCORE $MODEL $(date -Is) ==="
apptainer exec "${AENV[@]}" "$SIF" python3 "$BF/bin/bf_lcb_score.py" \
  --data-dir "$BF/data/lcb_v6" --gen "$GENDIR/benchforge_samples.jsonl" --out-dir "$GENDIR" \
  --model "$MODEL" --nproc 8 --timeout 6
echo "DONE=$(date -Is)"
