#!/bin/bash
#SBATCH --job-name=bf-lcbstage
#SBATCH --account=testusers
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch/runs/lcbstage-%j.out
set -x
BF=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch
LOCAL=/tmp/$USER/bf-${SLURM_JOB_ID}; CHOME=$LOCAL/chome
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$CHOME/.cache" "$LOCAL/hf" "$BF/data/lcb_v6"
SIF=$LOCAL/vllm.sif; cp "$BF/sif/vllm.sif" "$SIF"
apptainer exec --home "$CHOME" --bind "$BF" --bind "$LOCAL" \
  --env HF_HOME=$LOCAL/hf --env XDG_CACHE_HOME=$CHOME/.cache \
  --env HF_HUB_DISABLE_XET=1 --env HF_HUB_DISABLE_TELEMETRY=1 "$SIF" python3 - <<'PY'
from huggingface_hub import hf_hub_download
import json, os
REV="503416f80ac447d31f252d8434023786ce45dd0c"
files=["test.jsonl","test2.jsonl","test3.jsonl","test4.jsonl","test5.jsonl","test6.jsonl"]
dst="/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch/data/lcb_v6"
total=0
for f in files:
    p=hf_hub_download("livecodebench/code_generation_lite", f, repo_type="dataset", revision=REV, local_dir=dst)
    lines=[l for l in open(p) if l.strip()]
    json.loads(lines[0]); json.loads(lines[-1])
    print(f, len(lines), "OK", flush=True); total+=len(lines)
print("TOTAL_ROWS", total, flush=True)
r=json.loads([l for l in open(os.path.join(dst,"test.jsonl")) if l.strip()][0])
print("KEYS", list(r.keys()), flush=True)
md=json.loads(r["metadata"]); print("func_name", md.get("func_name"), "starter_empty", not bool(r.get("starter_code","").strip()), flush=True)
PY
echo "DONE=$(date -Is)"
