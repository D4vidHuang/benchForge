#!/bin/bash
#SBATCH --job-name=bf-setup
#SBATCH --account=testusers
#SBATCH --partition=all
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=00:40:00
#SBATCH --output=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch/runs/setup-%j.out
set -x
BF=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch
LOCAL=/tmp/$USER/bf
export APPTAINER_CACHEDIR=$LOCAL/apptcache
export APPTAINER_TMPDIR=$LOCAL/tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
LSIF=$LOCAL/vllm.sif
USIF=$BF/sif/vllm.sif
echo "NODE=$(hostname) START=$(date -Is)"
free -g | head -2
rm -f "$LSIF"
apptainer pull "$LSIF" docker://vllm/vllm-openai:latest
echo "PULL_RC=$? $(date -Is)"; ls -lh "$LSIF"
echo "=== versions + arch (sm_120?) ==="
apptainer exec "$LSIF" /usr/bin/python3 -c "import vllm,torch;print('VLLM',vllm.__version__);print('TORCH',torch.__version__,'CUDA',torch.version.cuda);print('ARCHS',torch.cuda.get_arch_list())"
echo "=== persist to scratch ==="
rm -f "$USIF"; cp "$LSIF" "$USIF" && echo "PERSISTED $(stat -c%s $USIF) bytes"
echo "DONE=$(date -Is)"
