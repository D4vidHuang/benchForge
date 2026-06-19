#!/bin/bash
set -x
BF=/tudelft.net/staff-umbrella/CoReFusion/benchforge-scratch
LOCAL=/tmp/$USER/bf
export APPTAINER_CACHEDIR=$LOCAL/apptcache
mkdir -p "$APPTAINER_CACHEDIR"
LSIF=$LOCAL/vllm.sif
USIF=$BF/sif/vllm.sif
echo "=== pull SIF to node-local /tmp $(date -Is) ==="
rm -f "$LSIF"
apptainer pull "$LSIF" docker://vllm/vllm-openai:latest 2>&1 | tail -6
ls -lh "$LSIF"
echo "=== exec from /tmp (local, valid SIF) $(date -Is) ==="
apptainer exec "$LSIF" /usr/bin/python3 -c "import vllm,torch;print('vllm',vllm.__version__);print('torch',torch.__version__,'cuda',torch.version.cuda);print('archs',torch.cuda.get_arch_list())" 2>&1 | tail -10
echo "=== persist SIF to scratch (plain cp) $(date -Is) ==="
cp "$LSIF" "$USIF" && ls -lh "$USIF"
echo "=== exec from scratch (NFS squashfuse?) ==="
apptainer exec "$USIF" /usr/bin/python3 -c "print('scratch-exec-OK')" 2>&1 | tail -5
echo "DONE $(date -Is)"
