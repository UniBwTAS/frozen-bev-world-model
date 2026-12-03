#!/bin/bash
# geobev_common.bash -- shared environment for all GeoBEV SLURM jobs.
# Core policy: NOTHING is written to $HOME. All caches point to BeeGFS.
# Source this from every sbatch script AFTER the SBATCH header.

LEPO_ROOT="${LEPO_ROOT:-/mnt/beegfs/ssd/lrt81/lepo}"
export PIP_CACHE_DIR="$LEPO_ROOT/cache/pip"
export XDG_CACHE_HOME="$LEPO_ROOT/cache/xdg"
export TORCH_HOME="$LEPO_ROOT/cache/torch"
export HF_HOME="$LEPO_ROOT/cache/huggingface"
export MPLCONFIGDIR="$LEPO_ROOT/cache/mpl"
export HOME_CACHE_GUARD=1

# Provenance stamp: the code tag is passed by the submitter via
# --export=GEOBEV_CODE_TAG=<lepo-mono commit>. Every job log starts with it.
if [ -n "$GEOBEV_CODE_TAG" ]; then
    echo "=== GeoBEV job ==="
    echo "code_tag: $GEOBEV_CODE_TAG"
else
    echo "WARNING: GEOBEV_CODE_TAG not set -- job is NOT provenance-stamped!"
fi
echo "host: $(hostname)  date: $(date -Is)"
echo "SLURM: job=${SLURM_JOB_ID:-none} array=${SLURM_ARRAY_TASK_ID:-none} partition=${SLURM_JOB_PARTITION:-?} gres=${SLURM_JOB_GPUS:-?}"
