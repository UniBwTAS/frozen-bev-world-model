#!/bin/bash
# geobev_train.sbatch -- GeoBEV world-model training (seg, minimal objective).
#
# Prerequisites (see eval/README.md):
#   * latents extracted + packed for geo train/val
#   * work dir with the frozen-bev-world-model code + data/ symlinks
#   * envs/worldmodel (torch 2.x) on the cluster
#
# Submit from the head:
#   sbatch --export=ALL,WORK=<workdir>,EVAL_DIR=<eval drop> \
#       <eval drop>/jobs/slurm/geobev_train.sbatch

#SBATCH --job-name=geobev_train
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=20:00:00
#SBATCH --output=/mnt/beegfs/ssd/lrt81/lepo/logs/train_%A.log
#SBATCH --error=/mnt/beegfs/ssd/lrt81/lepo/logs/train_%A.err

source "${EVAL_DIR:?EVAL_DIR not set}/jobs/slurm/geobev_common.bash"

WORK="${WORK:?WORK (frozen-bev-world-model workdir) not set}"
ENVDIR="${ENVDIR:-$LEPO_ROOT/envs/worldmodel}"

cd "$WORK" || exit 11
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Idempotent memmap packing of the extracted latents (skips when the pack
# exists -- pack_latents.py derives the order from the same dataset
# instance the training will use, so pack and training cannot diverge).
"$ENVDIR/bin/python" -u pack_latents.py \
    --config "$EVAL_DIR/configs/config_nuscenes_geo_seg.yaml" --split train
"$ENVDIR/bin/python" -u pack_latents.py \
    --config "$EVAL_DIR/configs/config_nuscenes_geo_seg.yaml" --split val

"$ENVDIR/bin/python" -u train_linux.py \
    --config "$EVAL_DIR/configs/config_nuscenes_geo_seg.yaml"
rc=$?
echo "=== training exit $rc ==="
ls -la "$WORK/checkpoints/seg_geo_minimal/phase2/" 2>/dev/null || true
exit $rc
