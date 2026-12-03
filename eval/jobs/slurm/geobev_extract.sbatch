#!/bin/bash
# geobev_extract.sbatch -- GeoBEV latent extraction job array (one chunk per task).
#
# Submit via submit_geobev_extract.bash (stamps the code tag). Required env
# (set by the submitter or --export):
#   BEVFUSION_CHECKOUT  patched BEVFusion checkout (with data symlink)
#   EVAL_DIR            eval/ directory of frozen-bev-world-model
#   CHUNK_DIR           dir with <prefix>_chunkNN.pkl + manifest
#   OUT_DIR             latent output dir
#   CKPT (optional)     checkpoint (default: geo bevfusion_gt epoch_20)
#   CFG  (optional)     config yaml inside the checkout (default: geo gt seg)

#SBATCH --job-name=geobev_ext
#SBATCH --partition=a100
#SBATCH --gres=gpu:10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-15
#SBATCH --output=/mnt/beegfs/ssd/lrt81/lepo/logs/extract_%A_%a.log
#SBATCH --error=/mnt/beegfs/ssd/lrt81/lepo/logs/extract_%A_%a.err

source "${EVAL_DIR:?EVAL_DIR not set}/jobs/slurm/geobev_common.bash"

CKPT="${CKPT:-/mnt/beegfs/ssd/lrt81/lepo/geo/ckpt_bevfusion_gt_epoch20.pth}"
CFG="${CFG:-$LEPO_ROOT/geo/configs/bevfusion_geo_gt_resolved.yaml}"
ENVDIR="${ENVDIR:-$LEPO_ROOT/envs/bevfusion-geo}"

printf -v CHUNKID "%02d" "${SLURM_ARRAY_TASK_ID:-0}"
# Bash assignments do NOT perform pathname expansion -- resolve the chunk
# file explicitly (ls glob at use site) and fail loudly if it is missing.
CHUNK=$(ls "$CHUNK_DIR"/*_chunk"$CHUNKID".pkl 2>/dev/null | head -1)
if [ -z "$CHUNK" ]; then
    echo "ERROR: no chunk file for task ${SLURM_ARRAY_TASK_ID} in $CHUNK_DIR"
    exit 12
fi
echo "chunk: $CHUNK"

cd "$BEVFUSION_CHECKOUT" || exit 11
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export PYTHONDONTWRITEBYTECODE=1
"$ENVDIR/bin/python" "$EVAL_DIR/geobev/extract_driver.py" \
    --config "$CFG" \
    --checkpoint "$CKPT" \
    --infos "$CHUNK" \
    --out "$OUT_DIR" \
    --workers 6
rc=$?

# Per-task verification right inside the job:
"$ENVDIR/bin/python" "$EVAL_DIR/geobev/verify_latents.py" --dir "$OUT_DIR" --sample 3 || true
echo "=== task $SLURM_ARRAY_TASK_ID exit $rc ==="
exit $rc
