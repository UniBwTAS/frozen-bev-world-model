#!/bin/bash
# geobev_inject.sbatch -- annotation-anchored injection eval (the paper table).
#
# One array task per row of the GeoBEV table:
#   0 = oracle_full   (all val tokens; cross-check vs anba's .512 row)
#   1 = oracle        (window targets only -- identical eval set as 2/3/4)
#   2 = persistence
#   3 = forecast      (requires the forecast latents to exist -- submitted
#                      only after inference.py finished)
#   4 = linear        (training-free linear extrapolation of the last two
#                      context latents; requires generate_linear_baseline.py
#                      output in $INJECT_ROOT/linear)
# Env (set by the submitter): EVAL_DIR, BEVFUSION_CHECKOUT, INJECT_ROOT,
#   CKPT, CFG, ENVDIR, GEOBEV_CODE_TAG, BATCH

#SBATCH --job-name=geobev_inject
#SBATCH --partition=a100
#SBATCH --gres=gpu:10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=/mnt/beegfs/ssd/lrt81/lepo/logs/inject_%A_%a.log
#SBATCH --error=/mnt/beegfs/ssd/lrt81/lepo/logs/inject_%A_%a.err

source "${EVAL_DIR:?EVAL_DIR not set}/jobs/slurm/geobev_common.bash"

: "${INJECT_ROOT:?INJECT_ROOT not set}"
CKPT="${CKPT:-$LEPO_ROOT/geo/ckpt_bevfusion_gt_epoch20.pth}"
CFG="${CFG:-$LEPO_ROOT/geo/configs/bevfusion_geo_gt_resolved.yaml}"
ENVDIR="${ENVDIR:-$LEPO_ROOT/envs/bevfusion-geo}"
BATCH="${BATCH:-4}"
PY="$ENVDIR/bin/python"

VAL_PKL="$LEPO_ROOT/geo/infos/nuscenes_infos_geo_val.pkl"
TARGETS_PKL="$INJECT_ROOT/targets/nuscenes_infos_geo_val_targets.pkl"
# Row 0 evaluates ALL val tokens -> needs all 6,223 latents, so it points
# at the raw extracted val dir (the targets-only oracle/ has just 5,894).
RAW_VAL_LATENTS="$LEPO_ROOT/geo/latents/seg/geo/val"

case "${SLURM_ARRAY_TASK_ID}" in
  0) NAME=oracle_full;  INFO="$VAL_PKL";        DIR="$RAW_VAL_LATENTS" ;;
  1) NAME=oracle;       INFO="$TARGETS_PKL";    DIR="$INJECT_ROOT/oracle" ;;
  2) NAME=persistence;  INFO="$TARGETS_PKL";    DIR="$INJECT_ROOT/persistence" ;;
  3) NAME=forecast;     INFO="$TARGETS_PKL";    DIR="$INJECT_ROOT/forecast" ;;
  4) NAME=linear;       INFO="$TARGETS_PKL";    DIR="$INJECT_ROOT/linear" ;;
  *) echo "bad task id"; exit 10 ;;
esac

echo "=== row: $NAME (dir=$DIR) ==="
cd "$BEVFUSION_CHECKOUT" || exit 11
# The driver's pre-flight fails fast (exit 3) if any latent is missing,
# so a premature forecast task wastes no GPU time.

export PYTHONDONTWRITEBYTECODE=1
"$PY" "$EVAL_DIR/geobev/inject_eval_driver.py" \
    --config "$CFG" \
    --checkpoint "$CKPT" \
    --infos "$INFO" \
    --latent-dir "$DIR" \
    --out-json "$INJECT_ROOT/results/${NAME}.json" \
    --batch "$BATCH" \
    --workers 6
rc=$?
echo "=== row $NAME exit $rc ==="
exit $rc
