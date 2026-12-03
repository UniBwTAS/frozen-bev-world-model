#!/bin/bash
# submit_geobev_extract.bash -- stage + submit the GeoBEV extraction array.
#
# Does, in order:
#   0. stamps the current lepo-mono commit as GEOBEV_CODE_TAG,
#   1. ships eval/ to the cluster as a commit-stamped drop,
#   2. patches the BEVFusion checkout (idempotent),
#   3. builds chunk pkls for the requested split (if not present yet),
#   4. submits the SLURM job array.
#
# Usage:
#   ./submit_geobev_extract.bash train   # geo-train  (27,840 tokens)
#   ./submit_geobev_extract.bash val     # geo-val    ( 6,223 tokens)
#   ./submit_geobev_extract.bash test    # geo-test   ( 6,094 tokens)
#   CHUNKS=4 ./submit_geobev_extract.bash val

set -euo pipefail

SPLIT="${1:?usage: submit_geobev_extract.bash {train|val|test}}"
CHUNKS="${CHUNKS:-16}"

# --- local paths -----------------------------------------------------------
EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # .../frozen-bev-world-model/eval
REPO_ROOT="$(cd "$EVAL_DIR/../../.." && pwd)"                    # lepo-mono root
CODE_TAG="$(git -C "$REPO_ROOT" rev-parse HEAD)"
echo "code tag: $CODE_TAG"

# --- cluster layout (override via env for other environments) -------------
export LEPO_ROOT="${LEPO_ROOT:-/mnt/beegfs/ssd/lrt81/lepo}"
REMOTE="${REMOTE:-lepo@tas-dgx-head.lrt.unibw-muenchen.de}"
BEVFUSION_CHECKOUT="${BEVFUSION_CHECKOUT:-$LEPO_ROOT/code/bevfusion-geo}"
EVAL_DROP="${EVAL_DROP:-$LEPO_ROOT/code/eval-$CODE_TAG}"
GEO="$LEPO_ROOT/geo"
CHUNK_DIR="$GEO/chunks/$SPLIT"
OUT_DIR="$GEO/latents/seg/geo/$SPLIT"

# 1. commit-stamped eval drop ------------------------------------------------
TARBALL=/tmp/opencode/eval_drop_$CODE_TAG.tar.gz
tar -C "$EVAL_DIR/.." -czf "$TARBALL" "$(basename "$EVAL_DIR")"
ssh "$REMOTE" "mkdir -p '$EVAL_DROP' '$CHUNK_DIR' '$OUT_DIR' '$LEPO_ROOT/logs'" \
    && ssh "$REMOTE" "tar -xzf - -C '$EVAL_DROP'" < "$TARBALL"
echo "eval drop: $EVAL_DROP"

# 2. patch checkout + 3. build chunks (idempotent) ---------------------------
ssh "$REMOTE" "
set -e
[ -d '$BEVFUSION_CHECKOUT/mmdet3d' ] || { echo 'ERROR: checkout missing at $BEVFUSION_CHECKOUT'; exit 1; }
PY='$LEPO_ROOT/envs/bevfusion-geo/bin/python'
\"\$PY\" '$EVAL_DROP/eval/geobev/patch_bevfusion.py' --checkout '$BEVFUSION_CHECKOUT'
if [ ! -f '$CHUNK_DIR/geo_${SPLIT}_manifest.json' ]; then
  \"\$PY\" '$EVAL_DROP/eval/geobev/make_infos_chunks.py' \
      --infos '$GEO/infos/nuscenes_infos_geo_${SPLIT}.pkl' \
      --chunks '$CHUNKS' --out-dir '$CHUNK_DIR' --prefix 'geo_${SPLIT}'
fi
"

# 4. submit -------------------------------------------------------------------
ssh "$REMOTE" "
sbatch --array=0-$((CHUNKS-1)) \
       --export=ALL,EVAL_DIR='$EVAL_DROP/eval',GEOBEV_CODE_TAG='$CODE_TAG',\
BEVFUSION_CHECKOUT='$BEVFUSION_CHECKOUT',CHUNK_DIR='$CHUNK_DIR',OUT_DIR='$OUT_DIR' \
       '$EVAL_DROP/eval/jobs/slurm/geobev_extract.sbatch'
"
echo "submitted: split=$SPLIT chunks=$CHUNKS -> $OUT_DIR"
