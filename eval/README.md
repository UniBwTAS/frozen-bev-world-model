# GeoBEV evaluation -- geographic generalization of latent forecasting

End-to-end protocol for evaluating the BEV world model on the
**geographically disjoint nuScenes split**: the frozen perception stack,
the forecaster, and the evaluation windows all come from the same
geo-split world, so no window mixes training with validation locations.

Everything below is driven by plain scripts + SLURM templates; nothing
depends on cluster-internal paths except through overridable environment
variables, so the pipeline can run on any machine with the pinned
environment and the nuScenes dataset.

## Why a geo split (the leakage numbers)

On the official nuScenes split, **79.5 % / 85.6 %** of val/test keyframes
lie within 5 m of a training location. Under the geo split this drops to
**0.95 % / 0.98 %** (see `geobev/splits/G0.json`, gate G0 of the split
construction). Additionally, ~68 % of geo-val tokens were in the
*original* train split -- so evaluating a forecaster trained on the
official split against geo-val would still be leaked, just differently.
The clean protocol retrains the compact forecaster on geo-train latents
extracted with a geo-trained frozen perception stack.

## Provenance

| Artifact | Source |
|---|---|
| Geo split definition (sample-level) | Lilja et al., CVPR 2024 (`near_extrapolation_splits`); token lists in `geobev/splits/`, derived txts + `G0.json` by anba (UniBwM TAS) |
| Geo infos pkls (BEVFusion format) | anba, from the authors' sample split; 27,840 / 6,223 / 6,094 tokens (train/val/test) |
| Frozen perception stack | BEVFusion `fusion-bev256d2-lss` (mit-han-lab-style), geo-trained 20 epochs on 4x A100 by anba (`bevfusion_gt/epoch_20.pth`, the .512/.506-mIoU rows of the geo benchmark) |
| Training env (extraction) | Python 3.8, PyTorch 1.9.1+cu111, mmcv-full 1.4.0, mmdet 2.20.0, numba 0.56.4, nuscenes-devkit 1.1.11 (reconstructs anba's training env; his in-place compiled CUDA ops load bit-compatibly under this stack) |
| Split sanity / window stats | `geobev/build_window_stats.py` reproduces: 920/1000 scenes geo-pure (the 80 mixed scenes = `scenes_cut` in G0.json), 22,682 / 4,344 / 4,672 eligible 4-frame windows on pure scenes |

Every job log starts with the lepo-mono commit (`GEOBEV_CODE_TAG`) that
produced the scripts -- the code-tag -> chunk -> latent -> pack ->
checkpoint -> result chain is reconstructible for the dissertation.

## Pipeline

All cluster jobs follow the rule: **nothing is written to `$HOME`**; all
caches (`PIP_CACHE_DIR`, `XDG_CACHE_HOME`, `TORCH_HOME`, `HF_HOME`) are
redirected to the work root (see `jobs/slurm/geobev_common.bash`).

```
LEPO_ROOT (default /mnt/beegfs/ssd/lrt81/lepo)
├── envs/bevfusion-geo    # pinned extraction env (conda)
├── envs/worldmodel       # training env: torch 2.1.2+cu121
├── code/bevfusion-geo    # clone of the geo-split BEVFusion (patched)
├── code/eval-<tag>/      # commit-stamped drop of this eval/ tree
├── geo/
│   ├── infos/            # geo infos pkls (provenance copies)
│   ├── configs/          # resolved geo training config of the checkpoint
│   ├── chunks/           # per-split chunk pkls (make_infos_chunks.py)
│   ├── latents/seg/geo/  # extracted fused latents, one .npy per token
│   ├── ckpt_bevfusion_gt_epoch20.pth
│   └── work/frozen-bev-world-model/   # training workdir (code + data symlinks)
└── logs/                 # every job writes here
```

### 1. Patch the BEVFusion checkout (idempotent)

`geobev/patch_bevfusion.py` copies the latent saver (with configurable
`LATENT_OUT_DIR`) into the checkout root and inserts the save/inject hook
into `mmdet3d/models/fusion_models/bevfusion.py` directly after the
ConvFuser -- the same insertion point validated in the original project
(`bevfusion_patch/README.md`). A backup is written; `--undo` restores.

### 2. Extract fused latents (job array)

```bash
python geobev/make_infos_chunks.py --infos nuscenes_infos_geo_train.pkl \
    --chunks 16 --out-dir chunks/train --prefix geo_train
sbatch --array=0-15 --export=ALL,EVAL_DIR=...,GEOBEV_CODE_TAG=<git rev>,\
BEVFUSION_CHECKOUT=...,CHUNK_DIR=...,OUT_DIR=... jobs/slurm/geobev_extract.sbatch
```

`geobev/extract_driver.py` is a single-process replacement for
`tools/test.py` (no torchpack/MPI): it loads the *resolved* geo config
(`mmcv.Config` + `recursive_eval`), overrides `data.test.ann_file` with
the chunk, mirrors the reference eval protocol (`wrap_fp16_model` before
checkpoint load), bypasses the task heads (latent-only extraction) and
lets the hook write one `bev_latent_<token>.npy` (fp32, raw scale,
256x128x128) per sample. `geobev/verify_latents.py` reports gaps/shape
problems; re-submitting a chunk fills gaps (extraction is idempotent
per token).

### 3. Train the forecaster on geo-train

`configs/config_nuscenes_geo_seg.yaml` mirrors the paper's minimal seg
operating point (Smooth-L1 + channel spread, ~6M params); only the data
sources, the decode-validation checkpoint and the window filter change:

- `window_max_gap_sec: 0.75` -- windows are only formed from frames at
  the nuScenes keyframe spacing; without it, the 80 geo-mixed scenes
  (whose fragments lose tokens to other splits) would form windows with
  1.0-1.5 s spacing. Default `None` keeps the legacy behavior
  bit-identical for the original protocol.
- `decode_validation.seg_checkpoint` points at the geo-trained
  BEVFusion; its frozen head defines the proxy mIoU used for
  best-checkpoint selection.

```bash
sbatch --export=ALL,WORK=<workdir>,EVAL_DIR=... jobs/slurm/geobev_train.sbatch
```

The training job packs the extracted latents into fp16 memmaps first
(`pack_latents.py`, idempotent) and then runs `train_linux.py`.

### 4. Evaluate (injection-based mIoU, follow-up step)

Annotation-anchored map mIoU runs through the latent *injection* path of
the same hook (`LOAD_BEV_LATENTS=1`): forecast latents replace the fuser
output and the frozen geo head decodes them. Note: the checkout's
vanilla seg head calls `torch.meshgrid(..., indexing=...)` (torch >=
1.10 API); under the pinned torch 1.9.1 extraction env this needs the
one-line compatibility shim documented in the checkpoint owner's eval
environment -- resolve with him before the first injection run.

## Known quirks discovered while wiring this up (2026-12-02)

1. The checkpoint's whole life (training + eval) ran on the mmcv
   **fp16-wrapped** path; running it plain fp32 crashes in the vendored
   vtransform code (a positional/kwargs signature edge). Always
   `wrap_fp16_model` before `load_checkpoint` (the driver does).
2. The checkout's in-place compiled CUDA ops require the torch 1.9.x
   ABI (they reference `at::Tensor::data_ptr<float>()`, removed in
   1.10+); do not "upgrade" the extraction env past the pinned stack.
3. The `data:` section lives only in the checkpoint owner's *resolved*
   training config (`train/geo/bevfusion_gt/configs.yaml`); the
   `fusion-bev256d2-lss_4gpu.yaml` is model-only. The resolved file is
   the extraction config used here.

## Split files in this tree

`geobev/splits/geo_{train,val,test}_tokens.txt` (27,840 / 6,223 / 6,094
sample tokens) and `G0.json` (split statistics) are redistributable
derived data with attribution; the full per-token `geo_split.json`
(scene/location/metadata per token) stays with the split owner and is
regenerable from the authors' original pkl.
